"""The shared Harbor agent's interface: kwargs and defaults, task text and body, workspace, hooks, stop."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import types
from hashlib import sha256
from types import SimpleNamespace

import pytest

from devtools.benchmarks.harbor_agent import (
    agent as harbor_agent, container_profile, container_task_runner as runner, source_copy,
)
from devtools.benchmarks.harbor_agent.agent import CONTAINER_HOME, OuroborosHarborAgent
from devtools.benchmarks.harbor_agent.network import ModelEndpoint
from devtools.benchmarks.harbor_agent.source_copy import CONTAINER_HELPERS, CONTAINER_SRC, INSTALLER
from devtools.benchmarks.terminal_bench.harbor_installed_agent import INTEGRITY_NOTE, OuroborosTerminalBenchAgent
from tests._harbor_agent import MODEL, build_agent as _build, own_environment  # noqa: F401 - a fixture works by its name


# --- kwargs ------------------------------------------------------------------------------------------------------

def test_a_runs_kwarg_wins_over_the_benchmarks_default_and_objects_merge_by_key(tmp_path):
    class Bench(OuroborosHarborAgent):
        DEFAULT_KWARGS = {"workspace_dir": ["/app", "/testbed"], "deadline_safety_sec": 60,
                          "task_fields": {"source": "bench", "actor_id": "bench-agent"},
                          "server_settings": {"OUROBOROS_TOOL_TIMEOUT_SEC": 900}}

    plain = _build(tmp_path, Bench)
    assert (plain.workspace_dirs, plain.deadline_safety_sec) == (["/app", "/testbed"], 60)
    given = _build(tmp_path, Bench, workspace_dir="/work", deadline_safety_sec=5,
                   task_fields='{"source": "other"}', server_settings={"OUROBOROS_POST_TASK_EVOLUTION": "false"})
    assert (given.workspace_dirs, given.deadline_safety_sec) == (["/work"], 5)
    assert given.task_fields == {"source": "other", "actor_id": "bench-agent"}
    assert given.server_settings == {"OUROBOROS_TOOL_TIMEOUT_SEC": "900", "OUROBOROS_POST_TASK_EVOLUTION": "false"}
    assert Bench.DEFAULT_KWARGS["task_fields"] == {"source": "bench", "actor_id": "bench-agent"}, "defaults stay as written"


def test_every_kwarg_of_a_saved_terminal_bench_job_is_still_taken(tmp_path):
    """The kwargs the 2.1 launchers wrote into saved jobs, which Harbor hands back on resume (#6084)."""
    saved = dict(
        workspace_dir="/app", host_settings_path=str(tmp_path / "none.json"), host_settings_named=False,
        install_timeout_sec=1200, server_start_timeout_sec=240, task_timeout_sec=900, openrouter_min_credit_usd=1.5,
        max_workers=3, runtime_mode="pro", safety_mode="off", task_review_mode="required", disable_agent_web="false",
        dataset="terminal-bench/terminal-bench-2-1", allow_subagents="true", context_mode="max",
        websearch_backend="ddgs", starter_skills=[], ouroboros_model="openai/gpt-5.5",
        ouroboros_light_model="openai/gpt-5.5", container_roster_sha256="", fixed_review_delivery="native",
        fixed_review_slots=1, fixed_review_effort="high", leave_server_running_for_verifier=True, reasoning_effort="HIGH",
        review_enforcement="blocking")
    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, **saved)
    assert agent.workspace_dirs == ["/app", "/workspace"], "naming the old default keeps the fallback it had"
    assert (agent.workspace_git, agent.leave_server_running_for_verifier) == ("init", True)
    assert (agent.reasoning_effort, agent.disable_agent_web, agent.allow_subagents, agent.max_workers) == ("high", False, True, 3)
    assert agent.task_fields == {"source": "terminal-bench", "actor_id": "harbor-terminal-bench", "service_teardown": "keep"}
    assert agent.name() == "Ouroboros Installed" and OuroborosHarborAgent.name() == "ouroboros"


@pytest.mark.parametrize("kwargs, said", [
    ({"instruction_sufix": ""}, "Unknown agent kwarg: instruction_sufix"),
    ({"workspace_git": "yes"}, "workspace_git must be one of"),
    ({"data_dir": "/data; rm -rf /"}, "data_dir must be an absolute path"),
    ({"task_fields": {"timeout_sec": 5}}, "task_fields may not name timeout_sec"),
    ({"task_fields": {"metadata": {"deadline_at": "2027-01-01T00:00:00Z"}}}, "task_fields may not name deadline_at"),
    ({"task_fields": {"descripton": "x"}}, "POST /api/tasks does not take: descripton"),
    ({"task_fields": {"reasoning_effort": "low"}}, "task_fields may not name reasoning_effort"),
    ({"task_fields": {"metadata": {"resource_policy": {}}}}, "task_fields.metadata may not name resource_policy"),
    ({"task_fields": "[1]"}, "task_fields must be a JSON object"),
    ({"task_fields": '{"source": "synthetic-value"'}, "task_fields must be a JSON object, and this is no JSON"),
    ({"task_fields": {"metadata": "synthetic-value"}}, "task_fields.metadata must be a JSON object"),
    ({"task_fields": {"allowed_resources": ["web"]}}, "task_fields.allowed_resources must be a JSON object"),
    ({"task_fields": {"service_teardown": "later"}}, "task_fields.service_teardown must be stop or keep"),
    ({"task_fields": {"resource_policy": {"protected_artifacts": [{"path": "/x"}]}}}, "protected_artifacts must be a list"),
    ({"server_settings": {"OUROBOROS_SAFETY_MODE": "off"}}, "a kwarg of its own, safety_mode"),
    ({"server_settings": {"OPENAI_API_KEY": "synthetic-value"}}, "come from the environment"),
    ({"server_settings": {"GITHUB_TOKEN": "synthetic-value"}}, "come from the environment, not from a saved job"),
    ({"server_settings": {"MCP_SERVERS": [{"name": "s", "auth_token": "synthetic-value"}]}}, "may only empty MCP_SERVERS"),
    ({"reasoning_effort": "$EFFORT"}, "reasoning_effort must be one of none, minimal, low"),
    ({"server_settings": {"OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}}, "only a saved settings file can set it"),
    ({"server_settings": {"OUROBOROS_SERVER_PORT": 1}}, "the container fixes it"),
    ({"server_settings": {"OUROBOROS_NO_SUCH": 1}}, "no such setting"),
    ({"server_settings": {"OUROBOROS_CONNECTIONS": [{"kind": "openai", "name": "w", "api_key": "synthetic-value"}]}},
     "may only switch built-in providers off"),
])
def test_what_a_run_may_not_ask_is_refused_before_anything_starts(tmp_path, kwargs, said):
    with pytest.raises(ValueError, match=said.replace("[", r"\[")) as refused:
        _build(tmp_path, **kwargs)
    assert "synthetic-value" not in str(refused.value)


def test_the_runs_own_tool_list_replaces_the_derived_one_but_not_the_promise_of_no_web(tmp_path):
    listed = _build(tmp_path, disabled_tools=["generate_image"], disable_agent_web=False)
    assert listed._disabled_tools() == ["generate_image"]
    assert _build(tmp_path, disable_agent_web=None).disable_agent_web, "null is the default, and no way to open the web"
    without_web = _build(tmp_path, disabled_tools="generate_image")._disabled_tools()
    assert {"generate_image", "web_search", "browse_page"} <= set(without_web) and "claude_code_edit" not in without_web


def test_an_object_given_as_text_reaches_the_task_as_an_object(tmp_path):
    fields = _build(tmp_path, task_fields={"metadata": '{"budget_profile": {"cost_hard_stop_pct": 90}}'}).task_fields
    assert runner.build_task_body("Do it.", {"workspace_dir": "/w", "task_fields": fields})["metadata"] == {
        "source": "harbor", "delegation_role": "root", "budget_profile": {"cost_hard_stop_pct": 90}}


def test_a_launcher_can_check_kwargs_without_harbor():
    OuroborosHarborAgent.preflight({"reasoning_effort": "low"})
    with pytest.raises(ValueError, match="reasoning_effort must be one of"):
        OuroborosHarborAgent.preflight({"reasoning_effort": "lowest"})


# --- the task ----------------------------------------------------------------------------------------------------

def test_the_task_body_is_neutral_and_the_agent_keeps_its_own_fields():
    body = runner.build_task_body("Do it.", {"workspace_dir": "/w", "disabled_tools": ["t"], "disable_agent_web": True})
    assert "terminal" not in json.dumps(body)
    assert (body["source"], body["actor_id"], body["service_teardown"]) == ("harbor", "harbor-agent", "stop")
    assert body["metadata"] == {"source": "harbor", "delegation_role": "root"} and body["allowed_resources"] == {"web": False}
    fields = {"source": "bench", "service_teardown": "keep", "metadata": {"budget_profile": {"cost_hard_stop_pct": 90}},
              "allowed_resources": {"web": True}, "workspace_root": "/elsewhere"}
    body = runner.build_task_body("Do it.", {"workspace_dir": "/w", "task_fields": fields, "disable_agent_web": True})
    assert body["metadata"] == {"source": "bench", "delegation_role": "root", "budget_profile": {"cost_hard_stop_pct": 90}}
    assert (body["workspace_root"], body["service_teardown"], body["allowed_resources"]) == ("/w", "keep", {"web": False})


@pytest.mark.parametrize("rail, ends", [("global_exhausted", True), ("graceful_ceiling", True), ("model_sleep", False),
                                        ("owner_pause", False), ("billing_authority_unreadable", False)])
def test_a_pause_that_only_money_could_end_is_the_end_of_the_trial(monkeypatch, tmp_path, rail, ends):
    """The product parks such a task until its owner resumes it; the trial used to wait for Harbor's deadline."""
    from ouroboros import budget_pause, process_census

    assert runner.MONEY_RAILS == budget_pause.GRACEFUL_RAILS | {budget_pause.RAIL_GLOBAL_EXHAUSTED, budget_pause.RAIL_DISPATCH_REFUSED}
    assert runner.STARTED_MARKS == (process_census.TASK_SCOPE_PREFIX.encode(), process_census.LAUNCH_SCOPE_PREFIX.encode())
    assert rail in budget_pause.RAILS
    parked = {"task_id": "t", "status": "scheduled", "reason_code": "budget_paused", "budget_pause": {"state": "paused", "rail": rail}}
    answers = iter([{**parked, "budget_pause": {"state": "pausing", "rail": rail}}, parked, {"task_id": "t", "status": "completed"}])
    monkeypatch.setattr(runner, "api", lambda *_args, **_kwargs: next(answers))
    for name in ("runner_stop_path", "run_log"):
        monkeypatch.setattr(runner, name, tmp_path / name)
    result, gave_up, _error = runner.poll_task("t", sleep=lambda _sec: None)
    assert (runner.outcome(result), gave_up) == ((("failed", "budget_exhausted") if ends else ("completed", "")), "")


@pytest.mark.parametrize("row, ends", [
    ({}, True), ({"requires_owner_action": False}, False), ({"state": "resolved"}, False), ({"review_operation": {"slot_id": "s"}}, False)])
def test_a_wait_that_only_the_owner_could_end_is_the_end_of_the_trial(monkeypatch, tmp_path, capsys, row, ends):
    """A key without money left a real trial waiting until Harbor's deadline, eight hours on Terminal-Bench 4.1."""
    refused = {"state": "waiting", "requires_owner_action": True, "role": "main", "model": MODEL, "reason": "unavailable",
               "refusal_code": "api_key_billing", "refusal_words": "synthetic words of the provider"}
    answers = iter([{"task_id": "t"}, {"task_id": "t", "status": "running", "model_waits": {"w": {**refused, **row}}},
                    {"task_id": "t", "status": "completed", "model_waits": {"w": refused}}])
    monkeypatch.setattr(runner, "api", lambda *_args, **_kwargs: next(answers))
    monkeypatch.setattr(runner.time, "sleep", lambda _sec: None)
    monkeypatch.setattr(runner.poll_task, "__kwdefaults__", {**runner.poll_task.__kwdefaults__, "sleep": lambda _sec: None})
    for name in [name for name in vars(runner) if name.endswith(("_path", "_log")) and name != "config_path"]:
        monkeypatch.setattr(runner, name, tmp_path / name)
    runner.instruction_path.write_text("Do it.", encoding="utf-8")
    assert runner.run_task({"workspace_dir": "/w"}) == (2 if ends else 0)
    summary = json.loads(capsys.readouterr().out)
    assert (summary["status"], summary["reason_code"], summary["infra_failed"]) == (
        ("failed", "provider_unavailable", True) if ends else ("completed", "", False))
    assert summary.get("owner_wait") == ({"role": "main", "model": MODEL, "reason": "unavailable", "refusal_code": "api_key_billing"} if ends else None)
    assert "synthetic words" not in json.dumps(summary)


@pytest.mark.parametrize("limit, changed, ends", [
    ("", {}, True), ("2027-01-01T00:00:00+00:00", {}, False), ("", {"state": "resumed"}, False), ("", {"reason": "sleep"}, False)])
def test_a_question_with_no_limit_to_its_wait_is_the_end_of_the_trial(limit, changed, ends):
    """A trial has no owner to answer. A question that names a limit goes on without an answer, so the trial waits."""
    from ouroboros.owner_wait import _wait_bound_fields

    bound = _wait_bound_fields(SimpleNamespace(_owner_wait_deadline_at=limit))
    question = {"state": "waiting", "reason": "owner", "quiz_id": "q", **bound, **changed}
    parked = {"task_id": "t", "status": "running", "owner_wait": question}
    assert runner.outcome(parked) == (("failed", "owner_answer_needed") if ends else ("running", ""))
    assert runner.outcome({**parked, "status": "completed"}) == ("completed", "")


class Container:
    """Harbor's environment as the agent sees it; every step of a trial leaves its name in ``steps``."""

    def __init__(self, steps, *, status="completed", stopped=True, return_code=0):
        self.steps, self.status, self.stopped, self.uploads = steps, status, stopped, {}
        self.return_code = return_code

    async def upload_file(self, source, target):
        self.uploads[target] = pathlib.Path(source).read_text(encoding="utf-8")

    async def exec(self, command="", **_kwargs):
        out: dict = {}
        if " workspace " in command:
            out = {"dir": "/app", "requested": "/app", "git": False, "trust": False}
        elif command.endswith(" run"):
            self.steps.append("task")
            if self.status == "interrupted":
                await asyncio.sleep(30)
            return SimpleNamespace(return_code=self.return_code, stdout=json.dumps({"status": self.status}), stderr="")
        elif " capture" in command:
            self.steps.append("capture --interrupted" if "--interrupted" in command else "capture")
        elif " stop " in command:
            self.steps.append("stop --keep-services" if "--keep-services" in command else "stop")
            out = {"stopped": self.stopped, "forced": 0}
        elif "atif.py" in command:
            self.steps.append("trajectory")
        return SimpleNamespace(return_code=0, stdout=json.dumps(out), stderr="")


def _run(agent, container, *, timeout=None):
    context = SimpleNamespace(metadata={})
    asyncio.run(asyncio.wait_for(agent.run("Fix the bug.", container, context), timeout))
    return context.metadata


@pytest.fixture
def hooked(tmp_path, monkeypatch):
    steps: list[str] = []

    class Hooked(OuroborosHarborAgent):
        failing = ""

        async def before_task(self, environment):
            steps.append(f"before in {self.workspace_dir}")
            if self.failing == "before":
                raise RuntimeError("no exporter")

        async def after_task(self, environment, *, interrupted, server_stopped):
            steps.append(f"after interrupted={interrupted} stopped={server_stopped}")
            if self.failing == "after":
                raise OSError("disk full")

    def build(**kwargs):
        agent = _build(tmp_path, Hooked, task_timeout_sec=900, **kwargs)

        async def started(*_args):
            steps.append("server")

        monkeypatch.setattr(agent, "_start_server", started)
        monkeypatch.setattr(agent, "_network_preflight", lambda *_args: asyncio.sleep(0))
        return agent

    return build, steps


def test_hooks_stand_around_the_task_and_the_second_sees_a_stopped_server(hooked):
    build, steps = hooked
    metadata = _run(build(), Container(steps))
    assert steps == ["server", "before in /app", "task", "capture", "stop", "after interrupted=False stopped=True", "trajectory"]
    assert metadata["server_stop"] == {"stopped": True, "forced": 0} and "hook_errors" not in metadata
    assert metadata["workspace"]["dir"] == "/app" and metadata["agent_kwargs"]["workspace_git"] == "leave"


def test_the_review_cap_that_the_run_names_is_the_one_on_record(hooked, monkeypatch):
    build, steps = hooked
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "3")
    agent = build(server_settings={"OUROBOROS_REVIEW_MAX_CYCLES": "unlimited"})
    metadata = _run(agent, Container(steps))
    assert (metadata["review_max_cycles"], metadata["review_max_cycles_source"]) == ("unlimited", "server_settings")
    assert agent._container_env()["OUROBOROS_REVIEW_MAX_CYCLES"] == "unlimited"


def test_a_timed_out_trial_still_stops_the_server_and_runs_the_second_hook(hooked):
    build, steps = hooked
    with pytest.raises(asyncio.TimeoutError):
        _run(build(), Container(steps, status="interrupted"), timeout=0.2)
    assert steps[-4:] == ["capture --interrupted", "stop", "after interrupted=True stopped=True", "trajectory"]


def test_the_stop_spares_what_the_run_keeps(hooked):
    build, steps = hooked
    metadata = _run(build(task_fields={"service_teardown": "keep"}), Container(steps))
    assert "stop --keep-services" in steps and metadata["server_stop"]["stopped"]


def test_a_server_left_for_the_verifier_is_not_reported_as_stopped(hooked):
    build, steps = hooked
    metadata = _run(build(leave_server_running_for_verifier=True), Container(steps))
    assert "stop" not in steps and "after interrupted=False stopped=False" in steps
    assert metadata["server_stop"] == {"stopped": False, "reason": "left_running_for_verifier"}


def test_no_server_is_left_beside_the_verifier_with_a_task_that_did_not_complete(hooked):
    """A trial that the runner ends early leaves the task parked in the server, and its helpers would go on writing."""
    build, steps = hooked
    metadata = _run(build(leave_server_running_for_verifier=True, task_fields={"service_teardown": "Keep"}), Container(steps, status="failed"))
    assert "stop --keep-services" in steps and metadata["server_stop"]["stopped"]


def test_a_failing_second_hook_is_recorded_and_changes_nothing_else(hooked):
    build, steps = hooked
    agent = build()
    agent.failing = "after"
    metadata = _run(agent, Container(steps, stopped=False))
    assert metadata["hook_errors"] == {"after_task": "OSError: disk full"}
    assert metadata["summary"]["status"] == "completed" and steps[-1] == "trajectory"
    assert "after interrupted=False stopped=False" in steps


def test_a_failing_first_hook_sends_no_task_and_still_gets_its_other_half(hooked):
    build, steps = hooked
    agent = build()
    agent.failing = "before"
    with pytest.raises(RuntimeError, match="no exporter"):
        _run(agent, Container(steps))
    assert "task" not in steps and "after interrupted=True stopped=True" in steps


def test_a_trial_that_never_began_is_not_graded_and_one_that_did_is(hooked, monkeypatch):
    """Harbor 0.32 grades a trial by its exception's own class name and takes any unknown one for a valid zero."""
    class HealthcheckError(RuntimeError):
        pass

    monkeypatch.setattr(harbor_agent, "HealthcheckError", HealthcheckError)
    build, steps = hooked
    agent = build()
    monkeypatch.setattr(agent, "_network_preflight", lambda *_args: _raise(RuntimeError("no way to the provider")))
    with pytest.raises(HealthcheckError, match="no way to the provider") as unreachable:
        _run(agent, Container(steps))
    assert type(unreachable.value) is HealthcheckError and not any(step.startswith("after") for step in steps)
    with pytest.raises(HealthcheckError, match="the server took no task"):
        _run(build(), Container(steps, status="create_failed"))
    with pytest.raises(RuntimeError) as broken:
        _run(build(), Container(steps, status="poll_failed", return_code=1))
    assert not isinstance(broken.value, HealthcheckError), "the agent had begun, so its failure counts"


async def _raise(error):
    raise error


def test_a_hook_that_hangs_is_given_up(hooked, monkeypatch):
    build, steps = hooked
    agent = build()
    monkeypatch.setattr(agent, "AFTER_TASK_TIMEOUT_SEC", 0.05, raising=False)
    monkeypatch.setattr(agent, "after_task", lambda *_args, **_kwargs: asyncio.sleep(30))
    metadata = _run(agent, Container(steps))
    assert metadata["hook_errors"]["after_task"].startswith("TimeoutError") and steps[-1] == "trajectory"


@pytest.mark.parametrize("cls, kwargs, added", [
    (OuroborosHarborAgent, {}, ""),
    (OuroborosHarborAgent, {"instruction_suffix": "Use 4 threads."}, "\n\nUse 4 threads."),
    (OuroborosTerminalBenchAgent, {}, INTEGRITY_NOTE),
    (OuroborosTerminalBenchAgent, {"instruction_suffix": ""}, ""),
])
def test_the_task_text_is_verbatim_plus_exactly_what_the_record_says(tmp_path, monkeypatch, cls, kwargs, added):
    agent = _build(tmp_path, cls, task_timeout_sec=900, **kwargs)
    for name in ("_start_server", "_network_preflight"):
        monkeypatch.setattr(agent, name, lambda *_args: asyncio.sleep(0))
    container = Container([])
    record = _run(agent, container)["instruction"]
    assert container.uploads["/logs/agent/instruction.txt"] == "Fix the bug." + added
    assert record.get("sha256") == (sha256(added.encode()).hexdigest() if added else None)
    assert record["added"] == ("nothing" if not added else "instruction_suffix" if kwargs else "instruction_note")


# --- installation and the task's user ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def product(tmp_path_factory):
    """The source tree a container gets."""
    folder = tmp_path_factory.mktemp("product") / "repo"
    source_copy.copy_product(source_copy.repo_root(), folder)
    return folder


def test_a_container_gets_what_the_wheel_ships_and_no_benchmark_code(product):
    from tests._wheel_layout import HOOK, REPO, source_files, wheel_payload

    copied = {path.relative_to(product).as_posix() for path in product.rglob("*") if not path.is_dir()}
    assert copied & source_files() == wheel_payload() | {HOOK.relative_to(REPO).as_posix(), "packaging/wheel/ouroboros.pth"}
    assert not {"devtools", "tests"} & {name.split("/")[0] for name in copied}


def test_the_server_reading_runs_on_the_product_and_our_helpers_alone(product, tmp_path):
    """As in the container: the rest of ``devtools`` is not there, and a missing module would fail the trial."""
    source_copy.copy_helpers(source_copy.repo_root(), tmp_path / "helpers")

    class Server(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            state = {"supervisor_ready": True, "workers_total": 1} if self.path == "/api/state" else {}
            self.wfile.write(json.dumps(state).encode())

        def log_message(self, *_args):
            pass

    (tmp_path / "pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (tmp_path / "repository").mkdir()
    (tmp_path / "repository" / "json.py").write_text("raise SystemExit('the task shadows our modules')", encoding="utf-8")
    command = harbor_agent._OBSERVER.replace(harbor_agent.CONTAINER_PYTHON, sys.executable).replace(
        CONTAINER_HELPERS, str(tmp_path / "helpers")).replace(CONTAINER_SRC, str(product))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        plan = container_profile.observation_plan(
            {"OUROBOROS_MODEL": MODEL}, url=f"http://127.0.0.1:{server.server_port}", data_root=str(tmp_path / "data"),
            wait_sec=30, no_web=["web_search"], pid_file=str(tmp_path / "pid"))
        done = subprocess.run(
            command, shell=True, cwd=tmp_path, capture_output=True, text=True, timeout=240,
            env={**os.environ, "PYTHONPATH": str(tmp_path / "repository"), container_profile.PLAN_ENV: json.dumps(plan)})
        server.shutdown()
    answer = container_profile.read_answer(done.stdout)
    assert answer["server_observation"]["available"], done.stderr
    if pathlib.Path("/proc/self/status").exists():
        assert answer["server_user"]["uid"] == os.geteuid()


MCP = [SimpleNamespace(name="Browser", transport="sse", url="http://browser:3080/sse", command=None, args=[]),
       SimpleNamespace(name="search", transport="streamable-http", url="http://127.0.0.1:9/mcp", command=None, args=[]),
       SimpleNamespace(name="files", transport="stdio", url=None, command="python3", args=["/app/server.py", "--all"])]


def test_the_tasks_own_mcp_servers_and_skills_reach_the_agent(hooked, tmp_path):
    from ouroboros.mcp_client import parse_servers

    build, steps = hooked
    agent, container = build(), Container(steps)
    agent.mcp_servers, agent.skills_dir = MCP, "/app/.agents/skills"
    env = agent._container_env()
    errors: list = []
    served = parse_servers(json.loads(env["MCP_SERVERS"]), errors=errors)
    assert not errors and env["MCP_ENABLED"] == "true"
    assert [(row.name, row.transport, row.url or (row.command, row.args), row.task_session) for row in served] == [
        ("Browser", "sse", "http://browser:3080/sse", False), ("search", "streamable_http", "http://127.0.0.1:9/mcp", False),
        ("files", "stdio", ("python3", ["/app/server.py", "--all"]), True)]
    metadata = _run(agent, container)
    note = container.uploads["/logs/agent/instruction.txt"].removeprefix("Fix the bug.")
    assert note.startswith("\n\nSkills for this task are in /app/.agents/skills:")
    assert metadata["instruction"] == {"added": "skills_note", "sha256": sha256(note.encode()).hexdigest(), "chars": len(note),
                                       "skills_dir": "/app/.agents/skills"}
    assert json.loads(container.uploads["/logs/agent/runner-config.json"])["mcp_servers"] == ["Browser", "search", "files"]
    assert metadata["settings_source"]["deviations"]["MCP_SERVERS"]["reason"] == "the task declares these servers"

    chosen = _build(tmp_path, server_settings={"MCP_ENABLED": False, "MCP_SERVERS": []})
    chosen.mcp_servers = MCP
    env = chosen._container_env()
    assert (env["MCP_ENABLED"], env["MCP_SERVERS"], chosen._task_mcp_names(env)) == ("False", "[]", []), "the run's own word wins"


@pytest.mark.parametrize("task_mcp, refused", [(True, ["web:provider_search"]), (False, ["web:mcp_servers", "web:provider_search"])])
def test_the_promise_of_no_web_spares_only_the_tasks_own_servers(monkeypatch, task_mcp, refused):
    monkeypatch.setattr(container_profile, "_supervisor_ready", lambda _url: True)
    monkeypatch.setattr(container_profile.run_profile, "_get", lambda *_: {})
    monkeypatch.setattr("ouroboros.server_process.serves_data_root", lambda *_: True)
    monkeypatch.setattr(container_profile.run_profile, "_served_web_routes", lambda *_: ["mcp_servers", "provider_search"])
    plan = container_profile.observation_plan({}, url="http://127.0.0.1:8000", data_root="/", wait_sec=1, no_web=[], task_mcp=task_mcp)
    seen = container_profile.wait_and_observe(plan)["server_observation"]
    assert [r for r in seen["refuse"] if r.startswith("web:")] == refused
    assert seen.get("declared_web_routes") == (["web:mcp_servers"] if task_mcp else None)


def test_a_task_waits_for_the_tools_of_its_mcp_servers_and_goes_on_without_a_dead_one(monkeypatch):
    answers = iter([OSError("not up yet"), {"alive": 0, "dead": 0}, {"alive": 3, "dead": 0}] + [{"alive": 3, "dead": 0}] * 40)
    now = [0.0]

    def api(method, path, body=None, timeout=30):
        if method == "POST":
            return {}
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return {"servers": [{"name": name, "tool_count": count, "last_error": "" if count else "refused"} for name, count in answer.items()]}

    monkeypatch.setattr(runner, "api", api)
    clock = {"sleep": lambda sec: now.__setitem__(0, now[0] + sec), "clock": lambda: now[0]}
    assert runner.list_task_mcp(["alive"], **clock) == {"alive": {"tools": 3, "error": ""}, "dead": {"tools": 0, "error": "refused"}}
    assert now[0] == 4
    assert runner.list_task_mcp(["alive", "dead"], max_wait_sec=10, **clock)["dead"] == {"tools": 0, "error": "refused"}
    assert now[0] == 14


class Image(Container):
    """An image whose task runs as ``who`` ("uid gid home"). ``commands``: ``(user, command, env)``."""

    def __init__(self, steps, who):
        super().__init__(steps)
        self.who, self.commands, self.folders = who, [], {}

    async def upload_dir(self, source, target):
        self.folders[target] = {path.name for path in pathlib.Path(source).iterdir()}

    async def exec(self, command="", user=None, env=None, **kwargs):
        self.commands.append((user, command, env or {}))
        if command.startswith("id -u"):
            return SimpleNamespace(return_code=0, stdout=self.who.replace(" ", "\n"), stderr="")
        if INSTALLER in command:
            return SimpleNamespace(return_code=0, stdout='install: noise\n{"python": "3.12.3", "left_out": []}\n', stderr="")
        return await super().exec(command, **kwargs)


@pytest.mark.parametrize("who, owner, home", [
    ("0 0 own", None, None), ("1000 1000 own", "1000:1000", None), ("65534 65534 none", "65534:65534", CONTAINER_HOME)])
def test_only_the_installation_is_root_and_the_task_user_gets_what_the_server_writes(hooked, who, owner, home):
    build, steps = hooked
    agent, image = build(data_dir="/opt/bench-data"), Image(steps, who)
    agent.exec_as_root = lambda environment, command, **kwargs: environment.exec(command, user="root", **kwargs)
    asyncio.run(agent.install(image))
    assert image.folders[CONTAINER_SRC] >= {"server.py", "ouroboros"} and image.folders[CONTAINER_HELPERS] == {"devtools"}
    given = [command.partition("chown -R ")[2] for user, command, _env in image.commands if user == "root" and "chown" in command]
    folders = " ".join([CONTAINER_HELPERS, "/opt/bench-data", *([home] if home else [])])
    assert given == ([] if owner is None else [f"{owner} {folders} && chmod a+rwx /logs/agent"]), "the product stays root's"

    recorded = json.loads((agent.logs_dir / "source-provenance.json").read_text())
    assert recorded["copied_tree"]["sha256"] != recorded["agent_files"]["sha256"] and recorded["agent_files"]["files"] == len(source_copy.HELPERS)
    assert {"container_task_runner.py", "atif.py"} <= agent._own_files.keys()
    agent._own_files = {name: b"# as recorded: " + name.encode() for name in agent._own_files}  # what the checkout holds now is another matter

    image.commands.clear()
    metadata = _run(agent, image)
    assert {name: image.uploads[f"/logs/agent/{name}"] for name in ("container_task_runner.py", "atif.py")} == {
        name: f"# as recorded: {name}" for name in ("container_task_runner.py", "atif.py")}
    assert {user for user, _command, _env in image.commands} == {None}, "the agent phase never asks for root"
    assert [env.get("HOME") for _user, command, env in image.commands if command.endswith(" run")] == [home]
    assert (metadata["installation"]["python"], metadata["installation"].get("home")) == ("3.12.3", home)


def test_a_task_of_several_steps_is_refused_before_anything_enters_its_container(hooked, tmp_path):
    build, steps = hooked
    image = Image(steps, "0 0 own")
    image.environment_dir = tmp_path / "task" / "environment"
    image.environment_dir.mkdir(parents=True)
    manifest = image.environment_dir.with_name("task.toml")
    manifest.write_text('[agent]\ntimeout_sec = 60\n[[steps]]\nname = "one"\n[[steps]]\nname = "two"\n', encoding="utf-8")
    agent = build()
    agent.exec_as_root = lambda environment, command, **kwargs: environment.exec(command, user="root", **kwargs)
    with pytest.raises(harbor_agent.HealthcheckError, match="a single step"):
        asyncio.run(agent.install(image))
    assert not image.commands and not image.folders
    manifest.write_text("[agent]\ntimeout_sec = 60\n", encoding="utf-8")
    for beside in (image.environment_dir, None, object()):  # a stand-in for Harbor's environment can hold anything there
        image.environment_dir = beside
        image.folders.clear()
        asyncio.run(agent.install(image))
        assert CONTAINER_SRC in image.folders


@pytest.mark.skipif(not shutil.which("bash"), reason="the installer is a bash script")
def test_the_installer_names_the_projects_own_uv_and_packages_of_the_lock():
    script, root = source_copy.repo_root() / INSTALLER, source_copy.repo_root()
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text(encoding="utf-8")
    required = next(line for line in (root / "pyproject.toml").read_text(encoding="utf-8").splitlines() if line.startswith("required-version"))
    assert text.split("uv_version=", 1)[1].split()[0] == required.split('"')[1].removeprefix("==")
    locked = [line.split("==")[0] for line in (root / "requirements-runtime.lock").read_text(encoding="utf-8").splitlines() if "==" in line]
    optional = text.split("optional='^(", 1)[1].split(")", 1)[0].split("|")
    assert all(any(name.startswith(prefix) for name in locked) for prefix in optional)

    head = text[text.index("for name in"):text.index("source_dir=")]
    seen = subprocess.run(["bash", "-c", head + "env"], check=True, capture_output=True, text=True, env={
        "PATH": os.environ["PATH"], "PIP_INDEX_URL": "http://dead.invalid", "PYTHONPATH": "/app/lib", "UV_INDEX": "x", "KEPT": "1"})
    names = {line.split("=")[0] for line in seen.stdout.splitlines()}
    assert "KEPT" in names and names & {"PIP_INDEX_URL", "PYTHONPATH", "UV_INDEX", "PIP_CONFIG_FILE"} == {"PIP_CONFIG_FILE"}


def test_the_installer_requires_both_pidfd_operations_for_a_safe_stop():
    """Miniforge ships a recent Python and SQLite, but neither operation the runner uses to stop its own processes."""
    script = (source_copy.repo_root() / INSTALLER).read_text(encoding="utf-8")
    heredoc = script.split("usable_python() {", 1)[1].split("<<'PY'", 1)[1]
    probe = heredoc.partition("\n")[2].partition("\nPY\n")[0]
    ready = """
import ensurepip, os, signal, sqlite3, sys, venv
sys.version_info = (3, 12, 7)
sqlite3.sqlite_version_info = (3, 47, 0)
os.pidfd_open = lambda pid: os.open(os.devnull, os.O_RDONLY)
signal.pidfd_send_signal = lambda fd, sig: None
"""
    for missing in ("", "os.pidfd_open", "signal.pidfd_send_signal"):
        setup = ready + (f"del {missing}\n" if missing else "")
        result = subprocess.run([sys.executable, "-I", "-c", setup + probe], capture_output=True, text=True)
        assert (result.returncode == 0) == (not missing), (missing, result.stderr)


def test_the_server_ignores_the_images_python_variables_and_leaves_them_to_the_agents_commands(tmp_path, monkeypatch):
    agent, commands = _build(tmp_path), []
    monkeypatch.setattr(agent, "_observe_server", lambda *_args: asyncio.sleep(0))

    class Shell(Container):
        async def exec(self, command="", **_kwargs):
            commands.append(command)
            return SimpleNamespace(return_code=0, stdout="", stderr="")

    asyncio.run(agent._start_server(Shell([]), {"OUROBOROS_MODEL": MODEL}))
    [command] = commands
    assert f"{harbor_agent.CONTAINER_PYTHON} -E -u server.py" in command and "PYTHONPATH" not in command


def test_the_trajectory_builder_runs_alone_beside_the_logs(tmp_path):
    logs = tmp_path / "logs" / "agent"
    (logs / "ouroboros-data" / "logs").mkdir(parents=True)
    (logs / "instruction.txt").write_text("Fix the bug.", encoding="utf-8")
    builder = shutil.copy(source_copy.repo_root() / "devtools/benchmarks/harbor_agent/atif.py", logs)
    subprocess.run([sys.executable, "-I", builder, str(logs), "--source-dir", str(source_copy.repo_root())], check=True)
    assert json.loads((logs / "trajectory.json").read_text(encoding="utf-8"))["steps"][0]["message"] == "Fix the bug."


# --- in the container --------------------------------------------------------------------------------------------

def _git(folder: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, text=True).stdout.strip()


def _tree(folder: pathlib.Path) -> set[str]:
    return {str(path.relative_to(folder)) for path in folder.rglob("*")}


def test_an_existing_workspace_is_used_as_it_is(tmp_path, monkeypatch):
    plain, repo = tmp_path / "plain", tmp_path / "repo"
    (repo / "sub").mkdir(parents=True), plain.mkdir()
    _git(repo, "init", "-q")
    before = _tree(tmp_path)
    assert runner.choose_workspace([str(plain)], "leave")["git"] is False
    inside = runner.choose_workspace([str(tmp_path / "absent"), str(repo / "sub")], "leave")
    assert (inside["dir"], inside["requested"], inside["git"]) == (str(repo), str(repo / "sub"), True)
    monkeypatch.chdir(plain)
    assert runner.choose_workspace([""], "leave")["dir"] == str(plain), "an empty name is the image's own folder"
    assert _tree(tmp_path) == before
    assert "none of the workspace folders exists" in runner.choose_workspace([str(tmp_path / "absent")], "leave")["error"]


def test_require_takes_only_a_folder_that_is_a_git_root(tmp_path):
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    assert "is no Git root" in runner.choose_workspace([str(repo)], "require")["error"]
    _git(repo, "init", "-q")
    assert runner.choose_workspace([str(repo)], "require")["dir"] == str(repo)
    assert f"its root is {repo}" in runner.choose_workspace([str(repo / "sub")], "require")["error"]


def test_init_makes_the_first_folder_a_git_root(tmp_path):
    answer = runner.choose_workspace([str(tmp_path / "app"), str(tmp_path / "workspace")], "init")
    assert answer["dir"] == str(tmp_path / "app") and _git(tmp_path / "app", "rev-parse", "--show-toplevel") == str(tmp_path / "app")
    (tmp_path / "app" / "sub").mkdir()
    assert "workspace git root is" in runner.choose_workspace([str(tmp_path / "app" / "sub")], "init")["error"]


@pytest.mark.parametrize("keep", ["", "OURO_TASK_SCOPE_", "OURO_LAUNCH_SCOPE_"])
@pytest.mark.skipif(not hasattr(os, "pidfd_open") or not pathlib.Path("/proc/self/stat").exists(), reason="Linux pidfds")
def test_stop_waits_for_the_server_and_forces_only_what_this_installation_left(tmp_path, monkeypatch, keep):
    """Real processes: a server, its detached child that ignores TERM, and one that another installation started.

    The stop sees a ``/proc`` that holds these three alone: it signals by what it finds there, and this machine may
    run other installations. A run that keeps services has a server that would end them on TERM, as the real one, and a
    child on Ouroboros's own interpreter with the mark of a command (its task's) or of a kept service (its launch's)."""
    mine, other = "OURO_INSTALL_SCOPE_" + "a" * 32, "OURO_INSTALL_SCOPE_" + "b" * 32
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "state" / "installation_scope.json").write_text(json.dumps({"marker": mine}), encoding="utf-8")
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    program, marks = (str(venv / "python"), {mine: "1", keep + "c" * 32: "1"}) if keep else (sys.executable, {mine: "1"})
    stubborn = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"
    server = textwrap.dedent(f"""
        import os, signal, subprocess, sys, time
        signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.3), {bool(keep)} and child.kill(), sys.exit(0)))
        child = subprocess.Popen([{program!r}, "-c", {stubborn!r}], start_new_session=True, stdout=subprocess.PIPE,
                                 env={{**os.environ, **{marks!r}}})
        child.stdout.readline()
        print(child.pid, flush=True)
        time.sleep(60)
    """)
    started = subprocess.Popen([str(venv / "python"), "-c", server], stdout=subprocess.PIPE, text=True)
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], env={**os.environ, other: "1"})
    threading.Thread(target=started.wait, daemon=True).start()  # reaps it, as the container's first process would
    try:
        child = int(started.stdout.readline())
        proc = tmp_path / "proc"
        proc.mkdir()
        for pid in (started.pid, child, stranger.pid):
            (proc / str(pid)).symlink_to(f"/proc/{pid}")
        monkeypatch.setattr(runner, "VENV_DIR", str(tmp_path / "venv"))
        monkeypatch.setattr(runner, "runner_stop_path", tmp_path / "stop")
        monkeypatch.setattr(runner, "server_pid_path", tmp_path / "pid")
        (tmp_path / "pid").write_text(str(started.pid), encoding="utf-8")
        data = str(tmp_path / "data")

        def targets(**options):
            return {row["pid"] for row in runner.stop_server(10, data, proc_dir=proc, dry_run=True, **options)["would_stop"]}

        planned = targets()
        print(f"stop dry run: own server and child {sorted(planned)}, leaving unrelated pid {stranger.pid}")
        assert planned == {started.pid, child} and targets(keep_services=True) == {started.pid}
        assert started.poll() is None and not (tmp_path / "stop").exists(), "naming the targets touches nothing"
        assert runner.stop_server(10, data, proc_dir=proc, keep_services=bool(keep)) == {"stopped": True, "forced": 1}
        assert (child in runner._processes(proc, b"")) == bool(keep) and stranger.poll() is None
        if keep:
            assert started.wait(5) == -signal.SIGKILL, "the server had no chance to end what the run keeps"
        else:
            assert started.poll() == 0, "the server ended by itself after TERM"
        assert runner.stop_server(10, data, proc_dir=proc) == {"stopped": True, "forced": int(bool(keep))}, "a full stop ends the rest"
    finally:
        for process in (started, stranger):
            process.kill()


def test_a_stop_that_keeps_services_ends_ouroboros_own_helper_module(tmp_path, monkeypatch):
    """The server starts ``-m ouroboros.maintenance`` with a launch mark of its own, as it starts an agent's service."""
    monkeypatch.setattr(runner, "VENV_DIR", "/venv")
    for pid, argv in {"101": ["server.py"], "102": ["-m", "ouroboros.maintenance", "--data-root", "/d"], "103": ["-m", "http.server"]}.items():
        folder = tmp_path / pid
        folder.mkdir()
        (folder / "stat").write_text(f"{pid} (python) S 1 " + "0 " * 17 + f"77{pid}", encoding="utf-8")
        (folder / "cmdline").write_bytes(b"\0".join(part.encode() for part in ("/venv/bin/python", *argv)) + b"\0")
        (folder / "environ").write_bytes(b"" if pid == "101" else b"OURO_LAUNCH_SCOPE_" + b"c" * 32 + b"=1\0")
    table = runner._processes(tmp_path, b"")
    assert runner._agent_processes(table, True) == {101: "77101", 102: "77102"}
    assert runner._agent_processes(table, False).keys() == {101, 102, 103}


# --- Harbor's side -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fields, expected", [
    ({"atif", "resume", "mcp_servers", "skills"}, {"atif": True, "mcp_servers": True, "skills": True}),  # 0.24
    ({"atif", "reasoning_effort", "native_web_tools", "mcp_servers", "skills", "mcp_http_headers"},
     dict.fromkeys(("atif", "reasoning_effort", "native_web_tools", "mcp_servers", "skills"), True)),  # 0.32
])
def test_capabilities_name_only_fields_the_installed_harbor_knows(monkeypatch, fields, expected):
    class AgentCapabilities(SimpleNamespace):
        model_fields = dict.fromkeys(fields)

        def __init__(self, **given):
            assert given.keys() <= fields, "Harbor forbids extra fields"
            super().__init__(**given)

    for name in ("harbor", "harbor.agents"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = types.ModuleType("harbor.agents.capabilities")
    module.AgentCapabilities = AgentCapabilities
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert vars(harbor_agent._declared_capabilities()) == expected
    monkeypatch.setitem(sys.modules, module.__name__, None)  # 0.18
    assert harbor_agent._declared_capabilities() is None


def test_a_restricted_phase_takes_the_agents_own_web_and_only_for_that_phase(tmp_path):
    agent = _build(tmp_path, disable_agent_web=False)
    asyncio.run(agent.set_web_tools_disabled(True, None))
    assert agent.disable_agent_web and "web_search" in agent._disabled_tools()
    asyncio.run(agent.set_web_tools_disabled(False, None))
    assert not agent.disable_agent_web
    closed = _build(tmp_path)
    asyncio.run(closed.set_web_tools_disabled(False, None))
    assert closed.disable_agent_web, "Harbor never opens what the run closed"


def test_installed_harbor_accepts_the_effort_kwarg_and_refuses_a_typing_error(monkeypatch):
    """#3664, against whichever Harbor is installed; no key, no container, no network."""
    pytest.importorskip("harbor")
    factory = pytest.importorskip("harbor.agents.factory").AgentFactory
    if not hasattr(factory, "run_preflight"):
        pytest.skip("this Harbor has no preflight")
    from harbor.models.trial.config import AgentConfig

    path = "devtools.benchmarks.terminal_bench.harbor_installed_agent:OuroborosTerminalBenchAgent"
    factory.run_preflight(AgentConfig(import_path=path, model_name="openai/m", kwargs={"reasoning_effort": "low"}))
    with pytest.raises(ValueError, match="Unknown agent kwarg: reasoning_efort"):
        factory.run_preflight(AgentConfig(import_path=path, model_name="openai/m", kwargs={"reasoning_efort": "low"}))


def test_main_endpoint_and_key_are_what_harbor_opens_and_masks(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(harbor_agent, "ResolvedModelConnection", lambda **given: seen.update(given) or SimpleNamespace(**given))
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-key")
    agent = _build(tmp_path)
    assert agent.model_connection.inferred_base_url == "https://api.openai.com/v1"
    assert seen == {"provider": "openai", "api_key": "synthetic-key", "inferred_base_url": "https://api.openai.com/v1"}
    assert agent.model_endpoints() == (ModelEndpoint("openai", "https://api.openai.com/v1"),)
    monkeypatch.delenv("OPENAI_API_KEY")
    assert vars(agent.model_connection) == {}, "an unknown address opens nothing"
