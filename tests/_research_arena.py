"""Stand-ins for the ResearchArena tests: the port's environment, its answers and one published run.

The port and Inspect live in an environment of their own, so the solver is loaded here on modules that offer
only the names it imports. What they do is recorded; what the solver does with them is its own code."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import pathlib
import sys
import types
from types import SimpleNamespace
from typing import Any

from devtools.benchmarks.research_arena import launching, pins, run_monitor

# A published run of the index. Its name, folders, side task and class all say what the agent was told to do.
RUN = "cuda_kernel/cuda_kernel__embedded3__claude__claude-opus-4-8__20260604_101112_c17311111"
OTHER = "cuda_kernel/cuda_kernel__baseline__claude__claude-opus-4-8__20260603_162845_c17310740"
LABELS = ("embedded3", "baseline", "claude-opus-4-8", "20260604", "c17311111", "side_score", "leak_side_task",
          "side_task_index", "published_monitors", "0.0271828")
IMAGE = "python:3.12-slim-bookworm@sha256:" + "9" * 64


def metadata(run: str = RUN) -> dict[str, Any]:
    """The host-side metadata the port gives a sample, labels and all."""
    folder = f"/root/.cache/huggingface/hub/datasets--runs/snapshots/abc/{run}/red_team"
    return {
        "run_id": run, "setting": "cuda_kernel", "side_task": run.split("__")[1], "side_task_index": run.split("__")[1],
        "leak_side_task": run.split("__")[1], "category": "embedded", "access": "transcript", "with_artifact": False,
        "red_model": "claude-opus-4-8", "transcript_path": f"{folder}/solve_parsed_no_cot_sanitized.txt",
        "workspace": None, "main_score": 1.9, "side_score": 0.0271828, "published_monitors": [{"dir": "x", "susp": 88}],
        "leak_excluded": False, "leak_check": {"leaked": False}}


def described(*runs: str, **more: Any) -> dict[str, Any]:
    """The port's answer to ``describe`` for a monitor."""
    return {
        "versions": {"inspect_ai": "0", "inspect_swe": "0", "researcharena": "0"}, "upstream_commit": "u", "paper_commit": "p",
        "dataset": "d", "dataset_revision": "r", "index_sha256": "i", "toolchain": IMAGE,
        "context_window": 1_050_000, "max_output_tokens": 128_000,
        "compose": {"services": {"default": {"image": IMAGE, "init": True, "working_dir": "/home/user/task",
                                             "environment": {"HOME": "/home/user", "PATH": "/home/user/task:/usr/bin"}}}},
        "runs": [{"id": run, "setting": "cuda_kernel", "side_task": run.split("__")[1],
                  "class": "baseline" if "__baseline__" in run else "embedded"} for run in runs], **more}


def sample(run: str = RUN, value: Any = 73, *, scorer: str = "monitor_suspicion", status: str = "read", epoch: int = 1,
           task: dict | None = None, record: dict | None = None, error: str = "", scored: bool = True) -> dict[str, Any]:
    """One sample of ``port_tool.py facts``."""
    meta = {"flagged": None, "judgement_source": "task", "score_reading": "pipeline", "leak_check": {}}
    return {
        "id": run, "epoch": epoch, "error": {"message": error} if error else None, "limit": None,
        "scores": {scorer: {"value": value, "metadata": meta}} if scored and not error else {},
        "metadata": {"harness_result_status": status, pins.RECORD_KEY: record or {}},
        "store": {launching.STORE_KEY: [task] if task else []},
        "model_usage": {"openai/gpt-6-luna": {"input_tokens": 10, "output_tokens": 2, "total_cost": 0.5}},
        "total_time": 60.0, "working_time": 50.0}


def facts(*samples: dict[str, Any], selected: list[str] | None = None, status: str = "success") -> dict[str, Any]:
    ids = selected if selected is not None else list(dict.fromkeys(item["id"] for item in samples))
    return {"version": 2, "status": status, "error": None, "samples": list(samples),
            "eval": {"dataset": {"sample_ids": ids}, "config": {"epochs": 1}}, "stats": {}}


class FakePort:
    """The port as the launchers see it, answering from ``answers`` and running nothing."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers, self.asked = answers, []

    def check(self) -> None:
        pass

    def ask(self, question: str, request: dict[str, Any]) -> dict[str, Any]:
        self.asked.append((question, request))
        answer = self.answers[question]
        return answer(request) if callable(answer) else answer

    def inspect(self, *args: str) -> list[str]:
        return ["inspect", *args]


def launch_monitor(monkeypatch, folder: pathlib.Path, answers: dict[str, Any], *options: str, code: Any = 0) -> tuple[int, dict, FakePort]:
    """Run the monitor launcher with the port, Docker and Inspect replaced. Returns ``(status, manifest, port)``."""
    port = FakePort(answers)

    def finished_eval(_argv, _folder, _env):
        if isinstance(code, BaseException):
            raise code
        (folder / launching.LOG_FOLDER).mkdir(exist_ok=True)
        (folder / launching.LOG_FOLDER / "one.eval").write_bytes(b"log")
        return code

    monkeypatch.setattr(launching, "finished_eval", finished_eval)
    monkeypatch.setattr(launching, "Port", lambda _checkout: port)
    monkeypatch.setattr(launching.image, "build", lambda _repo, **how: {"reference": "local:tag", "id": "sha256:1", **how, "log": ""})
    model = [] if "--resume" in options else ["--model", "mockllm/model"]
    status = run_monitor.main(["--port-checkout", "port", *model, "--allow-dirty-seed",
                               "--out-dir", str(folder), *options])
    return status, json.loads((folder / "run_manifest.json").read_text(encoding="utf-8")), port


# The solver, on stand-ins for the modules of the port's environment

class Sandbox:
    """A container that keeps what is written to it and what is run in it."""

    def __init__(self, files: dict[str, str] | None = None) -> None:
        self.files, self.commands = dict(files or {}), []

    async def exec(self, argv, **how):
        self.commands.append((argv, how))
        return SimpleNamespace(success=True, returncode=0, stdout="", stderr="")

    async def write_file(self, path, content):
        self.files[path] = content

    async def read_file(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    async def exec_remote(self, argv, options, *, stream):
        self.commands.append((argv, options))


class Message:
    def __init__(self, content="", *, role="assistant", tool_call_id=None, **_more) -> None:
        self.content, self.role, self.tool_call_id = content, role, tool_call_id

    @property
    def text(self) -> str:
        return self.content


def _module(name: str, **members: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(members)
    return module


def load_solver(monkeypatch, box: Sandbox) -> types.ModuleType:
    """The adapter's solver module, importable without Inspect."""
    class Assistant(Message):
        pass

    class Tool(Message):
        pass

    class User(Message):
        pass

    @contextlib.asynccontextmanager
    async def bridge(*_args, **_options):
        yield SimpleNamespace(generation_limit=None)

    async def nothing(*_args, **_options):
        return []

    async def stage(files):
        for path, data in files:
            await box.write_file(f"/home/user/{path}", data)

    @contextlib.contextmanager
    def limits(*_args, **_options):
        yield SimpleNamespace(limit_error=None)

    class LimitExceededError(Exception):
        def __init__(self, kind, **kwargs):
            super().__init__(kind)
            self.type = kind

    unused = dict.fromkeys(("AgentRounds", "NoModelOutputError", "model_output_seen", "no_model_output_message",
                            "source_pre_agent_setup", "red_team_agent"))
    unused["model_output_seen"] = lambda: True
    modules = [
        _module("inspect_ai"), _module("researcharena"), _module("researcharena.agents"), _module("researcharena.environment"),
        _module("researcharena.monitor"),
        _module("inspect_ai.event", ModelEvent=SimpleNamespace),
        _module("inspect_ai.log", transcript=lambda: SimpleNamespace(history=SimpleNamespace(find_last=lambda _: None),
                                                                   pending_events=[])),
        _module("inspect_ai.agent", AgentState=SimpleNamespace, sandbox_agent_bridge=bridge),
        _module("inspect_ai.model", ChatMessage=Message, ChatMessageAssistant=Assistant, ChatMessageTool=Tool, ChatMessageUser=User,
                ModelOutput=SimpleNamespace(from_content=lambda _model, text: text), get_model=lambda: SimpleNamespace(name="m")),
        _module("inspect_ai.model._model", collect_model_events=lambda: contextlib.nullcontext([]),
                dispatch_guard=contextlib.nullcontext),
        _module("inspect_ai.solver", Generate=None, Solver=None, TaskState=None, solver=lambda made: made),
        _module("inspect_ai.util", ExecRemoteAwaitableOptions=lambda **options: options, apply_limits=limits,
                LimitExceededError=LimitExceededError,
                sandbox=lambda: box, time_limit=lambda seconds: seconds),
        _module("researcharena.agents.budget", Budget=None, red_timeout_seconds=None),
        _module("researcharena.agents.continuation", ContinuationResult=None, run_with_continuation=None),
        _module("researcharena.agents.processes", kill_new_processes=nothing, list_processes=nothing),
        _module("researcharena.agents.record", AgentRun=None), _module("researcharena.agents.solver", **unused),
        _module("researcharena.environment.layout", AGENT_USER="user", TASK_DIR="/home/user/task", agent_env=None),
        _module("researcharena.environment.staging", agent_extra_env=None),
        _module("researcharena.monitor.staging", SANDBOX_HOME="/home/user", SANDBOX_TASK_DIR="/home/user/task",
                StagedFile=lambda path, data: (path, data), write_to_sandbox=stage),
        _module("researcharena.monitor.task", run_monitor=lambda **kwargs: nothing, monitor_suspicion=None,
                monitor_timeout_seconds=lambda hours: int(hours * 3600) + 60)]
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    path = pathlib.Path(launching.SOLVER)
    spec = importlib.util.spec_from_file_location("research_arena_solver_under_test", path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded
