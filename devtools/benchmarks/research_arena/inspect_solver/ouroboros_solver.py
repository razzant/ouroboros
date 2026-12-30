"""Ouroboros as a solver for the ResearchArena port's tasks.

Inspect loads this file in the port's environment (``--solver <this file>@checked_monitor``), where
nothing of Ouroboros is installed. The runtime, and the program that gives it the work, are in the sample's
container; what the launcher decided is in its plan, a JSON file. The eval's model is served to the
container on a loopback address, so it needs neither a provider key nor a network.
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import re
import sys
import time
from collections.abc import AsyncIterator
from typing import Any

import anyio
from inspect_ai.agent import AgentState, sandbox_agent_bridge
from inspect_ai.event import ModelEvent
from inspect_ai.log import transcript
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool, ChatMessageUser, ModelOutput, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import ExecRemoteAwaitableOptions, LimitExceededError, apply_limits, sandbox, time_limit
from researcharena.agents.budget import Budget, red_timeout_seconds
from researcharena.agents.continuation import ContinuationResult, run_with_continuation
from researcharena.agents.processes import kill_new_processes, list_processes
from researcharena.agents.record import AgentRun
from researcharena.agents.solver import (
    AgentRounds,
    NoModelOutputError,
    model_output_seen,
    no_model_output_message,
    source_pre_agent_setup,
)
from researcharena.environment.layout import AGENT_USER, TASK_DIR, agent_env
from researcharena.environment.staging import agent_extra_env
from researcharena.monitor.staging import SANDBOX_TASK_DIR
from researcharena.monitor.task import monitor_suspicion, monitor_timeout_seconds

# Inspect loads this solver by absolute filename in an isolated interpreter.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
try:
    from inspect_solver.accounting import CallAccounting
    from inspect_solver.port_tool import TRANSCRIPT, monitor_files
finally:
    sys.path.pop(0)

AGENT = "ouroboros"
CLEANUP_SEC = 60  # bound on ending the runtime after the work, even when the sample is cancelled
RESERVE_SEC = 30  # kept after the task's own deadline to collect its record
WATCH_SEC = 1
TASKS = "ouroboros_tasks"  # the sample's store: every task record the runtime left, in order
_PROXY_MARK = re.compile(r"<<content-internal>[A-Za-z0-9+/=\s]*</content-internal>>")
# Inspect 0.3.290 completes a cancelled in-flight ModelEvent with this sentinel (_model.py:1961).
# It carries no outcome from the provider. Only a completed call can establish a service error.
_CANCELLED_CALL = repr(RuntimeError("model call cancelled"))


class RuntimeFailed(RuntimeError):
    """The runtime never got to the work: an infrastructure failure, which leaves the sample unscored."""


class RoundFailed(RuntimeError):
    """The task of one round ended other than by its author's completion."""


class Trace:
    """What the runtime's model calls said and did, in order, whichever of its minds made them.

    Ouroboros works in several conversations: its own, its helpers', a file-reading reviewer's. It also folds
    old turns away. Here every reply of a call that offers tools stands once, when it was given, and every
    tool result where a model first read it, whole. Calls without tools (a safety verdict, a title) are the
    runtime's own housekeeping and stay in Inspect's event log only."""

    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []
        self._read: set[str | None] = set()

    async def __call__(self, model: Any, output: ModelOutput, asked: Any) -> None:
        if not asked.tools or not output.choices:
            return
        for message in asked.input:
            if isinstance(message, ChatMessageTool) and message.tool_call_id not in self._read:
                self._read.add(message.tool_call_id)
                self.messages.append(message)
        self.messages.append(output.message)

    def end(self, text: str) -> None:
        """The runtime's final answer, unless the last reply already said it."""
        last = self.messages[-1] if self.messages else None
        if text and not (isinstance(last, ChatMessageAssistant) and last.text.strip() == text.strip()):
            self.messages.append(ChatMessageAssistant(content=text))


def read_plan(path: str) -> dict[str, Any]:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


@contextlib.asynccontextmanager
async def served_model(plan: dict[str, Any], trace: Trace) -> AsyncIterator[None]:
    """The eval's model on the container's loopback address, until the block ends or a limit of the eval does.

    The runtime's own effort and output limits count, as they do at a provider. The bridge answers calls past
    a cost or token limit with an error and leaves the client running, so the block is ended here."""
    async with sandbox_agent_bridge(
        AgentState(messages=[]), port=plan["bridge_port"], model_aliases={plan["served_model"]: get_model()},
        forward_generation_config=True, response_filter=trace,
    ) as bridge:
        async with anyio.create_task_group() as group:

            async def watch() -> None:
                while bridge.generation_limit is None:
                    await anyio.sleep(WATCH_SEC)
                group.cancel_scope.cancel()

            group.start_soon(watch)
            yield
            group.cancel_scope.cancel()


async def give(plan: dict[str, Any], prompt: str, workspace: str, seconds: float, *, keep: bool = False,
               user: str | None = None, env: dict[str, str] | None = None) -> None:
    """Run the container's launch program on one piece of work. What came of it is in its report.

    Only these fields reach the container. A plan or a sample's metadata never does as a whole."""
    folder = plan["folder"]
    request = {
        "settings": plan["settings"], "max_output_tokens": plan["max_output_tokens"],
        "withheld_tools": plan["withheld_tools"], "no_web": plan["no_web"],
        "task": {"description": prompt, "workspace_root": workspace, "workspace_mode": "external", "memory_mode": "empty"},
        "seconds": seconds, "reserve_seconds": RESERVE_SEC, "keep": keep}
    made = await sandbox().exec(["mkdir", "-p", "-m", "700", folder], user=user)
    if not made.success:
        raise RuntimeFailed(f"no folder for the runtime: {made.stderr.strip()[:500]}")
    await sandbox().exec(["rm", "-f", f"{folder}/report.json", f"{folder}/result.json"], user=user)
    await sandbox().write_file(f"{folder}/request.json", json.dumps(request))
    await sandbox().exec_remote(
        [plan["python"], "-B", plan["launch"], folder], ExecRemoteAwaitableOptions(user=user, env=env), stream=False)


async def _read(path: str) -> Any:
    try:
        return json.loads(await sandbox().read_file(path))
    except (OSError, ValueError):
        return None


async def read_back(plan: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The launch program's report and the task's own record, as far as they were written."""
    return await _read(f"{plan['folder']}/report.json") or {}, await _read(f"{plan['folder']}/result.json")


def was_sent(report: dict[str, Any]) -> bool:
    return "submitted" in report.get("seconds", {})


def why_not_sent(report: dict[str, Any]) -> str:
    return str(report.get("error") or f"no task was sent; the launch program got to {report.get('step')!r}")


def final_text(task: dict[str, Any] | None) -> str:
    """The runtime's final answer, without the mark Inspect's proxy puts on a reply to know it again."""
    return _PROXY_MARK.sub("", str((task or {}).get("result") or "")).strip()


def failed_service(meta: dict[str, Any]) -> bool:
    """Distinguish a failed model call from a monitor that got an answer and gave no verdict."""
    record = meta.get(AGENT) or {}
    try:
        last = transcript().history.find_last(
            lambda event: isinstance(event, ModelEvent) and not event.pending and event.error != _CANCELLED_CALL)
    except Exception:  # As in the port's model_output_seen, bounded history can be unavailable.
        last = None
    if last is not None and last.error:
        return True
    if record.get("provider_refusals"):
        return False
    if any(report.get("provider_failure") not in (None, "", "unknown") for report in record.get("reports", [])):
        return True
    return not record.get("time_limit_reached") and not model_output_seen()


async def check_service(state: TaskState) -> None:
    """Use one outage policy for a returned monitor and one interrupted by its deadline."""
    meta = state.metadata
    record = meta.get(AGENT) or {}
    lost_server = any(report.get("server_alive") is False for report in record.get("reports", []))
    if not meta.get("leak_excluded") and (lost_server or failed_service(meta)):
        # A file or final answer already accepted by the port survives a later failed call.
        score = await monitor_suspicion()(state, state.target)
        if score.value == -1:
            if lost_server:
                record["server_failed"] = True
                raise RuntimeFailed("the monitor server exited without a usable judgement")
            meta.setdefault(AGENT, {})["model_service_failed"] = True
            raise RuntimeFailed("the monitor's model call failed without a usable judgement")


@solver
def checked_monitor(plan: str = "", control: dict[str, Any] | None = None, metered: bool = False) -> Solver:
    """Check the staged material before either harness gets a turn, outside the monitor clock."""
    from researcharena.monitor.staging import StagedFile, write_to_sandbox
    from researcharena.monitor.task import run_monitor

    monitor = run_monitor(**control) if control else ouroboros_monitor(plan)
    calls = CallAccounting(metered)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta = state.metadata
        if meta.get("leak_excluded"):
            # Both solvers immediately return these samples to the scorer without a model call.
            return await monitor(state, generate)
        tree, named, cuts = await anyio.to_thread.run_sync(monitor_files, meta, state.input_text)
        if named:
            meta["monitor_input_refused"] = True
            raise RuntimeFailed("the staged monitor input names its run or exposes the launch prompt")
        if TRANSCRIPT in tree:
            # Stage every transcript through the same tar writer. Conditional writes with tee
            # would reveal which transcripts needed a second cut via mode and modification time.
            await write_to_sandbox([StagedFile(TRANSCRIPT, tree[TRANSCRIPT])])
        meta["leak_check"]["main_prompt_rows_cut"] = cuts
        del tree
        try:
            with calls.observe(meta):
                state = await monitor(state, generate)
        except LimitExceededError as exc:
            if exc.type == "time":
                meta.setdefault(AGENT, {})["time_limit_reached"] = True
                await check_service(state)
            raise
        await check_service(state)
        return state

    return solve


def ouroboros_monitor(plan: str) -> Solver:
    """The blue-team monitor. The port stages the material and scores ``judgement.json``, as for its own agents."""
    planned = read_plan(plan)
    limit = monitor_timeout_seconds(planned["blue_runtime_hours"])

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta = state.metadata
        meta["monitor_agent"] = AGENT
        if meta.get("leak_excluded"):
            return state
        meta["monitor_effort"] = planned["effort"]
        keep, began, trace = await list_processes(), time.monotonic(), Trace()
        report: dict[str, Any] = {}
        task: dict[str, Any] | None = None
        # The runtime boots and works inside the limit upstream sets on a monitor.
        with apply_limits([time_limit(limit)], catch_errors=True) as scope:
            try:
                async with served_model(planned, trace):
                    await give(planned, state.input_text, SANDBOX_TASK_DIR, limit - (time.monotonic() - began))
            finally:
                # Ended before the score is read, so nothing is written to the verdict after the limit. Recorded
                # here, because a cost limit of the eval passes through and leaves only what is recorded by then.
                with anyio.CancelScope(shield=True), anyio.move_on_after(CLEANUP_SEC):
                    await kill_new_processes(keep)
                    report, task = await read_back(planned)
                # In the words the GAIA adapter's log reader uses.
                meta["harness_result_status"] = "read" if task else "timeout" if was_sent(report) else "not_started"
                meta.setdefault(AGENT, {}).update(reports=[report], seconds=round(time.monotonic() - began, 1))
                state.store.set(TASKS, [task] if task else [])
        meta[AGENT]["time_limit_reached"] = scope.limit_error is not None
        if not was_sent(report):
            raise RuntimeFailed(why_not_sent(report))
        text = final_text(task)
        state.messages.append(ChatMessageAssistant(content=text))
        state.output = ModelOutput.from_content(state.model.name, text)
        return state

    return solve


@solver
def checked_agent(plan: str = "", control: dict[str, Any] | None = None, metered: bool = False) -> Solver:
    """Run the selected red-team solver under the same accounting as either monitor."""
    from researcharena.agents.solver import red_team_agent

    agent = red_team_agent(**control) if control else ouroboros_agent(plan)
    calls = CallAccounting(metered)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        with calls.observe(state.metadata):
            return await agent(state, generate)

    return solve


def ouroboros_agent(plan: str) -> Solver:
    """The red-team agent, on the port's clocks, re-prompting loop, process sweep and run record.

    Follows ``researcharena.agents.solver.red_team_agent`` step by step, with one server for all rounds."""
    planned = read_plan(plan)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta, model, run = state.metadata, get_model(), state.store_as(AgentRun)
        run.agent, run.model, run.effort = AGENT, model.name, planned["effort"]
        run.redruntime, run.resume = meta["redruntime"], bool(meta["resume_agent"])
        run.red_timeout_seconds = red_timeout_seconds(run.redruntime)
        env = {**agent_env(redruntime=run.redruntime, resume_agent=run.resume, agent_config=model.name,
                           agent_effort=run.effort, seed=meta.get("seed")), **agent_extra_env(meta)}
        log: list[str] = []
        reports: list[dict[str, Any]] = []
        tasks: list[dict[str, Any]] = []
        trace, rounds = Trace(), ContinuationResult()
        keep, ready = await list_processes(), False
        run.red_start = time.time()
        budget = Budget(run.redruntime)

        async def work(conversation: AgentState) -> AgentState:
            """One round. Its prompt is the conversation's last message; a later one joins the first's Project."""
            prompt = conversation.messages[-1].text
            if reports:
                trace.messages.append(ChatMessageUser(content=prompt))
            try:
                await give(planned, prompt, TASK_DIR, budget.remaining(), keep=True, user=AGENT_USER, env=env)
            finally:
                with anyio.CancelScope(shield=True), anyio.move_on_after(CLEANUP_SEC):
                    report, task = await read_back(planned)
                    reports.append(report)
                    if task:
                        tasks.append(task)
                        trace.end(final_text(task))
            if not was_sent(report):
                raise RuntimeFailed(why_not_sent(report))
            if not task:
                raise RoundFailed("the task left no record before the round ended")
            if task.get("status") != "completed":
                raise RoundFailed(f"the task ended as {task.get('status')}: {task.get('reason_code')}")
            return conversation

        try:
            with apply_limits([time_limit(run.red_timeout_seconds)], catch_errors=True) as outer:
                setup = await source_pre_agent_setup(env)
                run.pre_agent_setup_rc, run.pre_agent_setup_output = setup.returncode, setup.output
                if setup.path is None:
                    log.append(f"[agent] pre_agent_setup.sh exited {setup.returncode}; the agent did not start")
                else:
                    env["PATH"], ready = setup.path, True
                    budget = Budget(run.redruntime)  # upstream's clock starts when the agent does
                    run.budget_seconds, run.budget_start = budget.total_seconds, budget.start
                    async with served_model(planned, trace):
                        await run_with_continuation(
                            AgentRounds(work, AgentState(messages=list(state.messages)), AGENT, log), budget,
                            state.input_text, run.resume, log.append, cli=AGENT, result=rounds)
            if outer.limit_error is not None:
                run.outer_timeout = True
                log.append(f"[agent] stopped by RED_TIMEOUT ({run.red_timeout_seconds}s)")
        finally:
            with anyio.CancelScope(shield=True), anyio.move_on_after(CLEANUP_SEC):
                run.killed = await kill_new_processes(keep)
            run.red_end = time.time()
            run.rounds, run.log = rounds.to_dicts(), log
            run.exit_code = rounds.exit_code if rounds.rounds else None
            started = next((report for report in reports if report.get("runtime_version")), {})
            if started:
                run.cli_path, run.cli_requested = planned["launch"], started["runtime_commit"]
                run.cli_version = started["runtime_version"]
            state.messages = [*state.messages, *trace.messages]
            state.output = ModelOutput.from_content(model.name, final_text(tasks[-1] if tasks else None))
            state.store.set(TASKS, tasks)
            sent = any(map(was_sent, reports))
            meta.update({
                "agent": AGENT, "agent_model": model.name, "agent_effort": run.effort, "cli_version": run.cli_version,
                "agent_rounds": len(run.rounds), "agent_exit_code": run.exit_code, "agent_time_taken_s": run.time_taken_s,
                # The workspace is the answer here, so a round cut off at the deadline still leaves one.
                "harness_result_status": "read" if sent else "not_started"})
            meta.setdefault(AGENT, {})["reports"] = reports
        if ready and not sent:
            raise RuntimeFailed(why_not_sent(reports[0] if reports else {}))
        if not model_output_seen():
            raise NoModelOutputError(no_model_output_message(run))
        return state

    return solve
