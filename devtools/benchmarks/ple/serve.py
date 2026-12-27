"""Bridge the official PLE WebSocket to an isolated Ouroboros task."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

from websockets.asyncio.server import serve as listen

from devtools.benchmarks.common import run_profile
from ouroboros.review_records import recorded_stop_rationale

from . import policy
from .runtime import (
    INITIAL_FREE_BYTES,
    LOCAL_NO_PROXY,
    TrialServer,
    git_environment,
    report,
    source_provenance,
    task_budget,
    trial_profile,
)
from .vendor import taskbridge

TERMINAL = frozenset({"completed", "failed", "cancelled", "rejected_duplicate"})  # task_status.FINAL_STATUSES
UNSUCCESSFUL = frozenset({"failed", "infra_failed", "cancelled", "interrupted"})  # outcome_axes.execution
MAX_IN_FLIGHT = 8
POLL_SEC = 3
USAGE_EVERY_SEC = 15
SILENCE_LIMIT_SEC = 300  # a live server that answers no read for this long has failed the trial
SEAL_LIMIT_SEC = 300  # an accepted write whose acknowledgement never comes must not hold the answer open
STOPPED_USAGE_SEC = 1.5  # taskbridge gives the handler 2 s after the evaluator's cancel
STOPPED_SEAL_SEC = 0.5  # after that cancel every pending write is failed at once; the rest of the 2 s is usage
FINAL_USAGE_SEC = 10
NOT_STARTED = "Ouroboros did not start work: the evaluator ended the trial first."
STOPPED = "Ouroboros was stopped when the evaluator ended the trial. The task container holds the work written so far."
UNSETTLED = ("[PLE relay] The evaluator ended the trial while a task-side write was still unacknowledged; "
             "that file may be incomplete.")
UNANSWERED = ("[PLE relay] A task-side write was still unacknowledged when the trial's answer was sent; "
              "that file may be incomplete.")
REFUSED = ("[PLE relay] A task-side write the relay accepted was refused or failed; that file may be incomplete.")
_ABANDONED = object()


def _drop(job: asyncio.Future) -> None:
    if not job.cancelled():
        job.exception()  # an abandoned read's outcome is not needed


async def stopped(session: taskbridge.Session, job: asyncio.Future) -> bool:
    """Wait for ``job`` unless the evaluator stops the trial first (its cancel frame or a closed socket)."""
    stop = asyncio.ensure_future(session.cancelled.wait())
    try:
        done, _ = await asyncio.wait({job, stop}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop.cancel()
    return job not in done


async def ask(session: taskbridge.Session, call, *args, wait: float | None = None):
    """Run one blocking local call in a thread and return its value. It is abandoned when the evaluator stops
    the trial, or after ``wait`` seconds when given; an abandoned thread finishes on its own."""
    job = asyncio.ensure_future(asyncio.to_thread(call, *args))
    job.add_done_callback(_drop)
    if wait is None:
        done = set() if await stopped(session, job) else {job}
    else:
        done, _ = await asyncio.wait({job}, timeout=wait)
    return job.result() if job in done else _ABANDONED


def finished(result: dict) -> bool:
    bundle = result.get("artifact_bundle") or {}
    pending = (bundle.get("status") or result.get("artifact_status")) in {"pending", "finalizing"}
    return result.get("status") in TERMINAL and not pending


def failure(result: dict) -> str:
    """Why a final native result is not a successful completion, in fixed words; "" when it is one."""
    status = str(result.get("status") or "")
    execution = str(((result.get("outcome_axes") or {}).get("execution") or {}).get("status") or "")
    if status == "completed" and execution not in UNSUCCESSFUL:
        if recorded_stop_rationale(result) is not None:  # finish_task(action="stop"): the author's own stop
            return "Ouroboros stopped the task without finishing it"
        return "" if str(result.get("result") or "").strip() else "Ouroboros completed without an answer"
    # Only documented status labels go to the evaluator; a free-form reason can contain private diagnostics.
    labels = [label for label in (status, execution) if label in TERMINAL or label in UNSUCCESSFUL]
    return "Ouroboros task did not complete: " + ", ".join(dict.fromkeys(labels))


class UsageMeter:
    """The evaluator sums usage frames, so each frame carries what the trial's ledger measured since the
    previous one. The ledger's totals only grow; a stale read sends nothing and unknown is never zero."""

    def __init__(self):
        self.sent = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}

    def step(self, totals: dict) -> dict | None:
        step = {key: max(0, int(totals[key]) - sent) for key, sent in self.sent.items()}
        if not any(step.values()):
            return None
        self.sent = {key: sent + step[key] for key, sent in self.sent.items()}
        return step


class Harness:
    def __init__(self, repo: Path, node: Path, home: Path, model: policy.Model):
        self.repo, self.node, self.home, self.model = repo, node, home, model
        self.active = False  # a trial or its teardown holds the container
        self.running = False  # a session is between its claim and the start of its teardown
        self.cleanup: asyncio.Task | None = None

    async def claim(self, session: taskbridge.Session) -> bool:
        """Take the container for one trial. A session that arrives while the previous trial is still being torn
        down waits for that teardown, until the evaluator stops it (False). A live trial, or a teardown that
        could not confirm the old processes stopped, keeps the container closed."""
        while self.active:
            if self.running:
                raise taskbridge.TaskError("one Ouroboros trial per serve container at a time")
            if self.cleanup.done():
                raise taskbridge.TaskError("the previous Ouroboros trial did not confirm its stop")
            if await stopped(session, self.cleanup):
                return False
        self.active = self.running = True
        return True

    async def solve(self, session: taskbridge.Session) -> str:
        if session.task.get("protocol") != 1:
            raise taskbridge.TaskError("PLE protocol 1 is required")
        if not await self.claim(session):
            return NOT_STARTED
        try:
            if shutil.disk_usage(self.home).free < INITIAL_FREE_BYTES:
                raise taskbridge.TaskError("insufficient space to start the isolated Ouroboros trial")
            root = Path(tempfile.mkdtemp(prefix="ple-", dir=self.home))
        except BaseException:
            self.active = self.running = False
            raise
        stop, jobs, server, stage = threading.Event(), [], None, "configure"
        request, slots = session.request, asyncio.Semaphore(MAX_IN_FLIGHT)

        async def bounded_request(kind, **fields):
            async with slots:
                return await request(kind, **fields)

        def thread(call, *args):
            jobs.append(asyncio.ensure_future(asyncio.to_thread(call, *args)))
            return jobs[-1]

        session.request = bounded_request
        try:
            async with policy.Relay(session) as relay:
                servers = policy.mcp_servers(relay)
                settings, source = trial_profile(self.model, servers, time_left=session.time_left())
                report("settings_source", source)
                server = TrialServer(self.repo, root, self.node, settings)
                stage = "start Ouroboros and discover task tools"
                if await stopped(session, thread(server.prepare, servers, stop)) or session.cancelled.is_set():
                    return NOT_STARTED
                jobs[-1].result()
                stage = "admit task"
                budget = task_budget(settings, session.time_left())
                if budget == 0:
                    raise taskbridge.TaskError("too little of the evaluator's time was left to start the task")
                description = policy.description(session, servers)
                if budget is None and (left := session.time_left()) is not None:
                    description = f"About {max(0, int(left))} seconds remain before the evaluator stops this trial.\n" + description
                # A lost POST reply does not mean the task never ran. Meter once from admission through exit.
                meter, task_id = UsageMeter(), None
                session.final_message = STOPPED
                try:
                    if await stopped(session, thread(server.submit, description, self.model.effort, budget, stop)):
                        return STOPPED
                    task_id = jobs[-1].result()
                    stage = "collect task result"
                    return await self.follow(session, server, task_id, relay, meter)
                finally:
                    wait = STOPPED_USAGE_SEC if not task_id or session.cancelled.is_set() else FINAL_USAGE_SEC
                    await self.report_usage(session, server, meter, wait=wait)
        except taskbridge.Cancelled:
            raise
        except taskbridge.TaskError:
            session.final_message = ""
            raise
        except Exception as exc:
            # Provider errors, settings, task data and traces stay inside the trial.
            session.final_message = ""
            raise taskbridge.TaskError(f"could not {stage} ({type(exc).__name__})") from None
        finally:
            stop.set()
            self.running = False
            self.cleanup = asyncio.create_task(self.finish(root, server, *jobs))

    async def follow(self, session, server, task_id, relay: policy.Relay, meter: UsageMeter) -> str:
        """Select the full answer before the last usage read so a cancel during that read can still deliver it.

        Seal new writes and drain accepted ones before normal completion. Put any warning first so it survives
        the kit's final-message limit, including when a cancellation cuts the drain short."""
        result = await self.wait_result(session, server, task_id, meter)
        if result is None:
            return STOPPED
        report("task_receipt", run_profile.task_receipt(
            result, model=self.model.route, withheld_tools=policy.withheld_tools(), no_web=True))
        if problem := failure(result):
            session.final_message = ""
            raise taskbridge.TaskError(problem)
        answer = str(result["result"]).strip()
        for secret, mark in zip((self.model.key, relay.token), ("[credential]", "[relay token]")):
            answer = answer.replace(secret, mark)
        session.final_message = f"{UNSETTLED}\n\n{answer}"  # if the evaluator stops the handler mid-seal
        sealing = asyncio.ensure_future(relay.seal(SEAL_LIMIT_SEC))
        sealing.add_done_callback(_drop)
        if await stopped(session, sealing):
            # The evaluator ended the trial and its reader fails every pending write at once, so the seal settles
            # now. Ask it instead of reporting a write that was already confirmed as unacknowledged.
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(sealing), STOPPED_SEAL_SEC)
        ended, unconfirmed = sealing.result() if sealing.done() else (False, 0)
        if ended and not unconfirmed:
            session.final_message = answer
        elif not session.cancelled.is_set():
            session.final_message = f"{UNANSWERED if not ended else REFUSED}\n\n{answer}"
        return session.final_message

    async def wait_result(self, session, server, task_id, meter) -> dict | None:
        """Poll the task until its result is final. Only the evaluator's cancel or a closed socket stops the
        wait: the local clock does not, and a read that does not answer is asked again. A task read that stays
        unanswered for ``SILENCE_LIMIT_SEC`` in a row (nothing answered, a timeout, or a retryable 5xx from a
        live gateway) fails the trial with ``error`` and tears the runtime down; a server process that is gone
        fails it at once. Usage reads do not count as an answer."""
        heard = usage_due = time.monotonic()
        while not session.cancelled.is_set():
            if time.monotonic() >= usage_due:
                await self.report_usage(session, server, meter)
                usage_due = time.monotonic() + USAGE_EVERY_SEC
            result = await ask(session, server.result, task_id)
            if result is _ABANDONED:
                break
            if result is not None:
                heard = time.monotonic()
                if finished(result):
                    return result
            elif not server.alive() or time.monotonic() - heard > SILENCE_LIMIT_SEC:
                raise RuntimeError("Ouroboros stopped answering")
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(session.cancelled.wait(), timeout=POLL_SEC)
        return None

    async def report_usage(self, session, server, meter, wait: float | None = None) -> None:
        try:
            totals = await ask(session, server.usage, wait=wait)
        except (OSError, ValueError, TypeError) as exc:
            # No usable measurement; it must not replace the task's result or invent zero spend.
            print(f"PLE usage unavailable ({type(exc).__name__})", file=sys.stderr, flush=True)
            return
        if isinstance(totals, dict) and (step := meter.step(totals)):
            await session.usage(self.model.name, **step)

    async def finish(self, root, server, *jobs):
        """Wait for unfinished thread work, stop every trial process, and only then remove the trial's state.
        A stop that cannot be confirmed keeps the state and the container closed to new trials; ``TrialServer``
        also reports a server that had already exited before its stop was requested, because nothing then
        proves the rest of its process group is gone."""
        try:
            for job in jobs:
                with contextlib.suppress(Exception):
                    await job
            if server is not None and await asyncio.to_thread(server.stop):
                raise RuntimeError("Ouroboros stop unconfirmed")
            await asyncio.to_thread(shutil.rmtree, root)
        except Exception as exc:
            print(f"PLE trial cleanup failed ({type(exc).__name__})", file=sys.stderr, flush=True)
            return
        self.active = False


async def run(harness: Harness, port: int) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    handle = functools.partial(taskbridge._session, handler=harness.solve)
    async with listen(handle, "0.0.0.0", port, max_size=taskbridge.MAX_FRAME, ping_interval=None) as server:
        print(f"listening on {server.sockets[0].getsockname()[1]}", flush=True)
        await stop.wait()
    if harness.cleanup is not None:
        await harness.cleanup


def main(declared_model: str) -> None:
    os.umask(0o077)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = LOCAL_NO_PROXY
    model = policy.Model.from_env(os.environ, declared_model=declared_model)
    repo = Path(__file__).resolve().parents[3]
    os.environ.update(git_environment(repo))
    submitted, runtime = source_provenance(repo)
    node = Path((repo.parent / "pinned-node-path").read_text(encoding="utf-8").strip())
    if not node.is_file():
        raise RuntimeError("PLE build is missing the prepared Node runtime")
    policy.withheld_tools()  # a tool catalog this process cannot read stops the entry before it listens
    print(f"PLE source {submitted} runtime Git {runtime} model {model.name}", flush=True)
    asyncio.run(run(Harness(repo, node, Path.home(), model), int(os.environ.get("PORT", "8765"))))
