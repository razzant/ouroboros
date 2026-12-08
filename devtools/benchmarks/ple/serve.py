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
from pathlib import Path

from websockets.asyncio.server import serve as listen

from . import policy
from .runtime import INITIAL_FREE_BYTES, LOCAL_NO_PROXY, TrialServer, git_environment, settings_for, source_provenance
from .vendor import taskbridge

TERMINAL = {"completed", "failed", "cancelled", "rejected_duplicate"}
MAX_IN_FLIGHT = 8
FINAL_RESERVE_SEC = 30
DEFAULT_BUDGET_SEC = 21600


class Harness:
    def __init__(self, repo: Path, node: Path, home: Path, model: policy.Model):
        self.repo, self.node, self.home, self.model = repo, node, home, model
        self.active = False
        self.cleanup: asyncio.Task | None = None

    async def solve(self, session: taskbridge.Session) -> str:
        if session.task.get("protocol") != 1:
            raise taskbridge.TaskError("PLE protocol 1 is required")
        if self.active:
            raise taskbridge.TaskError("one Ouroboros trial per serve container at a time")
        if shutil.disk_usage(self.home).free < INITIAL_FREE_BYTES:
            raise taskbridge.TaskError("insufficient space to start the isolated Ouroboros trial")

        root = Path(tempfile.mkdtemp(prefix="ple-", dir=self.home))
        self.active = True
        stop = threading.Event()
        server = startup = submission = None
        stage = "configure"
        request = session.request
        slots = asyncio.Semaphore(MAX_IN_FLIGHT)

        async def bounded_request(kind, **fields):
            async with slots:
                return await request(kind, **fields)

        session.request = bounded_request
        try:
            async with taskbridge.Relay(session) as relay:
                servers = policy.mcp_servers(relay)
                settings = settings_for(self.model, servers, time_left=session.time_left())
                server = TrialServer(self.repo, root, self.node, settings)
                stage = "start Ouroboros and discover task tools"
                startup = asyncio.create_task(asyncio.to_thread(server.prepare, servers, stop))
                await asyncio.shield(startup)
                stage = "admit task"
                left = session.time_left()
                allowance = taskbridge.time_share(left, FINAL_RESERVE_SEC)
                timeout = int(allowance if allowance is not None else DEFAULT_BUDGET_SEC - FINAL_RESERVE_SEC)
                if timeout < 1 or session.cancelled.is_set():
                    return "The evaluator stopped before Ouroboros could start work."

                submission = asyncio.create_task(asyncio.to_thread(
                    server.submit_trial, policy.description(session, servers), self.model.effort, timeout,
                ))
                task_id = await asyncio.shield(submission)
                session.final_message = "Ouroboros was stopped. The task container contains the work written so far."
                stage = "collect task result"
                result = await self.wait_result(session, server, task_id)
                if result is None:
                    return session.final_message
                prompt, completion = (int(result.get(key) or 0) for key in ("prompt_tokens", "completion_tokens"))
                if prompt or completion:
                    await session.usage(self.model.name, input_tokens=prompt, output_tokens=completion)
                if result.get("status") in {"failed", "rejected_duplicate"}:
                    raise taskbridge.TaskError("Ouroboros task failed")
                answer = str(result.get("final_answer") or result.get("result") or "").strip()
                if not answer:
                    return session.final_message
                return answer.replace(self.model.key, "[credential]").replace(relay.token, "[relay token]")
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
            self.cleanup = asyncio.create_task(self.finish(root, server, startup, submission))

    @staticmethod
    async def wait_result(session, server, task_id):
        while not session.cancelled.is_set():
            left = session.time_left()
            if left is not None and left <= 2:
                break
            result = await asyncio.to_thread(server.result, task_id)
            if result.get("status") in TERMINAL:
                bundle = result.get("artifact_bundle") or {}
                if (bundle.get("status") or result.get("artifact_status")) not in {"pending", "finalizing"}:
                    return result
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(session.cancelled.wait(), timeout=3)
        return None

    async def finish(self, root, server, *jobs):
        """Wait for uncancellable thread work, then stop processes before removing state."""
        try:
            for job in jobs:
                if job is not None:
                    with contextlib.suppress(Exception):
                        await job
            if server is not None and await asyncio.to_thread(server.stop):
                raise RuntimeError("Ouroboros stop unconfirmed")
            await asyncio.to_thread(shutil.rmtree, root)
        except Exception as exc:
            print(f"PLE trial cleanup failed ({type(exc).__name__})", file=sys.stderr, flush=True)
            return  # Keep ingress closed if the old generation or its data may remain.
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
    print(f"PLE source {submitted} runtime Git {runtime} model {model.name}", flush=True)
    asyncio.run(run(Harness(repo, node, Path.home(), model), int(os.environ.get("PORT", "8765"))))
