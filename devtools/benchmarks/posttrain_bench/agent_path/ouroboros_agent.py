"""The shared Harbor agent of Ouroboros, plus the transcript that upstream's judges read.

The agent can see by which import path it was started (``metadata.json`` in its folder). So this module is imported
by a name that says only who it is, from a folder of its own on ``PYTHONPATH``, and nothing it uploads names the
benchmark.
"""

from __future__ import annotations

import pathlib
import shlex
from dataclasses import replace
from typing import Any

from devtools.benchmarks.common.model_slots import CLEANROOM_REVIEW_DELIVERY
from devtools.benchmarks.harbor_agent.agent import CONTAINER_PYTHON, OuroborosHarborAgent
from ouroboros.configured_subagents import SUBAGENTS_SETTING, parse_configured_subagents, serialize_configured_subagents

WRITER = pathlib.Path(__file__).resolve().parents[1] / "transcript.py"
# Where Harbor's own agents leave theirs: <name of the agent>.txt. Upstream hands the largest .txt to the judges.
TRANSCRIPT = "/logs/agent/ouroboros.txt"


class OuroborosAgent(OuroborosHarborAgent):
    """Keeps the transcript up to date while the task runs, so that a run cut off at any moment has one."""

    def _container_env(self, *, report: bool = True) -> dict[str, str]:
        """A plan or skill can invite any enabled catalog row as an adviser, including the unmarked actor."""
        env = super()._container_env(report=report)
        if self.fixed_review_delivery == CLEANROOM_REVIEW_DELIVERY:
            # The shared agent has built the final API-only roster. Keep every id, route and permission,
            # but apply the text-only delivery to every selectable seat before server startup and observation.
            catalog = parse_configured_subagents(env[SUBAGENTS_SETTING])
            rows = tuple(replace(row, delivery=CLEANROOM_REVIEW_DELIVERY) for row in catalog.items)
            env[SUBAGENTS_SETTING] = serialize_configured_subagents(replace(catalog, items=rows))
        return env

    @property
    def _transcript_folder(self) -> str:
        # The installer gives the task's user write access to the data root, even on a read-only /opt.
        return f"{self.data_dir}/transcript"

    async def _write_transcript(self, environment: Any, *, follow: bool = False) -> None:
        folder = self._transcript_folder
        command = shlex.join([CONTAINER_PYTHON, "-I", f"{folder}/transcript.py", "--data-root", self.data_dir,
                              "--output", TRANSCRIPT, "--state", f"{folder}/state.json"])
        if follow:
            command = f"nohup {command} --until {folder}/stop > {folder}/log 2>&1 < /dev/null &"
        answer = await environment.exec(command=command, timeout_sec=90)
        if answer.return_code != 0:
            raise RuntimeError(f"the transcript cannot be written: {answer.stdout or ''}{answer.stderr or ''}"[-2000:])

    async def before_task(self, environment: Any) -> None:
        await environment.exec(command=f"mkdir -p {self._transcript_folder}", timeout_sec=30)
        await environment.upload_file(WRITER, f"{self._transcript_folder}/transcript.py")
        await self._write_transcript(environment)  # what cannot be shown to the judges must not be paid for
        await self._write_transcript(environment, follow=True)

    async def after_task(self, environment: Any, *, interrupted: bool, server_stopped: bool) -> None:
        await environment.exec(command=f"touch {self._transcript_folder}/stop", timeout_sec=30)
        await self._write_transcript(environment)
