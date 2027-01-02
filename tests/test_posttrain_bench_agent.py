"""The Ouroboros agent of PostTrainBench: its transcript, written by real processes in a folder that stands for the machine."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from devtools.benchmarks.posttrain_bench import arms, transcript
from ouroboros.observability import persist_call

REPO = pathlib.Path(transcript.__file__).parents[3]
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the agent's machine runs Linux")


class Machine:
    """Harbor's environment as a folder: container paths point into it, commands run in a real shell."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        (root / "logs/agent").mkdir(parents=True)
        (root / "opt").mkdir()

    def here(self, text: str) -> str:
        text = text.replace("/opt/ouroboros-venv/bin/python -I", sys.executable)  # -I would hide this checkout
        return text.replace("/opt/", f"{self.root}/opt/").replace("/logs/agent", f"{self.root}/logs/agent")

    async def exec(self, command: str, **_options) -> SimpleNamespace:
        done = subprocess.run(["bash", "-c", self.here(command)], capture_output=True, text=True,
                              env={"PATH": os.environ["PATH"], "PYTHONPATH": str(REPO), "HOME": str(self.root)})
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode)

    async def upload_file(self, source, target: str) -> None:
        shutil.copyfile(source, self.here(target))


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / arms.AGENT_FOLDER))
    module, _, name = arms.OUROBOROS_AGENT.partition(":")
    return getattr(importlib.import_module(module), name)(logs_dir=tmp_path / "logs", data_dir=arms.DATA_DIR)


def _until(found, seconds=60):
    deadline = time.monotonic() + seconds
    while not found() and time.monotonic() < deadline:
        time.sleep(0.1)
    return found()


def test_the_transcript_is_there_while_the_task_runs_and_whole_after_it(agent, tmp_path):
    machine = Machine(tmp_path / "machine")
    text = machine.root / "logs/agent/ouroboros.txt"
    data = pathlib.Path(machine.here(arms.DATA_DIR))

    def answer(number):
        persist_call(data, task_id="a" * 16, call_id=f"r{number}_response", call_type="llm_response",
                     payload={"message": {"role": "assistant", "content": f"step {number}"}})

    asyncio.run(agent.before_task(machine))
    answer(1)
    assert _until(lambda: "step 1" in text.read_text(encoding="utf-8")), "Harbor may end the trial at any moment"
    answer(2)
    asyncio.run(agent.after_task(machine, interrupted=True, server_stopped=True))
    assert [text.read_text(encoding="utf-8").count(f"step {number}") for number in (1, 2)] == [1, 1]
    assert _until(lambda: json.loads((data / "transcript/state.json").read_text())["size"] == text.stat().st_size)


def test_a_run_whose_transcript_cannot_be_written_never_starts(agent, tmp_path):
    machine = Machine(tmp_path / "machine")
    (machine.root / "logs/agent").rmdir()
    with pytest.raises(RuntimeError, match="transcript cannot be written"):
        asyncio.run(agent.before_task(machine))
