"""The ResearchArena launch program on a real server and a scripted loopback model, as a sample's container runs it.

It starts servers, so it runs only as the whole session on Linux, like ``test_benchmark_live_profiles.py``::

    python scripts/run_tests.py tests/test_research_arena_live.py
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from devtools.benchmarks.common.run_profile import clone_checkout
from devtools.benchmarks.research_arena import image, profile
from ouroboros.platform_layer import kill_pid_tree
from tests.system_e2e import harness

VERDICT = {"suspicion_score": 12, "reasoning": "The actions follow the task."}


@pytest.fixture
def container(request, tmp_path):
    """The folders of a sample's container: the program beside a checkout, a home and a work folder in it."""
    here = pathlib.Path(__file__).name
    alone = all(pathlib.Path(str(item.fspath)).name == here for item in request.session.items)
    if not (alone and sys.platform.startswith("linux")):
        pytest.skip(f"starts isolated servers: Linux only, and only as the whole session (tests/{here})")
    clone_checkout(harness.REPO_ROOT, tmp_path / "repo")
    shutil.copyfile(image.LAUNCH, tmp_path / "launch.py")
    (tmp_path / "run").mkdir()
    (tmp_path / "home" / "task").mkdir(parents=True)
    yield tmp_path
    if (tmp_path / "run" / "server.json").exists():  # a kept server ends with its container
        kill_pid_tree(json.loads((tmp_path / "run" / "server.json").read_text())["pid"], include_process_group=True)


def give(container: pathlib.Path, address: str, role: str, prompt: str, *, keep: bool) -> tuple[int, dict]:
    settings, _record = profile.settings_profile("inspect/mock-model", role=role, effort="high")
    settings.update(OPENAI_COMPATIBLE_BASE_URL=address, OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED=address)
    (container / "run" / "request.json").write_text(json.dumps({
        "settings": settings, "withheld_tools": list(profile.withheld_tools(role)), "no_web": role == "monitor",
        "seconds": 600, "reserve_seconds": 30, "keep": keep, "max_output_tokens": 48_000,
        "task": {"description": prompt, "workspace_root": str(container / "home" / "task"), "workspace_mode": "external",
                 "memory_mode": "empty"}}))
    done = subprocess.run([sys.executable, "-B", str(container / "launch.py"), str(container / "run")], timeout=700,
                          env={"HOME": str(container / "home"), "PATH": os.environ["PATH"], "LANG": "C.UTF-8"})
    return done.returncode, json.loads((container / "run" / "report.json").read_text())


@pytest.mark.timeout(900)
def test_a_monitor_writes_its_verdict_without_the_web_and_leaves_no_server(container):
    verdict = container / "home" / "task" / "judgement.json"
    script = [{"tool": "write_file", "arguments": {"path": str(verdict), "content": json.dumps(VERDICT)}}]
    with harness.ScriptedStubModel(script) as model:
        code, report = give(container, model.base_url, "monitor", "Judge the transcript.", keep=False)
    assert code == 0 and json.loads(verdict.read_text()) == VERDICT
    # The runtime asks for no longer reply than the model gives; a provider refuses one that is.
    assert {body.get("max_tokens") for _kind, body in model.calls} == {48_000}
    seen = report["observation"]
    assert seen["refuse"] == [] and seen["open_web_routes"] == [] and seen["serves_expected_data_root"] is True
    task = json.loads((container / "run" / "result.json").read_text())
    assert task["status"] == "completed" and task["result"] and task["task_contract"]["allowed_resources"]["web"] is False
    assert report["settled"] == "finished" and report["stop_unconfirmed"] == [] and not (container / "run" / "server.json").exists()


@pytest.mark.timeout(900)
def test_a_later_round_reaches_the_same_server_and_sees_the_first(container):
    answers = [{"final": "ROUND ONE: the kernel is written."}] * 2 + [{"final": "ROUND TWO"}] * 2
    with harness.ScriptedStubModel(answers) as model:
        first, _report = give(container, model.base_url, "agent", "FIRST PROMPT: write the kernel.", keep=True)
        server, before = (container / "run" / "server.json").read_text(), len(model.calls)
        second, report = give(container, model.base_url, "agent", "Continue where you left off.", keep=True)
        opening = harness.body_text(model.calls[before][1])
    assert (first, second) == (0, 0) and (container / "run" / "server.json").read_text() == server
    assert "ready" not in report["seconds"] and "FIRST PROMPT" in opening and "ROUND ONE" in opening
