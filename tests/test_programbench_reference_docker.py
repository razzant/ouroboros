"""Opt-in test on the same official image as the oracle example in ProgramBench's README.

    python scripts/run_tests.py tests/test_programbench_reference_docker.py -m integration

Requires Docker Compose and a local copy of the image. No network or provider key is needed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import uuid

import pytest

from devtools.benchmarks.programbench.official_env import (
    AGENT_USER,
    ORACLE_GUARD,
    REFERENCE,
    REFERENCE_GUARD,
    WORKSPACE,
)
from devtools.benchmarks.programbench.run_programbench import CLEANROOM_COMPOSE
from devtools.benchmarks.programbench.tasks import image_digests, image_reference

pytestmark = [pytest.mark.integration, pytest.mark.serial("docker"),
              pytest.mark.skipif(not shutil.which("docker"), reason="requires Docker Compose")]

TASK = "psampaz__go-mod-outdated.bb79367"
IMAGE = image_reference(TASK, image_digests()[TASK])


@pytest.fixture
def room(tmp_path, request):
    """The same overlay as the launcher, or the image alone as a negative control."""
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30).returncode:
        pytest.skip(f"pull {IMAGE} first")
    project = f"ourobench-programbench-{uuid.uuid4().hex[:12]}"
    base, overlay = tmp_path / "base.yaml", tmp_path / "overlay.yaml"
    base.write_text(json.dumps({"services": {"main": {
        "image": IMAGE, "command": ["sleep", "900"], "working_dir": WORKSPACE,
        "network_mode": "none", "cpus": 2, "mem_limit": "2g"}}}))
    overlay.write_text(CLEANROOM_COMPOSE if getattr(request, "param", True) else "services: {}\n")
    compose = ["docker", "compose", "-p", project, "-f", str(base), "-f", str(overlay)]

    def run(user, command):
        return subprocess.run([*compose, "exec", "-T", "-u", user, "main", "bash", "-c", command],
                              capture_output=True, text=True, timeout=60)

    try:
        subprocess.run([*compose, "up", "-d", "--pull", "never"], check=True, timeout=120)
        yield run
    finally:
        subprocess.run([*compose, "down", "-t", "1"], check=True, timeout=120)


def test_the_agent_runs_the_reference_and_cannot_read_it(room):
    assert room("root", ORACLE_GUARD).returncode == 0
    assert room("root", REFERENCE_GUARD).returncode == 0
    assert room(AGENT_USER, f"{REFERENCE} -h").returncode in (0, 2)
    assert room(AGENT_USER, "test ! -e executable && git var GIT_AUTHOR_IDENT && "
                "cp /bin/true executable && ./executable && sha256sum executable && rm executable").returncode == 0
    for command in (f"head -c 1 {REFERENCE}", f"cp {REFERENCE} /dev/null", f"objdump -f {REFERENCE}"):
        # Root is the positive control. A missing tool must not look like permission was denied.
        assert room("root", command + " >/dev/null").returncode == 0
        assert room(AGENT_USER, command + " >/dev/null").returncode != 0
    assert room("root", f"chmod a+r {REFERENCE}").returncode == 0
    assert room("root", REFERENCE_GUARD).returncode != 0


@pytest.mark.parametrize("room", [False], indirect=True, ids=["without-no-new-privileges"])
def test_the_guard_rejects_an_image_without_the_overlay(room):
    assert room("root", REFERENCE_GUARD).returncode != 0
