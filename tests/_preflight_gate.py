"""The commit gate's shared test world: its environment, its dependency-only lane interpreter and a tiny repository.

The gate's test modules (tests/test_preflight_receipts.py and those that run the gate over its receipts, selection and
managed packages) take these fixtures and helpers from here, never from one another.
"""
from __future__ import annotations

import functools
import os
import pathlib
import shutil
import subprocess
import venv
from types import SimpleNamespace

import pytest

from ouroboros import preflight_receipts as receipts
from tests._shared import installed_closure
from tests._worlds import clone_repository, world

GIT_IDENTITY = ["-c", "user.name=T", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]


@pytest.fixture(autouse=True)
def gate_env(monkeypatch, receipt_python):
    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "1")
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    # Real nested lanes keep their parent's allocation. A bare pytest child defaults to one slot.
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", os.environ.get("OURO_TEST_WORKER_BUDGET", "1"))
    monkeypatch.setenv("OUROBOROS_AGENT_PYTHON", receipt_python)
    for key in ("OUROBOROS_PREFLIGHT_SERIAL", "OUROBOROS_PREFLIGHT_TIMEOUT_SEC"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(scope="session")
def receipt_python(tmp_path_factory):
    """Real dependency-only lane interpreter, even when CI installed this checkout
    editable. Copy the installed pytest dependency closure without installing or
    changing the caller's environment. The production installation probe remains real;
    the explicit editable-decline test in tests/test_preflight_receipts.py uses its own
    deliberately editable venv.
    """
    root = tmp_path_factory.mktemp("receipt-python")
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(root)
    python = str(root / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    purelib = pathlib.Path(subprocess.run(
        [python, "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True, text=True, check=True).stdout.strip())
    # Console entrypoints outside site-packages are unnecessary for python -m pytest.
    for source, relative in installed_closure(("pytest", "pytest-xdist", "pytest-timeout")).files:
        (purelib / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, purelib / relative)
    return python


def _git(repo, *args) -> str:
    return subprocess.run(["git", *GIT_IDENTITY, *args], cwd=str(repo), capture_output=True, text=True,
                          check=True).stdout.strip()


def _usable_node() -> bool:
    from ouroboros.node_runtime import probe_node_version
    from ouroboros.preflight_node import NODE_MIN_VERSION, _version_tuple, resolve_node

    node = resolve_node()
    version = probe_node_version(node) if node else ""
    return bool(version) and _version_tuple(version) >= NODE_MIN_VERSION


def _lay_tiny_repo(repo: pathlib.Path, *, web: bool, lanes: tuple) -> None:
    (repo / "tests").mkdir()
    (repo / "pytest.ini").write_text("[pytest]\nmarkers =\n    serial: serial lane\n", encoding="utf-8")
    if "parallel" in lanes:
        (repo / "tests" / "test_parallel.py").write_text(
            "def test_one():\n    assert True\n\n\ndef test_two():\n    assert True\n", encoding="utf-8")
    if "serial" in lanes:
        (repo / "tests" / "test_serial.py").write_text(
            "import pytest\n\n\n@pytest.mark.serial('exclusive')\ndef test_serial():\n    assert True\n", encoding="utf-8")
    if web:
        (repo / "web" / "tests").mkdir(parents=True)
        (repo / "web" / "tests" / "tiny.test.js").write_text(
            "const test = require('node:test');\nconst assert = require('node:assert');\n"
            "test('tiny', () => assert.ok(true));\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    # Finish maintenance before world() inventories and clones this immutable template.
    _git(repo, "-c", "maintenance.autoDetach=false", "commit", "-qm", "tiny suite")


def _tiny_repo(root, *, web=False, lanes=("parallel", "serial")) -> pathlib.Path:
    """A real repository carrying every lane of the complete default recipe: two
    parallel tests, one serial test and, with ``web``, one ``node --test`` file. A
    pytest lane missing from ``lanes`` has no test file, so that lane collects none."""
    template = world("-".join(("tiny-repo", "web" if web else "python", *lanes)),
                     functools.partial(_lay_tiny_repo, web=web, lanes=tuple(lanes)))
    return clone_repository(template, pathlib.Path(root) / "tiny")


def _receipt_files(canonical) -> list:
    return sorted((pathlib.Path(canonical) / "state" / receipts.RECEIPTS_DIR).glob("*.json"))


def _ctx(repo, canonical, task="task-a"):
    """A caller ctx naming its canonical root the production way (the task's budget root)."""
    return SimpleNamespace(repo_dir=pathlib.Path(repo), drive_root=pathlib.Path(canonical).parent / f"drive-{task}",
                           task_id=task, task_metadata={"budget_drive_root": str(canonical)},
                           emit_progress_fn=lambda *_a: None)
