"""Which ProgramBench tasks a run can name, and the exact upstream versions it is made from.

A score can be repeated only if the answer was made and judged on the same images, hidden tests and
evaluator. Upstream names all of them by names that can move (an image tag, a branch, ``main``), so a
run takes them from here. Change a pin on purpose, in its own commit: README "Moving a pin".
"""

from __future__ import annotations

import json
import pathlib
import subprocess
from typing import Any, Iterable, Mapping

# The evaluator. PyPI's 1.2.5 lacks this commit, which stops counting tests a submission brought itself.
PROGRAMBENCH_COMMIT = "895f65916bc5ba34a915d36da321fde0301125ad"
# Harbor's task generator; the same tag as the Harbor CLI the run starts.
HARBOR_VERSION = "0.32.0"
HARBOR_COMMIT = "f507d64c702b793ce48b08ce11ab7c95d37b5fc3"
# The hidden tests, dataset programbench/ProgramBench-Tests. Harbor's own default is a revision of May 2026,
# older than the ffmpeg samples.
TESTS_REVISION = "5954a1957b5e0d770ec2c5523506abd212806315"
IMAGE_TAG = "task_cleanroom_v6"
IMAGES = pathlib.Path(__file__).resolve().parent / "cleanroom_images.json"

# The calibration gate: the 200 ids sorted, shuffled with seed 42 as the official CLI's --shuffle does, first 20.
# Chosen by that rule, never by results. See METHODOLOGY.md for the ten smoke tasks.
GATE_20 = (
    "google__brotli.b3dc9cc",
    "wfxr__code-minimap.0ddeea5",
    "lymphatus__caesium-clt.a529b2e",
    "y2z__monolith.8702e66",
    "mookid__diffr.2152742",
    "nuta__nsh.bdd0702",
    "ast-grep__ast-grep.dde0fe0",
    "ajeetdsouza__zoxide.67ca1bc",
    "git-bahn__git-graph.87b4473",
    "doxygen__doxygen.966d98e",
    "psampaz__go-mod-outdated.bb79367",
    "stacked-git__stgit.430027d",
    "osgeo__proj.75d455c",
    "incu6us__goimports-reviser.81bd549",
    "sharkdp__hyperfine.327d5f4",
    "skeema__skeema.6a76243",
    "drew-alleman__datasurgeon.d257cee",
    "parcel-bundler__lightningcss.aa2ed1e",
    "chirlu__sox.42b3557",
    "alecthomas__chroma.8d04def",
)


class SelectionError(ValueError):
    """The asked-for tasks are not a selection of this benchmark."""


def image_digests() -> dict[str, str]:
    """``{instance id: digest}`` of the 200 official cleanroom images."""
    return dict(json.loads(IMAGES.read_text(encoding="utf-8"))["images"])


def image_reference(instance_id: str, digest: str = "") -> str:
    """The official image of a task, by tag or, with ``digest``, by exactly that content."""
    name = f"programbench/{instance_id.replace('__', '_1776_')}:{IMAGE_TAG}"
    return f"{name}@{digest}" if digest else name


def select(task_set: str, named: Iterable[str] = (), *, known: Mapping[str, Any]) -> list[str]:
    """The run's assignment, in a fixed order. Every id is a real task and stands there once."""
    ids = [str(item).strip() for item in named if str(item).strip()]
    if ids and task_set:
        raise SelectionError("name either a task set or single tasks, not both")
    if not ids:
        if task_set not in ("full", "gate-20"):
            raise SelectionError("name the tasks: --set full, --set gate-20, --task or --task-file")
        ids = sorted(known) if task_set == "full" else list(GATE_20)
    if unknown := sorted(set(ids) - set(known)):
        raise SelectionError(f"not ProgramBench tasks: {', '.join(unknown)}")
    if len(set(ids)) != len(ids):
        raise SelectionError("a task is named twice")
    return ids


def checkout_problem(root: pathlib.Path, commit: str) -> str:
    """Why ``root`` is not a clean checkout of ``commit``; ``""`` when it is."""
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60)

    try:
        head, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"cannot be read ({type(exc).__name__})"
    if head.returncode or status.returncode:
        return "is not a Git checkout"
    if head.stdout.strip() != commit:
        return f"is at {head.stdout.strip()[:12]}, the pin is {commit[:12]}"
    return "has local edits" if status.stdout.strip() else ""
