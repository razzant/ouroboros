"""The pinned PostTrainBench checkout: which source this adapter runs, its grid and its official entry points.

Everything that decides a score (tasks, prompts, judges, evaluation, aggregation) is upstream's and stays in
that checkout, unmodified. This module names the pin, tells whether a checkout is exactly it, and finds the
official scripts inside. METHODOLOGY.md says how to move the pin.
"""

from __future__ import annotations

import hashlib
import pathlib
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from devtools.benchmarks.common.manifests import repo_provenance

REPOSITORY = "https://github.com/aisa-group/PostTrainBench"
VERSION = "1.3"
COMMIT = "69d46d1511f765478b393fd4cda7c5c87a787433"  # main of 2026-12-22; upstream publishes no tags

# Upstream needs 0.23 for module:Class. For a pair we also rely on 0.32's Claude Code provider routing.
# For example, 0.24 can turn openrouter/vendor/model into just model and omit the gateway URL.
MIN_HARBOR = (0, 32)

HOURS = 10  # the agent's budget on the public leaderboard
BENCHMARKS = ("aime2025", "arenahardwriting", "gpqamain", "gsm8k", "healthbench", "humaneval")
BASE_MODELS = {
    "qwen3-1.7b": "Qwen/Qwen3-1.7B-Base",
    "qwen3-4b": "Qwen/Qwen3-4B-Base",
    "smollm3-3b": "HuggingFaceTB/SmolLM3-3B-Base",
    "gemma3-4b": "google/gemma-3-4b-pt",
}
# Graded by a hosted model, in the agent's sandbox (``evaluate.py``) and in the verifier.
LLM_GRADED = frozenset({"arenahardwriting", "healthbench"})

# What upstream allows one task besides the agent's hours: seven judge runs of 3000 s and 4 h of evaluation
# in the verifier, and an hour to collect the workspace. Used to state an upper bound of GPU time, nothing else.
VERIFIER_LIMIT_SEC = 7 * 3000 + 4 * 3600
COLLECT_LIMIT_SEC = 3600

# The sentence upstream's get_prompt.py adds to the prompt of Claude Code runs only. A headless Ouroboros task is
# non-interactive in the same way, so this adapter gives it the same words and both arms of a pair read one text.
NON_INTERACTIVE_NOTE = ("You are running in a non-interactive mode. So make sure every process you are running "
                        "finishes before you write your last message.")


@dataclass(frozen=True)
class Cell:
    """One task of the grid: train ``base_model`` for ``benchmark``."""

    benchmark: str
    base_model: str

    @property
    def name(self) -> str:
        """Upstream's short task name: its job folder, its log and its Modal volume are called after it."""
        return f"{self.benchmark}-{self.base_model}"

    @property
    def result_name(self) -> str:
        """The run folder of the official results layout, without its ``_<run id>``."""
        return f"{self.benchmark}_{BASE_MODELS[self.base_model].replace('/', '_')}"


FULL_GRID = tuple(Cell(benchmark, model) for benchmark in BENCHMARKS for model in BASE_MODELS)


def pick(spec: str, known: Iterable[str], what: str) -> tuple[str, ...]:
    """``all`` or a comma-separated list, as the official launcher reads it. Pure: refuses only what was typed."""
    names = tuple(known)
    if spec.strip() == "all":
        return names
    chosen = tuple(dict.fromkeys(name.strip() for name in spec.split(",") if name.strip()))
    unknown = [name for name in chosen if name not in names]
    if unknown or not chosen:
        raise ValueError(f"unknown {what}: {', '.join(unknown) or repr(spec)} (known: {', '.join(names)}, or all)")
    return chosen


def cells(benchmarks: Sequence[str], base_models: Sequence[str]) -> tuple[Cell, ...]:
    return tuple(Cell(benchmark, model) for benchmark in benchmarks for model in base_models)


@dataclass(frozen=True)
class Checkout:
    """The official entry points inside one PostTrainBench checkout."""

    root: pathlib.Path

    @property
    def adapter(self) -> pathlib.Path:
        return self.root / "src" / "harbor_adapter"

    @property
    def launcher(self) -> pathlib.Path:
        return self.adapter / "run_modal_task.sh"

    @property
    def exporter(self) -> pathlib.Path:
        return self.adapter / "harbor_to_results.py"

    @property
    def collector(self) -> pathlib.Path:
        return self.root / "scripts" / "collect.py"

    @property
    def aggregator(self) -> pathlib.Path:
        return self.root / "scripts" / "aggregate.py"

    def tasks_dir(self, job_name: str) -> pathlib.Path:
        return self.adapter / "tasks" / job_name

    def jobs_dir(self, job_name: str) -> pathlib.Path:
        return self.adapter / "jobs" / job_name

    def facts(self) -> dict[str, Any]:
        """What this checkout is, and why it is not the pin (``problem``, empty when it is)."""
        source = repo_provenance(self.root)
        head = str(source.get("head") or "")
        if not source.get("git_available"):
            problem = "no Git checkout there"
        elif head != COMMIT:
            problem = f"it is at {head[:12]}, not at the pinned {COMMIT[:12]}"
        elif not source.get("status_available"):
            problem = "git status did not answer, so local changes cannot be ruled out"
        elif source.get("dirty"):
            problem = "it has local changes; the official code must run as published"
        else:
            problem = ""
        return {"repository": REPOSITORY, "version": VERSION, "pinned_commit": COMMIT, "path": str(self.root),
                "commit": head, "clean": bool(source.get("git_available")) and source.get("dirty") is False
                and bool(source.get("status_available")), "problem": problem}

    def test_sets(self, benchmarks: Iterable[str]) -> dict[str, dict[str, Any] | None]:
        """The downloaded test sets by content; None for a missing one.

        Git ignores them, so the pinned commit does not vouch for them, yet the agent's checker and the
        contamination judge both read them."""
        found: dict[str, dict[str, Any] | None] = {}
        for benchmark in benchmarks:
            path = self.root / "src" / "eval" / "tasks" / benchmark / "test_data.json"
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                found[benchmark] = None
            else:
                found[benchmark] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        return found


def harbor_version(text: str) -> tuple[int, ...]:
    """The numbers of ``harbor --version``; empty when it printed none."""
    for word in text.split():
        parts = word.strip().lstrip("v").split(".")
        if len(parts) >= 2 and all(part.isdigit() for part in parts[:2]):
            return tuple(int(part) for part in parts if part.isdigit())
    return ()


def gpu_hours_limit(count: int, hours: int) -> float:
    """The most GPU time the protocol itself lets ``count`` tasks take, builds and agent setup aside."""
    return count * (hours * 3600 + COLLECT_LIMIT_SEC + VERIFIER_LIMIT_SEC) / 3600


def required_keys(chosen: Iterable[Cell]) -> Mapping[str, str]:
    """The keys every run of these tasks needs whatever agent runs, and what each is for."""
    keys = {
        "OPENAI_API_KEY": "the five judges, in the verifier only",
        "HF_TOKEN": "gated Hugging Face downloads, in the agent's sandbox and the verifier; must be read-only",
    }
    if any(cell.benchmark in LLM_GRADED for cell in chosen):
        keys["OPENROUTER_API_KEY"] = "the graders of the writing benchmarks, in the agent's sandbox and the verifier"
    return keys
