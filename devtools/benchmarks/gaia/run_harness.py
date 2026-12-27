#!/usr/bin/env python3.11
"""Reproducible launcher for the multi-harness GAIA comparison.

Runs ONE external agent harness on the official ``inspect_evals/gaia`` task with the
official GAIA scorer, so every harness is measured on the identical task set + metric.

Harnesses (see ``inspect_solver/``):
  * ``claude_code`` - Anthropic Claude Code CLI (``claude -p``); model via --model (e.g. claude-sonnet-4-6)
  * ``codex``       - OpenAI Codex CLI (``codex exec``);       model via --model (e.g. gpt-5.5)
  * ``null``        - zero-capability integrity probe (MUST score ~0)

For the **Ouroboros** harness use ``run_gaia.py`` instead (it starts a dedicated server).
See ``README_harness_compare.md`` for setup (brew install codex, API keys, Docker, dataset)
and the model-lock / integrity caveats.

Example (all levels, parallel 3):
    python3.11 run_harness.py --harness codex --model gpt-5.5 \
        --subset 2023_all --limit 165 --max-samples 3 --out-dir <dir>

Detach a multi-hour run with ``daemonize.py``:
    python3.11 daemonize.py <out> -- python3.11 run_harness.py --harness codex ... --out-dir <out>
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(REPO))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import admit_benchmark_run, finalize_run_manifest, write_json
from devtools.benchmarks.common.run_roots import assert_outside_repo, timestamp_run_id
from devtools.benchmarks.gaia.bwrap_isolate import LAUNCH_ROOT, isolation_enabled
from devtools.benchmarks.gaia.run_gaia import (
    _publish_current,
    _requested_task_ids,
    classify_inspect_outcome,
    record_inspect_logs,
)
from devtools.benchmarks.gaia.score_gaia import LAUNCHES, LOG_FOLDER

# harness -> (solver "file@fn" relative to inspect_solver/, env var carrying the model id)
SOLVERS = {
    "claude_code": ("claude_code_solver.py@claude_code_solver", "GAIA_CLAUDE_MODEL"),
    "codex": ("codex_solver.py@codex_solver", "GAIA_CODEX_MODEL"),
    "hermes": ("hermes_solver.py@hermes_solver", "GAIA_HERMES_MODEL"),
    "null": ("null_solver.py@null_solver", None),
}

# These are requested settings. The Codex solver only applies the HTTP override
# when using a direct OpenAI key; client-managed auth keeps its own transport.
DEFAULTS = {
    "claude_code": {"GAIA_CLAUDE_MODEL": "claude-sonnet-4-5", "GAIA_CLAUDE_EFFORT": "high",
                    "GAIA_CLAUDE_ALLOWED_TOOLS": "Bash Read WebSearch WebFetch Glob Grep"},
    "codex": {"GAIA_CODEX_MODEL": "gpt-5.5", "GAIA_CODEX_EFFORT": "high", "GAIA_CODEX_HTTP_PROVIDER": "1"},
    "hermes": {"GAIA_HERMES_MODEL": "openai/gpt-5.5", "GAIA_HERMES_PROVIDER": "openrouter"},
    "null": {},
}


def _admit(a: argparse.Namespace, out: pathlib.Path, launch: pathlib.Path, cmd: list[str], env: dict) -> dict:
    """The launch's record before anything is spent, in the shape ``run_gaia.py`` writes and ``score_gaia.py`` reads."""
    ids, (solver, model_env) = _requested_task_ids(a), SOLVERS[a.harness]
    manifest = admit_benchmark_run(
        launch / "run_manifest.json", benchmark="gaia", run_root=out, repo_dir=REPO, requested_task_ids=ids,
        require_clean=False,  # the checkout only drives an outside CLI: its state is recorded, never refused
        argv=cmd, official_command=cmd, dataset="inspect_evals/gaia",
        output_paths={"inspect_logs": str(launch / LOG_FOLDER), "samples": str(launch / "run_root" / "samples")},
        harness={"solver": f"inspect_solver/{solver.split('@')[0]}", "official_scorer": "gaia_scorer",
                 "settings": {key: env[key] for key in DEFAULTS[a.harness]}},
        extra={"outcome": "started", "inspect_eval": {"log_files": []}, "launch": launch.relative_to(out).as_posix(),
               "split": a.split, "limit": a.limit, "max_turns": a.max_turns,
               "sample_timeout_sec": a.sample_timeout_sec,
               "selection": {"by": "sample_id" if ids else "limit",
                             "dataset_ids": "unknown until Inspect has selected them"},
               "profile": a.harness, "answer_cache_isolation_requested": isolation_enabled() and bool(model_env),
               "solve_model": env.get(model_env, "") if model_env else "",
               "effort": env.get(str(model_env).replace("_MODEL", "_EFFORT"), "")})
    manifest["model_slots"] = {}  # Ouroboros's own roles, which no outside harness has
    write_json(launch / "run_manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--harness", required=True, choices=sorted(SOLVERS))
    p.add_argument("--model", default="", help="model id for the harness (claude/codex)")
    p.add_argument("--subset", default="2023_all", help="2023_all | 2023_level1 | 2023_level2 | 2023_level3")
    p.add_argument("--split", default="validation")
    p.add_argument("--limit", type=int, default=165)
    p.add_argument("--sample-id", default="", help="comma-separated sample ids to run (resume a subset of remaining tasks; overrides --limit)")
    p.add_argument("--max-samples", type=int, default=3, help="inspect parallel samples (Docker sandboxes)")
    p.add_argument("--max-sandboxes", type=int, default=3)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sample-timeout-sec", type=int, default=1200)
    p.add_argument("--max-turns", type=int, default=40, help="Claude Code --max-turns")
    a = p.parse_args(argv)

    out = assert_outside_repo(pathlib.Path(a.out_dir), REPO)
    launch = claim_launch_folder(out / LAUNCHES / timestamp_run_id("launch"), exact=True)
    rel, model_env = SOLVERS[a.harness]
    fname, fn = rel.split("@")
    solver = f"{HERE / 'inspect_solver' / fname}@{fn}"

    env = {**DEFAULTS[a.harness], **os.environ}
    env["PYTHONPATH"] = str(REPO)
    env["GAIA_HARNESS_RUN_ROOT"] = str(launch / "run_root")
    env[LAUNCH_ROOT] = str(launch)
    env["GAIA_SAMPLE_TIMEOUT_SEC"] = str(a.sample_timeout_sec)
    env["GAIA_CLAUDE_MAX_TURNS"] = str(a.max_turns)
    if model_env and a.model:
        env[model_env] = a.model

    cmd = [
        sys.executable, "-m", "inspect_ai", "eval", "inspect_evals/gaia",
        "-T", f"subset={a.subset}", "-T", f"split={a.split}",
        "--solver", solver,
        "--max-samples", str(a.max_samples),
        "--max-sandboxes", str(a.max_sandboxes),
        "--log-format", "json", "--log-dir", str(launch / LOG_FOLDER),
    ]
    sample_ids = str(a.sample_id or "").strip()
    if sample_ids:  # resume a specific subset of remaining tasks (mirrors run_gaia)
        cmd += ["--sample-id", sample_ids]
    else:
        cmd += ["--limit", str(a.limit)]
    print(f"[run_harness] {a.harness} model={a.model or '(default)'} subset={a.subset} -> {launch}")
    try:
        manifest = _admit(a, out, launch, cmd, env)
        _publish_current(out, launch)
        with finalize_run_manifest(launch / "run_manifest.json", manifest) as final:
            code = int(subprocess.run(cmd, env=env).returncode)
            summary = record_inspect_logs(manifest, out, launch)
            outcome, exit_code = classify_inspect_outcome(summary, code)
            if outcome == "completed" and manifest["extra"]["selection"].get("requested_but_not_selected"):
                outcome, exit_code = "unattempted_samples", 1
            final.update({"outcome": outcome, "exit_code": exit_code, "harness_exit_code": code,
                          "inspect_eval": summary})
            if outcome != "completed":
                print(f"[run_harness] this run is not a complete result: outcome={outcome}", file=sys.stderr)
            return exit_code
    finally:
        _publish_current(out, launch)


if __name__ == "__main__":
    raise SystemExit(main())
