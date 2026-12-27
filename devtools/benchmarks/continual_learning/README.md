# CL-Bench (continual-learning-bench) launcher

Launcher wrapper for running Ouroboros on **CL-Bench**
(continual-learning-bench.com, arXiv 2606.05661) — a benchmark that feeds a
system a **strictly sequential** stream of task instances and measures
continual learning: a memoryless *stateless* baseline vs a *stateful* rollout
where one persistent system carries state across the whole ordered sequence.
For Ouroboros the carried state is its **native memory** (scratchpad /
knowledge), which is the point of running this bench: runs go against a live
agent with memory ON, evolution OFF by default.

See `METHODOLOGY.md` for what the benchmark measures, official scoring, our
scaffold disclosures, the known failure taxonomy, and honest limits.
See `RUNBOOK.md` for the field-tested at-scale operating recipe (VM memory
sizing, mandatory companion daemons, one-seed vs leaderboard-submission flow,
known loss classes).

## External runner REQUIRED (not vendored)

This directory contains only the launcher. The benchmark itself — tasks,
scoring, schedules, and the in-runner Ouroboros adapter — lives in the
external `continual-learning-bench` repository and must be obtained
separately:

- The runner repo provides `run_benchmark.py`, `src/`, `schedules/`, and the
  official analysis scripts (`scripts/analyze_final_results.py`,
  `scripts/generate_leaderboard.py`).
- The **Ouroboros adapter** is the `src/systems/ouroboros/` subtree of that
  repo (`system.py`, `_launcher.py`, `_docker_launcher.py`,
  `run_clbench_bridge_agent.py`, `clbench_step_shim.py`). The v6.71.1
  reference campaign pinned it at commit `3ec3761` (adds a network-outage
  hold that pauses the scope clock instead of forfeiting questions, a
  format-repair round that re-emits a prose-final answer as typed JSON in the
  same container, an `OUROBOROS_REVIEW_MAX_PASSES` override, and
  extra-overrides passthrough); a full copy ships in the run handoff bundle
  (`clbench-671-full-2026-07-21.tar.gz`, under
  `bench-config/external-adapters/ouroboros/`) together with the adapter's own
  METHODOLOGY. If the adapter is missing from your checkout, restore it from
  that bundle.
- The adapter needs a **dedicated Ouroboros clone** (`--ouroboros-clone`, never
  the LIVE repo — `$OUROBOROS_REPO_DIR`; a pinned seed IS allowed to be the
  checkout you launched from) whose `devtools/benchmarks/common/server_runner.py` it
  imports, plus (docker path) the `clbench-ouroboros:dev` image and the
  runner-side `clbench_skill/remote_work` skill source (renamed from
  `clbench_remote` 2026-07-09 — bench-identifying tells stripped from the
  agent-visible surface; same tools get_observation/submit_action).
- Run under a Python that has the runner's deps (litellm/pydantic/...) AND the
  Ouroboros deps; the launcher defaults to `<runner>/.venv/bin/python` when it
  exists.

The launcher fails loudly when any of these are absent; `--dry-run` works
without them.

A real launch also needs `operator_patches/clb_server_profile.v7149.patch` in the
runner checkout: with it the adapter starts each server on this run's settings and
sends no task until the server is read back. Without it, or with an earlier copy of it,
the launcher starts nothing and says why. The launcher and the patch are tested with made-up server answers only;
no external adapter has run with them yet.

## v6.56.0 operator patches for the pinned adapter

See `operator_patches/README.md` — three host/runtime incompatibilities of the
pinned external adapter with v6.56.0 (safety-lowering owner-guard, host-loopback
shim unreachability from Linux containers, rootful-daemon uid mismatch) and the
unified diffs that port it.

## Strictly sequential — parallelism is forbidden

Two separate knobs, deliberately kept apart:

1. **Cross-task order** is the benchmark. The stateful rollout MUST process
   instances strictly one-by-one (`--instance-workers 1`, the default; the
   launcher refuses more unless `--allow-parallel-baseline` is passed, and
   even then fan-out applies only to the per-instance-independent *stateless
   baseline* arm — each parallel worker boots its own container, so watch
   disk: the runner's default schedules carry `max_workers: 12` and that has
   filled a disk before).
2. **`max_workers` (settings template)** is the agent's *internal* worker
   pool — subagent decomposition WITHIN one task. It does not (and must not)
   create cross-task parallelism; it is disclosed as a scaffold parameter in
   the manifest. The validated at-scale value is **3** (not the earlier
   template's 4/10): pool size drives engine-container RSS, and larger pools
   OOM the Docker VM when several containers run concurrently — see
   `RUNBOOK.md` for the sizing formula and the failure signature.

## Launch

```bash
cd repo
# Dry run: manifest + rendered settings + exact planned runner argv, no spend.
python devtools/benchmarks/continual_learning/run_clb.py \
  --runner-path ~/continual-learning-bench \
  --ouroboros-clone ~/ouroboros-bench-src \
  --no-resume --dry-run

# Standard "clean path" (per-action, runner owns the loop) — DB domain, 1-seed smoke;
# add --no-docker for the host engine:
python devtools/benchmarks/continual_learning/run_clb.py \
  --runner-path ~/continual-learning-bench \
  --ouroboros-clone ~/ouroboros-bench-src \
  --path standard --no-resume --domain database_exploration --runs 1

# Bridge path, plan only (whole-question; the shape of the reference full40 2026-07-01 run):
python devtools/benchmarks/continual_learning/run_clb.py \
  --runner-path ~/continual-learning-bench \
  --ouroboros-clone ~/ouroboros-bench-src \
  --path bridge --domain database_exploration \
  --phases stateless,stateful_noevo --num-instances 40 --dry-run

# The separate self-evolution experiment (METHODOLOGY.md §6 says how it differs):
python devtools/benchmarks/continual_learning/run_clb.py \
  --runner-path ~/continual-learning-bench \
  --ouroboros-clone ~/ouroboros-bench-src \
  --path standard --no-resume --evolution --cadence every_n:1 --runs 1

# Re-normalize an existing run dir:
python devtools/benchmarks/continual_learning/run_clb.py --collect-only bench_runs/continual_learning/<run>
```

A real bridge launch and conversation resume are refused for now; a dry run names the
reasons (METHODOLOGY.md §6).

Provider keys are taken from the environment first (`OPENROUTER_API_KEY`,
...), falling back to the live `data/settings.json` (not a key it keeps for a
built-in connection turned off there); they travel via the child environment
only and are never written into run artifacts (the rendered `_run_settings.json`
has all secret-shaped values and the added keys' rows blanked).

## Run layout (append-only, one fresh dir per launch)

An `--out-dir` that does not exist yet is used as named. One that exists, even empty, is left
as it is: the new launch, a dry run too, goes to exactly one new `attempt_<stamp>_<pid>/`
inside it, prints that path and names the requested folder in the manifest's `extra.requested_out_dir`. Pass the folder of one launch
to `--collect-only`.

```
bench_runs/continual_learning/continual_learning_<stamp>_<pid>/
  run_manifest.json     # provenance + template-fidelity report + disclosures
  _run_settings.json    # planned settings: a fresh install's plus named choices, no keys
  traces/               # bridge path: <condition>/<domain>/q###/{prompt.txt,task_outcome.json,...}
  runner_state/         # adapter sidecar ledgers + isolated engine run roots, each with
                        # server_observation.json: what its server served before the first task
  results.json          # means over assigned questions + memory/evolution effects
  result_index.jsonl    # denominator-preserving per-instance ledger
```

Official scoring authority stays with the external runner
(`normalized_reward_mean` via its analysis scripts); `results.json` is an
audit sidecar of raw per-instance rewards.

## Template fidelity (read the warnings)

With `clb_server_profile.v7149` the servers start on `_run_settings.json` and are
checked against it before the first task. For an adapter without it a dry run's
`fidelity` block says which settings it passes on, which it drops and which this
launcher cannot confirm. See METHODOLOGY.md §6.
