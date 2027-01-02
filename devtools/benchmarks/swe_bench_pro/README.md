# SWE-bench Pro

- **`v2/`** measures an agent on SWE-bench Pro V2 (642 tasks, HARD-51) under its locked protocol, on Harbor.
  Method and limits: [METHODOLOGY.md](METHODOLOGY.md).
- **Everything else is v1**, frozen: our published pair and the evolution experiment `e1v2/` were made with it
  ([below](#v1-the-published-pair-and-e1v2)). A V2 number does not compare with a v1 number.

## Run V2

You need Docker with the `compose` and `buildx` plugins on Linux x86-64, Harbor, the release, and an API key made for
this run: either agent calls the model from inside the task container, so the key goes there too. It needs at least 20
characters, also for a server that checks none ([why](METHODOLOGY.md#2-the-locked-protocol)).

```bash
uv tool install 'harbor==0.32.0'
git clone https://github.com/scaleapi/SWE-bench_Pro-os ~/SWE-bench_Pro-os
git -C ~/SWE-bench_Pro-os checkout 66f92766bba642462d4bbe5479e83f91f9211862

export OPENAI_API_KEY=... OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1
bench() { python devtools/benchmarks/swe_bench_pro/v2/run_v2.py --v2-root ~/SWE-bench_Pro-os/v2 \
            --set hard51 --model openai::gpt-5.6-luna --effort high "$@"; }

bench --agent ouroboros --per-task-usd 5 --run-root ~/bench_runs/luna-hard51/ouroboros --dry-run
bench --agent ouroboros --per-task-usd 5 --run-root ~/bench_runs/luna-hard51/ouroboros
bench --agent codex                      --run-root ~/bench_runs/luna-hard51/codex
```

The last two commands are the pair: the same tasks, model, effort and endpoint in Ouroboros and in the release's own
Codex agent. Run both, or the number says nothing about the harness. Take a model that this Codex (0.155.1) knows:
GPT-5.4, 5.5, 5.6 Luna, Sol, Terra or GPT-6 Astra. Codex uses OpenAI's Responses API. Ouroboros does so only with
`OPENAI_API_SURFACE=responses` in the shell ([more](METHODOLOGY.md#5-the-pair)).

| Option | |
| --- | --- |
| `--set full`, `--set hard51`, `--task ID` (repeatable), `--tasks-file FILE` | What to solve |
| `--model` | A route as in Ouroboros: `openai::<model>`, `openai-compatible::<model>`, or an OpenRouter id for Ouroboros alone. A provider that signs in at another host than its model's cannot work behind the closed network. An OpenRouter id is called at OpenRouter alone, and the launcher refuses it when the shell has another `OPENROUTER_BASE_URL`: a model of your own router is `openai-compatible::<model>` |
| `--per-task-usd` | Spending limit of one task. Required for Ouroboros. The Codex agent has none, only the 50 minutes |
| `--tariff` | Supply missing prices as JSON in USD per million tokens, e.g. `'{"input":1,"cache_read":0.1,"cache_write":1.25,"output":5}'`. All four rates are required. |
| `--dry-run` | Needs no key. Checks the release, the selection, the route and the price, then prints the Harbor commands and the spending limit for one pass |
| `--n-concurrent` | Trials at once. Each may use 1 CPU and 4 GB |
| `--retry-broken` | Does again every attempt that infrastructure or the provider ended, whatever its verdict |

A launch checks the release, proves the sandbox closed, lets the agent solve, grades every patch again on a clean
image and prints both numbers. **After a stop, repeat the command.** It starts new Harbor jobs for what is still missing
and leaves the earlier ones as they are. Leave the Ouroboros checkout as it is until the run is complete. The
launcher exits with 0 for a complete run, 1 for an incomplete run, 2 for a configuration refusal and 130 on interruption.

```bash
python -m devtools.benchmarks.swe_bench_pro.v2.report ~/bench_runs/luna-hard51/ouroboros   # where a run stands
```

| In the run folder | |
| --- | --- |
| `report.json` | Both numbers over all assigned tasks, statuses, broken attempts, spend |
| `result_index.jsonl` | One row per assigned task |
| `run_manifest.<launch>.json` | What each launch ran: commands, release, sandbox check, price, Ouroboros commit |
| `run_configuration.json`, `images.json` | What every answer here was made with, the source of Ouroboros included; the digest of each image tag at the start |
| `jobs/solve_<launch>`, `jobs/regrade_<launch>.<n>` | Harbor's own job folders, new ones for each launch: patches, logs, traces, verdicts |

| File in `v2/` | |
| --- | --- |
| `run_v2.py` | The launcher |
| `agent.py` | Ouroboros in the task container, on the shared Harbor agent (`../harbor_agent/`), with the patch capture |
| `dataset.py` | The pinned release and the selection |
| `probe.py`, `sandbox_probe.py` | The sandbox check: the release's probes and our own |
| `report.py` | The numbers |

## v1: the published pair and `e1v2/`

Ouroboros 58.2% and Codex CLI 59.4% on 655 matched tasks of the first release come from this code. Its method is in
[METHODOLOGY_V1.md](METHODOLOGY_V1.md). It uses the evaluator of `SWE-bench_Pro-os` and a patch JSON of its own.

- `capture_patch.sh` captures a task-repository patch with untracked text files,
  filters environment junk, drops binary blobs, and requires an explicit output
  path outside the Ouroboros repo.
- `grade_pro.py` invokes the official Pro evaluator when `--skip-run` is not
  supplied, then aggregates official per-instance outputs. The assignment ledger
  supplies the raw denominator, and each evaluation receipt binds its output
  to the same patch bytes, capture attempt and model label. `--skip-run` marks
  missing, partial and unbound outputs ungraded. Without an assignment ledger
  the raw score is unknown; submitted-patch statistics are separate. Provider
  failures are shown alongside the score even when their patch passed. If a
  task was retried, the report labels the result an assigned-task score and
  leaves Pass@1 unset.
- `e1v2/` contains the persistent-agent evolutionary harness: sequential Pro
  tasks with carried Ouroboros data/source volumes and native post-task
  evolution between tasks. It also offers an OPTIONAL, default-OFF pre-task
  evolution phase (`run_pro.py --pretask-evolution`; see `e1v2/README.md`
  §Pre-task evolution) — the baseline path is unchanged when the flag is absent.
- `task_order_pro_70.csv` records the 70-task order plus the frozen E0 baseline
  verdicts used for E1v2 comparisons.

The aggregation in `grade_pro.py` is not replacement scoring. The official Pro
eval output remains the source of truth.

`run_pro.py` keeps `ledger.jsonl`, one row for every task the run was asked to solve. `e1v2/build_predictions.py`
exports a subset and writes `<predictions>.ledger.jsonl` beside it.

If both `<predictions>.ledger.jsonl` and `ledger.jsonl` exist, `grade_pro.py`
requires `--ledger`. Choose the capture or subset ledger for that export, or
the run ledger for the whole run. Repeat the option only for disjoint shards.
`run_pro.py --reset-state` archives the default prediction file and all three
companions together.

`capture_patch.sh` deliberately keeps source/config fixes such as `setup.py`,
`pyproject.toml`, and lockfiles. It filters environment junk and binary blobs,
not broad config-like paths.

`evolve_pro.py` was removed after v6.26. It used external workspace tasks, which
structurally suppressed cross-task self-evolution in older Ouroboros releases.
Use `e1v2/run_pro.py` / `e1v2/auto_run.py` for evolutionary runs.

### Building the `oboros-env` volume (self-contained prerequisite for solve runs)

`e1v2/run_pro.py` mounts a read-only Docker volume `oboros-env` into each task image
at `/opt/miniconda3/envs/oboros`; that volume supplies the Python interpreter and
Ouroboros's third-party dependencies (the agent SOURCE is seeded separately into
`/obo-repo` and imported via `PYTHONPATH`, so the volume holds DEPENDENCIES ONLY).
`build_env_volume.sh` builds it self-contained from this repo's `requirements-runtime.lock`:

```bash
devtools/benchmarks/swe_bench_pro/build_env_volume.sh            # idempotent; no-op if ready
devtools/benchmarks/swe_bench_pro/build_env_volume.sh --rebuild  # force a clean rebuild
```

It creates a conda env directly at the volume prefix (self-contained, mountable into
arbitrary glibc `jefzda/sweap-images` task images) and builds for `--platform linux/amd64`
to match those images. Run it from a clean checkout (a dirty tree would bake uncommitted
edits' deps into the measured env). On macOS/Colima the source path must be under a
host-mounted directory (e.g. `/Users/...`), not `/tmp`.

### Transport, resilience, and reward-hacking guards

- **musl/Alpine images (install-in-image fallback).** glibc images use the prebuilt
  `oboros-env` volume. For musl images (`oboros-env-musl` is unreliable — musllinux wheels
  for tree-sitter et al. are often missing), `run_pro.py` instead sets `OBO_INSTALL_IN_IMAGE=1`
  and `entrypoint_pro.sh` installs Ouroboros into the task image at container start (venv from
  the mounted clean source, `pip install -r requirements-runtime.lock` with a graceful tree-sitter
  fallback — code-intel degrades to string search, the solve still runs). This mirrors the
  Terminal-Bench installed-agent transport and removes the musl-skip class.
- **Crash/teardown resilience.** `run_pro.py` captures `patch.diff` and writes the
  `timeline.jsonl`/`predictions.jsonl` row **before** the post-solve teardown (volume dump +
  next image pull), and its docker cache-load/inspect ops are timed. `auto_run.py` has
  `--task-wall-timeout` (default 9000s): if one task overruns, it kills `run_pro` + the
  `obopro-*` container and continues — the captured patch is already on disk and recorded
  LEGIT, so a colima teardown stall no longer hangs the whole run or triggers a needless
  re-pull/re-solve. Resume accepts only the recorded answer matching the attempt,
  base commit and configuration, a genuine empty patch included. A loose historical patch stays untouched;
  use a new run directory instead of assigning it a model from today's flags.
- **Gold-history strip (issue #93, OPEN/unpatched).** Public `jefzda` images carry future git
  history, so `git show <fix>` / `git log --all` / tags can leak the gold solution.
  `entrypoint_pro.sh` strips it before the agent starts (detach at `base_commit`, delete all
  other refs/tags/remotes, expire reflog, `gc --prune=now`); residual reachability is
  **warn-only** (`OBO_STRIP_GOLD_HISTORY=0` disables). Strip the history for any publishable
  comparison, or scores are inflated/incomparable.
- **Operator note:** do not run a solve (`run_pro`/`auto_run`) in parallel with `grade_pro.py`
  on the SAME colima/docker daemon — concurrent docker load is the contention that triggers
  teardown stalls. Use separate daemons or serialize solve and grade.

### Single-task smoke

- Eval pipeline (no env volume needed): build a gold prediction from the evaluator's
  `helper_code/sweap_eval_full_v2.jsonl` `patch` field and run `grade_pro.py`. A gold
  patch must resolve (all `FAIL_TO_PASS` + `PASS_TO_PASS` pass).
- Full solve: `build_env_volume.sh`, then `e1v2/run_pro.py --start 1 --limit 1 --baseline
  --reset-state --solve-model <model>`, then `grade_pro.py` on the produced patch.
- The Docker SDK used by the official evaluator ignores `docker context`; on Colima set
  `DOCKER_HOST=unix://$HOME/.colima/default/docker.sock` for `grade_pro.py`.
