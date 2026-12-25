# ProgramBench

Ouroboros adapter for official [ProgramBench](https://github.com/facebookresearch/programbench)
cleanroom execution. Scoring always goes through the official `programbench` CLI.

## Modes

### End-to-end (`run_programbench_e2e.py`)

Full harness: pull `task_cleanroom_v6` image, seed a host workspace, start a no-network
Docker backend, submit an Ouroboros task with `executor_ref` + `protected_artifacts`,
wait for completion, write `submission.tar.gz`, optionally run `programbench eval`.

```bash
cd <workspace>/repo
source .venv/bin/activate
export OUROBOROS_REPO_DIR=<workspace>/repo
export OUROBOROS_DATA_DIR=<workspace>/data
export OUROBOROS_BENCH_RUNS_ROOT=<workspace>/bench_runs

# Model slots: the server reads OUROBOROS_DATA_DIR/settings.json. For a pinned
# ProgramBench profile merge devtools/benchmarks/programbench/settings_base.json
# into data/settings.json before starting the server (secrets are blanked in the
# template; add the real provider key yourself, never commit it).
#
# settings_base decisions:
# - OUROBOROS_TASK_REVIEW_MODE=required so the host's result review runs at delivery on
#   headless bench tasks and its findings reach the agent before the answer is delivered.
# - OUROBOROS_RUNTIME_MODE=pro (container bench), OUROBOROS_MAX_WORKERS=4,
#   OUROBOROS_SAFETY_MODE=light.
# - The solve task itself disables claude_code_edit (house rule: benches measure
#   the single-model Ouroboros harness, not an external coding agent).
# - Active model slots pin openai/gpt-5.5, local routing is explicitly off,
#   OUROBOROS_SUBAGENTS contains one api_model row on that exact route plus packet
#   reviewer seats on it (required, see Invariants). Preflight requires a declared Main or
#   --solve-model, then fetches the target server's /api/settings and binds the
#   manifest to that effective actor and reviewer/local-route projection;
#   missing/different target state refuses before
#   instance discovery or paid work. The id must exist in the OpenRouter catalog
#   (there is no openai/gpt-5.5-mini there — it 400s on every task).

# Terminal 1 — source server (not the desktop app; the sandboxed desktop cannot
# see bench_runs/ workspaces)
python server.py --host 127.0.0.1 --port 8770

# Terminal 2 — smoke (3 easy tasks)
python devtools/benchmarks/programbench/run_programbench_e2e.py \
  --difficulty easy \
  --slice 0:3 \
  --solve-model openai/gpt-5.5 \
  --eval \
  --ouroboros-url http://127.0.0.1:8770
```

Useful flags:

- `--instance-id <id>` — single task
- `--solve-model <id>` — expected measured model; validated against both
  `--settings-path` and the target server's `/api/settings`
- `--dry-run` — docker + `ouroboros_task_body.json` only (no solve)
- `--skip-pull` — reuse already-pulled images
- `--redo-existing` — rerun even when `submission.tar.gz` exists (clears the task checkpoint)
- `--timeout-sec 21600` — per-task wall clock (default; matches official 6h budget)
- `--cpus 4 --memory 16g` — container resources (lower than mini-swe baseline for Mac)

### Prepare-only (`run_programbench.py`)

Writes `ouroboros_task_body.json` and packages an existing workspace when you already
have a running cleanroom container. Does not submit to the gateway.

### Export (`export_programbench_submissions.py`)

Copies `submission.tar.gz` files into a minimal eval-compatible tree for targeted
`programbench eval` runs.

## Budget and pacing

The task body carries `metadata.budget_profile` (see `schemas.programbench_budget_profile`);
`POST /api/tasks` normalizes it additively into `task_contract.budget_profile`
(there is deliberately no top-level `task_contract` field on the gateway):

- `improvement_policy=fixed`, `max_improvement_passes=6` (accepted by the contract and inert: the result review
  reads no task-local pass count and the run pins `OUROBOROS_REVIEW_MAX_CYCLES=unlimited`;
  the legacy `until_deadline` alias and `stall_rounds_threshold` knob were removed in ABI 7.0, Q10=A),
  `reserve_finalization_pct=15` (0–100 pct).
- The 6h official budget flows through the body's `timeout_sec` (gateway →
  `deadline_at`); round caps come from settings (`OUROBOROS_MAX_ROUNDS`).

## Reliability (lessons from the 0/5 debug run)

- **Model-id preflight**: direct-provider routes reject legacy `provider/model`
  ids (they need `provider::model`). The runner validates every configured model
  slot via the runtime's `migrate_model_value` before any task burns and fails
  fast with the exact remediation. With an OpenRouter key, `provider/model` is
  canonical and left untouched.
- **Checkpoints**: `submit_and_wait` persists the latest task result to
  `<instance>/ouroboros_task_checkpoint.json` atomically on every poll; a
  restarted harness re-attaches to the recorded task_id instead of re-submitting,
  so a crash or client timeout does not discard hours of in-flight agent work.
- **Status inference**: terminal detection reads the payload's explicit `status`
  against the settled set (`completed/failed/cancelled/rejected_duplicate`) and
  infra failures are classified from `reason_code`/`outcome_axes.execution`
  (harbor-adapter pattern) — never heuristics over error text.

## Invariants

- Use official `programbench` CLI for evaluation and summaries.
- Use `task_cleanroom` task images; do not score locally.
- Tool execution for the benchmark workspace runs in a no-network Docker backend.
- Reference binaries are declared through `resource_policy.protected_artifacts`:
  execute is allowed; byte reads, copy/hash/static introspection/tracing/debugging are denied.
  The policy binds the work's tools. A file-reading reviewer brings its own, which do not carry
  it. Local and server preflight therefore require a nonempty automatic pool of enabled
  packet reviewers. This check covers the marked pool only. An explicitly named adviser
  in `review_change` can still retrieve files if its unmarked actor uses native delivery.
- Submission artifact is `<run>/<instance_id>/submission.tar.gz`.
- Sidecars (`run_manifest.json`, `result_index.jsonl`) are audit artifacts only.
- **`result_index.jsonl` is APPEND-ONLY (v6.75.0).** EVERY row — processed and skipped
  alike — is appended the moment it exists, at the run root AND in the instance dir, so a
  resumed instance's own history contains the skip event that explains the gap. Before this the run root ledger was one
  whole-file rewrite at the very end, so a crash discarded every completed instance and a
  resume silently replaced the previous run's history. Consequences for readers: a resumed or
  re-done instance appears MORE THAN ONCE, so **dedup by `instance_id` and take the LAST
  row**; the file is run history, not a set. The denominator still comes from the requested
  selection (`run_manifest.json` → `requested_task_ids`), never from the line count.
- **`run_manifest.json` is written FIRST (v6.75.0)**, right after selection and before the
  first instance — it carries the shared seed-provenance gate
  (`benchmark_run_manifest(require_clean=True)`, escape `--allow-dirty-seed`) plus the
  runtime attestation of the server named by `--ouroboros-url` (the HTTP `runtime_version`
  and the local HEAD of `--repo-dir`; a skew hard-stops unless `OBO_ALLOW_EVOLVED_VOLUME=1`).
  It is written to disk as soon as it is built, so a refusal after admission still leaves a
  durable record of what was refused, and it is rewritten at the end with the eval status and
  the completed/failed counts. Previously
  it was written only after every instance AND the official eval, i.e. after all the spend,
  so the gate could not stop an unreproducible run.

## Mac notes

ProgramBench images are `linux/amd64` only. On Apple Silicon use Docker Desktop or
Colima (`colima start --arch x86_64 --cpu 4 --memory 16`) with
`DOCKER_HOST=unix://$HOME/.colima/default/docker.sock` if needed. The e2e runner
auto-sets `DOCKER_HOST` when a Colima socket is present.

Use the **source** Ouroboros server on port **8770** for benchmarks. The packaged
desktop app on 8765 is sandboxed and cannot access `bench_runs/` workspaces.

Official `programbench eval` needs **Python 3.11+** (`typing.Self`). The adapter
auto-picks `python3.12`/`python3.11` with `programbench` installed, or set
`PROGRAMBENCH_PYTHON=/path/to/python3.11`. Eval defaults to `--docker-cpus 4`
(override with `PROGRAMBENCH_DOCKER_CPUS`).

Run dirs default under `bench_runs/`; set `OUROBOROS_BENCH_RUNS_ROOT` to redirect
(the test suite pins it to a temp dir so runs never leak into a developer's
`bench_runs/`).

## Full-run gate (gate-20, v6.56.0) — operator methodology

This is an **operator procedure**, not an automatic runner feature: the
ProgramBench runner has no built-in gate, and the steps below are enforced by
the operator (and the campaign watcher) around a normal run, not by
`run_programbench_e2e.py` itself.

Begin a full 200-task run with a 20-task calibration gate: the 10 smoke tasks
plus 10 unseen tasks. Score PAIRED per-task against the official leaderboard's
per-task results (matched by instance id), not aggregate-vs-aggregate. Pass
criteria: paired mean on these 20 >= the reference harness's paired mean on the
same 20, AND not worse than the Codex baseline on the shared subset. On PASS,
continue to the full 200; on FAIL, the operator stops the run and reports (on an
overloaded host, pause instead of failing — attach load data — and re-run when
contention clears). Record the gate result, task list, and per-task pairs
alongside the run so a published 200-task number can always be traced back
through its gate.
