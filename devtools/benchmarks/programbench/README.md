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

# Settings: a fresh install plus the deviations of settings_base.json, each with its
# reason in the template's "_why". Render them into a NEW data root's settings file
# before starting the server (the command refuses to replace a file; add the real
# provider key to the rendered file yourself, never commit it):
python -m devtools.benchmarks.common.run_profile render \
  devtools/benchmarks/programbench/settings_base.json \
  --output "$OUROBOROS_DATA_DIR/settings.json" --no-web
#
# settings_base decisions:
# - OUROBOROS_TASK_REVIEW_MODE=required so the host's result review runs at delivery on
#   headless bench tasks and its findings reach the agent before the answer is delivered.
# - OUROBOROS_RUNTIME_MODE=pro (container bench), OUROBOROS_MAX_WORKERS=4,
#   OUROBOROS_MAX_ROUNDS=1000, OUROBOROS_EFFORT_TASK=high.
# - The solve task itself disables claude_code_edit (house rule: benches measure
#   the single-model Ouroboros harness, not an external coding agent).
# - Active model slots pin openai/gpt-5.5. OUROBOROS_SUBAGENTS contains one
#   api_model row on that exact route plus reviewer seats on it with the explicit
#   "delivery": "packet" (required, see Invariants). Preflight requires a declared Main or
#   --solve-model, then fetches the target server's /api/settings and binds the
#   manifest to that effective actor and reviewer/local-route projection;
#   missing/different target state refuses before
#   instance discovery or paid work. The id must exist in the OpenRouter catalog
#   (there is no openai/gpt-5.5-mini there — it 400s on every task).
# - Everything the template leaves out is a fresh install's value (Safety light,
#   Low context, no post-task evolution, cloud routing).
# - --no-web adds the settings half of the no-web profile: no starter skill on the
#   clean data root (OUROBOROS_STARTER_SKILLS=[]), provider search off, MCP off.

# Terminal 1 — source server (not the desktop app; the sandboxed desktop cannot
# see bench_runs/ workspaces)
python server.py --host 127.0.0.1 --port 8770

# Terminal 2 — smoke (3 easy tasks)
python devtools/benchmarks/programbench/run_programbench_e2e.py \
  --difficulty easy \
  --slice 0:3 \
  --solve-model openai/gpt-5.5 \
  --eval \
  --settings-path "$OUROBOROS_DATA_DIR/settings.json" \
  --server-data-root "$OUROBOROS_DATA_DIR" \
  --ouroboros-url http://127.0.0.1:8770
```

Before instance discovery the runner reads back what the server at
`--ouroboros-url` serves (a direct request: no proxy, no redirect) and compares
it with the settings file the server was started on. `run_manifest.json` carries
the result as `extra.server_observation`: typed public values, mismatches and any
web route still open (a starter skill set, an installed networked skill, provider
search, MCP, an `:online` model, a subscription engine). A differing chosen value,
another data root (`--server-data-root`) or an open web route refuses the run
(exit code 2, `extra.refusal.stage` = `server_observation`) before any paid work.
Each solved row keeps a `task_receipt` in its details: the model the task's own
record names and whether its contract withheld the requested tools.

Tools and egress are separate. The task body sets `allowed_resources` web and
network to false, which refuses such a call at dispatch, and withholds the shared
no-web tool list so those tools are not offered at all. A shell command's network
belongs to the container: the cleanroom backend runs with `--network none`. The
server process itself keeps the host's network to reach the model provider.

Useful flags:

- `--instance-id <id>` — single task
- `--solve-model <id>` — expected measured model; validated against both
  `--settings-path` and the target server's `/api/settings`
- `--dry-run` — prepare Docker and `ouroboros_task_body.json` in a separate
  `dry_run_*` folder under the run id. The printed path holds the preview.
  You can reuse the id for a solve with different settings.
- `--skip-pull` — reuse already-pulled images
- `--run-id <id>` — names the run folder. An id used before continues that run: finished
  tasks are skipped, a running one is re-attached, the rest are solved. The configuration
  must be the same (see **One folder, one configuration** below)
- `--redo-existing` — record the selected tasks, then archive each old submission as
  `replaced_submission_<time>.tgz` after its previous task settles or is confirmed absent.
  After interruption, resume with the same selection to finish archiving before solving.
  Cannot be combined with `--dry-run`.
- `--timeout-sec 21600` — per-task wall clock (default; matches official 6h budget)
- `--cpus 4 --memory 16g` — container resources (lower than mini-swe baseline for Mac)

### Prepare-only (`run_programbench.py`)

Writes `ouroboros_task_body.json` and packages an existing workspace when you already
have a running cleanroom container. Does not submit to the gateway, so it has no
server to read back: its manifest says `extra.server_observation.available = false`
with reason `prepare_only_no_server`. Whoever submits that body owns the check.
Choose a separate run id for manual packaging so those answers cannot enter
an end-to-end run or a prepared export.

### Export (`export_programbench_submissions.py`)

For a targeted `programbench eval`, give `--source-run-id` and `--dest-run-id`
distinct names under `bench_runs/programbench/`. Use a new or empty destination.
`--overwrite` refuses solve folders, including those with only a nested task
checkpoint. It stages the complete export, then moves the previous export and
scores to a sibling folder named in `export_manifest.json` as `archived_run`.
Only the selected submissions present in the source enter the new folder.
`instance_order.json` keeps the whole selection and `missing_ids` lists its gaps.
Finish any interrupted redo in the source first.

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
- **Checkpoints**: each poll saves the task result atomically. If task creation
  returns HTTP 503 with `status=unconfirmed` and a task id, the runner records
  the id and leaves the cleanroom running. Resume with the same `--run-id` to
  check that task. Until it appears, even a 404 leaves the checkpoint in place
  and blocks a redo. Container names include the run folder.
- **One folder, one configuration.** Resume and `--redo-existing` compare the checkout,
  server address and attested runtime version, model, timeout and cleanroom settings.
  Equivalent protected paths and resource limits compare equal (`/workspace/x` and `x`,
  `16g` and `16384m`). The private `run_configuration.json` also holds a digest of
  the server's observed settings and routing, including role options, endpoints,
  OpenRouter rules and the server's reported checkout revision. Raising `TOTAL_BUDGET`
  alone lets the same run continue. If results lack a matching readable v4 record,
  choose a new run id. A refusal names only the differing fields. Keep the configuration
  file private alongside the raw manifests and logs.
- **Status inference**: terminal detection reads the payload's explicit `status`
  against the settled set (`completed/failed/cancelled/rejected_duplicate`) and
  infra failures are classified from `reason_code`/`outcome_axes.execution`
  (harbor-adapter pattern) — never heuristics over error text.

## Invariants

- Each `--eval` runs the official CLI on a fresh `eval_attempt-*` folder containing
  only submissions from this selection, including those reused on resume. Use
  that folder for `programbench info`. The exact commands and unmodified output
  stay in `programbench_eval_result.json`.
- Read `extra.evaluation_coverage` in the manifest alongside the official score.
  It counts all assigned tasks and submitted answers. A per-task JSON file in
  the fresh folder with a numeric `score` from 0 to 1 establishes an observed
  evaluation, including a zero. `unknown_ids` lists submissions without such
  evidence. `missing_ids` lists tasks with no submission. Neither group gets
  a local score.
- Use `task_cleanroom` task images; do not score locally.
- Tool execution for the benchmark workspace runs in a no-network Docker backend.
- Reference binaries are declared through `resource_policy.protected_artifacts`:
  execute is allowed; byte reads, copy/hash/static introspection/tracing/debugging are denied.
  The policy binds the work's tools. A file-reading reviewer brings its own, which do not carry
  it. Local and server preflight therefore require a nonempty automatic pool of enabled
  packet reviewers. This check covers the marked pool only. An explicitly named adviser
  in `review_change` can still retrieve files if its unmarked actor uses native delivery.
- Submission artifact is `<run>/<instance_id>/submission.tar.gz`. It appears only when
  packaging has finished, so an interrupted one is never taken for a solved task.
- Sidecars (`run_manifest.json`, `result_index.jsonl`) are audit artifacts only.
- **`result_index.jsonl` is APPEND-ONLY (v6.75.0).** EVERY row — processed and skipped
  alike — is appended the moment it exists, at the run root AND in the instance dir, so a
  resumed instance's own history contains its skip event. For one launch match
  `details.launch_id` with `run_manifest.json` → `extra.launch_id`. Start with
  `requested_task_ids` and leave gaps for missing rows. After an interruption an
  instance's last row may belong to an earlier launch.
- **Manifest first.** Each launch records its selector and seed check before discovery
  (`--allow-dirty-seed` permits an unclean checkout). A solve checks the server's
  `runtime_version` against `--repo-dir`. `OBO_ALLOW_EVOLVED_VOLUME=1` permits version
  skew for a new run. Resume still requires the same server version. In a used folder
  a refused launch keeps its own `run_manifest_<time>.json`, leaving the previous
  `run_manifest.json` and `instance_order.json` intact. An accepted launch stages
  its selection and keeps an exact copy of the prior manifest before atomically
  replacing `run_manifest.json`. The runner refuses a symbolic link at this path.
  It adds counts and evaluation status when the launch ends.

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
