# Terminal-Bench 4.1 with Ouroboros

Both launchers default to `terminal-bench/terminal-bench@4.1.0`. They use the
[shared Harbor agent](../harbor_agent/README.md) through the same import path
that stored 2.1 jobs use. See [METHODOLOGY.md](METHODOLOGY.md) for what counts
as a comparable trial. Community submissions are [closed](https://github.com/harbor-framework/terminal-bench/blob/main/leaderboard/SUBMIT.md).
These commands write local files. They do not publish jobs.

## Plan a run

Start at the root of a clean checkout. Use a separate Harbor environment so the
old 2.1 installation stays on 0.18.0. The output must be outside the checkout
and outside the running product's data directory. This example needs no key.

```bash
H="$HOME/.venvs/harbor-tb41"
uv venv --python 3.12 "$H"
uv pip install --python "$H/bin/python" 'harbor==0.32.0'
T=devtools/benchmarks/terminal_bench
OUT="$HOME/bench-runs/tb41"
"$H/bin/python" "$T/run_tb.py" --harbor-bin "$H/bin/harbor" \
  --all-model openai::gpt-6-luna --reasoning-effort low \
  --run-root "$OUT/plan" --dry-run
```

`run_manifest.json` records the requested dataset, model, effort, Harbor version,
agent settings and output paths. `harbor_command.txt` points to the exact
`agent_job_config.<invocation>.json`. Only `--execute` starts Harbor trials.
Use a fresh output directory for each run. Check the planned model, cost limits,
dataset and resources before executing.
To stop a run, press Ctrl-C once, or send the launcher alone an INT or TERM, and wait: Harbor
stops its containers, and the launcher then records the trials there are. A signal to Harbor
as well, as from `systemctl stop` or `pkill`, would break off its cleaning up. A closed
terminal stops a run the same way unless `nohup` started it.

Try the installation on the run's own host first. It needs no key and calls no model,
and an image on which it fails would cost five zeros:

```bash
PYTHONPATH=. "$H/bin/harbor" run --dataset terminal-bench/terminal-bench-cpu-only@4.1.0 --install-only \
  --agent devtools.benchmarks.terminal_bench.harbor_installed_agent:OuroborosTerminalBenchAgent \
  --n-concurrent 1 --jobs-dir "$OUT/install" --yes
```

Harbor's table names the images that raised an exception.

| `run_tb.py --methodology` | Dataset and defaults |
| --- | --- |
| `tb4.1` (default) | `terminal-bench/terminal-bench@4.1.0`, 66 tasks, 5 attempts each. Three tasks need a GPU. |
| `tb4.1-cpu` | `terminal-bench/terminal-bench-cpu-only@4.1.0`, 63 tasks, 5 attempts each. Report this subset separately. |
| `tb2.1` | `terminal-bench/terminal-bench-2-1`, original job layout, Light defaults, task note and workspace setup. |
| `frontier-harness-v1.1` | `frontier-harness-eval/frontier-harness-v1.1`, four attempts, subagents and web retrieval. |

`--dataset` accepts an exact dataset name in both launchers. They know the 4.1 packages
only by the two names above and refuse another ref of them, such as `@latest` or a digest.
Use fully qualified task names for registry runs. For a ledgered one-task check on a trusted host,
supply a scoped key through the environment and set an independent spending cap.
The opt-in below exposes that key to the task container. Read
[Provider Secret Boundary](#provider-secret-boundary) first.

For a direct route without a usable catalog in the container, set `MODEL_PRICE` to
`input=...,cache_read=...,cache_write=...,output=...` with the applicable USD rates
per million tokens. Check the context tier and cache lifetime. A flat tariff
estimates ordinary text costs for this model only. The product limits in the
example apply inside each trial, and missing prices can leave calls uncounted.
See [Tracking costs without a catalog](../harbor_agent/README.md#tracking-costs-without-a-catalog).

```bash
OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1 TOTAL_BUDGET=3 OUROBOROS_PER_TASK_COST_USD=3 \
  "$H/bin/python" "$T/run_tb.py" --harbor-bin "$H/bin/harbor" \
  --all-model openai::gpt-6-luna --reasoning-effort low \
  --model-price "${MODEL_PRICE:?supply four rates for this model}" \
  --task terminal-bench/bun-sourcemap-leak --k 1 --allow-low-k \
  --run-root "$OUT/one-task" --execute
```

This is a diagnostic run. A single attempt cannot measure the harness.
For the common `result_index.jsonl` smoke format, use `run_harbor_smoke.py` with
`--model openai::gpt-6-luna --model-price "$MODEL_PRICE" --reasoning-effort low --task terminal-bench/bun-sourcemap-leak`
and the same Harbor binary, limits and opt-in. The smoke wrapper always selects a subset by default.

## Pair with Codex

To compare harnesses, run the **same dataset, model, effort and attempts** with
the same backend and resources. The following pair assumes a host that can run
all 66 tasks, approved spend for both runs and a scoped `OPENAI_API_KEY` already in
the environment. The full pair starts 660 trials. The one-task caps above are
local diagnostics. Account for each independent container's spending separately.

```bash
OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1 "$H/bin/python" "$T/run_tb.py" \
  --harbor-bin "$H/bin/harbor" --methodology tb4.1 --k 5 --n-concurrent 1 \
  --all-model openai::gpt-6-luna --reasoning-effort low \
  --model-price "${MODEL_PRICE:?supply four rates for this model}" \
  --run-root "$OUT/ouroboros" --execute
HARBOR_TELEMETRY=0 "$H/bin/harbor" run \
  --dataset terminal-bench/terminal-bench@4.1.0 --agent codex \
  --model openai/gpt-6-luna --agent-kwarg reasoning_effort=low \
  --agent-kwarg web_search=disabled -k 5 --n-concurrent 1 \
  --jobs-dir "$OUT/codex" --yes
```

Record the actual Codex CLI version and confirm model access before scaling up.
For a CPU comparison, change both the preset and the Codex dataset to the CPU
entries above. For a one-task plumbing check, use the diagnostic command and
add `--include-task-name terminal-bench/bun-sourcemap-leak` to Codex with `-k 1`.
Compare per-task rates with every assigned attempt in the denominator.

The two sides can call the model through different OpenAI APIs. Codex uses Responses. In a
container Ouroboros uses Chat Completions unless the run sets `OPENAI_API_SURFACE=responses`,
for example with `--agent-env`. Report which one was measured.

Ouroboros also ends a task at its own cost limits, which a fresh install has by default
and Codex does not. For an equal pair set `OUROBOROS_PER_TASK_COST_USD` and `TOTAL_BUDGET`
above what the dearest task can cost, and check that `reason_code_histogram` in the
ledger has no `budget_exhausted`.

## Short Summary

The current adapter runs **full Ouroboros inside each Terminal-Bench task
container**.

High-level flow:

1. Harbor creates the official Terminal-Bench task container.
2. The adapter uploads the product's source from this checkout into that
   container at `/opt/ouroboros-src`.
3. The adapter creates an isolated venv at `/opt/ouroboros-venv`.
4. The adapter installs Ouroboros from the uploaded source.
5. The adapter starts an in-container Ouroboros server/supervisor on
   `127.0.0.1:8765`.
6. The adapter submits the official Terminal-Bench instruction as an external
   workspace task, starting in the task image's working directory on 4.1.
7. Ouroboros solves the task using its normal runtime/tools.
8. On 4.1 Harbor transfers the declared artifacts to a separate verifier container.

This is intentionally **not** the old host-side terminal bridge. Ouroboros is
not asked to return one shell command per turn. It runs as normal inside the
task container.

## Why Installed Mode

The earlier adapter kept Ouroboros on the host and translated task state into a
JSON command loop. That made traces look artificially weak: Ouroboros saw a
terminal snapshot and had to return one shell command at a time.

The installed adapter evaluates Ouroboros more directly:

- each trial gets a fresh Ouroboros runtime;
- each trial gets a fresh `/logs/agent/ouroboros-data` data directory;
- the task workspace is passed as `workspace_root`;
- Ouroboros uses normal workspace tools and shell tools internally;
- Harbor still owns the task container and verifier.

## What Is Copied Into The Container

The product as its own wheel ships it (`pyproject.toml`, `[tool.hatch.build.targets.wheel]`)
goes to `/opt/ouroboros-src`. Repositories, caches, runtime data and files that look like
credentials stay behind. Since 2026-12-29 so do the tests and `devtools/`, where the agent
could read our own notes on the benchmark it is measured on.

So the benchmark container gets current code, but not the operator's main
Ouroboros memory, logs, task results, or chat history.

The host-side adapter writes `source-provenance.json` in the Harbor agent log
directory before upload. It records source commit/version, dirty-state counts,
and hashes; it does not store full diffs or secrets. Publishable runs should use
a clean source tree or preserve this provenance beside the Harbor output.

## Runtime State In The Container

The container is a fresh install configured by its environment; no settings file is handed
to it. Example (`--task-review-mode required` shown; the default is `auto`):

```text
OUROBOROS_REPO_DIR=/opt/ouroboros-src
OUROBOROS_DATA_DIR=/logs/agent/ouroboros-data
OUROBOROS_SETTINGS_PATH=/logs/agent/ouroboros-data/settings.json
OUROBOROS_RUNTIME_MODE=pro
OUROBOROS_TASK_REVIEW_MODE=required
OUROBOROS_SAFETY_MODE=light
OUROBOROS_MAX_WORKERS=4
OUROBOROS_MODEL_LIGHT=google/gemini-3.5-flash
OUROBOROS_WORKER_START_METHOD=spawn
```

**2026-11-12:** trials before the release that retires `OUROBOROS_REVIEW_ENFORCEMENT` ran it as
`blocking`; after it a review FAIL is shown to the agent, which decides. Those rows are a new
methodology, never compared with earlier ones.

This means:

```text
1 benchmark task = 1 fresh in-container Ouroboros = 1 unique ouroboros-data folder
```

The host `/Users/anton/Ouroboros/data` is not copied into the container.

A setting reaches the container from the first of these that names it: the launcher's own
flags and fixed benchmark values, `--agent-env`, the launch environment, the host settings
file. A file named by `--settings-path` supplies the run's profile. The
installation the launcher finds without being told lends only its connection, spending
limits and API reviewers; its other choices (context mode, efforts, review-cycle cap) stay
behind, and the container keeps a fresh install's values. The FrontierHarness preset reads
the found file whole. A shell started by a running Ouroboros carries that server's settings
in its environment, and the launch environment counts: `settings_source` shows it.
Leave background-work Safety at the fresh default. The fileless container does not support
lowering it via `--agent-env`: the adapter records the mismatch and refuses the trial before dispatch.

Harbor uses built-in connections only. A saved switch can withhold a disabled connection's
key. Named connection rows stay on the host. A model or reviewer that needs one stops the
launch, and `--agent-env OUROBOROS_CONNECTIONS=…` is refused before Harbor can save the rows.

## Provider Secret Boundary

Installed-container mode does not inject long-lived provider credentials into
Terminal-Bench task containers by default. If host settings or environment
contain provider keys, the adapter fails closed with a clear error instead of
starting a container that can expose those keys to in-container shell tools.

The intended durable solution is a reviewed host-mediated LLM bridge with scoped
task credentials. For trusted local smoke runs only, an operator may set:

```bash
OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1
```

Do not use that opt-in for publishable benchmark runs unless the task container,
logs, and output root are under operator control and the risk is explicitly
accepted.

## Task instruction and services

On 4.1 the launcher sets `instruction_suffix=""` and neutral task labels, because
the product shows them to the model. The task text gets no integrity or retrieval
paragraph. When Harbor supplies a skills directory, the shared agent appends its
location. The trial records the instruction in
`agent/instruction.txt` and any additions in `agent_result.metadata.instruction`.
The Playwright MCP endpoint on `medical-claims-processing` comes from the
task itself. Enabling it does not open other web tools.

The historical 2.1 and FrontierHarness defaults retain the benchmark integrity
paragraph. FrontierHarness also keeps its retrieval instructions when using
DDGS. Read the actual paragraphs in `harbor_installed_agent.py` and the trial
record when comparing older results.

Whatever a completed task left running stays, on every preset, as it does after a
CLI agent exits. The 2.1 verifier shares the container and can contact live services,
so that preset leaves Ouroboros's server running as well. On 4.1 the server stops.
The 4.1 verifiers get files in a separate container, but Harbor first runs the task's
collect hooks in the agent's container. In `live-database-cutover` the customers use
the service that the agent put there until such a hook ends their run.

## Workspace Resolution

On 4.1 use the image working directory, or its Git root when inside a worktree.
Leave the folder as found. Creating a repository would change the inputs to
tasks that operate in plain directories.

On 2.1 most tasks use `/app`.

Some images use `/workspace`. The adapter resolves this before starting the
Ouroboros task:

1. use `/app` if it exists;
2. otherwise use `/workspace` if it exists;
3. otherwise create `/app`.

The selected path is passed as external workspace root.

## Lifecycle

Harbor calls:

```python
await agent.setup(environment)
await agent.run(instruction, environment, context)
```

`setup()` is inherited from Harbor's `BaseInstalledAgent`; it calls our
`install()`.

`install()`, the only step that runs as root:

1. uploads the product's source into `/opt/ouroboros-src`;
2. runs [container_install.sh](../harbor_agent/container_install.sh): the tools the image lacks, a virtual
   environment in `/opt/ouroboros-venv` on the image's Python or on one that `uv` brings, the lock's packages;
3. gives what the server writes to the task's own user, as whom everything after it runs.

`run()`:

1. uploads the task instruction to `/logs/agent/instruction.txt`;
2. checks configured provider/network reachability;
3. resolves the workspace as described above;
4. initializes a Git worktree only for the historical presets;
5. starts the in-container server, waits until it is ready and compares what it serves with
   this trial's settings; a difference the run depends on, or no answer, fails the trial
   before any task or model call;
6. creates an Ouroboros task through `/api/tasks`;
7. polls `/api/tasks/<task_id>` until a final status, retrying a transient read
   failure while the server process lives (see "Infra-Failure Semantics");
8. saves task result and trace files;
9. stops the server on 4.1; on 2.1 leaves it for a live verifier after a completed task and stops
   it after any other. Services that the task left running stay on both.

## Why Direct API Polling

The adapter originally used:

```bash
ouroboros run --jsonl ...
```

That was fragile because the CLI stream could hang or get cancelled while the
internal task already had a final state.

The current adapter uses direct API lifecycle:

```text
POST /api/tasks
GET /api/tasks/<task_id>
POST /api/tasks/<task_id>/cancel
```

This gives the adapter a task id immediately, lets it capture task state on
timeout/cancellation, and avoids depending on an SSE/CLI stream.

## Timeout Semantics

The adapter does **not** set an internal task timeout by default:

```python
task_timeout_sec = None
```

That means Harbor controls agent execution timeout from the task config. When
Harbor provides that timeout to the adapter (`task_timeout_sec` agent-kwarg), it
is forwarded to Ouroboros so the agent sees deadline milestones without changing
official limits:

```text
task.toml [agent].timeout_sec
```

Honesty note: Harbor's `AgentContext` does not reliably pass `[agent].timeout_sec`
to installed agents, but the adapter has a second legitimate source:
`_resolve_task_timeout_from_dataset` reads the official timeout from the `task.toml` of
the task this trial runs, named by Harbor's own trial record (`<trial>/config.json`: the
package `<org>/<name>@sha256:<digest>` the dataset manifest pins, or a local task path),
so a multi-org dataset such as FrontierHarness and launcher-chosen trial names resolve
too. Without a record, the name from the trial directory is looked up under the dataset's
org (`dataset` agent-kwarg) and REFUSES a same-named task of another org or an ambiguous
name — the run is deadline-blind instead. The trial's agent metadata records
`task_timeout_sec`, `task_timeout_source`, `review_max_cycles`, and
`review_max_cycles_source` before the instruction upload. After the upload it adds
`forwarded_settings` (`OUROBOROS_EFFORT_TASK`, `OUROBOROS_EFFORT_MIN`, and
`OUROBOROS_EFFORT_MAX`; empty = not forwarded) and `review_pool` (each forwarded
reviewer seat's model, effort and delivery). These describe what was sent. Beside them:

- `settings_source`: every difference from a fresh install with its value and reason;
  connection settings by name only, values outside the public vocabulary as `withheld`;
- `server_observation`: what the container's server answered before the task, the
  mismatches and `refuse`, the reasons a trial was stopped;
- `task_receipt`: the model that answered and whether the tools were withheld, from the
  task's own record; `unknown` where the record is silent.

The disclosure ledger and the run manifest count them in `server_evidence`: trials observed,
refused and not observed, one row per distinct server, and how many tasks the pinned model
answered. The reading precedes the task, so a setting changed during it is not seen there.
A Harbor `--agent-env` value takes precedence over a forwarded value for the same key (the
run manifest lists those keys in `agent_env_keys`); a launcher flag keeps its own.
The cap handed to the agent is Harbor's own for this trial: the task's `[agent].timeout_sec` with a
job's `override_timeout_sec`, `max_timeout_sec` and agent timeout multiplier applied (leaderboard-valid
runs set none of them). See `METHODOLOGY.md` § "Dataset identity". Therefore
deadline milestones and deadline-derived `run_command` caps are usually active on
leaderboard-shaped cached runs; they are inert only when neither Harbor context nor
the public task cache exposes a timeout. Passing a synthetic `task_timeout_sec`
yourself remains a local experiment only; never inflate a task timeout for a
submission.

Setup and environment timeouts are separate:

- environment build/start: Harbor environment timeout;
- agent setup: Harbor setup timeout;
- agent execution: task `[agent].timeout_sec`;
- verifier: task `[verifier].timeout_sec`.

> ⚠️ **LEADERBOARD-DISQUALIFYING — do NOT use for a submission.** Setting
> `--environment-build-timeout-multiplier` or `--agent-setup-timeout-multiplier`
> to anything other than the default (null/1.0) makes the run **non-submittable**.
> The official Harbor leaderboard validator
> (`harbor/leaderboard/static_validation.py::_check_no_job_overrides`,
> verified in harbor 0.17.1 and upstream
> <https://github.com/harbor-framework/harbor>) rejects ANY non-null
> `agent_setup_timeout_multiplier` / `environment_build_timeout_multiplier`
> ("must not be set"), and **10/10 sampled real accepted submissions leave both
> `null`** (HF repo, see "Leaderboard Validity Rules" below). These are LOCAL-ONLY
> debug knobs. `run_tb.py` already guards them behind `--allow-setup-build-multipliers`
> and grades any such run `local_low_k`.
>
> **The faithful way to survive heavy/slow builds is NOT a multiplier — it is a
> pre-built/pinned image** (`environment.force_build=false`, which 8/10 real
> accepted submissions use). Under it Harbor prefers a task's declared published image
> to a build. Neither launcher changes that setting unless asked (METHODOLOGY "Task
> images"). It saves the environment build only: the agent still installs in every
> container during setup.

For heavy Docker builds **in a LOCAL (non-submission) run only**, you may use:

```bash
--environment-build-timeout-multiplier 4   # LOCAL ONLY — disqualifies a submission
--agent-setup-timeout-multiplier 4         # LOCAL ONLY — disqualifies a submission
```

## Historical 2.1 leaderboard validity rules (verified 2026-07-07 against primary sources)

Triangulated from the OFFICIAL Harbor validator code (the same one Harbor Hub
runs on submit), the published submission docs, and real accepted submissions.
**A run is leaderboard-valid ONLY if ALL of these hold; otherwise it is LOCAL-only.**

| Rule | Requirement | Source |
|---|---|---|
| Trials per task `k` | **≥ 5** (`MIN_TRIALS_PER_TASK = 5`) | validator code; HF README; real submission path `…-k5-…` |
| Task `timeout_multiplier` | **== 1.0** | validator `_check_no_job_overrides`; timeouts post |
| `agent_timeout_multiplier`, `verifier_timeout_multiplier` | **must be null** | validator |
| **`agent_setup_timeout_multiplier`** | **must be null** (NOT a multiplier ≠1) | validator rejects any non-null; **10/10 accepted submissions = null** |
| **`environment_build_timeout_multiplier`** | **must be null** | validator rejects any non-null; **10/10 accepted submissions = null** |
| Resource overrides (`override_cpus/memory_mb/storage_mb/gpus`, `*.override_timeout_sec`) | **must be unset** | validator |
| Container network access | **ALLOWED** by default (task/package setup and in-container commands may use the network unless a task restricts it) | TB2.1 paper + Harbor task config |
| Ouroboros **agent-web tools** (`--allow-agent-web`) | **LOCAL-only / disclose** — static validation does not reject it, but enabling first-class web/search/browser tools raises reward-hacking exposure. Keep OFF for leaderboard-faithful runs unless the submission rules explicitly allow that exact scaffold | integrity update; `run_tb.py` self-stamps web-on runs non-faithful |
| Pre-built / pinned images (`environment.force_build=false`) | **ALLOWED & STANDARD** (TB2.1 reproducibility design) | **8/10 accepted submissions use `force_build:false`** |
| Host-side `colima` resources, `--n-concurrent` | **ALLOWED** (not job-config overrides) | not in validator |

Primary sources (read these before any submission-grade run):
- Official validator code: <https://github.com/harbor-framework/harbor> →
  `src/harbor/leaderboard/static_validation.py` (`MIN_TRIALS_PER_TASK`,
  `_check_no_job_overrides`, `_check_passing_trial_trajectories`). Installed
  locally as harbor `0.17.1`.
- **Submission process (PR-based, verified 2026-07-14):** submissions go
  through GitHub PRs in <https://github.com/harbor-framework/terminal-bench-2-1>
  (`leaderboard/SUBMIT.md` is the SSOT) — see "Submitting to the leaderboard"
  below. The old `harbor leaderboard submit` CLI was REMOVED (harbor PR #2230)
  and now fails server-side with `column leaderboard.slug does not exist`;
  `harbor hub leaderboard` is owner-only management, not a submission path.
- LEGACY: the HF dataset
  <https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard>
  is the FROZEN 2.0 PR-based archive (last merged 2026-05-15). It is still
  useful to browse real accepted configs, but it is NOT the 2.1 submission
  channel — do not wait for it to "open".
- Reward-hacking judge + web policy:
  <https://www.tbench.ai/news/leaderboard-integrity-update>
- Timeout policy (task timeout must not be changed):
  <https://www.tbench.ai/news/leaderboard-integrity-and-timeouts>
- Run docs: <https://www.tbench.ai/docs/run-terminal-bench-2-1> ;
  leaderboard: <https://www.tbench.ai/leaderboard/terminal-bench/2.1> ;
  status/news: <https://www.tbench.ai/news>. Beware: as of 2026-07-07 the
  tbench.ai docs still say "submission process coming soon" — that page is
  STALE; the harborframework.com doc above is authoritative (this stale page
  already caused two false "submissions are closed" conclusions).

## Historical 2.1 submission process (GitHub PR flow, verified 2026-07-14)

The submission channel is the dataset repo
<https://github.com/harbor-framework/terminal-bench-2-1> (`leaderboard/SUBMIT.md`
= SSOT). Pipeline: public Hub job → `lb submit` opens a PR → CI static analysis
→ auto-promotion into a bot-owned PR (your PR gets CLOSED — this is normal) →
maintainer runs `/judge` (LLM reward-hacking review over every passing trial's
trajectory) → `/apply` → merge → the row lands on the leaderboard automatically.

```bash
harbor upload <job_dir> --public          # prints the job UUID ("View at …")
git clone https://github.com/<your-fork>/terminal-bench-2-1 && cd terminal-bench-2-1/leaderboard
# pre-fill src/leaderboard/display-names.json for your agent/model (headless
# `lb metadata` fails without a TTY on unknown names)
uv run lb submit <JOB_UUID>               # filter → metadata → open-prs
```

From a fork, `lb open-prs` pushes the branch but opens the PR without the fork
prefix — open it manually: `gh pr create --repo harbor-framework/terminal-bench-2-1
--head <you>:submission/<name> …`. The PR author can re-trigger CI with `/check`.

**CRITICAL — the agent must be launched with a NAMED job config.** Static
analysis matches `config.agents[].name` (job config) against the `agent_name`
trials report (the adapter class `name()`), and the trial join also uses that
name. A run launched with bare `--agent-import-path` records
`agents[0].name = null` and can NEVER pass ("no matching agent in job config",
terminal-bench-2-1#121 — four of our submissions were gated by exactly this).
`run_tb.py` therefore generates a job config (agents[].name =
"Ouroboros Installed" + import_path + kwargs; read the file the saved `--config`
names) and launches via `harbor run -c <config>`; the job config on the Hub is immutable, so this is
unfixable after upload. Optional: `OUROBOROS_EFFORT_TASK` at launch is recorded
as `kwargs.reasoning_effort` (the submission's effort label) and forwarded back
into the container, so the declared effort equals the effective one.

Hard-won facts (verified against harbor 0.18.0 + leaderboard CI source):

- **Every REWARDED trial MUST have a trajectory** (ATIF, schema `ATIF-v1.7`):
  The converter reads narration and answers from `ouroboros-data/state/dialog.sqlite`
  in read-only mode, addressed to the run's task/tree when the summary names it.
  It reads a store at version 2 only: one at 3 or 4 (shared threads, packed or
  unpacked progress rows) is refused.
  Old JSONL-only trials need an explicit `dialogue_import.run_dialogue_import(data_dir)`
  in an Ouroboros environment before conversion. Pending, failed or invalid import
  ranges refuse conversion; an incomplete history is never certified as a trajectory.
  the leaderboard CI check "Rewarded trials have trajectories" reads the
  trial row's `trajectory_path` (the direct `trajectory.json` upload), and
  `/judge` reviews those trajectories. Runs from adapters that emit it live
  are fine; older runs can be backfilled with
  `build_atif_trajectories.py --job-dir <job> --validate` BEFORE uploading.
- **Trajectories must exist BEFORE the first `harbor upload`**: re-uploads
  skip trials that already exist server-side, so a trajectory added later is
  never attached — and if the direct trajectory PUT fails transiently the
  uploader silently degrades to archive-only (`trajectory_path = NULL`,
  unrepairable client-side: no update RPC, storage PUT blocked by RLS; this
  cost one Grok trial a red check). Verify post-upload:
  every rewarded trial on the Hub must have a non-null `trajectory_path`.
- **Submitted jobs become PUBLIC** so reviewers can inspect trials. If the
  run used `OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1`, every trial carries
  live provider keys in `agent/ouroboros-data/settings.json`. ALWAYS run
  `scrub_submission_secrets.py --root <job_copy> --secrets-from …` on a COPY
  of the job dir and verify 0 leftovers before uploading. If the run used
  `--agent-env`/`--verifier-env`, ALSO pass each pair as
  `--env-passthrough NAME=VALUE`: harbor writes those values into its own
  `config.json`/`lock.json`/`result.json` under the job dir (verbatim when the
  NAME does not look sensitive, otherwise as a partial `abcd****xyz` form), and
  they are in no `--secrets-from` source. An unsweepable value aborts the scrub
  instead of yielding a maybe-scrubbed tree. For `dialog.sqlite`, the scrubber
  checks a private copy with its journals (scratch: one store's database, WAL
  and journal at a time) and never writes the database or its sidecars. It
  refuses versions other than 2 and 3, a dialogue body that is not text, a store
  `ouroboros.dialogue_unpack` rewrote (its free space and journals may still hold
  compressed rows) and unreadable members; omit such a store's raw files. It
  vouches for what the copy reports, not for compressed residue another writer
  left in free space or journals.
- Auth is GitHub-OAuth on Harbor Hub; headless options: `HARBOR_API_KEY`
  env (API key from the Hub UI, cleanest for servers) or
  `harbor auth login --no-browser` + `--callback-url`.
- Multi-job submissions are supported (`lb submit <link> <link> …` /
  `source_jobs` lists them all): task coverage and ≥5 trials/task are
  evaluated over ALL jobs together — the sanctioned way to attach a rerun of
  failed/infra trials. Errored trials count as reward 0, never excluded.
- Task-version checking is content-hash based (per-trial `task.ref` sha256 vs
  the canonical dataset digests) and runs in CI static analysis.
- After static analysis + promotion the maintainer runs **/judge** (an LLM
  reads every passing trial's trajectory; harness-cheating findings
  invalidate the submission, reward-hacking findings zero the flagged trials
  at `/apply`) — emit honest, information-rich trajectories, never stubs.
  Large trial artifacts (>~350 MB single POST) used to fail upload with 403
  "exp claim" — fixed by routing big archives through the TUS path
  (harbor#2318); keep an eye on per-trial upload results.

### Cost reality (don't burn money on non-faithful full runs)
A FULL run is expensive: gpt-5.5-high on TB2.1 (89 tasks) costs **~$1.5/trial
average** (median ~$1.2, worst single task ~$12). So **k=3 ≈ $330–420**, and a
faithful **k=5 ≈ $550–700**. Per-trial wall-clock is ~75% LLM solving (~14 min at
n-concurrent 3). **Before launching a full run, confirm the config is leaderboard-valid
(table above) — a wrong knob (e.g. a setup/build multiplier, k<5) means the whole
spend is non-submittable and must be re-run.** Cost is in each trial's
`agent/ouroboros-run-summary.json` → `cost_usd` (sum across trials for the run total;
note deleted/retried trial dirs drop their cost record, so the on-disk sum is a lower bound).

### Hard-won errors / gotchas (so we don't repeat them)
- **×4 setup/build multipliers are NOT faithful.** The old advice in "Timeout
  Semantics" (and example commands) used them; they DISQUALIFY a submission. Use
  **pre-built images** instead to survive slow/heavy builds at the default 1.0 timeouts.
- **Distinguish container network from Ouroboros web tools.** Terminal-Bench tasks
  normally allow container-level network access for package installs and task work, but
  `--allow-agent-web` exposes Ouroboros's first-class web/search/browser tools. That is
  a scaffold change with reward-hacking risk (TB site/GitHub/online solution lookups),
  so keep it OFF for leaderboard-faithful runs and disclose it for local experiments.
  For example, `mteb-leaderboard` must reach its answer via official sources, not a
  3rd-party TB "explorer" that leaks the reference + canary.
- **Container-secret env var is `OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1`** (full
  name; the bare `ALLOW_CONTAINER_SECRETS` silently fails every task).
- **`run_tb.py` flag names differ from harbor's:** `--setup-timeout-multiplier` /
  `--build-timeout-multiplier` (run_tb) map to
  `--agent-setup-timeout-multiplier` / `--environment-build-timeout-multiplier` (harbor).
- **Resume semantics of `run_tb.py` vs `harbor job resume`:** default unnamed `run_tb.py`
  calls create a fresh Harbor job each call (qualifying generated-name runs remain the
  leaderboard-submission path). An explicit base `job_name` keeps named full-run outputs and
  image flags available, but is not `leaderboard_valid` (`leaderboard_valid: false`, because
  overlapping writers cannot be told apart; leaderboard submission requires a qualifying
  generated-name run). Invalid, parent-traversing (`..`, `sub/..`), or escaping `job_name` values
  are refused before writing outputs or dispatching Harbor. When stored `config.json` or prior
  direct trials exist, `run_tb.py` records only a partial named-job observation (`new_or_changed`
  valid trials). Ordinary Terminal-Bench uses portable model directory names. A named job under
  the old spelling, or a failure to check that location, stops dispatch. Old names can match
  several models: check the saved configuration before resuming. For a fresh run choose another
  `job_name` or submission root. Harbor deletes incomplete direct subdirectories (without `result.json`) on
  resume, so root-level names (`.`, `""`, `./`, or the canonical jobs-dir path) need their own
  dedicated jobs directory (`--submission-root`). Resuming an old forced-build job through
  `run_tb.py` may need explicit `--force-build` so the config matches `config.json`; for robust
  campaign continuation use **`harbor job resume -p <jobdir> [-f <ErrorType>]`**, which reads the
  saved `config.json` directly (keeps completed trials, re-runs pending + `-f`-removed
  errored-artifact trials). New `--all-model` jobs persist the generated panel's delivery,
  seat count and effort pin in the agent kwargs. For plain `--model`, restore the original
  settings and any shell roster override: a changed container roster fails before the model
  call. Harbor stores its digest (`container_roster_sha256`), not the operator's catalog.
  With no declared `reasoning_effort`, restore the original `OUROBOROS_EFFORT_TASK`,
  `OUROBOROS_EFFORT_MIN` and `OUROBOROS_EFFORT_MAX` settings and shell overrides too:
  an Auto reviewer's effort follows the ceiling, which the roster digest does not cover.
  Compare `forwarded_settings` across trials. Resume older jobs lacking either binding
  with their original code and environment.
- **install-timeout on slow mirrors** (`RuntimeError: Command timed out after 1200s`) and
  AgentSetupTimeout are infra, not capability. Published task images do not prevent them,
  because the agent installs in every container whatever its image; the opt-in
  `OBO_TB_PIP_CACHE` wheel cache (`run_tb.py`) shortens that install.
- **Pausing via SIGSTOP + sleep** blows in-flight trials' wall-clock deadlines →
  `deadline_local` reward-0 artifacts on resume; reclassify (reason_code + pause window)
  and re-run those trials before scoring. Don't count infra/pause artifacts as genuine fails.

## Common Commands

### Reproduce a Terminal-Bench 2.1 run

Use `run_tb.py` for leaderboard-shaped runs. It enforces the public
methodology constraints we care about locally: `k >= 5`,
`timeout_multiplier == 1.0`, no resource overrides, and a generated
`metadata.yaml` under the submission tree.

```bash
PYTHONPATH=/Users/anton/Ouroboros/repo \
python devtools/benchmarks/terminal_bench/run_tb.py \
  --methodology tb2.1 --harbor-bin "$HOME/ouro/venv-tb/bin/harbor" \
  --model openai/gpt-5.5 \
  --k 5 \
  --n-concurrent 1 \
  --run-root /Users/anton/Ouroboros/bench_runs/terminal_bench/tb21_gpt55 \
  --submission-root /Users/anton/Ouroboros/bench_runs/terminal_bench/submission \
  --execute
```

For a targeted smoke, add repeated `--task` filters before `--execute`, for
example `--task pypi-server --task hf-model-inference --task qemu-alpine-ssh`.

Give every launch its own `--run-root` for independent reporting. When a launch assembles a
Harbor invocation, it writes its own `agent_job_config.<invocation>.json`; when an `--execute`
launch produces an attributable ledger (dry runs, refusals, unattributed jobs, and resumed
named jobs with no accepted new/changed trials write none), it writes its own authoritative
`disclosure_ledger.<invocation>.json` and records that path in `run_manifest.json`. The
unversioned files in `--run-root` (`run_manifest.json`, `harbor_command.txt`, and the atomic
latest view `disclosure_ledger.json`) are shared last-writer-wins conveniences, not a
consistent tuple if launches overlap in the same run root (including the default
`tb21_ouroboros_run`). Launches that share `--submission-root`, model, and dataset share one
jobs dir and one `metadata.yaml`: use separate `--submission-root` directories when runs need
different metadata, and generated job names with distinct `--run-root` directories for independent
or leaderboard-submittable measurements (METHODOLOGY "Job attribution").

Find the model directory via `extra.metadata_yaml` in the run manifest. Qualified names such
as `openrouter::vendor/model` and other names that lose information in a portable path get
a digest suffix. Selecting the FrontierHarness preset or its dataset (including an `@ref`
pin) keeps the original directory layout. The report keeps the requested
model name. To resume an older job, use `harbor job resume -p <jobdir>` with its original path.

Task images: by default neither launcher passes an image flag, so Harbor's job
configuration decides (for `run_tb.py`, a `--base-job-config` `environment.force_build`,
else Harbor's default `false`). `--force-build` / `--no-force-build` pass Harbor's own flag,
which overrides it; `--force-build` requests a build and does not guarantee one. `--execute`
does not change the image flags: a preview and a dispatched run carry the same ones. See
METHODOLOGY "Task images".

The launcher refuses to start from a dirty/unidentifiable seed checkout (the shared
`benchmark_run_manifest` gate, fail-closed since v6.75.0); `--allow-dirty-seed` records the
exception instead. Additional readiness flags (v6.79.0, all optional and all off by
default): `--base-job-config PATH` deep-merges an upstream Harbor JobConfig under our
`agents[]` block (on 4.1 only for where the job runs and how it reports, see METHODOLOGY),
`--agent-env KEY=VALUE` / `--verifier-env KEY=VALUE` forward harbor's own
`--ae`/`--ve` (values are redacted out of `harbor_command.txt`, stdout and the manifest,
which keeps NAMES only — but harbor itself PERSISTS those values into the job dir, so a
submission copy must additionally be scrubbed with `scrub_submission_secrets.py
--env-passthrough NAME=VALUE`; see METHODOLOGY "Agent/verifier env passthrough"), and
`--submission-subtree` overrides the submission path derived
from `--dataset`. Keep Harbor 0.18.0 and the original source revision for
a published 2.1 result. To continue a stored job, put that checkout on `PYTHONPATH`
and use its pinned `harbor job resume` with the job directory. Its
`devtools.benchmarks.terminal_bench.harbor_installed_agent:OuroborosTerminalBenchAgent`
import remains valid. A fresh launch with no dataset flag selects 4.1.

### Terminal-Bench 2.1 smoke

Ledgered smoke runs should go through the wrapper so `run_manifest.<job_name>.json`
(mirrored to `run_manifest.json` as the latest view) and the denominator-preserving
`result_index.jsonl` are written beside the Harbor official output. The wrapper
passes an invocation-unique `--job-name`, reads authoritative `task_name` outcomes
from `<run_root>/<job_name>/<trial>/result.json` cross-checked against
`<run_root>/<job_name>/result.json` (never scanning a shared directory for another
job or splitting trial-name suffixes), and links each index row to that invocation's
manifest. The wrapper derives Main, fallback and the API actor from `--model`;
Light follows that model unless explicitly overridden. It generates one Auto
reviewer on the solve model rather than forwarding the host panel. The generated
seat uses packet delivery only if the host roster (environment first, then the
settings file) has a nonempty enabled API review panel that unanimously declares
`"delivery": "packet"`. The wrapper leaves task delegation off:

```bash
PYTHONPATH=/Users/anton/Ouroboros/repo \
python devtools/benchmarks/terminal_bench/run_harbor_smoke.py \
  --dataset terminal-bench/terminal-bench-2-1 --harbor-bin "$HOME/ouro/venv-tb/bin/harbor" \
  --run-root /Users/anton/Ouroboros/bench_runs/terminal_bench/smoke \
  --task terminal-bench/regex-log \
  --model openai/gpt-5.5 \
  --n-concurrent 1 \
  --execute
```

Raw Harbor commands are useful for local debugging of the installed agent, but
they do not write the Ouroboros denominator ledger unless wrapped by
`run_harbor_smoke.py`. **They are also NOT submission-valid**: bare
`--agent-import-path` records `agents[0].name = null` in the job config, which
the TB2.1 leaderboard CI can never match (see "Submitting to the leaderboard").
Use `run_tb.py` (which launches via a named job config) for anything that might
be submitted. The raw examples below keep Harbor's default image policy; add
`--force-build` only when you deliberately want task environments built from
their own definitions.

```bash
PYTHONPATH=/Users/anton/Ouroboros/repo \
harbor run \
  --dataset terminal-bench/terminal-bench-2-1 \
  --include-task-name terminal-bench/regex-log \
  --agent-import-path devtools.benchmarks.terminal_bench.harbor_installed_agent:OuroborosTerminalBenchAgent \
  --model ouroboros-gpt-5.5-tb21-smoke \
  --agent-kwarg ouroboros_model=openai/gpt-5.5 \
  --agent-kwarg install_timeout_sec=1200 \
  --agent-kwarg server_start_timeout_sec=240 \
  --agent-setup-timeout-multiplier 4 \
  --n-concurrent 1 \
  --n-tasks 1 \
  --yes
```

### Full cached Terminal-Bench 2.0-style dataset

Debug-only raw Harbor form; for publishable ledgered runs, mirror these options
through `run_harbor_smoke.py` or write an explicit wrapper that emits
`run_manifest.json` and `result_index.jsonl`.

```bash
PYTHONPATH=/Users/anton/Ouroboros/repo \
harbor run \
  --path /Users/anton/Ouroboros/data/harbor_local_datasets/terminal_bench_full_cached_89 \
  --agent-import-path devtools.benchmarks.terminal_bench.harbor_installed_agent:OuroborosTerminalBenchAgent \
  --model ouroboros-gpt-5.5-full \
  --agent-kwarg ouroboros_model=openai/gpt-5.5 \
  --agent-kwarg install_timeout_sec=1200 \
  --agent-kwarg server_start_timeout_sec=240 \
  --agent-setup-timeout-multiplier 4 \
  --n-concurrent 1 \
  --yes
```

### Full Terminal-Bench 2.1

Debug-only raw Harbor form; it preserves Harbor's official output but not the
Ouroboros denominator ledger.

```bash
PYTHONPATH=/Users/anton/Ouroboros/repo \
harbor run \
  --dataset terminal-bench/terminal-bench-2-1 \
  --agent-import-path devtools.benchmarks.terminal_bench.harbor_installed_agent:OuroborosTerminalBenchAgent \
  --model ouroboros-gpt-5.5-tb21-full \
  --agent-kwarg ouroboros_model=openai/gpt-5.5 \
  --agent-kwarg install_timeout_sec=1200 \
  --agent-kwarg server_start_timeout_sec=240 \
  --agent-setup-timeout-multiplier 4 \
  --environment-build-timeout-multiplier 4 \
  --n-concurrent 1 \
  --yes
```

## Model Selection

Harbor's `--model` is metadata for the Harbor result.

The actual Ouroboros model is passed via:

```bash
--agent-kwarg ouroboros_model=<provider/model>
```

Examples:

```bash
--agent-kwarg ouroboros_model=openai/gpt-5.5
--agent-kwarg ouroboros_model=google/gemini-3.5-flash
--agent-kwarg ouroboros_model=anthropic/claude-opus-4-7
```

The container sets `OUROBOROS_MODEL` and builds `OUROBOROS_SUBAGENTS` with one
unmarked API actor on that model plus the marked review seats. With plain
`--model`, `run_tb.py` forwards enabled host API seats, including other models, with their
effort and delivery; if there are none, it generates one reviewer on the solve
model. With `--allow-subagents` (also enabled by the FrontierHarness preset),
those seats are selectable for delegation too. With delegation off, they can
still review results.
`run_tb.py --light-model` defaults to Main on 4.1 and `google/gemini-3.5-flash` on 2.1. A direct adapter
invocation uses the solve model unless `ouroboros_light_model` is supplied.

### Why `--all-model` pins the review slots too

`run_tb.py --all-model` pins Light and every reviewer to the solve model, so
delegation, when enabled, offers only that model.
Review findings return to the solver before delivery. A second model here, or
in Light's post-task synthesis, would invalidate a single-model measurement.
`--review-slots` sets the seat count (default 1); identical seats add no model
diversity. Without `--review-effort`, reviewers use the top of the container's
effort range. The forwarded `OUROBOROS_EFFORT_TASK` can raise that ceiling.

The generated reviewer can open files. To repeat an excerpt-only series with
`--all-model`, declare `"delivery": "packet"` on every enabled API reviewer in
a nonempty host panel. See [METHODOLOGY.md](METHODOLOGY.md) for precedence and
the per-trial `review_pool` record. Relative settings paths bind to the launcher's
working directory, even though Harbor runs from the checkout.

### Scaffold defaults (v6.55.0)

The adapter template pins, and the methodology discloses:

- `OUROBOROS_RUNTIME_MODE=pro` — the container is a disposable jail with a
  fresh repo copy; pro unlocks the file/self-modification surface the bench
  legitimately measures.
- `OUROBOROS_MAX_WORKERS=4` (was 2) — worker capacity for decomposition
  within one trial; the root agent occupies one lane. Higher
  values blow container memory (each worker is a full Python process).
- `OUROBOROS_SAFETY_MODE=light` — the jail is isolated; the LLM safety pass
  was 34% of all LLM calls in the k=5 run while the deterministic guards do
  the actual protecting. Light keeps the LLM check for integration tools only.
- `claude_code_edit` disabled in every trial — external agent-session
  delegates are a separate experiment.
- `schedule_subagent` disabled by default on Terminal-Bench unless `--allow-subagents`
  is passed; enabled under `--methodology frontier-harness-v1.1` (together with
  `k=4`, default `reasoning_effort="max"` when unset, `websearch_backend="ddgs"`,
  `ouroboros/keenable` starter skill, OpenRouter server search disabled, and
  post-run anti-cheat screening in `tb_trial_audit.py`).
- `task_review_mode` defaults to `"auto"` (matching Ouroboros's product default;
  pass `--task-review-mode required` or `off` to override).
- `container_task_runner.py` (uploaded to `/logs/agent/container_task_runner.py`
  under `python -I`), `tb_trial_audit.py`, and `harbor_vcpu_cpuset.py` keep
  in-container execution, post-run audit, and disjoint vCPU pinning modular.
- `deadline_safety_sec=15` (60 on 4.1) paired with `OUROBOROS_FINALIZATION_GRACE_SEC=15`
  (removing the prior 105s+120s double subtraction on 900s tasks while keeping
  `_SETTLE_AFTER_CANCEL_SEC=180` for post-cancel telemetry capture).

## Infra-Failure Semantics

OpenRouter credit exhaustion used to produce quiet zero-reward tails. The
adapter now:

- runs a host-side OpenRouter credit preflight when a key is configured
  (`OUROBOROS_BENCH_OPENROUTER_MIN_CREDIT_USD`, default `$5`);
- records infrastructure errors in `agent_result.metadata.summary.infra_failed`.
  Both 4.1 launchers give these attempts a local score of zero even when Harbor
  grades the result. The raw verifier reward and the Hub score remain visible.
- writes `openrouter-credit-preflight.json` beside the agent logs;
- retries a transient status-poll failure (timeout, refused or reset connection, 5xx,
  cut or unparsable body) after a pause that doubles up to 30 s, while the server process
  lives, writing `poll_retry` events to `ouroboros-run.jsonl`; a 4xx still ends the runner at
  once. It gives up (`poll_gave_up`, a `task poll gave up` line in
  `ouroboros-run.stderr.log`, last stdout line `status: poll_failed` with `reason_code`
  `server_exited` or `deadline_passed`) only when the server process is gone or 60 s after
  Harbor's own kill should have landed. That stays an adapter error (`provider_infra` in the
  disclosure ledger), never a scored answer. A server that stays alive without answering now
  runs into Harbor's agent timeout, which is graded, instead of failing on the first slow
  poll; with no known deadline (a task without `[agent].timeout_sec`) only the server's exit
  or Harbor's own limit ends the wait, as a task without a deadline already could run on.

## Trace Locations

For each Harbor trial:

```text
<trial>/agent/ouroboros-data/
```

contains the fresh in-container Ouroboros data directory.

Useful files:

```text
<trial>/agent/ouroboros-data/logs/events.jsonl
<trial>/agent/ouroboros-data/logs/progress.jsonl
<trial>/agent/ouroboros-data/logs/supervisor.jsonl
<trial>/agent/ouroboros-data/state/headless_tasks/<task_id>/data/logs/tools.jsonl
<trial>/agent/ouroboros-task-result.json
<trial>/agent/ouroboros-run.jsonl
<trial>/agent/ouroboros-run-summary.json
<trial>/verifier/test-stdout.txt
<trial>/verifier/reward.txt
```

Heavy files usually come from:

```text
<trial>/agent/ouroboros-data/task_results/artifacts/<task_id>/workspace.patch
<trial>/agent/ouroboros-data/task_results/artifacts/<task_id>/workspace_patch.json
```

Those can be omitted when creating logs-only bundles.

## Known Infrastructure Notes

- Old task images with Python 3.9 require adapter-installed Python 3.12 via
  `uv`; this is handled automatically.
- Some task Docker builds need more than 600 seconds. Under the default image policy
  Harbor prefers a task's declared published image to a build; otherwise use
  `--environment-build-timeout-multiplier` in a local run only.
- Some tasks still hit Harbor `AgentTimeoutError`; verifier can still produce a
  reward if the workspace has enough final state.
- `RuntimeError` from the adapter should not be used for ordinary Ouroboros
  `status=failed`; the adapter records task status and returns control so Harbor
  can run the verifier.

## Files To Share With Developers

Minimum:

```text
repo/devtools/benchmarks/harbor_agent/
repo/devtools/benchmarks/terminal_bench/harbor_installed_agent.py
```

Recommended:

```text
repo/devtools/benchmarks/terminal_bench/README.md
```

Useful example result:

```text
data/harbor_jobs/ouroboros_v650_tb21_smoke_gpt55/2026-05-29__00-39-23/result.json
```
