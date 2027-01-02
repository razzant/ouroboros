# Terminal-Bench 4.1 methodology and historical 2.1 runs

[Terminal-Bench's own protocol](https://github.com/harbor-framework/terminal-bench/blob/main/leaderboard/SUBMIT.md)
uses Harbor. The [launcher examples](README.md#plan-a-run) include a matched Codex run.
Keep 4.1, the 4.1 CPU subset, published 2.1 runs and FrontierHarness in separate series.

## Terminal-Bench 4.1.0

| Plan | Registry dataset | Tasks | Attempts at k = 5 |
| --- | --- | ---: | ---: |
| Default | `terminal-bench/terminal-bench@4.1.0` | 66 | 330 |
| CPU subset | `terminal-bench/terminal-bench-cpu-only@4.1.0` | 63 | 315 |

Both CLIs accept the CPU spelling from the [release notes](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0),
`terminal-bench/terminal-bench-cpu@4.1.0`. They record and pass the name from the
[publication workflow](https://github.com/harbor-framework/terminal-bench/blob/main/scripts/release-build/README.md)
shown in the table. On 2026-12-29 Harbor resolved the full set to
`sha256:5881c1b1c74a96f07baef00a7c869e09802704bc0dc912c870e7acccc11440da`
and the CPU set to `sha256:ff571d9450cd190a7c4b3b5e0d53cb287943c3de493a3c443efceeaf2c7a7a73`.
All 63 shared task references matched by digest.

Use Harbor **0.32.0**. Its job config records the agent name, import path, model in
`provider/model` form and the selected `kwargs.reasoning_effort`. The installed agent
declares that capability and applies the same effort to the task, minimum and maximum.
`--all-model` pins the solve model, Light, fallback and review panel. Keep model version,
reasoning effort, provider, dataset version, backend, attempts and limits equal across
harnesses. Record the actual agent and model identities from each trial as well as the plan.

Both launchers accept `--model-price` for the served Main route. Its four rates in USD per
million tokens travel in the saved agent kwargs. The product uses them for ordinary text
calls without catalog prices. Record the rate source, tier and cache lifetime when reporting
costs. Separate provisional amounts from final bills and disclose any unpriced calls.
A missing cost is unknown. Use an independent spending cap across trials.

The [4.1.0 task files](https://github.com/harbor-framework/terminal-bench/tree/v4.1.0/tasks)
set 28,800 seconds for every agent and use a separate verifier. Harbor transfers the
declared artifacts. Resource requests reach 16 CPUs and 32 GiB of RAM. The GPU tasks are
`fp8-rmsnorm-gemm`, `jax-speedrun-gpu` and `math-eval-grader`. The CPU set is a
distinct registry release. It still includes tasks too large for a small Docker host.

Use the original registry packages and their own clocks and resources. Keep at least five
attempts per task. Leave the overall multiplier at 1 and omit all phase multipliers. A
base config may only say where the job runs and how it reports: names and folders, the
backend (`type`, `import_path`, `force_build`, `delete`, and `guarantee` for the task's
own CPU and memory, as in the maintainers' runs) and logging. `run_tb.py` refuses any
other field that is set, among them tasks, instructions, limits, resources, hosts, mounts,
variables and a backend's free `kwargs`. This is our rule and stricter than the official
check, which looks at timeouts and resource overrides. It also refuses retries, which the
maintainers' own 4.0 runs allowed for errors other than timeouts: Harbor deletes the
failed attempt before it tries again, and with it the attempt's cost.

The `--task` filter, development overrides, a named job or `--allow-low-k` with fewer than
five attempts yield local evidence only. `leaderboard_valid` records the launcher's local
checks. An executed full run also needs complete coverage and a trajectory for every
rewarded attempt, as the official check does. The maintainers currently accept only their
own submissions. The
[official workflow](https://github.com/harbor-framework/terminal-bench/blob/main/leaderboard/SUBMIT.md)
uses Harbor Hub jobs and `lb filter --leaderboard 4-1-0`. The launcher's local
`metadata.yaml` is a disclosure aid for this version. No upload is automatic.

The agent uses the task image's working directory and leaves Git metadata alone.
The launcher adds no integrity paragraph. Harbor may supply a skills directory or task
MCP servers. In particular `medical-claims-processing` declares a Playwright SSE server.
Only task MCP is exempt from the no-web check. Harbor's network policy applies to the
task shell independently of the agent's tool settings. The agent requests no change to
the task's network baseline. Ouroboros's server stops when the task is over. What the
completed task left running stays until Harbor stops the container, because collect hooks
and sidecars can still use it (`live-database-cutover`).
The task ends 60 seconds before Harbor's limit so that its evidence is kept in time.
See the [common agent](../harbor_agent/README.md) for the installation, credential boundary,
observation and teardown contracts.

### Reading a 4.1 disclosure ledger

- Read the launch's own `disclosure_ledger.<invocation>.json`. Harbor's `lock.json` lists
  every assigned attempt in `trials[].task.name`, including tasks without a result yet.
  Job totals can establish the overall denominator but cannot provide per-task counts.
  Unreadable and missing trials stay in that denominator. A reused job reports only new
  or changed evidence, with no full-job percentage.
- `score` is 1 for a positive valid verifier reward with no Harbor exception or adapter
  infrastructure error. We apply the zero-for-errors rule in SUBMIT.md to both. The adapter
  records a provider failure as `agent_result.metadata.summary.infra_failed=true` even if
  Harbor grades work already done. An unanswered owner question alone sets no such flag.
  `accuracy_pct` is 100 times the sum of these scores
  divided by the number assigned. `per_task_pass_rate` uses each task's assignment count.
  `reward_distribution` retains raw values and groups missing rewards under `null`.
- Harbor 0.32 can retain a valid verifier reward after an agent timeout. Its
  [uploader](https://github.com/harbor-framework/harbor/blob/v0.32.0/src/harbor/upload/uploader.py)
  consults `reward_valid`. The [leaderboard metric](https://github.com/harbor-framework/terminal-bench/blob/main/leaderboard/src/leaderboard/core/metrics.py)
  counts positive uploaded rewards. `hub_score` and `hub_accuracy_pct` expose that
  calculation on the assigned attempts so a difference can be traced to a trial. The smoke
  wrapper writes the same ledger for 4.1 and takes its index from it: `official_reward` and
  `hub_reward` are a task's rates in `per_task_pass_rate` and `hub_per_task_pass_rate`.
- `trial_coverage_complete` requires an unfiltered job at the requested k ≥ 5 with a
  result or recorded failure for every attempt in the release. `n_scored_trials` counts
  valid numeric rewards. If none exist the launcher exits nonzero, even if Harbor itself
  exited zero. A fully graded run whose rewards are all zero is a completed run.
- `rewarded_without_trajectory` names the attempts that would fail the official check.
- `sources` counts what the attempts ran: commit, `-dirty` for a checkout that is not known to be clean, and the digests of
  the product and of the agent's own files in the container. The agent takes both from the checkout once for each attempt,
  so do not commit, pull or edit there while a run goes on. `one_source` is
  false when an attempt differs from the launch's commit or from the others, or was graded without such a record, and the
  run is then not fit for the leaderboard.
- `total_cost_usd` is null unless the cost of every assigned attempt is known.
  `known_cost_usd` adds up the known ones and `trials_without_cost` counts the others.

## CLEAN SEED PRECONDITION (MANDATORY)

**A SUBMITTABLE TB RUN MUST START FROM A CLEAN SEED WORKTREE:
`git status --porcelain` EMPTY, `git describe --dirty` WITHOUT A `-dirty`
SUFFIX. A DIRTY SEED POISONS THE RUN MANIFEST (`...-dirty`), MAKES PROVENANCE
NON-REPRODUCIBLE, AND DISQUALIFIES THE RUN FROM LEADERBOARD SUBMISSION.
COMMIT ADAPTER EDITS (WIP COMMIT RECORDED IN RUN NOTES IS FINE) AND REMOVE
STRAY FILES BEFORE LAUNCH; IF DIRT IS FOUND AFTER LAUNCH, ESCALATE TO THE
OWNER IMMEDIATELY.**

`run_tb.py` records `leaderboard_valid` only for a run that was admitted from a clean checkout and whose plan is complete.
An unclean checkout that `--allow-dirty-seed` let in is graded `unclean_seed`; a launch that is refused or fails before that
keeps `not_admitted`.
An executed 4.1 run is `incomplete` until its trials say otherwise. `--verifier-env` is no part of the 4.1 protocol: it can
replace the limits that a task's verifier measures by, so such a run stays local.

## Protocol

- Official harbor harness and task images; `run_tb.py` launches the installed
  full-Ouroboros agent (`harbor_installed_agent.py`) — the agent installs its own
  venv prefix inside each task container (the image's Python or one that `uv` brings,
  the lock's packages, and since v6.56.0 `imageio-ffmpeg` in the SAME agent prefix so
  `extract_video_frames` works without touching task-owned packages; a failed install
  degrades to the typed `EXTRACT_VIDEO_FRAMES_UNAVAILABLE` + cv2 workaround hint).
- **Since 2026-12-29 the container holds the product alone, and only the installation is root.** Earlier
  trials also had this checkout's tests and `devtools/`, this file included, in `/opt/ouroboros-src`, and
  wrote the data root as root whatever user the task named.
- **Since 2026-12-29 a trial that leaves Ouroboros's server up (2.1, FrontierHarness) does so only after a completed
  task.** Earlier trials left it after any result, so the helpers of a parked task could go on writing while the
  verifier graded.
- Agent-setup phase installs AGENT dependencies only — never task dependencies,
  never edits to task files; solving starts only after install completes.
- Harbor owns task timeouts; Ouroboros deadline milestones are inert unless the
  task carries `deadline_at`. The in-container finalization margin is
  `deadline_safety_sec=15` (60 on 4.1) paired with `OUROBOROS_FINALIZATION_GRACE_SEC=15`
  (post-cancel telemetry capture stays bounded by `_SETTLE_AFTER_CANCEL_SEC=180`).
- k trials per task follow the leaderboard's k; the disclosure ledger
  (`disclosure_ledger.<invocation>.json`, also mirrored atomically to
  `disclosure_ledger.json`, schema `tb_disclosure_ledger.v1`) records the
  reward and failure counts, counting missing or unreadable trials as unscored
  against Harbor's assigned trials. Per-task rates require a known assignment.
  `tb_trial_audit.py` flags unrecovered polls (`harness_suspect`) and screens tool
  logs and provider sources for lookups, keeping raw and screened rewards apart.

## Task images

Harbor's `environment.force_build` (default `false`) governs the agent's trial environment. In the
0.18 Docker backend, `false` runs a task that declares a published image on that image, and
`--force-build` requests a build from the task's environment definition: a task that declares an
image but ships no Dockerfile still runs on the image. Both launchers pass
`--force-build`/`--no-force-build` only for an explicit choice, identically in a preview and an
`--execute` run; otherwise Harbor's job configuration decides.

`agent_environment_force_build` (`run_manifest.json` `extra`; for `run_tb.py` also
the disclosure ledger's `run` block) records the configured value and its `source`: `cli`,
`base_job_config` (`force_build: null` = not a literal boolean, left for Harbor to validate) or
`harbor_default`. It is configuration only: it does not prove which image a task used, or
whether that image was pulled or built.

Without this field, read the saved command (`official_command`, `harbor_command.*`) if there is
one. Earlier wrapper versions appended `--force-build` to every `--execute` argv and not to a
preview. Resuming an older forced-build job through `run_tb.py` may need explicit `--force-build`
(or matching `environment.force_build` in `--base-job-config`) so the config matches the saved
`config.json`; native `harbor job resume -p <job_dir>` uses the saved config directly. A record
lacking the field is not dated by that alone (a run refused before argv assembly has no command
either), and neither the flag nor its absence shows whether any image was pulled or built.

## Job attribution (`run_tb.py` and `run_harbor_smoke.py`)

`run_harbor_smoke.py` passes an invocation-unique `--job-name` (`YYYY-MM-DD__HH-MM-SS__<8 hex>`),
reads authoritative `task_name` outcomes from this job's direct
`<run_root>/<job_name>/<trial>/result.json` outputs cross-checked against
`<run_root>/<job_name>/result.json` (never scanning the shared jobs directory for a peer's result
or splitting trial-name suffixes, and keeping repeated attempts, mixed rewards, ambiguity, and
missing evidence explicit), and links every `result_index.jsonl` row to its stable per-invocation
`run_manifest.<job_name>.json` while mirroring the finalized manifest to `run_manifest.json`.

In `run_tb.py`, when a launch assembles a Harbor invocation, it creates its own
`agent_job_config.<invocation>.json`, and when an `--execute` run produces an attributable ledger
(dry runs, refusals, unattributed jobs, and reused named jobs with no accepted new/changed trials
write none), it creates its own authoritative `disclosure_ledger.<invocation>.json` in its
`--run-root`, never rewritten by another launch. Its manifest's `official_command` names
`agent_job_config.<invocation>.json` and its `extra.disclosure_ledger` names
`disclosure_ledger.<invocation>.json` (absent on previews/refusals, initialized to `""` in the
pre-dispatch checkpoint and kept `""` when an `--execute` run writes no ledger), so a manifest's
ledger reference identifies that invocation and cannot alias a peer's trials even if launches
overlap in the same `--run-root` (including the default `tb21_ouroboros_run`). Before Harbor
starts (`extra.recovery_checkpoint`), the manifest already records `official_command`,
`agent_environment_force_build`, `harbor_job`, `disclosure_ledger: ""`, and the job-name scope.
The unversioned files in `--run-root` (`run_manifest.json`, `harbor_command.txt`, and
`disclosure_ledger.json`, which is updated atomically as a latest compatibility view whenever a
ledger is written) are shared last-writer-wins conveniences, not a consistent tuple under overlap;
give every launch its own `--run-root` for independent reporting.

Default unnamed runs create a fresh Harbor job each call (`YYYY-MM-DD__HH-MM-SS__<8 hex>`, Harbor's
timestamp shape plus a random suffix) and keep their ordinary grades (`leaderboard_valid`,
`debug_only`, `local_low_k`). An explicit base `job_name` passes unchanged when it stays inside
`jobs_dir` — including jobs-root spellings `.`, `""`, `./`, and the canonical `jobs_dir` path,
which Harbor 0.18 resolves to `--jobs-dir` itself and which stay distinct from an omitted
`job_name`. Non-string, parent-traversing (`..`, `sub/..`), or escaping `job_name` values are
refused before writing outputs or dispatching Harbor (`outcome: "refused"`, `refusal.stage:
"job_config"`). Launches that share `--submission-root`, model, and dataset share one jobs dir
and one `metadata.yaml` (use separate `--submission-root` directories when runs need different
metadata). The ledger and outcome read only this launch's job, from direct
`<job>/<trial>/result.json` files and nothing deeper or resolving outside it — so jobs-root
spellings count legitimate direct trials without recursively scanning sibling jobs or counting
sibling job-level `result.json` files.

`extra.harbor_job` (`{job_dir, binding, trials}`) records this scope in both preview and execute:
`invocation` (the generated name: trials are this invocation's, also after a non-zero exit);
`named_job` (an explicit base `job_name` with neither stored `config.json` nor prior direct trial
results: a pre-existing empty/parent directory — including one created by a preview with `.` or
`""` — is not by itself a Harbor resume, but because an explicit operator-selected name can be
shared by overlapping writers even on first observation, this run record never claims
`leaderboard_valid: true` and grades `named_job` when `k >= 5` with otherwise faithful settings;
named full-run outputs and image flags remain available, while leaderboard submission requires a
qualifying generated-name run); `reused` (stored `<job>/config.json` — which makes Harbor resume a
matching config or refuse a different one — or prior direct trial results / unreadable direct
entries existed before dispatch). For `reused`, `harbor_job.trials` is `new_or_changed`: only valid
trial `result.json` files (JSON objects carrying `task_name` or `verifier_result`) observed to
appear or change in content during the invocation count, and overlapping writers cannot be told
apart. The ledger is this run's partial observation, not the job's cumulative score (which Harbor's
own job result keeps), and both preview and execute grade it `partial_named_job` with
`leaderboard_valid: false`, whatever `k` and settings (named full-run outputs remain available,
while leaderboard submission requires a qualifying generated-name run). Unchanged
earlier trials, trials unreadable before or after, and malformed or non-trial JSON files never
count. Nothing counts for `unattributed` (`trials: "none"`, when the dispatched job directory never
appeared). A `reused` job with zero
accepted trial rows (including malformed-only or non-trial-only deltas) and an `unattributed` one
write no ledger and leave any existing `disclosure_ledger.json` untouched: `extra.disclosure_ledger`
stays empty and the outcome fails closed (`trials_unverified`, or Harbor's non-zero exit). Genuine
unscored trial rows (e.g. `reward: null`) still write a ledger (`no_scored_trials`), numeric zero
counts as scored (`completed`), and a fresh job without scored trials still writes its ledger
(`no_scored_trials`).

Harbor deletes incomplete direct subdirectories (those without `result.json`) when resuming a job,
so jobs-root spellings (`.`, `""`, `./`, or canonical `jobs_dir`) need their own dedicated jobs
directory (`--submission-root`) and must not share a jobs directory with other jobs. Independent
or leaderboard-submittable measurements need generated job names (no explicit base `job_name`),
distinct `--run-root` directories, and separate `--submission-root` directories when metadata
differs.

## Dataset identity (v6.79.0 — matters for any non-TB2.1 Harbor dataset)

`run_tb.py` is dataset-parametric, so the dataset identity is now threaded instead of
assumed in two places that used to hardcode TB2.1:

- **Per-task wall-clock cap.** The adapter reads `[agent].timeout_sec` from the task's own
  `task.toml`, taking the task from Harbor's record of the trial (`<trial>/config.json`, written
  before the agent phase in Harbor 0.18.0, 0.24.0 and 0.32.0): the package `<org>/<name>@sha256:<digest>`
  the dataset manifest pins, read at `~/.cache/harbor/tasks/packages/<org>/<name>/<digest>/task.toml`
  (harbor's `PackageTaskId.get_local_path`), or a local task path. The package keeps its own org,
  which a multi-org dataset does not share: FrontierHarness (`frontier-harness-eval/...`) lists
  `terminal-bench/<task>` packages, and before 2026-11-29 its Max and Low series (trial names
  `e2__<task>__…`) ran 215 of 215 trials deadline-blind. The trial's agent metadata records
  `task_timeout_source`, written before the agent phase so timed-out and failed trials keep it.
  On harbor 0.13.1, which keeps no per-trial `lock.json`, a package given by tag takes the newest
  cached version of that same package. A trial with no such record falls back to a name lookup under the
  dataset's org (`<org>/<name>` travels through the job config; the cache holds `terminal-bench/`,
  `gaia/` and `scale-ai/` side by side). That org is AUTHORITATIVE: a miss uses no cap at all —
  there is deliberately no fallback to another org's cached entry, because the borrowed field is
  the wall-clock cap and borrowing it runs the task under a different benchmark's deadline
  (`frontier-bench/frontier-bench` verifier caps are 600s against terminal-bench-2-1's 3600s, and
  both are routinely cached side by side). A dataset with NO org still searches by name only —
  and REFUSES on ambiguity: if two orgs cache the same task name, no cap is used rather than a
  foreign dataset's cap.
- **Submission subtree.** The leaderboard tree was hardcoded as
  `submissions/terminal-bench/2.1/…`, so a run on any other dataset would have been filed
  under the TB2.1 tree. It is now derived from the dataset name
  (`<org>/<family>-<major>-<minor>` → `<family>/<major>.<minor>`), which keeps the TB2.1
  output byte-identical. **Disclosure:** the derivation only guarantees TB2.1's layout. The
  exact expected path for any OTHER leaderboard must be read from that leaderboard's own
  `SUBMIT.md` at submission time (submission mechanics are the fastest-rotting fact in this
  area — `harbor leaderboard submit` was removed upstream within weeks); use
  `--submission-subtree` when it differs. For a local smoke this path is cosmetic.

## Agent/verifier env passthrough and web tools (v6.79.0)

- `--agent-env`/`--verifier-env` forward `KEY=VALUE` pairs to harbor's own `--ae`/`--ve`
  (present in harbor 0.18 and 0.20). These are deploy knobs like `--n-concurrent`, not
  leaderboard-config fields, so they do not affect `static_validation`.
- **Where those VALUES end up (corrected — the earlier "values never enter the run root"
  claim was false, and false on the Harbor-Index path where the judge key goes through
  `--ve` and the upload is public).** Two different writers:
  * *Ours*: no value enters any artifact this launcher writes — the manifest records
    `agent_env_keys`/`verifier_env_keys` (NAMES only) plus the typed
    `env_passthrough_persisted_by_harbor` fact, and `harbor_command.txt` and stdout print
    a redacted command.
  * *Harbor's*: harbor persists its own `JobConfig` INTO the job directory, i.e. inside the
    tree that gets uploaded — `harbor/job.py` writes
    `config.model_dump_json(indent=4, exclude_defaults=True)` to
    `<jobs-dir>/<job_name>/config.json` (one timestamp level below the `--jobs-dir` we
    pass), and the same env dicts are re-serialized into the job `lock.json` and every
    trial's `config.json`/`lock.json`/`result.json`. `--ae` lands in `agents[].env`, `--ve`
    in `verifier.env`. Harbor's `templatize_sensitive_env` (`harbor/utils/env.py`) filters
    them by variable NAME only. Measured against the installed 0.18.0: a value equal to
    `os.environ[NAME]` becomes `${NAME}` (no leak); a NAME matching
    `KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|AUTH` is written as
    `value[:4] + "****" + value[-3:]` — a *partial* disclosure, seven characters of a live
    credential, not a redaction; **any other NAME (e.g. `MY_BEARER`) is written verbatim in
    cleartext.** Harbor's `exception.txt` and agent-written log dirs can also carry the
    resolved value.
  * Therefore the submission copy must be scrubbed BY VALUE:
    `scrub_submission_secrets.py --root <job_copy> --secrets-from … --env-passthrough
    NAME=VALUE` for every pair given to `--ae`/`--ve`. It sweeps the whole tree (harbor's
    config/lock/result files included, no filename special-case), sweeps harbor's partial
    form as its own needle, verifies zero leftovers independently, and REFUSES (exit 2,
    nothing modified) when a value cannot be swept safely — a maybe-scrubbed public upload
    is worse than no submission.
  * The sweep is not literal-only. Everything harbor persists an env value into is JSON, so a
    value containing a quote, a backslash, a control character or a non-ASCII character is on
    disk ESCAPED (`abc"12345678` is stored as `abc\"12345678`). Every needle is therefore
    expanded into the forms a JSON writer produces — derived by running `json.dumps` itself,
    both `ensure_ascii` settings, never a hand-kept escape table — and BOTH the replacement
    pass and the independent verify pass use that expanded set, so `verify_leftovers=0` cannot
    be reported while a secret survives in any persisted form.
- `--base-job-config` deep-merges an upstream JobConfig UNDER our block. On 4.1 only the
  fields listed above may be set in it. The `agents[]` block — including `agents[0].name`, whose absence
  permanently invalidates a submission (terminal-bench-2-1#121) — always stays ours.
- **Agent web tools stay OFF by default** (`--disable-agent-web`, the reward-hacking guard)
  and `metadata.yaml` declares no `web_search` role while they are off. A dataset whose
  own rules permit web access is run with the explicit `--allow-agent-web` flag, which
  prints a loud non-leaderboard-faithful warning for TB2.1 and is recorded in the manifest
  and the disclosure ledger — never a silent default. While they are off the container also
  gets no starter skill, no host MCP server, no provider-side search, and no tool that reads
  GitHub or installs a skill; a trial whose server still offers any of these is refused
  before its task. Only task-declared MCP servers are exempt. Shell commands keep the network the task itself allows.
- **The container is a fresh install plus recorded differences (2026-12-24).** Before that an
  unnamed host settings file also passed on its context mode, efforts and review-cycle cap,
  and records described only what was sent. Compare such series only after checking those
  settings; name the old file with `--settings-path` to repeat one. See README "Runtime
  State In The Container" for the order and the per-trial records.
- **Every reviewer row the container can run is declared; the rest is disclosed (2026-09-02;
  review-pool adapter 2026-10-08).** The Required result review executes every review-pool row on its
  configured delivery (owner R2), so `metadata.yaml` declares the rows the container's panel
  actually runs — api packet rows and configured-subagent native inspection rows, by model id.
  The container roster is DERIVED from the host roster (`common/model_slots.py`,
  `container_subagents_setting`; the host roster is read operator-environment first, else the
  `--settings-path` file — the one precedence shared by `run_tb.py` and the container adapter's
  `_container_env`): the container gets the one-model actor and the enabled API reviewers
  (their own model id, effort and delivery). The launcher controls delegation in the
  container (`--allow-subagents` or the methodology preset), independently of the host switch.
  The container gets one seat on the measured
  model when the host pool has no enabled API seat. The default follows the product
  (today `native`: the reviewer opens files itself). With `--model`, each enabled API
  reviewer keeps its own delivery. `--all-model` rebuilds the panel on the measured
  model: to repeat an excerpt-only series, set `"delivery": "packet"` on **every enabled
  API reviewer** of a nonempty host pool (`OUROBOROS_SUBAGENTS` in the environment,
  otherwise the settings file). A mixed panel gives `--all-model` the product default.
  Packet reviewers see only the beginnings of files, 16,000 characters in all.
  Where `review_pool` is absent, check the original version and settings before comparing.
  The shipped cross-model review
  defaults are never substituted, and a malformed host roster is a typed refusal recorded on
  the manifest, never a declared-but-never-run default. An agent-session row structurally
  cannot run inside a Terminal-Bench task container: the image has no harness CLI/daemon, the
  forwarded-env allowlist carries no harness credentials, and the container secret policy
  forbids them. It is therefore NOT forwarded and never declared as a used model (a
  declared-but-never-run model would misrepresent the submission). With plain `--model`,
  omitted session reviewers appear in the typed
  disclosure `extra.triad_rows_not_executable_in_container` (the rows' `harness[=model]`
  targets, in row order) in `run_manifest.json`, as the same list in a comment line of
  `metadata.yaml`, and admission prints one warning naming the seats. With `--all-model`
  these disclosures cover the rebuilt panel, not the original host list.
  Runs before 2026-09-02 ran and declared only the panel's
  non-retrieving api rows, with the shipped defaults substituted when none existed; runs whose
  pool carries retrieving rows are not comparable on the acceptance axis with those, and a
  submission must be read against its own `metadata.yaml` and manifest. `metadata.yaml` cannot
  distinguish an api packet row from a native inspection row: both are declared under the
  historical label `commit_review_triad` by model id, and a seat on the measured model dedupes
  onto it (`agent+commit_review_triad`). The forwarded configuration, irrespective of whether a
  review ran or a reviewer opened any particular file, is `review_pool` in each trial's
  agent metadata: every seat's `subagent_id`, `route{kind, target_id[, profile_id]}`, `effort` and
  `delivery` (`packet`/`native`; `session` for an agent-session row). A fixed-model run's manifest
  carries the same record as `harness.fixed_model_actor.review_pool`, beside `mismatches`; every
  launched run's manifest carries the container's whole roster as `available_subagents`, with reviewers under the names that
  the host gave them: a saved job's digest is of these. Each trial's `review_pool` has the names they ran under.
- **Harbor version.** The launch manifest and ledger record `harbor_bin`, the observed
  `harbor_version` (empty if unknown) and `harbor_env_effective`. An explicit `--harbor-env`
  takes priority over `environment.import_path` or `environment.type` in the base job config.
  Harbor defaults to Docker. Use `--harbor-bin` to select the pinned environment.

## Reproducing earlier series

For a published 2.1 result use the source revision, settings, job files and Harbor **0.18.0**
of that run. An explicit `--methodology tb2.1` on this checkout recovers the 2.1 defaults,
dataset name, model label and directory layout. A saved job can still import
`devtools.benchmarks.terminal_bench.harbor_installed_agent:OuroborosTerminalBenchAgent`.
Jobs without the new options keep their original workspace fallback, integrity note and
live-verifier service policy. If a named 2.1 job exists in the old layout, a launch that
omits both preset and dataset refuses to start it over on 4.1. Choose the dataset explicitly.
The installer and runtime of this checkout have evolved,
so record the source revision alongside the model before comparing numbers.

FrontierHarness is an independent preset of `run_tb.py`. Select it with
`--methodology frontier-harness-v1.1` and keep that series' original Harbor environment.
It retains its own review, web retrieval, subagent, clock and resource settings.
The earlier Frontier-Bench dataset name is recognized for historical jobs only.

## Review-mode disclosure

The historical record used blocking task review; the v6.56.0 GPT/Gemini rows used
advisory review. Keep those series separate. Today `--task-review-mode` selects
`auto` (default), `required` or `off`. Required review calls the panel; the author
decides how to act on its findings. Blocking is no longer selectable.

Since 2026-08-15 `OUROBOROS_REVIEW_MAX_CYCLES` bounds paid review waves. Each trial
records `review_max_cycles` and `review_max_cycles_source` (`server_settings`, agent environment override,
launch environment, host settings or product default). See the [trial metadata field
map](README.md) for the separate `forwarded_settings` effort fields.
Once the cap is spent, the next review wave is refused with the typed
`review_cycles_exhausted` reason (on that review, and as an escalation event); the agent then
decides whether to deliver, so an exhausted cap does not by itself end the task. Runs from
before 2026-08-15 are not comparable on this axis, nor are adapter runs from 2026-08-21 to
2026-11-29, which pinned `unlimited` against this paragraph unless their launcher overrode it.

## Historical 2.1 leaderboard submission

Since ~2026-07-08 the official TB2.1 submission channel is the GitHub PR flow
in <https://github.com/harbor-framework/terminal-bench-2-1>
(`leaderboard/SUBMIT.md` = SSOT): public Hub job → `lb submit` opens a PR →
CI static analysis → auto-promotion (bot re-owns the trials and the PR) →
maintainer `/judge` + `/apply` → merge = the leaderboard row. The previous
`harbor leaderboard submit` CLI was removed (harbor PR #2230) and the old HF
PR flow is a frozen 2.0-only archive. See README "Submitting to the
leaderboard" for the verified mechanics. Methodology-relevant consequences:

- **The run must be LAUNCHED with a named job config** (`harbor run -c` with
  `agents[].name` set to the adapter class name). Bare `--agent-import-path`
  records `agents[0].name = null` in the job config, which static analysis
  can never match against the trial-side agent name — the submission is
  permanently invalid and the uploaded job config cannot be fixed post hoc
  (terminal-bench-2-1#121). `run_tb.py` generates such a job config (the file
  the saved `--config` names). A declared `reasoning_effort` sets `OUROBOROS_EFFORT_TASK`
  and both helper bounds (`OUROBOROS_EFFORT_MIN`, `OUROBOROS_EFFORT_MAX`) to the same level.
  Since 2026-11-29 the `--all-model` reviewer uses Auto unless `--review-effort` pins
  it explicitly; earlier the launcher pinned `low`. For Auto without a declared level,
  restore the original bounds on resume (see [README.md](README.md)).
- CI requires an **ATIF trajectory for every rewarded trial** (the direct
  `trajectory.json` upload; the trial row must carry `trajectory_path`). The
  adapter emits it in-container at the end of each trial; pre-existing runs
  are backfilled with `build_atif_trajectories.py` BEFORE the first upload.
  Trajectories are derived verbatim from the recorded logs (tool calls, the
  model's progress narration, host notes as `system` steps, final answer,
  token/cost totals) — no synthesis. The
  maintainers run an LLM judge over these trajectories (reward-hacking
  review; flagged trials are zeroed at `/apply`).
- Submitted jobs become **public**. Because campaign runs inject provider
  keys into task containers (disclosed limitation below), the submission copy
  of a job MUST pass `scrub_submission_secrets.py` (blank the flat and named
  credentials in embedded settings, sweep literal values and their forms
  JSON-escaped once, twice or three times, and verify that none remains)
  before upload. Each `--secrets-from` accepts a UTF-8 settings object or a
  text list of literal `name: value` entries. A `.json` path or content starting
  with `{`, `[` or `"` (after whitespace) must parse as settings JSON, never as
  a text list. Embedded settings use the same decoder, including the named
  connections list whether stored directly or as a JSON string. Unreadable or
  malformed settings sources stop the tool before any change. So does a known
  settings credential shorter than 8 characters: regenerate the job without it
  or remove every copy of the value by hand before re-running, since the next
  run cannot look for a removed value. `--root` is the whole job copy, never a
  subdirectory. Unlistable or uninspectable entries, unreadable files and
  secrets in non-text files also stop the tool before any change. Restore
  readability or recreate an intact copy; do not omit a source to get a clean
  result. An interrupted or failed rewrite is never resumed: the tool puts
  `.scrub-incomplete` in the copy
  before its first write, removes it only after verification succeeds, and
  refuses a tree that still holds it, since the earlier run may have removed
  the only record of a value. Do not upload such a copy or delete the marker;
  discard the copy, copy the original job directory again, and run the tool on
  the fresh copy. Do the same for a copy that an earlier version of the tool,
  which left no marker, may have left partly scrubbed. The marker records a
  stopped or failed run; it is no guarantee across a power loss, after which
  the copy is also discarded. Scrubbing only removes credential values;
  results, traces, and disclosure artifacts are uploaded unmodified.
- Numbers submitted to the leaderboard must come from `leaderboard_valid`
  generated-name runs (k≥5, no overrides, agent-web off, no explicit base
  `job_name`) under the review-mode disclosure rules above; advisory-mode rows
  must not be presented as the blocking record.

## Known limitations

- **Ouroboros data root visible to task shells (masking not yet applied).** The
  agent's own data root lives inside the task container and a task shell could
  in principle read it. The bwrap filesystem isolation precedent (GAIA, ef363ff)
  is the candidate fix; applying it to TB is deliberately DEFERRED to its own
  design review (v6.56.0 sprint decision) — TB campaign runs execute WITHOUT the
  mask and this is a disclosed known limitation, mitigated by trace audits
  (reward-hacking sweep over tools.jsonl / solve traces).
- For the selected official OpenRouter key, preflight reads `/api/v1/key`
  `limit_remaining`; gateway keys skip that check. Another trial can spend the
  reported headroom first, and an uncapped key (`limit: null`) has no threshold.
- Infra failures (DNS, 429 storms, install timeouts) are classified
  infra-vs-genuine BEFORE scoring; k<5 partials are marked low_k and never
  compared against the leaderboard.
