# OSWorld

| Benchmark | Launcher | Where the agent runs |
| --- | --- | --- |
| [OSWorld 2.1](https://github.com/xlang-ai/OSWorld-V2/tree/osworld-v2.1) | `run_osworld_v2.py` | Inside each AWS VM, through the official hybrid runner |
| [OSWorld-Verified 1.0](https://github.com/xlang-ai/OSWorld) | [`run_cu_bridge_agent.py`](#osworld-verified-10) | On an isolated host server, through the computer-use skill |

**Each launch method starts a separate result series.** Read [METHODOLOGY.md](METHODOLOGY.md)
before comparing harnesses or reporting results. A local score is self-reported.

## OSWorld 2.1

Start from a clean Ouroboros commit on a Linux host. Run the launcher from
that checkout with its Python dependencies installed. OSWorld runs in a
separate environment. Use a private output directory outside both checkouts
and outside any live Ouroboros data directory.

### Preview without credentials

Only the shallow checkout is needed for this preview. It checks the files
that are present, lists the missing requirements and prints the official
command. It spends nothing, starts no VM and writes a launch manifest.

```bash
export OSW="$HOME/OSWorld-V2"
export RUNS="$HOME/bench_runs/osworld21"
git clone --depth 1 --branch osworld-v2.1 https://github.com/xlang-ai/OSWorld-V2 "$OSW"
python -m devtools.benchmarks.osworld.run_osworld_v2 \
  --osworld-root "$OSW" --run-root "$RUNS/preview" \
  --model openai/gpt-6-luna --effort low --checkpoint-steps 150,300 --dry-run
```

### Prepare the release

1. Request Hugging Face access to both gated datasets
   [tasks](https://huggingface.co/datasets/xlangai/osworld_v2_tasks) and
   [assets](https://huggingface.co/datasets/xlangai/osworld_v2_assets_gated).
   Authenticate on the host. Use Python 3.12+, uv and a fresh mirror directory.
   Leave the Hugging Face metadata in place for offline verification.

   ```bash
   export OSWORLD_FILE_BASE_URL="$HOME/osworld-assets-2.1"
   (
     cd "$OSW" &&
     uv sync --frozen &&
     uv run --frozen scripts/tools/download_osworld_v2_tasks.py --benchmark-release osworld-v2.1 &&
     uv run --frozen scripts/tools/download_osworld_v2_assets.py --benchmark-release osworld-v2.1 \
       --target-dir "$OSWORLD_FILE_BASE_URL"
   )
   ```

2. Clone and deploy [OSWorld-web at osworld-v2.1](https://github.com/Task-Web/OSWorld-web/tree/osworld-v2.1)
   with all its pinned submodules. Keep a clean copy of that source at
   `$WEB` and export `WEBSITE_HOST_SUFFIX` for the deployment. The hosted
   `site.hku.icu` belongs to an older release. Configure `GITLAB_URL` and
   `GITLAB_PRIVATE_TOKEN` for the full suite and any GitLab subset. Use a
   GitLab server that you trust with its redirects too: official code follows
   them with the token.
3. Use the [AWS setup guide](https://github.com/xlang-ai/OSWorld-V2/blob/osworld-v2.1/docs/PUBLIC_EVALUATION_GUIDELINE_v2.1.md).
   Configure AWS credentials or an instance role, `AWS_SUBNET_ID`,
   `AWS_SECURITY_GROUP_ID`, `AWS_KEY_NAME` and `OSWORLD_AWS_SSH_PRIVATE_KEY`
   (path to the matching private key). Allow SSH and OSWorld control and task
   ports including 3000 and 8000 from the runner. Keep the agent services
   on loopback. Create a role that lets EventBridge Scheduler terminate your
   VMs and set `AWS_SCHEDULER_ROLE_ARN`, so that a VM ends even if its launcher
   dies. Without that role the adapter defaults to `ENABLE_TTL=false` and
   refuses an explicit `true`. Otherwise the official scheduler can change
   IAM policies in your account. Keep `ENABLE_TTL` and `DEFAULT_TTL_MINUTES`
   fixed across launches of one run.
   Check the remaining instances after an interruption. This adapter
   needs SSH to the desktop. The release's local Docker provider requires
   KVM and does not expose guest SSH, so use AWS in `us-east-1` here.
4. Build **one** child AMI for both harnesses. Boot the 1920×1080 Ubuntu
   base `ami-01017272139e01feb` from the
   [release manifest](https://github.com/xlang-ai/OSWorld-V2/blob/osworld-v2.1/benchmark_releases/osworld-v2.1.json).
   In that VM use a clean, public-only clone of OSWorld-V2 at the same tag
   and a clean clone of the exact Ouroboros commit being measured. From
   the OSWorld-V2 directory run the following in order.

   ```bash
   sudo bash scripts/tools/provision_claude_code_vm.sh
   sudo bash scripts/tools/provision_codex_vm.sh
   sudo bash "$OURO/devtools/benchmarks/osworld/provision_v2_vm.sh" "$OURO"
   ```

   Here `$OURO` is the absolute guest path to the Ouroboros clone. Remove
   staging clones before imaging. Keep task classes, reference assets,
   evaluation code, keys, cloud profiles and host data off the image. Stop
   the instance, create the AMI and set `AMI` on the host to its ID.
5. Export `PROXY_CONFIG_FILE` pointing to an external private copy of the
   official proxy JSON. Every proxy in it must answer before the first VM
   starts. The official setup
   writes proxy credentials in the guest. Use dedicated credentials. To run
   without proxies, explicitly pass `--no-proxy` to both harnesses and
   disclose it. Some tasks may be blocked.

### Configure models on the host

Export credentials through your secret manager. The launcher ignores
checkout `.env` files. Use separate limited keys. The agent's shell in the
disposable VM inherits its model key. Never reuse a cloud or judge credential
as that key. Use HTTP(S) endpoints without embedded credentials, query
strings or fragments. The addresses are public parts of the run record.

- The example pair uses OpenRouter. It serves one model ID to Ouroboros
  (Chat Completions, [with the cost of every reply](https://openrouter.ai/docs/cookbook/administration/usage-accounting))
  and to Codex ([Responses](https://openrouter.ai/blog/tutorials/codex-cli-openrouter/)).
  Set `OPENROUTER_API_KEY` for Ouroboros and `CODEX_API_KEY` for Codex to
  two separate keys.
- Another gateway works if the VM can reach it and it serves the same model
  through both APIs. Use `--model openai-compatible::<id>` with
  `OPENAI_COMPATIBLE_BASE_URL` and `OPENAI_COMPATIBLE_API_KEY`, and the same
  address as `--base-url` for Codex. Its default is `CODEX_BASE_URL`, as in the
  official runner. The gateway must report the USD cost of **every**
  Chat Completions request, including images and streams, in `usage.cost`.
  Check this before provisioning AWS.
- A direct OpenAI key fits Codex alone. Ouroboros has no price for
  screenshots on that route and could not hold its budget, so the launcher
  refuses it.
- Ouroboros sends the key of a direct route to the provider itself. So the
  launcher refuses `X_API_KEY` for it while an `X_..._BASE_URL` is set.
- Set `OSWORLD_EVAL_MODEL_PROVIDER`, `OSWORLD_EVAL_MODEL_NAME` and
  `OSWORLD_EVAL_MODEL_API_KEY` for the judge. Set
  `OSWORLD_USER_SIM_PROVIDER`, `OSWORLD_USER_SIM_MODEL` and
  `OSWORLD_USER_SIM_API_KEY` for the simulated user. Each service accepts
  a custom `_BASE_URL`. Its `_API_KEY_ENV` can name a different variable
  (in capital letters) holding the key. The simulator takes its provider, key
  and address from the judge if you set none, whatever a task names. Its other
  unset options can inherit task or judge settings.
  Official code looks for a missing provider, key and address one by one, in
  the judge's settings and then in `OPENAI_*`. The launcher refuses a mixture
  that would send a key to an address or a provider it was not given for, and
  says what to set. It also asks for an explicit `_BASE_URL` while another
  variable holds an address under the name of the provider or of the key's own
  variable, such as `ANTHROPIC_BASE_URL` for an Anthropic judge or `X_BASE_URL`
  for a key in `X_API_KEY` or `X_TOKEN`. A key in `CODEX_API_KEY` belongs to
  Codex's address (`--base-url`, `CODEX_BASE_URL` or, in a Codex run, the
  default). Official code gets a key that you name under a name of the
  launcher's own, because provider clients pick up some variables by themselves.
  So an Anthropic gateway gets it as `x-api-key`, also from
  `ANTHROPIC_AUTH_TOKEN`. If yours wants a Bearer token, use its
  OpenAI-compatible address. `MINIMAX_*` variables are not passed on.
  Set up a MiniMax model like any other one. One official video check
  (`check_watermark_correct`) ignores the judge settings, reads
  `OPENAI_API_KEY` and answers "no" without it. Export that key too, because
  the gated tasks may use the check.
  Give the final address of each service. The clients of the judge and the
  simulated user follow no redirect, because some would carry the key along to
  another host. The runner asks each service one short question before booting a
  VM, so a redirect stops the launch there. If a service starts to redirect
  during a run, official evaluation can count the checks that need it as 0.
- Ouroboros enforces a runtime budget on known spend. An answer without a
  price is recorded and not counted. Three in a row end the attempt as
  `unpriced`, because no budget can hold on such a route. Set hard spending
  limits at the providers as well. Unbilled calls, in-flight requests,
  retries, Codex, the judge, simulator and AWS can cost extra.

### Run and compare

Use these commands from the Ouroboros checkout. The default task set is
001–108. Add `--tasks 001,007` for a subset in **new** roots or `--dry-run`
to check configuration first. Then run one task before the suite: nothing asks
the measured model before the first VM, and a wrong key would cost every task
its full time limit. Set `--num-envs` to the number of simultaneous
VMs you can support. Budget up to two hours per agent session by default.

```bash
run_osworld() {
  python -m devtools.benchmarks.osworld.run_osworld_v2 \
    --osworld-root "$OSW" --website-checkout "$WEB" --ami "$AMI" \
    --effort low --timeout-sec 7200 --num-envs 1 "$@"
}

# Intermediate evaluations at the first safe pause after each threshold.
run_osworld --model openai/gpt-6-luna --per-task-cost-usd 50 \
  --checkpoint-steps 150,300 --run-root "$RUNS/checkpoints"

# Matched final-state pair. Official Codex has no checkpoint pause.
run_osworld --model openai/gpt-6-luna --per-task-cost-usd 50 --run-root "$RUNS/ouroboros"
run_osworld --harness codex --model openai/gpt-6-luna --base-url https://openrouter.ai/api/v1 --run-root "$RUNS/codex"
```

Read `launches/<launch>/run_manifest.json` and `result_index.jsonl` in the
same folder. Check `extra.summary` even after exit 0. Official workers record
individual failures as files. The headline mean keeps every requested task.
The official result tree is under `official/`. Keep logs, traces, raw judge
inputs and `launches/<launch>/cache` private. The cache holds files of the VM
as they were.

Stop a launch with one Ctrl+C or SIGTERM and let it end by itself: it closes
its VMs first. Killing the launcher leaves them running.

Look in EC2 yourself for instances named `osworld21-<harness>-<run root name>`
when `official.log` says that AWS did not agree to end a VM, after a launcher or
a worker was killed, and after the connection to AWS broke while a VM started.
In the first case the worker starts no other VM and the launch exits with an
error. In the other two nothing here can end the instance. With
`AWS_SCHEDULER_ROLE_ARN` AWS still does, if official code had already created
the schedule for it.

Repeat a command with the same root to resume an interrupted launch. A scored
task stays scored. Use e.g. `--retry-errors ssh,provider_outage` to archive
specific failed attempts and run only those errors and unfinished tasks.
`--help` lists the failures that can be named. The agent's own results,
time and cost stops among them, cannot be retried. Changing release, task list,
model, budget, image, judge or harness requires a new root.

## OSWorld-Verified 1.0

- `normalize_logs.py` indexes logs-only bundles for analysis.
- `schemas.py` validates the known logs-only JSON layout.
- `settings_base.json` — the bench server's deviations from a fresh install,
  each with its reason under `_why` (single-model, packet review seats,
  `OUROBOROS_MAX_WORKERS=4`, `OUROBOROS_MAX_ROUNDS=200`,
  `OUROBOROS_SAFETY_MODE=light`, `OUROBOROS_RUNTIME_MODE=pro`, no starter
  skill; see the benchmarks index "Run profiles and observations"). It holds
  no key. Render it into the bench server's new data
  root before starting that server, then add the provider key to the rendered
  file:
  `python -m devtools.benchmarks.common.run_profile render devtools/benchmarks/osworld/settings_base.json --output <bench_data>/settings.json`.
  The bridge requires packet review. See METHODOLOGY §6.
- `served_profile.py` reads the isolated server's settings and checks its
  data directory. The bridge owns the per-phase round cap. Read the
  manifest for settings that were checked and the task receipt for tool
  and model evidence.
- **Multiple lanes are supported; the lane-script GENERATOR is not in this
  release.** Overlapping runs are a supported configuration and the smoke uses
  them: several operator-written lane scripts, each invoking
  `run_cu_bridge_agent.py --claim-dir <shared>` against its own isolated bench
  server, over a shared results tree. What was built during this phase and
  EXTRACTED before release is the convenience generator for those scripts
  (`gen_lanes.py`, lane port binding, `lanes.json`); nothing here generates lane
  scripts, allocates lane ports or starts more than one bench server. The
  `--claim-dir` mechanism is what makes overlapping attempts safe and is not
  lane-specific — append-only resumes and retry passes over a shared results tree
  need the same ownership answer. See METHODOLOGY.md §7.9.
- `operator_patches/` — unified diffs for the THIRD-PARTY OSWorld checkout (never
  a fork, never a commit into it; never tasks/evaluators/scoring). Currently the
  docker provider's `LOCK_TIMEOUT` 10s→60s, which together with our constructor
  retry keeps concurrent lanes from dying on `/tmp/docker_port_allocation.lck`.
- `run_cu_bridge_agent.py` is the **persistent-agent** OSWorld runner: it resets
  an official VM, publishes the VM HTTP target into the bench data dir's
  `unix_computer_use` skill state, submits ONE Ouroboros task (`--memory-mode
  empty`), and lets the agent drive the VM through the skill's `osworld_http`
  backend until it finishes. `reset()`/`evaluate()` are the official ones. This
  is the Terminal-Bench / Pointer shape — see the cu_bridge details below and
  METHODOLOGY.md §7 for the protocol deltas that make it NOT the official
  step-loop. Its owner leaves carry the parts that are not the launcher itself
  and are re-exported by it, so behaviour, flags and reward semantics are
  unchanged: `cu_bridge_runtime.py` (shared bench-server call and terminal-answer
  reading), `cu_bridge_prompts.py` (gate/working preambles and acceptance
  claims), `cu_bridge_tool_policy.py` (core-tool allowlist, computed host
  denylist, GUI action set, denied connection tools), `cu_bridge_gate.py` (the
  read-only premise gate) and `cu_bridge_budget.py` (step/round budgets, proxy
  configuration, dataset and step-claim refusals, disclosure counters).

The bridge's `cu_bridge_env.py` manages the desktop and
`cu_bridge_claims.py` owns the cross-lane claims.

- Start an isolated server once with an empty skill directory and the
  rendered settings. Enable `unix_computer_use` in that installation and
  restart the server to load it. Seeding the skill before the first start
  can enable unrelated default extensions. Check that only the intended
  skill is enabled before submitting untrusted instructions.
- One persistent Ouroboros run per task drives the VM through
  `unix_computer_use` (osworld_http backend), instead of the host driving
  `env.step`. GUI actions therefore go straight to the guest `/execute` server
  and are NOT recorded in the official `DesktopEnv.action_history` /
  `traj.jsonl` — only the translated `FAIL` is (METHODOLOGY.md §7).
- Observation modality is **screenshot-only by default**: `ax_tree` (the
  on-demand accessibility-tree fetch) is added to the per-task disabled tools
  unless `--allow-a11y` is passed. A run with `--allow-a11y` must be disclosed
  as "Additional a11y tree used: Yes".
- `remote_exec` (guest shell) stays available — disclose "Additional
  coding-based action: Yes" (matches the Pointer leaderboard precedent). The
  GUI-first preamble is advisory, not enforced. Note `remote_exec` is a
  computer-use SKILL tool acting on the VM guest, not a host tool.
- Host-tool lockdown: the OSWorld instruction is untrusted, so the task is
  submitted with a computed denylist = all core tools minus a small allowlist
  (skill discovery/enable, `view_image`, read-only inspection). Every host
  execution/mutation/VCS/GitHub/service/self-mod/chat surface is blocked by
  construction (`_ALLOWED_CORE_TOOLS` / `_host_denied_tools`); the VM is driven
  only through the `unix_computer_use` skill's ext_* tools. The skill's
  connection-SWITCHING ext tools (`add_connection`/`activate_connection`/
  `use_local`/`clear_active_connection`) are ALSO denied so the task cannot
  switch the pinned VM connection to `local` and drive the host desktop
  (`_DENIED_SKILL_EXT_TOOLS`); read-only `list_connections`/`test_connection`
  and the VM-control tools stay.
- Guards: refuses `--ouroboros-url` on the live desktop port 8765 unless
  `--allow-live-server`; unconditionally refuses a `--data-dir` inside the live
  `~/Ouroboros/data` root (publishing a bench connection there would hijack the
  owner's real skill).
- `task_outcome.json` records disclosure counters (`budget_counters`:
  `llm_rounds`, `screenshots`, `gui_action_calls`, `remote_exec_calls`) and
  `max_rounds_effective`, and a `task_receipt`: the model the task's own record
  names and whether its contract withheld the host tools the runner asked to
  withhold. The manifest records the OSWorld checkout variant and revision
  (`osworld_checkout`) and `a11y_enabled`. The budget is the Ouroboros server's
  `OUROBOROS_MAX_ROUNDS` (200 in `settings_base.json`; the runtime itself ships
  `unlimited`) plus `--task_timeout_sec`; this is NOT a 100-step leaderboard cap —
  report both. A declared `--max-steps` is refused unless that cap is finite.
- The VM sudo password is injected into `prompt.txt` (official OSWorld practice;
  `mm_agents/prompts.py`). Keep run artifacts access-controlled.
- Proxy: for `"proxy": true` tasks the runner enables OSWorld's proxy pool only
  when a proxy config file exists; otherwise the task runs without proxy —
  disclose this in the campaign report.

Example cu_bridge smoke:

```bash
# ISOLATED bench server (fresh OUROBOROS_DATA_DIR, non-default port). --data-dir
# must NOT be the live ~/Ouroboros/data. Screenshot-only unless --allow-a11y.
python devtools/benchmarks/osworld/run_cu_bridge_agent.py \
  --osworld-root /path/to/OSWorld \
  --provider_name docker \
  --path_to_vm /path/to/Ubuntu.qcow2 \
  --task evaluation_examples/examples/multi_apps/48d05431-6cd5-4e76-82eb-12b60d823f7d.json \
  --result_dir /path/to/bench_runs/osworld_cu_bridge \
  --data-dir /path/to/bench_data \
  --target-file /path/to/bench_data/cu_target.txt \
  --ouroboros-url http://127.0.0.1:8780
```

For current official OSWorld comparisons, run on the official
environment/architecture. Google Drive tasks need `client_secrets.json`; if it
is unavailable, use the documented 361-task exclusion path rather than counting
harness setup crashes as model failures.

## Feasibility gate (`--feasibility-gate`, opt-in, off by default)

A read-only premise phase that runs BEFORE the working task. It is a separate Ouroboros
task whose mutating GUI tools (`click`, `move`, `left_click_drag`, `mouse_down`,
`mouse_up`, `type_text`, `key`, `hold_key`, `scroll`) are **absent from the capability
envelope**, not merely discouraged — so the premise cannot be manufactured while it is
being judged. Reading stays available (`screenshot`/`view_image`/`window_list`/`wait`)
and `remote_exec` stays for read-only probes; read-only there is an instruction, not an
enforcement, because deciding in code whether a shell command reads or writes would be
exactly the kind of pattern gate that BIBLE P5 forbids for a semantic decision.

The phase works through a STRUCTURED RUBRIC — requested action → pre-existing referent
→ does absence block the action → is the missing thing acquirable by means the
instruction does not forbid → does a "set X to Y" target merely store the value →
unbound placeholders — and answers one of three words on its last line: `INFEASIBLE`,
`PROCEED`, `UNDETERMINED`. The rubric replaced a description-by-example (v6.81.1): the
v6.81.0 false kills all judged whether the OUTCOME would be meaningful ("no saved Etsy
password to check", "the font is not installed") instead of whether the requested
ACTION was performable.

**It fails OPEN, on a SINGLE verdict.** Only an explicit `INFEASIBLE` ends the example
(translated into the official `env.step("FAIL")` through the same path a self-declared
infeasibility takes, so the claim-marker and scoring sequence is not duplicated).
`PROCEED`, `UNDETERMINED`, an unparseable answer, a timeout whose cancel confirmed, a
crashed phase or any exception all fall through to the full-capability phase, which
keeps its own mid-task `TASK_INFEASIBLE` path. The v6.81.0 revision ran a confirming
CHALLENGER round on every `INFEASIBLE`; its own full-run ledger removed it — 20
invocations, 0 feasible tasks saved, 1 officially-infeasible task lost, 215 worker
rounds burned, and it confirmed all four of the gate's false kills. An identical-prompt
re-read produces correlated errors, not an independent check.

The one condition that does NOT fail open: a premise round whose cancel did not confirm.
That leaves a zombie session sharing the lane's server and skill connection file, able
to act on the VM the worker is scored on (and on the lane's next task). The attempt
aborts as a typed infra row (`blocked` / `gate_cancel_unconfirmed`, exit 2 so the lane —
and with it the zombie's server — dies; the claim is released for a clean retry).

Known limit, stated plainly: this closes the GUI vector, not the shell. `remote_exec` is
a general shell and is read-only in this phase by instruction only — enforcing it in code
would be the pattern gate the constitution forbids for a semantic decision. Two
mitigations follow. (1) `feasibility_gate.json` carries the round's FULL tool trace
(verbatim args, no previews) for offline audit of that promise. (2) The working phase is
re-reset after a PROCEED/UNDETERMINED verdict, so anything the premise phase touched is
discarded before the state that gets scored.

**Every reset republishes the VM endpoint — this is the repair that mattered.**
`DockerProvider.revert_to_snapshot` stops the container and `start_emulator` reallocates
ports, so the VM's address changes on every reset. The 2026-07-28 v1 smoke published it
once, before the gate (83/83 task dirs had `bridge.json` older than their gate record),
so the working phase kept driving the pre-gate address — which, with 16 lanes allocating
from one port range, another lane's container could already own. Feasible-control mean
fell 0.737 → 0.459, with workers reporting empty Desktops, missing task files, and in one
case acting on a different task's presentation entirely. Republishing removed the class:
0 regressions in v2 against 9 at the comparable stage of v1.

**Both resets are also VERIFIED** (`_reset_verified`) against a second, independent
fail-open — this one inside OSWorld: when the guest server misses the setup probe window
`reset()` skips every setup step, logs "Environment setup complete." and returns a
pristine VM with no exception. The runner asserts `is_environment_used` whenever the task
config is non-empty, keeps the screenshot probe (same HTTP path the agent's tools use),
forces the snapshot revert before every retry, and turns exhaustion into a typed infra
row (`reset_unverified`, reward `null`, claim released) instead of a capability zero.
Stated honestly: this guard has not fired in production yet (v2: 24 post-gate resets, 0
retries) — it is defence in depth, not the measured fix, though it does close a real
pre-existing flaw that affects ungated runs on their single reset.
`reset_verification.json` records attempts and the captured `desktopenv` log tail.

Cost and disclosure: a gated run posts UP TO two tasks per example — one when the gate
ends the example, two when the working phase runs — so the manifest reports
`one_run_per_task: false`, `feasibility_gate_phase: true` and
`feasibility_gate_challenger: false` (v6.81.0 manifests say `true` — the flag exists so
readers of both runs see the scaffold difference), and the per-example verdict lands in
`feasibility_gate.json`. Expect roughly double the per-example warm-up and
acceptance-review cost on examples whose working phase runs. See METHODOLOGY.md §7 (4c).

**Validate before trusting it.** The failure mode that matters is a false `INFEASIBLE` on
a feasible task: that scores a hard zero. Measure BOTH the false-INFEASIBLE rate and the
paired score delta against a prior run on a stratified control set of feasible tasks —
not just the recall on infeasible ones — before enabling it for a scored run, and
interleave the classes in the task list: a blocked layout delivers the flattering class
first and the deciding class last.
