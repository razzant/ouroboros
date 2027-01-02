# Ouroboros Benchmark Devtools

This directory contains tracked operator tooling for reproducible benchmark
work. These files are reviewed when touched, but are not imported by the
runtime core and are not packaged as app runtime code.

## Integrations

- [harbor_agent/](harbor_agent/README.md) provides the shared installed Ouroboros agent,
  container runner, task MCP support, network endpoints and ATIF traces for Harbor.
- [terminal_bench/](terminal_bench/README.md) defaults to Terminal-Bench 4.1 on Harbor 0.32.0.
  Use `run_tb.py` for a recorded plan or run, `--methodology tb4.1-cpu` for the 63 CPU tasks,
  `tb2.1` for historical runs, and `frontier-harness-v1.1` for FrontierHarness.
  `run_harbor_smoke.py` records small local runs in the common result index.
- `osworld/` — OSWorld 2.0-aligned step-loop adapter (pinned
  `xlang-ai/OSWorld-V2@c261cb57`, 500-step budget, official `show_result.py`
  result layout, VM-state-aware prompting + terminal `final_answer` audit
  capture) plus logs-only audit tooling; runnable against a local
  vmware/docker OSWorld checkout, cloud providers and checkpoint curves not
  implemented — see `osworld/METHODOLOGY.md`.
- `swe_bench_pro/` — SWE-bench Pro patch capture/grading. Frozen prepared
  repos use `pro_predictions.py`; persistent evolutionary runs use
  `e1v2/run_pro.py` / `e1v2/auto_run.py`.
- `swe_bench/` — standard SWE-bench prediction helpers.
- `editbench/` — isolated measurement of file-editing tools on a toy repository.
- `gaia/` — Inspect solver, isolated attempts and scoring against the selected sample ids.
- `programbench/` — ProgramBench cleanroom runner (`run_programbench_e2e.py`
  for end-to-end Ouroboros harness runs; `run_programbench.py`
  prepare/package-only).
- `ple/` — [Physical Engineering's Last Exam competition entry](ple/README.md).
  Runs the isolated server and native agents on the kit's injected model.
- `posttrain_bench/` — [PostTrainBench](posttrain_bench/README.md) through
  upstream's own Harbor launcher on Modal: ten hours on an H100 to post-train a
  small model. Runs Ouroboros or Claude Code as the paired side; upstream's
  code judges and scores.
- `continual_learning/` — launcher wrapper for the EXTERNAL CL-Bench
  (continual-learning-bench.com) runner: strictly sequential memory /
  continual-learning runs against a live Ouroboros agent (evolution off).
  Use `run_clb.py`; the runner repo + its `src/systems/ouroboros/` adapter
  are obtained separately (see its README).
- `cybergym/` — Level-1 CyberGym adapter for the pinned
  `sunblaze-ucb/cybergym` source.  Use `run_cybergym.py` for the
  binary-only, private-sidecar protocol; see its README and METHODOLOGY for
  the exact model, provider, final-PoC, and denominator contract.
- `harness_bench_fast/` — Ouroboros CLI wrapper and methodology notes for the
  public `ai-forever/harness-bench-fast` runner.
- `cowork_bench/` — pinned Cowork Bench task-container adapter, persistent MCP
  sessions, campaign spending and resource limits, plus an offline evidence audit;
  see [its methodology](cowork_bench/METHODOLOGY.md) for protocol differences.
- `common/` — shared manifests, result ledgers, safe run roots, secret hygiene,
  and official command builders.

## Output Roots

Write generated run artifacts under an explicit benchmark output root outside
`repo/` and outside live runtime `data/`, typically
`/Users/anton/Ouroboros/bench_runs/...`. Tests must set
`OUROBOROS_BENCH_RUNS_ROOT` to a temporary directory so local test runs do not
pollute real benchmark bundles.

## CLEAN SEED IS MANDATORY FOR SUBMITTABLE RUNS

**BEFORE STARTING ANY SUBMITTABLE / LEADERBOARD RUN, THE SEED WORKTREE MUST BE
CLEAN: `git -C <seed> status --porcelain` MUST BE EMPTY AND
`git describe --dirty` MUST NOT CARRY A `-dirty` SUFFIX. A DIRTY SEED
(UNCOMMITTED ADAPTER EDITS, STRAY FILES) MAKES THE RUN MANIFEST RECORD
`...-dirty`, THE PROVENANCE BECOMES NON-REPRODUCIBLE, AND THE RUN CANNOT BE
SUBMITTED — THE MONEY IS BURNED. IF ADAPTER EDITS ARE NEEDED, COMMIT THEM
FIRST (A WIP COMMIT IN THE SEED IS ACCEPTABLE IF RECORDED IN THE RUN NOTES),
CLEAN UP STRAY FILES, THEN LAUNCH. IF A DIRTY SEED IS DISCOVERED AFTER
LAUNCH, ESCALATE TO THE OWNER IMMEDIATELY (STOP VS FINISH IS THE OWNER'S
CALL) — NEVER STAY SILENT.**

## Shared Sidecar Schemas

- Run manifests record non-secret provenance: requested task ids where the
  benchmark runner exposes them before execution, requested counts/selection
  slots for deterministic first-N runs such as Terminal-Bench, exact argv,
  official command shape, output paths, model slots, the canonical Available-subagents
  projection where the launcher owns it, source commit, dirty-state counts, and hashes.
  Defaults are adapter-specific (`run_manifest.json`,
  `<predictions>.run_manifest.json`, or `osworld_preflight.run_manifest.json`).
- Result ledgers are denominator-preserving Ouroboros JSONL files. They record
  every requested instance, including setup failures, timeouts, and empty
  patches, even when the official benchmark prediction/submission format only
  accepts successful rows. Defaults are adapter-specific (`result_index.jsonl`,
  `<predictions>.ledger.jsonl`, or `osworld_preflight.ledger.jsonl`). A row's
  `official_eval_status` is `unreported` unless its adapter states one;
  `not_run` is an explicit claim that the official evaluator never ran.

These sidecars are audit artifacts, not replacement scoring. Official benchmark
harnesses and official result files remain the scoring authority.

## Run profiles and observations

Ordinary adapters migrated to `common/run_profile.py` start from the product's
fresh-install settings. Their profiles declare benchmark-specific differences and
why they exist. First-save values that would switch to legacy behavior if left
out (e.g. `low` and the unlimited task ceilings) are carried independently of
those choices. As on the product's first save, changing Safety for benchmark
tasks leaves background-work Safety at its own fresh default unless the profile
chooses it separately. A declared environment override must survive the saved file.

Treat the profile, the selected server's observation and the completed task's
receipt as separate evidence. The observation reads that server's own Settings
and current runtime mode; the task receipt is where a reported model or
withheld-tools contract comes from. Reviewer delivery is configuration, not
evidence that a reviewer ran. Where the methodology forbids web access, submit
with the task policy `allowed_resources.web=false` (including remote image URLs)
and the shared tool exclusions (network built-ins, skill lifecycle and new
independent roots that do not inherit the task policy). Read back server search,
agent routes, starter selection and the live skills catalog. Task-declared MCP
may be retained only as an explicit adapter exception. These checks do not
restrict shell egress or server-side evolution; use container/host network policy
for direct access and scope evolution separately. Use a loopback IP literal when
verifying a server's data root.

Ordinary API review seats use the product's file-reading default. For a
historical packet series, set `delivery: packet` on the active API reviewers
in `OUROBOROS_SUBAGENTS`. The template renderer can do this with one switch:
`python -m devtools.benchmarks.common.run_profile render <template> --review-delivery packet --output <new-file>`.
Use the resulting file as the profile and supply credentials separately.
If `OPENAI_BASE_URL` is set, `OPENAI_API_KEY` belongs to that gateway. Do not
combine it with a direct `openai::` role. To use both services, put the gateway
pair in `OPENAI_COMPATIBLE_BASE_URL` and `OPENAI_COMPATIBLE_API_KEY`.
ProgramBench, PLE and the OSWorld computer-use bridge keep packet review to
preserve their file boundaries. See each adapter for its admission checks.

Raw manifests, paths, arguments, settings files, logs and task records are
private run inventory. For ordinary SWE-bench, use `--report-output` for a
separate, explicitly requested settings-and-counts projection. See the
[SWE-bench methodology](swe_bench/README.md#server-and-result-methodology).

To check the settings on fresh servers without a provider key, run
`python scripts/run_tests.py tests/test_benchmark_live_profiles.py` on Linux
as a separate session. It reads twelve profiles across eleven adapters and
runs one toy SWE-bench edit through the CLI against a scripted loopback model.
It neither downloads task sets nor runs external evaluators.

## Historical scaffold choices (v6.55.0)

Older templates and published runs used these settings. Read the individual
adapter's profile and observation for the current run:

- Cost pacing (v6.56.0): tasks with a finite budget receive latched in-task
  COST facts (50/25/10% remaining + ~80%-spent crossing) from the
  `task_pacing` SSOT; `budget_profile.cost_hard_stop_pct=0` (SWE-Pro/PB
  profiles) disables the in-task hard stop AND the wrap-up affordability rail,
  so deadline/rounds own the bounds.

- `OUROBOROS_MAX_WORKERS=4` — worker capacity for decomposition within one
  task (the root takes one lane), separate from the number of trials. The roster
  and delegation settings decide which models are selectable. Terminal-Bench `run_tb.py --all-model` pins
  the actor and review seats to the solve model; plain `--model` keeps enabled
  host API review seats, which can also be selected for delegation when enabled.
  The smoke wrapper generates one reviewer on the solve model. See
  [model selection](terminal_bench/README.md#model-selection) before comparing runs.
- `OUROBOROS_SAFETY_MODE=light` — bench containers/rendered data roots are
  disposable jails; deterministic guards stay, the LLM safety pass is kept for
  integration tools only. User defaults are untouched.
- `OUROBOROS_RUNTIME_MODE=pro` for CONTAINER benches (Terminal-Bench,
  SWE-bench Pro, ProgramBench, OSWorld). GAIA stays `light`: its solver runs
  without workspace isolation against a live repo, so pro would grant benchmark
  prompts write authority over the system body.
- `claude_code_edit` disabled in bench solve profiles — external agent-session
  delegates are a separate experiment. (D10 retired the tool itself;
  `disabled_tools=["claude_code_edit"]` also withholds the successor `delegate_start`.)

Per-bench METHODOLOGY files carry the full rationale.

## Methodology Rule

Benchmark changes must be general-purpose harness improvements first. Do not add
task-specific answers, hidden verifier knowledge, or resource/timeout overrides
that violate a benchmark's official submission rules.

## Upstream-Drift & Protocol-Fidelity Pre-Flight (MANDATORY before any expensive run)

Four checks, each of which failed at once in the CLB v6.81.0 campaign
(continual_learning/METHODOLOGY.md §10-§12) and would have cost the whole
budget if the run had been the submission:

1. **Upstream drift.** Check the external benchmark repo's commits/PRs/issues
   AFTER our pin (via GitHub API/web; do not fetch into the pinned clone). A
   metric/scale change can ship as **re-scored reference artifacts with no
   task-code commit** — when reference artifacts carry two reward copies
   (top-level vs nested), prove which one the local scorer reads before
   trusting any number it prints.
2. **Empirical protocol fidelity.** Verify every protocol parameter by its
   ARTIFACTS, not its flag. Multi-seed must mean different question orders:
   diff prompt hashes across seeds BEFORE mass spend (CLB: `--run-index` was
   accepted and silently dropped on 4/6 domains — five "seeds" were five
   replicates). This generalizes the "declared vs applied" settings rule to
   the harness itself.
3. **Read submission requirements BEFORE the run, not after.** Which arms are
   mandatory (stateless baseline!), how many seeds, which artifact layout,
   whether a public implementation link is required — and run in
   submission-shape via the official runner from the start. Money burned on a
   non-submittable path converts to a submission only by fabricating
   provenance, which is prohibited.
4. **A pinned local scoring script is not ground truth.** Reconcile local
   normalization against the PUBLIC leaderboard (top-1 value, last-updated
   date). A mismatch means a convention divergence to be root-caused — not
   "the other party's numbers are stale". Never compare two systems' raw
   scores without proving they are on the same scale.

## LifelongAgentBench Status

`lifelongagentbench` (arXiv 2508.19005) has NO adapter here: the external
runner is unavailable (only traces from a prior external run exist), and
the observed 100% run was a metric artifact — the runner lacked a gold oracle,
so e.g. a NULL-primary-key task graded as pass. Do not cite that number.
Status: blocked until a real runner with gold labels is obtained.

## Memory between tasks

`memory_mode=empty` gives a task a folder of its own that is empty at the start.
Tasks on one server still share its memory. A task's scratchpad and knowledge
notes are saved in the server's data root, and the first request of every later
task there carries the scratchpad and the index of the notes, also when the tasks
work in external folders. The order of such tasks can therefore affect their
answers. A task starts from nothing only on a server with a data root of its own.

A start has read the server's memory since 21 August 2026 (`3459dd12e4`); until
then it read the task's own folder. The SWE-bench Pro, GAIA, OSWorld and
Terminal-Bench results of 1 and 2 August 2026 in the main README are older than
that change.
