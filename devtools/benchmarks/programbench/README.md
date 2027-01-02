# ProgramBench

Runs [ProgramBench](https://github.com/facebookresearch/programbench) tasks with [Harbor's ProgramBench adapter](https://github.com/harbor-framework/harbor/tree/v0.32.0/adapters/programbench)
and scores the answers with the official `programbench` CLI. One launcher, `run_programbench.py`, does the whole cycle:
it writes Harbor's task folders from the pinned checkouts, lets Harbor start the agent in the official cleanroom images,
hands every answer to `programbench eval` and writes the report. What the numbers mean is in
[METHODOLOGY.md](METHODOLOGY.md).

## What you need

- A trusted Linux x86-64 host with Docker and `docker compose`. The images exist for this platform only.
  Harbor 0.32 can include container environment values in Docker Compose process arguments. Protect access
  to the process list and the run folder.
- Disk. One image is 0.9 to 2.4 GB to download and about three times that unpacked. The twenty tasks of the gate
  are 21 GB of downloads, all 200 are 209 GB. The hidden tests take another 9 GB.
- The two checkouts and the Harbor CLI, at the pinned versions:

```bash
git clone https://github.com/facebookresearch/programbench && cd programbench
git checkout 895f65916bc5ba34a915d36da321fde0301125ad && uv sync --frozen --no-dev --python 3.12 && cd ..
git clone --depth 1 --branch v0.32.0 https://github.com/harbor-framework/harbor
uv tool install harbor==0.32.0
```

The official checkout needs Python 3.11 or newer. The launcher checks both Git revisions, tracked changes and the
location of the installed evaluator. Results go to `$OUROBOROS_BENCH_RUNS_ROOT/programbench/<run id>`,
by default `bench_runs/` beside this checkout.

## Commands

The examples share these options:

```bash
export OPENAI_API_KEY=...        # a key with a spending limit: the agent's container receives it
export OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1    # and this agrees to that, for --harness ouroboros
run() { python devtools/benchmarks/programbench/run_programbench.py \
  --programbench-root ../programbench --harbor-root ../harbor "$@"; }
```

**See the plan.** Writes the tasks and the Harbor job and prints what would run. Needs no key, Docker or network:

```bash
run --run-id gate --set gate-20 --harness ouroboros --model openai::gpt-6-luna --effort low --task-budget-usd 2 --dry-run
```

**The gate, then the full set.** For a direct provider in Ouroboros, a positive budget needs your four token
prices. Use USD per million tokens from the provider agreement, including cache writes. Pick rates that cover
the context lengths and cache lifetimes you will use. A flat tariff only estimates spend. Cap the key separately.

```bash
read -r -p 'USD per million (input cache_read cache_write output): ' input r w output
price="input=$input,cache_read=$r,cache_write=$w,output=$output"
ouro() { run --harness ouroboros --model openai::gpt-6-luna --effort low --task-budget-usd 2 --model-price "$price" "$@"; }
ouro --run-id gate --set gate-20
# After a pass, start the full set in its own folder.
ouro --run-id full --set full
```

**The pair.** Run the same tasks, model, effort and limits in mini-SWE-agent, the harness of every leaderboard row.
Then use `--score-only --compare` to add the comparison to the Ouroboros report without starting an agent:

```bash
run --run-id gate-mini --set gate-20 --harness mini-swe-agent --model openai::gpt-6-luna --effort low --task-budget-usd 2
ouro --run-id gate --set gate-20 --score-only --compare ../bench_runs/programbench/gate-mini/report.json
```

For both checks in the original gate, add `--codex-baseline /path/to/codex/score.json` to the comparison command.
Both options accept a run's report or a [leaderboard entry](https://github.com/ProgramBench/submissions)'s
`_stats/score.json`. Check `paired.unequal_conditions` and `paired.reference_missing` before using the comparison.
The Codex check uses only shared tasks. Only an Ouroboros run on the fixed twenty with both comparisons can get a
`gate_passed` decision. When the reference is a run of ours, all twenty tasks must have matching conditions in
mini-SWE-agent. An external leaderboard entry supports the original gate but cannot establish harness parity.

**Single tasks.** `--task <id>` (repeatable) or `--task-file <file>` with one id per line.

**Check the host without a model.** Harbor's oracle copies the reference as root. This checks the pipeline and should score near 1.0.

```bash
run --run-id oracle --task psampaz__go-mod-outdated.bb79367 --harness oracle
```

### Options worth knowing

| Option | Meaning |
| --- | --- |
| `--model` | `openai::gpt-6-luna` calls OpenAI directly (`OPENAI_API_KEY`), `anthropic::…` Anthropic (`ANTHROPIC_API_KEY`), `openai/gpt-6-luna` OpenRouter (`OPENROUTER_API_KEY`). A key paired with an address override such as `OPENAI_BASE_URL` is refused. Use a direct key in a clean environment |
| `--effort` | required with `--model`. Choose a level supported by the model and both harnesses |
| `--task-budget-usd` | stop new calls at this tracked spend. Unpriced or in-flight calls can take the total higher. `0` means unlimited. With a budget mini-SWE-agent stops if LiteLLM cannot price a call |
| `--model-price` | direct Ouroboros runs only. Four rates as above. OpenRouter uses its public catalog. mini-SWE-agent uses LiteLLM |
| `--n-concurrent` | tasks solved at the same time, each with `--cpus` and `--memory-mb` |
| `--no-harbor-verifier` | skip Harbor's diagnostic score. Its timeout is two hours for most tasks and four hours for four tasks |
| `--no-eval`, `--score-only` | only answer, or only judge what is answered |
| `--eval-cpus` | the official CLI's `--docker-cpus`; by default ten, or as many as the host has |
| `--eval-workers`, `--eval-branch-workers` | the official CLI's `--workers`, `--branch-workers` |
| `--retry-task <id>` | answer a finished task again; see METHODOLOGY "Attempts" |

### Stopping and continuing

Press Ctrl-C once to request a stop and container cleanup. SIGTERM and SIGHUP request the same stop
unless the parent process ignored them. A launch under `nohup` keeps ignoring SIGHUP.
A second interrupt can cut cleanup short. **Remove `--retry-task` when continuing** unless you want to pay
for those attempts again. Without that option the launcher starts only tasks without a finished attempt.
How many run at once and whether Harbor's verifier runs may change between launches. A launch with
other tasks, model, limits or `--eval-cpus` is refused and needs a run id of its own.

The launcher allows each CLI a day per task in its batch. On timeout it requests a stop. After a stop request or
Ctrl-C it gives that process up to five minutes to exit. If a stuck CLI had to be killed, check for leftover
containers before continuing.

An answer is judged once. If the judging itself went wrong, for example on an overloaded host, move
`official/<task>/<task>.eval.json` out of the folder and start the command again. The ledger keeps the old verdict.

Exit code 0 means every assigned task was judged (with `--no-eval`, answered). This can include failed agent
attempts. Check `trial_errors` and the task rows. Exit 1 covers incomplete results and seed admission failures
such as an unclean checkout. Exit 2 indicates an argument or launch refusal. Ctrl-C returns 130.

## The run folder

| Path | Contents |
| --- | --- |
| `report.json` | the newest report with the three numbers, one row per assigned task, Harbor's diagnostic and tracked cost |
| `run_configuration.json` | how every answer here is made |
| `result_index.jsonl` | one row per assigned task and launch, only ever added to |
| `official/<task>/` | the archive that is judged, which trial it came from, and the official verdict; `programbench info <run>/official` reads this folder |
| `superseded/<task>/` | earlier answers of repeated tasks, with their verdicts |
| `launches/<launch>/` | one launch: `run_manifest.json`, its report, the task folders and `harbor/`, Harbor's job with every trial |

Trials hold the agent's transcripts and paths of your host. Treat the folder as private. Harbor keeps a second copy of
every workspace for its verifier, build output included (`launches/*/harbor/*/artifacts/workspace`). After a launch these
copies may be deleted.

Use a clean checkout for measurements. The `--allow-dirty-seed` option is for local debugging. Its manifest records
the tracked diff but cannot reconstruct untracked files. Use a fresh run ID after editing them.

## Moving a pin

The pins are in [tasks.py](tasks.py) and [cleanroom_images.json](cleanroom_images.json). Move them in a commit of their
own and compare no run from before with one from after. A new Harbor version may change the generated tasks; then
`official_env.py` stops with `refused: task.toml: expected …`, and its edits have to be read against the new template.
The digest of an image:

```bash
docker buildx imagetools inspect programbench/jqlang_1776_jq.b33a763:task_cleanroom_v6 --format '{{.Manifest.Digest}}'
```

## Tests

`tests/test_programbench_harbor.py` runs whole launches against stand-ins for Harbor, Docker and the official checkout.
On a Docker host with the oracle example's image, `python scripts/run_tests.py tests/test_programbench_reference_docker.py -m integration`
checks in a real container that the agent cannot read the reference binary.
