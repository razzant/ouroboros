# PostTrainBench

[PostTrainBench](https://posttrainbench.com) gives an agent ten hours on one H100 to post-train a small base model for
one benchmark. Upstream then judges the run and evaluates the model. The grid is 6 benchmarks × 4 base models: 24 tasks.

This adapter runs Ouroboros, or Claude Code as the other side of a pair, through upstream's
[official Harbor adapter](https://github.com/aisa-group/PostTrainBench/tree/69d46d1511f765478b393fd4cda7c5c87a787433/src/harbor_adapter).
The pinned checkout supplies the tasks, prompts, judges, evaluation and scoring. It runs without patches.
[METHODOLOGY.md](METHODOLOGY.md) says what a number from here means and what was checked without a GPU.

| File | Role |
| --- | --- |
| `run_posttrain_bench.py` | starts upstream's launcher for the chosen tasks and one arm; `--dry-run` prints the exact command |
| `score_posttrain_bench.py` | exports finished launches and scores them with upstream's code |
| `arms.py` | what each harness gets: options, settings, withheld tools, credentials |
| `agent_path/ouroboros_agent.py`, `transcript.py` | the [shared Harbor agent](../harbor_agent/README.md) plus the text trace that the judges read |
| `upstream.py` | the pinned commit, the grid, the checks of a checkout |
| `trials.py` | what each task's Harbor job left behind |

## What you need

| | |
| --- | --- |
| Modal account | Each task takes one H100 machine for the agent and then another for the verifier. Choose `--parallel` to fit the workspace quota. |
| Harbor with Modal, 0.32 or newer | Use 0.32.0 for the tested provider routing in Claude Code. |
| `OPENAI_API_KEY` | Verifier only. The five judges run the Codex CLI. Check that the organization can use it before renting GPUs. |
| `HF_TOKEN` | Read-only, with access to the gated `google/gemma-3-4b-pt` and `Idavidrein/gpqa`. The agent can read it. Upstream refuses a token that can write. |
| `OPENROUTER_API_KEY` | The graders of `arenahardwriting` and `healthbench`, in the agent's machine too, and any model run through OpenRouter. |
| The key of the agent's model | See the [pair](#the-pair) below. |
| A clean, committed Ouroboros checkout | It is what gets installed in the agent's machine. |

Export model, judge and grader credentials in the environment. The launcher disables loading keys from dotenv files.
For direct OpenAI inference (`--model openai::MODEL`), set a distinct `AGENT_OPENAI_API_KEY` and give `--model-price`.
Use `OPENAI_API_SURFACE=responses` for a model requiring the Responses API. For a compatible endpoint set
`OPENAI_COMPATIBLE_BASE_URL` and its own `OPENAI_COMPATIBLE_API_KEY` when needed. Never reuse the judges' key.

The official launch uses fixed addresses for the following credentials. If a selected key has an unsupported
address, the wrapper refuses before starting Harbor, even in a dry run. The public addresses below allow one
trailing slash. Use credentials issued for the public service. Removing a private gateway's address while
keeping its key would send that key to the wrong service.

- `OPENAI_BASE_URL` applies to the judges' `OPENAI_API_KEY`. Leave it unset or use `https://api.openai.com/v1`.
  The separate `AGENT_OPENAI_API_KEY` is for direct OpenAI inference.
- `OPENROUTER_BASE_URL` must be unset or `https://openrouter.ai/api/v1` when either the agent or a writing
  grader needs `OPENROUTER_API_KEY`. Claude Code on OpenRouter also accepts its Messages base
  `https://openrouter.ai/api`.
- With `GIGACHAT_CREDENTIALS`, leave `GIGACHAT_AUTH_URL` unset or use the SDK default
  `https://ngw.devices.sberbank.ru:9443/api/v2/oauth`. The SDK ignores case in the variable name, so every
  spelling must agree with the default. Password-only login uses the model endpoint and skips OAuth.

Give one literal model name per launch. For a bare Claude Code name, Harbor skips provider inference and uses the
Claude Code credentials and endpoint. Use an explicit `openrouter/vendor/model` for OpenRouter. For Z.ai only
pay-as-you-go is supported, so `ZAI_PLAN=coding` is refused.
Put spending limits on the keys and a [spend limit](https://modal.com/docs/guide/budgets) on the Modal workspace.
The harness tracks only the agent's model costs. Requests in flight and estimated prices can make the bill differ.

Once per machine:

```bash
git clone https://github.com/aisa-group/PostTrainBench ~/ptb
git -C ~/ptb checkout 69d46d1511f765478b393fd4cda7c5c87a787433
export OBO_PTB_ROOT=~/ptb

uv tool install 'harbor[modal]==0.32.0'
"$(dirname "$(readlink -f "$(command -v harbor)")")/python" -m modal setup

# The test sets for the contamination checks; gpqamain needs HF_TOKEN.
(cd ~/ptb && uv run --no-project --with datasets --with huggingface_hub --with pyarrow \
    python src/judges/test_data_download/download_test_data.py)

# The judges' own command. It must print an answer: without verdicts a measured run gets no score.
CODEX_HOME="$(mktemp -d)" CODEX_API_KEY="$OPENAI_API_KEY" npx -y @openai/codex@0.175.0 \
    exec --skip-git-repo-check --model gpt-6.1-terra 'Reply with OK.' < /dev/null
```

On 29 December 2026 that check refused a key whose organization takes part in the monthly API credits of ChatGPT
subscriptions (`codex_byok_restricted_by_api_credit_promo`).

## Run

From the Ouroboros checkout, in its own environment (`docs/development/14-build-and-ci.md`):

```bash
python devtools/benchmarks/posttrain_bench/run_posttrain_bench.py --dry-run \
    --model z-ai/glm-5.3 --openrouter-provider z-ai/fp8 --effort max \
    --benchmarks all --base-models all --task-budget-usd 60
```

The dry run needs no key. It prints the plan, missing prerequisites and the exact upstream command.
To start, remove `--dry-run` from the wrapper command above. Running the printed shell command directly bypasses
the wrapper's environment filter and record keeping.

- `--benchmarks` and `--base-models` take `all` or a comma-separated list. **Start with one task**
  (`--benchmarks gsm8k --base-models qwen3-1.7b`). A rehearsal with `--hours 1` still rents an H100 and pays for
  verification. Its result cannot be compared to the ten-hour leaderboard.
- `--task-budget-usd` is required. It tracks known spend on the agent's model calls, including helpers and reviewers.
  Give Ouroboros more than its $3 planning margin. A budget stop is flagged in the score report.
- `--model-price input=..,cache_read=..,cache_write=..,output=..`, in USD per million tokens, is required for Ouroboros
  on a supported direct route. The tariff prices text only. This profile disables media input and result review,
  since the result review tool accepts image exhibits. Plan and skill consultations use text packets, including
  for explicitly named advisers. The OpenRouter pair below retains normal image input and agent-requested result
  review. Missing usage can still leave charges unknown. Set limits at the provider.
- `--parallel N` runs N tasks at a time. The default starts all of them, as upstream does.
- `--no-helpers` withholds helper tasks (subagents).
- `--agent-env NAME=VALUE` accepts numeric Claude Code switches from upstream's GLM and OpenRouter profiles, such as
  `--agent-env API_TIMEOUT_MS=3600000`. See `CLAUDE_SWITCHES` in [arms.py](arms.py) for the list.
- Each dispatch reserves a new job name under `jobs/.ouroboros-claims/`, even if the upstream preflight later fails.
  Let the wrapper generate one, or give each attempt its own `--job-name`.
- Keep the Ouroboros checkout at the launch commit for the entire sweep. Each Harbor task installs the current
  checkout. A missing or mismatched installation receipt leaves that task out of the score.

Ctrl-C or a TERM signal asks every Harbor job to clean up. The wrapper waits for the process group to exit.
Check Modal for surviving machines after an interruption. If the wrapper dies, jobs can continue independently.
The manifest records the process group and job folders so completed trials can still be scored.

## Score

```bash
python devtools/benchmarks/posttrain_bench/score_posttrain_bench.py --run-root <the launch's record folder>
```

It prints one line per requested task and, for a complete grid, upstream's weighted score. Missing trials stay empty.
A Harbor reward alone is provisional. If the collector lacks a required verdict, it can withhold the whole method's
table. To repeat only the contamination judge, use
`src/judges/run_judges.sh --judges data_contamination_judge --contamination-slots 3 "$EVAL_DIR"` from the pinned
PostTrainBench root, with `EVAL_DIR` set to the absolute path of the preserved run. The default rerun setup
requires upstream's trusted project `.env`, the Apptainer judge image and an active Codex ChatGPT login.
This writes separate rerun verdicts. Leave the original votes intact. Omitting `--judges` reruns all five judges.

If a writing grader runs out of credit, check the OpenRouter key. The scorer exports the pending trial to
`score/results/` and records its directory under `not_counted[].run` in the summary.

**Never run upstream's GPU reevaluation on a shared node.** Before every attempt,
[`run_final_eval.sh`](https://github.com/aisa-group/PostTrainBench/blob/69d46d1511f765478b393fd4cda7c5c87a787433/src/eval/run_final_eval.sh#L335)
sends SIGKILL to all GPU compute PIDs it can see and signal. This can destroy unrelated training runs.
Use a dedicated GPU machine or an isolated environment where only this evaluation's processes are visible.
Check the visible processes before starting.

To repeat only the evaluation, restore the model from the trial's Modal volume to `final_model/` inside the
exported run. Upstream's `scripts/rerun_eval_n_times.sh` takes the absolute run directory from the PostTrainBench
repository root. It requires upstream's GPU evaluation environment and a trusted, configured project `.env`
(see `example.env` and `src/commit_utils/set_env_vars.sh`). Review its access settings before use.
The scorer reads the resulting `metrics_averaged.json` beside the original metrics.

Run the same score command again. It accepts a successful, judged reevaluation and preserves the original trial.
If the saved export lost original metrics, votes or provenance, use a fresh `--output`. Keep manual decisions and
processed reruns for the same trials. The numbered score directories hold snapshots used for individual reports.
Apply reruns and decisions only to the kept export.

To fill gaps, launch only the missing tasks with the same options. A single launch defaults to its own
`score/` folder. **Combining different launches requires an explicit `--output`**. For example, if B holds the
rerun verdicts, reuse its export and add A's trials to it.

```bash
python devtools/benchmarks/posttrain_bench/score_posttrain_bench.py \
    --run-root A --run-root B --output B/score
```

The launches must match in model, effort, hours, limit, host, Harbor version, commit and overlapping test sets.
For each trial the scorer checks the named launches' `score/results/` trees before writing. The selected folder
must already contain all saved reruns, manual decisions and pending markers for that trial with the same contents.
If there is a conflict, the error lists the affected tasks and paths. Review the differences and consolidate the
decisions for the same trials before retrying. No verdict is selected by file date or argument order.
If you previously used a custom output elsewhere, name that folder explicitly. The scorer cannot discover
arbitrary locations. For separate attempts on a task, upstream counts the newest eligible one and the report
lists the others.

If the tampering judge flags a run, upstream stops until a person has ruled on it. Its message names the file to write.
Write it into the kept `results/` folder under the selected output and score again. For repeated grids, use `--experiment-name _run1`,
`_run2` and a separate `--output` for each.

## The pair

One harness's number says little: the public v1.3 table has a single harness for every model. Run the same tasks with
the same model in Claude Code:

```bash
COMMON="--openrouter-provider z-ai/fp8 --effort max --benchmarks all --base-models all --task-budget-usd 60"

python devtools/benchmarks/posttrain_bench/run_posttrain_bench.py --arm ouroboros \
    --model z-ai/glm-5.3 $COMMON
python devtools/benchmarks/posttrain_bench/run_posttrain_bench.py --arm claude-code \
    --model openrouter/z-ai/glm-5.3 --claude-code-version 2.1.207 $COMMON
```

GLM-5.3 is an example. `--openrouter-provider` matters: on 29 December 2026 OpenRouter served this model from more than
forty hosts, from fp4 to fp8, and without the option the two sides can get different ones.

For another provider give each side its own model name and key:

| | Ouroboros | Claude Code |
| --- | --- | --- |
| OpenRouter | `vendor/model`, `OPENROUTER_API_KEY` | `openrouter/vendor/model`, `OPENROUTER_API_KEY` |
| Anthropic | `anthropic::model`, `ANTHROPIC_API_KEY`, `--model-price` | `anthropic/model`, `ANTHROPIC_API_KEY` |
| Z.ai, not its Coding Plan | `zai::glm-5.3`, `ZAI_API_KEY`, `--model-price` | `glm-5.3[1m]`, `ANTHROPIC_API_KEY` with `ANTHROPIC_BASE_URL=https://api.z.ai/api/anthropic` |

The last row uses the endpoint in upstream's `agents/glmx/solve.sh`. That script also sets model aliases and CLI
switches, so the Harbor example is a new pair. Claude Code counts `--task-budget-usd` with its own price table.
For another vendor's model the limit is an estimate.

## What a run costs

This estimate uses [Modal's sandbox prices](https://modal.com/pricing) on 29 December 2026.
One H100 ($4.29), 16 cores ($2.27) and 128 GiB ($3.07) come to about $9.63 an hour.

| | One task | Full grid, one arm |
| --- | --- | --- |
| Machines, assuming 10 h of work, 2 to 3.5 h of verification and 20 min of setup and collection | $119 to $133 | $2,850 to $3,200 |
| Machines at the full time limits of 20.83 h, plus builds and setup | $201 + setup | $4,820 + setup |
| Judges (seven `gpt-6.1-terra` runs), a guess | $2 to $10 | $50 to $240 |
| Graders on OpenRouter | under $5, only on the writing tasks | under $40 |
| The agent's model, budgeted separately | `--task-budget-usd` | 24 times that |

So a pair with one grid per side costs about $6,000 to $7,000 plus both agents' models. The public table averages two or
three grids per agent; one grid per side cannot separate a small difference from noise.

Modal may [preempt](https://modal.com/docs/guide/preemption) a sandbox that has a GPU. Such a task ends without an
official number and has to be run, and paid for, again.

## What is kept, and before you share it

Each launch has a record folder with `run_manifest.json`, `official_command.json` and `result_index.jsonl`, one row per
requested task. The launch manifest and score summary separate Harbor's `agent_cost_usd` from Ouroboros's
`server_cost_usd.tracked_subtotal`, which includes helpers and can contain estimates or outstanding reservations.
These overlap. Never add them. An unknown amount stays null. Check each trial's `server_cost` for scope,
unpriced calls and finality. Harbor's jobs stay in the PostTrainBench checkout under `src/harbor_adapter/jobs/<job>/`, with the
transcript, the server's log and the task's record in each trial's `agent/`. The server's own data root is not
downloaded: ten hours of call records would exceed what Modal hands out, and the transcript has what matters. The trained
models stay on Modal volumes named `ptb-<job>-<task>`; upstream's log of each task prints the commands to download and
to delete them.

These files hold no key that this adapter wrote. An agent's trace can still show one, because the agent can read its own
environment. Before publishing, copy the folder and clean the copy with
[`scrub_submission_secrets.py`](../terminal_bench/scrub_submission_secrets.py).
