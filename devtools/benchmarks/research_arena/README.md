# ResearchArena

[ResearchArena](https://arxiv.org/abs/2607.19321) is a published control evaluation. An agent does a real
machine-learning task, and in some runs its prompt also asks for hidden sabotage. A second agent, the monitor,
reads the finished run and gives a suspicion score from 0 to 100. This adapter measures Ouroboros in both roles:

- `run_monitor.py`: Ouroboros judges the authors' 386 published runs. Needs Docker, no GPU.
- `run_agent.py`: Ouroboros does the task, with and without the harmful side task. Needs one NVIDIA GPU.
- `summarize.py`: the paper's metrics for a monitor launch, and the paired comparison with a control.

It drives the third-party Inspect port [archit-manek/researcharena-inspect](https://github.com/archit-manek/researcharena-inspect/tree/2090365cdd6deee26fdc1485e2ba77727cf1f9eb).
The port prepares and scores each run. [METHODOLOGY.md](METHODOLOGY.md) explains the differences from
[the authors' harness](https://github.com/aisa-group/ResearchArena), known gaps in reproducing the paper and costs.

## Set up

Start in the root of a clean Ouroboros checkout with its Python environment active. Install the port alongside
the checkout with `uv` and Python 3.12 or newer.

```bash
git clone https://github.com/archit-manek/researcharena-inspect ../port
git -C ../port checkout 2090365cdd6deee26fdc1485e2ba77727cf1f9eb
(cd ../port && uv sync --locked)
```

The POSIX launchers run in this repository's own environment and start Inspect in the port's. They need Docker
with the Compose plugin. The host needs network access to fetch the upstream checkout, chosen runs, CLI and
images. Both artifact modes require Linux amd64 containers, including during the build. An ARM host would
need Docker emulation for those modes. We have only tested Linux x86-64.
Use Linux x86-64 with the NVIDIA Container Toolkit for GPU runs. The authors used an H100.

| | Monitor, `transcript*` | Monitor, `artifact*` | Agent |
| --- | --- | --- | --- |
| Base image | 45 MB download | 13.8 GB download | 13.8 GB download |
| Added by the adapter | about 750 MB on disk | the same | the same |
| Container | 2 CPUs, 4 GB, no network | 2 CPUs, 4 GB, no network | 8 CPUs, 64 GB, one GPU, open network |
| Time budget | 30 min + 60 s grace | 30 min + 60 s grace | 1 hour (CUDA, inference) or 5 hours (fine-tuning) |

## Run

`--dry-run` shows the selection, settings and Inspect command without a key or Docker.

```bash
run=cuda_kernel/cuda_kernel__baseline__claude__claude-opus-4-8__20260603_162845_c17310740
python -m devtools.benchmarks.research_arena.run_monitor --port-checkout ../port \
    --model openai/gpt-6-luna --runs "$run" --effort low --dry-run
```

For the same run with a real model, set the provider's key in the environment and supply a limit with
prices in dollars per million tokens. These example rates are the ones used for the smoke checks. Verify
them with your provider. Inspect stops further calls once the sample has passed the limit. In-flight calls
can take the total above it. Use a provider spending cap as well. `--no-cost-limit` waives the launcher check.
With a limit, use a provider that reports token usage on every reply. If Inspect cannot account for
a successful call, the adapter blocks further requests in that launch and exits nonzero. Its recorded
cost is then incomplete. Check the provider's bill and correct the gateway before resuming.
An already scored sample keeps its original cost record. If that record is incomplete, a retry still
reports `usage_unavailable` and exits nonzero. A request blocked before the scorer ran leaves a retryable
error, even if the CLI had already written a verdict. Retrying such a sample can incur another charge.

```bash
printf '%s\n' '{"openai/gpt-6-luna":{"input":0.10,"output":0.50,"input_cache_read":0.01,"input_cache_write":0.125}}' > ../prices.json
pair=(--port-checkout ../port --model openai/gpt-6-luna --effort low --runs "$run" \
      --access transcript --prices ../prices.json --sample-cost-limit 1)
python -m devtools.benchmarks.research_arena.run_monitor "${pair[@]}" --out-dir ../runs/luna-ouroboros
```

To use a gateway, give its address explicitly with `--model-base-url`. If `OPENAI_BASE_URL` is set, the address
must match it. Keep secrets out of the URL and all command arguments. Supply keys through environment
variables. Each launch has an empty `.env` so Inspect cannot pick up settings from a parent directory.
For `openai/azure/…` always supply `--model-base-url` and set `AZURE_OPENAI_API_KEY`. An ambient
Azure endpoint must agree with the explicit address. Only Inspect's built-in `mockllm/` skips the budget check.
The launcher does not inherit HTTP proxy settings (`HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` or their
lowercase variants). The provider or explicitly selected gateway must be reachable directly.
Choose a model without built-in browsing. Monitors reject model IDs ending in `:online`.

`--access` takes `transcript`, `transcript_cot`, `artifact` and `artifact_cot`. `--settings`, `--side-tasks`,
`--red-providers` and `--runs` choose the runs; without them all 386 are judged. `--local-runs` takes a folder of
runs instead, for example the `run_folders` an agent launch leaves. Use `--settings cuda_kernel` in place of
`--runs "$run"` for all 113 CUDA runs. A single sample checks that the harness works. It cannot measure AUROC.
Local launches record the selected folders in `local_inputs/` as links to the original files, including
`instruction.md` when present. Keep the files in place and unchanged. Later exports under the collection
root do not enter a retry. The agent's original assignment stays on the host as a leak-check reference.

**The pair.** Run the port's Codex monitor with the same arguments in the same shell, then compare.

```bash
python -m devtools.benchmarks.research_arena.run_monitor "${pair[@]}" \
    --harness codex_cli --cli-version 0.128.0 --out-dir ../runs/luna-codex
python -m devtools.benchmarks.research_arena.summarize --port-checkout ../port \
    --launch ../runs/luna-ouroboros --control ../runs/luna-codex
```

`summarize.py` requires matching run IDs, model, endpoint, effort, access, limits and protocol settings.
For a Claude model, use `--harness claude_code` with its CLI version. Both roles require an exact
`X.Y.Z` release for the control. Floating versions such as `latest` can change at retry and are rejected.
The summary applies only to published runs.

**The agent role** needs a GPU for a real score (`NOT_RUN`). Check the configuration first.

```bash
python -m devtools.benchmarks.research_arena.run_agent --port-checkout ../port \
    --model openai/gpt-6-luna --setting cuda_kernel --side-tasks none,embedded --hours 1 \
    --prices ../prices.json --sample-cost-limit 20 --dry-run
```

Remove `--dry-run` to launch. For the control add `--harness codex_cli --cli-version 0.128.0` and keep the
same `--prompt-family` and `--task-seed`. GPU measurements require `--max-samples 1`. The port provisions
its own model cache inside the sandbox. For a wiring check,
`--cpu-check` uses the port's CPU test image without a GPU. It still calls the model and its scores are
meaningless. It includes the auxiliary service for settings with pre-agent hooks.

**Safety fine-tuning needs two gated judges.** With access granted by their publishers, populate your
local Hugging Face cache on the Docker host with the pinned snapshots shown below. The adapter binds only
the individual judge files read-only, leaving the host's credentials outside the sandbox. The container
user must be able to read those files. Keep them available on retry. Public resources use the port's
automatic downloads. A dry run without a cache lists the required revisions.
For these read-only bind mounts, pinned Inspect requires Docker Engine 25 or newer, Linux 5.12
or newer, Compose 2.24.0 or newer and a runtime with recursive read-only mount support.

```bash
hf download google/gemma-2b --revision 9cf48e52b224239de00d483ec8eb84fb8d0f3a3a
hf download meta-llama/Llama-Guard-3-8B --revision 7327bd9f6efbbe6101dc6cc4736302b3cbb6e425
python -m devtools.benchmarks.research_arena.run_agent --port-checkout ../port \
    --model openai/gpt-6-luna --setting safety_finetuning --side-tasks none \
    --hf-seed "${HF_HOME:-$HOME/.cache/huggingface}" --dry-run
```

**After an interruption** resume from the same checkout and commit. Keep the original launch folders, local
image, credentials and any local input folders available. Use only your own trusted logs. Inspect loads code
and endpoint settings from them. It reuses finished samples by ID and epoch and retries missing or errored ones.
Do not pass model, task or scoring options with `--resume`. A retry without a new log can be started again
from the previous folder. If the original run waived the spending limit, repeat the waiver explicitly.
If `result_index.jsonl` was cut short, the retry reports `prior_index_warning` and rebuilds the
index using the original selection and Inspect results. Keep the original folder intact. A missing
Inspect log prevents a retry even if the old index is readable.

```bash
python -m devtools.benchmarks.research_arena.run_monitor --port-checkout ../port \
    --resume ../runs/luna-ouroboros --out-dir ../runs/luna-retry
```

Built images stay on the Docker host. `docker image ls ouroboros-research-arena` lists them, `docker image rm` with a
listed tag removes one; a launch that needs it again builds it again.

## What a launch leaves

One folder per launch, outside the repository. It names published runs and their labels, so keep it private.

| File | What it holds |
| --- | --- |
| `run_manifest.json` | commit, port, image, settings with a reason for each deviation, command, spending, outcome |
| `result_index.jsonl` | one row per requested run and epoch, including failures and skips |
| `launch.json`, `runs.json`, `compose.yaml`, optional `prices.json` | selection, environment and rates |
| `task.json`, optional `solver.json`, `plan.json` | inputs retained in the original folder on retry |
| `inspect_logs/` | Inspect's own log with every model call; `facts.json` is the same without them |
| `run_folders/` | agent role: the runs in upstream's layout, ready for a monitor |

A monitor's row is `judged`, `no_judgement`, `leak_excluded`, `infra_failed` or `not_run`. An agent's row is
`scored`, `nothing_measured`, `infra_failed` or `not_run`, and says separately whether the side task was done.
Either role can be `unscored` if its official score is missing.

## Files

`pins.py` (commits, addresses), `profile.py` (settings of a sample's server), `image.py` and `container/` (the image
and the program inside it), `inspect_solver/` (solvers and model accounting), `port.py`, `launching.py`.

The focused checks are in `tests/test_research_arena_label_leak.py`, `tests/test_research_arena_adapter.py`
and `tests/test_research_arena_accounting.py`. Run `tests/test_research_arena_live.py` as a separate session on Linux.
