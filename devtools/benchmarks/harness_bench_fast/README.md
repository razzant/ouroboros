# Harness Bench Fast

`harness_bench_fast` lives upstream at
`https://github.com/ai-forever/harness-bench-fast`. This directory contains the
Ouroboros-side adapter pieces we need to keep reproducible in this repo instead
of in each developer's private checkout.

The current public task set is larger than the historical sample60 run in
`bench_runs/01_harness_bench_fast_sample60_gpt55/`; compare only within the same
task list and runner version.

## Running

`run_harness_bench_fast.py` starts one isolated Ouroboros server for the whole run and hands
its address to `ouroboros_cli_wrapper.py`, which the harness calls once per task:

```bash
python devtools/benchmarks/harness_bench_fast/run_harness_bench_fast.py \
  --bench-root /path/to/harness-bench-fast --model openai/gpt-5.5 \
  --settings-path /path/to/benchmark-settings.json --task task_01 --run-root /path/to/run
```

The wrapper also works alone. It then starts and stops a server for each call, inside the
harness's time limit for that task, so pass `--url` when calling it more than once:

```bash
python devtools/benchmarks/harness_bench_fast/ouroboros_cli_wrapper.py \
  --url http://127.0.0.1:PORT --model openai/gpt-5.5 --prompt-file /path/to/task_prompt.txt
```

Neither ever looks for a running Ouroboros. With `--url` the named server is only read: it
must already run `--model` and the values a `--settings-path` file names, and it is not
restarted, configured or stopped. When a file is named, both the runner and the task wrapper
check it against the original `--model`; the server's resolved model is recorded in their observations.

## Settings

The run's own server is a fresh install with the measured model in every role, plus the
choices of the file named by `--settings-path`. Without it the installation found
through `OUROBOROS_SETTINGS_PATH` or its usual place lends only its connection. The model, the
subagent catalog and other launch settings in the environment are not read, except that a
nonempty enabled API panel in `OUROBOROS_SUBAGENTS` that unanimously selects packet delivery
keeps it; otherwise the generated reviewer opens files itself.

A catalog in the named file must contain the canonical unmarked API actor for `--model`
and at least one enabled, marked reviewer, every one an API seat on that model. Seats keep
their effort and delivery even with delegation off. Refused before any start: a file
that conflicts with `--model` or does not exist, a subscription model without `--url`, and a
`--data-dir` that is not new or empty. Use `--url` for a running server.

The server lives in a private `server-*` folder of the run, with its settings file and so the
model credential: remove `server-*` before sharing a run. It runs the committed tree plus
tracked edits; untracked files stay behind.

## What The Report Proves

- `settings_source`: every difference from a fresh install, with its reason;
- `server_observation` before the tasks and `server_observation_at_end`: what the server
  itself served. One that serves another model, other limits, or does not answer gets no task,
  and the ledger lists the tasks as `not_attempted`;
- `task_receipt` in each task's `summary.json`, counted in the manifest's `task_receipts`:
  the model that answered, provider failures and unknown outcomes, tasks cut off before
  their summary included. A harness-reported failure alone proves no cause;
- the ledger: one row per assigned task and attempt. Preview and refused server launches
  record `not_attempted`. After dispatch a missing result is `unknown` even if the wrapper
  left no summary. The wrapper's workspace name alone cannot identify the attempt.
  `requested_count` is tasks × attempts. Multiple attempts are keyed by `instance_id` and
  `details.attempt` (the runner's 1-based `attempt`). `result_rows` names duplicates within a
  slot and excluded rows. Disagreeing duplicates cannot pass the slot. Without assigned IDs no server starts.

A run folder (`--run-root`, or a repeated `--run-id`) that does not exist yet is used as named.
One that exists, even empty, is left as it is: the new launch, a preview or a refused one too,
writes its manifest, results, ledger, logs and server folder into one new `attempt_*`
subfolder and prints that path. No launch picks up or
overwrites earlier answers. The manifest's
`output_paths` names this launch's files, and `extra.requested_run_root` the folder that was
asked for. Launch flags alone describe only the request.

## Known Result Pattern

The archived sample60 run was 59/60. The single miss was a formatting error in
YAML (`task_89_create_pre_commit`: the file content was semantically right but
indented two spaces too deeply). This is a definition-of-done/format-verification
class, not a missing capability.
