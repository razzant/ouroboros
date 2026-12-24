# Harness Bench Fast

`harness_bench_fast` lives upstream at
`https://github.com/ai-forever/harness-bench-fast`. This directory contains the
Ouroboros-side adapter pieces we need to keep reproducible in this repo instead
of in each developer's private checkout.

The current public task set is larger than the historical sample60 run in
`bench_runs/01_harness_bench_fast_sample60_gpt55/`; compare only within the same
task list and runner version.

## Wrapper

`ouroboros_cli_wrapper.py` is a thin generic CLI adapter. It reads the task
prompt from `--prompt-file` or the trailing command arguments, then calls:

```bash
ouroboros run --memory-mode empty --quiet --prompt-file <saved-prompt-path>
```

Use `--data-dir` with a fresh, isolated directory and `--settings-path` with a
dedicated profile. The runner binds relative paths (including `OUROBOROS_SETTINGS_PATH`)
before changing directories. The runner and wrapper resolve the `--model` pin through the
product settings loader before launch. A saved catalog takes priority over the
environment. It must contain the canonical unmarked API actor for `--model` and
at least one enabled, marked reviewer; every enabled reviewer must be an API
seat on that model. Seats keep their effort and delivery even with delegation
off. Use a dedicated `{}` settings file to allow the launcher to generate the
actor and review seat when the resolved settings are compatible with `--model`.
The generated seat uses the product's file-reading default unless the environment
catalog has a nonempty enabled API review panel that unanimously selects packet delivery.
Incompatible settings are refused before dispatch. The manifest and task summary
describe the launch configuration. An already running server can be reused by
`ouroboros run --start`; these records cannot attest its settings.

Example:

```bash
python devtools/benchmarks/harness_bench_fast/ouroboros_cli_wrapper.py \
  --prompt-file /path/to/task_prompt.txt \
  --ouroboros-bin /path/to/.venv/bin/ouroboros \
  --data-dir /path/to/fresh-data --settings-path /path/to/benchmark-settings.json \
  --model openai/gpt-5.5 \
  --repo-dir /path/to/repo
```

## Known Result Pattern

The archived sample60 run was 59/60. The single miss was a formatting error in
YAML (`task_89_create_pre_commit`: the file content was semantically right but
indented two spaces too deeply). This is a definition-of-done/format-verification
class, not a missing capability.
