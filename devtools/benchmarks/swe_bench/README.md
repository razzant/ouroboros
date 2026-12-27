# SWE-bench Devtools

These helpers generate official SWE-bench prediction JSONL files for a set of
already-prepared local task checkouts.

They do not download datasets, reset repositories, or score benchmark results.
Evaluation remains the official SWE-bench harness:

```bash
python -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Verified \
  --predictions_path /path/to/predictions.jsonl \
  --max_workers 1 \
  --run_id ouroboros
```

Prediction rows produced by `swebench_predictions.py` contain only:

```json
{"instance_id": "...", "model_name_or_path": "...", "model_patch": "..."}
```

Supported preset aliases in `presets.py`:

- `full` -> `princeton-nlp/SWE-bench`
- `lite` -> `princeton-nlp/SWE-bench_Lite`
- `verified` -> `princeton-nlp/SWE-bench_Verified`

Input rows must provide `instance_id`, a clean git `workspace_root` or
`--workspaces-root`, and `problem_statement` or `prompt`. If `base_commit` is
present, the helper refuses to run unless the checkout HEAD matches it.

The helper also writes sidecar artifacts next to the predictions path unless
explicit paths are supplied:

- `<predictions>.ledger.jsonl` records every requested instance, including
  invalid input, dirty workspaces, timeouts, non-zero Ouroboros exits, and empty
  patches.
- `<predictions>.errors.jsonl` contains failure rows for operator debugging.
- `<predictions>.run_manifest.json` records provenance and official eval command
  shape.

When an output name is reused, the launcher moves previous predictions and
sidecars to siblings with a common `.previous_<stamp>` suffix after admission
and before reading the new input. A launch refused at admission keeps its own
stamped manifest. Run concurrent jobs with separate output paths.

## Server and result methodology

By default the launcher starts one isolated server when the first valid task is
ready. `--settings-path` names its profile, `--model` pins the measured model
roles while retaining any explicitly named subagent roster, and
`--isolated-data-root` selects a new or empty root, so an earlier queue cannot restart.
Provider keys stay with their connection's source. Relative paths resolve from the
caller. With `--url` the launcher checks the named server without changing it.
Settings and state are read before dispatch and again at the end when available.

Each attempt has a fresh CLI artifact directory. A patch written through the
CLI's verified `--patch-out` survives a typed best-effort execution exit,
including when review never evaluated the objective. Custom `--cli` commands
must support `--patch-out`. The result ledger retains the exit code and runtime
reason and labels provider failures separately. No patch is borrowed from a
previous attempt. The official
predictions JSONL is written as patches finish; the ledger retains the full
assigned denominator. Actual scores still come from the official evaluator.

Use `--report-output settings-report.json` for a shareable settings and counts
projection, including the number of typed provider failures. Keep the run
manifest, logs, input/prediction files, result ledger and per-attempt records
(private `<predictions>.attempts/` or `--logs-dir`) private unless separately
checked. The local server's `<predictions>.server/server-*/settings.json` is
owner-only on POSIX and may contain credentials; keep that directory private as
well. Retain any separately named data root with the same care.
