# GAIA Adapter

Maintained adapter for running Ouroboros against GAIA through the official
`inspect_evals/gaia` task and scorer.

Generated runs go under `bench_runs/gaia/` (or `OUROBOROS_BENCH_RUNS_ROOT`), never
inside `repo/` or live runtime `data/`. Settings are a fresh install's plus the choices
named in `settings_base.json` and the flags. Keep a provider's key and custom address
together in the template, environment or saved settings. A template key with an
address supplied only by the environment goes unused. Use explicit route IDs for
`--vision-model` and each entry of `--review-models`, e.g. `openai::gpt-4o` for direct
OpenAI. See [METHODOLOGY.md](METHODOLOGY.md).

```bash
python devtools/benchmarks/gaia/run_gaia.py --dry-run   # manifest + planned settings; no key, no port
python devtools/benchmarks/gaia/audit_leakage.py --run-dir <run>
python devtools/benchmarks/gaia/score_gaia.py --run-dir <run> --leakage-audit                   # with re-runs
python devtools/benchmarks/gaia/score_gaia.py --log <run>/launches/<launch>/inspect_logs/<log>  # one chosen log
```

Each launch into a run folder keeps its manifest, settings, server data, logs and attempts in
`launches/<launch>/`; `run_manifest.json` beside it is a copy of the latest launch's.
Run `run_gaia.py` rather than Inspect with the solver alone: the launcher starts the server the
solver needs. Keep the manifests even for `--log`. They identify the profile, connections
and all assigned IDs, including ones Inspect skipped. A missing assignment or an
unverifiable re-run leaves `raw_accuracy` null. A CLI that never started can be retried.
Rebuild older leakage audits before scoring. A preview may reveal a lookup, but a
correct answer with an incomplete trace leaves the adjusted score null.
