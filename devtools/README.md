# Ouroboros Devtools

`devtools/` contains operator-side and benchmark support code that should be
versioned with Ouroboros without becoming part of the runtime core.

Rules:

- Generated logs, datasets, run outputs, Docker layers, and secrets do not live
  here.
- Choose a benchmark output root outside the source checkout and runtime data;
  use each runner's documented output option or `OUROBOROS_BENCH_RUNS_ROOT`.
- Runtime modules must not import `devtools`.
- This is not an immune-system bypass: touched files are reviewed normally.
- Promote code out of `devtools` only through a separate reviewed runtime plan.

## Test-retirement instruments

DEVELOPMENT "Retiring and merging tests" retires a class of tests by a re-runnable rule. Each tool
states its contract in its module docstring:

- `test_census.py` claims every default-lane test function for the first rule that applies and
  writes `decisions.csv` and `totals.json` to an explicit output directory. Rerun it after a
  target merge to regenerate the candidates.
- `protected_tests.py` regenerates `tests/protected_tests.json`, the set the census subtracts.
- `coverage_census.py` measures per-test coverage on a runner, reduces it there to a small digest,
  and answers locally which deletion candidates cover a live product line no survivor covers.

## Physical checks of the finished screen

`ui_physical_checks.py` is the advisory reporter of `docs/DESIGN.md` "How to build a screen". It measures the top
band's line on every page the sidebar offers (given `--url` of a running UI), reads the shadows, blur, radii, weights
and spacing of the first-party sheets against the recorded debt `ui_scale_debt.json` (`--write-debt` rewrites it,
never from an empty reading), and on the same pages measures what a notice, a floating command, a menu or a sheet lies
on: it warns where a notice or a floating command leaves an available control unreachable, a press meeting it at none
of the nine points read across it (`docs/DESIGN.md` §10 "Layers and dismissal": a menu or sheet may cover what lies
under it). Each check says `clean`, `warn` or `not_run` with its reason and its facts, and names what it did not
measure; the run exits 0 and gates nothing. Its contract is in its module docstring.
