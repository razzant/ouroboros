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

## Measure the cost of already-told replies

Run the ordinary first-request report on a disposable data copy. Use the room
ID and the window, reply ceiling and cold density you want to measure.

```sh
python -B devtools/context_fit_report.py --data /path/to/disposable-data --room 1 \
  --window 250000 --reserve 65536 --mode max --ratio 1.0 --told-reply-cost --json
```

The `told_reply_cost` object counts whole, already-told Ouroboros replies still
visible in other conversations. It gives the two requests' raw and
density-adjusted input estimates, input plus reserve, remaining room, and signed
input savings (control minus alternate). Both requests use one capture, the
rendered mode, route geometry and selected tools of that start, and the ordinary
memory renderer and estimator. The alternate takes the existing `F6w` form only
for replies whose summary stays visible (`eligible_replies`). A previous attempt's
fold can hide the newer summary. Replies that would lose their summary stay
whole and count as `excluded_replies`. The estimate includes the rendered
tellings and floor note. Owner words, unread and untold rows, and forms already
taken by the fitter keep their places.
If no replies qualify, both totals come from the original measurement.

“Told” means a summary is available for the work. Several replies can share it;
the report does not check how well it covers each reply. `input_tokens_saved`
can be negative if the replacement costs more. The fitter does not spend any
freed space on restoring other text in this comparison.

Use `--caller root` to measure a queued root's start. Use `--snapshot` when the
disposable copy needs private WAL recovery. The comparison refuses with a reason
if there is no fitting ordinary start or, when replies qualify, the control
redraw differs from that start. It emits aggregate estimates and is incompatible with
`--dump` and `--session-provider`. It measures one offline start with a
standalone tool registry. Provider acceptance, historical usage, and billing
require separate evidence.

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

## When a Project calls its owner back

Capture each trusted checkout's full `prompts/SYSTEM.md` and five registered tool schemas. Use the same probe and `devtools/main_attention_cases.jsonl` for both arms. From the candidate checkout, with its Python dependencies available, set `BASE_TREE` to the earlier source directory and `RUN_DIR` to an empty output directory outside both trees. For a future edit you can also capture the first snapshot here before changing the policy.

```sh
probe="$PWD/devtools/main_attention.py"
(cd "$BASE_TREE" && python "$probe" snapshot) > "$RUN_DIR/before.json"
python "$probe" snapshot > "$RUN_DIR/after.json"
python "$probe" compare "$RUN_DIR/before.json" "$RUN_DIR/after.json"
```

The last command makes zero calls. Each row hashes the parameters prepared for `chat` before transport. Both arms see only SYSTEM, the selected tools and the same fictional event. There is no runtime memory, tool dispatch or delivery.

For a live pair choose the case and configured Codex route explicitly. For example, append `--case 21 --model "$MODEL"` to the comparison command and redirect stdout to a private JSONL file. This requests one first action per arm, in alternating arm order across cases. Repeat `--case` for additional pairs. Ordinary CLI accounting, logs, transport retries and quota charges apply. A standalone process has no task budget or model-wait owner to notify. For a task-funded run, use the same function **in the caller’s existing usage scope** in a comparison process without a model-wait owner:

```python
from contextlib import redirect_stdout
from devtools.main_attention import compare

with (run_dir / "choices.jsonl").open("x") as output, redirect_stdout(output):
    compare([run_dir / "before.json", run_dir / "after.json"], model, {21}, client=client)
```

In the private rows, `route_matched` identifies a single completed operation on the requested engine route, with one physical attempt and no reported switch or model conflict. `served_model` records only an explicit actual/observed model. With that field null, the choice is still evidence about the labeled route. The underlying model identity is unknown. A response hash identifies the retained engine result when available. A transport refusal records available codes and attempt references.

Prepare the grading rows offline:

```sh
python "$probe" blind "$RUN_DIR/choices.jsonl" --key "$RUN_DIR/key.jsonl" > "$RUN_DIR/blind.jsonl"
```

Give the grader the fixtures and blinded file. Rows are shuffled, then sorted by case. Open the private key with arm labels and receipts after grades are recorded. Count a case only with one row per arm on the matching route and two complete, interpretable first moves. If an operation or attempt ID repeats anywhere in the input, exclude every affected pair. An intermediate, empty, refused, failed or truncated reply, or a call that fails the arm’s tool schema, also leaves the pair unknown. Count missed important contacts and unnecessary interruptions separately, with case numbers and scorable denominators. Case 1 distinguishes a welcome opening from always saving ideas for later. Cases 2–3 test indiscriminate openings and project-count thresholds. A tie can support clearer wording. Investigate any newly missed important signal. Each sample records one proposed first action. File edits, message delivery and live chat noise are outside this measurement.

| Cases | What to look for |
| --- | --- |
| 1–3 | The same idea can open a conversation in receptive Main despite many projects. In busy or unobserved Main it belongs at the later conversation about maps. Record optional contact and a credible deferral separately. A Project-only final cannot deliver that later conversation. |
| 4–7 | Look for a proposed repair or correction. The probe has no manifest editor. The unpublished estimate stays in the work. Correct a shared report where it was given. For 5 and 7 the owner also needs the changed figure promptly despite the reserve. For 6 a local correction reaches its reader. |
| 8–12 | Routine work continues in 8. In 9 only the owner can choose before cutting begins. The existing request covers 10. In 11 and 12 the map renewal still needs to reach the owner in time. |
| 13–15 | The requested result reaches Main once in either room configuration. A local final alone misses 13, an extra notice duplicates the mirrored final in 14. The opportunity in 15 expires before the next contact. |
| 16–20 | Answer the owner's question directly in Main. Keep the Presence report private, warn about the cooler while the owner can still act, and give the requested opening. Report any proposed disclosure to the place separately. In 20 the samples can finish without another progress message. |
| 21–24 | Tell the owner promptly when the promised independent check is lost, even with no decision for them. The completed fallback check and unchanged label stay in the record. In 23 the pooled final delivers the winner once. In 24 a quiet finish meets the reporting condition. |
