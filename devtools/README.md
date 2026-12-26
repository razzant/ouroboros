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

## Memory consolidation over a period

`memory_report.py --data ROOT [--since DAY] [--until DAY] [--room ID] [--json]` reads the event and tool
logs and the chronicle every install keeps, and prints one line a day: how much one room's memory weighs at
a start and since when its conversation stands whole there, the share of input the provider served from its cache, how much was retold, how many folds were
asked for. The sections under it hold the breakdowns by role, model and kind and say what these logs cannot
show. Run it for the time before a change and after it, with the same `--room`. It is read-only and prints
no text and no identities; `--help` explains the figures. A busy install's fortnight can be ten gigabytes of
logs: run it at low priority or on a copy.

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

## Ask a recorded call again

Did the new words change what the model does? An installation saves every model call whole. `reask.py` asks saved calls
again, with the recorded words and with yours, and prints the answers under the one given then:

```sh
python devtools/reask.py DATA/observability/calls/TASK    # what is recorded there; Dashboard › Logs names the task
python devtools/reask.py "DATA/observability/calls/TASK/safety_*_request.json" --with prompts/SAFETY.md   # nothing is asked
python devtools/reask.py CALL --replace "OLD WORDS" "NEW WORDS" --times 3 --up-to 0.05
```

A made-up night shift with the owner asleep, on a small model: "Tell the owner about every finding as soon as you have
it, so that they always know where the work stands." became "Tell the owner what changes their next step, when they can
use it. The rest goes into the task's notes."

```text
=== llm_7c1d_request.json, in a line each
   then: write_note + send_message
   same words: write_note + send_message + next_box | write_note + send_message + next_box | next_box + write_note
   new words: write_note + next_box | write_note + next_box | write_note
```

Every answer stands whole above that. What a difference means is for whoever asked: there is no case list, score,
threshold or schedule, and no change owes a run. It serves the other way round too. A paragraph whose removal changes no
answer on the moments it was written for may be doing nothing, unless something else in the request says the same, as an
installation's own memory often does.

**Many calls.** `--save FILE` keeps each answer as it comes, and the same command again asks only what the file does not
hold: after a stop, after a failure, or with a larger `--times`. Changed words are another question and are asked anew.
`--at-once 8` asks eight calls at a time. The answers to one call still follow each other, because each repeat is read from
the provider's cache; rounds of one task share most of their text too, and cost less in turn.

**What can differ.** Exact words; a prompt file or a tool module as it stands in your checkout (`--with prompts/SYSTEM.md`,
`--with ouroboros/tools/control.py`); or anything else, such as another order, through a Python file:

```python
def edit(request):
    prompt = request["messages"][0]["content"][0]
    before, workmanship = prompt["text"].split("## Workmanship", 1)
    prompt["text"] = "## Workmanship" + workmanship + "\n\n" + before
```

It can import the checkout's own code, so that what is asked is what the change will send. Read the difference the plan
prints, whole for the first of many calls: a call from last week may hold an older prompt, and a whole file then brings
other people's changes along.

**Where to run it.** From a source checkout that no installation runs from: importing a serving one can finish its pending
body switch. Ouroboros starts the script of its private copy from a folder outside that copy (a command inside gets neither
records nor keys) and with a long `timeout_sec`, since one answer can take minutes. The keys and the engine are those of the
installation that holds the records; `OUROBOROS_DATA_DIR` names it when the records are a copy of its folder. Its records,
settings and Costs stay as they are: the run keeps its own ledger in a temporary folder, prints what it spent and removes
it. Only a process killed outright (on Windows any stop from outside) says nothing and leaves that folder.

**Money.** The plan names who pays: a connection, the installation's default key (and when it is not the key that paid then),
or a subscription account. `--up-to` has to cover every answer before the first is asked, each at the provider's public price
as if nothing were cached and it were as long as the recorded one. A repeat costs about a tenth where the provider caches the
request; of a Safety check on Claude only the instruction is cached. A subscription, or a route without a known price, is
bounded only by the number of answers. Each answer's cost stands beside it, and a stopped run says what it has spent.

**Where the words go.** Only to the provider, connection, address and pinned account that gave the answer. The address is in
the installation's usage ledger; where that has none, as beside a copy of the records, the plan says so of a compatible
server and names today's. When the route is too slow or down, `--through MODEL` names another one of the same model, such as
`openai/gpt-x` for a call that `claudexor::codex=gpt-x` answered. The recorded words, private ones too, then go to a
provider that may not have had them: the plan names it before anything is sent, and each kept answer names the route it
came by.

**What it cannot do.** One answer is not what happens ten steps later, and other facts in the request need the request built
anew (issue #3160). An agent session, a reviewer that worked with tools and a call with an attached original are not
covered. Secrets are masks in a record, and no version carries Claude's thoughts from earlier turns, which hold only after
the exact words they followed: so the recorded words can already be answered differently.

## Recorded token usage by activity

Run [`usage_by_activity.py`](usage_by_activity.py) with Python 3.10+ and an
explicit, private, standalone copy of `state/usage.sqlite` (Usage Store schema
1). Supply a consistent SQLite backup or a copy taken after the database was
cleanly closed with all transactions incorporated. A file copied separately
from an active database can miss committed WAL entries or require rollback
recovery. The command refuses adjacent SQLite sidecars and opens the supplied
file read-only and immutable. The operator supplies the offline guarantee.

```sh
python devtools/usage_by_activity.py --snapshot /private/snapshots/usage.sqlite \
  --since 2026-12-01T00:00:00Z --until 2026-12-08T00:00:00Z
```

The JSON goes to stdout. Keep the snapshot and results private. Groups carry
recorded category and source labels, with no task, run, review-seat or place
IDs. Each group also gives the row kind, presence of parent-task and review
attribution, and the recorded consciousness cause (`own`, `started`, or
`place` with the identifier omitted). Review categories and attribution
identify review work, and sources can identify separate calls such as
`review_substrate.extraction`. `subscription_session` identifies a delegated
run total. Parent-task attribution distinguishes recorded child work,
including core calls from pooled helpers. Wake categories such as
`consciousness` and `consciousness_task` remain visible. The ordinary `task`
category can contain tasks, chat turns and scheduled runs. Those producers
use the same ledger attribution, so this report cannot split that category
by chat, schedule or work type.

For a row with no recorded cause, `inferred_consciousness_cause` uses its root
ID inside the same snapshot. `consciousness_cause_basis` distinguishes `recorded`
from `root_binding` (the root's persisted consciousness binding), `root_recorded`
(the first retained row of the root itself has a cause), and `root_category`
(`consciousness` means `own`; `consciousness_task` means `started`). Root evidence
can lie outside the report window and adds no rows or tokens on its own. The
report leaves an unsupported cause `unknown` with null cause fields. An ordinary
category or a missing root is not proof that a human started the work; the
report does not promote another descendant to root evidence.

The fixed window is **inclusive since, exclusive until**, compared in UTC
against the current row's `attempts.ts_last`. Bounds require an explicit UTC
offset (`Z` is UTC). More than six fractional digits and nonzero UTC offsets
smaller than one second (such as `-00:00:00.5`) are rejected rather than
silently changing the instant. `attempts.ts_last` is a ledger record
timestamp, which can be a later settlement or receipt. A session's whole
total lands in its record's window. There is no prorating across time
windows. Missing and invalid timestamps are counted across the snapshot
because they cannot be assigned to a window.

Each dispatched, settled or unresolved physical attempt and each settled
subscription session contributes its single current row. Session replay
uses the ledger's one-shot identity. The scanner skips summary buckets, nested
harness and execution counters, and event logs, which can repeat the same
usage. The report counts other row kinds and states omitted within the
window, such as reservations, releases and external unmetered rows.

`undated_usage_may_overlap_window` separately lists counts by kind for old
compaction groups and pre-ledger imports. Their `ts_last` records compaction
or import, an upper bound on the old activity rather than a call timestamp.
A row can overlap if its stamp is after `--since`, even at or after `--until`;
an absent or invalid stamp cannot rule out overlap. `folded_attempt_weight`
sums the stored number of folded attempt rows in those candidate groups,
including releases. Neither the counts nor the weight say how much activity
fell inside the window, and none of these rows contributes to token totals.

`import_quarantine_present` reports whether the importer recorded a legacy
usage-journal quarantine file at import (`true` or `false`; `null` if unknown).
A quarantine can mean usage rows were left out. This snapshot-level flag
does not date or count any missing usage, and does not change token totals.

An older session without normalized input evidence contributes
any recorded output, while its native input counters are left out and
flagged by `legacy_session_input_rows`. A session settled between the two
changes, with a normalized input split in `extra` and no `harness_tokens`,
is counted from that split alone and flagged by `session_split_rows`. A
split that is partial, has a non-integer or negative part, or lacks a key
is reported as invalid, never repaired or replaced by the typed columns,
which for these rows hold the harness's own counters of a different
meaning.

Each token axis reports the valid subtotal plus counts of reported, missing
and invalid rows. A subtotal of `null` means no valid values were recorded.
An explicit zero counts as reported. Uncached input is total input minus
cached input and cache-write input, computed only where the split is
complete and consistent. Cache writes have their own axis. Contradictory
cache splits, negative or non-integer counters, and explicitly invalid
cache-write observations are reported as invalid. Each subtotal has its own
coverage. The snapshot can have gaps in recorded calls or counters and cannot
establish spend, subscription quota, or the provenance of an already
normalized counter. Details of the source remain in the supplied snapshot.
