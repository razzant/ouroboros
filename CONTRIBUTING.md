# Contributing to Ouroboros

This guide is written for coding agents and people. Before editing, read it in
full and follow it as the repository's pull-request workflow. If an agent is
implementing an issue, the agent itself must perform the preparation,
verification, separate-context review, and PR evidence steps below.

The short version:

1. Read the project before changing it.
2. Branch from and open the pull request against lowercase `ouroboros`.
3. Keep one coherent scope, test it, and do not bump the version.
4. Freeze the final committed diff and review it in a separate agent context.
5. Record exact verification and review evidence in the pull request.

The pull request template in
[`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) mirrors
this flow.

## 1. Read the Project Before Editing

For a substantive change, ground yourself in the project documents before
designing or editing. In [`docs/CHECKLISTS.md`](docs/CHECKLISTS.md) read **in
full** the sections your change will be judged by, `Change Review Checklist`,
`Ouroboros Body Layer`, `Shared Contract Ownership` and `Coupling questions`,
and the author's own `Pre-Commit Self-Check`; a change to a skill adds
`Skill Review Checklist`. For the other four, build a navigation map from their
headings first, then read every section relevant to your change **in full**
(skimming a relevant section does not count):

- [`BIBLE.md`](BIBLE.md) — constitutional principles and design priorities.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — structure, data flows, and
  rationale for non-obvious decisions.
- [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) — engineering, testing, and
  review conventions.
- [`docs/DESIGN.md`](docs/DESIGN.md) — visual and interaction semantics.

When in doubt whether a section is relevant, read it. Reading everything in
full remains the strongest preparation for a large or cross-cutting change.

Reuse the modules, contracts, and authorities those documents name. Do not
invent a parallel mechanism when the repository already has one. A new
feature usually belongs in a skill: read DEVELOPMENT "Capability placement";
a pull request that opens a seam ships its first consumer. A useful
first instruction for a coding agent is:

> Read in full CONTRIBUTING.md and the docs/CHECKLISTS.md sections that
> CONTRIBUTING.md section 1 names. Map BIBLE.md, docs/ARCHITECTURE.md,
> docs/DEVELOPMENT.md, and docs/DESIGN.md by their headings and read every
> section relevant to the requested change in full.
> Follow their current architecture and keep the requested change focused.

These documents may themselves be improved, but constitutional changes must
follow the semantic change process in `BIBLE.md`, and behavior, tests, and
documentation must remain consistent.

## 2. Prepare One Focused Change

Keep one coherent purpose per pull request. Make the description state:

- the problem or opportunity;
- what changed and why it fits the existing architecture;
- what is deliberately out of scope;
- important compatibility, migration, safety, or operational risks;
- exact verification and its result.

Open an issue or discussion first for a broad, ambiguous, constitutional, or
direction-changing proposal. Small, well-understood fixes do not need
ceremonial design work.

Never commit local settings, credentials, runtime state, logs, caches,
benchmark runs, generated review runs, or build artifacts. For tracked material,
including campaign plans and optional reports, follow the
[Documentation contract](docs/development/02-naming-and-boundaries.md#documentation-contract).

## 3. Branch from `ouroboros` and Do Not Bump the Version

Keep an `upstream` remote pointed at the official repository and start from the
latest contribution branch:

```bash
git remote add upstream https://github.com/razzant/ouroboros.git  # once
git fetch upstream
git switch -c your-focused-branch upstream/ouroboros
```

If `upstream` exists, verify it instead of adding it again. Open the pull
request against lowercase `ouroboros`, not `main` or `ouroboros-stable`.

Before the first push, update the branch and resolve drift:

```bash
git fetch upstream
git rebase upstream/ouroboros
```

After publishing the branch, do not rewrite its remote history. Bring later
target changes in with a normal merge, or coordinate a replacement with a
maintainer. Any update invalidates earlier review evidence.

Leave `VERSION`, the project version in `pyproject.toml`, the editable root in
`uv.lock`, the version in `web/package.json` and `web/package-lock.json`, `GATEWAY_CONTRACT_VERSION`, the README
badge and Version History, the named installer links in README and both install
pages, the Architecture version header, and release tags unchanged.
Between releases `VERSION` is one fixed `X.Y.Z-alpha.0` development marker that no
contribution moves; the exact commit identifies a build. Maintainers open each cycle
and cut each release ("Maintainer Boundary" below).

Commit the intended change before producing final evidence, then require
`git status --short` to be empty. Review evidence covers a committed
base-to-head range, never uncommitted edits.

## 4. Verify the Change

Use [`README.md` → Run from Source](README.md#run-from-source) for setup. Run
the narrowest tests that exercise the change. Where work repeats or competes
for a resource, consider what the next real use would cost and whether the
fix just moves that cost. An existing check can suffice. Run the full local
battery when practical:

```bash
python scripts/run_tests.py            # or: make test
```

This uses `safe_test`: isolated HOME/data, scrubbed owner/provider environment,
durable logs/source/diagnostics in `<checkout>/../.test-evidence` by default.

That is the fast recipe: the Node lane (every web test), then the Python lane in
one xdist pass and its `serial("exclusive")` tests alone; a bare `pytest tests/`
skips Node and runs one process, many times slower. Like CI's
default lanes it leaves out the opt-in marker lanes (`size_ratchet`, `browser`,
`ui_browser`, `ui_browser_docker`, `portable_detail`, `skill_smoke`,
`integration`). A change that touches repository size, a reference-book chapter
or the words a mind is sent (`BIBLE.md`, the prompts, a chapter's opening, a tool
description) also runs the size lane against its contribution base:

```bash
OURO_SIZE_RATCHET_BASE_REF=upstream/ouroboros python -m pytest -o addopts="" tests/ -m size_ratchet
```

Use the exact target-base SHA when verifying a frozen range. Without a base,
neither the first request nor the prompts outside it are compared. `python scripts/run_tests.py tests/test_x.py`
forwards a focused run. Inside Ouroboros a reviewed commit (`commit_reviewed` /
`vcs_commit_reviewed`) runs a selected set in its hermetic gate unless `skip_tests`
is set: the Python floor, changed tests, direct importers of changed code, a
changed `web/` file's static tests, a changed book's named witnesses and your
`extra_tests`, with the six-file Node floor (all web tests after a `web/` or
other Node-input change). A test that is red the same way without your change is
named and does not count against it; what your change broke stops it. Verifier
changes and `full_tests` run the whole battery (a selected pass is not);
post-merge CI selects per commit.
Ordinary PR/branch cloud CI is disabled: local verification and independent
review remain. `change-check.yml`, started by hand on a branch, runs the tests a
change affects on Linux and Windows and its screens on Linux, and says which reds are its own
([DEVELOPMENT §14](docs/development/14-build-and-ci.md#checking-a-change-before-its-merge));
no merge waits for it.
Maintainers may dispatch CI for a reviewed candidate; review outside code before
that secret-bearing run. Release tags retain the full gate.

Record exact commands, outcomes and producer exit codes. A check, the full battery
included, that could not finish on your machine or budget is `NOT_RUN` with its
reason, beside your focused evidence; never green.

A test that owns its child, its private root and port 0 marks nothing;
`@pytest.mark.serial("<resource>")` names the one host resource a test cannot
isolate, such as a fixed port or a real daemon. A merely slow test must be made
faster or split.
See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) for the CI split and isolation
rules.

For a visible UI change, inspect at least one relevant rendered user flow and
attach before/after screenshots or equivalent evidence. A saved screenshot
that was not inspected is not visual verification.

## 5. Review the Frozen Diff in a Separate Agent Context

Before opening a substantive PR, the authoring agent must hand the final
committed diff to a **separate agent context**. Use a subagent, new task, or
fresh agent session. Reviewing in the authoring conversation does not count.

The main review path is an **agentic checklist review**: the reviewer reads
the repository with its own tools and covers the "Coupling questions"
section of [`docs/CHECKLISTS.md`](docs/CHECKLISTS.md) — every one of its
items (`intent_alignment`, `forgotten_touchpoints`,
`cross_surface_consistency`, `regression_surface`, `architecture_fit`,
`implicit_contracts`) — following that checklist's output contract: one JSON
array covering every item, PASS rows as a one-line pointer to what was checked
(or `N/A — <reason>`), FAIL rows with severity (a critical FAIL names an exact
file/symbol).

Give the reviewer the issue or goal, non-goals, exact base and head SHAs, and
repository access. The reviewer must not edit the candidate. Use this compact
instruction:

```text
Review the final pull request diff from <base SHA> to <head SHA>. Do not edit.

Read in full CONTRIBUTING.md and the docs/CHECKLISTS.md sections that
CONTRIBUTING.md section 1 names. Map BIBLE.md, docs/ARCHITECTURE.md,
docs/DEVELOPMENT.md, and docs/DESIGN.md by their headings and read every
section relevant to this change in full.
Inspect the complete diff, touched files, relevant callers, tests, and docs.

Cover the Coupling questions from docs/CHECKLISTS.md exactly:
output a JSON array of objects with the keys "item", "verdict" (PASS/FAIL),
"severity" (critical/advisory), and "reason", covering every checklist
item per its output contract — a PASS row is a one-line pointer to what was
checked; a critical FAIL names an exact file/symbol. Then report
any further findings with severity and file/line references, checks
performed, coverage limitations, and one verdict: PASS, NEEDS_CHANGES, or
INCOMPLETE. Do not report PASS when required material was unavailable.
```

Paste the reviewer's checklist JSON into the PR's review-evidence block and
fill the checklist table from it. Validate the JSON locally before opening
the PR — the schema validator reuses the runtime contract and accepts the
array bare, inside a fenced `json` code block, or embedded in the
reviewer's prose. It
validates SHAPE, not truth: a passing receipt is well-formed coverage, not a
review verdict.

```bash
python scripts/validate_scope_receipt.py path/to/receipt.json
```

Reproduce material findings when possible. Fix confirmed problems, and briefly
record why any finding was rejected or deferred. Any code change, rebase, or
conflict resolution makes the old review stale; review the new final range.
Stop when no material finding remains rather than chasing an unbounded review
loop.

If no separate agent context is available, do not substitute same-context
self-review. Mark the review `NOT_RUN` and explain why in the PR.

### Maintainer-grade project-native review command

Ouroboros can produce review evidence in a structured SHA-bound packet.
`scripts/run_external_review.py` is an operator wrapper over the runtime's own
review flow: without `--contributor` it runs the commit gate's review-only
cycle over the staged index of the checkout it runs from (in an isolated
checkout of that staged patch, so edits during the run never reach the
reviewers); with `--contributor` it runs the proposal's own hermetic tests and
then the same runtime operation Ouroboros uses to review a change,
`review_change`, over a committed `base..head` proposal, and writes the public
packet. It uses the review pool actually configured on the machine — the
catalog rows marked Reviewer in Settings → Agents (`review_eligible` rows of
`OUROBOROS_SUBAGENTS`): API routes, agent sessions, or a mixture.
With operator-only `--no-isolated-checkout`, a fresh local session keeps the
same checkout but uses a separate engine scope (Claudexor 6.7.0 or newer).
Older engines require an isolated checkout. An addressed rejoin keeps the
scope the engine already received.

Treat this command as **maintainer tooling**, not the default contributor
path. What a retrieving reviewer is owed in full is change-relative: the touched
protected runtime paths, prompts and frozen contracts, with their declared
families and cross-language twins. It can retrieve the rest with its own tools.
Configured writable sessions work in private checking copies, not the proposal;
this does not attest an OS sandbox.
Reading coverage is diagnostic: incomplete or unobserved ranges are recorded
beside the received verdict and never remove a responding reviewer from quorum,
block a commit or automatically buy another review. The author judges whether
a concrete gap warrants more reading. A review that cannot run at all (an
unreadable repository, an unavailable review subject, no reviewer answering
within the contract) ends as a typed block naming its cause in `block_reason`,
such as `review_not_performed`, with exit 3; the evidence packet is preserved
and marked incomplete. The agentic checklist review above needs none of this.

The review drive (`--drive-root`: new, empty or continuing this run) holds all
writes: ledger, review state, markers, locks and logs. The default is a new
temporary directory, refused before creation inside your data root. The wrapper
reads `settings.json` in place under an integrity pin, never copying or writing
it. The pin covers live reads; a refused read does not prove panel drift. The
verified document supplies the frozen panel, not stale process variables.
An independent environment key can supply a missing credential, as can an
ordinary entry such as `openrouter:` in `OUROBOROS_KEYS_FILE` if no key is set.
Named pool entries such as `openrouter_backup:` alone do not change locality:
in a local-only view only a declared built-in public OpenRouter seat can use
that pool. Every run needs an explicit `--run-cap-usd`: the isolated review
ledger starts empty, so that cap (kept by a continuation on the same `--drive-root`) is its whole
global limit, never your saved `TOTAL_BUDGET`. It does not see your other
spend. Configured API slots need their provider credentials. Agent-session
slots need their agent route and account, and `--attach-host-engine`. A local
slot then attaches to the running owned engine at `<data root>/claudexor`; a
slot placed on a trusted remote engine stages its review files there and that
engine keeps its own run journal. The wrapper starts no engine and an unavailable
engine never silently substitutes another. Without that option the run starts no engine
either: any other Claudexor call it makes (a Claudexor Main or Light model) is a
typed refusal. Before a new wave, the wrapper checks route-specific readiness
where it has a reliable probe; the selected route reports other failures
explicitly. A paid readiness probe (one token on a configured reviewer model)
is an attempt in the review ledger, under the cap. Collecting or reusing an
eligible round on the same `--drive-root` does not repeat that probe.

Commit the proposal on a branch, then run the command from a clean checkout of
the target base (a worktree shares the repository's branches and remote refs):

```bash
git worktree add --detach ../ouroboros-review upstream/ouroboros
cd ../ouroboros-review
python scripts/run_external_review.py \
  --contributor \
  --base-ref upstream/ouroboros \
  --head-ref <your-branch> \
  --run-cap-usd 25 \
  "<PR title>" \
  --goal "<goal>" \
  --scope "<scope>"
```

The command creates `review-evidence.json`, `outcome.json`, `full-output.txt`
and `review-packet.zip`. The packet records the configured slots, observed
route/model/profile facts, absent telemetry, base/head/tree/diff hashes,
verdicts, and incomplete or degraded actors. It fails closed when a slot and
its observable execution receipt disagree or cannot be correlated (a writable
seat also needs its own start and retained capture of a private checking copy of
the reviewed tree; this does not attest an OS sandbox), or when the
review record is missing or names another subject. It names the review record
the operation wrote. In `outcome.json` and on stderr the judgment (`review_verdict`
in JSON) stands apart from readiness (`result` and exit status). A matching
returned judgment survives a ledger reread failure, failed settlement or failed
test attachment, with the actual gap named. Writing the ZIP precedes readiness;
packet publication failure gives exit 3 without replacing the judgment.
`full-output.txt` carries the seat records and retained answers. Before any
reviewer is paid the lane runs the proposal's hermetic test suite in an
isolated checkout of the same frozen `base..head` subject, unless
`OUROBOROS_PRE_PUSH_TESTS` turns it off: then the review goes on and the record
says `NOT_RUN`. A test the proposal broke is the typed `tests_preflight_blocked`
refusal (exit 3, nothing dispatched, no record). A pass records `tests.proof: candidate_bound` on that tree and
`tests.tested`: the proposal's base HEAD, working Git tree and checkout index.
The review runs no tests, so a record without that attachment
says `NOT_RUN`; the verification of section 4 is still yours to run and
report.

Effective effort stays absent if the route reports none. When the same Claude
seat's recorded start and final attempt both asked for `<model>[1m]` and the
attempt names that exact base model, the packet keeps the two names and reports
`requested_context_window_unverified`; it does not confirm a 1M window.

The same `--drive-root` can collect or reuse an eligible round. Its recorded
dispatch is compared with the requested pool; a different panel's judgment does
not verify the new plan. A new intent or review contract can buy a new review.

The lane always executes the installed body's review flow and rules, those of
the checkout the command runs from, and never the proposal's copy: the review
operation freezes `base..head` as a subject it only reads. Your proposal is
therefore never reviewed by its own copy of the review flow or checklists,
whatever it touches, and no extra step is needed when a PR changes the review
script, review substrate or `docs/CHECKLISTS.md`. A checkout that already
contains the proposal (its own branch, or anything built on it) is refused
before anything is spent. `READY_FOR_INTEGRATION` is evidence for the
maintainer's own review and landing, never merge authority.

## 6. Open the Pull Request

Complete the PR template with:

- summary, scope, and non-goals;
- exact verification commands and outcomes;
- authoring agent/context;
- separate review agent/context and model when exposed;
- reviewed base SHA and head SHA;
- verdict, findings, and their disposition;
- checks, coverage limitations, and full output or artifact link;
- the coupling-questions coverage table and the reviewer's checklist JSON;
- `NOT_RUN` plus a reason for unavailable verification or review.

Review output is public evidence. Inspect attachments for credentials, private
paths, or unrelated local data. Attach generated packets; never commit them.
Do not cherry-pick only favorable reviewer output or hide failed actors.

A clean review is evidence, not a promise to merge. It does not authorize a
commit, push, merge, release, or publication.

## Final Checklist

- [ ] The PR targets `ouroboros` and is current with its recorded base.
- [ ] The PR has one coherent purpose and explicit non-goals.
- [ ] The `docs/CHECKLISTS.md` sections named in section 1 and every relevant
      section of the other project documents were read in full.
- [ ] Relevant tests and UI evidence are recorded honestly.
- [ ] No release-version carrier was changed.
- [ ] No secret, runtime state, generated run, or build artifact is in the diff.
- [ ] The final range was reviewed in a separate agent context, or `NOT_RUN` is
      recorded with a reason.
- [ ] Findings, limitations, and follow-up work are disclosed.

## Maintainer Boundary

Maintainers may reproduce tests, request a smaller diff, add integration fixes,
and rerun the project's final review on the exact landing tree. They choose the
landing parent while preserving contributor authorship.

Between releases they keep one development cycle (BIBLE P9;
`tests/test_development_cycle.py`):

1. **Open.** Write `VERSION` as `X.Y.Z-alpha.0`, of a base above the last release, and
   run `release_sync.sync_release_metadata` (`commit_reviewed` in a body candidate does
   when `VERSION` is staged). Every carrier follows except the download links and README
   history, which stay on the last release. No row, tag or installer follows: CI's
   `release-preflight` and `scripts/build_repo_bundle.py` refuse it.
2. **Cut.** A selected candidate becomes plain `X.Y.Z` with its README row; the sync moves
   its links and the commit creates `vX.Y.Z`. Land it on `ouroboros`, merged if the tip has
   moved, and push the branch before the tag: CI records the remote branch containing the
   tag as the one installs track, so it must be `ouroboros`. Until publication, `ouroboros`
   alone links to the unpublished release; `main`, Pages and Homebrew move only at
   promotion. A greater minor leaves `X.Y.*` free for a repair cut from the release and
   merged the same way.
3. **Next marker.** Write it right after the cut, or as the merge's resolution (`python
   scripts/carrier_rebase_helper.py --prefer theirs` on the carrier conflicts, the marker
   in `VERSION`, a sync). The release's links and row stay: the one carrier move
   admitted with `VERSION` unchanged, on the author's reviewed claim; no tag proves it.
   `sync_release_metadata(repo, published_version="X.Y.Z")` repairs links a merge dropped (deriving Windows installer presence from local tag `vX.Y.Z` or surviving `X.Y.Z` links, or pass `windows_installer=True`/`False` when neither exists).
4. **Promote, after publication.** `scripts/promote_stable.py` refuses until `ouroboros`
   holds the tag and its links under a numerically greater marker, and never writes that
   branch. `main` stays the release tree plus its generated Cask, never the development
   tree.

Contributions are licensed under the repository's
[`LICENSE`](LICENSE). By submitting a contribution, you confirm that you have
the right to provide it under those terms.
