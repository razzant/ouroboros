# Build & CI

Read this before you test, package or release a change, or have a pull request reviewed from outside. It begins with the tests on your own computer and how to keep them away from your installation. ARCHITECTURE §8 has the jobs, their triggers and the release chain. *The commit gate* means in this chapter the tests that the tool `commit_reviewed` runs itself ("The tiered commit and CI gates" below).

### Safe local verification and dirty browser candidates

Run every test through `scripts/safe_test.py`. The usual command, `python scripts/run_tests.py`, invokes it for you. The launcher gives tests temporary home, data and temp folders and strips known settings and keys. Explicit paths can still reach your installation. Import only its one checked Ouroboros helper in the launcher, since imports can complete a pending version switch.

Before launch, prevent speaker output unless the owner explicitly asks to hear it. Even headless WebKit can play sound. Use silent fixtures to test mute controls. For other scripts see `skills/ui_design/references/browser.md`. Check audio from files or on a separate machine. Review checks this.

An installed Ouroboros could supply a module from another checkout, or one that your change has deleted. So use a virtual environment that holds the dependencies but not Ouroboros:

```bash
uv sync --locked --extra browser --group dev --no-install-project
python -I -S scripts/safe_test.py -- .venv/bin/python -m pytest tests/test_test_environment.py
export PLAYWRIGHT_BROWSERS_PATH="$(pwd)/.tmp-data-browsers"
python -I -S scripts/safe_test.py -- .venv/bin/python -m playwright install chromium webkit
OUROBOROS_RUN_UI_SMOKE=1 OUROBOROS_EXPECT_BROWSER_ENGINES=chromium,webkit SEPARATE_UI_CADDY=/absolute/path/to/caddy \
  python -I -S scripts/safe_test.py -- .venv/bin/python -m pytest tests/ -m ui_browser --require-ui-browser
```

The last command runs the whole `ui_browser` lane. With `--require-ui-browser`, only reviewed skips pass. For one change use `--whose --screens` ("Checking a change before its merge"). Keep the heading and commands for outside agents.

Browser tests that need a server use the fixture `direct_server_with_data`. It serves a copy including new and uncommitted files, excluding ignored ones. Editing during the run fails it with `CANDIDATE_CHANGED`.

Code: `scripts/safe_test.py`, `tests/candidate_checkout.py`, `tests/browser_lane.py`; `tests/test_session_environment_facts.py`.

#### What a run leaves and how it ends

The folder printed as `SAFE_TEST_EVIDENCE` keeps the output, your changes against `HEAD`, the result and what a test declared with `diagnostic_directory`; never declare a whole data folder or checkout. `--evidence-dir` chooses its place.

After the command, green or red, the launcher ends the processes it left behind and as a rule removes what was declared temporary, so save nothing in the temporary folder; `--keep` keeps it. If the launcher itself is killed, a commit gate removes a folder in its default place a day after an earlier gate found it abandoned. The folder of a plain `pytest` ends the same way. The launcher exits with the command's own status even if it could not end every process, so look for `containment_error` before you call a run clean. `--timeout SECONDS` ends the command with every process it started and exits with 124, while killing only the test runner would leave its children running.

`--temp-parent DIR` chooses the place of the temporary folder. A DIR inside a Git tree is refused, because a `git` started there would find that tree. Keep the path short, because a socket's path holds only about 100 bytes. `OUROBOROS_TEST_MIN_FREE_BYTES` makes the launcher refuse a run when the temporary folder or the evidence has less free space.

Code: `scripts/safe_test.py`, `test_evidence.py`, `test_scratch_custody.py`.

#### What a test inherits

The launcher and the commit gate drop the settings, keys and test switches that they know by the name or by its form, except a fixed list of switches in the launcher (`keep` in `scripts/safe_test.py`). A credential under another name passes through, so run tests you do not trust where none is set. They also drop `PYTEST_*` and `NODE_OPTIONS`, because an inherited filter could turn a red suite green. A bare `pytest` keeps keys and switches, because the provider jobs of CI need them, so your own keys would reach the tests.

#### Checks with the real engine

`scripts/claudexor_lifecycle_smoke.py` and `scripts/claudexor_quit_witness.py --evidence-dir D` test the real engine of delegated runs, Claudexor, with imitated agents and without an account or a key. Start them through the launcher, and remove the folder that the first one leaves, `LIFECYCLE_ROOT`, yourself.

### The local battery entry point

`python scripts/run_tests.py`, or `make test`, runs the whole local battery: every web test under Node, a compile step, then the default suite, all tests outside the seven special lanes ("Pytest marker lanes" below). With pytest arguments it makes one pytest run with just these and without Node, so a green end there says nothing about the battery.

`--selected` runs what the commit gate would select for your change against `HEAD`, or against `--base REF`. Widen the selection with `--extra-test PATH`, or to the whole suite with `--full-tests`; both need a `--test-reason`. A red test step ends the run; with `--selected`, `--keep-going` prevents that. Each pass takes the worker processes that the processor and the memory allow, less what other test runs on the computer hold; `OUROBOROS_PREFLIGHT_TEST_WORKERS` sets how many it asks for.

`--evidence-dir DIR` puts the results of each pass into `DIR/<pass>`. Never pass the pytest option behind it, `--ci-evidence-dir`, through `PYTEST_ADDOPTS`, because a pytest that a test starts could inherit it and overwrite the outer results.

**Checks for context changes.** For paths listed in `.github/workflows/context-gate.yml`, first run `python scripts/context_gate.py` for the context suite and `python scripts/nano_reference_capacity.py --cache DIR --fetch` to measure Nano's first request with real tokenizers (install the packages its docstring names). The workflow also checks voice call openings and Main's memory meter.

Closing a PR can cancel its context run, and `post-merge.yml` can miss tests that depend on the change indirectly. After a merge, look for `capacity` and `context` on the matching push to the official `ouroboros` branch. Check the commit SHA because another push can replace a pending run (ARCHITECTURE §8).

Code: `scripts/run_tests.py`, `test_parallelism.py` (worker slots), `test_bytecode.py` (the compile step).

### Checking a change before its merge

A branch or an ordinary pull request starts no general tests in the cloud. When a pushed change is worth it, start `.github/workflows/change-check.yml`, as a rule beside the first review. It runs the tests your change affects, or those you name, on Linux and Windows, and the browser tests of the interface it touches on Linux, in Chromium and WebKit. No merge waits for it, and in the official repository `post-merge.yml` tests what landed. Never add a workflow file for one change, since this one runs any default, web or `ui_browser` test you name.

**Start.** Call `github_write(method="api", route="repos/{owner}/{repo}/actions/workflows/change-check.yml/dispatches", input={"ref": BRANCH, "inputs": {"base": SHA, "tests": "tests/test_change_check.py tests/test_browser_select.py", "systems": "linux"}})`. Every input is optional, and `base` is `ouroboros` by default. Your branch must already contain the workflow file. A new request for the same branch cancels the one before it.

**Read.** Find the run by your commit (`actions/runs?head_sha=SHA`) and read it with `github_read(method="get", kind="run", target=RUN, include=["log"])`. Each test job ends with its answer, under the headings of "Whose a red test is" below. It is red for a test that your change broke or whose origin was not established, and for a run that `DID NOT FINISH`. "0 broken" speaks only of the tests that ran: a test that reaches a changed file only through another module, or reads it as text, is as a rule not chosen. Name such tests in a run of their own, which then runs only those.

**What it leaves out:**

- The whole suite, even where the commit gate would run it. To have it first, start `ci.yml` on a branch with the input `scope=tests`. Its default scope also starts paid jobs, and on a `v*` tag even `scope=tests` starts the builds and Apple's signing.
- The comparison with the starting commit, when the change moves packages in `uv.lock`: a test that stays red is then reported as not established.
- Most screens of a widely used interface file, such as `web/style.css` or `web/app.js`. The full lane has them, `ui-browser-push.yml` with the input `diagnostic: full`. It takes hours, and no merge waits for it. So a break of a shared style may go unseen until a release, as the owner of the repository has chosen.

**On your own computer** `python scripts/run_tests.py --whose --base REF [TESTS]` gives the same kind of answer and counts uncommitted work. Add `--defer-full` to choose nearly as the check does, or `--screens` to take the browser tests instead.

Code: `.github/workflows/change-check.yml`, `scripts/browser_select.py`.

### Pytest marker lanes

A lane is a group of tests that carry the same pytest mark. The mark alone decides, not the name or the folder of the file. Seven lanes are left out of an ordinary `pytest` run and of the commit gate, because they cost money, take long, need something an ordinary computer may lack or, as `size_ratchet`, are meant to block only in CI. All other tests in `tests/` form the default suite. To run a lane yourself, name its mark: `python scripts/run_tests.py tests/ -m browser`. This command drops provider keys, so a test that needs one fails or skips there.

- **`integration`** sends real requests to model providers. Keep the job for the providers a release needs apart from the job for the optional ones, or a forgiven optional failure hides a required one. A quota, a timeout or an outage only skips a test, so a green job does not prove that every provider answered. On a tag of the official repository a skipped required test blocks the release; read the report of `tests/provider_release_floor.py` before you tag. The scenarios in `tests/system_e2e/` carry the same mark but need no keys. So do tests in several modules directly in `tests/`, such as `tests/test_s1_lifecycle_process.py`, but no CI job runs those: run them yourself after a change to what they cover.
- **`ui_browser`** tests the web interface in Chromium, in WebKit or in both. Without `OUROBOROS_RUN_UI_SMOKE=1` most of these tests skip, and the run can end green though it has tested nothing, unless `--require-ui-browser` refuses it. Record page errors with `PageErrors` (`tests/ui_console_errors.py`) and assert on its `unexpected()`.
- **`browser`** holds other tests in a real browser. CI runs only three of its modules: `tests/test_browser_tools_smoke.py`, `tests/test_browser_download.py` and, on Windows, `tests/test_tracked_chromium_smoke.py`. Run the others yourself after a change to what they cover, and mark a new test of the interface `ui_browser`, or no CI job will run it.
- **`ui_browser_docker`** tests the interface served by the image `ouroboros-web:test`, only with `OUROBOROS_RUN_DOCKER_UI_SMOKE=1`, which the launcher drops.
- **`portable_detail`** holds one test of the length of the paths in the Docker image.
- **`skill_smoke`** installs published skills, and a few get a real, paid review.
- **`size_ratchet`** checks the size limits of code (chapter 03, "Size limits"), that every chapter of the two books fits one read, and that the first request of a mind and the other prompts have not grown (chapter 02, "Documentation contract"). When your change touches one of these, run `OURO_SIZE_RATCHET_BASE_REF=SHA python scripts/run_tests.py tests/ -m size_ratchet` with the commit the change starts from, because without it that growth is not checked.

**The skill lane** takes its skills from the live OuroborosHub, the public catalog, so a second run of the same commit can meet newer versions. Never turn a failure into a skip, not even when only the network failed. The paid review passes only on a saved PASS of the independent reviewer, never on the word of the task that plays the author. Downloaded code runs only in the install job, never in the job that holds the provider key.

**Adding a lane** takes five edits: register its mark in `pyproject.toml` and leave it out in `addopts`; leave it out in `LANE_EXCLUSION_EXPR` too, because an `-m` on the command line replaces the one in `addopts`, and in the two commands of `ci.yml` that list the tests of each pass; add it to `ELSEWHERE` in `scripts/browser_select.py`; add a step to the CI job `marker-guards` that fails when the lane has become empty; and give it a job that runs it, because the guard proves only that the tests exist. Never mark a `skill_smoke` or `size_ratchet` test `serial` as well; no test checks this.

Code: `pyproject.toml`, `preflight_runner.py`, `.github/workflows/ci.yml`, `tests/provider_contract_ci.py`, `tests/test_skill_smoke_official.py`, `tests/skill_smoke_author.py`; `tests/test_preflight_runner.py`.

### Retiring and merging tests

Before you remove, merge or rewrite a test or a whole kind of tests, answer four questions. What must stay true? Who can break it on a supported installation, and what would they see? Which module is the home of this rule? What does the test cost, and what does it protect? Then give one of these verdicts:

- `keep`.
- `extend <home>`: the case moves into the module that already tests the rule.
- `rewrite onto <seam>`: the claim is right, but the test reads the text or the shape of the code. Test the behaviour instead, at the function or process that decides it.
- `merge into <home>`: name the test that survives, and check that the commit gate still selects it when the covered module changes. Run the moved cases before you remove the old ones. For each way in which the rule can break, keep one case that fails when it does.
- `delete: obsolete (<what ended it>)`.
- `delete: review owns (<item>)`: the test pinned wording, which reviewers judge. Name their CHECKLISTS item.

A kind of tests retires by a rule that anyone can run again, `devtools/test_census.py`, which only lists candidates, and by an independent reader who checks a sample. The rule and its list go into the evidence of the pull request, the list never into the tree.

Do not trim or delete a test that an issue labelled `post-merge-red` or a `FLAKY` or `ACCEPTED` record names in the current release cycle, because a real run has failed on it. `tests/protected_tests.json` lists those that issues name (other `FLAKY` ones stand only in CI reports); refresh it first with `devtools/protected_tests.py`.

When you fold several cases into one test, keep every case and every real process that a claim is about. Never replace such a process by an imitation inside the test's own process, because the imitation leaves out exactly what the test claims (CHECKLISTS item 11(d)).

### Parallel CI and the `serial` marker

CI, the commit gate and the local battery run the default suite in two passes, with commands from the same constants in `ouroboros/preflight_runner.py`, so that a test meets the same rules everywhere. The first pass runs everything except tests marked `serial("exclusive")` on several worker processes; the second runs those alone in one process. To these commands a workflow may add test paths, or a file of them, and options for output, reports and shards; `run_tests.py --lane-pass` refuses others.

In the first pass, tests whose `serial` mark names the same resource run on one worker, one after another. The tests of one class, or of a file outside its classes, also stay together, except in a file marked `spread`; give this mark only to a file of long tests that share nothing. A test may run for 300 seconds unless it sets a limit of its own.

CI spreads the suite over several machines, and each gets a shard, a set of whole files. The tests of the benchmark tools in `devtools/benchmarks` are in neither pass; a CI job of their own runs them.

**Marking a test:**

- `@pytest.mark.serial("<resource>")` names the one thing of the computer that a test cannot have for itself: a fixed port, a real daemon, or a value of the whole process that its fixture cannot restore. A child process of its own, a private folder or port 0 is no such thing. `serial("exclusive")` is for a test that harms those running beside it or cannot bear them; list a whole module of that kind, with its reason, in `_SERIAL_RESOURCES`. A test that is only slow is made faster or split.
- Every other test must pass in any order and beside any other. Use `tmp_path`, never a fixed path, and `monkeypatch` for the environment and for attributes. Let a fixture restore any other shared value.

Code: `scripts/run_tests.py`, `preflight_runner.py`, `tests/default_lane.py` (the shards), `tests/conftest.py`.

### Test design

Start a real process only when the claim is about processes: a signal, an exit status or the order of teardown, the environment and interpreter flags at start, the encoding of standard input and output, a lock between processes, a socket or pipe, keeping a process tree together and ending it, or what another program does. Keep one such test for each different claim at each entry point. Run its other cases inside the test's own process, through `main(argv)`, `runpy.run_path(..., run_name="__main__")` or a public function, and patch no internal names to get there.

Build a Git checkout or a small installation once per run, never change it after that, and let each test work in a private copy (`tests/_worlds.py`). End every process you start.

An imitated process has a made-up number, which a real program can have too. So replace the function that stops a process, under every name by which the product calls it.

**Hermetic preflight isolation.** A test must never reach the owner's real data. Setting `OUROBOROS_DATA_DIR` alone is not isolation, because a module that is already imported keeps the path it has read. `tests/conftest.py` points the main modules at a disposable folder before each test; a test with a folder of its own must rebind every path it uses. In a bare `pytest` the shared writers of whole files and JSONL rows refuse the real data folder unless `OUROBOROS_ALLOW_LIVE_DATA_TESTS=1` allows it. Under the launcher they do not know where that folder is, and a direct write always passes unnoticed.

Code: `tests/conftest.py`, `tests/_test_folders.py`, `tests/_own_signals.py`, `utils.py`; `tests/test_hermetic_data_root.py`.

### External PR review is not commit authorization

Before you open a pull request, freeze its final committed range `base..head` and give it to an independent reviewer who does not touch it; a reviewer's session with write access works in a private copy. A review in the conversation that wrote the change does not count, and a review that could not be had is `NOT_RUN`, never clean (the procedure is in `CONTRIBUTING.md` §5). `scripts/run_external_review.py` makes such evidence in two ways:

- **The operator lane**, the default, reviews what is staged in the checkout that holds the script, by the cycle of `commit_reviewed` without a commit. The review code and the rules come from the same checkout, so a change of them that lies there takes part in its own review.
- **The contributor lane**, `--contributor`, is a tool for maintainers and gives `base..head` to `review_change`. The review code and the rules must come from a clean checkout without the proposal, because no proposal may be judged by its own copy of them. The proposal's tests run first, unless `OUROBOROS_PRE_PUSH_TESTS` turns them off, and if they fail, nothing is spent. The lane has a data folder and a spending limit of its own, `--run-cap-usd`. Set `OUROBOROS_DATA_DIR` to the installation's data folder, or a separate checkout may take the default reviewers; reviewers that run in the engine need `--attach-host-engine`.

A session's model counts only by its exact id, or by a label that the engine's account catalog ties to an id for that very run, never by a label alone (ARCHITECTURE §6.10 "Session identity"). If proof is missing, the packet's `result` is `INCOMPLETE` even beside a passing `review_verdict`. A reviewer who has not answered yet leaves the record `pending`, never a verdict.

The evidence packet says whether a proposal is ready. It never permits a commit, push, merge or publication: maintainers choose the parent it lands on, preserve authorship and run the final gate on the very commit they publish, because another parent alone makes it a different change.

Code: `scripts/run_external_review.py`; `tests/test_external_review_script.py`, `tests/test_contributor_review_isolation.py`.

### Reading CI failure evidence

**The exit status decides.** Judge a job by the exit status of its test step, never by the number of passed tests, because a session can stop half way. Never read an outcome that its summary calls unknown as a pass.

**What leaves the CI machine.** Never upload the raw JUnit file of a test run, because it holds the full text of failures and such a text can contain a key. Write it to `ci-private`, which no step uploads; the export that `tests/ci_evidence.py` makes for upload masks keys. Two workflows break this rule, though in jobs that hold no provider key: `desktop-window.yml` and `claudexor-platform-gate.yml`. The browser jobs upload the whole `ui/` folder and what a test declared with `publish=True` as `ui-diagnostics-*`.

**Shards are judged together.** The jobs `full-test` and `ui-smoke` compare the reports of all shards with a list of their tests that was made apart from them. The job is red if a report is missing or still red after the retry, if a shard ran other tests than it was given, or if a test ran twice or not at all.

**Time limits.** Give each long test step a time limit of its own, and the job one above their sum, because only a job that is still running can name the tests that hung.

Code: `tests/ci_evidence.py`, `test_evidence.py` (`run_diagnostics`), `.github/actions/test-evidence`.

### Flaky and accepted tests

**One retry.** In most test jobs of CI `scripts/ci_retry.py` gives each failed test one more run. If it passes, it is `FLAKY`: it is listed and blocks nothing. If it fails again or is skipped, it blocks unless it is accepted, and so does a test that never ran. The tests with paid reviews of skills run only once, because a second verdict would be a new opinion; the author task inside may buy a second review.

**An accepted failure.** A test that failed twice is `ACCEPTED`, listed and not blocking, only while the owner of the repository vouches for it. `tests/accepted_failures.json` must name this very test, an issue and the systems on which it fails. The issue must be open, and the last change of its label `not-a-product-bug` must be that this owner added it. If any of this cannot be read, nothing is accepted, and the check of context changes accepts no failure. So a label of your own turns no red job green. CI does not check that an entry fits its issue: you must.

**Before you add a case to `tests/test_cost_contract.py`,** which measures how work grows with history, measure its whole run, because the check after a merge stops it after eight minutes.

Code: `scripts/ci_retry.py`, `tests/ci_accepted.py`; `tests/test_ci_accepted.py`, `tests/test_post_merge_workflow.py`.

### The tiered commit and CI gates

The commit gate of `commit_reviewed` has two tiers: `selected`, the tests that your change is likely to affect, and `full`, the whole default suite.

**It runs twice:** on your files, first before any reviewer is paid and once more right before the commit, and then on the finished commit, because a test can read Git, so a result holds only for the exact `HEAD` it was made on. A saved proof of exactly the same `HEAD`, files, index, tests and environment can stand in for either. The argument `skip_tests` leaves out both runs of a call, and `OUROBOROS_PRE_PUSH_TESTS` those of every commit when it is set to anything but 1, `true` included. A skipped run proves nothing. Neither switch works for the merge of an official update that a task had to resolve (chapter 07), or for the second run of a commit of Evolution, the cycles in which Ouroboros improves itself.

**When a run does not pass** before the commit, the call ends. Once the commit exists, an ordinary commit stays with a warning, a commit of Evolution stays but is not pushed, and the merge of an official update is rolled back or, if that fails, held as `gate_blocked` until the next boot. In the access mode Cyber Pro the author decides: the call goes on with the failure on record, and a red merge stays with its warning.

#### What a commit runs

The gate compares your files, new ones included and ignored ones not, with `HEAD`, and after the commit with its parent. For a body candidate, a private copy in which a task changes Ouroboros's own code, the finished commit is compared with the point where the copy left the serving checkout, because an adoption puts that whole difference in place. The selection holds:

- The contract floor `FLOOR_TESTS`, a few modules for what every installation relies on.
- The test modules you changed and every test module that itself imports a changed module.
- Some tests that read files as data, which no import shows: for the web files, the constitution, the prompts, the books and the Python of the core.
- All web tests if `web/`, `skills/`, `tests/fixtures/` or what picks the Node version changes; otherwise those that read files outside these folders.

**What you add.** Imports do not show every test that depends on your change. Name in `extra_tests` the Python test modules that reach it through another module, a dynamic import, a prompt, a skill or another language, and ask for `full_tests` if you cannot tell how far the change reaches. Both need a `test_reason`, which the reviewers read.

**What makes the run full.** A selection cannot vouch for what selects, runs or adopts. So the run is full after a change of the floor, pytest's configuration, fixture data, a test helper that this configuration loads or nothing imports, or a file that `test_selection.py` lists: for the test runs, the dependencies, or starting, switching or restoring the body.

**The resolution of an official update** gets the tests chosen by how this installation differs from the official version, and one real start of the server. No file makes this run full, as the owner of the repository has chosen, so that an update beside a few local edits takes minutes. A break far away from your own edits may show only after the update.

#### When a full run is needed

The host asks for a full run of the approved commit before two automatic pushes, because a push reaches others: that of a finished commit of Evolution, and the one that boot makes after an adoption. An ordinary commit is pushed without this check, even after a red run, and `promote_to_stable` does not ask for it either. The commits of a body candidate are never pushed automatically before its adoption.

**Adopting a body candidate** takes a run of exactly the commit it switches to. A full run qualifies. A selected one is enough if every commit came through `commit_reviewed`, and if the run was compared with the `HEAD` that serves now, used the selection rules loaded now, and covered every changed file and every test the commits asked for. In Cyber Pro an adoption without qualifying tests goes ahead and says so. After an adoption without a full run boot pushes neither branch nor tag, but the next ordinary push takes its commits along.

#### Whose a red test is

A test can be red because of the computer or the commit the change started from. If every such test stopped the call, nobody on that computer could commit. So the gate finishes its passes, runs the red tests once more, and runs those that are red again on the commits the change started from: its own base, for a body candidate the point where it left the serving checkout, for the resolution of an official update both parents. Each red test gets one of four answers, named here with the heading under which a run prints it:

- `broken` (`BROKEN BY THIS CHANGE`): without your change the test passes, is skipped, fails in another way or does not exist. The run stops.
- `before` (`RED WITHOUT THIS CHANGE TOO`): the test fails in the same way without your change. It is named and stops nothing.
- `flaky` (`SEEN ONCE`): the test passed when it ran again. It stops nothing. A break that shows only beside other tests ends up here too, so read the text.
- `unsettled` (`NOT ESTABLISHED WHOSE`): a question got no answer, for example because a worker process died. The run stops without blaming the change, and repeating the call asks again.

**Two failures are the same** when case, phase, types of exception and the statements of this repository on the way to them agree. Name a case in `subtests.test` by a word or a number, because an object that prints differently in each process looks like a new failure. If only the text of the failure differs, the test is `before`. The commit's reply only names it; the reviewers are shown both texts, because only a reader can tell whether your change has added a failure of its own.

**What such a run is worth.** A run that red tests did not stop is recorded as `no_new_red`, never as `passed`. Where a test was red without the change, the run counts only together with the commits where it was red: for an adoption the serving `HEAD` must be the only one of them, and for a push of Evolution all must be published.

#### How the gate runs

The gate must be repeatable and independent of the change it judges. So it runs the web tests, the compile step and the two passes in one disposable copy of the repository. The copy holds `HEAD`, your uncommitted changes and your new files, but no ignored files, so a test that needs an ignored file passes by hand and fails here. `PREFLIGHT_CANDIDATE_ASSEMBLY` means that the copy could not be made and nothing was tested.

A missing or outdated Node or a missing pytest plugin stops the run, because tests left out in silence look like green ones, and a change that deletes `tests/` is blocked. The gate never falls back to one serial pass unless `OUROBOROS_PREFLIGHT_SERIAL=1` asks for it. Keep the two checks for undefined names in the web code independent, `web/tests/no_undef.test.js` here and ESLint in the CI job `lint`, since each is there to catch a mistake of the other.

**Time.** The gate sets no limit for a whole run, because on a slow computer any fixed number would make every change red; only a single test has one. The owner can limit a selected run, but not that of an official update, with `OUROBOROS_PREFLIGHT_TIMEOUT_SEC`.

**How a run ends.** A reached limit, a damaged record or a failing status without named tests stops the run. `gate_command_timeout` means that a command of the gate itself took too long, and nothing is known about the tests. If it cannot be shown that every process of a run has ended, the run is not green whatever the tests said. `OUROBOROS_PREFLIGHT_KEEP=1` keeps the copy, but then every test that is red twice stays `unsettled`. ARCHITECTURE §6.4 "Hermetic preflight proof" says what a green run proves.

**In a packaged app** the tests load a private copy of the installed libraries that the lock before your change names, because an Update may have installed newer ones than the app was built with. So a new version in your own lock is not tested here. A test that starts a pytest or a server of its own in isolation takes `suite_python()` from `tests/_shared.py`. `PREFLIGHT_MANAGED_PACKAGES` means that the libraries could not be read or changed meanwhile, so there is no verdict: run the gate again when the Update has finished.

Code: `test_selection.py`, `preflight_runner.py`, `preflight_inventory.py`, `preflight_lanes.py` and `preflight_whose.py` (whose a red test is), `preflight_qualification.py` (what an adoption needs), `preflight_receipts.py`, `preflight_node.py`, `preflight_packages.py`.

### Python dependency locks

`pyproject.toml` declares the direct dependencies, and `uv.lock` fixes the exact version of every package but one, `llama-cpp-python[server]`, which the Windows build adds if it can (`scripts/download_python_standalone.ps1`). Two files follow from them, so do not edit those by hand. `requirements-runtime.lock` is exported from `uv.lock`, because the packaged app carries pip and no uv; the builds and Update install from it. `requirements.txt` only points old updaters to it.

To change a dependency, edit `pyproject.toml`, run `uv lock`, then the `uv export` command from README "Run Tests", and commit both files and the export together. CI repeats the export and fails on a difference. A new version of uv itself (`tool.uv.required-version`) also has to be entered in the CI files, the Dockerfile, the build scripts and the install instructions.

`uv tool install` with a Git address resolves `pyproject.toml` without `uv.lock`. So cap incompatible major versions there, and let no documentation promise locked packages or a release package for this command.

**The Python wheel.** Declare new shipped folders under `[tool.hatch.build.targets.wheel]`, new root files in `packaging/wheel/build_hook.py`. For Git reads of the serving body, use `work_domain.run` with the folder as `cwd`, or check `launch_roots.packaged_body` first: no Git should start in the installed folder.

Code: `pyproject.toml`, `.github/actions/setup-python-env/action.yml`; `tests/test_packaging_sync.py`, `tests/test_wheel_layout.py`, `tests/test_packaged_installation.py`.

### Release sync

A pull request into the branch `ouroboros` does not move the version. The version carriers, all places listed in `release_sync.VERSION_CARRIER_SPANS`, stay byte for byte as in the target, while the rest of those files may change. To cut a release, a maintainer writes the chosen version into `VERSION`, and `release_sync.sync_release_metadata()` copies it to the other carriers. `release_metadata_findings()` checks the carriers, the README row and the limits that BIBLE P9 sets for the history, and repairs nothing: the row is written and old rows are trimmed by hand.

The maintainers' cycle between releases is in CONTRIBUTING "Maintainer Boundary".

Code: `tools/release_sync.py`, `evolution_history.py` (a row with a name); `tests/test_release_metadata_diagnostics.py`, `tests/test_development_cycle.py`.

### Secrets and signing in the workflows

**GitHub refuses a workflow in which an `if:` names `secrets.*`.** For a step, work out a yes or no in the `env:` of the job and test that, as `ci.yml` does with `HAS_APPLE_SIGNING`. The `if:` of a job can read no `env:`, so use a repository variable or the output of an earlier job there (`tests/test_build_scripts.py`).

**Give the secret itself only to the first-party step that needs it.** Never give it to the whole job, because every action in the job could read it, nor to a step that writes an attestation or an SBOM, the list of a package's components.

**The macOS app.** CI builds a prerelease unsigned. The official repository refuses a stable release whose DMG is not notarized, because macOS would refuse to open the app; only a fork can publish it unsigned, and the notes say so. The certificate and its passwords exist only in the step that imports them, the Apple ID, its password and the team id only in the build step (`build.sh`). The step right after the build always deletes the certificate and the temporary keychain, and the job ends if either is still there.

### Windows Authenticode release signing (SSL.com eSigner)

**What switches it on.** The repository variable `ESIGNER_CERT_SHA1`, the thumbprint of the certificate and no secret, turns signing on for every pushed `v*` tag, prereleases included. `razzant/ouroboros` refuses to release without it; a fork without it publishes unsigned files, and its notes say so. With the variable set, any error in signing stops the release. Never add a fallback to unsigned files, because a release whose signing failed would then look like any other.

**Three jobs on three machines,** so that only the one that signs ever holds the secrets. `build` packs the unsigned ZIP. `windows-sign` alone uses the Environment `windows-release-signing` and signs the three files that `scripts/windows_signing_catalog.json` names and, last, the installer. `windows-proof` checks the signatures, an installation and that an uninstall keeps the owner's data. Run its script only on a machine that can be thrown away, because it installs into the current profile. When you change the Python that `scripts/download_python_standalone.ps1` fetches, change the catalog with it: a stale hash is found only by the signing run of a release tag.

**Setting it up.** Create the Environment with a rule that admits only `v*` tags, because a secret of the whole repository could be read from any branch. Require no reviewer, so that a tag signs without waiting. Store `ESIGNER_USERNAME`, `ESIGNER_PASSWORD`, `ESIGNER_CREDENTIAL_ID` and `ESIGNER_TOTP_SECRET` in it with `gh secret set <NAME> --env windows-release-signing`, never as secrets of the repository. Never paste a value into an issue, a chat or a log, and replace an exposed TOTP seed at SSL.com. Set `ESIGNER_CERT_SHA1` last, because it switches signing on.

**What it costs.** Each run of `windows-sign` spends up to four billed signatures, even if the release fails afterwards, so keep its checks before the first request. SSL.com invoices what exceeds the plan, and CI cannot see the balance. The tests replace the signing service, so check the files of the release itself with `scripts/verify_windows_signature.ps1` and the `signerThumbprint` from its `release-evidence.json`.

Code: `scripts/sign_windows_release.ps1`, `scripts/pack_windows_setup.ps1`, `scripts/smoke_windows_setup.ps1`, `packaging/windows/ouroboros.iss`.

### Release proof capsule

ARCHITECTURE §8 describes the release pipeline. A release carries its own proof: checksums, `release-evidence.json`, and for each package a receipt of its check and an SBOM. Whoever changes the pipeline keeps these promises:

- **Builds do not wait for the tests.** A valid tag starts builds, notarization and signing beside the tests, so a green release is out sooner. A tag whose required tests fail has already spent its notarizations and signatures, although nothing is published, so be sure of the commit before the tag.
- **Every required job must succeed,** and no tag waives one (`RELEASE_GATES`). The Android build may fail without holding up the desktop release.
- **Gaps in the tests are named.** A required test that is `FAILED` or never ran refuses the release. If a shard of `full-test` or `ui-smoke` left no report, that job is red and refuses it; any other missing report is only named in the evidence and the notes.
- **A release begins as a draft.** Before the draft and again before it is published, the remote tag must still be annotated and point to the commit that was built, because somebody could have moved it meanwhile. A rerun may repair a draft and never changes a published release.
- **The check of the installed Mac app needs a Mac that can be thrown away,** because it could end somebody's running Ouroboros; `scripts/macos_release_smoke.py` runs only on a Mac hosted by GitHub or, with `--isolated-guest`, on a virtual one. To try a change of this check, of the launcher, of Update or of Panic before a tag, start `desktop-window.yml` on your branch with the input `installed_macos_app=true`.
- **A release publishes the sources of the window libraries it bundles for Linux,** GTK and WebKit, exactly those of this build. Its check of the AppImage has no display, so it does not show that the window opens (`packaging/appimage/README.md`).
- **A checksum added later proves only the bytes.** Never present it as proof of how an old release was built, as an SBOM or as the result of a check that its build did not make.

Code: `.github/workflows/ci.yml`, `scripts/release_proof.py`, `build_linux.sh`, `scripts/capture_linux_sources.py`.
