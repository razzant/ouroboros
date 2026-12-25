# Build & CI

Read this before you test, package or release a change, or have a pull request reviewed from outside. ARCHITECTURE §8 has the jobs, their triggers and the release chain.

### Python dependency locks

Two files decide which Python packages Ouroboros itself uses: `pyproject.toml` declares the direct dependencies, and `uv.lock` fixes the exact version of every package. Two more follow from them, so do not edit those by hand. `requirements-runtime.lock` is exported from `uv.lock`, because the packaged app carries pip and no uv: the builds install its packages from this export, and so does Update. One package stands outside the lock: the Windows build adds `llama-cpp-python[server]` in the version that `scripts/download_python_standalone.ps1` names, and only warns when that fails. `requirements.txt` only points to the export, for the updaters of old installations, which still ask for that name (`tests/test_packaging_sync.py`; ARCHITECTURE §8 "Build scripts").

To change a dependency, edit `pyproject.toml`, run `uv lock`, then the `uv export` command from README "Run Tests", and commit both files and the export together. Every CI job that uses the shared Python setup repeats the export and fails on a difference (`.github/actions/setup-python-env/action.yml`).

uv itself has a fixed version, so that the resolver changes only when somebody decides it. `tool.uv.required-version` makes every other version of uv refuse to work, and CI takes the `setup-uv` action by its commit hash. A new version also has to be entered in the CI files, the Dockerfile, the build scripts and the install instructions.

Documentation may show `uv tool install` with a Git address, which needs no checkout, and may put a full commit SHA into the address. It must not promise locked packages, a release package or a development environment. The command does not read `uv.lock`, and the SHA fixes only the source of Ouroboros, not its dependencies (README "Headless CLI with uv").

### Pytest marker lanes

A lane is a group of tests that carry the same pytest mark. The mark alone decides, not the name or the folder of the file. Seven lanes are left out of an ordinary `pytest` run and of the commit gate, which in this chapter means the tests that the tool `commit_reviewed` runs itself ("The tiered commit and CI gates" below). Six of them cost money, take long or need something that an ordinary computer may lack; the seventh, `size_ratchet`, is meant to block only in CI. All other tests in `tests/` form the default suite.

`addopts` in `pyproject.toml` leaves the seven out. `LANE_EXCLUSION_EXPR` in `ouroboros/preflight_runner.py` repeats the expression, because an `-m` on the command line replaces the one in `addopts`, and `tests/test_preflight_runner.py` keeps the two equal. CI runs the lanes on request and on release tags (ARCHITECTURE §8 "CI topology"), but parts of `integration` and `browser` run in no job.

To run a lane yourself, name its mark: `python scripts/run_tests.py tests/ -m browser`. That command works through the safe launcher, `scripts/safe_test.py`, which drops provider keys and the switch `OUROBOROS_RUN_DOCKER_UI_SMOKE` ("What a test inherits"). So a test that needs one of them fails or skips there, and CI runs it with a bare `pytest`, that is, without the launcher.

- **`integration`** sends real requests to model providers. CI asks the providers that a release needs in one job and the optional ones in another (`credential_required` in `tests/provider_contract_ci.py`). Keep the jobs apart, because in one job you would have to forgive the failure of an optional provider and so hide the failure of a required one. A quota, a timeout or an outage only skips a test, so a green job does not prove that every provider answered. `tests/provider_release_floor.py` names each required provider that has not passed, but only on a release tag of the official repository does it fail the job. So read its report before you tag. The scenarios in `tests/system_e2e/` carry the same mark but need no keys (ARCHITECTURE §8 "System E2E suite"). So do tests in several modules directly in `tests/`, such as `tests/test_s1_lifecycle_process.py`, but no CI job runs those. Run them yourself after a change to what they cover.
- **`ui_browser`** tests the web interface in Chromium, in WebKit or in both. The CI job `ui-smoke` runs the whole lane, and the command for it is under "Safe local verification and dirty browser candidates" below.
- **`browser`** holds other tests in a real browser, from the browser tools of Ouroboros to some journeys through the interface. CI runs only three of its modules: `tests/test_browser_tools_smoke.py`, `tests/test_browser_download.py` and, on Windows, `tests/test_tracked_chromium_smoke.py`. The workflows name these files, on a release tag and in the full browser run by hand alike, so a test moved into another file leaves CI. Run the others yourself after a change to what they cover, and mark a new test of the interface `ui_browser`, or no CI job will run it.
- **`ui_browser_docker`** tests the interface served by the image `ouroboros-web:test`, which CI builds first. Its tests run only with `OUROBOROS_RUN_DOCKER_UI_SMOKE=1`. Then the test of the public interface configuration fails if Docker or the image is missing, while the older health test still skips.
- **`portable_detail`** holds one test: the paths of the Chromium files in the Docker image, counted from the browsers folder, have at most 200 characters (`tests/test_windows_zip_path_length.py`).
- **`skill_smoke`** installs published skills and has a few of them reviewed.
- **`size_ratchet`** checks the size limits of code (chapter 03, "Size limits"), that every chapter of the two books fits one read, and that the first request of a mind and the other prompts have not grown (chapter 02, "Documentation contract"). Run it when your change touches one of these sizes, and name the commit the change starts from: `OURO_SIZE_RATCHET_BASE_REF=SHA python scripts/run_tests.py tests/ -m size_ratchet`. Without that commit the growth of the request and the prompts is not checked. ARCHITECTURE §8 "CI topology" says which base commit CI takes, and that a missing list of accepted sizes fails.

The lanes with a browser need no paid key. Record page errors in their tests with `PageErrors` (`tests/ui_console_errors.py`), which records every error, and assert on its `unexpected()`. On a page that may navigate, which is the default, that sets one message aside: WebKit's report that a navigation cut off a read from the page's own server. A test that wants every message to count starts with `PageErrors(None, engine)` and calls `watch(page, navigates=False)`.

**The skill lane.** `tests/test_skill_smoke_official.py` installs official skills on Linux, Windows and macOS, with the real network and real pip. It names the skills but takes them from the live OuroborosHub, the public catalog, so a second run of the same commit can meet newer versions. A failure is never turned into a skip, not even when only the network failed. Find out what broke: our code, a published skill or a service.

On Ubuntu a few of the skills also get a real, paid review. Only that step holds the provider key, and without the key it fails. For each reviewed skill one task plays the author: it calls `skill_review` on the published files and must not change them. Its own calls cost money, and it may buy two rounds; a round lost to a technical failure counts. The second needs an objection backed by evidence, or a first round that ended without a verdict. The step passes only on a saved PASS of the independent reviewer (`clean` or `warnings`), never on the author's word, and a review that is still pending is red. The server that played the author is ended before the skill is switched on (`tests/skill_smoke_author.py`). The test process itself still holds the key, so downloaded code never runs in this job, only in the install job, which has none.

**No `serial` in two lanes.** Do not mark a `skill_smoke` or `size_ratchet` test `serial` as well ("Parallel CI and the `serial` marker" below). Both default passes leave these lanes out by name, so the mark would only bring the test into a `pytest -m serial` that somebody runs by hand. No test checks this.

**Adding a lane** takes five steps:

1. Register its mark in `pyproject.toml` and leave it out in `addopts`, because the default run must need neither the network nor Docker.
2. Leave it out in `LANE_EXCLUSION_EXPR` too, and in the two commands of `ci.yml` that list the tests of each pass. Tests compare all three.
3. Add it to `ELSEWHERE` in `scripts/browser_select.py`, the marks whose tests `change-check.yml` does not run.
4. Add a step to the CI job `marker-guards` that fails when the lane has become empty.
5. Give it a job that runs it, because the guard proves only that the tests exist.

### Retiring and merging tests

Before you remove, merge or rewrite a test or a whole kind of tests, answer four questions. What must stay true? Who can break it on a supported installation, and what would they see? Which module is the home of this rule? What does the test cost, and what does it protect? Then give one of these verdicts:

- `keep`.
- `extend <home>`: the case moves into the module that already tests the rule.
- `rewrite onto <seam>`: the claim is right, but the test reads the text or the shape of the code. Test the behaviour instead, at the function or process that decides it.
- `merge into <home>`: name the test that survives. Check that the commit gate still selects it when the covered module changes, because the gate follows imports. Run the moved cases before you remove the old ones. For each way in which the rule can break, keep one case that fails when it does.
- `delete: obsolete (<what ended it>)`.
- `delete: review owns (<item>)`: the test pinned wording, which reviewers judge. Name their CHECKLISTS item.

A kind of tests retires by a rule that anyone can run again, `devtools/test_census.py`, and by an independent reader who checks a sample. The census lists candidates and decides nothing. Put the rule and the generated list into the evidence of the pull request, never into the tree, which keeps only what has a continuing purpose (chapter 02, "Documentation contract").

Do not trim or delete a test that an issue labelled `post-merge-red` or a `FLAKY` or `ACCEPTED` record names in the current release cycle, because a real run has failed on it ("Flaky and accepted tests" below). `tests/protected_tests.json` lists these tests for the census. Refresh it first with `devtools/protected_tests.py`, since it knows no failure newer than its last run.

When you fold several cases into one test, keep every case and every real process that a claim is about. Never replace such a process by an imitation inside the test's own process, because the imitation leaves out exactly what the test claims. Reviewers ask about all this under CHECKLISTS item 11(d).

### Parallel CI and the `serial` marker

CI, the commit gate and the local battery of `scripts/run_tests.py` run the default suite in two passes, that is, two runs of pytest. All three take the commands from the same constants in `ouroboros/preflight_runner.py`, so that a test meets the same rules everywhere.

**The two passes.** The first runs everything except tests marked `serial("exclusive")` on several worker processes (pytest-xdist). Tests whose `serial` mark names the same resource form one group, and a group runs on one worker, one test after another. The tests of one file or class also stay together. The groups with the longest recorded time start first. The second pass runs the `serial("exclusive")` tests alone in one process.

In both passes a test may run for 300 seconds unless it sets a limit of its own. On Linux and macOS only that test fails. On Windows the process that runs it ends, which is one worker in the first pass and the whole pass in the second. A pass that holds none of the chosen tests is green (`DEFAULT_PASS_EMPTY`). If no pass holds any, the run is red.

**What a workflow may add.** CI names a pass with `run_tests.py --lane-pass parallel` or `exclusive`, inside `scripts/ci_retry.py`, which repeats failed tests once ("Flaky and accepted tests" below). Beside it a workflow gives only test paths, or the tests to repeat as an `@file`, and the options for quiet output, reports and shards. `run_tests.py` refuses every other pytest option, so that no workflow changes the rules of a pass.

**A long pass runs in parts.** A worker keeps every module and test of its pass in memory, and the whole suite in one pass outgrew a computer with 16 GB. So the commit gate, when it runs the whole suite, and `run_tests.py --selected` divide their first pass into as few parts as the memory they were admitted with asks for (`preflight_inventory.parts`). The parts, `parallel`, `parallel-2` and so on, run one after another and together hold every test of the pass once. Failed tests in one part do not stop the others, but any other failure does. The gate's proof and receipt still name one `parallel` pass and give the number of its parts beside it (`parallel_parts`), and the check after a merge reports a part that did not run. `run_tests.py` without options does not split.

**Shards.** CI spreads the suite over several machines, and each gets a shard, a set of whole files. `tests/default_lane.py` weighs a file by its recorded time, or by its number of tests if there is none. In `full-test-runs`, which runs the suite on each operating system, shard 1 of each system also lists the tests of both passes without running them. The job `full-test` judges the shards by this list ("Reading CI failure evidence" below). The shards of `quick-test` have no such list.

The tests of the benchmark tools are in `devtools/benchmarks`, where neither pass looks, so the local battery and the gate do not run them. A CI job of their own runs them in one process, with the exclusions from `addopts`.

**Marking a test:**

- `@pytest.mark.serial("<resource>")` names the one thing of the computer that a test cannot have for itself: a fixed port, a real daemon, or a value of the whole process that its fixture cannot restore. A child process of its own, a private folder or port 0 is no such thing. `serial("exclusive")` is for a test that harms those running beside it or cannot bear them. A whole module of that kind is listed, with its reason, in `_SERIAL_RESOURCES` in `tests/conftest.py`. A `serial` without a resource is an error when the tests are collected. Tests that share something without saying so fail by chance or kill their worker. No worker is replaced (`--max-worker-restart=0`), so a dead one ends the pass with tests still waiting. A test that is only slow is made faster or split.
- Every other test must pass in any order and beside any other. Use `tmp_path`, never a fixed path, and `monkeypatch.setenv`, `delenv` and `setattr` for the environment and for attributes. Let a fixture restore any other shared value, as `_isolate_workspace_executor_globals` in `tests/conftest.py` does.

### Test design

Start a real process only when the claim is about processes. Such a claim concerns a signal, an exit status or the order of teardown, the environment and interpreter flags at start, or the encoding of standard input and output. It can also concern a lock between processes, a socket or pipe, keeping a process tree together and ending it, or what another program does. Keep one such test for each different claim at each entry point. Run its other cases inside the test's own process, through `main(argv)`, `runpy.run_path(..., run_name="__main__")` or a public function, and patch no internal names to get there.

Do not lay out the same starting folder again in every test, because that work is slow and says nothing about the claim. A Git checkout, a copy of the source or a small installation is built once per run and never changed after that, and each test works in a private copy (`world` and `clone` in `tests/_worlds.py`). In a bare `pytest` run the processes share no folder, so each builds its own.

End every process you start. The folder of a passed test is removed as soon as its processes have ended, and the folder of a failed one waits for the end of the run (`tests/_test_folders.py`).

**Hermetic preflight isolation.** A test must never reach the owner's real data. Setting `OUROBOROS_DATA_DIR` alone is not isolation, because a module that is already imported keeps the path it has read. `tests/conftest.py` points the main modules at a disposable folder before each test; a test with a folder of its own rebinds every path it uses. While pytest runs, the shared writers of whole files and JSONL rows refuse the real data folder unless `OUROBOROS_ALLOW_LIVE_DATA_TESTS=1` allows it, but a direct write elsewhere can pass unnoticed (`assert_test_data_path` in `ouroboros/utils.py`, `tests/test_hermetic_data_root.py`).

### The local battery entry point

`python scripts/run_tests.py`, or `make test`, runs the whole local battery: first every web test under Node, then the two passes of the default suite. After a red test step the rest does not run; a failed compile step only makes the passes slower. With pytest arguments, such as `python scripts/run_tests.py tests/test_run_tests_script.py`, it makes one pytest run with just these arguments and without Node, so a green end there says nothing about the battery. If Node is missing or too old, the battery ends red with `NOT_RUN`, because the web tests did not run.

`--selected` runs what the commit gate would select for your change against `HEAD`, or against `--base REF` ("The tiered commit and CI gates" below). Widen the selection with `--extra-test PATH`, or to the whole suite with `--full-tests`; both need a `--test-reason`. The chosen modules travel in a small plugin file, because a Windows command line holds at most 32,767 characters (`launch_args` in `ouroboros/preflight_inventory.py`).

Each pass reserves its worker slots before it starts (`reserve` in `ouroboros/test_parallelism.py`, whose docstring explains the counting). It gets as many as the processor and the memory allow, less what other test runs on the computer hold, and at least one. It waits only on macOS, while the system reports a critical shortage of memory, and says so.

After the web tests the battery and a `--selected` run have a compile step: they compile the code and import the tests once, and every later process reads this bytecode and writes none (`ouroboros/test_bytecode.py`).

`--evidence-dir DIR` puts the results and the journal of each pass into `DIR/<pass>`. A `--selected` run adds `selection.json` and a list of the tests that ran, `inventory-<pass>.jsonl`. Files that an earlier run left in DIR are renamed, not overwritten. Never pass the pytest option behind it, `--ci-evidence-dir`, through `PYTEST_ADDOPTS`. The launcher drops that variable, and in a bare `pytest` run a pytest that a test starts could inherit it and put its own results in the place of the outer ones.

**Checks for context changes.** A pull request that touches context, memory, prompts, the books, tools or provider code starts `.github/workflows/context-gate.yml`. Run its main checks yourself first. `python scripts/context_gate.py` runs the tests chosen for such changes. `python scripts/nano_reference_capacity.py --cache DIR --fetch` measures the request of the smallest context mode, Nano, with real tokenizers. It needs three packages in a folder that `PYTHONPATH` names, here PACKAGES, and its docstring has the command that installs them there.

Once both folders are filled, one more test sizes the first message of a voice call to Grok and Gemini without connecting. It counts the memory in that message exactly, with the tokenizer of Qwen, and estimates the whole. Use absolute paths, and set the two variables behind the launcher, because it drops them:

```bash
python -I -S scripts/safe_test.py -- env OUROBOROS_NANO_REFERENCE_ASSETS=DIR PYTHONPATH=PACKAGES python -m pytest -p no:cacheprovider -s tests/test_nano_call_memory_capacity.py
```

### Checking a change before its merge

A branch or an ordinary pull request starts no general tests in the cloud. To see what a pushed change does on other systems, start `.github/workflows/change-check.yml`. It runs the tests your change affects, or the tests you name, on Linux and Windows. If the change touches the interface, its browser tests or a helper they use, the browser tests concerned run too, on Linux, in Chromium and WebKit. Start it when the change is worth it, as a rule beside the first review. The merge does not wait for it, and after the merge `post-merge.yml` tests what landed. Never add a workflow file for one change, since this one runs whatever you name.

**Start.** Call `github_write(method="api", route="repos/{owner}/{repo}/actions/workflows/change-check.yml/dispatches", input={"ref": BRANCH, "inputs": {"base": SHA, "tests": "tests/test_change_check.py tests/test_browser_select.py", "systems": "linux"}})`. Every input is optional. `base` is a commit or a branch, and the change is measured from the point where your branch left it; the default is `ouroboros`. Your branch must already contain the workflow file.

**Read.** If the answer to the start names no run, find it by your commit: `github_read(method="api", route="repos/{owner}/{repo}/actions/runs?head_sha=SHA")`. Then `github_read(method="get", kind="run", target=RUN, include=["log"])` reads the finished run, or one finished job with `job_id`.

Each test job gives its answer at the end of its log and in its summary, which cuts a very long one. The red tests stand under the four headings of the commit gate's comparison ("Whose a red test is" below), and a heading appears only when there is something under it. The job is red for a test that your change broke or whose origin was not established, and for a run that did not finish (`DID NOT FINISH`).

"0 broken" speaks only of the tests that ran. The last line says from how many modules they came, and that a test is not chosen if it reaches a changed file only through another module or reads it as text. Three modules that read the runtime's sources as text run beside the affected ones, on Linux only, because the text is the same on every system: `tests/test_module_handle_extraction.py`, `tests/test_code_shape_facts.py` and `tests/test_persistence_inventory.py`. If you know others, name them in a run of their own. A run with named tests runs only those and leaves the three out too.

**One run for a branch.** A new request for the same branch cancels the one before it. So wait for the first answer, and name the tests when a few of them can answer the question.

**What it leaves out:**

- The whole suite. When a changed file would make the commit gate run everything, the check runs only the tests which that file selects by itself, such as those that import it. It says that the suite is left to the check after the merge. If you want the suite before that, start `ci.yml` on a branch with the input `scope=tests`. Its default scope also starts paid jobs, and on a `v*` tag even `scope=tests` starts the builds and Apple's signing (ARCHITECTURE §8 "CI topology").
- The comparison, when the change moves packages in `uv.lock`, which a new version number of Ouroboros alone does not do. Only one set of packages is installed, so the starting commit cannot be asked, and a test that stays red is reported as not established.
- Most screens of a widely used interface file. The check looks for the browser modules that name the changed file and for those called after it. More than ten in one of these groups say little about any of them, so of such a group it runs only the module called exactly after the file, and says so. For `web/style.css`, `web/modules/chat.js`, `web/app.js` and `web/index.html` that leaves only the two tests that run with every change of the interface (`SENTINELS` in `scripts/browser_select.py`). The full lane has the other screens: `ui-browser-push.yml` with the input `diagnostic: full`, which takes hours. You decide whether to start it, and the merge does not wait for it either. So a break of a shared style may go unseen until a release, as the owner of the repository has chosen.

**On your own computer** `python scripts/run_tests.py --whose --base REF [TESTS]` gives the same kind of answer and counts uncommitted work. Add `--defer-full` to choose as the check does: every web test, and never the whole suite just because of one file. The three modules above run only if you name them. `--screens` takes the browser tests instead, with the browsers and variables of the next section. Your files stay as they are, because a starting commit that has to be asked gets a temporary worktree of its own.

### External PR review is not commit authorization

Before you open a pull request, freeze its final committed range `base..head` and give it to an independent reviewer who does not touch it; a reviewer's session with write access works in a private copy. A review in the conversation that wrote the change does not count, and a review that could not be had is `NOT_RUN`, never clean. `CONTRIBUTING.md` §5 has the procedure, the fields of the evidence packet and the exit codes. `scripts/run_external_review.py` makes such evidence in two ways:

- **The operator lane**, the default, reviews what is staged in the checkout you start it in. It runs the cycle of `commit_reviewed` without a commit, on a copy of the staged patch, so that your edits during the run do not reach the reviewers, unless you pass `--no-isolated-checkout`. The review code and the rules are those of the same checkout, so a change of them that lies there takes part in its own review. `--preflight-reviewer` adds an early look and writes `preflight.json` and `preflight.txt`.
- **The contributor lane**, `--contributor`, is a tool for maintainers. It gives `base..head` to `review_change`. The review code and the rules come from a clean checkout without the proposal, for a contributor the target base, because no proposal may be judged by its own copy of them. A checkout with local edits or with the proposal in it is refused before anything is spent. The proposal's tests run first. If they fail, the lane ends with `tests_preflight_blocked` at no cost. If they pass, the reviewers see them as `preflight_execution`, and the record keeps them with `proof: candidate_bound`. If `OUROBOROS_PRE_PUSH_TESTS` turns them off, it says `NOT_RUN`.

The contributor lane keeps itself apart from the installation. Before any settings are loaded it takes a data folder and a spending limit of its own, `--run-cap-usd`. It still reads the installation's settings, checked against their digest, and reviewers that run in the engine, Claudexor, need `--attach-host-engine`. It fixes the panel before the start and afterwards compares each seat with the records of what was sent and what ran. A session's model counts only by its exact id, or by a label that the engine's account catalog ties to an id for that very run, never by a label alone (ARCHITECTURE §6.10 "Session identity"). For a reviewer behind an API the receipt keeps the model the request went to apart from the one the answer names, and a missing name does not prove that the request went elsewhere. If proof is missing, a passing review is reported as `INCOMPLETE`, while a blocked run keeps its own cause with the gaps beside it. Any run whose evidence packet cannot be written is `INCOMPLETE`. The reviewers' judgment is shown wherever it can be read.

A reviewer who has not answered yet leaves the record `pending`, never a verdict; the contributor lane ends as `review_custody_unresolved`, and the operator lane keeps its copy of the checkout. The evidence packet says whether a proposal is ready. It never permits a commit, push, merge or publication: maintainers choose the parent it lands on, preserve authorship and run the final gate on the very commit they publish, because another parent alone makes it a different change (`tests/test_external_review_script.py`, `tests/test_contributor_review_isolation.py`).

### Safe local verification and dirty browser candidates

Run every test through `scripts/safe_test.py`. `scripts/run_tests.py` does so by itself; put the launcher in front of any other command. The command then gets a temporary home, data folder and temporary folder and no setting or key that the launcher knows by its name, so that it does not reach your installation by accident. The launcher prints these folders first (`SAFE_TEST_BOUNDARY`). It uses only the standard library and one helper whose imports it checks, because importing Ouroboros could complete a pending switch to a new version of its own code. It is no sandbox: a command that names another folder still reaches it.

An installed Ouroboros could supply a module from another checkout, or one that your change has deleted. So use a virtual environment that holds the dependencies but not Ouroboros:

```bash
uv sync --locked --extra browser --group dev --no-install-project
python -I -S scripts/safe_test.py -- .venv/bin/python -m pytest tests/test_test_environment.py
export PLAYWRIGHT_BROWSERS_PATH="$(pwd)/.tmp-data-browsers"
python -I -S scripts/safe_test.py -- .venv/bin/python -m playwright install chromium webkit
OUROBOROS_RUN_UI_SMOKE=1 OUROBOROS_EXPECT_BROWSER_ENGINES=chromium,webkit SEPARATE_UI_CADDY=/absolute/path/to/caddy \
  python -I -S scripts/safe_test.py -- .venv/bin/python -m pytest tests/ -m ui_browser --require-ui-browser
```

On Windows the interpreter is `.venv\Scripts\python.exe`. The last three commands are for browser tests, and the last one runs the whole `ui_browser` lane. For one change the screens it touches are usually enough (`--whose --screens` above). An outside coding agent in a delegated run that may change Ouroboros's own code is sent to this section by its heading, so keep the heading and these commands (`tests/test_session_environment_facts.py`).

`--require-ui-browser` makes a green end mean that the whole lane ran (`tests/browser_lane.py`). The run fails if the collection was narrowed or is empty, an engine does not start, a test has no result, or a test skips for a reason that is not on the reviewed list `PLATFORM_SKIPS`. A few tests put a real proxy, Caddy 2, in front of the server. Without its absolute path in `SEPARATE_UI_CADDY` they skip, and the lane is red. On Linux without a display put `xvfb-run -a` in front, as CI does.

#### What a run leaves and how it ends

**What remains of a run.** The folder printed as `SAFE_TEST_EVIDENCE` keeps the whole output, the tested source as its commit and your changes, the result and whatever a test declared for keeping. It is made in `--evidence-dir`, else in `OUROBOROS_TEST_EVIDENCE_ROOT`. Without either it lies among the files of the task if the checkout is a task's private copy, and otherwise in `.test-evidence` beside the checkout. A test declares screenshots, traces or logs with `diagnostic_directory` (`ouroboros/test_evidence.py`), never a whole data folder or checkout.

When the command has ended, the launcher ends every process it left behind, records the result and removes what was declared temporary, after a red run as after a green one. So save nothing in the temporary folder. Files that nobody declared temporary stay, because they may be the only copy of something. The whole temporary folder stays with `--keep`, with the marker `OUROBOROS_RETAINED.txt` at its top, or if ending the processes or saving the result failed. A marker deeper down keeps only the folder of its test. The last line names this folder and says `SAFE_TEST_RELEASED` or `SAFE_TEST_RETAINED`. The launcher exits with the command's own status even if it could not end every process, so look for `containment_error` before you call a run clean.

`--timeout SECONDS` ends the command with every process it started and exits with 124, while killing only the test runner would leave its children running. The docstring of the launcher says what each signal does. If the launcher itself is killed, no result is recorded and the temporary folder stays. A bare `pytest` leaves its folder behind too.

**The place of the temporary folder.** `--temp-parent DIR` chooses it. The launcher refuses a DIR inside this checkout or any other Git tree, because a `git` started there would find that tree. Keep the path short: the path of a socket may have 104 bytes on macOS and 108 on Linux, and a test that opens one deeper down fails.

**Free space.** `OUROBOROS_TEST_MIN_FREE_BYTES` sets how many bytes must be free, as a plain decimal number, and unset or zero turns the check off. The launcher looks once at the volume of the temporary folder and once at that of the evidence, right after it has made each folder and before it records the source or starts the command. A wrong number, too little space or an unreadable answer ends the run with exit code 2. After a refusal for space, which names the path and the bytes required and available, the launcher tries to remove the empty temporary folder. If the full volume is that of the evidence, `--keep` or evidence inside holds the folder. The check reserves no space and does not cover other places of output, such as `run_tests.py --evidence-dir` or an output option of pytest. If not even the folder can be made (`mkdtemp`), the run fails before this check and without its message.

#### What a test inherits

The launcher and the commit gate drop the settings, keys and test switches that they know by the name or by its form. A credential under another name passes through, so run tests you do not trust where none is set. They also drop `PYTEST_*` and `NODE_OPTIONS`, because an inherited filter could turn a red suite green. Only the launcher keeps a fixed list of switches that a person sets on purpose (`keep` in `scripts/safe_test.py`). Among them are `OUROBOROS_UI_BROWSER_ENGINE`, the engine of some browser tests, and `OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS` and `OUROBOROS_PREFLIGHT_REQUIRE_NODE`, which turn a skip for a missing plugin or Node into a failure. A bare `pytest` keeps keys and switches, because the provider jobs of CI need them, so your own keys would reach the tests. Every run sets `OUROBOROS_PYTEST_ACTIVE=1`, which stops a server under test from installing dependencies. It also points `MAC_CHROMIUM_TMPDIR` at the temporary folder, because Chromium on macOS ignores `TMPDIR` for the first stage of a download.

#### Browser tests of uncommitted work

A browser test that needs the server takes the fixture `direct_server_with_data`. It serves a copy of your checkout, equal byte for byte, with uncommitted and new files but without ignored ones. Each test gets its own data, ports, processes and sockets (`owned_process_temp`). One copy serves the whole session, that is, one run of pytest (`ui_candidate_checkout`). A small file among the pages and a suffix of the version exist in no other checkout, so the test can prove that the pages and the Python it meets come from this copy (`origin_proof=True`). An environment in which Ouroboros is installed is refused, and so is a checkout with links, submodules, sparse files or an unfinished merge (`tests/candidate_checkout.py`).

Do not edit the checkout while the lane runs. Before and after each test `case_checkout` compares your files and the copy with what was copied, and a difference fails the test with `CANDIDATE_CHANGED`. To change the small file or the version named above, a test calls `rewrite`, and both are restored only when its processes are proven to have ended.

#### Checks with the real engine

`scripts/claudexor_lifecycle_smoke.py` and `scripts/claudexor_quit_witness.py --evidence-dir D` test the real engine of delegated runs, Claudexor, without an account or a key (ARCHITECTURE §8 "CI topology"). Start each with `python -I -S scripts/safe_test.py -- <python> <script>`. The second shows that Quit, and only Quit, frees the engine's home folder and the project of its run. `--expect hold` repeats it on an older version that does not free them, and on Windows `--handle-exe H` names the program that lists who holds a folder. Only the agents are imitated, and in the second script also the server and three steps of a planned Restart (`SEAMS`).

Both end their engine even after a failure. The first leaves the folder it prints as `LIFECYCLE_ROOT`, so remove it yourself. The second removes its folder only after a clean pass with the evidence outside it, and says so in `witness.json` under `cleanup.temp_root`.

### Reading CI failure evidence

**The exit status decides.** Judge a job by the exit status of its test step, never by the number of passed tests. A session can fail although every test that reported has passed, for example when it stopped half way. `tests/ci_evidence.py` writes the status and the counts apart into the summary of the job (`.github/actions/test-evidence`). It also counts skipped tests and tests that never ran, and it shows a missing provider key as `missing_credential`. Where it calls an outcome unknown, evidence is missing, so never read that as a pass.

**What leaves the CI machine.** Never upload the raw JUnit file of a test run, because it holds the full text of failures and such a text can contain a key. Write it to `ci-private`, which no step uploads. The export that `tests/ci_evidence.py` makes for upload masks keys and gives only the type of an error. Two workflows break this rule, though in jobs that hold no provider key: `desktop-window.yml` and `claudexor-platform-gate.yml`. A diagnostic that could not be made or uploaded is reported as `diagnostics_incomplete` and changes neither the result of the job nor the release.

The browser steps keep the whole record of a run on the CI machine, each in its own `ci-raw/ui/<producer>`, and that of a retry in `retry-<k>` below it. Only what `run_diagnostics` (`ouroboros/test_evidence.py`) selects is uploaded, as `ui-diagnostics-*`: the `ui` folder of the run and the folders that a test declared with `diagnostic_directory(..., publish=True)`. There you find the screenshots and the log of a server that did not start.

**Shards are judged together.** The jobs `full-test` and `ui-smoke` run `reconcile-shards` (`tests/ci_evidence.py`). It compares the reports of all shards with a list of their tests that was made apart from them. The job is red if a report is missing, unreadable or red, if a shard ran other tests than it was given, or if a test ran twice or not at all. After a rerun the report of the highest attempt counts. A shard whose first session ended red passes only through its `verdict.json`, which says what the retries decided (next section). A shard that leaves no report or cannot upload it is red itself, because the comparison would otherwise fall back on the report of an earlier attempt. In `full-test-runs` the journal and the verdict of a killed session count as its report.

**Time limits.** Give each long test step a time limit of its own, and the job one above their sum. A step that runs out of time fails, but the job goes on to the steps that name the tests that were running. A job that runs out of time loses those steps too. The browser shards stop by themselves between two tests (`--session-timeout`), so that their report names what did not run.

**A dead worker.** When a worker process of pytest dies, its test is reported with the phase `crash`. If pytest-timeout ended the worker, as it does on Windows, the report gives the limit in `timeout_callback_seconds`. The worker leaves that in a record of its own, because what it prints while dying is lost.

### Flaky and accepted tests

**One retry.** These CI jobs run their tests through `scripts/ci_retry.py`: `quick-test`, `full-test-runs`, `journal-persist`, `system-e2e-mock`, the browser shards and `context` in `context-gate.yml`. A failed test gets one more run in the same job. If it passes, it is `FLAKY`: it is listed and blocks nothing. If it fails again or is skipped, it counts as failed and blocks, unless it is accepted as told below. A test that a stopped session never reached gets its first run, and it blocks if it still does not run. Other test steps run once, among them the paid reviews of skills, because a second verdict would be a new opinion and not a retry. The check after a merge has its own retry (ARCHITECTURE §8 "CI topology").

**An accepted failure.** A test that failed twice is `ACCEPTED`, listed and not blocking, only while the owner of the repository vouches for it. `tests/accepted_failures.json` must name this very test, an issue and the systems on which it fails; `tests/test_ci_accepted.py` refuses an entry without systems. The issue must be open, and the last change of its label `not-a-product-bug` must be that this owner added it. If any of this cannot be read, nothing is accepted (`tests/ci_accepted.py`). So an entry or a label of your own turns no red job green. The job `context` accepts no failure at all.

**New cases of the cost contract.** The check after a merge runs `tests/test_cost_contract.py` without its cases marked `integration`. The file measures how work grows with history (chapter 03, "Invariant: Projection over replay (hot readers of growing stores)"), and the step is stopped after eight minutes (`tests/test_post_merge_workflow.py`). A new case must fit into that time beside the others, so measure the whole run before you add one.

### The tiered commit and CI gates

The commit gate of `commit_reviewed` has two tiers: `selected`, the tests that your change is likely to affect, and `full`, the whole default suite.

**It runs twice.** The first run tests your files as they are, before any reviewer is paid. The second tests the finished commit, because a test can read Git, so a result holds only for the exact `HEAD` it was made on. A saved proof of an earlier run on exactly the same files can stand in for either, so two green checks are not always two runs. The argument `skip_tests` leaves out both runs of a call. `OUROBOROS_PRE_PUSH_TESTS` does so for every commit when it is set to anything but 1, `true` included; while it is unset, the tests run. A skipped run proves nothing. Neither switch works for the merge of an official update that a task had to resolve (chapter 07), or for the second run of a commit of Evolution, the cycles in which Ouroboros improves itself.

**When a run does not pass.** Before the review it ends the call. Once the commit exists, an ordinary commit stays, and the answer carries a warning. A commit of Evolution stays too but is not pushed. The merge of an official update is rolled back. If the rollback cannot be confirmed, the update is held as `gate_blocked` until the next boot tries again. In the access mode Cyber Pro the author decides: the call goes on to the review with the failure on record, and a red merge stays with its warning.

#### What a commit runs

`ouroboros/test_selection.py` compares your files with `HEAD`, new files included and ignored ones not, and the finished commit with its parent. A task changes Ouroboros's own code, its body, in a private copy, a body candidate. There the finished commit is compared with the point where the copy left the serving checkout, the one the server runs from. That whole difference is what an adoption puts in place at a restart (chapter 06, "Own-body candidates and adoption"). The selection holds:

- The contract floor `FLOOR_TESTS`, whatever you change: a few modules for what every installation relies on. If one of them is missing or holds no test, the commit is blocked.
- The test modules you changed and every test module that itself imports a changed module. A changed helper in `tests/` also selects the tests that reach it through other helpers.
- Tests that read files as data, which no import shows: `test_*_static.py` for a `.js`, `.css` or `.html` file in `web/`, `BOOK_WITNESSES` for the constitution, `prompts/`, the registry of domains and the Markdown files of `docs/`, and `VOICE_CENSUS` for the Python in `ouroboros/`, `supervisor/` and the server's main file.
- The web tests that read Python sources (`NODE_FLOOR_TESTS`), or every web test after a change in `web/`, `skills/`, `tests/fixtures/` or of what picks the Node version. A full run and the check after a merge also run them all (`node_scope`).

Tests of a lane that the gate leaves out do not run, even in a selected module ("Pytest marker lanes" above).

**What you add.** Imports do not show every test that depends on your change. Name in `extra_tests` those that reach it through another module, a dynamic import, a prompt, a skill or another language. Ask for `full_tests` if you cannot tell how far the change reaches. Both need a `test_reason`, which the reviewers read. An entry that is no Python test module of this repository is skipped with a note. What a commit of a body candidate asked for also runs after its later commits, because the adoption needs it.

**What makes the run full.** A selection cannot vouch for the machinery that selects, runs or adopts. So the whole suite runs when you change

- the code that runs or selects tests, a file of the floor, pytest's configuration or plugins, or fixture data in `tests/` (`apparatus_change`);
- a dependency, while a new version number of Ouroboros alone does not count;
- the code that starts, switches or restores the body (`_CUTOVER`);
- a helper in `tests/` that the pytest configuration loads or that nothing imports.

However many tests import a changed module, that alone never makes a run full.

**The resolution of an official update** is compared with the official version. The gate selects by what this installation has apart from it and adds `BOOT_WITNESS`, one real start of the server, because everything that would undo a bad update starts with the server. No file makes this run full, as the owner of the repository has chosen, so that an update beside a few local edits takes minutes. The record names the files that would have. `full_tests` still works, and everything runs if Git cannot name the official version. A floor file that the official version has dropped is not asked for. A break far away from your own edits may show only after the update, so the author and the reviewers are told how many test modules were chosen and what such a choice misses.

**What is recorded.** The record of a run names its tier, the commit and files tested, what they were compared with, the selection rules, the reason for each chosen module and the counts. When the gate has made a selection, even one that became full, the run does not pass if a test was lost or ran twice, while a skipped one counts as done (`PREFLIGHT_INVENTORY`, `ouroboros/preflight_inventory.py`).

#### When a full run is needed

Two automatic pushes ask for a full run of the approved commit first. One is the push of a finished commit of Evolution, unless it lies in a body candidate, whose commits the host never pushes. The other is the push that boot makes after an adoption. An ordinary commit is pushed without this check, even after a red run, and `promote_to_stable` (chapter 07) does not ask for it either. So the next ordinary push also sends the commits of an adoption that was not pushed, though never its tag.

CI makes a full run for a release tag and whenever somebody starts `ci.yml`, and `scripts/run_external_review.py --contributor` makes one before it pays a reviewer, unless `OUROBOROS_PRE_PUSH_TESTS` turns it off. The check after a merge leaves a full run on Windows to the release (`--defer-full`).

**Adopting a body candidate** takes a run of exactly the commit it switches to, so a new `HEAD` needs a new run (`ouroboros/preflight_qualification.py`). A full run qualifies. A selected one is enough if every commit came through `commit_reviewed`, and if the run was compared with the `HEAD` that serves now, used the selection rules loaded now, and covered every changed file and every test the commits asked for. If red tests did not stop that run, "Whose a red test is" below adds a condition. In Cyber Pro an adoption without qualifying tests goes ahead and says so. After an adoption without a full run behind it boot pushes neither branch nor tag.

#### Whose a red test is

A test can be red because of the computer, its load or the commit the change started from. If every such test stopped the call, nobody on that computer could commit anything. So a red test does not end the run, as the owner of the repository has chosen. The gate lets the web tests and both passes finish, runs what a stopped session never reached, and then runs the red tests once more, one after another. Those that are red again then run on the commits the change started from (`ouroboros/preflight_lanes.py`). `ouroboros/preflight_whose.py` compares these runs and gives each red test one of four answers, named here with the heading under which a run prints it:

- `broken` (`BROKEN BY THIS CHANGE`): without your change the test passes, is skipped, fails in another way or does not exist. The run stops.
- `before` (`RED WITHOUT THIS CHANGE TOO`): the test fails in the same way without your change. It is named and stops nothing.
- `flaky` (`SEEN ONCE`): the test passed when it ran again. It is named with what it said and stops nothing. A break that shows only beside other tests ends up here too, so read the text.
- `unsettled` (`NOT ESTABLISHED WHOSE`): a question got no answer. The run stops without blaming the change, and repeating the call asks again.

**When two failures are the same.** They come from the same case of the test in the same phase, such as its setup or its call, with the same types of exception and the same statements of this repository on the way to them. The name of the test alone, a line number or a value never settles it. If only the text of the failure differs, the test is `before`, and you and the reviewers are shown both texts, because only a reader can tell whether your change has added a failure of its own. In Python a statement that your change has rewritten still counts as the same if the text has stayed the same.

**What a change starts from.** An ordinary change starts from the commit it was made on, and a body candidate, in both runs, from the point where it left the serving checkout. The resolution of an official update starts from both parents. These commits are tested in the gate's own copy of the repository ("How the gate runs" below), because another copy takes minutes on a slow computer. What the tests have built for each other is removed first, since your changed code made it.

**When a question gets no answer.** A test is `unsettled` when its worker died in the first run but not in the second, and nothing says why. It is also `unsettled` when its session did not come to its own end, because such a session answers only for the tests it names as red. If you keep the gate's copy with `OUROBOROS_PREFLIGHT_KEEP=1`, it is never switched to another commit, so every test that is red twice stays `unsettled`. A session that is red by itself stops the run whatever else is red, since no test can answer for it. That happens when tests left `MagicMock` files in the repository or a worker died between two tests.

**What such a run is worth.** A run that red tests did not stop is recorded as `no_new_red` and never as `passed`, in its receipt, in what the reviewers are shown and in the review ledger (`ouroboros/preflight_receipts.py`). Where a test was red without the change, the run counts only for the commits it was red on. An adoption needs all of these to be the serving `HEAD`, and a push of Evolution needs them published. A test that was only flaky adds no condition.

#### How the gate runs

The gate must be repeatable and independent of the change it judges. So `run_hermetic_pytest` in `ouroboros/preflight_runner.py` makes one disposable copy of the repository. There the gate runs the web tests, the compile step and the two passes that CI and the battery use (`PARALLEL_PASS_FLAGS`, `SERIAL_PASS_FLAGS`). They run at background priority, so that the owner's work goes first, and on worker slots that the gate reserves as the battery does. A missing or outdated Node or a missing pytest plugin stops the run, because tests left out in silence look like green ones. For the same reason the gate never falls back to one serial pass by itself; `OUROBOROS_PREFLIGHT_SERIAL=1` asks for that.

**What is tested.** The copy holds `HEAD`, your uncommitted changes byte for byte and your new files, but no ignored files. So a test that needs an ignored file passes by hand and fails here. `PREFLIGHT_CANDIDATE_ASSEMBLY` means that the copy could not be made and nothing was tested. Before any code of the change runs, the gate checks that its Python can load the pytest plugins, and both passes load them by name. Otherwise a change of the pytest configuration could switch them off, or a `conftest.py` could declare their options and ignore them, and the run would still end green. If `tests/` is missing altogether, the gate looks for it in `HEAD` and, for a finished commit, in the parent. A change that deletes its own tests is blocked, while a repository that never had any gets no run and no proof.

**Node.** Tests that start `node` get the Node that ran the web tests, here and in `scripts/run_tests.py` (`node_environment` in `ouroboros/preflight_node.py`). An earlier result of the gate is used again only for the same commit, files, Python, Node and environment. Two checks look for names in the web code that nobody defines. `web/tests/no_undef.test.js` belongs to the web tests and parses with a copy of Acorn in the tree. ESLint, with locked versions, runs in the CI job `lint` and not in the gate. Keep them independent, since each is there to catch a mistake of the other.

**Time.** The gate sets no limit for a whole run, because on a slow computer any fixed number would make every change red. Only a single test has one: the 300 seconds of the passes, which a web test has too (`--test-timeout`). The owner can limit the web tests, the passes and the repeats of a selected run together with `OUROBOROS_PREFLIGHT_TIMEOUT_SEC`; a full run and that of an official update ignore it. The compile step may take as long as what is left of the limit, but its time is not taken from the passes. Without a limit only Stop ends a compile step or a collection that hangs, for example on a module that waits while it is imported.

**How a run ends.** If the web tests or a pass ends with status 1 and its record names the failed tests, the gate asks whose they are ("Whose a red test is" above). Any other failing status, a reached limit or a damaged record stops the run. `gate_command_timeout` means that a command of the gate itself, such as Git, took too long. The gate did not finish then, and nothing is known about the tests. If it cannot be shown that every process of a run has ended, the run is not green whatever the tests said. Its folder stays, so that no living process loses the files it works on. ARCHITECTURE §6.4 "Hermetic preflight proof" says what a green run proves.

**What a run leaves.** Its `result.json` names the workers and the memory they were admitted with (`room_bytes`), how each session ended and, where the computer could tell, the most memory it held (`peak_rss_bytes` in `lanes`), the limit, `elapsed_seconds`, whose each red test was (`whose`), what was removed or kept and why, and what could not be recorded. The copy itself is deleted, unless `OUROBOROS_PREFLIGHT_KEEP=1` keeps it, one of its processes may still run, its evidence could not be saved or its Git worktree not removed, or a retention marker holds it. It lies where `scripts/safe_test.py` puts its folder without `--temp-parent` (PERSISTENCE), so a small `/tmp`, or one that may not run programs (`noexec`), can fail the run.

#### Libraries in a packaged app

An Update may have installed newer libraries than the app was built with, and the tests must load what the app loads. So each run in a packaged app gets a private copy of the installed libraries that `requirements-runtime.lock` names (`ouroboros/preflight_packages.py`). It goes by the lock committed before your change, because a new version in your own lock is installed only later and so is not tested here. `managed_packages.json` lists the versions, what was left out and why, and under `target` where the lock of your change names another version. If that lock cannot be read, `target_unread` says so. The copy is deleted with the folder of the run.

Libraries that the lock does not name are left out, and so are those whose `METADATA` or `RECORD` cannot be read. The tests then see what the bundle holds, and the run goes on.

**Which processes see the copy.** A child process of a test does, also with another `PYTHONPATH` or in a virtual environment made with `--system-site-packages`. One that the test isolates on purpose does not: with `-I`, `-s` or `-S`, in an ordinary virtual environment or in `isolated_environment`. Start such a child, for example a pytest or `run_tests.py` command of its own or a server, with `suite_python()` from `tests/_shared.py`, which returns a Python that holds the same libraries. With `sys.executable` the test would pass from a checkout and fail in the packaged app.

**`PREFLIGHT_MANAGED_PACKAGES`** means that the libraries could not be read or copied, or that they changed before a green result was accepted. There is no verdict then, so run the gate again when the Update has finished. A lock that Git cannot read counts too, while a commit without a lock simply selects nothing. A test that is red because of your change keeps that diagnosis, and it comes first. An earlier result is used again only after the installed libraries have been read once more (`reused_from` names its run). If this process still holds that result, the run makes no new copy.

### Release sync

A pull request into the branch `ouroboros` does not move the version. The version carriers, all places listed in `release_sync.VERSION_CARRIER_SPANS`, stay byte for byte as in the target, while the rest of those files may change (ARCHITECTURE §10, invariant 2). To cut a release, a maintainer writes the chosen version into `VERSION`, and `release_sync.sync_release_metadata()` copies it to the other carriers. `release_metadata_findings()` checks the carriers, the README row and the limits that BIBLE P9 sets for the history, and repairs nothing. The row is written and old rows are trimmed by hand. A row that opens with `**Short title** — **type: heading.**` gives its version a name, which makes even a patch a milestone on the Evolution page (`ouroboros/evolution_history.py`).

Whoever changes these checks keeps two answers apart: `unavailable` for a file that could not be read, and a finding for content that is wrong. The checks, which `preflight_review(deterministic_only=True, source="index")` runs for free, read the index, or with `source="worktree"` the working files, and change no file, index or saved state (`tests/test_release_metadata_diagnostics.py`; ARCHITECTURE §6.4 "Commit preflight"). The maintainers' cycle between releases, from the development marker to promotion, is in CONTRIBUTING "Maintainer Boundary" (BIBLE P9; `tests/test_development_cycle.py`), packaging in ARCHITECTURE §8 "Build scripts".

### GitHub Actions: secrets in step-level `if:` conditions

GitHub refuses a workflow in which an `if:` names `secrets.*`, for a step and for a job alike. For steps, work out a yes or no in the `env:` of the job, where secrets can be read, and test that, as `ci.yml` does with `HAS_APPLE_SIGNING`. The `if:` of a step can also read the step's own `env:`. The `if:` of a job can read no `env:` at all, so use a repository variable there, as the job `windows-sign` does, or the output of an earlier job.

Give the secret itself only to the first-party step that needs it. Never give it to the whole job, because every action in the job could read it. Never give it to a step that writes an attestation or an SBOM, the list of a package's components. `test_ci_uses_env_context_for_condition` in `tests/test_build_scripts.py` checks the conditions of `ci.yml` only.

### Apple signing & notarization (macOS Build job)

**Which builds are signed.** CI builds the macOS app of a prerelease unsigned, even where a certificate is configured (ARCHITECTURE §8 "Build scripts"). A stable release is signed if the repository holds the certificate, its password, a password for the temporary keychain and the team id. Without them it is published unsigned. Its notes then say that Apple has not notarized it, and `scripts/promote_stable.py` does not promote it to `main`.

**Where the secrets live.** The whole job sees only the yes or no in `HAS_APPLE_SIGNING`. The certificate and the two passwords exist in the step that imports them, the Apple ID, its password and the team id in the build step. The step right after the build, which always runs (`always()`), deletes the temporary keychain, so that no signing material is left for the steps that test, attest and upload the app. It reports nothing if that fails. Later steps also see the name of the signing identity, which is no secret.

**Signing without notarization stops a stable release,** because macOS would refuse to open the app. `build.sh` needs Apple's answer `Accepted` for the app and for the DMG, and a validated ticket stapled to each. The check of the finished DMG then validates both tickets and asks Gatekeeper, which decides whether a Mac opens an app, about the DMG and about the app copied out of it (`spctl`). Both answers must say `Notarized Developer ID`. If the Apple ID or its password is not configured, `build.sh` only signs, and this check is what stops the release. The receipt of the check records `notarized` or `not_notarized`, and the notes say it in words.

### Windows Authenticode release signing (SSL.com eSigner)

**What switches it on.** The repository variable `ESIGNER_CERT_SHA1` holds the thumbprint of the certificate, which is no secret. It turns signing on for every pushed `v*` tag, prereleases included. `razzant/ouroboros` refuses to release without it, because its installer must be signed. A fork without it runs no signing job and touches neither the signing Environment nor its secrets. Its installer is built in `windows-proof`, and its notes say that installer and ZIP are unsigned. With the variable set, any error in configuration, tools, signature, timestamp or digests stops the release. Never add a fallback to unsigned files, because a release whose signing failed would then look like any other.

**Three jobs on three machines,** so that only the one that signs ever holds the secrets:

1. `build` packs the unsigned ZIP (`scripts/pack_windows_archive.ps1`) and hands it on with its digest.
2. `windows-sign` alone uses the Environment `windows-release-signing`. A step without secrets first fetches the pinned compiler for the installer, Inno Setup. Then `scripts/sign_windows_release.ps1` removes the `ESIGNER_*` variables from its environment, so that no child process inherits them. Each request is billed, so before the first one it checks the contents of the ZIP, that the files to sign are unsigned, the pinned hashes of Python, and the digest of CodeSignTool, SSL.com's program. It signs the three files that `scripts/windows_signing_catalog.json` names: `Ouroboros.exe`, `python.exe` and `pythonw.exe`. From these same files it packs the ZIP and the installer (`scripts/pack_windows_setup.ps1`, `packaging/windows/ouroboros.iss`), and it signs the installer last.
3. `windows-proof` holds no secret. `scripts/smoke_windows_setup.ps1` checks the signatures of the installer and of the installed files. It also checks that the installer refuses a folder it did not make and an installation that is running, that it installs exactly the files of the ZIP, and that its Start menu entry carries the right app id (AUMID). The installed command line and Betterleaks, the scanner for secrets, must work, and an uninstall must keep the owner's data. The script installs into the current profile, so it runs only on a machine that GitHub throws away, or with `-AllowDisposableProfile`.

When you change the Python that `scripts/download_python_standalone.ps1` fetches, change the catalog with it. A test compares the version and the archive, but it checks the hashes of the two programs only for their form. A stale one is found by the signing run of a release tag.

**Setting it up.** Create the Environment `windows-release-signing` with a rule that admits only `v*` tags, because a secret of the whole repository could be read from any branch. Require no reviewer, so that a tag signs without waiting. Store `ESIGNER_USERNAME`, `ESIGNER_PASSWORD`, `ESIGNER_CREDENTIAL_ID` and `ESIGNER_TOTP_SECRET` in it with `gh secret set <NAME> --env windows-release-signing`, never as secrets of the repository. Never paste a value into an issue, a chat or a log, and replace an exposed TOTP seed at SSL.com. Set `ESIGNER_CERT_SHA1` last, because it switches signing on.

**What it costs.** Each run of `windows-sign` spends up to four billed signatures, for three files and the installer, even if the release fails afterwards. SSL.com invoices what goes beyond the plan, and CI cannot see the balance.

**Checking a download.** `scripts/verify_windows_signature.ps1` needs no credential and works outside CI. Give it `-Executable` for the installer, or `-ExtractedRoot` for the folder around an unpacked or installed `Ouroboros`, and as `-ExpectedThumbprint` the `signerThumbprint` from the release's `release-evidence.json`. It needs `signtool` from the Windows SDK. The tests replace the signing service with a stand-in, so they prove nothing about the credentials, the timestamp or the publisher that Windows shows. Check those on the files of the release itself. Nothing else gets our signature: not the other files in the package, the launchers Python copies into a virtual environment, environments made later or code that a Git update brings. SmartScreen or an antivirus may warn until the publisher has a reputation.

### Release proof capsule

ARCHITECTURE §8 describes the release pipeline and `.github/workflows/ci.yml` defines it. A release carries its own proof: checksums, `release-evidence.json`, and for each package a receipt of its check and an SBOM. Whoever changes the pipeline keeps these promises:

- **Builds do not wait for the tests.** A valid tag starts builds, notarization and signing beside the tests, so that a green release is out sooner. The price is that a tag whose tests fail has already spent its notarizations and signatures and recorded its attestations, although nothing is published. So make sure of the commit before you tag it.
- **Every required job must succeed,** and no tag waives one (`RELEASE_GATES` in `scripts/release_proof.py`). `release-evidence.json` records the actual result of each of them, and that of the Android build, which may fail without holding up the desktop release. Jobs that are not required, such as `integration-optional`, are not in it.
- **Gaps in the tests are named.** The job `test-verdict` compares the reports of the retried passes with the plan of the run. A `FAILED` test and one that never ran refuse the release. A missing report does not, but the evidence and the notes name it, even where an earlier attempt has left one. That older one may be out of date, so the notes count such reports and the evidence names them. Both list the `FLAKY` and `ACCEPTED` tests too, the notes at most 30 flaky ones. If the list of gaps is missing or damaged, the release goes on and both say that the coverage is unknown.
- **A release begins as a draft,** one run at a time for each tag. Before the draft, and again before it is published, the remote tag must still be annotated and point to the commit that was built, because somebody could have moved it meanwhile. A rerun may repair a draft and never changes a published release.
- **Vendor checks only inform.** The packages are also tried on Astra Linux and RED OS, in jobs that report separately and never hold up a release, because the registries of these vendors are out of our hands. Only the download of the RED OS image in CI trusts that registry's own certificate authority (`scripts/ci_redos_image.py`).
- **A release publishes the sources of the window libraries it bundles for Linux,** GTK and WebKit. Only a build on Ubuntu 22.04 (Jammy) for x86_64 bundles them; others use those of the computer (`build_linux.sh`). The build takes the exact sources from Ubuntu's authenticated archive and fails if a version is no longer there (`scripts/capture_linux_sources.py`). CI keeps what was captured for 30 days, complete or not. The release needs the archive of this very build, checks it against the checksum the build wrote, and checks it once more in the uploaded draft.
- **The check of the AppImage has no display,** so it does not show that the window opens; that is qualified separately (`packaging/appimage/README.md`). A local Linux build with `OUROBOROS_SKIP_PLAYWRIGHT_INSTALL_DEPS=1` still bundles the browsers but does not install the system libraries they need. Say then that nothing has shown them to run on that computer.
- **A checksum added later proves only the bytes.** Never present checksums added to an old release as proof of how it was built, as an SBOM or as the result of a check that its build did not make.
