# 8. Git Branching, CI, and Build

I look here for my branch and its copies, the feeds of my updates, the locked versions of my libraries, what each check on GitHub may be trusted with, and how a release is built and proved for desktop and Android. Before I change any of these I read this and [DEVELOPMENT §14](../development/14-build-and-ci.md).

To run tests of my change on other systems before its merge I dispatch `change-check.yml` on its branch and never write a workflow for it ([DEVELOPMENT §14](../development/14-build-and-ci.md#checking-a-change-before-its-merge)).

### Branches and copies

I work on the local branch `ouroboros`. The remote `managed` brings official updates; `origin`, if my human has chosen one, is their own copy of the code, on GitHub or at another address they set up in Git. A contribution is a pull request into `ouroboros` and changes no version; a release does (CONTRIBUTING.md; DEVELOPMENT §14 "Release sync").

**`ouroboros-stable` names two branches.** The official one, on `managed`, is what the feed QA follows. My local one is my recovery point and belongs to no feed. Three things move it (`git_ops_reset.py`): my human's Save recovery point, which tests nothing and puts it on the newest commit of the work branch, in place of the last version that was proved to start; `promote_to_stable`, which also tries to push it to the personal copy; and, on any feed in an installation the launcher manages, a start that became ready on the clean work branch after its import check (§2; Colab: below). A boot that cannot tell which checkout it runs in, or how an interrupted merge ended, says so in Updates, leaves this point alone and does not look at the feed.

**My own commits are pushed automatically** only to the personal copy, never to an address that updates come from. The tag of a commit goes only where the branch has just been pushed; a promotion notes the address when it begins and sends nothing if it has changed since. The token my human saved in the app is used only for GitHub itself, over HTTPS, with no password in the address and no redirect followed, so after a rename on GitHub the copy has to be chosen again. Clearing the token there also removes only its own old entry in `.git/credentials`. A Python wheel never touches the checkout's Git. Remove there warns that a checkout can still push and tells my human how to revoke the token and remove the app's copy (DEPLOYMENT).

`ouroboros.codeCopyPush=false` in the checkout's Git configuration keeps the code local: no automatic push or promotion sends anything, no boot points `origin` at the repository an older setting still names, and Colab does not fetch the code back from the copy. The remotes, Git by hand and updates are not touched.

**A body candidate**, a change I prepare apart from my running body, lives on `candidate/<task>` and is held by private refs (§6.4).

**An automatic push** sends the branch and the annotated tag that this very operation has made, never tags left behind. A tag that could not be pushed is reported and not tried again. The boot that confirms an adopted candidate pushes its branch and tag only if the whole set of tests had run before and none of the red ones was the candidate's own. After a selection of tests it withholds both branch and tag and records that (DEVELOPMENT "The tiered commit and CI gates"); the next ordinary push takes the branch along, never that tag. If I could not note that my commit had made the tag, the tag stays local even after the whole set of tests.

### Update feeds and the checkout

**What a feed names** (`update_channels.py`). Stable is the highest release with a plain tag like `v7.14.0`, without a suffix, that both `main` and `ouroboros-stable` contain. QA is the tip of `ouroboros-stable` and Development the tip of `ouroboros`, whatever their version. All three are read from the official repository, or from the fork or mirror this installation was set up with. The status, the check before an update, Colab and the update itself go by the commit fetched for the chosen feed, never by the one the app was packaged with.

**Fetching** (`update_source.git_fetch_bounded`). Each check has one deadline and holds one lock in the common folder of Git. It asks for exactly the branches its feed needs and the version tags the server offers. On Stable and QA it also asks for the branch of Development, to compare contributions and repair a detached HEAD; only this extra branch may be missing. Git's habits that would touch my human's own tags (following tags, pruning, mapped refs) are switched off.

The host reads from `git fetch -h` what the installed Git can do. Without `--stdin` the refs go on the command line; without `--atomic` a failed fetch may have written a part of them. If that help cannot be read, or an offered branch or tag has disappeared before the transfer, the check fails and is not repeated.

**Official tags** live apart in `refs/ouroboros-managed/tags`, where Stable and the list of releases read them without a network. Before a fetch the host deletes names there that would collide with new ones by case or path; after a successful one it deletes withdrawn versions. If this clean-up could not be read or finished, the list does not count as fresh. The same tags, annotated ones as they are, are also added to the ordinary ones, only under free names, so that no tag of my human is replaced, also none that differs only by case or is made at that moment, and that Restore, Evolution and `git describe` find them even after a version was withdrawn; if that fails, it is only a warning.

**The search in the background** ([§5](05-supervisor-loop.md#maintenance-and-custody)) fetches into a bare repository of its own and lends its objects only to readers. A check by hand, or the description of an update, has one deadline, which covers the fetch and every later question to Git about the new commits that may itself need the network. Reading local pins and tags is not counted, and questions to GitHub have limits of their own.

**Which checkout may be changed.** Git also answers from inside somebody else's repository, so these first prove which checkout they are in (§2): Check and its search in the background, planning and applying an update, a restart or reset, promotion, Restore and its list of versions. Restore first looks whether a deployment policy forbids it (DEPLOYMENT) and whether Git's index is locked, then proves the checkout and only then stops work; a Restore at a restart proves it again. A page that only shows the state makes a short proof of the same kind, and reads nothing from Git when the environment points Git at other folders or the boot has already refused this checkout.

When Git refuses to remove a worktree, the host decides by Git's exact list of worktrees (`-z`) whether the folder may go; only when Git is too old for that list does it read Git's own folder of worktrees. A worktree whose entry cannot be read is kept (§6.4).

**An Update** my human asks for fetches, checks, saves unsaved edits, applies and, if something fails, goes back, all by itself. It checks the approved commits again before it applies them, and may join them with mine in a new merge. Its official target must have a `BIBLE.md`, my constitution, with content. **Promotion and Restore** each name one exact commit. Restore keeps the old HEAD on a branch (`rollback-keep-<time>-<id>`), saves a copy of unsaved edits, with a stash ref when Git can make one, and never pushes. The personal copy therefore stays at the newer state and refuses the next ordinary push; that protects its newer commits, so nobody should force it.

### Colab

**The notebook proves for itself where the checkout lies** before it changes an old installation or loads code to recover one, because the chosen release may be too old to do it. `ouroboros-managed.json` in the checkout's own `.git` folder, which must be an ordinary one, records the checkout's path and the address, the branch and the commit it was last prepared from; the settings decide which feed counts. If the record names another place, this is a copy of another installation: updates, recovery and the notebook's cell refuse to touch it and ask for the original folder or a new clean installation. An older record, without a path, still allows an update and a recovery already under way, wherever the folder is now. The recovery point moves by itself only when the record names this very place, or when an older one has all its fields and the checkout still lies in the one folder the older notebooks used.

**The server the notebook starts**, not the notebook, carries out a pending adoption, update or change of version; if the file of a pending change of version on Drive, `state/switch_intent.json`, names no valid commit, the cell stops. That file is never to be deleted by hand, because it can be the only record of the choice. The fetches for old installations and from a personal copy use refs of their own. The code of the final checkout writes the settings of the launch from the entries in the cell and the settings document my human keeps on Google Drive. If the feed has changed meanwhile, the launch is refused early; if the document has, it is refused once the lock of the settings is held.

**Two rules keep private code private:** no version may create a fork only because a token is there, and none may push code marked as local merely because it finds an `origin`. Old versions do not know them. So when a token is there without a chosen copy, or an `origin` beside code marked as local, the notebook reads every commit this start could run, recovery included, without starting any. A marker in the source shows that a version knows both rules; some earlier ones follow the first one too, and the notebook recognizes them by their code, though only while an update is pending. If one of these commits does not know the rule that matters here, the cell stops, even if the recovery might never have run that commit, unless my human confirms a copy.

Before the server starts, the notebook writes into Git a choice to stay local that was saved on Drive. A local start without an `origin` is allowed; if some reachable version may not know the second rule, it warns but does not stop. When my human picks an existing repository, the cell shows the account of the token, the full name and whether it is public. A separate confirmation saves the choice, ends the local mode and starts; if the document or the `origin` has changed meanwhile, the code stays local. A Restore that a running old server makes later is outside this check.

**The verdict after an update.** When the steps of §2 are done, Colab decides under the lock of the checkout, and only if the checkout and the `server.py` that is really running still match the commit the server had started from. Otherwise neither the update nor the adoption of a body candidate is settled: Updates shows the update as still open, or only that its check failed, and `logs/supervisor.jsonl` has the reason (`managed_update_assisted_unknown_state`). An adoption that has already switched the tree needs its own proof of the loaded code.

- A store that could not be opened, or an interrupted boot, decides nothing and does not count towards a rollback.
- A failed supervisor or import check counts, and the second such start takes the update back.
- Without a provider the import check can confirm an update but not an adoption; if a supervisor starts during it, the supervisor's outcome decides.

After a check that passed, the recovery point moves to the clean commit that was tested, only while nothing is pending and only after an ordinary boot or the boot of just this update. A Replace is an update that puts the official version in place of mine; in Colab a Restart keeps the tree as it is even when one is prepared.

### CI topology

**No workflow runs on every pull request**, and none of these holds up a merge; DEVELOPMENT §14 tells what is checked before one. The files lie in `.github/workflows/`.

| Event | What runs |
|---|---|
| A pull request into `ouroboros` | `context-gate.yml`, `linux-command-memory.yml` and `claudexor-platform-gate.yml` (the engine), each only when its files changed |
| A push to `ouroboros`, so every merge | `post-merge.yml`; `claudexor-platform-gate.yml` and `dependency-graph.yml` when their files changed |
| A push to `ouroboros-stable` | `claudexor-platform-gate.yml` when its files changed |
| A push to `main` | `scorecard.yml`, `sync-legacy-mirrors.yml` (the archived copies of the repository); `dependency-graph.yml` when its files changed |
| A tag `v*` | `ci.yml` with the builds and the release, `claudexor-platform-gate.yml`, `desktop-window.yml` |
| By hand | `change-check.yml` before a merge; `ci.yml` with `scope=tests` or `scope=release`; `ui-browser-push.yml` for the interface; `provider-canary-push.yml` for the providers; `linux-appimage-native.yml`; every other workflow of this table except `scorecard.yml` |
| On a schedule | `scorecard.yml` weekly and `downloads-badge.yml` daily, no test |

`change-check.yml` runs the tests that the change touches or that are named, on Linux and Windows, and the screens it touches in Chromium and WebKit. Each job ends with what the change broke and what was already red at its base, the commit it started from. It may read the code, has no secrets and writes no issue.

**The jobs of `ci.yml`** run on a `v*` tag unless their row says otherwise. By hand, `scope=tests` starts the ones marked `tests`, `scope=release` these and the ones marked `release`. When a `v*` tag that agrees with `VERSION` is pushed, the builds start beside the tests, so the paid signing for Windows is spent even when a test is red (DEVELOPMENT §14). Started by hand on the tag, with either scope, the builds run too, but the Windows signing refuses, so the official repository publishes nothing from such a run. A release waits for everything in `RELEASE_GATES` (`scripts/release_proof.py`), and no tag excuses a failed job. After the push of a tag only `build` among them needs a Mac. One that failed because a service outside was down, a provider or the signing, is run again for the same tag when the service is back.

**Red tests.** In `full-test`, `quick-test`, `system-e2e-mock` and `ui-smoke`, `ci_retry.py` repeats each failed test once and runs those that a session had not reached when it broke off. The job passes only when every test has run and each failed one has passed on its second run (FLAKY) or is a failure my human has accepted (ACCEPTED); both are named (DEVELOPMENT "Flaky and accepted tests"). The reports of a test's subtests do not count as its second run.

| Job | What it checks | By hand | A release waits |
|---|---|---|---|
| `lint` | undefined names (ruff F), ESLint, the pages of the website | `tests` | yes |
| `shard-plan` → `full-test-runs`, `journal-persist` → `full-test` | the ordinary tests, see below | `tests` | for `full-test` |
| `test-verdict` | lists the failed, repeated and never run tests of the four jobs under **Red tests** and does not turn red for them, but the release refuses when a failed or never run one stands there | `tests` | yes |
| `quick-test` | the ordinary tests on Linux with SQLite's journal mode PERSIST, as an older installation runs them; 3 parts, and part 1 runs all Node tests | `release` | yes |
| `system-e2e-mock` | the scenarios of **System E2E suite** below | `release` | yes |
| `ui-smoke` (`ui-browser.yml`) | the tests marked `ui_browser` and two modules marked `browser`; one more such module runs on Windows, the others in no job (DEVELOPMENT §14). The parts and the list of tests must come from one plan made for this run | `release`; also `ui-browser-push.yml`, there also a part for diagnosis | yes |
| `docker-ui-smoke`, `docker-portable-test` | the Docker image (**Docker** below) | `release` | yes |
| `skill-smoke`, `marker-guards` | real skills, with `OPENROUTER_API_KEY`; that no group of tests chosen by a marker has become empty | `release` | yes |
| `integration-test`, `integration-optional` (`provider-canary.yml`) | calls to real providers, each test marked `required_provider` or `optional_provider`, each key handed over by name. Models of Google, Anthropic and OpenAI reached through OpenRouter use a key of their own, `OPENROUTER_PROVIDER_ROUTES_API_KEY`, because they refuse the shared one | `release` | only for `integration-test`, the required ones; on a `v*` tag of the official repository a skipped one counts as failed, elsewhere it is only reported |
| `release-preflight`, `build`, `windows-sign`, `windows-proof` | the tag against `VERSION`, the builds, the installed Mac app, the finished Windows packages | only on a tag | yes |
| `android-test`, `android-emulator-smoke` | `android/tests`, the tests of the Android release and an APK signed with a key made for the occasion; that the app installs and starts on several API levels for x86_64 and finds again an installation it has prepared. Neither has secrets of the publisher | `release`, the second only on a tag or when the last commit or merge changed `android/` | only the Android pair |
| `benchmark-methodology`, `ci-durations`, `vendor-package-smoke` | the rules of the benchmarks; the times of the tests, by which the next run divides them; the packages on Astra and RED OS | `release`; the third only on a tag, then with either scope | no |
| `sqlite-floor`, `betterleaks-platform-smoke` | the oldest supported SQLite (3.37.2); the scanner for secrets on each system | `release`; a tag does not start them | no |
| `e2e-live` | one scenario (`SM1`) once with a real model, at most `$30` (`OUROBOROS_E2E_LIVE_OPENROUTER_KEY`); without this secret it ends green with a line that says so, and has proved nothing | `release` with `e2e_live`; a tag does not start it | no |
| `macos-full-test-runs`, `macos-journal-persist` → `macos-full-test` → `macos-verdict`; `macos-skill-smoke`, `macos-claudexor-platform-gate` | the macOS part of a release: the ordinary tests, the installing of skills and the engine, see **macOS after publication** below | once `release` has published: the engine after every release, the others only for a pushed tag | no, they start after it |

None of these checks sees a stranger's pull request together with a key: whatever holds a stored secret runs only on tags, by hand, or on a push to `ouroboros-stable` (the paid part of the engine check) or `main` (the token of `sync-legacy-mirrors.yml`). `system-e2e-mock` and `e2e-live` upload the journals of the server, never the settings.

**The ordinary tests** run on Linux and Windows. macOS joins them with `scope=release`, for `scope=tests` on request, and for a pushed tag after publication. They use the shipped Python and SQLite's journal mode WAL. `ci_retry.py` runs `run_tests.py` over a fixed division into whole files, four parts on Linux and macOS and eight on Windows; `journal-persist` runs the modules that keep stores once more with PERSIST, on Linux alone for `scope=tests`. Part 1 also checks the lists of tests, Node, size and imports and, on Windows, runs a few browser tests in Chromium, where an empty or skipped result counts as a failure. `full-test` joins the parts.

**macOS after publication.** GitHub can leave a macOS job without a machine for many hours. So on 24 December 2026 the owner decided that a release waits for one Mac only. The other checks on macOS are the jobs whose names start with `macos-`: each does the work of the job it is named after, in the same run and on the same commit, and none starts unless `release` has published. The price is that a fault on macOS outside the short set of checks on that one Mac can reach people before I see it. The notes of the release link to the run. A failure there turns the run red but leaves the release as it is, and the next version repairs it. To repeat one of these jobs, re-run that job alone. "Re-run failed jobs" also takes a failed Android job and with it `release`, which leaves what this run has published as it is and ends green, so that every `macos-` job runs once more, the paid engine check too. The same rerun starts these jobs if `release` turned red although GitHub had published. A run started by hand with `scope=release` takes all three systems at once; if it publishes, as a fork without a signing key can, only the macOS part of the engine check is left for afterwards.

**After a merge** `post-merge.yml` tests what was pushed to `ouroboros`, several pushes together if they come close. Linux with WAL and Windows with PERSIST each run the tests the merged changes touch and repeat a red one once, with one exception. A test of the parallel pass whose process crashed is FAILED at once, and the tests that the pass still owed run without it, after the other passes and in at most three further rounds. Linux also runs ruff for undefined names, the check of size against the base, and for up to eight minutes the check of scaling (`tests/test_cost_contract.py`), which fails when an idle server or a common operation does more work because the history is thirty times longer (a hundred times on request).

GitHub's Windows machines differ almost fourfold in speed, and a selection that one of them cannot finish holds the base for every later check. So a selection too wide for the slowest of them is shared (`run_tests.py --plan` counts the machines by the size of its test files): each `windows-part` job runs its share in a few short passes and decides nothing, and the Windows job then takes over the passes that came to their own end, runs the others and everything else itself, and reports for all of them. One test may take 15 minutes there, elsewhere five, because on Windows a test at its limit crashes its process. A failure or a crash of a test in a pass that broke off still counts. What the helpers finished stands for this run and, for two weeks, for a repeat of its failed jobs, not for the next check, and the Windows job waits until the last of them has had its machine.

Its report keeps apart failures it can compare with the base and blame on a change, parts it could not measure, and failures of cost that are known and expected. When `tests/test_repo_health_smoke.py` differs between the two versions, it and the tests that use it are not compared.

Each system has its own issues with the label `post-merge-red`: one for each merge that broke something, one for failures already red at the base and one for those of unknown origin. Each failure is a row there. The issue links the pull request that broke the test when it is known; the pull request gets a comment only if the issue could not be written. A row leaves in one of three cases:

- the test passes again; a row about size, when the size passes against the same base;
- the test no longer exists, unless the row is about size;
- pytest reports it as an expected failure, in a run of the same commit on the same system and in the same attempt as the report; this does not count as a pass.

The base for the next comparison moves on only when one attempt has measured both systems, handed on its failures and has no unexpected failure of cost. A run by hand can set the base at the beginning or after a gap.

**The checks of size** in the quick and the full tests (`size_ratchet`) compare the lists of accepted oversized files and functions with the code and with an earlier commit, the base (`OURO_SIZE_RATCHET_BASE_REF`). The lists of what exceeds a hard limit may only get shorter; a file that has passed 1,000 lines is added with a reason (DEVELOPMENT §3). On a developer's computer the checks only warn. If no base is given or found, the check takes the parent commit that has a list, and fails when that list does not agree with the parent's own files. A list missing at the tip or at the base is a failure; the comparison is skipped only when there is no base and no direct parent has such a list.

**Growth** of the first request of a task (`Low`, `Max` and `Nano` each for itself, with `BIBLE.md`, the Body Map and the tool descriptions) or of the other prompts together can only be compared with the commit that a change started from. The quick and the full tests have none and skip it; the check after a merge does it. It reads the owner's `book-growth` label on the pull requests it covers (`post_merge_check.py growth`) and tells the size check whether growth is refused or approved (`OURO_BOOK_GROWTH_MODE` = `block` or `approved`; DEVELOPMENT "Documentation contract"). Growth is refused only after a merge, on Linux: the check turns red and an issue gets a row, and nothing is taken back. If several merges are checked together, one approved pull request lets the growth of all pass. The limit that a chapter must fit into one reading needs no base.

**Skills are checked on separate machines.** One kind of job holds the key, reviews with a Python that has only the dependencies, and never imports downloaded code. The other installs and imports that code and never sees the key. The server that played the author is ended before a skill is switched on, though the test process still holds the key, and only results without secrets are uploaded (DEVELOPMENT "Pytest marker lanes").

The browser tests, and some others with a real server, run a copy of the candidate **with its uncommitted edits** (`tests/candidate_checkout.py`, DEVELOPMENT "Safe local verification and dirty browser candidates").

**Tool descriptions and providers.** A static check puts every built-in tool through JSON Schema and the subset that all providers accept, and checks that no name gets lost. Tools of skills and MCP servers, which differ between installations, are not in it. `integration-test` sends each route the tools fitted to it and asks for one call of `delegate_start`, which nobody executes. The provider and the model that were asked must answer, with exactly the required arguments and the number of tokens used; a streamed answer that came whole but brought no count at all is only a warning, except at OpenAI itself. A spent quota, 429, 5xx, a lost stream and a timeout count as not decided; an error about the contract, the login, the model, the tools or the reasoning is red (DEVELOPMENT "Provider Independence").

**A hanging test** is sampled by `tests/stack_samples.py` from inside Python, because the native watchdog could crash the process; so a hang in native code that keeps the interpreter's lock is not sampled.

**The engine.** `claudexor-platform-gate.yml` checks it on Linux, macOS and Windows without credentials:

- a made-up task that costs nothing (`scripts/claudexor_platform_smoke.py`);
- that the code of production, `ensure_cli_command()`, installs the pinned Node and npm without any tools on the computer (`scripts/claudexor_toolchain_smoke.py`);
- that work on the pinned engine can go on after a cancel and after the engine was killed, and is refused once the project was retired (`scripts/claudexor_lifecycle_smoke.py`; it proves nothing about sessions of vendors or their child processes);
- that after a Quit nothing keeps the engine's data folder or the project's folder in use (`scripts/claudexor_quit_witness.py`; `quit_witness_base` replays it on an older version).

On Windows it also installs the vendor's Codex through the maintenance service that Settings uses, and compares the version in the receipt, in a direct start and in the engine's doctor, without a login or a task.

Its paid part, `live`, uses API keys and the script of the made-up task to let a real coding agent edit one file. A push to `ouroboros-stable` or of a `v*` tag and the call after a release always run it; a run of this workflow by hand does so only with `run_live_lane` on, as it is by default, on whatever branch or tag. Subscriptions are not tried in CI at all.

For a `v*` tag the whole check comes in two parts: its push runs Linux and Windows, and the run of `ci.yml` that publishes the release, pushed or started by hand, calls this workflow for macOS afterwards. A release waits for neither.

**Other workflows:**

- `context-gate.yml` checks whether my context still fits the windows of models: `scripts/context_gate.py` runs its tests without keys, and `scripts/nano_reference_capacity.py` measures the smallest mode with inputs fixed by their hashes.
- `desktop-window.yml` checks on Windows whether the window fits (§3) and whether the separate window with the requests of a turn opens, compares two requests and switches rooms. Started by hand with `installed_macos_app=true`, it also packages the branch for macOS without a signature, on a machine of GitHub's, and runs the same check of the installed app as a release. That job has no secrets and publishes nothing.
- `dependency-graph.yml` reports the engine named in `ouroboros/claudexor_runtime_pin.json` as something I need at run time, not as a package of Python or Node, and may write only contents.
- `.github/workflows/scorecard.yml` has its actions pinned by commit and may only read, publish security events and prove its identity.

Facts about the project for others are in `CODE_OF_CONDUCT.md`, `CITATION.cff`, `site/paper/index.html` and `docs/benchmarks/evidence.json`; the README decides what is claimed about benchmarks.

### Scripts and folders for building and checking

| File in `scripts/` | What it is for |
|---|---|
| `safe_test.py` | runs a command away from the real data and ends its whole process tree; uses only the standard library |
| `run_tests.py`, `ci_shard_plan.py`, `ci_retry.py` | run the tests, divide them into parts, repeat red ones |
| `post_merge_check.py`, `post_merge_bisect.py`, `post_merge_window.py`, `post_merge_routing.py` | the check after a merge; its search for the merge that caused a failure, its record of the range and attempt measured, its issues |
| `browser_select.py` | names the browser tests that a change touches |
| `ci_browser_install.py` | installs browsers within a time limit for `ui-browser.yml`, `ui-browser-push.yml`, `change-check.yml`, `docker-ui-smoke` and `e2e-live` |
| `run_external_review.py`, `contributor_review_evidence.py`, `contributor_session_evidence.py` | ask for a review of the staged change, or with `--contributor` of a branch; build its packet and judgment, and the receipts of its sessions; before the receipts are taken, release the registrations its own panel created (§6.9 "Ending a run") |
| `run_plan_review.py` | asks the council of `plan_task` about a plan in a data folder of its own |
| `validate_scope_receipt.py` | checks the record of a review's scope |
| `fetch_claudexor_runtime.py`, `download_node_standalone.py`, `download_git_standalone.py` | fetch the engine and Node by `ouroboros/claudexor_runtime_pin.json`, and Git by `scripts/git_standalone_pin.json` |
| `macos_release_smoke.py`, `macos_release_checks.py` | try the installed Mac app (**Build scripts** below): the first decides whether this computer may be used and writes the report, the second holds the checks |
| `release_proof_macos.py` | names what a release must prove about its Mac app, for `release_proof.py` and `promote_stable.py` |
| `cleanup_test_pollution.py` | removes leftovers of tests; it first shows what it would delete |

`site/` holds the website: `site/scripts/sync-assets.mjs` copies its pictures from `assets/`, and its build writes the pages into `docs/`. `skills/` holds the built-in skills and their list `skills/builtin.json`. `packaging/` holds the command-line launchers (`cli/`), the source of the Mac entry (`macos/`, below), the recipe for Docker (`docker/compose.yaml`, DEPLOYMENT), the start program of the AppImage (`appimage/`), the systemd unit that a person may install (`systemd/`, §1), the installer for Windows with its pin (`windows/ouroboros.iss`, `inno_setup_pin.json`) and the licence of the bundled Git (`git-standalone/COPYING`).

### System E2E suite (`tests/system_e2e/`)

Each scenario starts the real `server.py` in a data folder of its own, and `KeylessIsolatedServer` takes every provider key and proxy out of its environment. A scenario waits for saved events. To act in the middle of a model call it lets a `ModelGate` hold the call until the test lets it go; after three minutes the held call fails. Success is never concluded from a pause, an HTTP 200 or an exit code alone, because an answer can come before the fact is saved. `ArtifactOracle` reads the saved facts: the store of tasks, the saved dialogue, `logs/*.jsonl` and `state/*`. Two scenarios do wait a fixed time, to show that something does not happen.

The models answer from the same computer. `ScriptedStubModel` follows a script and recognizes reviews by phrases of their prompts; an ordinary test compares these phrases with the source. `ReplayModel` gives each call the answer prepared for this task, model and attempt; a missing or left-over answer is an error. `keyless_review_catalog` sets three reviewers on this local model in `OUROBOROS_SUBAGENTS`, so that one wave tries a reviewer with a packet and one that reads by itself. `FakeClaudexorDaemon` imitates the part of the engine that the scenarios need, records every request and answers 404 to the rest; ordinary tests hold that part against the real client (`gateways/claudexor.py`).

`SCENARIOS` in `harness.py` and the test functions `test_s<N>_*` must name the same scenarios. S41 follows the author of a skill through its review. S43 puts a server under many tasks and turns at once, and on a second server kills the workers and watches the recovery (`test_stand_server.py`).

The marker `integration` keeps the scenarios out of the local default run and of the ordinary runs in CI. The job `system-e2e-mock` starts them with `OUROBOROS_E2E_DEEP=mock pytest tests/system_e2e/ -o addopts=""`, and those of cancellation with `OUROBOROS_E2E_CANCEL=mock pytest tests/test_e2e_cancellation_scenarios.py -o addopts=""`. The first command runs S43 in a small form, `OUROBOROS_E2E_DEEP=stand_full` in full. S39 is skipped without `OUROBOROS_E2E_DEEP=container` and a Docker daemon chosen for it in `OUROBOROS_CONTAINER_DOCKER_CONTEXT` or `OUROBOROS_CONTAINER_DOCKER_HOST` (`test_managed_container.py`). The live stand, which costs money, is a tool for people ([devtools/e2e_live](../../devtools/e2e_live/README.md)).

### Build scripts

The Python wheel (hatchling, `pyproject.toml` `[tool.hatch.build]`) carries one body, `_ouroboros_body`, with a checkout's layout, because the server reads its Constitution, prompts, books and skills beside its code and generic top-level names (`web`, `supervisor`, `server`) must not land in site-packages. Folders are selected there; `packaging/wheel/build_hook.py` adds the root files and the relative path file to the installed wheel alone, so an editable install stays the checkout. The image also builds this wheel and still serves `/app`.

| Package | What builds and checks it |
|---|---|
| macOS `.dmg` | `build.sh`, tried by `scripts/macos_release_smoke.py` |
| Linux `.AppImage`, `.tar.gz` | `build_linux.sh`, which calls `scripts/build_appimage.sh` |
| Linux `.deb`, `.rpm`, `.red80.rpm` | `scripts/build_linux_packages.sh`, tried by `scripts/smoke_linux_packages.sh`; for RED OS with `scripts/ci_redos_image.py` and `scripts/redos-ubi8.pin`, where the vendor's certificate is trusted only for its own registry |
| Windows `.zip` | `build_windows.ps1`, `scripts/pack_windows_archive.ps1` |
| Windows Setup `.exe` | `scripts/download_inno_setup.ps1`, `scripts/pack_windows_setup.ps1`, tried by `scripts/smoke_windows_setup.ps1` |
| Windows signatures | `scripts/sign_windows_release.ps1` with `windows_signing_catalog.json`, checked by `scripts/verify_windows_signature.ps1` |
| The seed in every package | `scripts/build_repo_bundle.py` writes `repo.bundle` and `repo_bundle_manifest.json`, which `launcher.py` checks (§2). It needs a clean checkout whose `HEAD` carries the annotated tag of `VERSION` and refuses the marker of a development version, so no package can be built between releases. |
| Android pair | `scripts/build_android_release.py` |

**The order of a release** is told in CONTRIBUTING.md, "Maintainer Boundary", all but step 1:

1. `ci.yml` is run by hand with `scope=release` on the tip of `ouroboros`. Before my human or I set the tag, each required job and provider is looked at one by one, since a green total could hide a skipped one.
2. The commit of the release gives `VERSION` a plain number, writes its row in the README and makes the annotated tag `vX.Y.Z`. `ouroboros` is pushed before the tag, because CI records the branch that contains the tag.
3. The tag starts `ci.yml`, whose job `release` publishes when every job in `RELEASE_GATES` is green.
4. Right after the commit of the release, without waiting for the publication, `ouroboros` gets the marker of the next development version, `X.Y.Z-alpha.0`.
5. A maintainer runs `scripts/promote_stable.py` (**From a release to Stable** below).

**Linux.** `scripts/bundle_linux_gtk.py` packs the window library too, as `OUROBOROS_BUNDLE_LINUX_GTK` decides: `auto` packs it only when the build runs on Ubuntu 22.04 for x86_64, `0` never does, and `1` demands it, as a release does. The start program `Ouroboros` starts `Ouroboros.bin` with the environment the packed libraries need; `desktop_media.py` restores the ordinary one for the server, its tools and the computer's programs that I open. `scripts/capture_linux_sources.py` collects the sources of the packed library (`packaging/appimage/README.md`). The tool and the runtime that make the AppImage are pinned by hash.

The AppImage, the tarball and the system packages are all made from `dist/Ouroboros/`, each with its own list of contents (CycloneDX) and its own trial. `.deb` and `.rpm` install to `/opt/ouroboros` and add a menu entry, the command `ouroboros` and a systemd unit that stays off until a person switches it on. Installing on Ubuntu 22.04 and Fedora 42 must succeed for a release; Astra and RED OS only inform, since a vendor's registry may be down (`README.md`, Packaged Linux; DEVELOPMENT §14).

**What a package carries.** Before signing, a desktop build puts the pinned Node in place of the one that Playwright brings, with its `LICENSE.node` beside it, on macOS in the copy of Playwright's folder under Resources, because Frameworks may hold only code. The Docker image does the same, and so does Android when the phone is prepared. Desktop packages also carry ripgrep and Betterleaks, the scanner for secrets; a checkout from source installs Betterleaks on request, and publishing a skill never downloads it (§6.5). DMG, AppImage, tarball and Windows packages have a Git in `git-standalone/` for computers without a working one: `dugite-native` for macOS and Linux (arm64 and x64), `MinGit` with Schannel for Windows (x64). `.deb`, `.rpm` and Android use the Git of the system.

The Python in the package and every later update install their libraries from `requirements-runtime.lock` of their own version; `requirements.txt` only points an older updater, which asks for that name, to it. Both the Python that builds the app and the one inside it have the libraries of the desktop, because launcher code that runs from the checkout (§2) cannot import what is frozen into the app. The trials of the DMG, the tarball and the ZIP import them in the bundled Python started by itself (`-I -B`), the trial of the DMG also through the entry `ouroboros-shell`. Only on Linux does the launcher fall back to a browser when there is no display or window library (DEVELOPMENT "Release proof capsule").

**A signed app** breaks when a file in it changes, so its bytecode is compiled beforehand in a form that Python neither checks against the sources nor writes anew, and caches go elsewhere (§1). On macOS `build.sh` works in this order:

1. It removes the tests of pyobjc and debug symbols from the Python that will be packed, because macOS rejects an app with such symbols.
2. It compiles `packaging/macos/ouroboros_shell.c`, the entry that lets newer launcher code run under the identity of the app, and links it to `Frameworks/python-standalone/lib`. PyInstaller runs only after that, because it removes headers that the compiling needs.
3. It signs the app with everything in it. That overwrites the signing identifier of the entry, so it signs `Contents/MacOS/ouroboros-shell` once more as `com.ouroboros.agent`, seals the app and checks it strictly.

Prereleases for macOS are not signed, and Windows is signed only when a tag is pushed or that run is repeated. Only the steps that need the secrets for signing get them, on the Mac the whole build step, because `build.sh` signs and notarizes there. The steps that write lists of contents or attestations never see them.

**A proof** belongs to the final file, not to the folder it was made from. CI unpacks the finished DMG, AppImage, tarball and ZIP, runs the command line there, starts the engine from the bundled files with its Node, runs a made-up task, stops the engine by its measured identity and tries Betterleaks. For a signed release it also checks the notarization ticket on the DMG and on the copied app.

**The installed Mac app** is tried next, on the Mac that built it. `scripts/macos_release_smoke.py` copies the app taken from the DMG into an empty folder, starts it without its window (`--no-ui`) and checks the installation with the certificates of its Python, the page and a reply in the chat, a Stop that also ends the running command, the installing of a skill, Panic on the launcher that the DMG ships and the next start with its chat, and last an update to another commit, whose launcher takes over, and a second start there. The model, the skill and the update are served on that Mac, so no service outside decides the result. It therefore says nothing about the window, the first setup, a provider, GitHub, the Hub or the download of packages. Then it runs, on the code of the tag, the three tests of a Stop that comes while a review is being restarted, because no press in the app can hit that moment. `scripts/release_proof_macos.py` ties these seven results to the commit, the tag and the hash of the DMG. If one is missing, failed or skipped, nothing is published. `release-evidence.json` carries them from its schema 7 on.

Windows Setup has a trial of its own: the installed files must equal those of the ZIP, a busy or foreign installation must be refused, the entry in the Start menu must carry the app's identity for Windows (`AppUserModelID`), and my human's data must survive the uninstall. An official Setup must be signed, and an official build that is not set up to sign is refused; only a fork without a certificate may build it unsigned. `scripts/release_proof.py` performs none of these trials: it writes a receipt for what a job has done and later checks receipts, lists and hashes against each other.

**The job `release`** publishes only with eight desktop packages, the pinned sources of Git and the matching sources for Linux. It checks every hash, records the result of each job it waited for and looks once more whether the remote tag is still the same. Android joins as a pair, the APK and the archive that prepares the phone. `scripts/build_android_release.py` ties the source archive, the seed and the APK signed by the publisher to the commit of the tag and checks package, version and certificate; other steps of CI write the list of contents and the attestation. If any step for Android fails, is cancelled or skipped, both its files are left out and the desktop release goes on. That Android compiles proves nothing about root, start-up, hardware or behaviour on a real phone.

**Names and links.** The proof, the README and the pages for installing take the names of the packages from `ouroboros/tools/release_sync.py::RELEASE_ASSET_TEMPLATES`. A new version changes only the marked links (`data-release-download`), the README's link references (`[download-...]`) and the Windows instructions, always to `/releases/download/v{VERSION}/...`, never to `/releases/latest/download/...`, which passes over prereleases. The marker of a development version (BIBLE P9) changes no link and gets no tag and no row in the history. The notes of a release link only files whose proof was accepted, and say that the APK alone is not the whole program.

**From a release to Stable.** The README shown first, the website (`main:/docs`) and the Homebrew tap belong to `main`. A person moves them with `scripts/promote_stable.py` after the desktop packages are published, without waiting for the macOS checks that follow; until then they show the former release. Without `--push` it only prints what it would do. It refuses until `ouroboros` contains the tagged commit, already carries the marker of a higher development version, and still links to this release or a newer one. It also refuses a prerelease, a release whose DMG is not proven as notarized, one whose evidence, from schema 7 on, does not show all seven checks of the Mac app as passed, one older than the release on `main`, and an `ouroboros-stable` that cannot be moved forward to the tag. Evidence of an earlier schema is read by the rules it was written under. In one push it moves `ouroboros-stable` forward to the tag and adds to `main` the tree of the tag with `Casks/ouroboros.rb`. A tag not yet in the history of `main` is joined to it, so that Stable and the mirrors can find it.

The build of the website (`pnpm --dir site build`) copies `site/public/mcp-client.json` into `docs/`. Its public address is the name under which the desktop app signs in to MCP servers (§6.5). A tag older than v7.14.4 does not contain it: after promoting one, look at what the address really returns.

### Docker

The image serves the web interface on `0.0.0.0` without a window; DEPLOYMENT tells who can reach it and with which password. Built with `--target managed`, it runs the launcher instead, with a released seed and with the checkout and the Python environment on volumes (`--runtime-venv`, §2). `.dockerignore` keeps secrets and local state out of `COPY . .` and leaves in `.git`, because I need my own history, and the sources and `tests/`, because CI runs the tests from the image.

`Dockerfile` decides the layout and puts the browsers into `/ms-playwright` (`PLAYWRIGHT_BROWSERS_PATH`). It does not set `UV_PROJECT_ENVIRONMENT`, because `uv sync` in somebody's folder would then rewrite the environment I run in. The job `docker-ui-smoke` opens the web interface of a running container, checks the public settings it serves, and then uses the browsers inside the image as root: Chromium must refuse, must start once `OUROBOROS_CHROMIUM_SANDBOX=off` is set, and WebKit must work. `docker-portable-test` only checks that the pinned Chromium is in the image and that its paths are short. No job tries the health check of the recipe or extra certificates; DEPLOYMENT describes them.
