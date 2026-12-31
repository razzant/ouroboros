# 8. Git Branching, CI, and Build

I look here for my branch and its copies, the feeds of my updates, the locked versions of my libraries, what each check on GitHub may be trusted with, and how a release is built and proved for desktop and Android. Before I change any of these I read this and [DEVELOPMENT §14](../development/14-build-and-ci.md).

### Branches and copies

My body runs on the local branch `ouroboros`, and I change it in a copy (§6.4). The remote `managed` brings official updates; `origin` is my human's own copy of the code, if they chose one. A contribution is a pull request into `ouroboros` and changes no version.

**`ouroboros-stable` names two branches.** The official one is what the feed QA follows. My local one is my recovery point. It moves with `promote_to_stable`, as a rule after a start that proved itself (§2), and when my human presses Save recovery point, which tests nothing and replaces the last version proved to start.

**My own commits are pushed automatically** only to the personal copy, never to an address that updates come from. The token saved in the app is used only for GitHub itself. `ouroboros.codeCopyPush=false` in the checkout's Git configuration keeps the code local: no automatic push or promotion sends anything. An adopted change of my body is pushed at once only if all ordinary tests had run and the change made none red; otherwise the next ordinary push takes it along.

Code: `supervisor/git_ops_reset.py` (recovery point), `repo_remotes.py`.

### Update feeds and the checkout

Stable is the highest release with a plain tag like `v7.14.0` that both `main` and `ouroboros-stable` contain. QA is the tip of `ouroboros-stable`, Development the tip of `ouroboros`. They are read from the repository this installation was set up with, the official one or a fork.

An update, a restart, a promotion and a Restore first prove which checkout they are in, because Git also answers from inside somebody else's repository.

**An Update** my human asks for fetches, checks, saves unsaved edits and applies, and goes back if something fails; the official version must have a `BIBLE.md` with content. **Restore** keeps the old HEAD on a branch (`rollback-keep-…`), saves a copy of unsaved edits and never pushes. The personal copy therefore stays newer and refuses the next ordinary push. That protects its commits, so nobody should force it.

Code: `update_channels.py` (feeds), `supervisor/update_source.py` (fetching). Applying an update: §2, DEVELOPMENT §7.

### Colab

The notebook proves where the checkout lies before it changes an old installation. If the checkout's record names another place, it is a copy, and the cell refuses to touch it.

The started server, not the notebook, carries out a pending update or change of version. Nobody deletes `state/switch_intent.json` on Drive by hand, because it can be the only record of the choice.

**Two rules keep private code private:** no version may create a fork only because a token is there, and none may push code marked as local merely because it finds an `origin`. Old versions do not know them. So if there is a token without a chosen copy, or an `origin` beside code marked as local, the notebook reads every commit this start could run. If one does not know the rule that matters here, the cell stops until my human confirms a copy. A Restore that a running old server makes later is outside this check.

After an update, the second start that fails its import or supervisor check as a rule takes the update back.

Code: `colab_bootstrap.py`, `server.py`.

### CI topology

PR tests run only on matching paths. No check holds up a merge (DEVELOPMENT §14).

| Event | What runs |
|---|---|
| Pull request into `ouroboros` | `context-gate.yml` and `linux-command-memory.yml` (both on any base), `claudexor-platform-gate.yml` |
| PR closed or merged | `cancel-closed-context-gate.yml` and `cancel-closed-platform-gate.yml` request cancellation by PR number on any base, even after a full revert or a change of base |
| Push to `ouroboros` | `post-merge.yml` plus, on matching paths, `claudexor-platform-gate.yml`, `dependency-graph.yml` and, in the official repository, both jobs of `context-gate.yml` |
| Push to `ouroboros-stable` | `claudexor-platform-gate.yml` when its files changed |
| Push to `main` | `scorecard.yml`, `sync-legacy-mirrors.yml`; `dependency-graph.yml` when its files changed |
| Tag `v*` | `ci.yml` with builds and release, `claudexor-platform-gate.yml`, `desktop-window.yml` |
| By hand | `change-check.yml` for a change before its merge; `ci.yml` with `scope=tests` or `scope=release`; `ui-browser-push.yml`; `provider-canary-push.yml`; `linux-appimage-native.yml`; the others except `scorecard.yml` and both cancellations |
| Schedule | `scorecard.yml` weekly, `downloads-badge.yml` daily |

Each `closed` event GitHub delivers adds two skipped checks without a runner, even if neither gate started. Their distinct names keep earlier failures visible. Read the original check's conclusion to see whether GitHub cancelled it.

For `context-gate.yml`, first attempts of matching pushes share one running and one pending slot. The next matching push replaces only the pending run. Push reruns and manual requests have a separate group per run.

Facts about the project for others stand in `CODE_OF_CONDUCT.md`, `CITATION.cff`, `site/paper/index.html` and `docs/benchmarks/evidence.json`; the README decides what is claimed about benchmarks.

**Who sees a secret.** Whatever holds a stored secret runs only on tags, by hand, or on a push to `ouroboros-stable` or `main`, so none sees a stranger's pull request. A job that reviews skills with a key never imports downloaded code, and the job that runs this code has no key.

**The jobs of `ci.yml`** run on a `v*` tag unless their row says otherwise. By hand, `scope=release` starts the ones marked `tests` too. A release waits for everything in `RELEASE_GATES` (`scripts/release_proof.py`), and no tag excuses a failed job. After the push of a tag the builds start beside the tests, so the paid Windows signing is spent even when a test is red. A run by hand on the tag signs nothing for Windows, so the official repository publishes nothing from it.

| Job | What it checks | By hand | A release waits |
|---|---|---|---|
| `lint` | undefined names, ESLint, the website | `tests` | yes |
| `shard-plan` → `full-test-runs`, `journal-persist` → `full-test` | the ordinary tests | `tests` | yes |
| `test-verdict` | lists failed, repeated and never run tests and stays green; the release refuses on a failed or never run one | `tests` | yes |
| `quick-test` | the ordinary tests as an older installation runs them; Node tests | `release` | yes |
| `system-e2e-mock` | the scenarios below but the one in Docker | `release` | yes |
| `ui-smoke` (`ui-browser.yml`) | the interface in browsers | `release` | yes |
| `docker-ui-smoke`, `docker-portable-test` | the Docker image | `release` | yes |
| `skill-smoke`, `marker-guards` | real skills; that no marked group of tests is empty | `release` | yes |
| `integration-test`, `integration-optional` (`provider-canary.yml`) | paid calls to real providers | `release` | for the first |
| `release-preflight`, `build`, `windows-sign`, `windows-proof` | the tag against `VERSION`, the builds, the installed Mac app, Windows | only on a tag | yes |
| `android-test`, `android-emulator-smoke` | the Android app, its start on an emulator | `release`, the second only if the last commit changed `android/`, or on a tag | only the Android files |
| `benchmark-methodology`, `ci-durations`, `vendor-package-smoke` | benchmark rules; test times; Astra and RED OS | `release`; the third only on a tag | no |
| `sqlite-floor`, `betterleaks-platform-smoke` | the oldest SQLite; the scanner for secrets | `release`; a pushed tag does not start them | no |
| `e2e-live` | one scenario with a real model, budget `$30`; green without its key, which proves nothing | `release` with `e2e_live`; a pushed tag does not start it | no |
| `macos-full-test-runs`, `macos-journal-persist` → `macos-full-test` → `macos-verdict`; `macos-skill-smoke`, `macos-claudexor-platform-gate` | the macOS part of a release | after `release` published: the engine always, the others for a pushed tag | no |

**Red tests.** `ci_retry.py` repeats a failed test once. Its job passes only when every test has run and each failed one passed on its second run (FLAKY) or is a failure my human has accepted (ACCEPTED).

**macOS after publication.** Machines for macOS can be missing for hours, so my human decided that a release waits for only one job on a Mac, `build`. For a pushed tag the other macOS checks start after `release` has published; a run by hand with `scope=release` takes all systems at once. So a macOS fault can reach people first, and the next version repairs it. To repeat such a job, re-run that job alone: "Re-run failed jobs" can run them all again, the paid engine check too.

**After a merge** `post-merge.yml` runs affected tests on Linux and Windows, searches for the breaking merge and tracks `post-merge-red` issues without rollback. When Windows defers a full run, rechecks share a 225 s start budget, unfiled failures first, then listed failures by omitted module. Linux also checks cost and size. Growth of a task's first request or, as a rule, of my other prompts fails only here unless one merge has the owner's `book-growth` label for the batch (DEVELOPMENT §2). Lists of code over hard size limits may only shrink (`size_ratchet`, DEVELOPMENT §3).

**The engine.** `claudexor-platform-gate.yml` tries the pinned engine on three systems without credentials. Its paid part `live` lets a real coding agent edit one file: always when the workflow runs for a push to `ouroboros-stable`, a `v*` tag or a release, and by hand unless `run_live_lane` is off. A release waits for none of it.

Code: `.github/workflows/`; `scripts/run_tests.py`; `tests/test_cost_contract.py`, `tests/test_repo_health_smoke.py`, `tests/candidate_checkout.py` (copies uncommitted edits), `tests/stack_samples.py` (hangs); `scripts/claudexor_platform_smoke.py`, `scripts/claudexor_toolchain_smoke.py`, `scripts/claudexor_lifecycle_smoke.py`, `scripts/claudexor_quit_witness.py`; `scripts/context_gate.py`, `scripts/nano_reference_capacity.py` (whether my context fits).

### Scripts and folders for building and checking

| File in `scripts/` | What it is for |
|---|---|
| `safe_test.py` | runs a command with its own data folders, in no sandbox, and ends its process tree |
| `run_tests.py`, `ci_shard_plan.py`, `ci_retry.py` | run, divide and repeat tests |
| `post_merge_check.py`, `post_merge_bisect.py`, `post_merge_window.py`, `post_merge_routing.py` | the check after a merge, its search, range and issues |
| `browser_select.py`, `ci_browser_install.py` | browser tests a change touches; browsers for CI |
| `run_external_review.py`, `contributor_review_evidence.py`, `contributor_session_evidence.py` | a review of the staged change or of a contributor's branch |
| `run_plan_review.py`, `validate_scope_receipt.py` | a council on a plan; the record of a review's scope |
| `fetch_claudexor_runtime.py`, `download_node_standalone.py`, `download_git_standalone.py` | fetch the engine and Node (`ouroboros/claudexor_runtime_pin.json`) and Git (`scripts/git_standalone_pin.json`) |
| `macos_release_smoke.py`, `macos_release_checks.py`, `release_proof_macos.py` | try the installed Mac app; what a release must prove about it |
| `cleanup_test_pollution.py` | shows leftovers of tests; `--apply` deletes them |

`site/` holds the website (`site/scripts/sync-assets.mjs`), `skills/` the built-in skills (`skills/builtin.json`), `packaging/` launchers and recipes, such as `inno_setup_pin.json`.

### System E2E suite (`tests/system_e2e/`)

Each scenario starts the real `server.py` in a data folder of its own, without provider keys; scripted models on the same computer answer. Success is read from the saved facts, never from a pause, an HTTP 200 or an exit code alone, because an answer can come before the fact is saved. The live stand (`devtools/e2e_live`) costs money.

Code: `harness.py` (`SCENARIOS`), `test_stand_server.py`, `test_managed_container.py`.

### Build scripts

| Package | What builds and checks it |
|---|---|
| Python wheel | `pyproject.toml`, `packaging/wheel/build_hook.py` |
| macOS `.dmg` | `build.sh`, tried by `scripts/macos_release_smoke.py` |
| Linux `.AppImage`, `.tar.gz` | `build_linux.sh`, `scripts/build_appimage.sh`, `scripts/bundle_linux_gtk.py`, `scripts/capture_linux_sources.py` |
| Linux `.deb`, `.rpm`, `.red80.rpm` | `scripts/build_linux_packages.sh`, `scripts/smoke_linux_packages.sh`, `scripts/ci_redos_image.py` |
| Windows `.zip`, Setup `.exe` | `build_windows.ps1`, `scripts/pack_windows_archive.ps1`, `scripts/download_inno_setup.ps1`, `scripts/pack_windows_setup.ps1`, `scripts/smoke_windows_setup.ps1` |
| Windows signatures | `scripts/sign_windows_release.ps1`, `windows_signing_catalog.json`, `scripts/verify_windows_signature.ps1` |
| Seed (my code) in every package | `scripts/build_repo_bundle.py` writes `repo.bundle` and `repo_bundle_manifest.json`, which `launcher.py` checks (§2); needs a clean checkout at the annotated tag of `VERSION`; the wheel has none |
| Android pair | `scripts/build_android_release.py` |

**The order of a release** (CONTRIBUTING.md, "Maintainer Boundary"):

1. `ci.yml` runs by hand with `scope=release` on the tip of `ouroboros`. Look at each required job and provider: a green total can hide a skipped one.
2. The commit of the release sets `VERSION`, and `ouroboros` is pushed before the tag `vX.Y.Z`, because CI records the branch that contains the tag.
3. The tag starts `ci.yml`, whose job `release` publishes only when every job in `RELEASE_GATES` is green.
4. `ouroboros` gets the marker of the next development version at once.
5. After the publication a maintainer runs `scripts/promote_stable.py promote vX.Y.Z --remote <official> --push`, which moves `ouroboros-stable` and `main` (README, website, Homebrew).

**What a package carries.** Libraries come from its own `requirements-runtime.lock`, the desktop launcher's from `uv.lock`; the wheel follows `pyproject.toml`. Desktop packages bring the pinned Node, ripgrep and Betterleaks; all but `.deb` and `.rpm` also bring a Git. Prereleases for macOS are not signed. Only the steps that need the signing secrets get them.

**A proof** belongs to the finished package, which CI unpacks and runs; the signed Android app is only checked. The installed Mac app is tried with a chat, a Stop, a skill, Panic and an update; if one result is missing, failed or skipped, nothing is published. That proves nothing about the window, the first setup or a real provider. If an Android step fails, the release goes on without its files.

Code: `scripts/release_proof.py`, `scripts/release_proof_macos.py`, `tools/release_sync.py` (names of packages), `desktop_media.py`, `requirements.txt` (for older updaters), `site/public/mcp-client.json` (§6.5).

### Docker

The image serves the web interface on `0.0.0.0` without a window; DEPLOYMENT tells who can reach it and with which password. Built with `--target managed`, it runs the launcher with a released seed and keeps the checkout and the Python environment on the volumes you mount. `.dockerignore` keeps secrets and local state out and leaves `.git` in, with any token saved there, because I need my own history. `UV_PROJECT_ENVIRONMENT` is not set, because `uv sync` in somebody's folder would then rewrite the environment I run in.

Code: `Dockerfile`, `packaging/docker/compose.yaml`.
