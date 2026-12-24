# Build & CI

The commit gate stays reproducible and candidate-independent; ARCHITECTURE §8 owns the job graph, triggers and release chain.

### Python dependency locks

`pyproject.toml` + `uv.lock` are sole dependency authority; `requirements-runtime.lock` is the generated runtime projection, `requirements.txt` a static `-r requirements-runtime.lock` pointer (`tests/test_packaging_sync.py`; ARCHITECTURE §8 "Build scripts"). Dependency edits update metadata, run `uv lock`, regenerate `requirements-runtime.lock` via the README command and keep CI's clean-diff green; pinned `tool.uv.required-version` and digest-pinned `setup-uv` keep resolver updates deliberate. Docs may pair checkout-free `uv tool install` with a full commit SHA, never claiming locked deps, a release-artifact install or a dev environment.

### Pytest marker lanes

Default local pytest excludes seven costly/environment-dependent lanes in `pyproject.toml` `addopts` (mirrored by `LANE_EXCLUSION_EXPR`); CI opts in (ARCHITECTURE §8 "CI topology"):

- `integration`: live provider checks; split manual/tag jobs by `credential_required`, never waive mixed exits, require `provider_release_floor.py` canaries before official tags. Keyless `tests/system_e2e/` lanes: ARCHITECTURE §8.
- `browser` / `ui_browser` / `ui_browser_docker`: Playwright (agent browser / host UI / `ouroboros-web:test`); marker owns collection. Opted-in public config smoke requires daemon and image; older smoke can skip. Strict `PageErrors` (`tests/ui_console_errors.py`) unless declared; `portable_detail`: build/portable checks; manual/tag `ui-smoke`: full `ui_browser` (see below). No paid keys.
- `skill_smoke` (`tests/test_skill_smoke_official.py`): pinned official catalog on three OSes with real network/pip—investigate RED, never skip. Only Ubuntu review legs hold keys (missing fails); one author task uses `skill_review` without payload edits (at most two paid cycles including infra, a second only for a grounded rebuttal or settled verdictless review), keep pending RED, accept only persisted independent PASS and reap the key-bearing tree before enable.
- `size_ratchet`: live-repo size gates and sole blocking repo-size surface (rules: "Module Size & Complexity"; base fallback and fail-closed rule: ARCHITECTURE §8).

Never combine `skill_smoke` or `size_ratchet` with `serial` (`and not <lane>` markexprs enforce the barrier; single-lane assignment keeps placement unambiguous). New opt-in lanes register in `pyproject.toml`, add a collect-only zero-test CI guard and keep default `addopts` free of network/Docker.

### Retiring and merging tests

Per test module/class: invariant, who can break it on a supported install, visible effect, home, cost vs protection. Verdicts: `keep`, `extend <home>`, `rewrite onto <seam>`, `merge into <home>` (name survivor; check gate selection on covered module changes; run transfers before removal; one falsifying negative per failure mode), `delete: obsolete (<what ended it>)`, `delete: review owns (<item>)`. Retire classes via re-runnable `devtools/test_census.py` rules + independent sample reads; rule and manifest in PR evidence, never in-tree ledgers. Never trim or delete current-cycle post-merge-red, `FLAKY` or `ACCEPTED` tests; folds keep every case and real process. Never move real-child tests to in-process doubles. Review: CHECKLISTS Body 11(d).

### Parallel CI and the `serial` marker

CI (`run_tests.py --lane-pass`, wrapped by `ci_retry.py`) and commit gate share exclusions and flags. xdist groups named resources longest-first by duration; only `serial("exclusive")` uses the one-process pass. Both enforce a 300 s timeout (POSIX fails the test, Windows stops its worker); empty passes are green (`DEFAULT_PASS_EMPTY`). CI passes paths or retry `@file` plus reporting/shard options, never pytest policy flags. An xdist worker keeps every module and test of its pass, so in one pass the whole suite outgrew a 16 GB computer. The gate's whole suite and a `--selected` run go in as few parts, one after another, as the admitted memory asks for (`parallel`, `parallel-2`, …; `preflight_inventory.parts`); a computer that holds the suite runs one. The parts hold every test of that pass once, failed tests in one hide no other part, and the gate's proof and receipt still name one `parallel` pass (`lanes.parallel_parts` counts the parts); the post-merge check owes each part. `tests/default_lane.py` packs whole files by duration, else count. Shard 1's collect-only manifests are independent witnesses; benchmarks use `pyproject.toml` addopts without serial split.

- `@pytest.mark.serial("<resource>")` names the unisolatable host resource (fixed port, real daemon, unrestorable process global), never an owned child, private root or port 0; bare `serial` fails collection, unlabelled sharers fail workers under `--max-worker-restart=0`, and slow tests are sped up or split instead.
- All other tests stay parallel-safe via `tmp_path`, `monkeypatch.setenv`/`delenv`/`setattr`, no order assumptions and fixture-restored globals (`tests/conftest.py::_isolate_workspace_executor_globals`).

### Test design

Start real processes only for process-boundary claims (signals, exit/teardown order, exec env/flags, stdio encoding, cross-process locks, sockets/pipes, containment/reaping, external binaries), keeping one real-process witness per distinct boundary claim at each entry point and running other cases in-process (`main(argv)`, `runpy.run_path(..., run_name="__main__")`) or via public seams without patching internals. Build one immutable template per world per run (per process without a shared owner root) and clone it privately for each test (`tests/_worlds.py`); delete test folders once processes end.

### The local battery entry point

Context PR checks: `python scripts/context_gate.py`, `python scripts/nano_reference_capacity.py --cache DIR --fetch` (wheels and pins: its docstring). With those assets and wheels already present (absolute paths), run `python -I -S scripts/safe_test.py -- env OUROBOROS_NANO_REFERENCE_ASSETS=DIR PYTHONPATH=WHEELS python -m pytest -p no:cacheprovider -s tests/test_nano_call_memory_capacity.py` for the offline Grok/Gemini opening-wire check; its Qwen memory count is exact, its voice size is a host estimate.

`python scripts/run_tests.py` (`make test`) runs Node and default Python lanes (forwarding pytest args); `--selected [--base REF]` (default `HEAD`) runs the selection below (`preflight_inventory.launch_args` avoids Windows' 32,767-char argv cap); `--extra-test PATH`/`--full-tests` widen with `--test-reason`. Missing Node fails `NOT_RUN`, never green. Workers come from `test_parallelism.SlotLease` (floor 1, waiting only on critical kernel memory pressure; ledger/counting: `ouroboros/test_parallelism.py` docstring). The runner first warms the read-only bytecode prefix (`ouroboros/test_bytecode.py`).

`--evidence-dir DIR` sets per-pass `--ci-evidence-dir` and keeps prior exports/journals (`selection.json` + inventory JSONL for `--selected`); never set via `PYTEST_ADDOPTS` (nested pytest could overwrite).

### Checking a change before its merge

`.github/workflows/change-check.yml` runs a pushed branch's tests in the cloud: those its change affects (or the tests named) on Linux and Windows and, when it touches the interface, its screens in Chromium and WebKit. Start it when the change is worth it, as a rule beside the first review; the merge does not wait. Never add a workflow file for one change.

- Start: `github_write(method="api", route="repos/{owner}/{repo}/actions/workflows/change-check.yml/dispatches", input={"ref": BRANCH, "inputs": {"base": SHA, "tests": "tests/test_a.py tests/test_b.py", "systems": "linux"}})`; every input is optional (`base`: a commit, or a branch, meaning where this one left it; default `ouroboros`). The branch must hold the file.
- Read: `github_read(method="get", kind="run", target=RUN, include=["log"])` (one job: `job_id`). Each job ends its log and summary with two lists, `BROKEN BY THIS CHANGE` and `RED WITHOUT THIS CHANGE TOO`; it is red only for the first, for a red whose origin was not established and for a run that did not finish. "0 broken" speaks of the tests that ran: the last line says how many modules did, and that a test which reaches a changed file only through another module, or reads it as text, is not chosen. Name such tests when you know them.
- A new request for the same branch replaces the running one, so name the tests when a few answer the question. Of a change to a file that escalates to the whole suite it runs the tests that import that file, and says that the suite is left to the check after the merge. A change of the packages in `uv.lock` leaves the start unasked: one set of them is installed.
- Of an interface file that many browser modules name, such as `web/style.css`, `web/modules/chat.js`, `web/app.js` or `web/index.html`, it runs only two sentinel tests and says so; the other screens are in the full lane (`ui-browser-push.yml`, input `diagnostic: full`, hours). Its author decides whether to start that, and the merge does not wait for it either, so a break of a shared style may go unseen until a release (owner's choice, 2026-12-23).

The same answer locally, uncommitted work included: `python scripts/run_tests.py --whose --base REF [TESTS]` (`--screens` for browser tests); the base gets a worktree of its own beside the checkout. It is the commit gate's comparison ("Whose a red test is" below).

### Safe local verification and dirty browser candidates

Use the stdlib launcher (audited helper imports, scrubbed owner config/creds, printed isolated roots) with a dependency-only venv so editable installs never import deleted modules (`scripts/safe_test.py` docstring):

```bash
uv sync --locked --extra browser --group dev --no-install-project
python -I -S scripts/safe_test.py -- .venv/bin/python -m pytest tests/test_test_environment.py
export PLAYWRIGHT_BROWSERS_PATH="$(pwd)/.tmp-data-browsers"
python -I -S scripts/safe_test.py -- .venv/bin/python -m playwright install chromium webkit
OUROBOROS_RUN_UI_SMOKE=1 OUROBOROS_EXPECT_BROWSER_ENGINES=chromium,webkit \
  python -I -S scripts/safe_test.py -- .venv/bin/python -m pytest tests/ -m ui_browser --require-ui-browser
```

`--require-ui-browser` rejects narrow/empty collection, missing engines, unsettled cases and unapproved skips (`tests/browser_lane.py`). `--temp-parent` rejects Git ancestors; custom paths may exceed socket limits. Owners export streams, source and declared diagnostics (not runtime archives) to `SAFE_TEST_EVIDENCE` (`--evidence-dir`, `OUROBOROS_TEST_EVIDENCE_ROOT` or docstring default), then reap and release declared scratch on green or red. Unknown inputs stay. `--keep`, root markers and failed export/teardown keep the root; sub-markers keep their test folder. See `SAFE_TEST_RETAINED`/`RELEASED`, docstring for signals/`--timeout`, ARCHITECTURE §9 for bare or killed runs (no cleanup guarantee).

`OUROBOROS_TEST_MIN_FREE_BYTES` (ASCII decimal bytes; unset/zero: off) checks the scratch and raw-evidence volumes after creating each directory and before source capture or command launch. Directory allocation (`mkdtemp`) can fail earlier without this diagnostic. Invalid input or low/unknown space exits 2; space refusals report the path and required/available bytes and try to remove empty scratch, preserving evidence/debug holds. This check reserves no space and does not cover other output volumes, such as paths selected by `run_tests.py --evidence-dir` or pytest output flags.

Launcher and preflight scrub inherited provider/lane/run controls; only the launcher preserves `OUROBOROS_UI_BROWSER_ENGINE` and `OUROBOROS_PREFLIGHT_REQUIRE_{PLUGINS,NODE}`. Bare pytest keeps CI controls; `OUROBOROS_PYTEST_ACTIVE=1` blocks installs, `MAC_CHROMIUM_TMPDIR` confines Chromium staging.

`tests/candidate_checkout.py` owns byte-faithful dirty capture, refusals and boot proof (`origin_proof=True` binds served static/Python by sentinel/VERSION suffix; installed distributions refuse; docstring); `ui_candidate_checkout` owns one copy/session, `direct_server_with_data` (`owned_process_temp`) isolates data/processes/ports/sockets, and `case_checkout` verifies source/copy and restores overlays after proven teardown.

`scripts/claudexor_lifecycle_smoke.py` and `scripts/claudexor_quit_witness.py --evidence-dir D [--handle-exe H]` (only Quit frees home and project; base `--expect hold`) run a real credential-free engine under `python -I -S scripts/safe_test.py -- <python> <script>`, stopping daemons and removing `cleanup.temp_root` only on clean pass (substituting only fake harnesses, witness stubs and Restart seams).

### Reading CI failure evidence

`tests/ci_evidence.py` and `.github/actions/test-evidence` report producer exits separately from test counts (passing cases never mask nonzero exits; skips/missing creds stay explicit; never upload raw JUnit; diagnostic failures report `diagnostics_incomplete` without changing release eligibility). UI `safe_test` runs upload only `test_evidence.run_diagnostics` under `ci-raw/ui/<producer>` (`ci_retry` rounds in `retry-<k>`). `reconcile-shards` rejects missing/unreadable/red projections, misassignments, duplicates/unexecuted nodes and nonzero sessions using highest attempts (red sessions pass only via their pass's `FLAKY`/`ACCEPTED` `verdict.json`, whose rounds count as executed). Failed proof upload/export fails the attempt; step ceilings fail without cancelling the job; dead xdist workers report `crash` (timeouts come from callback records since thread banners die with stdout); UI shards stop cooperatively on `--session-timeout`.

### Flaky and accepted tests

`scripts/ci_retry.py` retries failed tests once and continues unrun ones (retry pass → `FLAKY`; fail/unrun → red). `ACCEPTED` requires `tests/accepted_failures.json` and an open `not-a-product-bug` issue. New scale shapes must fit post-merge's eight-minute contract (`tests/test_post_merge_workflow.py`).

### The tiered commit and CI gates

`commit_reviewed`: `test_selection.FLOOR_TESTS` (missing/empty blocks), changed tests, direct AST importers, `web/` → `test_*_static.py`, books → `BOOK_WITNESSES`, runtime Python → `VOICE_CENSUS`, authored widening. Node: `NODE_FLOOR_TESTS`, all for changed inputs (floors too), full or post-merge (`node_scope`). Honors `LANE_EXCLUSION_EXPR`, dirty/untracked vs `HEAD` (post-commit `HEAD~1`; catches suite deletions; body candidates: serving fork). `extra_tests` (indirect/dynamic, prompt, skill, cross-language consumers) and `full_tests` (unresolved impact) need `test_reason` through adoption. Runner/selector, `FLOOR_TESTS` files, pytest config/plugins, fixtures, non-version deps, `_CUTOVER` or `tests/` helpers imported by config or no one force full; other shared helpers follow transitive importers (no product fan-out threshold). Records bind tier, candidate/base/policy, reasons and counts; missing/duplicate execution blocks.

Full: non-candidate evolution publication, post-adoption boot push and tag/dispatch CI (Windows post-merge `--defer-full` target). An official update's resolution (forced; owner's choice, 2026-12-23) selects by what this installation has apart from the version it merges, plus one real server start (`BOOT_WITNESS`: what would undo a body that does not start starts with it). No file forces full there, the record names those that would, and `full_tests` still widens. A distant break may show only after the update; the author and the seats are told so. Local adoption also accepts exact serving-`HEAD` selected proof under loaded policy covering reviewed switch delta and declared widening; branch/tag stay withheld. Ordinary serving commits and `promote_to_stable` have no tier gate (later push can publish withheld adoption). New `HEAD` needs new proof; skip/`None` proves nothing. Post-commit failure keeps ordinary commits with warnings, withholds evolution publication and rolls back or holds managed updates at `gate_blocked`. Cyber Pro's author decides: a red managed merge stays with its warning, and an adoption without qualifying evidence says so instead of refusing.

**Whose a red test is** (owner's choice, 2026-12-22; `preflight_lanes.py` asks, `preflight_whose.py` answers). A red lane does not end the run: every lane runs, then each red test runs again alone with the change, in the lane that found it, then on each commit the change started from (its parent; a candidate's serving fork, before its commit too; both parents of an official update's resolution), in the same checkout, without what the run's tests had built for each other. The same failure there (the same case and phase, exception types and the tree's own statements, in Python one the change rewrote included while the words stay; never a name alone, a line number or a value) is `before`; a failure the second ask does not show is `flaky`, as in CI's retry, though a break that shows only beside other tests reads so too: what it said is shown. Both are named and stop nothing. `broken` stops the run, and so does `unsettled`, a question that got no answer, without blaming the change: a worker that died for no recorded reason is no flake, a session that did not come to its own end answers only with its reds, and a checkout kept by `OUROBOROS_PREFLIGHT_KEEP=1` is never set to another commit. A session that is red itself (files its tests left in the repository) stops the run whatever else is red. An accepted run with reds is `no_new_red`, never `passed`, in its receipt, exhibit and ledger record, and answers only for the commits it asked: an adoption needs the serving `HEAD` among them, an evolution push a published one. A text the change altered under the same statements is shown to the author and the seats, not judged.

`preflight_runner.run_hermetic_pytest`: Node (`--test-timeout` 300 s), bytecode warm, two `*_PASS_FLAGS` pytest passes; one disposable checkout, background priority, leased workers. No run has a total time limit of the gate's own; an owner's `OUROBOROS_PREFLIGHT_TIMEOUT_SEC` bounds a selected run's Node, passes and repeats together, never an official update's. Warm is bounded by time left at start, not debited; unbounded warm/collection may need Stop. `result.json`: `workers` with the room they were admitted into (`room_bytes`), `lanes` (each session's outcome and, of the warm and the pytest ones where the computer gave a sample, the most memory seen: `peak_rss_bytes`), budget, `elapsed_seconds`, `whose`, cleanup, retention, evidence errors. Missing Node/plugins block. `preflight_node.node_environment` fingerprints only gate/CLI PATH Node; Acorn (`web/tests/no_undef.test.js`) and locked ESLint are independent. Temp: `safe_test` defaults without `--temp-parent` (see PERSISTENCE; small/noexec `/tmp` can fail).

Capture: one hardened worktree-vs-`HEAD` binary diff (failure: `PREFLIGHT_CANDIDATE_ASSEMBLY`); scrub `PYTEST_*`, `NODE_OPTIONS`, settings and creds; probe plugins outside candidate control. Serial rollback needs `OUROBOROS_PREFLIGHT_SERIAL=1`. Lane exits decide; a timed-out gate command is the gate not finishing (`gate_command_timeout` names it), never a test result; unconfirmed children block green and retain the tree (ARCHITECTURE §9). Proof: ARCHITECTURE §6.

Packaged Python's gate and ordinary children read a private user site: a copy of the installed packages the baseline lock pins, before sync (sample profile: 708 files, 8 MB, about 2 s). It goes with the gate tree unless teardown is unproven or `OUROBOROS_PREFLIGHT_KEEP=1`. Replacing `PYTHONPATH` or a `--system-site-packages` venv keeps it; `-I`/`-s`/`-S`, an ordinary venv and `isolated_environment` do not, so a test's own isolated child (its pytest or `run_tests.py` command, a host process it starts) runs `tests/_shared.py` `suite_python()`, a venv holding a byte copy of that site. `managed_packages.json` names versions, exclusions and where the assembled candidate's lock pins otherwise (`target`; a lock that cannot be read leaves it out, with `target_unread`); neither additions the lock does not name nor a distribution whose METADATA/RECORD cannot be read (excluded: the bundle serves) block anything. A reused proof or receipt counts only once the installed packages are read again; a proof hit makes no copy (`reused_from`). A baseline lock Git cannot read (only one it shows absent selects nothing) and selected files that cannot be read or copied block before any pass; packages changed since the run read them turn a would-be green (passing passes, a reuse) into `PREFLIGHT_MANAGED_PACKAGES` without a verdict (run again after Update); a red keeps its diagnosis.

### GitHub Actions: secrets in step-level `if:` conditions

GitHub rejects `secrets.*` in step-level `if:` (step `env:` is unavailable too): derive a non-secret boolean in job `env:`, gate steps on it, and pass creds only to first-party steps needing them—never SBOM/attestation steps. Enforced for `ci.yml` only by `tests/test_build_scripts.py::TestMacOSSigning::test_ci_uses_env_context_for_condition`.

### Apple signing & notarization (macOS Build job)

Prereleases may ship unsigned if disclosed (ARCHITECTURE §8 "Build scripts"). Only non-secret `HAS_APPLE_SIGNING` is job-wide: cert/keychain secrets stay in import, Apple ID secrets in build, with `always()` cleanup preventing persistence. When configured, `build.sh` notarizes fail-closed—app and DMG both require `Accepted` plus a validated staple, and signed stable DMG smoke requires both tickets plus `spctl` `Notarized Developer ID` on the copied-out app—so signing without notarization stops release (receipts/notes record `notarized`/`not_notarized`).

### Windows Authenticode release signing (SSL.com eSigner)

Non-secret repo variable `ESIGNER_CERT_SHA1` selects signing on `v*` tags (prereleases included): official `razzant/ouroboros` fails closed if unset (primary Setup must be signed); forks without it bind no signing Environment/secrets, build unsigned Setup in `windows-proof` and disclose both unsigned; when set, any config, tool, signature, timestamp or digest error stops release without fallback.

Pipeline: `build` packs unsigned ZIP (`pack_windows_archive.ps1`) by digest; `windows-sign` (`windows-release-signing`) stages Inno secret-free, runs `sign_windows_release.ps1` (scrubs `ESIGNER_*` from child envs) over `windows_signing_catalog.json` (`Ouroboros.exe`, `python.exe`, `pythonw.exe`; sync pins with downloader), checks payload/unsigned/pins/CodeSignTool before request 1, signs those 3 files, packs ZIP + Setup `.exe` (`pack_windows_setup.ps1`, `ouroboros.iss`) from that tree, signs outer Setup; secret-free `windows-proof` runs `smoke_windows_setup.ps1` (disposable-runner gated: outer+installed signatures, foreign/busy refusal, ZIP parity, Start AUMID, CLI/Betterleaks, data-preserving uninstall).

Setup: create `windows-release-signing` (`v*` tag rule, no reviewers), set `ESIGNER_{USERNAME,PASSWORD,CREDENTIAL_ID,TOTP_SECRET}` as Environment secrets (`gh secret set <NAME> --env windows-release-signing`; never repo secrets or pasted values—rotate exposed TOTP seeds at SSL.com), then set `ESIGNER_CERT_SHA1`. Each attempt spends up to four billed eSigner signings even on failure; overages are invoiced and balance is invisible to CI.

Verify extracted ZIPs/installs (`-ExtractedRoot`) or outer Setup (`-Executable`) via `scripts/verify_windows_signature.ps1` (`-ExpectedThumbprint` = `signerThumbprint`, SDK `signtool`). Mocked tests prove no credential, timestamp or publisher display (live signing waits for Windows release launch); other bundled files, venv templates, later venvs and Git updates stay unsigned, and SmartScreen/AV weigh reputation.

### Release proof capsule

ARCHITECTURE §8 and `.github/workflows/ci.yml` own the artifact pipeline; keep these invariants:

- Valid tags start builds and signing beside tests; red tests still spend notarization/eSigner signings and record attestations, publishing no Release.
- Record every job conclusion. `test-verdict` checks reports against the run plan. The notes and `release-evidence.json` name missing reports, including gaps in newer archives, and carry `FLAKY` and `ACCEPTED` tests. Earlier reports with unverified current status are counted in the notes and named in the evidence. An absent or malformed gap list leaves coverage unknown. Every required job must succeed; `FAILED` and never-run tests block release.
- Releases are draft-first with per-tag concurrency, revalidating the remote annotated tag against the event SHA before drafting/publishing; reruns never overwrite published releases.
- Vendor smokes report separately (only the RED OS CI image fetch uses its registry CA) and never gate release.
- Native Linux needs Jammy x86_64 and authenticated sources. Missing versions fail capture. CI retains partials for 30 days. Release requires the matching archive, build checksum and verified upload. Other builders keep the host backend.
- Release AppImage smoke stays headless ([Native GTK qualification](../../packaging/appimage/README.md) is separate); local `OUROBOROS_SKIP_PLAYWRIGHT_INSTALL_DEPS=1` skips host-lib installs only, not browser bundling, disclosing unproven host compatibility.
- Later checksums are not build provenance, an SBOM or packaged smoke evidence.
