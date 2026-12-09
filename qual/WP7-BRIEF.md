# WP7 — qualification harness for Windows as host (inbound), native Windows lists, WP6 mutating jobs

Coordinator: task df665beb3b310ade (native Windows MultiBrain, issue #4963, PR #5013). Owner decisions that bind this work (do not re-ask): **both directions in one PR** — Windows must also accept connections (Mac/Linux/Windows open to a Windows host; Windows↔Windows); **one button plus copy-commands** for Windows hosting setup (WP6). Nothing merges before both directions are proven on real Windows.

## Product under test
- Repository `impl/ouroboros` (read only for you; another writer may edit there later). Branch `windows-peer-4963`, pushed to `razzant/ouroboros`, head **5e4704c3f** = opener direction (already qualified: QUAL-17, run 47957271870, all 11 scenarios) + WP1–WP6 (inbound). Read code with `git -C impl/ouroboros show 5e4704c3f:<path>` or the working tree (same content at the start).
- The coordinator will later merge current `origin/ouroboros` into the branch; your harness must take the product ref as a workflow input (as today).

## What to build (edit only `research/90-windows-peer/qual/**`)
Extend the existing harness (`qual/`, workflow `qual/windows-peer-qual.yml`, pushed by the coordinator to `qa/windows-peer-qual`) so one dispatch proves:

1. **Suite A (existing s1–s8, n1–n3; Windows opens to the Linux guest)** — keep unchanged as regression, including every strict judge added in rounds 12–16.
2. **Suite B (new): the Windows runner HOSTS.** The Linux guest (existing QEMU image job) opens a v3 link to the Windows runner's Ouroboros through Windows OpenSSH Server. Mirror Suite A where meaningful: introduction by SSH name from Linux (six digits both sides), work both ways (Linux→Windows and Windows→Linux assignments, results with full text + size/SHA-256 check), receiver permissions and shutdown, owner Web UI unreachable from the letters door, Pause/Stop/Reconnect without re-accepting work, break without duplicates (kill the guest's ssh; kill the host-side sshd session), Quit/Panic/revoke on each side, **restart of the Windows host server** (door comes back on a new port with the same certificate → opener rediscovers it via `ouroboros link door`), restart of the guest, and the attacks named in the plan: another local Windows account squatting/connecting to the door and to the return port; an impostor listener presenting another certificate on the advertised door port → `peer_cert_mismatch`, no HTTP byte; `GatewayPorts yes` → refused and named; `AllowTcpForwarding no` → refused and named; Git Bash as sshd default shell → `remote_shell_unsupported`. Take the exact list from the plan and reports below and state, per item, PASS evidence or why it is NOT PROVEN on a runner.
   - **Setup through the product:** at least one job must enable hosting through the product's own Settings › Host computer HTTP API (WP6: `/api/windows-hosting/status`, `setup` → poll, `authorize-key` with the guest's public key), i.e. the real user path minus the UAC window. If the runner's elevation model blocks it, record the evidence and fall back to scripted setup in a clearly labelled separate step; never silently.
   - Default shell: cmd (default) and PowerShell (registry `DefaultShell`) — at least introduction + one round trip on each.
   - CLI on the host for the SSH session: stand-in `ouroboros.cmd` in `%LOCALAPPDATA%\Ouroboros\bin` running the checkout's Python with the host installation's `OUROBOROS_DATA_DIR` (as WP5 tests do). Say in the report that the packaged installer's shim is not exercised.
   - Guest → Windows sshd: verify how the guest reaches the host (QEMU user networking gateway `10.0.2.2` normally maps to the host loopback); the host door itself is reached only through the SSH `-L` forward.
3. **Windows↔Windows:** two installations under one Windows account on one runner (A opens to B through an SSH alias to `127.0.0.1`; B's stand-in shim points to B's data folder): introduction, work both ways, revoke. Name it honestly as same-computer.
4. **WP6 mutating jobs** on fresh `windows-2025` and `windows-2022`: `$env:OURO_WIN_HOSTING_MUTATE='1'; python -m pytest -q -o addopts='' -p no:cacheprovider -rs tests/test_win_hosting_readiness.py tests/test_win_hosting_keys.py tests/test_win_hosting_script.py tests/test_win_hosting_api.py tests/test_win_hosting_windows.py` with junit. The judge fails if any must-pass test of WP6-REPORT §7 is skipped on both runners (test 8 must run on 2022 — OpenSSH < 8.7; test 9 needs a temporary standard user and a checkout/Python readable by it — check with `icacls` in the job). Decisions: `inbound/wp6/WP6-DECISIONS.md`.
5. **Native Windows pytest** (windows-2025, and 2022 where cheap): the union of the Windows lists in `inbound/wp2/WP2-REPORT.md §7`, `wp3 §7`, `wp4 §7`, `wp5/WP5-REPORT.md §9` (needs `OUROBOROS_REQUIRE_REAL_SSHD=1` and `OUROBOROS_WINDOWS_SSH_ALIAS` prepared per the recipe there, lines 260–313) and `wp6 §7` (re-run the WP2/WP4 Windows tests: `peer_door.tls_hosting` changed). Must-pass tests are checked from junit: a listed test that skips is a FAIL.

## Rules
- Judges strict: any doubt → FAIL or NOT PROVEN, never PASS. Earlier rounds found false-PASS paths in judges (see `review/R11-astra.md`, `R12-astra.md`, `R13-astra.md`, `review/FIX-REPORT-13.md`); do not repeat them. Save raw per-scenario records and logs in the artifact (name `windows-peer-qual`) so the coordinator can classify them.
- Separate jobs so a failure in one suite does not hide the others; each job ≤ 120 minutes; reuse the guest image job.
- Before handing back: compile every `qual/*.py`, parse the YAML, run the existing local simulations, and add simulations that show each new judge FAILs on synthetic bad records (as the r16 negatives did).
- No product changes. If a product defect blocks a scenario, keep the scenario, record evidence and a file:line hypothesis in the report; do not patch `impl/ouroboros`.
- Do not push or dispatch; the coordinator does. Report the dispatch inputs, the expected job list and every judge rule.
- This Mac is shared: no broad pytest, no local QEMU, no installs outside the task area. Generate keys per run; no tokens or secrets in the harness.

## Sources to read first
- Harness: `qual/` (workflow, scripts, `run-17/RUN-17-FACTS.md`, `run-15/RUN-15-ANALYSIS.md`), `review/FIX-REPORT-13.md`.
- Plan: `inbound/PLAN-INBOUND-v2.md` (qualification section), `inbound/PLAN-V2-ADDENDUM-GATE1.md`, `inbound/PLAN-V2-ADDENDUM-RUN2.md`.
- Real-runner probes with a working sshd setup on windows-2025: `gate1-inbound/repo/` and `gate1-inbound/RESULTS.md` (NOT PROVEN there: os reboot, client vanishing without RST, filtered-port text, UAC split token).
- Work-package reports: `inbound/wp2..wp6/WP*-REPORT.md` (§7 lists, §8/§12 not verified), `inbound/wp5/WP5-REPORT.md §9, §12`, `inbound/wp6/WP6-REPORT.md §7, §8`.

## Hand-back
Write `qual/WP7-REPORT.md`: what you built (files), dispatch inputs, job list, scenario × item table with the judge rule for each, NOT PROVEN items with reasons, local validation results (exact commands and counts), open risks. First line: one plain sentence saying what is ready.
