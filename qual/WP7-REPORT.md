Suite B (Windows hosts, Linux QEMU guest opens), the native Windows must-pass pytest job for WP2–WP6 and Inbound Fix 1, the serial WP6 mutating hosting jobs on disposable `windows-2025` and `windows-2022` with their two-leg union verdict job (`wp6-hosting-union`), the strict JUnit XML judge, and offline judge simulations are wired in `research/90-windows-peer/qual/`.

## 1. Progress (`done` / `out` / `left`)

| Item | Status | Files / Notes |
|---|---|---|
| Suite B runner (`qual-host-a`, `qual-host-b`) wired into workflow (`<= 120` min each) | **done** | `qual/windows-peer-qual.yml`, `qual/hostqual.py`, `qual/side.py`, `qual/summarize.py` |
| Suite B hosting API alignment (`interfaces: List[str]`, `done`/`nothing_to_do` with `actions: []`, `409 setup_running` claim handoff) | **done** | `qual/hostqual.py` (`network_offer_ids`, `post_hosting_op`, `judge_setup`, `cmd_setup`) |
| Suite A (`guest-image` + `qual`) kept unchanged from QUAL-17 green baseline (run `47957271870`) | **done** | `qual/windows-peer-qual.yml` lines 1–399 untouched |
| Native Windows non-mutating pytest job (WP2–WP6 + Inbound Fix 1 + WP5 real `sshd` loopback alias `qualself`, 70 must-pass IDs) | **done** | `qual/windows-peer-qual.yml` (`native-windows-pytest`, `timeout-minutes: 60`) |
| WP6 mutating Windows hosting pytest job on disposable `windows-2025` as-found (`OURO_WIN_HOSTING_MUTATE=1`, serial) | **done** | `qual/windows-peer-qual.yml` (`wp6-hosting-mutate-2025`, `timeout-minutes: 60`; stock `AllowGroups` covers test 9) |
| WP6 `windows-2022` own-install mutating pytest leg (`OURO_WIN_HOSTING_MUTATE=1`, serial) + two-leg union verdict job (`wp6-hosting-union`) | **done** | `qual/windows-peer-qual.yml` (`wp6-hosting-mutate-2022`, `timeout-minutes: 60`; `wp6-hosting-union`, `timeout-minutes: 15`, `if: always()`) |
| Strict fail-closed JUnit XML must-pass and multi-leg union judge | **done** | `qual/junit_judge.py` (`--suite native`, `--suite wp6-mutate-2025`, `--suite wp6-mutate-2022`, `--suite wp6-mutate-full --require-files 2`) |
| Offline pure-Python judge simulation suite (27 checks) | **done** | `qual/sim/test_wp7_judges.py` (JUnit single-leg + union rules, Suite B pure judges, AST test-ID parity, workflow invariants) |
| Separate Windows ↔ Windows (`side.py` / `w2w`) workflow job | **out (by decision)** | Stays out: `tests/test_peer_win_opener_tls.py` in `native-windows-pytest` covers two installations on one runner over real `sshd`; two separate Windows machines are **NOT PROVEN** |
| Live staging to `qa/windows-peer-qual` and GitHub Actions dispatch | **left** | Coordinator step (no git push or workflow dispatch performed here) |

## 2. How to Stage and Dispatch the Workflow

The harness lives on the orphan QA branch `qa/windows-peer-qual` (never on the product branch):
- Stage `research/90-windows-peer/qual/windows-peer-qual.yml` at `.github/workflows/windows-peer-qual.yml`.
- Stage `research/90-windows-peer/qual/**` under `qual/**`.

Dispatch against an exact product ref or commit SHA:

```bash
gh workflow run windows-peer-qual.yml \
  --repo razzant/ouroboros \
  --ref qa/windows-peer-qual \
  -f product_ref=windows-peer-4963 \
  -f only=""
```

Inputs:
- `product_ref` (default `windows-peer-4963`): product branch or commit SHA checked out once by `guest-image`, resolved to `needs.guest-image.outputs.sha`, and tested at that identical SHA by every downstream Windows job.
- `only` (default `""`): comma-separated scenario names for targeted Suite A / Suite B debugging. Any non-empty `only` filter yields `PARTIAL-PASS` or `NOT-RUN` (exit code `2`) or `FAIL` on unknown names (exit code `1`), so partial runs still fail the `Verdict` step after uploading artifacts.

Artifacts uploaded per run (`retention-days: 14`, uploaded under `if: always()`):
- `windows-peer-qual`: Suite A (`qual` job, unchanged root layout: `report.json`, `native-pytest.xml`, transcripts, side/server/guest logs).
- `windows-peer-qual-host-a`: Suite B part a (`report.json`, `setup.json`, optional `reach-after-fallback.json`, `cli-calls.log`, `transcripts/`, `win-server-stdio.log`, `lin-server-stdio.log`, `guest-logs.txt`, `guest-serial.log`, `side-win.*`, `qemu.*`).
- `windows-peer-qual-host-b`: Suite B part b (same raw records plus `sshd_config.GatewayPorts.orig` and `sshd_config.AllowTcpForwarding.orig`).
- `windows-peer-qual-native`: `native-wp2-wp6.xml`, `native-wp2-wp6.txt`, `junit-verdict.json`.
- `windows-peer-qual-wp6-2025`: `wp6-mutate-2025.xml`, `wp6-mutate-2025.txt`, `junit-verdict.json`.
- `windows-peer-qual-wp6-2022`: `wp6-mutate-2022.xml`, `wp6-mutate-2022.txt`, `junit-verdict.json`, `image-openssh-before.json`, `image-openssh-after.json`.
- `windows-peer-qual-wp6-union`: `junit-union-verdict.json`.

*(Note on `actions/upload-artifact@v4`: v4 artifacts are immutable once created and `permissions: contents: read` forbids REST artifact deletion via `overwrite: true`, so keeping Suite A's `windows-peer-qual` upload step unchanged requires distinct artifact names for the six new jobs. `gh run download <run-id>` downloads all seven directories at once.)*

## 3. Workflow Jobs and What Each Job Proves

| Job | Runner | Timeout | Depends on | What a green job proves |
|---|---|---:|---|---|
| `guest-image` | `ubuntu-24.04` | 75 min | — | Builds the Ubuntu 24.04 cloud image at `QUAL_SHA` with locked `uv` dependencies, smoke-boots `qual-side.service`, and publishes `guest.qcow2` + SHA-256. |
| `qual` | `windows-2025` | 360 min | `guest-image` | **Suite A (unchanged baseline):** Windows runner opens v2 SSH links via `System32\OpenSSH\ssh.exe` to the Linux QEMU guest (`s1`–`s8`, `n1`–`n3`, plus H2 native check). |
| `qual-host-a` | `windows-2025` | 120 min | `guest-image` | **Suite B part a:** Windows hosting configured through `/api/windows-hosting/*` (`b0`), Linux guest opens v3 link over `10.0.2.2:22` using stand-in `%LOCALAPPDATA%\Ouroboros\bin\ouroboros.cmd` (`cmd` default shell, `b1`), 100k-char bidirectional assignments (`b2`), permissions & consciousness Off (`b3`), pinned-TLS owner UI 4xx isolation (`b4`), Pause/Stop/Reconnect (`b5`), guest SSH drop (`b6`) and Windows `sshd` session drop (`b7`) without duplicate work, host crash/restart with work in flight in both directions + automatic `link door` port rediscovery (`b19`), host revoke (`b17`), Git Bash refusal `remote_shell_unsupported` (`b13`), Windows PowerShell `DefaultShell` introduction + exchange (`b15`), and host `/panic` hold + revoke (`b16`). |
| `qual-host-b` | `windows-2025` | 120 min | `guest-image` | **Suite B part b:** Product API hosting setup (`b0`) + `cmd` introduction (`b1`), local non-admin second Windows account secret-read/exclusive-bind/wildcard-squat/TLS-return-squat isolation (`b8`), impostor TLS listener on old door port (`0` app bytes, `0` non-TLS bytes, `peer_cert_mismatch`) followed by host restart on a new port and automatic `link door` recovery without owner Reconnect (`b9`), host graceful Quit + door port move after completed work without re-acceptance or re-delivery (`b20`), `GatewayPorts yes` (`gateway_ports_exposed`, `b10`) and `AllowTcpForwarding no` (`forwarding_refused`, `b11`) refusals without return promotion + byte-exact `sshd_config` restore, whole Linux guest `qual-side.service` restart recovery (`b12`), and opener Quit/Panic/Revoke SSH master cleanup (`b14`). |
| `native-windows-pytest` | `windows-2025` | 60 min | `guest-image` | Runs 14 test modules on real Windows with real `sshd` (`OUROBOROS_REQUIRE_REAL_SSHD=1`, `OUROBOROS_WINDOWS_SSH_ALIAS=qualself`) and proves all **70** listed non-mutating Windows-only test cases from foundations, WP2, WP3, WP4, WP5 (including same-runner two-install Windows↔Windows pairing, door-port move recovery, and exposed-return-port `ssh.exe` stop), WP6, and Inbound Fix 1 pass with zero skipped/missing/failed/errored must-pass IDs and zero failures anywhere in the XML. |
| `wp6-hosting-mutate-2025` | `windows-2025` | 60 min | `guest-image` | Disposable runner as-found, serial (`OURO_WIN_HOSTING_MUTATE=1`), with `Users` (`S-1-5-32-545`) read+execute on the checkout, base Python, and `C:\qual-wp6-tmp`. Proves all **23** Windows-only WP6 + Fix 1 tests feasible on `windows-2025` (including elevated Setup on preinstalled adoptable `sshd`, `administrators_authorized_keys` SDDL, result-file custody against pre-planted `result.json`, idempotent rerun, standard-user `CreateProcessWithLogonW` refusal then admission via `S-1-5-32-585`, baseline Undo, and byte-identical foreign server) pass with zero failures. |
| `wp6-hosting-mutate-2022` | `windows-2022` | 60 min | `guest-image` | Disposable `windows-2022` runner as-found, serial (`OURO_WIN_HOSTING_MUTATE=1`), identical preparation and 5-file WP6 test list (`--timeout=1800` matching `test_win_hosting_windows.py`'s `WAIT = 1800` for `Add-WindowsCapability -Online`), plus read-only pre/post `OpenSSH.Server~~~~0.0.1.0` capability snapshots (`image-openssh-before.json`, `image-openssh-after.json`). Exercises the own-install server path so `test_password_and_kbdinteractive_refused_after_own_install` runs and passes (`--suite wp6-mutate-2022`, **23** must-pass IDs + tracked `test_standard_user_refused_then_admitted_after_585`). |
| `wp6-hosting-union` | `ubuntu-24.04` | 15 min | `wp6-hosting-mutate-2025`, `wp6-hosting-mutate-2022` (`if: always()`) | Downloads `windows-peer-qual-wp6-2025` and `windows-peer-qual-wp6-2022` and runs `junit_judge.py --suite wp6-mutate-full --require-files 2` over both XML files: requires every one of the **24** WP6 + Fix 1 Windows-only IDs to pass on at least one leg and fail/error on none, zero failures/errors anywhere in either XML, and two distinct well-formed non-empty JUnit XML files (plus clean `success` results on both upstream legs). |

### 3.1 Paper Audit of `windows-2022` OpenSSH Server Capability Facts (Measured vs Unknown)

Checked across `inbound/wp6/WP6-REPORT.md` §7, `inbound/wp6/WP6-DECISIONS.md`, `gate1-inbound/RESULTS.md`, and `gate0/RESULTS-ext.md`:
- **Measured so far:**
  - `gate1-inbound/RESULTS.md` (runs `47972098589` and `47980188861`) executed **only on `windows-2025`** (Windows Server 2025 Datacenter 24H2 build `26100.33828`, preinstalled `sshd.exe` `9.5.6.4` / `9.5p2`, stock `AllowGroups administrators "openssh users"`, `S-1-5-32-585` present); Gate 1 took **no measurements on `windows-2022`**.
  - `gate0/RESULTS-ext.md` (run `47645403834`) ran on both `windows-2022` and `windows-2025` and observed on `windows-2022` at that snapshot that client `System32\OpenSSH\ssh.exe` was `OpenSSH_for_Windows_9.5p2` while the `OpenSSH.Server` capability state was `NotPresent` (versus `Installed` on `windows-2025`), without calling `Add-WindowsCapability`.
- **Reasoned in `WP6-REPORT.md` §6/#7 & §7 and `WP6-DECISIONS.md` (not yet run on Windows):**
  - When `OpenSSH.Server` is absent on `windows-2022`, Setup takes `install_capability` (`own_install=True`), prepends `PasswordAuthentication no`, `KbdInteractiveAuthentication no`, and `ChallengeResponseAuthentication no` (needed if the capability installs OpenSSH < 8.7 where `ChallengeResponseAuthentication` defaults to `yes`), and runs `test_password_and_kbdinteractive_refused_after_own_install` (test 8).
  - Conversely, `test_standard_user_refused_then_admitted_after_585` (test 9) skips when the installed server's stock `sshd_config` lacks `AllowGroups ... "openssh users"` (covered by `windows-2025`, where Gate 1 measured stock `AllowGroups` and `S-1-5-32-585`).
- **Unknown (unmeasured until `wp6-hosting-mutate-2022` runs in GitHub Actions):**
  1. Whether the current hosted `windows-2022` runner image still leaves `OpenSSH.Server~~~~0.0.1.0` `NotPresent` at job start.
  2. Whether `Add-WindowsCapability -Online -Name 'OpenSSH.Server~~~~0.0.1.0'` can reach Windows Update / Features on Demand (or a local FoD source) and complete within the job budget on the hosted runner.
  3. Which exact `sshd.exe` binary version and stock `sshd_config` (`AllowGroups` / `S-1-5-32-585`) that capability install produces on `windows-2022`.
  - Therefore `wp6-hosting-mutate-2022` makes no synthetic edits to `sshd` or Windows capabilities before pytest: it records read-only `image-openssh-before.json` and `image-openssh-after.json` snapshots into `windows-peer-qual-wp6-2022`, runs the exact WP6 suite as-found, and fails closed in both `wp6-mutate-2022` and `wp6-hosting-union` (`wp6-mutate-full`) if `Add-WindowsCapability` fails or if `test_password_and_kbdinteractive_refused_after_own_install` skips on both runners.

## 4. Suite B Scenario × Judge Rules (`qual/hostqual.py`)

Every judge is pure and fail-closed: missing, unreadable, or skipped records return problems (`FAIL`), and conditions the harness could not establish carry `NOT PROVEN: ` (`NOT-PROVEN`, exit code `1`). `verdict()` exits `0` only when `selected == required`, `unknown == []`, and every scenario status is `PASS`.

| Scenario | Part | Judge | Pass condition (any violation is `FAIL` or `NOT-PROVEN`) |
|---|---|---|---|
| `b0_hosting_setup` | a, b | `judge_setup`, `judge_reach` | `/api/windows-hosting/setup` (`interfaces: []`) ends `done` (`applied`, or `nothing_to_do` with `actions == []`); `authorize-key` ends `done`/`applied` (202) or `written: true` (200); `server_installed`, `service_running_auto`, `account_allowed`, `key_authorized`, `hosting_on` all `ready`; `10.0.2.2:22` banner is `SSH-2.0-OpenSSH_for_Windows*`; host key fingerprint is in `first_connect.fingerprints`; guest SSH login lands in hosting account + `%LOCALAPPDATA%`; stand-in `ouroboros.cmd` written without `FAKE_HOST_CLI`; no `reach-after-fallback.json` (fallback forces `NOT-PROVEN`). |
| `b1_intro` | a, b | `judge_intro("cmd")`, `judge_cli` | Guest `connect-ssh` succeeds; 6-digit code matches across opener, SSH read, and host place; both sides confirmed; opener card `up` + `return_check_verified`; both rows v3 with pinned certs, matching session, verified `channel_return_port`, `remote_shell == "cmd"`; 1 guest SSH master; stand-in CLI log records `link invite --remote`, `link show <id>`, `link confirm <id>`. |
| `b2_work_both_ways` | a | `coordinator.judge_s2_leg` | 100,000-char payload + clarification + file read in both directions (`W2L` and `L2W`); exact char count, SHA-256, and `run == result_run == payload_run`. |
| `b3_permissions_and_off` | a | `Run.s3_permissions_and_off` | `may_start=False` refuses new assignments (`peer_may_not_start`) while notes still pass in both directions with background consciousness `Off`. |
| `b4_owner_ui_isolation` | a | `judge_isolation` | Authenticated peer probes over pinned TLS 1.3 to `/api/state`, `/api/settings`, `/ws`, `/api/windows-hosting/status`, `/api/peer-links/door` in both directions all complete TLS + pin check and receive HTTP `4xx`. |
| `b5_pause_stop_reconnect` | a | `b5_pause_stop_reconnect` | Pause refuses notes (`place_paused`) with zero host delivery; Stop cancels in-flight host task; killing guest SSH master + Reconnect restores verified channel while keeping place `paused` and single task acceptance. |
| `b6_drop_guest_ssh` | a | `judge_drop` | Guest SSH master killed (`rc 0`) after acceptance and confirmed gone by `/proc` `(pid, start)`; channel renews in a new session with a new master PID; in-flight work completes once with full SHA-256; fresh bidirectional exchange succeeds. |
| `b7_drop_host_session` | a | `judge_drop` | Per-session `sshd.exe` owning `127.0.0.1:<return_port>` (distinct from service `sshd`) killed (`taskkill /F`) and confirmed gone; channel renews in a new session; work completes once; fresh exchange succeeds. |
| `b8_second_account` | b | `judge_second_account`, `judge_squat` | Temporary non-admin Windows account (`CreateProcessWithLogonW`) denied read of `peer_links.json`, `token.json`, `door.pem`, `server_port.bindings.json`; cannot bind `127.0.0.1:<door_port>`; plain and unauthenticated TLS probes to door and return port all fail/4xx; wildcard squatter on door port gets 0 connections/0 bytes while notes cross; TLS squatter on return port gets 0 non-TLS bytes and 0 application bytes. |
| `b9_impostor_then_host_restart` | b | `judge_impostor`, `judge_follow` | Host stopped; impostor TLS 1.3 listener on old door port contacted (`>= 1` connection, else `NOT-PROVEN`), receives 0 non-TLS bytes and 0 app bytes, opener names `peer_cert_mismatch`; host restarts on a new door port (`same port` -> `NOT-PROVEN`) with same cert; channel recovers by itself (`returned_by_itself == True`, `owner_actions == []`) via `ouroboros link door` in CLI log + `peer-ssh` move log + updated `remote_door_port`; fresh exchange succeeds. |
| `b10_gateway_ports_yes` | b | `judge_forward_refusal` | `GatewayPorts yes` confirmed by `sshd -T`; guest master killed; `gateway_ports_exposed` named on card; no verified session rise and no host return-port promotion while active; `sshd_config` restored byte-for-byte. |
| `b11_allow_tcp_forwarding_no` | b | `judge_forward_refusal` | `AllowTcpForwarding no` confirmed by `sshd -T`; guest master killed; `forwarding_refused` named on card; no verified session rise and no host return-port promotion while active; `sshd_config` restored byte-for-byte. |
| `b12_guest_restart` | b | `judge_guest_restart` | `systemctl restart qual-side.service` exits 0 (`QUAL-B12-UNIT-RC=0`); new guest `side.py` PID; channel renews in a new verified session with `owner_actions == []`; fresh exchange completes within budget. |
| `b13_git_bash_refused` | a | `judge_shell_refused` | Registry `HKLM:\SOFTWARE\OpenSSH\DefaultShell` set to `C:\Program Files\Git\bin\bash.exe`; `connect-ssh` refused `422` with `remote_shell_unsupported`; linked places unchanged on both sides; registry restored. |
| `b14_opener_quit_panic_revoke` | b | `judge_opener_stops` | Consistent live master observation before Quit; graceful opener Quit leaves 0 masters; restart renews verified session with `owner_actions == []`; opener `/panic` exits `99`, leaves 0 masters before and after 60s×slow restart window; opener Revoke returns `200`, marks `revoked_at`, leaves 0 masters. |
| `b15_powershell_intro_round_trip` | a | `judge_intro("powershell")`, `judge_exchange` | `DefaultShell` set to `WindowsPowerShell\v1.0\powershell.exe`; full introduction passes `judge_intro` with `remote_shell == "powershell"` and stand-in CLI calls; fresh bidirectional exchange succeeds. |
| `b16_host_panic_and_revoke` | a | `judge_panic_hold`, `judge_host_revoke` | Channel up before host `/panic`; host exits `99`; after host restart, new opener assignment refused `panic_hold` with 0 new host tasks; host Revoke during Panic returns `200`, marks `revoked_at`, refuses subsequent note with 0 new tasks. |
| `b17_host_revoke` | a | `judge_host_revoke` | Host Revoke returns `200` and sets `revoked_at`; opener's next note is refused with 0 new host tasks; opener tears down all SSH masters for the link (`masters_after == []`). |
| `b19_host_restart_work_in_flight` | a | `judge_host_flight` | Host server killed and restarted while receiver's first model round is held at gate, once `linux_to_windows` (`R1`) and once `windows_to_linux` (`R2`); door moves to a new port with same cert; opener follows via `link door` with `owner_actions == []`; fresh exchange passes; only `saved_work_hold` resumed; work completes and delivers once (`judge_item`); permissions known and unchanged across restarts. |
| `b20_host_door_moved_after_work` | b | `judge_moved` | Opener → host assignment completes once; host graceful Quit + restart moves TLS door to a new port with same cert; opener follows via `link door` with `owner_actions == []`; fresh exchange passes; prior assignment stays at 1 task row, 1 letter row, 1 delivery. |

## 5. Exact Must-Pass Test IDs per Native Windows Pytest Job (`qual/junit_judge.py`)

### 5.1 `native-windows-pytest` (`--suite native`, 70 test IDs)

All 70 IDs must appear in `native-wp2-wp6.xml` with outcome `passed`, and zero `<testcase>` elements anywhere in the file may fail or error:

**Foundations (12):**
- `tests.test_peer_door::test_r7_h2_native_a_contained_tunnel_child_alone_keeps_the_door_address`
- `tests.test_peer_door::test_r7_h2_native_the_door_address_outlives_the_process_that_bound_it`
- `tests.test_peer_win_ssh::test_live_channel_probe_verifies_the_real_listener_owner`
- `tests.test_peer_win_ssh::test_live_resolution_follows_the_product_rule`
- `tests.test_platform_tcp_owner::test_live_private_file_check_reads_the_dacl_of_the_open_handle`
- `tests.test_platform_tcp_owner::test_live_table_attributes_our_own_loopback_pair`
- `tests.test_platform_tcp_owner::test_exclusive_bind_blocks_a_second_binder`
- `tests.test_platform_tcp_owner::test_a_closed_duplicate_leaves_the_exclusive_bind_in_place`
- `tests.test_platform_tcp_owner::test_owner_sid_of_a_fresh_directory_is_this_account`
- `tests.test_platform_tcp_owner::test_live_table_reader_returns_rows_through_the_declared_signature`
- `tests.test_peer_state_files::test_live_registry_and_bindings_record_are_owner_only_on_windows`
- `tests.test_peer_state_files::test_live_verified_service_binding_checks_the_creation_time`

**WP2 (2):**
- `tests.test_peer_tls::test_live_pem_and_its_folder_are_owner_only_on_windows`
- `tests.test_peer_tls_door::test_live_windows_tls_listener_holds_the_loopback_address_exclusively`

**WP3 (2):**
- `tests.test_cli_peer_local::test_windows_main_listener_holds_its_address_exclusively`
- `tests.test_cli_peer_local::test_windows_main_port_call_is_decided_by_the_process_that_accepted_it`

**WP4 (6):**
- `tests.test_peer_channel_tls::test_live_an_exclusive_loopback_return_port_is_proven_and_promoted`
- `tests.test_peer_channel_tls::test_live_a_wildcard_ipv6_listener_on_the_return_port_refuses_it_before_any_dial`
- `tests.test_peer_channel_tls::test_live_a_windows_openers_verified_end_carries_pinned_tls`
- `tests.test_platform_tcp_owner::test_live_listener_tables_of_both_families_name_our_listeners`
- `tests.test_platform_tcp_owner::test_live_a_wildcard_listener_beside_the_loopback_listener_is_not_proven[exclusive-loopback-and-wildcard-ipv6]`
- `tests.test_platform_tcp_owner::test_live_a_wildcard_listener_beside_the_loopback_listener_is_not_proven[plain-loopback-and-wildcard-ipv4]`

**WP5 + Inbound Fix 1 A5 (34):**
- `tests.test_peer_remote_cli::test_live_the_exact_probe_names_each_windows_shell[cmd-cmd]`
- `tests.test_peer_remote_cli::test_live_the_exact_probe_names_each_windows_shell[ps51-powershell]`
- `tests.test_peer_remote_cli::test_live_the_exact_probe_names_each_windows_shell[pwsh7-powershell]`
- `tests.test_peer_remote_cli::test_live_the_exact_probe_names_each_windows_shell[git_bash-remote_shell_unsupported]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[cmd-cmd-local]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[cmd-cmd-per_user]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[cmd-cmd-machine]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[cmd-cmd-path]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[ps51-powershell-local]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[ps51-powershell-per_user]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[ps51-powershell-machine]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[ps51-powershell-path]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[pwsh7-powershell-local]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[pwsh7-powershell-per_user]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[pwsh7-powershell-machine]`
- `tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[pwsh7-powershell-path]`
- `tests.test_peer_remote_cli::test_live_each_form_says_when_no_cli_is_installed[cmd-cmd]`
- `tests.test_peer_remote_cli::test_live_each_form_says_when_no_cli_is_installed[ps51-powershell]`
- `tests.test_peer_remote_cli::test_live_each_form_says_when_no_cli_is_installed[pwsh7-powershell]`
- `tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[cmd-powershell]`
- `tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[cmd-posix]`
- `tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[ps51-cmd]`
- `tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[ps51-posix]`
- `tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[pwsh7-cmd]`
- `tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[pwsh7-posix]`
- `tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[git_bash-cmd]`
- `tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[git_bash-powershell]`
- `tests.test_peer_win_opener_tls::test_live_a_lent_tls_door_listener_still_names_this_process`
- `tests.test_peer_win_opener_tls::test_live_two_windows_installations_link_over_sshd_and_letters_cross_both_ways`
- `tests.test_peer_win_opener_tls::test_live_a_host_door_on_a_new_port_is_found_again`
- `tests.test_peer_win_opener_tls::test_live_an_exposed_return_port_on_first_introduction_stops_ssh_exe_and_refuses_connect`
- `tests.test_peer_door::test_t2_windows_door_listens_for_its_ssh_channels_and_hosts_no_remote_invite`
- `tests.test_peer_door::test_t2_unsupported_platform_refuses_door_and_keeps_main_port_working`
- `tests.test_cli_peer::test_t7_cli_typed_refusals_when_door_stopped_or_unsupported`

**WP6 + Inbound Fix 1 / RR1 non-mutating (14):**
- `tests.test_win_hosting_keys::test_python_and_ps_writer_agree_on_fixtures`
- `tests.test_win_hosting_keys::test_ps_key_id_agrees_with_the_python_parser`
- `tests.test_win_hosting_windows::test_detect_unelevated_reads_service_rule_profile_and_config`
- `tests.test_win_hosting_windows::test_uac_admin_reads_real_token`
- `tests.test_win_hosting_windows::test_an_open_file_pins_its_folder_chain`
- `tests.test_win_hosting_windows::test_config_block_keeps_the_files_bytes[plain]`
- `tests.test_win_hosting_windows::test_config_block_keeps_the_files_bytes[bom]`
- `tests.test_win_hosting_windows::test_token_user_sid_survives_garbage_collection`
- `tests.test_win_hosting_windows::test_a_single_firewall_profile_serializes_as_a_list`
- `tests.test_win_hosting_windows::test_two_connections_of_one_network_change_and_check_together`
- `tests.test_win_hosting_windows::test_a_new_servers_first_start_closes_only_its_tcp_22_rule[TCP-22-Inbound-True]`
- `tests.test_win_hosting_windows::test_a_new_servers_first_start_closes_only_its_tcp_22_rule[UDP-22-Inbound-False]`
- `tests.test_win_hosting_windows::test_a_new_servers_first_start_closes_only_its_tcp_22_rule[TCP-2222-Inbound-False]`
- `tests.test_win_hosting_windows::test_a_new_servers_first_start_closes_only_its_tcp_22_rule[TCP-22-Outbound-False]`

### 5.2 `wp6-hosting-mutate-2025` (`--suite wp6-mutate-2025`, 23 must-pass IDs + 1 tracked `NOT-PROVEN` own-install ID)

Requires all **14** WP6 + Inbound Fix 1 non-mutating IDs above plus all **9** mutating IDs below to pass in `wp6-mutate-2025.xml` (alongside ~80 portable tests in `test_win_hosting_{readiness,keys,script,api}.py` with zero failures/errors):
- `tests.test_win_hosting_windows::test_bootstrap_tampered_script_fails_before_any_setup_command`
- `tests.test_win_hosting_windows::test_elevated_setup_applies_on_adoptable_or_own_server`
- `tests.test_win_hosting_windows::test_admin_keys_file_sddl_is_O_BA_PAI_SY_BA`
- `tests.test_win_hosting_windows::test_result_file_owner_is_administrators_and_receipt_owner_only`
- `tests.test_win_hosting_windows::test_rerun_is_noop`
- `tests.test_win_hosting_windows::test_standard_user_refused_then_admitted_after_585`
- `tests.test_win_hosting_windows::test_undo_restores_baseline_differences_empty`
- `tests.test_win_hosting_windows::test_pre_existing_foreign_server_config_and_rule_byte_identical`
- `tests.test_win_hosting_windows::test_a_result_file_the_account_created_first_is_never_read`

Tracked as `NOT-PROVEN` on `windows-2025` as-found (must be collected and must never fail/error; required to `pass` in `wp6-hosting-mutate-2022` and `wp6-hosting-union`):
- `tests.test_win_hosting_windows::test_password_and_kbdinteractive_refused_after_own_install`

### 5.3 `wp6-hosting-mutate-2022` (`--suite wp6-mutate-2022`, 23 must-pass IDs + 1 tracked `NOT-PROVEN` 585-group ID)

Requires all **14** WP6 + Inbound Fix 1 non-mutating IDs, all **8** server-origin-independent mutating IDs (`test_bootstrap_tampered_script_fails_before_any_setup_command`, `test_elevated_setup_applies_on_adoptable_or_own_server`, `test_admin_keys_file_sddl_is_O_BA_PAI_SY_BA`, `test_result_file_owner_is_administrators_and_receipt_owner_only`, `test_rerun_is_noop`, `test_undo_restores_baseline_differences_empty`, `test_pre_existing_foreign_server_config_and_rule_byte_identical`, `test_a_result_file_the_account_created_first_is_never_read`), and the own-install password-off ID (`test_password_and_kbdinteractive_refused_after_own_install`) to pass in `wp6-mutate-2022.xml` with zero failures/errors anywhere.

Tracked as `NOT-PROVEN` on `windows-2022` if its stock `sshd_config` has no `AllowGroups ... "openssh users"` restriction (must be collected and must never fail/error; required to `pass` in `wp6-hosting-union`):
- `tests.test_win_hosting_windows::test_standard_user_refused_then_admitted_after_585`

### 5.4 `wp6-hosting-union` (`--suite wp6-mutate-full --require-files 2`, 24 must-pass IDs across both legs)

Judges `wp6-legs/2025/wp6-mutate-2025.xml` and `wp6-legs/2022/wp6-mutate-2022.xml` together (`tracked_not_proven=()`):
- All **24** Windows-only WP6 + Fix 1 IDs (`14` non-mutating + `10` mutating) are must-pass: an ID passes iff it `passed` on at least one leg and neither `failed` nor `errored` on any leg.
- Any must-pass ID that is `skipped` or `missing` on both legs (`(skipped, skipped)`, `(missing, missing)`, `(skipped, missing)`, `(missing, skipped)`) fails the union.
- Any `<failure>`, `<error>`, or `<testsuite errors/failures>` header mismatch on any test (must-pass or unlisted portable) in either XML file fails the union.
- Fewer than 2 distinct files, duplicate paths, or an absent, empty, malformed, non-JUnit, or zero-`<testcase>` XML file on either leg fails the union.

## 6. NOT PROVEN Items (Hosted Runner Limits)

1. **Interactive Windows 11 UAC split-token prompt and cancel:** GitHub's Windows runners execute under an elevated administrator token where `ShellExecuteExW("runas")` runs without an interactive desktop consent dialog (`uac_cancelled` and over-the-shoulder standard-user admin elevation prompts require an interactive Windows 11 session).
2. **External LAN / Public network firewall enforcement:** QEMU user-net (`10.0.2.2:22`) connects from `qemu-system-x86_64.exe` to host loopback `127.0.0.1:22`, which bypasses physical NIC profile filtering; physical Public vs Private firewall blocking requires two machines on a network segment.
3. **Packaged desktop installer CLI shim:** A source checkout reports `cli_installed: not_applicable` (`source_install`). Suite B uses the stand-in `%LOCALAPPDATA%\Ouroboros\bin\ouroboros.cmd` running the checkout's Python and logging received arguments to `cli-calls.log`.
4. **Whole-OS Windows reboot + sign-in autostart and silent TCP packet loss without FIN/RST:** Cannot reboot the GitHub Actions Windows host runner mid-job or drop loopback segments without RST.
5. **Windows 11 consumer Features-on-Demand / WSUS offline capability delivery:** `wp6-hosting-mutate-2022` exercises `Add-WindowsCapability -Online -Name 'OpenSSH.Server~~~~0.0.1.0'` on Windows Server 2022 (whose online FoD reachability and installed `sshd` version remain to be observed on the first live dispatch); Windows 11 consumer Windows Update and WSUS-blocked corporate endpoints are not proven in hosted CI.
6. **Two separate Windows machines (`Windows ↔ Windows` across a network):** The separate `side.py` Windows↔Windows workflow job stays out by decision. `tests/test_peer_win_opener_tls.py` in `native-windows-pytest` covers two installations on one Windows runner over real `sshd` (`test_live_two_windows_installations_link_over_sshd_and_letters_cross_both_ways`, `test_live_a_host_door_on_a_new_port_is_found_again`, `test_live_an_exposed_return_port_on_first_introduction_stops_ssh_exe_and_refuses_connect`); two separate Windows machines are **NOT PROVEN**.

## 7. Local Checks for the Coordinator

No shell commands were executed during this session (`WP7-CARBON-BRIEF.md` file-tools-only rule). Run the following commands from the project root to verify syntax, YAML structure, and offline simulations:

```bash
python3 -I -B -m py_compile \
  research/90-windows-peer/qual/hostqual.py \
  research/90-windows-peer/qual/side.py \
  research/90-windows-peer/qual/summarize.py \
  research/90-windows-peer/qual/junit_judge.py \
  research/90-windows-peer/qual/sim/test_wp7_judges.py

python3 -I -B -c "import pathlib, yaml; d = yaml.safe_load(pathlib.Path('research/90-windows-peer/qual/windows-peer-qual.yml').read_text()); print('jobs:', list(d['jobs']))"

python3 -I -B research/90-windows-peer/qual/sim/test_wp7_judges.py

python3 -I -B research/90-windows-peer/qual/sim/test_round16_harness.py
```
