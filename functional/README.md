# Windows/Linux functional run for MultiBrain links (#4963)

This run checks ordinary, authorized use of links between computers when one of them runs native Windows. It is not the full qualification.

On `94ae798d`, [the first functional run](https://github.com/razzant/ouroboros/actions/runs/48708676191) passed both Windows/Linux pairing suites (7/7 and 4/4) and the same-host Windows checks (3/3). Three of the 62 ordinary Windows tests failed. All three failed again before and passed after [the fixture-only correction](https://github.com/razzant/ouroboros/actions/runs/48712603392). The manifest now pins the corrected PR head. An overall pass requires a complete run at that pin; the attended procedure remains separate.

QUAL-18, the earlier qualification (GitHub run 48379504357, product 1407d66df), is **FAIL**; a result here does not change it. The earlier manifest is archived separately and is not part of this run.

## What runs

| Suite | Job | Cases |
|---|---|---|
| `a-windows-opens-linux` | `pair-windows-opens-linux`: windows-2025 with an Ubuntu QEMU guest | `s1_intro`, `s2_work_both_ways`, `s3_permissions_and_off`, `s5_pause_stop_reconnect`, `s6_drop_without_duplicates`, `s8_linux_restart_reconnect`, `s7_quit_panic_revoke` |
| `b-linux-opens-windows` | `pair-linux-opens-windows`: the same pair, the guest opens | `b0_host_ready`, `b1_intro`, `b2_work_both_ways`, `b19_host_restart_work_in_flight` |
| `native-windows-to-windows` | windows-2025 | three pytest ids: two data folders on one runner under one account, over its own sshd, with a stand-in host command |
| `windows-ordinary` | windows-2025, nothing prepared | 62 pytest ids: the letter-role contract, two peer tests, the PowerShell parser test, stand-in-cmdlet firewall cases, read-only and temporary-file Setup and key-file checks, and 21 checks of the six reviewed fixes (below) |

### The six reviewed fixes, checked inertly

This is not a hands-on Setup. The 21 ids use fictional keys, records and rules, and none of them runs PowerShell, installs, sets up or undoes anything. Where a test needs the owner's approval, it is simulated inside the test process, so a pass says nothing about the real approval path. (The job that ran five tests on `windows-2022` and `windows-2025` with the runner's administrator token and such a stand-in for the owner is removed.)

What a test reads:

* **route**: the product's HTTP handlers, called in-process on files in pytest's temporary folder. Detection and the account are replaced; where a step would ask for elevation, a stand-in only writes its result file. On Windows the key-file ownership check is the real one.
* **writer**: the Python function that edits a key file, on bytes.
* **receipt**: the Python functions that keep the record of what Setup changed and decide what Undo may change.
* **script text**: assertions on the PowerShell the product generates.

| Fix | pytest id (file in `tests/`) | Reads | What has to hold |
|---|---|---|---|
| 1. Adding a key keeps the earlier ones | `test_win_hosting_api.py::test_a_key_file_another_account_can_change_is_refused_and_kept_whole[lines]` and `[empty]` | route | a key file reported as writable by another account is refused; the file, its folder and the record stay as they were |
| 1 | `test_win_hosting_api.py::test_a_key_write_that_is_not_an_addition_is_refused_before_any_record` | route | an edit that would change an existing line is refused before anything is recorded or written |
| 1 | `test_win_hosting_keys.py::test_writer_keeps_every_other_line_byte_for_byte` | writer | existing lines stay byte for byte and the new key follows on its own line |
| 2. Remove does not claim more than it did | `test_win_hosting_passkeys.py::test_removing_a_key_takes_out_only_the_line_ouroboros_added_and_says_only_that` | route | only the line Ouroboros added goes; other lines with the same key stay and are counted for the owner; if the count changed after the preview, the approval is stale |
| 3. Undo keeps a firewall rule someone changed | `test_win_hosting_script.py::test_undo_recognises_the_rule_setup_left_by_the_scope_windows_reports_for_it` | script text and receipt | *text:* Setup records a digest of the rule's scope, and Undo compares it before it removes or sets the rule. *Receipt:* the digest is stored, passed to Undo, and kept when Undo skips a changed rule |
| 3 | `test_win_hosting_script.py::test_a_rule_is_recognised_only_as_setup_left_it_and_a_record_without_that_keeps_it` | script text and receipt | *text:* Setup also records the rule's Enabled and Profile. *Receipt:* a record without them leaves the rule alone and the preview says so; a skipped rule stays recorded; a malformed record is refused |
| 4. A result that cannot be read yet keeps what Undo needs | `test_win_hosting_api.py::test_a_result_not_yet_read_or_recorded_stays_and_a_restart_settles_it_without_running_again[setup-custody]`, `[undo-custody]`, `[undo-state]` | route | the result folder stays, no new elevated step starts over it, and after a restart it is recorded without launching again |
| 4 | `test_win_hosting_api.py::test_a_setup_settled_after_a_restart_whose_folder_stayed_is_not_merged_again_after_undo` | route | a Setup recorded late is not merged into the record a second time after Undo |
| 4 | `test_win_hosting_api.py::test_a_full_recorded_steps_keeps_every_remaining_folder_and_holds_the_new_result` | receipt | with the list of recorded steps full, a new result is reported as not recorded instead of dropping an older step; a folder that cannot be read is not taken as gone; once there is room it is recorded, and no step is applied twice |
| 4 | `test_win_hosting_api.py::test_a_second_elevated_undo_no_longer_names_a_line_the_first_took_out[found0]` and `[found1]` | route | a repeated Undo no longer asks to remove a key line the first one removed |
| 2 | `test_win_hosting_api.py::test_an_undo_cut_off_by_an_error_takes_only_its_admin_key_edit_once` | route and receipt | after a later step fails, the known key edit is settled once, the error remains visible, and a retry does not remove another line |
| 4 | `test_win_hosting_api.py::test_the_switch_leaves_a_state_file_it_could_not_read_whole[on]` and `[off]` | route | neither switch position overwrites an unreadable receipt; after reading recovers the prior record is still there |
| 5. The 1 MiB limit counts the line being added | `test_win_hosting_api.py::test_a_key_file_is_written_only_while_the_result_can_still_be_read_and_undone[exactly-1MiB]` and `[1MiB-plus-1]` | route | a file of exactly 1 MiB after the addition is written and recorded; one byte more is refused and nothing changes |
| 6. Old copied commands do not change a computer that has changed since | `test_win_hosting_script.py::test_both_copy_blocks_recheck_the_facts_their_change_depends_on` | script text | both copied blocks carry the check of the facts they were built from; the account's own block runs it before it writes |
| 6 | `test_win_hosting_script.py::test_the_own_key_block_after_a_server_edit_comes_only_from_a_fresh_copy` | script text | when the elevated block installs or edits the server, no account block is given until Copy is pressed again; an account block that is given runs the full check before its first write |

**Real Windows PowerShell.** `test_win_hosting_script.py::test_the_powershell_parser_reads_every_generated_script_without_an_error` hands the generated Setup, Undo, detection, bootstrap and Copy texts to `Parser.ParseFile`, with a broken control text the parser must report. It checks syntax only. Other tests of this job execute PowerShell: the read-only detection, single script functions with stand-in cmdlets or on temporary files, and the key-file writer and its lock. No job runs Setup, Undo or a copied command.

**Suite B without the Setup button.** An administrator prepares the host the ordinary way, outside Ouroboros: the job's fixture step starts the runner's own sshd and puts the guest's per-run public key into `administrators_authorized_keys` with the documented permissions (the native job's preparation). `hostqual.py precondition` then only reads: `GET /api/windows-hosting/status` (hosting must still be off and the product must show the first connection), the guest's alias pinned to the host key the product shows, one login whose result is a category, and the stand-in `ouroboros.cmd` (the checkout with the host's data dir). Nothing is posted to Setup, the hosting switch, the approval or the key routes, and no trust row is written by hand. The door opens the supported way: the opener's `connect-ssh` runs `ouroboros link invite --remote` on the host over SSH; the host issues a v3 invitation under its own account and starts its TLS door, which admits connections while that invitation is live and, after a restart, while the unrevoked receiver link exists (`peer_door.tls_hosting`). If `b0_host_ready` does not pass, every other case is `BLOCKED`.

**The return of the accepted assignment after a restart** (`s8` with Linux restarting, `b19` with the Windows host restarting), once in each direction (`R1`, `R2`): the receiver's first round is held by a gate, the server stops with the sender's task running, and starts again. It passes only if the receiver has one task with the same id before and after, one acceptance and one delivery, the run id shown is the accepted one, the sender's whole result arrives (length and SHA-256), and the only thing resumed is the `saved_work_hold` (`coordinator.judge_item`). `check.py` again requires these numbers in the outcome: `whole`, `sender_completed`, `receiver_tasks == 1`, `acceptances == 1`, `same_receiver_task`, `deliveries == 1`, `runs_shown == 1`.

**By hand, outside this verdict:** the Setup button, the first owner approval, a passkey from a second device, add key A, add key B, remove key A. `manual/personal-keys.md` is the procedure in the ordinary UI; a read-only PowerShell line digest of the account's key file is taken on Windows before Setup; `manual/keycheck.py` on the test SSH client makes two fresh keys, pins the host key only if it matches the fingerprint on the Windows card (strict from then on), checks logins by category and compares the key file as line hashes against that original digest. The workflow summary lists it as not done by the run.

## When it passes

* The cases that ran are exactly the declared ones and every one is `PASS`. `FAIL`, `ERROR`, `SKIPPED`, `BLOCKED`, `NOT-PROVEN`, `NOT-RUN` and `INVALID` fail the suite.
* The runner's exit code agrees: 0 with every case passed. For Suite B the precondition's exit code is required too, and a failed precondition with a passing `b0_host_ready` is an infrastructure problem.
* The report or JUnit file is well formed: no repeated key, undeclared name, empty file or another suite's report.
* A case that moves synthetic text carries the numbers that show it; a `PASS` without them is `INVALID`.
* `FUNCTIONAL-PASS` needs all six jobs `success` and an outcome from every declared suite for the pinned product commit and this QA commit. A declared suite without an outcome is `NOT-RUN` and fails the verdict; no suite is skipped as "attended".

An SSH login leaves the process that ran it only as a category: `ok`, `auth_denied`, `host_key`, `network`, `timeout`, `other` (`keyflow.classify_ssh`). Only `auth_denied` shows a refused key; the others leave the step `NOT-PROVEN`. Key files are compared as ordered lists of line hashes, so two equal lines count as two.

## What leaves a runner

Per suite one `outcome-<suite>.json` (14 days): case ids, statuses, categories from fixed lists, durations, commit ids and transfer numbers (lengths, SHA-256, counts, booleans). `guest-image` (1 day): the Ubuntu image with the public checkout, `side.py`, `scripts.py`, `keyflow.py`; keys are made per run. Runner, precondition and pytest output stays in files on the runner.

## What the harness does to the pair

* Only the owner API requests in `side.py` `OWNER_API`; for hosting that is the read-only status. `/api/command` accepts only Panic. Two fixed synthetic notes.
* A dropped connection ends the SSH master the opener's own ledger records, through a handle or pidfd checked against the record; otherwise it signals nothing and the case is `NOT-PROVEN`.
* In the guest: one key, one alias to the runner, login checks; for the restart cases its test service restarts.
* On the Suite B runner: sshd started, one key line in `administrators_authorized_keys`, the stand-in `%LOCALAPPDATA%\Ouroboros\bin\ouroboros.cmd` (refused if one exists).

## Not run, and not proven

* The Setup button, the hosting switch, approvals in the app window or with a passkey, personal keys: only the manual procedure, and only when a person does it.
* A real elevated Setup or Undo on a live machine (installing the SSH server, writing the firewall rule, creating `administrators_authorized_keys`): no job does this. The six reviewed fixes are checked on fictional data only (see above).
* `b0_hosting_setup` (removed: it posted Setup and key routes without approval) and `b3`, `b5`, `b6`, `b12`, `b14`, `b16`, `b17`, `b20`: they exist in `hostqual.py` but are not in this limited version.
* `s4`, `b4` (requests the peer door must refuse), `n1`–`n3`, `b7`–`b11`, `b13`, `b15`, tamper, password-login, second-account and hostile-input tests, and every other test of the old whole-file jobs.
* Limits: runner accounts are administrators, so a standard account and UAC are not exercised in CI; one physical machine with a QEMU guest, no real LAN, firewall profiles, Windows 11, sleep, VPN or the packaged installer's `ouroboros` command; a scripted model stub with Safety off; an SSH process the product did not record would not be seen.

## Before publishing

* `product_sha` in `cases.json` must name the exact public commit under test. A tree id or moving branch name is not sufficient. Run `python3 functional/check.py source --repo <that checkout>` and check the UI labels in `manual/personal-keys.md` against the same version.
* Keep the set private until that SHA and the review are settled. IDs are edited by hand, never chosen by wildcard.
* Publish only to a branch named `qa/windows-peer-functional`, without a pull request: `.github/workflows/windows-peer-functional.yml` and `functional/` without `cases.historical-20261210.json` if it is not wanted. The push starts the run; the workflow asks for `contents: read` and no secret.

External dependencies: GitHub-hosted `ubuntu-24.04`, `windows-2025`; `actions/checkout@v4`, `setup-python@v5`, `upload-artifact@v4`, `download-artifact@v4`, `astral-sh/setup-uv` pinned by commit (uv 0.13.13); the Ubuntu noble cloud image (`current`), apt packages, MSYS2 QEMU, the product's `uv.lock`.

A failed case shows its id, status and category only; `run-out/` (report, `precondition.json`, CLI call log) stays on the runner.
