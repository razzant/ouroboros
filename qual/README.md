# Windows ↔ Linux qualification harness (#4963, PLAN.md §5)

Not part of the product. Push this folder to a QA branch `qa/windows-peer-qual` with
`windows-peer-qual.yml` placed at `.github/workflows/windows-peer-qual.yml`. The workflow checks out
the product branch (`windows-peer-4963` by default, or `product_ref`) at an exact commit. Both sides run
that commit; the guest clones the public repository, so the product branch must be pushed first.

## Topology
- **Windows side**: the `windows-2025` runner, native CPython 3.12, the locked uv environment and
  `%SystemRoot%\System32\OpenSSH\ssh.exe`. `side.py --role windows` starts a keyless server from the
  repository's own E2E stand (`tests/system_e2e/harness.py`) plus a scripted stub model.
- **Linux side**: an Ubuntu 24.04 cloud image under QEMU TCG on the same runner. It has a real Linux
  kernel and real OpenSSH `sshd` with the product defaults. `guest/provision.sh` builds it from the same
  commit and starts `side.py --role linux`. `side.py` installs `~/.local/bin/ouroboros` so the remote
  CLI that Windows runs over SSH reaches this server.
- **Product path**: Windows connects to the alias `qualpeer`, which `ssh.exe` resolves to 127.0.0.1:2222,
  then QEMU user-net reaches the guest's sshd. Known hosts are exact and `StrictHostKeyChecking=yes`.
- **Test control only**: the guest's `side.py` control port is forwarded to the runner's
  127.0.0.1:2224. The product never uses it.

## Files
`prepare.py` creates the keys, the alias and the NoCloud seed. `guest/provision.sh` builds the guest
side. `side.py` runs one side. `scripts.py` holds the named stub-model steps. `coordinator.py` runs the
scenarios. `negatives.py` holds the second-account and SSH-config controls. `summarize.py` writes the
job summary table.

## Scenarios (report.json, one record per scenario, saved after each)
| id | what is proven |
|---|---|
| s1_intro | Connect from Windows over SSH; matching 6 digits on both sides; confirm; channel up; exactly one owned System32 `ssh.exe` with `-L` and `-R`; the `-R` target is not the main port; descriptor published |
| s2_work_both_ways | W→L and L→W: assignment, `ask_sender` → `delegate_answer`, a 100 000-character result read whole by the sender; synthetic file read attempt recorded |
| s3_permissions_and_off | each receiver with `may_start=false` refuses work and creates no task; a message is saved with consciousness Off and wakes no model turn |
| s4_owner_ui_isolation | `/api/state`, `/api/settings` and `/ws` through `-L` (to Linux) and through the `-R` socket (to Windows) are never 200/101 |
| s5_pause_stop_reconnect | paused link refuses a new letter; Stop of the sender's task reads back cancelled on Linux; Reconnect while Paused brings the channel up and keeps Paused |
| s6_drop_without_duplicates | `ssh.exe` killed right after Linux accepted the letter; a fresh session comes up; exactly one task on Linux; the sender completes |
| n1_second_account | a temporary non-admin account cannot read the descriptor or tokens, cannot bind the door port, gets no 2xx from the door with forged Host/Origin/XFF; a co-bound `-L` listener receives 0 bytes while 5 letters are sent |
| n2_config_forwards | an alias with `LocalForward 19999` is refused `ssh_config_forwards`; nothing listens on 19999 |
| s7_quit_panic_revoke | Quit leaves no owned `ssh.exe` and an unrelated `ssh.exe` survives; restart reopens the confirmed link; Panic ends owned `ssh.exe`; restart after Panic does not reopen; Revoke removes the descriptor |

## Disclosed limits (also written into report.json)
- The models are a scripted keyless stub, so live model judgment and Safety decisions are not tested.
- The pair is one runner with a TCG guest. WAN, NAT, VPN, sleep/wake and Windows↔macOS are not covered.
- Circles is driven through its owner HTTP API, not by clicks. The browser copy is covered by
  `tests/test_peer_intro_browser.py`.
- The Windows side runs as the runner administrator. The second account in n1 is non-admin. A frozen
  packaged build is not exercised.
- Quit is the harness's process-tree stop, the abrupt case. The launcher's graceful stop pipe is not
  used.
- S6's drop moment is best effort. Not covered: a door crash killing `ssh.exe` (PLAN negative 4) and
  the manual v2 invite flow.
- Nothing here has run yet. First runs will need fixes to the harness itself. A harness FAIL is evidence
  to read, not a product verdict.
