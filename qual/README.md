# Windows ↔ Linux qualification harness (#4963, PLAN.md §5)

Not part of the product. Push this folder to a QA branch `qa/windows-peer-qual` with
`windows-peer-qual.yml` placed at `.github/workflows/windows-peer-qual.yml`. The workflow qualifies the
product branch (`windows-peer-4963` by default, or `product_ref`) at one exact commit: the first job
resolves it, and both sides run that commit. The guest clones the public repository, so push the product
branch first.

## Topology
- **guest-image job** (`ubuntu-24.04`, KVM when the runner offers it). It boots the Ubuntu 24.04 cloud image
  once with a build seed. `guest/build.sh` installs packages, clones the commit, syncs the locked uv
  environment, byte-compiles everything, installs `qual-side.service` (not enabled) and powers the guest off.
  A smoke boot then uses the Windows job's own boot path (HTTP NoCloud seed, this run's keys, the side
  started, `/info` up, SSH with exact known hosts, the remote `ouroboros` CLI). The image is compressed and
  passed on as the artifact `guest-image`.
- **qual job** (`windows-2025`, no nested virtualization).
  - **Windows side**: the runner itself, with native CPython 3.12, the locked uv environment and
    `%SystemRoot%\System32\OpenSSH\ssh.exe`. `side.py --role windows` starts a keyless server from the
    repository's own E2E stand (`tests/system_e2e/harness.py`, base interpreter as in the repository's fixture)
    plus a scripted stub model.
  - **Native tests** before the pair starts: `tests/test_peer_door.py`, `test_peer_win_ssh.py` and
    `test_platform_tcp_owner.py` on this runner (`qual-out/native-pytest.*`). They include the native H2 proof
    (`test_r7_h2_native_*`, see n3) and the real pipe reads. The step is part of the verdict and fails unless
    both H2 tests ran and passed (`summarize.py --check-native`).
  - **Linux side**: that image under QEMU TCG. It has a real Linux kernel and real OpenSSH `sshd` with the
    product defaults. The guest only boots, installs this run's keys, fetches this run's `side.py` and
    `scripts.py` and starts `qual-side.service` (`side.py --role linux`, output to the journal and the serial
    console). The side installs `~/.local/bin/ouroboros`, so the CLI that Windows runs over SSH reaches it.
  - **Product path**: Windows connects to the alias `qualpeer`, which `ssh.exe` resolves to 127.0.0.1:2222;
    QEMU user-net then reaches the guest's sshd. Known hosts are exact and `StrictHostKeyChecking=yes`.
  - **Test control only**: the guest side's control port is forwarded to the runner's 127.0.0.1:2224. The
    product never uses it.
  - **QEMU** comes from the runner's MSYS2 (`mingw-w64-ucrt-x86_64-qemu`; `qemu-img` arrives through its
    dependency `qemu-image-util`) and is called by the full path in `QEMU_BIN`. `ucrt64\bin` stays off PATH
    because the same dependencies install `python.exe`, `curl.exe` and `openssl.exe` there. Chocolatey is only
    a 20-minute fallback.

## Files
| file | role |
|---|---|
| `prepare.py` | seeds and keys: `build` (image build), `smoke` (throwaway keys, smoke boot), `windows` (the run's keys, the alias, the boot seed) |
| `guest/build.sh`, `guest/qual-side.service` | the one-time image build and the guest side's unit |
| `side.py` | one side: server, stub model and a control API that answers `/info` from its first second; (round 16) it gives the stub the checkout's own row reader (`tests/system_e2e/harness.turn_texts`) and logs every stub request per conversation (`GET /turns`) |
| `watch.py` | `wait` for the sides with periodic evidence and per-phase budgets; `copy` logs with a shared read |
| `start_logged.ps1` | starts a long-lived process on Windows so that it outlives its step and keeps its output |
| `scripts.py` | named stub-model steps; a side's routes pick one by the tag in each conversation's own task, its first user message (round 15: a host notice such as the roster of other works quotes their tags and never picks a route; round 16: read as that row reader gives it, without the local host notice the product puts in front of the task), and `assign` keeps its accepted run per conversation and (round 16) ends when that run ended without the expected result |
| `coordinator.py`, `negatives.py` | scenarios and negative controls; `report.json` after each; (round 16) before each scenario and each s8 step the harness cancels its own tasks still live on either side and records them (`quiesce`) |
| `summarize.py` | the job summary (scenarios, then the native tests); `--check-native` gates the two H2 tests |
| `run-1/` | facts, logs and the artifact of qualification run 1 (bring-up failure) |

## When a run hangs or fails, read
- The **wait step** of the job log. Every 4 minutes, and at once on any failure, it prints each side's phase,
  error and server output, whether the Windows side's, QEMU's and the seed server's processes still live,
  what the guest's port 2222 answers, and the tails of `guest-serial.log` (kernel, cloud-init, the guest
  side's lines), `side-win.out/err`, `qemu.err` and `seed-http.err`. A failed phase or a dead process ends the
  wait at once, and so does a side that stays in one phase longer than its `--budget` (exit 4; the budgets are
  in the wait step). Every step that can hang has its own `timeout-minutes`, so a hang ends in the always-run
  collection steps and the artifact, not at the job limit.
- The **artifact** `windows-peer-qual`, which is always uploaded. It holds `report.json`, the guest serial log
  (copied with a shared read before QEMU stops and again after), `qemu.*`, `seed-http.*`, `side-win.*`,
  `win-server-stdio.log`, `lin-server-stdio.log` (round 16: the Linux server's whole output, every generation,
  up to 50 MB) and `guest-logs.txt` (the side's journal, cloud-init output and the guest server's output tail,
  read over SSH).
- The artifact `guest-image-logs` (build and smoke serial logs) when the first job fails.
- In `report.json`, a scenario that did not pass carries the Windows channel as the Circles card showed it at
  its start and end (`channel_at_start`, `channel_at_end`: state, reason, subreason, next retry), and
  `side_restarted` when a side process was not the one it started with.
- `side.py` prints its first line before importing the checkout. While starting it dumps all thread stacks
  every 5 minutes, and `faulthandler` reports native crashes.

## Scenarios (report.json, one record per scenario, saved after each)
| id | what is proven |
|---|---|
| s1_intro | Connect from Windows over SSH; matching 6 digits on both sides; confirm; channel up; exactly one owned System32 `ssh.exe` with `-L` and `-R`; the `-R` target is not the main port; descriptor published; the Windows card reaches `return_check_verified` (the product's own check that Linux reached the Windows door over `-R`) |
| s2_work_both_ways | W→L and L→W: assignment, `ask_sender` → `delegate_answer`, a 100 000-character result. The sender ends holding exactly the text the receiver produced: inline, or (round 13) through the product's bounded preview, whose whole staged payload the sender reads with `read_file` along `output_delivery.read_next` and checks against the artifact's own length and SHA-256. The judge compares the received text's length and SHA-256 with the receiver's script output; a missing fact fails. Synthetic file read attempt recorded |
| s3_permissions_and_off | each receiver with `may_start=false` refuses work with the typed code `peer_may_not_start` and creates no task; a message is saved with consciousness Off and wakes no model turn; `may_start` is restored even on failure |
| s4_owner_ui_isolation | `/api/state`, `/api/settings` and `/ws` through `-L` (to Linux) and through the `-R` socket (to Windows) are never 200/101 |
| s5_pause_stop_reconnect | paused link refuses a new letter; Stop of the sender's task reads back cancelled on Linux; Reconnect while Paused brings the channel up and keeps Paused |
| s6_drop_without_duplicates | (round 14) right after Linux accepted the letter, every owned `ssh.exe` is killed (`taskkill` rc 0; an empty kill list fails) and confirmed gone by a strict process read (PID and creation time); a new verified session comes up (another session id; round 15: a new `since` or PID alone is not one) on an owned `ssh.exe` that is none of the killed ones; Linux accepted the letter once (one task, one acceptance row, its letter id the accepted run); the sender completes holding the receiver's whole text for its accepted run; a fresh exchange both ways crosses the new session |
| n1_second_account | with the channel up (waited for, as in n3 and s7), a temporary non-admin account cannot read the descriptor or tokens, cannot bind the door's address `127.0.0.1:P` and gets no 2xx from the door with forged Host/Origin/XFF. If it can bind `0.0.0.0:P` (run 4: it can), that wildcard listener receives no connection while 3 Linux → Windows notes reach the door. A `-L` squatter gets 0 bytes while 3 Windows → Linux notes are sent (delivered or refused) |
| n2_config_forwards | `qualfwd` (the `qualpeer` alias plus `LocalForward 19999`; the harness first checks it signs in) is refused 400 `ssh_config_forwards`; nothing listens on 19999 |
| n3_door_port_held | three stops, each followed by a restart: the product's own Quit, an abrupt kill of the server tree, and `held`, the same kill while the harness keeps the tunnels' Job open so that the tunnel `ssh.exe` (their `-R` delivers to the door) outlive the server. Judged fail-closed (round 12): PASS needs a positive record of every element; a missing record, a failed read or an unexpected owner fails with its reason. Every PID the proof needs (the server, each owned `ssh.exe`) has a handle opened before the stop, so no reused PID passes for it; a refused `OpenProcess` fails. Each ~20 ms sample must read the TCP table and show `127.0.0.1:P` as the door's own: exactly one LISTEN row, under the server's PID (Windows keeps the dead creator's PID on it), or no row once every tunnel's exit is proven by its signalled handle (in the abrupt stop also inside its teardown window, round 17b: the server already signalled, no row of any owner on port P, every tunnel then alive signalled within 0.25 s; recorded in `abrupt.teardown_window`, unobserved is NOT PROVEN); the row never returns after it was free; no owned `ssh.exe` outlives the stop. In `held` the probe and the control each send their own random marker line, and a second account's `0.0.0.0:P` listener, bound after the kill, logs the line of every connection it accepts: exactly one accept, carrying the control's marker and its addresses, no probe marker, a count equal to its end record, and the window's events in order on one clock (non-decreasing: Python 3.12's `time.monotonic()` on Windows ticks about 15.6 ms). The table read while the probe is open shows exactly the server's `127.0.0.1:P` row, and the probe connection's other end carries the server's or a tunnel's PID (0, 4, another PID or no row fails). The row goes within 5 s of the tunnels, compared unrounded |
| s8_linux_restart_reconnect | (rounds 13 and 14) restarts of the Linux side while the guest, its sshd and the Windows server keep running. R1 to R5 stop the Linux server's process tree and start it again on the same data dir: R1 with Windows → Linux work in flight, R2 with Linux → Windows work in flight, R3 idle, R4 and R5 as a burst whose R5 stop must land while the restarted server boots with its door listening (up to three attempts, the first 6 s after R4's door was seen listening). R6 restarts the whole Linux side, its systemd unit (`systemctl restart qual-side.service` inside the guest, run only while the server boots with its door listening; up to three lead-in server restarts). In flight means the receiver's first model round is held by the stub's gate, so the letter was accepted and its work started. Each judged restart is proven by use: once the restarted door was seen listening and the server is ready, a fresh exchange both ways (Windows asks Linux and Linux asks Windows for a small whole result) is answered in both directions within 60 + 15 + 30 × slow seconds of the door's earliest listening time (the product's retry backoff cap, its 15 s check interval, the guest's SSH and CLI latency), with no owner API write on either side from the stop until the exchange starts, and the Windows card is `up` + `return_check_verified` + remote code check confirmed at the end. Whether the card showed the outage, and the sessions before and after, are kept as facts; an old card alone never counts. The work in flight must finish exactly once: one receiver task with the same id before and after, accepted once (by task and by letter id), the sender holding the whole result of its accepted run, delivered once over every request of the sender's conversation, one run id there. The product holds a crashed server's running work for an explicit Resume (`saved_work_hold`); the harness resumes that hold only, and work held for any other reason fails. Both places' standing and permissions (each place's own `peer` record) are read before and after every step and must be known and unchanged. Fail-closed: a missing or unreadable record fails. When the harness cannot create the condition (no R5 stop or unit restart landed in a boot) the scenario is NOT-PROVEN, never PASS. Per restart it keeps the card's timeline, owned `ssh.exe` PIDs before and after, both servers' output lines about the channel, its holder and the door, and the guest's journal. (Round 15) Every door read until the door listens is kept (`door_reads`; a connect that times out is unknown, never closed); a restart whose stop leaves an unconfirmed exit or whose start does not start is NOT-PROVEN; deliveries are counted by source (the tool call id, or a wait notice's `sleep_id`) and acceptance rows must name the accepted run; `remote_may_start` must be known in every reading; a Resume counts by the hold its own POST released (the server's `budget_hold_selected` row); R6 is proven by the stopped side's own receipt: with `KillMode=mixed` the side probes its door and its server's readiness after the SIGTERM and before it stops the server, and the new side shows it (`GET /stop_receipt`). A failed step no longer ends s8: each of R1 to R6 is judged in its own item (`problems`, `status`) beside its raw facts, the later steps still run while s8 has run less than 45 minutes, and a step that cannot start is recorded as not attempted (NOT-PROVEN); one failed step keeps the scenario FAIL. (Round 16) The bound now applies to the channel's return as host records show it (`channel_back`: the Windows server's own log line of the link's verified rise, the card's first new verified session, or its first verified read after a drop it showed, each at or after the door's earliest listening) and to the restarted server's readiness; the exchange after them answers both ways within its own budget, 240 × slow s from its start (`exchange_budget_s`), with each direction's observed latencies kept and never judged (`latency`). Without such a record, or with a late readiness, both replies must arrive within the bound as before. A step's work in flight runs whenever its exchange answered both ways within that budget, and what each sender waiting across a Linux stop was shown afterwards is kept unjudged (`sender_observations`) |
| s7_quit_panic_revoke | (round 14) right before the Quit and right before Panic, one consistent observation: the channel up in one session (the same session and `since`) around a strict process read that names an owned `ssh.exe`. The product's Quit finishes by itself and a strict read then shows no owned `ssh.exe` and none of the observed ones (PID and creation time); restart reopens the confirmed link; Panic ends the server by itself with exit code 99 and the same read within 30 × slow seconds shows its `ssh.exe` gone; restart after Panic does not reopen; Revoke answers 200, removes the descriptor and leaves no owned `ssh.exe`. A failed process read fails the stage and never counts as an empty list; (round 15) a row of an observed PID whose creation time comes back null counts as still running, and the CIM rows are kept in report.json. An unrelated `ssh.exe` and a mimic whose command line names the link survive Quit, Panic and Revoke |

## Verdict and short gate runs
`report.json` carries `verdict` and `verdict_reason`, and the job summary's first line shows both. A scenario
ends PASS, FAIL or (round 14) NOT-PROVEN, when the harness could not create the condition it tests; NOT-PROVEN
is never a pass. PASS: every required scenario ran and passed. PARTIAL-PASS: the workflow input `only` selected
some scenarios and each of them passed. FAIL: anything else, also a NOT-PROVEN scenario or a name in `only` that
is no scenario (then nothing runs). The coordinator exits 0 on PASS, 2 on PARTIAL-PASS and 1 otherwise. The
summary and the artifacts are written either way; the Verdict step then fails the job on any non-zero exit and
on the native step, so a PARTIAL-PASS job is red and does not qualify the pair; the run of record runs every
scenario. Short gate run for the restarts: `only=s1_intro,s8_linux_restart_reconnect`.

## Disclosed limits (also written into report.json)
- The models are a scripted keyless stub, so live model judgment and Safety decisions are not tested.
- The pair is one runner with a TCG guest. WAN, NAT, VPN, sleep/wake and Windows↔macOS are not covered.
- The coordinator stretches only its own waits for the emulated guest (`--slow 4`). The product keeps its own
  timeouts, such as 30 s for the remote CLI during Connect. `report.environment` records the guest's
  measured SSH and CLI latency, so a timeout caused by the emulator can be told apart from a product defect.
- Circles is driven through its owner HTTP API, not by clicks. The browser copy is covered by
  `tests/test_peer_intro_browser.py`.
- The Windows side runs as the runner administrator. The second account in n1 is non-admin. A frozen
  packaged build is not exercised.
- n3 forces no "unconfirmed SSH stop". The branch where the port stays bound after shutdown is covered by
  `tests/test_peer_door.py` only.
- n1 measures what a wildcard listener of another account receives while the door listens. That the door's
  address outlives the process that bound it, for as long as a tunnel `ssh.exe` holds its handle, is shown by
  n3's `held` stop and the native tests, not by n1.
- S6's drop moment is best effort. Not covered: a door crash killing `ssh.exe` (PLAN negative 4) and the
  manual v2 invite flow.
- The guest's package automation is masked for the run (round 12), so the Linux side no longer restarts by
  accident. s8 restarts the Linux server on purpose. It restarts the server process only: the guest does not
  reboot, its sshd and network stay up, and the Windows side is never restarted. Its works in flight are
  held at the receiver's first model round; a stop inside a tool call or between rounds is not forced.
- After a restart the product holds the crashed server's running work for an explicit Resume. s8 presses that
  Resume as the owner would and records it; an automatic return of that work is not what s8 shows.
- While a sender's newest result says the channel is down now, its scripted model waits 15 s before the next
  call (s8 only); the product's answers are never changed.
- If the channel is still down when s8 ends (s8 has failed then), the harness presses the owner's Reconnect
  once, after every restart's window, so s7 starts connected.
- s2's reading of the staged payload is scripted. A live model's choice to read the whole payload is not
  qualified.
- No run so far recorded which PID real Windows shows on the probe connection's other end while it waits at
  a listener nobody accepts on (Microsoft documents none). If it is 0, 4 or none, n3 fails `held` instead of
  passing it.

## Run 1 (bring-up failure, no scenario ran; facts in `run-1/`)
- **Windows side.** It was started with `Start-Process -Redirect…`, left both output files empty and was
  gone at the job's end. QEMU and the seed server, started by plain `Start-Process`, were still alive. Now
  it starts through `start_logged.ps1`, prints at once, answers `/info` while starting, and its PID is
  watched.
- **Guest.** It installed everything under TCG and was not up in 75 minutes. The image is now built in the
  Linux job. The serial log was missing because `Copy-Item` reads with `FileShare.Read`, which QEMU's open
  write handle refuses. `watch.py copy` reads with sharing, before QEMU stops and again after.

## Run 2 (never reached the guest)
GitHub run 47668775707, harness eaacbfa3, product 549fb1fa. The guest-image job passed. The Windows job sat
3.5 h in `choco install qemu -y --no-progress | Out-Null` (no step timeout, output discarded) and was
cancelled. QEMU now comes from MSYS2, Chocolatey is a bounded fallback that keeps its output, and the wait has
per-phase budgets.

## Run 4 (first native intro passed; classification corrected in round 7, `review/FIX-REPORT-6.md`)
GitHub run 47707738473, harness f2cf70fb, product a2186a7e. PASS: s1, s4, s6, n2, n3. Of the five failures:
- **s2, s3.** The harness read the wrong fields. The stub read `body_text`, which holds the system prompt and
  every tool result but never the assistant's own tool-call arguments; the receiver re-read the file forever
  because `read_file` shows `runtime_data:<relative path>`, never the absolute path it looked for. s3 looked for
  a `"code"` key that product refusals do not have (`"reason"`, `"refusal_code"`). s2 also checked the sender's
  own short final for 100 000 characters.
- **s5.** Only the timeout waiting for the Linux question is confirmed. A harness cause is plausible (its
  `expect="never"` matched the system prompt). s2, s3 and s5 stay unverified on a2186a7e.
- **n1.** The harness required every bind to fail, while Windows lets another account bind `0.0.0.0` beside the
  door's exclusive `127.0.0.1` listener; the delivery check was never reached. The first assert also discarded
  the evidence.
- **s7.** A harness kill-timing error and a real general product limitation. Panic answered 200 and the harness
  killed the server 0.3 s later, before Panic wrote `state/panic_stop.flag` and the saved controls (they come
  last, just before `os._exit(99)`); after the restart SSH opened again. The limitation is the same on every
  platform and is tracked outside this PR.

Changes for run 5: scripts per task by a tag in the task text (`Ctl.route`), refusals by the product's keys,
an expected word only in tool results, "already called" from the assistant's own tool calls, a step cap and an
anti-spin guard; s7 waits for the server's own exit (`/wait_exit`, rc 99); n1 measures the wildcard listener
during Linux → Windows notes; s1 waits for `return_check_verified`; s4 keeps the door's 403 body; s6 checks the
result; each scenario saves both sides' stub transcripts under `transcripts/`; `environment.ssh_version` records
the System32 client's `-V` banner, which run 4 did not keep.

## Changes for run 6 (round 7)
- **Native tests** (see Topology): the product's three Windows test files run on the runner before the pair,
  as part of the verdict. The two native H2 tests must run and pass.
- **n3** now asserts the abrupt kill too. Every tunnel `ssh.exe` holds its own handle to the door listener, so
  the port must stay listening while any of them is alive. "Alive" is the exit code still 259 (STILL_ACTIVE),
  read through a handle opened before the stop: Windows sets it when the last thread ends, before the process's
  handles close, and psutil's "process exists" also counted an exited `ssh.exe` whose object a Job or Popen still
  referenced. Violations count only tunnel `ssh.exe`; every owned one must be gone after the stop and the port
  free. Evidence is written as it is gathered.

## Runs 7 to 9; changes for the next run (round 12, `review/FIX-REPORT-8.md`)
QUAL-7: GitHub run 47748426921, harness 2f5ed571, product c96706eb. PASS s1, s3, s4, s5, s7, n1, n2, n3; FAIL
s2, s6 (`TimeoutError: timed out`); native tests 234 passed, 7 skipped, 2 failed (stale on Windows, fixed in
product 7c045252). QUAL-8: run 47753952018, harness f7e92f7e, product 7c045252. PASS s1, s3, s4, s5, n2, s7;
FAIL s2, s6 as before, n1 (`StopIteration`), n3 (channel not up within 960 s); native tests 241 passed,
7 skipped, 0 failed. QUAL-9: run 47758844962, harness 6541ceae, product bf4ef887. PASS s1, s3, s4, s5, n1,
n2, n3, s7; FAIL s2, s6 as before; native tests 241 passed, 7 skipped, 0 failed.
- **s2, s6 (all three runs): harness.** The sender's `delegate_wait` slept and the product delivered its output in
  the next request as one user-role notice, the question between `[BEGIN_TASK_WAIT_OUTPUT]` and
  `[END_TASK_WAIT_OUTPUT]`. The step read questions only from tool results and wake notices, so it called
  `delegate_wait` again on a question already shown; the run parked and the sender slept until the
  coordinator's read of `/wait` timed out. `asked()` and `assign()` now read that notice, only between the
  markers. `side.py /wait` answers within its window plus 30 s, with the task's current row when it did not
  end, and the coordinator reads it with 120 s to spare.
- **n1, n3 (QUAL-8): no harness regression.** Their code was the same as in QUAL-7, where both passed. In
  QUAL-8 the guest's systemd restarted the Linux side five times during s6's hang (06:34:17 to 07:07:22), and
  the Windows channel was still down when n1 started and through n3's wait; QUAL-7 got three such restarts.
  The restarts fall in Ubuntu's apt-daily-upgrade window. The boot seed now masks the apt timers, services
  and unattended-upgrades before the side starts, and the log step collects their state. n1 waits for the
  channel and names a missing descriptor. Why the Windows channel did not return for at least 34 minutes
  after the last restart is open: no record kept the card's reason. A freshly started Windows server tried
  again at once: the Panic record of s7's restarted server (07:43:53, `win-server-stdio.log`) lists an owned
  `ssh.exe`, pid 1240, four seconds after that server was ready. In QUAL-7 the channel was up for n1, n3 and
  s7 after two restarts during s6, and in QUAL-9 for every scenario after s2, during which the side restarted
  five times (06:26:22 to 06:55:26). Each linked scenario now records the channel's state at its start and,
  when it fails, at its end.
- **s7 (QUAL-8) passed without its proof:** `owned_before_quit` was empty. It now requires the channel up and
  an owned `ssh.exe` right before the Quit and right before Panic.
- **n3:** the fail-closed judge described in the table (Astra R10 and R11 findings).

## Runs 10 and 11; changes for the next run (round 13, `review/FIX-REPORT-9.md`)
QUAL-10: GitHub run 47766033329, harness e3920cee (round 11), product bf4ef887. PASS s1, s3, s4, s5, n1, n2,
n3, s7; FAIL s2, s6 on the stub error round 12 fixed; native tests 241 passed, 7 skipped. Its n3 ran the old
judge, so that pass does not count. QUAL-11: GitHub run 47784652216, harness 73cf62d5 (round 12), product
bf4ef887. PASS s1, s3, s4, s5, s6, n1, n2, n3 (fail-closed judge), s7; FAIL s2 only; native tests 241 passed,
7 skipped, 0 failed. The channel stayed up through every scenario.
- **s2 (QUAL-11): harness.** Both directions ran, each receiver got the clarification and read its file. The
  100 000-character result arrived as the product's bounded preview (`complete=false`, 11 754 and 11 819
  characters inline of 103 856 staged), with the whole payload staged on the sender and the documented
  `read_next` pointer to read it. The scripted sender stopped at the preview, and the judge saw only the
  product's counts. The sender now reads the whole staged payload along `read_next` and checks it against the
  artifact's own length and SHA-256; the judge compares the length and SHA-256 of the text it holds with the
  receiver's script output. This is the shared letter layer, the same between two POSIX peers. The record's
  `question_seen` reads false because the receiver's question sits in its own tool-call arguments, which the
  recorded texts do not hold; it is not judged.
- **Linux restarts: s8** (table above). Run 8's record does not settle why the Windows channel stayed down.
  After the fifth restart (07:07:22, door listening 07:07:54) the long-running Windows server raised no
  channel for 36 minutes and wrote no line from 06:25:07 until its Quit at 07:43:45. The Windows server that s7
  restarted had a holder with `ssh.exe` pid 1240 four seconds after it was ready, so the link's stored state was
  intact: a set `remote_unknown_at` or a revocation keeps a new holder from starting. The old holder was stuck
  in memory, either parked by a failure it treats as not retryable (it then waits for the owner's Reconnect
  only) or blocked inside a step; no log says which. The Windows card shows that state (state, reason,
  subreason, `next_retry_at`, `last_check`), and s8 records it every 2 s, so a repeat names it.
- **Verdict:** PARTIAL-PASS for a run that selected scenarios, FAIL for an unknown name (see Verdict above).

## Run 15; changes for the next run (round 16, `review/FIX-REPORT-13.md`)
QUAL-15: GitHub run 47885309324, harness 277dd993 (round 15), product 8a8155be. PASS s1, s2, s3, s4, s5, n1, n2,
n3, s7; FAIL s6, s8, both from the harness (`run-15/RUN-15-ANALYSIS.md`). The channel carried every letter, and
in s8 it was back 7–12 s after each Linux door listened.
- **Routing.** On the loopback route the product opens a conversation's first user message with the local host
  notice, and the notice's list of running works names the side's own exchange sender and its ASSIGN tag. The
  stub read that tag first, so receivers delegated back instead of answering (two ping-pong chains in s6). The
  stub now reads the task as the stand does, without that notice, and tries LETTER before ASSIGN.
- **Spin.** A sender whose run ended `cancelled` with no result waited again until its step cap. It now ends,
  naming the run's state.
- **Leftovers.** Tasks of an earlier scenario still running met the next scenario's scripts. They are now
  cancelled, with their children, before scripts change; the run waits up to 60 × slow s and records them.
- **s8 budgets.** See the s8 row; the bound itself is unchanged (195 s at slow 4).
- **Evidence.** The Linux server's whole output is collected (`lin-server-stdio.log`), each side's stub logs its
  requests (`/turns`), and s8 keeps the exchange latencies and what waiting senders saw at each Linux stop.

## Run 16; changes for the next run (round 17b, `review/FIX-REPORT-13.md`)
QUAL-16: GitHub run 47906862664 ran the round-15 harness on product e0e360f8 (`run-16/RUN-16-FACTS.md`).
- **n3 abrupt.** One sample read no `127.0.0.1:P` row at 0.531 s while tunnel `ssh.exe` 6056 still looked
  alive. 6056 read signalled at 0.562 s, and no row of any owner was left. Windows closes a terminating process's
  handles before it signals the process object, so the inherited listener closed first. Round 12's docstring had
  this order reversed. In the abrupt stop only, such a sample is now tolerated when three things hold: the server
  read signalled just before that sample's table read, the table showed no row of any owner on port P, and every
  tunnel alive at that sample read signalled within 0.25 s. Tolerated samples go to `abrupt.teardown_window` with
  their timings, beside the tunnels' Job membership read before the kill (recorded, not judged). A condition proven
  false is a violation. One left unobserved makes n3 NOT PROVEN, never PASS. The graceful and held stops are
  unchanged. QUAL-16's own record does not hold the server's state at 0.531 s, so this rule gives it NOT PROVEN.
- **n1.** The first note's task (34abdbac, `[N1D-0]`) waited 720 s for a worker. The Linux side was running 10
  tasks left over from s6 with `OUROBOROS_MAX_WORKERS=4`: the L2W sender `[S6X-L2W-ASSIGN]` and nine `letter-`
  tasks. The round-16 cleanup before each scenario cancels all of them (FIX-REPORT-13, Round 17b).
