# WP7-RESUME — finish the real-Windows qualification stand (second session)

The first WP7 session ran out of subscription quota on 9 Dec at 08:39 UTC. Its work is on disk here, in
`research/90-windows-peer/qual/`, and must be kept:

- `side.py` — the Windows-side agent gained `/ssh_alias`, `/ssh_run`, `/tls_probe`, `/procs`, `/kill`, registry
  row facts and a pinned-TLS door probe. Suite A is untouched.
- `hostqual.py` — Suite B: setup through the product's Windows hosting API, guest reach, scenarios b2–b16 with
  pure judges (b9 impostor certificate, squatting judges, b10/b11 refusal visible on either card, b12 guest
  restart, b16 host Panic facts) and the 17 fixes the first session found in its own code.

Both files compile. Nothing else of WP7 exists yet.

## Read first

1. `qual/WP7-BRIEF.md` — the brief; its rules bind. Then `qual/README.md`, `qual/windows-peer-qual.yml`,
   `side.py`, `hostqual.py`, and `coordinator.py`, `negatives.py`, `summarize.py` as references for Suite A.
2. The product as it is now, in `impl/ouroboros`: `ouroboros/gateway/win_hosting.py`,
   `ouroboros/win_hosting*.py`, the peer modules. A fix round has just changed the hosting setup (receipts,
   Undo, Copy commands, key handling, staging folder, TLS door retry); `review/inbound/fix1/FIX-REPORT-INBOUND-1.md`
   lists what changed. Drive the product as it is now; the run will use the product's final head.
3. The Windows test lists in `inbound/wp2..wp6/WP*-REPORT.md` (sections 7 and 9) and in
   `review/inbound/fix1/FIX-REPORT-INBOUND-1.md` when it is complete.

## The coverage the run must give

An independent reviewer found that the hosting tests on this Mac use a fake host CLI and only
`send_peer_message`. On real Windows, Suite B and the Windows↔Windows module must show:

1. the installed CLI shim is what runs on the host (not a stand-in for the product CLI);
2. an assignment and its full result travel both ways;
3. after a host restart or a new door port, the same assignment id executes exactly once.

## What is left

- **Windows↔Windows module**: two installations on one runner, a v3 link opened from one to the other,
  assignment and full result both ways, Pause/Stop, revoke, reconnect after a host restart, strict judges.
- **Native Windows pytest jobs** with junit judges over the must-pass lists. A listed id that is skipped or
  missing counts as FAIL. The WP5 list needs `OUROBOROS_REQUIRE_REAL_SSHD=1` and `OUROBOROS_WINDOWS_SSH_ALIAS`
  (recipe in `inbound/wp5/WP5-REPORT.md` section 9).
- **WP6 mutating jobs**, disposable runner only, serial: windows-2025 as found; windows-2025 with a
  group-restricted (`AllowGroups`) foreign server, so test 9 runs; windows-2022 with our own install, so test 8
  runs. The must-pass ids are judged over the union of the legs.
- **Workflow jobs** in `windows-peer-qual.yml`, each at most 120 minutes: the Linux guest image job as before,
  Suite A unchanged, new jobs for Suite B, Windows↔Windows, the native lists and the WP6 legs; raw records go into
  the `windows-peer-qual` artifact.
- **Simulations** in `qual/sim/`: a test for each new judge, including the false-PASS cases (a judge must fail
  when the record lacks the proof).
- **`qual/WP7-REPORT.md`**: a progress table at the top, updated after each finished group; then what each job
  proves, the judges, the simulation results and what stays NOT PROVEN.

## Rules

- Edit only `research/90-windows-peer/qual/**`. Do not change the product; if the stand needs a product
  change, write it in the report.
- No push and no workflow dispatch: the coordinator pushes and runs it.
- Do the work yourself in this session; no sub-agents.
- This Mac is shared and busy: `py_compile` and the simulation tests only, no product test suites.
- Judges stay strict: anything unknown is FAIL or NOT PROVEN, never PASS.
