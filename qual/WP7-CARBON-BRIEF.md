# WP7 harness wiring — Gemini Carbon writer (file tools only)

Written by the coordinator (task df665beb3b310ade), 2026-12-09 16:30Z. Same text is the prompt of the Carbon run.

You are extending a GitHub Actions qualification harness that tests a Windows ↔ Linux peer feature on a real Windows runner. Work only by reading and editing files.

**HARD RULE — no commands.** Do not use any terminal / shell / run_command tool at all, not even ls, cat, grep, git or python. In this Antigravity build a refused command ends your session and loses your work. Use only the file view, file search and file edit tools. The coordinator compiles and runs the simulations after you finish.

Workspace: the project folder you start in. Harness: `research/90-windows-peer/qual/` (edit only files under this folder). Product (read only): `impl/ouroboros/`.

## Read first
`qual/WP7-RESUME.md` and `qual/WP7-BRIEF.md` (goal and rules), `qual/README.md`, `qual/windows-peer-qual.yml` (the workflow), `qual/coordinator.py`, `qual/summarize.py`, `qual/negatives.py` (how scenario judges are aggregated and how a run passes), `qual/side.py` and `qual/hostqual.py` (Suite B written by the previous session: setup through the product's hosting API, scenarios b2–b16 with pure judges). Windows-only test lists: `research/90-windows-peer/inbound/wp2/WP2-REPORT.md` … `inbound/wp6/WP6-REPORT.md` (§7/§9) and `research/90-windows-peer/review/inbound/fix1/FIX-REPORT-INBOUND-1.md`. The product's hosting API: `impl/ouroboros/ouroboros/gateway/win_hosting.py` and `impl/ouroboros/ouroboros/win_hosting.py` (another writer is changing these files right now: `interfaces` becomes a list of network profile id strings).

## Scope for this session (in this order)
1. **Wire Suite B** into `windows-peer-qual.yml` so one workflow run executes it on the real Windows runner against the Linux guest (the Linux side opens the link, the Windows side hosts it), with raw records saved into the `windows-peer-qual` artifact and judged strictly: any unknown, missing or skipped record is FAIL / NOT PROVEN, never PASS. Keep Suite A (the opener direction, green in run 47957271870) unchanged. Keep each job ≤120 minutes.
2. **Native Windows pytest steps** that run the must-pass Windows-only test lists from WP2–WP6 and the fix round with `--junitxml`, and a small judge (Python, in qual/) that reads the junit files and fails when any listed must-pass test id is missing, skipped, errored or failed. WP5's live tests need `OUROBOROS_REQUIRE_REAL_SSHD=1` and `OUROBOROS_WINDOWS_SSH_ALIAS` (recipe in WP5-REPORT §9); the WP6 mutating tests need `OURO_WIN_HOSTING_MUTATE=1` and run only on the disposable runner, serially.
3. **Simulation tests** for the new judge(s) in qual/ (pure Python, offline): true PASS, missing id, skipped id, errored id, junit file absent — each must judge correctly. Follow the style of the existing qual simulation tests.
4. **`qual/WP7-REPORT.md`**: progress table (done / left), how to dispatch the workflow, what each job proves, the must-pass list per job, and anything you could not wire.

Out of scope this session: the Windows↔Windows module and the WP6 legs on windows-2022 / group-restricted servers — list them as left in the report.

## Rules
Edit only `research/90-windows-peer/qual/**`; never edit the product; no push, no dispatch; strict judges (no path may report PASS without the real record); keep secrets out of logs (no tokens or private keys printed); follow the existing code style; plain neutral comments.

## Final answer (short)
Files changed/added, what a run of the workflow now proves, what is left.
