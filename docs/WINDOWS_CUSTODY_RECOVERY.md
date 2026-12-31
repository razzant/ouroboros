# Windows: after an interrupted write

Start Ouroboros normally. This applies to builds containing the recovery code. A build which cannot apply its own update needs a newer build from the usual distribution channel. Keep the data folder; do not delete the ledger, command files or engine locks to get past a refusal.

## What the server does

Once it holds the data folder lock, before new workers or engine discovery, the server checks `state/process_ledger.jsonl` (up to 8 MiB). A pending Panic takes priority: on that manual return, recovery may need another ordinary application start. A healthy ledger is not rewritten. A record consisting entirely of NUL bytes, even the whole file, can be separated automatically if the remaining records pass the strict reader. A partial JSON object, mixed damage, unreadable ownership set, unavailable local Windows witness or sharing failure can leave the file for inspection instead. This is for a private installation on a fixed local volume, not shared storage or cloned running machines.

Before replacing the ledger the server saves the original and a plan privately, flushes and checks the copies and compares the live file under the append lock while Windows denies writing. There is no unlocked replacement fallback. A simultaneous append can cause a refusal; try the next ordinary start. A stop before publication leaves the old ledger; a stop afterwards leaves a header and the surviving rows together. An abandoned plan is not a receipt. A flush cannot guarantee the filesystem or hardware survived another power cut.

**A repaired file is not proof of exit.** The server can reconnect to its authenticated Claudexor or start through normal engine election. If the daemon row was lost, an independent matching registration in `state/owned_processes.json` or its pending records can restore it only after a live birth check. No automatic kill on a timeout. No takeover of a foreign home. A legacy engine can still refuse startup on its own stale lock. Neither a port nor a file name authorizes signalling a PID. If both copies are gone, attachment can work without a verified stop handle; stopping remains unconfirmed.

The `windows_custody_gap` line keeps full-inventory decisions conservative. Apply and Restore can refuse before interrupting work. Continue, Reset, file cleanup and recovery of old task files can also remain held. **Restart Windows, then open the same installation again** to exclude old local writers. This may require a further restart even after a power cut: the first observation of lost records is not a timestamp of the damage. Sleep or restarting just the app is insufficient. A change of Windows start count only retires this hold on the matching Windows installation, data path and installation ID. Earlier moves recorded in `copied_from` alone do not forbid repair. Moving a profile with an outstanding gap does not discharge it.

## A separate command hold

A damaged `state/workspace_executor_processes/foreground-*.json` stays in place. A new bound command's name carries short task and root selectors with a checksum. A nonmatch can exclude unrelated work even if the command never reached the ownership set. A collision can hold extra work. For a legacy UUID name only a fully zeroed file with a consistent, still registered local ownership copy can exclude another task. Ambiguous cases can hold everyone. These checks do not prove completion, clear other holds, authorize retries, or establish that a remote command stopped. A local Windows foreground registration flushes its private file before publication. Panic does not wait for that flush.

## Inspect offline

Quit Ouroboros. Keep a private copy of the affected data. In PowerShell, from that **copy** of the data directory, these read-only commands show the latest reports and compare a backup to its plan:

```powershell
Select-String -Path .\logs\supervisor.jsonl -Pattern 'process_ledger_recovery' | Select-Object -Last 3
Get-ChildItem .\state\custody-recovery -Directory
# Replace NAME with the backup directory from the report.
$p = '.\state\custody-recovery\NAME'
$plan = Get-Content -Raw "$p\plan.json" | ConvertFrom-Json
(Get-FileHash "$p\process_ledger.jsonl" -Algorithm SHA256).Hash -eq $plan.original_sha256
$plan.lost_lines
Get-ChildItem .\state\workspace_executor_processes -Filter 'foreground-*.json' | Select-Object Name, Length
```

A successful comparison verifies only that saved copy. New workers can have appended since publication. Do not copy the backup over the running ledger. If recovery is unconfirmed or a command is still held, reconcile the named operation with the actual backend and its task history before deciding what can be repeated. Bring the version, failure code and redacted counts to support, not private files. This procedure does not reconstruct missing snapshots, source edits, messages or command results.
