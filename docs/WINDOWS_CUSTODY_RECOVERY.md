# When a power cut blocks startup, updates or Continue on Windows

Use this only for an original, local, unshared desktop data folder on its original Windows installation. **Do not use it on a copy, a restored snapshot, a shared disk or a VM clone.** The machine comparison cannot distinguish a cloned system. Use the same Windows account throughout. This procedure needs no model, working server, Git or updater.

## Before starting

* Disable automatic launch at sign-in. Quit Ouroboros from the tray, including any other instance using this folder. Stop other writers, CLI jobs and installers. Leave them off through both steps. The server and ledger locks guard normal operation, but cannot exclude every independent writer.
* Back up the entire data folder privately outside the installation. Keep both that copy and the repair report. Never post either. **Reset removes the internal repair backups.**
* Extract a trusted complete Windows ZIP containing this command into a fresh folder. Do not start the app. Do not run this from the managed checkout (even importing the package can finish a pending code switch), or paste individual files into an old bundle with compiled Python files.

## Prepare

In PowerShell, adjust both paths. Use the exact absolute `root` from `state\install.json`, including case. Never select a task drive.

```powershell
$bundle = 'C:\Recovery\Ouroboros\_internal'
$data = Join-Path $env:USERPROFILE 'Ouroboros\data'
Set-Location -LiteralPath $bundle -ErrorAction Stop
if ((Test-Path .git) -or !(Test-Path .\ouroboros\custody_recovery.py)) { throw 'Wrong bundle' }
& .\python-standalone\python.exe -E -s -B -m ouroboros.custody_recovery --data-root "$data"
$LASTEXITCODE
```

This opens the locks (clearing the old server stamp) and, for proposed repairs and ambiguous zeroed foreground files, creates private backups. It changes no process record. Inspect the JSON:

* `files` are the proposed changes. `lost_lines` numbers physical lines from one. The tool removes only entirely NUL lines or UTF-8 object lines beginning with `{` where the JSON decoder expected more at the very end. A later startup may already have added a newline and more records. All surviving bytes must pass the normal strict reader and stay in order, even duplicate rows. Other ledger corruption needs separate investigation.
* A zero-length or entirely NUL foreground file is eligible only with corroborating **local** ownership for that exact ID and path. `held` names unresolved damage, not proof of running jobs. If `files` is empty there is nothing to apply, even if a backup was made.
* Save the full `receipt` outside the folder and copy `backup` privately. Its directory uses only the first 20 characters. Verify the originals there before continuing. The receipt binds the entire plan and a Windows boot, not permission to repeat a command.

Each preparation with damage to preserve keeps a new copy until manually removed. Budget for the entire affected ledger, the selected foreground files and a manifest with the matching ownership entries. For example, a 32 KiB ledger and two 512-byte records cost 33 KiB plus the manifest per preparation, before filesystem overhead.

## Apply

Only if you agree with the proposed changes, choose **Windows → Restart**. Sleep, closing the app or signing out is insufficient. Leave the app closed. Repeat the path setup and bundle check above, **not** Prepare, then:

```powershell
$receipt = Read-Host 'Receipt from Prepare'
if ($receipt -cnotmatch '^[0-9a-f]{64}$') { throw 'Invalid receipt' }
& .\python-standalone\python.exe -E -s -B -m ouroboros.custody_recovery --data-root "$data" --apply "$receipt"
$LASTEXITCODE
```

The command checks the installation, Windows machine and changed boot, file identities, plan and backup bytes again. It publishes the ledger in one replacement and retires eligible foreground files individually. `applied.json` records completion. Exit 0 with a report means no held records in this scan; 1 with a report means holds remain, even if some repairs succeeded. Exit 2, a missing report or an interruption means **inspect before doing anything else**. Changes can be partial. Keep all backups; prepare a new plan for remaining damage rather than restoring old files over new work.

## What remains uncertain

An old opaque foreground file may have no ownership copy. An administrator must independently establish what ran, for example from an intact pre-loss registration with the same unique ID, root and path. A filename, a PID, the current executor settings or absence from the index cannot establish locality. If locality cannot be proved, account for **every** possible backend, including remote Docker, and independently confirm termination. If any doubt remains, keep the file and hold. Only after that verification and a full Windows restart, still offline, may the operator isolate that one verified stale file outside the active directory, retaining its exact bytes and a record of the evidence. Never clear a directory, ownership index, Stop or Panic record to release a hold.

Open the app normally when safe. Previously requested continuations may now proceed. Check engine startup, update eligibility and each affected task separately. A stopped local process says nothing about whether it submitted a remote job or delivered a message. Reconcile those effects at the destination before any retry. The command does not start work, lift a stop, replace an owner's words or repair damaged mail, call history or logs. Preserve those originals too; a missing entry is not an empty history. An unreadable owner mailbox still refuses Continue.
