# 1. High-Level Architecture

What runs where, in the desktop app, as a Linux service or on Android: launcher, server, supervisor, the workers in which I think, the folder with all I know. Page, command line and phone reach me through one gateway. The server must do little, as everybody waits for it (§5); the launcher can repair a start only while it can be loaded itself (§2). My modules: §1.1 to §1.3.

### Runtime topology

In the desktop app `launcher.py` is the outer program: it shows the window, starts and restarts the server and cleans up after it. `server.py`, part of my body, serves the gateway and runs the supervisor, which gives tasks to a pool of worker processes, where I think. A live voice call, and a turn whose worker cannot start, run in the server itself. The default container, Colab, an installed Python package and a start from source run `server.py` without a launcher. The shared engine, Claudexor, runs outside coding agents such as Codex for me and keeps their accounts; the cleanup of a server or a worker spares it (§6.9, §9).

**A message** of my human goes from the page over the WebSocket to the gateway. The supervisor saves it and gives the turn to a worker; tasks I start there wait for other workers. The server saves my answer and sends it to every open page (§5, §6.1).

**Starting the server.** The launcher waits for it without a deadline while it lives. Before it starts one again, it looks whether a Panic, my human's emergency stop, is in force, and makes sure that the previous server has ended. After five unexpected ends within 120 seconds it gives up. A start by my human lifts a Panic, an automatic one does not (§2, §9).

**One server for one data folder,** because two would write to the same data. Every server holds `state/server.lock` for life. Holding it counts, not the file, which must not be deleted. A second server refuses: "another Ouroboros server serves this data directory". If the launcher cannot confirm the end of the server named in `state/server_process.json`, it starts none: look at that process before you delete the record.

**Processes I start** enter `state/process_ledger.jsonl`, ordinary commands their own records. After a crash the next server ends orphaned ledger entries only by proven identity. Signal observations reuse the measured tree (§9).

**Starting at sign-in** is my human's choice (§3.2) and is kept only in the system's own entry. Such a start lifts neither a Panic nor a saved Pause. The system is not told to restart me, because the launcher does that, and a second owner of restarts would undo a Quit. While work runs, the server asks the computer not to fall asleep; a closed lid still does it (§5.1 "Keeping the computer awake").

Code: `launcher.py`, `server.py`, `server_entrypoint.py` (the lock), `launcher_server_reaper.py` (servers left behind), `process_custody.py`, `desktop_autostart.py`, `packaged_cli_install.py`, `stay_awake.py`.

### Android host (experimental)

On an ARM64 phone rooted with Magisk the same Python core runs in a Linux chroot, with the same interface and updates (§8); `docs/ANDROID_INSTALL.md` covers installation and recovery. The Android app shows my interface and offers me a fixed list of operations on the phone. The list does not limit me, because `android-exec` runs any command as root. After a reboot and the first unlock the app asks for an automatic start, which leaves a Panic in force.

Before a start of the server the launcher builds a missing version of the app on the phone, for at most an hour; until that ends there is no server. If this fails, an ordinary start goes on and logs `native_update_failed`, so a server that answers proves nothing about the app; at the first start of an update the failure can roll the update back. A delegated run is refused when the phone's kernel cannot run the sandbox of its access profile.

Code: `android/install.py`, `android/host/build.py`, `android/provision/runtime.py`, `launcher_bootstrap.py`, `runtime_limits.py`.

### Platform substrate

**Locks.** Temporary locks expire by age or owner death. A Windows reader can prevent deletion. Early recovery while the owner lives needs its completed stamp and a fresh `LockFileEx` or `flock` on that file. Without kernel locks, only one process can create the name but the kernel does not protect the hold. Callers may refuse these name-only locks; the server must for its data folder. Never proceed on refusal or loss of a hold.

**Processes.** Their numbers are reused, so a process is known by its birth, the time it was started. One whose identity cannot be settled is spared: its row stays, and nothing signals it. The few paths that still signal without this proof are defects, not examples (§9 "Process custody"). A command's result comes back when the command ends, even if some of its processes still run, unless one of them holds its output open; the host sees to their end later, for example when the task finishes, but on Windows it can stay unknown.

Code: `platform_layer.py`, `platform_lock_stamp.py`, `process_identity.py`, `tools/shell_process.py`, `node_runtime.py` (the pinned Node).

### Gateway Boundary v1

Clients reach me only through `ouroboros/gateway/`. `ouroboros/gateways/` is the opposite direction, thin adapters to outside services (DEVELOPMENT §13). A handler calls the module responsible for the matter and repeats none of its rules, so that all clients meet the same ones. The interface imports none of my code: `GET /api/contract` publishes routes and shapes, `docs/CLIENT_CONTRACT.md` says what they mean, enough to write another interface.

When a change of settings fails, the answer says in `saved` whether the values are stored; `null` means unknown. If they are, look at the step it names and do not send the change again (§7.1).

Code: `gateway/owner_settings.py`; `gateway/files.py`, `gateway/host_service.py` and `gateway/peer_letters_api.py`, which guard rights of their own; `web/modules/api_client.js`, `web/modules/ws.js`.

### CLI / Headless Boundary

`ouroboros/cli.py` is a client of the gateway. `run` starts a root task through `POST /api/tasks` and writes the answer, or with `--patch` the patch, to stdout. An admitted task goes on when its client stops waiting. If the server cannot confirm that the task was saved, it answers 503 `unconfirmed` with the id: the task may run, even if a look for that id answers 404. Send it again only with the same id, which can never start it twice, never with a new one.

If some attachments are refused, the task starts without them, unless the caller sent `allow_partial_attachments=false`; `attachment_manifest` gives the reasons. An attachment is opened only from the task's own copy, never at a path on the computer. `workspace_patch.json` names what a patch leaves out, such as an untracked `.env` or a new file over 5 MiB.

**Exit codes.** 0: completed, files delivered, no error, limit, missed goal or unclear verdict, but perhaps nobody judged it, or only as `best_effort`; with `--detach`, only admitted. 1: any other end, a wait that ran out, a failed output, no patch where one was asked for. 2: refused, or the server was lost. 130: Ctrl+C. After 1, 2 or 130 the task may still run. Look at it with `ouroboros tasks show <id>` or stop it with `ouroboros tasks cancel <id>`: another `run` is another task, paid for again.

**The packaged command** runs `ouroboros.cli` from my checkout with the package's Python. It refuses `server`, which belongs to the launcher; `--start` opens the app instead. Give it absolute paths in `--workspace` and `--attach`. A signed app must not be written into, so Python packages installed later go to `state/python-userbase`. They win over the app's own; deleting that folder removes them all.

**The terminal** (`ouroboros interactive`) joins the rooms of the app; the conversation and the work stay on the server ([use and limits](../../README.md#talk-in-a-terminal)). A command talks to the server recorded on this computer, else to port 8765, or to the one named in `--url` or `OUROBOROS_URL`. A skill's `scheduled_tasks` are only suggestions. On Windows name a time zone in a schedule, or its first run after a change of the clocks is an hour off. An installed Python package: [uv](../DEPLOYMENT.md#python-package-installed-with-uv).

Code: `cli.py`, `cli_rooms.py`, `cli_receipts.py`, `packaged_cli.py`, `launch_roots.py`, `skill_schedule_suggestions.py`, `process_interpreters.py` (which Node).

### A task in somebody's folder

A task bound to a workspace works there with its tools, while the BIBLE, the prompts and the rules of review still come from my body. An ordinary folder serves for files and commands; a folder with Git must be the root of a worktree. A folder that overlaps my own code or data is refused.

**Memory.** Such a task runs on a data folder of its own with at most a copy of a part of my memory (`memory_mode`); in an outside chat it keeps the shared one. This does not shield my memory: a root task's requests still carry my shared identity, picture of the world and scratchpad, and what it changes in them is written to the shared ones too.

**Where commands run** is decided by the executor the caller names in `executor_ref`, unless a managed deployment fixes one for all work. It is no sandbox, and outside a managed deployment it applies to commands alone: my file tools still work on the computer with the task's rights. Helpers inherit it, and none of my tools can choose one. If it is a container, a command in a folder not mapped into it is refused and never runs on the computer instead.

**Delegating a folder without Git.** With `directory_strategy` `direct`, the default, edits land in the folder itself and cannot be fully rolled back; with `copy` they are applied when I accept them (§6.3).

**Installing for the whole computer** is an ordinary act only in Pro and Cyber Pro; elsewhere Safety is told to call it suspicious, which returns the call for a second thought (§6.1).

Code: `workspace_admission.py`, `workspace_executor.py`, `delegate_directory.py`.

### Data layout (`~/Ouroboros/`)

A setting can name another folder (§7.1). The tree helps to find things and gives no right to delete them: `docs/PERSISTENCE.md` says how long each file in `data/` stays and what its deletion loses. "Kept" means never deleted by age. `scripts/regenerate_inventories.py --check` checks the names.

```
~/Ouroboros/
├── .test-evidence/ ← test results without a task
├── repo/ ← my running code
 ├── ouroboros/
 ├── supervisor/
 ├── web/
 ├── docs/
 └── prompts/
├── data/
 ├── settings.json ← §7.1
 ├── task_results/ ← `<id>.json` for import and export
  ├── artifacts/<task_id>/ ← delivered files, and my human's files before a tool changed them
  └── artifact_versions/<task_id>/ ← five earlier versions of each
 ├── task_drives/<task_id>/ ← working files
 ├── task_trees/<root>/blackboard.jsonl ← notes of a tree
 ├── state/
  ├── state.json ← server state
  ├── queue_snapshot.json ← waiting and running tasks
  ├── peer_links.json ← linked installations; secrets in peer_links/
  ├── current.sqlite ← tasks, rooms, what is owed
  ├── dialog.sqlite ← chat of all rooms
  ├── usage.sqlite ← the one record of money
  ├── usage_attempts.jsonl ← older money journal
  ├── usage_attempts.quarantine.jsonl
  ├── usage_import_watermark.json
  ├── storage_measurement.json
  ├── test-durations.json
  ├── request_wire_compatibility.json ← request forms that worked
  ├── capability_evidence.json ← limits of models
  ├── openrouter_models.json
  ├── extra-ca-bundle/<digest>.pem ← my human's certificates
  ├── process_ledger.jsonl ← processes I started
  ├── installation_scope.json ← mark of my processes (§9)
  ├── task_scopes/ ← the same for a task
  ├── panic_stop.flag ← a Panic in force
  ├── panic_sweep_pending.json ← what it could not end
  ├── obligations/ ← owed work, for import and export
  ├── migrations.json
  ├── body_adoption/ ← a body change at restart (§2)
  ├── owned_processes.json ← stops not yet confirmed (§9)
  ├── server.lock ← never delete
  ├── server_port
  ├── server_port.bindings.json
  ├── server_process.json ← the launcher's server
  ├── advisory_review.json ← my commit reviews
  ├── code_intel/<repo_key>/inventory.json
  ├── evolution_metrics_cache.json
  ├── evolution_campaign.json ← goal and money spent
  ├── evolution_checkpoints.jsonl
  ├── post_task_evolution_request.json
  ├── post_task_evolution_counter.json
  ├── scheduled_tasks.json ← schedules and reminders
  ├── claudexor_rotation_provisioning.json
  ├── claudexor_route_health.json
  ├── route_health.json ← refusals of an API connection
  ├── subscription_census.json
  ├── subagent_last_delegation.json
  ├── update_letter.json
  ├── update_material.json
  ├── projects.json ← Projects, deleted ones too
  ├── projects.json.committed ← its copy (§6.15)
  ├── project_task_bindings.json
  ├── ui_preferences.json
  ├── i18n/<tag>.json ← translations
  ├── cancel_intents.json ← requested Stops
  ├── terminal_deliveries.json ← answers still owed
  ├── extension_reconcile/ ← extensions to load anew
  ├── review_continuations/ ← reviews to continue
  ├── review_migrations/ ← the older reviewers
  ├── workspace_executor_processes/ ← commands, services
  ├── headless_tasks/<task_id>/data ← of a task that runs apart
  ├── custody_staging/ ← results being taken over
  ├── custody_trash/ ← awaits deletion
  ├── pycache.noindex/
  ├── python-userbase/ ← packages installed later
  ├── betterleaks/ ← scanner for secrets
  ├── cx/ ← builds of Claudexor
  ├── skill_grant_receipts.json
  └── skills/<name>/ ← state of a skill
 ├── claudexor/ ← home of the engine
 ├── skills/<source>/<name>/ ← installed skills
 ├── memory/
  ├── identity.md ← who I am
  ├── scratchpad.md ← written from `scratchpad_blocks.json`
  ├── dialogue_blocks.json ← folded chat of older versions
  ├── dialogue_meta.json
  ├── chronicle/ ← my tellings
  ├── WORLD.md ← this computer
  ├── knowledge/ ← general notes
  ├── deep_review.md
  ├── registry.md ← sources I wrote down
  └── owner_mailbox/ ← messages to running tasks
 ├── projects/<id>/knowledge/ ← notes about a Project
 ├── observability/ ← private record of model calls
 ├── services/<task_id>/
 ├── logs/
  ├── chat.jsonl ← before dialog.sqlite
  ├── progress.jsonl ← likewise
  ├── chat_annotations.jsonl
  ├── events.jsonl ← tasks, model calls, errors
  ├── tools.jsonl
  ├── supervisor.jsonl ← workers, every Stop
  ├── launcher.log ← read these three when I do not start
  ├── server.log
  ├── agent_stdout.log
  └── task_reflections.jsonl ← nothing writes it now
 ├── archive/ ← old logs, rescued edits; kept
 ├── uploads/ ← my human's files
 └── opened_files/ ← opened copies, with my human's edits
├── projects/ ← new projects I created; kept
├── subagent_worktrees/ ← copies of helpers, body candidates; perhaps with unsaved work; on macOS the ready copies they are cloned from
├── Deliverables/ ← new files for my human; kept
└── ouroboros.pid ← lock of the launcher
```

### Code navigation

`query_code` finds modules, definitions and places in the source. Finding nothing proves no absence, because files can be skipped and limits reached; the reply says so ([code navigation](../code-navigation.md)).

### Devtools boundary

`devtools/` holds tools for those who develop me: [benchmarks](../../devtools/benchmarks/README.md), a check of WKWebView, the live end-to-end stand. None of it is imported when I run or belongs to the Python package. The file `.ouroboros_isolated_benchmark` marks a data folder used for one benchmark: it stops the rotation of logs (`supervisor/state.py`) and lets the count of money in `state/state.json` be reset, so it must never be in a data folder in real use.
