# 1. High-Level Architecture

What runs where, in the desktop app, as a Linux service or on Android: launcher, server, supervisor, the workers in which I think, the folder with all I know. Page, command line and phone reach me through one gateway. The server must do little, as everybody waits for it (§5); the launcher can repair a start only while it can be loaded itself (§2). My modules: §1.1 to §1.3.

### Runtime topology

`launcher.py`, the outer program, ships inside the app. It holds the lock that allows one running launcher per app folder (`ouroboros.pid`), prepares my code, shows the window, starts and restarts the server and cleans up after it. Whenever my checkout holds different launcher code, it runs that code instead of its own, without writing into the app (§2). `server.py`, part of my body, serves the gateway and runs the supervisor in a thread. The supervisor assigns tasks to a pool of worker processes, where I think. Two cases run in the server itself: a live voice call, and a turn whose worker cannot start (§5 "Conversation lane"). A plain container, Colab, an installed Python package and a start from source run `server.py` directly, without a launcher.

The shared engine, Claudexor, is the program that runs outside coding agents such as Claude Code or Codex for me and keeps their accounts. It runs apart from all of these. A restart of my server ends other programs' runs only when my new code asks for a newer build of the engine, and `kill_worker_tree`, the cleanup of a server or a worker, spares it and what runs under it (§6.9, §9).

**A message** of my human goes from the page over the WebSocket to the gateway. The supervisor saves it in the chat (`state/dialog.sqlite`) and gives the turn to a worker. There I think, call models and tools, and start tasks, which the supervisor queues for other workers. The server saves my answer and sends it to every open page (§5, §5.1, §6.1).

**Before each attempt to start a server again** the launcher first looks whether a Panic, my human's emergency stop, has been pressed, and ends itself if so; then it makes sure that the previous server has ended. The very first start differs: it ends a previous server first, and then a start by my human lifts a standing Panic and goes on, an automatic one does not (§2, §9).

The server is ready when its published address is proved to belong to the launcher's child and answers `/api/health`, even if tasks are still getting ready. The launcher waits for this without a deadline while the child lives. Before a restart that I asked for (`RESTART_EXIT_CODE`) it refreshes the installed packages and its record of the checkout. After five unexpected ends within 120 seconds it stops trying (`MAX_CRASH_RESTARTS`, `CRASH_WINDOW_SEC`, §2).

On macOS and Linux the server gets its own session. On Windows it is created suspended and runs only in a Job, a group of processes that Windows ends as a whole when its handle is closed; without a Job it is not started. Of its children only the shared engine starts outside this Job.

`state/server_process.json` records when and with which command the server was started. The launcher measures both again before it sends a signal, because process numbers are reused. If the birth cannot be compared, the lock of the data folder decides (`root_is_served_by`): a process that does not hold it is not the old server, and the record goes. If the end cannot be confirmed, or an old record without a birth cannot be measured, the record stays and no new server starts, because two would write to the same data (§9). Nobody should delete the record before looking at that process: if it is the old server, ending it lets the next try go on.

**One server for one data folder.** Every server, started by `server.main` or as the imported application, holds the lock `state/server.lock` in the data folder for life (`server_entrypoint.admit_data_root`). The file stays there when nothing runs and must not be deleted, because what counts is the hold, not the file. So two checkouts, ports or copies of the app cannot write to the same data. A second server waits up to ten seconds, then refuses with the words "another Ouroboros server serves this data directory"; started by `server.main`, it ends with code 2. Where the file system has no kernel locks, no server starts. Records of processes and ports are only hints beside the lock. A server older than this lock goes unnoticed, and both could write.

Before each start the launcher, under its own lock, also looks for servers that an earlier launcher of this installation left behind (`launcher_server_reaper.py`). It ends one only where `/proc` proves that this installation's launcher started it for this data folder. On macOS it only names candidates, and on Windows it does not look. Neither a close nor a Panic does this search.

**Who owns a process I start.** `process_custody.spawn_supervised()` enters each process it starts in `state/process_ledger.jsonl` with its scope. A `task` process ends with its task, a `session` process with this server, and a `daemon` belongs to the installation and stays. Only the companion of a skill, a process the skill runs beside me (§12), is a `daemon` that ends with its server. Ordinary commands are recorded elsewhere (§9 "Process custody").

After a crash the next server ends the recorded processes whose owner is gone (§9). It ends one only when its birth or the mark of its launch proves that it is the recorded one, never by the kind of command, so that a development copy can run beside an installed app. A process whose identity cannot be settled is spared and stays recorded. A companion that outlived its server ends too, before the next server starts its first one. The row `process_reaped` is written only once the end was seen.

**When their parent dies,** the Python processes I start end too (`start_parent_lifeline()`). On macOS and Linux each of them watches its parent and takes along the process group it leads, if any. On Windows only the workers watch it; the others end with the Job that holds them. Children of `multiprocessing` watch their parent through a pipe.

At its start a child also checks whether its parent is already gone (`_orphaned_at_start`). The difficult case is parent number 1. It can be the system's first process, which adopts orphans, or a container's main program, which really started the child. A child of `multiprocessing` takes process 1 for its parent only if process 1 itself created it by `spawn` or `fork`, whatever the environment says; under a fork server the number 1 means an orphan. Any other child takes process 1 for its parent only when `OUROBOROS_PARENT_PID` names process 1.

**Before Linux loads a window library,** the launcher checks `DISPLAY` and `WAYLAND_DISPLAY` and, for the packaged GTK, the computer's `libGLESv2.so.2`, without which `libepoxy` aborts the whole program. With GTK it also tries to open the display; with Qt it trusts the environment, because a trial would create a `QGuiApplication`, which can abort too.

When no window is possible on Linux, the launcher still looks after the server, prints its address and tries the system's browser, which is my human's: neither the launcher nor a Panic ends it. On Windows without its window library the app says that it could not open its window and ends. When a window's renderer dies: §2.

**Starting at sign-in** is my human's choice (Host computer, §3.2), recorded only in the system's own entry (`desktop_autostart.py`): the user's `Run` key on Windows, a LaunchAgent on macOS, and on Linux XDG autostart for AppImage and tar or a systemd user unit for deb and rpm. This unit ([packaging/systemd](../../packaging/systemd/README.md)) also serves a person without a desktop. The entry starts the app with `--launch-intent automatic`, which cannot lift a Panic or a saved Pause, the hold on a work until it is resumed (§6.8). For the same reason macOS is not told to restart the app when it ends (no `KeepAlive`). The unit has no restart rule either: the launcher restarts the server and gives up on purpose after repeated failures, and a second owner of restarts would undo that and an ordinary Quit too. Sign-in can start only a packaged launcher of version 7.2.0 or later (`OUROBOROS_APP_VERSION`), so a start from source has no unit; containers use Docker's own means.

The entry's state is `on`, `off`, `other_copy` when it starts another copy of the app or was changed by hand, `disabled_by_os` when it is switched off in the system itself, or `unavailable`, with the reason in `runtime_env.autostart_reason`. At every start the host points the entry at the copy that runs now if the one it names no longer exists, because the app was moved or reinstalled. A broken link to the command line is repaired only when it is installed again (`packaged_cli_install.py`).

**Keep running after the window is closed** (`OUROBOROS_DESKTOP_KEEP_RUNNING`) is offered where the app can live without a window (`OUROBOROS_DESKTOP_BACKGROUND=1`, Windows and macOS). With it on, a start at sign-in shows only the icon, unless the icon fails, a state cannot be read or my human has asked for the window (§9). I see both choices as `runtime_env.autostart` and `runtime_env.keep_running_after_close`.

**While there is unfinished work,** my server asks the computer not to fall asleep from idleness (`stay_awake.py`). §5.1 "Keeping the computer awake" says which work counts, for how long and which systems can be asked. The request is a power assertion on macOS, a power request on Windows and `gnome-session-inhibit` in a GNOME session. It ends with the process that made it, so during a restart the launcher asks instead; apart from these two, nobody does.

There is no setting for this. The screen still goes dark, and a closed lid or Sleep still puts the computer to sleep. `runtime_env.unattended` tells me whether this computer may fall asleep under my work when nobody is there.

**Proxies.** `loopback_http.open_url` reaches this computer directly and any other address through the proxy that the environment or the system names. The engine of the window on Linux reads the environment's proxy by itself, so `desktop_media.prepare_linux_bundle` adds this computer to the exceptions there before the window is made.

### Android host (experimental)

On an ARM64 phone rooted with Magisk I run as the same Python core in a Linux chroot, with the same interface and feeds of updates (§8), and reach the models over the network. The only real device tried so far is the Pixel 10a. Installation, recovery and the use of the bridge: `docs/ANDROID_INSTALL.md`.

**The Linux system on the phone** is set up by `android/install.py` in `/data/local/ouroboros-phone/rootfs`; `android/provision/` pins its downloads and records the installed versions. In it `/opt/ouroboros` keeps apart `repo` for my code, `data` for my human's state, `venv`, `tools`, `signing` for the app's personal key, and `launcher` for the seed, the copy of the release that never changes (§2).

`bootstrap/enter-linux` enters this system with private mounts and Android's network. It sets `oom_score_adj=0`, because a process started through Magisk can be exempt from being ended when memory runs out, and then the phone could not recover. `core-control` starts the ordinary launcher once, with `--host-update` and `--seed-bundle` (§2), or reports its state. It is no second restart loop, and an automatic start leaves a Panic in force.

**In the Android app** `MainActivity` shows my interface. `CoreService` and `BootReceiver` run in a second process, `:native`, under the same user id of the app, so that replacing a WebView does not take down the bridge to Android. After a reboot and the first unlock (`BOOT_COMPLETED`), `BootReceiver` asks for an automatic start of the core. `AndroidBridge` offers a fixed list of operations over a socket that only root and the app may use: packages and Intents, location and content of other apps within the app's permissions, and notifications and accessibility if my human switches them on in Android. This list does not limit me, because `android-exec` runs any command as root, as my human could.

The bridge builds an answer whole in the app's memory, so one `content.read` carries at most 2 MiB of a file and says where the next page starts; `android-call --output FILE` follows the pages for a file of any size.

**Updating the Android app.** Before each start of the server the launcher runs `bootstrap/update-host` (`launcher_bootstrap.update_external_host`) for at most an hour (`EXTERNAL_PLATFORM_UPDATE_TIMEOUT_SEC` in `runtime_limits.py`); until it has ended there is no server. When no matching app is there, it builds one on the phone (`host/build.py`) and signs it with the lasting key in `signing/host.keystore`. The lock `android_host.lock` lets only one such update run. Built apps stay in `data/android-builds/`; `state/android_host.json` records the installed one.

When the platform tools have changed or were left unfinished, `provision/runtime.py::ensure_platform` prepares them first. It marks each group as `platform_preparing` in `android-sdk/installation.json` before any change and removes the mark only after success, so that neither an interruption nor a Git rollback makes a half-prepared platform look ready.

A server that answers proves nothing about this app. If the build or installation failed or its record is old, an ordinary start goes on with the core it has and logs `native_update_failed`; the old app may then still be the installed one. At the first start of an update such a failure rolls the update back; it also leaves unconfirmed the adoption of a body candidate, a change I prepare apart from my running body (§6.4), and a change of Evolution, in which I improve my own code in cycles (§2, §6.13). The attestation of released files does not cover an app built on the phone (§8).

**Delegated runs on the phone** follow §6.9 too, but a run is refused when this kernel cannot run the sandbox of its access profile. So rely only on profiles that have worked on the device (`docs/ANDROID_INSTALL.md`).

### Platform substrate

`platform_layer.py` observes the operating system and offers the primitives for locks and processes; its callers decide what to do with an answer.

**Can the kernel lock files here?** Each process tests this once per folder (`kernel_file_locks_enforced`), with a small file made for the test and never with a lock that has just failed. Where the file system does not support locks (`ENOLCK` among others), a lock is just a file that only one process can create (`O_EXCL`) and whose identity is checked again. The kernel then excludes nobody, so a caller may refuse such a lock: the store of money does on `ENOLCK`, the lock of the data folder always. When the test cannot be made, the folder counts for this call as one with real locks, and the next call tests again. A lock refused for technical reasons never counts as granted.

**A temporary lock file** is created by one holder and removed on release. A crash or a failed deletion can leave the name behind. Most callers ask who owns it (`owner_aware_stale`). They may reclaim it at once if its writer is dead or has released the lock. A live writer's number without proof of release is protected regardless of age. Without a readable number, or for callers that do not check ownership, the file must be old enough.

Where the kernel enforces locks, every takeover needs a new exclusive kernel lock on the same file. This proves release even if the writer still lives **only if** the file carries the mark of a completed acquisition. Otherwise the writer might still be between creating the file and taking its lock. The writer puts the mark in only after writing the whole stamp, taking the lock and matching the open file to its path. A missing or incomplete mark proves nothing. Windows and the name-only tier also record the writer's birth when available, so a reused process number need not block a takeover (format and older files: [PERSISTENCE](../PERSISTENCE.md)). Linux omits the birth because each container numbers its processes for itself. On POSIX the probe prefers a writable descriptor because NFS may grant `LOCK_EX` only there.

When renewal shows a lost hold, the caller must abandon the protected work. On POSIX the holder unlinks under the lock. Windows requires unlocking and closing first. Release retries deletion for up to two seconds and logs a warning if it fails. A contender that wins the `LockFileEx` probe also closes it, rechecks the file identity and must actually delete the file and create its own before it can win. A new holder's open descriptor denies deletion across that gap. A sharing violation counts as contention; for an ambiguous denial during deletion even a caller that cannot wait tries again up to four times.

**Is it still the same process?** Process numbers are reused and prove nothing. A process is known by its birth, the time at which it was started (`process_start_time`, `process_identity.py`):

- Linux: the ticks since boot with the boot's id.
- macOS: `p_starttime` from the kernel.
- Windows: the creation time, read through a handle that cannot send signals.

Where a Mac or Linux gives none of these, the date that `ps` prints counts, always asked for in one language and time zone, so that everybody gets the same text. The process ledger keeps the birth as `start_time_boot` and beside it `start_time`, the date that an older version compares after a return to it; on Windows the two are the same, and only `start_time` is written.

`process_custody._recorded_identity` answers yes, no or cannot tell. Two births of one kind decide alone, because a program that replaces itself changes its command and never its birth. Two cases need the command as well: ticks without a boot id, which can repeat after a reboot, and a row that an older version wrote on macOS, which holds only the date in its own language and time zone. A process whose identity cannot be settled is spared: its row stays, and nothing signals it. The few paths that still signal without this proof are defects, not examples (§9 "Process custody").

**Commands and their children.** `shell_process.contained_popen` creates a Windows command suspended, puts it into a Job that its children cannot leave and then lets it run. Without such a Job the command, unlike the server, still runs, and whether its children end stays unknown. On macOS and Linux a finished command that leads its process group stays unreaped (`WNOWAIT`), so that the system cannot give its number to another process, until `retire_tracked` has measured that nobody in the group is alive. Linux asks the kernel for the group of each process in `/proc` (`getpgid`) and opens `stat` only for those that match; `unsettled_tracked_children` checks several finished groups in one pass.

When a command ends, its result is returned at once, even if some of its processes still run. The host makes sure of their end later: when the task that ran the command finishes, when a worker is idle, or at a stop, and on Linux also at the next command tracked in this way (`tracked_start`). While it cannot tell whether any are left, they stay recorded, and an idle worker that owns them is not let go. On Windows a handle is not cut to 32 bits, and a failed call to end a Job leaves the stop unconfirmed. A Panic can end by group or Job only what the process running the stop holds itself, because a saved record cannot carry a Job's handle; it reaches the rest through the records and the mark of the installation (§9 "Panic path").

**Elsewhere:** bundled programs are described under **CLI / Headless Boundary**, and §6.12 says how quiet connections are kept open. The pinned Node is in `node_runtime.py`, which is loaded only when asked for.

### Gateway Boundary v1

Browsers, the command line and other clients reach me only through `ouroboros/gateway/`. `ouroboros/gateways/` is the opposite direction: thin adapters to the engine, a linked Ouroboros and the image, video and search APIs, which carry no policy (DEVELOPMENT §13). Calls to a chat model go through `LLMClient` instead (§6.2). Three inbound modules guard rights of their own, apart from the rest: `files.py` browses files, `host_service.py` serves the companions of skills, and `peer_letters_api.py` lets a linked Ouroboros in by its key and only to its letters (§4).

A handler calls the module responsible for the matter and repeats none of its rules about the queue, reviews, settings or lifecycles, so that all clients meet the same rules. For the same reason the interface imports none of my code, and my code uses no private protocol with a browser. `GET /api/contract` publishes the routes and the shapes of the data, and `docs/CLIENT_CONTRACT.md` says what they mean, so another interface can be written without reading the core. The shipped one speaks through `web/modules/api_client.js` and, for live messages, `web/modules/ws.js` (§3, §4.1, §11). A skill has its own routes under `/api/extensions/<skill>/…` and its own prefix for WebSocket messages (§4.1).

My human's changes to the settings go through `gateway/owner_settings.py::_owner_update_settings`; the other writers of the file are in §7.1. If it does not get the lock in time, it refuses before it writes anything. Every answer says in `saved` whether the new values are stored. When a later step fails, such as carrying them into the running app, the answer is an error that still says that they are stored and names that step (`CommitBoundary`, §7.1): look at the step, do not send the change again.

### CLI / Headless Boundary

`ouroboros/cli.py` is a client of the gateway. **`run` starts a task** through `POST /api/tasks` (§4) and writes the answer, or with `--patch` the patch, to stdout and the progress to stderr. With `--jsonl` both go to stdout, one JSON event a line. The task is always a root (`delegation_role=root`); only my tool `schedule_subagent` starts a helper, because a helper inherits its limits from the task above it (§6.3).

The server reserves the id under the queue's lock, away from the thread that serves requests; which worker takes the task is decided later. An admitted task goes on when its client stops waiting. If the server cannot confirm that the task was saved, it answers 503 `unconfirmed` with the id and keeps the entry: the task may run, and even a 404 for that id does not prove that it will not. Send it again only with the same id, which can never start it twice, never with a new one.

**Attachments** are copied into the task's data folder before the task is queued. If some are refused, the task starts without them unless the caller sent `allow_partial_attachments=false`. The answer lists every refused file with its reason in `attachment_manifest`; `run` prints only their names, on stderr as the task starts. The task's record keeps this list. Of more than 25 files it holds the first 25, and `attachment_manifest_ref` names the full list in the task's store; if that cannot be read, this is an error, and the 25 do not pass for the whole. A reference to an attached file opens it only in the task's own store, never at a path on the computer.

**A new task names no earlier one.** Only Continue links one task to another (`predecessor_task_id`, empty for a new one, §6.8).

**Relative names.** In `--prompt-file`, `--patch-out` and `--result-json-out` they always count from the folder the command was called from, although the packaged command itself works inside my checkout. In `--workspace` and `--attach` they do so only from source, once `run` has proved that the server is the one on this computer. For that `cli_local_http` talks straight to 127.0.0.1 on the recorded port, without a proxy or a redirect, also when the address says `localhost`. Without that proof they are paths on the server, and a command that has just started the server from source refuses them and sends no task. The packaged command never resolves relative names in these two, so give absolute paths there.

`--patch` and `--patch-out` read `workspace_patch.json`, which tells apart a patch, whole files delivered instead, no change, a missing patch and a failure (§6.7). Both give the exact bytes of the patch. The file also lists what the patch leaves out, such as an environment file (`.env`), a new file over 5 MiB or a tool's own folder (`node_modules`). After the answer the command names on stderr the files of this task that its result does not hold, the first eight and the number of the rest (`left_out_line`), but not with `--jsonl` and not what tools made for themselves.

**How it ends.** With `--detach` the command returns 0 as soon as the task is admitted. Otherwise it follows the stream, or with `--no-stream` asks at intervals. It returns 0 only when the task is completed, its run ended neither in an error nor at a limit, no review found the goal missed or ended without a clear verdict, and its files were delivered (`_is_terminal_success`). A goal that nobody judged (`not_evaluated`), or that was reached only as far as possible (`best_effort`), counts as success. It returns 1 for any other end, a wait that ran out, a failed output, and a `--patch` or `--patch-out` without a patch, because nothing changed or whole files were delivered. It returns 2 when it was refused or lost the server, and 130 after Ctrl+C. After 1, 2 or 130 the task may still be running. A command that stops while it waits, or whose start the server could not confirm, therefore names the task and how to look at it and stop it (`ouroboros tasks show <id>`, `ouroboros tasks cancel <id>`): another `run` is another task, paid for again.

An output that fails is named and hides neither the answer nor the other files. If a finished task's costs are only partly known, `--jsonl` and `--result-json-out`, which carry them, wait up to a minute (`_await_cost_finality`); they can still be partial then. An answer alone does not wait.

**A schedule** starts an ordinary task or delivers a reminder (§5). A skill's `scheduled_tasks` are only suggestions (`skill_schedule_suggestions.py`). Without a time zone a schedule follows the computer's zone with its summer time, or a fixed offset when that is unknown. On Windows it is known only when `TZ` is set; without it the first run after a change of the clocks is an hour off, so name a time zone there. A short list of the schedules reaches my tasks and also my wakes, the turns I start without being asked.

**The packaged command** (`packaged_cli.py`) settles the installation and the work folders from its own place and the environment; relative names in the environment count from the caller's folder (`launch_roots.py`). Then it runs `ouroboros.cli` from my checkout with the package's Python, so that it imports no library of the caller's folder by mistake. It refuses the command `server`, because only the launcher may start and stop the app's server.

`run --start` opens the app when the server of this data folder is not ready, `interactive --start` only when it finds no running server of this installation. On Linux the app starts outside the terminal's session, so that it outlives the terminal. The packaged command waits 90 seconds for the server (`OUROBOROS_CLI_START_TIMEOUT` changes this), then stops without sending a task, while the app goes on starting. An address in `--url` or `OUROBOROS_URL` wins over the recorded one; if it is on this computer, `run --start` takes any Ouroboros that is ready there, whichever data folder it serves.

**A build may contain** Node, ripgrep and Git. Choosing one never downloads anything; only the reviewed Node, the version checked and pinned with my code, is fetched in the background after the server starts, if it is missing (§6.5). A skill runs only with that Node. An ordinary command uses the Node of the `PATH`; only if that is missing or broken is the reviewed one put first on the `PATH`, from the package or fetched later, and never in a container (`process_interpreters.resolve_process_node`). `search_code` gives ripgrep batches of files I may read as it walks.

Packaged programs are looked for in this order (`bundled_resource_bases()`): `OUROBOROS_BUNDLE_DIR`, the folder of the frozen app, the folders above the interpreter, the source checkout. The third serves an older launcher, which starts a newer checkout without telling it where the package lies. Git is chosen separately (§2).

A signed app must not be written into. So `embedded_python_env()` sends compiled bytecode to `state/pycache.noindex` and packages installed later to `state/python-userbase`; `pip_install_target_args()` adds `--user` only for the package's Python, never for a virtual environment. Such packages win over the app's own (`site-packages`) and are never removed automatically, so an old one can hide a newer version. Deleting `state/python-userbase` and starting again repairs that but removes them all.

**An installed Python package** (`uv tool install`) keeps my code and its files together in `_ouroboros_body` (§8). `launch_roots.packaged_body` checks where the running code lies: that folder name and the absence of the source build recipes (`packaging/`) distinguish the wheel from a checkout with the same name, even if a shipped file is missing. The working folder and installed metadata cannot tell them apart: an image serves `/app` beside an installed wheel.

Both commands load their own `server.py` (`launch_roots.own_server`). Restart runs it by its full path so a checkout in the current folder cannot take its place. `deployment_policy.body_owner` gives an administrator's deployment policy precedence over the package installer. With neither, I can update my checkout myself. See [installing and upgrading with uv](../DEPLOYMENT.md#python-package-installed-with-uv).

**The terminal.** `ouroboros` alone in a terminal, or `ouroboros interactive`, joins the rooms of the app through `/api` and `/ws` ([where the client lives](../CLIENT_CONTRACT.md#2-where-the-client-lives)), on the server recorded on this computer unless told otherwise (`cli_rooms.py`). Only on a connection proved to be local may it match the current folder with a Project or attach it; for a checkout inside a Project's folder it asks which is meant. `cli_receipts.py` reports separately that a message was saved and where it went; if the room is unclear, the saved history of the rooms decides. The terminal only carries messages and controls such as Stop; the server keeps the conversation, the decisions and the work. Use and limits: [Talk in a terminal](../../README.md#talk-in-a-terminal).

### A task in somebody's folder

**Which folder.** Binding a task to a workspace points its tools at that repository. The BIBLE, the prompts and the rules of review still come from my body, and I keep the tools I always have and my Body Map (§6.6). The binding sets the defaults for paths, memory, the lease that keeps other tasks out of the folder, the check before the work and how the result is saved. `/api/tasks` and a task that I start from a conversation check the folder with the same function (`workspace_admission.validate_workspace_root()`). An ordinary folder serves for files and commands; Git needs a worktree, and only its root is accepted. A subfolder of a repository, a bare repository and a folder that overlaps my own code or data are refused.

**Its memory.** A task with a workspace gets `memory_mode=forked`, a copy of a part of my memory, unless the caller of the API or the command line asks for `empty`. One that I start from a conversation with my human is forked too; work in an outside chat, such as a Telegram group (§12.1), keeps the shared memory. The API refuses `shared` when a folder is named; a task in a Project without one may ask for it and runs on a copy all the same. `memory_mode` stores what was asked for, `drive_root` where the task really runs.

The data folder of a forked or an empty task is `state/headless_tasks/<task_id>/data`. A fork copies `memory/identity.md`, `memory/WORLD.md` and `memory/registry.md` there, outside a Project also the general knowledge with its index, but never the chat, the scratchpad, the mailbox or the history. This copy only serves whatever reads that folder; it does not shield my memory. The request of a forked and an empty task alike carries the rules of my own repository and, from the shared memory, my identity, my picture of the world and my scratchpad. What I change in these three is written to the shared memory too. `memory_export.json` is only for reading; nothing is merged from it automatically.

**Where its commands run** is decided by the executor of the workspace. It is no sandbox and applies to commands alone: my file tools still work on the computer with the task's ordinary rights, and what a command may reach is decided by the container and its mappings. The caller of `/api/tasks` names it in `executor_ref`, and the host accepts it only when its mappings cover the task's folder and touch neither my code nor my data. Helpers inherit it, none of my tools can choose one, and a managed deployment fixes one for all work (DEPLOYMENT "Execution domain"). `docker_exec` refuses a folder that is not mapped into the container, so that no command runs on the computer by accident; its processes are recorded like any others (§9).

**Before the work** the host looks at the folder's Git and manifests and at the programs on this computer's `PATH`, even if the commands will run in a container. A program counts as present (`tools_on_path`) when `shutil.which` finds it, else as missing (`tools_missing_from_path`); neither proves that it runs or not. Only Node is tried; when it is broken or absent, npm, npx, pnpm and yarn are listed as broken with it. A task from the API saves the result in `workspace_preflight.json` and a short summary with the task. The starting commit is read first. A late or failed report keeps what was measured beside its error, a failed one in the summary alone; nothing is made up. A task that I start from a conversation keeps only the summary, and its check may take 8 seconds at most.

**Delegating a folder without Git.** The host first asks the engine whether it can (`mutability.workspaceKinds`), then sends `execution.workspaceKind=directory` in the mode `agent`, in which the run may change files. With `directory_strategy` `direct`, the default, edits land in the folder itself and cannot be fully rolled back; with `copy` they come back to me, and the engine applies them when I accept them (`integrate_delegated_patch`). `scope_paths` may narrow a direct run and must be given for a copy, `["."]` for the whole folder; a run that only investigates gets a private copy by itself. The engine copies, compares, applies and discards. The host keeps the files' state before and after as its own evidence (`delegate_directory.py`, §6.3), because an empty text diff says nothing about binary files or work on a screen.

**New projects.** Changing my own code, working in an existing folder and starting a new project in an empty one (`genesis`) have different rules for Git and for what is delivered. Gaps in a new project's `deliverable_manifest.json` never fail the task. A copy or a ZIP holds only bytes that did not change while they were read.

**Installing for the whole computer** is an ordinary act only in the access modes Pro and Cyber Pro. In the others the Safety Supervisor, the model that looks at risky calls, is told to call it suspicious, which makes me look again and forbids nothing (§6.1). Outside Cyber Pro a direct `sudo` that could ask for a password is refused with the advice to use `sudo -n`, because nobody could type it.

### Data layout (`~/Ouroboros/`)

The launcher uses this folder unless a setting names another one (§7.1). So does a server started without a launcher, from source or from a Python package: only its code comes from its own folder. The tree helps to find things and gives no right to delete them. `docs/PERSISTENCE.md` says of each lasting file in `data/` who writes it, in which form, how long it stays and what is lost when it is deleted while the server is stopped (the column "Reset").

```
~/Ouroboros/
├── .test-evidence/ ← test results that belong to no task
├── repo/ ← my code, the Git checkout that runs; most changes start in a body candidate (§2, §6.4)
│   ├── ouroboros/
│   ├── supervisor/
│   ├── web/ ← interface (`web/modules/`)
│   ├── docs/ ← books, CHECKLISTS.md, contracts, guides, inventories/
│   └── prompts/ ← SYSTEM.md, SAFETY.md, CONSCIOUSNESS.md
├── data/ ← my memory, state, records and installed skills
│   ├── settings.json ← my human's settings (§7.1)
│   ├── task_results/ ← delivered files, and `<id>.json` for import and export; the results themselves are in current.sqlite
│   │   ├── artifacts/<task_id>/ ← delivered files, their .artifact_manifest.json, inputs of delegated runs in source_handles/delegated_readonly_inputs/ (§6.9), and in source_handles/previous_versions/ my human's files as they were before a tool changed them (§6.14)
│   │   └── artifact_versions/<task_id>/ ← the last five earlier versions of each delivered file, for recovery
│   ├── task_drives/<task_id>/ ← a task's working files and input lists
│   ├── task_trees/<root>/blackboard.jsonl ← notes a tree of tasks shares; once the root has ended, maintenance removes old ones unless my human's Keep (§6.14) or a recovery holds them
│   ├── state/
│   │   ├── state.json ← server state, and a copy of the costs that decides nothing
│   │   ├── queue_snapshot.json ← waiting and running tasks, and why the pool is off (`worker_pool_disabled_reason`, §5.1)
│   │   ├── peer_links.json ← links to other installations; secret and receipts of each in peer_links/<id>/, sockets in peer/ (long paths: `/tmp/ouroboros-peer-<uid>/`), on Windows endpoint files there
│   │   ├── current.sqlite ← what is true now of tasks, rooms and what is owed; a copy `.exported-<UTC>` is no longer used
│   │   ├── dialog.sqlite ← chat and progress lines of all rooms
│   │   ├── usage.sqlite ← the one record of money (docs/USAGE_STORE.md)
│   │   ├── usage_attempts.jsonl ← older money journal, imported once and written again for an older version
│   │   ├── usage_attempts.quarantine.jsonl ← its torn last row, set aside; damage before it stops the import
│   │   ├── usage_import_watermark.json ← how far that import went
│   │   ├── storage_measurement.json ← last two disk measurements; they permit no deletion
│   │   ├── test-durations.json ← how long tests took, to share them out evenly
│   │   ├── request_wire_compatibility.json ← the form of request that worked on each exact route (§10, invariant 13)
│   │   ├── capability_evidence.json ← how much each model can read and answer at once, as far as known (§6.6)
│   │   ├── openrouter_models.json ← OpenRouter's list of models
│   │   ├── extra-ca-bundle/<digest>.pem ← my human's certificates merged with the usual ones
│   │   ├── process_ledger.jsonl ← processes I have started (Runtime topology)
│   │   ├── installation_scope.json ← mark by which this installation knows its processes (§9)
│   │   ├── task_scopes/ ← the same for a task
│   │   ├── panic_stop.flag ← a Panic in force; automatic starts stop at it (§9)
│   │   ├── panic_sweep_pending.json ← processes a Panic could not finish ending (§9)
│   │   ├── obligations/ ← sets of owed work, for import and export
│   │   ├── migrations.json ← finished changes of format, and what the packages were installed from; `pip` runs again only when that changes
│   │   ├── body_adoption/ ← the body change a restart carries out, with its own switch.py, installation_stop.py and lock (§2)
│   │   ├── owned_processes.json ← processes a stop has to end, and stops not yet confirmed (§9)
│   │   ├── server.lock ← held by the server for life; never deleted
│   │   ├── server_port ← the server's port
│   │   ├── server_port.bindings.json ← what is known about the server's addresses; it gives no right to them
│   │   ├── server_process.json ← birth and command of the launcher's server
│   │   ├── advisory_review.json ← attempts and runs of my commit reviews; rows of a retired scheme stay as stored
│   │   ├── code_intel/<repo_key>/inventory.json ← names and places found in code, without its text
│   │   ├── evolution_metrics_cache.json ← measured history for the page Evolution
│   │   ├── evolution_campaign.json ← a campaign's goal, progress and money spent
│   │   ├── evolution_checkpoints.jsonl ← how its cycles ended, as history only
│   │   ├── post_task_evolution_request.json ← a finished task asks for Evolution; the supervisor may open the campaign on a busy server, but its first cycle waits until that is idle
│   │   ├── post_task_evolution_counter.json ← counts finished tasks for `every_n`
│   │   ├── scheduled_tasks.json ← repeated and single tasks and reminders (`kind:"notify"`, §5)
│   │   ├── claudexor_rotation_provisioning.json ← whether the engine was set up to change accounts by itself
│   │   ├── claudexor_route_health.json ← how the engine's routes fare (§9)
│   │   ├── route_health.json ← refusals, for each version of an API connection (§6.2)
│   │   ├── subscription_census.json ← what is known about subscriptions; a `.request` file beside it asks for a fresh look
│   │   ├── subagent_last_delegation.json ← last delegation to each configured agent, as history only
│   │   ├── update_letter.json ← description of an update
│   │   ├── update_material.json ← the checked range of changes it is written from
│   │   ├── projects.json ← the Projects, deleted ones included
│   │   ├── projects.json.committed ← a copy to restore them from, valid only while `projects.json.lock` confirms it (§6.15)
│   │   ├── project_task_bindings.json ← an older version's list of each Project's tasks; imported at boot into current.sqlite
│   │   ├── ui_preferences.json ← my human's interface choices (layout, widgets, voice, pinned models) and what they have seen
│   │   ├── i18n/<tag>.json ← translations of the interface, beside `<tag>.pending.json`
│   │   ├── cancel_intents.json ← requested Stops (§10, invariant 14)
│   │   ├── terminal_deliveries.json ← final answers still owed, their receipts and what was already sent
│   │   ├── extension_reconcile/ ← notes to load an extension anew
│   │   ├── review_continuations/ ← reviews to continue, damaged ones in corrupt/, old ones in archived/
│   │   ├── review_migrations/ ← `<ts>-slots-to-pool.json`, the reviewers before the change to one pool
│   │   ├── workspace_executor_processes/ ← records of commands and services (§9)
│   │   ├── headless_tasks/<task_id>/data ← data folder of a task that runs apart
│   │   ├── custody_staging/ ← copies made while a task's results are taken over
│   │   ├── custody_trash/ ← folders of finished tasks, released files and older copies of skills, awaiting deletion
│   │   ├── pycache.noindex/ ← compiled bytecode
│   │   ├── python-userbase/ ← Python packages installed after the app
│   │   ├── betterleaks/ ← scanner for secrets, if installed on request
│   │   ├── cx/ ← builds of Claudexor in folders `<version>-<sha12>/` that never change, Node in `node/<version>-<platform>.g-*`, install.lock
│   │   ├── skill_grant_receipts.json ← which grants follow a skill through its repair, and consents that wait for its files (§13); the grants themselves are in skills/<name>/
│   │   └── skills/<name>/ ← state of one skill (PERSISTENCE.md)
│   ├── claudexor/ ← home of the shared engine (`CLAUDEXOR_CONFIG_DIR`); its programs are in state/cx/
│   ├── skills/<source>/<name>/ ← the installed skills; their state is in state/skills/<name>/ (§13)
│   ├── memory/
│   │   ├── identity.md ← who I am
│   │   ├── scratchpad.md ← my working notes, written out from `scratchpad_blocks.json`
│   │   ├── dialogue_blocks.json ← folded chat of older versions, with `dialogue_summary.md`
│   │   ├── dialogue_meta.json ← how far that folding had come and what it had nominated; the chronicle only reads it, once
│   │   ├── chronicle/ ← my tellings in `records.jsonl`, which only grows; `index.sqlite3` can be built again
│   │   ├── WORLD.md ← my picture of the computer I run on
│   │   ├── knowledge/ ← general notes, `patterns.md` and `improvement-backlog.md` among them
│   │   ├── deep_review.md ← last review of the whole system
│   │   ├── registry.md ← sources I wrote down by hand (`memory_map`); no file means none
│   │   └── owner_mailbox/ ← messages to running tasks
│   ├── projects/<id>/knowledge/ ← my notes about one Project; its own files lie where it was put
│   ├── observability/ ← private record of model calls: texts in `call_containers/<task>.sqlite`, else in `blobs/`, lists in `calls/<task>/`, older archives in `packs/<task>.xz`
│   ├── services/<task_id>/ ← `<service>.log`; services/kept_outputs/ lists files that a service still owes (§9)
│   ├── logs/
│   │   ├── chat.jsonl ← the chat before it moved to dialog.sqlite
│   │   ├── progress.jsonl ← progress lines before that move
│   │   ├── chat_annotations.jsonl ← where messages were sent
│   │   ├── events.jsonl ← course of tasks, `llm_round`, `llm_usage`, errors
│   │   ├── tools.jsonl ← tool calls
│   │   ├── supervisor.jsonl ← workers, supervisor and the course of every Stop
│   │   ├── launcher.log ← what the launcher reports; with the next two the first place to look when I do not start
│   │   ├── server.log ← what the server reports
│   │   ├── agent_stdout.log ← what the server prints
│   │   └── task_reflections.jsonl ← reflections and late settlements of older versions; nothing writes it now
│   ├── archive/ ← rotated logs, rescued edits, archived repositories; never deleted by age
│   ├── uploads/ ← files my human uploaded
│   └── opened_files/ ← documents from chats opened in other programs, with my human's edits; only an unchanged copy is ever cleaned up
├── projects/ ← new projects I created (`OUROBOROS_SUBAGENT_PROJECTS_ROOT`), never deleted by age
├── subagent_worktrees/ ← working copies of helpers and my body candidates (`OUROBOROS_SUBAGENT_WORKTREE_ROOT`), in `copies.noindex/`; a copy is deleted only once its task is over and its work saved, a failed helper's only after the retention period (§7)
├── Deliverables/ ← new files for my human that I name without a folder (`user_files`, `OUROBOROS_DELIVERABLES_ROOT`), never deleted by age; a name that exists in the home folder means that file
└── ouroboros.pid ← lock of the running launcher; a crash releases it
```

The tree leaves out what only the Android app writes; that is named under **Updating the Android app** above.

Whoever changes this tree: `scripts/regenerate_inventories.py --show data-layout` searches the names of all tracked files and the text of my running program, not that of `android/`, for the last literal name in each line. That proves neither the whole path nor who owns it.

### Code navigation

`query_code` finds and shows modules, definitions and places in the source. It reads the syntax and does not prove what a name means when the program runs. Finding nothing proves no absence either, because files can be skipped and limits reached; the reply names them. What it can be asked, where it stops and why: [code navigation](../code-navigation.md).

### Devtools boundary

`devtools/` holds tools for the people and minds that develop me. None of it is imported when I run or belongs to the installed package. It is reviewed like my other code and writes its results outside the repository. Each tool's README is the way in; several benchmarks keep their method in a `METHODOLOGY.md` beside it ([list](../../devtools/benchmarks/README.md)).

A benchmark that uses a data folder only once puts `.ouroboros_isolated_benchmark` there. The mark stops the rotation of JSONL files (`supervisor/state.py`), because some of their readers need one unbroken log, and lets a benchmark reset the count of money in `state/state.json` between two tasks. So it must never be in a data folder in real use.

- `devtools/benchmarks/cybergym/` stops sending out new work on the conditions that `cybergym_dispatch.py` names.
- `devtools/benchmarks/cowork_bench/` takes its score from the official evaluator; its own audit never changes it (`METHODOLOGY.md`).
- `devtools/benchmarks/osworld/` has two runners: `run_step_agent.py` keeps the step loop of the official protocol; `run_cu_bridge_agent.py` departs from it and gives the whole session to one task.
- `devtools/benchmarks/ple/` runs the ordinary server with its tree of tasks in the evaluator's container, with fresh state for each trial, one model outside and the task's tools over MCP. The builder of an entry pins one commit, which its installer fetches.
- `devtools/macos_wkwebview/` is an optional check of the message field in macOS's WKWebView.
- `devtools/e2e_live/` is the live end-to-end stand (DEVELOPMENT "Live E2E stand").
