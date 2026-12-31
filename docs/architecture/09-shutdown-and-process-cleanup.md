# 9. Shutdown & Process Cleanup

I can be closed, quit, restarted, stopped by Panic or ended by a fault. Here is what each stops and keeps, which saved work returns, and how I hold the processes I start (`ouroboros/process_custody.py`, `ouroboros/owned_shutdown.py`, `supervisor/restart_retention.py`). No signal, timeout or finished engine run proves that a process here has ended, and no stop by itself lets work go on.

Words used here: the **receipt** is the record a Restart writes for the next server; it names the work that may go on there by itself. Work has a **saved state** when its last finished step is stored (§6.8 "Saved working state"). The **shared engine** is Claudexor, a separate program that carries delegated runs, mine and those of other programs. A **companion** is a process a skill runs beside me (§12), a **kept service** one that goes on after the task that started it.

### Shutdown doors

| Door | What is asked to stop | The shared engine |
|---|---|---|
| **Hidden window**: my human closes the window with keep-running on | nothing | goes on |
| **Quit**, also closing the window without keep-running | the workers, maintenance, companions, the local model, all services (the kept ones too) and the recorded processes of tasks | ends |
| **Close** with keep-running on when the window cannot be hidden, a signal to the server, a lost launcher | the same | goes on |
| **Planned restart**: I restart myself, or an update is applied | the same | ends only if the new code asks for another build |
| **Manual Restart** by my human | the same, and the delegated runs of kept work | as on a planned restart |
| **Panic** | everything I own, at once | ends |
| **Fault**: the event bus died or the supervisor's loop failed three times in a row | as on Close, and the delegated runs of the work that is kept | goes on |

Restart Claudexor (§3.2) ends the engine too. As a rule a `server_shutdown` row in `logs/supervisor.jsonl` names the cause of a stop, never of a Panic. A Stop, an earlier hold, a deadline or a spent limit still counts at every door. "Waits" means held until my human or I resume it (§6.8); what a Panic holds only my human can resume, unless they let me choose ("What stays held after a stop").

| The work | Close, Quit, signal, fault, killed server | Planned restart | Manual Restart | Panic |
|---|---|---|---|---|
| ran and has a saved state | waits | goes on if the receipt names it, otherwise waits | goes on if named, otherwise ends as `cancelled` | waits for my human |
| ran and has none | ends as `cancelled` | ends as `cancelled`, before an update as `interrupted` | ends as `cancelled` | the same |
| was accepted and had not started | waits | starts if named, otherwise waits | the same | waits for my human |
| slept without a worker | sleeps on | the same | waits | waits for my human |
| slept and kept its worker | waits | sleeps on if named, otherwise waits | waits | waits for my human |
| was paused by the host for a technical reason | returns once the reason is gone, but waits if a Safety objection could not be saved | the same | waits | waits for my human |
| was paused by my human, by me or for money | stays paused | the same | the same | the same |

Some work ends even with a saved state: a running task with a recorded Stop, a turn in an outside chat that no receipt names, and a helper whose parent or root was cut off with nothing saved. A written message whose turn had not reached a model yet may start again after a Restart.

**The delegated runs of kept work** go on through a planned restart, and the returning work can take them up again (§6.9). A manual Restart and a fault ask the engine to end them, except the runs of review panels. At a Close or a signal nobody ends them. A run that the host did not reach in time goes on in the engine and stays recorded.

**After a fault** the launcher starts the same code again; without one the server tries to replace itself. Then, as a rule, I get one turn, in which I may resume that work.

Code: `owned_shutdown.py`, `server_process.py`, `engine_pin_policy.py` (when a restart ends the engine), `body_git_store.py`, `recovery_turn_facts.py`.

### Closing the desktop app

**Closing the window** hides it when my human chose to keep me running and an icon in the tray or menu bar leads back to it; Linux has none. With such an icon but no saved choice a close asks for one, and closing the question is saved as Quit; until a new installation's Setup is saved, a close is a Quit and asks nothing. **Quit** comes from the icon, Cmd+Q, signing out of the computer or a signal to a launcher without a window. It never asks and never changes the saved choice. It also asks the engine to end, and with it the runs of every program that uses it; only then can another copy of the app start.

Code: `launcher_background.py`, `launcher_pre_main.py` (a Quit during the start), `launcher_server_reaper.py`.

### How the server is told to stop

The launcher writes `quit` to a private pipe. After ten seconds (`LAUNCHER_STOP_GRACE_SEC`) it forces the tree to stop, sparing the shared engine. It reaps the server before handoff or restart. The server records the cause and stops owed, ends workers and records each task's fate, then does what its seven seconds allow. A signal alone has no timer. Its sender must watch for exit and force a hung server to stop.

On Linux the launcher can signal its child until reap. At startup it skips group TERM and sends KILL through pidfds only, after rechecking the recorded server and each descendant's parentage. Unconfirmed server exit keeps the record and blocks startup.

| Exit code | The server ended | What the launcher does |
|---|---|---|
| 0 | after a stop, or because a saved Panic forbids an automatic start | nothing if it had asked for the stop, otherwise it restarts a server that had served (§2) |
| 1 | by a fault, because its stop hung, or because the next server could not take its place | the same |
| 2 | before it served: the data folder, the settings, the port or a receipt did not allow it | the same |
| 3 | because a change of my body is only half in place or cannot be judged (§2) | the same |
| 42 | for a Restart, a Restore or a Reset | starts the next server |
| 99 | by Panic, which wins over every other code | starts nothing |
| 120 | cleanly, but its last output could not be written | as after 0 |
| 128 plus its number | by a signal | as after 0 |

Code: `launcher.py`, `server.py`; `tests/test_process_custody.py`, `tests/test_memory_view_job.py`.

### Restart and retention

**A stop is written down before anyone waits for it.** A recorded process whose end is not confirmed stays marked, and the next start tries once more before it admits work, but does not wait for proof; `owned_stop_unconfirmed` names what was left. A change of my body (§2) is adopted by the next start only if I restarted myself and every stop was confirmed.

**Only the proved successor** of a Restart may take its receipt, because a later start could wake work my human had since stopped. A damaged receipt returns nothing, and the work waits for Resume; a server that cannot open its receipt refuses to serve. A manual Restart is refused before anything stops when an unfinished update stands in the way or the code cannot be made to run. If only the names of the work cannot be written into the receipt, the Restart goes on and as a rule cancels running work even with a saved state. A Close would have kept it.

**Older versions.** Restore and Replace check local Git before stopping work. Only a complete listing proves absence. Failed reads cannot trigger export. Missing facts, dialogue or thread readers defer checkout until writers stop and export succeeds. Boot skips replay after refusal or unreadable Git. A possible writer, low space or two failed exports keep this version; Main says why. Ask again. Manual checkout can strand stores. Restore treats work as Close does. Late card answers need Resume unless the target reads later owner messages.

**A Reset,** which empties this installation's profile, goes to the next start. It needs proof that nothing of this profile is left: no process, no delegated run and no unanswered start of one. A recorded number that now belongs to another program is no such proof. Without proof nothing is cleared, and my human has to confirm the Reset again.

**An engine on another computer** keeps its connection through a Quit, and through a Restart into a version that can manage remote work. Otherwise the host asks the affected runs it can find to stop and tries to close the connection, and Main names the computers.

**Finished answers** not yet delivered are saved before the exit, and the next server delivers them (§5.1). A fault skips this but still saves the work; a Panic waits for neither.

Code: `supervisor/restart_{retention,returns}.py`, `store_switch.py`, `task_source_store.py`, `remote_engines.py`, `remote_capability.json`, `server.py`. `ouroboros/project_model_capability.json` declares what this version can read, for the version switcher's later target check without imports. `ignores_connection_tier` means it can retain a connection's shared tariff without applying it.

### What stays held after a stop

Held work shows `saved_work_hold` (`door` names the stop), after a manual Restart `owner_restart_hold`, after a Panic also `panic_hold`. A Resume that was used cannot permit a second start, and a stop revokes an unused one.

**Release after a Panic.** My human releases each hold separately, or lets me decide: then my wakes may choose among the works held at that moment, one at a time. Only a native dialog on the desktop gives this permission, not switching my wakes on again. It ends when my wakes are switched off and at every new start. One gap: even after a Panic I can resume work that an earlier Close, fault or Restart holds.

A scheduled follow-up of a stopped work is held, unless I made it independent. A Panic stops no schedule: once I am started again, my human's schedules fall due as usual, but those that need Consciousness wait while it is off.

Code: `supervisor/restart_retention.py`, `supervisor/panic_choice.py`, `supervisor/followup_policy.py`.

### The update door

Update, Replace, Restore and `vcs_rollback` close the writer gate. Server turns get 30 seconds to finish (`REPO_WRITER_DRAIN_SEC`), maintenance up to 30 more. A saved wait alone cannot release an inline thread. Before capturing work and stopping workers and services, the host checks for turns awaiting handoff. A helper's data folder can hide a kept service, and a process can leave its parent's tree. Earlier maintenance known only by group number is spared (`process_group_unproven`).

**A timeout or a pending handoff** stops no work and restores the prior gate. Try again after the named turns finish. After teardown the same server usually returns saved work. Restore or unverified state leaves it awaiting Resume. Unsaved tasks may end as `interrupted`. Stopped services stay stopped. Restart if `restart_required`. With `custody_ownership:unknown` only repairing `state/owned_processes.json` or a copy beside it helps. On Windows, an unconfirmed descendant (`exit_unmeasured`) blocks the update until the program that stopped it sees the end or the computer restarts.

**While the gate is closed,** my human's written words are saved (`worker_chat_lane.admit_owner_turn`) or the chat reports failure. They start when it opens, after Restore only with Resume. Live calls are refused, connectors are asked to retry new turns and no maintenance starts. Conversations and calls continue during conflict resolution but cannot change the repository.

Code: `gateway/control.py`, `maintenance.py`, `drive_pass.py`, `supervisor/active_activity.py`, `supervisor/worker_chat_lane.py`.

### Panic path

Panic is my human's emergency stop. Nothing may delay it: no agent, no queue, no lock and no slow disk (BIBLE "Emergency Stop Invariant"). From an outside chat it needs a skill allowed to deliver messages and the sender and chat bound to my human (§12). While nobody is bound yet, any private sender may stop me without becoming my human. If the host never could tell whether anybody is bound, it refuses.

**What happens.** The host saves `state/panic_stop.flag` across server death and immediately stops owned work, including the engine, kept services and containers named by deployment policy (DEPLOYMENT). On macOS and Linux it also searches by installation mark. Within seconds it switches off Consciousness and Evolution and exits with code 99 even on failure. The saved flag requires a manual start (§2); if saving failed I may restart automatically.

**From the interface** the page sends Panic once, without a question, and outside the desktop window only over an open socket with nothing left to send. It never repeats it or falls back to HTTP, because a late press could stop a server my human has just started. Only `persisted: true` in the answer proves that the press was taken and saved, not that I have exited. Without it the page sends my human to the computer itself, although the press can still arrive late. **From the desktop** the tray or the menu bar needs no server and works when it hangs; the button in the window needs the page. The Android app saves the press first, so that it also works without a server.

**What stays unconfirmed.** Exit 99 proves no other exit. Marks can be hidden ("Work scopes"). Linux may spare unproven descendants (`launcher.log`). Only the remote engine can confirm its work ended (§6.9). See `panic_scope_census` and `process_stop_unconfirmed` in `logs/supervisor.jsonl`. Manual starts retry only `known_members` in `state/panic_sweep_pending.json`.

Code: `server_control.py`, `installation_stop.py`, `panic_source.py`, `launcher_server_reaper.py`.

### Owned daemon stop and startup failure

My shared engine has its home in `data/claudexor`. A Claudexor that my human installed apart from me lives in `~/.claudexor`, which I never touch.

**Stopping** counts only when the end of the process is proved. An accepted request is no proof; to believe it could put a second engine on the same data. No signal goes to an engine that has refused my token.

**Which build starts:** `OUROBOROS_CLAUDEXOR_BIN` when it is set, then a kept newer copy that has served this data and speaks the same protocol, then the build my code names. The engine's data moves only forward, and an older release refuses it. So a newer engine that runs is used as it is, and while the verdict on an update or a change of my body is open the server does not start its engine early; the first task that needs it still does. An isolated review may only join an engine that already runs.

**A start that takes long** answers `daemon_starting` or `daemon_not_answering`; the next attempt joins it. An engine that imports old data answers `daemon_recovery_only`: leave it alone, because ending it breaks the import off.

**A start that fails** is named `heap_exhausted`, `writer_lease_contended`, `engine_floor` (the data belongs to a newer engine) or `unclassified`. If the engine ended with an error before it could be reached, further starts are refused with `daemon_spawn_failed`. The buttons Check accounts and Restart Claudexor (§3.2) or the periodic sweep (§5), among others, lift this in the server; a worker needs a running engine or a new process.

Code: `claudexor_daemon.py`, `claudexor_served_runtime.py`, `claudexor_startup_failure.py`, `claudexor_exit_facts.py`, `update_impact.py`, `review_run_isolation.py`.

### Work scopes

An inherited environment **mark** identifies this installation's processes even outside their parent's tree. Commands, skills and task-bound services also inherit a task mark. The host ends processes bearing it at task end, never on Pause, handover or `interrupted`. A completed task with `service_teardown=keep` leaves its services and, on macOS and Linux, what its commands left running; of a task that failed or was stopped only the kept services stay.

Windows reports `unsupported`. Containers can escape discovery. Linux rechecks required marks, ticks and any saved boot ID under a pidfd. A hidden mark needs a live link to a recorded root (`marker_unconfirmed` otherwise). Recheck links without ticks. Panic binds coarse records to first measured ticks through launcher retry. After a lost result they need independent proof. Without pidfd signalling (`signal_failed`), a retained leader can prove its group. Separate sessions may survive. Skill cards list surviving listeners or show unconfirmed exit.

Code: `process_scope.py`.

### Process custody

Until proven exit, processes may write, spend or hold folders. Compare recorded births before signalling or delaying recovery (§1). Linux can reuse a PID before reporting exit. A forkserver worker waits for proof its descriptor accepts signals, otherwise the server starts a direct child (`spawn`). Unidentified workers get no signal and hold recovery. Before stopping a service, record what might survive it. Only Panic proceeds if that fails.

**Records:** `state/process_ledger.jsonl`, `state/workspace_executor_processes/` for commands, their index `state/owned_processes.json` and pending changes `state/owned_processes.pending/`. After a crash a command nobody asked to stop can run until its task ends or the next server exits.

**Windows recovery.** At ordinary server admission `custody_recovery.py` separates wholly zeroed lines from the known process rows. The original and plan are verified before the replacement; the append lock serializes rewrites and a Windows sharing hold also excludes old timeout appenders during compare and rename. A non-PID header keeps the loss visible through compaction. Startup and positive identity checks (including stop targets and an existing tunnel) can use known rows; they cannot establish absence. A separate ownership copy can restore a measured, missing Claudexor registration, never prove there are no other writers. The engine elects its own writer. While joining an eligible marked Windows startup the manager can capture measured stop handles before the handshake; an invalid descriptor or rejected token does not authorize that capture. Panic takes no new wait. Apply and Restore check the gap before draining work and still check writers at the end. See [investigation and release of holds](../WINDOWS_CUSTODY_RECOVERY.md).

A foreground command with known task and root publishes short checked selectors in its name. For a damaged file these can only exclude unrelated works. For an older zero-filled file a consistent local ownership registration can do so instead; an ambiguous command still holds. A local Windows foreground registration flushes its private temporary before replacement, outside the shared ownership lock.

**Interrupted requests (§6.2).** Outside Panic, `worker_health.py` matches signals and exits to active calls or a Vision child's unique open send by birth. An update must also reach Restart. Missing proof leaves the cause unknown.

**Kept services** are stopped at every exit of this server, after a crash by the next start, and nothing starts them again. The page Activity stops one, and so can a root task that does not act for an outside chat, once the task that started the service has finished. Their declared outputs are saved then; if that failed or the server ended, Save outputs in Activity still can.

**Outside my own processes.** The end of the `docker` client is not the end of the program in the container, so the host reads that inside the container. The SSH client of a linked Ouroboros (§12.1) ends with the server. Until its end is proved, its sockets stay and the link stays down; the server tries again by itself, so nobody should delete them.

**Test runs** through `safe_test` and `run_tests.py` hold their processes together and get folders of their own. After a bare `pytest` nothing guarantees the cleanup.

**Who may still write to a folder.** Before Continue starts a new attempt, a task gives up its worker to sleep or a folder is removed, the host asks which processes of the earlier work still live. Until it knows, Continue waits, the worker stays, and the folder is kept (`process_custody_unreadable`, `process_exit_unconfirmed`).

Code: `process_custody.py`, `owned_shutdown.py`, `workspace_executor.py`, `tools/shell_process.py`, `launch_custody.py`, `docker_process_observer.py`, `test_environment.py`, `scripts/run_tests.py`.
