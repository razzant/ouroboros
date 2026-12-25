# Process Custody Rule

Read this before you start or end a process, or change a shutdown, a Restart, Panic, the stop of the shared engine (Claudexor) or a test runner. ARCHITECTURE §9 says what each shutdown stops and keeps.

### Starting a process

**Decide who will end it before you start it,** or it outlives its parent and a Stop may miss it. Here the owner of a process is what is to end it, never the person: a task, a delegated run, a test run, the installation or a generation, which is the server from one start to the next. It ends the process or hands it to an owner that lives longer. What a command leaves running is ended once the final result of its task is stored, not at a Pause or a handoff (ARCHITECTURE §9 "Process custody").

**Choose the way to start by who waits for the process.**

- **Nobody waits, or the wait has no limit.** `spawn_supervised` in `ouroboros/process_custody.py` starts a `subprocess.Popen`, writes it into the ledger, `state/process_ledger.jsonl`, and ends it again if that fails. A sweep goes through the ledger and ends what has lost its owner. The `scope` you give tells it when: a `task` process after the task that `owner_task_id` names (without that id it is kept like a `session` process), a `session` process when the server is next started, and a `daemon` process never, because it belongs to the installation. Only a skill companion, which has this scope too, is ended by the next server, because that server starts one of its own. For a `multiprocessing` process, or where your own code has to start the process, call `record_process` as soon as you have its number (PID), because the sweep cannot see it before.
- **The call waits, but a Stop must reach the process meanwhile,** as with a Git command. Take the three steps of "Commands that a call waits for".
- **The call waits for a limited time and ends the process itself on every failure.** A plain `Popen` is enough.

**Say who ends it at every shutdown.** `tests/test_process_custody.py` fails until you do. Every function with a call from `_START_CALLS`, such as `spawn_supervised`, or with a `multiprocessing` `Process` needs its kind in `_PROCESS_KINDS`. A file that calls `Popen`, `contained_popen` or `Process` also needs its reason in `_SPAWN_ALLOWLIST`. For each kind `_STOPPERS` names who ends it at Quit, Restart, Panic and a fault, or why it may stay. The test sees that the shutdown calls this stop, not that the stop works. It is blind to a second start in a function already listed, a new caller of a shared helper and what a library starts, so check those yourself.

**Give a child the right parent and marks.** A Python program of ours first calls `start_parent_lifeline`, which ends it and the group it leads when its parent dies. On Windows it does so only for a worker; any other child needs a Job. Whoever starts it puts `lifeline_parent_env()` into its environment last, because an inherited value names a grandparent, and a child with another real parent ends itself at once. A `multiprocessing` child watches its parent directly and needs no such entry (ARCHITECTURE §1 "Runtime topology", `tests/test_pid1_parent_lifeline.py`).

A process that is to outlive its task must not inherit the task's marker in its environment, or it ends with the task (`shed_scopes` in `ouroboros/process_census.py`). A program of ours that records processes itself takes the server's session id as a start argument (`adopt_session_id`), or the next sweep ends those processes as leftovers. Never pass it in the environment, where it would outlive a restart and protect real leftovers.

**Turns of a conversation** run in workers that are recorded like all others. Live calls and turns whose worker could not start run on a thread of the server instead (ARCHITECTURE §5 "Conversation lane"). They have no process, so never record, kill or start such a slot again by PID (`supervisor/inline_carrier.py`).

### Proving whose process it is

**Prove that a process is ours before you signal it.** The system gives the number of a dead process to a new one, and another installation can run the same command. So a name, a command line or a port alone proves nothing. Two things do:

- **A row of the ledger,** if the process that has the number now was born at the recorded moment. The system tells the birth, which stays the same when a program replaces itself with another (`exec`). Some older rows hold less: only the date that `ps` prints, which depends on the language and time zone of whoever asks, or a start time that can come again after a reboot. For those the hash of the command has to agree as well.
- **Membership in a task, in one start of a service or in the installation.** A marker in the environment shows it (`OURO_{INSTALL,TASK,LAUNCH}_SCOPE_<hex>=1`), or a recorded process group whose number has not been reused, or a process recorded with its birth. For a service, or a command that was admitted by the memory it needs, the descent from a process found that way counts too; the end of a task and Panic do not follow it. Record a group or a process beside the marker, because macOS hides the environment of its own programs and a shell can exit before its children. Measure every birth once more before the signal (`ouroboros/process_scope.py`).

**In doubt, spare the process and keep its row.** A signal needs the proof. Weaker evidence counts only in old records of the server that hold no birth (`launcher.py`), and never copy that into new code. The record of a command that an older version wrote holds at most a hash of its command line. That proves nothing, so the record stays and nothing is signalled until its number is free (`ouroboros/workspace_executor.py`). For a row without a marker `signal_recorded` in `ouroboros/process_custody.py` asks for it at the sweep, before an update and at a shutdown, and `stop_ledgered_processes` for the engine and the tunnels.

**What could not be read or ended is unverified, not gone.** Its record stays, and a later sweep or start tries again. Three things close a record (`tests/test_owned_stop_identity.py`, `tests/test_task_scope_lifetime.py`, `tests/test_launch_stop.py`):

- The exit has been measured. The group of a service has ended only when its members are gone too, not with its first process.
- Another birth has been measured under the number or, for those older rows, another date together with another command. Then the process is a stranger, recorded as `not_ours`. It gets no signal, and nobody waits for it. A changed command alone, a failed measurement, a refused signal (EPERM) or a passed deadline shows no such thing.
- The cleanup after a finished task or a Panic has recorded an outcome that no later try could change: only processes that refuse our signal are left, or the system cannot list processes by their marker at all, as on Windows. For a service a refused signal closes nothing, because it proves no end; on Windows its record closes once the exit of its first process is confirmed.

Write the evidence down first, and keep the record if that fails (`ouroboros/owned_shutdown.py`). Remove only the row you have judged, because a new process may have been recorded under the same number since. A process that does not lead its group proves nothing about that group, which gets no signal on its account. Panic still finds it if the system shows its marker.

### Ending a process

**Ending work starts none.** When a task ends or is stopped, at a Restart and at Quit, settle only what is already running. Install and start no engine there and repeat no start that is still unanswered, or the end of a task could download an engine and buy a run. Such code uses `attach_only_gateway` (`ouroboros/delegate_custody_reconcile.py`) and never `ensure_owned_gateway`. The unanswered start stays recorded, and the periodic sweep of a serving generation may repeat it under its original key (`tests/test_exit_does_not_admit.py`).

**End the tree of a worker only through `kill_worker_tree`** (`supervisor/worker_pool_lifecycle.py`). The worker that first needed the shared engine can be its parent, and an ordinary tree kill would end everybody's paid runs. So this function spares the engine and its descendants (`live_daemon_root_pids`), but if the ledger cannot be read it spares nothing. Pass `keep_services=True` only when a task is cancelled or runs out of time or an idle worker is retired, so that services kept on purpose live on. Panic does not use it and ends the engine too. Any other `kill_pid_tree` in `supervisor/` is a defect. `tests/test_claudexor_custody_lifetime.py` finds such a call in every file but `worker_pool_lifecycle.py` itself; a second one there is left to review.

**The launcher spares the engine too** when it ends a server or a leftover of this installation. It signals the recorded server only when its birth proves it or, if no birth can be compared, when it holds the lock of this data folder (`root_is_served_by`); otherwise it drops the record, because the server's own lock keeps a second one off the folder. A record that cannot be read from the disk is kept, and no signal is sent; one that holds no JSON object names nobody and is removed. An older record without a birth is checked by the server's path and command and, on POSIX, by its process group. Until a server it has signalled is seen to exit, it starts no new one (`launcher.py`, `ouroboros/launcher_server_reaper.py`).

**A port gives no right to a signal,** because another program may have taken the port or the number of a process that has gone. This holds for skill companions too (`ouroboros/extension_companion.py`, `tests/test_companion_tree_stop.py`). The supervisor ends a companion through the process group or the Windows Job it holds, and it spares a child in a session of its own unless that child is proved to serve a port the companion declared. At a close or after a Panic the launcher signals a recorded companion only if its birth agrees with the ledger (ARCHITECTURE §9 "Process custody"). Extend the protection of the engine to no other process.

**Let a living owner end its own process.** An owner in the server, like that of the maintenance children, waits on its own handle and also knows of a start that the ledger does not show yet. So an update asks this code, not the person, to end its children before it stops any worker (chapter 07), and the sweep of the ledger is for a process that no such code holds (`tests/test_maintenance_child.py`).

**Look at every member before files are replaced.** A first process that has exited can leave a child that still writes. So before an update every process of a recorded group counts, and one that cannot be read counts as living (`tests/test_process_custody_liveness.py`). This covers only maintenance children, services and commands (`quiesce_custodied_services`); give any other writer its own stop.

### Commands that a call waits for

A new command takes all three steps of `ouroboros/tools/shell_process.py`:

- `tracked_start` counts the start before the `Popen` and refuses it once a shutdown or a Panic has begun.
- `contained_popen` starts the process so that its whole tree can be held, on Windows in a Job object of its own. Hand it to `publish` at once, before a record or a callback can fail. Then either the stop finds it, or `tracked_start` sees the stop and ends it.
- `retire_tracked`, called however the command ended, lets go only when the first process has exited and the whole tree is measured empty. A tree that lives or cannot be read stays on the list for later tries, because a child can go on writing after the command has returned.

The result of the command is a separate matter and depends on the first process only. The group recorded with the task helps a later sweep find the tree but passes on no handle, so nobody else can end a Windows Job (`tests/test_tracked_command_publication.py`).

### The shared engine

**There is one way to stop it:** `stop_outcome` of its manager, `OwnedClaudexorDaemon` (`ouroboros/claudexor_daemon.py`), for Quit, Panic, Restart Claudexor and a restart that changes the engine's version. It asks the engine to shut down once the engine at our address has accepted our token. Only Panic signals first, because it must not wait: through `panic_stop` or, without a manager, by the rows of the ledger. Force is a separate step with a proof of its own: this manager started the process, or a row of the ledger matches. A refused token, a damaged address file or an error code gives no right to a signal, because somebody else's engine may answer there. Nor does an accepted request or a released lock on the data prove the exit. What was not seen to exit is `unconfirmed` and keeps its record (`tests/test_claudexor_custody_lifetime.py`).

**A stop works with what is installed.** It downloads nothing and needs Node but not npm, on Windows and in the packaged app too. It runs the command-line program of the serving version, or the pinned one if no copy was kept (`resolve_cli_command(require_npm=False)`). Code that only looks the engine up (`read_owned_gateway`) starts and installs nothing either, asks about no account and follows no socket or port setting of another home.

**Never wait while you hold the manager's lock,** or nobody else can reach the manager. Preparing a version, talking to the engine and waiting for its exit happen outside it. `CLAUDEXOR_OPERATOR_STOP_TIMEOUT_SEC` limits the request to stop, and `CLAUDEXOR_STOP_EXIT_WAIT_SEC` the wait for the exit (`ouroboros/runtime_limits.py`).

**A failed start blocks the next one.** If the engine ends with an error or by a signal before it has published its control file (`ExitFact.failed_without_control`), the manager does not start it again. Nothing else sets this block. The log is read only to name the cause (`ouroboros/claudexor_startup_failure.py`). Its words start, stop and block nothing; they only decide whether Main gets the notice that a newer engine has already used the data (`engine_floor_notice` in `ouroboros/engine_pin_policy.py`). The engine can die after its caller has left, so `_settle_exited_child` looks for a dead child before every start, when a living engine answers and at a stop. Under the manager's lock it notes the exit and sets the block in one step, so that no second caller slips in between, and it reads the log only after releasing the lock.

The block is lifted by the periodic sweep (`ouroboros/server_maintenance.py`), which then tries once on a thread of its own, by the owner's Check accounts or Restart Claudexor, by a living engine that answers, or by a new manager. Add no waiting time, no counter and nothing else that tries again. Do not choose the engine's memory in the host: the engine recommends its own, and a value in the owner's `NODE_OPTIONS` wins and must go on reaching it. Which of two engines may write to the data is for the engines to settle (`tests/test_claudexor_startup_failure.py`; ARCHITECTURE §9 "Owned daemon stop and startup failure").

### Restart and Panic

**First what can refuse, then what stops work.** The owner's Restart looks for an unfinished update, moves a managed checkout (`safe_restart`) and writes its transaction. Only then does `_stop_owned_work` (`ouroboros/server_restart.py`) end anything, and from there on the restart always follows, because other parts already act on the saved transaction. A stop that cannot be confirmed is logged as critical, keeps its record for the next generation and delays nothing. Build such a stop from `request_cancel`, `kill_workers(reconcile_delegate_custody=False)` and `reconcile_orphaned_runs` over `read_owned_gateway`. Start no engine there, take the outcome of a stop from `stop_outcome` and not from the manager's private error, and add no state, waiting phase, lease or event for it (`tests/test_manual_restart_execution.py`).

**Never exchange the engine's version under a running engine.** Stopping one version and choosing the next are separate steps. On every requested restart `_stop_owned_daemon_for_new_pin` stops the running engine if the next generation asks for another version or build. An engine with a newer plain version (`x.y.z`) stays, because its data may be closed to an older one, and any engine stays if either version cannot be read. This happens after the workers have ended and before the optional cleanup, and a stop that fails holds nothing up (`tests/test_planned_restart_engine_pin.py`).

**Nothing takes an accepted Panic back or makes it wait** (BIBLE "Emergency Stop Invariant"). If the thread that should run it cannot start, the code that accepted it runs it itself. Every owner of a process is asked on its own, so that neither an owner nor a log that fails holds up the rest, and the last writes before the exit have limits. So a new kind of owner needs a request that does not wait (`request_only`) and an attempt of its own in `execute_panic_stop` (`ouroboros/server_control.py`, `tests/test_server_control_panic_daemon.py`).

**Test what a restart gives back with all four kinds of work:** saved work, a planned delegated run, a wait for the owner and a task held for its Project (`tests/test_planned_delegate_assignment.py`). Saved work and the queue return only to the generation that directly follows. A wait for the owner or a planned run that has not been handed out keeps its own conditions instead, so add no claim that lets it return only once across processes.

**The mind's own Restart** (`request_restart`) counts only when the server has confirmed it. From then on no independent work is started except the owner's turns, while running work, its controls and a start already committed go on. When the asking task has finished, the server waits a limited time for the rest, and it saves what the owner writes meanwhile for the next generation or refuses it. The hold is lifted without a restart only when that task is known to have failed or the restart is known to be refused or not needed. What could not be read is tried again (`tests/test_agent_restart_intent.py`).

### HTTP routes of isolated extensions

Only an isolated extension answers its HTTP routes from a child process (chapter 06, "Extension dispatch and isolated dependencies"). Any other route runs inside the server, where an asynchronous handler that blocks holds up everything.

For an isolated one `ouroboros/extension_process_runner.py` prepares the files of the call, starts and records the child and gives it one limited time to be ended and to exit, and `ouroboros/extension_route_stream.py` passes its answer on. Start and record the child, close its pipes and end it off the server's event loop, or all other requests wait. Tie the call to the loaded version of the extension before the child starts, so that a reload can cancel the right answer. Set no limit for the whole answer or its first byte, because a slow reader may take long (ARCHITECTURE §3 "Out-of-process extension responses").

### Test runs

`scripts/run_tests.py` and the lanes of the commit gate run each pass in a `ProcessContainer(lifeline=True, overload=True)` (`ouroboros/process_containment.py`), and so should any new runner of whole passes. `scripts/safe_test.py` uses the lifeline alone.

**The lifeline** ends the tree when its runner dies. On Linux and macOS a second process, the guardian, watches a pipe to the runner (`ouroboros/process_lifeline.py`). On Windows the system closes a Job that ends its members. Release the run's folder only if the first `reap`, the guardian's included, came back clean. A later call scans nothing and only repeats that answer.

**The memory watch** (`ouroboros/process_overload.py`) ends a run and turns it red only if its tree has outgrown the memory it was admitted with and the computer is short as well: less memory is free than the reserve, or macOS reports critical pressure. Its message, `overload_stop: …`, names the largest process. A sample it cannot read is skipped and said once. The watch only adds up the resident memory of the processes it knows and, except on Windows, looks for detached ones by their token every five seconds. Two gaps remain: a detached child that has dropped its token, and the death of runner and guardian at the same time (`tests/test_process_owner.py`).

The budgets are the `TEST_*` values in `ouroboros/config.py` and `ouroboros/test_parallelism.py`. A run that a test starts gets one worker slot unless the test gives it more. The pool of workers shares the reader of free memory and the reserve (ARCHITECTURE §5 "Workers: how many, and when one is ready").

### Claims about Windows

Prove on Windows itself, not with stand-ins on another system, what you claim there about a process's birth or command, a Job, the handle a restart passes on, or the stop of an earlier generation (`tests/test_windows_restart_native.py`). An import that works from source does not show that it works in the packaged app, so check the package. `psutil` is installed only on Windows (ARCHITECTURE §1 "Platform substrate").
