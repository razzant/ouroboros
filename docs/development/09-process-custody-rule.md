# Process Custody Rule

Read this before you start or end a process, or change a shutdown, a Restart, Panic, the stop of the shared engine (Claudexor) or a test runner. ARCHITECTURE §9 says what each shutdown stops and keeps.

### Starting a process

**Decide who will end it before you start it,** or it outlives its parent and a Stop may miss it.

**Choose the way to start by who waits for the process.**

- **Nobody waits, or the wait has no limit.** `spawn_supervised` writes the process into the ledger, `state/process_ledger.jsonl`. A sweep ends what has lost its owner, by the `scope` you give: `task` after the task that `owner_task_id` names, `session` and every `task` at the server's next start, `daemon` never, except a skill companion, which the next server ends. After your own `Popen`, call `record_process` at once. A `multiprocessing` child calls it itself before any work: the number (PID) its parent has may be a stranger's by then.
- **The call waits, but a Stop must reach the process.** See "Commands that a call waits for".
- **The call waits for a limited time and itself ends the process on every failure.** A plain `Popen` is enough.

**Say who ends it at every shutdown:** Quit, Restart, Panic and a fault. `tests/test_process_custody.py` fails until its tables hold the new start. It does not see whether the stop works, a second start in a listed function, a new caller of a shared helper or what a library starts.

**Give a child the right parent and marks.**

- A Python program of ours first calls `start_parent_lifeline`, which ends it and the group it leads when its parent dies. On Windows it ends only a worker itself; everything else needs a Job.
- Whoever starts it with `Popen` puts `lifeline_parent_env()` into its environment last, or an inherited value makes the child end itself at once (`tests/test_pid1_parent_lifeline.py`).
- A process that is to outlive its task must not inherit the task's marker (`shed_scopes`).
- A program that records processes itself takes the server's session id as a start argument (`adopt_session_id`), never in the environment, where it would outlive a restart.

A live call and a turn whose worker could not start run on a thread of the server. Never record, kill or start them by PID.

Code: `process_custody.py`, `process_census.py`, `supervisor/inline_carrier.py`.

### Proving whose process it is

**Prove ownership before signalling.** Recheck birth just before delivery; hold a Linux scope target by descriptor (`HeldPid`). Names, commands and ports can match another installation, even for skill companions (`tests/test_companion_tree_stop.py`). Proof:

- **A row of the ledger,** if the process that has the number now was born at the recorded moment. If a row holds only a weaker start time, such as a `ps` date, the hash of the command must agree too.
- **Membership** by mark, recorded birth or group with a proven leader or independently proven member. Panic keeps Linux ticks across retries even without a boot ID. Recheck ticks, saved boot ID and required marks under a pidfd. Record identities or groups too as macOS can hide marks. Only leaders register groups. Keep POSIX service and maintenance leaders unreaped (`contain=contained_popen`). Without pidfd signalling, use only a published, retained group after exclusions. A target's denial stands.
- **Linux workers** (`hold_child`) enter through a proven forkserver descriptor or as direct children, whose numbers stay reserved until reap. Use `child_runs` and signal through `Process`. Broker reports can arrive late or give 255 on broker death. Unknown ownership blocks updates (`tests/test_unproven_process_group.py`).

**What could not be read or ended is unverified, not gone: spare it and keep its row.** Only this closes a record:

- The exit has been measured. A service has ended only when the members of its group are gone too; on Windows only the process that stopped it can see its whole tree end, and otherwise the record stays until Windows counts a new start of the computer (`exit_unmeasured`).
- Another birth has been measured under the number or, for a row with only a `ps` date, another date and another command.
- The cleanup after a finished task or a Panic has recorded an outcome that no later try could change.

Save evidence first. Remove only rows read before proving exit: the number may recur. Neither timeout nor command change alone proves exit.

Code: `platform_process_target.py`, `platform_linux_abi.py`, `process_scope.py`, `owned_shutdown.py`, `workspace_executor.py`, `launcher.py`; `tests/test_owned_stop_identity.py`, `tests/test_task_scope_lifetime.py`, `tests/test_launch_stop.py`.

### Ending a process

**Ending work starts none.** When a task ends or is stopped, at a Restart and at Quit, settle only what is already running. Start no engine and leave an unanswered start recorded for the periodic sweep, or a task's end could buy a run. Use `attach_only_gateway`, never `ensure_owned_gateway` (`tests/test_exit_does_not_admit.py`).

**Except in Panic, which ends the engine too, end the tree of a worker only through `kill_worker_tree`** (`supervisor/worker_pool_lifecycle.py`). A worker can be the engine's parent, and an ordinary tree kill would end everybody's paid runs. This one spares every live `daemon` of the ledger with all under it, unless the ledger cannot be read; spare nothing else this way. Pass `keep_services=True` only when a task is cancelled or runs out of time or an idle worker is retired. `False` says that something of the tree was not seen to end; an update looks again and is blocked meanwhile. Elsewhere in `supervisor/` a call of `kill_pid_tree` is a defect (`tests/test_claudexor_custody_lifetime.py`).

**The launcher spares the engine too.** On Linux only `LinuxChild` signals and reaps its direct child. A recorded server needs a matching birth or, if incomparable, this folder's lock. Only legacy records without birth use path, command and POSIX group. Never extend this exception. Confirm exit before starting another server.

**Let the code that holds a process end it,** because it also knows of a start that the ledger does not show yet. It looks for what a child has started while the child still runs, ends all of it together, and before it frees the number closes the record or notes in it what stays unconfirmed (`ouroboros/held_launches.py`, `tests/test_maintenance_child.py`).

**Before an update every process of a recorded group counts,** an unreadable one as living (`tests/test_process_custody_liveness.py`). The one exception, never signalled, is maintenance of an earlier server of which only the group's number is left (`unproven_group`). This covers recorded maintenance children, services and commands; give any other writer its own stop.

Code: `delegate_custody_reconcile.py`, `launcher.py`, `launcher_server_reaper.py`, `extension_companion.py`.

### Commands that a call waits for

A new command takes all three steps of `ouroboros/tools/shell_process.py`:

- `tracked_start` counts the start before the `Popen` and refuses it once a shutdown or a Panic has begun.
- `contained_popen` starts the process so that its whole tree can be held. Hand the process to `publish` before anything can fail, or a stop cannot find it.
- `retire_tracked`, called however the command ended, lets go only when its process group or Job is measured empty (`tests/test_tracked_command_publication.py`).

### The shared engine

**There is one way to stop it:** `stop_outcome` of its manager, `OwnedClaudexorDaemon`. It asks the engine to shut down once that engine has accepted our token. Panic, which must not wait, signals first; so does any stop while the engine still starts or cannot be reached. Force needs its own proof: this manager started the process, or a row of the ledger matches. A refused token or an error code gives no right to a signal, because somebody else's engine may answer there. An engine not seen to exit is `unconfirmed` and keeps its record.

**A stop works with what is installed.** It downloads nothing, and only the request to shut down needs Node, never npm. Code that only looks the engine up (`read_owned_gateway`) starts nothing either and asks about no account.

**Never wait while you hold the manager's lock,** or nobody else can reach the manager.

**A failed start blocks the next one.** If the engine ends with an error or by a signal before it has published its control file, the manager does not start it again. The block is lifted by the periodic sweep, which then tries once, or the owner's Check accounts or Restart Claudexor (these in the server only), by an engine that answers, or by a new manager. Add no wait, counter or anything else that tries again. Do not choose the engine's memory in the host: a value in the owner's `NODE_OPTIONS` wins and must go on reaching it.

Code: `claudexor_daemon.py`, `claudexor_startup_failure.py`, `engine_pin_policy.py`, `runtime_limits.py`, `server_maintenance.py`; `tests/test_claudexor_custody_lifetime.py`, `tests/test_claudexor_startup_failure.py`.

### Restart and Panic

**First what can refuse, then what stops work.** The owner's Restart looks for an unfinished update and saves its own transaction. Only then does `_stop_owned_work` (`ouroboros/server_restart.py`) end anything, and from there on the restart always follows. An unconfirmed stop does not delay the restart, so add no waiting phase, state or event for it (`tests/test_manual_restart_execution.py`).

**Never exchange the engine's version under a running engine.** A requested restart stops the engine if the next server asks for another version or build. An engine with a newer `x.y.z` version stays, because its data may be closed to an older one. Any engine stays if a version cannot be read (`tests/test_planned_restart_engine_pin.py`).

**Nothing takes an accepted Panic back or makes it wait** (BIBLE "Emergency Stop Invariant"). Every part that holds processes needs a request that does not wait (`request_only`) and an attempt of its own in `execute_panic_stop` (`ouroboros/server_control.py`, `tests/test_server_control_panic_daemon.py`).

**Test what a restart gives back with all four kinds of work:** saved work, a planned delegated run, a wait for the owner and a task held for its Project (`tests/test_planned_delegate_assignment.py`). Saved work and the queue return only to the very next server, which hands on what it could not apply. A wait for the owner and a planned run not yet handed out keep their own conditions, so add no record that would let them return only once.

**The mind's own Restart** (`request_restart`) counts only when the server has confirmed it. While it is pending, no new independent work starts except the owner's turns and outside chats (ARCHITECTURE §6.13 "Asking for a restart"; `tests/test_agent_restart_intent.py`).

### HTTP routes of isolated extensions

Start and record the child that answers such a route, close its pipes and end it off the server's event loop, or all other requests wait. Tie the call to the loaded version of the extension before the child starts, so a reload cancels the right answer. Set no limit for the whole answer or its first byte, because a reader may be slow.

Code: `extension_process_runner.py`, `extension_route_stream.py`.

### Test runs

Give each pass a `ProcessContainer(lifeline=True, overload=True)`, as `scripts/run_tests.py` and the hermetic commit gate do.

**The lifeline** ends the tree when its runner dies. Detached children can escape on macOS and Linux.

**The memory watch** stops a tree over its allowance (`overload_stop`) only when the host is short on memory. It blames no test.

A nonempty first `reap` blocks the gate even at bytecode warmup. Only `unproven` (uncertain exit) holds the folder. `run_tests.py` reports a failed or stopped warmup and runs cold.

Code: `scripts/safe_test.py` (lifeline alone), `config.py` (the `TEST_*` budgets), `test_parallelism.py`, `process_containment.py`, `process_lifeline.py`, `process_overload.py`; `tests/test_process_owner.py`.

### Claims about Windows

Prove on Windows itself what you claim there about a process's birth or command, a Job, the handle a restart passes on, or the stop of an earlier server (`tests/test_windows_restart_native.py`). An import that works from source can fail in the packaged app: check it there.
