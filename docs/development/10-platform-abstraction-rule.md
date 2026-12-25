# Platform Abstraction Rule

Read this before you call one operating system directly, start a program, store a path, or write or lock a state file.

### Calls to one operating system

**Go through `ouroboros/platform_layer.py`** for processes, signals, locks and console windows (ARCHITECTURE §1 "Platform substrate"). A call that another system lacks can stop Ouroboros from starting there, or it means something else. On Windows `os.kill(pid, 0)`, the usual test whether a process lives, sends Ctrl+C to a whole console group, so use `pid_is_alive`. Do not use directly:

- the modules `fcntl`, `resource`, `grp`, `pwd`, `msvcrt` and `winreg`, and Windows libraries through `ctypes.windll`
- `os.kill`, `os.killpg`, `os.setsid`, `os.getpgid`, `signal.SIGKILL` and `signal.SIGTERM`
- the system's flags for a new process: in the layer `subprocess_new_group_kwargs()` gives it a group of its own, so that all of it can be ended, and `subprocess_hidden_kwargs()` keeps Windows from opening a console window for it

Beside the layer, `platform_darwin_abi.py` and `platform_win32_abi.py` declare the system's functions; only the layer may import the second. `platform_process_target.py` observes a process or holds on to it, so that its number cannot be reused. `platform_peer.py` finds the program behind a local connection, for diagnosis only, and `platform_tcp_owner.py` tells on Windows who owns such a connection or a file.

**If a call has to stay outside the layer,** put the import inside the function that needs it and guard it, by a check of the system or by handling the failed import, so that the file still loads elsewhere. Say in the code why. The existing calls have three reasons:

- **The layer cannot be imported there.** `body_switch.py` changes Ouroboros's code before any of it is loaded, and `launcher_windows_runtime.py` repairs the console window of an older app before the package is imported. `git_selection.py` sets one Windows flag itself, because the layer imports this file.
- **The call belongs to one owner,** and no general function could make its choices: the title bar and the light or dark mode of a window in `launcher_appearance.py`, the sign-in entry in `windows_autostart.py`, opening files by handle in `confined_files.py`, cloning and compressing files in `artifact_storage.py`, and the disk priority of a child process in `storage.py`. The last two are best effort: a refused clone becomes an ordinary copy, and the priority reached is reported.
- **The layer has nothing for it.** `extension_process_runner.py`, `llm_observability.py`, `server_process.py`, `memory_view_job.py` and `update_generation_facts.py` read or set what a process may use with `resource`, which Windows lacks.

The list is not complete and no test reads it. What allows a call is its guard and its stated reason, not a place in this list. `launcher_tray.py`, `maintenance.py`, `peer_win_ssh.py`, `store.py`, `win_hosting.py` and `win_hosting_setup.py` call Windows directly too.

**What the tests see.** `tests/test_platform_guard.py` finds the calls and signals above anywhere in `ouroboros/`, `supervisor/` and `server.py`, not in `launcher.py`, and `fcntl`, `msvcrt`, `winreg` and `resource` only where a file imports them at its top. It also fails when `launcher.py` or a `launcher_*.py` module starts a program without asking for a hidden window, and when any code detaches a process from its console, because then every console program below it opens a window. Imports inside functions, `grp`, `pwd`, `ctypes` and other flags are left to review (CHECKLISTS `cross_platform`).

`tests/test_launcher_source_handoff.py` covers the handover from the installed app to the launcher in the checkout. What the desktop app starts opens no window, and a start from a terminal keeps its console. Only the console window that an older app leaves open is repaired, before the package is imported, and never that of a launcher somebody started by hand, even with the same `--seed-bundle`.

A unit test of the launcher uses a port where nothing listens, such as 1, and keeps `tests/launcher_network_guard.py`, or it could reach the running installation. The guard refuses every connection and fails the test at its end, even if the code swallowed the error.

### Paths and names

**Build paths with `pathlib.Path`** and never write a separator by hand. Only review checks this.

**A stored path into the app goes stale** when the app is moved or reinstalled, so the code that stores one must plan for that. A skill's Python environment is pointed at the new interpreter when its packages are next prepared (`rebind_python_env`). The sign-in entry follows at the next start of the app if the old copy is gone, and a disabled one stays disabled (`ouroboros/desktop_autostart.py`). The `ouroboros` command is repaired only when the person runs Install CLI again or, on Windows, turns on remote hosting. The receipt for installed dependencies needs no repair, because it notes paths inside the app relative to it (`supervisor/git_ops_reset.py`).

**No tracked name may look like an application to macOS** (`.app`, `.service`, `.placeholder`, `.remoteplaceholder`), or every checkout shows up in Spotlight as a broken app (`tests/test_no_application_names.py`). Folders that can contain such names, the mirror of compiled Python files and the temporary folders of `scripts/safe_test.py`, get a name ending in `.noindex`, which Spotlight skips. So do new copies for reviews and tasks, whose thousands of files nobody searches (`ouroboros/unindexed.py`). Never hide what a person keeps: projects, Deliverables, uploads and task results.

### Shared state-file helpers

**Write whole files with `atomic_write_json`, `write_text_atomic` or `write_bytes_atomic`** from `ouroboros/utils.py`, not with `Path.write_text`. Only review checks this. After a crash the old file or the new one is complete, and the bytes are those you gave on every system, so a hash stays the same. With `fsync=True`, as `atomic_write_text` in `supervisor/state.py` sets it for `state.json` and its second copy, the content also survives a power cut, but the new name may not. So before you remove the only other copy of a file, call `fsync_folder` on the folder too, and keep the original if that fails. All these functions replace the whole file. To add a line to a log use `append_jsonl`, which promises less, because a crash can cut the last line. `read_json_dict` answers `None` for a missing file, an unreadable one and one that holds no JSON object, so use it only to show something. Whoever decides or writes by the answer takes `read_json_strict`: there `None` means that there is no file, and a file that cannot be read or is damaged raises an error. If several processes change one JSON file, use `update_json_locked`, or one overwrites another's change.

**Take the lock that all other users of the file take.** `platform_layer.acquire_exclusive_file_lock` and `release_exclusive_file_lock` serve one short operation: the lock is a file, removed at the end. Pass `owner_aware_stale=True`, as most callers do, and a lock that a crash left behind is taken over as soon as the process it names is proved dead. Without it the lock must first be older than `stale_sec`, 90 seconds unless you say so. A wait that ends before that returns `None`, and then the caller must not write. A second kind locks a file that stays (`file_lock_exclusive`, `file_lock_exclusive_nb`, `file_lock_shared`), and the system frees it when its holder ends. It serves one short write, as for memory and knowledge, and a whole life too, as `server_entrypoint.admit_data_root` holds `server.lock`. Never delete such a file, or the next one locks a new file while the old holder still lives. The launcher's PID lock still deletes its file at release; do not copy that.

**Settings have a lock of their own** in `ouroboros/config.py`, which the migrations at the start take too. So write settings only through `save_settings` or `ouroboros/gateway/owner_settings.py`, and write nothing if the lock cannot be had.

**To take a free name, do not look first and then rename.** `publish_exclusive` and `rename_exclusive` from `ouroboros/platform_file_rename.py` give a file a name only while nothing else has it. The registry of Projects also swaps two names in one step with `rename_exclusive`, which Windows cannot do. What the system or the volume lacks is reported, never imitated, and the caller decides what follows. The registry's lock file, once released, holds the proof that its spare copy is the latest, so never delete it (PERSISTENCE, `state/projects.json`).
