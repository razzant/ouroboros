# Platform Abstraction Rule

Read this before you call one operating system directly, start a program, store a path, or write or lock a state file.

### Calls to one operating system

**Go through `ouroboros/platform_layer.py`** for processes, signals, locks and console windows (ARCHITECTURE §1 "Platform substrate"). A call that another system lacks can stop Ouroboros from starting there, or it means something else: on Windows `os.kill(pid, 0)`, the usual test for a living process, sends Ctrl+C to a whole console group, so use `pid_is_alive`. Do not use directly:

- `fcntl`, `resource`, `grp`, `pwd`, `msvcrt`, `winreg` and `ctypes.windll`
- `os.kill`, `os.killpg`, `os.setsid`, `os.getpgid`, `signal.SIGKILL` and `signal.SIGTERM`
- the system's flags for a new process: `subprocess_new_group_kwargs()` gives it a group of its own, and `subprocess_hidden_kwargs()` keeps Windows from opening a console window for it

**If a call has to stay outside the layer,** put the import inside the function that needs it, guard it by a check of the system or by handling the failed import, and say in the code why. There are three good reasons: the layer cannot be imported there (`body_switch.py`), the choice belongs to one module (`launcher_appearance.py`, `windows_autostart.py`, `confined_files.py`, `artifact_storage.py`, `storage.py`), or the layer has nothing for it (`server_process.py`, `extension_process_runner.py`).

**What the tests see.** `tests/test_platform_guard.py` finds the calls and signals above in `ouroboros/`, `supervisor/` and `server.py`. It also fails when launcher code starts a program without asking for a hidden window or passing on its own console, and when any code detaches a process from its console. The rest is left to review. A unit test of the launcher uses a port where nothing listens and keeps `tests/launcher_network_guard.py`, or it could reach the running installation.

Code: `platform_layer.py`, `platform_darwin_abi.py`, `platform_win32_abi.py`, `platform_process_target.py`, `platform_peer.py` (for diagnosis only), `platform_tcp_owner.py`; `tests/test_launcher_source_handoff.py`.

### Paths and names

**Build paths with `pathlib.Path`**, never with a hand-written separator.

**A stored path into the app goes stale** when the app is moved or reinstalled, so the code that stores one must plan for that. When the sign-in entry is given its new path, a disabled one stays disabled (`desktop_autostart.py`).

**No tracked name may look like an application to macOS** (`.app`, `.service`, `.placeholder`, `.remoteplaceholder`), or every checkout shows up in Spotlight as a broken app (`tests/test_no_application_names.py`). Folders that can contain such names, and new copies for reviews and tasks, get a name ending in `.noindex`, which Spotlight skips (`unindexed.py`). Never hide what a person keeps: projects, Deliverables, uploads and task results.

### Shared state-file helpers

**Write whole files with `atomic_write_json`, `write_text_atomic` or `write_bytes_atomic`,** not with `Path.write_text`: after a crash the old file or the new one is complete. With `fsync=True` the content also survives a power cut, but the new name may not. So before you remove the only other copy of a file, call `fsync_folder` on the folder too, and keep the original if that fails. `append_jsonl` adds a line; a crash can cut it.

**Use `read_json_dict` only to show something,** because it answers `None` for a missing and a damaged file alike. Whoever decides or writes by the answer takes `read_json_strict`, where a damaged or unreadable file raises an error. If several processes change one JSON file, use `update_json_locked`, or one overwrites another's change.

**Take the lock that all other users of the file take.** `acquire_exclusive_file_lock` serves one short operation. Pass `owner_aware_stale=True`, so that a lock left by a crash is taken over once its process is proved dead. If it returns `None`, do not write. `file_lock_exclusive`, `file_lock_exclusive_nb` and `file_lock_shared` lock a file that stays. Never delete such a file, or the next one locks a new file while the old holder still lives. The lock file of the Projects registry also proves that the registry's spare copy is the latest.

**Write settings only through `save_settings` or `gateway/owner_settings.py`,** which take the settings' own lock. If the lock cannot be had, write nothing.

**To take a free name, do not look first and then rename.** `publish_exclusive` and `rename_exclusive` give a file a name only while nothing else has it; the second can also swap two names. Where the system cannot do this, never imitate it.

Code: `utils.py`, `config.py`, `supervisor/state.py`, `platform_file_rename.py`.
