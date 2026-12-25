"""Captured body-switch helper: moves an ARMED adoption into the serving checkout.

Standard library plus the Git CLI only; it never imports the product. The
package-init hook (``ouroboros/__init__.py``) executes the COPY captured outside
the tree at authorize time, before any other body module is imported, with
``SERVING_ROOT`` injected — never the tree's own copy, which may be mid-switch.

It acts on two phases of ``handoff.json`` and nothing else:

* ``armed`` — the old generation's readers were confirmed stopped. Re-verify
  (base, branch, candidate object, clean switch set, no Panic), then switch.
* ``switching`` — an interrupted switch. Resume it by content.

A ``stuck`` transition refuses the boot (exit 3): a mixed tree is never imported.
Under a deployment policy no captured helper runs: the hook executes this tree's
own copy with ``MANAGED_HELPER_DIR`` (``managed_entry``), which switches nothing.

Order: files first, each changed path replaced atomically (temp + fsync +
``os.replace``), so a crash leaves old-or-new bytes and never a torn file; then
the index entries; the branch compare-and-swap LAST. Recovery reads what is on
disk, so it understands every boundary. Bytes that are neither side — a later
owner edit — are never overwritten: the paths already switched are returned to
the old side, the foreign file stays as found and the transition is abandoned
onto the coherent old tree. A HEAD that is neither side stops before any write.
The same rule holds for the index: an entry that is neither side (a later
``git add``) is never rewritten, in either direction. A file's state is its
content AND its executable bit (where the checkout tracks one), so a
permission-only change is switched like any other.

A process that starts on a ``switched`` tree verifies, BEFORE its imports, that
the checkout is at the candidate and every switch path holds the candidate's
bytes, and leaves that fact on ``sys`` for ``body_adoption.finalize_on_boot``:
the adoption is confirmed from what this process loaded, never from a later
read of HEAD.
"""
import contextlib
import itertools
import json
import os
import stat
import subprocess
import sys
import tempfile
import time

HANDOFF_NAME = "handoff.json"
POINTER_NAME = "ouroboros-body-adoption"
RESTART_EXIT_CODE = 42
STUCK_EXIT_CODE = 3
_TMP_PREFIX = ".body-switch-"
_CHUNK = 200
_DEPS_TIMEOUT_SEC = 900
# Wire names shared with delegate_recovery; the captured helper cannot import the body.
_RESTART_PARENT = "OUROBOROS_PLANNED_RESTART_PARENT_HANDLE"
_RESTART_TRANSACTION = "OUROBOROS_PLANNED_RESTART_TRANSACTION_ID"
_RESTART_BINDING = "OUROBOROS_PLANNED_RESTART_BINDING_HANDLE"
# Test seam only (fault injection at a named boundary); production never sets it.
_FAIL_AT = os.environ.get("OUROBOROS_BODY_SWITCH_FAIL_AT", "")


def installation_panic(root):
    # Both the serving helper and its captured copy use this stdlib-only reader.
    import runpy
    reader = runpy.run_path(os.path.join(os.path.dirname(__file__), "installation_stop.py"))
    return reader["installation_panic"](root)


class _Stuck(Exception):
    """The transition cannot continue without the owner; the tree is left as found."""


class _Foreign(Exception):
    """A switch path holds bytes that are neither the old nor the new side."""


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_handoff(helper_dir):
    with open(os.path.join(helper_dir, HANDOFF_NAME), encoding="utf-8") as fh:
        return json.load(fh)


def write_handoff(helper_dir, handoff):
    _write_json(os.path.join(helper_dir, HANDOFF_NAME), handoff)


def _write_json(path, value):
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(value, fh, indent=1, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def record(helper_dir, handoff, phase, detail=""):
    handoff["phase"] = phase
    handoff.setdefault("events", []).append({"ts": _now(), "pid": os.getpid(), "phase": phase, "detail": detail})
    write_handoff(helper_dir, handoff)


def _git(root, *args, data=None, check=True):
    env = dict(os.environ, GIT_LITERAL_PATHSPECS="1", GIT_OPTIONAL_LOCKS="0")
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    proc = subprocess.run(["git", *args], cwd=root, env=env, input=data,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=_DEPS_TIMEOUT_SEC)
    if check and proc.returncode != 0:
        raise RuntimeError("git %s failed rc=%d: %s" % (
            " ".join(args[:2]), proc.returncode, proc.stderr.decode("utf-8", "replace").strip()))
    return proc.returncode, proc.stdout


def git_dir(root):
    out = _git(root, "rev-parse", "--absolute-git-dir")[1].decode("utf-8", "surrogateescape").strip()
    return out


def pointer_path(root):
    return os.path.join(git_dir(root), POINTER_NAME)


def _remove_pointer(root):
    with contextlib.suppress(OSError):
        os.unlink(pointer_path(root))


def _fail_point(name):
    if _FAIL_AT == name:
        sys.stderr.write("[body_switch] fault injection at %s\n" % name)
        sys.stderr.flush()
        os._exit(137)


def _head(root):
    return _git(root, "rev-parse", "--verify", "HEAD")[1].decode().strip()


def _branch(root):
    rc, out = _git(root, "symbolic-ref", "-q", "--short", "HEAD", check=False)
    return out.decode("utf-8", "replace").strip() if rc == 0 else ""


def _tracks_filemode(root):
    """Whether this checkout records the executable bit (``core.filemode``; false on Windows)."""
    rc, out = _git(root, "config", "--bool", "core.filemode", check=False)
    return not (rc == 0 and out.decode("utf-8", "replace").strip() == "false")


def _file_mode(mode, tracked):
    """A tree mode as a comparable on-disk kind: the executable bit only where it is tracked."""
    if mode in ("100644", "100755"):
        return mode if tracked else "file"
    return mode


def _side(row, side, tracked):
    """What ``side`` ("old"/"new") wants ON DISK at this path: ``(blob id, kind)``, ``(None, None)`` = absent."""
    sha = row[side + "_sha"]
    return (None, None) if sha is None else (sha, _file_mode(row[side + "_mode"], tracked))


def _index_side(row, side):
    sha = row[side + "_sha"]
    return (None, None) if sha is None else (sha, row[side + "_mode"])


def _states(root, rows, tracked):
    """``(blob id, kind)`` of what is on disk at each switch path (``(None, None)`` absent).

    Regular files go through ``git hash-object`` so the repository's own clean
    filters apply: an untouched CRLF checkout still equals its blob. Their paths
    ride argv, never ``--stdin-paths``: Git answers each path as it reads, and on a
    spent macOS pipe budget both sides can wait past the timeout
    (``work_domain_commands.stdin_source``). Each argv holds paths of ONE ``_CHUNK`` group
    of rows, the groups ``_index_states`` and ``_dirty`` already pass, so it is
    never longer than theirs. No call hashes more than ``_CHUNK`` files. A group
    with a newline in a name keeps one call and timeout per file, as before.
    """
    states, regular = {}, []
    switch_paths = {row["path"] for row in rows}
    for row_index, row in enumerate(rows):
        full = os.path.join(root, row["path"])
        try:
            mode = os.lstat(full).st_mode
        except (FileNotFoundError, NotADirectoryError):
            states[row["path"]] = (None, None)
            continue
        if stat.S_ISLNK(mode):
            target = os.readlink(full).encode("utf-8", "surrogateescape")
            states[row["path"]] = (_git(root, "hash-object", "--stdin", data=target)[1].decode().strip(), "120000")
        elif stat.S_ISDIR(mode):
            states[row["path"]] = _dir_state(root, row["path"], switch_paths)
        else:
            kind = _file_mode("100755" if mode & stat.S_IXUSR else "100644", tracked)
            regular.append((row["path"], kind, row_index // _CHUNK))
    for start in range(0, len(regular), _CHUNK):
        group = regular[start:start + _CHUNK]
        if any("\n" in path for path, _kind, _rows in group):
            batches = [[entry] for entry in group]
        else:
            batches = [list(batch) for _rows, batch in itertools.groupby(group, key=lambda entry: entry[2])]
        for batch in batches:
            hashes = _git(root, "hash-object", "--", *[path for path, _kind, _rows in batch])[1].decode().split()
            for (path, kind, _rows), sha in zip(batch, hashes):
                states[path] = (sha, kind)
    return states


def _dir_state(root, path, switch_paths):
    """What a DIRECTORY at a switch path means: absent when it holds nothing but other switch
    paths (the other side's own files, which the deletions ordered ahead of this path remove) and
    bytecode caches; foreign ("directory") when anything else lives there."""
    for dirpath, dirnames, filenames in os.walk(os.path.join(root, path)):
        for name in filenames + [name for name in dirnames if os.path.islink(os.path.join(dirpath, name))]:
            full = os.path.join(dirpath, name)
            bytecode = (os.path.basename(dirpath) == "__pycache__" and name.endswith(".pyc")
                        and not os.path.islink(full))
            if not bytecode and os.path.relpath(full, root).replace(os.sep, "/") not in switch_paths:
                return ("directory", "directory")
    return (None, None)


def _drop_bytecode(directory, path):
    """A stale bytecode file must not outlive (or stand in for) its source."""
    if not path.endswith(".py"):
        return
    cache = os.path.join(directory, "__pycache__")
    stem = os.path.basename(path)[:-3] + "."
    with contextlib.suppress(OSError):
        for name in os.listdir(cache):
            if name.startswith(stem) and name.endswith(".pyc"):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(cache, name))
    with contextlib.suppress(OSError):
        os.rmdir(cache)  # only when it is empty now: a file may become a directory here


def _index_states(root, rows):
    """``(blob id, mode)`` of the index entry at each switch path (``(None, None)`` absent).

    An unmerged path (any stage but 0) reads ``("unmerged", ...)``: it is never either side.
    """
    states = {row["path"]: (None, None) for row in rows}
    paths = list(states)
    for start in range(0, len(paths), _CHUNK):
        out = _git(root, "ls-files", "-s", "-z", "--", *paths[start:start + _CHUNK])[1]
        for chunk in out.split(b"\0"):
            if not chunk:
                continue
            meta, _tab, raw = chunk.partition(b"\t")
            mode, sha, stage = meta.decode().split(" ")
            path = raw.decode("utf-8", "surrogateescape")
            if path in states:
                states[path] = (sha, mode) if stage == "0" else ("unmerged", stage)
    return states


def _foreign_paths(rows, files, index, tracked):
    """Switch paths whose file or index entry is neither the old nor the new side: later work."""
    return sorted(
        row["path"] for row in rows
        if files[row["path"]] not in (_side(row, "old", tracked), _side(row, "new", tracked))
        or index[row["path"]] not in (_index_side(row, "old"), _index_side(row, "new")))


def _prune_empty_parents(root, path):
    parent = os.path.dirname(os.path.join(root, path))
    while os.path.realpath(parent) != os.path.realpath(root) and parent.startswith(root):
        try:
            os.rmdir(parent)
        except OSError:
            return
        parent = os.path.dirname(parent)


def _put(root, path, mode, sha):
    """Make ``path`` hold exactly ``sha``/``mode``; one atomic replace per file."""
    full = os.path.join(root, path)
    if sha is None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(full)
        _drop_bytecode(os.path.dirname(full), path)
        _prune_empty_parents(root, path)
        return
    directory = os.path.dirname(full)
    os.makedirs(directory, exist_ok=True)
    if os.path.isdir(full) and not os.path.islink(full):
        # Other switch paths were deleted first. Historical caches have no current
        # source row; remove only bytecode and empty directories, never foreign files.
        for parent, _dirs, names in os.walk(full, topdown=False):
            if os.path.basename(parent) == "__pycache__":
                for name in names:
                    cache = os.path.join(parent, name)
                    if name.endswith(".pyc") and not os.path.islink(cache):
                        os.unlink(cache)
            os.rmdir(parent)
    data = _git(root, "cat-file", "blob", sha)[1]
    if mode == "120000":
        tmp = os.path.join(directory, "%s%d.link" % (_TMP_PREFIX, os.getpid()))
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        os.symlink(data.decode("utf-8", "surrogateescape"), tmp)
        os.replace(tmp, full)
        return
    fd, tmp = tempfile.mkstemp(prefix=_TMP_PREFIX, dir=directory)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o755 if mode == "100755" else 0o644)
        os.replace(tmp, full)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    _drop_bytecode(directory, path)


def _converge(root, rows, side, files, tracked, keep=()):
    """Bring every switch path that holds the OTHER side to ``side`` ("new" or "old").

    Only our own bytes move: a path already at ``side`` is left, and a path in
    ``keep`` (foreign work the caller found before any write) is never touched.
    Deletions run first so a file can become a directory and back.
    """
    other = "old" if side == "new" else "new"
    ordered = sorted(rows, key=lambda row: row[side + "_sha"] is not None)
    for index, row in enumerate(ordered):
        have, want = files[row["path"]], _side(row, side, tracked)
        if have == want or row["path"] in keep or have != _side(row, other, tracked):
            continue
        _put(root, row["path"], row[side + "_mode"], row[side + "_sha"])
        if side == "new" and index == len(ordered) // 2:
            _fail_point("mid_files")


def _set_index(root, rows, side, index):
    """Move the index entries that hold the OTHER side to ``side``; a later ``git add`` stays."""
    other = "old" if side == "new" else "new"
    zero = "0" * len(next((row[key] for row in rows for key in ("old_sha", "new_sha") if row[key]), "0" * 40))
    lines = []
    for row in rows:
        if index[row["path"]] != _index_side(row, other) or _index_side(row, side) == _index_side(row, other):
            continue
        sha = row[side + "_sha"]
        entry = ("0 %s\t%s" % (zero, row["path"])) if sha is None else (
            "%s %s\t%s" % (row[side + "_mode"], sha, row["path"]))
        lines.append(entry.encode("utf-8", "surrogateescape"))
    if lines:
        _git(root, "update-index", "-z", "--index-info", data=b"\0".join(lines) + b"\0")


def _dirty(root, paths):
    out = b""
    for start in range(0, len(paths), _CHUNK):
        out += _git(root, "status", "--porcelain", "--untracked-files=all", "--", *paths[start:start + _CHUNK])[1]
    return out.decode("utf-8", "replace").strip()


def _armed_refusal(root, handoff):
    """Typed reason to abandon an ARMED handoff with the tree untouched, or ``""``."""
    if _head(root) != handoff["old"]:
        return "base_moved:%s" % _head(root)[:12]
    if _branch(root) != handoff["branch"]:
        return "branch_changed:%s" % (_branch(root) or "detached")
    if _git(root, "cat-file", "-e", "%s^{commit}" % handoff["cand"], check=False)[0] != 0:
        return "candidate_missing"
    if installation_panic(handoff.get("data_dir") or ""):
        return "panic_stop"
    dirt = _dirty(root, [row["path"] for row in handoff["switch"]])
    return ("switch_set_dirty:%s" % dirt.splitlines()[0]) if dirt else ""


@contextlib.contextmanager
def _locked(helper_dir):
    """One switcher at a time; the kernel releases the lock when the process ends or execs."""
    fh = open(os.path.join(helper_dir, "lock"), "a+")
    try:
        if sys.platform == "win32":
            import msvcrt

            deadline = time.time() + 60
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.time() > deadline:
                        raise
                    time.sleep(0.1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fh.close()


def _windows_identity(handle):
    """PID and creation FILETIME from an owned HANDLE, matching the runtime's birth token."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetProcessId.argtypes, kernel.GetProcessId.restype = (wintypes.HANDLE,), wintypes.DWORD
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, *(ctypes.POINTER(wintypes.FILETIME),) * 4)
    kernel.GetProcessTimes.restype = wintypes.BOOL
    created, exited, system, user = (wintypes.FILETIME() for _ in range(4))
    pid = kernel.GetProcessId(handle)
    if not pid or not kernel.GetProcessTimes(
        handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(system), ctypes.byref(user),
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"pid": int(pid), "birth": "win-filetime:%d" % ((created.dwHighDateTime << 32) | created.dwLowDateTime)}


def _bind_windows_successor(parent, proc):
    """Transfer only this helper's exact binding, after the original writer has exited."""
    import _winapi

    if _winapi.WaitForSingleObject(parent, _winapi.INFINITE) != _winapi.WAIT_OBJECT_0:
        raise OSError("restart parent did not signal")
    if _winapi.GetExitCodeProcess(parent) != RESTART_EXIT_CODE:
        return  # final main still observes the original handle, including Panic's exit 99
    original, current = _windows_identity(parent), _windows_identity(_winapi.GetCurrentProcess())
    transaction = os.environ.get(_RESTART_TRANSACTION, "")
    if not transaction:
        return
    data_dir = read_handoff(os.path.dirname(os.path.abspath(__file__)))["data_dir"]
    path = os.path.join(data_dir, "state", "delegate_recovery_transactions", transaction + ".json")
    with open(path, encoding="utf-8") as fh:
        row = json.load(fh)
    if (row.get("status") != "prepared" or row.get("transaction_id") != transaction
            or (row.get("supervisor_pid"), row.get("supervisor_birth")) != (original["pid"], original["birth"])
            or (row.get("successor_pid"), row.get("successor_birth")) != (current["pid"], current["birth"])):
        raise ValueError("restart transaction does not bind this bootstrap generation")
    child = _windows_identity(proc._handle)
    row.update(successor_pid=child["pid"], successor_birth=child["birth"], updated_at=_now())
    _write_json(path, row)


def _windows_handoff(argv, env=None):
    """Forward original-parent proof and release final main only after rebinding.

    EOF is a gate, never proof: even a failed write or this helper's death releases
    the child, whose normal consumer still checks the exact transaction. Only the
    read end is inherited, so our death cannot leave a writer keeping it blocked.
    """
    import _winapi
    import msvcrt

    env = dict(os.environ if env is None else env)
    argv = list(argv)
    base = getattr(sys, "_base_executable", None) or sys.executable
    if base != sys.executable:
        argv[0], env["__PYVENV_LAUNCHER__"] = base, sys.executable
    if not env.get(_RESTART_PARENT):
        return subprocess.Popen(argv, env=env)
    with contextlib.ExitStack() as resources:
        parent = int(env[_RESTART_PARENT])
        resources.callback(_winapi.CloseHandle, parent)
        reader, writer = os.pipe()
        resources.callback(os.close, reader)
        resources.callback(os.close, writer)
        os.set_inheritable(reader, True)
        gate = msvcrt.get_osfhandle(reader)
        env[_RESTART_BINDING] = str(gate)
        startup = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESTDHANDLES,
                                        lpAttributeList={"handle_list": [parent, gate]})
        current = _winapi.GetCurrentProcess()
        # Same STARTUPINFO contract as platform_layer.inheritable_self_handle:
        # duplicate present streams; preserve absent ones; never synthesize pipes.
        for name, field in (("stdin", "hStdInput"), ("stdout", "hStdOutput"), ("stderr", "hStdError")):
            try:
                raw = msvcrt.get_osfhandle(getattr(sys, "__%s__" % name).fileno())
            except (AttributeError, OSError, ValueError):
                raw = 0
            duplicate = 0
            if raw not in (0, -1, -2):
                duplicate = subprocess.Handle(_winapi.DuplicateHandle(
                    current, raw, current, 0, True, _winapi.DUPLICATE_SAME_ACCESS))
                resources.callback(duplicate.Close)
                startup.lpAttributeList["handle_list"].append(duplicate)
            setattr(startup, field, duplicate)
        proc = subprocess.Popen(argv, env=env, startupinfo=startup, close_fds=True)
        try:
            _bind_windows_successor(parent, proc)
        except (Exception, KeyboardInterrupt) as exc:
            # The waited-on child stays available. An unproved continuation stays held.
            with contextlib.suppress(AttributeError, OSError, ValueError):
                sys.stderr.write("[body_switch] restart binding unproven; successor remains available: %s\n" % exc)
        return proc  # close the gate BEFORE waiting for the final process


def _wait_as_parent(argv, env=None):
    """Windows has no process-image replacement: run the fresh entry and stay its waited-on parent.

    The child keeps this console group, as an exec would, so the console's
    CTRL+C / CTRL+BREAK reach it directly and ITS OWN stop runs: this parent
    never kills it and never answers the interrupt itself. The child's exit
    status (a Panic, a stop, the restart code of a supervising launcher) is
    returned unchanged.
    """
    proc = _windows_handoff(argv, env)
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            continue


def _handover():
    """Give the switched tree to a FRESH process through the owning lifecycle. What the entry keeps for that process
    alone (``sys._ouroboros_successor_env``: a source launcher's handoff marker and Panic mark) joins its environment
    only, never a Git or dependency child of the switch; its own command line (``sys._ouroboros_successor_argv``)
    replaces the one an older helper would hand on, which starts it automatic (#5015)."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, OSError, ValueError):
            stream.flush()
    if os.environ.get("OUROBOROS_MANAGED_BY_LAUNCHER") == "1":
        os._exit(RESTART_EXIT_CODE)  # the launcher's own cycle: dependencies, native host, relaunch
    argv = [sys.executable, *getattr(sys, "_ouroboros_successor_argv", sys.orig_argv)[1:]]
    env = dict(os.environ, **getattr(sys, "_ouroboros_successor_env", {}))
    if sys.platform == "win32":
        os._exit(_wait_as_parent(argv, env))
    os.execve(sys.executable, argv, env)


def _return_to_old(root, helper_dir, handoff, reason, files_at_start):
    """Undo OUR writes only, then abandon: the old tree is coherent again.

    Boot continues in this process only when it began on a wholly old tree (it
    parsed its entry and the hook from the old side). A process that resumed a
    half-switched tree may already hold the candidate's compiled entry, so the
    returned tree is handed to a FRESH process instead.
    """
    rows, tracked = handoff["switch"], _tracks_filemode(root)
    _converge(root, rows, "old", _states(root, rows, tracked), tracked)
    _set_index(root, rows, "old", _index_states(root, rows))  # a foreign file then reads as an unstaged edit
    if _head(root) == handoff["cand"]:
        _git(root, "update-ref", "refs/heads/%s" % handoff["branch"], handoff["old"], handoff["cand"])
    record(helper_dir, handoff, "abandoned", reason)
    _remove_pointer(root)
    if any(files_at_start[row["path"]] == _side(row, "new", tracked) != _side(row, "old", tracked) for row in rows):
        _handover()


def _switch(root, helper_dir, handoff):
    rows = handoff["switch"]
    head = _head(root)
    if head not in (handoff["old"], handoff["cand"]) or _branch(root) != handoff["branch"]:
        raise _Stuck("HEAD %s on %s is neither the recorded base nor the candidate" % (
            head[:12], _branch(root) or "detached"))
    tracked = _tracks_filemode(root)
    files, index = _states(root, rows, tracked), _index_states(root, rows)
    foreign = _foreign_paths(rows, files, index, tracked)  # found BEFORE this attempt writes anything
    if foreign and head != handoff["cand"]:
        _return_to_old(root, helper_dir, handoff, "foreign_content:%s" % foreign[0], files)
        return
    if foreign:
        handoff["later_edit_kept"] = foreign  # the branch already moved: this is work on the adopted tree
    _converge(root, rows, "new", files, tracked, keep=foreign)
    _fail_point("after_files")
    if head == handoff["old"]:
        _set_index(root, rows, "new", index)
        _fail_point("before_ref")
        rc, _out = _git(root, "update-ref", "-m", "body adoption %s" % handoff.get("id", ""),
                        "refs/heads/%s" % handoff["branch"], handoff["cand"], handoff["old"], check=False)
        if rc != 0:
            raise _Stuck("the branch moved during the switch; the compare-and-swap was refused")
    _fail_point("after_ref")
    command = handoff.get("deps_command")
    if command and os.environ.get("OUROBOROS_MANAGED_BY_LAUNCHER") != "1":
        # No launcher owns dependencies here; the old readers are gone, so sync now.
        try:
            rc = subprocess.run(command, cwd=root, timeout=_DEPS_TIMEOUT_SEC).returncode
        except (OSError, subprocess.TimeoutExpired):
            rc = -1
        if rc != 0:
            handoff["interpreter_state"] = "may_have_changed"  # Git returns; installed packages do not
            _return_to_old(root, helper_dir, handoff, "dependency_sync_failed:rc=%d" % rc, files)
            return
    record(helper_dir, handoff, "switched", "files, index and branch are at the candidate")
    _handover()


def _attest_loaded(root, handoff):
    """This process is about to import a ``switched`` tree: record what it actually finds.

    Left on ``sys`` (in-process, never inherited through the environment) for
    ``body_adoption.finalize_on_boot``. ``sha`` is set only when the checkout is at
    the candidate; ``later_edits`` names switch paths that hold other bytes.
    """
    try:
        rows, tracked = handoff["switch"], _tracks_filemode(root)
        files = _states(root, rows, tracked)
        fact = {"adoption_id": handoff.get("id"),
                "sha": handoff["cand"] if _head(root) == handoff["cand"] else "",
                "later_edits": sorted(row["path"] for row in rows
                                      if files[row["path"]] != _side(row, "new", tracked))}
    except Exception as exc:
        fact = {"adoption_id": handoff.get("id"), "sha": "", "error": "%s: %s" % (type(exc).__name__, exc)}
    sys._ouroboros_body_generation = fact


def _refuse_boot(root, helper_dir, message):
    """Stop this process before any body import; name the record and the one file that ends the hold."""
    try:
        pointer = os.path.normpath(pointer_path(root))
    except Exception:
        pointer = "%s in this checkout's Git dir" % POINTER_NAME
    sys.stderr.write("[body_switch] %s. Record: %s. After deciding what the tree should be, removing %s "
                     "lets it start as it is.\n" % (message, os.path.join(helper_dir, HANDOFF_NAME), pointer))
    sys.stderr.flush()
    sys.exit(STUCK_EXIT_CODE)


def main(serving_root):
    helper_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.realpath(serving_root)
    try:
        handoff = read_handoff(helper_dir)
        phase = handoff.get("phase")
        elsewhere = os.path.realpath(str(handoff.get("repo_dir") or "")) != root
    except (OSError, ValueError, AttributeError) as exc:
        # The pointer says a transition exists; without its record nothing proves the tree coherent.
        _refuse_boot(root, helper_dir, "a body adoption is pending but its record is unreadable (%s)" % exc)
    if phase == "stuck" or (elsewhere and phase == "switching"):
        _refuse_boot(root, helper_dir, "an interrupted body adoption needs a decision before this tree can be imported")
    if elsewhere:
        if phase == "armed":  # recorded for another path of this checkout: nothing was written
            record(helper_dir, handoff, "abandoned", "checkout_path_changed")
            _remove_pointer(root)
        return
    if phase == "switched":
        _attest_loaded(root, handoff)
    if phase not in ("armed", "switching"):
        return
    with _locked(helper_dir):
        handoff = read_handoff(helper_dir)
        phase = handoff.get("phase")
        if phase == "switched":  # another entry finished it while this one waited for the lock
            _handover()
        if phase not in ("armed", "switching"):
            return
        try:
            if phase == "armed":
                reason = _armed_refusal(root, handoff)
                if reason:
                    record(helper_dir, handoff, "abandoned", reason)
                    _remove_pointer(root)
                    return
            handoff["attempts"] = int(handoff.get("attempts") or 0) + 1
            record(helper_dir, handoff, "switching", "attempt %d" % handoff["attempts"])
            _switch(root, helper_dir, handoff)
        except _Stuck as exc:
            record(helper_dir, handoff, "stuck", str(exc))
            _refuse_boot(root, helper_dir, "body adoption stopped: %s. Nothing further was changed" % exc)
        except Exception as exc:
            # A failure that may pass (a busy index, a full disk): the phase is kept, so the next
            # entry resumes by content. Either way this process must not go on to import the tree.
            record(helper_dir, handoff, handoff.get("phase") or "switching",
                   "interrupted: %s: %s" % (type(exc).__name__, exc))
            _refuse_boot(root, helper_dir, "body adoption was interrupted (%s: %s); the next start retries it" % (
                type(exc).__name__, exc))


def managed_entry(serving_root, helper_dir):
    """The package-init hook's entry under a deployment policy: the program is its administrator's, so no
    captured helper runs and nothing is switched. An ``armed`` adoption is abandoned with the tree untouched
    (``managed_by_deployment``); its record stays for ``body_adoption.finalize_on_boot`` to archive and tell,
    and the candidate stays where it is. A ``switched`` tree is attested as ``main`` attests it; a record
    found unreadable or mid-switch under the lock refuses the boot as ``main`` would."""
    root, phase = os.path.realpath(serving_root), "unreadable (no record directory)"
    if os.path.isdir(helper_dir):
        with _locked(helper_dir):
            try:
                handoff = read_handoff(helper_dir)
                phase = handoff.get("phase")
            except (OSError, ValueError, AttributeError) as exc:
                handoff, phase = {}, "unreadable (%s)" % exc
            if phase == "armed":
                record(helper_dir, handoff, "abandoned", "managed_by_deployment")
                _remove_pointer(root)
                return
            if phase == "switched" and os.path.realpath(str(handoff.get("repo_dir") or "")) == root:
                _attest_loaded(root, handoff)
            if phase not in ("switching", "stuck") and not str(phase).startswith("unreadable"):
                return
    _refuse_boot(root, helper_dir, "a body adoption is %s under a deployment policy; its administrator decides what "
                                   "this tree should be" % phase)


if __name__ == "__ouroboros_body_switch__":
    if "MANAGED_HELPER_DIR" in globals():  # a deployment policy's entry: this tree's own copy, read as a file
        managed_entry(SERVING_ROOT, MANAGED_HELPER_DIR)  # noqa: F821 -- injected by the package-init hook
    else:
        main(SERVING_ROOT)  # noqa: F821 -- injected by the package-init hook
