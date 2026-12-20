"""A passed test's ``tmp_path`` goes with the test (owner 05.11); ``tests/conftest.py`` drives this.

Each test's folder used to wait for the run's end: 16-17 GiB per full pass, all of it left behind by
one marker or a stopped run. It waits now only while something still needs it (``release_passed``).
"""
from __future__ import annotations

import collections
import multiprocessing
import os
import pathlib
import sys
import types
import uuid

# The test in progress in this process: ``token`` marks every child it starts, ``children`` holds
# (Popen, started detached), ``before`` the multiprocessing children it found, ``folder`` its own ``tmp_path``,
# ``owner`` the run root as this process started.
custody = types.SimpleNamespace(token="", children=[], before=frozenset(), failed=False, folder="", owner="")
# A nested pytest sharing this run can select the outer test's folder, or a report in it, under an external
# --basetemp; it holds that folder from there (``_above``). A session with a different root owns its output only
# until control returns to the outer test.
ACTIVE_FOLDER_KEY = "OUROBOROS_TEST_ACTIVE_FOLDER"
ACTIVE_OWNER_KEY = "OUROBOROS_TEST_ACTIVE_OWNER"
counts: collections.Counter = collections.Counter()  # released, waited, censuses; merged onto the controller


def custody_prefix() -> str:
    """A test's own token: a container's spelling, so explicit child environments keep it as they keep a
    container's (``process_containment.ProcessContainer.spawn``), but no container reaps by it."""
    from ouroboros.process_containment import CONTAINMENT_ENV_PREFIX

    return CONTAINMENT_ENV_PREFIX + "TEST_"


def begin() -> None:
    custody.token = custody_prefix() + uuid.uuid4().hex
    custody.children = []
    custody.before = frozenset(multiprocessing.active_children())
    custody.failed = False
    custody.folder = ""
    custody.owner = ""


def child_env() -> dict:
    """An idle xdist controller has no test token; never export an empty environment name."""
    return {key: value for key, value in ((custody.token, "1"), (ACTIVE_FOLDER_KEY, custody.folder),
                                          (ACTIVE_OWNER_KEY, custody.folder and custody.owner)) if key and value}


def shared_active_folder(run_root, env=None) -> str:
    """The outer test's active folder, only when both pytest sessions share the run that owns it."""
    env = os.environ if env is None else env
    folder, owner = env.get(ACTIVE_FOLDER_KEY, ""), env.get(ACTIVE_OWNER_KEY, "")
    if not (run_root and owner and os.path.isabs(folder)):
        return ""
    try:
        shared = os.path.samefile(owner, run_root)
    except OSError:
        return ""
    return folder if shared and os.path.isdir(folder) and not os.path.islink(folder) else ""


def note_child(process, positional, kwargs) -> None:
    """A started child, detached when it may outlive what ends with it: a new session or group, or
    whatever a ``preexec_fn`` does (Popen takes all of these at position 6 or later)."""
    custody.children.append((process, bool(
        len(positional) > 6 or kwargs.get("start_new_session") or kwargs.get("preexec_fn")
        or kwargs.get("process_group") is not None
        or int(kwargs.get("creationflags") or 0) & 0x208)))  # CREATE_NEW_PROCESS_GROUP, DETACHED_PROCESS


def retry_windows_jobs(children, interval: slice) -> None:
    """Take one fresh idle sample of each eligible Job, without signalling or waiting."""
    shell = sys.modules.get("ouroboros.tools.shell_process")
    if shell is None:
        return
    for proc, _detached in children[interval]:
        if type(proc) is not shell._ContainedPopen:
            continue
        held = vars(proc)
        if (held.get("_ouroboros_containment_attempted") is True
                and held.get("_ouroboros_job") is not None
                and type(proc.returncode) is int
                and held.get("_ouroboros_retirement_pending") is True
                and not held.get("_ouroboros_tree_settled")
                and proc in shell._active_subprocesses):
            shell.retire_tracked(proc, killed=False)


def _processes_gone() -> bool:
    """Whether what the test started has ended: every Popen child and multiprocessing child, and,
    only if a child was started detached, every carrier of the test's token by one census (about
    0.3 s; Windows has none, so such a folder waits). A descendant that double-forks inside its
    parent's group is not seen here; the run's containment still finds it and goes red."""
    token, custody.token = custody.token, ""  # the census's own `ps` must not carry it
    if any(child.poll() is None for child, _detached in custody.children):
        return False
    if set(multiprocessing.active_children()) - custody.before:
        return False
    if not any(detached for _child, detached in custody.children):
        return True
    from ouroboros.process_containment import pids_with_env_marker

    counts["censuses"] += 1
    return os.name != "nt" and pids_with_env_marker(token) == []


def release_passed(tmp, *, run_root: str, child_seam: bool) -> None:
    """Remove a passed test's ``tmp_path`` once its processes are proven gone.

    Anything else waits for the run's own containment proof and release: a failed phase or
    subtest (its folder is the diagnosis), retention in the folder, at the run's root (a debug
    Keep writes one there first) or above it (``_above``: a report selected as the folder itself
    is held from its parent, ``retain_selected_output``), a run with no child seam (live
    data), a folder the OS will not let go (a Windows sharing violation). ``tmp_path_factory``
    folders are never touched."""
    from ouroboros.test_environment import RETENTION_MARKER, retention_markers
    from ouroboros.test_evidence import remove_scratch_tree

    if not isinstance(tmp, pathlib.Path):
        return
    root = pathlib.Path(run_root) if run_root else None
    above = _above(root, tmp) if root else []
    if (custody.failed or not child_seam or (root and os.path.lexists(root / RETENTION_MARKER))
            or above is None or _held_from_above(tmp, above)
            or retention_markers(tmp) or not _processes_gone()):
        counts["waited"] += 1
        return
    try:
        remove_scratch_tree(tmp)
        counts["released"] += 1
    except OSError:
        counts["waited"] += 1


def _above(root, tmp):
    """The folders a hold of TMP from above sits in: those between the run's ROOT and TMP, found by identity
    whatever either's spelling; for TMP outside ROOT (an explicit ``--basetemp`` elsewhere) its basetemp, where a
    session sharing the run holds it. None when that way cannot be read. A stat per folder up, never a walk."""
    from ouroboros.test_environment import _identity, _within

    try:
        parts = _within(_identity(root), tmp.parent)
    except OSError:
        return None
    return [tmp.parent] if parts is None else list(tmp.parents)[:len(parts)]


def _held_from_above(tmp, above) -> bool:
    """Whether a marker in one of the folders ABOVE keeps TMP. A child marker names the test folders it protects,
    matched by identity to the entry of that folder TMP lies in, so every spelling of it counts; any other line, an
    unreadable marker, a child that no longer reads or an entry that cannot be read keeps the whole folder. Reads
    only the markers on the way, never the run's tree."""
    from ouroboros.test_environment import RETENTION_MARKER, _identity, _selected_children

    for folder in above:
        marker = folder / RETENTION_MARKER
        if not os.path.lexists(marker):
            continue
        children = _selected_children(folder, marker)  # None for any other line or an unreadable marker
        if children is None:
            return True
        try:
            entry = _identity(folder / tmp.relative_to(folder).parts[0])
            if any(_identity(child) == entry for child in children):
                return True
        except (OSError, ValueError):
            return True
    return False


def number_once(config) -> None:
    """A released test's number stays spent, so no path comes back within a process.

    pytest numbers a folder from what the basetemp still holds. With passed tests' folders gone, the
    next test of that name would get the same path, and process-global state keyed by path
    (``install_identity``, ``store``, ``queue_observation``) would take it for the earlier test's.
    Names that differ only by case are one folder on a case-insensitive volume (Windows, macOS by
    default), so they share one count: ids such as ``You've`` and ``YOU'VE``, cut to pytest's 30
    characters, would otherwise both take number 0 while the first folder still waits for release.
    """
    factory, spent = config._tmp_path_factory, collections.Counter()
    mktemp = factory.mktemp

    def numbered_once(basename, numbered=True):
        if not numbered:
            return mktemp(basename, numbered=False)
        key = basename.casefold()
        spent[key] += 1
        return mktemp(f"{basename}{spent[key] - 1}", numbered=False)

    factory.mktemp = numbered_once


def summary() -> str:
    return "test folders: " + ", ".join(f"{counts[name]} {name}" for name in ("released", "waited", "censuses"))
