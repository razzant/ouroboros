"""Test folders whose run was killed before it could settle them.

``scripts/safe_test.py`` releases its folder on green and on red and keeps one on purpose, with the reason; a run that is
killed does neither. Plain ``pytest`` never deletes its session folder, because the end of a session does not prove that
every process its tests started is gone. So each of these folders is born with the pid of the process that answers for it
and keeps it for as long as nobody has settled it. A later run that finds this process provably gone notes the time, and a
run a day after that removes the folder, unless something inside asks to be kept. A pid that went to another process only
puts this off, and a folder without the record is never touched.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Callable, Iterable, List

from ouroboros import test_environment

log = logging.getLogger(__name__)

OWNER_MARKER = ".ouroboros-test-owner.json"  # both launchers write it themselves, before they import anything of this tree
PREFIXES = ("ob-", "ouroboros-pytest-")  # scripts/safe_test.py, tests/conftest.py
GRACE_SEC = 24 * 3600.0  # whoever ran it can still look into a failed test's folder that day
SWEEP_SEC = 20.0  # no folder is begun later than this: the caller's own run is waiting
_DARWIN_USER_TEMP_DIR = 65537  # <unistd.h> _CS_DARWIN_USER_TEMP_DIR: the plain TMPDIR, whatever this process was given


def answer_for(root: Path) -> None:
    """This process answers for ROOT from now on, until ``settle``."""
    from ouroboros.utils import atomic_write_json

    with suppress(OSError):  # the record of the launcher stays then
        atomic_write_json(Path(root) / OWNER_MARKER, {"pid": os.getpid()})


def settle(root: Path) -> None:
    """The run reached its end and decided about ROOT itself: what stays there stays on purpose."""
    with suppress(OSError):  # no reason to change what the run reports
        (Path(root) / OWNER_MARKER).unlink()


def temp_parents() -> List[Path]:
    """Where runs of this user leave such folders: the short parents and the user's own temporary directory."""
    own = [tempfile.gettempdir()]
    if hasattr(os, "confstr"):
        try:
            own.append(os.confstr(_DARWIN_USER_TEMP_DIR) or own[0])
        except (OSError, ValueError):
            pass  # not macOS
    return list(dict.fromkeys([*test_environment.temp_parents(), *(Path(parent).resolve() for parent in own)]))


def sweep(parents: Iterable[Path], *, grace_sec: float = GRACE_SEC,
          stop: Callable[[], bool] = lambda: False) -> List[Path]:
    """Remove the folders of killed runs directly under PARENTS, until STOP says so; returns the removed ones."""
    from ouroboros.platform_layer import pid_provably_gone
    from ouroboros.test_evidence import remove_scratch_tree
    from ouroboros.utils import atomic_write_json

    removed: List[Path] = []
    uid, until = getattr(os, "getuid", lambda: None)(), time.monotonic() + SWEEP_SEC
    for parent in parents:
        try:
            names = [name for name in os.listdir(parent) if name.startswith(PREFIXES)]
        except OSError:
            continue
        for name in names:
            root, marker = Path(parent) / name, Path(parent) / name / OWNER_MARKER
            if time.monotonic() > until or stop():
                return removed
            try:
                info = root.lstat()
                if (not stat.S_ISDIR(info.st_mode) or not stat.S_ISREG(marker.lstat().st_mode)
                        or uid is not None and info.st_uid != uid):
                    continue
                record = json.loads(marker.read_text(encoding="utf-8"))
                if "gone" not in record:
                    pid = record["pid"]
                    if type(pid) is int and pid > 0 and pid_provably_gone(pid):
                        atomic_write_json(marker, {**record, "gone": time.time()})  # its day begins now
                    continue
                if time.time() - record["gone"] < grace_sec:
                    continue
                if test_environment.retention_markers(root):
                    settle(root)  # kept from now on like any other, and never walked again
                    continue
                for entry in os.scandir(root):  # the record goes last: a sweep that is cut off is taken up again
                    if entry.name == OWNER_MARKER:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        remove_scratch_tree(entry.path)
                    else:
                        os.unlink(entry.path)
                marker.unlink()
                root.rmdir()
                removed.append(root)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                if not isinstance(exc, FileNotFoundError):
                    log.debug("Test folder %s kept: %s", root, exc)
    return removed
