"""Test folders whose run was killed before it could settle them.

``scripts/safe_test.py`` releases its folder on green and on red and keeps one on purpose, with the reason; a run that is
killed does neither. Plain ``pytest`` never deletes its session folder, because the end of a session does not prove that
every process its tests started is gone. So each of these folders is born with the pid of the process that answers for it
and keeps it for as long as nobody has settled it. A commit gate that finds this process provably gone notes the time, and
a gate a day after that removes the folder, unless something inside asks to be kept. A pid that went to another process
only puts this off. A folder without the record is never touched, nor is a copy: the record names its folder by inode.
Only the gate sweeps: it runs the installed body's code, while a launcher runs that of the tree under test, and other
runs of the machine live in the same place.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Iterable, List, Optional

from ouroboros import test_environment

log = logging.getLogger(__name__)

OWNER_MARKER = ".ouroboros-test-owner.json"  # both launchers write it themselves, before they import anything of this tree
PREFIXES = ("ob-", "ouroboros-pytest-")  # scripts/safe_test.py, tests/conftest.py
GRACE_SEC = 24 * 3600.0  # whoever ran it can still look into a failed test's folder that day
SWEEP_SEC = 20.0  # no folder is begun later than this: the gate's own run is waiting
_DARWIN_USER_TEMP_DIR = 65537  # <unistd.h> _CS_DARWIN_USER_TEMP_DIR: the plain TMPDIR, whatever this process was given


def answer_for(root: Path) -> None:
    """This process answers for ROOT from now on, until ``settle``."""
    from ouroboros.utils import atomic_write_json

    with suppress(OSError):  # the record of the launcher stays then
        atomic_write_json(Path(root) / OWNER_MARKER, {"pid": os.getpid(), "inode": os.stat(root).st_ino})


def settle(root: Path) -> None:
    """The run reached its end and decided about ROOT itself: what stays there stays on purpose. Never raises."""
    try:
        (Path(root) / OWNER_MARKER).unlink(missing_ok=True)
    except OSError as exc:
        test_environment.retain_tree(root, f"its owner record could not be removed: {exc}")


def temp_parents() -> List[Path]:
    """Where runs of this user leave such folders by default: the short parents and, on macOS, the user's own directory."""
    own = os.confstr(_DARWIN_USER_TEMP_DIR) if sys.platform == "darwin" else None
    return list(dict.fromkeys([*test_environment.temp_parents(), *([Path(own).resolve()] if own else [])]))


def sweep(parents: Optional[Iterable[Path]] = None, *, grace_sec: float = GRACE_SEC) -> List[Path]:
    """Remove the folders of killed runs directly under PARENTS (``temp_parents``); returns the removed ones."""
    from ouroboros.platform_layer import pid_provably_gone
    from ouroboros.test_evidence import remove_scratch_tree
    from ouroboros.utils import atomic_write_json

    removed: List[Path] = []
    uid, until = getattr(os, "getuid", lambda: None)(), time.monotonic() + SWEEP_SEC
    for parent in temp_parents() if parents is None else parents:
        try:
            names = [name for name in os.listdir(parent) if name.startswith(PREFIXES)]
        except OSError:
            continue
        for name in names:
            root, marker = Path(parent) / name, Path(parent) / name / OWNER_MARKER
            if time.monotonic() > until:
                return removed
            try:
                info = root.lstat()
                if (test_environment._linked(root) or not stat.S_ISREG(marker.lstat().st_mode)
                        or uid is not None and info.st_uid != uid):
                    continue
                record = json.loads(marker.read_text(encoding="utf-8"))
                if record["inode"] != info.st_ino:
                    continue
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
                    if entry.is_dir(follow_symlinks=False) and not test_environment._linked(entry.path):
                        remove_scratch_tree(entry.path)
                    else:
                        os.unlink(entry.path)
                marker.unlink(missing_ok=True)  # another gate at the same work may have taken it
                root.rmdir()
                removed.append(root)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                if not isinstance(exc, FileNotFoundError):
                    log.debug("Test folder %s kept: %s", root, exc)
    return removed
