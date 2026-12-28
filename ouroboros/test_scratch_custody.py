"""Test folders whose run was killed before it could settle them.

``scripts/safe_test.py`` releases its folder on green and on red and keeps one on purpose, with the reason; a run that is
killed does neither. Plain ``pytest`` never deletes its session folder, because the end of a session does not prove that
every process its tests started is gone. So each of these folders names its owner, by pid and kernel birth, for as long
as nobody has settled it, and a later run removes one only when that very process is provably gone, a day has passed and
nothing inside asks to be kept. A folder without the record is never touched.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable, List

from ouroboros import test_environment

log = logging.getLogger(__name__)

OWNER_MARKER = ".ouroboros-test-owner.json"
PREFIXES = ("ob-", "ouroboros-pytest-")  # scripts/safe_test.py, tests/conftest.py
MIN_AGE_SEC = 24 * 3600.0  # whoever ran it can still look into a failed test's folder that day
SWEEP_SEC = 20.0  # no folder is begun later than this: the caller's own run is waiting
_DARWIN_USER_TEMP_DIR = 65537  # <unistd.h> _CS_DARWIN_USER_TEMP_DIR: the plain TMPDIR, whatever this process was given


def record_owner(root: Path) -> None:
    """This process answers for ROOT until ``settle``. Without the record ROOT is only never swept."""
    from ouroboros.process_identity import process_kernel_birth
    from ouroboros.test_evidence import write_record

    try:
        write_record(Path(root) / OWNER_MARKER, {"pid": os.getpid(), "birth": process_kernel_birth(os.getpid())})
    except OSError as exc:
        log.debug("Test folder %s has no owner record: %s", root, exc)


def settle(root: Path) -> None:
    """The run reached its end and decided about ROOT itself: what stays there stays on purpose."""
    (Path(root) / OWNER_MARKER).unlink(missing_ok=True)


def temp_parents() -> List[Path]:
    """Where runs of this user leave such folders: the short parents and the user's own temporary directory."""
    own = [tempfile.gettempdir()]
    if hasattr(os, "confstr"):
        try:
            own.append(os.confstr(_DARWIN_USER_TEMP_DIR) or own[0])
        except (OSError, ValueError):
            pass  # not macOS
    return list(dict.fromkeys([*test_environment.temp_parents(), *(Path(parent).resolve() for parent in own)]))


def sweep(parents: Iterable[Path], *, min_age_sec: float = MIN_AGE_SEC,
          stop: Callable[[], bool] = lambda: False) -> List[Path]:
    """Remove the folders of killed runs directly under PARENTS, until STOP says so; returns the removed ones."""
    from ouroboros.maintenance_jobs import runner_alive
    from ouroboros.test_evidence import remove_scratch_tree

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
                info, record = root.lstat(), marker.lstat()
                if (not stat.S_ISDIR(info.st_mode) or not stat.S_ISREG(record.st_mode)
                        or uid is not None and info.st_uid != uid
                        or time.time() - max(info.st_mtime, record.st_mtime) < min_age_sec
                        or runner_alive({"runner": json.loads(marker.read_text(encoding="utf-8"))}) is not False
                        or test_environment.retention_markers(root)):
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
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                if not isinstance(exc, FileNotFoundError):
                    log.debug("Test folder %s kept: %s", root, exc)
    return removed
