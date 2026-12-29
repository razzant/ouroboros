"""A live process in the simulated container's POSIX group."""

import shlex
import sys
from contextlib import contextmanager
from pathlib import Path

from tests._shared import wait_test_child_stop


_MEMBER = """
import os, sys, time
from pathlib import Path

ready, hold, later = map(Path, sys.argv[1:4])
assert os.getpgrp() == int(sys.argv[4])
tmp = ready.with_suffix(".tmp")
tmp.write_text(str(os.getpid()))
tmp.replace(ready)
deadline = time.monotonic() + 120
while hold.exists() and time.monotonic() < deadline:
    time.sleep(0.05)
later.touch()  # Reaching the watchdog also fails the test.
"""


@contextmanager
def held_docker_member(later: Path, *, keep_leader=False):
    """Check the member before releasing it. Only the executor stops the group."""
    ready, hold = later.with_suffix(".ready"), later.with_suffix(".hold")
    command = shlex.join([sys.executable, "-IS", "-c", _MEMBER, str(ready), str(hold), str(later)]) + ' "$$"'
    if keep_leader:
        command += "; exit $?"  # Bookkeeping fails while the shell waits for its child.
    else:
        command += (" </dev/null >/dev/null 2>&1 & "
                    f"n=600; until [ -f {shlex.quote(str(ready))} ]; do "
                    'n=$((n-1)); [ "$n" -gt 0 ] || exit 1; sleep 0.05; done; exit 0')
    stopped = False
    hold.touch()
    try:
        yield ["sh", "-c", command], ready
        assert ready.is_file(), "the group member never started"
        pid = int(ready.read_text())
        stopped = wait_test_child_stop(pid, timeout_sec=0)["child_stopped"]
        assert stopped, f"group member {pid} survived settlement"
    finally:
        hold.unlink(missing_ok=True)
        if not stopped and ready.is_file():
            assert wait_test_child_stop(int(ready.read_text()), timeout_sec=30)["child_stopped"]
