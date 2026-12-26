"""Self-pin of ``tests/_own_signals.py``, which tests/conftest.py puts on for the session: a made-up number that belongs to
somebody gets no signal, and a process a test started is really ended, by the product's own stops (#6548)."""
from __future__ import annotations

import os
import pathlib
import signal
import subprocess
import sys

import pytest

from tests import _own_signals

SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]
POSIX = os.name == "posix"
# A process younger than the stranger: it puts the guard on as a session does and uses the stops the product uses.
RUN = """
import subprocess, sys
from tests import conftest
conftest._install_pytest_child_isolation()
conftest._own_signals.install()
from ouroboros import platform_layer
stranger = int(sys.argv[1])
platform_layer.force_kill_pid(stranger)
platform_layer.kill_process_group_id(stranger)
platform_layer.kill_pid_tree(stranger, include_process_group=True)
for stop in (platform_layer.force_kill_pid, platform_layer.kill_pid_tree):
    own = subprocess.Popen(sys.argv[2:], start_new_session=True)
    stop(own.pid)
    assert own.wait(timeout=30) != 0
print("OWN_ENDED")
"""


def test_the_products_real_stops_end_what_a_run_started_and_leave_a_stranger_alive():
    stranger = subprocess.Popen(SLEEPER, start_new_session=True)
    try:
        run = subprocess.run([sys.executable, "-c", RUN, str(stranger.pid), *SLEEPER], capture_output=True, text=True,
                             timeout=120, cwd=pathlib.Path(__file__).resolve().parents[1])
        assert run.returncode == 0 and "OWN_ENDED" in run.stdout, run.stderr
        assert stranger.poll() is None, "it is older than the run that aimed at it"
    finally:
        stranger.kill()
        stranger.wait(timeout=30)


def test_this_session_answers_for_an_older_process_as_if_nobody_had_its_number():
    """The parent of this process; what is sent would do it no harm either, should the guard be off."""
    older = os.getppid()
    if not POSIX:
        assert subprocess.run(["taskkill", "/PID", str(older)], capture_output=True, timeout=30).returncode == 128
        assert not _own_signals._ours(older + 1), "os.kill opens the same process by this number"
        return
    with pytest.raises(ProcessLookupError, match="this test run"):
        os.kill(older, signal.SIGCONT)
    os.kill(older, 0)  # to ask is free
    os.kill(os.getpid(), signal.SIGCONT)


@pytest.mark.skipif(not POSIX, reason="how a missing start is told apart is the POSIX reader's")
def test_a_holder_whose_start_cannot_be_read_gets_nothing_and_a_free_number_gets_the_systems_own_answer(monkeypatch):
    child = subprocess.Popen(SLEEPER)
    try:
        monkeypatch.setattr(_own_signals, "_read", lambda _pid: None)
        with pytest.raises(ProcessLookupError, match="this test run"):
            os.kill(child.pid, signal.SIGCONT)
    finally:
        monkeypatch.undo()
        child.kill()
        child.wait(timeout=30)
    with pytest.raises(ProcessLookupError) as gone:
        os.kill(child.pid, signal.SIGCONT)
    assert "this test run" not in str(gone.value)
