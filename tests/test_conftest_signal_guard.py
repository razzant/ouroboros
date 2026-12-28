"""Self-pin of ``tests/_own_signals.py``, which tests/conftest.py puts on for the session: a made-up number that belongs to
somebody gets no signal, and a process a test started is really ended, by the product's own stops (#6548)."""
from __future__ import annotations

import os
import pathlib
import signal
import subprocess
import sys

import pytest

from ouroboros import platform_layer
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
    """The parent of this process. Should the guard be off, SIGCONT does it no harm, and ``taskkill`` without ``/F`` only
    asks its windows to close."""
    older = os.getppid()
    if not POSIX:
        assert subprocess.run(["taskkill", "/PID", str(older)], capture_output=True, timeout=30).returncode == 128
        assert not _own_signals._ours(older + 1), "os.kill opens the same process by this number too"
        return
    with pytest.raises(ProcessLookupError, match="this test run"):
        os.kill(older, signal.SIGCONT)
    os.kill(older, 0)  # to ask is free
    os.kill(os.getpid(), signal.SIGCONT)


def test_a_test_that_blinds_the_products_readers_still_ends_its_own_child(monkeypatch):
    """``Popen.kill`` passes over a missing process in silence, so a signal kept from the child would show nowhere."""
    from ouroboros import platform_darwin_abi

    def refused(*_args, **_kwargs):
        raise OSError("the test plays a broken disk")

    child = subprocess.Popen(SLEEPER)
    with monkeypatch.context() as blind:
        blind.setattr(platform_darwin_abi, "IS_DARWIN", not platform_darwin_abi.IS_DARWIN)
        blind.setattr(platform_darwin_abi, "kernel_birth", lambda _pid: None)
        blind.setattr(pathlib.Path, "read_bytes", refused)
        if POSIX:
            blind.setattr(os, "open", refused)
        platform_layer.force_kill_pid(child.pid)
    try:
        assert child.wait(timeout=30) != 0
    finally:
        child.kill()
        child.wait(timeout=30)


@pytest.mark.parametrize("start", ["unreadable", "in this process's own tick", "a moment later", "nobody"])
def test_only_a_later_start_or_a_free_number_lets_a_signal_through(monkeypatch, start):
    own = _own_signals._own_start
    seen = {"unreadable": 0, "in this process's own tick": own, "a moment later": own + 1, "nobody": None}[start]
    monkeypatch.setattr(_own_signals, "_start_of", lambda _pid: seen)
    assert _own_signals._ours(4240) is (start in ("a moment later", "nobody"))
    assert _own_signals._ours(os.getpid())


@pytest.mark.parametrize("by_number", [False, True], ids=["pidfd_open", "the call by its number"])
def test_a_stranger_gives_no_descriptor_to_signal_through(monkeypatch, by_number):
    """Linux has two doors to a process's descriptor. The number, its start and the kernel here are made up."""
    from ouroboros import platform_linux_abi as linux

    asked = []

    def kernel(*args):
        asked.append(args)
        return 7

    door = (_own_signals._only_ours_called if by_number else _own_signals._only_ours_opened)(kernel)
    words = (linux._PIDFD_OPEN, 4240, 0) if by_number else (4240, 0)
    monkeypatch.setattr(_own_signals, "_start_of", lambda _pid: _own_signals._own_start)
    with pytest.raises(OSError):
        door(*words)
    assert asked == []
    monkeypatch.setattr(_own_signals, "_start_of", lambda _pid: None)
    assert door(*words) == 7 and asked == [words]
    assert ((linux, "_call") in _own_signals._REAL) is sys.platform.startswith("linux")
    assert all(getattr(module, name).__wrapped__ is real for (module, name), real in _own_signals._REAL.items()), "all are on"


@pytest.mark.skipif(not POSIX, reason="Windows says itself why it opens no process")
def test_a_holder_whose_start_is_unreadable_is_told_from_a_free_number(monkeypatch):
    child = subprocess.Popen(SLEEPER)
    try:
        with monkeypatch.context() as blind:
            blind.setattr(_own_signals, "_read", lambda _pid: None)
            assert _own_signals._start_of(child.pid) == 0
    finally:
        child.kill()
        child.wait(timeout=30)
    assert _own_signals._start_of(child.pid) is None
