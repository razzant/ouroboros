"""What the server sets for its own process at start. The open-file limit rises (pool-capacity WP3/WP6): the body
follows each live delegated run on its own transport, and a GUI-launched macOS process starts at 256 files, so hundreds
of followed runs would meet EMFILE. The interpreter's switch interval shortens and its young-generation collection
threshold rises (#3399). On a Mac its threads go before ordinary processes (#6466)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("platform", "hard", "set_to"), [
    ("linux", 524288, 524288), ("darwin", 2 ** 63 - 1, 10240), ("darwin", 256, None)])
def test_the_servers_open_file_limit_rises_to_its_hard_limit_at_start(monkeypatch, platform, hard, set_to):
    """Linux takes the hard limit; macOS takes ``min(OPEN_MAX, hard)`` (its setrlimit refuses an unlimited soft
    limit for files); a limit already at its ceiling is left alone. ``server.main`` raises it once, at start."""
    import inspect

    import server
    from ouroboros import server_process

    calls = []
    fake = SimpleNamespace(RLIMIT_NOFILE=8, RLIM_INFINITY=2 ** 63 - 1, getrlimit=lambda kind: (256, hard),
                           setrlimit=lambda kind, limits: calls.append(limits))
    monkeypatch.setitem(sys.modules, "resource", fake)
    monkeypatch.setattr(server_process, "sys", SimpleNamespace(platform=platform))
    server_process.raise_open_file_limit()
    assert calls == ([] if set_to is None else [(set_to, hard)]), "already at its ceiling: nothing to raise"
    assert "raise_open_file_limit()" in inspect.getsource(server.main)


def test_the_server_tunes_its_interpreter_at_start(monkeypatch, tmp_path):
    """A read takes the interpreter lock back after each store step only when a computing thread yields, once per
    switch interval: the server asks for 1 ms instead of CPython's 5 ms, in ``main`` before it serves (#3399), and
    collects its young generation after 20,000 new objects instead of 700. The conftest fixture puts the session's own
    values back."""
    import gc

    import server
    from ouroboros import server_entrypoint

    class Serving(Exception):
        pass

    def serving():
        raise Serving()

    sys.setswitchinterval(0.005)
    server_entrypoint.shorten_switch_interval()
    assert sys.getswitchinterval() == pytest.approx(0.001)
    sys.setswitchinterval(0.005)
    gc.set_threshold(700, 7, 3)
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_LAUNCH_INTENT", raising=False)
    monkeypatch.setattr(server, "verify_settings_integrity", serving)  # the first step past the process setup
    with pytest.raises(Serving):
        server.main()
    assert sys.getswitchinterval() == pytest.approx(0.001)
    assert gc.get_threshold() == (20_000, 7, 3), "the young generation's threshold rises with it, the older keep theirs"
    assert threading.getprofile() is None, "a test's server stays an ordinary process, and so does this one"


_RISEN_SERVER = '''
import concurrent.futures, os, subprocess, sys, threading, time
from ouroboros.server_entrypoint import go_before_ordinary_work
if sys.argv[1] != "a test's": del os.environ["OUROBOROS_PYTEST_ACTIVE"]  # conftest marks every child of a test
mark = (lambda *event: None) if sys.argv[1] == "profiled" else None
if mark: threading.setprofile(mark)
go_before_ordinary_work()
seen = []
first = threading.Thread(target=lambda: (seen.append(sys.getprofile()), time.sleep(60)), daemon=True)
first.start()
pool = concurrent.futures.ThreadPoolExecutor(1)
pool.submit(time.sleep, 60)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
def classes(pid):
    rows = subprocess.run(["ps", "-M", "-o", "pri", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()[1:]
    return sorted({int("".join(filter(str.isdigit, row.split()[-1]))) for row in rows if row.split()})
for _ in range(50):  # a thread that holds a lock another waits for is lent a higher place for a moment
    found = [classes(os.getpid()), classes(child.pid)]
    if found in ([[37], [31]], [[31], [31]]): break
    time.sleep(0.1)
child.kill(); child.wait()
print(found, threading.getprofile() is mark, [entry is mark for entry in seen], flush=True)
os._exit(0)
'''


@pytest.mark.skipif(sys.platform != "darwin", reason="the class is XNU's")
@pytest.mark.parametrize(("server", "expected"), [
    ("the app's", "[[37], [31]] False [True]"),  # before ordinary processes (31), behind windows (46)
    ("a test's", "[[31], [31]] True [True]"),
    ("profiled", "[[31], [31]] True [True]"),
])
def test_the_servers_threads_go_before_ordinary_processes_and_its_children_do_not(server, expected):
    """All threads of a Mac's server rise, a pool's too, and a process it starts stays ordinary (#6466). A profiler
    that was there first keeps its place, and a server a test starts stays ordinary."""
    out = subprocess.run([sys.executable, "-c", _RISEN_SERVER, server], env={**os.environ, "PYTHONPATH": str(REPO)},
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == expected, out.stderr


def test_a_system_without_the_class_starts_as_before(monkeypatch):
    from ouroboros import platform_darwin_abi, server_entrypoint

    monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE", raising=False)
    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", False)
    server_entrypoint.go_before_ordinary_work()
    assert threading.getprofile() is None
