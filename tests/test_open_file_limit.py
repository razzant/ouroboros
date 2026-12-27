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


def test_the_server_tunes_its_interpreter_at_start(monkeypatch, tmp_path, caplog):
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
    asked = []
    monkeypatch.setattr(server_entrypoint.platform_darwin_abi, "go_before_ordinary_work", lambda *steps: asked.append(steps))
    with pytest.raises(Serving):
        server.main()
    assert sys.getswitchinterval() == pytest.approx(0.001)
    assert gc.get_threshold() == (20_000, 7, 3), "the young generation's threshold rises with it, the older keep theirs"
    assert asked == [()], "the last of the three: its place among the processes of a Mac (#6466)"
    assert "before ordinary processes" not in caplog.text, "nothing asked, nothing said"
    for given, said in ((True, "The server goes before ordinary processes"), (False, "could not go before ordinary")):
        monkeypatch.setattr(server_entrypoint.platform_darwin_abi, "go_before_ordinary_work", lambda given=given: given)
        with caplog.at_level("INFO", logger=server_entrypoint.log.name):
            server_entrypoint.tune_server_process()
        assert said in caplog.records[-1].getMessage()


def test_every_thread_of_the_server_rises_as_it_begins_and_a_refusal_changes_nothing(monkeypatch):
    """A plain thread, one whose class has its own ``run`` (the web server's pool) and an executor's rise once each and
    do their work, also where the call for it fails. A test's process never asks, and one the system refuses learns it and
    starts as before. A worker forked from the server calls once more, and its threads take the worker's place alone."""
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import platform_darwin_abi

    class OwnRun(threading.Thread):
        def run(self):
            done.append("own run")

    def rise():
        risen.append(threading.current_thread())
        raise PermissionError("a policy that forbids the call")

    risen, done, steps, begin = [], [], [], threading.Thread._bootstrap_inner
    monkeypatch.setattr(threading.Thread, "_bootstrap_inner", begin)  # put back at the end
    monkeypatch.setattr(platform_darwin_abi, "_rise", None)
    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", True)
    monkeypatch.setattr(platform_darwin_abi, "rise_before_ordinary_work", lambda behind: steps.append(behind) or rise)
    monkeypatch.setenv("OUROBOROS_PYTEST_ACTIVE", "1")
    assert platform_darwin_abi.go_before_ordinary_work() is None and not steps
    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", False)
    monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE")
    assert platform_darwin_abi.go_before_ordinary_work() is None and not steps, "another system"
    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", True)
    assert threading.Thread._bootstrap_inner is begin, "a test's process, and one on another system"
    with monkeypatch.context() as refused:
        refused.setattr(platform_darwin_abi, "rise_before_ordinary_work", lambda _behind: None)
        assert platform_darwin_abi.go_before_ordinary_work() is False
    assert threading.Thread._bootstrap_inner is begin
    with monkeypatch.context() as server:
        server.setattr(platform_darwin_abi, "rise_before_ordinary_work", lambda _behind: lambda: pytest.fail("the server's"))
        assert platform_darwin_abi.go_before_ordinary_work() is True
    assert platform_darwin_abi.go_before_ordinary_work(platform_darwin_abi.BEHIND_THE_SERVER) is True and steps == [8]
    threads = [threading.Thread(target=done.append, args=("plain",)), OwnRun()]
    for thread in threads:
        thread.start()
        thread.join(30)
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(done.append, "pool").result(30) is None
    assert done == ["plain", "own run", "pool"] and len(risen) == 3


_SERVER_IN_LITTLE = '''
import concurrent.futures, os, subprocess, sys, threading, time
if sys.argv[1] != "a test's": del os.environ["OUROBOROS_PYTEST_ACTIVE"]  # conftest marks every child of a test
wanted = int(sys.argv[2])
from ouroboros.platform_darwin_abi import BEHIND_THE_SERVER, go_before_ordinary_work
go_before_ordinary_work(BEHIND_THE_SERVER if sys.argv[1] == "a worker's" else 0)
here, over = threading.Barrier(3), threading.Event()
def stay():
    here.wait(60)
    over.wait(120)
threading.Thread(target=stay, daemon=True).start()
pool = concurrent.futures.ThreadPoolExecutor(1)
pool.submit(stay)
child = subprocess.Popen([sys.executable, "-S", "-c", "import time; print(flush=True); time.sleep(120)"], stdout=subprocess.PIPE)
child.stdout.readline()
here.wait(60)
def classes(pid):
    rows = subprocess.run(["ps", "-M", "-o", "pri", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()[1:]
    return sorted(int("".join(filter(str.isdigit, row.split()[-1]))) for row in rows if row.split())
for _ in range(100):  # a thread just run, or lent a place by one that waits for it, stands elsewhere for a moment
    found = (classes(os.getpid()), classes(child.pid))
    if found in (([wanted] * 3, [31]), ([20] * 3, [20])): break
    time.sleep(0.1)
child.kill(); child.wait(); over.set()
print(*found, flush=True)
'''


@pytest.mark.skipif(sys.platform != "darwin", reason="the class is XNU's")
@pytest.mark.parametrize(("whose", "place"), [("the app's", 37), ("a worker's", 34), ("a test's", 31)])
def test_a_macs_server_and_its_workers_stand_before_ordinary_processes_and_their_children_do_not(whose, place):
    """As the system itself places them: 31 is an ordinary process, a window's threads stand at 46 (#6466). A worker
    stands behind the server, which must hear a person while its workers compute."""
    out = subprocess.run([sys.executable, "-c", _SERVER_IN_LITTLE, whose, str(place)],
                         env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=180)
    if out.stdout.strip() == "[20, 20, 20] [20]":  # GitHub's Macs: a service started low, and so is all it starts
        pytest.skip("this whole session is held below ordinary work, where no process of it can rise")
    assert out.stdout.strip() == f"{[place] * 3} [31]", (out.stdout, out.stderr)


@pytest.mark.parametrize("who", ["a pool worker", "its memory-view job"])
def test_what_makes_an_awaited_answer_asks_for_its_place_first(tmp_path, monkeypatch, who):
    """Both ask before the imports and reads a start waits for, one step behind the server."""
    from ouroboros import memory_view_job, platform_darwin_abi
    from supervisor import worker_process

    class Asked(Exception):
        pass

    def asked(*steps):
        raise Asked(*steps)

    monkeypatch.setattr(platform_darwin_abi, "go_before_ordinary_work", asked)
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "")  # the worker's own marks end with this test
    monkeypatch.setattr(worker_process, "write_bytecode_to_prefix_only", lambda _root: None)
    monkeypatch.setattr(memory_view_job.os, "dup2", lambda *_a: None)  # this process keeps its own stdout
    with pytest.raises(Asked) as place:
        memory_view_job.main() if "job" in who else worker_process.worker_main(0, None, None, str(tmp_path), str(tmp_path))
    assert place.value.args == (platform_darwin_abi.BEHIND_THE_SERVER,)
