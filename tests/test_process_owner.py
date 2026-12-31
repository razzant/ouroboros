"""Finite fault matrix for a test run's owner, guardian and overload stop.

Every fixture has a finite lifetime and an independent outer cleanup owner.
Assertions observe PID plus birth identity before that fallback cleanup runs.
"""
from __future__ import annotations

import json
import io
import os
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import platform_layer as pl
from ouroboros.process_containment import ProcessContainer, pid_is_zombie


def _until(predicate, *, within=15):
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("owned process did not reach the expected state before the test deadline")


def _identity(pid):
    birth = pl.process_start_time(pid)
    assert birth, f"could not measure birth of test child {pid}"
    return pid, birth


def _live(identity):
    """Still executing. Windows keeps an exited process (and its birth) readable while any
    handle to it is open, such as the test's own Popen, so its exit state decides there."""
    pid, birth = identity
    return not pl.pid_provably_gone(pid) and pl.process_start_time(pid) == birth and not pid_is_zombie(pid)


@pytest.mark.parametrize("state", ["running", "denied", "error"])
def test_windows_presence_errors_do_not_certify_cleanup(monkeypatch, state):
    monkeypatch.setattr(pl, "IS_WINDOWS", True)
    monkeypatch.setattr(pl, "_windows_process_state", lambda pid: state)
    monkeypatch.setattr(pl, "process_start_time", lambda pid: "recorded-birth")
    monkeypatch.setattr(sys.modules[__name__], "pid_is_zombie", lambda pid: False)
    assert _live((100, "recorded-birth")) is (state not in {"no_such_pid", "exited"})


def _read(path):
    def complete():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return _until(complete)


def _child_code(receipt, *, allocate=False):
    return textwrap.dedent(f"""
        import json, os, signal, time
        from pathlib import Path
        from ouroboros.platform_layer import process_start_time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path({str(receipt)!r}).write_text(json.dumps([os.getpid(), process_start_time(os.getpid())]), encoding='utf-8')
        if {allocate!r}:
            data = bytearray(80 * 1024 * 1024)
            for i in range(0, len(data), 4096):
                data[i] = 1
        time.sleep(45)
    """)


def _parent_code(child_code):
    return textwrap.dedent(f"""
        import os, subprocess, sys, time
        subprocess.Popen([sys.executable, '-c', {child_code!r}],
                         start_new_session=(os.name != 'nt'))
        time.sleep(45)
    """)


@pytest.fixture
def owned():
    containers = []

    def spawn(code, **options):
        container = ProcessContainer(**options)
        containers.append((container, None))
        proc = container.spawn([sys.executable, "-c", code],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        containers[-1] = (container, proc)
        return container, proc

    yield spawn
    for container, proc in reversed(containers):
        try:
            container.reap()
        finally:
            container.close()
            if proc is not None:
                if proc.poll() is None:
                    pl.kill_process_tree(proc)
                proc.wait(timeout=10)


@pytest.fixture
def sentinel(owned):
    _, proc = owned("import time; time.sleep(45)")
    return _identity(proc.pid)


def test_timeout_reaps_term_ignoring_grandchild_and_spares_sentinel(tmp_path, owned, sentinel):
    receipt = tmp_path / "grandchild.json"
    container, proc = owned(_parent_code(_child_code(receipt)), lifeline=True)
    child = _read(receipt)
    root = _identity(proc.pid)
    with pytest.raises(subprocess.TimeoutExpired):
        proc.wait(timeout=0.05)

    assert container.reap() == ""
    proc.wait(timeout=5)
    _until(lambda: not _live(child) and not _live(root))
    assert _live(sentinel)


def test_abrupt_owner_death_reaps_tree_without_owner_finally(tmp_path, owned, sentinel):
    child_receipt, owner_receipt = tmp_path / "child.json", tmp_path / "owner.json"
    workload = _parent_code(_child_code(child_receipt))
    owner_code = textwrap.dedent(f"""
        import json, subprocess, sys, time
        from pathlib import Path
        from ouroboros.process_containment import ProcessContainer
        from ouroboros.platform_layer import process_start_time
        c = ProcessContainer(lifeline=True)
        p = c.spawn([sys.executable, '-c', {workload!r}],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        guardian = c._lifeline._proc.pid if c._lifeline is not None else 0
        Path({str(owner_receipt)!r}).write_text(json.dumps({{
            'root': [p.pid, process_start_time(p.pid)],
            'guardian': [guardian, process_start_time(guardian)] if guardian else None
        }}), encoding='utf-8')
        time.sleep(45)
    """)
    _, owner = owned(owner_code)
    child = _read(child_receipt)
    facts = _read(owner_receipt)
    owner.kill()  # SIGKILL / TerminateProcess; no finally, signal handler or reap.
    owner.wait(timeout=5)

    _until(lambda: not _live(child) and not _live(facts["root"]))
    if facts["guardian"]:
        _until(lambda: not _live(facts["guardian"]))
    assert _live(sentinel)


@pytest.mark.parametrize("high_fd", [False, True])
def test_normal_release_joins_guardian(tmp_path, owned, sentinel, monkeypatch, high_fd):
    if high_fd:
        if os.name == "nt":
            pytest.skip("Windows uses a Job instead of a pipe guardian")
        import fcntl
        import resource
        import select

        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft != resource.RLIM_INFINITY and soft <= 2048:
            pytest.skip(f"high-fd guardian needs RLIMIT_NOFILE > 2048; current soft limit is {soft}")
        spawn = ProcessContainer.spawn
        descriptors = []

        def high_pipe(container, argv, **kwargs):
            proc = spawn(container, argv, **kwargs)
            if any("_guardian_main" in str(arg) for arg in argv):
                # One real high-numbered pipe, without descriptor pressure or
                # changing the process-wide resource limit of the test runner.
                fd = fcntl.fcntl(proc.stdout.fileno(), fcntl.F_DUPFD, 2048)
                proc.stdout.close()
                proc.stdout = os.fdopen(fd, "rb")
                descriptors.append(fd)
                with pytest.raises(ValueError, match="filedescriptor out of range"):
                    select.select([proc.stdout], [], [], 0)
            return proc

        monkeypatch.setattr(ProcessContainer, "spawn", high_pipe)
    container, proc = owned("pass", lifeline=True)
    if high_fd:
        assert descriptors and descriptors[0] >= 2048
    guardian = container._lifeline._proc if container._lifeline else None
    proc.wait(timeout=5)
    assert container.reap() == ""
    assert container.reap() == ""
    if guardian is not None:
        assert guardian.returncode == 0
        assert guardian.stdin.closed and guardian.stdout.closed
    assert _live(sentinel)


@pytest.mark.skipif(os.name == "nt", reason="Windows has no guardian process: its Job handle is the lifeline")
@pytest.mark.parametrize("tree", ["reaped", "unconfirmed"])
def test_a_guardian_stopped_from_outside_does_not_unconfirm_the_owners_own_reap(owned, sentinel, monkeypatch, tree):
    """#1908: a harness ending the whole tree also ends the guardian; the owner's reap still decides.

    Its release met EPIPE, and close() re-raised it on the buffered release: "lifeline release
    unconfirmed: [Errno 32] Broken pipe" then kept the run's whole scratch although the owner
    had confirmed its tree gone. A tree the owner could not confirm stays unconfirmed."""
    container, proc = owned("import time; time.sleep(45)", lifeline=True)
    root = _identity(proc.pid)
    guardian = container._lifeline._proc
    guardian.kill()
    guardian.wait(timeout=10)
    if tree == "unconfirmed":
        monkeypatch.setattr(container, "_reap", lambda: "pid 4242 still alive")
    error = container.reap()
    assert (error == "") is (tree == "reaped"), error
    assert "Broken pipe" not in error and "lifeline release unconfirmed" not in error, error
    _until(lambda: not _live(root))  # the owner's own stop ended the workload either way
    assert guardian.stdin.closed and guardian.stdout.closed
    assert _live(sentinel)


def test_local_runner_reaps_descendant_after_successful_root(tmp_path, sentinel):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_tests.py"
    spec = importlib.util.spec_from_file_location("owned_test_runner", script)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    receipt = tmp_path / "local-child.json"
    code = textwrap.dedent(f"""
        import os, subprocess, sys, time
        from pathlib import Path
        subprocess.Popen([sys.executable, '-c', {_child_code(receipt)!r}],
                         start_new_session=(os.name != 'nt'),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 10
        while not Path({str(receipt)!r}).exists():
            if time.monotonic() > deadline:
                raise RuntimeError('child did not publish its identity')
            time.sleep(0.02)
    """)
    child = None
    try:
        assert runner._run("finite owner", [sys.executable, "-c", code], runner.REPO) == 0
        child = _read(receipt)
        _until(lambda: not _live(child))
        assert _live(sentinel)
    finally:
        if child is None and receipt.exists():
            child = _read(receipt)
        if child and _live(child):
            pl.force_kill_pid(child[0])
            _until(lambda: not _live(child))


def test_watch_thread_start_failure_reaps_started_children(monkeypatch, sentinel):
    container = ProcessContainer(lifeline=True, overload=True)
    captured = []
    original = threading.Thread.start

    def exhausted(thread):
        if thread.name == "test-overload-watch":
            captured.append(_identity(container._root))
            if container._lifeline is not None:
                captured.append(_identity(container._lifeline._proc.pid))
            raise RuntimeError("can't start new thread (injected resource exhaustion)")
        return original(thread)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", exhausted)
            with pytest.raises(RuntimeError, match="injected resource exhaustion"):
                container.spawn([sys.executable, "-c", "import time; time.sleep(45)"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert captured
        _until(lambda: all(not _live(identity) for identity in captured))
        assert _live(sentinel)
    finally:
        container.reap()
        container.close()


def _under_reserve(monkeypatch, receipt):
    """Once the child published its identity, the watch sees a 16 GiB machine with 1 GiB free,
    under its 1.6 GiB reserve; before that, 8 GiB free, so interpreter startup cannot race the
    stop. No pressure experiment against the real machine: only the watch's view is injected."""
    from ouroboros import host_memory

    gib = 1024 ** 3
    monkeypatch.setattr(host_memory, "physical_memory",
                        lambda: host_memory.MemorySnapshot(16 * gib, gib if receipt.exists() else 8 * gib))


def test_overload_stops_bounded_allocator_with_largest_member(tmp_path, owned, sentinel, monkeypatch):
    from ouroboros import config

    # The child starts near 26 MiB; only its 80 MiB allocation passes the 64 MiB admitted
    # floor (one slot plus its controller), so the stop guards growth, not startup.
    receipt = tmp_path / "allocator.json"
    _under_reserve(monkeypatch, receipt)
    monkeypatch.setattr(config, "TEST_WORKER_PEAK_RSS_BYTES", 32 * 1024 * 1024)
    monkeypatch.setattr(config, "TEST_PROCESS_SAMPLE_SEC", 0.05)
    container, proc = owned(_child_code(receipt, allocate=True), lifeline=True, overload=True)
    child = _read(receipt)
    proc.wait(timeout=15)
    diagnostic = container.reap()
    assert proc.returncode != 0
    assert "overload_stop: machine under its reserve" in diagnostic
    assert f"largest pid={child[0]}" in diagnostic
    assert "tree_rss=" in diagnostic and "floor=67108864" in diagnostic
    assert container.peak_rss_bytes > 67108864  # the largest sample stays with the container
    assert container.reap() == diagnostic, "repeated cleanup must not erase an overload stop"
    # The whole tree is proven gone, so the stop is all this answer says and nothing holds the run's folder.
    assert container.unproven == "" and str(container.overload_stop) == diagnostic
    _until(lambda: not _live(child))  # Windows ends Job members asynchronously
    assert _live(sentinel)


@pytest.mark.parametrize("short,trouble,left", [
    (True, "", ""),
    (True, "scan", "pid 7 is still alive"),
    (True, "signal", "tree stop unconfirmed: no signal; contained tree stop unconfirmed: no signal; "
                     "pid 7 is still alive"),
    (True, "guardian", "the guardian did not answer"),
    (True, "join", "overload watch stop unconfirmed: no join"),
    (False, "join", "overload watch stop unconfirmed: no join"),  # a watch that failed is no memory stop
    (True, "job", "TerminateJobObject failed"),  # Windows: only the watch's own stop failed, while it was being joined
])
def test_a_memory_stop_and_what_was_not_proven_gone_are_two_answers(monkeypatch, short, trouble, left):
    from ouroboros import host_memory, process_overload

    gib, job_errors = 1024 ** 3, ["TerminateJobObject failed"]
    container = ProcessContainer(overload=True)  # it spawned nothing: what its teardown meets is injected
    watch = container._watch = process_overload.OverloadWatch(container)
    join, sampling = watch.stop, threading.Event()

    def sample(_container, detached=None):
        sampling.set()
        watch._done.wait()  # decided only once ``reap`` is joining the watch
        return [process_overload.MemberMemory(7, watch.floor_bytes + 1, "runaway")]

    def refuse(words):
        raise RuntimeError(words)

    monkeypatch.setattr(process_overload, "token_members", lambda _container: set())
    monkeypatch.setattr(process_overload, "member_memory", sample)
    monkeypatch.setattr(host_memory, "physical_memory",
                        lambda: host_memory.MemorySnapshot(16 * gib, (1 if short else 8) * gib))
    if trouble == "job":
        monkeypatch.setattr(pl, "IS_WINDOWS", True)
        monkeypatch.setattr(pl, "job_members_running", lambda _job, _held: False)
        monkeypatch.setattr(pl, "release_job_members", lambda _held: None)
        monkeypatch.setattr(pl, "terminate_job", lambda _job: job_errors.pop() if job_errors else "")
        monkeypatch.setattr(pl, "close_job", lambda _job: "")
        container._job = 1
    else:
        monkeypatch.setattr(pl, "IS_WINDOWS", False)
        container.stop_tree = lambda **_kw: refuse("no signal") if trouble == "signal" else None
        container._reap = lambda: "pid 7 is still alive" if trouble in {"scan", "signal"} else ""
    if trouble == "guardian":
        container._lifeline = SimpleNamespace(finish=lambda released: "the guardian did not answer" if released else "")
    elif trouble == "join":
        watch.stop = lambda: join() or refuse("no join")
    try:
        watch.start()
        assert sampling.wait(60), "the watch took no sample"  # a reap that comes before the first one ends it without any
        answer, stop = container.reap(), container.overload_stop
    finally:
        join()  # whatever failed above, the watch's thread ends here

    assert container.unproven == left and (stop is not None) is short
    assert answer == container.reap() == "; ".join(filter(None, (str(stop or ""), left)))
    assert container.peak_rss_bytes == watch.floor_bytes + 1
    if short:
        assert (stop.tree_bytes, stop.available_bytes, stop.largest.pid) == (watch.floor_bytes + 1, gib, 7)


@pytest.mark.parametrize("case", [
    "settled", "timeout", "late-wake", "late-poll", "unreadable-before", "unreadable-after", "raised", "poll-and-close",
    "no-job", "no-hold", "ordinary",
])
def test_memory_stop_awaits_the_windows_job_handles_taken_before_termination(monkeypatch, case):
    from ouroboros import host_memory, process_containment, process_overload

    container = ProcessContainer(overload=True)
    watch = container._watch = process_overload.OverloadWatch(container)
    container._job = None if case == "no-job" else object()
    events, member = [], object()
    elapsed, deadline = 0.0, 0.075

    def sample(*args):
        watch._done.set()  # one sample, even if the watch fails to stop the tree
        return [process_overload.MemberMemory(7, watch.floor_bytes + 1, "runaway")]

    def sleep(seconds):
        nonlocal elapsed
        if not 0 < seconds <= deadline - elapsed:
            pytest.fail("the Job wait exceeded the reap deadline or stopped advancing")
        elapsed = deadline + 0.01 if case == "late-wake" else elapsed + seconds

    def read(job, held):
        nonlocal elapsed
        if not events:
            events.append("hold")
            held[7] = member
            if case == "raised":
                raise OSError("query failed")
            return None if case == "unreadable-before" else True
        # The list emptied on termination. Only the handle still sees the exiting process.
        events.append("poll")
        if case == "unreadable-after":
            return None
        if case == "poll-and-close":
            raise OSError("poll failed")
        if case == "late-poll" and elapsed:
            elapsed = deadline + 0.01  # exit was seen only after the poll crossed the deadline
        return held.get(7) is member and (case == "timeout" or not elapsed)

    monkeypatch.setattr(pl, "IS_WINDOWS", True)
    monkeypatch.setattr(pl, "force_kill_pid", lambda pid: pytest.fail("a Job member was signalled by PID"))
    monkeypatch.setattr(pl, "job_members_running", read)
    monkeypatch.setattr(pl, "terminate_job", lambda job: events.append("terminate") or "")
    monkeypatch.setattr(pl, "release_job_members", lambda held: events.append(("release", held.pop(7))))
    close_error = "close failed" if case == "poll-and-close" else ""
    monkeypatch.setattr(pl, "close_job", lambda job: events.append("close") or close_error)
    monkeypatch.setattr(process_containment, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    monkeypatch.setattr(process_containment, "_REAP_DEADLINE_SEC", deadline)
    monkeypatch.setattr(host_memory, "physical_memory", lambda: host_memory.MemorySnapshot(16 << 30, 1 << 30))
    monkeypatch.setattr(process_overload, "member_memory", sample)
    if case == "no-hold":
        container.stop_tree = lambda **_kw: None  # the watch recorded pressure but lost its first observation
    if case != "ordinary":
        watch._run()
    answer, stop = container.reap(), container.overload_stop
    assert container.reap() == answer == "; ".join(filter(None, (str(stop or ""), container.unproven)))
    assert (stop is None) == (case == "ordinary")
    assert bool(container.unproven) == (case not in {"settled", "ordinary"}), answer
    if case in {"ordinary", "no-hold"}:
        assert set(events) == {"terminate", "close"}
    elif case == "no-job":
        assert not events
    else:
        assert events[:2] == ["hold", "terminate"] and events[-2:] == [("release", member), "close"]
        if case == "settled":
            assert elapsed > 0 and events.count("poll") >= 2
        if case == "timeout":
            assert elapsed == deadline
        if case in {"late-wake", "late-poll"}:
            assert elapsed > deadline and events.count("poll") == (1 if case == "late-wake" else 2)
        if case == "unreadable-after":
            assert elapsed == 0 and events.count("poll") == 1
        if case == "raised":
            assert "query failed" in answer
        if case == "poll-and-close":
            assert "poll failed" in answer and "close failed" in answer


@pytest.mark.parametrize("fault", ["watch", "owner", "no-token", "no-table"])
def test_only_a_confirmed_posix_reap_resolves_a_memory_stop_error(monkeypatch, caplog, fault):
    from ouroboros import process_containment, process_lifeline, process_overload

    container = ProcessContainer(overload=True)
    stop = process_overload.OverloadStop("pressure", 9, 6, 1, 2, process_overload.MemberMemory(7, 9, "runaway"))
    container._watch = SimpleNamespace(stopped=stop, peak_bytes=9,
                                       stop=lambda: "" if fault == "owner" else "watch failed")

    def request(*args):
        if fault == "owner":
            raise RuntimeError("owner failed")

    monkeypatch.setattr(pl, "IS_WINDOWS", False)
    monkeypatch.setattr(process_lifeline, "kill_attributed_tree", request)
    monkeypatch.setattr(process_containment, "pids_with_env_marker", lambda *_: None if fault == "no-table" else [])
    monkeypatch.setattr(process_containment, "_REAP_SETTLE_SEC", 0)
    if fault == "no-token":
        container._token = ""
    answer = container.reap()
    assert answer == container.reap() and str(stop) in answer
    if fault in {"watch", "owner"}:
        assert container.unproven == "" and f"{fault} failed" in caplog.text
    else:
        assert "watch failed" in container.unproven and container.unproven in answer


@pytest.mark.parametrize("unreadable", ["sampler", "memory"])
def test_an_unavailable_sampler_degrades_the_watch_instead_of_failing_the_run(owned, monkeypatch, capfd, unreadable):
    from ouroboros import config, host_memory, process_overload

    def no_sampler(container, detached=None):
        raise FileNotFoundError("ps")  # a slim Linux image ships no ps; /proc is read there instead

    monkeypatch.setattr(config, "TEST_PROCESS_SAMPLE_SEC", 0.05)
    if unreadable == "sampler":
        monkeypatch.setattr(process_overload, "member_memory", no_sampler)
    else:  # no free-memory reading: no pressure signal, so the stop is skipped, never guessed
        monkeypatch.setattr(config, "TEST_WORKER_PEAK_RSS_BYTES", 1)
        monkeypatch.setattr(host_memory, "physical_memory", lambda: None)
    container, proc = owned("import time; time.sleep(1)", lifeline=True, overload=True)
    assert proc.wait(timeout=15) == 0  # the healthy run is not stopped
    assert container.reap() == ""
    assert "the memory stop skips it" in capfd.readouterr().err


def test_a_transient_sample_failure_does_not_end_the_watch(tmp_path, owned, sentinel, monkeypatch, capfd):
    from ouroboros import config, process_overload

    receipt = tmp_path / "allocator.json"
    _under_reserve(monkeypatch, receipt)
    monkeypatch.setattr(config, "TEST_WORKER_PEAK_RSS_BYTES", 32 * 1024 * 1024)
    monkeypatch.setattr(config, "TEST_PROCESS_SAMPLE_SEC", 0.05)
    real, calls = process_overload.member_memory, []

    def flaky(container, detached=None):
        calls.append(1)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired("ps", 5)  # one sample lost to a loaded host
        return real(container, detached)

    monkeypatch.setattr(process_overload, "member_memory", flaky)
    container, proc = owned(_child_code(receipt, allocate=True), lifeline=True, overload=True)
    child = _read(receipt)
    proc.wait(timeout=15)
    diagnostic = container.reap()
    assert "overload_stop" in diagnostic and f"largest pid={child[0]}" in diagnostic  # the runaway still stops
    assert len(calls) > 1 and "the memory stop skips it" in capfd.readouterr().err
    assert _live(sentinel)


@pytest.mark.skipif(os.name == "nt", reason="Windows membership is the held Job, read every sample")
def test_the_token_scan_keeps_its_own_cadence_and_its_members_stay_counted(monkeypatch, sentinel):
    from ouroboros import config, host_memory, process_containment, process_overload

    scans, seen = [], []
    monkeypatch.setattr(process_containment, "pids_with_env_marker",
                        lambda token, *a: scans.append(token) or [sentinel[0]])  # a member only its token finds
    gib = 1024 ** 3
    monkeypatch.setattr(host_memory, "physical_memory", lambda: host_memory.MemorySnapshot(16 * gib, 8 * gib))
    monkeypatch.setattr(config, "TEST_PROCESS_SAMPLE_SEC", 0.01)
    monkeypatch.setattr(config, "TEST_PROCESS_TOKEN_SCAN_SEC", 3600.0)
    watch = process_overload.OverloadWatch(SimpleNamespace(_token="token", _birth=None, _root=0), slots=1)
    real = process_overload.member_memory

    def sample(container, detached=None):
        members = real(container, detached)
        seen.append([member.pid for member in members])
        if len(seen) == 4:
            watch._done.set()
        return members

    monkeypatch.setattr(process_overload, "member_memory", sample)
    watch._run()
    assert not watch.degraded and len(scans) == 1  # one environment scan, then the cheap table every sample
    assert seen == [[sentinel[0]]] * 4  # the detached member is counted in every sample


@pytest.mark.parametrize("slots,tree,now,machine,pressure,stops", [
    (1, 0.9, 2.0, 16, False, False),     # the one admitted worker on a busy 16 GB laptop runs
    (1, 2.5, 2.0, 16, False, False),     # past its admitted size, but the machine keeps its reserve
    (1, 2.5, 8.0, 16, True, True),       # macOS: critical kernel pressure while inactive pages look free
    (1, 2.5, 8.0, 16, None, False),      # an unreadable kernel level is unknown: it stops nothing
    (1, 1.5, 8.0, 16, True, False),      # an admitted-size tree survives the kernel's pressure too
    (1, 0.05, 12.0, 128, False, False),  # a small tree is not killed for another program's pressure
    (1, 1.5, 10.0, 128, False, False),   # an admitted-size tree survives pressure that arrives later
    (1, 42.0, 54.0, 128, False, False),  # summed RSS counts shared pages repeatedly: size alone never stops
    (2, 3.03, 2.6, 7, False, False),     # 17.10 macOS CI runner: two workers at 3.03 GiB with 2.6 GiB free
])
def test_overload_stops_growth_only_under_machine_pressure(monkeypatch, slots, tree, now, machine, pressure, stops):
    from ouroboros import config, host_memory, process_overload

    gib = 1024 ** 3
    monkeypatch.setattr(config, "TEST_WORKER_PEAK_RSS_BYTES", gib)
    watch = process_overload.OverloadWatch(object(), slots=slots)
    assert watch.floor_bytes == (slots + 1) * gib
    memory = host_memory.MemorySnapshot(machine * gib, int(now * gib), pressure)
    reason = process_overload.stop_reason(int(tree * gib), memory, floor=watch.floor_bytes)
    assert bool(reason) is stops, reason
    assert not process_overload.stop_reason(int(tree * gib), None, floor=watch.floor_bytes)
    # OverloadWatch keeps reading available_bytes, never admission_available_bytes: a 2-worker tree on a 7-8 GB Mac
    # whose file cache dipped below reserve while compressible inactive pages keep available_bytes above reserve runs on.
    alarming = host_memory.DarwinVM(16384, dict.fromkeys(("Pages free", "Pages speculative", "Pages inactive",
                                                          "File-backed pages"), 0), 2, 0.0)
    measured = host_memory.MemorySnapshot(memory.total_bytes, memory.available_bytes, pressure, alarming, 0)
    assert measured.admission_room_bytes == 0
    assert process_overload.stop_reason(int(tree * gib), measured, floor=watch.floor_bytes) == reason


@pytest.mark.skipif(os.name == "nt", reason="Windows attribution is the held Job, not a POSIX token")
def test_lifeline_does_not_kill_a_recycled_pid(monkeypatch, sentinel):
    from ouroboros import process_containment, process_lifeline

    with monkeypatch.context() as patch:
        patch.setattr(process_containment, "pids_with_env_marker", lambda token: [sentinel[0]])
        process_lifeline.kill_attributed_tree("OURO_PROC_CONTAINER_not_ours", sentinel[0], "old birth")
    assert _live(sentinel)


@pytest.mark.skipif(os.name == "nt", reason="Windows verification uses the held Job")
def test_guardian_reports_unreadable_member_after_root_exit(monkeypatch, capsys):
    from ouroboros import process_containment as pc, process_lifeline as lifeline

    # The old root is gone, but an environment-replaced member remains in its
    # recorded group. Group membership detects a leak; it grants no new kill.
    packet = {"token": "OURO_PROC_CONTAINER_probe", "root": 1001,
              "birth": "old", "pgid": 1001, "since": 7}
    enumerations, signals = [], []

    def census(token, pgid=0, since=0):
        enumerations.append((pgid, since))
        return [1002] if pgid == 1001 else []

    with monkeypatch.context() as patch:
        patch.setattr(lifeline, "kill_attributed_tree", lambda *args: None)
        patch.setattr(pc, "pids_with_env_marker", census)
        patch.setattr(pc, "pid_marker_state", lambda pid, token:
                      pc.MARKER_UNREADABLE if pid == 1002 else pc.MARKER_ABSENT)
        patch.setattr(pc, "pid_is_zombie", lambda pid: False)
        patch.setattr(pl, "process_group_id", lambda pid: 1001 if pid == 1002 else 0)
        patch.setattr(pl, "force_kill_pid", signals.append)
        patch.setattr(pc, "_REAP_DEADLINE_SEC", 0.2)
        patch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(packet).encode() + b"\n")))
        patch.setattr(sys, "stdout", SimpleNamespace(buffer=io.BytesIO()))
        with pytest.raises(SystemExit) as stopped:
            lifeline._guardian_main()
    assert stopped.value.code == 1
    assert enumerations and set(enumerations) == {(1001, 7)}
    assert not signals
    diagnostic = capsys.readouterr().err
    assert "PROCESS_LIFELINE_UNCONFIRMED" in diagnostic and "1002" in diagnostic


def test_node_file_child_is_reaped(tmp_path, sentinel):
    from ouroboros.preflight_node import resolve_node

    node = resolve_node()
    if not node:
        pytest.skip("Node is unavailable; native node --test child custody needs Node")
    receipt = tmp_path / "node-pid.json"
    test_file = tmp_path / "owned.test.cjs"
    test_file.write_text(
        "const fs = require('node:fs'); const test = require('node:test');\n"
        f"fs.writeFileSync({json.dumps(str(receipt))}, JSON.stringify(process.pid));\n"
        "test('finite child', async () => { await new Promise(r => setTimeout(r, 30000)); });\n",
        encoding="utf-8",
    )
    container = ProcessContainer(lifeline=True)
    proc = container.spawn([node, "--test", "--test-concurrency=1", str(test_file)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        child = _identity(_read(receipt))
        assert child[0] != proc.pid, "the case must exercise a per-file Node child"
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=0.05)
        assert container.reap() == ""
        proc.wait(timeout=5)
        _until(lambda: not _live(child))
        assert _live(sentinel)
    finally:
        container.reap()
        container.close()
        proc.wait(timeout=5)
