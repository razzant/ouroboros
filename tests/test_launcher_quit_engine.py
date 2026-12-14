"""Only an owner's Quit ends this installation's own Claudexor engine, after its starters.

Recycle, Restart, a crash, hiding, a lost window or indicator and a signal before the headless handler
keep the engine; a Quit stops it once, through a private manager, so a Panic accepted meanwhile still
finds no manager in the launcher and takes its immediate ledgered engine stop
(``server_control.execute_panic_stop``). Every Windows retirement drains its generation's Job under the
launcher's publication lock, so a concurrent or later Quit meets no starter; POSIX workers leave their
server's session, and their exit is disclosed as unconfirmed, never inferred. The native Windows
holder/rename witness is ``scripts/claudexor_quit_witness.py``.
"""
import atexit
import io
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import pytest

from ouroboros import claudexor_daemon, launcher_server_reaper as reaper
from tests.test_launcher_handoff_stop import native_guard as native_guard

_THREAD = threading.Thread


@pytest.fixture
def stops(monkeypatch):
    """Every engine stop, by the manager instance that made it; the singleton must stay absent."""
    calls = []
    monkeypatch.setattr(claudexor_daemon, "_MANAGER", None)
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: calls.append(self) or "stopped")
    return calls


@pytest.fixture(autouse=True)
def accounted(monkeypatch):
    """A Windows retirement also reads its Job's accounting (``job_process_counts``), at the generation's first hold
    and after its drain: here one process ever and none active, unchanged, unless a test reads its own."""
    monkeypatch.setattr(reaper._pl, "job_process_counts", lambda job: (1, 0))


class _Job:
    """Kill-on-close Job semantics in miniature: members end some time after terminate or close."""

    def __init__(self, events, die_after):
        self.events, self.die_after, self.running = events, die_after, True

    def _end(self, cause):
        self.events.append(cause)
        if self.die_after is not None and self.running:
            threading.Timer(self.die_after, self._gone).start()

    def _gone(self):
        if self.running:
            self.running = False
            self.events.append("member gone")

    def terminate(self, job):
        self._end("terminate")
        return ""

    def close(self, job):
        self._end("close")
        return ""

    def query(self, job, held=None):
        return self.running


def test_without_quit_the_engine_is_never_stopped(stops):
    quit_ = reaper.QuitEngineStop()
    quit_.retire(None)  # Restart, recycle, crash: a POSIX generation has no Job
    assert quit_.stop_engine(server_stopped=True) == "not_requested"
    assert stops == []


@pytest.mark.parametrize("quitting", [False, True])
def test_every_windows_retirement_empties_its_job_before_closing_it(stops, monkeypatch, quitting):
    events = []
    job = _Job(events, die_after=0.05)
    quit_ = reaper.QuitEngineStop()
    quit_.windows = True
    if quitting:
        quit_.requested.set()
    monkeypatch.setattr(reaper._pl, "job_members_running", job.query)
    quit_.retire("job", terminate=job.terminate, close=job.close)
    assert events == ["terminate", "member gone", "close"] and not quit_._gaps
    assert quit_.stop_engine(server_stopped=True) == ("stopped" if quitting else "not_requested")
    assert quit_.disclosed == ([] if quitting else None)


@pytest.mark.parametrize("failure", ["never", "unreadable", "close"])
def test_an_unconfirmed_job_drain_still_closes_and_is_disclosed(stops, monkeypatch, caplog, failure):
    events = []
    job = _Job(events, die_after=None)
    quit_ = reaper.QuitEngineStop()
    quit_.windows, quit_.CONFIRM_SEC = True, 0.2
    if failure == "unreadable":
        monkeypatch.setattr(reaper._pl, "job_members_running", lambda job, held: 1 / 0)
    else:
        monkeypatch.setattr(reaper._pl, "job_members_running", job.query)
    close = (lambda handle: 1 / 0) if failure == "close" else job.close
    quit_.retire("job", terminate=job.terminate, close=close)
    assert events[0] == "terminate" and (failure == "close" or events[-1] == "close")
    assert quit_._gaps, "an unconfirmed drain is a gap, never a silent success"
    quit_.requested.set()
    with caplog.at_level(logging.INFO, logger=reaper.__name__):
        assert quit_.stop_engine(server_stopped=True) == "stopped"
    assert quit_.disclosed == quit_._gaps and "starters unconfirmed" in caplog.text
    assert "starters UNCONFIRMED" in caplog.text


def test_an_unconfirmed_drain_is_logged_when_it_happens_even_without_a_quit(stops, monkeypatch, caplog):
    """Restart and recycle retire generations too: their unconfirmed drain is disclosed at once, not only by a Quit
    that may never come; a repeated gap is disclosed once in that Quit's list."""
    job = _Job([], die_after=None)
    quit_ = reaper.QuitEngineStop()
    quit_.windows, quit_.CONFIRM_SEC = True, 0.1
    monkeypatch.setattr(reaper._pl, "job_members_running", job.query)
    with caplog.at_level(logging.WARNING, logger=reaper.__name__):
        quit_.retire("job", terminate=job.terminate, close=job.close)
        quit_.retire("job", terminate=job.terminate, close=job.close)
    assert caplog.text.count("did not confirm its exit") == 2 and "Generation Job retirement" in caplog.text
    assert quit_.stop_engine(server_stopped=True) == "not_requested" and stops == []
    assert quit_._gaps == ["a generation Job member did not confirm its exit"]


COUNT_GAPS = {"joined": "a process joined the generation Job after its first census",
              "active": "the generation Job still counts an active process",
              "unread-first": "the generation Job's process count was unreadable",
              "unread-after": "the generation Job's process count was unreadable"}


@pytest.mark.parametrize("ending", ["proven", "close-failed", "panic", "terminate-failed", "drain-unconfirmed",
                                    "forced", "read-again", *COUNT_GAPS])
def test_only_a_proven_retirement_hands_its_servers_job_name_to_the_next_start(native_guard, monkeypatch, ending):
    """Each Windows start names the Job holding its server; the next start carries that name only after a retirement
    without Panic proved every member gone (``launch_custody._generation_ended`` settles by it what a crashed server
    kept running): every member held from before the first terminate signalled, and the Job's accounting, read at the
    generation's first hold (a forced stop's, before its terminate) and again after that drain, counts no process
    joined since and none active. Panic reads nothing more and hands nothing on; nor does a failed terminate or an
    unconfirmed drain. A process that joined after the first read (born after one census, delisted before the next:
    on no list), a count still active, a first count unread or one still unread at the drain's deadline leaves the
    drain unconfirmed, a gap Quit discloses, and hands nothing on; a count unread once after the drain is read again
    and decides. A close failing after a proven drain does not undo the proof. A second retirement of that generation
    has no Job and consumes nothing. Off Windows a start carries no name."""
    from ouroboros.platform_process_target import ENDED_JOBS_ENV, SERVER_JOB_ENV

    posix = reaper.QuitEngineStop()
    posix.windows = False
    assert posix.server_env() == {}
    events, reads = [], []
    job = _Job(events, die_after=None if ending == "drain-unconfirmed" else 0.01)
    counts = {"joined": [(3, 2), (4, 0)], "active": [(3, 2), (3, 1)], "unread-first": [None, (3, 0)],
              "unread-after": [(3, 2), None], "read-again": [(3, 2), None, (3, 0)]}.get(ending, [(3, 2), (3, 0)])

    def accounting(handle):  # its last answer repeats
        reads.append((handle, list(events)))
        return counts[min(len(reads), len(counts)) - 1]

    quit_ = reaper.QuitEngineStop()
    quit_.windows, quit_.CONFIRM_SEC = True, 0.2
    monkeypatch.setattr(reaper._pl, "job_members_running", job.query)
    monkeypatch.setattr(reaper._pl, "job_process_counts", accounting)
    first = quit_.server_env()
    assert first[SERVER_JOB_ENV] and first[ENDED_JOBS_ENV] == ""
    terminate = (lambda handle: "terminate refused") if ending == "terminate-failed" else job.terminate
    close = (lambda handle: 1 / 0) if ending == "close-failed" else job.close
    if ending == "forced":
        quit_.force("job", terminate=terminate)
    proven = quit_.retire("job", terminate=terminate, close=close, panic=ending == "panic")
    assert proven is (ending in ("proven", "close-failed", "forced", "read-again"))
    drained = {"panic": 0, "terminate-failed": 1, "drain-unconfirmed": 1, "read-again": 3}.get(ending, 2)
    assert {handle for handle, _ in reads} <= {"job"}
    assert len(reads) == drained or ending == "unread-after" and len(reads) >= drained, (
        "read at the first hold and after a drain, again only while unread inside its deadline")
    assert not reads or reads[0][1] == [], "the first count precedes the generation's first terminate"
    assert (COUNT_GAPS.get(ending) in quit_._gaps) is (ending in COUNT_GAPS)
    assert quit_.retire(None) is False, "a generation retired again (or one whose start failed) proves nothing"
    second = quit_.server_env()
    assert second[SERVER_JOB_ENV] not in ("", first[SERVER_JOB_ENV])
    assert second[ENDED_JOBS_ENV].split() == ([first[SERVER_JOB_ENV]] if proven else [])


@pytest.mark.parametrize("missed", ["unreadable", "raised"])
def test_a_member_a_forced_stop_could_not_hold_leaves_only_its_own_generation_unproven(native_guard, monkeypatch,
                                                                                         missed):
    """A forced stop's hold missed a member before its terminate (a read answering None, or raising): that member
    may have outlived the terminate unseen, so the generation's later retirement proves nothing although its drain
    then reads empty, and its name is never handed on. The next generation is judged afresh."""
    from ouroboros.platform_process_target import ENDED_JOBS_ENV, SERVER_JOB_ENV

    misses = [ZeroDivisionError() if missed == "raised" else None]

    def members(job, held):
        if not misses:
            return False  # every member held has signalled: an empty drain
        if isinstance(miss := misses.pop(), Exception):
            raise miss
        return miss

    quit_ = reaper.QuitEngineStop()
    quit_.windows, quit_.CONFIRM_SEC = True, 0.2
    monkeypatch.setattr(reaper._pl, "job_members_running", members)
    unproven = quit_.server_env()[SERVER_JOB_ENV]
    quit_.force("job", terminate=lambda handle: "")
    assert quit_.retire("job", terminate=lambda handle: "", close=lambda handle: "") is False
    assert "before its terminate" in quit_._gaps[0]
    second = quit_.server_env()
    assert second[ENDED_JOBS_ENV] == "" and unproven != second[SERVER_JOB_ENV]
    assert quit_.retire("job", terminate=lambda handle: "", close=lambda handle: "") is True
    assert quit_.server_env()[ENDED_JOBS_ENV].split() == [second[SERVER_JOB_ENV]]


def test_an_engine_module_that_cannot_import_is_an_unconfirmed_stop_never_a_raise(monkeypatch, caplog):
    """The close body must still reach the PID lock's release: even the stop's own import fails into a disclosed
    ``unconfirmed`` outcome."""
    import builtins

    real_import = builtins.__import__

    def refusing(name, *args, **kwargs):
        if name == "ouroboros.claudexor_daemon":
            raise ImportError("engine module unavailable")
        return real_import(name, *args, **kwargs)

    quit_ = reaper.QuitEngineStop()
    quit_.requested.set()
    monkeypatch.setattr(builtins, "__import__", refusing)
    with caplog.at_level(logging.INFO, logger=reaper.__name__):
        assert quit_.stop_engine(server_stopped=True) == "unconfirmed"
    assert "custody is unconfirmed" in caplog.text


def test_a_generation_that_exited_by_panic_is_retired_without_waiting(windows_launcher, monkeypatch):
    """Panic's exit owns the stop: its retirement terminates and closes the Job, never polls or counts it."""
    world = windows_launcher
    events = world.events
    job = _Job(events, die_after=None)  # a member that would never confirm its exit
    world.install(job)
    monkeypatch.setattr(reaper._pl, "job_members_running", lambda *_: pytest.fail("Panic waited on its Job"))
    monkeypatch.setattr(reaper._pl, "job_process_counts", lambda *_: pytest.fail("Panic read its Job's count"))
    world.proc.returncode = world.launcher.PANIC_EXIT_CODE
    started = time.monotonic()
    assert world.launcher._retire_agent(world.proc, "agent_exit") is True
    assert events == ["terminate", "close"] and time.monotonic() - started < 1


def test_quit_uses_a_private_manager_once_so_panic_keeps_its_immediate_ledger_stop(monkeypatch):
    """Negative control (evidence): the same probe against a ``get_owned_daemon()`` stop finds the singleton."""
    entered, release, calls = threading.Event(), threading.Event(), []

    def blocked(self):
        calls.append(self)
        entered.set()
        assert release.wait(5)
        return "stopped"

    monkeypatch.setattr(claudexor_daemon, "_MANAGER", None)
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome", blocked)
    quit_ = reaper.QuitEngineStop()
    quit_.requested.set()
    results = []
    first = threading.Thread(target=lambda: results.append(quit_.stop_engine(server_stopped=True)))
    second = threading.Thread(target=lambda: results.append(quit_.stop_engine(server_stopped=True)))
    first.start()
    try:
        assert entered.wait(5)
        second.start()
        # What execute_panic_stop reads to choose its immediate retained-daemon ledger request.
        assert claudexor_daemon.get_owned_daemon(create=False) is None
    finally:
        release.set()
        first.join(5)
        second.join(5)
    assert results == ["stopped", "stopped"] and len(calls) == 1, "one stop per launcher; a second caller waits"
    assert claudexor_daemon._MANAGER is None and calls[0] is not None


_SERVER = """
import subprocess, sys
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
print(worker.pid, flush=True)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX: a worker leaves its server's session")
def test_a_posix_quit_never_reports_a_worker_in_its_own_session_as_gone(monkeypatch, caplog):
    """Regression: a product worker calls ``setsid`` (``supervisor/worker_process.py``), so its server's former
    process group is empty while it lives. The former stop waited on that group and logged the starters
    "confirmed gone" beside this live worker (restoring that wait fails this test). Now nothing
    is inferred from the group: the stop does not wait for it, and the worker's exit is disclosed unconfirmed."""
    server = subprocess.Popen([sys.executable, "-c", _SERVER], start_new_session=True, stdout=subprocess.PIPE,
                              text=True)
    worker = int(server.stdout.readline())
    server.wait(30)
    observed = []
    monkeypatch.setattr(claudexor_daemon, "_MANAGER", None)
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: observed.append(_alive(worker))
                        or "stopped")
    try:
        assert os.getsid(worker) == worker != server.pid, "an independent session, as the product's worker"
        quit_ = reaper.QuitEngineStop()
        quit_.windows = False
        quit_.retire(None)  # what the launcher's POSIX retirement passes: no Job
        quit_.requested.set()
        started = time.monotonic()
        with caplog.at_level(logging.INFO, logger=reaper.__name__):
            assert quit_.stop_engine(server_stopped=True) == "stopped"
        assert time.monotonic() - started < 1, "no wait on a process group that proves nothing"
        assert observed == [True], "the worker was alive at the stop"
        assert quit_.disclosed == [reaper.POSIX_STARTERS] and reaper.POSIX_STARTERS in caplog.text
        assert "confirmed" not in caplog.text.replace("not confirmed", "")
    finally:
        if _alive(worker):
            os.kill(worker, signal.SIGKILL)  # this test's own grandchild, by its measured PID


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class _Exited:
    """A captured server that has already exited (its retirer reaped it)."""

    pid, returncode, stdin = 4242, 0, None

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def windows_launcher(monkeypatch):
    """The real ``_retire_agent``/``stop_agent`` over a published generation whose Job is ``_Job``."""
    import launcher

    events, proc, quit_ = [], _Exited(), reaper.QuitEngineStop()
    quit_.windows = True
    for name, value in (("IS_WINDOWS", True), ("_quit", quit_), ("_agent_proc", proc), ("_agent_job", "job"),
                        ("_agent_start", None), ("_agent_stopping", None),
                        ("_cleanup_recorded_server_group_for_pid", lambda *a: True)):
        monkeypatch.setattr(launcher, name, value)
    monkeypatch.setattr(claudexor_daemon, "_MANAGER", None)
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: events.append("engine stop") or "stopped")

    def install(job):
        monkeypatch.setattr(launcher, "terminate_job", job.terminate)
        monkeypatch.setattr(launcher, "close_job", job.close)
        monkeypatch.setattr(reaper._pl, "job_members_running", job.query)

    return SimpleNamespace(launcher=launcher, events=events, proc=proc, quit=quit_, install=install)


def test_a_quit_behind_a_concurrent_retirement_meets_no_terminating_starter(windows_launcher):
    """Regression: the lifecycle retires the generation while the closer's stop runs; the closer used to see an
    empty publication and stop the engine beside a Job member still terminating (no lifecycle join relied on)."""
    world = windows_launcher
    launcher, events = world.launcher, world.events
    entered, job = threading.Event(), _Job(events, die_after=0.3)
    terminate = job.terminate
    job.terminate = lambda handle: (entered.set(), terminate(handle))[1]
    world.install(job)
    lifecycle = threading.Thread(target=launcher._retire_agent, args=(world.proc, "agent_exit"))
    lifecycle.start()
    assert entered.wait(5)
    world.quit.requested.set()  # the close body, while the lifecycle thread is mid-retirement
    stopped = launcher.stop_agent()
    assert world.quit.stop_engine(server_stopped=stopped) == "stopped"
    lifecycle.join(5)
    assert stopped is True and world.quit.disclosed == []
    assert events.index("member gone") < events.index("close") < events.index("engine stop")


@pytest.mark.parametrize("die_after", [0.1, None])
def test_a_late_quit_after_an_ordinary_retirement(windows_launcher, caplog, die_after):
    world = windows_launcher
    events = world.events
    world.quit.CONFIRM_SEC = 0.3
    world.install(_Job(events, die_after=die_after))
    assert world.launcher._retire_agent(world.proc, "agent_exit") is True  # a crash or recycle, not a Quit
    world.quit.requested.set()
    with caplog.at_level(logging.INFO, logger=reaper.__name__):
        assert world.quit.stop_engine(server_stopped=world.launcher.stop_agent()) == "stopped"
    if die_after is not None:
        assert events == ["terminate", "member gone", "close", "engine stop"]
        assert world.quit.disclosed == []
    else:
        assert events[:2] == ["terminate", "close"] and events[-1] == "engine stop"
        assert world.quit.disclosed and "starters unconfirmed" in caplog.text


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows kill-on-close Job semantics")
@pytest.mark.parametrize("concurrent", [False, True])
def test_windows_retirement_returns_only_after_its_real_job_members_are_gone(monkeypatch, concurrent):
    import launcher
    from ouroboros import platform_layer as pl

    job = pl.create_kill_on_close_job(allow_breakaway=True)
    assert job is not None
    member = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                              **pl.subprocess_new_group_kwargs(suspended=True))
    server = subprocess.Popen([sys.executable, "-c", "pass"])
    server.wait(30)
    try:
        assert pl.assign_pid_to_job(job, member.pid) and pl.resume_process(member.pid)
        quit_ = reaper.QuitEngineStop()
        for name, value in (("_quit", quit_), ("_agent_proc", server), ("_agent_job", job), ("_agent_start", None),
                            ("_agent_stopping", None), ("_cleanup_recorded_server_group_for_pid", lambda *a: True)):
            monkeypatch.setattr(launcher, name, value)
        if concurrent:
            retirer = threading.Thread(target=launcher._retire_agent, args=(server, "agent_exit"))
            retirer.start()
            assert launcher.stop_agent() is True  # waits on the publication lock behind that retirement
        else:
            assert launcher._retire_agent(server, "agent_exit") is True
        assert member.poll() is not None, f"the retirement returned beside a live Job member (gaps: {quit_._gaps})"
        assert not quit_._gaps
        if concurrent:
            retirer.join(30)
    finally:
        if member.poll() is None:
            member.kill()
        member.wait(30)


def test_a_held_job_member_counts_until_its_process_signals(monkeypatch):
    """The read behind every Windows retirement (``job_members_running``), with the ABI faked on any host. The native
    run above returned beside a live member, its cause unmeasured. Termination is asynchronous and only a process's
    signal proves its end, so here the exit code is set and the Job's list empties first: the exit-code read says
    empty, while a member held from before the terminate counts until its process signals."""
    import ctypes

    from ouroboros import platform_layer

    class ProcessIdList(ctypes.Structure):  # the ABI layout (``platform_win32_abi``) on any host
        _fields_ = [("NumberOfAssignedProcesses", ctypes.c_uint32), ("NumberOfProcessIdsInList", ctypes.c_uint32),
                    ("ProcessIdList", ctypes.c_size_t * 1024)]

    world = {"listed": [7], "members": {7}, "signalled": set(), "refused": {}, "error": 0, "closed": []}

    def query(job, info_class, buffer, size, returned):
        listed = buffer._obj
        listed.NumberOfAssignedProcesses = listed.NumberOfProcessIdsInList = len(world["listed"])
        for index, pid in enumerate(world["listed"]):
            listed.ProcessIdList[index] = pid
        return True

    def open_process(access, inherit, pid):
        assert access == 0x00101000, "SYNCHRONIZE and limited query only"
        world["error"] = world["refused"].get(pid, 0)
        return None if world["error"] else 1000 + pid

    def in_job(handle, job, member):
        member._obj.value = handle - 1000 in world["members"]
        return True

    monkeypatch.setattr(platform_layer, "ctypes", SimpleNamespace(
        byref=ctypes.byref, sizeof=ctypes.sizeof, wintypes=SimpleNamespace(BOOL=ctypes.c_int),
        get_last_error=lambda: world["error"]), raising=False)
    monkeypatch.setattr(platform_layer, "_JOBOBJECT_BASIC_PROCESS_ID_LIST", ProcessIdList, raising=False)
    monkeypatch.setattr(platform_layer, "_JOBOBJECTINFOCLASS_PROCESS_ID_LIST", 3, raising=False)
    monkeypatch.setattr(platform_layer, "_windows_process_state", lambda pid: "exited")  # its exit code is set
    monkeypatch.setattr(platform_layer, "_kernel32", SimpleNamespace(
        QueryInformationJobObject=query, OpenProcess=open_process, IsProcessInJob=in_job,
        WaitForSingleObject=lambda handle, ms: 0 if handle - 1000 in world["signalled"] else 0x102,
        CloseHandle=lambda handle: world["closed"].append(handle) or True), raising=False)
    held = {}
    assert platform_layer.job_members_running("job", held) is True and held == {7: 1007}  # before the terminate
    assert platform_layer.job_has_running_member("job") is False, "the exit-code read calls the exiting member gone"
    world["listed"] = []  # terminated: off the Job's list as its last thread began to exit, not yet signalled
    assert platform_layer.job_has_running_member("job") is False
    assert platform_layer.job_members_running("job", held) is True, "a held member runs until its process signals"
    world["signalled"].add(7)
    assert platform_layer.job_members_running("job", held) is False
    world.update(listed=[8, 9], refused={8: 87})  # 8 is gone; 9's PID now names a process outside the Job
    assert platform_layer.job_members_running("job", held) is False and 9 not in held and 1009 in world["closed"]
    world.update(listed=[10], refused={10: 5})
    assert platform_layer.job_members_running("job", held) is None, "a member it may not open is unknown, never gone"
    platform_layer.release_job_members(held)
    assert held == {} and 1007 in world["closed"]


def test_a_retirement_holds_its_members_before_the_terminate_and_releases_them_before_the_close(monkeypatch):
    events, reads = [], []
    job = _Job(events, die_after=0.05)

    def read(handle, held):
        reads.append((list(events), held))
        held.setdefault(7, "member handle")
        return job.query(handle, held)

    monkeypatch.setattr(reaper._pl, "job_members_running", read)
    monkeypatch.setattr(reaper._pl, "release_job_members", lambda held: events.append(("release", dict(held))))
    quit_ = reaper.QuitEngineStop()
    quit_.retire("job", terminate=job.terminate, close=job.close)
    assert reads[0][0] == [] and len(reads) > 1, "the first read holds the members before the terminate"
    assert all(held is reads[0][1] for _, held in reads), "one held map through the whole drain"
    assert events == ["terminate", "member gone", ("release", {7: "member handle"}), "close"] and not quit_._gaps


@pytest.mark.parametrize(("limits", "asked", "warned"), [
    (None, False, False),  # outside any Job
    (0x2000, False, True),  # a Job refusing breakaway (an old launcher's, a tracked child's) keeps the engine
    (0x2800, True, False),  # the launcher's generation Job, the embedded interpreter's immediate one
    (0x3000, True, False),  # a venv redirector's silent Job (CPython PC/launcher.c), measured on native CI
    (0x3800, True, False),
    ("unread", False, True),  # an unreadable immediate Job confirms nothing
    ("membership unread", False, True),
])
def test_the_engine_requests_breakaway_whenever_its_immediate_job_permits_it(monkeypatch, caplog, limits, asked,
                                                                             warned):
    """``platform_layer._windows_breakaway_flags`` with the ABI faked on any host: its branches only. Windows'
    own nested-Job semantics, which the request relies on, are the native test below."""
    import ctypes
    import ctypes.wintypes

    from ouroboros import platform_layer as pl

    class Basic(ctypes.Structure):
        _fields_ = [("LimitFlags", ctypes.c_uint32)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic)]

    def in_job(process, job, member):
        assert (process, job) == ("this process", None)
        member._obj.value = limits is not None
        return limits != "membership unread"

    def query(job, info_class, info, size, returned):
        assert (job, info_class, size, returned) == (None, 9, ctypes.sizeof(Extended), None), "the immediate Job"
        if limits == "unread":
            return 0
        info._obj.BasicLimitInformation.LimitFlags = limits
        return 1

    for name, value in (("IS_WINDOWS", True), ("ctypes", ctypes), ("_ExtendedLimitInfo", Extended),
                        ("_JOBOBJECTINFOCLASS_EXTENDED", 9), ("_JOB_OBJECT_LIMIT_BREAKAWAY_OK", 0x800),
                        ("_JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK", 0x1000),
                        ("_kernel32", SimpleNamespace(GetCurrentProcess=lambda: "this process", IsProcessInJob=in_job,
                                                      QueryInformationJobObject=query))):
        monkeypatch.setattr(pl, name, value, raising=False)
    with caplog.at_level(logging.WARNING, logger=pl.log.name):
        flags = pl.subprocess_new_group_kwargs(breakaway_from_job=True)["creationflags"]
    assert flags == 0x200 | (0x01000000 if asked else 0)
    assert ("does not confirm breakaway" in caplog.text) is warned


def test_the_owned_engine_spawn_hands_its_breakaway_request_unchanged_to_the_supervised_spawn(monkeypatch, tmp_path):
    """The selector's one production caller (``OwnedClaudexorDaemon._spawn``) asks for breakaway and passes exactly
    the answer on; ``spawn_supervised``'s own group default never overrides it (its native proof: the Quit witness's
    recycle, through the real chain)."""
    import ouroboros.process_custody as custody
    from ouroboros import platform_layer as pl
    from tests.test_claudexor_owned_daemon import _point_owned_home, _UnpublishedChild

    data = tmp_path / "data"
    _point_owned_home(monkeypatch, data / "claudexor", data)
    real, asked, spawned = pl.subprocess_new_group_kwargs, [], {}

    def selector(**kwargs):
        asked.append(kwargs)
        return {"creationflags": 0x01000200} if kwargs.get("breakaway_from_job") else real(**kwargs)

    monkeypatch.setattr(pl, "subprocess_new_group_kwargs", selector)
    monkeypatch.setattr(custody, "spawn_supervised",
                        lambda command, **kwargs: spawned.update(kwargs) or _UnpublishedChild(424242))
    manager = claudexor_daemon.OwnedClaudexorDaemon()
    from ouroboros.claudexor_served_runtime import SelectedRuntime

    manager._spawn(SelectedRuntime([sys.executable], "external"), manager._generation)
    assert asked == [{"breakaway_from_job": True}]
    assert spawned["creationflags"] == 0x01000200 and spawned["scope"] == "daemon"


# A generation's process under a silent immediate Job: its engine by the real request, a sleeper by the pre-repair one
# (no breakaway), then its report; it leaves on its launcher's EOF, as a recycle's server leaves on its quit line.
_SILENT_GENERATION = r'''
import ctypes, json, subprocess, sys
from ouroboros import platform_layer as pl
info = pl._ExtendedLimitInfo()
if not pl._kernel32.QueryInformationJobObject(None, pl._JOBOBJECTINFOCLASS_EXTENDED, ctypes.byref(info),
                                              ctypes.sizeof(info), None):
    raise OSError(f"immediate Job unreadable: {ctypes.get_last_error()}")
sleeper = [getattr(sys, "_base_executable", sys.executable), "-c", "import time; time.sleep(120)"]
quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
asked = pl.subprocess_new_group_kwargs(breakaway_from_job=True)
started = {"engine": subprocess.Popen(sleeper, **quiet, **asked),
           "before": subprocess.Popen(sleeper, **quiet, **pl.subprocess_new_group_kwargs())}
print(json.dumps({"immediate": int(info.BasicLimitInformation.LimitFlags), "asked": asked["creationflags"],
                  **{name: [proc.pid, pl.process_start_time(proc.pid)] for name, proc in started.items()}}), flush=True)
sys.stdin.read()
'''


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows nested Job semantics")
@pytest.mark.parametrize("silent", ["venv-redirector", "silent-job"])
def test_windows_engine_leaves_its_generation_job_through_a_silent_job_but_not_a_refusing_one(
        monkeypatch, tmp_path, silent):
    """The measured seam (native CI run 43673021456): a generation behind a venv redirector runs in the redirector's
    silent Job (0x3000) nested in the launcher's generation Job (0x2800); its engine, asking nothing, stayed in the
    generation Job, and the recycle's retirement ended it. Here, nested under a Job that refuses breakaway as a
    tracked child's (and ``safe_test``'s) does, the engine's real request leaves both, outlives the real retirement
    and stays in the refusing Job, whose termination still ends it. ``before``, the pre-repair request from the same
    process, must stay in the generation Job and end with it: the counterfactual that tells the two apart.
    ``venv-redirector`` starts the generation through this interpreter's own redirector, the witness's path;
    ``silent-job`` gives the base interpreter a Job with ``PC/launcher.c``'s limits."""
    import _winapi
    import ctypes.wintypes
    import json
    import pathlib
    import queue

    import launcher
    from ouroboros import platform_layer as pl

    base = getattr(sys, "_base_executable", sys.executable)
    if silent == "venv-redirector" and os.path.normcase(base) == os.path.normcase(sys.executable):
        pytest.skip("this interpreter is no venv redirector")

    def in_job(handle, job):
        member = ctypes.wintypes.BOOL()
        assert pl._kernel32.IsProcessInJob(handle, job, ctypes.byref(member)), ctypes.get_last_error()
        return bool(member.value)

    refusing, generation_job = pl.create_kill_on_close_job(), pl.create_kill_on_close_job(allow_breakaway=True)
    jobs, handles, generation = [job for job in (refusing, generation_job) if job], {}, None
    try:
        assert len(jobs) == 2
        if silent == "silent-job":
            redirector_job, limits = pl._kernel32.CreateJobObjectW(None, None), pl._ExtendedLimitInfo()
            limits.BasicLimitInformation.LimitFlags = 0x3000  # KILL_ON_JOB_CLOSE | SILENT_BREAKAWAY_OK
            jobs.append(redirector_job)
            assert redirector_job and pl._kernel32.SetInformationJobObject(
                redirector_job, pl._JOBOBJECTINFOCLASS_EXTENDED, ctypes.byref(limits), ctypes.sizeof(limits))
        source = str(pathlib.Path(__file__).resolve().parents[1])
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH")))))
        with open(tmp_path / "generation.log", "wb") as log:
            generation = subprocess.Popen(
                [sys.executable if silent == "venv-redirector" else base, "-c", _SILENT_GENERATION], env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                **pl.subprocess_new_group_kwargs(suspended=True))
        # Root first, then each child Job: the order Windows requires to nest them (refusing > generation > silent).
        assert all(pl.assign_pid_to_job(job, generation.pid) for job in jobs) and pl.resume_process(generation.pid)
        lines = queue.Queue()
        _THREAD(target=lambda: lines.put(generation.stdout.readline()), daemon=True).start()
        try:
            report = json.loads(lines.get(timeout=60))
        except (queue.Empty, ValueError):
            pytest.fail("no report from the generation: " + (tmp_path / "generation.log").read_text(errors="replace"))
        for name in ("engine", "before"):
            pid, birth = report[name]
            handles[name] = pl._kernel32.OpenProcess(0x00101001, False, pid)  # SYNCHRONIZE | QUERY_LIMITED | TERMINATE
            assert handles[name] and pl._windows_handle_birth(handles[name]) == birth, f"{name} is not {report}"
        engine, before = handles["engine"], handles["before"]
        assert report["immediate"] & 0x1000, f"not the measured seam: no silent immediate Job ({report})"
        assert report["asked"] & 0x01000000, f"the engine's spawn asked no breakaway from a silent Job ({report})"
        assert not in_job(engine, generation_job) and in_job(engine, refusing), report
        assert in_job(before, generation_job) and in_job(before, refusing), f"no counterfactual: {report}"
        if silent == "silent-job":
            assert not in_job(engine, jobs[2]) and not in_job(before, jobs[2]), "silence left the redirector's Job"
        generation.stdin.close()
        assert generation.wait(30) == 0
        quit_ = reaper.QuitEngineStop()
        for name, value in (("_quit", quit_), ("_agent_proc", generation), ("_agent_job", generation_job),
                            ("_agent_start", None), ("_agent_stopping", None),
                            ("_cleanup_recorded_server_group_for_pid", lambda *a: True)):
            monkeypatch.setattr(launcher, name, value)
        jobs.remove(generation_job)  # the retirement closes it
        assert launcher._retire_agent(generation, "agent_exit") is True and not quit_._gaps
        assert pl._kernel32.WaitForSingleObject(before, 10_000) == 0, "the pre-repair engine outlived its generation"
        assert pl._kernel32.WaitForSingleObject(engine, 0) == 0x102, "the generation's retirement ended the engine"
        assert pl.terminate_job(refusing) == ""
        assert pl._kernel32.WaitForSingleObject(engine, 10_000) == 0, "the refusing Job lost the engine"
    finally:
        for handle in handles.values():
            if handle and pl._kernel32.WaitForSingleObject(handle, 0) == 0x102:
                _winapi.TerminateProcess(handle, 1)
            if handle:
                pl._kernel32.CloseHandle(handle)
        if generation is not None:
            if generation.poll() is None:
                generation.kill()
            generation.wait(30)
            generation.stdout.close()
        for job in jobs:
            pl.close_job(job)


@pytest.fixture
def win32_job(native_guard, monkeypatch):
    """The real ``job_members_running`` over ``platform_layer``'s Job ABI faked on any host, behind ``native_guard``.
    The Job lists ``listed``; its terminate delists every member at once, and a member's process signals on its
    ``signals_after[pid]``-th wait after that terminate (``None``: never). Its accounting counts ``total`` processes
    ever and those listed as active. ``events`` records every call in order."""
    import ctypes

    from ouroboros import platform_layer

    class ProcessIdList(ctypes.Structure):  # the ABI layout (``platform_win32_abi``) on any host
        _fields_ = [("NumberOfAssignedProcesses", ctypes.c_uint32), ("NumberOfProcessIdsInList", ctypes.c_uint32),
                    ("ProcessIdList", ctypes.c_size_t * 1024)]

    class Accounting(ctypes.Structure):  # likewise: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
        _fields_ = [(name, ctypes.c_int64) for name in (
            "TotalUserTime", "TotalKernelTime", "ThisPeriodTotalUserTime", "ThisPeriodTotalKernelTime")] + [
            (name, ctypes.c_uint32) for name in (
                "TotalPageFaultCount", "TotalProcesses", "ActiveProcesses", "TotalTerminatedProcesses")]

    world = SimpleNamespace(listed=[7], refused={}, unreadable=set(), signals_after={7: 2}, terminated=False,
                            error=0, events=[], total=1)

    def query(job, info_class, buffer, size, returned):
        if info_class == 1:  # JobObjectBasicAccountingInformation
            buffer._obj.TotalProcesses, buffer._obj.ActiveProcesses = world.total, len(world.listed)
            world.events.append(("count", world.total, len(world.listed)))
            return True
        world.events.append(("query", tuple(world.listed)))
        listed = buffer._obj
        listed.NumberOfAssignedProcesses = listed.NumberOfProcessIdsInList = len(world.listed)
        for index, pid in enumerate(world.listed):
            listed.ProcessIdList[index] = pid
        return True

    def open_process(access, inherit, pid):
        world.error = world.refused.get(pid, 0)
        world.events.append(("open", pid, world.error))
        return None if world.error else 1000 + pid

    def in_job(handle, job, member):
        member._obj.value = True
        return handle - 1000 not in world.unreadable  # an unreadable member: IsProcessInJob fails

    def wait(handle, ms):
        pid, left = handle - 1000, world.signals_after.get(handle - 1000)
        if world.terminated and left is not None:
            world.signals_after[pid] = left = left - 1
        world.events.append(("wait", pid, 0 if world.terminated and left is not None and left <= 0 else 0x102))
        return world.events[-1][2]

    def terminate(job):
        world.events.append(("terminate",))
        world.terminated, world.listed = True, []
        return ""

    world.terminate, world.close = terminate, lambda job: world.events.append(("close",)) or ""
    monkeypatch.setattr(platform_layer, "ctypes", SimpleNamespace(
        byref=ctypes.byref, sizeof=ctypes.sizeof, wintypes=SimpleNamespace(BOOL=ctypes.c_int),
        get_last_error=lambda: world.error), raising=False)
    monkeypatch.setattr(platform_layer, "_JOBOBJECT_BASIC_PROCESS_ID_LIST", ProcessIdList, raising=False)
    monkeypatch.setattr(platform_layer, "_JOBOBJECTINFOCLASS_PROCESS_ID_LIST", 3, raising=False)
    monkeypatch.setattr(platform_layer, "_JobAccounting", Accounting, raising=False)
    monkeypatch.setattr(platform_layer, "_kernel32", SimpleNamespace(
        QueryInformationJobObject=query, OpenProcess=open_process, IsProcessInJob=in_job, WaitForSingleObject=wait,
        CloseHandle=lambda handle: world.events.append(("release", handle)) or True), raising=False)
    return world


UNREADABLE_BEFORE_TERMINATE = "a generation Job member was unreadable before its terminate"


@pytest.mark.parametrize("listed,refused,unreadable,gap", [
    ([7, 8], {8: 5}, set(), True),  # OpenProcess: ACCESS_DENIED, beside a held member that exits
    ([7, 8], {}, {8}, True),  # IsProcessInJob unreadable, beside it
    ([8], {8: 5}, set(), True),  # control: the unreadable member alone
    ([7, 8], {8: 87}, set(), False),  # control: 8 is already gone (no such PID), nothing to await
    ([7], {}, set(), False),  # control: every member held, then awaited
], ids=["denied", "membership-unreadable", "only-unreadable", "gone", "held"])
def test_a_member_never_held_stays_unconfirmed_though_every_held_one_exits(win32_job, listed, refused, unreadable,
                                                                           gap):
    """The real retirement over the real read. A member it could not hold before the terminate is no proof of an end:
    once the Job's list is empty and the held member signals, its exit is still unknown, so the capture's gap stays
    disclosed; another member's ``WAIT_TIMEOUT`` in the same read never hides it. Every handle opened is closed
    before the Job."""
    world = win32_job
    world.listed, world.refused, world.unreadable, world.signals_after = list(listed), refused, unreadable, {7: 1}
    quit_ = reaper.QuitEngineStop()
    quit_.windows = True
    quit_.retire("job", terminate=world.terminate, close=world.close)
    events = world.events
    assert quit_._gaps == ([UNREADABLE_BEFORE_TERMINATE] if gap else []), events
    assert {event[1] for event in events[:events.index(("terminate",))] if event[0] == "open"} == set(listed)
    opened = [1000 + event[1] for event in events if event[0] == "open" and not event[2]]
    assert sorted(opened) == sorted(event[1] for event in events if event[0] == "release"), "every handle closed"
    assert events.count(("close",)) == 1 and events[-1] == ("close",)
    if 7 in listed:
        assert events.index(("wait", 7, 0)) < events.index(("release", 1007)), "the held member was awaited"


@pytest.mark.parametrize("born_late", [False, True], ids=["control", "born-after-the-census"])
def test_a_process_born_after_the_first_census_and_delisted_unseen_leaves_the_drain_unconfirmed(
        win32_job, monkeypatch, caplog, born_late):
    """The real retirement over the real reads (``job_members_running``, ``job_process_counts``) of a faked ABI. A
    process born into the Job after its first census and delisted before the next read is on no list the drain
    reads, so the held member's signal alone would prove the Job empty and hand its name on. The Job's own
    accounting, read before that census and again after the drain, counts its birth: the drain stays unconfirmed, a
    gap Quit discloses, and the next start is not told this generation ended. The control, without that birth, is
    proven and handed on."""
    from ouroboros import platform_process_target
    from ouroboros.platform_process_target import ENDED_JOBS_ENV, SERVER_JOB_ENV

    world = win32_job
    world.signals_after = {7: 1}
    terminate = world.terminate

    def racing(job):
        if born_late:
            world.total += 1  # a member forked it after the census; the terminate ends it before any later read
        return terminate(job)

    monkeypatch.setattr(reaper._pl, "job_process_counts", platform_process_target.job_process_counts)
    quit_ = reaper.QuitEngineStop()
    quit_.windows, quit_.CONFIRM_SEC = True, 1.0
    named = quit_.server_env()[SERVER_JOB_ENV]
    with caplog.at_level(logging.WARNING, logger=reaper.__name__):
        proven = quit_.retire("job", terminate=racing, close=world.close)
    counts = [event for event in world.events if event[0] == "count"]
    assert world.events[0] == ("count", 1, 1), "read before the first census and terminate"
    assert counts == [("count", 1, 1), ("count", 1 + born_late, 0)]
    assert {event[1] for event in world.events if event[0] == "open"} == {7}, "the late birth was on no list"
    assert ("wait", 7, 0) in world.events and proven is not born_late, "the held member signalled either way"
    assert quit_._gaps == (["a process joined the generation Job after its first census"] if born_late else [])
    assert ("joined the generation Job" in caplog.text) is born_late
    assert quit_.server_env()[ENDED_JOBS_ENV].split() == ([] if born_late else [named])


def test_retirement_reuses_the_forced_stops_census_when_the_next_list_read_fails(win32_job, monkeypatch):
    from ouroboros.platform_process_target import ENDED_JOBS_ENV, SERVER_JOB_ENV, job_process_counts

    world, refused = win32_job, []
    kernel = reaper._pl._kernel32
    query = kernel.QueryInformationJobObject

    def query_once_refused(job, info_class, *args):
        if world.terminated and info_class == 3 and not refused:
            refused.append(job)
            world.events.append(("unread",))
            return False
        return query(job, info_class, *args)

    monkeypatch.setattr(kernel, "QueryInformationJobObject", query_once_refused)
    monkeypatch.setattr(reaper._pl, "job_process_counts", job_process_counts)
    quit_ = reaper.QuitEngineStop()
    quit_.windows = True
    named = quit_.server_env()[SERVER_JOB_ENV]
    quit_.force("job", terminate=world.terminate)
    assert quit_.retire("job", terminate=world.terminate, close=world.close)
    assert refused == ["job"] and quit_._gaps == []
    assert world.events == [
        ("count", 1, 1), ("query", (7,)), ("open", 7, 0), ("wait", 7, 0x102),
        ("terminate",), ("terminate",), ("unread",), ("query", ()), ("wait", 7, 0x102),
        ("query", ()), ("wait", 7, 0), ("count", 1, 0), ("release", 1007), ("close",),
    ]
    assert quit_.server_env()[ENDED_JOBS_ENV].split() == [named]


class _Lingering:
    """A Windows server whose quit line's grace expires; it ends once its Job is terminated."""

    pid = 4242

    def __init__(self, world, code):
        self.world, self.code, self.returncode, self.waits = world, code, None, 0
        self.stdin, self.during_grace = io.BytesIO(), None

    def wait(self, timeout=None):
        self.waits += 1
        if self.waits == 1 and self.during_grace is not None:
            self.during_grace()
        if self.waits == 1 or not self.world.terminated:
            raise subprocess.TimeoutExpired("server", timeout)
        self.returncode = self.code
        return self.code

    def poll(self):
        return self.returncode


@pytest.mark.parametrize("ending", ["signals later", "never signals", "panic exit", "retired meanwhile"])
def test_a_forced_stop_holds_its_generations_members_before_its_first_terminate(win32_job, stops, monkeypatch,
                                                                                caplog, ending):
    """The real ``stop_agent`` past its grace on Windows. Its forced terminate is the generation's first: a member it
    delists before any read was held is awaited all the same, by this stop's retirement or, when the lifecycle
    retired the generation first, by that one; a member that never signals stays a gap the Quit discloses. Panic's
    exit releases the held handle without waiting, and a retired generation's closed Job gets no later call."""
    import launcher

    world = win32_job
    world.signals_after = {7: None if ending == "never signals" else 2}
    quit_ = reaper.QuitEngineStop()
    quit_.windows, quit_.CONFIRM_SEC = True, 0.3
    server = _Lingering(world, launcher.PANIC_EXIT_CODE if ending == "panic exit" else 1)
    for name, value in (("IS_WINDOWS", True), ("_quit", quit_), ("_agent_proc", server), ("_agent_job", "job"),
                        ("_agent_start", None), ("_agent_stopping", None), ("terminate_job", world.terminate),
                        ("close_job", world.close), ("_cleanup_recorded_server_group_for_pid", lambda *a: True)):
        monkeypatch.setattr(launcher, name, value)
    if ending == "retired meanwhile":  # the lifecycle's retirement takes the publication lock during the grace
        server.during_grace = lambda: launcher._retire_agent(server, "agent_exit")
    assert launcher.stop_agent() is True and server.stdin.closed
    events = world.events
    assert ("open", 7, 0) in events[:events.index(("terminate",))], f"held before the first terminate: {events}"
    assert events.count(("release", 1007)) == 1 and events.count(("close",)) == 1 and events[-1] == ("close",), events
    assert launcher._agent_proc is None and launcher._agent_job is None
    if ending == "panic exit":
        assert [event[0] for event in events].count("query") == 1, "Panic's retirement never waits on its Job"
    elif ending != "never signals":
        assert events.index(("wait", 7, 0)) < events.index(("release", 1007)), "awaited before its release"
    if ending == "retired meanwhile":
        assert events.count(("terminate",)) == 1, "no call on the Job its retirement closed"
    if ending != "never signals":
        assert quit_._gaps == [], events
        return
    assert quit_._gaps == ["a generation Job member did not confirm its exit"], events
    quit_.requested.set()
    with caplog.at_level(logging.INFO, logger=reaper.__name__):
        assert quit_.stop_engine(server_stopped=True) == "stopped"
    assert quit_.disclosed == quit_._gaps and "starters UNCONFIRMED" in caplog.text


def _headless(monkeypatch, *, signal_first):
    import launcher

    events, quit_ = [], reaper.QuitEngineStop()
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: events.append("engine stop") or "stopped")
    for name, value in (("_quit", quit_), ("_shutdown_event", threading.Event()), ("_external_ui", True),
                        ("_external_host_update", None), ("stop_agent", lambda: events.append("stop agent") or True),
                        ("_kill_orphaned_children", lambda reason: events.append(reason))):
        monkeypatch.setattr(launcher, name, value)
    lifecycle = threading.Thread(target=lambda: None)
    lifecycle.start()
    lifecycle.join()
    if signal_first:
        launcher._headless_signal_handler(15, None)
    with pytest.raises(SystemExit) as exited:
        launcher._run_headless_main("http://127.0.0.1:1", 1, lifecycle)
    return events, exited.value.code


def test_a_headless_signal_is_a_quit_that_ends_the_engine_after_its_server(monkeypatch, capsys):
    events, code = _headless(monkeypatch, signal_first=True)
    assert code == 0 and events == ["stop agent", "headless_shutdown", "engine stop"]


def test_a_crash_fuse_exit_keeps_the_engine(monkeypatch, capsys):
    events, code = _headless(monkeypatch, signal_first=False)
    assert code == 1 and events == ["stop agent", "crash_fuse"]


@pytest.fixture
def headless_main(native_guard, monkeypatch, tmp_path):
    """The real ``main(["--no-ui"])``: real signal registration, real ``stop_agent`` and record cleanup."""
    import launcher
    from ouroboros import platform_layer

    handlers, stopped = {}, []

    class Registry:
        """``platform_layer``'s own ``signal`` name: registrations are recorded, pytest's handlers untouched."""

        def signal(self, signum, handler):
            handlers[signum] = handler

        def __getattr__(self, name):
            return getattr(signal, name)

    monkeypatch.setattr(platform_layer, "signal", Registry())
    monkeypatch.setattr(atexit, "register", lambda *a: None)
    monkeypatch.setattr(claudexor_daemon, "_MANAGER", None)
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: stopped.append(self) or "stopped")
    monkeypatch.setattr(launcher.threading, "Thread", lambda **kw: SimpleNamespace(
        start=lambda: None, join=lambda **kw: None, is_alive=lambda: False))
    for name in ("_headless", "_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv",
                 "_launch_intent", "_runtime_venv", "EMBEDDED_PYTHON"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    for name, value in {
        "DATA_DIR": tmp_path, "_quit": reaper.QuitEngineStop(0.1), "_shutdown_event": threading.Event(),
        "_agent_proc": None, "_agent_job": None, "_agent_start": None, "_agent_stopping": None,
        "LAUNCHER_STOP_GRACE_SEC": 0.2, "_server_process_record_path": lambda: tmp_path / "server_process.json",
        "acquire_pid_lock": lambda: True, "automatic_launch_allowed": lambda *a: True,
        "remember_loaded_checkout": lambda *a, **kw: "", "check_git": lambda: True, "bootstrap_repo": lambda: True,
        "launcher_sources_changed": lambda *a, **kw: False, "_prepare_first_run_settings": lambda: ({}, False),
        "_requested_server_port": lambda: 0,
    }.items():
        monkeypatch.setattr(launcher, name, value)

    def accept():
        """The OS delivers the signal: only the registered handler runs, as in the signal frame."""
        handlers[signal.SIGINT if sys.platform == "win32" else signal.SIGTERM](signal.SIGTERM, None)

    return SimpleNamespace(launcher=launcher, handlers=handlers, stopped=stopped, accept=accept)


@pytest.mark.parametrize("starting", [False, True])
def test_real_main_routes_an_early_accepted_signal_to_one_cooperative_stop(headless_main, monkeypatch, caplog,
                                                                          starting):
    """proc=None ends the engine with nothing observed unconfirmed; a start still inside Popen past the grace
    does too, once, but the disclosure says its server's exit is unconfirmed: that start may still publish."""
    launcher = headless_main.launcher

    def awaited(port, abort_event, lifecycle_thread):
        if starting:
            launcher._agent_start = launcher._SPAWNING
        headless_main.accept()
        assert abort_event.is_set() and launcher._quit.requested.is_set()
        return False, port

    monkeypatch.setattr(launcher, "_await_server_ready", awaited)
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as exited:
        launcher.main(["--no-ui"])
    assert exited.value.code == 0 and len(headless_main.stopped) == 1
    assert bool(set(launcher._quit.disclosed) - {reaper.POSIX_STARTERS}) is starting
    assert ("starters unconfirmed" in caplog.text) is starting
    assert claudexor_daemon._MANAGER is None


def test_real_main_never_reclassifies_an_interrupt_before_its_handler_as_quit(headless_main, monkeypatch):
    launcher = headless_main.launcher

    def interrupted():
        raise KeyboardInterrupt  # SIGINT's default disposition before the headless handler exists

    monkeypatch.setattr(launcher, "bootstrap_repo", interrupted)
    with pytest.raises(KeyboardInterrupt):
        launcher.main(["--no-ui"])
    assert headless_main.handlers == {} and headless_main.stopped == []
    assert not launcher._quit.requested.is_set()


def test_real_main_ends_the_engine_for_a_signal_accepted_during_a_startup_failure(headless_main, monkeypatch,
                                                                                 capsys):
    """The server never became ready and the signal arrives after main's shutdown check: still one stop."""
    launcher = headless_main.launcher
    monkeypatch.setattr(launcher, "_await_server_ready", lambda port, abort_event, lifecycle_thread: (False, port))
    monkeypatch.setattr(launcher, "stop_agent", lambda: (headless_main.accept(), True)[1])
    with pytest.raises(SystemExit) as exited:
        launcher.main(["--no-ui"])
    assert exited.value.code == 1 and len(headless_main.stopped) == 1


def test_real_main_yields_to_a_panic_exit_that_began_during_its_startup_stop(headless_main, monkeypatch):
    """#5015 r4 F1(b) (Neon 1, Opus R4-3): a signal's Quit during startup stops the server, which a door's Panic ended
    first (exit 99): the lifecycle's Panic exit owns the process. ``main`` runs no record cleanup, engine stop or
    ``sys.exit`` over it; it waits, bounded, then ends the process itself."""
    launcher, steps = headless_main.launcher, []

    def awaited(port, abort_event, lifecycle_thread):
        headless_main.accept()
        return False, port

    def stop_agent():
        steps.append("stop agent")
        launcher._panic_exiting.set()  # what that generation's retirement sets inside this stop
        return True

    class Ended(BaseException):
        pass

    def leave(code):
        steps.append(("exit", code))
        raise Ended

    monkeypatch.setattr(launcher, "_await_server_ready", awaited)
    monkeypatch.setattr(launcher, "stop_agent", stop_agent)
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process", lambda reason: steps.append(reason) or [])
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: launcher._panic_exiting.is_set() and steps.append(
        ("wait", seconds)))
    monkeypatch.setattr(launcher.os, "_exit", leave)
    with pytest.raises(Ended):
        launcher.main(["--no-ui"])
    assert [step if isinstance(step, str) else step[0] for step in steps] == ["stop agent", "wait", "exit"]
    assert steps[-1] == ("exit", 0) and headless_main.stopped == []


def test_real_main_startup_failure_without_quit_keeps_the_engine(headless_main, monkeypatch, capsys):
    launcher = headless_main.launcher
    monkeypatch.setattr(launcher, "_await_server_ready", lambda port, abort_event, lifecycle_thread: (False, port))
    with pytest.raises(SystemExit) as exited:
        launcher.main(["--no-ui"])
    assert exited.value.code == 1 and headless_main.stopped == []


class _Captured(Exception):
    pass


@pytest.fixture
def close_body(native_guard, monkeypatch, tmp_path, request):
    """main()'s real desktop close body, captured at its server wait, with no native effects."""
    import launcher
    from ouroboros import launcher_background as background

    events, owners = [], []
    monkeypatch.setattr(background, "indicator_class", lambda: None)
    monkeypatch.setattr(background.Background, "listen", lambda *a: None)
    monkeypatch.setattr("ouroboros.launcher_bootstrap.stop_bootstrap_commands", lambda **kw: [])
    monkeypatch.setattr(atexit, "register", lambda *a: None)
    monkeypatch.setattr(atexit, "unregister", lambda *a: None)
    monkeypatch.setitem(sys.modules, "webview", ModuleType("webview"))
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: events.append("engine stop") or "stopped")
    monkeypatch.setattr(launcher.threading, "Thread", lambda **kw: SimpleNamespace(
        start=lambda: None, join=lambda **kw: None, is_alive=lambda: False))

    def owner(*args, **kwargs):
        owners.append(background.Background(*args, **kwargs))
        return owners[-1]

    def captured(*args):
        raise _Captured

    for name in ("_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv", "_launch_intent",
                 "_runtime_venv", "EMBEDDED_PYTHON", "_webview_window"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    for name, value in {
        "IS_WINDOWS": False, "IS_MACOS": False, "_headless": False, "_quit": reaper.QuitEngineStop(),
        "_shutdown_event": threading.Event(), "DATA_DIR": tmp_path, "Background": owner,
        "_agent_proc": None, "_agent_job": None, "_agent_start": None, "_agent_stopping": None,
        "_detect_headless": lambda: None, "acquire_pid_lock": lambda: True,
        "release_pid_lock": lambda: events.append("release lock"), "automatic_launch_allowed": lambda *a: True,
        "stop_tray_before_exit": lambda release, **kw: release(), "remember_loaded_checkout": lambda *a, **kw: "",
        "check_git": lambda: True, "bootstrap_repo": lambda: True, "launcher_sources_changed": lambda *a, **kw: False,
        "_prepare_first_run_settings": lambda: ({}, False), "_requested_server_port": lambda: 0,
        "_await_server_ready": captured, "stop_agent": lambda: events.append("stop agent") or True,
    }.items():
        monkeypatch.setattr(launcher, name, value)
    if not getattr(request, "param", False):
        monkeypatch.setattr(launcher, "_kill_orphaned_children", lambda: events.append("reap orphans"))
    with pytest.raises(_Captured):
        launcher.main([])
    monkeypatch.setattr(launcher.threading, "Thread", _THREAD)  # the closer thread exit_launcher starts
    monkeypatch.setattr(launcher, "_webview_window", object())  # the main window exists: the ordinary close
    monkeypatch.setattr(background.os, "_exit", lambda code: events.append(("exit", code)))
    yield owners[0], events
    for thread in threading.enumerate():  # a closer still running must meet the fake exit, never the real one
        if thread.name == "ouroboros-quit":
            thread.join(timeout=10)
            if thread.is_alive():
                owners[0].panic.set()  # an accepted Panic owns the exit: the body never reaches os._exit
            assert not thread.is_alive(), "the close body never ended"


def _closed(events):
    deadline = time.monotonic() + 5
    while ("exit", 0) not in events:
        assert time.monotonic() < deadline, events
        time.sleep(0.01)
    return events


def test_the_desktop_close_body_ends_the_engine_after_starters_and_before_the_lock(close_body):
    background, events = close_body
    background.exit_launcher()  # a window close, the indicator's Quit, Cmd+Q or sign-out
    assert _closed(events) == ["stop agent", "reap orphans", "engine stop", "release lock", ("exit", 0)]


@pytest.mark.parametrize("close_body", [True], indirect=True)
@pytest.mark.parametrize(("door", "keep", "engine", "reason"), [
    pytest.param("close", "true", [], "stopped_window_close", id="stopped-kept"),
    pytest.param("close", "", ["engine stop"], "stopped_window_close", id="stopped-close"),
    pytest.param("quit", "true", ["engine stop"], "stopped_window_close", id="stopped-quit"),
    pytest.param("quit", "true", ["engine stop"], "renderer_recovery_close", id="retry-explicit-quit"),
])
def test_stopped_window_teardown_signals_only_proven_companions(close_body, tmp_path, monkeypatch, door, keep,
                                                              engine, reason):
    import launcher
    from ouroboros import launcher_background, platform_layer, process_custody
    from ouroboros.launcher_startup_failure import CrashFuse

    background, events = close_body
    if reason == "renderer_recovery_close":
        assert not background.stopped  # the server may still retry: its fuse did not trip
        background.renderer.failed = True
    else:
        background.stopped = CrashFuse.status
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    # Both the recorded PID and the old listening port may now belong to someone else.
    # Only the match on a pinned recipient authorizes a stop request, never its listed port.
    companions = {name: {"pid": pid, "skill_name": "skill", "name": name, "ports": [8123 + pid]}
                  for name, pid in [("own", 41), ("other", 42)]}
    (state / "extension_companions.json").write_text(json.dumps(companions))
    rows = {(pid, f"companion:skill:{name}"): {"pid": pid}
            for name, pid in [("own", 41), ("other", 42)]}
    target = object()
    monkeypatch.setattr(launcher, "_data_root", lambda: tmp_path)
    monkeypatch.setattr(launcher_background, "keep_running_choice", lambda: keep)
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process",
                        lambda reason, *, bounded: events.append((reason, bounded)) or [])
    child = SimpleNamespace(pid=67, kill=lambda: events.append("captured child stop"))
    monkeypatch.setattr("multiprocessing.active_children", lambda: [child])
    monkeypatch.setattr(process_custody, "_limited_ledger_rows", lambda root: rows)
    monkeypatch.setattr(process_custody, "process_fingerprint_matches",
                        lambda row, *, require_measured: require_measured and row["pid"] == 41)
    monkeypatch.setattr(process_custody, "pid_is_alive", lambda _pid: True)
    monkeypatch.setattr(platform_layer, "capture_process_stop_target", lambda pid: (events.append(("pin", pid)), target)[1])
    monkeypatch.setattr(platform_layer, "request_process_tree_kill",
                        lambda pin: events.append(("request", pin)) or {"requested": True})
    # native_guard rejects raw PID/port kills, even if the finalizer catches its error.
    if door == "close":
        assert background.window_closed() is False
    else:
        background.request_quit()
    assert _closed(events) == ["stop agent", (reason, True), ("pin", 41), ("request", target), "captured child stop",
                               *engine, "release lock", ("exit", 0)]


@pytest.mark.parametrize("stopped", [False, True])
def test_panic_during_the_server_stop_owns_the_exit_without_an_engine_quit(close_body, monkeypatch, stopped):
    """An owner's Quit marked, then Panic accepted while ``stop_agent`` runs: Panic owns persistence and the exit,
    so the body starts no engine Quit, never releases the PID lock and never exits 0 over it."""
    import launcher

    background, events = close_body
    if stopped:
        background.stopped = launcher.CrashFuse.status
    monkeypatch.setattr(launcher, "stop_agent", lambda: background.panic.set() or events.append("stop agent"))
    background.owner_exit.set()  # what exit_launcher(owner=True) marks before it starts this body
    background._close()
    assert launcher._quit.requested.is_set() and events == ["stop agent"]


class _Parked(BaseException):
    """The bounded wait ``yield_to_panic_exit`` takes before its own exit; here it ends the close body."""


@pytest.mark.parametrize("window,moment", [(True, "server stop"), (False, "server stop"), (True, "orphan cleanup")])
def test_a_panic_exit_that_began_during_the_close_owns_the_process(close_body, monkeypatch, window, moment):
    """#5015 r4 F1(b) (Carbon R4-1, Opus R4-2, Neon 1): an owner's Quit runs the close body; a door's Panic ends the
    server meanwhile (exit 99) and the lifecycle's Panic exit owns the process (``_panic_exiting``; this launcher's own
    ``background.panic`` stays clear). With the main window or still in startup, during the server stop or the
    orphan cleanup after it, the close starts no further teardown, engine stop, lock release or exit beside that
    exit: it only waits for it, bounded."""
    import launcher

    background, events = close_body

    def stop_agent():
        events.append("stop agent")
        if moment == "server stop":
            launcher._panic_exiting.set()  # what that generation's retirement sets inside this stop
        return True

    def orphans():
        events.append("reap orphans")
        if moment == "orphan cleanup":
            launcher._panic_exiting.set()

    def wait(seconds):
        events.append(("wait", seconds))
        raise _Parked

    monkeypatch.setattr(launcher, "stop_agent", stop_agent)
    monkeypatch.setattr(launcher, "_kill_orphaned_children", orphans)
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process", lambda reason: events.append(reason) or [])
    monkeypatch.setattr(launcher.time, "sleep", wait)
    if not window:
        monkeypatch.setattr(launcher, "_webview_window", None)
        monkeypatch.setattr(launcher, "_agent_proc", SimpleNamespace(pid=4242))  # published: the startup close stops it
        monkeypatch.setattr(sys.modules["webview"], "windows", [], raising=False)
    background.owner_exit.set()  # an owner's Quit: an ordinary teardown would stop the engine
    with pytest.raises(_Parked):
        background._close()
    assert [step if isinstance(step, str) else step[0] for step in events] == (
        ["stop agent", "wait"] if moment == "server stop" else ["stop agent", "reap orphans", "wait"])


def test_panic_during_the_startup_closes_server_stop_owns_the_exit_without_an_engine_quit(close_body, monkeypatch):
    """#5015 r4 F1(b): as ``test_panic_during_the_server_stop_owns_the_exit_without_an_engine_quit``, in startup: this
    launcher's own Panic accepted while the startup close stops the published server. The close returns to it: no
    record cleanup, engine stop or setup end over its non-daemon Panic owner."""
    import launcher

    background, events = close_body
    monkeypatch.setattr(launcher, "stop_agent", lambda: background.panic.set() or events.append("stop agent") or True)
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process", lambda reason: events.append(reason) or [])
    monkeypatch.setattr(launcher, "_webview_window", None)
    monkeypatch.setattr(launcher, "_agent_proc", SimpleNamespace(pid=4242))
    monkeypatch.setattr(sys.modules["webview"], "windows", [], raising=False)
    monkeypatch.setattr(background, "end_setup", lambda *a: events.append("end setup"))
    background.owner_exit.set()
    background._close()
    assert launcher._quit.requested.is_set() and events == ["stop agent"]


def test_a_pre_main_window_never_decides_over_a_panic_exit(close_body, monkeypatch):
    """#5015 r4 F1(b): a setup or startup-failure window whose close ended its loop decides Quit's engine stop in
    ``ended_before_main``, on the main thread. Under the lifecycle's Panic exit it decides nothing and returns
    nothing that would end that exit's daemon thread: it waits for it, bounded."""
    import launcher

    background, events = close_body
    launcher._panic_exiting.set()
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: events.append(("wait", seconds)) or (
        _ for _ in ()).throw(_Parked()))
    with pytest.raises(_Parked):
        background.ended_before_main(lambda: events.append("decided"))
    assert [step[0] for step in events] == ["wait"]


@pytest.mark.parametrize("owner", ["this launcher's Panic", "the lifecycle's Panic exit"])
def test_a_startup_close_with_no_server_to_stop_still_looks_for_panic_before_the_engine(close_body, monkeypatch,
                                                                                       owner):
    """#5015 r5 Neon N5-2(1): a startup close with no published server (none yet, or its generation already retired)
    stops nothing, yet looks once more before Quit's engine stop: a Panic that took the exit right after its first
    look (this launcher's own press, or the lifecycle's Panic exit for a server that ended with 99) owns it, so the
    close starts no engine stop or setup end over it: it returns to the press's owner, or waits for that exit."""
    import launcher

    background, events = close_body
    looks, look = [], background.panic_owns_exit

    def first_look_then_panic():
        owns = look()
        looks.append(owns)
        if len(looks) == 1:  # the Panic lands right after the body's first look
            (background.panic if owner == "this launcher's Panic" else launcher._panic_exiting).set()
        return owns

    def wait(seconds):
        events.append(("wait", seconds))
        raise _Parked

    monkeypatch.setattr(background, "panic_owns_exit", first_look_then_panic)
    monkeypatch.setattr(launcher, "_webview_window", None)  # startup: _agent_proc and _agent_start stay None
    monkeypatch.setattr(sys.modules["webview"], "windows", [], raising=False)
    monkeypatch.setattr(background, "end_setup", lambda *a: events.append("end setup"))
    monkeypatch.setattr(launcher.time, "sleep", wait)
    background.owner_exit.set()  # an owner's Quit: an ordinary startup close would stop the engine
    parked = False
    try:
        background._close()
    except _Parked:
        parked = True
    local = owner == "this launcher's Panic"
    assert [step if isinstance(step, str) else step[0] for step in events] == ([] if local else ["wait"])
    assert looks == ([False, True] if local else [False]) and parked is not local


@pytest.mark.parametrize("owner", ["this launcher's Panic", "the lifecycle's Panic exit"])
def test_a_startup_failure_shows_no_window_beside_a_panic_that_took_the_exit(close_body, monkeypatch, owner):
    """#5015 r5 Neon N5-2(2): the server never became ready, and while main stops it (or joins the lifecycle thread)
    a Panic takes the exit: this launcher's own press, or the lifecycle's Panic exit for a server that ended with 99.
    main paints no Startup Failed window and runs no window loop or Quit decision beside it: it returns to the press's
    owner, or waits for that exit, bounded."""
    import launcher

    _first, events = close_body
    owners, real = [], launcher.Background

    def stop_agent():
        events.append("stop agent")
        (owners[-1].panic if owner == "this launcher's Panic" else launcher._panic_exiting).set()
        return True

    def wait(seconds):
        events.append(("wait", seconds))
        raise _Parked

    monkeypatch.setattr(launcher.threading, "Thread", lambda **kw: SimpleNamespace(
        start=lambda: None, join=lambda **kw: None, is_alive=lambda: False))
    for name, value in (("_await_server_ready", lambda *a: (False, 1)), ("stop_agent", stop_agent),
                        ("paint_room", lambda window: events.append("paint")),
                        ("Background", lambda *a, **kw: owners.append(real(*a, **kw)) or owners[-1])):
        monkeypatch.setattr(launcher, name, value)
    monkeypatch.setattr(sys.modules["webview"], "create_window",
                        lambda title, **kw: events.append(("window", title)) or SimpleNamespace(), raising=False)
    monkeypatch.setattr(sys.modules["webview"], "start", lambda **kw: events.append("window loop"), raising=False)
    monkeypatch.setattr(launcher.time, "sleep", wait)
    if owner == "this launcher's Panic":
        assert launcher.main([]) is None
        assert events == ["stop agent"]
    else:
        with pytest.raises(_Parked):
            launcher.main([])
        assert [step if isinstance(step, str) else step[0] for step in events] == ["stop agent", "wait"]


class _Stuck(BaseException):
    """A Settings read on a stuck volume: it never returns."""


def _stuck_settings(events):
    def of(*_args, **_kwargs):
        events.append("settings read")
        raise _Stuck

    return of


def test_a_startup_failure_yields_to_the_panic_exit_before_it_reads_settings(close_body, monkeypatch):
    """#5015 r5b X4: the server never became ready and, while main stopped it, the lifecycle's Panic exit took the
    exit. main waits for that exit (bounded) before the Startup Failed page reads Settings: a read stuck on its volume
    would keep main from that bound."""
    import launcher

    _first, events = close_body

    def stop_agent():
        events.append("stop agent")
        launcher._panic_exiting.set()
        return True

    def wait(seconds):
        events.append(("wait", seconds))
        raise _Parked

    monkeypatch.setattr(launcher.threading, "Thread", lambda **kw: SimpleNamespace(
        start=lambda: None, join=lambda **kw: None, is_alive=lambda: False))
    monkeypatch.setattr(launcher, "_await_server_ready", lambda *a: (False, 1))
    monkeypatch.setattr(launcher, "stop_agent", stop_agent)
    monkeypatch.setattr(launcher.StartupFailure, "of", _stuck_settings(events))
    monkeypatch.setattr(launcher.time, "sleep", wait)
    with pytest.raises(_Parked):
        launcher.main([])
    assert events == ["stop agent", ("wait", reaper.PANIC_EXIT_WAIT_SEC)]


def test_a_headless_startup_failure_yields_to_the_panic_exit_before_it_reads_settings(headless_main, monkeypatch):
    """#5015 r5b X4, headless: the same order with no window; nothing reads Settings ahead of the bounded wait."""
    launcher, steps = headless_main.launcher, []

    def stop_agent():
        steps.append("stop agent")
        launcher._panic_exiting.set()
        return True

    def wait(seconds):
        steps.append(("wait", seconds))
        raise _Parked

    monkeypatch.setattr(launcher, "_await_server_ready", lambda port, abort_event, lifecycle_thread: (False, port))
    monkeypatch.setattr(launcher, "stop_agent", stop_agent)
    monkeypatch.setattr(launcher.StartupFailure, "of", _stuck_settings(steps))
    monkeypatch.setattr(launcher.time, "sleep", wait)
    with pytest.raises(_Parked):
        launcher.main(["--no-ui"])
    assert steps == ["stop agent", ("wait", reaper.PANIC_EXIT_WAIT_SEC)]


def test_a_lost_window_or_indicator_exits_without_an_engine_quit(close_body):
    """``exit_launcher(owner=False)``: the indicator went away or the window could not be shown again."""
    background, events = close_body
    background.exit_launcher(owner=False)
    assert _closed(events) == ["stop agent", "reap orphans", "release lock", ("exit", 0)]


@pytest.mark.parametrize("first,second,stops", [
    ("lost", "owner", True),  # an owner's Quit arriving while a lost UI's exit is still stopping the server
    ("owner", "lost", True),  # a later UI loss never withdraws an owner's Quit
    ("lost", "lost", False),
])
def test_an_owner_quit_during_an_involuntary_exit_still_ends_the_engine(close_body, monkeypatch, first, second,
                                                                        stops):
    import launcher

    background, events = close_body
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(launcher, "stop_agent", lambda: (entered.set(), release.wait(5), events.append("stop agent"))
                        and True)
    background.exit_launcher(owner=first == "owner")
    assert entered.wait(5)
    if second == "owner":
        background.request_quit()  # the indicator's Quit, Cmd+Q: the body already runs, so it only marks it
    else:
        assert background.exit_launcher(owner=False) is False
    release.set()
    assert ("engine stop" in _closed(events)) is stops


def _quit_after_its_decision(monkeypatch, launcher, background, events):
    """The owner's Quit (the indicator's, Cmd+Q) lands just after the body decided Quit's engine stop: none."""
    decide = launcher._quit.stop_engine

    def decided(**kwargs):
        events.append(decide(**kwargs))
        if events.count("not_requested") == 1 and events[-1] == "not_requested":
            background.request_quit()  # the body still runs: this only marks it
        return events[-1]

    monkeypatch.setattr(launcher._quit, "stop_engine", decided)


def test_a_server_stop_left_unconfirmed_stays_disclosed_when_a_late_quit_decides_again(stops):
    quit_ = reaper.QuitEngineStop()
    quit_.windows = True
    assert quit_.stop_engine(server_stopped=False) == "not_requested"  # the involuntary exit's own decision
    quit_.requested.set()
    assert quit_.stop_engine(server_stopped=True) == "stopped" and len(stops) == 1
    assert quit_.disclosed == [reaper.SERVER_GAP], "the earlier unconfirmed server exit is not forgotten"


def test_an_owner_quit_after_an_involuntary_exits_decision_still_ends_the_engine_before_the_lock(close_body,
                                                                                               monkeypatch):
    """Mark and admission share the closer lock, so ``leave`` decides again before its exit: never a lost Quit."""
    import launcher

    background, events = close_body
    _quit_after_its_decision(monkeypatch, launcher, background, events)
    background.exit_launcher(owner=False)  # a lost indicator or a failed hide: no Quit yet
    assert _closed(events) == ["stop agent", "reap orphans", "not_requested", "engine stop", "stopped",
                               "release lock", ("exit", 0)]


def _tray_stop_runs(monkeypatch, background, events, during):
    """The icon's removal, the I/O between the body's last Quit check and its PID lock: ``during`` runs inside it."""
    from ouroboros import launcher_background

    monkeypatch.setattr(launcher_background, "_active", SimpleNamespace(
        stop=lambda wait: (events.append(("tray stop", wait)), events.count(("tray stop", wait)) == 1 and during())))


def test_an_owner_quit_while_the_icon_is_removed_still_ends_the_engine_before_the_lock(close_body, monkeypatch):
    """A lost indicator's exit: Cmd+Q or the window's close lands while the icon is being removed."""
    import launcher

    background, events = close_body
    decide = launcher._quit.stop_engine
    monkeypatch.setattr(launcher._quit, "stop_engine", lambda **kw: events.append(decide(**kw)) or events[-1])
    _tray_stop_runs(monkeypatch, background, events, background.request_quit)
    background.exit_launcher(owner=False)
    assert _closed(events) == ["stop agent", "reap orphans", "not_requested", ("tray stop", 0.5), "engine stop",
                               "stopped", "release lock", ("exit", 0)]


def test_an_owner_quit_during_an_involuntary_exits_decision_is_decided_while_the_icon_stays(close_body, monkeypatch):
    import launcher

    background, events = close_body
    _quit_after_its_decision(monkeypatch, launcher, background, events)
    _tray_stop_runs(monkeypatch, background, events, lambda: None)
    background.exit_launcher(owner=False)
    assert _closed(events) == ["stop agent", "reap orphans", "not_requested", "engine stop", "stopped",
                               ("tray stop", 0.5), "release lock", ("exit", 0)]


def test_a_panic_accepted_after_an_involuntary_exits_decision_leaves_the_owed_quit_undecided(close_body, monkeypatch):
    """A lost indicator's exit decided ``not_requested``; then the owner's Quit is marked and a Panic accepted before
    ``leave`` looks again. That owed decision would stop the engine, but Panic owns persistence and the exit: one
    decision, no engine stop, no exit(0). Negative control (evidence): with ``leave``'s ``while not
    self.panic_owns_exit()`` as ``while True`` this case decides again and stops the engine, and every other case
    here still passes."""
    import launcher
    from ouroboros import server_control
    from ouroboros.config import PANIC_EXIT_CODE

    background, events = close_body
    decide, panics = launcher._quit.stop_engine, []
    monkeypatch.setattr(server_control, "execute_panic_stop", lambda *a, **kw: panics.append(kw["panic_exit_code"]))
    monkeypatch.setattr("ouroboros.panic_source.record_source", lambda *a, **kw: None)

    def decided(**kwargs):
        events.append(decide(**kwargs))
        if events.count("not_requested") == 1 and events[-1] == "not_requested":
            background.request_quit()  # the body still runs: this only marks the owner's Quit, owed a decision
            background.request_panic()  # accepted before that decision is taken
        return events[-1]

    monkeypatch.setattr(launcher._quit, "stop_engine", decided)
    background.exit_launcher(owner=False)  # a lost indicator or a failed hide: no Quit yet
    deadline = time.monotonic() + 5
    while panics != [PANIC_EXIT_CODE]:  # the non-daemon Panic owner's stop
        assert time.monotonic() < deadline, (events, panics)
        time.sleep(0.01)
    for thread in threading.enumerate():
        if thread.name in ("ouroboros-quit", "ouroboros-indicator-panic"):
            thread.join(timeout=5)
    assert launcher._quit.requested.is_set(), "the owner's Quit was marked: a second decision would stop the engine"
    assert events == ["stop agent", "reap orphans", "not_requested", "release lock"], "one decision, no exit(0)"


def test_the_icon_and_its_panic_stay_through_a_quits_engine_stop(close_body, monkeypatch):
    """The engine stop (bounded, tens of seconds) runs before the icon's removal: an owner's Quit meanwhile is marked,
    never refused, and adds no second stop; the indicator's Panic is accepted at once, removes the icon without
    waiting and owns the exit."""
    from ouroboros import launcher_background, server_control
    from ouroboros.config import PANIC_EXIT_CODE

    background, events = close_body
    entered, release, panics = threading.Event(), threading.Event(), []
    monkeypatch.setattr(launcher_background, "_active", SimpleNamespace(stop=lambda wait: events.append(("tray stop", wait))))
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: (events.append("engine stop"), entered.set(), release.wait(10)) and "stopped")
    monkeypatch.setattr(server_control, "execute_panic_stop", lambda *a, **kw: panics.append(kw["panic_exit_code"]))
    monkeypatch.setattr("ouroboros.panic_source.record_source", lambda *a, **kw: None)
    background.exit_launcher()
    try:
        assert entered.wait(5)
        assert events == ["stop agent", "reap orphans", "engine stop"], "the icon is still up during the stop"
        assert background.exit_launcher() is False and background._owner_late and not background._sealed
        started = time.monotonic()
        background.request_panic()
        assert time.monotonic() - started < 0.5 and background.panic.is_set() and events[-1] == ("tray stop", 0)
        deadline = time.monotonic() + 5
        while panics != [PANIC_EXIT_CODE]:  # the non-daemon Panic owner's stop, never behind the engine stop
            assert time.monotonic() < deadline, panics
            time.sleep(0.01)
    finally:
        release.set()
    for thread in threading.enumerate():
        if thread.name == "ouroboros-quit":
            thread.join(timeout=5)
    assert events == ["stop agent", "reap orphans", "engine stop", ("tray stop", 0), ("tray stop", 0.5),
                      "release lock"], "one stop, and no exit(0) over the accepted Panic"


def test_a_quit_after_the_exits_final_decision_is_refused_and_repeats_cannot_extend_it(close_body, monkeypatch):
    """The final decision closes admission in the same step: a later owner gesture is not taken as a Quit (the exit
    is already leaving), and owner callbacks repeating during every decision end it after the one real stop."""
    import launcher

    background, events = close_body
    decide, refused = launcher._quit.stop_engine, []

    def decided(**kwargs):
        events.append(decide(**kwargs))
        background.request_quit()  # an owner gesture again during every decision
        return events[-1]

    monkeypatch.setattr(launcher._quit, "stop_engine", decided)
    monkeypatch.setattr(launcher, "release_pid_lock", lambda: (events.append("release lock"), refused.append(
        (background.exit_launcher(), background._owner_late))))
    _tray_stop_runs(monkeypatch, background, events, lambda: None)
    background.exit_launcher(owner=False)
    assert _closed(events) == ["stop agent", "reap orphans", "not_requested", "engine stop", "stopped",
                               ("tray stop", 0.5), "release lock", ("exit", 0)]
    assert refused == [(False, False)], "after the final decision a gesture is neither marked nor owed"


def test_repeated_owner_exits_bound_the_final_decision_to_two_even_if_none_stops(close_body, monkeypatch):
    """The bound is structural, not borrowed from the stop: a decision that never stops and an owner gesture repeated
    during each one still leave after the second decision."""
    import launcher

    background, events = close_body
    refused = []
    monkeypatch.setattr(launcher._quit, "stop_engine", lambda **kw: (
        events.append("not_requested"), background.request_quit()) and "not_requested")
    monkeypatch.setattr(launcher, "release_pid_lock", lambda: (events.append("release lock"), refused.append(
        (background.exit_launcher(), background._owner_late))))
    _tray_stop_runs(monkeypatch, background, events, lambda: None)
    background.exit_launcher(owner=False)
    assert _closed(events)[events.index("reap orphans") + 1:] == ["not_requested", "not_requested",
                                                                  ("tray stop", 0.5), "release lock", ("exit", 0)]
    assert refused == [(False, False)], "the second decision closed admission too"


def test_an_owner_quit_after_a_startup_closes_decision_runs_that_body_again(close_body, monkeypatch):
    """A body that returns (a startup close) runs again for the owner's Quit it met; then a later quit may."""
    import launcher

    background, events = close_body
    monkeypatch.setattr(launcher, "_webview_window", None)  # Git, setup or boot: no main window yet
    monkeypatch.setattr(sys.modules["webview"], "windows", [], raising=False)
    _quit_after_its_decision(monkeypatch, launcher, background, events)
    background.exit_launcher(owner=False)
    for thread in threading.enumerate():
        if thread.name == "ouroboros-quit":
            thread.join(timeout=5)
    assert events == ["not_requested", "engine stop", "stopped"] and not background._closing


def test_recycle_and_restart_keep_the_engine(monkeypatch, stops):
    """The settings/onboarding recycle sends the same quit pipe; it is never a Quit."""
    import launcher

    quit_ = reaper.QuitEngineStop()
    proc = SimpleNamespace(pid=4242, stdin=None, poll=lambda: 0, terminate=lambda: None, wait=lambda **kw: 0)
    for name, value in (("_quit", quit_), ("_agent_proc", proc), ("_agent_job", None), ("_agent_start", None),
                        ("_agent_stopping", None), ("_agent_restart_requested", threading.Event()),
                        ("_cleanup_recorded_server_group_for_pid", lambda *a: True)):
        monkeypatch.setattr(launcher, name, value)
    launcher._request_agent_restart()
    assert launcher._agent_restart_requested.is_set() and not quit_.requested.is_set()
    assert quit_.stop_engine(server_stopped=True) == "not_requested" and stops == []


def test_a_real_panic_during_a_quit_stop_requests_the_ledgered_engine_at_once(monkeypatch, tmp_path):
    """The real ``execute_panic_stop`` while the Quit's own cooperative stop is still running.

    Its immediate ``retained-daemon`` request (``timeout_sec=0``) must not wait for the Quit stop's lock or its
    ``_stopping`` latch, and the Quit's manager is never marked ``_panic_requested``. Negative control (evidence):
    a Quit that stopped through ``get_owned_daemon()`` makes Panic skip that request.
    """
    from ouroboros import config, platform_layer, process_custody as custody, server_control

    for path in ("ouroboros.startup_historical_audit.audit.stop", "ouroboros.maintenance.child.stop",
                 "ouroboros.storage.count.stop", "ouroboros.storage_free.free.stop"):
        monkeypatch.setattr(path, lambda: None)
    for path in ("ouroboros.tools.shell.kill_all_tracked_subprocesses", "ouroboros.workspace_executor.kill_all_foreground",
                 "ouroboros.tools.services.kill_all_services", "ouroboros.extension_companion.panic_kill_all"):
        monkeypatch.setattr(path, lambda *a, **kw: [])
    monkeypatch.setattr("ouroboros.local_model.get_manager", lambda **kw: None)
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    monkeypatch.setattr("ouroboros.process_scope.panic_scope_census", lambda root: None)
    monkeypatch.setattr(server_control, "stop_restart_successor", lambda: [])
    monkeypatch.setattr(server_control, "_persist_panic_controls", lambda root: None)
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    exited = threading.Event()
    monkeypatch.setattr(server_control.os, "_exit", lambda code: exited.set())
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(claudexor_daemon, "_MANAGER", None)
    monkeypatch.setattr(claudexor_daemon, "verify_owned_home", lambda **kw: "")
    row = {"pid": 444, "purpose": claudexor_daemon.CUSTODY_PURPOSE}
    entered, release, managers, ledger = threading.Event(), threading.Event(), [], []

    def classify(self, **kwargs):
        if threading.current_thread().name == "quit-closer":
            entered.set()
            assert release.wait(5)
        return None, claudexor_daemon._TRANSPORT_UNREACHABLE, ""

    original = claudexor_daemon.OwnedClaudexorDaemon.stop_outcome

    def recorded(self):
        managers.append((threading.current_thread().name, self))
        return original(self)

    def stop(root, purposes, *, unconfirmed=None, expected_entries=None, timeout_sec=None):
        ledger.append({"thread": threading.current_thread().name, "timeout": timeout_sec,
                       "quit_still_stopping": not release.is_set()})
        return [444]

    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "_classify_liveness", classify)
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "_settle_exited_child", lambda self: None)
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "_terminate_child", lambda self: False)
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome", recorded)
    monkeypatch.setattr(custody, "process_stop_snapshot", lambda root, purposes: [row])
    monkeypatch.setattr(custody, "pending_process_stops", lambda root, purposes: [])
    monkeypatch.setattr(custody, "stop_ledgered_processes", stop)
    monkeypatch.setattr(platform_layer, "collect_descendant_pids", lambda pid: set())
    quit_ = reaper.QuitEngineStop()
    quit_.requested.set()
    closer = threading.Thread(target=quit_.stop_engine, kwargs={"server_stopped": True}, name="quit-closer")
    closer.start()
    before = set(threading.enumerate())
    try:
        assert entered.wait(5)
        server_control.execute_panic_stop(None, None, data_dir=tmp_path, panic_exit_code=99,
                                          log=SimpleNamespace(critical=lambda *a: None))
        assert exited.is_set()
        assert {"thread": "panic-retained-daemon", "timeout": 0, "quit_still_stopping": True} in ledger, ledger
    finally:
        release.set()
        closer.join(5)
        for thread in set(threading.enumerate()) - before:
            if thread.name.startswith("panic-"):
                thread.join(timeout=5)
    quit_manager = next(manager for name, manager in managers if name == "quit-closer")
    assert quit_manager._panic_requested is False, "no synthetic Panic latch on the Quit's own manager"
    assert claudexor_daemon._MANAGER is not quit_manager


def test_an_unreadable_lifecycle_thread_is_a_disclosed_gap_never_a_raise(stops, caplog):
    """The close body runs this before the PID lock's release: a broken join must not escape it."""
    quit_ = reaper.QuitEngineStop()
    quit_.lifecycle = SimpleNamespace(join=lambda **kw: None)  # no is_alive
    quit_.requested.set()
    with caplog.at_level(logging.INFO, logger=reaper.__name__):
        assert quit_.stop_engine(server_stopped=True) == "stopped"
    assert "the lifecycle thread unreadable (AttributeError)" in quit_.disclosed and len(stops) == 1
