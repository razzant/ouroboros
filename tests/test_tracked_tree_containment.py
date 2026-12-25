"""A tracked child's whole tree, not its root alone: what Panic and Stop now end and what a stop may call settled.

Every tracked child is contained by measured identity. On POSIX the birth records a retained session leader
before publication; on Windows ``shell_process.contained_popen`` starts it in its own Job:
created suspended, assigned to a Job that refuses breakaway, then resumed. MSYS2 ``spawn.cc``
(``child_info_spawn::worker``) adds CREATE_BREAKAWAY_FROM_JOB whenever the immediate Job permits breakaway, and
its exec ends the Windows process that started the next program, so a parent-chain walk (``taskkill /T``) cannot
reach it. A stop then calls a tree settled only on a measurement of what that containment holds, never on the
root's exit alone; a child born outside a Job stays unmeasured.

The POSIX cases run real ``sh`` trees and emulate Windows' former root-only request by killing the root PID
alone; every process they start is ended by its own group here. The Windows cases are fakes of the native calls:
they prove the branch logic only, never Win32, Job or MSYS behaviour, which native Windows CI must confirm.
"""
from __future__ import annotations

import ctypes
import gc
import os
import signal
import subprocess
import sys
import time
import types

import pytest

from ouroboros import platform_layer
from ouroboros.platform_layer import subprocess_new_group_kwargs
from ouroboros.tools import shell_process
from tests._shared import wait_test_child_stop
from tests._tracked_process_fixtures import fake_tree_read as fake_tree_read  # historical fixture importers

POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="a real sh tree and process groups; Windows has fakes below")
# A retained POSIX leader handle (``_ouroboros_group_held``) exists only where contained_popen builds _RetainedPopen;
# its group calls need os.killpg and os.WNOHANG, which Windows' os lacks. Windows children are Jobs: the cases below.
POSIX_HANDLE = pytest.mark.skipif(os.name == "nt", reason="a retained POSIX leader handle; Windows tracked children are Jobs")


def _retire_stopped(proc):
    """A real stopped group may need another census after unrelated /proc churn."""
    deadline = time.monotonic() + 5
    while not shell_process.retire_tracked(proc):
        assert time.monotonic() < deadline, "stopped group never confirmed quiet"
        time.sleep(0.01)


@POSIX_ONLY
@pytest.mark.parametrize("request_only", [False, True])
def test_normal_root_exit_keeps_redirected_child_and_waitable_identity(registry, request_only):
    result = shell_process._tracked_subprocess_run(
        ["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!; exit 7"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
    assert result.returncode == 7 and result.stderr == ""
    child = int(result.stdout)
    [proc] = shell_process._active_subprocesses
    registry.append((proc, child))
    assert proc.returncode == 7 and shell_process._tree_remains(proc) is True
    # The root result has returned, but waitid can still observe its own status.
    assert platform_layer.observe_child_exit(proc.pid)[0] == proc.pid
    assert not wait_test_child_stop(child, timeout_sec=0.1)["child_stopped"]
    if request_only:
        [receipt] = shell_process.kill_all_tracked_subprocesses(request_only=True)
        assert receipt == {"pid": proc.pid, "requested": True, "scope": "group"}
    else:
        shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 5)
    assert wait_test_child_stop(child, timeout_sec=5)["child_stopped"]
    _retire_stopped(proc)
    with pytest.raises(ChildProcessError):
        platform_layer.observe_child_exit(proc.pid)


@POSIX_ONLY
def test_fast_roots_keep_exact_results_and_reap_zombie_only_groups(registry):
    for code in (0, 23):
        with shell_process.tracked_start() as publish:
            proc = shell_process.contained_popen(subprocess.Popen, ["sh", "-c", f"exit {code}"],
                                                 **subprocess_new_group_kwargs())
            assert proc.wait(timeout=5) == code  # exit BEFORE publication
            publish(proc)
        assert proc.poll() == code and proc.wait() == code
        _retire_stopped(proc)
        with pytest.raises(ChildProcessError):
            platform_layer.observe_child_exit(proc.pid)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc maintenance census")
@pytest.mark.parametrize("unknown", [False, True])
def test_busy_owner_maintenance_reaps_previous_quiet_tree(registry, monkeypatch, unknown):
    """Real retained leader: live descendant, unreadable census, then quiet group."""
    from ouroboros import process_containment

    result = shell_process._tracked_subprocess_run(
        ["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!; exit 7"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
    assert result.returncode == 7
    [first] = shell_process._active_subprocesses
    child = int(result.stdout)
    registry.append((first, child))
    census = process_containment.process_groups_have_live_members
    assert census({first.pid}) == {first.pid: True}
    shell_process.maintain_tracked_children()
    assert first in shell_process._active_subprocesses
    assert platform_layer.observe_child_exit(first.pid)[0] == first.pid
    _end_own_group(first, child)
    deadline = time.monotonic() + 5
    while census({first.pid}) != {first.pid: False}:
        assert time.monotonic() < deadline, "quiet group never confirmed"
        time.sleep(0.01)
    if unknown:
        with monkeypatch.context() as patch:
            patch.setattr(process_containment, "process_groups_have_live_members", lambda _groups: None)
            patch.setattr(process_containment, "process_group_has_live_members", lambda _pid: pytest.fail("no ps fallback"))
            shell_process.maintain_tracked_children()
            assert first in shell_process._active_subprocesses
            assert platform_layer.observe_child_exit(first.pid)[0] == first.pid
    # A non-registry caller still owns its own nonzero exit status.
    outsider = subprocess.Popen([sys.executable, "-c", "raise SystemExit(29)"])
    try:
        deadline = time.monotonic() + 5
        while first in shell_process._active_subprocesses:
            result = shell_process._tracked_subprocess_run([sys.executable, "-c", "pass"], timeout=5)
            assert result.returncode == 0
            assert time.monotonic() < deadline, "spawn retries did not retire quiet tree"
        assert outsider.wait(timeout=5) == 29
        assert first.wait() == first.poll() == 7
        with pytest.raises(ChildProcessError):
            platform_layer.observe_child_exit(first.pid)
    finally:
        if outsider.poll() is None:
            outsider.kill()
        outsider.wait(timeout=5)


@POSIX_HANDLE
def test_maintenance_census_is_call_local(registry, monkeypatch):
    """Another caller's retirement must never borrow a maintenance snapshot."""
    from ouroboros import process_containment

    class Child(_Child):
        pass

    child = Child(777777, 7)
    child._ouroboros_pgid = child.pid
    child._ouroboros_group_held = True
    child._ouroboros_retirement_pending = True
    shell_process._active_subprocesses.add(child)
    monkeypatch.setattr(shell_process, "retained_child_group", lambda *_a, **_k: True)
    monkeypatch.setattr(process_containment, "process_groups_have_live_members", lambda _groups: {child.pid: False})
    monkeypatch.setattr(process_containment, "process_group_has_live_members", lambda _pid: True)
    original = shell_process.retire_tracked
    calls = []

    def interleaved(proc, **kwargs):
        calls.append(original(proc))  # independent caller must use its own probe
        return original(proc, **kwargs)

    monkeypatch.setattr(shell_process, "retire_tracked", interleaved)
    shell_process.maintain_tracked_children()
    assert calls == [False] and child not in shell_process._active_subprocesses
    assert child.returncode == 7


def test_maintenance_interruption_settles_admission(registry, monkeypatch):
    def interrupt():
        raise KeyboardInterrupt()
    monkeypatch.setattr(shell_process, "maintain_tracked_children", interrupt)
    with pytest.raises(KeyboardInterrupt), shell_process.tracked_start():
        pytest.fail("interrupted maintenance cannot admit the command")
    assert shell_process._spawning_subprocesses == 0
    assert shell_process.unsettled_tracked_children() is None


@POSIX_HANDLE
@pytest.mark.parametrize("census", [None, {}, {777777: True}])
def test_live_or_unknown_maintenance_never_acquires_leader_lock(registry, monkeypatch, census):
    from ouroboros import process_containment
    child = _Child(777777, 7)
    child._ouroboros_pgid = child.pid
    child._ouroboros_group_held = True
    child._ouroboros_retirement_pending = True
    shell_process._active_subprocesses.add(child)
    monkeypatch.setattr(process_containment, "process_groups_have_live_members", lambda _groups: census)
    monkeypatch.setattr(shell_process, "retained_child_group", lambda *_a, **_k: pytest.fail("no releasable group"))
    shell_process.maintain_tracked_children()
    assert child in shell_process._active_subprocesses and child.wait() == 7


def test_maintenance_census_unreadable_never_means_empty(monkeypatch):
    import io
    from ouroboros import process_containment as pc

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    real_isdir, real_listdir = pc.os.path.isdir, pc.os.listdir
    monkeypatch.setattr(pc.os.path, "isdir", lambda path: True if path == "/proc" else real_isdir(path))
    monkeypatch.setattr(pc.os, "listdir", lambda path: ["10", "11"] if path == "/proc" else real_listdir(path))
    monkeypatch.setattr(platform_layer, "process_group_is_alive", lambda pgid: pgid in {10, 99})
    monkeypatch.setattr(platform_layer, "process_group_id", lambda pid, *, gone=0, denied=0: 10 if pid in {10, 11} else gone)
    rows = {"/proc/10/stat": b"10 (a name )) Z 1 10 10 0 0", "/proc/11/stat": b"11 (child) S 10 10 10 0 0"}
    monkeypatch.setattr(pc, "open", lambda path, *_a, **_k: io.BytesIO(rows[path]), raising=False)
    assert pc.process_groups_have_live_members({10, 99}) == {10: True}
    assert pc.process_groups_have_live_members({10, 99, 777}) == {10: True, 777: False}
    rows["/proc/11/stat"] = b"malformed"
    assert pc.process_groups_have_live_members({10}) is None
    monkeypatch.setattr(pc, "open", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError()))
    assert pc.process_groups_have_live_members({10}) is None
    with monkeypatch.context() as patch:
        patch.setattr(pc.os.path, "isdir", lambda path: False if path == "/proc" else real_isdir(path))
        patch.setattr(pc.subprocess, "run", lambda *_a, **_k: pytest.fail("maintenance must not spawn ps"))
        assert pc.process_groups_have_live_members({10}) is None


def _fake_proc_census(monkeypatch, snapshots, *, alive_groups=None):
    """Each listing freezes names; entries hold (state, group[, threads[, stat_group]]) or 'gone'/'denied'/'stat_gone'."""
    import io
    from ouroboros import process_containment as pc

    real_isdir, real_listdir = pc.os.path.isdir, pc.os.listdir
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(pc.os.path, "isdir", lambda path: True if path == "/proc" else real_isdir(path))
    monkeypatch.setattr(platform_layer, "process_group_is_alive",
                        lambda pgid: True if alive_groups is None else pgid in alive_groups)
    remaining, current, reads = iter(snapshots), {}, []

    def listing(path):
        nonlocal current
        if path != "/proc":
            return real_listdir(path)
        current = next(remaining)
        return list(current)

    def get_pgid(pid, *, gone=0, denied=0):
        row = current.get(str(pid))
        if row is None or row == "gone":
            return gone
        if row == "denied":
            return denied
        if isinstance(row, tuple) and row[0] == "stat_gone":
            return row[1]
        return row[1]

    def stat(path, *_args, **_kwargs):
        name = path.split("/")[2]
        reads.append(name)
        row = current[name]
        if row is None or row == "gone" or (isinstance(row, tuple) and row[0] == "stat_gone"):
            raise FileNotFoundError(path)
        state, group = row[0], row[1]
        threads = row[2] if len(row) > 2 else 1
        stat_group = row[3] if len(row) > 3 else group
        # Fields after ')': state(0) ppid(1) pgrp(2) session(3) [4..16 = 13 zeros] num_threads(17)
        middle = " ".join(["0"] * 13)
        return io.BytesIO(f"{name} (name with )) {state} 1 {stat_group} {stat_group} {middle} {threads}".encode())

    monkeypatch.setattr(pc.os, "listdir", listing)
    monkeypatch.setattr(platform_layer, "process_group_id", get_pgid)
    monkeypatch.setattr(pc, "open", stat, raising=False)
    return reads


_FOREIGN_CHURN = "unrelated pids vanish before getpgid in every bounded reread"
_DENIED_CHURN = "permission denied on getpgid in every bounded reread"
_MEMBER_VANISH_CHURN = "confirmed member vanishes before stat in every bounded reread"


@pytest.mark.parametrize("confirmations,expected", [
    ([{"10": ("Z", 10), "11": ("Z", 10), "12": ("S", 10)}], {10: True}),
    ([{"10": ("Z", 10), "11": ("Z", 10)}], {10: False}),
    ([{"10": ("Z", 10), "11": ("Z", 10), "12": ("Z", 10)}] * 2, {10: False}),
    ([{"10": ("Z", 10), "11": ("Z", 10), "12": ("stat_gone", 10)}, {"10": ("Z", 10), "11": ("Z", 10)}], {10: False}),
    ([{"10": ("Z", 10), "11": ("Z", 10), "12": ("stat_gone", 10)}, {"10": ("Z", 10), "11": ("Z", 10), "13": ("S", 10)}],
     {10: True}),
    ([{"10": ("Z", 10), "11": ("stat_gone", 10)}, {"10": ("Z", 10)}], {10: False}),
    ([{"10": ("Z", 10)}, {"10": ("Z", 10)}], {10: False}),
    ([{"10": ("Z", 10, 2)}], {10: True}),  # zombie thread-group leader with live non-leader thread
    ([{"10": ("Z", 10), "11": ("Z", 10), "50": ("S", 10)}], {10: True}),  # same-session peer moved into group 10
    ([{"10": ("Z", 10), "11": ("Z", 10), "12": ("Z", 10, 1, 99)}, {"10": ("Z", 10), "11": ("Z", 10)}], {10: False}),
    (_FOREIGN_CHURN, {10: False}),
    (_DENIED_CHURN, {}),
    (_MEMBER_VANISH_CHURN, {}),
])
def test_maintenance_confirms_quiet_membership(registry, monkeypatch, confirmations, expected):
    """Unrelated vanished PIDs do not stall Linux retirement; denied getpgid, vanished confirmed
    members, group-mismatch reads, and multi-thread zombie leaders fail closed."""
    from ouroboros import process_containment as pc

    first = {"10": ("Z", 10), "11": ("Z", 10), "50": ("S", 50)}
    if confirmations == _FOREIGN_CHURN:
        confirmations = [{**first, str(90 + n): "gone"} for n in range(1)]
    elif confirmations == _DENIED_CHURN:
        confirmations = [{**first, str(90 + n): "denied"} for n in range(pc._QUIET_REREADS)]
    elif confirmations == _MEMBER_VANISH_CHURN:
        confirmations = [{**first, str(90 + n): ("stat_gone", 10)} for n in range(pc._QUIET_REREADS)]
    _fake_proc_census(monkeypatch, [first, *confirmations, first, *confirmations])
    assert pc.process_groups_have_live_members({10}) == expected
    child = _Child(10, 7)
    child._ouroboros_pgid = child.pid
    child._ouroboros_group_held = True
    child._ouroboros_retirement_pending = True
    shell_process._active_subprocesses.add(child)
    released = []

    def held(_proc, *, release=False, **_how):
        if release:
            released.append(_proc.pid)
        return True

    monkeypatch.setattr(shell_process, "retained_child_group", held)
    shell_process.maintain_tracked_children()
    if expected.get(10) is False:
        assert released == [10] and child not in shell_process._active_subprocesses
    else:
        assert released == [] and child in shell_process._active_subprocesses
        assert not getattr(child, "_ouroboros_tree_settled", False)
    assert child.wait() == 7


def test_maintenance_census_dead_group_skips_proc_and_empty_present_stays_unknown(monkeypatch):
    from ouroboros import process_containment as pc

    def fail_listdir(path):
        if path == "/proc":
            pytest.fail("dead group must short-circuit via killpg without listing /proc")
        return os.listdir(path)

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(pc.os.path, "isdir", lambda path: True if path == "/proc" else os.path.isdir(path))
    monkeypatch.setattr(platform_layer, "process_group_is_alive", lambda _pgid: False)
    monkeypatch.setattr(pc.os, "listdir", fail_listdir)
    assert pc.process_groups_have_live_members({999999}) == {999999: False}

    # Two consecutive empty /proc listings while killpg still says present must stay unknown ({})
    _fake_proc_census(monkeypatch, [{"10": ("Z", 10)}, {}, {}, {}, {}], alive_groups={10})
    assert pc.process_groups_have_live_members({10}) == {}


def test_unsettled_tracked_children_batches_linux_and_keeps_macos_fallback(registry, monkeypatch):
    from ouroboros import process_containment as pc

    c1, c2 = _Child(101, 0), _Child(102, 0)
    for child in (c1, c2):
        child._ouroboros_pgid = child.pid
        child._ouroboros_group_held = True
        shell_process._active_subprocesses.add(child)
    calls = []
    monkeypatch.setattr(shell_process, "retained_child_group", lambda *_a, **_k: True)
    monkeypatch.setattr(pc, "process_groups_have_live_members",
                        lambda groups: calls.append(set(groups)) or {})
    monkeypatch.setattr(pc, "process_group_has_live_members",
                        lambda _pgid: pytest.fail("Linux batched unknown must not trigger scalar retries"))
    assert shell_process.unsettled_tracked_children() == {"state": "unconfirmed", "pids": [101, 102], "unpublished": 0}
    assert calls == [{101, 102}]
    assert all(getattr(c, "_ouroboros_retirement_pending", False) for c in (c1, c2))

    # macOS / non-/proc returns None from process_groups_have_live_members -> uses per-handle fallback
    scalar = []
    monkeypatch.setattr(shell_process.os.path, "isdir", lambda path: False if path == "/proc" else os.path.isdir(path))
    monkeypatch.setattr(pc, "process_groups_have_live_members", lambda _groups: None)
    monkeypatch.setattr(pc, "process_group_has_live_members", lambda pgid: scalar.append(pgid) or False)
    assert shell_process.unsettled_tracked_children() is None
    assert sorted(scalar) == [101, 102]


def test_platform_process_group_id_distinguishes_gone_denied_and_pid_is_zombie_threads(monkeypatch):
    import io
    from ouroboros import process_containment as pc

    gone, denied = object(), object()
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(platform_layer.os, "getpgid", lambda _pid: 4242, raising=False)
    assert platform_layer.process_group_id(7, gone=gone, denied=denied) == 4242
    monkeypatch.setattr(platform_layer.os, "getpgid", lambda _pid: (_ for _ in ()).throw(ProcessLookupError()), raising=False)
    assert platform_layer.process_group_id(7, gone=gone, denied=denied) is gone
    assert platform_layer.process_group_id(7) == 0
    monkeypatch.setattr(platform_layer.os, "getpgid", lambda _pid: (_ for _ in ()).throw(PermissionError()), raising=False)
    assert platform_layer.process_group_id(7, gone=gone, denied=denied) is denied
    assert platform_layer.process_group_id(7) == 0
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    assert platform_layer.process_group_id(7, gone=gone, denied=denied) is gone

    # pid_is_zombie shares multi-thread zombie interpretation with the Linux group census
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(pc.os.path, "isdir", lambda path: True if path == "/proc" else os.path.isdir(path))
    middle = " ".join(["0"] * 13)
    two_threads = f"101 (t) Z 1 101 101 {middle} 2".encode()
    one_thread = f"101 (t) Z 1 101 101 {middle} 1".encode()
    monkeypatch.setattr(pc, "open", lambda *_a, **_k: io.BytesIO(two_threads), raising=False)
    assert pc.pid_is_zombie(101) is False
    monkeypatch.setattr(pc, "open", lambda *_a, **_k: io.BytesIO(one_thread), raising=False)
    assert pc.pid_is_zombie(101) is True


def test_retire_tracked_keeps_unsettled_when_release_fails(registry, monkeypatch):
    from ouroboros import process_containment as pc

    child = _Child(303, 0)
    child._ouroboros_pgid = child.pid
    child._ouroboros_group_held = True
    shell_process._active_subprocesses.add(child)
    monkeypatch.setattr(pc, "process_group_has_live_members", lambda _pgid: False)
    monkeypatch.setattr(shell_process, "retained_child_group", lambda _proc, *, release=False, **_how: not release)
    assert not shell_process.retire_tracked(child)
    assert not getattr(child, "_ouroboros_tree_settled", False)
    assert child in shell_process._active_subprocesses

    # If release clears _ouroboros_group_held (already reaped out-of-band after empty census), settle cleanly.
    def cleared_release(proc, *, release=False, **_how):
        if release:
            proc._ouroboros_group_held = False
            return False
        return True

    monkeypatch.setattr(shell_process, "retained_child_group", cleared_release)
    assert shell_process.retire_tracked(child)
    assert child not in shell_process._active_subprocesses


def test_maintenance_live_witnesses_end_census_early(monkeypatch):
    from ouroboros import process_containment as pc

    rows = {"10": ("S", 10), "20": ("S", 20)}
    rows.update({str(pid): ("S", pid) for pid in range(100, 5100)})
    reads = _fake_proc_census(monkeypatch, [rows])
    assert pc.process_groups_have_live_members({10, 20}) == {10: True, 20: True}
    assert reads == ["10", "20"]


def test_spawn_retry_waits_for_owner_retirement(registry, monkeypatch):
    from ouroboros import process_containment as pc

    child = _Child(777777, 7)
    child._ouroboros_pgid = child.pid
    child._ouroboros_group_held = True
    shell_process._active_subprocesses.add(child)
    censuses = []
    monkeypatch.setattr(pc, "process_groups_have_live_members",
                        lambda groups: censuses.append(groups) or {child.pid: False})
    monkeypatch.setattr(pc, "process_group_has_live_members", lambda _pgid: True)
    monkeypatch.setattr(shell_process, "retained_child_group", lambda *_a, **_k: True)
    shell_process.maintain_tracked_children()
    assert child in shell_process._active_subprocesses and censuses == []
    assert not shell_process.retire_tracked(child)  # owner bookkeeping has finished
    shell_process.maintain_tracked_children()
    assert child not in shell_process._active_subprocesses and censuses == [{child.pid}]


def test_spawn_retry_does_not_retire_job_children(registry, monkeypatch):
    from ouroboros import process_containment as pc

    child = _Child(777777, 7)
    child._ouroboros_job = object()
    child._ouroboros_retirement_pending = True
    shell_process._active_subprocesses.add(child)
    monkeypatch.setattr(pc, "process_groups_have_live_members", lambda *_: pytest.fail("no POSIX group"))
    monkeypatch.setattr(shell_process, "job_has_running_member", lambda *_: pytest.fail("owner/idle only"))
    shell_process.maintain_tracked_children()
    assert child in shell_process._active_subprocesses


@POSIX_ONLY
@pytest.mark.parametrize("retired", [False, True])
def test_retained_popen_is_quiet_at_interpreter_shutdown(retired):
    result = subprocess.run([sys.executable, "-c", f'''
import subprocess, sys, time
from ouroboros.tools.shell_process import contained_popen, retire_tracked
child = contained_popen(subprocess.Popen, [sys.executable, "-c", "pass"], start_new_session=True)
child.reference_cycle = [child]  # a caller can retain the Popen in callback state until final GC
assert child.wait(timeout=5) == 0
if {retired!r}:
    deadline = time.monotonic() + 5
    while not retire_tracked(child):
        assert time.monotonic() < deadline
        time.sleep(0.01)
'''], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stderr == "", "destruction must not import after Python has dismantled its import machinery"


@POSIX_HANDLE
@pytest.mark.parametrize("identity", ["foreign", None])
@pytest.mark.parametrize("leader_exited", [False, True])
def test_recycled_or_unreadable_group_is_never_signalled(registry, monkeypatch, identity, leader_exited):
    """Both reused-number falsifiers: a live replacement leader AND one already gone."""
    from ouroboros import process_identity
    import threading

    proc = types.SimpleNamespace(pid=777777, poll=lambda: 0, _ouroboros_pgid=777777,
        _ouroboros_group_held=True, _ouroboros_group_lock=threading.Lock(), _ouroboros_group_birth="ours")
    # Namespace is unhashable; the actual signalling/retirement primitives take a handle.
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda pid: identity)
    monkeypatch.setattr(platform_layer, "observe_child_exit", lambda *a: (777777 if leader_exited else 0, 0))
    signals = []
    monkeypatch.setattr(platform_layer.os, "killpg", lambda *a: signals.append(a))
    assert shell_process._tree_remains(proc) is None
    assert not platform_layer.request_process_tree_kill(proc)["requested"]
    shell_process._end_tree(proc)
    assert signals == []


@POSIX_HANDLE
@pytest.mark.parametrize("state", ["live", "exited", "reaped", "unreadable", "contended"])
def test_linux_group_requests_require_both_native_birth_and_waitable_child(monkeypatch, state):
    """Exercise Linux's no-ps request path independently of this host's native ABI."""
    import threading

    proc = types.SimpleNamespace(pid=777777, _ouroboros_group_held=True,
        _ouroboros_group_lock=threading.Lock(), _ouroboros_group_birth="123.abcd")
    monkeypatch.setattr(platform_layer, "IS_MACOS", False)
    monkeypatch.setattr(platform_layer, "_proc_start_ticks", lambda pid: 0 if state == "unreadable" else 123)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda pid: pytest.fail("Panic must not run ps"))
    requests = []
    monkeypatch.setattr(platform_layer, "kill_process_group_id", lambda pid: requests.append(pid) or True)

    def observe(pid, flags):
        if state == "reaped":
            raise ChildProcessError()
        return (pid if state == "exited" else 0), 0

    monkeypatch.setattr(platform_layer, "observe_child_exit", observe)
    if state == "contended":
        proc._ouroboros_group_lock.acquire()
    try:
        started = time.monotonic()
        receipt = platform_layer.request_process_tree_kill(proc)
        assert time.monotonic() - started < 0.5
        owned = state in {"live", "exited"}
        assert receipt["requested"] is owned
        assert requests == ([proc.pid] if owned else [])
    finally:
        if state == "contended":
            proc._ouroboros_group_lock.release()


def test_unknown_job_is_retained_and_terminated_through_its_owned_handle(registry, windows, monkeypatch):
    class Child:
        pid = 9500
        def poll(self):
            return 0
    child = Child()
    child._ouroboros_job = "held"
    windows.running["held"] = None
    shell_process._active_subprocesses.add(child)
    assert not shell_process.retire_tracked(child)
    assert child in shell_process._active_subprocesses
    assert shell_process.kill_all_tracked_subprocesses()["state"] == "unconfirmed"
    assert windows.terminated == ["held"]
    windows.running["held"] = False
    assert shell_process.unsettled_tracked_children() is None
    assert child not in shell_process._active_subprocesses


@pytest.fixture
def registry(monkeypatch):
    """This test's view of the one tracked registry; every tree a case started is ended afterwards."""
    saved = set(shell_process._active_subprocesses)
    shell_process._active_subprocesses.clear()
    monkeypatch.setattr(shell_process, "_panic_requested", False)
    monkeypatch.setattr(shell_process, "_spawning_subprocesses", 0)
    trees: list = []
    yield trees
    for proc, child in trees:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        _end_own_group(proc, child)
        _retire_stopped(proc)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
    shell_process._active_subprocesses.clear()
    shell_process._active_subprocesses.update(saved)


def _end_own_group(proc, child) -> None:
    """Cleanup through the held leader; a recycled child/group number grants no signal."""
    platform_layer.request_process_tree_kill(proc)
    assert wait_test_child_stop(child, timeout_sec=5)["child_stopped"]


def _published_tree(trees) -> tuple:
    """A tracked ``sh`` whose background child holds the same output pipe; the child's PID comes on that pipe."""
    with shell_process.tracked_start() as publish:
        proc = publish(shell_process.contained_popen(subprocess.Popen, ["sh", "-c", "sleep 60 & echo $!; wait"], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, **subprocess_new_group_kwargs()))
    child = int(proc.stdout.readline())
    trees.append((proc, child))
    return proc, child


def _root_only_kill(proc) -> None:
    """Windows' former request (``TerminateProcess`` on the root without a Job), emulated: the root PID alone."""
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)


@POSIX_ONLY
def test_publication_records_the_group_its_session_leads(registry):
    proc, _child = _published_tree(registry)
    assert proc.__dict__.get("_ouroboros_pgid") == proc.pid


@POSIX_ONLY
def test_panics_settle_pass_never_calls_a_dead_root_with_a_live_pipe_holder_settled(registry):
    proc, child = _published_tree(registry)
    _root_only_kill(proc)
    assert not wait_test_child_stop(child, timeout_sec=0.2)["child_stopped"], "the pipe holder outlived its root"
    report = shell_process.kill_all_tracked_subprocesses()  # Panic's settle pass: no deadline, no wait
    stopped = wait_test_child_stop(child, timeout_sec=5)["child_stopped"]
    assert stopped, "the settle pass ended the recorded group the dead root left behind"
    assert report is None or report == {"state": "unconfirmed", "pids": [proc.pid], "unpublished": 0}, report
    if report is None:
        assert proc not in shell_process._active_subprocesses


@POSIX_ONLY
def test_the_ordinary_stop_ends_a_dead_roots_group_and_confirms_only_its_measured_end(registry):
    proc, child = _published_tree(registry)
    _root_only_kill(proc)
    report = shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 5)
    assert wait_test_child_stop(child, timeout_sec=0.5)["child_stopped"], "a settled report means the tree ended"
    assert report is None and proc not in shell_process._active_subprocesses, report


@POSIX_ONLY
def test_a_joined_stop_discloses_a_dead_root_whose_group_still_runs(registry):
    proc, child = _published_tree(registry)
    _root_only_kill(proc)
    assert shell_process.unsettled_tracked_children() == {"state": "unconfirmed", "pids": [proc.pid],
                                                          "unpublished": 0}
    _end_own_group(proc, child)
    deadline = time.monotonic() + 5
    while shell_process.unsettled_tracked_children() is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert shell_process.unsettled_tracked_children() is None, "a measured empty group is settled"


def test_an_unmeasured_dead_root_stays_unconfirmed(registry, monkeypatch):
    """No containment record (nothing measured holds its tree): its root's exit is never the tree's."""
    exited = _Child(424242, returncode=0)  # published, but neither a group nor a Job was recorded for it
    shell_process._active_subprocesses.add(exited)
    assert shell_process._tree_remains(exited) is None
    assert shell_process.kill_all_tracked_subprocesses() == {"state": "unconfirmed", "pids": [424242],
                                                             "unpublished": 0}
    assert exited in shell_process._active_subprocesses
    assert shell_process.unsettled_tracked_children()["pids"] == [424242]


def test_windows_browser_smoke_checks_escapes_but_cleans_only_job_members(monkeypatch):
    from ouroboros import process_overload
    from tests import test_tracked_chromium_smoke as smoke

    # The old parent of 5 had the same PID as today's command. Its children are still running.
    rows = {2: (1, "run-driver"), 3: (2, "our-profile"), 4: (3, "--type=renderer"),
            5: (1, "old system process"), 6: (5, "unrelated child"), 7: (2, "unnamed helper")}
    job, members, sent = object(), {2, 3, 4, 7}, []
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(smoke, "_process_rows", lambda: rows)
    monkeypatch.setattr(process_overload, "_in_job", lambda pid, handle: handle is job and pid in members)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda pid: f"win-filetime:{pid}")
    monkeypatch.setattr(smoke, "_gone", lambda *_: False)
    monkeypatch.setattr(platform_layer, "force_kill_pid", sent.append)
    tree = smoke._tree(1, "our-profile", job)
    assert set(smoke._outliving(tree, 0)) == members
    smoke._end_leftovers(tree)
    assert set(sent) == members
    for pid in (2, 3, 4):
        members.remove(pid)
        with pytest.raises(AssertionError, match="outside the command's Job"):
            smoke._tree(1, "our-profile", job)
        members.add(pid)


@pytest.mark.parametrize(("birth", "current", "signals"), [
    ("born", "born", [424242]), ("born", "reused", []), ("", "born", []), ("born", "", []),
])
def test_browser_smoke_cleanup_signals_only_a_positive_matching_birth(monkeypatch, birth, current, signals):
    from tests import test_tracked_chromium_smoke as smoke

    sent = []
    monkeypatch.setattr(smoke, "_gone", lambda *_args: False)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda _pid: current)
    monkeypatch.setattr(platform_layer, "force_kill_pid", sent.append)
    if not birth or not current:
        with pytest.warns(RuntimeWarning, match="birth identity unavailable"):
            smoke._end_leftovers({424242: ("synthetic owned process", birth)})
    else:
        smoke._end_leftovers({424242: ("synthetic owned process", birth)})
    assert sent == signals


# Windows branches, faked. ``_Child`` stands in for a Popen that created its child: weak-referenceable and
# carrying ``_child_created``, as ``subprocess.Popen`` sets it once its child exists.
class _Child:
    def __init__(self, pid, returncode=None):
        self.pid, self.returncode, self._child_created = pid, returncode, True

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


@pytest.fixture
def windows(monkeypatch):
    """The Windows branches of the tracked registry and the platform layer, over recorded fakes."""
    calls = types.SimpleNamespace(events=[], refuse=set(), stuck=set(), no_job=False, terminated=[], closed=[],
                                  requests=[], refused_request=None, walks=[], running={})
    monkeypatch.setattr(shell_process, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)

    def create(**kwargs):
        calls.events.append(("create", kwargs))
        return None if calls.no_job else "job"

    def assign(job, pid):
        calls.events.append(("assign", job, pid))
        return pid not in calls.refuse

    def resume(pid):
        calls.events.append(("resume", pid))
        return pid not in calls.stuck

    def terminate(job, exit_code=1):
        if job is not None:
            calls.terminated.append(job)
        return ""

    def request(proc, **kw):
        calls.requests.append(proc.pid)
        if calls.refused_request:
            return {"pid": proc.pid, "requested": False, "scope": "job", "error": calls.refused_request}
        return platform_layer.request_process_tree_kill(proc, **kw)

    monkeypatch.setattr(shell_process, "create_kill_on_close_job", create)
    monkeypatch.setattr(shell_process, "assign_pid_to_job", assign)
    monkeypatch.setattr(shell_process, "resume_process", resume)
    monkeypatch.setattr(shell_process, "close_job", lambda job: calls.closed.append(job) or "")
    monkeypatch.setattr(platform_layer, "terminate_job", terminate)
    monkeypatch.setattr(platform_layer, "kill_pid_tree", lambda pid, **kw: calls.walks.append((pid, kw)))
    monkeypatch.setattr(shell_process, "request_process_tree_kill", request)
    monkeypatch.setattr(shell_process, "job_has_running_member", lambda job: calls.running.get(job, False))
    return calls


def _born(monkeypatch, windows, pid, kind=shell_process._ContainedPopen):
    """``_ContainedPopen``'s own birth over a faked CreateProcess, which here only names the new child."""
    def create_process(self, *args, **kwargs):
        windows.events.append(("spawn", args, kwargs))
        self.pid = pid

    monkeypatch.setattr(subprocess.Popen, "_execute_child", create_process)
    child = object.__new__(kind)  # Popen.__init__ refuses creationflags off Windows
    child._execute_child("argv", creationflags=0x4)
    return child


def test_windows_a_tracked_child_is_born_suspended_into_its_own_job_then_resumed(windows, monkeypatch):
    child = _born(monkeypatch, windows, 9100)
    assert [event[0] for event in windows.events] == ["spawn", "create", "assign", "resume"]
    assert windows.events[1] == ("create", {"kill_on_close": False}), "no breakaway; leftovers outlive the command"
    assert windows.events[2:] == [("assign", "job", 9100), ("resume", 9100)], "its Job holds it before it runs"
    assert child._ouroboros_job == "job" and shell_process._tree_remains(child) is False
    del child
    gc.collect()
    assert windows.closed == ["job"], "its Job handle closes with its Popen"


def test_windows_a_child_asked_to_close_with_this_process_is_born_into_a_job_that_does(windows, monkeypatch):
    """A skill's helper ends with its server; a command's leftovers do not."""
    _born(monkeypatch, windows, 9150, shell_process._ClosingPopen)
    assert windows.events[1] == ("create", {"kill_on_close": True})
    asked = []
    monkeypatch.setattr(shell_process, "_ClosingPopen", lambda *args, **kwargs: asked.append((args, kwargs)))
    shell_process.contained_popen(subprocess.Popen, ["cmd"], kill_on_close=True)
    assert asked == [((["cmd"],), {"creationflags": 0x4})]


@pytest.mark.parametrize("failure", ["no Job", "assignment refused"])
def test_windows_a_child_without_its_own_job_still_runs_and_its_tree_stays_unknown(windows, monkeypatch, failure):
    windows.no_job = failure == "no Job"
    windows.refuse.add(9200)
    child = _born(monkeypatch, windows, 9200)
    assert windows.events[-1] == ("resume", 9200), "it runs"
    assert ("assign", "job", 9200) in windows.events or windows.no_job
    assert windows.closed == [None if windows.no_job else "job"], "a Job that holds nothing is not kept"
    assert "_ouroboros_job" not in child.__dict__
    assert shell_process._tree_remains(child) is None, "a child born outside a Job is never measured clean"


def test_a_held_popen_init_still_bears_the_child_through_the_subclass(windows, monkeypatch):
    """``_held_popen`` (``test_tracked_command_publication``) replaces ``Popen.__init__`` and holds after the
    original returns. The original calls ``self._execute_child``, so the birth override has already run: a held
    child is contained and resumed before the hold. A real spawn on this interpreter; only the Job calls are faked."""
    original = subprocess.Popen.__init__

    def held(popen, *args, **kwargs):
        original(popen, *args, **kwargs)
        windows.events.append(("held", popen.pid))

    monkeypatch.setattr(subprocess.Popen, "__init__", held)
    child = shell_process._ContainedPopen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)
    try:
        assert windows.events == [("create", {"kill_on_close": False}), ("assign", "job", child.pid),
                                  ("resume", child.pid), ("held", child.pid)]
        assert child._ouroboros_job == "job"
    finally:
        child.wait(timeout=30)


@pytest.mark.parametrize(("refused", "says"), [
    (None, "could not be resumed; its end was requested before it ran"),
    ("TerminateJobObject returned false", r"could not be resumed; its end is unconfirmed \(TerminateJobObject"),
])
def test_windows_a_child_that_cannot_be_resumed_never_runs_and_its_start_is_refused(registry, windows, monkeypatch,
                                                                                refused, says):
    """The refusal says what the end request proved: a request at best, never an observed end."""
    windows.stuck.add(9300)
    windows.refused_request = refused
    with pytest.raises(OSError, match=says) as caught:
        _born(monkeypatch, windows, 9300)
    assert [event[0] for event in windows.events] == ["spawn", "create", "assign", "resume"]
    assert windows.requests == [9300], "its end goes through its own Job; it is never resumed"
    [child] = shell_process._active_subprocesses
    assert child.pid == 9300 and child._ouroboros_job == "job", "failed construction keeps the created child"
    assert caught.value.process_not_started is False


def test_a_failed_resume_preserves_created_child_provenance_through_the_command(monkeypatch):
    error = OSError("created child could not be resumed")
    error.process_not_started = False

    def failed(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(shell_process, "contained_popen", failed)
    with pytest.raises(OSError) as caught:
        shell_process._tracked_subprocess_run(["never-spawned"])
    assert caught.value is error and error.process_not_started is False


def test_the_door_bears_only_the_stdlib_popens_windows_children_suspended(windows, monkeypatch):
    born, direct = [], []

    class Genuine:  # the stdlib class's identity, without a CreateProcess on this host
        def __init__(self, *args, **kwargs):
            direct.append((args, kwargs))

    class Contained:
        def __init__(self, *args, **kwargs):
            born.append((args, kwargs))

    class Wrapper(Genuine):  # a test's subclass: not the stdlib class itself
        pass

    monkeypatch.setattr(shell_process, "_GENUINE_POPEN", Genuine)
    monkeypatch.setattr(shell_process, "_ContainedPopen", Contained)
    shell_process.contained_popen(Genuine, ["cmd"], stdout=-1, creationflags=0x08000200)
    shell_process.contained_popen(Genuine, ["cmd"], creationflags=0x08000000)  # hidden, in the caller's own group
    shell_process.contained_popen(Genuine, ["cmd"])
    assert born == [((["cmd"],), {"stdout": -1, "creationflags": 0x08000200 | 0x4}),
                    ((["cmd"],), {"creationflags": 0x08000000 | 0x4}),
                    ((["cmd"],), {"creationflags": 0x4})] and direct == [], (
        "CREATE_SUSPENDED alone joins the producer's own flags: no new process group (0x200) appears")
    assert shell_process.contained_popen(lambda *a, **k: direct.append((a, k)) or "patched", ["cmd"],
                                         creationflags=0x200) == "patched", "a patched name keeps intercepting"
    shell_process.contained_popen(Wrapper, ["cmd"], creationflags=0x200)
    monkeypatch.setattr(shell_process, "IS_WINDOWS", False)
    monkeypatch.setattr(shell_process, "_RetainedPopen", Genuine)
    shell_process.contained_popen(Genuine, ["cmd"], start_new_session=True)
    assert direct == [((["cmd"],), {"creationflags": 0x200})] * 2 + [((["cmd"],), {"start_new_session": True})]
    assert len(born) == 3, "only the stdlib Popen's Windows children are born suspended"


def test_windows_a_born_contained_child_published_into_panic_is_requested_through_its_job(registry, windows,
                                                                                          monkeypatch):
    """Panic lands while the start is inside its Popen: the starter's request ends the child's whole Job."""
    monkeypatch.setattr(shell_process, "request_process_tree_kill", platform_layer.request_process_tree_kill)
    child = _Child(9400)
    child._ouroboros_job = "job"
    with shell_process.tracked_start() as publish:
        shell_process._panic_requested = True  # Panic, while this start was admitted and inside its Popen
        publish(child)
        started = time.monotonic()
    assert time.monotonic() - started < 0.5, "the request never waits"
    assert windows.terminated == ["job"], "the starter's request ended its whole Job, not its root alone"
    assert shell_process._spawning_subprocesses == 0


def test_windows_panic_request_ends_a_tracked_childs_job(windows):
    child = _Child(4000)
    child._ouroboros_job = "job-4"
    assert platform_layer.request_process_tree_kill(child) == {"pid": 4000, "requested": True, "scope": "job"}
    assert windows.terminated == ["job-4"]


def test_windows_tree_kill_ends_the_childs_own_job_before_any_parent_chain_walk(windows, monkeypatch):
    child = _Child(5000)
    child._ouroboros_job = "job-5"
    platform_layer.kill_process_tree(child)
    assert windows.terminated == ["job-5"] and windows.walks == [], "no taskkill /T walk past a live Job stop"
    platform_layer.kill_process_tree(child, exclude_pids={5001})
    assert windows.walks == [(5000, {"exclude_pids": {5001}, "include_process_group": True})]
    monkeypatch.setattr(platform_layer, "terminate_job", lambda job, exit_code=1: "TerminateJobObject failed")
    platform_layer.kill_process_tree(child)
    assert windows.walks == [(5000, {"exclude_pids": {5001}, "include_process_group": True})], \
        "a failed Job may request the root HANDLE, never walk a possibly recycled PID"


@pytest.mark.parametrize(("job", "job_runs", "expected"), [
    ("job-6", False, False),
    ("job-6", True, True),
    ("job-6", None, None),   # an unreadable Job
    (None, False, None),     # born outside a Job
])
def test_windows_settlement_reads_only_the_childs_own_job(windows, job, job_runs, expected):
    windows.running["job-6"] = job_runs
    child = _Child(6000, returncode=1)
    if job is not None:
        child._ouroboros_job = job
    assert shell_process._tree_remains(child) is expected


def test_windows_stop_ends_a_dead_roots_job_and_confirms_only_its_measured_end(registry, windows):
    child = _Child(7000, returncode=1)
    child._ouroboros_job = "job-7"
    windows.running["job-7"] = True
    shell_process._active_subprocesses.add(child)
    report = shell_process.kill_all_tracked_subprocesses()
    assert windows.terminated == ["job-7"], "a dead root's still-running Job is ended"
    assert report == {"state": "unconfirmed", "pids": [7000], "unpublished": 0}, report
    windows.running["job-7"] = False
    assert shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 1) is None
    assert child not in shell_process._active_subprocesses


def test_job_membership_reads_each_listed_member_by_exit_code(monkeypatch):
    """The native read behind ``_tree_remains`` on Windows: listed members by exit code, never the list size."""
    class ProcessIdList(ctypes.Structure):  # the ABI layout (``platform_win32_abi``) on any host
        _fields_ = [("NumberOfAssignedProcesses", ctypes.c_uint32), ("NumberOfProcessIdsInList", ctypes.c_uint32),
                    ("ProcessIdList", ctypes.c_size_t * 1024)]

    listing = {"ok": True, "pids": []}
    seen = []

    def query(job, info_class, buffer, size, returned):
        seen.append((job, info_class, size))
        listed = buffer._obj
        listed.NumberOfAssignedProcesses = listed.NumberOfProcessIdsInList = len(listing["pids"])
        for index, pid in enumerate(listing["pids"]):
            listed.ProcessIdList[index] = pid
        return listing["ok"]

    states = {1: "exited", 2: "running", 3: "no_such_pid", 4: "denied"}
    monkeypatch.setattr(platform_layer, "ctypes", ctypes, raising=False)
    monkeypatch.setattr(platform_layer, "_JOBOBJECT_BASIC_PROCESS_ID_LIST", ProcessIdList, raising=False)
    monkeypatch.setattr(platform_layer, "_JOBOBJECTINFOCLASS_PROCESS_ID_LIST", 3, raising=False)
    monkeypatch.setattr(platform_layer, "_kernel32", types.SimpleNamespace(QueryInformationJobObject=query),
                        raising=False)
    monkeypatch.setattr(platform_layer, "_windows_process_state", states.__getitem__)
    for pids, expected in (([1, 2], True), ([1, 3], False), ([], False), ([1, 4], None)):
        listing["pids"] = pids
        assert platform_layer.job_has_running_member("job") is expected, pids
    listing["ok"] = False
    assert platform_layer.job_has_running_member("job") is None, "an unreadable Job is unknown, never empty"
    assert {entry[:2] for entry in seen} == {("job", 3)} and {entry[2] for entry in seen} == {
        ctypes.sizeof(ProcessIdList)}


def test_a_tracked_childs_job_refuses_breakaway_which_msys2_reads_before_its_spawns(monkeypatch):
    """MSYS2 adds CREATE_BREAKAWAY_FROM_JOB when the immediate Job has BREAKAWAY_OK or SILENT_BREAKAWAY_OK."""
    class Basic(ctypes.Structure):
        _fields_ = [("LimitFlags", ctypes.c_uint32)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic)]

    flags = []

    def set_information(handle, info_class, info, size):
        flags.append(info._obj.BasicLimitInformation.LimitFlags)
        return 1

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    for name, value in (("ctypes", ctypes), ("_ExtendedLimitInfo", Extended), ("_INVALID_HANDLE_VALUE", -1),
                        ("_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", 0x2000), ("_JOB_OBJECT_LIMIT_BREAKAWAY_OK", 0x800),
                        ("_JOBOBJECTINFOCLASS_EXTENDED", 9),
                        ("_kernel32", types.SimpleNamespace(CreateJobObjectW=lambda *a: 77,
                                                            SetInformationJobObject=set_information))):
        monkeypatch.setattr(platform_layer, name, value, raising=False)
    assert platform_layer.create_kill_on_close_job(kill_on_close=False) == 77
    assert platform_layer.create_kill_on_close_job() == 77
    assert platform_layer.create_kill_on_close_job(allow_breakaway=True) == 77
    assert flags == [0, 0x2000, 0x2000 | 0x800], "a tracked child's Job sets neither breakaway flag"
