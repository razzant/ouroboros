"""Owner death, age and kernel ownership are separate lock observations."""

import os
import stat
import subprocess
import sys
import time
from functools import partial
from unittest.mock import Mock

import pytest

from ouroboros import platform_layer as platform
from ouroboros import platform_lock_stamp
from tests._platform_locks import refuse_creates, refuse_evictions


@pytest.mark.parametrize("age", [0, 120], ids=["fresh", "old"])
def test_dead_owner_recovery_keeps_kernel_exclusion(tmp_path, monkeypatch, age):
    lock = tmp_path / "state.lock"
    fd = platform.acquire_exclusive_file_lock(lock, metadata="pid=424242\n")
    assert fd is not None
    try:
        os.utime(lock, (time.time() - age,) * 2)
        monkeypatch.setattr(platform, "pid_provably_gone", lambda pid: True)
        assert platform.acquire_exclusive_file_lock(
            lock, timeout_sec=0.1, stale_sec=90, owner_aware_stale=True,
        ) is None
        assert lock.read_text() == "pid=424242\n"
    finally:
        platform.release_exclusive_file_lock(lock, fd)


@pytest.mark.parametrize("metadata,owner_aware", [("unknown\n", True), ("pid=424242\n", False)])
def test_unproven_or_unrequested_owner_recovery_keeps_age_grace(tmp_path, monkeypatch, metadata, owner_aware):
    lock = tmp_path / "state.lock"
    lock.write_text(metadata)
    monkeypatch.setattr(platform, "pid_provably_gone", lambda pid: True)
    assert platform.acquire_exclusive_file_lock(
        lock, timeout_sec=0.1, stale_sec=90, owner_aware_stale=owner_aware,
    ) is None
    assert lock.read_text() == metadata
    os.utime(lock, (0, 0))
    fd = platform.acquire_exclusive_file_lock(
        lock, timeout_sec=1, stale_sec=90, owner_aware_stale=owner_aware,
    )
    assert fd is not None
    platform.release_exclusive_file_lock(lock, fd)


@pytest.mark.parametrize("enforced", [False, True])
def test_only_a_completed_released_kernel_hold_shortens_ordinary_expiry(tmp_path, monkeypatch, enforced):
    lock = tmp_path / "review.lock"
    lock.write_bytes(b"pid=424242\n")
    monkeypatch.setattr(platform, "kernel_file_locks_enforced", lambda path: enforced)
    take = partial(platform.acquire_exclusive_file_lock, lock, timeout_sec=0, recover_released=True)
    monkeypatch.setattr(platform, "pid_provably_gone", lambda pid: True)
    assert take() is None  # apparent death cannot cut short a fresh writer's grace
    monkeypatch.setattr(platform, "pid_provably_gone", lambda pid: False)
    os.utime(lock, (0, 0))
    fd = take()  # a reused PID cannot extend the original expiry
    assert fd is not None
    try:
        assert platform_lock_stamp.read(lock.read_bytes(), windows=platform.IS_WINDOWS)[2] is enforced
        assert take() is None  # the original holder still excludes us
    finally:
        if enforced:
            platform.file_unlock(fd)
        os.close(fd)  # leave the new, fresh sidecar behind
    monkeypatch.setattr(platform, "kernel_file_locks_enforced", lambda path: False)
    assert take() is None  # even a completed marker cannot serve on a lockless volume
    monkeypatch.setattr(platform, "kernel_file_locks_enforced", lambda path: True)
    recovered = take()
    assert (recovered is not None) is enforced  # only the marked leftover is recoverable
    platform.release_exclusive_file_lock(lock, recovered)


@pytest.mark.parametrize("stamped, taken", [("another", True), ("its own", False), ("", False)])
def test_a_number_that_lives_again_frees_the_lock_of_the_dead_one(tmp_path, monkeypatch, stamped, taken):
    """On the name tier, a different measured birth distinguishes PID reuse from a living writer."""
    monkeypatch.setattr(platform, "kernel_file_locks_enforced", lambda path: False)
    monkeypatch.setattr(platform, "_BIRTH_IN_STAMP", True)
    path = tmp_path / "settings.lock"
    os.close(platform.acquire_exclusive_file_lock(path, timeout_sec=0, owner_aware_stale=True))  # died: the file stays
    stamp = path.read_bytes()
    number, birth, _written = stamp.split()
    assert number == b"pid=%d" % os.getpid() and birth.startswith(b"birth=") and len(birth) > 6
    other = birth[:-1] + (b"1" if birth.endswith(b"0") else b"0")
    path.write_bytes(stamp.replace(birth, {"another": other, "its own": birth, "": b"by=an-earlier-version"}[stamped]))
    fd = platform.acquire_exclusive_file_lock(path, timeout_sec=0, stale_sec=0, owner_aware_stale=True)
    platform.release_exclusive_file_lock(path, fd)
    assert (fd is not None) is taken


def test_a_process_asks_for_its_own_birth_until_it_is_told_and_for_anothers_each_time(monkeypatch):
    """Every lock on Windows stamps its writer's birth, and each one asked the system for it anew."""
    from ouroboros import process_identity

    own, other, asked = os.getpid(), os.getpid() + 1, []
    answers = {own: iter([None, "win-filetime:7"]), other: iter(f"win-filetime:{n}" for n in (20, 21, 22))}
    monkeypatch.setattr(process_identity, "_OWN", (0, ""))
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda pid: asked.append(pid) or next(answers[pid]))
    assert [platform._birth(own) for _look in range(4)] == ["", *["win-filetime:7"] * 3]  # no answer is not kept
    assert [platform._birth(other) for _look in range(2)] == ["win-filetime:20", "win-filetime:21"]
    monkeypatch.setattr(os, "getpid", lambda: other)  # a fork: its own birth, never its parent's
    assert [platform._birth(other) for _look in range(2)] == ["win-filetime:22"] * 2
    assert asked == [own, own, other, other, other]


def test_fresh_lock_of_reaped_process_is_recovered_within_caller_budget(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=10)
    assert not platform.pid_is_alive(child.pid)
    lock = tmp_path / "usage_attempts.lock"
    lock.write_text(f"pid={child.pid}\n")
    started = time.monotonic()
    fd = platform.acquire_exclusive_file_lock(
        lock, timeout_sec=2, stale_sec=90, owner_aware_stale=True,
    )
    assert fd is not None
    try:
        assert time.monotonic() - started < 2
        assert f"pid={os.getpid()}" in lock.read_text()
    finally:
        platform.release_exclusive_file_lock(lock, fd)


@pytest.mark.parametrize(("windows", "creation"), [
    pytest.param(True, FileExistsError, id='windows-FileExistsError'),
    pytest.param(True, PermissionError, id='windows-PermissionError'),
    pytest.param(False, PermissionError, id='posix-PermissionError'),
])
def test_a_name_that_refuses_its_probe_mid_release_is_contention_only_on_windows(
        tmp_path, monkeypatch, creation, windows):
    """Windows refuses to open a name while its holder deletes it (delete pending, or the
    deleter's handle shares no access), so a pre-send accounting wait must re-contend.
    The same refusal on POSIX stays a permission failure that fails closed."""
    lock = tmp_path / "usage_attempts.lock"
    opened = os.open

    def releasing_holder(path, flags, *args, **kwargs):
        if str(path) != str(lock):
            return opened(path, flags, *args, **kwargs)
        if flags & os.O_CREAT:
            raise creation(17 if creation is FileExistsError else 13, "held")
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(platform, "kernel_file_locks_enforced", lambda path: True)
    monkeypatch.setattr(platform, "IS_WINDOWS", windows)
    monkeypatch.setattr(os, "open", releasing_holder)
    outcome = {}
    assert platform.acquire_exclusive_file_lock(lock, timeout_sec=0.1, outcome=outcome) is None
    assert outcome == {"reason": "contention" if windows else "permission", "errno": 13}


@pytest.mark.parametrize("code, refusals, reason, creates", [
    (5, 1, "acquired", 2), (5, 99, "permission", 5), (None, 99, "permission", 5),
    (32, 99, "contention", 1), (33, 99, "contention", 1),
])
def test_a_zero_wait_writer_can_require_proof_of_windows_contention(tmp_path, monkeypatch, code, refusals, reason, creates):
    lock, outcome = tmp_path / "queue.lock", {}
    seen = refuse_creates(monkeypatch, lock, refusals)
    pauses = []
    monkeypatch.setattr(platform.time, "sleep", pauses.append)
    opened = os.open

    def deny_probe(path, flags, *args, **kwargs):
        if str(path) == str(lock) and not flags & os.O_CREAT:
            error = PermissionError(13, "Permission denied")
            error.winerror = code
            raise error
        return opened(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny_probe)
    fd = platform.acquire_exclusive_file_lock(lock, timeout_sec=0, confirm_contention=True, outcome=outcome)
    try:
        assert (outcome["reason"], seen) == (reason, ["create"] * creates)
        assert (fd is not None) == (reason == "acquired")
        if reason == "contention":  # a sharing/lock violation is already proof
            assert not pauses
        else:
            assert len(pauses) == creates - 1 and min(pauses) >= 0.01 and sum(pauses) <= 0.1
    finally:
        platform.release_exclusive_file_lock(lock, fd)


def test_only_the_opted_in_writer_waits_out_a_pending_windows_delete(tmp_path, monkeypatch):
    """Create and probe both see ACCESS_DENIED until the last handle closes."""
    lock, outcome, pauses = tmp_path / "queue.lock", {}, []
    refuse_creates(monkeypatch, lock, 0)
    opened = os.open

    def pending(path, flags, *args, **kwargs):
        if str(path) == str(lock) and sum(pauses) < 0.035:
            error = PermissionError(13, "access denied")
            error.winerror = 5
            raise error
        return opened(path, flags, *args, **kwargs)

    monkeypatch.setattr(platform.time, "sleep", pauses.append)
    monkeypatch.setattr(os, "open", pending)
    take = partial(platform.acquire_exclusive_file_lock, lock, timeout_sec=0, outcome=outcome)
    assert take() is None and outcome["reason"] == "contention" and not pauses
    fd = take(confirm_contention=True)
    try:
        assert fd is not None and outcome["reason"] == "acquired" and 0.035 <= sum(pauses) <= 0.1
    finally:
        platform.release_exclusive_file_lock(lock, fd)


def test_an_unreadable_lock_identity_is_never_proof_of_a_holder(tmp_path, monkeypatch):
    lock, outcome = tmp_path / "queue.lock", {}
    seen = refuse_creates(monkeypatch, lock, 1, b"pid=1\n")
    monkeypatch.setattr(platform, "_lock_identity", lambda fd: ())
    assert platform.acquire_exclusive_file_lock(lock, timeout_sec=0, confirm_contention=True, outcome=outcome) is None
    assert seen == ["create"] and outcome["reason"] == "identity_unreadable" and lock.read_bytes() == b"pid=1\n"


@pytest.mark.parametrize(("windows", "timeout", "refusals", "left", "asked", "reason", "code"), [
    pytest.param(True, 0, 1, None, ["create"] * 2, "acquired", None, id="windows-deleted"),
    pytest.param(True, 0, 1, b"pid=1 ts=0\n", ["create"] * 2, "contention", None, id="windows-next-holder"),
    pytest.param(True, 0, 1, b"", ["create"] * 2, "contention", None, id="windows-next-holder-unstamped"),
    pytest.param(True, 0, 1, b"pid=424242\n", ["create"] * 2, "acquired", None, id="windows-dead-owner"),
    pytest.param(True, 0, 99, None, ["create"] * 5, "permission", 13, id="windows-denied"),
    pytest.param(True, 0, 99, b"pid=1 ts=0\n", ["create"] * 5, "permission", 13, id="windows-denied-readable"),
    pytest.param(True, 3, 1, None, ["create", "sleep", "create"], "acquired", None, id="windows-keeps-its-poll"),
    pytest.param(True, 1.5, 99, None, ["create"], "permission", 13, id="windows-deadline-passes-in-the-probe"),
    pytest.param(False, 0, 99, None, ["create"], "unknown", 2, id="posix-denied"),
    pytest.param(False, 0, 99, b"pid=1 ts=0\n", ["create"], "permission", 13, id="posix-denied-readable"),
])
def test_only_a_new_create_tells_a_finished_deletion_from_a_denied_folder(
        tmp_path, monkeypatch, windows, timeout, refusals, left, asked, reason, code):
    """Windows refuses a create alike while the last holder's name is being deleted and in a folder that denies
    creation (#5385). When the probe then finds the name gone or readable, a call that does not wait repeats the
    create at once, and a refusal that lasts is reported as the create's own. A call that waits keeps its poll and its
    deadline; on POSIX one create decides."""
    lock, outcome = tmp_path / "queue.lock", {}
    seen = refuse_creates(monkeypatch, lock, refusals, left, windows=windows)
    fd = platform.acquire_exclusive_file_lock(lock, timeout_sec=timeout, owner_aware_stale=True, outcome=outcome)
    assert (outcome, seen) == ({"reason": reason, "errno": code}, asked)
    assert (fd is not None) == (reason == "acquired")
    platform.release_exclusive_file_lock(lock, fd)


@pytest.mark.parametrize(("step", "error", "winerror", "reason"), [
    ("os.read", PermissionError(13, "Permission denied"), None, "permission"),
    ("os.read", PermissionError(13, "Permission denied"), 32, "permission"),
    ("pid_provably_gone", PermissionError(13, "Permission denied"), 5, "permission"),
    ("pid_provably_gone", FileNotFoundError(2, "No such file or directory"), 2, "unknown"),
    ("file_lock_exclusive_nb", OSError(5, "Input/output error"), None, "kernel_refused"),
])
def test_a_failure_after_the_probe_opened_is_reported_as_itself(tmp_path, monkeypatch, step, error, winerror, reason):
    """A failure inside the open probe is its own answer, whatever its type and even with a failed deletion's WinError:
    here in reading the file, in judging its dead owner or in taking its kernel lock. The refused create is not repeated
    over it, and the file stays."""
    error.winerror = winerror
    lock, outcome = tmp_path / "queue.lock", {}
    seen = refuse_creates(monkeypatch, lock, 99, b"pid=424242\n")
    monkeypatch.setattr(platform, "kernel_file_locks_enforced", lambda path: True)
    monkeypatch.setattr(f"{platform.__name__}.{step}", Mock(side_effect=error))
    assert platform.acquire_exclusive_file_lock(lock, timeout_sec=0, owner_aware_stale=True, outcome=outcome) is None
    assert (outcome, seen) == ({"reason": reason, "errno": error.errno}, ["create"])
    assert lock.read_bytes() == b"pid=424242\n"


@pytest.mark.parametrize(("windows", "timeout", "refusals", "asked", "reason", "code"), [
    pytest.param(True, 1.5, [], ["create"] * 2, "acquired", None, id="windows-evicted-past-the-deadline"),
    pytest.param(True, 1.5, [(2, 2)], ["create"], "contention", 2, id="windows-deleted-first-past-the-deadline"),
    pytest.param(True, 3, [(2, 2)], ["create", "sleep", "create"], "acquired", None, id="windows-deleted-first-polls"),
    pytest.param(True, 0, [(2, 2)], ["create"], "contention", 2, id="windows-deleted-first"),
    pytest.param(False, 0, [(2, None)], ["create"], "contention", 2, id="posix-deleted-first",
                 marks=pytest.mark.skipif(platform.IS_WINDOWS, reason="Windows keeps a file while its probe is open")),
    pytest.param(True, 0, [(13, 32)], ["create"], "contention", 13, id="windows-open-elsewhere"),
    pytest.param(True, 0, [(13, 5)], ["create"] * 3, "acquired", None, id="windows-deletion-under-way"),
    pytest.param(True, 0, [(13, 5)] * 4, ["create"] * 6, "acquired", None, id="windows-evicted-at-the-last-repeat"),
    pytest.param(True, 0, [(13, 5)] * 99, ["create"] * 5, "permission", 13, id="windows-denied"),
    pytest.param(True, 0, [(13, None)], ["create"], "permission", 13, id="windows-refused-without-a-winerror"),
    pytest.param(False, 0, [(13, None)], ["create"], "permission", 13, id="posix-denied"),
    pytest.param(False, 0, [(5, None)], ["create"], "unknown", 5, id="posix-failed"),
])
def test_an_eviction_lost_to_another_reclaimer_is_contention_and_a_denied_one_is_not(
        tmp_path, monkeypatch, windows, timeout, refusals, asked, reason, code):
    """Two waiters may judge one dead owner at once (#5385). Only the one whose deletion succeeds creates its own file
    at once, past its deadline too. The other finds the file open elsewhere (WinError 32) or already gone, which is
    contention: it polls inside its deadline, and a call that does not wait asks again next time. WinError 5 covers
    both a deletion under way and a file nobody may delete, so a call that does not wait repeats four times, then
    reports the denial. Any other refusal, one without a WinError too, is its own answer at once."""
    lock, outcome = tmp_path / "queue.lock", {}
    lock.write_bytes(b"pid=424242\n")
    seen = refuse_creates(monkeypatch, lock, 0, windows=windows)
    refuse_evictions(monkeypatch, lock, refusals)
    take = partial(platform.acquire_exclusive_file_lock, lock, timeout_sec=timeout, owner_aware_stale=True,
                   outcome=outcome)
    fd = take()
    assert (outcome, seen) == ({"reason": reason, "errno": code}, asked)
    if reason == "contention":
        fd = take()
    assert (fd is not None) == (reason in ("contention", "acquired"))
    platform.release_exclusive_file_lock(lock, fd)


@pytest.mark.skipif(not platform.IS_WINDOWS, reason="Windows itself refuses these deletions")
def test_windows_refuses_to_evict_a_stale_lock_open_elsewhere_or_read_only(tmp_path, monkeypatch):
    """The real refusals behind the cases above: a second descriptor, as another waiter's probe holds one, is
    contention until it closes; a file nobody may delete is a denial."""
    lock, outcome = tmp_path / "queue.lock", {}
    lock.write_bytes(b"pid=424242\n")
    monkeypatch.setattr(platform, "pid_provably_gone", lambda pid: True)
    take = partial(platform.acquire_exclusive_file_lock, lock, timeout_sec=0, owner_aware_stale=True, outcome=outcome)
    probe = os.open(str(lock), os.O_RDONLY)
    try:
        assert take() is None and outcome == {"reason": "contention", "errno": 13}
    finally:
        os.close(probe)
    lock.chmod(stat.S_IREAD)
    try:
        assert take() is None and outcome == {"reason": "permission", "errno": 13}
    finally:
        lock.chmod(stat.S_IREAD | stat.S_IWRITE)
    fd = take(timeout_sec=2)
    assert fd is not None
    platform.release_exclusive_file_lock(lock, fd)
