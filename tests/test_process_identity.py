"""Validated kernel birth identity for death proof, and its macOS reader.

Portable: the token grammar and the one comparison death proof may use, two
validated tokens of one kind that differ. Native macOS (skipped elsewhere): the
``sysctl`` ABI, and the ``waitid`` status beside it, against real processes this
module spawns and reaps itself, since no fixture can prove a struct layout.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import time

import pytest

from ouroboros import platform_darwin_abi, platform_layer
from ouroboros.process_identity import (
    birth_identity,
    different_birth,
    observe_process,
    process_kernel_birth,
    same_birth,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_BOOT = "0123456789abcdef0123456789abcdef"
_DARWIN_TOKEN = re.compile(r"darwin-start:[0-9]+\.[0-9]{6}")
# One token per validated kind, and an unequal token of the same kind.
_KINDS = {
    "darwin": ("darwin-start:1793143271.251840", "darwin-start:1793143271.251841"),
    "windows": ("win-filetime:134058912345678901", "win-filetime:134058912345678902"),
    "linux_boot": (f"812.{_BOOT}", f"811.{_BOOT}"),
    "ticks": ("812", "811."),
}


@pytest.mark.parametrize("token,identity", [
    ("darwin-start:1793143271.251840", ("darwin", 1793143271, 251840)),
    (f"812.{_BOOT}", ("linux_boot", 812, _BOOT)),
    ("812.", ("ticks", 812)),
])
def test_each_validated_kind_parses(token, identity):
    assert birth_identity(token) == identity


@pytest.mark.parametrize("text", [
    "", "darwin-start:", "вторник, 27 октября 2026 г. 11:57:40",  # the same field under a Russian locale
    b"812",
])
def test_unvalidated_text_is_no_identity_and_proves_nothing(text):
    assert birth_identity(text) is None
    for token, other in _KINDS.values():
        assert different_birth(text, token) is False and different_birth(token, text) is False
        assert different_birth(other, token) is True  # the same comparison of validated tokens still proves


@pytest.mark.parametrize("live,recorded,different", [
    ("darwin-start:1793143271.251840", "darwin-start:1793143272.251840", True),   # another second
    ("darwin-start:1793143271.251840", "darwin-start:1793143271.251840", False),
    ("win-filetime:1300", "win-filetime:1300", False),
    (f"812.{_BOOT}", f"812.{_BOOT}", False),
    ("812.", "812", False),  # one identity, two spellings
    ("Wed Oct 28 14:38:55 2026", "Wed Oct 28 03:53:55 2026", False),  # one process, two ps zones
])
def test_only_unequal_validated_tokens_of_one_kind_are_a_different_birth(live, recorded, different):
    assert different_birth(live, recorded) is different
    assert different_birth(recorded, live) is different


def test_two_kinds_never_prove_a_different_birth(subtests):
    for first in sorted(_KINDS):
        for second in sorted(_KINDS):
            with subtests.test(first=first, second=second):
                live, recorded = _KINDS[first][0], _KINDS[second][1]
                assert different_birth(live, recorded) is (first == second)
                assert different_birth(recorded, live) is (first == second)
                assert same_birth(live, recorded) is same_birth(recorded, live) is (False if first == second else None)


@pytest.mark.parametrize("first,second,same", [
    ("darwin-start:1793143271.251840", "darwin-start:1793143271.251841", False),
    (f"812.{_BOOT}", f"812.{_BOOT}", True),  # already validated kinds keep both answers
    (f"812.{_BOOT}", f"811.{_BOOT}", False),
    ("win-filetime:1300", "win-filetime:1200", False),
    ("Wed Oct 28 14:38:55 2026", "Wed Oct 28 03:53:55 2026", None),  # one process, two ps zones
    ("Wed Oct 28 14:38:55 2026", "Wed Oct 28 14:38:55 2026", None),  # an equal spelling proves nothing either
    ("darwin-start:1793143271.25184", "darwin-start:1793143271.25184", None),  # malformed twins
    ("darwin-start:1793143271.251840", "win-filetime:1300", None),
    ("darwin-start:1793143271.251840", "", None),
    ("darwin-start:1793143271.251840", None, None),
])
def test_same_birth_answers_only_for_two_validated_tokens_of_one_kind(first, second, same):
    assert same_birth(first, second) is same and same_birth(second, first) is same
    assert different_birth(first, second) is (same is False)


def test_macos_mints_only_from_the_kernel_record(monkeypatch):
    def no_fallback(_pid):
        raise AssertionError("macOS must not fall back to process_start_time")

    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", True)
    monkeypatch.setattr(platform_layer, "process_start_time", no_fallback)
    for birth, token in (((1793143271, 251840, False), "darwin-start:1793143271.251840"),
                         ((1793143271, 5, False), "darwin-start:1793143271.000005"),
                         ((1793143271, 5, True), "darwin-start:1793143271.000005")):  # a zombie keeps its birth
        monkeypatch.setattr(platform_darwin_abi, "kernel_birth", lambda _pid, birth=birth: birth)
        assert process_kernel_birth(4242) == token and birth_identity(token)[0] == "darwin"
    monkeypatch.setattr(platform_darwin_abi, "kernel_birth", lambda _pid: None)
    assert process_kernel_birth(4242) is None


@pytest.mark.parametrize("minted,expected", [
    (f"812.{_BOOT}", f"812.{_BOOT}"),
    ("812.", "812."),
    ("win-filetime:134058912345678901", "win-filetime:134058912345678901"),
    ("Tue Oct 27 14:57:17 2026", None),  # the ps wall-clock fallback is no kernel birth
    ("", None),
])
def test_other_platforms_pass_only_a_validated_process_start_time(monkeypatch, minted, expected):
    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", False)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda _pid: minted)
    assert process_kernel_birth(4242) == expected


def test_an_unreadable_start_time_is_no_birth_and_no_exception(monkeypatch):
    def broken(_pid):
        raise OSError("no /proc")

    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", False)
    monkeypatch.setattr(platform_layer, "process_start_time", broken)
    assert process_kernel_birth(4242) is None


@pytest.mark.parametrize("open_error,birth_ok,wait_result,closed,expected", [
    pytest.param(0, True, 0x102, True, "live", id="exit-code-set-but-not-signalled"),
    pytest.param(0, True, 0, True, None, id="signalled"),
    pytest.param(0, False, 0x102, True, "unknown", id="filetime-unreadable"),
    pytest.param(0, False, 0, True, None, id="signalled-no-filetime"),
    pytest.param(0, True, 0xFFFFFFFF, True, "unknown", id="wait-failed"),
    pytest.param(0, True, 0, False, "unknown", id="close-failed"),
    pytest.param(5, True, 0, True, "unknown", id="access-denied"),
    pytest.param(87, True, 0, True, None, id="absent"),
])
def test_windows_unsettled_rows_require_a_signalled_process(tmp_path, monkeypatch, open_error, birth_ok,
                                                           wait_result, closed, expected):
    import ctypes
    import json
    from types import SimpleNamespace

    from ouroboros import process_custody, process_identity
    from ouroboros.launch_custody import unsettled_rows

    class FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    pid, owner, handle = 880205, "synthetic-writer", 0x1_2345_6789
    recorded = _KINDS["windows"][0]
    creation = int(recorded.split(":")[1])
    row = dict(pid=pid, pgid=0, purpose="synthetic-writer", owner_task=owner, scope="task", kernel_birth=recorded)
    ledger = process_custody.ledger_path(tmp_path)
    ledger.parent.mkdir()
    saved = (json.dumps(row) + "\n").encode()
    ledger.write_bytes(saved)
    calls = []

    def open_process(access, inherit, target):
        calls.append(("open", access, inherit, target))
        return None if open_error else handle

    def process_times(process, created, *_):
        calls.append(("times", process))
        if birth_ok:
            created._obj.dwHighDateTime, created._obj.dwLowDateTime = divmod(creation, 2**32)
        return birth_ok

    def exit_code(process, out):
        calls.append(("exit-code", process))
        out._obj.value = 3  # the older observer sees an exit code before termination has finished
        return True

    def observe_windows(target):
        # Keep the host ABI for ownership reads and file locks.
        with monkeypatch.context() as m:
            m.setattr(platform_layer, "IS_WINDOWS", True)
            m.setattr(platform_layer, "ctypes", SimpleNamespace(
                byref=ctypes.byref, wintypes=SimpleNamespace(FILETIME=FileTime, DWORD=ctypes.c_uint32),
                get_last_error=lambda: open_error), raising=False)
            m.setattr(platform_layer, "_kernel32", SimpleNamespace(
                OpenProcess=open_process, GetProcessTimes=process_times, GetExitCodeProcess=exit_code,
                WaitForSingleObject=lambda process, timeout: calls.append(("wait", process, timeout)) or wait_result,
                CloseHandle=lambda process: calls.append(("close", process)) or closed), raising=False)
            return observe_process(target)

    monkeypatch.setattr(process_identity, "observe_process", observe_windows)
    gaps = []
    assert unsettled_rows(tmp_path, {owner}, gaps=gaps) == ([] if expected is None else [(row, expected)])
    assert gaps == []
    wanted = [("open", 0x00101000, False, pid)]
    if not open_error:
        wanted.extend([("times", handle), ("wait", handle, 0), ("close", handle)])
    assert calls == wanted
    assert ledger.read_bytes() == saved


@pytest.mark.parametrize("threads,alive", [(1, False), (2, True)])
def test_linux_zombie_leader_with_live_threads(monkeypatch, threads, alive):
    pl, darwin = platform_layer, platform_darwin_abi

    monkeypatch.setattr(pl, "IS_WINDOWS", False)
    monkeypatch.setattr(pl, "IS_LINUX", True)
    monkeypatch.setattr(darwin, "IS_DARWIN", False)
    monkeypatch.setattr(pl, "pid_provably_gone", lambda pid: False)
    monkeypatch.setattr(pl, "_BOOT_ID", "a" * 32)
    fields = [b"Z"] + [b"0"] * 16 + [str(threads).encode(), b"0", b"12345"]
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda _: b"880201 (a) b) " + b" ".join(fields))
    assert observe_process(880201) == ("12345." + "a" * 32, alive)


def test_the_darwin_reader_answers_nothing_off_macos(monkeypatch):
    assert platform_darwin_abi.IS_DARWIN is platform_layer.IS_MACOS is (sys.platform == "darwin")
    if sys.platform == "darwin":
        assert platform_darwin_abi.kernel_birth(os.getpid()) is not None  # the real platform still reads
    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", False)
    assert platform_darwin_abi.kernel_birth(os.getpid()) is None
    assert platform_darwin_abi.kernel_birth(1) is None


def _native(test):
    """Real processes on this Mac, each test's own."""
    return pytest.mark.skipif(sys.platform != "darwin", reason="native macOS sysctl ABI")(test)


def _spawn(argv, **kwargs):
    return subprocess.Popen(argv, stdin=kwargs.pop("stdin", subprocess.DEVNULL),
                            stdout=kwargs.pop("stdout", subprocess.DEVNULL), stderr=subprocess.DEVNULL, **kwargs)


def _stop(child):
    """Kill and reap exactly this child (Popen never signals a pid it already reaped)."""
    for stream in (child.stdin, child.stdout):
        if stream is not None:
            stream.close()
    child.kill()
    child.wait(10)


def _child_env(**extra):
    path = os.pathsep.join(part for part in (str(REPO_ROOT), os.environ.get("PYTHONPATH", "")) if part)
    return {**os.environ, "PYTHONPATH": path, **extra}


_SELF_TOKEN = ("import os, sys; from ouroboros.process_identity import process_kernel_birth; "
               "print(process_kernel_birth(os.getpid()), flush=True); ")


def test_darwin_local_writer_witness_is_scoped_to_the_intent_host_and_boot(monkeypatch):
    import ctypes
    import os
    from types import SimpleNamespace

    from ouroboros import platform_darwin_abi as abi

    machine, birth, volume = bytes(range(1, 17)), (100, 10, False), 17

    def host_uuid(out, wait):
        assert tuple(wait) == (0, 0)
        out.raw = machine
        return 0

    with monkeypatch.context() as patch:
        patch.setattr(abi, "IS_DARWIN", True)
        patch.setattr(abi, "kernel_birth", lambda pid: birth if pid == 1 else None)
        patch.setattr(os, "stat", lambda path: SimpleNamespace(st_dev=volume if path == "copy" else 17))
        patch.setattr(ctypes, "CDLL", lambda _name: SimpleNamespace(gethostuuid=host_uuid))
        nonce = "0" * 32
        first = abi.local_boot_witness(nonce, "copy", "common")
        assert first == abi.local_boot_witness(nonce, "copy", "common")
        assert all(len(part) == 64 and machine.hex() not in part for part in first)
        assert first[0] != abi.local_boot_witness("1" * 32, "copy", "common")[0]
        birth = (200, 20, False)
        later = abi.local_boot_witness(nonce, "copy", "common")
        assert later[0] == first[0] and later[1] != first[1]
        machine = bytes(range(17, 33))
        assert abi.local_boot_witness(nonce, "copy", "common")[0] != first[0]
        volume = 18
        assert abi.local_boot_witness(nonce, "copy", "common") is None


@_native
def test_a_spawned_child_carries_a_stable_kernel_birth_inside_its_spawn_window():
    own = process_kernel_birth(os.getpid())
    assert _DARWIN_TOKEN.fullmatch(own) and birth_identity(own)[0] == "darwin"
    before = time.time()
    child = _spawn(["/bin/sleep", "30"])
    after = time.time()
    try:
        token = process_kernel_birth(child.pid)
        sec, usec = birth_identity(token)[1:]
        # The kernel truncates to whole microseconds; a millisecond also covers float rounding.
        assert before - 0.001 <= sec + usec / 1e6 <= after + 0.001
        assert {process_kernel_birth(child.pid) for _ in range(50)} == {token}
        second = _spawn(["/bin/sleep", "30"])
        try:
            assert different_birth(process_kernel_birth(second.pid), token) is True
        finally:
            _stop(second)
    finally:
        _stop(child)


@_native
def test_a_child_spells_its_own_birth_as_the_parent_reads_it_from_another_zone_and_locale():
    child = _spawn([sys.executable, "-c", _SELF_TOKEN + "sys.stdin.read()"], stdin=subprocess.PIPE,
                   stdout=subprocess.PIPE, text=True, cwd=REPO_ROOT,
                   env=_child_env(TZ="Pacific/Chatham", LC_ALL="ru_RU.UTF-8"))
    try:
        own = child.stdout.readline().strip()
        assert _DARWIN_TOKEN.fullmatch(own), own
        assert process_kernel_birth(child.pid) == own
    finally:
        _stop(child)


@_native
def test_exec_keeps_the_birth_of_the_same_process():
    script = _SELF_TOKEN + "os.execv('/bin/sh', ['/bin/sh', '-c', 'echo exec-done; exec /bin/sleep 30'])"
    child = _spawn([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, cwd=REPO_ROOT,
                   env=_child_env())
    try:
        before_exec = child.stdout.readline().strip()
        assert child.stdout.readline().strip() == "exec-done"
        assert _DARWIN_TOKEN.fullmatch(before_exec) and process_kernel_birth(child.pid) == before_exec
    finally:
        _stop(child)


@_native
def test_another_users_process_is_readable_without_privilege():
    birth = platform_darwin_abi.kernel_birth(1)  # launchd, owned by root
    assert birth is not None and birth[0] > 0 and birth[2] is False
    assert _DARWIN_TOKEN.fullmatch(process_kernel_birth(1))
    # A C int truncates 2**32 + 1 onto pid 1; pid 0 would answer kernel_task: neither is that process.
    for pid in (2**32 + 1, 0, -1):
        assert platform_darwin_abi.kernel_birth(pid) is None and process_kernel_birth(pid) is None


@_native
def test_a_reaped_child_has_no_kernel_birth_or_another_one():
    child = _spawn(["/bin/sleep", "30"])
    try:
        recorded = platform_darwin_abi.kernel_birth(child.pid)
        assert recorded is not None and recorded[2] is False  # live: readable, not a zombie
    finally:
        _stop(child)
    after = platform_darwin_abi.kernel_birth(child.pid)
    assert after is None or after[:2] != recorded[:2]  # absent, or the pid was reused by now
    token = process_kernel_birth(child.pid)
    assert token is None or different_birth(token, f"darwin-start:{recorded[0]}.{recorded[1]:06d}")


@_native
def test_an_exited_unreaped_child_reads_as_a_zombie_with_its_birth():
    child = _spawn(["/bin/sh", "-c", "read _; exit 3"], stdin=subprocess.PIPE)
    try:
        recorded = platform_darwin_abi.kernel_birth(child.pid)
        assert recorded is not None and recorded[2] is False
        token = f"darwin-start:{recorded[0]}.{recorded[1]:06d}"
        assert observe_process(child.pid) == (token, True)
        child.stdin.close()  # the child exits; nothing reaps it until wait()
        deadline = time.monotonic() + 10
        state = recorded
        while state is not None and not state[2] and time.monotonic() < deadline:
            time.sleep(0.01)
            state = platform_darwin_abi.kernel_birth(child.pid)
        assert state == (recorded[0], recorded[1], True)
        assert observe_process(child.pid) == (token, False)
    finally:
        _stop(child)
    assert child.returncode == 3


@_native
def test_the_wait_reader_gives_the_status_waitpid_reaps_for_a_negative_exit_a_normal_exit_and_a_signal():
    """``wait_child_status`` (waitid WNOWAIT): Darwin keeps 24 bits of an exit value in ``si_status``, so a child's
    ``exit(-22)``, ffmpeg's own error exit, read 0xFFFFEA and, shifted whole, overflowed CPython's status macros
    ("Python int too large to convert to C int"). The reader gives the exit byte, as waitpid does, and leaves the
    child to its owner's wait; a normal exit and a signal decode as before."""
    for code, expected in (("os._exit(-22)", 234), ("os._exit(7)", 7), ("time.sleep(30)", -9)):
        child = _spawn([sys.executable, "-c", f"import os, time; {code}"])
        try:
            if expected < 0:
                child.kill()
            pid, status = platform_darwin_abi.wait_child_status(child.pid, nohang=False)
            assert pid == child.pid and os.waitstatus_to_exitcode(status) == expected, (code, status)
        finally:
            _stop(child)
        assert child.returncode == expected, "the reader reaps nothing: its owner's wait still reads the exit"


# --- one living process, asked from other languages and time zones, and recorded by the release before this one ---

# ``LC_ALL`` and not ``LANG``: a test's child without one is given ``C`` (``conftest._isolated_child_env``).
_TERMINALS = {"dock": {}, "russian": {"LC_ALL": "ru_RU.UTF-8"}, "utc": {"TZ": "UTC"}, "tokyo": {"TZ": "Asia/Tokyo"}}
_NMINUS1_ROWS = REPO_ROOT / "tests" / "fixtures" / "nminus1" / "process_rows_e210776aa4a.py"
_posix = pytest.mark.skipif(sys.platform == "win32", reason="ps dates are the POSIX record; Windows keeps FILETIME")


def _in_terminal(name, argv, **kwargs):
    env = {key: value for key, value in _child_env().items() if key not in ("LANG", "LC_ALL", "LC_TIME", "TZ")}
    done = subprocess.run([sys.executable, *argv], env={**env, **_TERMINALS[name]}, cwd=REPO_ROOT, timeout=120,
                          capture_output=True, text=True, encoding="utf-8", **kwargs)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


@_posix
def test_a_living_process_stays_the_recorded_one_from_every_language_and_zone(subtests):
    """A row of this release proves its process whoever asks. A row the release before it made on a Mac, by its own code,
    holds only ``ps``'s date: read in the language and zone it was written in, or written in the plain one, it still
    proves the process; from anywhere else it is "cannot tell", so the process stays spared, its row stays, and nothing
    may signal it. It never turns into "not ours", which would strike the live engine off and leave its runs
    unprotected. After a rollback that release's own reader proves a new row where it was written."""
    child = _spawn(["/bin/sleep", "900"], start_new_session=True)
    judge = ("import json, sys; from ouroboros import process_custody as pc; rows = json.load(sys.stdin); "
             "print(json.dumps({k: [pc._fingerprint_matches(r), pc._fingerprint_matches(r, require_measured=True), "
             "bool(pc.measured_identity_mismatch(r))] for k, r in rows.items()}))")
    try:
        rows = {}
        for writer in _TERMINALS:
            rows[f"old/{writer}"] = _in_terminal(writer, [str(_NMINUS1_ROWS), str(child.pid)])["row"]
            rows[f"new/{writer}"] = _in_terminal(writer, ["-c", (
                "import json, sys; from ouroboros.process_custody import process_fingerprint; "
                "print(json.dumps(process_fingerprint(int(sys.argv[1]))))"), str(child.pid)])
            asked = json.dumps({"new": rows[f"new/{writer}"]})
            assert _in_terminal(writer, [str(_NMINUS1_ROWS), str(child.pid), asked]) == {"new": True}
        sent = json.dumps({key: {"pid": child.pid, "fingerprint": row} for key, row in rows.items()})
        plain = rows["old/dock"]["start_time"]
        if sys.platform == "darwin":  # the scene itself: one process, two texts
            assert rows["old/russian"]["start_time"] != plain, rows
            assert rows["old/tokyo"]["start_time"] != rows["old/utc"]["start_time"], rows
        for reader in _TERMINALS:
            own_date = rows[f"old/{reader}"]["start_time"]
            for key, (spared, proven, struck_off) in _in_terminal(reader, ["-c", judge], input=sent).items():
                with subtests.test(row=key, read_in=reader):
                    date = rows[key]["start_time"]
                    assert (spared, struck_off) == (True, False)
                    assert proven is ("start_time_boot" in rows[key] or date in (plain, own_date))
    finally:
        _stop(child)


@_posix
def test_a_client_finds_the_running_server_from_another_language_and_zone(tmp_path):
    """The server is recorded in a Russian terminal and looked up from everywhere; a client of the release before, still
    running or rolled back to, finds it from that terminal."""
    from ouroboros import server_process

    child = _spawn(["/bin/sleep", "900"], start_new_session=True)
    publish = ("import json, pathlib, sys; from ouroboros.server_process import record_service_binding as record; print("
               "json.dumps(record(pathlib.Path(sys.argv[1]), 'main', '127.0.0.1', 9460, pid=int(sys.argv[2]))))")
    look = ("import json, pathlib, sys; from ouroboros.server_process import read_verified_service_binding as read; "
            "print(json.dumps(read(pathlib.Path(sys.argv[1]))['pid']))")
    try:
        new = _in_terminal("russian", ["-c", publish, str(tmp_path), str(child.pid)])["fingerprint"]
        for reader in _TERMINALS:
            assert _in_terminal(reader, ["-c", look, str(tmp_path)]) == child.pid
        assert _in_terminal("russian", [str(_NMINUS1_ROWS), str(child.pid), json.dumps({"new": new})]) == {"new": True}
        # A server of the release before this one still runs while its checkout already holds this client.
        old = _in_terminal("dock", [str(_NMINUS1_ROWS), str(child.pid)])["binding"]
        path = server_process._service_bindings_path(tmp_path)
        path.write_text(json.dumps({"main": {"pid": child.pid, "host": "127.0.0.1", "port": 9460, "fingerprint": old}}),
                        encoding="utf-8")
        for reader in ("russian", "tokyo"):
            assert _in_terminal(reader, ["-c", look, str(tmp_path)]) == child.pid
    finally:
        _stop(child)


@_posix
def test_a_recorded_birth_is_judged_without_a_subprocess(monkeypatch):
    """The sweep, the shutdown and every spare ask this of each row: a birth is one kernel read, never a ``ps``."""
    from ouroboros import process_custody

    child = _spawn(["/bin/sleep", "900"], start_new_session=True)
    try:
        row = {"pid": child.pid, "fingerprint": process_custody.process_fingerprint(child.pid)}
        if "start_time_boot" not in row["fingerprint"]:
            pytest.skip("this host mints no birth beside ps's date")
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail(f"a subprocess was started: {a}"))
        assert process_custody._fingerprint_matches(row, require_measured=True)
        assert process_custody.measured_identity_mismatch(row) == {}
        other = {**row["fingerprint"], "start_time_boot": _KINDS["darwin" if sys.platform == "darwin" else "linux_boot"][0]}
        assert process_custody.measured_identity_mismatch({**row, "fingerprint": other})["mismatches"] == ["start_time"]
    finally:
        _stop(child)
