"""Windows loopback TCP owner proof (``platform_tcp_owner``): pure table checks everywhere, live Win32 on Windows."""

from __future__ import annotations

import os
import pathlib
import socket
import struct
import subprocess
import sys
from typing import Any

import pytest

from ouroboros import platform_tcp_owner as tcp
from ouroboros.platform_tcp_owner import TcpRow

LISTEN, ESTAB = 2, 5
SSH, ROGUE = 4242, 777
BIRTH = "win-filetime:133700000000000000"
_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="live Win32 TCP table and Winsock exclusive binds")


def _sid(authority: int, *subs: int) -> bytes:
    return bytes([1, len(subs)]) + authority.to_bytes(6, "big") + b"".join(s.to_bytes(4, "little") for s in subs)


def _acl(*entries: tuple[int, int, bytes]) -> bytes:  # (ACE type, access mask, SID) as Windows lays them out
    body = b"".join(struct.pack("<BBHI", kind, 0, 8 + len(sid), mask) + sid for kind, mask, sid in entries)
    return struct.pack("<BBHHH", 2, 0, 8 + len(body), len(entries), 0) + body


USER, OTHER, ADMINS = _sid(5, 21, 11, 22, 33, 1104), _sid(5, 21, 11, 22, 33, 1105), _sid(5, 32, 544)
OWNER_RIGHTS, EVERYONE = _sid(3, 4), _sid(1, 0)
FULL, WRITE, READ = 0x1F01FF, 0x120116, 0x1200A9


def _rows(*extra: TcpRow, port: int = 50001, client: int = 60001) -> list[TcpRow]:
    return [
        TcpRow(LISTEN, ("127.0.0.1", port), ("0.0.0.0", 0), SSH),
        TcpRow(ESTAB, ("127.0.0.1", port), ("127.0.0.1", client), SSH),  # server side, accepted by ssh.exe
        TcpRow(ESTAB, ("127.0.0.1", client), ("127.0.0.1", port), os.getpid()),  # our client side
        *extra,
    ]


def _verify(rows: list[TcpRow], **kw):
    kw = {"local_port": 60001, "remote_port": 50001, "expected_pid": SSH, "expected_birth": BIRTH, **kw}
    return tcp.verify_windows_loopback_tcp_peer(**kw, deadline_sec=kw.pop("deadline_sec", 0.02),
                                                read_rows=lambda: rows, birth_of=lambda pid: BIRTH)


def test_verified_channel_passes() -> None:
    assert _verify(_rows()) == (True, "")


def test_second_listener_on_any_address_is_refused() -> None:
    ok, why = _verify(_rows(TcpRow(LISTEN, ("0.0.0.0", 50001), ("0.0.0.0", 0), ROGUE)))
    assert not ok and str(ROGUE) in why


def test_without_the_sole_listener_rule_the_accepted_connection_decides() -> None:
    """``require_sole_listener=False`` (the CLI's call to its own main server): a listener of another process on
    ``0.0.0.0`` neither passes nor refuses; the owner of the accepted connection and its birth decide."""
    wildcard = TcpRow(LISTEN, ("0.0.0.0", 50001), ("0.0.0.0", 0), ROGUE)
    assert _verify(_rows(wildcard), require_sole_listener=False) == (True, "")
    assert _verify(_rows(wildcard))[0] is False  # the default, the opener's channel check, still refuses it
    accepted_elsewhere = [TcpRow(LISTEN, ("127.0.0.1", 50001), ("0.0.0.0", 0), SSH), wildcard,
                          TcpRow(ESTAB, ("127.0.0.1", 50001), ("127.0.0.1", 60001), ROGUE)]
    ok, why = _verify(accepted_elsewhere, require_sole_listener=False)
    assert not ok and str(ROGUE) in why
    assert _verify([TcpRow(LISTEN, ("127.0.0.1", 50001), ("0.0.0.0", 0), SSH)], require_sole_listener=False)[0] is False

    def unreadable() -> list[TcpRow]:
        raise OSError("table")

    for rows, birth in ((unreadable, BIRTH), (_rows, "win-filetime:1")):
        assert tcp.verify_windows_loopback_tcp_peer(local_port=60001, remote_port=50001, expected_pid=SSH,
                                                    expected_birth=BIRTH, deadline_sec=0.0, read_rows=rows,
                                                    birth_of=lambda pid, born=birth: born,
                                                    require_sole_listener=False)[0] is False


def test_swapped_tuple_does_not_count_as_the_accepted_connection() -> None:
    rows = [TcpRow(LISTEN, ("127.0.0.1", 50001), ("0.0.0.0", 0), SSH),
            TcpRow(ESTAB, ("127.0.0.1", 60001), ("127.0.0.1", 50001), SSH)]  # client side owned by ssh: not ours
    assert _verify(rows)[0] is False


def test_foreign_listener_and_missing_rows_fail_closed_after_the_deadline() -> None:
    rogue = [TcpRow(LISTEN, ("127.0.0.1", 50001), ("0.0.0.0", 0), ROGUE),
             TcpRow(ESTAB, ("127.0.0.1", 50001), ("127.0.0.1", 60001), ROGUE)]
    assert _verify(rogue)[0] is False
    assert _verify([TcpRow(LISTEN, ("127.0.0.1", 50001), ("0.0.0.0", 0), SSH)])[0] is False


def test_identity_and_table_failures_are_refusals() -> None:
    assert _verify(_rows(), expected_birth="")[0] is False
    assert tcp.verify_windows_loopback_tcp_peer(local_port=60001, remote_port=50001, expected_pid=SSH,
                                                expected_birth=BIRTH, deadline_sec=0.0, read_rows=_rows,
                                                birth_of=lambda pid: "win-filetime:1")[0] is False

    def unreadable() -> list[TcpRow]:
        raise OSError("table")

    assert tcp.verify_windows_loopback_tcp_peer(local_port=60001, remote_port=50001, expected_pid=SSH,
                                                expected_birth=BIRTH, deadline_sec=0.0, read_rows=unreadable,
                                                birth_of=lambda pid: BIRTH)[0] is False


def test_retry_waits_for_a_row_that_appears() -> None:
    calls = []

    def growing() -> list[TcpRow]:
        calls.append(1)
        return _rows() if len(calls) > 2 else _rows()[:1]

    assert tcp.verify_windows_loopback_tcp_peer(local_port=60001, remote_port=50001, expected_pid=SSH,
                                                expected_birth=BIRTH, deadline_sec=1.0, read_rows=growing,
                                                birth_of=lambda pid: BIRTH) == (True, "")
    assert len(calls) == 3


def test_inbound_client_attribution() -> None:
    rows = [TcpRow(ESTAB, ("127.0.0.1", 61000), ("127.0.0.1", 50500), SSH)]

    def check(owners):
        return tcp.verify_windows_inbound_tcp_client(client_port=61000, door_port=50500, allowed_owners=lambda: owners,
                                                     deadline_sec=0.0, read_rows=lambda: rows,
                                                     birth_of=lambda pid: BIRTH)

    assert check([(SSH, BIRTH)]) == (True, "")
    assert check([(SSH, "win-filetime:other")])[0] is False
    assert check([(ROGUE, BIRTH)])[0] is False
    assert check([])[0] is False


def _broken(*_a, **_k):
    """What an undeclared 64-bit pointer argument raises: ``ctypes.ArgumentError``, which is not an ``OSError``."""
    import ctypes

    raise ctypes.ArgumentError("argument 2: OverflowError: int too long to convert")


def test_any_table_reader_failure_is_a_refusal() -> None:
    assert tcp.verify_windows_loopback_tcp_peer(local_port=60001, remote_port=50001, expected_pid=SSH,
                                                expected_birth=BIRTH, deadline_sec=0.0, read_rows=_broken,
                                                birth_of=lambda pid: BIRTH) == (False, "the TCP table could not be "
                                                                                "read: argument 2: OverflowError: "
                                                                                "int too long to convert")
    ok, why = tcp.verify_windows_inbound_tcp_client(client_port=61000, door_port=50500, deadline_sec=0.0,
                                                    allowed_owners=lambda: [(SSH, BIRTH)], read_rows=_broken,
                                                    birth_of=lambda pid: BIRTH)
    assert not ok and "TCP table" in why


@pytest.mark.skipif(sys.platform == "win32", reason="off Windows the table has no native reader")
def test_table_reader_without_its_native_abi_raises_oserror() -> None:
    with pytest.raises(OSError, match="TCP table"):
        tcp.loopback_listener_owners(50001)


def test_owner_check_failure_of_any_kind_is_a_refusal(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ouroboros import platform_layer

    applied: list[str] = []
    monkeypatch.setattr(platform_layer, "restrict_to_owner", lambda path: applied.append(path), raising=False)
    with pytest.raises(OSError, match="owner"):
        tcp.verify_windows_owner_only_path(tmp_path, owner_check=_broken)
    if sys.platform != "win32":  # the default owner check has no native ABI here: refused, never passed
        with pytest.raises(OSError, match="owner"):
            tcp.verify_windows_owner_only_path(tmp_path)
    assert applied == []


def test_new_windows_modules_call_only_declared_win32_signatures() -> None:
    """Class guard: every Win32 call goes through ``platform_win32_abi``'s declared argtypes/restype."""
    import re

    root = pathlib.Path(tcp.__file__).parent
    declared = set(re.findall(r'"([A-Z][A-Za-z0-9]+)", ctypes\.', (root / "platform_win32_abi.py").read_text("utf-8")))
    assert {"GetNamedSecurityInfoW", "GetSecurityInfo", "GetKernelObjectSecurity", "OpenProcessToken",
            "GetTokenInformation", "GetExtendedTcpTable", "GetCurrentProcess", "CloseHandle", "LocalFree"} <= declared
    new_modules = ("platform_tcp_owner.py", "peer_win_ssh.py", "peer_win_endpoint.py", "peer_door.py")
    for name in (*new_modules, "platform_layer.py", "platform_process_target.py"):
        source = (root / name).read_text("utf-8")
        if name in new_modules:
            assert not re.search(r"\b(WinDLL|windll|CDLL|oledll|LoadLibrary)\b", source), name
        calls = set(re.findall(r"\b_(?:kernel32|advapi32|iphlpapi|ntdll|ws2_32)\.([A-Za-z0-9_]+)\(", source))
        assert calls <= declared, (name, sorted(calls - declared))
    assert "WSAIoctl" in declared  # lend_listener's base-handle read


@pytest.mark.skipif(sys.platform == "win32", reason="off Windows the base handle has no native reader")
def test_lending_the_door_listener_without_its_native_abi_is_a_lasting_refusal() -> None:
    """G1, G3: lending the door's listener fails closed where it cannot work, as a lasting ``ListenerNotInheritable``
    (an ``OSError``), never silently; the private copy it made is closed again and the listener is left as it was."""
    copies: list[socket.socket] = []

    class Listener(socket.socket):
        def dup(self) -> socket.socket:
            copies.append(super().dup())
            return copies[-1]

    listener = Listener(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    try:
        with pytest.raises(tcp.ListenerNotInheritable, match="cannot be inherited"):
            tcp.lend_listener(listener)
        assert len(copies) == 1 and copies[0].fileno() == -1 and listener.fileno() != -1
    finally:
        listener.close()


def test_shared_state_parent_is_verified_but_its_dacl_is_left_alone(tmp_path: pathlib.Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from ouroboros import platform_layer

    applied: list[str] = []
    checked: list[pathlib.Path] = []
    monkeypatch.setattr(platform_layer, "restrict_to_owner", lambda path: applied.append(path), raising=False)
    target = tmp_path / "data" / "state" / "peer"
    (tmp_path / "data").mkdir()

    def owned(path: pathlib.Path) -> bool:
        checked.append(path)
        return True

    assert tcp.ensure_windows_owner_only_dir(target, owner_check=owned) == target
    assert checked == [target.parent, target] and applied == [str(target)]  # data/state is shared: verify only
    applied.clear()
    with pytest.raises(OSError, match="not owned"):
        tcp.ensure_windows_owner_only_dir(target, owner_check=lambda path: path != target.parent)
    assert applied == []
    fresh = tmp_path / "new-root" / "data" / "state" / "win_hosting_stage"  # QUAL-18: no data root yet
    assert tcp.ensure_windows_owner_only_dir(fresh, owner_check=lambda _p: True) == fresh and fresh.is_dir()
    assert applied == [str(fresh)]


def test_owner_only_directory_refuses_links_and_foreign_owners(tmp_path: pathlib.Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from ouroboros import platform_layer

    applied: list[str] = []
    monkeypatch.setattr(platform_layer, "restrict_to_owner", lambda path: applied.append(path), raising=False)
    target = tmp_path / "data" / "state" / "peer"
    (tmp_path / "data").mkdir()
    made = tcp.ensure_windows_owner_only_dir(target, owner_check=lambda _p: True)
    assert made == target and target.is_dir() and applied == [str(target)]
    with pytest.raises(OSError, match="not owned"):
        tcp.verify_windows_owner_only_path(target, owner_check=lambda _p: False)
    if hasattr(os, "symlink"):
        link = tmp_path / "linked"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks unavailable")
        with pytest.raises(OSError, match="reparse"):
            tcp.verify_windows_owner_only_path(link, owner_check=lambda _p: True)


@pytest.mark.parametrize("dacl,account,problem", [
    (_acl((0, FULL, OWNER_RIGHTS)), {USER}, ""),  # D:P(A;;FA;;;OW): what restrict_to_owner writes
    (_acl((0, FULL, USER)), {USER}, ""),
    (_acl((0, FULL, ADMINS)), {USER, ADMINS}, ""),  # an elevated token's default owner
    (_acl((1, WRITE, EVERYONE), (0, FULL, OWNER_RIGHTS)), {USER}, ""),  # a deny entry only takes access away
    (None, {USER}, "null DACL"),
    (_acl((0, FULL, OWNER_RIGHTS), (0, WRITE, EVERYONE)), {USER}, "another account"),
    (_acl((0, FULL, OWNER_RIGHTS), (0, READ, OTHER)), {USER}, "another account"),
    (_acl((0, FULL, ADMINS)), {USER}, "another account"),
    (_acl((9, FULL, OWNER_RIGHTS)), {USER}, "type 9"),  # a callback entry is not read here
    (_acl((0, FULL, OWNER_RIGHTS))[:-1], {USER}, "malformed"),
    (_acl((0, FULL, OWNER_RIGHTS))[:8] + struct.pack("<BBHI", 0, 0, 4, FULL), {USER}, "malformed"),
    (b"\x02\x00\x08\x00\x01\x00\x00\x00", {USER}, "malformed"),  # one entry announced, none present
], ids=["owner-rights", "user", "elevated-owner", "foreign-deny", "null", "everyone-write", "other-read",
        "admins-not-ours", "callback", "truncated-sid", "short-entry", "missing-entry"])
def test_private_dacl_admits_only_this_account(dacl, account: set, problem: str) -> None:
    found = tcp.private_dacl_problem(dacl, account)
    assert (problem in found) if problem else found == ""


def _security_header(owner=20, dacl=0, control=0x8004):
    return struct.pack("<BBHIIII", 1, 0, control, owner, 0, 0, dacl)


def test_stored_security_keeps_the_full_sid_and_acl_in_either_order():
    acl = bytearray(_acl((1, WRITE, EVERYONE), (0, FULL, USER)))
    acl[9] = 0x10  # INHERITED_ACE
    acl.extend(b"tail")  # unused space belongs to AclSize
    struct.pack_into("<H", acl, 2, len(acl))
    raw = _security_header(owner=20 + len(acl), dacl=20) + bytes(acl) + USER
    assert tcp._stored_owner_dacl(raw) == (USER, bytes(acl))
    assert tcp._stored_owner_dacl(_security_header() + USER) == (USER, None)
    assert tcp._stored_owner_dacl(_security_header(dacl=20 + len(USER)) + USER + _acl()) == (USER, _acl())


def test_stored_security_rejects_missing_overlapping_or_truncated_fields():
    prefix = _security_header(dacl=20 + len(USER)) + USER
    # The second ACE starts at byte 29, even though both SIDs and the list fit.
    ace = _acl((0, FULL, OWNER_RIGHTS))[8:]
    first = struct.pack("<BBH", 0, 0, 21) + ace[4:] + b"\0"
    misaligned = struct.pack("<BBHHH", 2, 0, 52, 2, 0) + first + ace + b"\0" * 3
    for raw in (
        prefix + misaligned,
        prefix[:19], _security_header(control=4) + USER, _security_header(control=0x8000) + USER,
        _security_header(owner=0) + USER, _security_header() + USER[:-1],
        _security_header(dacl=24) + USER[:4] + _acl() + USER[12:],
        prefix + _acl()[:-1], prefix + _acl((0, FULL, USER))[:-1],
        prefix + struct.pack("<BBHHH", 2, 0, 8, 1, 0),  # no room for the announced ACE
    ):
        with pytest.raises(OSError):
            tcp._stored_owner_dacl(raw)


@_WINDOWS
def test_stored_security_requires_a_successful_bounded_read(tmp_path, monkeypatch):
    import ctypes
    import msvcrt
    from ctypes import wintypes

    from ouroboros import platform_win32_abi

    query = platform_win32_abi._advapi32.GetKernelObjectSecurity
    assert query.restype is wintypes.BOOL
    assert tuple(query.argtypes) == (wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                    ctypes.POINTER(wintypes.DWORD))
    data = _security_header() + USER
    calls = []

    def reply(handle, requested, buffer, capacity, used):
        calls.append((handle, requested))
        buffer[:len(data)] = data
        used._obj.value = length
        return success

    _stand_in(monkeypatch, "_advapi32", GetKernelObjectSecurity=reply)
    with (tmp_path / "file").open("w+b") as file:
        for success, length in ((False, len(data)), (True, 0), (True, len(data) - 1), (True, 1 << 20)):
            with pytest.raises(OSError):
                tcp.windows_stored_file_security(file.fileno())
        success, length = True, len(data)
        assert tcp.windows_stored_file_security(file.fileno()) == (USER, None)
        assert calls == [(msvcrt.get_osfhandle(file.fileno()), 0x5)] * 5


def test_private_handle_check_refuses_foreign_owners_dacls_and_unreadable_security(
        monkeypatch: pytest.MonkeyPatch) -> None:
    security = {"answer": (USER, _acl((0, FULL, OWNER_RIGHTS)))}
    monkeypatch.setattr(tcp, "_current_account_sids", lambda: {USER})
    monkeypatch.setattr(tcp, "_handle_security", lambda fd: security["answer"])
    tcp.verify_windows_private_handle(3)
    security["answer"] = (OTHER, _acl((0, FULL, OWNER_RIGHTS)))
    with pytest.raises(OSError, match="not owned"):
        tcp.verify_windows_private_handle(3)
    security["answer"] = (USER, _acl((0, FULL, OWNER_RIGHTS), (0, WRITE, EVERYONE)))
    with pytest.raises(OSError, match="another account"):
        tcp.verify_windows_private_handle(3)
    monkeypatch.setattr(tcp, "_handle_security", _broken)
    with pytest.raises(OSError, match="security"):
        tcp.verify_windows_private_handle(3)


@pytest.mark.skipif(sys.platform == "win32", reason="off Windows the handle security has no native reader")
def test_private_handle_check_without_its_native_abi_is_a_refusal(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "l-0123456789abcdef.json"
    target.write_bytes(b"{}")
    with open(target, "rb") as handle, pytest.raises(OSError):
        tcp.verify_windows_private_handle(handle.fileno())


@_WINDOWS
def test_live_private_file_check_reads_the_dacl_of_the_open_handle(tmp_path: pathlib.Path) -> None:
    from ouroboros.utils import write_owner_only_bytes

    target = tmp_path / "l-0123456789abcdef.json"
    write_owner_only_bytes(target, b"{}")
    with open(target, "rb") as handle:
        tcp.verify_windows_private_handle(handle.fileno())  # x64: SIDs and the DACL travel as full-width pointers
    subprocess.run(["icacls", str(target), "/grant", "*S-1-1-0:(W)"], check=True, capture_output=True,
                   timeout=60)
    with open(target, "rb") as handle, pytest.raises(OSError, match="another account"):
        tcp.verify_windows_private_handle(handle.fileno())


@_WINDOWS
def test_live_table_attributes_our_own_loopback_pair() -> None:
    from ouroboros.platform_layer import process_start_time

    listener = tcp.bind_windows_exclusive_loopback(0)
    port = listener.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port), timeout=5)
    accepted, _ = listener.accept()
    try:
        assert os.getpid() in tcp.loopback_listener_owners(port)
        ok, why = tcp.verify_windows_loopback_tcp_peer(local_port=client.getsockname()[1], remote_port=port,
                                                       expected_pid=os.getpid(),
                                                       expected_birth=process_start_time(os.getpid()),
                                                       deadline_sec=1.0)
        assert ok, why
    finally:
        for sock in (client, accepted, listener):
            sock.close()


@_WINDOWS
def test_exclusive_bind_blocks_a_second_binder() -> None:
    listener = tcp.bind_windows_exclusive_loopback(0)
    try:
        second = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        second.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        with pytest.raises(OSError):
            second.bind(("127.0.0.1", listener.getsockname()[1]))
        second.close()
    finally:
        listener.close()


def _steal(port: int) -> socket.socket:
    second = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    second.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        second.bind(("127.0.0.1", port))
    except OSError:
        second.close()
        raise
    return second


@_WINDOWS
def test_a_closed_duplicate_leaves_the_exclusive_bind_in_place() -> None:
    """C2: uvicorn closes the duplicate it served on; the door's original handle keeps the port exclusive."""
    listener = tcp.bind_windows_exclusive_loopback(0)
    port = listener.getsockname()[1]
    served = listener.dup()
    served.close()
    try:
        with pytest.raises(OSError):
            _steal(port).close()
    finally:
        listener.close()
    _steal(port).close()  # free only once the last handle is gone


@_WINDOWS
def test_owner_sid_of_a_fresh_directory_is_this_account(tmp_path: pathlib.Path) -> None:
    assert tcp._owner_is_current_account(tmp_path)  # x64: both SIDs travel as full-width pointers
    target = tmp_path / "state" / "peer"
    assert tcp.ensure_windows_owner_only_dir(target) == target  # the real owner check, DACL on state/peer only


@_WINDOWS
def test_live_table_reader_returns_rows_through_the_declared_signature() -> None:
    listener = tcp.bind_windows_exclusive_loopback(0)
    try:
        assert tcp.loopback_listener_owners(listener.getsockname()[1]) == {os.getpid()}
    finally:
        listener.close()


class _Win32Stand:
    """A declared Win32 DLL of ``platform_layer`` (``_kernel32``, ``_ws2_32``) as one test sees it: the functions it
    is given are answered here; every other one is the real declared function on Windows, where the code under test
    also locks files, opens processes and closes Jobs through the same object, and absent off Windows, as the DLL is.
    Round 17a: a ``SimpleNamespace`` in its place broke the native rise at its first lock (``LockFileEx``)."""

    def __init__(self, real: object, **calls: Any) -> None:
        self.__dict__.update(calls, _real=real)

    def real(self, name: str) -> Any:
        """The real declared function ``name``; ``AttributeError`` off Windows."""
        if self.__dict__["_real"] is None:
            raise AttributeError(f"{name}: there is no Win32 DLL off Windows")
        return getattr(self.__dict__["_real"], name)

    __getattr__ = real  # reached only for the functions not answered here


def _stand_in(monkeypatch: pytest.MonkeyPatch, dll: str, **calls: Any) -> _Win32Stand:
    """Put a :class:`_Win32Stand` answering ``calls`` in the place of ``platform_layer.<dll>`` for this test."""
    from ouroboros import platform_layer

    stand = _Win32Stand(getattr(platform_layer, dll, None), **calls)
    monkeypatch.setattr(platform_layer, dll, stand, raising=False)
    return stand


def test_r15_a_verified_violation_is_told_apart_from_a_check_that_could_not_finish(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 15 P3 (Astra R13): a foreign owner, a link or reparse point, a file where the directory should be are
    verified violations (``PrivatePathViolation``, lasting until repaired). An owner that could not be read, or a DACL
    that could not be applied, is a plain ``OSError``: the check did not finish, and a later attempt repeats it."""
    from types import SimpleNamespace

    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "restrict_to_owner", lambda path: None, raising=False)
    monkeypatch.setattr(platform_layer, "_advapi32", SimpleNamespace(GetNamedSecurityInfoW=lambda *_a: 32),
                        raising=False)  # the whole security world: its only reader is platform_tcp_owner
    _stand_in(monkeypatch, "_kernel32", LocalFree=lambda *_a: None)
    target = tmp_path / "data" / "state" / "peer"
    (tmp_path / "data").mkdir()
    with pytest.raises(OSError, match="error 32") as unread:
        tcp._owner_is_current_account(tmp_path / "data")
    assert not isinstance(unread.value, tcp.PrivatePathViolation)  # an owner not read is no foreign owner
    with pytest.raises(OSError, match="owner") as unread_dir:
        tcp.ensure_windows_owner_only_dir(target)
    assert not isinstance(unread_dir.value, tcp.PrivatePathViolation)
    with pytest.raises(tcp.PrivatePathViolation, match="not owned"):
        tcp.ensure_windows_owner_only_dir(target, owner_check=lambda _p: False)

    def held(path: str) -> None:
        raise OSError(32, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(platform_layer, "restrict_to_owner", held, raising=False)
    with pytest.raises(OSError, match="another process") as dacl:
        tcp.ensure_windows_owner_only_dir(target, owner_check=lambda _p: True)
    assert not isinstance(dacl.value, tcp.PrivatePathViolation)
    blocked = target.parent / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    with pytest.raises(tcp.PrivatePathViolation, match="not a directory"):
        tcp.ensure_windows_owner_only_dir(blocked, owner_check=lambda _p: True)
    if hasattr(os, "symlink"):
        link = target.parent / "linked"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks unavailable")
        with pytest.raises(tcp.PrivatePathViolation, match="reparse"):
            tcp.verify_windows_owned_path(link, owner_check=lambda _p: True)


_TOKEN_HANDLE = 0x1234  # what the recorded OpenProcessToken hands out: never given to a real CloseHandle


class _Win32Token:
    """advapi32 stand-in (Win32 method names) holding real SIDs at real addresses: this token's user (TokenUser,
    class 1) and default owner (TokenOwner, class 4), and the owner every object reports. ``failing`` lists token
    reads that fail once, ``blank`` ones that succeed without naming a SID; ``opened`` is OpenProcessToken's answer.
    It is the whole security world: ``platform_layer._advapi32`` has no reader but ``platform_tcp_owner``'s security
    reads (``restrict_to_owner`` holds its own), so a read not recorded here fails rather than reading a real file."""

    def __init__(self, user: bytes, default_owner: bytes, objects: bytes) -> None:
        self.sids: dict[int, object] = {}
        for cls, sid in ((1, user), (4, default_owner), (0, objects)):
            self.hold(cls, sid)
        self.failing: list[int] = []
        self.blank: list[int] = []
        self.opened = True

    def hold(self, cls: int, sid: bytes) -> None:
        import ctypes

        self.sids[cls] = ctypes.create_string_buffer(sid, len(sid))

    def OpenProcessToken(self, _process: object, _access: int, handle: object) -> int:
        handle._obj.value = _TOKEN_HANDLE
        return int(self.opened)

    def GetTokenInformation(self, _token: object, cls: int, buf: object, _size: int, needed: object) -> int:
        import ctypes

        if buf is None:
            needed._obj.value = 64
            return 0
        if cls in self.failing:
            self.failing.remove(cls)
            return 0
        ctypes.c_void_p.from_buffer(buf).value = None if cls in self.blank else ctypes.addressof(self.sids[cls])
        return 1

    def GetNamedSecurityInfoW(self, _path: str, _kind: int, _info: int, owner: object, *_rest: object) -> int:
        import ctypes

        owner._obj.value = ctypes.addressof(self.sids[0])
        return 0


def _win32_token(monkeypatch: pytest.MonkeyPatch, *, user: bytes = USER, default_owner: bytes = ADMINS,
                 objects: bytes = ADMINS) -> _Win32Token:
    """Install :class:`_Win32Token` as advapi32. Of kernel32 only the token's own calls are answered (its process,
    its handle's close, the free of a descriptor it never allocates); locks, processes and Jobs stay real."""
    from ouroboros import platform_layer

    token = _Win32Token(user, default_owner, objects)
    monkeypatch.setattr(platform_layer, "_advapi32", token, raising=False)
    kernel32 = _stand_in(monkeypatch, "_kernel32", GetCurrentProcess=lambda: -1, LocalFree=lambda _h: None)
    kernel32.CloseHandle = lambda handle: (1 if getattr(handle, "value", handle) == _TOKEN_HANDLE
                                           else kernel32.real("CloseHandle")(handle))
    return token


def test_r17a_the_recorded_token_leaves_the_rest_of_kernel32_real(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 17a (QUAL-16, native Windows only): the token fixture replaced the one shared kernel32 object, so the
    rise's first file lock met ``'types.SimpleNamespace' object has no attribute 'LockFileEx'``. Here a recorded
    "real" DLL stands for Windows: whatever the token does not answer is that DLL's, and the token's own handle is
    never closed there."""
    from types import SimpleNamespace

    from ouroboros import platform_layer

    closed: list[object] = []
    real = SimpleNamespace(LockFileEx=lambda *_a: 1, CloseHandle=lambda handle: closed.append(handle) or 1)
    monkeypatch.setattr(platform_layer, "_kernel32", real, raising=False)
    _win32_token(monkeypatch)
    assert platform_layer._kernel32.LockFileEx is real.LockFileEx
    assert tcp._current_account_sids() == {USER, ADMINS} and closed == []
    assert platform_layer._kernel32.CloseHandle(0x88) == 1 and closed == [0x88]


@pytest.mark.parametrize("unread", ["TokenUser", "TokenOwner", "token"])
def test_r16_b1_an_incomplete_token_read_is_a_check_that_could_not_finish(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, unread: str) -> None:
    """B1 (Astra R14): an elevated token's objects belong to its default owner (Administrators), others to its user.
    When either SID (or the token) could not be read, nothing is compared with a partial set: the check raises a
    plain ``OSError`` (a later attempt repeats it), never ``PrivatePathViolation`` for our own directory."""
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "restrict_to_owner", lambda path: None, raising=False)
    token = _win32_token(monkeypatch, objects=USER if unread == "TokenUser" else ADMINS)
    assert tcp._current_account_sids() == {USER, ADMINS}
    target = tmp_path / "data" / "state" / "peer"
    (tmp_path / "data").mkdir()
    token.failing, token.opened = {"TokenUser": [1], "TokenOwner": [4]}.get(unread, []), unread != "token"
    with pytest.raises(OSError) as unfinished:
        tcp.ensure_windows_owner_only_dir(target)
    assert not isinstance(unfinished.value, tcp.PrivatePathViolation), unfinished.value
    token.opened = True
    assert tcp.ensure_windows_owner_only_dir(target) == target  # the same directory, its token read whole: ours
    token.hold(0, OTHER)  # a complete read of another account's directory stays a verified refusal
    with pytest.raises(tcp.PrivatePathViolation, match="not owned"):
        tcp.ensure_windows_owner_only_dir(target)


@pytest.mark.parametrize("cls", [1, 4], ids=["TokenUser", "TokenOwner"])
def test_r16_b1_a_token_answer_that_names_no_sid_is_unread(monkeypatch: pytest.MonkeyPatch, cls: int) -> None:
    """B1: a token read that succeeds without naming its SID is no SID: unread (``OSError``), never a smaller set.
    Not run against the base revision: there this NULL pointer is dereferenced."""
    token = _win32_token(monkeypatch)
    token.blank = [cls]
    with pytest.raises(OSError, match="SID") as unread:
        tcp._current_account_sids()
    assert not isinstance(unread.value, tcp.PrivatePathViolation)


# ── WP4: is a return port held by 127.0.0.1 alone? (IPv4 and IPv6 listener tables) ─────────────────────────────────

AF_INET, AF_INET6 = 2, 23


def _listeners(v4=(), v6=()) -> tuple[list[TcpRow], list[TcpRow]]:
    return ([TcpRow(LISTEN, (address, port), ("0.0.0.0", 0), SSH) for address, port in v4],
            [TcpRow(LISTEN, (address, port), ("::", 0), SSH) for address, port in v6])


@pytest.mark.parametrize("v4,v6,proven", [
    ([("127.0.0.1", 41000)], [], True),
    ([("127.0.0.1", 41000)], [("::1", 41000)], True),
    ([("127.0.0.1", 41000), ("127.0.0.1", 41000)], [], True),
    ([("127.0.0.1", 41000), ("0.0.0.0", 41001), ("10.0.0.5", 41001)], [("::", 41001)], True),
    ([("127.0.0.1", 41000), ("0.0.0.0", 41000)], [], False),
    ([("127.0.0.1", 41000), ("192.168.1.2", 41000)], [], False),
    ([("127.0.0.1", 41000), ("127.0.0.2", 41000)], [], False),
    ([("127.0.0.1", 41000)], [("::", 41000)], False),
    ([("127.0.0.1", 41000)], [("::ffff:127.0.0.1", 41000)], False),
    ([("127.0.0.1", 41000)], [("fe80::1", 41000)], False),
    ([("0.0.0.0", 41000)], [], False),
    ([], [("::1", 41000)], False),
    ([], [], False),
], ids=["loopback", "with-ipv6-loopback", "two-loopback-sockets", "other-ports-ignored", "wildcard-ipv4", "lan-ipv4",
        "other-127", "wildcard-ipv6", "mapped-ipv6", "link-local-ipv6", "wildcard-only", "ipv6-loopback-only",
        "nobody"])
def test_loopback_only_means_127_0_0_1_and_no_other_listener_on_that_port(v4, v6, proven) -> None:
    assert tcp.loopback_only(*_listeners(v4, v6), 41000) is proven


def _v4_table(*listeners) -> bytes:
    rows = b"".join(struct.pack("<6I", LISTEN, struct.unpack("<I", socket.inet_aton(address))[0], socket.htons(port),
                                0, 0, pid) for address, port, pid in listeners)
    return struct.pack("<I", len(listeners)) + rows


def _v6_table(*listeners) -> bytes:  # MIB_TCP6ROW_OWNER_PID: 56 bytes, the state after both addresses
    rows = b"".join(struct.pack("<16sII16sIIII", socket.inet_pton(socket.AF_INET6, address), 0, socket.htons(port),
                                bytes(16), 0, 0, LISTEN, pid) for address, port, pid in listeners)
    return struct.pack("<I", len(listeners)) + rows


def _tables(monkeypatch: pytest.MonkeyPatch, v4=(), v6=(), *, unreadable=(), windows=True) -> list:
    read: list = []

    def fake(table_class: int, family: int = AF_INET) -> bytes:
        read.append((table_class, family))
        if family in unreadable:
            raise OSError("GetExtendedTcpTable failed with Win32 error 5")
        return _v6_table(*v6) if family == AF_INET6 else _v4_table(*v4)

    monkeypatch.setattr(tcp, "_IS_WINDOWS", windows, raising=False)
    monkeypatch.setattr(tcp, "_read_table", fake)
    return read


def test_ipv6_listener_rows_are_read_from_their_own_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch, v6=[("::1", 41000, 77), ("::", 41001, 78), ("::ffff:127.0.0.1", 41002, 79)])
    rows = tcp._read_rows(tcp._TCP_TABLE_OWNER_PID_LISTENER, family=tcp._AF_INET6)
    assert rows == [TcpRow(LISTEN, ("::1", 41000), ("::", 0), 77), TcpRow(LISTEN, ("::", 41001), ("::", 0), 78),
                    TcpRow(LISTEN, ("::ffff:127.0.0.1", 41002), ("::", 0), 79)]


def test_a_return_port_is_proven_from_both_listener_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    read = _tables(monkeypatch, v4=[("127.0.0.1", 41000, SSH)], v6=[("::1", 41000, SSH)])
    assert tcp.port_is_loopback_only(41000) is True
    assert sorted(read) == [(tcp._TCP_TABLE_OWNER_PID_LISTENER, AF_INET), (tcp._TCP_TABLE_OWNER_PID_LISTENER, AF_INET6)]
    _tables(monkeypatch, v4=[("127.0.0.1", 41000, SSH)], v6=[("::", 41000, ROGUE)])
    assert tcp.port_is_loopback_only(41000) is False


@pytest.mark.parametrize("unreadable", [(AF_INET,), (AF_INET6,), (AF_INET, AF_INET6)])
def test_an_unreadable_listener_table_proves_nothing(monkeypatch: pytest.MonkeyPatch, unreadable: tuple) -> None:
    _tables(monkeypatch, v4=[("127.0.0.1", 41000, SSH)], unreadable=unreadable)
    assert tcp.port_is_loopback_only(41000) is False


def test_off_windows_no_table_is_read_and_nothing_is_proven(monkeypatch: pytest.MonkeyPatch) -> None:
    read = _tables(monkeypatch, v4=[("127.0.0.1", 41000, SSH)], windows=False)
    assert tcp.port_is_loopback_only(41000) is False and read == []


@pytest.mark.parametrize("port", [0, -1, 65536, True, "41000", 41000.0, None])
def test_a_port_outside_1_to_65535_is_never_proven(monkeypatch: pytest.MonkeyPatch, port: Any) -> None:
    read = _tables(monkeypatch, v4=[("127.0.0.1", 41000, SSH), ("127.0.0.1", 1, SSH)])
    assert tcp.port_is_loopback_only(port) is False and read == []


def _ipv6_listener(address: str, port: int = 0) -> socket.socket:
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    sock.bind((address, port))
    sock.listen(1)
    return sock


@_WINDOWS
def test_live_listener_tables_of_both_families_name_our_listeners() -> None:
    v4, v6 = tcp.bind_windows_exclusive_loopback(0), _ipv6_listener("::1")
    try:
        v4_port, v6_port = v4.getsockname()[1], v6.getsockname()[1]
        rows4 = tcp._read_rows(tcp._TCP_TABLE_OWNER_PID_LISTENER)
        rows6 = tcp._read_rows(tcp._TCP_TABLE_OWNER_PID_LISTENER, family=tcp._AF_INET6)
        assert any(row.laddr == ("127.0.0.1", v4_port) and row.pid == os.getpid() for row in rows4)
        assert any(row.laddr == ("::1", v6_port) and row.pid == os.getpid() for row in rows6)
        assert tcp.port_is_loopback_only(v4_port) is True
    finally:
        v4.close()
        v6.close()


def _ipv4_wildcard(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.listen(1)
    return sock


@_WINDOWS
@pytest.mark.parametrize("loopback,squatter", [("exclusive", "::"), ("plain", "0.0.0.0")],
                         ids=["exclusive-loopback-and-wildcard-ipv6", "plain-loopback-and-wildcard-ipv4"])
def test_live_a_wildcard_listener_beside_the_loopback_listener_is_not_proven(loopback: str, squatter: str) -> None:
    """``sshd`` binds ``-R 127.0.0.1:0`` without exclusive use; another listener on the wildcard of either family
    would receive what a dial of ``localhost`` or ``::1`` reaches, so the port is not proven while it exists."""
    if loopback == "exclusive":
        held = tcp.bind_windows_exclusive_loopback(0)
    else:
        held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        held.bind(("127.0.0.1", 0))
        held.listen(1)
    port = held.getsockname()[1]
    try:
        assert tcp.port_is_loopback_only(port) is True
        other = _ipv6_listener("::", port) if squatter == "::" else _ipv4_wildcard(port)
        try:
            assert tcp.port_is_loopback_only(port) is False
        finally:
            other.close()
        assert tcp.port_is_loopback_only(port) is True
    finally:
        held.close()


def test_dacl_entries_stay_within_the_bytes_the_list_holds() -> None:
    """Carbon C5: one bounded reader of raw DACL entries, shared by every custody check; counts the list announces
    never carry it past the bytes it holds, and each SID is cut to its own length."""
    padded = _acl((0, FULL, USER))[:8] + struct.pack("<BBHI", 0, 0, 8 + len(USER) + 4, FULL) + USER + b"\0" * 4
    padded = padded[:2] + struct.pack("<H", len(padded)) + padded[4:]
    assert tcp.dacl_entries(_acl((0, FULL, OWNER_RIGHTS), (1, WRITE, EVERYONE))) == [
        (0, FULL, OWNER_RIGHTS), (1, WRITE, EVERYONE)]
    assert tcp.dacl_entries(padded) == [(0, FULL, USER)]
    assert tcp.dacl_entries(_acl((9, FULL, USER))) == [(9, FULL, b"")]  # read by type only: callers refuse it
    for cut in (_acl((0, FULL, USER))[:17], _acl((0, FULL, USER))[:-1], b"\x02\x00", b"\x02\x00\x08\x00\x01\x00\x00\x00",
                _acl((0, FULL, USER))[:8] + struct.pack("<BBHI", 0, 0, 4, FULL)):
        assert tcp.dacl_entries(cut) is None
