"""Windows loopback TCP owner proof (``platform_tcp_owner``): pure table checks everywhere, live Win32 on Windows."""

from __future__ import annotations

import os
import pathlib
import socket
import sys

import pytest

from ouroboros import platform_tcp_owner as tcp
from ouroboros.platform_tcp_owner import TcpRow

LISTEN, ESTAB = 2, 5
SSH, ROGUE = 4242, 777
BIRTH = "win-filetime:133700000000000000"
_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="live Win32 TCP table and Winsock exclusive binds")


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
    assert {"GetNamedSecurityInfoW", "OpenProcessToken", "GetTokenInformation", "EqualSid",
            "GetExtendedTcpTable", "GetCurrentProcess", "CloseHandle", "LocalFree"} <= declared
    new_modules = ("platform_tcp_owner.py", "peer_win_ssh.py", "peer_win_endpoint.py", "peer_door.py")
    for name in (*new_modules, "platform_layer.py", "platform_process_target.py"):
        source = (root / name).read_text("utf-8")
        if name in new_modules:
            assert not re.search(r"\b(WinDLL|windll|CDLL|oledll|LoadLibrary)\b", source), name
        calls = set(re.findall(r"\b_(?:kernel32|advapi32|iphlpapi|ntdll)\.([A-Za-z0-9_]+)\(", source))
        assert calls <= declared, (name, sorted(calls - declared))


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
