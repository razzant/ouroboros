"""Windows loopback TCP ownership and owner-only path checks for the peer letters channel.

A Windows opener reaches its linked Ouroboros through ``ssh.exe``'s ``-L`` listener on
``127.0.0.1``. Loopback TCP has no file permissions, so before the first request byte the
connection is attributed to that exact ``ssh.exe`` (PID and birth) through the kernel's own
TCP table (``iphlpapi.GetExtendedTcpTable``), which works the same in a frozen build. The
letters door binds with ``SO_EXCLUSIVEADDRUSE`` and its state directory must be a real
directory (no reparse point) owned by this account before its owner-only DACL is applied.

Every check fails closed: an unreadable table, a missing row, a foreign or second listener,
or an unreadable birth is a refusal, never a pass. Table parsing is pure and testable on
every platform; only ``_read_rows`` and the SID/DACL calls touch Win32.
"""

from __future__ import annotations

import os
import pathlib
import socket
import stat
import struct
import time
from typing import Any, Callable, Iterable, NamedTuple

_AF_INET = 2
_TCP_TABLE_OWNER_PID_LISTENER = 3
_TCP_TABLE_OWNER_PID_CONNECTIONS = 4
_MIB_TCP_STATE_LISTEN = 2
_MIB_TCP_STATE_ESTAB = 5
_ERROR_INSUFFICIENT_BUFFER = 122
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_SO_EXCLUSIVEADDRUSE = getattr(socket, "SO_EXCLUSIVEADDRUSE", -5)  # Winsock's ~SO_REUSEADDR
_LOOPBACK = "127.0.0.1"
_ANY = "0.0.0.0"


class TcpRow(NamedTuple):
    """One IPv4 row of the kernel TCP table: state, local and remote (ip, port), owning PID."""

    state: int
    laddr: tuple[str, int]
    raddr: tuple[str, int]
    pid: int


def _read_rows(table_class: int) -> list[TcpRow]:
    """The IPv4 TCP table of ``table_class`` from ``iphlpapi``; raise ``OSError`` when unreadable."""
    import ctypes
    import ctypes.wintypes

    iphlpapi = ctypes.WinDLL("iphlpapi", use_last_error=True)
    size = ctypes.wintypes.DWORD(0)
    buf = ctypes.create_string_buffer(0)
    for _ in range(8):  # the table may grow between the size probe and the read
        rc = iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(size), False, _AF_INET, table_class, 0)
        if rc == 0:
            break
        if rc != _ERROR_INSUFFICIENT_BUFFER:
            raise OSError(f"GetExtendedTcpTable failed with Win32 error {rc}")
        buf = ctypes.create_string_buffer(size.value + 4096)
    else:
        raise OSError("GetExtendedTcpTable kept growing")
    raw = buf.raw
    (count,) = struct.unpack_from("<I", raw, 0)
    rows = []
    for index in range(count):  # MIB_TCPROW_OWNER_PID: six DWORDs; ports in network order in the low word
        state, laddr, lport, raddr, rport, pid = struct.unpack_from("<6I", raw, 4 + index * 24)
        rows.append(TcpRow(state, (socket.inet_ntoa(struct.pack("<I", laddr)), socket.ntohs(lport & 0xFFFF)),
                           (socket.inet_ntoa(struct.pack("<I", raddr)), socket.ntohs(rport & 0xFFFF)), pid))
    return rows


def _all_rows() -> list[TcpRow]:
    return _read_rows(_TCP_TABLE_OWNER_PID_LISTENER) + _read_rows(_TCP_TABLE_OWNER_PID_CONNECTIONS)


def listener_owners(rows: Iterable[TcpRow], port: int) -> set[int]:
    """PIDs of every IPv4 listener that a connection to ``127.0.0.1:port`` could reach."""
    return {row.pid for row in rows
            if row.state == _MIB_TCP_STATE_LISTEN and row.laddr[1] == port and row.laddr[0] in (_LOOPBACK, _ANY)}


def loopback_listener_owners(port: int) -> set[int]:
    """PIDs listening where ``127.0.0.1:port`` reaches; raise ``OSError`` when the table is unreadable."""
    return listener_owners(_read_rows(_TCP_TABLE_OWNER_PID_LISTENER), port)


def established_owner(rows: Iterable[TcpRow], *, local: tuple[str, int], remote: tuple[str, int]) -> int | None:
    """Owner of the one ESTABLISHED row with exactly this local and remote end, else ``None``."""
    found = {row.pid for row in rows if row.state == _MIB_TCP_STATE_ESTAB and row.laddr == local and row.raddr == remote}
    return found.pop() if len(found) == 1 else None


def _birth(pid: int) -> str:
    from ouroboros.platform_layer import process_start_time

    try:
        return str(process_start_time(int(pid)) or "")
    except Exception:  # noqa: BLE001 - an unreadable birth is a refusal, never a pass
        return ""


def _retry(check: Callable[[], tuple[bool, str]], deadline_sec: float) -> tuple[bool, str]:
    """Short backoff (5, 10, 20 ms ...) until ``check`` passes or ``deadline_sec`` ends."""
    end, delay = time.monotonic() + max(0.0, float(deadline_sec)), 0.005
    while True:
        ok, why = check()
        if ok or time.monotonic() + delay > end:
            return ok, why
        time.sleep(delay)
        delay = min(delay * 2, 0.05)


def verify_windows_loopback_tcp_peer(*, local_port: int, remote_port: int, expected_pid: int, expected_birth: str,
                                     deadline_sec: float = 0.25,
                                     read_rows: Callable[[], list[TcpRow]] | None = None,
                                     birth_of: Callable[[int], str] | None = None) -> tuple[bool, str]:
    """Whether our connection ``127.0.0.1:local_port -> 127.0.0.1:remote_port`` ends in ``expected_pid``.

    Requires every reachable listener on ``remote_port`` to be ``expected_pid``, the server-side
    ESTABLISHED row ``(127.0.0.1:remote_port) <- (127.0.0.1:local_port)`` to be owned by it, and its
    birth to equal ``expected_birth``. Run before any request byte leaves the socket.
    """
    reader, birth = read_rows or _all_rows, birth_of or _birth
    if expected_pid <= 0 or not expected_birth:
        return False, "the channel descriptor names no process identity"

    def check() -> tuple[bool, str]:
        try:
            rows = reader()
        except OSError as exc:
            return False, f"the TCP table could not be read: {exc}"
        owners = listener_owners(rows, remote_port)
        if owners != {expected_pid}:
            return False, f"the channel port is held by {sorted(owners) or 'nobody'}, not the SSH process"
        server = established_owner(rows, local=(_LOOPBACK, remote_port), remote=(_LOOPBACK, local_port))
        if server != expected_pid:
            return False, "the accepted connection does not belong to the SSH process"
        return True, ""

    ok, why = _retry(check, deadline_sec)
    if ok and birth(expected_pid) != expected_birth:
        return False, "the SSH process was replaced (birth mismatch)"
    return ok, why


def verify_windows_inbound_tcp_client(*, client_port: int, door_port: int,
                                      allowed_owners: Callable[[], Iterable[tuple[int, str]]],
                                      deadline_sec: float = 0.15,
                                      read_rows: Callable[[], list[TcpRow]] | None = None,
                                      birth_of: Callable[[int], str] | None = None) -> tuple[bool, str]:
    """Whether the client end ``127.0.0.1:client_port -> 127.0.0.1:door_port`` belongs to one of our SSH processes."""
    reader, birth = read_rows or _all_rows, birth_of or _birth
    allowed = {(int(pid), str(born)) for pid, born in allowed_owners() if int(pid) > 0 and born}
    if not allowed:
        return False, "no SSH channel of this installation is running"

    def check() -> tuple[bool, str]:
        try:
            owner = established_owner(reader(), local=(_LOOPBACK, client_port), remote=(_LOOPBACK, door_port))
        except OSError as exc:
            return False, f"the TCP table could not be read: {exc}"
        if owner is None:
            return False, "the client connection is not in the TCP table"
        return ((True, "") if (owner, birth(owner)) in allowed
                else (False, f"the client process {owner} is not an SSH channel of this installation"))

    return _retry(check, deadline_sec)


def bind_windows_exclusive_loopback(port: int = 0) -> socket.socket:
    """An IPv4 listener on ``127.0.0.1:port`` that no other socket (or account) can co-bind."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, _SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((_LOOPBACK, int(port)))
        sock.listen(64)
    except BaseException:
        sock.close()
        raise
    return sock


def _is_reparse(path: pathlib.Path) -> bool:
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _owner_is_current_account(path: pathlib.Path) -> bool:
    """The object's owner SID equals this token's user or default-owner SID (an elevated token's objects)."""
    import ctypes
    import ctypes.wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    owner, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
    if advapi32.GetNamedSecurityInfoW(str(path), 1, 1, ctypes.byref(owner), None, None, None,
                                      ctypes.byref(descriptor)) != 0:
        return False
    token = ctypes.wintypes.HANDLE()
    try:
        if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
            return False
        try:
            for info_class in (1, 4):  # TokenUser, TokenOwner: both start with the SID pointer
                size = ctypes.wintypes.DWORD(0)
                advapi32.GetTokenInformation(token, info_class, None, 0, ctypes.byref(size))
                buf = ctypes.create_string_buffer(max(size.value, 64))
                if (advapi32.GetTokenInformation(token, info_class, buf, ctypes.sizeof(buf), ctypes.byref(size))
                        and advapi32.EqualSid(owner, ctypes.c_void_p.from_buffer(buf).value)):
                    return True
            return False
        finally:
            kernel32.CloseHandle(token)
    finally:
        kernel32.LocalFree(descriptor)


def verify_windows_owner_only_path(path: Any, *, owner_check: Callable[[pathlib.Path], bool] | None = None) -> None:
    """Refuse a symlink/junction or a foreign owner, then apply the owner-only DACL; raise ``OSError``."""
    from ouroboros.platform_layer import restrict_to_owner

    target = pathlib.Path(path)
    if _is_reparse(target):
        raise OSError(f"{target} is a symlink or reparse point")
    if not (owner_check or _owner_is_current_account)(target):
        raise OSError(f"{target} is not owned by the current Windows account")
    restrict_to_owner(str(target))


def ensure_windows_owner_only_dir(path: Any, *, verify: Callable[[pathlib.Path], None] | None = None) -> pathlib.Path:
    """Create ``path`` and its ``state`` parent if needed; verify both without reparse points, owner-only."""
    target = pathlib.Path(path)
    check = verify or verify_windows_owner_only_path
    for directory in (target.parent, target):
        directory.mkdir(exist_ok=True)
        if not stat.S_ISDIR(os.lstat(directory).st_mode):
            raise OSError(f"{directory} is not a directory")
        check(directory)
    return target
