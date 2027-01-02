"""Windows loopback TCP ownership and owner-only path checks for the peer letters channel.

A Windows opener reaches its linked Ouroboros through ``ssh.exe``'s ``-L`` listener on
``127.0.0.1``. Loopback TCP has no file permissions, so before the first request byte the
connection is attributed to that exact ``ssh.exe`` (PID and birth) through the kernel's own
TCP table (``iphlpapi.GetExtendedTcpTable``), which works the same in a frozen build. The
letters door binds ``127.0.0.1`` with ``SO_EXCLUSIVEADDRUSE`` (that address, not the port: see
``bind_windows_exclusive_loopback``), each tunnel ``ssh.exe`` inherits its own handle to that
listener (``lend_listener``), and its state directory must be a real
directory (no reparse point) owned by this account before its owner-only DACL is applied.
A file read from there is trusted only through the handle it is read from: that handle must
name this account as owner and a DACL that lets no other account in.

A host checks a v3 opener's ``-R`` return port with :func:`port_is_loopback_only`: the
listener tables of both families (``AF_INET`` and ``AF_INET6``) must show ``127.0.0.1`` on that
port and no other address but ``::1``; rows only, no process of ``sshd`` is opened.

Every check fails closed: an unreadable table, a missing row, a foreign or second listener,
or an unreadable birth is a refusal, never a pass. Table and DACL parsing are pure and testable
on every platform; only ``_read_rows`` and the SID/DACL calls touch Win32, through the declared
signatures of ``platform_win32_abi``. Any failure there (``ctypes.ArgumentError`` included,
or a missing ABI off Windows) is raised as ``OSError``, which every caller reads as a refusal.
"""

from __future__ import annotations

import os
import pathlib
import socket
import stat
import struct
import time
from typing import Any, Callable, Iterable, NamedTuple

_IS_WINDOWS = os.name == "nt"
_AF_INET = 2
_AF_INET6 = 23  # Winsock's AF_INET6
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
    """One row of a kernel TCP table (IPv4 or IPv6): state, local and remote (ip, port), owning PID."""

    state: int
    laddr: tuple[str, int]
    raddr: tuple[str, int]
    pid: int


def _fail_closed(what: str, call: Callable[[], Any]) -> Any:
    """``call()``; any non-``OSError`` failure (``ctypes.ArgumentError``, no ABI off Windows) becomes ``OSError``."""
    try:
        return call()
    except OSError:
        raise
    except Exception as exc:  # noqa: BLE001 - every Win32 failure here is a refusal, never a pass
        raise OSError(f"{what}: {exc}") from exc


def _read_table(table_class: int, family: int = _AF_INET) -> bytes:
    import ctypes
    import ctypes.wintypes

    from ouroboros.platform_layer import _iphlpapi  # declared in platform_win32_abi; absent off Windows

    size = ctypes.wintypes.DWORD(0)
    buf = ctypes.create_string_buffer(0)
    for _ in range(8):  # the table may grow between the size probe and the read
        rc = _iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(size), False, family, table_class, 0)
        if rc == 0:
            return buf.raw
        if rc != _ERROR_INSUFFICIENT_BUFFER:
            raise OSError(f"GetExtendedTcpTable failed with Win32 error {rc}")
        buf = ctypes.create_string_buffer(size.value + 4096)
    raise OSError("GetExtendedTcpTable kept growing")


def _read_rows(table_class: int, family: int = _AF_INET) -> list[TcpRow]:
    """The TCP table of ``table_class`` for ``family`` from ``iphlpapi``; raise ``OSError`` when unreadable."""
    raw = _fail_closed("the TCP table could not be read", lambda: _read_table(table_class, family))
    (count,) = struct.unpack_from("<I", raw, 0)
    rows = []
    for index in range(count):  # ports in network order in the low word of their DWORD
        if family == _AF_INET6:  # MIB_TCP6ROW_OWNER_PID: 56 bytes, the state after both addresses
            laddr, _ls, lport, raddr, _rs, rport, state, pid = struct.unpack_from("<16sII16sIIII", raw, 4 + index * 56)
            local, remote = socket.inet_ntop(socket.AF_INET6, laddr), socket.inet_ntop(socket.AF_INET6, raddr)
        else:  # MIB_TCPROW_OWNER_PID: six DWORDs
            state, laddr, lport, raddr, rport, pid = struct.unpack_from("<6I", raw, 4 + index * 24)
            local, remote = socket.inet_ntoa(struct.pack("<I", laddr)), socket.inet_ntoa(struct.pack("<I", raddr))
        rows.append(TcpRow(state, (local, socket.ntohs(lport & 0xFFFF)), (remote, socket.ntohs(rport & 0xFFFF)), pid))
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


def loopback_only(v4_rows: Iterable[TcpRow], v6_rows: Iterable[TcpRow], port: int) -> bool:
    """Whether ``port`` has an IPv4 listener on ``127.0.0.1``, none on another IPv4 address and none on an IPv6
    address but ``::1``."""
    def addresses(rows: Iterable[TcpRow]) -> set[str]:
        return {row.laddr[0] for row in rows if row.state == _MIB_TCP_STATE_LISTEN and row.laddr[1] == port}

    return addresses(v4_rows) == {_LOOPBACK} and addresses(v6_rows) <= {"::1"}


def port_is_loopback_only(port: Any) -> bool:
    """:func:`loopback_only` over the live listener tables of both families. "Not proven" (``False``) off Windows,
    for a port outside 1..65535 and whenever a table cannot be read."""
    if type(port) is not int or not 0 < port < 65536 or not _IS_WINDOWS:
        return False
    try:
        return loopback_only(_read_rows(_TCP_TABLE_OWNER_PID_LISTENER),
                             _read_rows(_TCP_TABLE_OWNER_PID_LISTENER, _AF_INET6), port)
    except Exception:  # noqa: BLE001 - an unreadable table proves nothing
        return False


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
                                     birth_of: Callable[[int], str] | None = None,
                                     require_sole_listener: bool = True) -> tuple[bool, str]:
    """Whether our connection ``127.0.0.1:local_port -> 127.0.0.1:remote_port`` ends in ``expected_pid``.

    Requires every reachable listener on ``remote_port`` to be ``expected_pid``, the server-side
    ESTABLISHED row ``(127.0.0.1:remote_port) <- (127.0.0.1:local_port)`` to be owned by it, and its
    birth to equal ``expected_birth``. Run before any request byte leaves the socket.

    ``require_sole_listener=False`` is the CLI's call to its own main server, whose listener holds
    ``127.0.0.1`` exclusively: the accepted row's owner and its birth decide alone. Other listeners on
    the port (``0.0.0.0``) neither pass nor refuse it; a refusal names them for diagnosis.
    """
    reader, birth = read_rows or _all_rows, birth_of or _birth
    if expected_pid <= 0 or not expected_birth:
        return False, "the channel descriptor names no process identity"
    holder = "the SSH process" if require_sole_listener else f"process {expected_pid}"

    def check() -> tuple[bool, str]:
        try:
            rows = reader()
        except Exception as exc:  # noqa: BLE001 - an unreadable table of any kind is a refusal
            return False, f"the TCP table could not be read: {exc}"
        owners = listener_owners(rows, remote_port)
        if require_sole_listener and owners != {expected_pid}:
            return False, f"the channel port is held by {sorted(owners) or 'nobody'}, not the SSH process"
        server = established_owner(rows, local=(_LOOPBACK, remote_port), remote=(_LOOPBACK, local_port))
        if server != expected_pid:
            seen = "" if require_sole_listener else (f" (accepted by {server or 'no single process'}; "
                                                     f"listening: {sorted(owners) or 'nobody'})")
            return False, f"the accepted connection does not belong to {holder}{seen}"
        return True, ""

    ok, why = _retry(check, deadline_sec)
    if ok and birth(expected_pid) != expected_birth:
        return False, f"{holder} was replaced (birth mismatch)"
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
        except Exception as exc:  # noqa: BLE001 - an unreadable table of any kind is a refusal
            return False, f"the TCP table could not be read: {exc}"
        if owner is None:
            return False, "the client connection is not in the TCP table"
        return ((True, "") if (owner, birth(owner)) in allowed
                else (False, f"the client process {owner} is not an SSH channel of this installation"))

    return _retry(check, deadline_sec)


def bind_windows_exclusive_loopback(port: int = 0) -> socket.socket:
    """An IPv4 listener on ``127.0.0.1:port`` that no other socket can bind on that address.

    ``SO_EXCLUSIVEADDRUSE`` covers the specific address only: another account may still bind ``0.0.0.0`` on the
    same port. Winsock documents that bind as succeeding and covering every interface except this address; on
    windows-2025 plain and ``SO_REUSEADDR`` binds of ``127.0.0.1`` failed (10048, 10013) and the wildcard succeeded.
    Once the listener is gone a wildcard listener may receive connections for ``127.0.0.1``, which is why every
    ``ssh.exe`` delivering to the door inherits its own handle to it (:func:`lend_listener`)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, _SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((_LOOPBACK, int(port)))
        sock.listen(64)
    except BaseException:
        sock.close()
        raise
    return sock


_SIO_BASE_HANDLE = 0x48000022  # _WSAIOR(IOC_WS2, 34): the base service provider's handle, beneath any layered one
# Errors that may pass (memory, system resources or sockets ran short, a call in progress, the network subsystem down):
# the next attempt may succeed. Any other refusal comes from the provider and lasts.
_PASSING = frozenset({8, 14, 1450, 10024, 10036, 10050, 10055})


def _passing(exc: BaseException) -> bool:
    """An allocation of ours that failed (``MemoryError``), or a Windows error in ``_PASSING``."""
    return isinstance(exc, MemoryError) or (isinstance(exc, OSError) and getattr(exc, "winerror", None) in _PASSING)


class ListenerNotInheritable(OSError):
    """The network provider gives this listener no handle a child can inherit (``SIO_BASE_HANDLE`` or the socket copy
    refused by a layered or non-IFS provider, or the base handle's inherit flag refused): lasting on this computer."""


class ListenerLoan:
    """A private copy of a listening socket whose base provider handle is inheritable, for the one ``CreateProcess``
    that lists it (``PROC_THREAD_ATTRIBUTE_HANDLE_LIST``); the listener's own socket and its flags stay untouched."""

    def __init__(self, copy: socket.socket, handle: int) -> None:
        self._copy, self.handle = copy, int(handle)

    def popen_kwargs(self) -> dict:
        """``Popen`` arguments that make this handle, besides the std handles CPython lists itself, the only one the
        child inherits (``close_fds`` keeps every other inheritable handle out)."""
        import subprocess

        return {"startupinfo": subprocess.STARTUPINFO(lpAttributeList={"handle_list": [self.handle]}),
                "close_fds": True}

    def release(self) -> None:
        """Clear the inherit flag and close the copy (idempotent): from then on this process has no inheritable
        handle to the listener. Call it as soon as ``CreateProcess`` has returned."""
        copy, self._copy = self._copy, None
        if copy is not None:
            try:
                os.set_handle_inheritable(self.handle, False)  # type: ignore[attr-defined]  # Windows only
            except (AttributeError, OSError):
                pass  # closing the copy below closes this handle as well
            copy.close()


def lend_listener(sock: socket.socket) -> ListenerLoan:
    """A :class:`ListenerLoan` of the listening ``sock`` (Windows): ``WSADuplicateSocket`` within this process, the
    copy's base provider handle (``SIO_BASE_HANDLE``, beneath any layered provider), made inheritable with
    ``SetHandleInformation`` (Microsoft lists sockets among the objects a process can inherit; ``DuplicateHandle`` into
    another process is documented as unsafe for sockets). A child that inherits it keeps the listener open: the kernel
    endpoint closes only with its last handle, after ``sock`` and this process. Raises
    :class:`ListenerNotInheritable` for a provider's refusal; one that may pass (``_passing``) is raised as it is."""
    try:
        copy = sock.dup()
    except (OSError, MemoryError) as exc:
        if _passing(exc):
            raise
        raise ListenerNotInheritable(f"the door listener could not be copied: {exc}") from exc
    try:
        import ctypes
        import ctypes.wintypes

        from ouroboros.platform_layer import _ws2_32  # declared in platform_win32_abi; absent off Windows

        base, size = ctypes.c_size_t(0), ctypes.wintypes.DWORD(0)
        if _ws2_32.WSAIoctl(copy.fileno(), _SIO_BASE_HANDLE, None, 0, ctypes.byref(base), ctypes.sizeof(base),
                            ctypes.byref(size), None, None) != 0 or base.value in (0, ctypes.c_size_t(-1).value):
            refused = OSError(f"SIO_BASE_HANDLE failed with Winsock error {(code := ctypes.get_last_error())}")
            refused.winerror = code
            raise refused
        os.set_handle_inheritable(base.value, True)  # type: ignore[attr-defined]  # Windows only
        return ListenerLoan(copy, base.value)
    except BaseException as exc:
        copy.close()
        if not isinstance(exc, Exception) or _passing(exc):
            raise
        raise ListenerNotInheritable(f"the door listener's base handle cannot be inherited: {exc}") from exc


class PrivatePathViolation(OSError):
    """A verified refusal (a link or reparse point, a foreign owner, not a directory, an open DACL): it lasts until the
    owner repairs the path. A plain ``OSError`` from these checks is one that could not finish."""


def _is_reparse(path: pathlib.Path) -> bool:
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _sid_bytes(psid: Any) -> bytes:
    """The SID at ``psid``: revision, sub-authority count, 6-byte authority, then that many 32-bit values."""
    import ctypes

    return ctypes.string_at(psid, 8 + 4 * ctypes.string_at(psid, 2)[1])


def _security_dlls() -> tuple[Any, Any]:
    from ouroboros.platform_layer import _advapi32, _kernel32  # declared in platform_win32_abi; absent off Windows

    return _advapi32, _kernel32


def _current_account_sids() -> set[bytes]:
    """This token's user SID and default-owner SID (an elevated token's objects); raise ``OSError`` when either is
    unread: a partial set would make our own object a foreign one."""
    import ctypes
    import ctypes.wintypes

    _advapi32, _kernel32 = _security_dlls()
    token, sids = ctypes.wintypes.HANDLE(), set()
    if not _advapi32.OpenProcessToken(_kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
        raise OSError("this process token could not be opened")
    try:
        for info_class, name in ((1, "user"), (4, "default owner")):  # both start with the SID pointer
            size = ctypes.wintypes.DWORD(0)
            _advapi32.GetTokenInformation(token, info_class, None, 0, ctypes.byref(size))
            buf = ctypes.create_string_buffer(max(size.value, 64))
            read = _advapi32.GetTokenInformation(token, info_class, buf, ctypes.sizeof(buf), ctypes.byref(size))
            sid = ctypes.c_void_p.from_buffer(buf)  # pointer objects only
            if not read or not sid.value:
                raise OSError(f"this token's {name} SID could not be read")
            sids.add(_sid_bytes(sid))
    finally:
        _kernel32.CloseHandle(token)
    return sids


def _owner_is_current_account(path: pathlib.Path) -> bool:
    """The object's owner SID equals this token's user or default-owner SID (an elevated token's objects); raise
    ``OSError`` when the owner cannot be read."""
    import ctypes

    _advapi32, _kernel32 = _security_dlls()
    owner, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
    if rc := _advapi32.GetNamedSecurityInfoW(str(path), 1, 1, ctypes.byref(owner), None, None, None,
                                             ctypes.byref(descriptor)):  # an owner not read is no foreign owner
        raise OSError(f"the owner of {path} could not be read: GetNamedSecurityInfoW failed with Win32 error {rc}")
    try:
        return bool(owner.value) and _sid_bytes(owner) in _current_account_sids()
    finally:
        _kernel32.LocalFree(descriptor)


OWNER_RIGHTS_SID = bytes.fromhex("010100000000000304000000")  # S-1-3-4, the one entry restrict_to_owner writes


def dacl_entries(acl: bytes) -> list[tuple[int, int, bytes]] | None:
    """Every ``(type, mask, SID)`` entry of a raw DACL; ``None`` when the list is malformed. Bounded by the bytes the
    list holds, never by the counts it announces. Only allow (0) and deny (1) entries carry a SID read here: any other
    type comes back with ``b""``, for the caller to refuse. Pure."""
    if len(acl) < 8:
        return None
    entries, offset = [], 8
    for _ in range(struct.unpack_from("<H", acl, 4)[0]):  # ACL header: revision, pad, size, entry count, pad
        if offset % 4 or offset + 8 > len(acl):  # each ACE starts on a DWORD boundary
            return None
        kind, size, mask = struct.unpack_from("<BxHI", acl, offset)  # ACE header: type, flags, size; then the mask
        if size < 16 or offset + size > len(acl):
            return None
        sid = acl[offset + 8:offset + size] if kind in (0, 1) else b""
        if sid and len(sid) < 8 + 4 * sid[1]:
            return None
        entries.append((kind, mask, sid[:8 + 4 * sid[1]] if sid else b""))
        offset += size
    return entries


def private_dacl_problem(acl: bytes | None, account: Iterable[bytes]) -> str:
    """Why a raw DACL lets an account other than ours open the object; ``""`` when only we may.

    Every allow entry must name Owner Rights or one of ``account``'s SIDs; a deny entry only takes access
    away. A null DACL, an entry of any other type and a malformed list are refusals. Pure."""
    if acl is None:
        return "has a null DACL, which lets every account in"
    if (entries := dacl_entries(acl)) is None:
        return "has a malformed DACL"
    allowed = {OWNER_RIGHTS_SID, *account}
    for kind, _mask, sid in entries:
        if kind not in (0, 1):  # ACCESS_ALLOWED_ACE, ACCESS_DENIED_ACE (which only takes access away)
            return f"has an access entry of type {kind} this check does not read"
        if kind == 0 and sid not in allowed:
            return "lets another account in"
    return ""


def _handle_security(fd: int) -> tuple[bytes, bytes | None]:
    """Owner SID and DACL (None when null) for access checks on the open file.

    GetSecurityInfo's view of inherited entries can change with the parent directory.
    For bytewise comparisons across renames use ``windows_stored_file_security``.
    """
    import ctypes
    import msvcrt

    _advapi32, _kernel32 = _security_dlls()
    owner, dacl, descriptor = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    rc = _advapi32.GetSecurityInfo(msvcrt.get_osfhandle(fd), 1, 0x1 | 0x4, ctypes.byref(owner), None,
                                   ctypes.byref(dacl), None, ctypes.byref(descriptor))  # file: OWNER | DACL
    if rc != 0:
        raise OSError(f"GetSecurityInfo failed with Win32 error {rc}")
    try:
        if not owner.value:
            raise OSError("the open file names no owner")
        size = struct.unpack_from("<H", ctypes.string_at(dacl, 8), 2)[0] if dacl.value else 0
        return _sid_bytes(owner), (ctypes.string_at(dacl, size) if dacl.value else None)
    finally:
        _kernel32.LocalFree(descriptor)


_RELATIVE_SD = struct.Struct("<BxHI8xI")  # revision, control, owner and DACL offsets (skip group and SACL)
_SID_MAX_SUB_AUTHORITIES = 15


def _stored_owner_dacl(raw: bytes) -> tuple[bytes, bytes | None]:
    """Extract both fields from a self-relative SECURITY_DESCRIPTOR within the kernel's returned byte count."""
    if len(raw) < _RELATIVE_SD.size:
        raise OSError("short file security descriptor")
    revision, control, owner, dacl = _RELATIVE_SD.unpack_from(raw)
    if revision != 1 or control & 0x8004 != 0x8004:  # SE_SELF_RELATIVE | SE_DACL_PRESENT
        raise OSError("incomplete file security descriptor")

    def has_header(offset: int) -> bool:
        return offset % 4 == 0 and _RELATIVE_SD.size <= offset <= len(raw) - 8  # SID and ACL headers

    if not has_header(owner) or raw[owner] != 1 or raw[owner + 1] > _SID_MAX_SUB_AUTHORITIES:
        raise OSError("invalid file owner SID")
    end = owner + 8 + 4 * raw[owner + 1]
    if end > len(raw):
        raise OSError("short file owner SID")
    sid = raw[owner:end]
    if not dacl:
        return sid, None  # explicitly null, unlike an ACL with zero entries
    if not has_header(dacl) or not 2 <= raw[dacl] <= 4:
        raise OSError("invalid file DACL header")
    size = struct.unpack_from("<H", raw, dacl + 2)[0]
    if size % 4 or dacl + size > len(raw) or (owner < dacl + size and dacl < end):
        raise OSError("invalid file DACL extent")
    acl = raw[dacl:dacl + size]
    if dacl_entries(acl) is None:
        raise OSError("malformed file DACL")
    return sid, acl  # all AclSize bytes, including ACE flags, order and unused space


def windows_stored_file_security(fd: int) -> tuple[bytes, bytes | None]:
    """The open file's stored owner SID and DACL for inventory. Raise OSError if either is unconfirmed."""
    def read() -> tuple[bytes, bytes | None]:
        import ctypes
        import ctypes.wintypes
        import msvcrt

        _advapi32, _ = _security_dlls()
        # One OWNER | DACL query fits the header, the largest SID and a WORD-sized ACL.
        buf = ctypes.create_string_buffer(_RELATIVE_SD.size + 8 + 4 * _SID_MAX_SUB_AUTHORITIES + (1 << 16))
        used = ctypes.wintypes.DWORD()
        handle = msvcrt.get_osfhandle(fd)
        if not _advapi32.GetKernelObjectSecurity(handle, 0x1 | 0x4, buf, len(buf), ctypes.byref(used)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not 0 < used.value <= len(buf):
            raise OSError("invalid file security descriptor length")
        return _stored_owner_dacl(buf[:used.value])

    return _fail_closed("the stored security of the open file could not be read", read)


def verify_windows_private_handle(fd: int) -> None:
    """Refuse the file an open descriptor holds unless this account owns it and only this account may open it.

    Owner and DACL are read from that descriptor's own handle, so the bytes its caller then reads from it are the
    ones checked; raise ``OSError``, never pass, when they cannot be read."""
    owner, acl = _fail_closed("the security of the open file could not be read", lambda: _handle_security(fd))
    account = _fail_closed("this account's SIDs could not be read", _current_account_sids)
    if owner not in account:
        raise PrivatePathViolation("the open file is not owned by the current Windows account")
    if why := private_dacl_problem(acl, account):
        raise PrivatePathViolation(f"the open file {why}")


def verify_windows_owned_path(path: Any, *, owner_check: Callable[[pathlib.Path], bool] | None = None) -> pathlib.Path:
    """Refuse a symlink/junction or a foreign owner (:class:`PrivatePathViolation`) and an owner that could not be
    read (``OSError``). Changes nothing."""
    target = pathlib.Path(path)
    if _is_reparse(target):
        raise PrivatePathViolation(f"{target} is a symlink or reparse point")
    if not _fail_closed(f"the owner of {target} could not be read",
                        lambda: (owner_check or _owner_is_current_account)(target)):
        raise PrivatePathViolation(f"{target} is not owned by the current Windows account")
    return target


def verify_windows_owner_only_path(path: Any, *, owner_check: Callable[[pathlib.Path], bool] | None = None) -> None:
    """:func:`verify_windows_owned_path`, then apply the owner-only DACL; raise ``OSError``."""
    target = str(verify_windows_owned_path(path, owner_check=owner_check))

    def restrict() -> None:
        from ouroboros.platform_layer import restrict_to_owner

        restrict_to_owner(target)

    _fail_closed(f"the owner-only DACL of {target} could not be applied", restrict)


def ensure_windows_owner_only_dir(path: Any, *,
                                  owner_check: Callable[[pathlib.Path], bool] | None = None) -> pathlib.Path:
    """Create ``path`` and its ``state`` parent if needed; both must be real directories owned by this account.

    Only ``path`` gets the owner-only DACL: the shared ``state`` parent is verified, never rewritten. A missing
    data root above ``state`` is created first (ordinary folders, inherited ACL), as on POSIX.
    """
    target = pathlib.Path(path)
    target.parent.parent.mkdir(parents=True, exist_ok=True)
    for directory, verify in ((target.parent, verify_windows_owned_path), (target, verify_windows_owner_only_path)):
        try:
            directory.mkdir(exist_ok=True)
        except FileExistsError:
            pass  # something other than a directory stands there: judged below
        if not stat.S_ISDIR(os.lstat(directory).st_mode):
            raise PrivatePathViolation(f"{directory} is not a directory")
        verify(directory, owner_check=owner_check)
    return target
