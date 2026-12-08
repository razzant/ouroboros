#!/usr/bin/env python3
"""Gate 1: Win32 facts through ctypes (standard library only, 64-bit Python).

Shared by the probe (the runner account A, elevated), actor.py (A at medium integrity, the
non-admin accounts B and C) and cli_probe.py (inside SSH sessions). Functions return facts; an
API that fails is reported as text ("winerror N") in the returned dict or raised as OSError.
Nothing here changes system state except the launch, job and privilege helpers named so.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import os
import re
import socket
import struct
import time

U32 = ctypes.c_uint32
HANDLE = ctypes.c_void_p
PVOID = ctypes.c_void_p
BOOL = ctypes.c_int
LPWSTR = ctypes.c_wchar_p

PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
TOKEN_ASSIGN_PRIMARY, TOKEN_DUPLICATE, TOKEN_QUERY = 0x0001, 0x0002, 0x0008
TOKEN_ADJUST_PRIVILEGES, TOKEN_ADJUST_DEFAULT = 0x0020, 0x0080
WAIT_TIMEOUT = 0x102
ERROR_INVALID_PARAMETER = 87
ERROR_INSUFFICIENT_BUFFER = 122
STATUS_INFO_LENGTH_MISMATCH = 0xC0000004
TCP_TABLE_OWNER_PID_LISTENER, TCP_TABLE_OWNER_PID_CONNECTIONS, TCP_TABLE_OWNER_PID_ALL = 3, 4, 5
TCP_STATES = {1: "CLOSED", 2: "LISTEN", 3: "SYN_SENT", 4: "SYN_RCVD", 5: "ESTABLISHED", 6: "FIN_WAIT1",
              7: "FIN_WAIT2", 8: "CLOSE_WAIT", 9: "CLOSING", 10: "LAST_ACK", 11: "TIME_WAIT", 12: "DELETE_TCB"}
TOKEN_USER, TOKEN_GROUPS, TOKEN_OWNER, TOKEN_SESSION_ID = 1, 2, 4, 12
TOKEN_ELEVATION_TYPE, TOKEN_ELEVATION, TOKEN_INTEGRITY_LEVEL = 18, 20, 25
SE_GROUP_ENABLED, SE_GROUP_USE_FOR_DENY_ONLY, SE_GROUP_INTEGRITY = 0x4, 0x10, 0x20
LUA_TOKEN = 0x4
CREATE_NEW_CONSOLE, CREATE_UNICODE_ENVIRONMENT, CREATE_NO_WINDOW = 0x10, 0x400, 0x08000000
LOGON_WITH_PROFILE = 1
STARTF_USESHOWWINDOW = 0x1
ADMINISTRATORS_SID, USERS_SID, SYSTEM_SID = "S-1-5-32-544", "S-1-5-32-545", "S-1-5-18"
MEDIUM_IL_SID = "S-1-16-8192"
IL_NAMES = {0: "Untrusted", 4096: "Low", 8192: "Medium", 8448: "MediumPlus", 12288: "High", 16384: "System",
            20480: "Protected"}
ELEVATION_TYPES = {1: "default", 2: "full", 3: "limited"}
LABEL_ABBREV = {"LW": "Low", "ME": "Medium", "MP": "MediumPlus", "HI": "High", "SI": "System"}
TABLE_READ = ("one GetExtendedTcpTable(TCP_TABLE_OWNER_PID_ALL) call per address family: the listener and the "
              "connection rows of a family come from the same fresh OS read; IPv4 and IPv6 are two calls")
PRODUCT_READ = ("two separate GetExtendedTcpTable calls, IPv4 only, as ouroboros/platform_tcp_owner._all_rows reads "
                "them: TCP_TABLE_OWNER_PID_LISTENER, then TCP_TABLE_OWNER_PID_CONNECTIONS")


class MIB_TCPROW_OWNER_PID(ctypes.Structure):
    _fields_ = [(n, U32) for n in ("dwState", "dwLocalAddr", "dwLocalPort", "dwRemoteAddr", "dwRemotePort",
                                   "dwOwningPid")]


class MIB_TCP6ROW_OWNER_PID(ctypes.Structure):
    _fields_ = [("ucLocalAddr", ctypes.c_ubyte * 16), ("dwLocalScopeId", U32), ("dwLocalPort", U32),
                ("ucRemoteAddr", ctypes.c_ubyte * 16), ("dwRemoteScopeId", U32), ("dwRemotePort", U32),
                ("dwState", U32), ("dwOwningPid", U32)]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", U32), ("cntUsage", U32), ("th32ProcessID", U32), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", U32), ("cntThreads", U32), ("th32ParentProcessID", U32),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", U32), ("szExeFile", ctypes.c_wchar * 260)]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", U32), ("lpReserved", LPWSTR), ("lpDesktop", LPWSTR), ("lpTitle", LPWSTR), ("dwX", U32),
                ("dwY", U32), ("dwXSize", U32), ("dwYSize", U32), ("dwXCountChars", U32), ("dwYCountChars", U32),
                ("dwFillAttribute", U32), ("dwFlags", U32), ("wShowWindow", ctypes.c_uint16),
                ("cbReserved2", ctypes.c_uint16), ("lpReserved2", PVOID), ("hStdInput", HANDLE),
                ("hStdOutput", HANDLE), ("hStdError", HANDLE)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", HANDLE), ("hThread", HANDLE), ("dwProcessId", U32), ("dwThreadId", U32)]


class LUID(ctypes.Structure):
    _fields_ = [("LowPart", U32), ("HighPart", ctypes.c_int32)]


class TOKEN_PRIVILEGES1(ctypes.Structure):
    _fields_ = [("PrivilegeCount", U32), ("Luid", LUID), ("Attributes", U32)]


class SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", PVOID), ("Attributes", U32)]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", U32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", U32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", U32), ("SchedulingClass", U32)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                               "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class WTS_PROCESS_INFO_EXW(ctypes.Structure):  # 64 bytes on x64
    _fields_ = [("SessionId", U32), ("ProcessId", U32), ("pProcessName", LPWSTR), ("pUserSid", PVOID),
                ("NumberOfThreads", U32), ("HandleCount", U32), ("PagefileUsage", U32), ("PeakPagefileUsage", U32),
                ("WorkingSetSize", U32), ("PeakWorkingSetSize", U32), ("UserTime", ctypes.c_int64),
                ("KernelTime", ctypes.c_int64)]


class _Api:
    """Prototypes of the calls used here (64-bit handles need explicit restypes)."""

    def __init__(self):
        k = self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        a = self.adv = ctypes.WinDLL("advapi32", use_last_error=True)
        i = self.iph = ctypes.WinDLL("iphlpapi", use_last_error=True)
        n = self.nt = ctypes.WinDLL("ntdll")
        P = ctypes.POINTER
        PSI, PPI = P(STARTUPINFOW), P(PROCESS_INFORMATION)
        for lib, name, argtypes, restype in (
                (k, "OpenProcess", [U32, BOOL, U32], HANDLE),
                (k, "CloseHandle", [HANDLE], BOOL),
                (k, "GetCurrentProcess", [], HANDLE),
                (k, "GetProcessTimes", [HANDLE] + [P(ctypes.c_uint64)] * 4, BOOL),
                (k, "QueryFullProcessImageNameW", [HANDLE, U32, LPWSTR, P(U32)], BOOL),
                (k, "ProcessIdToSessionId", [U32, P(U32)], BOOL),
                (k, "WaitForSingleObject", [HANDLE, U32], U32),
                (k, "TerminateProcess", [HANDLE, ctypes.c_uint], BOOL),
                (k, "GetExitCodeProcess", [HANDLE, P(U32)], BOOL),
                (k, "LocalFree", [PVOID], PVOID),
                (k, "CreateToolhelp32Snapshot", [U32, U32], HANDLE),
                (k, "Process32FirstW", [HANDLE, P(PROCESSENTRY32W)], BOOL),
                (k, "Process32NextW", [HANDLE, P(PROCESSENTRY32W)], BOOL),
                (k, "CreateJobObjectW", [PVOID, LPWSTR], HANDLE),
                (k, "SetInformationJobObject", [HANDLE, ctypes.c_int, PVOID, U32], BOOL),
                (k, "AssignProcessToJobObject", [HANDLE, HANDLE], BOOL),
                (k, "GetConsoleCP", [], U32),
                (k, "GetConsoleOutputCP", [], U32),
                (k, "GetACP", [], U32),
                (k, "GetOEMCP", [], U32),
                (a, "OpenProcessToken", [HANDLE, U32, P(HANDLE)], BOOL),
                (a, "GetTokenInformation", [HANDLE, ctypes.c_int, PVOID, U32, P(U32)], BOOL),
                (a, "SetTokenInformation", [HANDLE, ctypes.c_int, PVOID, U32], BOOL),
                (a, "ConvertSidToStringSidW", [PVOID, P(PVOID)], BOOL),
                (a, "ConvertStringSidToSidW", [LPWSTR, P(PVOID)], BOOL),
                (a, "GetLengthSid", [PVOID], U32),
                (a, "LookupAccountSidW", [LPWSTR, PVOID, LPWSTR, P(U32), LPWSTR, P(U32), P(ctypes.c_int)], BOOL),
                (a, "LookupPrivilegeValueW", [LPWSTR, LPWSTR, P(LUID)], BOOL),
                (a, "AdjustTokenPrivileges", [HANDLE, BOOL, PVOID, U32, PVOID, PVOID], BOOL),
                (a, "CreateRestrictedToken", [HANDLE, U32, U32, PVOID, U32, PVOID, U32, PVOID, P(HANDLE)], BOOL),
                (a, "CreateProcessAsUserW", [HANDLE, LPWSTR, LPWSTR, PVOID, PVOID, BOOL, U32, PVOID, LPWSTR, PSI, PPI],
                 BOOL),
                (a, "CreateProcessWithTokenW", [HANDLE, U32, LPWSTR, LPWSTR, U32, PVOID, LPWSTR, PSI, PPI], BOOL),
                (a, "CreateProcessWithLogonW", [LPWSTR, LPWSTR, LPWSTR, U32, LPWSTR, LPWSTR, U32, PVOID, LPWSTR, PSI,
                                                PPI], BOOL),
                (a, "GetNamedSecurityInfoW", [LPWSTR, ctypes.c_int, U32, P(PVOID), P(PVOID), P(PVOID), P(PVOID),
                                              P(PVOID)], U32),
                (a, "ConvertSecurityDescriptorToStringSecurityDescriptorW", [PVOID, U32, U32, P(PVOID), P(U32)], BOOL),
                (a, "ConvertStringSecurityDescriptorToSecurityDescriptorW", [LPWSTR, U32, P(PVOID), P(U32)], BOOL),
                (a, "GetSecurityDescriptorDacl", [PVOID, P(BOOL), P(PVOID), P(BOOL)], BOOL),
                (i, "GetExtendedTcpTable", [PVOID, P(U32), BOOL, U32, ctypes.c_int, U32], U32),
                (n, "NtQuerySystemInformation", [ctypes.c_int, PVOID, U32, P(U32)], ctypes.c_long),
                (n, "NtQueryInformationProcess", [HANDLE, ctypes.c_int, PVOID, U32, P(U32)], ctypes.c_long)):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype


_API = None


def api() -> _Api:
    global _API
    if _API is None:
        _API = _Api()
    return _API


def last_error() -> str:
    return f"winerror {ctypes.get_last_error()}"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def filetime_utc(ft) -> str | None:
    if not ft:
        return None
    return (dt.datetime(1601, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(microseconds=int(ft) // 10)).isoformat(
        timespec="microseconds")


def clip(text, limit: int = 400) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[:limit] + f"...[{len(text) - limit} more]"


# ----------------------------------------------------------------------------- SIDs and tokens

def sid_text(psid) -> str | None:
    if not psid:
        return None
    out = PVOID()
    if not api().adv.ConvertSidToStringSidW(psid, ctypes.byref(out)):
        return None
    try:
        return ctypes.wstring_at(out.value)
    finally:
        api().k32.LocalFree(out)


def sid_name(psid) -> str | None:
    if not psid:
        return None
    name, dom = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
    n, d, use = U32(256), U32(256), ctypes.c_int(0)
    if not api().adv.LookupAccountSidW(None, psid, name, ctypes.byref(n), dom, ctypes.byref(d), ctypes.byref(use)):
        return None
    return f"{dom.value}\\{name.value}" if dom.value else name.value


def sid_from_text(text: str) -> PVOID:
    """A PSID for a string SID; free it with free_sid()."""
    p = PVOID()
    if not api().adv.ConvertStringSidToSidW(text, ctypes.byref(p)):
        raise OSError(f"ConvertStringSidToSidW({text}): {last_error()}")
    return p


def free_sid(p) -> None:
    if p:
        api().k32.LocalFree(p)


def name_of_sid(text: str) -> str | None:
    try:
        p = sid_from_text(text)
    except OSError:
        return None
    try:
        return sid_name(p)
    finally:
        free_sid(p)


def _token_buffer(ht, cls: int):
    a, size = api(), U32(0)
    a.adv.GetTokenInformation(ht, cls, None, 0, ctypes.byref(size))
    if not size.value:
        raise OSError(f"GetTokenInformation({cls}) size: {last_error()}")
    buf = ctypes.create_string_buffer(size.value)
    if not a.adv.GetTokenInformation(ht, cls, buf, size, ctypes.byref(size)):
        raise OSError(f"GetTokenInformation({cls}): {last_error()}")
    return buf


def _sid_at(buf, offset: int = 0):
    return PVOID.from_buffer(buf, offset).value


def token_facts(ht) -> dict:
    """User, default owner, integrity level, elevation and the Administrators group state of a token."""
    out = {}
    for key, cls in (("user", TOKEN_USER), ("owner", TOKEN_OWNER)):
        try:
            psid = _sid_at(_token_buffer(ht, cls))
            out[key + "_sid"], out[key] = sid_text(psid), sid_name(psid)
        except OSError as e:
            out[key + "_error"] = str(e)
    try:
        sid = sid_text(_sid_at(_token_buffer(ht, TOKEN_INTEGRITY_LEVEL)))
        out["integrity_sid"] = sid
        rid = int(str(sid).rsplit("-", 1)[1])
        out["integrity"] = IL_NAMES.get(rid, str(rid))
    except (OSError, ValueError, IndexError) as e:
        out["integrity_error"] = str(e)
    for key, cls in (("elevation_type", TOKEN_ELEVATION_TYPE), ("elevated", TOKEN_ELEVATION),
                     ("token_session", TOKEN_SESSION_ID)):
        try:
            value = U32.from_buffer(_token_buffer(ht, cls)).value
            out[key] = (ELEVATION_TYPES.get(value, value) if key == "elevation_type"
                        else bool(value) if key == "elevated" else value)
        except OSError as e:
            out[key + "_error"] = str(e)
    try:
        buf = _token_buffer(ht, TOKEN_GROUPS)
        count = U32.from_buffer(buf).value
        groups = (SID_AND_ATTRIBUTES * count).from_buffer(buf, ctypes.sizeof(PVOID))
        state = "absent"
        for g in groups:
            if sid_text(g.Sid) == ADMINISTRATORS_SID:
                state = ("deny-only" if g.Attributes & SE_GROUP_USE_FOR_DENY_ONLY else
                         "enabled" if g.Attributes & SE_GROUP_ENABLED else f"attributes {g.Attributes:#x}")
        out["administrators_group"] = state
        out["group_count"] = count
    except (OSError, ValueError) as e:
        out["groups_error"] = str(e)
    return out


def own_token_facts() -> dict:
    a, ht = api(), HANDLE()
    if not a.adv.OpenProcessToken(a.k32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(ht)):
        return {"error": "OpenProcessToken: " + last_error()}
    try:
        return token_facts(ht)
    finally:
        a.k32.CloseHandle(ht)


def enable_privilege(name: str) -> str:
    """Enables a privilege the caller's token holds: 'enabled', 'not held ...' or an error text."""
    a, ht = api(), HANDLE()
    if not a.adv.OpenProcessToken(a.k32.GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                                  ctypes.byref(ht)):
        return "OpenProcessToken: " + last_error()
    try:
        luid = LUID()
        if not a.adv.LookupPrivilegeValueW(None, name, ctypes.byref(luid)):
            return "LookupPrivilegeValueW: " + last_error()
        tp = TOKEN_PRIVILEGES1(1, luid, 0x2)  # SE_PRIVILEGE_ENABLED
        ctypes.set_last_error(0)
        ok = a.adv.AdjustTokenPrivileges(ht, 0, ctypes.byref(tp), 0, None, None)
        err = ctypes.get_last_error()
        if not ok:
            return f"AdjustTokenPrivileges: winerror {err}"
        return "enabled" if err == 0 else f"not held (winerror {err})"
    finally:
        a.k32.CloseHandle(ht)


# ----------------------------------------------------------------------------- processes

def _cmdline_from_handle(h) -> str | None:
    a, size = api(), U32(0)
    a.nt.NtQueryInformationProcess(h, 60, None, 0, ctypes.byref(size))  # ProcessCommandLineInformation
    if not size.value:
        return None
    buf = ctypes.create_string_buffer(size.value + 16)
    status = a.nt.NtQueryInformationProcess(h, 60, buf, len(buf), ctypes.byref(size)) & 0xFFFFFFFF
    if status != 0:
        return f"<NtQueryInformationProcess status {status:#x}>"
    length = struct.unpack_from("<H", buf, 0)[0]
    ptr = struct.unpack_from("<Q", buf, 8)[0]
    return ctypes.wstring_at(ptr, length // 2) if ptr and length else ""


def process_facts(pid: int, token: bool = True, cmdline: bool = False) -> dict:
    """What this caller can learn about a PID by opening it with PROCESS_QUERY_LIMITED_INFORMATION:
    image, creation time, session and (if the token opens) the token's user, owner and integrity."""
    a, pid = api(), int(pid)
    out = {"pid": pid}
    sess = U32(0)
    if a.k32.ProcessIdToSessionId(pid, ctypes.byref(sess)):
        out["session"] = sess.value
    else:
        out["session_error"] = last_error()
    h = a.k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
    if not h:
        out["open"] = "failed: " + last_error()
        return out
    out["open"] = "ok"
    try:
        times = [ctypes.c_uint64() for _ in range(4)]
        if a.k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
            out["creation_filetime"], out["creation_utc"] = times[0].value, filetime_utc(times[0].value)
        else:
            out["times_error"] = last_error()
        buf, n = ctypes.create_unicode_buffer(1024), U32(1024)
        if a.k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            out["image"] = buf.value
        else:
            out["image_error"] = last_error()
        if token:
            ht = HANDLE()
            if a.adv.OpenProcessToken(h, TOKEN_QUERY, ctypes.byref(ht)):
                try:
                    out["token"] = token_facts(ht)
                finally:
                    a.k32.CloseHandle(ht)
            else:
                out["token_error"] = last_error()
        if cmdline:
            out["cmdline"] = clip(_cmdline_from_handle(h), 600)
    finally:
        a.k32.CloseHandle(h)
    return out


def process_cmdline(pid: int) -> str | None:
    a = api()
    h = a.k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not h:
        return None
    try:
        return _cmdline_from_handle(h)
    finally:
        a.k32.CloseHandle(h)


def pid_state(pid: int, birth: int | None = None) -> str:
    """'alive', 'gone', 'reused' (alive with another creation time) or 'unknown (...)'."""
    a = api()
    h = a.k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not h:
        err = ctypes.get_last_error()
        return "gone" if err == ERROR_INVALID_PARAMETER else f"unknown (winerror {err})"
    try:
        if a.k32.WaitForSingleObject(h, 0) != WAIT_TIMEOUT:
            return "gone"
        if birth:
            times = [ctypes.c_uint64() for _ in range(4)]
            if a.k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]) and times[0].value != int(birth):
                return "reused"
        return "alive"
    finally:
        a.k32.CloseHandle(h)


def toolhelp_processes() -> list:
    a = api()
    snap = a.k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == PVOID(-1).value:
        return []
    out = []
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = a.k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            out.append({"pid": int(e.th32ProcessID), "ppid": int(e.th32ParentProcessID), "exe": e.szExeFile})
            ok = a.k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        a.k32.CloseHandle(snap)
    return out


def nt_processes(pids=None) -> list:
    """NtQuerySystemInformation(SystemProcessInformation): PID, parent, image, creation time and session of
    every process, readable without opening any process (x64 layout)."""
    if ctypes.sizeof(PVOID) != 8:
        raise OSError("nt_processes needs 64-bit Python")
    a, size = api(), 1 << 20
    for _ in range(10):
        buf, ret = ctypes.create_string_buffer(size), U32(0)
        status = a.nt.NtQuerySystemInformation(5, buf, size, ctypes.byref(ret)) & 0xFFFFFFFF
        if status == 0:
            break
        if status != STATUS_INFO_LENGTH_MISMATCH:
            raise OSError(f"NtQuerySystemInformation status {status:#x}")
        size = max(size * 2, ret.value + 65536)
    else:
        raise OSError("NtQuerySystemInformation: buffer kept growing")
    out, off = [], 0
    while True:
        nxt = struct.unpack_from("<I", buf, off)[0]
        pid = struct.unpack_from("<Q", buf, off + 80)[0]
        if pids is None or pid in pids:
            name_len = struct.unpack_from("<H", buf, off + 56)[0]
            name_ptr = struct.unpack_from("<Q", buf, off + 64)[0]
            create = struct.unpack_from("<q", buf, off + 32)[0]
            out.append({"pid": int(pid), "ppid": int(struct.unpack_from("<Q", buf, off + 88)[0]),
                        "image": ctypes.wstring_at(name_ptr, name_len // 2) if name_ptr and name_len else "",
                        "creation_filetime": int(create), "creation_utc": filetime_utc(create),
                        "session": int(struct.unpack_from("<I", buf, off + 100)[0])})
        if nxt == 0:
            break
        off += nxt
    return out


def wts_processes(pids=None) -> list:
    """WTSEnumerateProcessesExW level 1: the user SID of every process, without opening processes."""
    w = ctypes.WinDLL("wtsapi32", use_last_error=True)
    w.WTSEnumerateProcessesExW.argtypes = [HANDLE, ctypes.POINTER(U32), U32, ctypes.POINTER(PVOID),
                                           ctypes.POINTER(U32)]
    w.WTSEnumerateProcessesExW.restype = BOOL
    w.WTSFreeMemoryExW.argtypes = [ctypes.c_int, PVOID, U32]
    w.WTSFreeMemoryExW.restype = BOOL
    level, ptr, count = U32(1), PVOID(), U32(0)
    if not w.WTSEnumerateProcessesExW(None, ctypes.byref(level), 0xFFFFFFFE, ctypes.byref(ptr), ctypes.byref(count)):
        raise OSError("WTSEnumerateProcessesExW: " + last_error())
    out = []
    try:
        arr = ctypes.cast(ptr, ctypes.POINTER(WTS_PROCESS_INFO_EXW))
        for i in range(count.value):
            e = arr[i]
            pid = int(e.ProcessId)
            if pids is not None and pid not in pids:
                continue
            sid = sid_text(e.pUserSid) if e.pUserSid else None
            out.append({"pid": pid, "session": int(e.SessionId), "name": e.pProcessName, "user_sid": sid,
                        "user": name_of_sid(sid) if sid else None})
    finally:
        w.WTSFreeMemoryExW(1, ptr, count)  # WTSTypeProcessInfoLevel1
    return out


def parent_chain(pid: int | None = None, depth: int = 6) -> list:
    procs = {p["pid"]: p for p in toolhelp_processes()}
    pid = int(pid or os.getpid())
    chain, seen = [], set()
    while pid and pid not in seen and len(chain) < depth:
        seen.add(pid)
        p = procs.get(pid)
        if p is None:
            break
        chain.append({"pid": pid, "exe": p["exe"], "cmdline": clip(process_cmdline(pid), 300)})
        pid = p["ppid"]
    return chain


def code_pages() -> dict:
    k = api().k32
    return {"console_cp": k.GetConsoleCP(), "console_output_cp": k.GetConsoleOutputCP(), "acp": k.GetACP(),
            "oemcp": k.GetOEMCP()}


# ----------------------------------------------------------------------------- TCP tables

def _port(value) -> int:
    return socket.ntohs(int(value) & 0xFFFF)


def _tcp_rows(family: int, table_class: int = TCP_TABLE_OWNER_PID_ALL) -> list:
    a, size = api(), U32(0)
    a.iph.GetExtendedTcpTable(None, ctypes.byref(size), 0, family, table_class, 0)
    for _ in range(8):
        buf = ctypes.create_string_buffer(size.value + 16384)
        size = U32(len(buf))
        rc = a.iph.GetExtendedTcpTable(buf, ctypes.byref(size), 0, family, table_class, 0)
        if rc == 0:
            break
        if rc != ERROR_INSUFFICIENT_BUFFER:
            raise OSError(f"GetExtendedTcpTable(family {family}) returned {rc}")
    else:
        raise OSError("GetExtendedTcpTable: the table kept growing")
    count = U32.from_buffer(buf).value
    out = []
    if family == socket.AF_INET:
        for r in (MIB_TCPROW_OWNER_PID * count).from_buffer(buf, 4):
            out.append({"fam": 4, "state": TCP_STATES.get(r.dwState, r.dwState),
                        "laddr": socket.inet_ntoa(int(r.dwLocalAddr).to_bytes(4, "little")),
                        "lport": _port(r.dwLocalPort),
                        "raddr": socket.inet_ntoa(int(r.dwRemoteAddr).to_bytes(4, "little")),
                        "rport": _port(r.dwRemotePort), "pid": int(r.dwOwningPid)})
    else:
        for r in (MIB_TCP6ROW_OWNER_PID * count).from_buffer(buf, 4):
            out.append({"fam": 6, "state": TCP_STATES.get(r.dwState, r.dwState),
                        "laddr": socket.inet_ntop(socket.AF_INET6, bytes(r.ucLocalAddr)), "lport": _port(r.dwLocalPort),
                        "raddr": socket.inet_ntop(socket.AF_INET6, bytes(r.ucRemoteAddr)),
                        "rport": _port(r.dwRemotePort), "pid": int(r.dwOwningPid)})
    return out


def tcp_snapshot() -> dict:
    """Every IPv4 and IPv6 TCP row with its owning PID (see TABLE_READ for how the rows were read)."""
    t0 = time.monotonic()
    started = utc_now()
    rows = _tcp_rows(socket.AF_INET)
    rows += _tcp_rows(socket.AF_INET6)
    return {"read": TABLE_READ, "t_utc": started, "ms": round((time.monotonic() - t0) * 1000, 2), "rows": rows}


def rows_on_port(snap: dict, *ports: int) -> list:
    wanted = {int(p) for p in ports if p}
    return [r for r in snap.get("rows", []) if r["lport"] in wanted or r["rport"] in wanted]


def listeners(snap: dict, port: int) -> list:
    return [r for r in snap.get("rows", []) if r["state"] == "LISTEN" and r["lport"] == int(port)]


def find_row(snap: dict, state: str, lport: int, rport: int | None = None, raddr: str | None = None,
             laddr: str | None = None):
    for r in snap.get("rows", []):
        if r["state"] != state or r["lport"] != int(lport):
            continue
        if rport is not None and r["rport"] != int(rport):
            continue
        if raddr is not None and r["raddr"] != raddr:
            continue
        if laddr is not None and r["laddr"] != laddr:
            continue
        return r
    return None


# ----------------------------------------------------------------------------- the product's own check

def product_rows() -> list:
    """The rows exactly as ouroboros/platform_tcp_owner reads them (see PRODUCT_READ)."""
    return (_tcp_rows(socket.AF_INET, TCP_TABLE_OWNER_PID_LISTENER)
            + _tcp_rows(socket.AF_INET, TCP_TABLE_OWNER_PID_CONNECTIONS))


def product_listener_owners(rows: list, port: int) -> set:
    """platform_tcp_owner.listener_owners: IPv4 listeners on 127.0.0.1:port or 0.0.0.0:port."""
    return {r["pid"] for r in rows if r["state"] == "LISTEN" and r["lport"] == int(port)
            and r["laddr"] in ("127.0.0.1", "0.0.0.0")}


def product_established_owner(rows: list, local: tuple, remote: tuple):
    """platform_tcp_owner.established_owner: the owner of the one ESTABLISHED row with exactly these ends."""
    found = {r["pid"] for r in rows if r["state"] == "ESTABLISHED" and (r["laddr"], r["lport"]) == tuple(local)
             and (r["raddr"], r["rport"]) == tuple(remote)}
    return found.pop() if len(found) == 1 else None


def birth(pid: int) -> str:
    """Process birth as text (the creation FILETIME), "" when unreadable: the product's birth token."""
    try:
        return str(process_facts(int(pid), token=False).get("creation_filetime") or "")
    except Exception:
        return ""


def product_verify(local_port: int, remote_port: int, expected_pid: int, expected_birth: str,
                   deadline_s: float = 0.25) -> dict:
    """platform_tcp_owner.verify_windows_loopback_tcp_peer, step by step: every reachable IPv4 listener on
    remote_port must be expected_pid, the server-side ESTABLISHED row (127.0.0.1:remote_port) <- (127.0.0.1:
    local_port) must be owned by it, retried with 5, 10, 20, 40, 50 ms backoff until deadline_s, then the
    birth must match. Returns ok, reason, the attempts and when the first passing read happened."""
    t0 = time.monotonic()
    end, delay, attempts = t0 + max(0.0, float(deadline_s)), 0.005, []
    ok, why = False, ""
    while True:
        ta = time.monotonic()
        try:
            rows = product_rows()
            owners = product_listener_owners(rows, remote_port)
            server = product_established_owner(rows, ("127.0.0.1", remote_port), ("127.0.0.1", local_port))
            read_error = None
        except Exception as e:
            owners, server, read_error = set(), None, f"{type(e).__name__}: {e}"
        att = {"ms": round((ta - t0) * 1000, 2), "read_ms": round((time.monotonic() - ta) * 1000, 2),
               "listener_owners": sorted(owners), "server_row_owner": server}
        if read_error:
            att["read_error"] = read_error
        attempts.append(att)
        if read_error:
            ok, why = False, f"the TCP table could not be read: {read_error}"
        elif owners != {expected_pid}:
            ok, why = False, f"the channel port is held by {sorted(owners) or 'nobody'}, not the SSH process"
        elif server != expected_pid:
            ok, why = False, "the accepted connection does not belong to the SSH process"
        else:
            ok, why = True, ""
        if ok or time.monotonic() + delay > end:
            break
        time.sleep(delay)
        delay = min(delay * 2, 0.05)
    out = {"read": PRODUCT_READ, "ok": ok, "reason": why, "attempts": len(attempts), "trace": attempts[-6:],
           "first_ok_ms": attempts[-1]["ms"] if ok else None, "total_ms": round((time.monotonic() - t0) * 1000, 2)}
    if ok:
        seen = birth(expected_pid)
        if seen != str(expected_birth):
            out.update(ok=False, reason="the SSH process was replaced (birth mismatch)", birth_seen=seen)
    return out


def admin_checks() -> dict:
    """P12: the different answers to "is this process an administrator": CheckTokenMembership(NULL,
    Administrators) (false for a filtered token, where the group is deny-only), IsUserAnAdmin, and the
    token's own group attributes, integrity and elevation type."""
    out = {}
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    adv.CheckTokenMembership.argtypes = [HANDLE, PVOID, ctypes.POINTER(BOOL)]
    adv.CheckTokenMembership.restype = BOOL
    admins = sid_from_text(ADMINISTRATORS_SID)
    try:
        member = BOOL(0)
        if adv.CheckTokenMembership(None, admins, ctypes.byref(member)):
            out["CheckTokenMembership_Administrators"] = bool(member.value)
        else:
            out["CheckTokenMembership_Administrators"] = "error: " + last_error()
    finally:
        free_sid(admins)
    try:
        sh = ctypes.WinDLL("shell32", use_last_error=True)
        sh.IsUserAnAdmin.restype = BOOL
        sh.IsUserAnAdmin.argtypes = []
        out["IsUserAnAdmin"] = bool(sh.IsUserAnAdmin())
    except Exception as e:
        out["IsUserAnAdmin"] = f"error: {type(e).__name__}: {e}"
    try:
        out["token"] = own_token_facts()
    except Exception as e:
        out["token"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def tree_listing(root: str, limit: int = 400) -> list:
    """Every directory and file under root with size, mtime, owner and label (P8)."""
    out = []
    if not os.path.exists(root):
        return out
    for base, dirs, files in os.walk(root):
        for name in sorted(dirs) + sorted(files):
            path = os.path.join(base, name)
            try:
                st = os.stat(path)
                item = {"path": path, "dir": name in dirs, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
            except OSError as e:
                item = {"path": path, "stat_error": str(e)[:120]}
            sec = file_security(path)
            item.update({k: sec.get(k) for k in ("owner_sid", "owner", "label", "error") if k in sec})
            item["sddl"] = sec.get("sddl")
            out.append(item)
            if len(out) >= limit:
                return out
    return out


def product_roots(env=None) -> dict:
    """ouroboros/launch_roots.configured_roots: data root and main port file as the product resolves them
    (OUROBOROS_DATA_DIR, else OUROBOROS_APP_ROOT/data, else Path.home()/Ouroboros/data; the port file is
    OUROBOROS_PORT_FILE, else <data>/state/server_port)."""
    import pathlib
    env = os.environ if env is None else env
    home = str(pathlib.Path.home())
    app_root = env.get("OUROBOROS_APP_ROOT") or os.path.join(home, "Ouroboros")
    data = env.get("OUROBOROS_DATA_DIR") or os.path.join(app_root, "data")
    port_file = (env.get("OUROBOROS_PORT_FILE") or "").strip() or os.path.join(data, "state", "server_port")
    return {"home": home, "app_root": app_root, "data_root": data, "port_file": port_file,
            "bindings_file": os.path.join(data, "state", "server_port.bindings.json"),
            "overrides_present": {k: k in env for k in ("OUROBOROS_DATA_DIR", "OUROBOROS_APP_ROOT",
                                                        "OUROBOROS_PORT_FILE", "OUROBOROS_CLIENT_PORT_FILE",
                                                        "OUROBOROS_URL")}}


# ----------------------------------------------------------------------------- files

def parse_label(sddl: str) -> dict:
    m = re.search(r"\(ML;([^;]*);([^;]*);([^;]*);([^;]*);([^)]*)\)", sddl or "")
    if not m:
        return {"label": "none (no explicit label: treated as Medium)"}
    sid = m.group(5)
    level = LABEL_ABBREV.get(sid)
    if level is None and sid.startswith("S-1-16-"):
        level = IL_NAMES.get(int(sid.rsplit("-", 1)[1]), sid)
    return {"label": level or sid, "policy": m.group(3), "ace_flags": m.group(1)}


def file_security(path: str) -> dict:
    """Owner and mandatory label (and the DACL as SDDL) of a file or directory."""
    a = api()
    owner, group, dacl, sacl, psd = PVOID(), PVOID(), PVOID(), PVOID(), PVOID()
    info = 0x1 | 0x2 | 0x4 | 0x10  # OWNER, GROUP, DACL, LABEL _SECURITY_INFORMATION
    rc = a.adv.GetNamedSecurityInfoW(str(path), 1, info, ctypes.byref(owner), ctypes.byref(group), ctypes.byref(dacl),
                                     ctypes.byref(sacl), ctypes.byref(psd))
    if rc != 0:
        return {"error": f"GetNamedSecurityInfoW returned {rc}"}
    try:
        out = {"owner_sid": sid_text(owner.value), "owner": sid_name(owner.value)}
        text, n = PVOID(), U32(0)
        if a.adv.ConvertSecurityDescriptorToStringSecurityDescriptorW(psd, 1, info, ctypes.byref(text), ctypes.byref(n)):
            out["sddl"] = ctypes.wstring_at(text.value)
            a.k32.LocalFree(text)
        out.update(parse_label(out.get("sddl", "")))
        return out
    finally:
        a.k32.LocalFree(psd)


# ----------------------------------------------------------------------------- jobs and launches

def kill_on_close_job():
    a = api()
    job = a.k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError("CreateJobObjectW: " + last_error())
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not a.k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        err = last_error()
        a.k32.CloseHandle(job)
        raise OSError("SetInformationJobObject: " + err)
    return job


def assign_to_job(job, hprocess) -> str:
    if not job or not hprocess:
        return "no job or process handle"
    return "ok" if api().k32.AssignProcessToJobObject(job, hprocess) else "AssignProcessToJobObject: " + last_error()


def terminate_pid(pid: int) -> str:
    a = api()
    h = a.k32.OpenProcess(PROCESS_TERMINATE, 0, int(pid))
    if not h:
        return "open failed: " + last_error()
    try:
        return "terminated" if a.k32.TerminateProcess(h, 1) else "TerminateProcess: " + last_error()
    finally:
        a.k32.CloseHandle(h)


class Launched:
    """A process started under another token; wait/kill by handle."""

    def __init__(self, hprocess, pid: int, method: str):
        self.h, self.pid, self.method = hprocess, pid, method

    def wait(self, timeout_s: float):
        """Exit code, or None while it still runs."""
        if not self.h:
            return None
        if api().k32.WaitForSingleObject(self.h, int(max(0.0, timeout_s) * 1000)) == WAIT_TIMEOUT:
            return None
        code = U32(0)
        api().k32.GetExitCodeProcess(self.h, ctypes.byref(code))
        return int(code.value)

    def kill(self) -> None:
        if self.h:
            api().k32.TerminateProcess(self.h, 1)

    def close(self) -> None:
        if self.h:
            api().k32.CloseHandle(self.h)
            self.h = None


def _startup() -> STARTUPINFOW:
    si = STARTUPINFOW()
    si.cb = ctypes.sizeof(si)
    si.dwFlags = STARTF_USESHOWWINDOW  # wShowWindow = 0 = SW_HIDE
    return si


def launch_with_logon(user: str, password: str, cmdline: str, cwd: str) -> Launched:
    """CreateProcessWithLogonW(LOGON_WITH_PROFILE): a fresh interactive logon of a local account, its own
    profile and an environment built from that profile."""
    a = api()
    si, pi = _startup(), PROCESS_INFORMATION()
    ok = a.adv.CreateProcessWithLogonW(user, ".", password, LOGON_WITH_PROFILE, None,
                                       ctypes.create_unicode_buffer(cmdline),
                                       CREATE_NEW_CONSOLE | CREATE_UNICODE_ENVIRONMENT, None, cwd,
                                       ctypes.byref(si), ctypes.byref(pi))
    if not ok:
        raise OSError("CreateProcessWithLogonW: " + last_error())
    a.k32.CloseHandle(pi.hThread)
    return Launched(pi.hProcess, int(pi.dwProcessId), "CreateProcessWithLogonW(LOGON_WITH_PROFILE)")


def medium_token():
    """The caller's token filtered the way UAC filters an administrator's desktop token: a LUA restricted
    token with Administrators deny-only, Medium integrity and the user as default owner."""
    a, facts = api(), {}
    own = HANDLE()
    if not a.adv.OpenProcessToken(a.k32.GetCurrentProcess(),
                                  TOKEN_ASSIGN_PRIMARY | TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_ADJUST_DEFAULT,
                                  ctypes.byref(own)):
        raise OSError("OpenProcessToken: " + last_error())
    new = HANDLE()
    admins = sid_from_text(ADMINISTRATORS_SID)
    try:
        disable = SID_AND_ATTRIBUTES(admins.value, 0)
        if not a.adv.CreateRestrictedToken(own, LUA_TOKEN, 1, ctypes.byref(disable), 0, None, 0, None,
                                           ctypes.byref(new)):
            raise OSError("CreateRestrictedToken: " + last_error())
    finally:
        free_sid(admins)
        a.k32.CloseHandle(own)
    medium = sid_from_text(MEDIUM_IL_SID)
    try:
        label = SID_AND_ATTRIBUTES(medium.value, SE_GROUP_INTEGRITY)
        if not a.adv.SetTokenInformation(new, TOKEN_INTEGRITY_LEVEL, ctypes.byref(label),
                                         ctypes.sizeof(label) + a.adv.GetLengthSid(medium)):
            facts["set_integrity_error"] = last_error()
    finally:
        free_sid(medium)
    try:
        owner = PVOID(_sid_at(_token_buffer(new, TOKEN_USER)))
        if not a.adv.SetTokenInformation(new, TOKEN_OWNER, ctypes.byref(owner), ctypes.sizeof(owner)):
            facts["set_owner_error"] = last_error()
    except OSError as e:
        facts["set_owner_error"] = str(e)
    # Run 1: without this the child died at once with 0xC0000142 (STATUS_DLL_INIT_FAILED). The default DACL of
    # an elevated administrator's token grants Administrators and SYSTEM only; with Administrators deny-only the
    # new process cannot open its own process and thread objects. UAC's filtered token grants the user instead.
    try:
        facts["default_dacl"] = set_default_dacl(new, sid_text(_sid_at(_token_buffer(new, TOKEN_USER))))
    except OSError as e:
        facts["default_dacl_error"] = str(e)
    facts["token"] = token_facts(new)
    return new, facts


TOKEN_DEFAULT_DACL = 6


def set_default_dacl(ht, user_sid: str) -> str:
    """Sets the token's default DACL to user and SYSTEM full control (what a UAC filtered token carries)."""
    a = api()
    sddl = f"D:(A;;GA;;;{user_sid})(A;;GA;;;SY)"
    psd, n = PVOID(), U32(0)
    if not a.adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(psd), ctypes.byref(n)):
        raise OSError("ConvertStringSecurityDescriptorToSecurityDescriptorW: " + last_error())
    try:
        present, dacl, defaulted = BOOL(), PVOID(), BOOL()
        if not a.adv.GetSecurityDescriptorDacl(psd, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)):
            raise OSError("GetSecurityDescriptorDacl: " + last_error())
        holder = PVOID(dacl.value)  # TOKEN_DEFAULT_DACL { PACL DefaultDacl; }
        if not a.adv.SetTokenInformation(ht, TOKEN_DEFAULT_DACL, ctypes.byref(holder), ctypes.sizeof(holder)):
            raise OSError("SetTokenInformation(TokenDefaultDacl): " + last_error())
        return sddl
    finally:
        a.k32.LocalFree(psd)


def launch_medium(cmdline: str, cwd: str):
    """Runs cmdline as the caller's account at medium integrity (see medium_token) with an environment built
    from the account's profile (CreateEnvironmentBlock, not inherited). Returns (Launched, facts)."""
    a = api()
    token, facts = medium_token()
    env = PVOID()
    ue = None
    try:
        try:
            ue = ctypes.WinDLL("userenv", use_last_error=True)
            ue.CreateEnvironmentBlock.argtypes = [ctypes.POINTER(PVOID), HANDLE, BOOL]
            ue.CreateEnvironmentBlock.restype = BOOL
            ue.DestroyEnvironmentBlock.argtypes = [PVOID]
            ue.DestroyEnvironmentBlock.restype = BOOL
            if ue.CreateEnvironmentBlock(ctypes.byref(env), token, 0):
                facts["environment"] = "CreateEnvironmentBlock(token, bInherit=FALSE)"
            else:
                facts["environment"] = "inherited: CreateEnvironmentBlock failed: " + last_error()
                env = PVOID()
        except OSError as e:
            facts["environment"] = f"inherited: userenv unavailable: {e}"
        si, pi = _startup(), PROCESS_INFORMATION()
        method = "CreateProcessAsUserW"
        ok = a.adv.CreateProcessAsUserW(token, None, ctypes.create_unicode_buffer(cmdline), None, None, 0,
                                        CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW, env, cwd, ctypes.byref(si),
                                        ctypes.byref(pi))
        if not ok:
            facts["CreateProcessAsUserW_error"] = last_error()
            si, pi = _startup(), PROCESS_INFORMATION()
            method = "CreateProcessWithTokenW"
            ok = a.adv.CreateProcessWithTokenW(token, 0, None, ctypes.create_unicode_buffer(cmdline),
                                               CREATE_UNICODE_ENVIRONMENT | CREATE_NEW_CONSOLE, env, cwd,
                                               ctypes.byref(si), ctypes.byref(pi))
        if not ok:
            raise OSError(f"{method}: {last_error()} (earlier: {facts.get('CreateProcessAsUserW_error')})")
        a.k32.CloseHandle(pi.hThread)
        facts["method"] = method
        return Launched(pi.hProcess, int(pi.dwProcessId), method), facts
    finally:
        if env and ue is not None:
            ue.DestroyEnvironmentBlock(env)
        a.k32.CloseHandle(token)
