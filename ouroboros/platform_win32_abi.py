"""Private Win32 ABI declarations for platform_layer's process, lock and file primitives.

Signatures and ctypes layouts share one identity; operations remain in the public
platform layer, which re-exports the calls that live beside their declarations here
(``restrict_to_owner``; ``hold_idle_sleep`` and ``on_mains`` for ``stay_awake.py``;
offline recovery), and in ``platform_tcp_owner`` (owner SID and DACL, kernel TCP
table, a socket's base handle).
No other module builds its own DLL handle: an undeclared call passes a 64-bit pointer
as a C int. Importing this module on another platform loads no native DLL.
"""

import pathlib
import sys


def windows_recovery_host() -> str:
    """Private comparison token for the Windows installation, or unknown.

    A copied disk image can carry the same MachineGuid. Not hardware identity,
    proof of a restart or evidence about execution on another host.
    """
    if sys.platform != "win32":
        return ""
    import hashlib
    import uuid

    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                            winreg.KEY_QUERY_VALUE | winreg.KEY_WOW64_64KEY) as key:
            value, kind = winreg.QueryValueEx(key, "MachineGuid")
        if kind != winreg.REG_SZ or not isinstance(value, str) or len(value) != 36:
            return ""
        guid = uuid.UUID(value)
        if str(guid) != value.lower() or guid.int in (0, (1 << 128) - 1):
            return ""
        return hashlib.sha256(b"ouroboros:windows-recovery:v1\0" + guid.bytes).hexdigest()
    except (ImportError, OSError, ValueError):
        return ""  # Never include even an ill-formed registry value in a diagnostic.


def windows_recovery_fixed_drive(path: pathlib.Path) -> bool:
    """Only an existing, absolute DOS path on a Windows fixed volume.

    Ask about the containing mount, not just the drive letter. This does not
    establish that a fixed volume is unshared, or lock the path against changes.
    """
    if sys.platform != "win32" or not path.is_absolute() or len(path.drive) != 2:
        return False
    try:
        resolved = path.resolve(strict=True)
        if resolved != path:  # no redirection through links, SUBST or UNC aliases
            return False
        root = ctypes.create_unicode_buffer(32768)
        if not _kernel32.GetVolumePathNameW(str(resolved), root, len(root)):
            return False
        return bool(root.value) and _kernel32.GetDriveTypeW(root.value) == 3  # DRIVE_FIXED
    except (OSError, RuntimeError, ValueError):
        return False


def windows_replace_unchanged(staged: pathlib.Path, target: pathlib.Path, expected: bytes) -> None:
    """Replace a local file only while its bytes still match, excluding even unlocked appends.

    The caller owns both names (no concurrent renames), validates independent files
    and flushes the private stage. Share delete to permit our own rename, not write:
    a writer already open refuses the hold, a later one cannot open the old file.
    No close-and-retry on systems without POSIX rename over an open destination.
    """
    if sys.platform != "win32":
        raise OSError("Windows rename required")
    import _winapi

    name = str(target.absolute())
    size = len(name.encode("utf-16-le"))  # bytes, not Python characters

    class FileRenameInfo(ctypes.Structure):
        _fields_ = [("Flags", ctypes.wintypes.DWORD), ("RootDirectory", ctypes.wintypes.HANDLE),
                    ("FileNameLength", ctypes.wintypes.DWORD), ("FileName", ctypes.wintypes.WCHAR * (size // 2 + 1))]

    info = FileRenameInfo(3, None, size, name)  # FILE_RENAME_REPLACE_IF_EXISTS | FILE_RENAME_POSIX_SEMANTICS
    old = _winapi.CreateFile(name, _winapi.GENERIC_READ, 1 | 4, 0, _winapi.OPEN_EXISTING, 0, 0)
    try:
        offset = 0
        while True:
            block, error = _winapi.ReadFile(old, 1024 * 1024)
            if error:
                raise ctypes.WinError(error)
            if not block:
                break
            if not expected.startswith(block, offset):
                raise ValueError("file changed during recovery")
            offset += len(block)
        if offset != len(expected):
            raise ValueError("file changed during recovery")
        source = _winapi.CreateFile(str(staged), 0x10000, 0, 0, _winapi.OPEN_EXISTING, 0, 0)  # DELETE
        try:
            if not _kernel32.SetFileInformationByHandle(source, 22, ctypes.byref(info), ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())  # FileRenameInfoEx refused
        finally:
            _winapi.CloseHandle(source)
    finally:
        _winapi.CloseHandle(old)


if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes

    # Snapshot the actual call error; declare full-width HANDLE ABI (ARCHITECTURE §1).
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", ctypes.wintypes.DWORD),
            ("OffsetHigh", ctypes.wintypes.DWORD),
            ("hEvent", ctypes.wintypes.HANDLE),
        ]

    # One complete ABI table for process presence, locks, Job ownership and console attachment.
    for _api_name, _result_type, _argument_types in (
        ("CreateJobObjectW", ctypes.wintypes.HANDLE, (ctypes.wintypes.LPVOID, ctypes.wintypes.LPCWSTR)),
        ("SetInformationJobObject", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.c_int, ctypes.wintypes.LPVOID, ctypes.wintypes.DWORD)),
        ("OpenProcess", ctypes.wintypes.HANDLE, (ctypes.wintypes.DWORD, ctypes.wintypes.BOOL, ctypes.wintypes.DWORD)),
        ("GetExitCodeProcess", ctypes.wintypes.BOOL, (ctypes.wintypes.HANDLE, ctypes.POINTER(ctypes.wintypes.DWORD))),
        ("GetProcessTimes", ctypes.wintypes.BOOL, (ctypes.wintypes.HANDLE, *(ctypes.POINTER(ctypes.wintypes.FILETIME),) * 4)),
        ("GetProcessId", ctypes.wintypes.DWORD, (ctypes.wintypes.HANDLE,)),
        ("GetCurrentProcess", ctypes.wintypes.HANDLE, ()),
        ("ReadProcessMemory", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.c_void_p, ctypes.wintypes.LPVOID, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t))),
        ("IsProcessInJob", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.wintypes.HANDLE, ctypes.POINTER(ctypes.wintypes.BOOL))),
        ("QueryInformationJobObject", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.c_int, ctypes.wintypes.LPVOID, ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD))),
        ("AssignProcessToJobObject", ctypes.wintypes.BOOL, (ctypes.wintypes.HANDLE, ctypes.wintypes.HANDLE)),
        ("TerminateJobObject", ctypes.wintypes.BOOL, (ctypes.wintypes.HANDLE, ctypes.wintypes.UINT)),
        ("WaitForSingleObject", ctypes.wintypes.DWORD, (ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD)),
        ("CloseHandle", ctypes.wintypes.BOOL, (ctypes.wintypes.HANDLE,)),
        ("LockFileEx", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD,
          ctypes.wintypes.DWORD, ctypes.wintypes.DWORD, ctypes.POINTER(_OVERLAPPED))),
        ("UnlockFileEx", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD,
          ctypes.wintypes.DWORD, ctypes.POINTER(_OVERLAPPED))),
        ("GetConsoleProcessList", ctypes.wintypes.DWORD,
         (ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.wintypes.DWORD)),
        ("GetVolumePathNameW", ctypes.wintypes.BOOL,
         (ctypes.wintypes.LPCWSTR, ctypes.wintypes.LPWSTR, ctypes.wintypes.DWORD)),
        ("GetDriveTypeW", ctypes.wintypes.UINT, (ctypes.wintypes.LPCWSTR,)),
        ("SetFileInformationByHandle", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.c_int, ctypes.wintypes.LPVOID, ctypes.wintypes.DWORD)),
    ):
        _api = getattr(_kernel32, _api_name)
        _api.restype, _api.argtypes = _result_type, _argument_types

    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    _ntdll = ctypes.WinDLL("ntdll")  # type: ignore[attr-defined]
    _iphlpapi = ctypes.WinDLL("iphlpapi", use_last_error=True)  # type: ignore[attr-defined]
    _ws2_32 = ctypes.WinDLL("ws2_32", use_last_error=True)  # type: ignore[attr-defined]
    for _dll, _api_name, _result_type, _argument_types in (
        (_advapi32, "ConvertStringSecurityDescriptorToSecurityDescriptorW", ctypes.wintypes.BOOL,
         (ctypes.wintypes.LPCWSTR, ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)),
        (_advapi32, "SetFileSecurityW", ctypes.wintypes.BOOL,
         (ctypes.wintypes.LPCWSTR, ctypes.wintypes.DWORD, ctypes.c_void_p)),
        # Owner SID of a path, owner and DACL of an open handle, SIDs of this token (PSID/PACL/PSECURITY_DESCRIPTOR
        # out-pointers stay full width).
        (_advapi32, "GetNamedSecurityInfoW", ctypes.wintypes.DWORD,
         (ctypes.wintypes.LPCWSTR, ctypes.c_int, ctypes.wintypes.DWORD, *(ctypes.POINTER(ctypes.c_void_p),) * 5)),
        (_advapi32, "GetSecurityInfo", ctypes.wintypes.DWORD,
         (ctypes.wintypes.HANDLE, ctypes.c_int, ctypes.wintypes.DWORD, *(ctypes.POINTER(ctypes.c_void_p),) * 5)),
        (_advapi32, "OpenProcessToken", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.HANDLE))),
        (_advapi32, "GetTokenInformation", ctypes.wintypes.BOOL,
         (ctypes.wintypes.HANDLE, ctypes.c_int, ctypes.wintypes.LPVOID, ctypes.wintypes.DWORD,
          ctypes.POINTER(ctypes.wintypes.DWORD))),
        (_iphlpapi, "GetExtendedTcpTable", ctypes.wintypes.DWORD,
         (ctypes.wintypes.LPVOID, ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.wintypes.BOOL,
          ctypes.wintypes.ULONG, ctypes.c_int, ctypes.wintypes.ULONG)),
        (_kernel32, "LocalFree", ctypes.c_void_p, (ctypes.c_void_p,)),
        # SOCKET is UINT_PTR; buffers and the OVERLAPPED/completion pointers stay full width.
        (_ws2_32, "WSAIoctl", ctypes.c_int,
         (ctypes.c_size_t, ctypes.wintypes.DWORD, ctypes.wintypes.LPVOID, ctypes.wintypes.DWORD, ctypes.wintypes.LPVOID,
          ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.c_void_p, ctypes.c_void_p)),
        # Full-width HANDLE, as in the kernel32 declarations above.
        (_ntdll, "NtResumeProcess", ctypes.c_int32, (ctypes.wintypes.HANDLE,)),
    ):
        _api = getattr(_dll, _api_name)
        _api.restype, _api.argtypes = _result_type, _argument_types

    def restrict_to_owner(path: str) -> None:
        """Protect ``path``'s DACL so only its owner (Owner Rights, S-1-3-4) has access; raise OSError if not set."""
        descriptor = ctypes.c_void_p()
        if not _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                "D:P(A;;FA;;;OW)", 1, ctypes.byref(descriptor), None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:  # DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION: no inherited entries remain
            if not _advapi32.SetFileSecurityW(path, 0x4 | 0x80000000, descriptor):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            _kernel32.LocalFree(descriptor)

    # .value, not the HANDLE instance: with restype=HANDLE the calls return plain
    # ints (or None for NULL), and an int never equals a ctypes instance.
    _INVALID_HANDLE_VALUE = ctypes.wintypes.HANDLE(-1).value
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x800
    _JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK = 0x1000
    _JOBOBJECTINFOCLASS_EXTENDED = 9
    _JOBOBJECTINFOCLASS_PROCESS_ID_LIST = 3
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SUSPEND_RESUME = 0x0800
    _CREATE_SUSPENDED = 0x4

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.wintypes.DWORD),
            ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
            ("PriorityClass", ctypes.wintypes.DWORD),
            ("SchedulingClass", ctypes.wintypes.DWORD),
        ]

    class _JOBOBJECT_BASIC_PROCESS_ID_LIST(ctypes.Structure):
        # A fixed capacity: a Job naming more processes fails the query (ERROR_MORE_DATA), read as unknown.
        _fields_ = [
            ("NumberOfAssignedProcesses", ctypes.wintypes.DWORD),
            ("NumberOfProcessIdsInList", ctypes.wintypes.DWORD),
            ("ProcessIdList", ctypes.c_size_t * 1024),  # ULONG_PTR
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _ExtendedLimitInfo(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _DETAILED_REASON(ctypes.Structure):
        _fields_ = [
            ("LocalizedReasonModule", ctypes.wintypes.HMODULE),
            ("LocalizedReasonId", ctypes.wintypes.ULONG),
            ("ReasonStringCount", ctypes.wintypes.ULONG),
            ("ReasonStrings", ctypes.c_void_p),
        ]

    class _REASON(ctypes.Union):
        _fields_ = [("Detailed", _DETAILED_REASON), ("SimpleReasonString", ctypes.wintypes.LPWSTR)]

    class _REASON_CONTEXT(ctypes.Structure):
        _fields_ = [("Version", ctypes.wintypes.ULONG), ("Flags", ctypes.wintypes.DWORD), ("Reason", _REASON)]

    class _SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.wintypes.BYTE),
            ("BatteryFlag", ctypes.wintypes.BYTE),
            ("BatteryLifePercent", ctypes.wintypes.BYTE),
            ("SystemStatusFlag", ctypes.wintypes.BYTE),
            ("BatteryLifeTime", ctypes.wintypes.DWORD),
            ("BatteryFullLifeTime", ctypes.wintypes.DWORD),
        ]

    for _api_name, _result_type, _argument_types in (
        ("PowerCreateRequest", ctypes.wintypes.HANDLE, (ctypes.POINTER(_REASON_CONTEXT),)),
        ("PowerSetRequest", ctypes.wintypes.BOOL, (ctypes.wintypes.HANDLE, ctypes.c_int)),
        ("PowerClearRequest", ctypes.wintypes.BOOL, (ctypes.wintypes.HANDLE, ctypes.c_int)),
        ("GetSystemPowerStatus", ctypes.wintypes.BOOL, (ctypes.POINTER(_SYSTEM_POWER_STATUS),)),
    ):
        _api = getattr(_kernel32, _api_name)
        _api.restype, _api.argtypes = _result_type, _argument_types
    _POWER_REQUEST_CONTEXT_SIMPLE_STRING = 0x1
    _POWER_REQUEST_SYSTEM_REQUIRED = 1  # the system stays up; the display may go dark

    def hold_idle_sleep(name: str):
        """Ask Windows not to put the system to sleep while idle; the call that withdraws it. The display may go dark."""
        context = _REASON_CONTEXT(0, _POWER_REQUEST_CONTEXT_SIMPLE_STRING, _REASON(SimpleReasonString=name))
        handle = _kernel32.PowerCreateRequest(ctypes.byref(context))
        if handle in (None, _INVALID_HANDLE_VALUE):
            raise ctypes.WinError(ctypes.get_last_error())
        if not _kernel32.PowerSetRequest(handle, _POWER_REQUEST_SYSTEM_REQUIRED):
            error = ctypes.WinError(ctypes.get_last_error())
            _kernel32.CloseHandle(handle)
            raise error

        def release() -> None:
            _kernel32.PowerClearRequest(handle, _POWER_REQUEST_SYSTEM_REQUIRED)
            _kernel32.CloseHandle(handle)

        return release

    def on_mains() -> "bool | None":
        """Whether Windows now runs from the power adapter (a desktop always does); None when it does not say."""
        status = _SYSTEM_POWER_STATUS()
        if not _kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {0: False, 1: True}.get(status.ACLineStatus)
