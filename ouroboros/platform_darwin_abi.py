"""Private Darwin ABI: a process's kernel birth record, a folder's kept spelling, the power requests
``stay_awake.py`` makes, and a process's place before ordinary ones, all without a subprocess.

``sysctl({CTL_KERN, KERN_PROC, KERN_PROC_PID, pid})`` fills one LP64
``struct kinfo_proc`` (648 bytes on arm64 and x86_64). ``kp_proc.p_starttime``
is the timeval arm of ``extern_proc``'s leading union (``tv_sec`` int64 at 0,
``tv_usec`` int32 at 8), ``p_stat`` sits at 36 (``SZOMB`` = 5) and ``p_pid`` at
40. XNU writes the start once at fork and keeps it across exec; a calendar step
moves no process's start. The call answers for every user's processes and for
zombies. libproc's ``PROC_PIDTBSDINFO`` is not used: it refuses another user's
pid with EPERM, so a pid reused by a system daemon would stay unreadable.

Every surprise reads as unreadable (None), never as another birth: an absent
pid answers rc 0 with nothing filled, and a layout this module does not know
fails the filled-size or the echoed-pid check. Importing the module loads
nothing native; the library handle opens on the first macOS call.
"""

from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import struct
import sys
import threading

IS_DARWIN = sys.platform == "darwin"

_KERN_PROC_PID_MIB = (1, 14, 1)  # CTL_KERN, KERN_PROC, KERN_PROC_PID
_KINFO_PROC_SIZE = 648
_SZOMB = 5


@functools.lru_cache(maxsize=1)
def _sysctl():
    import ctypes

    function = ctypes.CDLL(None).sysctl  # libSystem is mapped into every process
    function.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_uint, ctypes.c_void_p,
                         ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t)
    function.restype = ctypes.c_int
    return function


def kernel_birth(pid: int) -> tuple[int, int, bool] | None:
    """``(tv_sec, tv_usec, is_zombie)`` of ``pid``'s kernel start record, or None.

    None means absent, unreadable or not macOS: never a guessed birth.
    """
    if not IS_DARWIN:
        return None
    try:
        import ctypes

        pid = int(pid)
        if not 0 < pid < 2**31:  # pid_t; a wider value would be silently truncated
            return None
        mib = (ctypes.c_int * 4)(*_KERN_PROC_PID_MIB, pid)
        buffer = ctypes.create_string_buffer(_KINFO_PROC_SIZE)
        size = ctypes.c_size_t(_KINFO_PROC_SIZE)
        if _sysctl()(mib, 4, buffer, ctypes.byref(size), None, 0) != 0 or size.value != _KINFO_PROC_SIZE:
            return None  # rc 0 with nothing filled = no such pid
        raw = buffer.raw
        sec, usec = struct.unpack_from("<qi", raw, 0)
        (echoed_pid,) = struct.unpack_from("<i", raw, 40)
    except Exception:
        return None
    if echoed_pid != pid or sec <= 0 or not 0 <= usec < 1_000_000:
        return None
    return sec, usec, raw[36] == _SZOMB


def start_token(pid: int) -> str:
    """The kernel start of ``pid`` as the birth token ``process_identity`` validates; ``""`` where ``kernel_birth`` is None."""
    birth = kernel_birth(pid)
    return f"darwin-start:{birth[0]}.{birth[1]:06d}" if birth else ""


_TASK_CATEGORY_POLICY, _TASK_DEFAULT_APPLICATION = 1, 7  # <mach/task_policy.h>
_QOS_CLASS_USER_INITIATED = 0x19  # <sys/qos.h>: before ordinary work, behind the windows of applications
BEHIND_THE_SERVER = 8  # steps down inside that class (<pthread/qos.h>, 0 to 15): 34, where the server has 37, ordinary work 31
_rise = None  # what a Python thread of this process calls as it begins (``go_before_ordinary_work``)


def go_before_ordinary_work(behind: int = 0):
    """On a Mac this process's threads go before ordinary processes, whoever started them (tests, builds, file walks,
    other agents), and behind the windows of other applications (#6466): the server, and ``BEHIND_THE_SERVER`` a pool
    worker, with every turn it runs and the tools that run inside it, and its memory-view job. All threads rise, not a
    chosen few: they share one interpreter, and one that waits for the lock is as late as the ordinary thread that holds
    it. Each Python thread started from here on rises as it begins; one started before, or by C code, stays ordinary.
    Whatever they start as a process of its own (commands, tests, the engine) stays ordinary, and so does any process a
    test starts: it must not go before the app a person uses. The last call counts, so a forked worker leaves the
    server's place. No setting. True: it does; False: the system refused, and it waits for the processor as ordinary
    work does; None: not asked (a test, another system)."""
    global _rise
    if not IS_DARWIN or os.environ.get("OUROBOROS_PYTEST_ACTIVE") == "1":
        return None
    begin = getattr(threading.Thread, "_bootstrap_inner", None)  # every thread's, also one whose class has its own run
    rise = begin and rise_before_ordinary_work(behind)
    if not rise:
        return False
    first, _rise = _rise is None, rise

    def begin_risen(thread) -> None:
        with contextlib.suppress(Exception):  # whatever becomes of its place, a started thread does its work
            _rise()
        begin(thread)

    if first:
        threading.Thread._bootstrap_inner = begin_risen
    return True


def rise_before_ordinary_work(behind: int = 0):
    """Put this process and the calling thread before ordinary processes: what every further thread calls once for
    itself, or None off macOS and where the system refused.

    XNU holds all threads of a process without an application's role to the ordinary class, whatever class they ask
    for; the role, which a process may take for itself, lifts that ceiling. The thread asks first, so that no window's
    class it already had is let through. A child process has no such role and stays ordinary.
    """
    if not IS_DARWIN:
        return None
    try:
        import ctypes

        library = ctypes.CDLL(None)
        take_role = library.task_policy_set
        rise = functools.partial(library.pthread_set_qos_class_self_np, _QOS_CLASS_USER_INITIATED, -behind)
        task, role = ctypes.c_uint.in_dll(library, "mach_task_self_"), ctypes.c_int(_TASK_DEFAULT_APPLICATION)
        refused = rise() or take_role(task, _TASK_CATEGORY_POLICY, ctypes.byref(role), 1)
    except Exception:
        return None
    return None if refused else rise


def local_boot_witness(nonce: str, *paths) -> tuple[str, str] | None:
    """Per-intent host and boot proofs for native paths on the startup Data volume, never an ID.

    On macOS launchd is PID 1 for a whole boot, and its kernel birth survives exec and clock changes.
    The machine UUID stays in this call; domain paths and other volumes cannot use this witness.
    """
    if not IS_DARWIN or len(nonce) != 32 or not paths:
        return None
    import ctypes
    import hmac
    import os

    try:
        volume = os.stat("/System/Volumes/Data").st_dev
        if any(os.stat(path).st_dev != volume for path in paths) or not (birth := kernel_birth(1)) or birth[2]:
            return None
        machine = ctypes.create_string_buffer(16)  # uuid_t
        no_wait = (ctypes.c_long * 2)(0, 0)  # const struct timespec, LP64
        gethostuuid = ctypes.CDLL(None).gethostuuid
        gethostuuid.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        gethostuuid.restype = ctypes.c_int
        if gethostuuid(machine, no_wait) != 0 or not any(machine.raw):
            return None
        scope = b"ouroboros-review-writer\0" + bytes.fromhex(nonce)
        return (hmac.digest(machine.raw, scope, "sha256").hex(),
                hmac.digest(machine.raw, scope + struct.pack(">qI", *birth[:2]), "sha256").hex())
    except (AttributeError, OSError, ValueError):
        return None


def kept_spelling(path: str, *, directory_fd: int | None = None) -> str | None:
    """The spelling macOS keeps for the existing folder ``path``, or None.

    ``fcntl(F_GETPATH)`` on the borrowed directory descriptor or one opened for this call names every
    component as the volume stores it: its case and Unicode form, through symlinks and firmlinks
    (``/System/Volumes/Data/Users/a`` reads ``/Users/a``). None means absent, not a folder, unreadable
    (a folder that may be searched but not read), not macOS or any other error: never a guessed spelling.
    """
    if not IS_DARWIN:
        return None
    import fcntl  # Darwin's own; imported here, as the platform guard requires outside platform_layer
    import os

    try:
        fd = directory_fd if directory_fd is not None else os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK)
    except (OSError, ValueError):
        return None
    try:
        raw = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))  # MAXPATHLEN
    except OSError:
        return None
    finally:
        if directory_fd is None:
            os.close(fd)
    kept = os.fsdecode(raw.split(b"\0", 1)[0])
    return kept if kept.startswith("/") else None


def app_location_labels(path) -> list:
    """What is measured about where an app copy runs: ``translocated`` (an ``AppTranslocation`` path component),
    ``read-only mount`` (``statvfs`` sets ``ST_RDONLY``; a path that cannot be measured gets no label)."""
    labels = ["translocated"] if any("AppTranslocation" in pathlib.Path(p).parts for p in (path, os.path.realpath(path))) else []
    try:
        return labels + (["read-only mount"] if os.statvfs(path).f_flag & os.ST_RDONLY else [])
    except (OSError, AttributeError):  # Windows has no statvfs
        return labels


def is_unstable_macos_app_path(path: pathlib.Path) -> bool:
    """Whether an app copy is translocated or on a read-only mount (a disk image); a writable volume is not."""
    return bool(app_location_labels(path))


def wait_child_status(pid: int, *, nohang: bool) -> tuple[int, int]:
    """Darwin waitid(WEXITED | WNOWAIT), absent from CPython's macOS os module.

    LP64 siginfo_t is 104 bytes: six int32s, three pointer/long words,
    seven reserved words (SDK sys/signal.h). Return waitpid-shaped status
    without consuming the child. Errors, including ECHILD, stay errors.
    An exited child's ``si_status`` keeps 24 bits of its exit value (``exit(-22)``
    reads 0xFFFFEA): only the exit byte goes into the status, as waitpid reports it.
    """
    import ctypes
    import os

    class Siginfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_int) for name in
                    ("signo", "error", "code", "pid", "uid", "status")] + [
                        ("tail", ctypes.c_ulong * 10)]

    libc = ctypes.CDLL(None, use_errno=True)
    waitid = libc.waitid
    waitid.argtypes = (ctypes.c_int, ctypes.c_uint, ctypes.POINTER(Siginfo), ctypes.c_int)
    waitid.restype = ctypes.c_int
    info = Siginfo()
    # P_PID=1, WEXITED=4, WNOWAIT=32, WNOHANG=1 (SDK sys/wait.h).
    while waitid(1, pid, ctypes.byref(info), 4 | 32 | int(nohang)) != 0:
        code = ctypes.get_errno()
        if code == 4:  # EINTR: match os.waitpid's interrupted-wait retry
            continue
        raise OSError(code, os.strerror(code))
    return info.pid, ((info.status & 0xFF) << 8 if info.code == 1 else info.status)


@functools.lru_cache(maxsize=1)
def _power():
    """CoreFoundation and IOKit with the signatures used here (IOPMLib.h, IOPowerSources.h, IOPSKeys.h)."""
    import ctypes

    frameworks = "/System/Library/Frameworks/{0}.framework/{0}"
    cf, io = (ctypes.CDLL(frameworks.format(name)) for name in ("CoreFoundation", "IOKit"))
    ref, u32 = ctypes.c_void_p, ctypes.c_uint32
    for library, name, result, arguments in (
        (cf, "CFStringCreateWithCString", ref, (ref, ctypes.c_char_p, u32)),
        (cf, "CFEqual", ctypes.c_ubyte, (ref, ref)),
        (cf, "CFRelease", None, (ref,)),
        (io, "IOPMAssertionCreateWithDescription", ctypes.c_int,
         (ref, ref, ref, ref, ref, ctypes.c_double, ref, ctypes.POINTER(u32))),
        (io, "IOPMAssertionRelease", ctypes.c_int, (u32,)),
        (io, "IOPSCopyPowerSourcesInfo", ref, ()),
        (io, "IOPSGetProvidingPowerSourceType", ref, (ref,)),
    ):
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    return cf, io


def _cf_text(value: str):
    return _power()[0].CFStringCreateWithCString(None, value.encode("utf-8"), 0x08000100)  # kCFStringEncodingUTF8


def hold_idle_sleep(name: str, seconds: float):
    """Ask macOS not to idle-sleep the system for ``seconds``; the call that withdraws it. The display may sleep."""
    import ctypes

    cf, io = _power()
    held, texts = ctypes.c_uint32(), [_cf_text(value) for value in ("PreventUserIdleSystemSleep", name, "TimeoutActionRelease")]
    try:
        code = io.IOPMAssertionCreateWithDescription(texts[0], texts[1], None, None, None, float(seconds), texts[2],
                                                     ctypes.byref(held))
    finally:
        for text in texts:
            cf.CFRelease(text)
    if code != 0:  # kIOReturnSuccess
        raise OSError(f"IOPMAssertionCreateWithDescription answered {code:#x}")
    return lambda: io.IOPMAssertionRelease(held)  # already gone after ``seconds``: its refusal changes nothing


def on_mains() -> bool | None:
    """Whether macOS now draws from the power adapter (a desktop always does); None when it does not say."""
    cf, io = _power()
    if not (info := io.IOPSCopyPowerSourcesInfo()):
        return None
    mains = _cf_text("AC Power")
    try:
        source = io.IOPSGetProvidingPowerSourceType(info)
        return bool(cf.CFEqual(source, mains)) if source else None
    finally:
        cf.CFRelease(mains)
        cf.CFRelease(info)
