"""Read-only process birth witness for a held macOS window."""

import ctypes
import functools
import struct
import sys


@functools.lru_cache(maxsize=1)
def _proc_pidinfo():
    read = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    read.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
    read.restype = ctypes.c_int
    return read


def process_birth(pid):
    """Same-user process birth from Darwin's LP64 PROC_PIDTBSDINFO, without a host import."""
    if sys.platform != "darwin" or not 0 < pid < 2**31:
        return None
    # SDK sys/proc_info.h: pid at 12, start timeval at 120, sizeof 136.
    buffer = ctypes.create_string_buffer(136)
    try:
        if _proc_pidinfo()(pid, 3, 0, buffer, len(buffer)) != len(buffer):
            return None
    except (AttributeError, OSError):
        return None
    echoed_pid = struct.unpack_from("=I", buffer, 12)[0]
    seconds, micros = struct.unpack_from("=QQ", buffer, 120)
    return (seconds, micros) if echoed_pid == pid and seconds > 0 and micros < 1_000_000 else None
