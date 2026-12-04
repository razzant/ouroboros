"""One addressed mouse pair. The native receiver experiment selects the release route."""

from __future__ import annotations

import ctypes
import functools
import struct
import sys

# Set this only after the receiver experiment qualifies the exact posting route.
# A probe can substitute a poster in its own isolated copy of the payload.
QUALIFIED_ROUTE = None
EVENT_TAG = 0x4F55524F  # "OURO", also used by input_events.js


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


class PublicPoster:
    """Prepare both events before making either OS call. Posting supplies no receiver acknowledgement."""

    name = "cg_post_to_pid"

    def __init__(self, quartz, *, stamps=()):
        self.quartz = quartz
        self.stamps = stamps

    def allowed(self):
        return bool(self.quartz.CGPreflightPostEventAccess())

    def prepare(self, window_id, pid, global_point, window_point):
        q = self.quartz
        source = q.CGEventSourceCreate(q.kCGEventSourceStatePrivate)
        if source is None:
            raise RuntimeError("CoreGraphics could not create a private event source")
        q.CGEventSourceSetLocalEventsSuppressionInterval(source, 0.0)
        pair = []
        for kind in (q.kCGEventLeftMouseDown, q.kCGEventLeftMouseUp):
            # Empty flags belong to these two events only.
            event = q.CGEventCreateMouseEvent(source, kind, global_point, q.kCGMouseButtonLeft)
            if event is None:
                raise RuntimeError("CoreGraphics could not create the click event")
            q.CGEventSetFlags(event, 0)
            q.CGEventSetIntegerValueField(event, q.kCGMouseEventClickState, 1)
            q.CGEventSetIntegerValueField(event, q.kCGEventSourceUserData, EVENT_TAG)
            for field in self.stamps:
                q.CGEventSetIntegerValueField(event, field, window_id)
            pair.append(event)
        return pair

    def post(self, pid, event):
        self.quartz.CGEventPostToPid(pid, event)


def qualified_poster(quartz):
    return None if QUALIFIED_ROUTE is None else QUALIFIED_ROUTE(quartz)


def send_pair(poster, pid, pair, ready, same_process):
    """Check cancellation/identity immediately before down. Only a returned down earns an up."""
    if not ready():
        return "not_sent"
    try:
        poster.post(pid, pair[0])
        if not same_process():
            return "partial_or_unknown"
        poster.post(pid, pair[1])
    except Exception:  # Either native call can have crossed the transport before raising.
        return "partial_or_unknown"
    return "dispatched_unverified"
