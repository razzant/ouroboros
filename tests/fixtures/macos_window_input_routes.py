"""Appended only to the disposable probe payload. No route here asserts delivery."""

import ctypes
import pathlib


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class ProbePoster(PublicPoster):  # noqa: F821 - appended to macos_route.py
    def __init__(self, quartz):
        self.arm = pathlib.Path(PROBE_CONTROL).read_text().splitlines()[0]  # noqa: F821 - supplied by the probe
        self.name = self.arm
        super().__init__(quartz, stamps=() if self.arm == "bare_pid" else (91, 92))
        self.local = self.transport = None
        if self.arm in {"window_local", "extra_fields", "skylight"}:
            core = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            self.local = core.CGEventSetWindowLocation
            self.local.argtypes = (ctypes.c_void_p, _CGPoint)
            self.local.restype = None
        if self.arm == "skylight":
            sky = ctypes.CDLL("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight")
            self.transport = sky.SLEventPostToPid
            self.transport.argtypes = (ctypes.c_int, ctypes.c_void_p)
            self.transport.restype = None

    def prepare(self, window_id, pid, global_point, window_point):
        import objc

        events = super().prepare(window_id, pid, global_point, window_point)
        q = self.quartz
        for event in events:
            if self.local is not None:
                self.local(objc.pyobjc_id(event), _CGPoint(*window_point))
            # Probe the extra fields as one factor, independently of local
            # location and transport. These field interpretations remain hypotheses.
            if self.arm in {"extra_fields", "skylight"}:
                for field, value in ((40, pid), (51, window_id), (58, 1), (7, 3)):
                    q.CGEventSetIntegerValueField(event, field, value)
        return events

    def post(self, pid, event):
        if self.transport is None:
            return super().post(pid, event)
        import objc

        self.transport(pid, objc.pyobjc_id(event))


QUALIFIED_ROUTE = ProbePoster
