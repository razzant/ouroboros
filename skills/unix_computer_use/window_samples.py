"""ScreenCaptureKit delivery: host clock, serial sample queue, one retained surface, opt-in action crops and one more
sample of a still window on request."""
from __future__ import annotations

import importlib.util
import math
import pathlib
import struct
import threading
import time
import zlib
from collections import deque
from typing import Any, Callable

FRAMES_PER_SECOND = 5
QUEUE_DEPTH = 4  # one of these surfaces is the held frame; three stay with the stream (its header allows up to 8)
FRAME_STATUS = {0: "complete", 1: "idle", 2: "blank", 3: "suspended", 4: "started", 5: "stopped"}  # SCFrameStatus
STOP_REASONS = {-3801: "screen_recording_denied", -3815: "no_capture_source", -3817: "user_stopped",
                -3821: "system_stopped"}  # SCStreamError codes a stream ends with
_CM_PATH = "/System/Library/Frameworks/CoreMedia.framework"
_SB = b"^{opaqueCMSampleBuffer=}"  # CMSampleBufferRef as the runtime encodes it
_PB = b"^{__CVBuffer=}"  # CVImageBufferRef
_CMTIME = b"{?=qiIq}"  # CMTime: value, timescale, flags, epoch
_CMTIME_VALID = 1  # kCMTimeFlags_Valid
_CMTIME_NOT_A_NUMBER = 4 | 8 | 16  # kCMTimeFlags_PositiveInfinity, _NegativeInfinity, _Indefinite
_BGRA = 0x42475241  # kCVPixelFormatType_32BGRA
_FRAME_KEYS = ("SCStreamFrameInfoStatus", "SCStreamFrameInfoDisplayTime", "SCStreamFrameInfoContentRect",
               "SCStreamFrameInfoContentScale", "SCStreamFrameInfoScaleFactor")
_SLICE_S = 0.05
WAKE_AFTER_S = 1.5  # a viewer's read asks for a still picture once the last word on the held one is older than this
WAKE_LOST_S = 10.0  # a still that got no answer is given up after this


def _error_handler() -> dict[str, Any]:
    """A ``void (^)(NSError *)`` completion handler: argument 0 is the block itself."""
    return {"retval": {"type": b"v"}, "arguments": {0: {"type": b"^v"}, 1: {"type": b"@"}}}


STREAM_HANDLERS: dict[tuple[str, str], dict[str, Any]] = {
    ("SCStream", "startCaptureWithCompletionHandler:"): {"arguments": {2: {"callable": _error_handler()}}},
    ("SCStream", "stopCaptureWithCompletionHandler:"): {"arguments": {2: {"callable": _error_handler()}}},
}


def load_capture(file: str = "macos_capture.py") -> Any:
    """A module beside this file, by its path (``-I`` keeps this folder off ``sys.path``): ``macos_capture.py``, or
    ``mac_input.py`` for the structured refusal of a missing grant."""
    path = pathlib.Path(__file__).resolve().with_name(file)
    spec = importlib.util.spec_from_file_location("_unix_computer_use_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = load_capture()  # standard library only at import; its Bridge imports PyObjC when constructed
# SCStreamError codes — including _NOT_STOPPABLE — prove something only inside ScreenCaptureKit's own error domain;
# the same number from any other domain is an unrelated error.
_SCSTREAM_DOMAIN = capture._TCC_DECLINED[0]  # "com.apple.ScreenCaptureKit.SCStreamErrorDomain"
# One more sample of a streamed window with the stream's own filter and configuration (macOS 14+). Registered apart:
# without it only the confirmation of a still picture is unavailable, never the stream.
STILL_HANDLERS: dict[tuple[str, str], dict[str, Any]] = {
    ("SCScreenshotManager", "captureSampleBufferWithFilter:configuration:completionHandler:"):
        {"arguments": {4: {"callable": capture._handler(_SB)}}},
}



def region(spec):
    if not isinstance(spec, dict) or set(spec) != {'x', 'y', 'width', 'height', 'wait_ms'}:
        return None
    if any(type(n) is not int or n < 0 for n in spec.values()):
        return None
    if not (1 <= spec['width'] <= 320 and 1 <= spec['height'] <= 200 and spec['wait_ms'] <= 2000):
        return None
    return tuple(spec[key] for key in ('x', 'y', 'width', 'height'))


def png(width, height, rgb, *, profile=None):
    """Lossless opaque RGB. A preview supplies its ICC data, or b'' for explicit sRGB; Watch keeps its old encoding."""
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    stride = width * 3
    if len(rgb) != stride * height:
        raise ValueError('invalid pixel count')
    raw = b''.join(b'\0' + rgb[i:i + stride] for i in range(0, len(rgb), stride))
    header = struct.pack('>II5B', width, height, 8, 2, 0, 0, 0)
    colour = (chunk(b'iCCP', b'Window RGB\0\0' + zlib.compress(profile)) if profile else
              chunk(b'sRGB', b'\0') if profile is not None else b'')
    return (capture._PNG_SIGNATURE + chunk(b'IHDR', header) + colour
            + chunk(b'IDAT', zlib.compress(raw, 2)) + chunk(b'IEND', b''))


class Watch:
    """Access under the store condition until detached. Keep CPU copies, never a queue of native buffers."""

    def __init__(self, bridge, rect, frame):
        self.crop, self.rect = bridge.crop_rgb, rect
        self.epoch = frame['mapping_epoch']
        self.samples = deque(maxlen=15)
        self.count = 0
        self.problem = ''
        self.baseline = self.copy(frame)
        self.boundary = bridge.host_now()

    def copy(self, frame):
        return (frame['seq'], frame['at_s'] if frame['time_basis'] == 'display' else None,
                frame['received_s'], self.crop(frame['buffer'], self.rect))

    def invalidate(self, reason):
        self.problem = self.problem or reason
        self.baseline = None
        self.samples.clear()

    def observe(self, frame):
        if self.problem:
            return
        if frame is None or frame['mapping_epoch'] != self.epoch:
            self.invalidate('stream_or_geometry_changed')
            return
        try:
            self.samples.append(self.copy(frame))
            self.count += 1
        except Exception:  # a failed crop invalidates this watch, not the ordinary stream
            self.invalidate('crop_failed')

    def render(self, returned, cutoff):
        if self.problem:
            return {'reason': self.problem}, None
        tiles = [self.baseline, *self.samples]
        x, y, w, h = self.rect
        cols = min(4, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        sheet = bytearray(3 * w * h * cols * rows)
        cells = []
        previous = None
        for i, (seq, display, received, pixels) in enumerate(tiles):
            row, col = divmod(i, cols)
            for j in range(h):
                start = ((row * h + j) * cols + col) * w * 3
                sheet[start:start + w * 3] = pixels[j * w * 3:(j + 1) * w * 3]
            phase = 'unknown'
            if display is not None and 0 < display <= received and (previous is None or display > previous):
                phase = 'before' if display < self.boundary else ('after' if display > returned else 'during')
                previous = display
            cells.append({'seq': seq, 'phase': phase, 'received_ms': round(1000 * (received - self.boundary), 2),
                          'display_ms': None if display is None else round(1000 * (display - self.boundary), 2)})
        return {'rect': [x, y, w, h], 'columns': cols, 'cells': cells, 'omitted': self.count - len(self.samples),
                'return_ms': round(1000 * (returned - self.boundary), 2), 'end_ms': round(1000 * (cutoff - self.boundary), 2),
                'post_sampled': any(c['phase'] == 'after' for c in cells),
                'note': 'Row-major, first tile held at guard. Times from last send guard; return includes AX readback. '
                        'At most 5 fps; gaps can hide changes. Samples do not prove an effect.'}, png(w * cols, h * rows, sheet)


class FrameStore:
    """What one stream's callbacks leave for its session: ONE held frame and the reports around it.

    ``stop`` is None while the stream may deliver. Once set, by the stream's own end or by the session, every later
    callback is dropped, so an ended store never holds a frame again. ``stream_end`` is the stream's own end whenever
    it came, also after the session's: the evidence that the stream no longer runs. ``snapshot`` returns the held
    frame and the facts that describe it from one critical section."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self.cond = threading.Condition()
        self._clock = clock  # seconds on the clock the stream's display times are expressed in
        self.seq = 0
        self.frame: dict[str, Any] | None = None  # the last sample that carried a new image, with its buffer
        self.withheld: dict[str, Any] | None = None  # the report that dropped the held frame
        self.mapping_epoch = 0
        self.discards = 0  # monotonic count of held-image drops; a later valid frame does not undo a drop
        self.report: dict[str, Any] | None = None  # the stream's latest report of any kind
        self.counts: dict[str, int] = {}
        self.stop: dict[str, Any] | None = None
        self.stream_end: dict[str, Any] | None = None
        self.errors: deque[str] = deque(maxlen=5)
        self.watch: Watch | None = None
        self.asked_s, self.answered = -math.inf, True  # a viewer's latest still (``wake``): when, and whether it came
        self.crop: Callable[..., bytes] | None = None  # compares the pictures after it, up to the first that differs
        self.turn = 0  # grows with every report but an idle one: a picture compared meanwhile gives way to it

    def accept(self, status: str, *, display_s: float | None = None, buffer: Any = None, width: int = 0,
               height: int = 0, reported: dict[str, Any] | None = None, rejected: str = "") -> bool:
        """One screen sample's report -> whether it was taken (False once the stream has ended, and for a picture that
        something newer overtook while it was compared). A picture that only repeats the held one (``_repeated``) is
        kept on that very frame as an ``idle`` report is: no new number."""
        # A report speaks of the moment the stream displayed it, which precedes its arrival here; the time of
        # arrival stands in only where the stream attached none, and the basis says which.
        received = self._clock()
        at = {"at_s": received, "time_basis": "received"} if display_s is None else {"at_s": display_s,
                                                                                         "time_basis": "display"}
        # An age counts from the arrival where the stamp is ahead of the clock, and says so. The frame keeps the stamp
        # itself: a click's proof compares it.
        aged = at if at["at_s"] <= received else {"at_s": received, "time_basis": "received"}
        mapping = (width, height, reported or {})
        with self.cond:
            turn = self.turn  # its place among the reports; the comparison holds no lock
        same = None if buffer is None else self._repeated(buffer, mapping)
        with self.cond:
            # Whatever was taken in since is newer than this picture, which gives way: stored, it would bring back as
            # fresh what had just been taken away. Only a picture that arrives later brings one back.
            if self.stop is not None or (buffer is not None and self.turn != turn):
                return False
            self.turn += status != "idle"  # an idle report says only that nothing new came
            self.counts[status] = self.counts.get(status, 0) + 1
            self.report = {"status": status, **aged}
            word = aged["at_s"]
            repeated = same is not None
            if buffer is not None and not repeated:
                if self.frame is None or mapping != (self.frame["width"], self.frame["height"], self.frame["reported"]):
                    self.mapping_epoch += 1
                self.seq += 1
                self.frame = {"seq": self.seq, "mapping_epoch": self.mapping_epoch, "buffer": buffer, "status": status, "width": width, "height": height,
                              "reported": reported or {}, "received_s": received, **at,
                              "still_s": None, "still_received_s": None, "confirmed_s": word}
                self.withheld = None
                self.crop = None  # other pixels: nothing is compared again before the next still
            elif repeated or status == "idle":
                # The held image was still the window's content when this report was displayed. Kept on that very
                # frame, in place (the latest such time): a later image starts without it, and an identity check of
                # the frame still holds.
                frame = self.frame
                if frame is not None:
                    frame["confirmed_s"] = max(frame["confirmed_s"], word)
                    if display_s is not None and (frame["still_s"] is None or display_s > frame["still_s"]):
                        frame["still_s"], frame["still_received_s"] = display_s, received
            else:  # the window's content is no longer the held image
                self.frame = None
                self.withheld = {"status": rejected or status, **aged}
                self.discards += 1
            if self.watch and status != 'idle':  # every sample at its own times; a repeat under the held number
                self.watch.observe(self.frame and {**self.frame, **at, "received_s": received, "buffer": buffer})
            self.cond.notify_all()
            return True

    def _repeated(self, buffer: Any, mapping: tuple) -> dict[str, Any] | None:
        """The held frame, if this picture follows a viewer's still (``wake``) and shows the very same pixels. Compared
        on the stream's own queue, which alone puts pictures in place, and without the lock."""
        frame, crop = self.frame, self.crop
        if frame is None or crop is None or mapping != (frame["width"], frame["height"], frame["reported"]):
            return None
        box = (0, 0, *mapping[:2])
        try:
            return frame if crop(frame["buffer"], box) == crop(buffer, box) else None
        except Exception:  # noqa: BLE001 - a copy that fails shows nothing: this counts as a new picture
            return None

    def wake(self, still: Callable[[Callable[[Any, Any], None]], None], crop: Callable[..., bytes]) -> None:
        """A viewer was just answered with the held picture. macOS reports nothing about a window that does not change,
        but a still picture of it makes its stream speak again: once the last word on the held one is older than
        ``WAKE_AFTER_S``, ask ``still(handler)`` for one. Nobody compares its pixels (in a window's rounded corners they
        differ a little), so it confirms nothing and never goes through ``FrameStore.still``: only what the stream then
        delivers counts. One is under way at a time: the next may be asked for ``WAKE_AFTER_S`` after one that was
        answered, ``WAKE_LOST_S`` after one that was not. Any thread; nobody waits."""
        with self.cond:
            now, frame = self._clock(), self.frame
            if (frame is None or now - frame["confirmed_s"] <= WAKE_AFTER_S
                    or now - self.asked_s < (WAKE_AFTER_S if self.answered else WAKE_LOST_S)):
                return
            self.asked_s, self.answered, self.crop = now, False, crop

        def answered(_picture: Any, _error: Any) -> None:
            with self.cond:
                if self.asked_s == now:  # a late answer says nothing about the still asked for after it
                    self.answered = True

        still(answered)

    def still(self, seq: int, discards: int, display_s: float) -> bool:
        """One more sample of the window found the held image ``seq`` still its content at ``display_s``: kept on that
        frame as an ``idle`` report is -> whether it was."""
        received = self._clock()
        with self.cond:
            frame = self.frame
            if self.stop is not None or frame is None or frame["seq"] != seq or self.discards != discards:
                return False
            frame["confirmed_s"] = max(frame["confirmed_s"], min(display_s, received))
            if frame["still_s"] is None or display_s > frame["still_s"]:
                frame["still_s"], frame["still_received_s"] = display_s, received
            self.cond.notify_all()
            return True

    def end(self, reason: str, *, by: str, code: int | None = None, domain: str | None = None) -> bool:
        """The stream ended (``by`` the stream itself or the session) -> whether this call ended it; the first end stands.
        The stream's own first end is kept as ``stream_end`` either way."""
        with self.cond:
            end = {"reason": reason, "by": by, "at_s": self._now(),
                   **({"code": code, "domain": domain} if code is not None else {})}
            if by == "stream" and self.stream_end is None:
                self.stream_end = end
            if self.stop is not None:
                return False
            self.stop = end
            if self.watch:
                self.watch.invalidate('stream_stopped')
            self.frame = None  # the surface goes back; nothing is served after an end
            self.cond.notify_all()
            return True

    def fail(self, exc: BaseException) -> None:
        """A callback this code could not take in: whatever it carried, the held image may no longer be the window."""
        with self.cond:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            if self.watch:
                self.watch.invalidate('callback_error')
            if self.stop is not None:
                return
            at = {"at_s": self._now(), "time_basis": "received"}
            self.counts["callback_error"] = self.counts.get("callback_error", 0) + 1
            self.turn += 1
            self.report = {"status": "callback_error", **at}
            self.frame = None
            self.withheld = {"status": "callback_error", **at}
            self.discards += 1
            self.cond.notify_all()

    def note_error(self, exc: BaseException) -> None:
        self.errors.append(f"{type(exc).__name__}: {exc}")

    def _now(self) -> float | None:
        """The clock's time for ``end`` and ``fail``, which must not raise: None when the clock itself fails."""
        try:
            return self._clock()
        except Exception:  # noqa: BLE001
            return None

    def wait(self, floor_seq: int, deadline: float, *, pump: Callable[[float], None],
             clock: Callable[[], float] = time.monotonic, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Until a frame newer than ``floor_seq`` is held, the stream ended or ``deadline`` passed.

        The main run loop is serviced once before the first look and in short slices while waiting (as
        ``macos_capture.await_handler`` does), so an end delivered on the main queue arrives too."""
        pump(0)
        while not cancelled():
            with self.cond:
                if self.stop is not None or (self.frame is not None and self.frame["seq"] > floor_seq):
                    return
            left = deadline - clock()
            if left <= 0:
                return
            pump(min(_SLICE_S, left))
            with self.cond:
                if self.stop is None and (self.frame is None or self.frame["seq"] <= floor_seq):
                    self.cond.wait(min(0.01, max(0.0, deadline - clock())))

    def snapshot(self) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """(the held frame with its buffer, the facts at this moment): ages, never a verdict of freshness."""
        age = lambda at: None if at is None else round((now - at) * 1000, 1)  # noqa: E731
        with self.cond:
            now = self._clock()  # under the lock: a sample that came while this waited for it is not in the future
            frame = dict(self.frame) if self.frame else None
            facts: dict[str, Any] = {"state": "live" if self.stop is None else "stopped", "seq": self.seq,
                                     "discards": self.discards, "mapping_epoch": self.mapping_epoch}
            if frame:
                # An image stamped ahead of the clock ages from its arrival, or every read would call it new.
                own = frame["at_s"] <= frame["received_s"]
                facts.update(frame_status=frame["status"], frame_age_ms=age(frame["at_s" if own else "received_s"]),
                             frame_time_basis=frame["time_basis"] if own else "received", image_width=frame["width"],
                             image_height=frame["height"],
                             **({"stream_reported": frame["reported"]} if frame["reported"] else {}))
                # The latest word that the window shows this picture: its own sample, an idle report or a repeat of it
                # (any other report replaces or drops it) or a matching still sample. It stands on the frame alone:
                # frame() passes it on with the image, and an answer without one does not say it.
                frame["confirmed_age_ms"] = age(frame["confirmed_s"])
            if self.withheld:
                facts["withheld"] = {"status": self.withheld["status"], "age_ms": age(self.withheld["at_s"])}
            stream: dict[str, Any] = {"reports": dict(self.counts)}
            if self.report:
                stream.update(last_report=self.report["status"], last_report_age_ms=age(self.report["at_s"]),
                              last_report_time_basis=self.report["time_basis"])
            if self.errors:
                stream["callback_errors"] = list(self.errors)
            facts["stream"] = stream
            if self.stop:
                facts["stop"] = {**{k: v for k, v in self.stop.items() if k != "at_s"}, "age_ms": age(self.stop["at_s"])}
            if self.stream_end is not None and self.stream_end is not self.stop:  # it came after the session's end
                facts["stream_end"] = {**{k: v for k, v in self.stream_end.items() if k not in ("at_s", "by")},
                                       "age_ms": age(self.stream_end["at_s"])}
            return frame, facts


class _Feed:
    """What the Objective-C sink calls on the stream's queues; nothing may escape into the framework."""

    def __init__(self, bridge: Any, store: FrameStore) -> None:
        self._bridge, self._store = bridge, store

    def sample(self, sample_buffer: Any, output_type: int) -> None:
        try:
            if self._store.stop is not None:  # a late callback: decided again under the lock in accept
                return
            with self._bridge.pool():
                parsed = self._bridge.read_sample(sample_buffer, output_type)
                if parsed is not None:
                    self._store.accept(**parsed)
        except BaseException as exc:  # noqa: BLE001 - an unread sample may have been a new image: the old one goes
            self._store.fail(exc)

    def inactive(self) -> None:
        try:
            self._store.accept("inactive")  # every window the stream shared has closed
        except BaseException as exc:  # noqa: BLE001
            self._store.fail(exc)

    def ended(self, error: Any) -> None:
        try:
            facts = capture._error_facts(error) if error is not None else {}
            code, domain = facts.get("error_code"), facts.get("error_domain")
            reason = STOP_REASONS.get(code, "stream_error") if domain == _SCSTREAM_DOMAIN else "stream_error"
            self._store.end(reason, by="stream", code=code, domain=domain)
        except BaseException as exc:  # noqa: BLE001
            self._store.note_error(exc)
            self._store.end("stream_error", by="stream")


_SINK: Any = None  # the Objective-C class, defined once per process (class names are global there)


def _sink_class(objc: Any) -> Any:
    """SCStreamOutput and SCStreamDelegate in one NSObject; neither protocol exists in the runtime to conform to."""
    global _SINK
    if _SINK is None:
        from Foundation import NSObject

        class OuroborosWindowStreamSink(NSObject):
            def initWithFeed_(self, feed):
                self = objc.super(OuroborosWindowStreamSink, self).init()
                if self is not None:
                    self._feed = feed
                return self

            @objc.typedSelector(b"v@:@" + _SB + b"q")
            def stream_didOutputSampleBuffer_ofType_(self, stream, sample_buffer, output_type):
                self._feed.sample(sample_buffer, output_type)

            @objc.typedSelector(b"v@:@@")
            def stream_didStopWithError_(self, stream, error):
                self._feed.ended(error)

            @objc.typedSelector(b"v@:@")
            def streamDidBecomeInactive_(self, stream):
                self._feed.inactive()

        _SINK = OuroborosWindowStreamSink
    return _SINK


def numeric_time(cmtime: Any) -> tuple[int, int] | None:
    """(value, timescale) of a CMTime that is a number: valid, neither infinite nor indefinite, a positive timescale."""
    value, timescale, flags, _epoch = cmtime
    if not flags & _CMTIME_VALID or flags & _CMTIME_NOT_A_NUMBER or timescale <= 0:
        return None
    return int(value), int(timescale)


def _seconds(cmtime: Any) -> float | None:
    """Seconds of a CMTime on the host clock; None when it is no number or belongs to another timeline (its epoch)."""
    numeric = numeric_time(cmtime)
    if numeric is None or cmtime[3] != 0:
        return None
    return numeric[0] / numeric[1]


class StreamBridge(capture.Bridge):
    """The one-shot bridge plus what a stream needs; one instance per server process.

    It is the PyObjC boundary (tests replace it): CoreMedia functions, the sample buffer's CF type, the frame-info
    keys and the start and stop handlers are registered and read back before use; anything missing is ``load``'s
    refusal. The handler of one more sample is registered apart: without it only ``still_sample`` refuses."""

    def __init__(self) -> None:
        super().__init__()
        self._cm: dict[str, Any] = {}
        self._keys: dict[str, Any] = {}
        self._queue: Any = None
        self._still = "not loaded"  # why ``still_sample`` is unavailable, or ''

    def load(self, handlers: dict[tuple[str, str], dict[str, Any]] | None = None) -> str:
        """Load ScreenCaptureKit and CoreMedia and register what PyObjC does not ship -> '' when ready, else why not."""
        objc = self.objc
        try:  # before any of the class's methods is looked up; apart, so that its failure leaves the stream as it is
            for (cls, selector), meta in STILL_HANDLERS.items():
                objc.registerMetaDataForSelector(cls.encode(), selector.encode(), meta)
            still = ""
        except Exception as exc:  # noqa: BLE001
            still = f"{type(exc).__name__}: {exc}"
        problem = super().load(handlers or {**capture.HANDLERS, **STREAM_HANDLERS})
        if problem:
            return problem
        from Foundation import NSBundle

        # NSError ** is an output only once it is declared one: the call then returns (BOOL, NSError or None).
        for selector, index in ((b"addStreamOutput:type:sampleHandlerQueue:error:", 5), (b"removeStreamOutput:type:error:", 4)):
            objc.registerMetaDataForSelector(b"SCStream", selector, {"arguments": {index: {"type_modifier": b"o"}}})
        wanted = [("CMSampleBufferGetTypeID", b"Q"), ("CMSampleBufferIsValid", b"Z" + _SB),
                  ("CMSampleBufferGetImageBuffer", _PB + _SB),
                  ("CMSampleBufferGetSampleAttachmentsArray", b"^{__CFArray=}" + _SB + b"Z"),
                  ("CMClockGetHostTimeClock", b"@"), ("CMClockGetTime", _CMTIME + b"@"),
                  ("CMClockMakeHostTimeFromSystemUnits", _CMTIME + b"Q")]
        objc.loadBundleFunctions(NSBundle.bundleWithPath_(_CM_PATH), self._cm, wanted)
        objc.loadBundleVariables(NSBundle.bundleWithPath_(capture._SCK_PATH), self._keys,
                                 [(name, b"@") for name in _FRAME_KEYS], True)
        lib: dict[str, Any] = {}  # libdispatch is no bundle: found through the process's own symbols
        objc.loadBundleFunctions(None, lib, [("dispatch_queue_create", b"@*@", "", {"retval": {"already_retained": True}})])
        missing = [name for name, _sig in wanted if name not in self._cm]
        missing += [name for name in _FRAME_KEYS if self._keys.get(name) is None]
        missing += [name for name in ("dispatch_queue_create",) if name not in lib]
        if missing:
            return f"this macOS does not provide {missing} to PyObjC"
        # Without its CF type the delegate would receive a pointer nothing can retain.
        objc.registerCFSignature("CMSampleBufferRef", _SB, self._cm["CMSampleBufferGetTypeID"]())
        self._queue = lib["dispatch_queue_create"](b"ouroboros.unix_computer_use.window_stream", None)  # serial
        _sink_class(objc)
        try:
            self._still = still or capture.registered_handler_problem(self.classes, STILL_HANDLERS)
        except Exception as exc:  # noqa: BLE001 - a macOS without the method loses only this confirmation
            self._still = f"{type(exc).__name__}: {exc}"
        return "" if self._queue is not None else "the stream's serial queue could not be created"

    def host_now(self) -> float:
        """Seconds on the host-time clock, which frame display times are expressed in."""
        now = _seconds(self._cm["CMClockGetTime"](self._cm["CMClockGetHostTimeClock"]()))
        if now is None:
            raise RuntimeError("the host-time clock gave no numeric time")
        return now

    def pool(self) -> Any:
        """An autorelease pool for a thread that turns no run loop."""
        return self.objc.autorelease_pool()

    def stream_configuration(self, width: int, height: int) -> tuple[Any, dict[str, Any]]:
        """The one-shot's window configuration as a bounded BGRA video stream -> (config, what the object reads back)."""
        config, applied = self.configuration(width, height)
        config.setPixelFormat_(_BGRA)  # the object's default is a video format ImageIO is not given here
        # Without an explicit output space SCK uses the display profile, while
        # CVImageBufferGetColorSpace may be absent. Our PNG fallback is sRGB.
        config.setColorSpaceName_(self.quartz.kCGColorSpaceSRGB)
        config.setMinimumFrameInterval_((1, FRAMES_PER_SECOND, 1, 0))
        config.setQueueDepth_(QUEUE_DEPTH)
        config.setCapturesAudio_(False)
        config.setShouldBeOpaque_(True)  # the image is written without its alpha channel
        interval = numeric_time(config.minimumFrameInterval())
        pixel_format = int(config.pixelFormat())
        return config, {**applied,
                        "frames_per_second_max": round(interval[1] / interval[0], 2) if interval and interval[0] > 0 else None,
                        "queue_depth": int(config.queueDepth()), "audio": bool(config.capturesAudio()),
                        "pixel_format": "BGRA" if pixel_format == _BGRA else f"{pixel_format:#x}"}

    def stream(self, content_filter: Any, config: Any, store: FrameStore) -> tuple[Any, Any]:
        """(stream, sink) for one window; the sink feeds ``store`` and must be kept alive by the caller."""
        sink = _sink_class(self.objc).alloc().initWithFeed_(_Feed(self, store))
        stream = self.classes["SCStream"].alloc().initWithFilter_configuration_delegate_(content_filter, config, sink)
        return stream, sink

    def add_output(self, stream: Any, sink: Any) -> str:
        """Attach ``sink`` as the stream's screen output on the serial queue -> '' or the framework's error."""
        answer = stream.addStreamOutput_type_sampleHandlerQueue_error_(sink, 0, self._queue, None)  # 0: screen
        ok, error = answer if isinstance(answer, tuple) else (answer, None)
        return "" if ok else str(capture._error_facts(error).get("error") if error is not None else "refused")

    def remove_output(self, stream: Any, sink: Any) -> None:
        stream.removeStreamOutput_type_error_(sink, 0, None)

    @staticmethod
    def start(stream: Any, handler: Callable[[Any], None]) -> None:
        stream.startCaptureWithCompletionHandler_(handler)

    @staticmethod
    def stop(stream: Any, handler: Callable[[Any], None]) -> None:
        stream.stopCaptureWithCompletionHandler_(handler)

    def still_sample(self, content_filter: Any, config: Any, handler: Callable[[Any, Any], None]) -> None:
        """One more sample of a streamed window, with the stream's own filter and configuration, from
        ``SCScreenshotManager``. ``handler`` gets ({buffer, width, height}, None) or (None, why not), on a queue of the
        framework's."""
        if self._still:
            raise RuntimeError(self._still)
        image_of, quartz = self._cm["CMSampleBufferGetImageBuffer"], self.quartz

        def answered(sample_buffer: Any, error: Any) -> None:
            value: dict[str, Any] | None = None
            try:
                with self.pool():
                    image = None if error is not None or sample_buffer is None else image_of(sample_buffer)
                    if image is None or quartz.CVPixelBufferGetPixelFormatType(image) != _BGRA:
                        why = error if error is not None else "no BGRA image"
                    else:
                        value, why = {"buffer": sample_buffer, "width": int(quartz.CVPixelBufferGetWidth(image)),
                                      "height": int(quartz.CVPixelBufferGetHeight(image))}, None
            except Exception as exc:  # noqa: BLE001
                value, why = None, exc
            try:
                handler(value, why)
            except Exception:  # noqa: BLE001 - nothing may escape into the framework
                pass

        self.classes["SCScreenshotManager"].captureSampleBufferWithFilter_configuration_completionHandler_(
            content_filter, config, answered)

    def read_sample(self, sample_buffer: Any, output_type: int) -> dict[str, Any] | None:
        """One delivered sample as ``FrameStore.accept``'s arguments; None for what is no screen sample."""
        cm, keys, quartz = self._cm, self._keys, self.quartz
        if output_type != 0:
            return None
        if sample_buffer is None or not cm["CMSampleBufferIsValid"](sample_buffer):
            return {"status": "invalid_sample"}  # a screen sample nothing can be read from
        rows = cm["CMSampleBufferGetSampleAttachmentsArray"](sample_buffer, False)
        info = rows[0] if rows is not None and len(rows) else {}
        raw = info.get(keys["SCStreamFrameInfoStatus"])
        status = "unreported" if raw is None else FRAME_STATUS.get(int(raw), f"unknown:{int(raw)}")
        ticks = info.get(keys["SCStreamFrameInfoDisplayTime"])
        # Native stopped/inactive reports can carry the zero placeholder, not
        # a frame displayed at system boot. Time that report by its receipt.
        if ticks == 0 and status not in ("complete", "started"):
            ticks = None
        out: dict[str, Any] = {"status": status, "display_s": None if ticks is None else _seconds(
            cm["CMClockMakeHostTimeFromSystemUnits"](int(ticks)))}
        if status not in ("complete", "started"):
            return out
        image = cm["CMSampleBufferGetImageBuffer"](sample_buffer)
        pixel_format = None if image is None else int(quartz.CVPixelBufferGetPixelFormatType(image))
        if pixel_format != _BGRA:
            return {**out, "rejected": "no_image" if image is None else f"pixel_format:{pixel_format:#x}"}
        reported: dict[str, Any] = {}
        rect = info.get(keys["SCStreamFrameInfoContentRect"])
        ok, content = quartz.CGRectMakeWithDictionaryRepresentation(rect, None) if rect is not None else (False, None)
        if ok:
            reported["content_rect"] = [round(v, 2) for v in (content.origin.x, content.origin.y, content.size.width,
                                                              content.size.height)]
        for name, key in (("content_scale", "SCStreamFrameInfoContentScale"), ("scale_factor", "SCStreamFrameInfoScaleFactor")):
            if info.get(keys[key]) is not None:
                reported[name] = float(info.get(keys[key]))
        return {**out, "buffer": sample_buffer, "width": int(quartz.CVPixelBufferGetWidth(image)),
                "height": int(quartz.CVPixelBufferGetHeight(image)), "reported": reported}

    def crop_rgb(self, sample_buffer, rect):
        x, y, w, h = rect
        q = self.quartz
        image = self._cm['CMSampleBufferGetImageBuffer'](sample_buffer)
        if image is None or q.CVPixelBufferGetPixelFormatType(image) != _BGRA:
            raise ValueError('expected BGRA')
        height = q.CVPixelBufferGetHeight(image)
        if min(x, y) < 0 or x + w > q.CVPixelBufferGetWidth(image) or y + h > height:
            raise ValueError('outside frame')
        stride = q.CVPixelBufferGetBytesPerRow(image)
        mode = q.kCVPixelBufferLock_ReadOnly
        if q.CVPixelBufferLockBaseAddress(image, mode) != 0:
            raise RuntimeError('frame lock failed')
        try:
            data = q.CVPixelBufferGetBaseAddress(image).as_buffer(stride * height)
            raw = b''.join(data[i * stride + 4 * x:i * stride + 4 * (x + w)] for i in range(y, y + h))
        finally:
            q.CVPixelBufferUnlockBaseAddress(image, mode)
        rgb = bytearray(w * h * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = raw[2::4], raw[1::4], raw[0::4]
        return bytes(rgb)

    def preview_profile(self, sample_buffer: Any) -> bytes:
        """The source space used by write_png: explicit sRGB or the buffer's ICC data. Caller owns the pool."""
        q = self.quartz
        image = self._cm['CMSampleBufferGetImageBuffer'](sample_buffer)
        space = q.CVImageBufferGetColorSpace(image)
        if space is None or q.CGColorSpaceGetName(space) == q.kCGColorSpaceSRGB:
            return b''
        icc = q.CGColorSpaceCopyICCData(space)
        length = 0 if icc is None else icc.length()
        if not 0 < length <= 1 << 20:
            raise ValueError('the frame has no bounded ICC profile')
        profile = icc.getBytes_length_(None, length)
        if not isinstance(profile, bytes) or len(profile) != length:
            raise ValueError('the frame ICC profile was not copied')
        return profile

    def write_png(self, sample_buffer: Any, path: str) -> tuple[int, int]:
        """The held frame's pixels as a PNG file at ``path`` -> (width, height).

        The BGRA bytes are copied under a read-only lock and ImageIO writes the file from that private copy, so a
        frame replaced meanwhile changes nothing and the encoded bytes never become an NSData Python holds."""
        from Foundation import NSURL

        quartz = self.quartz
        image = self._cm["CMSampleBufferGetImageBuffer"](sample_buffer)
        if image is None or quartz.CVPixelBufferGetPixelFormatType(image) != _BGRA:
            raise ValueError("the held frame is not a BGRA pixel buffer")
        width, height = int(quartz.CVPixelBufferGetWidth(image)), int(quartz.CVPixelBufferGetHeight(image))
        stride = quartz.CVPixelBufferGetBytesPerRow(image)
        if quartz.CVPixelBufferLockBaseAddress(image, quartz.kCVPixelBufferLock_ReadOnly) != 0:
            raise RuntimeError("the pixel buffer could not be locked")
        try:
            raw = bytes(quartz.CVPixelBufferGetBaseAddress(image).as_buffer(stride * height))
        finally:
            quartz.CVPixelBufferUnlockBaseAddress(image, quartz.kCVPixelBufferLock_ReadOnly)
        space = quartz.CVImageBufferGetColorSpace(image) or quartz.CGColorSpaceCreateWithName(quartz.kCGColorSpaceSRGB)
        picture = quartz.CGImageCreate(
            width, height, 8, 32, stride, space, quartz.kCGBitmapByteOrder32Little | quartz.kCGImageAlphaNoneSkipFirst,
            quartz.CGDataProviderCreateWithCFData(raw), None, False, quartz.kCGRenderingIntentDefault)
        destination = quartz.CGImageDestinationCreateWithURL(NSURL.fileURLWithPath_(path), "public.png", 1, None)
        if picture is None or destination is None:
            raise RuntimeError("Quartz could not prepare the PNG")
        quartz.CGImageDestinationAddImage(destination, picture, None)
        if not quartz.CGImageDestinationFinalize(destination):
            raise RuntimeError("Quartz did not encode the frame as PNG")
        return width, height

    def _window_rows(self, window_id, *, on_screen=False):
        q = self.quartz
        option = q.kCGWindowListOptionOnScreenOnly if on_screen else q.kCGWindowListOptionIncludingWindow
        return q.CGWindowListCopyWindowInfo(option, q.kCGNullWindowID if on_screen else window_id)

    def window_listed(self, window_id: int, pid: int) -> bool | None:
        """Whether WindowServer lists this window for this process; None when it gave no answer."""
        q = self.quartz
        rows = self._window_rows(window_id)
        return None if rows is None else any(
            row.get(q.kCGWindowNumber) == window_id and row.get(q.kCGWindowOwnerPID) == pid for row in rows
        )

    def input_bounds(self, window_id, pid):
        """Exact live bounds of a normal on-screen window. The on-screen list includes occluded windows."""
        q = self.quartz
        with self.pool():
            row = next((row for row in self._window_rows(window_id, on_screen=True) or []
                        if row.get(q.kCGWindowNumber) == window_id and row.get(q.kCGWindowOwnerPID) == pid
                        and row.get(q.kCGWindowLayer) == 0), None)
            if row is None or not row.get(q.kCGWindowBounds):
                return None
            ok, rect = q.CGRectMakeWithDictionaryRepresentation(row[q.kCGWindowBounds], None)
            bounds = (rect.origin.x, rect.origin.y, rect.size.width, rect.size.height) if ok else ()
            if bounds and all(math.isfinite(v) for v in bounds) and min(bounds[2:]) > 0:
                return bounds
            return None
