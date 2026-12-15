"""Owned-window qualification and the owner demo through an isolated built-in install and real task MCP calls.

Run only via tests._run_window_input_receiver after the owner's warning and hands-off (or typing) interval. Nothing
here opens a personal application, reads the clipboard or changes a setting; the windows are the precompiled
receiver's own. The Hub's isolated Chrome experiment is a separate consumer of the same parent-owned interval.

Modes: ``discover`` measures the probe arms on a downscaled payload; ``exact`` runs the repository payload and needs
its ``QUALIFIED_ROUTE``; ``candidate`` runs a copy whose one difference is an appended
``QUALIFIED_ROUTE = ExtraFieldsPoster`` and says the route is unqualified; ``demo`` shows the owner the pointer over
an ordinary ``NSButton`` and ``NSTextField`` (``act``) and a custom view without Accessibility (``click``) while
window A keeps the keyboard, with display pixels dated before each effect and an optional playable recording.

Window-list placement is never pixel proof: the pixel witness is a ScreenCaptureKit display stream in this process
whose frames carry WindowServer display times on the clock the receiver logs effects in (CLOCK_UPTIME_RAW).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import platform
import runpy
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque

import pytest

from ouroboros.loop_tool_execution import _execute_with_timeout
from tests._window_capture_observer import capture_server, desktop_available, wait_for
from tests.test_batch4_producer_custody import _registry
from tests.test_invocation_ownership import owner
from tests.test_unix_computer_use_stream_native import REPO, SKILL, _images, _rows, connected_skill, mcp_facts, tool

ARMS = ("bare_pid", "window_stamps", "window_local", "extra_fields", "skylight")
COUNT = 112
FIXTURES = REPO / "tests" / "fixtures"
DEMO_TEXT = "Ouroboros was here"  # the receiver logs only whether its field holds exactly this
CANDIDATE_LINE = "\nQUALIFIED_ROUTE = ExtraFieldsPoster  # CANDIDATE UNDER TEST: not qualified\n"
CRIMSON_PIXELS = 40  # at one pixel per point the arrow alone covers about 160


class Receiver:
    def __init__(self, stack, binary, role, root):
        self.path = root / f"{role}.jsonl"
        title = f"OB-input-QA-{uuid.uuid4().hex[:12]}"
        self.child = subprocess.Popen([str(binary), role, title, str(self.path)], stdin=subprocess.PIPE, text=True)
        stack.callback(self.stop)
        self.ready = self.wait("ready")
        assert self.ready["pid"] == self.child.pid

    def rows(self):
        return _rows(self.path)

    def wait(self, event, after=0, timeout=5, where=lambda row: True):
        return wait_for(lambda: next((r for r in self.rows()[after:] if r["event"] == event and where(r)), None),
                        seconds=timeout)

    def send(self, command):
        assert self.child.poll() is None
        self.child.stdin.write(command + "\n")
        self.child.stdin.flush()

    def stop(self):
        if self.child.poll() is None:
            self.child.stdin.close()
            try:
                self.child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=2)


def repo_route():
    return runpy.run_path(str(REPO / "skills" / SKILL / "macos_route.py"))["QUALIFIED_ROUTE"]


def seeds(root, mode):
    """(seed repository, arm control file or None, route selection).

    ``exact`` installs the repository itself, with its selected production poster. ``candidate`` and an unqualified
    ``demo`` install a copy that differs from the repository by one appended line selecting ``ExtraFieldsPoster``;
    ``discover`` appends the probe arms to a copy with a smaller stream."""
    if mode == "exact" or (mode == "demo" and repo_route() is not None):
        return REPO, None, "qualified"
    seed = root / "seed"
    skill = seed / "skills" / SKILL
    shutil.copytree(REPO / "skills" / SKILL, skill, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(REPO / "skills" / "builtin.json", skill.parent / "builtin.json")
    route = skill / "macos_route.py"
    if mode in ("candidate", "demo"):
        original = route.read_bytes()
        route.write_bytes(original + CANDIDATE_LINE.encode())
        changed = [p.relative_to(skill) for p in skill.rglob("*") if p.is_file()
                   and p.read_bytes() != (REPO / "skills" / SKILL / p.relative_to(skill)).read_bytes()]
        assert changed == [pathlib.Path("macos_route.py")] and route.read_bytes().startswith(original)
        return seed, None, "candidate_unqualified"
    stream = skill / "macos_stream.py"
    original = stream.read_text()
    changed = original.replace("MAX_WIDTH, MAX_HEIGHT = 1280, 800", "MAX_WIDTH, MAX_HEIGHT = 320, 200")
    assert changed != original
    stream.write_text(changed)
    control = root / "arm.txt"
    control.write_text("bare_pid\n")
    with route.open("a") as file:
        file.write(f"\nPROBE_CONTROL = {str(control)!r}\n")
        file.write((FIXTURES / "macos_window_input_routes.py").read_text())
    return seed, control, "probe_arms"


def point_from_png(png):
    """Find the centres of separated, painted receiver marks in the actual model image."""
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        rgb = im.convert("RGB")
        pixels = rgb.load()
        marks = []
        for band in range(3):
            xs, ys = [], []
            thirds = (0, 0.32, 0.62, 1)
            for x in range(int(rgb.width * thirds[band]), int(rgb.width * thirds[band + 1])):
                for y in range(rgb.height):
                    r, g, b = pixels[x, y]
                    if r < 70 and g > 150 and b > 190:
                        xs.append(x)
                        ys.append(y)
            assert len(xs) > 20, "the model PNG did not show all three target marks"
            marks.append(((min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2))
        return rgb.size, marks


def violet_from_png(png):
    """The centre of the receiver's custom view (violet, either shade) in the actual model image."""
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        rgb = im.convert("RGB")
        xs, ys = [], []
        for (x, y) in ((x, y) for y in range(rgb.height) for x in range(rgb.width)):
            r, g, b = rgb.getpixel((x, y))
            if 95 < r < 170 and 40 < g < 110 and b > 160 and b - g > 80:
                xs.append(x)
                ys.append(y)
        assert len(xs) > 200, "the model PNG did not show the custom view"
        return ((min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2)


def window_order(ids):
    import Quartz as q

    rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID) or []
    owned = {row[q.kCGWindowNumber]: row for row in rows if row[q.kCGWindowNumber] in ids}
    return list(owned), owned


def _rect(bounds):
    return (bounds["X"], bounds["Y"], bounds["Width"], bounds["Height"])


def _cross(a, b):
    return min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0]) and min(a[1] + a[3], b[1] + b[3]) > max(a[1], b[1])


def payload_cursor(payload):
    spec = importlib.util.spec_from_file_location("_probe_payload_cursor", payload / "macos_cursor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def marker_witness(pid, target_id, point, cursor):
    """Window-server facts about the server's one marker: placed above the target, nothing between them crossing
    its frame, its tip at ``point`` (by the payload's own layout), and which windows above cross it. Not pixels."""
    import AppKit
    import Quartz as q

    rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID) or []
    order = [row[q.kCGWindowNumber] for row in rows]
    owned = [row for row in rows if row[q.kCGWindowOwnerPID] == pid]
    result = {"ids": [row[q.kCGWindowNumber] for row in owned], "uptime_ns": uptime_ns(), "placed": False}
    if len(owned) != 1 or target_id not in order:
        return result
    marker = owned[0]
    m, t = order.index(marker[q.kCGWindowNumber]), order.index(target_id)
    frame = _rect(dict(marker[q.kCGWindowBounds]))
    target = _rect(dict(rows[t][q.kCGWindowBounds]))
    drawn = [row for row in rows if row.get(q.kCGWindowAlpha, 1) != 0]
    between = [row[q.kCGWindowNumber] for row in rows[m + 1:t]
               if row in drawn and _cross(_rect(dict(row[q.kCGWindowBounds])), frame)]
    covered_by = [row[q.kCGWindowNumber] for row in rows[:m]
                  if row in drawn and _cross(_rect(dict(row[q.kCGWindowBounds])), frame)]
    plan = cursor.layout(point, target, cursor.label_width(AppKit))
    at_point = max(abs(a - b) for a, b in zip(frame[:2], plan["frame"][:2])) <= 2
    result.update(bounds=list(frame), above_target=m < t, between=between, covered_by=covered_by, at_point=at_point,
                  placed=m < t and not between and at_point)
    return result


def uptime_ns():
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


def pointer():
    import Quartz as q

    p = q.CGEventGetLocation(q.CGEventCreate(None))
    return p.x, p.y


@contextlib.contextmanager
def sample_pointer():
    """Sample during dispatch as well as at its edges, keeping only equality evidence."""
    import objc

    origin = pointer()
    stop = threading.Event()
    observation = {"samples": 0, "unchanged": True}

    def poll():
        while not stop.wait(0.01):
            with objc.autorelease_pool():
                observation["unchanged"] &= pointer() == origin
                observation["samples"] += 1

    worker = threading.Thread(target=poll, name="owned receiver pointer witness", daemon=True)
    worker.start()
    try:
        yield observation
    finally:
        stop.set()
        worker.join(timeout=1)
        observation["unchanged"] &= not worker.is_alive() and pointer() == origin


def expected_point(rect, bounds, px, py):
    sx, sy, sw, sh = rect
    x = (px - sx) * bounds["Width"] / sw
    y = (py - sy) * bounds["Height"] / sh
    return (bounds["X"] + x, bounds["Y"] + y), (x, bounds["Height"] - y)


def swatch_and_crimson(png, swatch):
    """Witness repaint and possible marker bleed in the actual selected-window PNG."""
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        rgb = im.convert("RGB")
        patch = rgb.crop((0, 0, rgb.width // 4, rgb.height // 2))
        if swatch == "yellow":
            count = sum(r > 195 and g > 180 and b < 80 for r, g, b in patch.getdata())
        else:
            count = sum(r < 70 and g < 80 and b > 190 for r, g, b in patch.getdata())
        crimson = sum(is_crimson(p) for p in rgb.getdata())
    return count, crimson


def is_crimson(pixel):
    r, g, b = pixel[:3]
    return r > 160 and g < 90 and b < 115


def retain_png(path, png):
    path.write_bytes(png)
    return {"file": path.name, "sha256": hashlib.sha256(png).hexdigest()}


# --- pixels dated by the display ------------------------------------------------------------------------------------


def load_stream_module():
    spec = importlib.util.spec_from_file_location("_probe_witness_stream", REPO / "skills" / SKILL / "macos_stream.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def witness_source(region, window, displays):
    """Where the pixel witness captures ``region`` (global top-left points): the display holding the centre of
    ``window``, ``region`` clipped to that display, and the clipped region in that display's own coordinates, which
    is what ``SCStreamConfiguration.sourceRect`` takes. ``displays``: display id -> its global bounds (x, y, w, h).

    A source rectangle reaching outside its display is an invalid parameter to ScreenCaptureKit (SCStreamErrorDomain
    -3812): the third run's failure if its windows opened on a display other than the one it captured, since the
    receiver places them on the display the owner is working on. -> ``{display, display_bounds, region, source_rect,
    clipped}``, or ``{refused, displays}`` when no single display holds the whole window."""
    known = {int(i): [int(round(v)) for v in b] for i, b in displays.items()}
    cx, cy = window[0] + window[2] / 2, window[1] + window[3] / 2
    holder = next((i for i, (x, y, w, h) in known.items() if x <= cx < x + w and y <= cy < y + h), None)
    if holder is None:
        return {"refused": "the window's centre lies on no display", "displays": known}
    dx, dy, dw, dh = known[holder]
    x0, y0 = max(int(region[0]), dx), max(int(region[1]), dy)
    x1, y1 = min(int(region[0] + region[2]), dx + dw), min(int(region[1] + region[3]), dy + dh)
    if not (x0 <= window[0] and y0 <= window[1] and window[0] + window[2] <= x1 and window[1] + window[3] <= y1):
        return {"refused": "the window is not wholly on one display", "display": holder, "displays": known}
    clipped = [x0, y0, x1 - x0, y1 - y0]
    return {"display": holder, "display_bounds": known[holder], "region": clipped,
            "source_rect": [x0 - dx, y0 - dy, x1 - x0, y1 - y0], "clipped": clipped != [int(v) for v in region]}


def display_bounds(content):
    """Each display ScreenCaptureKit offers -> its global bounds in top-left points, as CoreGraphics reports them."""
    import Quartz

    out = {}
    for display in content.displays():
        bounds = Quartz.CGDisplayBounds(int(display.displayID()))
        out[int(display.displayID())] = (bounds.origin.x, bounds.origin.y, bounds.size.width, bounds.size.height)
    return out


def active_displays():
    """Each active display -> its global bounds in top-left points (CoreGraphics; no capture is asked for)."""
    import Quartz as q

    _err, ids, count = q.CGGetActiveDisplayList(16, None, None)
    out = {}
    for display in list(ids or [])[:count]:
        bounds = q.CGDisplayBounds(display)
        out[int(display)] = (bounds.origin.x, bounds.origin.y, bounds.size.width, bounds.size.height)
    return out


def window_rest(looks, displays):
    """Whether the last two of ``looks`` (each: window id -> its WindowServer bounds or None, oldest first) show every
    window at rest wholly on one of ``displays``. -> ``{"settled": {id: bounds}}`` or ``{"waiting": reason}``.

    A window's first listed bounds need not be where it rests. In the first visible block of 10 December the receiver's
    placement code aimed window B at (60, 78) of the main display, but its one listed look was (-1732, 78), on no
    display, and the witness refused. Why is not proven: one possible cause is that its Space was not the one shown
    there (a full-screen Space was in front of that display's desktop about five minutes later) or was still sliding
    in."""
    if len(looks) < 2:
        return {"waiting": "one look"}
    known = [[int(round(v)) for v in b] for b in displays.values()]
    last, before = looks[-1], looks[-2]
    settled = {}
    for wid, rect in last.items():
        if rect is None:
            return {"waiting": f"window {wid} is not listed"}
        now = [int(round(v)) for v in rect]
        if before.get(wid) is None or [int(round(v)) for v in before[wid]] != now:
            return {"waiting": f"window {wid} is moving"}
        if not any(x <= now[0] and y <= now[1] and now[0] + now[2] <= x + w and now[1] + now[3] <= y + h
                   for x, y, w, h in known):
            return {"waiting": f"window {wid} is not wholly on one display"}
        settled[wid] = now
    return {"settled": settled}


def settle_windows(ids, *, ready=None, seconds=3.0, interval=0.1, look=None, displays=active_displays,
                   clock=time.monotonic, sleep=time.sleep):
    """Look at ``ids`` until each rests wholly on one display (``window_rest``); the witness is aimed only at such
    bounds. -> facts: ``settled`` (id -> bounds) or ``refused``, the distinct bounds seen with the milliseconds
    at which each was first seen, the displays, and each receiver's own report of where it put its window and
    whether that window was on the active Space (``ready``: id -> its ready row)."""
    ids = list(ids)

    def listed():
        rows = window_order(set(ids))[1]
        return {wid: (list(_rect(rows[wid]["kCGWindowBounds"])) if wid in rows else None) for wid in ids}

    look = look or listed
    started, looks, seen = clock(), [], []
    while True:
        current, shown = look(), displays()
        looks.append(current)
        if not seen or seen[-1]["bounds"] != current:
            seen.append({"ms": round((clock() - started) * 1000), "bounds": current})
        verdict = window_rest(looks, shown)
        if "settled" in verdict or clock() - started >= seconds:
            break
        sleep(interval)
    facts = {"looks": seen[-8:], "displays": {int(i): [int(round(v)) for v in b] for i, b in shown.items()},
             "waited_ms": round((clock() - started) * 1000),
             "receiver": {wid: {k: (ready or {}).get(wid, {}).get(k) for k in ("frame", "on_active_space", "display")}
                          for wid in ids}}
    if "settled" in verdict:
        facts["settled"] = verdict["settled"]
    else:
        facts["refused"] = (verdict["waiting"] + f" after {seconds:g} s: its listed geometry never settled wholly on "
                            "one display (one possible cause: its Space is not the one shown there, such as behind "
                            "a full-screen Space, or is still sliding in); nothing is captured and no input is sent")
    return facts


class PixelWitness:
    """The last ``KEEP`` display frames of ``region`` (global top-left points, one pixel per point) on the display
    that holds ``window`` (``witness_source``), each with the display time WindowServer gave it. Copies pixels at
    once; holds no sample buffer. ``facts`` carries the capture geometry before the stream is asked to start, and the
    framework's error when it does not, so a failed start reports where it was aimed."""

    FPS, KEEP = 60, 120

    def __init__(self, region, window=None):
        self.region = tuple(int(round(v)) for v in region)
        self.window = tuple(window) if window is not None else self.region
        self.frames = deque(maxlen=self.KEEP)
        self.lock = threading.Lock()
        self.facts = {"region": list(self.region), "window": list(self.window), "fps_max": self.FPS}

    def __enter__(self):
        stream = load_stream_module()
        capture = stream.capture
        bridge = self.bridge = stream.StreamBridge()
        problem = bridge.load()
        assert not problem, problem
        witness = self

        class Frames(stream.FrameStore):
            def accept(self, status, *, display_s=None, buffer=None, width=0, height=0, reported=None, rejected=""):
                if buffer is None or display_s is None:
                    return self.stop is None
                with bridge.pool():
                    q = bridge.quartz
                    image = bridge._cm["CMSampleBufferGetImageBuffer"](buffer)
                    stride, rows = q.CVPixelBufferGetBytesPerRow(image), q.CVPixelBufferGetHeight(image)
                    if q.CVPixelBufferLockBaseAddress(image, q.kCVPixelBufferLock_ReadOnly) != 0:
                        return True
                    try:
                        raw = bytes(q.CVPixelBufferGetBaseAddress(image).as_buffer(stride * rows))
                    finally:
                        q.CVPixelBufferUnlockBaseAddress(image, q.kCVPixelBufferLock_ReadOnly)
                with witness.lock:
                    witness.frames.append({"display_ns": int(display_s * 1e9), "width": int(width),
                                           "height": int(height), "stride": int(stride), "bgra": raw})
                return True

        deadline = time.monotonic() + 8
        arrived, content, err = capture.await_handler(bridge.shareable_content, deadline, pump=bridge.pump)
        assert arrived and err is None and content is not None, "no shareable content for the pixel witness"
        import Quartz

        source = witness_source(self.region, self.window, display_bounds(content))
        self.facts.update(requested_region=list(self.region), main_display=int(Quartz.CGMainDisplayID()), **source)
        assert "refused" not in source, f"the pixel witness has no display to capture: {self.facts}"
        display = next(d for d in content.displays() if int(d.displayID()) == source["display"])
        content_filter = bridge.classes["SCContentFilter"].alloc().initWithDisplay_excludingWindows_(display, [])
        self.region = tuple(source["region"])  # global: frames are read back against it
        x, y, w, h = source["source_rect"]  # the same rectangle in the captured display's own coordinates
        config, _applied = bridge.stream_configuration(w, h)
        config.setSourceRect_(((x, y), (w, h)))
        config.setShowsCursor_(True)  # the owner's own pointer is part of what the witness sees
        config.setMinimumFrameInterval_((1, self.FPS, 1, 0))
        config.setQueueDepth_(6)
        self.store = Frames(bridge.host_now)
        self.stream, self.sink = bridge.stream(content_filter, config, self.store)
        assert not bridge.add_output(self.stream, self.sink)

        def start(handler):
            bridge.start(self.stream, lambda error: handler(None, error))

        arrived, _value, err = capture.await_handler(start, time.monotonic() + 8, pump=bridge.pump)
        if not arrived or err is not None:
            self.facts["start_error"] = str(err) if err is not None else "no answer within 8 s"
        assert arrived and err is None, f"the pixel witness did not start: {err}; {self.facts}"
        self.facts["clock_offset_ns"] = int(bridge.host_now() * 1e9) - uptime_ns()
        return self

    def __exit__(self, *exc):
        bridge = self.bridge
        self.store.end("released", by="session")

        def stop(handler):
            bridge.stop(self.stream, lambda error: handler(None, error))

        stream = load_stream_module()
        stream.capture.await_handler(stop, time.monotonic() + 3, pump=bridge.pump)
        return False

    def pump(self, seconds=0.0):
        self.bridge.pump(seconds)

    def before(self, effect_ns):
        """The newest frame displayed strictly before ``effect_ns`` (CLOCK_UPTIME_RAW), or None."""
        with self.lock:
            older = [f for f in self.frames if f["display_ns"] < effect_ns]
        return older[-1] if older else None

    def between(self, start_ns, end_ns):
        """Every kept frame displayed from ``start_ns`` until just before ``end_ns``."""
        with self.lock:
            return [f for f in self.frames if start_ns <= f["display_ns"] < end_ns]

    def after(self, effect_ns, wait_s=0.5):
        deadline = time.monotonic() + wait_s
        while True:
            with self.lock:
                newer = [f for f in self.frames if f["display_ns"] >= effect_ns]
            if newer or time.monotonic() >= deadline:
                return newer[0] if newer else None
            self.pump(0.02)

    def image(self, frame):
        from PIL import Image

        return Image.frombuffer("RGBA", (frame["width"], frame["height"]), frame["bgra"], "raw", "BGRA",
                                frame["stride"], 1).convert("RGB")

    def crimson(self, frame, rect, exclude=()):
        """Crimson pixels of ``frame`` inside ``rect`` (global points) and outside every ``exclude`` rect."""
        image = self.image(frame)
        ox, oy = self.region[:2]
        sx = frame["width"] / self.region[2]
        sy = frame["height"] / self.region[3]
        x0, y0 = max(0, int((rect[0] - ox) * sx)), max(0, int((rect[1] - oy) * sy))
        x1, y1 = min(frame["width"], int((rect[0] + rect[2] - ox) * sx)), min(frame["height"], int((rect[1] + rect[3] - oy) * sy))
        count = 0
        for py in range(y0, y1):
            for px in range(x0, x1):
                gx, gy = ox + px / sx, oy + py / sy
                if any(e[0] <= gx < e[0] + e[2] and e[1] <= gy < e[1] + e[3] for e in exclude):
                    continue
                count += is_crimson(image.getpixel((px, py)))
        return count

    def png(self, frame):
        out = io.BytesIO()
        self.image(frame).save(out, format="PNG")
        return out.getvalue()


def pixel_evidence(witness, marker, effect_ns, started_ns, path, *, exclude=(), slack_ns=0, planned=None):
    """Whether the newest frame displayed before the effect shows the pointer in its listed frame, with both
    frames retained. ``slack_ns`` moves the bound earlier for an effect that is dated by polling.

    A pointer the window list did not show never passes. Its ``planned`` frame (the payload's own layout for this
    point) is still read, so a missing listing is told apart from missing pixels: ``rect`` names which frame was
    read and ``crimson_max_in_call`` is the most crimson any frame displayed during the call showed there."""
    if witness is None:
        return {"pixel_before_effect": None, "reason": "no pixel witness"}
    listed = marker.get("bounds")
    rect = listed or planned
    if not rect:
        return {"pixel_before_effect": False, "reason": "no listed marker frame"}
    bound = effect_ns - slack_ns
    before, after = witness.before(bound), witness.after(effect_ns)
    out = {"effect_ns": effect_ns, "bound_ns": bound, "call_started_ns": started_ns,
           "rect": "listed" if listed else "planned", "read_rect": list(rect),
           "crimson_max_in_call": max((witness.crimson(f, rect, exclude) for f in witness.between(started_ns, bound)),
                                      default=None)}
    if before is None:
        return {**out, "pixel_before_effect": False, "reason": "no frame before the effect"}
    count = witness.crimson(before, rect, exclude)
    out.update(before_display_ns=before["display_ns"], crimson_before=count,
               before_png=retain_png(path.with_name(path.stem + "-before.png"), witness.png(before)))
    if after is not None:
        out["after_png"] = retain_png(path.with_name(path.stem + "-after.png"), witness.png(after))
        out["after_display_ns"] = after["display_ns"]
    if not listed:
        return {**out, "pixel_before_effect": False, "reason": "no listed marker frame"}
    out["pixel_before_effect"] = count >= CRIMSON_PIXELS and before["display_ns"] < bound
    return out


@contextlib.contextmanager
def screen_recording(region, path, seconds, facts):
    """A playable recording of ``region`` (the owner's pointer and clicks shown) for ``seconds``; ``facts`` is
    filled when the recorder has ended. A run whose budget alarm (``TimeoutError``) has fired stops the recorder
    at once instead of waiting out its seconds: the recording never holds the run past its announced interval."""
    x, y, w, h = (int(round(v)) for v in region)
    proc = subprocess.Popen(["/usr/sbin/screencapture", "-x", "-C", "-k", "-V", str(int(seconds)),
                             "-R", f"{x},{y},{w},{h}", str(path)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    facts.update(file=path.name, seconds=int(seconds), region=[x, y, w, h], started_ns=uptime_ns())
    try:
        yield facts
    except TimeoutError:
        proc.terminate()
        facts.update(stopped="budget")
        raise
    finally:
        try:
            out, err = proc.communicate(timeout=seconds + 15)
            facts.update(exit=proc.returncode, stderr=err.strip()[:300])
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            proc.terminate()
            proc.wait(timeout=5)
            facts.update(exit=None, incomplete=True)
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
        if path.exists():
            facts["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            facts["bytes"] = path.stat().st_size


# --- the matrix -------------------------------------------------------------------------------------------------------


def probe_cursor(invoke, target, marker, frame, png, path, evidence, deadline, decoy_id):
    """After the click: the same marker stays placed under the decoy and beside it, and a repaint of the target
    reaches the model image with no crimson in it (the stream captures the window alone)."""
    cursor_before = marker()
    evidence["marker_before_repaint"] = cursor_before
    if not cursor_before["ids"]:
        return False

    offset = len(target.rows())
    target.send("repaint")
    repaint = target.wait("repainted", offset, timeout=0.6)
    swatch = repaint["swatch"]
    before_count, _ = swatch_and_crimson(png, swatch)
    floor = seq_before = frame["seq"]
    fresh = None
    after_count = crimson = None
    while time.monotonic() < deadline:
        _, after = invoke("frame", {"after_seq": floor, "wait_ms": 200})
        if after.get("png") is not None and after["seq"] > floor:
            floor = after["seq"]
            fresh = after["png"]
            after_count, crimson = swatch_and_crimson(fresh, swatch)
            if after_count > 20:
                break
        if not marker()["ids"]:
            break

    cursor_after = marker()
    evidence.update(marker_after_frame=cursor_after, repaint=repaint, seq_after=floor,
                    swatch_pixels_before=before_count, swatch_pixels_after=after_count, crimson_pixels=crimson)
    if fresh is not None:
        evidence["fresh_png"] = retain_png(path, fresh)
    return (fresh is not None and before_count <= 20 and after_count is not None and after_count > 20
            and floor > seq_before and crimson == 0
            and cursor_before["ids"] == cursor_after["ids"]
            and all(row["placed"] and decoy_id in row.get("covered_by", ()) and row["exposed_beside_decoy"]
                    for row in (cursor_before, cursor_after)))


def foreground(decoy, target_id, decoy_id, evidence, click_index):
    # Wait for the receiver's relocation command before sampling state. A plain ``state``
    # response can race ahead of ``front`` and leave the decoy at its old rectangle.
    command_offset = len(decoy.rows())
    decoy.send(f"front {click_index}")
    decoy.wait("ordered", command_offset, timeout=2)

    def ready():
        order, windows = window_order({target_id, decoy_id})
        offset = len(decoy.rows())
        decoy.send("state")
        state = decoy.wait("state", offset, timeout=0.45)
        evidence.update(owned_order=order, decoy_setup=state)
        if order == [decoy_id, target_id] and state["key"] and state["text_responder"] and state["active"]:
            return windows

    return wait_for(ready, seconds=2)


def probe_arm(invoke, server, target, decoy, decoy_id, click_index, path, evidence, *, stress, cursor, witness=None,
              expect_refusal=False):
    """One click under a covering decoy that types. Cross-process: one effect, decoy keeps the keyboard, pointer
    placed before the effect. Same process (``expect_refusal``): ``target_owns_keyboard`` and nothing posted."""
    target_id = target.ready["window"]
    evidence.update(window=target_id, decoy=decoy_id, button=click_index)
    target_offset = len(target.rows())
    target.send("ping")
    target.wait("pong", target_offset, timeout=0.6)
    windows = foreground(decoy, target_id, decoy_id, evidence, click_index)
    target_bounds = windows[target_id]["kCGWindowBounds"]
    decoy_bounds = windows[decoy_id]["kCGWindowBounds"]
    _, frame = invoke("frame", {"wait_ms": 1800}, want="ready")
    png = frame.pop("png")
    evidence.update(png=retain_png(path.with_name(path.stem + "-before.png"), png), seq_before=frame["seq"],
                    stream_reported=frame["stream_reported"])
    size, marks = point_from_png(png)
    native_width = target_bounds["Width"] * frame["stream_reported"]["scale_factor"]
    x, y = marks[click_index]
    global_at, local_at = expected_point(frame["click_content_rect"], target_bounds, x, y)
    native_mark = target.ready["marks"][click_index]
    evidence.update(png_size=size, native_width=native_width, point=[x, y],
                    expected_global=global_at, expected_local=local_at, view_mark=native_mark)
    if stress:
        assert native_width > size[0] * 1.15 and size[0] <= 320, "discovery PNG did not exercise downscaling"
    # The Swift view reports its own mark centres without using the stream transform.
    assert max(abs(a - b) for a, b in zip(global_at, native_mark["global"])) <= 3, "PNG-to-global mismatch"
    assert max(abs(a - b) for a, b in zip(local_at, native_mark["local"])) <= 3, "PNG-to-window mismatch"
    gx, gy = global_at
    assert decoy_bounds["X"] <= gx < decoy_bounds["X"] + decoy_bounds["Width"]
    assert decoy_bounds["Y"] <= gy < decoy_bounds["Y"] + decoy_bounds["Height"]
    target_offset, decoy_offset = len(target.rows()), len(decoy.rows())
    over_owner = []

    def marker():
        witness_row = marker_witness(server.pid, target_id, global_at, cursor)
        bounds = witness_row.get("bounds")
        decoy_rect = _rect(decoy_bounds)
        # G2: wherever it is listed, the marker never lies over the covering owner window.
        if bounds and _cross(bounds, decoy_rect) and decoy_id not in witness_row.get("covered_by", ()):
            over_owner.append(witness_row)
        # The click is covered. Some of the marker must extend beside the decoy.
        witness_row["exposed_beside_decoy"] = bool(bounds and bounds[0] + bounds[2] > decoy_rect[0] + decoy_rect[2] + 8)
        return witness_row

    decoy.send(f"type {COUNT}")
    decoy.wait("key", decoy_offset, timeout=0.8)
    with sample_pointer() as pointer_during:
        posted_at = uptime_ns()
        _, click = invoke("click", {"click_frame": frame["click_frame"], "x": x, "y": y})
        answered_at = uptime_ns()
        evidence.update(click=click, click_requested_ns=posted_at, click_returned_ns=answered_at)
        if not expect_refusal:
            try:
                evidence["cursor_pass"] = probe_cursor(
                    invoke, target, marker, frame, png, path, evidence, time.monotonic() + 1.05, decoy_id)
            except (AssertionError, KeyError, OSError) as exc:
                evidence["cursor_error"] = f"{type(exc).__name__}: {exc}"
                evidence["cursor_pass"] = False
        try:
            typed = decoy.wait("typed", decoy_offset, timeout=3.4)
        except AssertionError:
            typed = {"exact": False, "reason": "canary did not complete"}

    offset = len(decoy.rows())
    decoy.send("state")
    after = decoy.wait("state", offset, timeout=0.6)
    target_log = target.rows()[target_offset:]
    decoy_log = decoy.rows()[decoy_offset:]
    logs = target_log if target is decoy else target_log + decoy_log
    queued = [r for r in logs if r["event"] == "queued_mouse"]
    window_dispatch = [r for r in logs if r["event"] == "window_mouse"]
    effects = [r for r in logs if r["event"] == "effect"]
    key_times = [r["uptime_ns"] for r in decoy_log if r["event"] == "key" and r["window"] == decoy_id]
    focus_changes = [r for r in logs if r["event"] in ("activated", "deactivated", "key_window")]
    untagged = [r for r in logs if r["event"] == "untagged"]
    point_correct = all(max(abs(a - b) for a, b in zip(r[space], expected)) <= 2
                        for r in queued + window_dispatch
                        for space, expected in (("global", global_at), ("local", local_at)))
    spanned = bool(key_times and min(key_times) < posted_at and max(key_times) > answered_at)
    keys_during = [t for t in key_times if posted_at <= t <= answered_at]
    kept = (typed["exact"] and len(key_times) == COUNT and spanned and after["window"] == decoy_id and after["key"]
            and after["text_responder"] and after["active"] and not focus_changes
            and pointer_during["unchanged"] and pointer_during["samples"] > 0)
    evidence.update(queued_mouse=queued, window_dispatch=window_dispatch, effects=effects, focus_changes=focus_changes,
                    point_correct=point_correct, pointer_during=pointer_during, canary=typed, key_count=len(key_times),
                    keys_during_call=len(keys_during), first_key_ns=min(key_times, default=None),
                    last_key_ns=max(key_times, default=None), spanned_dispatch=spanned, decoy_after=after,
                    untagged=untagged, marker_over_owner=over_owner)
    if untagged:
        evidence.update(inconclusive="unexpected untagged mouse or keyboard input", route_pass=None, cursor_pass=None)
        return
    if expect_refusal:
        evidence["refusal_pass"] = (click.get("reason") == "target_owns_keyboard" and click.get("dispatch") == "not_sent"
                                    and not queued and not window_dispatch and not effects and kept)
        return
    if witness is not None and effects:
        import AppKit

        listed = evidence.get("marker_before_repaint") or {}
        planned = cursor.layout(global_at, _rect(target_bounds), cursor.label_width(AppKit))["frame"]
        evidence["pixels"] = pixel_evidence(witness, listed, effects[0]["uptime_ns"], posted_at,
                                            path.with_name(path.stem + "-display.png"), exclude=[_rect(decoy_bounds)],
                                            planned=planned)
        evidence["cursor_pass"] = evidence.get("cursor_pass") and evidence["pixels"]["pixel_before_effect"]
    evidence["cursor_pass"] = bool(evidence.get("cursor_pass") and click.get("pointer", {}).get("status") == "covered"
                                   and not over_owner)
    evidence["route_pass"] = (
        click.get("dispatch") == "dispatched_unverified"
        and [(r["window"], r["phase"]) for r in queued] == [(target_id, "down"), (target_id, "up")]
        and [(r["window"], r["phase"]) for r in window_dispatch]
        in ([(target_id, "down")], [(target_id, "down"), (target_id, "up")])
        and [(r["window"], r["button"]) for r in effects] == [(target_id, click_index)]
        and point_correct and kept and bool(keys_during)
    )


def task_call(registry, drive, name, args):
    row = _execute_with_timeout(
        registry, {"id": uuid.uuid4().hex, "function": {"name": tool(name), "arguments": json.dumps(args)}},
        drive / "logs", 8, task_id=registry._ctx.task_id)
    result = row["tool_result"]
    facts = mcp_facts(result.producer_text or result.text)
    if name == "frame":
        images = _images(row, registry)
        if images:
            facts["png"], = images
    return row, facts


def test_cursor_witness_requires_the_repaint_and_same_marker(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(sys.modules[__name__], "swatch_and_crimson",
                        lambda png, swatch: (30 if png == b"repaint" else 0, 0))
    target = SimpleNamespace(rows=lambda: [], send=lambda command: None,
                             wait=lambda *args, **kwargs: {"swatch": "yellow"})
    marker = {"ids": [17], "placed": True, "covered_by": [3], "exposed_beside_decoy": True}
    for final_marker, expected in ((marker, True), ({**marker, "ids": [18]}, False),
                                   ({**marker, "covered_by": []}, False), ({**marker, "placed": False}, False)):
        responses = iter([{"seq": 4, "png": b"old"}, {"seq": 5, "png": b"repaint"}])
        markers = iter([marker, marker, final_marker])
        floors = []

        def invoke(_name, args):
            floors.append(args["after_seq"])
            return None, next(responses)

        evidence = {}
        assert probe_cursor(invoke, target, lambda: next(markers), {"seq": 3}, b"old",
                            tmp_path / "fresh.png", evidence, time.monotonic() + 1, 3) is expected
        assert floors == [3, 4] and evidence["seq_after"] == 5


def test_candidate_and_demo_payloads_differ_from_the_repository_by_one_appended_line(tmp_path):
    if repo_route() is not None:
        pytest.skip("the repository route is qualified: candidate copies are no longer made for the demo")
    for mode in ("candidate", "demo"):
        root = tmp_path / mode
        root.mkdir()
        seed, control, selection = seeds(root, mode)
        assert control is None and selection == "candidate_unqualified"
        payload = (seed / "skills" / SKILL / "macos_route.py").read_text()
        assert payload == (REPO / "skills" / SKILL / "macos_route.py").read_text() + CANDIDATE_LINE
        assert runpy.run_path(str(seed / "skills" / SKILL / "macos_route.py"))["QUALIFIED_ROUTE"].__name__ == \
            "ExtraFieldsPoster"
    assert seeds(tmp_path, "exact") == (REPO, None, "qualified")


def test_pixel_evidence_dates_the_frame_before_the_effect(tmp_path):
    class Witness:
        def __init__(self, frames):
            self.frames = frames

        def before(self, ns):
            older = [f for f in self.frames if f["display_ns"] < ns]
            return older[-1] if older else None

        def after(self, ns):
            return next((f for f in self.frames if f["display_ns"] >= ns), None)

        def crimson(self, frame, rect, exclude=()):
            return frame["crimson"]

        def png(self, frame):
            return b"png-%d" % frame["display_ns"]

        def between(self, start, end):
            return [f for f in self.frames if start <= f["display_ns"] < end]

    marker = {"bounds": [10, 10, 100, 60]}
    frames = [{"display_ns": 100, "crimson": 0}, {"display_ns": 200, "crimson": 90}, {"display_ns": 300, "crimson": 95}]
    shown = pixel_evidence(Witness(frames), marker, 250, 50, tmp_path / "step.png")
    assert shown["pixel_before_effect"] is True and shown["before_display_ns"] == 200 and shown["after_display_ns"] == 300
    assert shown["rect"] == "listed" and shown["crimson_max_in_call"] == 90
    late = pixel_evidence(Witness(frames), marker, 150, 50, tmp_path / "late.png")
    assert late["pixel_before_effect"] is False and late["crimson_before"] == 0, "arrived after the effect"
    polled = pixel_evidence(Witness(frames), marker, 250, 50, tmp_path / "polled.png", slack_ns=100)
    assert polled["pixel_before_effect"] is False, "a polled effect date moves the bound earlier"
    assert pixel_evidence(None, marker, 250, 50, tmp_path / "none.png")["pixel_before_effect"] is None
    assert pixel_evidence(Witness(frames), {}, 250, 50, tmp_path / "x.png")["pixel_before_effect"] is False
    # Unlisted: never a pass, but its planned frame is read, so drawn-and-unlisted differs from never drawn.
    drawn = pixel_evidence(Witness(frames), {"ids": []}, 250, 50, tmp_path / "drawn.png", planned=(10, 10, 100, 60))
    assert drawn["pixel_before_effect"] is False and drawn["reason"] == "no listed marker frame"
    assert drawn["rect"] == "planned" and drawn["crimson_before"] == 90 and drawn["crimson_max_in_call"] == 90
    blank = [{"display_ns": 100, "crimson": 0}, {"display_ns": 200, "crimson": 0}]
    absent = pixel_evidence(Witness(blank), {}, 250, 50, tmp_path / "absent.png", planned=(10, 10, 100, 60))
    assert absent["pixel_before_effect"] is False and absent["crimson_max_in_call"] == 0


# The owner's built-in display (main, 1728 x 1117 points) and a 1920 x 1080 one, as connected on 10 December 2026.
MAIN = (0, 0, 1728, 1117)
RETRY3_WINDOW = (60, 78, 490, 344)  # the target window of the run that did start its witness


def _inside(rect, bounds):
    return (bounds[0] <= rect[0] and bounds[1] <= rect[1] and rect[0] + rect[2] <= bounds[0] + bounds[2]
            and rect[1] + rect[3] <= bounds[1] + bounds[3])


def _witness_region(window):
    x, y, w, h = window
    return (x - 24, y - 24, w + 160, h + 48)


def test_the_witness_captures_a_main_display_window_where_it_did_before():
    source = witness_source(_witness_region(RETRY3_WINDOW), RETRY3_WINDOW, {1: MAIN, 2: (1728, 0, 1920, 1080)})
    assert source["display"] == 1 and source["source_rect"] == [36, 54, 650, 392] and not source["clipped"]
    assert source["region"] == source["source_rect"], "on the main display global and local coincide"


@pytest.mark.parametrize("external", [(1728, 0, 1920, 1080), (-1920, 0, 1920, 1080), (0, -1080, 1920, 1080),
                                      (-96, 1117, 1920, 1080)])
def test_a_window_on_the_other_display_is_captured_there_in_its_own_coordinates(external):
    """The receiver puts its window at (60, 45 below the menu bar) of the display the owner works on. Opened on the
    other display, the old witness asked the main display for a rectangle outside it: ScreenCaptureKit's -3812."""
    window = (external[0] + 60, external[1] + 25 + 45, 490, 344)
    region = _witness_region(window)
    assert not _inside(region, MAIN), "the third run's request: a source rectangle off the captured display"
    source = witness_source(region, window, {1: MAIN, 2: external})
    assert source["display"] == 2 and source["display_bounds"] == list(external)
    assert source["source_rect"] == [36, 46, 650, 392] and _inside(source["source_rect"], (0, 0, *external[2:]))
    assert source["region"] == [external[0] + 36, external[1] + 46, 650, 392]


def test_a_region_past_its_display_edge_is_clipped_and_one_that_cannot_hold_the_window_is_refused():
    near_edge = (1728 - 520, 600, 490, 344)
    source = witness_source(_witness_region(near_edge), near_edge, {1: MAIN})
    assert source["clipped"] and _inside(source["source_rect"], MAIN) and source["region"][2] == 520 + 24
    straddling = (1728 - 300, 100, 490, 344)
    refused = witness_source(_witness_region(straddling), straddling, {1: MAIN, 2: (1728, 0, 1920, 1080)})
    assert refused["refused"] == "the window is not wholly on one display" and refused["display"] == 1
    lost = (5000, 5000, 490, 344)
    assert witness_source(_witness_region(lost), lost, {1: MAIN})["refused"] == "the window's centre lies on no display"


# The first visible block of 10 December: the receiver's placement code aimed window B at (60, 78) of the main display;
# its one listed look was (-1732, 78), and the witness refused before any input. The cause is not proven (see
# ``window_rest``).
EXTERNAL = (1728, 0, 1920, 1080)
BLOCK1_LISTED = [-1732, 78, 490, 344]
BLOCK1_PLACED = [60, 78, 490, 344]


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _settle(sequence, ready=None, seconds=3.0):
    looks, clock = iter(sequence), _Clock()
    last = {}

    def look():
        last["value"] = next(looks, last.get("value"))
        return {7: last["value"]}

    return settle_windows([7], ready=ready, seconds=seconds, look=look, displays=lambda: {1: MAIN, 4: EXTERNAL},
                          clock=clock, sleep=clock.sleep)


def test_block1_listed_bounds_lie_on_no_display_while_the_placed_ones_are_captured_where_they_were_before():
    assert witness_source(_witness_region(BLOCK1_LISTED), BLOCK1_LISTED, {1: MAIN, 4: EXTERNAL})["refused"] == \
        "the window's centre lies on no display"
    assert witness_source(_witness_region(BLOCK1_PLACED), BLOCK1_PLACED, {1: MAIN, 4: EXTERNAL})["source_rect"] == \
        [36, 54, 650, 392]
    assert BLOCK1_PLACED[0] - BLOCK1_LISTED[0] == MAIN[2] + 64, "the observed shift: the display's width and 64 points"


def test_a_window_sliding_in_with_its_space_is_aimed_at_only_where_it_comes_to_rest():
    sliding = [BLOCK1_LISTED, BLOCK1_LISTED, [-900, 78, 490, 344], [-120, 78, 490, 344], BLOCK1_PLACED, BLOCK1_PLACED]
    rest = _settle(sliding)
    assert rest["settled"] == {7: BLOCK1_PLACED} and "refused" not in rest
    assert [look["bounds"][7] for look in rest["looks"]] == [BLOCK1_LISTED, [-900, 78, 490, 344],
                                                             [-120, 78, 490, 344], BLOCK1_PLACED]
    assert rest["waited_ms"] == 500 and rest["displays"] == {1: list(MAIN), 4: list(EXTERNAL)}


def test_a_window_left_on_a_hidden_space_is_refused_before_capture_with_the_receivers_own_report():
    ready = {7: {"window": 7, "frame": BLOCK1_PLACED, "on_active_space": False, "display": 1}}
    rest = _settle([BLOCK1_LISTED], ready=ready)
    assert "settled" not in rest and rest["refused"].startswith("window 7 is not wholly on one display after 3 s")
    assert "one possible cause" in rest["refused"] and "no input is sent" in rest["refused"]
    assert rest["looks"] == [{"ms": 0, "bounds": {7: BLOCK1_LISTED}}] and rest["waited_ms"] >= 3000
    assert rest["receiver"] == {7: {"frame": BLOCK1_PLACED, "on_active_space": False, "display": 1}}


@pytest.mark.parametrize("looks, reason", [
    ([{7: BLOCK1_PLACED}], "one look"),
    ([{7: [52, 78, 490, 344]}, {7: BLOCK1_PLACED}], "window 7 is moving"),
    ([{7: BLOCK1_PLACED}, {7: None}], "window 7 is not listed"),
    ([{7: [1500, 78, 490, 344]}, {7: [1500, 78, 490, 344]}], "window 7 is not wholly on one display"),
])
def test_a_window_is_at_rest_only_when_listed_still_and_wholly_on_one_display(looks, reason):
    assert window_rest(looks, {1: MAIN, 4: EXTERNAL}) == {"waiting": reason}
    still = window_rest([{7: [1800, 78, 490, 344]}, {7: [1800, 78, 490, 344]}], {1: MAIN, 4: EXTERNAL})
    assert still == {"settled": {7: [1800, 78, 490, 344]}}, "a window resting on the other display is at rest"


def test_a_witness_that_cannot_start_reports_where_it_was_aimed(monkeypatch):
    """The stream object gets the display-local rectangle, and a framework refusal keeps the geometry in ``facts``."""
    from types import SimpleNamespace

    module = sys.modules[__name__]
    asked = {}

    class Display:
        def __init__(self, number):
            self.number = number

        def displayID(self):
            return self.number

    content = SimpleNamespace(displays=lambda: [Display(1), Display(2)])

    class Config:
        def setSourceRect_(self, rect):
            asked["source_rect"] = rect

        def __getattr__(self, _name):
            return lambda *_a: None

    class Filter:
        def alloc(self):
            return self

        def initWithDisplay_excludingWindows_(self, display, _excluded):
            asked["display"] = display.displayID()
            return self

    class Bridge:
        classes = {"SCContentFilter": Filter()}
        quartz = None
        pump = staticmethod(lambda _s: None)

        def load(self):
            return ""

        def shareable_content(self, handler):
            handler(content, None)

        def stream_configuration(self, w, h):
            asked["size"] = (w, h)
            return Config(), {}

        def stream(self, _filter, _config, _store):
            return object(), object()

        def add_output(self, _stream, _sink):
            return ""

        def start(self, _stream, done):
            done("Error Domain=com.apple.ScreenCaptureKit.SCStreamErrorDomain Code=-3812")

        def host_now(self):
            return 0.0

    def await_handler(start, _deadline, pump):
        box = []
        start(lambda value, error: box.append((value, error)))
        return (True, *box[0])

    stream = SimpleNamespace(capture=SimpleNamespace(await_handler=await_handler), StreamBridge=Bridge,
                             FrameStore=type("FrameStore", (), {"__init__": lambda self, _clock: None}))
    monkeypatch.setattr(module, "load_stream_module", lambda: stream)
    monkeypatch.setattr(module, "display_bounds", lambda _content: {1: MAIN, 2: (1728, 0, 1920, 1080)})
    quartz = SimpleNamespace(CGMainDisplayID=lambda: 1)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    window = (1728 + 60, 70, 490, 344)
    witness = PixelWitness(_witness_region(window), window=window)
    with pytest.raises(AssertionError, match="did not start"):
        witness.__enter__()
    assert asked == {"display": 2, "size": (650, 392), "source_rect": ((36, 46), (650, 392))}
    assert witness.facts["display"] == 2 and witness.facts["main_display"] == 1
    assert witness.facts["requested_region"] == [1764, 46, 650, 392] and "-3812" in witness.facts["start_error"]


def test_runs_sharing_one_announced_interval_end_inside_it():
    from tests import _run_window_input_receiver as runner

    ends = 2_000_000_000.0
    assert runner.budget_s("demo") == 240 and runner.budget_s("candidate", ends, now=ends - 300) == 150
    assert runner.budget_s("demo", ends, now=ends - 200) == 200 - runner.TEARDOWN_S
    assert runner.budget_s("exact", ends, now=ends - runner.TEARDOWN_S) < 1
    now, ran = ends - 300, []
    for mode in ("candidate", "exact", "demo"):  # each starts when the one before has used all it may
        budget = runner.budget_s(mode, ends, now=now)
        if budget < 1:
            break
        ran.append(mode)
        now += budget + runner.TEARDOWN_S
        assert now <= ends
    assert ran == ["candidate", "exact"], "the third run would not fit: it is refused, not cut short"


@pytest.mark.parametrize("mode,left,record,refusal", [
    ("candidate", 20, 0, "too little time left"),
    ("demo", 70, 60, "--record-seconds must be shorter"),
])
def test_a_run_that_cannot_fit_its_interval_is_refused_before_anything_opens(tmp_path, monkeypatch, capsys, mode,
                                                                              left, record, refusal):
    from types import SimpleNamespace

    from tests import _run_window_input_receiver as runner

    armed = []  # the runner's alarm boundary, recorded rather than read from ITIMER_REAL (which Windows lacks)
    monkeypatch.setattr(runner, "signal", SimpleNamespace(SIGALRM=object(), signal=lambda *call: armed.append(call),
                                                          alarm=lambda *call: armed.append(call)))
    receiver = tmp_path / "receiver"
    receiver.write_text("#!/bin/sh\nexit 3\n")
    receiver.chmod(0o755)
    for name in ("OB_WINDOW_INPUT_RECEIVER", "OB_WINDOW_INPUT_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["runner", "--consented-owned-windows", "--owner-warning-ref", "ref", "--mode", mode,
                                      "--receiver", str(receiver), "--report", str(tmp_path / "r.jsonl"),
                                      "--record-seconds", str(record), "--ends-at", str(time.time() + left)])
    with pytest.raises(SystemExit) as stopped:
        runner.main()
    assert stopped.value.code == 2 and refusal in capsys.readouterr().err
    assert "OB_WINDOW_INPUT_MODE" not in os.environ and armed == [], "no budget alarm or handler was set"
    assert not (tmp_path / "r.jsonl").exists() and not (tmp_path / "r.frames").exists()


@pytest.mark.parametrize("ending", ["budget_in_the_demo", "budget_while_waiting", "demo_failed"])
def test_the_recording_ends_with_a_run_whose_budget_ran_out(tmp_path, monkeypatch, ending):
    from types import SimpleNamespace

    calls = []

    class Recorder:
        returncode = None

        def __init__(self, argv, **_options):
            self.argv = argv

        def communicate(self, timeout):
            calls.append("communicate")
            if ending == "budget_while_waiting" and "terminate" not in calls:
                raise TimeoutError("native receiver budget expired")  # the alarm, during the wait
            self.returncode = -15 if "terminate" in calls else 0
            return "", ""

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout):
            self.returncode = -15
            return self.returncode

    monkeypatch.setattr(sys.modules[__name__], "subprocess", SimpleNamespace(
        Popen=Recorder, PIPE=subprocess.PIPE, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(sys.modules[__name__], "uptime_ns", lambda: 1_000)  # CLOCK_UPTIME_RAW is macOS-only
    facts = {}
    raised = AssertionError if ending == "demo_failed" else TimeoutError
    with pytest.raises(raised):
        with screen_recording((0, 0, 10, 10), tmp_path / "demo.mov", 45, facts):
            if ending != "budget_while_waiting":
                raise raised("native receiver budget expired" if raised is TimeoutError else "demo incomplete")
    expected = {"budget_in_the_demo": ["terminate", "communicate"],
                "budget_while_waiting": ["communicate", "terminate"],
                "demo_failed": ["communicate"]}[ending]
    assert calls == expected, "a failed demo keeps its whole recording; a spent budget stops it at once"
    assert facts["started_ns"] == 1_000


def test_owner_typing_counts_only_with_owner_keys_inside_the_call():
    shown = {"ok": True, "pointer": {"status": "shown"}}
    common = {"receipt": shown, "effect": {"uptime_ns": 150}, "listed": {"placed": True},
              "pixels": {"pixel_before_effect": True}, "state": {"key": True, "active": True, "text_responder": True},
              "t_log": [], "typed": {"exact": None}, "pointer_during": {"unchanged": True, "samples": 9},
              "started": 100, "returned": 200}

    def step(a_log, mode="owner", **changes):
        return demo_verdict("button_act", mode, **{**common, "a_log": a_log, **changes})

    idle = step([])
    assert idle["pointer_and_action_passed"] and idle["a_kept_focus"] and idle["hardware_pointer_unchanged"]
    assert idle["typing"] == {"kind": "owner", "keys": 0, "keys_during_call": 0, "proved": False,
                              "unverified": "no keys reached window A during this call"} and not idle["passed"]
    outside = step([{"event": "owner_key", "uptime_ns": 50}, {"event": "owner_key", "uptime_ns": 250}])
    assert outside["typing"]["unverified"] == "no keys reached window A during this call" and not outside["passed"]
    typed = step([{"event": "owner_key", "uptime_ns": 50}, {"event": "owner_key", "uptime_ns": 160}])
    assert typed["typing"]["proved"] and typed["typing"]["keys_during_call"] == 1 and typed["passed"]
    stolen = step([{"event": "owner_key", "uptime_ns": 160}], t_log=[{"event": "key_at_target"}])
    assert stolen["typing"]["proved"] and not stolen["a_kept_focus"] and not stolen["passed"]
    canary = [{"event": "key", "uptime_ns": t} for t in [90] + [150] * (COUNT - 2) + [210]]
    assert step(canary, "synthetic", typed={"exact": True})["passed"]
    unspanned = step(canary[1:], "synthetic", typed={"exact": True})
    assert not unspanned["passed"] and unspanned["typing"]["unverified"] == "typing did not span this call"
    outside_halves = [{"event": "key", "uptime_ns": 90}] * (COUNT // 2) + [
        {"event": "key", "uptime_ns": 210}] * (COUNT - COUNT // 2)
    split = step(outside_halves, "synthetic", typed={"exact": True})
    assert split["typing"]["spanned_call"] is True and split["typing"]["keys_during_call"] == 0
    assert split["typing"]["unverified"] == "no keys reached window A during this call"
    assert not split["typing"]["proved"] and not split["passed"], "synthetic canary needs >=1 key inside the call"
    bad_exact = step(canary, "synthetic", typed={"exact": False})
    assert not bad_exact["passed"] and bad_exact["typing"]["unverified"] == "canary text or count did not match"
    short = step([{"event": "key", "uptime_ns": t} for t in (90, 150, 210)], "synthetic", typed={"exact": True})
    assert not short["passed"] and short["typing"]["unverified"] == "canary text or count did not match"
    one_inside = ([{"event": "key", "uptime_ns": 90}] * (COUNT // 2) + [{"event": "key", "uptime_ns": 150}]
                  + [{"event": "key", "uptime_ns": 210}] * (COUNT - COUNT // 2 - 1))
    assert step(one_inside, "synthetic", typed={"exact": True})["passed"]
    summary = demo_summary([typed, typed, idle], "owner", True)
    assert summary["pointer_and_actions_passed"] and summary["a_kept_focus_and_pointer"]
    assert summary["owner_typing_demonstrated"] is False and summary["demo_passed"] is False
    assert demo_summary([typed] * 3, "owner", True)["demo_passed"] is True
    assert demo_summary([typed] * 3, "owner", False)["demo_passed"] is False, "the marker must go at release"
    assert demo_summary([typed] * 2, "owner", True)["demo_passed"] is False, "the custom view step is required"


def test_a_covered_pointer_passes_only_where_its_placement_and_the_pixels_before_the_effect_show_it():
    canary = [{"event": "key", "uptime_ns": t} for t in [90] + [150] * (COUNT - 2) + [210]]
    common = {"effect": {"uptime_ns": 150}, "listed": {"placed": True, "covered_by": [3]},
              "pixels": {"pixel_before_effect": True}, "state": {"key": True, "active": True, "text_responder": True},
              "t_log": [], "a_log": canary, "typed": {"exact": True}, "pointer_during": {"unchanged": True, "samples": 9},
              "started": 100, "returned": 200}

    def step(pointer, **changes):
        return demo_verdict("button_act", "synthetic", **{**common, "receipt": {"ok": True, "pointer": pointer},
                                                          **changes})

    for status in ("shown", "covered"):
        seen = step({"status": status, "evidence": "window_list"})
        assert seen["pointer_receipt"] == status and seen["pointer_and_action_passed"] and seen["passed"]
        for pixels in ({"pixel_before_effect": False}, {"pixel_before_effect": None, "reason": "no pixel witness"}, {}):
            assert not step({"status": status}, pixels=pixels)["passed"], "pixels before the effect must show it"
        assert not step({"status": status}, listed={"ids": [17], "placed": False})["passed"], "the list must place it"
    assert demo_summary([step({"status": "covered"})] * 3, "synthetic", True)["demo_passed"] is True
    for pointer in ({"status": "hidden", "reason": "occluded", "by": 3}, {"status": "unavailable"}, None):
        lost = step(pointer)
        assert not lost["pointer_and_action_passed"] and not lost["passed"], "placement and pixels never revive it"


@pytest.mark.parametrize("mode,times,expected_key,expected", [
    ("route", [90] * (COUNT // 2) + [210] * (COUNT - COUNT // 2), "route_pass", False),
    ("route", [90] * (COUNT // 2) + [150] + [210] * (COUNT - COUNT // 2 - 1), "route_pass", True),
    ("refusal", [90] * (COUNT // 2) + [210] * (COUNT - COUNT // 2), "refusal_pass", True),
])
def test_probe_arm_route_pass_requires_canary_key_during_call_while_refusal_does_not(
        tmp_path, monkeypatch, mode, times, expected_key, expected):
    from types import SimpleNamespace

    target_id, decoy_id, expect_refusal = 101, 202, mode == "refusal"
    bounds = {"X": 100.0, "Y": 100.0, "Width": 200.0, "Height": 100.0}
    g_at, l_at = (200.0, 150.0), (100.0, 50.0)
    pos = {"window": target_id, "global": g_at, "local": l_at}
    t_events = [] if expect_refusal else [
        {"event": "queued_mouse", "phase": "down", **pos}, {"event": "queued_mouse", "phase": "up", **pos},
        {"event": "window_mouse", "phase": "down", **pos}, {"event": "effect", "window": target_id, "button": 1, "uptime_ns": 150},
    ]
    d_events = [{"event": "key", "window": decoy_id, "uptime_ns": t} for t in times]
    t_log, d_log = [], []
    state = {"window": decoy_id, "key": True, "text_responder": True, "active": True}

    def fake(ready, log, send=lambda _c: None):
        return SimpleNamespace(ready=ready, rows=lambda: list(log), send=send,
                               wait=lambda ev, *_a, **_kw: {"typed": {"exact": True}, "state": state}.get(ev, {"event": ev}))

    target = fake({"window": target_id, "marks": [None, {"global": g_at, "local": l_at}]}, t_log)
    decoy = fake({"window": decoy_id}, d_log, lambda cmd: (d_log.extend(d_events), t_log.extend(t_events)) if cmd.startswith("type ") else None)
    frame_reply = {"png": b"fake", "seq": 1, "stream_reported": {"scale_factor": 2},
                   "click_content_rect": [0, 0, 200, 100], "click_frame": "f" * 32}
    click_reply = ({"ok": False, "reason": "target_owns_keyboard", "dispatch": "not_sent"} if expect_refusal
                   else {"ok": True, "dispatch": "dispatched_unverified", "pointer": {"status": "covered"}})

    def invoke(name, _args, **_kw):
        return None, (frame_reply if name == "frame" else click_reply)

    ticks = iter([100, 200])
    for attr, val in (("foreground", lambda *a: {target_id: {"kCGWindowBounds": bounds}, decoy_id: {"kCGWindowBounds": bounds}}),
                      ("point_from_png", lambda _p: ((200, 100), [(0, 0), (100, 50), (0, 0)])),
                      ("sample_pointer", lambda: contextlib.nullcontext({"samples": 5, "unchanged": True})),
                      ("uptime_ns", lambda: next(ticks)), ("probe_cursor", lambda *a: True)):
        monkeypatch.setattr(sys.modules[__name__], attr, val)

    evidence = {}
    probe_arm(invoke, SimpleNamespace(pid=999), target, decoy, decoy_id, 1, tmp_path / "arm.png", evidence,
              stress=False, cursor=None, expect_refusal=expect_refusal)
    assert evidence["spanned_dispatch"] is True
    assert evidence["keys_during_call"] == sum(100 <= t <= 200 for t in times)
    assert evidence[expected_key] is expected


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS bundled skill manifest")
def test_probe_install_resolves_click_without_opening_a_window(tmp_path, monkeypatch, record_property):
    from ouroboros import mcp_task_session
    from ouroboros.skill_loader import compute_content_hash

    pytest.importorskip("objc")
    seed, _, _ = seeds(tmp_path, "exact")
    drive = tmp_path / "data"
    with connected_skill(drive, seed, {}, monkeypatch, record_property) as (_, entry):
        assert compute_content_hash(entry.parent) == compute_content_hash(seed / "skills" / SKILL)
        registry, _, _ = _registry(drive, monkeypatch)
        registry._ctx.repo_dir = REPO
        registry._ctx.task_metadata = {"work_kind": "owner"}
        try:
            with owner(registry):
                _, click = task_call(registry, drive, "click", {"click_frame": "0" * 32, "x": 0, "y": 0})
                assert click.get("reason") == "input_disabled" and click.get("dispatch") == "not_sent"
                _, act = task_call(registry, drive, "act", {"do": "press", "select": {"role": "Button"}})
                assert act.get("reason") == "input_disabled" and act.get("dispatched") is False
                _, program = task_call(registry, drive, 'computer_execute', {'session_id': 'unbound', 'steps': [
                    {'op': 'read', 'select': {'identifier': 'notes'}}]})
                assert program['reason'] == 'session_mismatch'
                _, tree = task_call(registry, drive, 'window_tree', {'session_id': 'unbound'})
                assert tree['reason'] == 'session_mismatch'
                _, frame = task_call(registry, drive, "frame", {})
                assert frame.get("reason") == "no_session" and "png" not in frame
                server = capture_server(os.getpid(), entry)
        finally:
            mcp_task_session.close_context_sessions(registry._ctx, reason="offline receiver-probe validation")
        wait_for(server.gone, seconds=5)


@contextlib.contextmanager
def owned_session(tmp_path, monkeypatch, record_property, mode, record, stack):
    """Install the selected payload, connect it and open one owner task; yields (invoke, entry, payload)."""
    import Quartz

    from ouroboros import mcp_task_session
    from ouroboros.skill_loader import compute_content_hash

    seed, control, selection = seeds(tmp_path, mode)
    payload = seed / "skills" / SKILL
    content_hash = compute_content_hash(payload)
    ready = {"screen_recording": bool(Quartz.CGPreflightScreenCaptureAccess()),
             "post_events": bool(Quartz.CGPreflightPostEventAccess()), "desktop": desktop_available()}
    import objc

    record(preflight=ready, mode=mode, macos=platform.mac_ver()[0], machine=platform.machine(),
           python=sys.version, interpreter=sys.executable, pyobjc=objc.__version__,
           clock="CLOCK_UPTIME_RAW nanoseconds (both processes)",
           owner_warning_ref=os.environ["OB_WINDOW_INPUT_WARNING_REF"],
           receiver_sha256=hashlib.sha256(pathlib.Path(os.environ["OB_WINDOW_INPUT_RECEIVER"]).read_bytes()).hexdigest(),
           route_selection=selection,
           route_sha256=hashlib.sha256((payload / "macos_route.py").read_bytes()).hexdigest(),
           cursor_sha256=hashlib.sha256((payload / "macos_cursor.py").read_bytes()).hexdigest(),
           payload_content_hash=content_hash)
    assert all(ready.values()), "existing grants and a WindowServer desktop are required"
    drive = tmp_path / "data"
    _, entry = stack.enter_context(connected_skill(drive, seed, {}, monkeypatch, record_property))
    assert compute_content_hash(entry.parent) == content_hash
    record(installed_content_hash=content_hash)
    registry, _, _ = _registry(drive, monkeypatch)
    registry._ctx.repo_dir = REPO
    registry._ctx.task_metadata = {"work_kind": "owner"}
    stack.enter_context(owner(registry))

    def close():
        mcp_task_session.close_context_sessions(registry._ctx, reason="owned receiver probe ended")

    stack.callback(close)

    def invoke(name, args, *, want=None):
        row, facts = task_call(registry, drive, name, args)
        if want is not None and (facts.get("window_input") != want or not facts.get("png")):
            record(frame_unmapped={k: v for k, v in facts.items() if k != "png"})
            raise AssertionError("the stream did not produce an input-bound PNG")
        return row, facts

    yield invoke, entry, payload, control, close


def _report(output):
    frames = output.with_suffix(".frames")
    frames.mkdir()
    return frames


@pytest.mark.skipif("OB_WINDOW_INPUT_RECEIVER" not in os.environ or os.environ.get("OB_WINDOW_INPUT_MODE") == "demo",
                    reason="requires the announced owned-window interval")
def test_owned_receiver_matrix(tmp_path, monkeypatch, record_property):
    mode = os.environ["OB_WINDOW_INPUT_MODE"]
    binary = pathlib.Path(os.environ["OB_WINDOW_INPUT_RECEIVER"])
    output = pathlib.Path(os.environ["OB_WINDOW_INPUT_REPORT"])
    frames = _report(output)
    with output.open("x", encoding="utf-8") as report, contextlib.ExitStack() as stack:
        def record(**facts):
            print(json.dumps(facts, default=str), file=report, flush=True)

        invoke, entry, payload, control, close = stack.enter_context(
            owned_session(tmp_path, monkeypatch, record_property, mode, record, stack))
        cursor = payload_cursor(payload)
        target = Receiver(stack, binary, "target", tmp_path)
        separate = Receiver(stack, binary, "decoy", tmp_path)
        decoy, decoy_id = separate, separate.ready["window"]
        selection = {"app": f"pid:{target.child.pid}", "window": target.ready["window"], "input": True}
        arms = ARMS if mode == "discover" else ("production",)
        witness = None
        if mode != "discover":
            target_id = target.ready["window"]
            rest = settle_windows([target_id], ready={target_id: target.ready})
            record(window_rest=rest)
            assert "settled" in rest, f"the target window is not shown on a display: {rest}"
            x, y, w, h = rest["settled"][target_id]
            witness = PixelWitness((x - 24, y - 24, w + 160, h + 48), window=(x, y, w, h))
            try:
                stack.enter_context(witness)
            finally:  # a witness that did not start still reports where it was aimed
                record(pixel_witness=witness.facts)
        route_passes, cursor_passes, refusals = [], [], []
        begun_arms, release_failures = [], []
        phase = "setup"

        def begin(arm):
            if control is not None:
                control.write_text(arm + "\n")
            return invoke("begin", selection)[1]

        def release():
            released = invoke("release", {})[1]
            if not released.get("ok"):
                release_failures.append(released)
                record(release_failed=released, phase=phase)

        def run_arm(arm, button, *, expect_refusal=False):
            evidence = {"route_pass": None, "cursor_pass": None}
            server = None
            try:
                begun = begin(arm)
                evidence["begin"] = begun
                if not begun.get("ok") or begun.get("click") != "ready":
                    evidence["inconclusive"] = "input session did not begin with click ready"
                    return evidence
                begun_arms.append(arm)
                try:
                    server = capture_server(os.getpid(), entry)
                    path = frames / f"{phase}-{arm}-{button}-repaint.png"
                    probe_arm(invoke, server, target, decoy, decoy_id, button, path, evidence,
                              stress=mode == "discover", cursor=cursor, witness=witness, expect_refusal=expect_refusal)
                finally:
                    release()
                    if server is not None:
                        time.sleep(0.25)  # one tracking look
                        gone = not marker_witness(server.pid, target.ready["window"], (0, 0), cursor)["ids"]
                        evidence["marker_gone_after_release"] = gone
                        if evidence.get("cursor_pass") is not None:
                            evidence["cursor_pass"] = bool(evidence["cursor_pass"] and gone)
            except (AssertionError, KeyError, OSError) as exc:
                evidence["inconclusive"] = f"{type(exc).__name__}: {exc}"
            finally:
                record(phase=phase, arm=arm, **evidence)
            return evidence

        phase = "cross_pid"
        for arm in arms:
            evidence = run_arm(arm, 1)
            if evidence["route_pass"] is True:
                route_passes.append(arm)
            if evidence["cursor_pass"] is True:
                cursor_passes.append(arm)
        candidate = next(iter(route_passes), None)
        phase = "cross_pid_calibration"
        calibration = [run_arm(candidate, index) for index in (0, 2)] if candidate is not None else []
        if not calibration:
            record(phase=phase, skipped="no arm passed routing across processes")

        phase = "same_pid"
        try:
            separate.stop()
            offset = len(target.rows())
            target.send("same")
            decoy, decoy_id = target, target.wait("ready", offset)["window"]
            for arm in arms:
                if run_arm(arm, 1, expect_refusal=True).get("refusal_pass") is True:
                    refusals.append(arm)
        except (AssertionError, KeyError, OSError) as exc:
            record(phase=phase, inconclusive=f"same-process decoy setup: {exc}")
        qualified = candidate if candidate in refusals else None
        record(route_passes=route_passes, cursor_passes=cursor_passes, same_pid_refusals=refusals,
               candidate_route=qualified)

        phase = "stale_geometry_and_eof"
        stale_refused = False
        server = None
        try:
            server = capture_server(os.getpid(), entry)
            check_arm = qualified or next(iter(begun_arms), None)
            # Another process takes the front, so the refusal tested is the geometry's, not target_owns_keyboard.
            Receiver(stack, binary, "typist", tmp_path)
            if check_arm is None:
                record(phase=phase, stale_geometry_inconclusive="no input session started")
            elif begin(check_arm).get("ok"):
                _, before_move = invoke("frame", {"wait_ms": 1800}, want="ready")
                target_id = target.ready["window"]
                before_bounds = window_order({target_id})[1][target_id]["kCGWindowBounds"]
                offset = len(target.rows())
                target.send("move")
                target.wait("moved", offset)

                def moved():
                    _, windows = window_order({target_id})
                    return target_id in windows and windows[target_id]["kCGWindowBounds"] != before_bounds

                wait_for(moved, seconds=1)
                _, refused = invoke("click", {"click_frame": before_move["click_frame"], "x": 100, "y": 80})
                stale_refused = refused.get("dispatch") == "not_sent" and refused.get("reason") == "stale_click_frame"
                record(stale_geometry=refused, stale_refused=stale_refused)
            else:
                record(phase=phase, stale_geometry_inconclusive="input session could not re-open")
        except (AssertionError, KeyError, OSError) as exc:
            record(phase=phase, stale_geometry_inconclusive=f"{type(exc).__name__}: {exc}")
        finally:
            close()
            marker_gone = False
            if server is not None:
                wait_for(server.gone, seconds=5)
                marker_gone = not marker_witness(server.pid, target.ready["window"], (0, 0), cursor)["ids"]
            record(task_transport_closed=True, server_gone=server is not None, marker_gone=marker_gone)

        route_ok = qualified is not None and all(row["route_pass"] is True for row in calibration)
        cursor_ok = (qualified is not None and qualified in cursor_passes
                     and all(row["cursor_pass"] is True for row in calibration))
        record(route_qualified=route_ok, cursor_qualified=cursor_ok, stale_refused=stale_refused,
               marker_gone=marker_gone, releases_ok=not release_failures, route_selection_note=(
                   "a candidate payload never qualifies the repository: set QUALIFIED_ROUTE there and run exact"
                   if mode == "candidate" else ""))
        assert route_ok and cursor_ok and stale_refused and marker_gone and not release_failures, (
            "qualification incomplete; see the report")


# --- the owner demo --------------------------------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("OB_WINDOW_INPUT_MODE") != "demo", reason="requires the announced owner demo interval")
def test_owned_demo(tmp_path, monkeypatch, record_property):
    """D1: window A (another process) keeps the keyboard and its typing while the pointer glides to an ordinary
    NSButton (act press), an NSTextField (act set_value) and a custom view without Accessibility (routed click) in
    window B; each effect is dated, and the newest display frame before it must show the pointer."""
    binary = pathlib.Path(os.environ["OB_WINDOW_INPUT_RECEIVER"])
    output = pathlib.Path(os.environ["OB_WINDOW_INPUT_REPORT"])
    typist_mode = os.environ.get("OB_WINDOW_INPUT_TYPIST", "synthetic")
    record_seconds = int(os.environ.get("OB_WINDOW_INPUT_RECORD_SECONDS", "0"))
    frames = _report(output)
    with output.open("x", encoding="utf-8") as report, contextlib.ExitStack() as stack:
        def record(**facts):
            print(json.dumps(facts, default=str), file=report, flush=True)

        invoke, entry, payload, _control, close = stack.enter_context(
            owned_session(tmp_path, monkeypatch, record_property, "demo", record, stack))
        import AppKit

        cursor = payload_cursor(payload)
        target = Receiver(stack, binary, "target", tmp_path)
        typist = Receiver(stack, binary, "typist", tmp_path)
        target_id, typist_id = target.ready["window"], typist.ready["window"]
        record(typist=typist_mode, demo_points=target.ready["demo"])

        def typist_state():
            offset = len(typist.rows())
            typist.send("state")
            return typist.wait("state", offset, timeout=0.6)

        def a_in_front():
            state = typist_state()
            return state if state["key"] and state["active"] and state["text_responder"] else None

        wait_for(a_in_front, seconds=3)
        rest = settle_windows([target_id, typist_id], ready={target_id: target.ready, typist_id: typist.ready})
        record(window_rest=rest)
        assert "settled" in rest, f"the demo windows are not shown on a display: {rest}"
        tb, ab = tuple(rest["settled"][target_id]), tuple(rest["settled"][typist_id])
        assert not _cross(tb, ab), "window A must stand beside window B"
        witness = PixelWitness((tb[0] - 24, tb[1] - 24, tb[2] + 160, tb[3] + 48), window=tb)
        try:
            stack.enter_context(witness)
        finally:  # a witness that did not start still reports where it was aimed
            record(pixel_witness=witness.facts)
        if record_seconds:
            left, top = min(tb[0], ab[0]) - 24, min(tb[1], ab[1]) - 24
            right, bottom = max(tb[0] + tb[2], ab[0] + ab[2]) + 24, max(tb[1] + tb[3], ab[1] + ab[3]) + 24
            recording: dict = {}
            stack.callback(lambda: record(recording=recording))  # runs after the recorder below has finished
            stack.enter_context(screen_recording((left, top, right - left, bottom - top), frames / "demo.mov",
                                                 record_seconds, recording))
        _, begun = invoke("begin", {"app": f"pid:{target.child.pid}", "window": target_id, "input": True})
        record(begin=begun)
        assert begun.get("ok") is True, "the input session did not begin"
        server = capture_server(os.getpid(), entry)
        results = []

        def step(name, call, event, where, expected, *, slack_ns=0):
            t_off, a_off = len(target.rows()), len(typist.rows())
            if typist_mode == "synthetic":
                typist.send(f"type {COUNT}")
                typist.wait("key", a_off, timeout=0.8)
            started = uptime_ns()
            with sample_pointer() as pointer_during:
                _, receipt = call()
                returned = uptime_ns()
                try:
                    effect = target.wait(event, t_off, timeout=2, where=where)
                except AssertionError:
                    effect = None
                point = expected(receipt)
                listed = marker_witness(server.pid, target_id, point, cursor) if point else {"ids": []}
                planned = cursor.layout(point, tb, cursor.label_width(AppKit))["frame"] if point else None
                pixels = (pixel_evidence(witness, listed, effect["uptime_ns"], started, frames / f"{name}.png",
                                         slack_ns=slack_ns, planned=planned) if effect else {"pixel_before_effect": False})
                typed = {"exact": None}
                if typist_mode == "synthetic":
                    try:
                        typed = typist.wait("typed", a_off, timeout=3.4)
                    except AssertionError:
                        typed = {"exact": False, "reason": "canary did not complete"}
            verdict = demo_verdict(name, typist_mode, receipt=receipt, effect=effect, listed=listed, pixels=pixels,
                                   state=typist_state(), t_log=target.rows()[t_off:], a_log=typist.rows()[a_off:],
                                   typed=typed, pointer_during=pointer_during, started=started, returned=returned)
            record(**verdict)
            results.append(verdict)
            return verdict

        def element_centre(receipt):
            element = receipt.get("element") or {}
            if all(isinstance(element.get(k), (int, float)) for k in ("x", "y", "w", "h")):
                return (element["x"] + element["w"] / 2, element["y"] + element["h"] / 2)
            return None

        step("button_act", lambda: invoke("act", {"do": "press", "select": {"identifier": "demo-button"}}),
             "effect", lambda r: r.get("button") == 10, element_centre)
        step("field_act", lambda: invoke("act", {"do": "set_value", "select": {"identifier": "demo-field"},
                                                  "text": DEMO_TEXT}),
             "field_changed", lambda r: r.get("is_demo_text"), element_centre, slack_ns=5_000_000)
        if begun.get("click") == "ready":
            _, frame = invoke("frame", {"wait_ms": 1800}, want="ready")
            png = frame.pop("png")
            retain_png(frames / "custom_view-model.png", png)
            px, py = violet_from_png(png)
            target_bounds = window_order({target_id})[1][target_id]["kCGWindowBounds"]
            global_at, _local = expected_point(frame["click_content_rect"], target_bounds, px, py)
            assert max(abs(a - b) for a, b in zip(global_at, target.ready["demo"]["surface"])) <= 4, \
                "PNG-to-global mismatch for the custom view"
            step("custom_view_click", lambda: invoke("click", {"click_frame": frame["click_frame"], "x": px, "y": py}),
                 "surface_click", lambda r: True, lambda receipt: global_at)
        else:
            record(step="custom_view_click", skipped=f"click is {begun.get('click')}: no routed click in this payload")
        released = invoke("release", {})[1]
        time.sleep(0.3)
        marker_gone = not marker_witness(server.pid, target_id, (0, 0), cursor)["ids"]
        close()
        wait_for(server.gone, seconds=5)
        summary = demo_summary(results, typist_mode, marker_gone)
        record(released=released, server_gone=True, **summary)
        assert summary["demo_passed"], "demo incomplete; see the report"


def demo_verdict(name, typist_mode, *, receipt, effect, listed, pixels, state, t_log, a_log, typed, pointer_during,
                 started, returned):
    """One demo step, its observations kept apart: the action, the pointer (receipt, window list, pixels), window A's
    focus and the owner's hardware pointer, and typing. Typing is proved only by keys that window A received
    during this very call: the synthetic canary's exact run spanning it, or with ``owner`` at least one of the
    owner's own keys between the call's start and its answer; otherwise it is ``unverified`` and the step fails.
    A ``covered`` receipt is geometry, not opacity (a drawn window above the marker crosses its frame): like ``shown``
    it passes only with the marker placed in the window list and crimson in the frame displayed before the effect."""
    stolen = [r for r in t_log if r["event"] == "key_at_target"]
    focus = [r for r in t_log + a_log if r["event"] in ("activated", "deactivated", "key_window")]
    if typist_mode == "synthetic":
        times = [r["uptime_ns"] for r in a_log if r["event"] == "key"]
        during = [t for t in times if started <= t <= returned]
        typing = {"kind": "synthetic_canary", "exact": typed.get("exact"), "keys": len(times),
                  "keys_during_call": len(during),
                  "spanned_call": bool(times and min(times) < started and max(times) > returned)}
        typing["proved"] = (typing["exact"] is True and typing["keys"] == COUNT
                            and typing["spanned_call"] and bool(during))
    else:
        times = [r["uptime_ns"] for r in a_log if r["event"] == "owner_key"]
        during = [t for t in times if started <= t <= returned]
        typing = {"kind": "owner", "keys": len(times), "keys_during_call": len(during), "proved": bool(during)}
    if not typing["proved"]:
        if not during:
            typing["unverified"] = "no keys reached window A during this call"
        elif typist_mode == "synthetic" and not typing["spanned_call"]:
            typing["unverified"] = "typing did not span this call"
        else:
            typing["unverified"] = "canary text or count did not match"
    verdict = {"step": name, "receipt": {k: v for k, v in receipt.items() if k != "png"}, "effect": effect,
               "call_ns": [started, returned], "marker": listed, "pixels": pixels, "typist_after": state,
               "canary": typed, "keys_at_target": len(stolen), "focus_changes": focus, "pointer_during": pointer_during,
               "typing": typing,
               "action_ok": bool(receipt.get("ok") and effect),
               "pointer_receipt": (receipt.get("pointer") or {}).get("status"),
               "pointer_placed": bool(listed.get("placed")),
               "pointer_before_effect": pixels.get("pixel_before_effect") is True,
               "a_kept_focus": bool(state.get("key") and state.get("active") and state.get("text_responder")
                                    and not stolen and not focus),
               "hardware_pointer_unchanged": bool(pointer_during.get("unchanged") and pointer_during.get("samples"))}
    verdict["pointer_and_action_passed"] = (verdict["action_ok"] and verdict["pointer_receipt"] in ("shown", "covered")
                                            and verdict["pointer_placed"] and verdict["pointer_before_effect"])
    verdict["passed"] = bool(verdict["pointer_and_action_passed"] and verdict["a_kept_focus"]
                             and verdict["hardware_pointer_unchanged"] and typing["proved"])
    return verdict


def demo_summary(results, typist_mode, marker_gone):
    """The run's aggregates, each named for what it shows; ``demo_passed`` needs all of them."""
    complete = len(results) == 3
    summary = {"steps": len(results), "marker_gone_after_release": marker_gone,
               "pointer_and_actions_passed": complete and all(r["pointer_and_action_passed"] for r in results),
               "a_kept_focus_and_pointer": complete and all(r["a_kept_focus"] and r["hardware_pointer_unchanged"]
                                                            for r in results),
               f"{typist_mode}_typing_demonstrated": complete and all(r["typing"]["proved"] for r in results)}
    summary["demo_passed"] = bool(complete and marker_gone and all(r["passed"] for r in results))
    return summary
