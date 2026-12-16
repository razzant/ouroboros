"""Image-bound routed left click for an explicitly input-enabled window stream, shown by the session's pointer.

One click: the served PNG's token and pixel, the window's live geometry, process birth and mapping epoch are
checked; the target must not be the frontmost application (``target_owns_keyboard``: a routed click there moves
its key window); the pointer glides to the point; immediately before the down the front, the geometry, the image
and cancellation are read once more, the pointer takes its press colour (committed without waiting) and
cancellation is read again; then down and up are posted and the press colour is released. The pointer's facts are
reported beside the dispatch and never change it, whatever the pointer raises; a cancellation during the glide
sends nothing.
"""

from __future__ import annotations

import math
import secrets
from typing import Any, Callable

APPROACH_BUDGET_S = 2.0  # the pointer may use at most half of it before a click
UNAVAILABLE = {
    "input_unqualified": "No receiver-qualified click route is selected for this payload; act through act or element_act.",
    "input_route_unavailable": "The click route could not be loaded on this macOS.",
    "input_events_denied": "This process cannot post input events.",
    "input_geometry_unavailable": "The held window's process or live geometry could not be confirmed at begin.",
}
FRONT_REFUSALS = {
    "target_owns_keyboard": ("The target application is in front and owns the keyboard: a routed click would move its "
                             "key window. Use act, or click once another application is in front."),
    "front_unknown": "Which application is in front could not be read, so the click was not sent.",
}


def pixel_rect(frame, bounds):
    """The SCK image content in encoded pixels, or None for an ambiguous mapping."""
    reported = frame["reported"]
    rect = reported.get("content_rect")
    factor = reported.get("scale_factor")
    scale = reported.get("content_scale")
    if rect is None or factor is None or scale is None or not all(
        math.isfinite(n) for n in (*rect, factor, scale)
    ) or not (factor > 0 and scale > 0):
        return None
    x, y, w, h = (v * factor for v in rect)
    # Attachment sizes can round at the output edge. Allow a pixel of rounding,
    # but never extend the admitted pixel domain outside the PNG.
    if not (x >= 0 and y >= 0 and w > 0 and h > 0
            and x + w <= frame["width"] + 1 and y + h <= frame["height"] + 1
            and abs(w - bounds[2] * factor * scale) <= 1
            and abs(h - bounds[3] * factor * scale) <= 1):
        return None
    return x, y, w, h


class WindowInput:
    def __init__(self, bridge, route, pointer: Callable[[], Any], ids, birth, content_size, store, clock,
                 front_pid: Callable[[], Any]):
        self.bridge, self.route, self.pointer = bridge, route, pointer
        self.window_id, self.pid = ids
        self.store, self.clock, self.front_pid = store, clock, front_pid
        self.birth = birth
        self.bounds = bridge.input_bounds(*ids)
        self.image = None
        self.problem = ""
        try:
            self.poster = route.qualified_poster(bridge.quartz)
        except Exception:  # noqa: BLE001 - a route this macOS cannot load leaves click unavailable
            self.poster, self.problem = None, "input_route_unavailable"
        if self.problem:
            pass
        elif self.poster is None:
            self.problem = "input_unqualified"
        elif not self.poster.allowed():
            self.problem = "input_events_denied"
        elif self.birth is None or not self.same_process() or self.bounds is None or self.bounds[2:] != content_size:
            self.problem = "input_geometry_unavailable"

    def live_geometry(self):
        try:
            return self.bridge.input_bounds(self.window_id, self.pid) == self.bounds and (
                self.same_process()
            )
        except Exception:
            return False

    def same_process(self):
        return self.route.process_birth(self.pid) == self.birth

    def front_owner(self):
        """None when another application is in front; else the refusal reason."""
        try:
            pid = self.front_pid()
        except Exception:  # noqa: BLE001 - an unread front is unknown
            pid = None
        if not isinstance(pid, int) or isinstance(pid, bool):
            return "front_unknown"
        return "target_owns_keyboard" if pid == self.pid else None

    def valid(self, image):
        # Call with the store locked. Ordinary complete frames can advance seq;
        # discards and changed mappings break the observation even after recovery.
        seq, discards, rect, size, epoch, _token = image
        current = self.store.frame
        return (self.store.stop is None and self.store.discards == discards and current is not None
                and current["seq"] >= seq and current["mapping_epoch"] == epoch and (current["width"], current["height"]) == size
                and pixel_rect(current, self.bounds) == rect)

    def serve(self, frame, discards, png):
        if self.problem:
            return {"window_input": self.problem}
        size = frame["width"], frame["height"]
        rect = pixel_rect(frame, self.bounds)
        if rect is None or tuple(int.from_bytes(png[i:i + 4], "big") for i in (16, 20)) != size:
            self.invalidate()
            return {"window_input": "mapping_unavailable"}
        image = frame["seq"], discards, rect, size, frame["mapping_epoch"], secrets.token_urlsafe(24)
        if self.live_geometry():
            with self.store.cond:
                if self.valid(image):
                    self.image = image
                    return {"window_input": "ready", "click_frame": image[-1], "click_content_rect": list(rect)}
        self.invalidate()
        return {"window_input": "stale_geometry"}

    def _approach(self, point, cancelled):
        """The pointer's facts for this click, or None when the call was cancelled during its motion. Whatever the
        pointer raises, from its lookup or from its motion, leaves it ``unavailable`` and the click goes on."""
        try:
            pointer = self.pointer()
            if pointer is None:
                return {"status": "unavailable"}
            return pointer.approach(self.window_id, point, cancelled, APPROACH_BUDGET_S)
        except Exception as exc:  # noqa: BLE001 - no pointer; the click goes on
            return {"status": "unavailable", "problem": f"{type(exc).__name__}: {exc}"}

    def _visual(self, method, **options):
        try:
            pointer = self.pointer()
            if pointer is not None:
                getattr(pointer, method)(**options)
        except Exception:  # noqa: BLE001 - the press colour is decoration of the action, never part of it
            pass

    def click(self, raw, cancelled):
        def refused(reason, error, **extra):
            return {"ok": False, "reason": reason, "error": error, "dispatch": "not_sent", **extra}

        if self.problem:
            return refused(self.problem, UNAVAILABLE[self.problem])
        with self.store.cond:
            image = self.image
        if image is None or raw["click_frame"] != image[-1]:
            return refused("stale_click_frame", "Request a new window frame before clicking.")
        px, py = raw["x"], raw["y"]
        sx, sy, sw, sh = image[2]
        width, height = image[3]
        if not (0 <= px < width and 0 <= py < height and sx <= px < sx + sw and sy <= py < sy + sh):
            return refused("point_outside_image", "Choose a point within the window content in the served PNG.")
        ox, oy, w, h = self.bounds
        local = (px - sx) * w / sw, (py - sy) * h / sh
        point = ox + local[0], oy + local[1]
        if cancelled():
            return refused("cancelled", "The call ended before input was sent.")
        owner = self.front_owner()
        if owner is not None:
            return refused(owner, FRONT_REFUSALS[owner])
        try:
            if not self.poster.allowed():
                self.invalidate()
                return refused("input_events_denied", UNAVAILABLE["input_events_denied"])
            pair = self.poster.prepare(self.window_id, self.pid, point, local)
        except Exception:
            return refused("input_unavailable", "The click events could not be prepared.")
        with self.store.cond:
            current = self.image is image and self.valid(image)
        if not (current and self.live_geometry()):  # no glide toward a click that cannot go out
            self._invalidate_if(image)
            return refused("stale_click_frame", "The held window or its image changed. Observe it again before clicking.")
        if cancelled():
            return refused("cancelled", "The call ended before input was sent.")

        pointer = self._approach(point, cancelled)
        if pointer is None:
            return refused("cancelled", "The call ended before input was sent.")
        why = {}

        def ready():
            # The slow read first: the cheap checks then sit next to the down.
            owner = self.front_owner()
            if owner is not None:
                why["reason"] = owner
                return False
            if not (self.live_geometry() and self.image is image and self.valid(image)):
                why["reason"] = "stale_click_frame"
                return False
            if cancelled():
                why["reason"] = "cancelled"
                return False
            # Shown only for a click about to go out, and committed without a run-loop wait, so nothing slow sits
            # between the reads above and the down. Cancellation, the one cheap read, is taken again after it; the
            # front read (two lsappinfo calls) is not repeated: the press adds about a millisecond after it.
            self._visual("press", beat=False)
            if not (self.image is image and self.valid(image)):
                why["reason"] = "stale_click_frame"
                return False
            if cancelled():
                why["reason"] = "cancelled"
                return False
            self.image = None  # single-use token: consumed before any event is posted
            return True

        try:
            with self.store.cond:
                dispatch = self.route.send_pair(self.poster, self.pid, pair, ready, self.same_process)
                frames_since_served = self.store.seq - image[0]
        finally:
            self._visual("release")
        if dispatch != "dispatched_unverified":
            if dispatch == "not_sent":
                self._invalidate_if(image)
            if dispatch == "partial_or_unknown":
                return {"ok": False, "reason": dispatch, "dispatch": dispatch, "pointer": pointer,
                        "error": "The click may have reached the window. Observe its state before acting again."}
            reason = why.get("reason", "stale_click_frame")
            if reason in FRONT_REFUSALS:
                return refused(reason, FRONT_REFUSALS[reason], pointer=pointer)
            if reason == "cancelled" or cancelled():
                return refused("cancelled", "The call ended before input was sent.", pointer=pointer)
            return refused("stale_click_frame", "The held window or its image changed. Observe it again before clicking.",
                           pointer=pointer)
        return {"ok": True, "dispatch": dispatch, "window_id": self.window_id, "pid": self.pid,
                "seq": image[0], "frames_since_served": frames_since_served, "route": self.poster.name,
                "pointer": pointer}

    def _invalidate_if(self, image):
        with self.store.cond:
            if self.image is image:
                self.image = None

    def invalidate(self):
        with self.store.cond:
            self.image = None

    @staticmethod
    def click_args(raw):
        if not isinstance(raw, dict) or set(raw) != {"click_frame", "x", "y"}:
            return False
        if not isinstance(raw["click_frame"], str) or len(raw["click_frame"]) != 32:
            return False
        return all(type(n) in (int, float) and -2**31 < n < 2**31 for n in (raw["x"], raw["y"]))
