"""Image-bound input and cursor state for an explicitly opted-in window stream."""

from __future__ import annotations

import math
import secrets

CURSOR_TICK_S = 0.1
CURSOR_LIFETIME_S = 1.5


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
    def __init__(self, bridge, route, cursor_factory, ids, birth, content_size, store, clock):
        self.bridge, self.route, self.cursor_factory = bridge, route, cursor_factory
        self.window_id, self.pid = ids
        self.store, self.clock = store, clock
        self.poster = route.qualified_poster(bridge.quartz)
        self.birth = birth
        self.bounds = bridge.input_bounds(*ids)
        self.image = self.cursor = None
        self.cursor_until = self.next_tick = 0.0
        self.problem = ""
        if self.poster is None:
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

    def valid(self, image):
        # Call with the store locked. Ordinary complete frames can advance seq;
        # discards and changed mappings break the observation even after recovery.
        seq, discards, rect, size, epoch, _token = image
        current = self.store.frame
        return (self.store.stop is None and self.store.discards == discards and current is not None
                and current["seq"] >= seq and current["mapping_epoch"] == epoch and (current["width"], current["height"]) == size
                and pixel_rect(current, self.bounds) == rect)

    def serve(self, frame, discards, png):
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

    def click(self, raw, cancelled):
        def refused(reason, error):
            return {"ok": False, "reason": reason, "error": error, "dispatch": "not_sent"}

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
        try:
            if not self.poster.allowed():
                self.invalidate()
                return refused("input_events_denied", "This process cannot post input events.")
            pair = self.poster.prepare(self.window_id, self.pid, point, local)
        except Exception:
            return refused("input_unavailable", "The click events could not be prepared.")

        def ready():
            return self.live_geometry() and self.valid(image) and not cancelled()

        with self.store.cond:
            dispatch = self.route.send_pair(self.poster, self.pid, pair, ready, self.same_process)
            frames_since_served = self.store.seq - image[0]
        if dispatch != "dispatched_unverified":
            self.invalidate()
            if dispatch == "partial_or_unknown":
                return {"ok": False, "reason": dispatch, "dispatch": dispatch,
                        "error": "The click may have reached the window. Observe its state before acting again."}
            if cancelled():
                return refused("cancelled", "The call ended before input was sent.")
            return refused("stale_click_frame", "The held window or its image changed. Observe it again before clicking.")

        marker = "unavailable"
        if not cancelled():
            try:
                if self.cursor is None:
                    self.cursor = self.cursor_factory(self.bridge.quartz)
                self.cursor.show(self.window_id, self.bounds, point)
                self.cursor_until = self.clock() + CURSOR_LIFETIME_S
                self.next_tick = 0.0
                marker = "shown" if self.tick() else "unavailable"
            except Exception:
                self.hide()
        return {"ok": True, "dispatch": dispatch, "window_id": self.window_id, "pid": self.pid,
                "seq": image[0], "frames_since_served": frames_since_served, "route": self.poster.name, "cursor": marker}

    def tick(self):
        if not self.cursor_until:
            return False
        now = self.clock()
        if now < self.next_tick:
            return True
        self.next_tick = now + CURSOR_TICK_S
        with self.store.cond:
            valid = self.image is not None and self.valid(self.image)
        try:
            if now < self.cursor_until and valid and self.live_geometry() and self.cursor.pin(self.window_id):
                return True
        except Exception:
            pass
        self.hide()
        return False

    def hide(self):
        self.cursor_until = 0.0
        if self.cursor is not None:
            try:
                self.cursor.hide()
            except Exception:
                self.cursor = None

    def invalidate(self):
        self.image = None
        self.hide()


    @staticmethod
    def click_args(raw):
        if not isinstance(raw, dict) or set(raw) != {"click_frame", "x", "y"}:
            return False
        if not isinstance(raw["click_frame"], str) or len(raw["click_frame"]) != 32:
            return False
        return all(type(n) in (int, float) and -2**31 < n < 2**31 for n in (raw["x"], raw["y"]))
