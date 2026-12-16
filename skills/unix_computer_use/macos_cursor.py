"""The agent's visible pointer for one task's window session, run on the session server's main thread.

A crimson arrow with an ``Ouroboros`` capsule, drawn by the session server itself in a borderless, non-activating,
click-through ``NSPanel`` at the normal window level. The process takes the Accessory activation policy: such an
application may create windows (a Prohibited one may not), and it gets no Dock icon and is never made active here.

Before each action the pointer glides to the action point and takes its press colour; only then is the action sent,
and the release colour follows it. It sits directly above its target window: a window-list read must show it above
the target with no other window between the two crossing its frame (``placement``). Only while transparent can it
retry ordering above the target, or at the front of the normal level if unlisted. A visible pointer hides instead
of risking a flash over the intervening window. AppKit may hand an ordering request to the window server only when
the run loop turns, so a read that follows one is taken after a display frame and repeated until the panel is listed
(at most ``SETTLE_S``); a panel never listed is hidden with what AppKit and the window server each say of it
(``take_in``). ``shown`` comes only from that read, taken before the action: it is
window-server evidence, never proof that pixels reached the display. The same read is taken before anything is
shown or moved: a hidden panel, or one leaving another window, is judged at alpha 0; one in sight keeps its frame
until that read has cleared its new one; a glide's whole sweep and a followed target's new frame must be clear
first, and a blocked way is not travelled. A look every ``TRACK_S`` follows a moved target or hides; after
``IDLE_S`` without an action the pointer fades out. Residual, by design and disclosed: each judgment is one list
read, so a window that moves into the way between two reads (during a motion of at most 0.52 s, or between two
looks) can lie under the pointer until the next read hides it.

Nothing here decides an action. The visual outcome is reported beside the action's own outcome, and a pointer that
fails, stalls or is hidden never blocks, repeats or changes an action; only an explicit cancellation during the
glide stops one before anything is sent.

Design roles (docs/DESIGN.md, web/ui.css): the strong crimson fill (``--tone-crimson``, #d32d43 in both themes) under
white ink; the 12 px semibold label in a capsule; the press is colour only (``--press-solid``); the float shadow's
near layer only, which keeps the frame the occlusion rule must clear small; ``--ease-sheet`` motion within
``--motion-fade`` .. ``--motion-open``. No halo, outline, ripple or glow.
"""

from __future__ import annotations

import math
from typing import Any, Callable

CRIMSON = (211, 45, 67)  # --tone-crimson
PRESS_SOLID = 0.9  # --press-solid (the dark seed): a press deepens the solid fill under white
EASE_SHEET = (0.32, 0.72, 0.0, 1.0)  # --ease-sheet
FADE_S = 0.18  # --motion-fade: coming into view, fading out after idle
GLIDE_S = (0.12, 0.34)  # --motion-tone .. --motion-open, by distance
GLIDE_PT_PER_S = 1800.0  # a glide shorter than 0.12 s needs no more than this speed
PRESS_S = 0.12  # --motion-tone: the press colour is held at least this long
PRESS_BEAT_S = 0.016  # one display frame between the press colour and the action
FRAME_S = 1 / 60
SETTLE_S = 0.1  # how long one judgment waits, a display frame at a time, for an ordered panel to be listed
TRACK_S = 0.25
IDLE_S = 5.0
LABEL = "Ouroboros"
LABEL_PT = 12
LABEL_PAD_X, LABEL_H = 8.0, 22.0
LABEL_AT = (14.0, 18.0)  # the capsule's corner, from the tip, below right of the arrow
LABEL_GAP = 4.0
ARROW = ((0.0, 0.0), (0.0, 20.8), (5.2, 16.25), (8.45, 23.4), (11.05, 22.1), (8.06, 15.2), (14.3, 15.2))
ARROW_W, ARROW_H = 14.3, 23.4
MARGIN = 10.0  # room for the shadow's near layer: 0 2px 8px
SHADOW = (0.0, 2.0, 8.0, 0.45)  # dx, dy (down), blur, black alpha: --elev-float's near layer


# -- pure geometry --------------------------------------------------------------------------------------------------


def _bezier(s: float, a: float, b: float) -> float:
    return 3 * (1 - s) ** 2 * s * a + 3 * (1 - s) * s * s * b + s ** 3


def ease(t: float, curve: tuple[float, float, float, float] = EASE_SHEET) -> float:
    """The CSS cubic-bezier ``curve`` at progress ``t`` (0..1): x is solved for t by bisection."""
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0
    x1, y1, x2, y2 = curve
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = (lo + hi) / 2
        if _bezier(mid, x1, x2) < t:
            lo = mid
        else:
            hi = mid
    return _bezier((lo + hi) / 2, y1, y2)


def glide_s(distance: float) -> float:
    """A glide's duration: 0 for no distance, else ``GLIDE_S`` scaled by distance and clamped."""
    if not distance > 0:
        return 0.0
    low, high = GLIDE_S
    return min(high, max(low, distance / GLIDE_PT_PER_S + low))


def layout(point: tuple[float, float], bounds: tuple[float, float, float, float] | None,
           label_w: float) -> dict[str, Any]:
    """Where the panel goes for a tip at ``point`` (global top-left points).

    The arrow always points up-left with its tip exactly on the point. The capsule sits below right of it and moves
    to the left and/or above when the target window's ``bounds`` would cut it. Returns ``frame`` (x, y, w, h in
    global top-left points), ``tip`` and ``label`` (x, y, w, h) inside the panel (top-left, y down)."""
    px, py = point
    lw = label_w + 2 * LABEL_PAD_X
    lx, ly = LABEL_AT
    if bounds is not None:
        bx, by, bw, bh = bounds
        if px + lx + lw > bx + bw and px - LABEL_GAP - lw >= bx:
            lx = -LABEL_GAP - lw
        if py + ly + LABEL_H > by + bh and py - LABEL_GAP - LABEL_H >= by:
            ly = -LABEL_GAP - LABEL_H
    x0, x1 = min(0.0, lx), max(ARROW_W, lx + lw)
    y0, y1 = min(0.0, ly), max(ARROW_H, ly + LABEL_H)
    tip = (MARGIN - x0, MARGIN - y0)
    frame = (px - tip[0], py - tip[1], x1 - x0 + 2 * MARGIN, y1 - y0 + 2 * MARGIN)
    return {"frame": frame, "tip": tip, "label": (lx + tip[0], ly + tip[1], lw, LABEL_H)}


def _crosses(a: tuple[float, ...] | None, b: tuple[float, ...]) -> bool:
    """Whether two rectangles share area; an unread one is assumed to."""
    if a is None:
        return True
    return min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0]) and min(a[1] + a[3], b[1] + b[3]) > max(a[1], b[1])


def placement(rows: list[dict[str, Any]] | None, marker: int, target: int) -> dict[str, Any]:
    """Judge one front-to-back on-screen window list -> ``{"status": ...}``.

    ``above_target``: the marker is listed above the target and no other window between them crosses the marker's
    whole listed frame, so the marker covers no window that covers the target. Extra ``covered``: a window above the
    marker crosses it (the marker is then partly or wholly behind that window). Anything else hides the marker:
    ``unknown`` (no list), ``marker_unlisted``, ``target_unlisted``, ``below_target`` or ``occluded`` (``by``: the
    first window between them that crosses it). A window whose alpha is 0 draws nothing and is skipped; a row whose
    frame could not be read counts as crossing."""
    if rows is None:
        return {"status": "unknown"}
    ids = [row.get("id") for row in rows]
    if marker not in ids:
        return {"status": "marker_unlisted"}
    if target not in ids:
        return {"status": "target_unlisted"}
    m, t = ids.index(marker), ids.index(target)
    if m > t:
        return {"status": "below_target"}
    frame = rows[m].get("bounds")
    if frame is None:
        return {"status": "unknown"}
    between = blocker(rows, marker, target, frame)
    if between is not None:
        return {"status": "occluded", "by": between.get("id")}
    covered = any(row.get("alpha") != 0 and _crosses(row.get("bounds"), frame) for row in rows[:m])
    return {"status": "above_target", **({"covered": True} if covered else {})}


def blocker(rows: list[dict[str, Any]], marker: int, target: int, rect: tuple[float, ...]) -> dict[str, Any] | None:
    """The first drawn window listed between the marker and the target (front to back) that crosses ``rect``: a
    window the marker may not be drawn over there. None when there is none; call it only for a list in which
    ``placement`` found the marker above the target."""
    ids = [row.get("id") for row in rows]
    m, t = ids.index(marker), ids.index(target)
    return next((row for row in rows[m + 1:t] if row.get("alpha") != 0 and _crosses(row.get("bounds"), rect)), None)


def sweep(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    """The smallest rectangle holding both frames, hence every frame of a straight glide between them."""
    left, top = min(a[0], b[0]), min(a[1], b[1])
    return (left, top, max(a[0] + a[2], b[0] + b[2]) - left, max(a[1] + a[3], b[1] + b[3]) - top)


# -- the pointer ----------------------------------------------------------------------------------------------------


class Pointer:
    """The pointer's states and timing over a panel and a window-list reader; nothing here is native.

    ``panel_factory()`` builds the native surface on first use (its failure leaves the pointer ``unavailable`` for
    the process). ``list_windows()`` returns front-to-back rows ``{id, bounds, alpha}`` or None. ``clock`` is
    monotonic seconds; ``pump(seconds)`` services the main run loop for up to that long."""

    def __init__(self, panel_factory: Callable[[], Any], list_windows: Callable[[], list[dict[str, Any]] | None],
                 clock: Callable[[], float], pump: Callable[[float], None]) -> None:
        self._factory, self._list, self._clock, self._pump = panel_factory, list_windows, clock, pump
        self._panel: Any = None
        self.problem = ""
        self.visible = False
        self.window_id: int | None = None
        self.point: tuple[float, float] | None = None  # the tip, global top-left points
        self._local: tuple[float, float] | None = None  # the tip relative to the target's origin
        self._target_at: tuple[float, float] | None = None
        self._layout: dict[str, Any] | None = None
        self._pressed_at: float | None = None
        self.last_action = 0.0
        self.next_look = 0.0
        self.ordering = "above_target"  # or "front": how the window server last took the panel in
        self._take_in: dict[str, Any] | None = None  # this action's first read after ordering (``_read_after_order``)

    # -- reporting ---------------------------------------------------------------------------------------------

    def _facts(self, status: str, **extra: Any) -> dict[str, Any]:
        facts: dict[str, Any] = {"status": status, **extra}
        if status in ("shown", "covered"):
            facts["evidence"] = "window_list"
            if self.ordering != "above_target":
                facts["ordering"] = self.ordering
        if self.problem and status == "unavailable":
            facts["problem"] = self.problem
        return facts

    # -- native surface ----------------------------------------------------------------------------------------

    def _surface(self) -> Any:
        if self._panel is None and not self.problem:
            try:
                self._panel = self._factory()
            except Exception as exc:  # noqa: BLE001 - no pointer for this process; actions are unaffected
                self.problem = f"{type(exc).__name__}: {exc}"
        return self._panel

    def _rows(self) -> list[dict[str, Any]] | None:
        try:
            return self._list()
        except Exception:  # noqa: BLE001 - an unread list is unknown, never a placement
            return None

    def _read_after_order(self, deadline: float) -> list[dict[str, Any]] | None:
        """The list after an ordering request. AppKit may hand the request to the window server only when the run
        loop turns, so the run loop is given a display frame before the read, and another before each further read
        while the panel is unlisted, until ``deadline``. The first such read of an action is also made at once, before
        any turn, and kept only as a fact (``take_in``): it never decides anything."""
        number = self._panel.number()

        def listed(rows: list[dict[str, Any]] | None) -> bool:
            return rows is not None and any(row.get("id") == number for row in rows)

        if self._take_in is None:
            self._take_in = {"at_once": listed(self._rows()), "waited_ms": 0}
        began = self._clock()
        while True:
            self._pump(FRAME_S)
            rows = self._rows()
            if rows is None or listed(rows) or self._clock() >= deadline:
                break
        self._take_in["waited_ms"] += round((self._clock() - began) * 1000)
        return rows

    def _judge(self, target: int, *, ordered: bool = False) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
        """Read the list -> (rows, placement); only on initial transparent placement, retry ordering once and
        read again. A panel the window server did not list at all is brought to the front of the normal level
        instead (``ordering: front``), where the same rule still decides. ``ordered``: the caller has just asked for
        an ordering, so the first read waits for the window server as the later ones do (``_read_after_order``);
        together they wait at most ``SETTLE_S`` beyond one display frame each."""
        panel = self._panel
        deadline = self._clock() + SETTLE_S
        rows = self._read_after_order(deadline) if ordered else self._rows()
        verdict = placement(rows, panel.number(), target)
        if ordered and verdict["status"] in ("marker_unlisted", "below_target", "occluded"):
            panel.order_above(target)
            rows = self._read_after_order(deadline)
            verdict = placement(rows, panel.number(), target)
            if verdict["status"] == "marker_unlisted":
                panel.order_front()
                self.ordering = "front"
                rows = self._read_after_order(deadline)
                verdict = placement(rows, panel.number(), target)
        return rows, verdict

    def _hidden(self, verdict: dict[str, Any]) -> dict[str, Any]:
        extra: dict[str, Any] = {"by": verdict["by"]} if "by" in verdict else {}
        if verdict["status"] == "marker_unlisted":  # read before the panel is ordered out
            extra["take_in"] = {**(self._take_in or {}), "panel": self._diagnosis()}
        self.hide()
        return self._facts("hidden", reason=verdict["status"], **extra)

    def _diagnosis(self) -> dict[str, Any] | None:
        """What the native panel says of itself (``NativePanel.diagnose``); None from a surface that cannot say."""
        diagnose = getattr(self._panel, "diagnose", None)
        if diagnose is None:
            return None
        try:
            return diagnose()
        except Exception as exc:  # noqa: BLE001 - a fact for the report, never a reason to fail
            return {"problem": f"{type(exc).__name__}: {exc}"}

    def _target_bounds(self, rows: list[dict[str, Any]] | None, target: int) -> tuple[float, ...] | None:
        row = next((row for row in rows or () if row.get("id") == target), None)
        return None if row is None else row.get("bounds")

    # -- one action --------------------------------------------------------------------------------------------

    def approach(self, window_id: int, point: tuple[float, float], cancelled: Callable[[], bool],
                 budget_s: float) -> dict[str, Any] | None:
        """Bring the pointer to ``point`` over ``window_id`` before an action -> visual facts, or None when the
        call was cancelled during the motion (then nothing may be sent).

        A pointer already shown over this window glides from where it is; one that faded out over it first fades
        in where it was; otherwise it fades in at the point. Waiting for the window server to list the panel and the
        motion together take at most half of ``budget_s``; ``take_in`` reports a panel a read made at once missed.

        Nothing is shown or moved before the rule allows it: a hidden panel, or one shown over another window, is
        placed and judged at alpha 0; one shown over this window is judged where it stands and takes its new layout
        (whose capsule may have changed sides) only after that read; and a glide's whole sweep (``sweep``) must be
        clear of every window listed between the panel and the target in that same read. A blocked path is not
        travelled: the pointer disappears and fades in at the point (``path: jumped``); a blocked point shows
        nothing. The status comes from a fresh read made after the motion, before the action. A window that moves
        into the way during the motion (at most 0.52 s) is not seen until that read, which then hides the pointer."""
        began = self.last_action = self._clock()
        self._take_in = None
        try:
            panel = self._surface()
            if panel is None:
                return self._facts("unavailable")
            target_bounds = self._target_bounds(self._rows(), window_id)
            if target_bounds is None:
                self.hide()
                return self._facts("hidden", reason="target_unlisted")
            same = self.window_id == window_id and self.point is not None
            shown = self.visible and same  # in sight over this window: it keeps its frame until the read below
            start = self.point if same else point
            plan = layout(point, target_bounds, panel.label_width())
            begin = self._frame_at(start, plan, 0.0)
            if not shown:
                panel.set_alpha(0.0)  # judged before anyone can see it, here or still over another window
                panel.draw({**plan, "frame": begin}, pressed=False)
                self.ordering = "above_target"
                panel.order_above(window_id)
            self.visible, self.window_id = True, window_id
            self._set_tip(start, target_bounds)
            # A shown panel is already listed where it stands; one being taken in is read after the run loop turns.
            rows, verdict = self._judge(window_id, ordered=not shown)
            if verdict["status"] != "above_target":
                return self._hidden(verdict)
            room = max(0.0, budget_s / 2 - (self._clock() - began))
            fade = 0.0 if shown else min(FADE_S, room)
            glide = min(glide_s(math.dist(start, point)), max(0.0, room - fade)) if same else 0.0
            path: dict[str, Any] = {}
            if self._take_in is not None and not self._take_in["at_once"]:
                path["take_in"] = dict(self._take_in)
            if glide > 0 and blocker(rows, panel.number(), window_id, sweep(begin, plan["frame"])) is not None:
                panel.set_alpha(0.0)  # the way crosses a window it may not cover: no glide over it
                panel.move(plan["frame"])
                start, glide, fade = point, 0.0, min(FADE_S, room)
                path["path"] = "jumped"
            way = blocker(rows, panel.number(), window_id, plan["frame"])
            if way is not None:
                return self._hidden({"status": "occluded", "by": way.get("id")})
            if shown:  # its new layout, only where this read has just cleared: the glide's start, else the point
                panel.draw({**plan, "frame": begin if glide > 0 else plan["frame"]}, pressed=False)
            if not self._animate(fade, glide, start, plan, cancelled):
                return None
            self._set_tip(point, target_bounds)
            _rows, verdict = self._judge(window_id)
            if verdict["status"] != "above_target":
                return self._hidden(verdict)
            return self._facts("covered" if verdict.get("covered") else "shown", at=[round(point[0], 1), round(point[1], 1)],
                               glide_ms=round(glide * 1000), fade_ms=round(fade * 1000), **path)
        except Exception as exc:  # noqa: BLE001 - the pointer failed; the action goes on without it
            self.hide()
            return self._facts("unavailable", problem=f"{type(exc).__name__}: {exc}")

    def _set_tip(self, point: tuple[float, float], target_bounds: tuple[float, ...]) -> None:
        self.point = point
        self._target_at = (target_bounds[0], target_bounds[1])
        self._local = (point[0] - target_bounds[0], point[1] - target_bounds[1])

    def _animate(self, fade: float, glide: float, start: tuple[float, float], plan: dict[str, Any],
                 cancelled: Callable[[], bool]) -> bool:
        """Fade in, then glide, in frame-sized steps on the clock -> False when cancelled meanwhile."""
        panel = self._panel
        for duration, step in ((fade, lambda p: panel.set_alpha(p)),
                               (glide, lambda p: panel.move(self._frame_at(start, plan, p)))):
            if duration <= 0:
                continue
            began = self._clock()
            while True:
                if cancelled():
                    return False
                progress = min(1.0, (self._clock() - began) / duration)
                step(ease(progress))
                if progress >= 1.0:
                    break
                self._pump(FRAME_S)
        panel.set_alpha(1.0)
        panel.move(plan["frame"])
        self._layout = plan
        return not cancelled()

    @staticmethod
    def _frame_at(start: tuple[float, float], plan: dict[str, Any], progress: float) -> tuple[float, ...]:
        x, y, w, h = plan["frame"]
        sx, sy = start[0] - plan["tip"][0], start[1] - plan["tip"][1]
        return (sx + (x - sx) * progress, sy + (y - sy) * progress, w, h)

    def press(self, *, beat: bool = True) -> None:
        """The press colour, committed at once; with ``beat`` the run loop is also given one display frame before
        the action. A routed click passes ``beat=False`` so that nothing slow sits between its last checks and the
        down. Nothing happens when the pointer is not shown."""
        if not self.visible or self._panel is None:
            return
        try:
            self._panel.draw(self._layout, pressed=True)
            self._pressed_at = self._clock()
            if beat:
                self._pump(PRESS_BEAT_S)
        except Exception:  # noqa: BLE001
            self.hide()

    def release(self) -> None:
        """Back to the resting colour once the press has been seen for ``PRESS_S``."""
        if self._pressed_at is None:
            return
        try:
            while self.visible and self._clock() - self._pressed_at < PRESS_S:
                self._pump(min(FRAME_S, PRESS_S - (self._clock() - self._pressed_at)))
            if self.visible:
                self._panel.draw(self._layout, pressed=False)
        except Exception:  # noqa: BLE001
            self.hide()
        finally:
            self._pressed_at = None
        self.last_action = self._clock()
        self.next_look = self.last_action + TRACK_S

    # -- between actions ---------------------------------------------------------------------------------------

    def tick(self) -> None:
        """One look while shown: follow a moved target, hide when it is gone or covered, fade out when idle."""
        if not self.visible or self._panel is None:
            return
        now = self._clock()
        if now < self.next_look:
            return
        self.next_look = now + TRACK_S
        try:
            if now - self.last_action >= IDLE_S:
                self._fade_out()
                return
            rows = self._rows()
            bounds = self._target_bounds(rows, self.window_id)
            if bounds is None:
                self.hide()
                return
            if (bounds[0], bounds[1]) != self._target_at and self._local is not None and self._layout is not None:
                point = (bounds[0] + self._local[0], bounds[1] + self._local[1])
                plan = layout(point, bounds, self._panel.label_width())
                # The new frame is judged on this read before the panel moves there.
                if (placement(rows, self._panel.number(), self.window_id)["status"] != "above_target"
                        or blocker(rows, self._panel.number(), self.window_id, plan["frame"]) is not None):
                    self.hide()
                    return
                self._layout = plan
                self._panel.draw(self._layout, pressed=False)
                self._panel.move(self._layout["frame"])
                self._set_tip(point, bounds)
            if self._judge(self.window_id)[1]["status"] != "above_target":
                self.hide()
        except Exception:  # noqa: BLE001
            self.hide()

    def _fade_out(self) -> None:
        began = self._clock()
        while self._clock() - began < FADE_S:
            self._panel.set_alpha(1.0 - ease(min(1.0, (self._clock() - began) / FADE_S)))
            self._pump(FRAME_S)
        self.hide(keep_point=True)

    def hide(self, *, keep_point: bool = False) -> None:
        """Take the pointer off screen; ``keep_point`` lets the next action over the same window glide from here."""
        self.visible = False
        self._pressed_at = None
        if not keep_point:
            self.point = self.window_id = self._local = self._target_at = None
        if self._panel is not None:
            try:
                self._panel.order_out()
            except Exception:  # noqa: BLE001 - a panel that cannot be ordered out is dropped
                self._panel = None


# -- the native surface ---------------------------------------------------------------------------------------------


_CLASSES: dict[str, Any] = {}


def _classes(kit: Any) -> tuple[Any, Any]:
    """The panel and view classes, defined once per process (Objective-C class names are process-global)."""
    if not _CLASSES:
        import objc

        try:
            _CLASSES["panel"] = objc.lookUpClass("OuroborosPointerPanel")
            _CLASSES["view"] = objc.lookUpClass("OuroborosPointerView")
            return _CLASSES["panel"], _CLASSES["view"]
        except objc.nosuchclass_error:
            pass

        class OuroborosPointerPanel(kit.NSPanel):
            def canBecomeKeyWindow(self):
                return False

            def canBecomeMainWindow(self):
                return False

        class OuroborosPointerView(kit.NSView):
            def isFlipped(self):
                return True

            def drawRect_(self, _rect):
                draw_glyph(kit, getattr(self, "plan", None), getattr(self, "pressed", False))

        _CLASSES["panel"], _CLASSES["view"] = OuroborosPointerPanel, OuroborosPointerView
    return _CLASSES["panel"], _CLASSES["view"]


def _label_attributes(kit: Any) -> dict[Any, Any]:
    return {kit.NSForegroundColorAttributeName: kit.NSColor.whiteColor(),
            kit.NSFontAttributeName: kit.NSFont.systemFontOfSize_weight_(LABEL_PT, kit.NSFontWeightSemibold)}


def label_width(kit: Any) -> float:
    from Foundation import NSString

    return float(NSString.stringWithString_(LABEL).sizeWithAttributes_(_label_attributes(kit)).width)


def draw_glyph(kit: Any, plan: dict[str, Any] | None, pressed: bool) -> None:
    """Draw the arrow and capsule of ``plan`` into the current (flipped) graphics context."""
    if not plan:
        return
    from Foundation import NSString

    factor = PRESS_SOLID if pressed else 1.0
    fill = kit.NSColor.colorWithSRGBRed_green_blue_alpha_(*(c * factor / 255 for c in CRIMSON), 1.0)
    shadow = kit.NSShadow.alloc().init()
    dx, dy, blur, alpha = SHADOW
    shadow.setShadowOffset_((dx, -dy))  # a flipped view still takes the shadow offset in base coordinates
    shadow.setShadowBlurRadius_(blur)
    shadow.setShadowColor_(kit.NSColor.colorWithSRGBRed_green_blue_alpha_(0, 0, 0, alpha))
    tip_x, tip_y = plan["tip"]
    arrow = kit.NSBezierPath.bezierPath()
    for index, (x, y) in enumerate(ARROW):
        (arrow.lineToPoint_ if index else arrow.moveToPoint_)((tip_x + x, tip_y + y))
    arrow.closePath()
    lx, ly, lw, lh = plan["label"]
    capsule = kit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((lx, ly), (lw, lh)), lh / 2, lh / 2)
    # Two passes: the shapes with their shadow, then once more without, so neither shape's shadow lies on the other.
    kit.NSGraphicsContext.saveGraphicsState()
    shadow.set()
    fill.setFill()
    arrow.fill()
    capsule.fill()
    kit.NSGraphicsContext.restoreGraphicsState()
    fill.setFill()
    arrow.fill()
    capsule.fill()
    attributes = _label_attributes(kit)
    text = NSString.stringWithString_(LABEL)
    size = text.sizeWithAttributes_(attributes)
    text.drawAtPoint_withAttributes_((lx + (lw - size.width) / 2, ly + (lh - size.height) / 2), attributes)


class NativePanel:
    """The AppKit surface: one borderless, non-activating, click-through panel at the normal level.

    Constructing it sets this process's activation policy to Accessory (windows allowed, no Dock icon) and creates
    the panel without ordering it in; ``order_above`` asks the window server to put it directly above the target."""

    def __init__(self, quartz: Any) -> None:
        import AppKit as kit

        self.kit, self.quartz = kit, quartz
        app = kit.NSApplication.sharedApplication()
        if not app.setActivationPolicy_(kit.NSApplicationActivationPolicyAccessory):
            raise RuntimeError("this process could not take the Accessory activation policy")
        panel_class, view_class = _classes(kit)
        self._panel = panel_class.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (1, 1)), kit.NSWindowStyleMaskBorderless | kit.NSWindowStyleMaskNonactivatingPanel,
            kit.NSBackingStoreBuffered, False)
        panel = self._panel
        panel.setOpaque_(False)
        panel.setBackgroundColor_(kit.NSColor.clearColor())
        panel.setHasShadow_(False)  # the glyph draws its own shadow layer
        panel.setHidesOnDeactivate_(False)
        panel.setIgnoresMouseEvents_(True)
        panel.setBecomesKeyOnlyIfNeeded_(True)
        panel.setFloatingPanel_(False)
        panel.setLevel_(kit.NSNormalWindowLevel)
        panel.setCollectionBehavior_(kit.NSWindowCollectionBehaviorTransient | kit.NSWindowCollectionBehaviorIgnoresCycle)
        panel.setTitle_("Ouroboros pointer")
        panel.setReleasedWhenClosed_(False)
        self._view = view_class.alloc().initWithFrame_(((0, 0), (1, 1)))
        panel.setContentView_(self._view)
        self._label_w = label_width(kit)

    def label_width(self) -> float:
        return self._label_w

    def number(self) -> int:
        return int(self._panel.windowNumber())

    def _appkit_frame(self, frame: tuple[float, ...]) -> tuple[tuple[float, float], tuple[float, float]]:
        """A global top-left frame in AppKit's bottom-left points, flipped about the main display's height as it is
        now: a display added, removed, resized or made main during a session moves that edge."""
        x, y, w, h = frame
        main_h = float(self.quartz.CGDisplayBounds(self.quartz.CGMainDisplayID()).size.height)
        return (x, main_h - y - h), (w, h)

    def draw(self, plan: dict[str, Any], *, pressed: bool) -> None:
        self._view.plan, self._view.pressed = plan, pressed
        self._panel.setFrame_display_(self._appkit_frame(plan["frame"]), False)
        self._view.setFrame_(((0, 0), tuple(plan["frame"][2:])))
        self._view.setNeedsDisplay_(True)
        self._panel.displayIfNeeded()
        transaction = getattr(self.quartz, "CATransaction", None)
        if transaction is not None:  # commit now, not at the next turn of a run loop that may not turn first
            transaction.flush()

    def move(self, frame: tuple[float, ...]) -> None:
        self._panel.setFrameOrigin_(self._appkit_frame(frame)[0])

    def set_alpha(self, alpha: float) -> None:
        self._panel.setAlphaValue_(max(0.0, min(1.0, alpha)))

    def order_above(self, window_id: int) -> None:
        self._panel.orderWindow_relativeTo_(self.kit.NSWindowAbove, int(window_id))

    def order_front(self) -> None:
        """The front of the normal level, without activating anything (a non-activating panel)."""
        self._panel.orderFrontRegardless()

    def order_out(self) -> None:
        self._panel.orderOut_(None)


    def diagnose(self) -> dict[str, Any]:
        """For a panel the on-screen list lacks: what AppKit says of it, and the window server's own row for its number
        (``kCGWindowListOptionIncludingWindow``, on screen or not). ``server_row`` None: the window server has no
        such window; ``onscreen`` "absent": its row carries no on-screen flag (an optional key)."""
        q, kit, panel = self.quartz, self.kit, self._panel
        number = int(panel.windowNumber())
        app = kit.NSApplication.sharedApplication()
        facts: dict[str, Any] = {
            "window": number, "appkit_visible": bool(panel.isVisible()), "alpha": float(panel.alphaValue()),
            "on_active_space": bool(panel.isOnActiveSpace()),
            "occlusion_visible": bool(int(panel.occlusionState()) & int(kit.NSWindowOcclusionStateVisible)),
            "app_running": bool(app.isRunning()), "activation_policy": int(app.activationPolicy())}
        rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionIncludingWindow, number) or []
        row = next((r for r in rows if int(r.get(q.kCGWindowNumber, -1)) == number), None)
        if row is None:
            facts["server_row"] = None
            return facts
        onscreen, alpha = row.get(q.kCGWindowIsOnscreen), row.get(q.kCGWindowAlpha)
        facts["server_row"] = {"onscreen": "absent" if onscreen is None else bool(onscreen),
                               "alpha": None if alpha is None else float(alpha),
                               "layer": int(row.get(q.kCGWindowLayer, 0)), "bounds": _bounds(q, row)}
        return facts


def _bounds(q: Any, row: Any) -> tuple[float, float, float, float] | None:
    raw = row.get(q.kCGWindowBounds)
    if raw:
        ok, rect = q.CGRectMakeWithDictionaryRepresentation(raw, None)
        if ok:
            return (float(rect.origin.x), float(rect.origin.y), float(rect.size.width), float(rect.size.height))
    return None


def list_windows(quartz: Any) -> list[dict[str, Any]] | None:
    """The on-screen window list, front to back: ``{id, bounds (x, y, w, h) or None, alpha}``; None when unread.

    ``kCGWindowListOptionAll`` would add every off-screen window, and ``kCGWindowIsOnscreen`` is an optional key: a row
    without it cannot be told on or off, so such a list cannot be filtered back to this one."""
    q = quartz
    rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID)
    if rows is None:
        return None
    out = []
    for row in rows:
        alpha = row.get(q.kCGWindowAlpha)
        out.append({"id": int(row.get(q.kCGWindowNumber, -1)), "bounds": _bounds(q, row),
                    "alpha": None if alpha is None else float(alpha)})
    return out


def native_pointer(quartz: Any, clock: Callable[[], float], pump: Callable[[float], None]) -> Pointer:
    """The session server's pointer: the native panel, built on first use, and the live window list."""
    return Pointer(lambda: NativePanel(quartz), lambda: list_windows(quartz), clock, pump)
