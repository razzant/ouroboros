"""The agent's visible pointer for one task's window session, run on the session server's main thread.

A crimson arrow with an ``Ouroboros`` capsule, drawn by the session server itself in a borderless, non-activating,
click-through ``NSPanel`` at the normal window level. The process takes the Accessory activation policy: such an
application may create windows (a Prohibited one may not), and it gets no Dock icon and is never made active here.

An action never waits for the pointer's motion. ``approach`` makes every judgment, starts the fade and the glide to
the action point and returns with the first frame already drawn; ``tick`` carries the motion out from the clock, a
display frame at a time while ``wake_s`` asks for one (the main thread's owner calls it that often), and a late tick
lands where the pointer should be by then. The press colour is drawn once the pointer has arrived, so the tap is at
the point, and kept ``PRESS_S``; ``press`` and ``release`` only mark it, and the resting colour returns on a tick.

It sits directly above its target window: a window-list read must show it above the target with no other window
between the two crossing its frame (``placement``). Only while transparent can it retry ordering above the target,
or at the front of the normal level if unlisted. A visible pointer hides instead of risking a flash over the
intervening window. AppKit may hand an ordering request to the window server only when the run loop turns, so a read
that follows one is taken after a display frame and repeated until the panel is listed (at most ``SETTLE_S``, the one
wait that remains); a panel never listed is hidden with what AppKit and the window server each say of it
(``take_in``). ``shown`` comes only from such a read, taken before the action: it is window-server evidence, never
proof that pixels reached the display. The same read is taken before anything is shown or moved: a hidden panel, or
one leaving another window, is judged at alpha 0; one in sight keeps its frame until that read has cleared its new
one; a glide's whole sweep and the point, and a followed target's new frame, must be clear first, and a blocked way
is not travelled. A motion still under way when the next action comes is taken up where it stands. When a motion
ends a further read hides the pointer if a window has come between since; a look every ``TRACK_S`` follows a moved or
resized target or hides; after ``IDLE_S`` without an action the pointer fades out. The tip stays inside its target:
an action point outside the window's bounds hides the pointer (the receipt's reason is ``point_outside_target``), as
does a resize that leaves the tip outside them, and a glide that would start outside jumps. A hide turns the run loop
once, because nothing else may turn it before the next call. Residual, by design and disclosed: each judgment is one
list read, so a window that moves into the way, or a target that moves or shrinks, between two reads (during a motion
of at most 0.52 s, or between two looks) can leave the pointer over another window until the next read; and only the
tip is held to the target, so near an edge the arrow, capsule and shadow can reach past it.

Nothing here decides an action. The visual outcome is reported beside the action's own outcome, and a pointer that
fails, stalls or is hidden never blocks, repeats or changes an action. A cancellation seen while the pointer is
judged stops an action before anything is sent; a motion already started belongs to no call, and the server sets a
call's cancel signal as the call ends, so it is never consulted again.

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
PRESS_S = 0.12  # --motion-tone: the press colour is held at least this long, from the arrival
FRAME_S = 1 / 60  # a display frame: the tick cadence while a motion is under way, and the look-ahead of its first frame
SETTLE_S = 0.1  # how long one judgment waits, a display frame at a time, for an ordered panel to be listed
TRACK_S = 0.25  # the look between actions, and the tick cadence at rest
IDLE_S = 5.0  # without an action for this long the pointer fades out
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


def _holds(rect: tuple[float, ...] | None, point: tuple[float, float]) -> bool:
    """Whether ``point`` lies inside ``rect`` (its right and bottom edges are outside); an unread one holds nothing."""
    return rect is not None and all(rect[i] <= point[i] < rect[i] + rect[i + 2] for i in (0, 1))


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
    return {"status": "above_target", **({"covered": True} if overlaid(rows, marker, frame) else {})}


def overlaid(rows: list[dict[str, Any]], marker: int, rect: tuple[float, ...]) -> bool:
    """Whether a drawn window listed above the marker crosses ``rect``: a marker there is partly or wholly behind it.
    Call it only for a list that holds the marker."""
    above = rows[:[row.get("id") for row in rows].index(marker)]
    return any(row.get("alpha") != 0 and _crosses(row.get("bounds"), rect) for row in above)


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
    monotonic seconds; ``pump(seconds)`` services the main run loop for up to that long. Here it only lets the window
    server take a panel in, a display frame at a time, and hands a change over (``pump(0)``): nothing waits on a
    motion. A fade, a glide and a press colour are steps of ``tick``, which the owner of the main thread calls every
    ``wake_s()`` seconds while the pointer is visible."""

    def __init__(self, panel_factory: Callable[[], Any], list_windows: Callable[[], list[dict[str, Any]] | None],
                 clock: Callable[[], float], pump: Callable[[float], None]) -> None:
        self._factory, self._list, self._clock, self._pump = panel_factory, list_windows, clock, pump
        self._panel: Any = None
        self.problem = ""
        self.visible = False
        self.window_id: int | None = None
        self.point: tuple[float, float] | None = None  # the tip it is at or going to, global top-left points
        self._local: tuple[float, float] | None = None  # the tip relative to the target's origin
        self._target_bounds_seen: tuple[float, ...] | None = None  # as ``_local`` was last taken from them
        self._layout: dict[str, Any] | None = None  # the layout at rest at ``point``, set when the pointer arrives
        self._alpha = 0.0  # the alpha last put on the panel
        self._motion: dict[str, Any] | None = None  # the fade and glide, or the fade-out, ``tick`` is carrying out
        self._tap: dict[str, Any] | None = None  # a press: ``shown`` once its colour is drawn, ``released`` once over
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
        """Start the pointer toward ``point`` over ``window_id`` for an action -> visual facts, or None when the call
        was cancelled while the pointer was being judged (then nothing may be sent and nothing of it is left shown).

        Returns once the judgments are made and the motion has begun; the motion itself is ``tick``'s. A pointer
        already shown over this window glides from where it stands, also when an earlier motion is still under way;
        one that faded out over it first fades in where it was; otherwise it fades in at the point. The planned fade
        and glide together are at most half of ``budget_s`` (the time left to the call); ``glide_ms`` and ``fade_ms``
        report them. The only wait is the window server's, to list a panel being taken in (at most ``SETTLE_S``);
        ``take_in`` reports a panel a read made at once missed.

        Nothing is shown or moved before the rule allows it: a hidden panel, or one shown over another window, is
        placed and judged at alpha 0; one shown over this window is judged where it stands and takes its new layout
        (whose capsule may have changed sides) only after that read; and a glide's whole sweep (``sweep``) and the
        point must be clear of every window listed between the panel and the target in that same read. A blocked path
        is not travelled: the pointer disappears and fades in at the point (``path: jumped``), as it does when the tip
        it stands at is no longer inside the target; a blocked point, or one outside the target (the end of
        ``scroll_to_visible``), shows nothing. The status comes from that read (``covered``: a window above the panel
        crosses the point). A read made when the motion ends hides the pointer if a window has come into the way
        during it (at most 0.52 s), and follows or hides one whose target has moved or been resized."""
        began = self.last_action = self._clock()
        self._take_in = None
        try:
            if cancelled():
                return None
            panel = self._surface()
            if panel is None:
                return self._facts("unavailable")
            target_bounds = self._target_bounds(self._rows(), window_id)
            if target_bounds is None:
                self.hide()
                return self._facts("hidden", reason="target_unlisted")
            if not _holds(target_bounds, point):  # it would be painted over whatever lies beside the window
                return self._hidden({"status": "point_outside_target"})
            here, alpha = self._standing()
            same = self.window_id == window_id and here is not None
            if same and not self.visible and self._local is not None:  # a faded pointer keeps its spot of the window
                here = (target_bounds[0] + self._local[0], target_bounds[1] + self._local[1])
            shown = self.visible and same and alpha > 0  # in sight over this window: it keeps its frame until the read
            start = here if same else point
            plan = layout(point, target_bounds, panel.label_width())
            begin = self._frame_at(start, plan, 0.0)
            if not shown:
                self._motion = self._tap = self._pressed_at = None
                panel.set_alpha(0.0)  # judged before anyone can see it, here or still over another window
                self._alpha = 0.0
                panel.draw({**plan, "frame": begin}, pressed=False)
                self.ordering = "above_target"
                panel.order_above(window_id)
            self.visible, self.window_id = True, window_id
            # A shown panel is already listed where it stands; one being taken in is read after the run loop turns.
            rows, verdict = self._judge(window_id, ordered=not shown)
            if verdict["status"] != "above_target":
                return self._hidden(verdict)
            if cancelled():  # the last look before the pointer is shown or moved
                if not shown:
                    self.hide(keep_point=same)
                return None
            bounds = self._target_bounds(rows, window_id)  # as the clearing read has them: it may have been resized
            if bounds is None:
                return self._hidden({"status": "target_bounds_unavailable"})
            if not _holds(bounds, point):
                return self._hidden({"status": "point_outside_target"})
            moved = bounds != target_bounds
            if moved:  # it moved or was resized between the two reads: lay it out for the window as it is
                plan = layout(point, bounds, panel.label_width())
                begin = self._frame_at(start, plan, 0.0)
            room = max(0.0, budget_s / 2 - (self._clock() - began))
            alpha0 = alpha if shown else 0.0
            fade = min(FADE_S * (1.0 - alpha0), room)
            glide = min(glide_s(math.dist(start, point)), max(0.0, room - fade)) if same else 0.0
            path: dict[str, Any] = {}
            if self._take_in is not None and not self._take_in["at_once"]:
                path["take_in"] = dict(self._take_in)
            # Both ends inside the window keep the whole straight way of the tip inside it. A start outside jumps even
            # with no time to glide: the pointer would still fade in there.
            jump = not _holds(bounds, start) or (
                glide > 0 and blocker(rows, panel.number(), window_id, sweep(begin, plan["frame"])) is not None)
            if jump:  # the way starts outside the window or crosses one it may not cover: none of it is travelled
                start, glide, alpha0, fade = point, 0.0, 0.0, min(FADE_S, room)
                path["path"] = "jumped"
            way = blocker(rows, panel.number(), window_id, plan["frame"])
            if way is not None:
                return self._hidden({"status": "occluded", "by": way.get("id")})
            covered = overlaid(rows, panel.number(), plan["frame"])
            self._motion = self._tap = self._pressed_at = None  # the last action's motion and press end with this one
            if jump:
                panel.set_alpha(0.0)
                self._alpha = 0.0
                panel.move(plan["frame"])
            if shown or moved:  # its new layout, only where this read has just cleared: the glide's start, else the point
                panel.draw({**plan, "frame": begin if glide > 0 else plan["frame"]}, pressed=False)
            self._set_tip(point, bounds)
            self._start(start, alpha0, fade, glide, plan)
            return self._facts("covered" if covered else "shown", at=[round(point[0], 1), round(point[1], 1)],
                               glide_ms=round(glide * 1000), fade_ms=round(fade * 1000), **path)
        except Exception as exc:  # noqa: BLE001 - the pointer failed; the action goes on without it
            self.hide()
            return self._facts("unavailable", problem=f"{type(exc).__name__}: {exc}")

    def _set_tip(self, point: tuple[float, float], target_bounds: tuple[float, ...]) -> None:
        self.point = point
        self._target_bounds_seen = target_bounds
        self._local = (point[0] - target_bounds[0], point[1] - target_bounds[1])

    @staticmethod
    def _frame_at(start: tuple[float, float], plan: dict[str, Any], progress: float) -> tuple[float, ...]:
        x, y, w, h = plan["frame"]
        sx, sy = start[0] - plan["tip"][0], start[1] - plan["tip"][1]
        return (sx + (x - sx) * progress, sy + (y - sy) * progress, w, h)

    # -- the motion --------------------------------------------------------------------------------------------

    def wake_s(self) -> float:
        """How long the owner of the main thread may wait before the next ``tick``: one display frame while a fade,
        a glide or a press colour is under way, ``TRACK_S`` (the look between actions) otherwise."""
        return FRAME_S if self._busy() else TRACK_S

    def _busy(self) -> bool:
        tap = self._tap
        return self._motion is not None or (tap is not None and tap["shown"] and tap["released"])

    def _standing(self) -> tuple[tuple[float, float] | None, float]:
        """The tip and the alpha the panel stands at: what was last put on it, so a motion under way is taken up
        where it is and a hidden pointer from where it was left."""
        if not self.visible:
            return self.point, 0.0
        motion = self._motion
        if motion is not None and motion["kind"] == "in":
            frame = motion.get("frame")
            if frame is None:  # still at the layout's start, fading in
                return motion["start"], self._alpha
            tip = motion["plan"]["tip"]
            return (frame[0] + tip[0], frame[1] + tip[1]), self._alpha
        return self.point, self._alpha

    @staticmethod
    def _sample(motion: dict[str, Any], now: float) -> tuple[float, tuple[float, ...] | None, bool]:
        """(alpha, frame or None, done) of a motion at ``now``, a pure function of the clock: a late tick lands where
        the pointer should be by then. The fade comes first, then the glide, each on the sheet curve; ``frame`` is
        None while there is nothing to move."""
        # The first incoming frame is already one frame ahead. A main-loop pump can tick again before then.
        elapsed = max(FRAME_S if motion["kind"] == "in" else 0.0, now - motion["began"])
        if motion["kind"] == "out":
            progress = min(1.0, elapsed / FADE_S)
            return motion["alpha0"] * (1.0 - ease(progress)), None, progress >= 1.0
        fade, glide, alpha0 = motion["fade"], motion["glide"], motion["alpha0"]
        alpha = alpha0 + (1.0 - alpha0) * ease(min(1.0, elapsed / fade)) if fade > 0 else 1.0
        frame = None
        if glide > 0:
            progress = min(1.0, max(0.0, (elapsed - fade) / glide))
            frame = Pointer._frame_at(motion["start"], motion["plan"], ease(progress))
        return alpha, frame, elapsed >= fade + glide

    def _render(self, motion: dict[str, Any], now: float) -> bool:
        """Put the motion's state at ``now`` on the panel -> whether the motion is over."""
        alpha, frame, done = self._sample(motion, now)
        if alpha != self._alpha:
            self._panel.set_alpha(alpha)
            self._alpha = alpha
        if frame is not None and frame != motion.get("frame"):
            self._panel.move(frame)
            motion["frame"] = frame
        return done

    def _start(self, start: tuple[float, float], alpha0: float, fade: float, glide: float,
               plan: dict[str, Any]) -> None:
        """Begin the fade and the glide. The first frame is drawn at once, as it would stand one display frame on, so
        the pointer is in view before the action goes out whatever the cadence of the ticks that follow."""
        now = self._clock()
        motion = self._motion = {"kind": "in", "began": now, "alpha0": alpha0, "fade": fade, "glide": glide,
                                 "start": start, "plan": plan}
        if self._render(motion, now):  # a short motion can already be there on its first frame
            self._motion = None
            self._arrive(plan, now, judge=False)
        self._pump(0)

    def _arrive(self, plan: dict[str, Any], now: float, *, judge: bool = True) -> None:
        """A motion's end: opaque, at the point, at rest. The look taken now (``_stay_on_target``) catches what changed
        since the read that cleared the way; a press that waited for the arrival is drawn."""
        panel = self._panel
        if self._alpha != 1.0:
            panel.set_alpha(1.0)
            self._alpha = 1.0
        panel.move(plan["frame"])  # exactly at the point, whatever the last step's rounding left
        self._layout = plan
        self.last_action = now
        self.next_look = now + TRACK_S
        if judge:
            self._stay_on_target()
        if self._tap is not None and not self._tap["shown"]:  # a hide has dropped it
            self._press_now(now)

    def _press_now(self, now: float) -> None:
        self._panel.draw(self._layout, pressed=True)
        self._tap["shown"] = True
        self._pressed_at = now

    def _rest(self, now: float) -> None:
        """The resting colour, once the press colour has been seen for ``PRESS_S``."""
        self._tap = self._pressed_at = None
        self._panel.draw(self._layout, pressed=False)
        self.last_action = now
        self.next_look = now + TRACK_S

    def press(self, *, beat: bool = True) -> None:
        """Draw a short acknowledgement of an admitted Accessibility action, even during a glide.

        It is a visual indicator only; no pointer is moved and no keyboard or mouse events are posted.
        If requested, let the panel update immediately on the current run-loop turn.
        """
        if not self.visible or self._panel is None or (self._motion is None and self._layout is None):
            return
        try:
            self._tap = {"shown": False, "released": False}
            if self._motion is None:
                self._press_now(self._clock())
                if beat:
                    self._pump(0)
        except Exception:  # noqa: BLE001
            self.hide()

    def release(self) -> None:
        """The action is over: the press colour ends once it has been seen for ``PRESS_S``, on the tick that finds
        the time up (here, if it already is). Never waits."""
        tap = self._tap
        if tap is None:
            return
        tap["released"] = True
        now = self._clock()
        self.last_action = now
        self.next_look = now + TRACK_S
        try:
            if tap["shown"] and now - self._pressed_at >= PRESS_S:
                self._rest(now)
        except Exception:  # noqa: BLE001
            self.hide()

    # -- between actions ---------------------------------------------------------------------------------------

    def tick(self) -> None:
        """One step while shown: carry the motion and the press colour on to now; otherwise, every ``TRACK_S``,
        follow a moved or resized target, hide when it is gone, covered or leaves the tip outside, fade out when
        idle."""
        if not self.visible or self._panel is None:
            return
        now = self._clock()
        try:
            if self._advance(now) or not self.visible or now < self.next_look:
                return
            self.next_look = now + TRACK_S
            self._look(now)
        except Exception:  # noqa: BLE001
            self.hide()

    def _advance(self, now: float) -> bool:
        """Bring the motion and the press colour up to ``now`` -> whether more steps are due."""
        changed = False
        motion = self._motion
        if motion is not None:
            changed = True
            if self._render(motion, now):
                self._motion = None
                if motion["kind"] == "out":
                    self.hide(keep_point=True)
                else:
                    self._arrive(motion["plan"], now)
        tap = self._tap
        if self.visible and tap is not None and tap["shown"] and tap["released"] and now - self._pressed_at >= PRESS_S:
            self._rest(now)
            changed = True
        if changed:
            self._pump(0)  # AppKit hands the step's changes to the window server as the run loop turns
        return self.visible and self._busy()

    def _look(self, now: float) -> None:
        if now - self.last_action >= IDLE_S:
            self._motion = {"kind": "out", "began": now, "alpha0": self._alpha}  # ticks fade it, then it goes
            return
        self._stay_on_target()

    def _stay_on_target(self) -> None:
        """One look at a pointer that has arrived: follow a target that moved or was resized; hide when it is gone, no
        longer holds the tip, or a window has come between."""
        rows = self._rows()
        bounds = self._target_bounds(rows, self.window_id)
        if bounds is None:
            self.hide()
            return
        if bounds != self._target_bounds_seen and self._local is not None and self._layout is not None:
            point = (bounds[0] + self._local[0], bounds[1] + self._local[1])
            if not _holds(bounds, point):
                self.hide()
                return
            plan = layout(point, bounds, self._panel.label_width())
            # The new frame is judged on this read before the panel moves there.
            if (placement(rows, self._panel.number(), self.window_id)["status"] != "above_target"
                    or blocker(rows, self._panel.number(), self.window_id, plan["frame"]) is not None):
                self.hide()
                return
            self._layout = plan
            self._panel.draw(self._layout, pressed=bool(self._tap and self._tap["shown"]))
            self._panel.move(self._layout["frame"])
            self._set_tip(point, bounds)
            rows = self._rows()  # as the panel stands after the move
        if placement(rows, self._panel.number(), self.window_id)["status"] != "above_target":
            self.hide()

    def hide(self, *, keep_point: bool = False) -> None:
        """Take the pointer off screen; ``keep_point`` lets the next action over the same window glide from here.
        One turn of the run loop, which waits for nothing, hands the order-out to the window server now: once nothing
        is shown the owner of the main thread may sleep until the next call."""
        self.visible = False
        self._motion = self._tap = self._pressed_at = None
        if not keep_point:
            self.point = self.window_id = self._local = self._target_bounds_seen = None
        if self._panel is not None:
            try:
                self._panel.order_out()
                self._pump(0)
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
