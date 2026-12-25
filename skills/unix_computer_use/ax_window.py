"""One application window held by its Accessibility element: bound once, then proven to be that same element.

``HeldWindow.bind`` selects one window of one process and retains its element. Every later use first finds that very
element (``_AX.same_element``) in the application's current ``AXWindows``; nothing is ever selected again. A renamed
window stays the held one, another window under the old title does not, and no doubt falls back to the focused or the
main window.

``{"title": ...}`` binds through public Accessibility alone: no window number is read, trusted or reported
(``begin(capture='none')``). ``{"window_id": ...}`` serves the click controller of an image session, whose window
ScreenCaptureKit knows by number; that session's actions and tree reads still look the number up in each call. The only
link from the number to an Accessibility element is ``_AXUIElementGetWindow``, an undocumented symbol that some macOS
versions do not offer; without its answer there is no binding, and no title or position stands in.

Callers run on the session server's main thread. ``element`` is borrowed: retain it before handing it to a verb that
consumes a retain, as ``read`` and ``act`` do here.
"""

from __future__ import annotations

from typing import Any, Callable

ROOT = "AXWindows"  # where every held element was found: the read's root kind, as macos_native.op_tree names it
_INVALID = -25202  # kAXErrorInvalidUIElement: this element no longer exists


class HeldWindow:
    def __init__(self, native: Any, ax: Any, pid: int, app: Any, element: Any, facts: dict[str, Any], exposure: dict[str, Any],
                 numbered: bool) -> None:
        self._native, self.ax, self.pid, self._app, self.element = native, ax, pid, app, element
        self.title, self.exposure, self._numbered = facts.get("title"), exposure, numbered

    @classmethod
    def bind(cls, native: Any, ax: Any, pid: int, want: dict[str, Any], *, budget_s: float,
             cancelled: Callable[[], bool] = lambda: False) -> tuple["HeldWindow | None", dict[str, Any]]:
        """The one window ``want`` names exactly -> (held, {}) or (None, the refusal); every reference is accounted for."""
        numbered = "window_id" in want
        app = ax.AXUIElementCreateApplication(int(pid))
        try:
            ax.set_timeout(app, _patience(budget_s))
            if cancelled():
                return None, {"reason": "cancelled", "error": "Cancelled before the window was bound."}
            exposure = ax.request_manual_accessibility(app)
            element, facts, refusal = native.pick_window(ax, app, want, include_window_id=numbered)
            if refusal:
                only = {} if numbered else {"note": "without screen capture a window is named by its exact title only"}
                return None, {"ax_exposure": exposure, **refusal, **only}
            held = cls(native, ax, int(pid), app, element, facts, exposure, numbered)
            app = None
            return held, {}
        finally:
            if app is not None:
                ax.CFRelease(app)

    def same(self, other: "HeldWindow") -> bool:
        return bool(self.ax.same_element(self.element, other.element))

    def presence(self, budget_s: float) -> str:
        """'' while the application lists this very element now, else why it cannot be used: ``window_gone`` only when
        the element itself answers that it no longer exists (a window on another Space may simply not be listed).

        Asked right before each use of the element, it gives this question and what the caller then asks inside the
        window (``_AX.set_timeout``) the caller's own messaging timeout, never one an earlier call left behind."""
        self.ax.set_timeout(self._app, _patience(budget_s))
        refs, err = self.ax.window_refs(self._app)
        try:
            if err != 0:  # no answer about the window, or no right to ask any more
                try:
                    trusted = self.ax.AXIsProcessTrusted()
                except Exception:  # noqa: BLE001 - an unavailable permission read cannot prove denial
                    trusted = None
                if trusted is None:
                    return "accessibility_unavailable"
                return "window_lookup_unavailable" if trusted else "accessibility_untrusted"
            if any(self.ax.same_element(ref, self.element) for ref in refs):
                return ""
        finally:
            for ref in refs:
                self.ax.CFRelease(ref)
        _role, err = self.ax.attr(self.element, "AXRole")
        return "window_gone" if err == _INVALID else "window_unlisted"

    def frame(self, walked: dict[str, Any]) -> dict[str, Any]:
        """A walk of this window in ``op_tree``'s shape: the same identity for a read and for an action's last walk.
        ``window`` is the title that walk observed (None when unread), never the one held since ``begin``."""
        seen = (walked.get("nodes") or [{}])[0]
        return {**walked, "pid": self.pid, "root": ROOT, "window": seen.get("title")}

    def read(self, *, max_nodes: int, text_limit: int, deadline: float, now: Callable[[], float],
             clipped_text=None) -> dict[str, Any]:
        self.ax.set_timeout(self._app, _patience(deadline - now()))
        walked = self._native.observe_window(
            self.ax, self.ax.CFRetain(self.element), max_nodes=max_nodes, deadline=deadline, include_web=True,
            text_limit=text_limit, now=now, include_window_id=self._numbered, clipped_text=clipped_text)
        return {**self.frame(walked), "ax_exposure": self.exposure}

    def act(self, do: str, select: dict[str, Any], *, max_nodes: int, deadline: float, now: Callable[[], float],
            check_context: Callable[[dict[str, Any]], str] | None = None, **gates: Any) -> dict[str, Any]:
        """``macos_native.op_act``'s receipt for the held element. ``gates`` are ``act_in_window``'s own."""
        receipt: dict[str, Any] = {"pid": self.pid, "do": do}
        selector, error = self._native.parse_selector(select)
        if error:
            return {**receipt, "ok": False, "reason": "bad_selector", "dispatched": False, "error": error}
        receipt["select"] = {key: value for key, value in selector.items() if key not in ("text", "include_web")}
        receipt["front_before"] = self._native.front_app() or None
        self.ax.set_timeout(self._app, _patience(deadline - now()))
        if check_context is not None:
            gates["check_context"] = lambda walked: check_context(self.frame(walked))
        window = self._native._window_facts(self.ax, self.element, ROOT, include_window_id=False)
        receipt.update(self._native.act_in_window(
            self.ax, self.ax.CFRetain(self.element), selector, do, max_nodes=max_nodes, deadline=deadline, now=now, **gates))
        front = self._native.front_app() or None
        return {**receipt, "window": window, "ax_exposure": self.exposure, "front_after": front,
                "target_in_front": front.get("pid") == self.pid if isinstance(front, dict) else None}

    def close(self) -> None:
        """Release both references, once."""
        element, self.element = self.element, None
        app, self._app = self._app, None
        for ref in (element, app):
            if ref is not None:
                self.ax.CFRelease(ref)


def _patience(seconds: float) -> float:
    """The messaging timeout for one Accessibility call: a slow application may not spend the whole budget at once."""
    return min(1.0, max(0.1, seconds))
