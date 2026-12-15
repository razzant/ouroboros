"""One ScreenCaptureKit stream of one exact macOS window that keeps its latest complete frame.

``WindowSessions`` is what the task's MCP server (``window_session_server.py``) calls: ``begin`` selects one window
of one application once and starts one stream of it, ``frame`` hands out the held image with what the stream has said
since, ``release`` ends it. Nothing here runs at import; PyObjC and ScreenCaptureKit are touched by ``begin`` alone.

Selection is the one-shot capture's (``macos_capture``: the launch-free resolver, the window naming rule,
``select_window``, the prompt-free Screen Recording preflight, ``await_handler``) and happens once: the stream stays
bound to that window object, and a title is never looked up again. The stream is bounded: at most ``MAX_WIDTH`` x
``MAX_HEIGHT`` pixels (the screenshot default), 5 fps, four surfaces, no cursor, no audio;
the store holds ONE sample buffer, the last that carried an image.

A frame's display time (arrival time when absent, the basis named) and the stream's latest report are separate.
Idle retains the prior image. Any other report without a readable image drops it: ``blank``, ``suspended``,
``stopped``, an image or sample this code cannot read, ``callback_error`` and ``inactive``
(``streamDidBecomeInactive:``, macOS 15.2+). A later complete sample cannot revalidate an image that was dropped
during encoding. A stream that ended, by ``release`` or by the system (``stream:didStopWithError:``), is never
restarted here.

``begin`` starts no capture unless WindowServer lists the selected window for its owner PID. Confirmed disappearance
closes delivery for good (``window_gone``) and issues one native stop, in that call or in ``idle_check``; a later
unanswered lookup or a window reusing the id restores nothing. An unreadable lookup withholds the frame for that
call and is never proof of destruction. ``SCWindow.isOnScreen`` (``window.on_screen``) is reported as listed and
decides nothing here: a hidden window reads false too. Only release frees the session slot, and only with native
stop evidence. The store cannot reopen after an end, though it still records a later native terminal witness.

Calls, idle checks and the input session's pointer (``macos_cursor``) run on the main thread. It services its run
loop on entering ``frame``, ``act``, ``click`` and ``release`` and while a call waits; between calls, only while the
pointer is shown. Samples arrive on their own serial queue. Which queue ScreenCaptureKit uses for the delegate's
calls is not known here: were it the main queue, a system stop would be taken in when a call next services the run
loop, and its ``stop.age_ms`` would count from then. ImageIO writes to a file because use of bytes(NSData) retained
one copy of each encoded frame under PyObjC 12.2.1.

``begin(input=true)`` lets the session act on its window: ``act`` presses or sets the value of one element through
its own Accessibility interface (``macos_native.op_act``), and ``click`` posts one routed left click
(``macos_window_input``) once a qualified route exists. Before either, the pointer moves to the action point; its
facts are reported beside the action's own. Every end of the session hides the pointer.
"""

from __future__ import annotations

import datetime
import importlib.util
import os
import pathlib
import secrets
import shutil
import sys
import tempfile
import time
from typing import Any, Callable

MAX_WIDTH, MAX_HEIGHT = 1280, 800  # plugin._MAX_IMAGE_W/H: a session frame is never larger than a default screenshot
START_TIMEOUT_MS = 8000  # one budget for the window listing and the stream's start
STOP_TIMEOUT_MS = 3000
SHUTDOWN_STOP_MS = 1500  # at the server's end: inside the host's two-second wait for its exit
WAIT_MS_MAX = 10000
BEGIN_OPTIONS = ("app", "window", "input")
FRAME_OPTIONS = ("after_seq", "wait_ms")
ACT_OPTIONS = ("do", "select", "text", "watch")
ACT_SELECT = ("role", "label", "identifier", "nth", "include_web")  # the window is the session's own
TRACK_S = 0.25  # how often a shown pointer is looked at between calls (macos_cursor.TRACK_S)
IDLE_S = 2.0  # how often the server's idle look checks for a destroyed window otherwise
_NOT_STOPPABLE = -3808  # SCStreamErrorAttemptToStopStreamState: the stream was not running when asked to stop
_LOOKUP_SLICE_S = 0.5  # a long wait re-looks at the window server at most this often
_NOTE = ("Capture-only: one window's pixels, not display coordinates. No observation_id is supplied and no input "
         "tool may use this image's coordinates.")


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


frames = load_capture("window_samples.py")
capture = frames.capture
mac_input = load_capture("mac_input.py")  # standard library only


def stream_size(width: int, height: int, max_width: int = MAX_WIDTH, max_height: int = MAX_HEIGHT) -> tuple[int, int]:
    """The window's pixels fitted inside the bound by one factor for both sides, never enlarged. (0, 0) = none."""
    if width < 1 or height < 1:
        return 0, 0
    shrink = min(1.0, max_width / width, max_height / height)
    return max(1, round(width * shrink)), max(1, round(height * shrink))


def parse_begin(raw: Any) -> tuple[dict[str, Any], str]:
    """``begin``'s arguments -> ({app, want}, error); nothing is resolved here."""
    if not isinstance(raw, dict):
        return {}, "arguments must be an object"
    unknown = sorted(set(raw) - set(BEGIN_OPTIONS))
    if unknown:
        return {}, f"unknown argument(s) {unknown}; known: {list(BEGIN_OPTIONS)}"
    app = raw.get("app")
    if not isinstance(app, str) or not app.strip():
        return {}, "app is required: the application that owns the window"
    want, error = capture.window_selector(raw.get("window"))
    if error:
        return {}, error
    if type(raw.get("input", False)) is not bool:
        return {}, "input must be a boolean"
    return {"app": app, "want": want, **({"input": True} if raw.get("input") else {})}, ""


def parse_frame(raw: Any) -> tuple[dict[str, Any], str]:
    """``frame``'s arguments -> ({after_seq or None, wait_ms}, error); the wait is clamped to ``WAIT_MS_MAX``."""
    if not isinstance(raw, dict):
        return {}, "arguments must be an object"
    unknown = sorted(set(raw) - set(FRAME_OPTIONS))
    if unknown:
        return {}, f"unknown argument(s) {unknown}; known: {list(FRAME_OPTIONS)}"
    out: dict[str, Any] = {}
    for key, default in (("after_seq", None), ("wait_ms", 0)):
        value = raw.get(key, default)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            return {}, f"{key} must be a non-negative integer"
        out[key] = value
    out["wait_ms"] = min(out["wait_ms"] or 0, WAIT_MS_MAX)
    return out, ""


def parse_act(raw: Any) -> tuple[dict[str, Any], str]:
    """``act``'s arguments -> ({do, select}, error), the selector in ``macos_native.parse_selector``'s shape without
    a window (the session's own window is added by the caller); nothing is resolved here."""
    if not isinstance(raw, dict):
        return {}, "arguments must be an object"
    unknown = sorted(set(raw) - set(ACT_OPTIONS))
    if unknown:
        return {}, f"unknown argument(s) {unknown}; known: {list(ACT_OPTIONS)}"
    do = raw.get("do")
    if 'watch' in raw and not frames.region(raw['watch']):
        return {}, 'watch needs x, y, width (1..320), height (1..200), wait_ms (0..2000)'
    if do not in ("press", "set_value"):
        return {}, "do must be press or set_value"
    select = raw.get("select")
    if not isinstance(select, dict):
        return {}, "select must be an object naming the element by role, label and/or identifier (nth, include_web)"
    extra = sorted(set(select) - set(ACT_SELECT))
    if extra:
        return {}, f"select: unknown field(s) {extra}; known: {list(ACT_SELECT)} (the window is the session's own)"
    text = raw.get("text")
    if do == "set_value" and not isinstance(text, str):
        return {}, "set_value needs text as a string: pass an empty string to clear the field"
    if do == "press" and text is not None:
        return {}, "text belongs to set_value only"
    return {"do": do, "select": {**select, **({"text": text} if do == "set_value" else {})}}, ""


def _refusal(reason: str, error: str, **extra: Any) -> dict[str, Any]:
    return mac_input.with_refusal({"ok": False, "reason": reason, "error": error, **extra})


def _grant_stop(facts: dict[str, Any]) -> dict[str, Any]:
    """A stream the system ended for a missing grant (SCStreamError -3801) carries the structured refusal a denied
    start carries: the owner must allow Screen Recording before a new session can work."""
    stop = facts.get("stop") if isinstance(facts.get("stop"), dict) else {}
    return mac_input.permission_refusal("screen_recording") if stop.get("reason") == "screen_recording_denied" else {}


class WindowSessions:
    """``begin`` / ``frame`` / ``release`` for at most one window stream at a time (the module docstring's contract).

    Each answer is ``(facts, png)``: ``png`` is the image's bytes only when the facts say ``image: true``. The
    server's jobless moments may call ``idle_check``, which ends a session whose window is proven destroyed — the
    same proof, and the same single bounded stop, a ``frame`` call would apply."""

    def __init__(self, *, native: Any = None, bridge_factory: Callable[[], Any] = frames.StreamBridge,
                 clock: Callable[[], float] = time.monotonic, mac_version: Callable[[], int | None] = capture.mac_major,
                 platform: str = sys.platform) -> None:
        self._native, self._bridge_factory, self._clock = native, bridge_factory, clock
        self._mac_version, self._platform = mac_version, platform
        self._bridge: Any = None
        self._loaded = False
        self._ax = None  # one native binding and its fixed CFString cache for this server process
        self.poll_preview = None
        self._session: dict[str, Any] | None = None
        self._scratch: str | None = None
        self._input: Any = None
        self._pointer: Any = None  # macos_cursor.Pointer, made on the first action and kept for the process

    # -- begin --------------------------------------------------------------------------------------------------

    def begin(self, raw: Any, cancelled=lambda: False) -> tuple[dict[str, Any], None]:
        """Select one window of one application and start its stream; no image is returned."""
        if self._platform != "darwin":
            return _refusal("unsupported_platform", f"a window session is local macOS {capture.MIN_MACOS}+ only "
                            f"(this is {self._platform})"), None
        major = self._mac_version()
        if major is None or major < capture.MIN_MACOS:
            return _refusal("unsupported_os", f"a window session needs macOS {capture.MIN_MACOS} or later"), None
        if self._native is None:
            self._native = capture.load_native()
        spec, error = parse_begin(raw)
        if error:
            return _refusal("bad_option", error), None
        if self._session is not None:
            return _refusal("session_exists", "this task already holds a window session; release it before beginning "
                            "another", session=self._identity(self._session)), None
        target, refusal = self._native.resolve_target(spec["app"])
        if refusal:
            return {**refusal, "ok": False}, None
        bridge, refusal = self._ready_bridge(target)
        if refusal:
            return refusal, None
        route = load_capture("macos_route.py") if spec.get("input") else None
        return self._start(bridge, target, spec["want"], route=route, cancelled=cancelled), None

    def _ready_bridge(self, target: dict[str, Any]) -> tuple[Any, dict[str, Any] | None]:
        """The loaded bridge, once this process holds the Screen Recording grant; nothing is asked without it."""
        if self._bridge is None:
            try:
                self._bridge = self._bridge_factory()
            except ImportError as exc:
                return None, _refusal("capture_unavailable", f"PyObjC is not available to this interpreter ({exc})", app=target)
        grant = self._bridge.screen_recording()
        if grant != "granted":
            return None, _refusal("screen_recording_denied", "this process holds no Screen Recording grant; nothing was "
                                  "asked or captured", app=target, permissions={"screen_recording": grant})
        if not self._loaded:
            try:
                problem = self._bridge.load()
            except Exception as exc:  # noqa: BLE001 - a framework this PyObjC cannot bind is a refusal, not a crash
                problem = f"{type(exc).__name__}: {exc}"
            if problem:
                return None, _refusal("capture_unavailable", problem, app=target)
            self._loaded = True
        return self._bridge, None

    def _start(self, bridge: Any, target: dict[str, Any], want: dict[str, Any], *, route: Any = None, cancelled=lambda: False) -> dict[str, Any]:
        birth = route.process_birth(target["pid"]) if route is not None else None
        running = self._running_app(target['pid']) if route is not None and birth is None else None
        clock = self._clock
        started = clock()
        deadline = started + START_TIMEOUT_MS / 1000

        def failed(stage: str, arrived: bool, err: Any, **extra: Any) -> dict[str, Any]:
            if not arrived:
                return _refusal("capture_timeout", f"no ScreenCaptureKit answer within the {START_TIMEOUT_MS} ms the "
                                "listing and the start share", stage=stage, app=target, **extra)
            facts = capture._error_facts(err if err is not None else "no result and no error")
            declined = (facts.get("error_domain"), facts.get("error_code")) == capture._TCC_DECLINED
            return mac_input.with_refusal({"ok": False, "reason": "screen_recording_denied" if declined else "capture_failed",
                                           "stage": stage, "app": target, **extra, **facts})

        arrived, content, err = capture.await_handler(bridge.shareable_content, deadline, pump=bridge.pump, clock=clock)
        if not arrived or err is not None or content is None:
            return failed("shareable_content", arrived, err)
        rows = [(window, bridge.window_facts(window)) for window in bridge.windows(content)]
        window, facts, refusal = capture.select_window(rows, int(target["pid"]), want)
        if refusal:
            return {"ok": False, "app": target, **refusal}
        listed = self._listed(facts["window_id"], target["pid"])
        if listed is not True:
            reason = "window_not_found" if listed is False else "window_lookup_unavailable"
            return _refusal(reason, "WindowServer did not confirm this window for the selected process; "
                            "no capture started", app=target, window=facts)
        content_filter = bridge.content_filter(window)
        width_pt, height_pt, scale = bridge.content_size(content_filter)
        width, height = stream_size(*capture.pixel_size(width_pt, height_pt, scale))
        if not width or not height:
            return _refusal("window_empty", "the window has no content area to capture", app=target, window=facts)
        store = frames.FrameStore(bridge.host_now)
        controller = None
        if route is not None:
            # A click route that is unqualified, ungranted or without confirmed geometry leaves click refusing with
            # that reason; act needs none of them.
            controller = load_capture("macos_window_input.py").WindowInput(
                bridge, route, lambda: self._get_pointer(), (facts["window_id"], target["pid"]), birth,
                (width_pt, height_pt), store, clock, self._front_pid)
        config, applied = bridge.stream_configuration(width, height)
        stream, sink = bridge.stream(content_filter, config, store)
        problem = bridge.add_output(stream, sink)
        if problem:  # nothing was started: the objects are simply let go
            return _refusal("capture_failed", problem, stage="add_output", app=target, window=facts)
        if cancelled():
            return _refusal('cancelled', 'Cancelled before capture started.')
        self._input = controller
        session = self._session = {
            'session_id': secrets.token_hex(16),
            'running_app': running,
            "app": target, "window": facts, "store": store, "stream": stream, "start": None, "stopped": None,
            "native": (sink, content_filter, config, window),  # kept alive until the stream is known not to run
        }

        def start(handler: Callable[[Any, Any], None]) -> None:
            def answered(error: Any) -> None:
                session["start"] = ("error", error) if error is not None else ("ok", None)  # kept even when late
                handler(None, error)
            try:
                bridge.start(stream, answered)
            except Exception as exc:  # noqa: BLE001 - report the bridge failure, not a native start completion
                handler(None, exc)

        arrived, _value, err = capture.await_handler(start, deadline, pump=bridge.pump, clock=clock)
        if not arrived or err is not None:
            ending = self._end(session, "start_timeout" if not arrived else "start_failed", STOP_TIMEOUT_MS)
            return {**failed("start", arrived, err, window=facts), **({} if arrived else {"reason": "start_timeout"}),
                    "cleanup": ending}
        if cancelled():
            return _refusal('cancelled', 'Cancelled while starting.', cleanup=self._end(session, 'released', STOP_TIMEOUT_MS))
        if store.stop is not None:  # the stream reported its own end before its start answered
            _frame, state = store.snapshot()
            return {**_refusal("stream_stopped", "the stream ended as it started", app=target, window=facts, **state), **_grant_stop(state),
                    "cleanup": self._end(session, "released", STOP_TIMEOUT_MS)}
        return mac_input.proved({"ok": True, "state": "live", "backend": "ScreenCaptureKit", "app": target, "window": facts,
                                 "session_id": session['session_id'], "app_id": target.get('app_id') or '',
                                 "stream": applied, "point_pixel_scale": scale, "start_ms": round((clock() - started) * 1000, 1),
                                 "window_gone_check": "window_server",
                                 "mapped_input_available": False,
                                 **({"input": True, "act": 'available' if self._same_app(session) else 'process_changed_or_unknown',
                                     "click": controller.problem or "ready"}
                                    if controller is not None else {"note": _NOTE})},
                                "screen_recording")  # a live stream

    # -- acting on the held window (begin(input=true)) ------------------------------------------------------------

    def _get_pointer(self) -> Any:
        """The process's one pointer, made on first use; its native panel is built when it is first shown."""
        if self._pointer is None:
            cursor = load_capture("macos_cursor.py")
            self._pointer = cursor.native_pointer(self._bridge.quartz, self._clock, self._bridge.pump)
        return self._pointer

    def _front_pid(self) -> int | None:
        front = self._native.front_app()
        return front.get("pid") if isinstance(front, dict) else None

    def _hide_pointer(self) -> None:
        if self._pointer is not None:
            try:
                self._pointer.hide()
            except Exception:  # noqa: BLE001 - nothing of the session waits on the pointer
                pass

    @staticmethod
    def _running_app(pid):
        # NSRunningApplication.h specifies isEqual: for process comparison, not PID equality.
        try:
            from AppKit import NSRunningApplication
            return NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        except (ImportError, AttributeError, RuntimeError):
            return None

    def _same_app(self, session):
        if self._input.birth is not None:
            return self._input.same_process()
        held = session['running_app']
        current = self._running_app(session['app']['pid']) if held is not None else None
        return current is not None and held.isEqual_(current) and not held.isTerminated()

    def _binding(self, session, cancelled, deadline):
        if cancelled():
            return 'cancelled'
        if self._session is not session or self._input is None or session['store'].stop:
            return 'session_ended'
        if not self._same_app(session):
            return 'process_changed_or_unknown'
        listed = self._listed(*self._ids(session))
        if listed is False:
            self._gone(session)
            return 'window_gone'
        if listed is None:
            return 'window_lookup_unavailable'
        if self._clock() >= deadline:
            return 'budget_exhausted'
        return 'cancelled' if cancelled() else ''

    def _accessibility(self):
        if self._ax is None:
            self._ax = self._native._AX()
        return self._ax

    def act(self, raw, cancelled=lambda: False, *, deadline=None, check=None):
        """Press or set the value of one element of the held window through its own Accessibility interface, the
        pointer moving to it first. The receipt is ``macos_native.op_act``'s, with ``pointer`` beside it."""
        ended = self._ended_refusal(dispatched=False)
        if ended is not None:
            return ended, None
        if self._input is None or self._session is None:
            return _refusal("input_disabled", "Begin a window session with input:true before acting.",
                            dispatched=False), None
        spec, error = parse_act(raw)
        if error:
            return _refusal("bad_option", error, dispatched=False), None
        session = self._session
        window_id, pid = self._ids(session)
        store = session['store']
        self._input.invalidate()
        if deadline is None:
            deadline = self._clock() + 6.0
        epoch = store.mapping_epoch
        watching = raw.get('watch')
        seen: dict[str, Any] = {}

        def guard():
            if check and (reason := seen.get('check', 'recheck_failed')):
                return reason
            problem = self._binding(session, cancelled, deadline)
            if problem:
                return problem
            with store.cond:
                if store.stop or store.withheld:
                    return 'stream_unavailable'
                if watching:
                    if self._clock() + watching['wait_ms'] / 1000 >= deadline:
                        return 'watch_budget_exhausted'
                    if store.frame is None or store.mapping_epoch != epoch:
                        return 'watch_baseline_unavailable'
                    store.watch = frames.Watch(self._bridge, frames.region(watching), store.frame)
                if cancelled():
                    return 'cancelled'
                if self._clock() >= deadline:
                    return 'budget_exhausted'
                seen['admitted'] = True
                return ''

        def glide(element: dict[str, Any], seconds_left: float) -> bool:
            if cancelled():
                return False
            if not all(isinstance(element.get(k), (int, float)) for k in ("x", "y", "w", "h")):
                self._hide_pointer()
                seen["pointer"] = {"status": "hidden", "reason": "element_bounds_unread"}
                return True
            point = (element["x"] + element["w"] / 2, element["y"] + element["h"] / 2)
            try:
                pointer = self._get_pointer()
                facts = pointer.approach(window_id, point, cancelled, seconds_left)
            except Exception as exc:  # noqa: BLE001 - the action goes on without its pointer
                seen["pointer"] = {"status": "unavailable", "problem": f"{type(exc).__name__}: {exc}"}
                return True
            if facts is None:
                return False
            seen["pointer"] = facts
            try:
                pointer.press()
                seen["pressed"] = pointer
            except Exception:  # noqa: BLE001 - the press colour never decides the action
                pass
            return not cancelled()  # read again after the press's one-frame beat

        def before_action(element, seconds_left):
            proceed = glide(element, seconds_left)
            if proceed and check:
                # Recheck the program's wider context before the retained element's final native read.
                seen['check'] = check()
            return proceed

        def stopped():
            # Date dispatch only after the last (possibly blocking) AX read. Samples queued during
            # that read belong before the action even though guard() had already started the watch.
            if watching:
                store.watch.boundary = self._bridge.host_now()
            return bool(cancelled() or store.stop or store.withheld or self._session is not session or
                        (watching and store.mapping_epoch != epoch) or self._clock() >= deadline)

        self._bridge.pump(0)
        problem = self._binding(session, cancelled, deadline)
        if problem:
            return _refusal(problem, 'Window action not admitted.', dispatched=False), None
        try:
            try:
                receipt = self._native.op_act(pid, spec['do'], {**spec['select'], 'window': window_id},
                                              max_nodes=2000, timeout_ms=min(3000, int((deadline - self._clock()) * 1000)),
                                              before_action=before_action, guard=guard, cancelled=stopped,
                                              ax=self._accessibility(), strict_walk=check is not None)
            except Exception as exc:  # after admission an exception cannot prove that AX did not act
                receipt = _refusal('native_error', str(exc), dispatched=None if seen.get('admitted') else False,
                                   action_outcome='unknown' if seen.get('admitted') else 'not_sent')
            receipt = mac_input.with_refusal(receipt)
            if 'pointer' in seen:
                receipt['pointer'] = seen['pointer']
            receipt['ok'] = receipt.get('ok') is True
            if not watching or receipt.get('dispatched') is False:
                return receipt, None
            try:
                evidence, data = self._finish_watch(session, watching, cancelled, deadline)
            except Exception as exc:  # never lose the dispatch receipt to an observation failure
                evidence, data = {'reason': 'watch_failed', 'error': str(exc)}, None
            return {**receipt, 'watch': evidence, 'image': data is not None}, data
        finally:
            with store.cond:
                store.watch = None
            if "pressed" in seen:
                try:
                    seen["pressed"].release()
                except Exception:  # noqa: BLE001 - the action already stands
                    pass

    def _finish_watch(self, session, watching, cancelled, deadline):
        store, bridge = session['store'], self._bridge
        returned = bridge.host_now()
        until = min(deadline, self._clock() + watching['wait_ms'] / 1000)
        while not cancelled() and not store.stop and not store.watch.problem:
            left = until - self._clock()
            if left <= 0:
                break
            self._pump(min(0.05, left))
        with store.cond:
            watch, store.watch = store.watch, None
            cutoff = bridge.host_now()
        if cancelled():
            return {'reason': 'cancelled'}, None
        evidence, data = watch.render(returned, cutoff)
        bridge.pump(0)
        problem = self._binding(session, cancelled, deadline)
        with store.cond:
            if problem or store.stop or store.withheld or watch.epoch != store.mapping_epoch:
                return {'reason': problem or 'stream_or_geometry_changed'}, None
        return evidence, data

    def _ended_refusal(self, **extra: Any) -> dict[str, Any] | None:
        """A held session whose delivery ended (window gone, stream stopped) acts no more until release."""
        session = self._session
        if session is None or session["store"].stop is None:
            return None
        return _refusal("session_ended", "this session's window or stream has ended; release it, then begin again "
                        "if the window should still be used", **extra, **self._identity(session))

    def _tree(self, session, cancelled, deadline):
        self._pump(0)
        problem = self._binding(session, cancelled, deadline)
        if problem:
            return _refusal(problem, 'No live target for this read.')
        window_id, pid = self._ids(session)
        tree = self._native.op_tree(pid, window=window_id, max_nodes=2000, include_web=True, text_limit=2048,
                                    timeout_ms=min(3000, int((deadline - self._clock()) * 1000)), ax=self._accessibility())
        problem = self._binding(session, cancelled, deadline)
        if problem or (tree.get('ok') and (tree.get('pid'), tree.get('window_id')) != (pid, window_id)):
            return _refusal(problem or 'wrong_window', 'Cannot confirm the same window after this read.')
        return mac_input.with_refusal(tree)

    def _program_refusal(self, raw):
        session = self._session
        if session and raw.get('session_id') == session['session_id']:
            if (ended := self._ended_refusal()) or self._input:
                return ended
        return _refusal('session_mismatch', 'Use the current begin(input=true) session_id.')

    def _view(self, session, tree, base):
        if 'history' not in session:
            session['history'] = load_capture('window_changes.py').TreeHistory()
        return session['history'].present(tree, base=base, shape=(session['session_id'], 2000, True, 2048))

    def window_tree(self, raw, cancelled=lambda: False):
        session = self._session
        if not isinstance(raw, dict) or set(raw) - {'session_id', 'base'} or not isinstance(raw.get('base', ''), str):
            return _refusal('bad_option', 'Use session_id and optionally the last revision as base.'), None
        if refusal := self._program_refusal(raw):
            return refusal, None
        tree = self._tree(session, cancelled, self._clock() + 4)
        if not tree.get('ok'):
            return tree, None
        view = self._view(session, tree, raw.get('base', ''))
        return {**view, 'session_id': session['session_id'], 'ok': True}, None

    def computer_execute(self, raw, cancelled=lambda: False):
        session = self._session
        keys = {'session_id', 'steps', 'timeout_ms', 'base', 'watch_step', 'watch'}
        if not isinstance(raw, dict) or set(raw) - keys or not isinstance(raw.get('base', ''), str):
            return _refusal('bad_option', 'Expected a window program.'), None
        if refusal := self._program_refusal(raw):
            return refusal, None
        budget, steps, watched = raw.get('timeout_ms', 8000), raw.get('steps'), raw.get('watch_step')
        if type(budget) is not int or not 100 <= budget <= 15000:
            return _refusal('bad_option', 'timeout_ms must be 100..15000.'), None
        if 'watch' in raw or 'watch_step' in raw:
            if not (frames.region(raw.get('watch')) and type(watched) is int and isinstance(steps, list)
                    and 0 <= watched < len(steps) and isinstance(steps[watched], dict)
                    and steps[watched].get('op') in ('press', 'set_value')):
                return _refusal('bad_option', 'watch_step must index an action, with a valid watch region.'), None
            if raw['watch']['wait_ms'] >= budget:
                return _refusal('bad_option', 'Leave time for the action and readback after watch.'), None
            x, y, width, height = frames.region(raw['watch'])
            with session['store'].cond:
                frame = session['store'].frame
                if not frame or x + width > frame['width'] or y + height > frame['height']:
                    return _refusal('bad_option', 'Get a frame first and choose a region inside it.'), None
                del frame  # never pin this surface across a program
        deadline = self._clock() + budget / 1000
        store = session['store']
        epoch = store.mapping_epoch
        discards = store.discards
        image = None
        receipts = []
        program = load_capture('window_program.py')
        prior = None
        rechecks = 0

        def read():
            nonlocal prior
            prior = self._tree(session, cancelled, deadline)
            return prior

        def act(index, action):
            nonlocal image
            if index == watched:
                if store.discards != discards or store.mapping_epoch != epoch:
                    return _refusal('watch_baseline_changed', 'Observe the resized or replaced frame.', dispatched=False)
                action = {**action, 'watch': raw['watch']}

            def recheck():
                nonlocal rechecks
                rechecks += 1
                return program.recheck(steps[index], prior, self._tree(session, cancelled, deadline))

            receipt, data = self.act(action, cancelled, deadline=deadline, check=recheck)
            receipts.append(receipt)
            if data is not None:
                image = data
            return receipt

        try:
            result, tree = program.run(
                steps, read=read, act=act, cancelled=cancelled, deadline=deadline, pump=self._pump)
            result['rechecks'] = rechecks
            if tree and tree.get('ok') and 'base' in raw and not cancelled():
                result['view'] = self._view(session, tree, raw['base'])
            if image is not None and (self._binding(session, cancelled, deadline) or store.stop or
                                      store.discards != discards or store.mapping_epoch != epoch):
                image = None
                result['image_withheld'] = 'window_or_stream_changed_or_budget_ended'
            return {**result, 'session_id': session['session_id'], 'image': image is not None}, image
        except Exception as exc:  # even a failed projection cannot erase the action receipts
            return _refusal('program_error', str(exc), actions=receipts), None

    def click(self, raw, cancelled=lambda: False):
        ended = self._ended_refusal(dispatch="not_sent")
        if ended is not None:
            return ended, None
        controller = self._input
        if controller is None:
            return _refusal("input_disabled", "Begin a window session with input:true before clicking.",
                            dispatch="not_sent"), None
        if not controller.click_args(raw):
            return _refusal("bad_option", "Use click_frame from frame and numeric x and y in its PNG.",
                            dispatch="not_sent"), None
        self._bridge.pump(0)
        facts = controller.click(raw, cancelled)
        if facts.get("reason") == "input_events_denied":
            facts.update(mac_input.permission_refusal("post_events"))
        return facts, None

    def idle_interval(self):
        return TRACK_S if self._pointer is not None and self._pointer.visible else IDLE_S

    def _pump(self, seconds):
        self._bridge.pump(seconds)
        if self._pointer is not None:
            self._pointer.tick()
        if seconds > 0 and self.poll_preview is not None:
            self.poll_preview()

    # -- frame --------------------------------------------------------------------------------------------------

    def frame(self, raw: Any, cancelled=lambda: False) -> tuple[dict[str, Any], bytes | None]:
        """The held frame as PNG bytes with its facts, or the facts alone when there is no newer or no current image."""
        spec, error = parse_frame(raw)
        if error:
            return _refusal("bad_option", error), None
        session = self._session
        if session is None:
            return _refusal("no_session", "no window session is held; begin one first"), None
        bridge, store, clock = self._bridge, session["store"], self._clock
        waited = clock()
        floor = spec["after_seq"] or 0
        deadline = waited + spec["wait_ms"] / 1000
        gone: dict[str, Any] | None = None  # this call's own window_gone proof, with its native-stop witness
        lookup_unknown = False

        def settled() -> bool:
            with store.cond:
                return store.stop is not None or (store.frame is not None and store.frame["seq"] > floor)

        while True:
            # A long pending request must not stay blind to a destroyed target: every bounded slice of the wait
            # is followed by one window-server look, and proven destruction ends the wait and the stream early.
            store.wait(floor, min(deadline, clock() + _LOOKUP_SLICE_S), pump=self._pump, clock=clock,
                       cancelled=cancelled)
            if cancelled():
                return _refusal("cancelled", "The frame request ended before an image was served."), None
            if settled() or clock() >= deadline:
                break
            if self._listed(*self._ids(session)) is False:
                gone = self._gone(session)
                break
            # a mid-wait look without an answer is unknown, not absence: keep waiting, the final look decides
        if gone is None and store.stop is None:
            listed = self._listed(*self._ids(session))
            if listed is False:
                # The window server's "no such window for this process" is the one destruction proof used here, and
                # it is independent of the stream's delivery: a hidden, occluded, blank or inactive window stays
                # listed, and a missing image proves nothing either way. Delivery ends for good — a later lookup
                # without an answer, or another window under the same id, restores nothing — and the native stream
                # gets one stop request now, while the task and server live; its answer is separate evidence.
                gone = self._gone(session)
            elif listed is None:
                lookup_unknown = True  # an authoritative lookup that stopped answering: unknown, not absence
        with store.cond:  # the held frame and its discard count from one critical section
            held, state = store.snapshot()
            discards = store.discards
        facts = {**state, **self._identity(session), "waited_ms": round((clock() - waited) * 1000, 1),
                 "mapped_input_available": False}

        def withhold(reason: str, error: str) -> tuple[dict[str, Any], None]:
            if self._input is not None:
                self._input.invalidate()
            return {"ok": False, "reason": reason, "error": error, "image": False, **facts, **_grant_stop(facts)}, None

        if state["state"] != "live":
            # The native stream's fate stays answerable until release: the same witness release/_end confirm by,
            # from the answers and events already recorded — nothing is asked again and nothing is retried here.
            facts["cleanup"] = gone if gone is not None else self._stop_witness(session)
            if state["stop"]["reason"] == "window_gone":
                return withhold("window_gone", "the window server stopped listing this window for the application; "
                                "this session serves nothing again: release it")
            return withhold("stream_stopped", f"the stream ended ({state['stop']['reason']}); it is not restarted: "
                            "release this session, then begin again if the window should still be watched")
        if lookup_unknown:
            return withhold("window_lookup_unavailable", "the window server gave no answer about this window for "
                            "this call, so its existence is unknown and no image is served; this is not evidence "
                            "that the window is gone: ask again")
        if held is None:
            if state.get("withheld"):
                return withhold("frame_withheld", f"the stream last reported {state['withheld']['status']}: the earlier "
                                "image is not the window's content now")
            return withhold("no_frame_yet", "the stream has delivered no image yet; ask again with wait_ms")
        if spec["after_seq"] is not None and held["seq"] <= spec["after_seq"]:
            return {"ok": True, "image": False, "reason": "no_newer_frame", "after_seq": spec["after_seq"], **facts}, None
        mapped = self._input is not None and self._input.live_geometry()
        at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(milliseconds=facts["frame_age_ms"])
        try:
            data = self._encode(bridge, held)
        except Exception as exc:  # noqa: BLE001 - the session stays; the model may ask again
            return withhold("encode_failed", f"{type(exc).__name__}: {exc}")
        bridge.pump(0)
        _again, after = store.snapshot()  # what the stream said while the image was written
        if after["state"] != "live" or after.get("withheld") or store.discards != discards:
            # A drop of the held image while its PNG was being written invalidates that image for this call even
            # when a later valid report already cleared ``withheld``: the drop happened to the frame in flight.
            # The unlocked monotonic read can only see more discards, which withholds too much, never too little.
            facts.update({key: after[key] for key in ("state", "stop", "stream_end", "withheld", "stream") if key in after})
            if after["state"] != "live":
                facts["cleanup"] = self._stop_witness(session)
            return withhold("stream_stopped" if after["state"] != "live" else "frame_withheld",
                            "the stream ended or dropped this frame while it was being written")
        input_facts = {"note": _NOTE}
        if self._input is not None:
            if mapped:
                input_facts = self._input.serve(held, discards, data)
            else:
                self._input.invalidate()
                input_facts = {"window_input": "stale_geometry"}
        return {"ok": True, "image": True, "frame_at_utc": at.isoformat(timespec="milliseconds"), **facts,
                **input_facts}, data

    def preview_frame(self, after_seq=0):
        """Main-thread pull for the viewer. No wait, file, AX access, or input mapping side effects."""
        session = self._session
        if session is None:
            return {'ok': False, 'image': False, 'reason': 'no_session'}, None
        bridge, store = self._bridge, session['store']
        self._pump(0)
        ids = self._ids(session)
        listed = self._listed(*ids)
        if listed is False and not store.stop:
            self._gone(session)
        held, state = store.snapshot()
        facts = {**self._identity(session), **state, 'image': False}
        if listed is not True or store.stop or held is None:
            reason = 'stream_stopped' if store.stop else ('window_lookup_unavailable' if listed is None else 'frame_withheld')
            return {**facts, 'ok': False, 'reason': reason}, None
        if held['seq'] <= after_seq:
            return {**facts, 'ok': True, 'reason': 'no_newer_frame'}, None
        w, h = held['width'], held['height']
        with bridge.pool():
            data = frames.png(w, h, bridge.crop_rgb(held['buffer'], (0, 0, w, h)))
        bridge.pump(0)
        listed = self._listed(*ids)
        if listed is False and not store.stop:
            self._gone(session)
        with store.cond:
            if listed is not True or store.stop or store.withheld or held['mapping_epoch'] != store.mapping_epoch:
                return {**facts, 'ok': False, 'reason': 'preview_invalidated'}, None
        return {**facts, 'ok': True, 'image': True}, data

    def _encode(self, bridge: Any, held: dict[str, Any]) -> bytes:
        if self._scratch is None:
            self._scratch = tempfile.mkdtemp(prefix="ouroboros-window-session-")  # private to this user
        path = os.path.join(self._scratch, f"frame-{held['seq']}.png")
        try:
            with bridge.pool():
                size = bridge.write_png(held["buffer"], path)
            with open(path, "rb") as stream:
                data = stream.read()
        finally:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        if not data.startswith(capture._PNG_SIGNATURE) or tuple(size) != (held["width"], held["height"]):
            raise RuntimeError("the written file is not this frame's PNG")
        return data

    # -- release ------------------------------------------------------------------------------------------------

    def release(self, raw: Any = None, *, timeout_ms: int = STOP_TIMEOUT_MS) -> tuple[dict[str, Any], None]:
        """End the held session; without one this is a successful no-op."""
        if raw not in (None, {}):
            return _refusal("bad_option", "release takes no arguments"), None
        session = self._session
        if session is None:
            return {"ok": True, "released": False, "state": "none"}, None
        ending = self._end(session, "released", timeout_ms)
        _frame, state = session["store"].snapshot()
        facts = {"released": ending["confirmed"], **self._identity(session), **state, "cleanup": ending}
        if ending["confirmed"]:
            return {"ok": True, **facts}, None
        return {**_refusal("stop_unconfirmed", "the stream did not confirm its stop; no image is served and no other "
                           "session can begin until release is confirmed or this task's server ends"), **facts}, None

    def shutdown(self) -> None:
        """The server is ending: the pointer goes, one bounded stop, then the scratch folder goes. The process's exit
        ends any stream and any window it still had."""
        self._hide_pointer()
        try:
            self.release(timeout_ms=SHUTDOWN_STOP_MS)
        finally:
            if self._scratch is not None:
                shutil.rmtree(self._scratch, ignore_errors=True)
                self._scratch = None

    def idle_check(self) -> None:
        """One bounded look at the held session, for a jobless moment of the server's main thread.

        A session whose window the window server no longer lists is ended exactly as the ``frame`` call that would
        prove it ends it: delivery closes and the native stream is asked to stop once, so proven destruction does
        not keep capturing between calls or after the last one. Nothing runs — and nothing native is touched — when
        no session is held or its delivery already ended. A lookup without an answer is unknown, not absence:
        a later idle check looks again. Only an explicit ``release`` retries an unconfirmed stop."""
        session = self._session
        if self._pointer is not None and self._pointer.visible:
            self._pump(0)  # the pointer's look: follow, hide or fade out
        if session is None or session["store"].stop is not None:
            return
        if self._listed(*self._ids(session)) is False:
            self._gone(session)

    def _gone(self, session: dict[str, Any]) -> dict[str, Any]:
        """Proven destruction: end delivery and stop the native stream once, keeping the session's slot.

        The session keeps answering ``window_gone`` — with the ``cleanup`` witness of what the stop is known to
        have done — until ``release`` frees the slot; ``release`` also retries a stop that was not confirmed."""
        return self._end(session, "window_gone", STOP_TIMEOUT_MS, keep_slot=True)

    def _stop_witness(self, session: dict[str, Any]) -> dict[str, Any]:
        """``{confirmed, detail}`` for the native stream's running, from the answers and events already recorded —
        the very grounds ``_end``/``release`` confirm by, asked nothing again. ``confirmed`` speaks only from a
        native answer or event (the stream's own end, a failed start, an answering stop); the absence of a window,
        of an image or of an answer is never confirmation."""
        if session["store"].stream_end is not None:
            return {"confirmed": True, "detail": "the stream reported its own end"}
        if session["start"] is not None and session["start"][0] == "error":
            return {"confirmed": True, "detail": "the stream never started"}
        answer = session["stopped"]
        if answer is not None and self._stop_confirms(session):
            return {"confirmed": True, "detail": "an earlier stop answered"}
        if answer is None:
            return {"confirmed": False, "detail": "no answer to the stop request"}
        if answer[0] == "raised":
            return {"confirmed": False, "detail": f"the stop request raised {type(answer[1]).__name__}: {answer[1]}"}
        return {"confirmed": False, "detail": str(capture._error_facts(answer[1]).get("error"))}

    def _end(self, session: dict[str, Any], reason: str, timeout_ms: int, *, keep_slot: bool = False) -> dict[str, Any]:
        """Close the store, then learn that the stream does not run; only then does the session leave its slot.

        ``keep_slot`` keeps the session — its refusal, its recorded answers and its native objects — after a
        confirmed end: a destroyed window's stream is stopped at once, while only ``release`` frees the slot."""
        if self._input is not None:
            self._input.invalidate()
            self._input = None
        self._hide_pointer()
        bridge, store, clock = self._bridge, session["store"], self._clock
        bridge.pump(0)  # a stream's own end already queued for this thread is taken in before the session's reason
        store.end(reason, by="session")  # from here no callback changes anything; an earlier end keeps its reason
        witness = self._stop_witness(session)
        how = witness["detail"] if witness["confirmed"] else ""
        if not how:
            def stop(handler: Callable[[Any, Any], None]) -> None:
                started = session["start"] is not None  # whether the start had answered when this stop was asked
                before = session["stopped"]

                def answered(error: Any) -> None:
                    session["stopped"] = ("ok" if error is None else "error", error, started)  # kept even when late
                    handler(None, error)
                try:
                    bridge.stop(session["stream"], answered)
                except Exception as exc:  # noqa: BLE001 - whether the stream still runs is unknown: unconfirmed
                    if session["stopped"] is before:  # an answer it gave before raising stands
                        session["stopped"] = ("raised", exc, started)
                    handler(None, exc)

            capture.await_handler(stop, clock() + timeout_ms / 1000, pump=bridge.pump, clock=clock)
            if session["stopped"] is not None and self._stop_confirms(session):
                how = "its stop answered"
            else:  # the stream's own end may have come while its stop was awaited
                witness = self._stop_witness(session)
                how = witness["detail"] if witness["confirmed"] else ""
        if not how:
            return {"confirmed": False, "detail": witness["detail"]}
        if not keep_slot:
            try:
                bridge.remove_output(session["stream"], session["native"][0])
            except Exception:  # noqa: BLE001 - the stream is over either way
                pass
            self._session = None  # the stream, its sink and the window object are let go here
        return {"confirmed": True, "detail": how}

    @staticmethod
    def _stop_confirms(session: dict[str, Any]) -> bool:
        """A stop answer proves the stream is not running: no error, or "not running" when the start had answered
        before that stop was asked (asked earlier, the same error may only mean the start was still under way, and
        the stream may have started since). A stop call that raised is no answer, and a matching code from any
        other error domain proves nothing."""
        kind, error, started = session["stopped"]
        if kind == "ok":
            return True
        if kind != "error" or not started:
            return False
        facts = capture._error_facts(error)
        return (facts.get("error_domain"), facts.get("error_code")) == (frames._SCSTREAM_DOMAIN, _NOT_STOPPABLE)

    @staticmethod
    def _ids(session: dict[str, Any]) -> tuple[int, int]:
        return int(session["window"]["window_id"]), int(session["app"]["pid"])

    def _listed(self, window_id: int, pid: int) -> bool | None:
        """Whether WindowServer lists this exact window and owner. A failed lookup gives no answer."""
        try:
            return self._bridge.window_listed(window_id, pid)
        except Exception:  # noqa: BLE001
            return None

    def _identity(self, session: dict[str, Any]) -> dict[str, Any]:
        """Which window the session was bound to at ``begin``; its title is that moment's, never read again."""
        window_id, pid = self._ids(session)
        return {"window": {"window_id": window_id, "pid": pid, "title_at_begin": session["window"].get("title")},
                "app": session["app"].get("app"), 'app_id': session['app'].get('app_id') or '',
                'session_id': session['session_id']}
