"""A task's sessions on exact macOS windows: each watches, reads and acts on the one window it was bound to.

``WindowSessions`` is what the task's MCP server (``window_session_server.py``) calls. ``begin`` binds one window of one
application once; its title is never looked up again. Sessions on different windows live side by side and none is
ended for another. A call names its session by ``session_id``, so nothing reaches a window the caller did not mean.
This file owns the sessions: how one begins, what it stays bound to, its pictures and its end. ``window_actions``
reads and acts on the window a session holds. Nothing native is loaded before the first ``begin``.

``capture='image'`` (the default) streams the window through ScreenCaptureKit. Selection is the one-shot capture's
(``macos_capture``: the launch-free resolver, the window naming rule, ``select_window``, the prompt-free Screen
Recording preflight). A stream is bounded: at most ``MAX_WIDTH`` x ``MAX_HEIGHT`` pixels (the screenshot default),
5 fps, four surfaces, no cursor, no audio, and one held sample buffer, the last that carried a new image.
``capture='none'`` starts no stream and needs no Screen Recording grant: the window is held by its Accessibility element
alone (``ax_window``). Neither stands in for the other. An image session is bound by its window number: ``act`` and the
tree reads find the element by that number in each call (``macos_native.op_act``, ``op_tree``), and only the click
controller is given one kept element (``_element``).

A frame's display time (arrival time when absent, the basis named) and the stream's latest report are separate. An age
counts from the arrival, and says so, also where the display time is ahead of the clock.
Idle retains the prior image, and so does a picture that only repeats it after a viewer's still (``FrameStore.wake``).
Any other report without a readable image drops it: ``blank``, ``suspended``,
``stopped``, an image or sample this code cannot read, ``callback_error`` and ``inactive``
(``streamDidBecomeInactive:``, macOS 15.2+). A later complete sample cannot revalidate an image that was dropped
during encoding. A stream that ended, by ``release`` or by the system (``stream:didStopWithError:``), is never
restarted here.

A stream starts only for a window WindowServer lists under its owner PID. Confirmed disappearance closes delivery for
good (``window_gone``) and issues one native stop, in that call or in ``idle_check``; a later unanswered lookup or a
window reusing the id restores nothing. An unreadable lookup withholds the frame for that call and is never proof of
destruction. ``SCWindow.isOnScreen`` is reported as listed and decides nothing: a hidden window reads false too.

What the framework was asked and what it answered, however late, is ``window_lifetime``'s record: only its proof that
the stream does not run frees the window for another ``begin``. A session that was live also waits for ``release``; a
``begin`` that failed unproven settles by itself once the proof arrives.

The main thread services its run loop on entering a call, during waits, and between calls for pointer steps and due
stream checks. Samples arrive on their own serial queue. Which queue ScreenCaptureKit uses for the
delegate's calls is not known here: were it the main queue, a system stop would be taken in when the run loop is next
serviced, and its ``stop.age_ms`` would count from then. A private preview and frame() share lossless RGB on demand.
The independent ImageIO path writes to a file: bytes(NSData) retained each encoded frame under PyObjC 12.2.1.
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
LISTING_TIMEOUT_MS = 8000  # a cold window listing can take seconds and spends nothing of the stream's start
START_TIMEOUT_MS = 8000
STOP_TIMEOUT_MS = 3000
SHUTDOWN_STOP_MS = 1500  # at the server's end, for all streams together: inside the host's two-second wait for its exit
WAIT_MS_MAX = 10000
BEGIN_OPTIONS = ("app", "window", "capture", "input")
FRAME_OPTIONS = ("session_id", "after_seq", "wait_ms")
IDLE_S = 2.0  # window and late-stop checks, independent of tool traffic and the pointer's own cadence
_NOT_STOPPABLE = -3808  # SCStreamErrorAttemptToStopStreamState: the stream was not running when asked to stop
_LOOKUP_SLICE_S = 0.5  # a long wait re-looks at the window server at most this often
_NOTE = ("Capture-only: one window's pixels, not display coordinates. No observation_id is supplied and no input "
         "tool may use this image's coordinates.")


def load_capture(file: str = "macos_capture.py") -> Any:
    """A module beside this file, by its path (``-I`` keeps this folder off ``sys.path``)."""
    path = pathlib.Path(__file__).resolve().with_name(file)
    spec = importlib.util.spec_from_file_location("_unix_computer_use_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


actions = load_capture("window_actions.py")
frames, mac_input = actions.frames, actions.mac_input  # one instance of each in this process
_refusal, _unknown, parse_act = actions._refusal, actions._unknown, actions.parse_act
capture = frames.capture
ax_window = load_capture("ax_window.py")
lifetime = load_capture("window_lifetime.py")


def stream_size(width: int, height: int, max_width: int = MAX_WIDTH, max_height: int = MAX_HEIGHT) -> tuple[int, int]:
    """The window's pixels fitted inside the bound by one factor for both sides, never enlarged. (0, 0) = none."""
    if width < 1 or height < 1:
        return 0, 0
    shrink = min(1.0, max_width / width, max_height / height)
    return max(1, round(width * shrink)), max(1, round(height * shrink))


def parse_begin(raw: Any) -> tuple[dict[str, Any], str]:
    """``begin``'s arguments -> ({app, want, capture, input}, error); nothing is resolved here."""
    if error := _unknown(raw, BEGIN_OPTIONS):
        return {}, error
    app, mode = raw.get("app"), raw.get("capture", "image")
    if not isinstance(app, str) or not app.strip():
        return {}, "app is required: the application that owns the window"
    if mode not in ("image", "none"):
        return {}, "capture must be 'image' (the window's pictures) or 'none' (Accessibility only)"
    want, error = capture.window_selector(raw.get("window"))
    if error:
        return {}, error
    if mode == "none" and "title" not in want:
        return {}, ("capture='none' names its window by exact title: a window_id belongs to screen capture, and no public "
                    "Accessibility call relates it to a window")
    if type(raw.get("input", False)) is not bool:
        return {}, "input must be a boolean"
    return {"app": app, "want": want, "capture": mode, "input": raw.get("input", False)}, ""


def parse_frame(raw: Any) -> tuple[dict[str, Any], str]:
    """``frame``'s arguments -> ({after_seq or None, wait_ms}, error); the wait is clamped to ``WAIT_MS_MAX``."""
    if error := _unknown(raw, FRAME_OPTIONS):
        return {}, error
    out: dict[str, Any] = {}
    for key, default in (("after_seq", None), ("wait_ms", 0)):
        value = raw.get(key, default)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            return {}, f"{key} must be a non-negative integer"
        out[key] = value
    out["wait_ms"] = min(out["wait_ms"] or 0, WAIT_MS_MAX)
    return out, ""


def _grant_stop(facts: dict[str, Any]) -> dict[str, Any]:
    """A stream the system ended for a missing grant (SCStreamError -3801) carries the structured refusal a denied
    start carries: the owner must allow Screen Recording before a new session can work."""
    stop = facts.get("stop") if isinstance(facts.get("stop"), dict) else {}
    return mac_input.permission_refusal("screen_recording") if stop.get("reason") == "screen_recording_denied" else {}


class WindowSessions(actions.ActionMixin):
    """The window sessions of one task (the module docstring's contract), by ``session_id``.

    Each answer is ``(facts, png)``: ``png`` is the image's bytes only when the facts say ``image: true``. The
    server calls ``tick`` after each job and ``idle_check`` in a quiet queue; both service the same due checks."""

    def __init__(self, *, native: Any = None, bridge_factory: Callable[[], Any] = frames.StreamBridge,
                 clock: Callable[[], float] = time.monotonic, mac_version: Callable[[], int | None] = capture.mac_major,
                 platform: str = sys.platform) -> None:
        self._native, self._bridge_factory, self._clock = native, bridge_factory, clock
        self._mac_version, self._platform = mac_version, platform
        self._bridge: Any = None
        self._loaded = False
        self._ax = None  # one native binding and its fixed CFString cache for this server process
        self._process_identity: Any = None
        self._sessions: dict[str, dict[str, Any]] = {}
        self.poll_preview = None  # the server's viewer jobs, run in this thread's wait slices
        self.preview_frame = None  # shared PNG from this session's private preview, or None for the ordinary encoder
        self._preview_looks: dict[str, float] = {}  # when a viewer's refresh last asked the window server, by session
        self._wim: Any = None  # macos_window_input, for the mapping of a window's points to its pixels
        self._scratch: str | None = None
        self._pointer: Any = None  # macos_cursor.Pointer, made on the first action and kept for the process
        self._pointer_session = ""  # whose action it last moved for
        self._looked_at: float | None = None  # the last due look, not the start of the current queue wait

    @property
    def _session(self) -> dict[str, Any] | None:
        """The session begun last among those held."""
        return next(reversed(self._sessions.values()), None)

    @property
    def _input(self) -> Any:
        return self._session["controller"] if self._session else None

    # -- begin --------------------------------------------------------------------------------------------------

    def begin(self, raw: Any, cancelled=lambda: False, *, step=None) -> tuple[dict[str, Any], None]:
        """Bind one window; every answer from begin carries stage timings, and a refusal names its failed stage.
        ``step`` is this tools/call's host Stop check: begin only reads whether calls that act will have one."""
        stages = lifetime.Stages(self._clock)
        stages.enter("validate")

        def result(answer):
            failed = {} if answer["ok"] else {"stage": stages.name}
            return {**failed, **answer, "stage_ms": stages.ms()}, None

        if self._platform != "darwin":
            return result(_refusal("unsupported_platform", f"a window session is local macOS only (this is {self._platform})"))
        spec, error = parse_begin(raw)
        if error:
            return result(_refusal("bad_option", error))
        if spec["capture"] == "image" and (self._mac_version() or 0) < capture.MIN_MACOS:
            return result(_refusal("unsupported_os", f"a window's pictures need macOS {capture.MIN_MACOS} or later"))
        if cancelled():
            return result(_refusal("cancelled", "Cancelled before anything was resolved."))
        stages.enter("resolve")
        if self._native is None:
            self._native = capture.load_native()
        target, refusal = self._native.resolve_target(spec["app"])
        if refusal:
            return result({**refusal, "ok": False})
        begin = self._begin_image if spec["capture"] == "image" else self._begin_element
        return result(begin(target, spec, stages, cancelled, step))

    def _begin_image(self, target: dict[str, Any], spec: dict[str, Any], stages: Any, cancelled, step=None) -> dict[str, Any]:
        pid, want, clock = int(target["pid"]), spec["want"], self._clock
        if held := self._claimed(pid, want.get("window_id")):
            return held
        bridge, refusal = self._ready_bridge(target, stages, cancelled)
        if refusal:
            return refusal
        process = self._process(pid)

        def failed(request: Any, until: float, budget_ms: int, **extra: Any) -> dict[str, Any]:
            answer = request.known(before=until)
            if answer.kind == "none":
                request.wait_ended(until)
                return _refusal("start_timeout" if stages.name == "start" else "capture_timeout",
                                f"ScreenCaptureKit did not answer this stage within {budget_ms} ms", app=target,
                                native={stages.name: request.facts(capture._error_facts)}, **extra)
            facts = capture._error_facts(answer.value if answer.value is not None else "no result and no error")
            declined = (facts.get("error_domain"), facts.get("error_code")) == capture._TCC_DECLINED
            grant = {"denied_by": "native", "permissions": {"screen_recording": "granted"}} if declined else {}
            return mac_input.with_refusal({"ok": False, "reason": "screen_recording_denied" if declined else "capture_failed",
                                           "app": target, **extra, **grant, **facts})

        def stopped() -> dict[str, Any] | None:
            return _refusal("cancelled", "Cancelled before capture started.") if cancelled() else None

        stages.enter("shareable_content")
        if refusal := stopped():
            return refusal
        started = clock()
        until = started + LISTING_TIMEOUT_MS / 1000
        listing = lifetime.Request(clock).ask(bridge.shareable_content)
        lifetime.wait_until(lambda: listing.known().kind != "none", until, pump=self._pump, clock=clock, cancelled=cancelled)
        if refusal := stopped():
            return refusal
        content = listing.known(before=until)
        if content.kind != "ok" or content.value is None:
            return failed(listing, until, LISTING_TIMEOUT_MS)
        stages.enter("select")
        rows = [(window, bridge.window_facts(window)) for window in bridge.windows(content.value)]
        window, facts, refusal = capture.select_window(rows, pid, want)
        if refusal:
            return {"ok": False, "app": target, **refusal}
        if held := self._claimed(pid, facts["window_id"]):
            return held
        listed = self._listed(facts["window_id"], pid)
        if listed is not True:
            reason = "window_not_found" if listed is False else "window_lookup_unavailable"
            return _refusal(reason, "WindowServer did not confirm this window for the selected process; "
                            "no capture started", app=target, window=facts)
        stages.enter("configure")
        content_filter = bridge.content_filter(window)
        width_pt, height_pt, scale = bridge.content_size(content_filter)
        width, height = stream_size(*capture.pixel_size(width_pt, height_pt, scale))
        if not width or not height:
            return _refusal("window_empty", "the window has no content area to capture", app=target, window=facts)
        store = frames.FrameStore(bridge.host_now)
        config, applied = bridge.stream_configuration(width, height)
        stream, sink = bridge.stream(content_filter, config, store)
        life = lifetime.StreamLife(bridge, stream, sink, (content_filter, config, window), store, clock,
                                   error_facts=capture._error_facts, not_running=(frames._SCSTREAM_DOMAIN, _NOT_STOPPABLE))
        session = self._new(spec, target, facts, process, store=store, life=life)
        # One more sample of a still window, with this stream's filter and configuration, where the bridge has it: for a
        # click's proof and, whether or not the session can act, for the person watching.
        still = getattr(bridge, "still_sample", None)
        if still is not None:
            session["still"] = lambda handler: self._still(session, still, content_filter, config, handler)
        if spec["input"]:
            # A click route that is unqualified, ungranted or without confirmed geometry leaves click refusing with
            # that reason; act needs none of them.
            point_input = load_capture("macos_window_input.py")
            # The path loader executes a fresh module; raise the very class this controller catches.
            session["ax_refusal"] = getattr(point_input, "AccessibilityUnavailable", None)
            session["controller"] = point_input.WindowInput(
                bridge, self._birth, lambda: self._pointer_for(session), (facts["window_id"], pid), process[0],
                (width_pt, height_pt), store, clock, self._front_pid,
                ax_window=lambda deadline, stop: self._element(session, deadline, stop),
                permission=lambda: self._picture_permission(session), still=session.get("still"))
        stages.enter("add_output")
        if refusal := stopped():
            return refusal
        problem = bridge.add_output(stream, sink)
        if problem:  # nothing was started: the objects are simply let go
            return _refusal("capture_failed", problem, app=target, window=facts)
        self._sessions[session["session_id"]] = session
        prepare = getattr(session["controller"], "prepare", None)
        if prepare is not None and not cancelled():
            stages.enter("prepare_input")
            try:
                prepare(cancelled)  # the bound AX survey must precede the first possible display sample
            except BaseException:
                store.end("released", by="session")
                self._let_go(session)
                raise
        stages.enter("start")
        refusal = stopped()
        if refusal is None and store.stop is not None:
            state = self._state(session)
            reason = "window_gone" if state["stop"]["reason"] == "window_gone" else "stream_stopped"
            refusal = {**_refusal(reason, "The window or stream ended before capture started.", app=target,
                                  window=facts, **state), **_grant_stop(state)}
        if refusal:
            store.end("released", by="session")
            self._let_go(session)  # only the output was attached; no native start or stop is owed
            return refusal
        until = clock() + START_TIMEOUT_MS / 1000
        starting = life.start()
        lifetime.wait_until(lambda: starting.known().kind != "none" or store.stop is not None, until, pump=self._pump,
                            clock=clock, cancelled=cancelled)
        answer, reason, refusal = starting.known(before=until), "", None
        if answer.kind in ("error", "raised"):
            reason, refusal = "start_failed", failed(starting, until, START_TIMEOUT_MS, window=facts)
        elif cancelled():
            reason, refusal = "released", _refusal("cancelled", "Cancelled while starting.")
        elif store.stop is not None:  # the stream reported its own end before or as its start answered
            state = self._state(session)
            reason, refusal = "released", {**_refusal("stream_stopped", "the stream ended as it started", app=target,
                                                      window=facts, **state), **_grant_stop(state)}
        elif answer.kind == "none":
            reason, refusal = "start_timeout", failed(starting, until, START_TIMEOUT_MS, window=facts)
        if refusal:
            stages.enter("stop")
            cleanup = self._end(session, reason, STOP_TIMEOUT_MS)
            return {**refusal, "stage": "start", "cleanup": cleanup, "native": life.facts(),
                    **({} if cleanup["confirmed"] else {"session_id": session["session_id"]})}
        answered = getattr(session["controller"], "started", None)
        if answered is not None:
            answered()  # the survey read before the start may describe a first picture shown soon after it
        session["begun"] = True
        return mac_input.proved({
            "ok": True, "state": "live", "backend": "ScreenCaptureKit", "capture": "image", "app": target, "window": facts,
            "session_id": session["session_id"], "app_id": target.get("app_id") or "", "stream": applied,
            "point_pixel_scale": scale, "start_ms": round((clock() - started) * 1000, 1), "window_gone_check": "window_server",
            "mapped_input_available": False, **self._able(session, step), **({} if spec["input"] else {"note": _NOTE}),
        }, "screen_recording")  # a live stream

    def _picture_permission(self, session) -> str:
        """'' while a picture may be used: nothing is captured (AX only), or Screen Recording, asked without
        prompting, is granted. An explicit denial ends the store; an unread grant refuses without claiming one."""
        store = session["store"]
        if store is None:
            return ""
        try:
            grant = self._bridge.screen_recording()
        except Exception:  # noqa: BLE001 - an unread grant is neither granted nor denied
            grant = "unread"
        if grant == "granted":
            return ""
        if grant != "denied":
            return "screen_recording_unavailable"
        store.end("screen_recording_denied", by="session")
        return "screen_recording_denied"

    def _still(self, session, still, content_filter, config, handler) -> None:
        """One more sample of the window, for a click's proof or, on a viewer's own thread, to make the stream speak
        again; only while delivery and Screen Recording stand. A refusal, from the prompt-free preflight now or from the
        native answer whenever it comes, closes delivery at once; only the store is touched on a viewer's thread or the
        framework's queue, and the session thread does the rest (``_revoke``)."""
        store = session["store"]
        if store.stop is not None:
            handler(None, "session_ended")
            return
        refused = self._picture_permission(session)
        if refused:
            handler(None, refused)
            return

        def answered(value: Any, error: Any) -> None:
            if error is not None:
                facts = capture._error_facts(error)
                if (facts.get("error_domain"), facts.get("error_code")) == capture._TCC_DECLINED:
                    domain, code = capture._TCC_DECLINED
                    store.end("screen_recording_denied", by="session", code=code, domain=domain)
            handler(value, error)

        still(content_filter, config, answered)

    def _begin_element(self, target: dict[str, Any], spec: dict[str, Any], stages: Any, cancelled, step=None) -> dict[str, Any]:
        """``capture='none'``: the window named by its exact title, held by its Accessibility element."""
        pid = int(target["pid"])
        stages.enter("accessibility")
        trusted = self._trusted()
        if not trusted:
            return (_refusal("accessibility_untrusted", "this process holds no Accessibility grant; nothing was read",
                             app=target, permissions={"accessibility": "denied"}) if trusted is False else
                    _refusal("accessibility_unavailable", "the Accessibility interface did not answer; nothing was read",
                             app=target))
        process = self._process(pid)
        stages.enter("bind")
        held, refusal = ax_window.HeldWindow.bind(self._native, self._accessibility(), pid, spec["want"], budget_s=1.0,
                                                  cancelled=cancelled)
        if held is None:
            return {"ok": False, "app": target, **refusal}
        twin = next((s for s in self._sessions.values() if s["capture"] == "none" and s["held"].same(held)), None)
        if twin or cancelled():
            held.close()
            return self._exists(twin) if twin else _refusal("cancelled", "Cancelled as the window was bound.")
        session = self._new(spec, target, {"title": held.title, "pid": pid}, process, held=held)
        session["begun"] = True
        self._sessions[session["session_id"]] = session
        return mac_input.proved({
            "ok": True, "state": "live", "backend": "Accessibility", "capture": "none", "app": target, "window": session["window"],
            "session_id": session["session_id"], "app_id": target.get("app_id") or "", "ax_exposure": held.exposure,
            "window_gone_check": "accessibility", "mapped_input_available": False, **self._able(session, step),
        }, "accessibility")

    def _new(self, spec, target, window, process, *, store=None, life=None, held=None) -> dict[str, Any]:
        """One session's record. ``process`` is which run of the application it belongs to; ``begun`` stays false for a
        begin that failed before its stream was known not to run; ``ended`` is a streamless session's own end."""
        return {"session_id": secrets.token_hex(16), "capture": spec["capture"], "input": spec["input"], "app": target,
                "window": window, "process": process, "store": store, "life": life, "held": held, "controller": None,
                "begun": False, "ended": ""}

    def _ready_bridge(self, target: dict[str, Any], stages: Any, cancelled) -> tuple[Any, dict[str, Any] | None]:
        """The loaded bridge, once this process holds the Screen Recording grant; nothing is asked without it."""
        stages.enter("load")
        if self._bridge is None:
            try:
                self._bridge = self._bridge_factory()
            except ImportError as exc:
                return None, _refusal("capture_unavailable", f"PyObjC is not available to this interpreter ({exc})", app=target)
        stages.enter("preflight")
        grant = self._bridge.screen_recording()
        if grant != "granted":
            return None, _refusal("screen_recording_denied", "this process holds no Screen Recording grant; nothing was "
                                  "asked or captured. begin(capture='none') needs no such grant and gives no image",
                                  app=target, denied_by="preflight", permissions={"screen_recording": grant})
        if not self._loaded:
            stages.enter("load")
            if cancelled():
                return None, _refusal("cancelled", "Cancelled before capture started.")
            try:
                problem = self._bridge.load()
            except Exception as exc:  # noqa: BLE001 - a framework this PyObjC cannot bind is a refusal, not a crash
                problem = f"{type(exc).__name__}: {exc}"
            if problem:
                return None, _refusal("capture_unavailable", problem, app=target)
            self._loaded = True
        return self._bridge, None

    def _able(self, session: dict[str, Any], step=None) -> dict[str, Any]:
        """What each tool can do for this session now: ``available`` (a click: ``ready``, an attempt can be made), or
        the first reason it would give, in the order the call itself asks. ``step`` is the calling tools/call's host
        Stop check, of which only its presence is read (no I/O): without one, nothing that acts can act."""
        trusted, image = self._trusted(), session["capture"] == "image"
        read = ("process_changed_or_unknown" if not self._same_app(session) else
                {True: "available", False: "accessibility_untrusted"}.get(trusted, "accessibility_unavailable"))
        held = session["input"] and self._held(session)
        stop = "input_held" if held else actions.stops.unavailable(actions._stop_check(step))
        act = stop or read if session["input"] else "input_disabled"
        click = self._click(session, stop, read)
        able = {"frame": "available" if image else "capture_disabled", "window_tree": read, "computer_execute": read,
                "act": act, "watch": act if image else "capture_disabled", "click": click,
                "pointer": "no_window_number" if not image else "available" if click == "ready" else act}
        facts = {"capabilities": able, **({"input": True, "act": act, "click": click} if session["input"] else {})}
        if held:
            facts["input_held"] = True
        if session["controller"] is not None:
            facts["click_mode"] = "semantic_ax"
        return {**facts, "permissions_available": ["accessibility"]} if trusted else facts

    @staticmethod
    def _click(session: dict[str, Any], stop: str, access: str) -> str:
        """A semantic press needs an input session, a mapped picture, Stop and Accessibility."""
        controller = session["controller"]
        if not session["input"]:
            return "input_disabled"
        if session["capture"] != "image" or controller is None:
            return "capture_disabled"
        return stop or controller.problem or ("ready" if access == "available" else access)

    # -- which session --------------------------------------------------------------------------------------------

    def _addressed(self, raw: Any, *, lone: bool = False, **extra: Any) -> tuple[Any, dict[str, Any] | None]:
        """The held session a call names -> (session, None) or (None, refusal). Nothing is redirected to another one;
        ``lone`` lets a call that acts on nothing leave the id out while exactly one session is held."""
        if not isinstance(raw, dict):
            return None, _refusal("bad_option", "arguments must be an object", **extra)
        named = raw.get("session_id")
        if named is None and lone and len(self._sessions) == 1:
            return self._session, None
        session = self._sessions.get(named) if isinstance(named, str) else None
        if session is not None:
            return session, None
        reason, error = (("session_required", "name the session: pass the session_id its begin returned") if named is None else
                         ("session_mismatch", "this task holds no session with this session_id; it was released or never begun"))
        held = [{**self._identity(s), "capture": s["capture"], "input": s["input"], "state": "ended" if self._over(s) else "live"}
                for s in self._sessions.values()]
        return None, _refusal(reason, error, sessions=held, **extra)

    def _usable(self, raw: Any, **extra: Any) -> tuple[Any, dict[str, Any] | None]:
        """As ``_addressed``, for a call that needs the window alive."""
        session, refusal = self._addressed(raw, **extra)
        if refusal is None and self._over(session):
            refusal = _refusal("session_ended", "this session's window or stream has ended; release it, then begin again "
                               "if the window should still be used", **extra, **self._identity(session),
                               **_grant_stop(self._state(session)))
        return session, refusal

    def _claimed(self, pid: int, window_id: int | None) -> dict[str, Any] | None:
        """The refusal while a held session has this very window; a failed begin whose stream settled meanwhile has not."""
        for session in list(self._sessions.values()):
            if session["capture"] == "image" and self._ids(session) == (window_id, pid) and not self._settle(session):
                return self._exists(session)
        return None

    def _exists(self, session: dict[str, Any]) -> dict[str, Any]:
        return _refusal("session_exists", "this task already holds a session in this capture mode on this window; use it or release it before "
                        "beginning another", session=self._identity(session))

    @staticmethod
    def _over(session: dict[str, Any]) -> Any:
        """Why delivery to this session ended, or nothing while it is live."""
        return session["ended"] if session["store"] is None else session["store"].stop

    @staticmethod
    def _state(session: dict[str, Any]) -> dict[str, Any]:
        if session["store"] is not None:
            return session["store"].snapshot()[1]
        return {"state": "stopped", "stop": {"reason": session["ended"], "by": "session"}} if session["ended"] else {"state": "live"}

    @staticmethod
    def _ids(session: dict[str, Any]) -> tuple[int, int]:
        return int(session["window"]["window_id"]), int(session["app"]["pid"])

    def _identity(self, session: dict[str, Any]) -> dict[str, Any]:
        """Which window the session was bound to at ``begin``; its title is that moment's, never read again."""
        window = {"pid": int(session["app"]["pid"]), "title_at_begin": session["window"].get("title")}
        if session["capture"] == "image":
            window = {"window_id": int(session["window"]["window_id"]), **window}
        return {"window": window, "app": session["app"].get("app"), "app_id": session["app"].get("app_id") or "",
                "session_id": session["session_id"]}

    # -- what every read and action is bound to -------------------------------------------------------------------

    def _process(self, pid: int) -> tuple[Any, Any]:
        """Which run of the application this pid is now: its kernel birth, or the running application's own object."""
        birth = self._birth(pid)
        return birth, self._running_app(pid) if birth is None else None

    def _birth(self, pid: int):
        if self._process_identity is None:
            self._process_identity = load_capture("macos_process.py")
        return self._process_identity.process_birth(pid)

    @staticmethod
    def _running_app(pid):
        # NSRunningApplication.h specifies isEqual: for process comparison, not PID equality.
        try:
            from AppKit import NSRunningApplication
            return NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        except (ImportError, AttributeError, RuntimeError):
            return None

    def _same_app(self, session) -> bool:
        (birth, held), pid = session["process"], int(session["app"]["pid"])
        if birth is not None:
            return self._birth(pid) == birth
        current = self._running_app(pid) if held is not None else None
        return current is not None and held.isEqual_(current) and not held.isTerminated()

    def _listed(self, window_id: int, pid: int) -> bool | None:
        """Whether WindowServer lists this exact window and owner. A failed lookup gives no answer."""
        try:
            return self._bridge.window_listed(window_id, pid)
        except Exception:  # noqa: BLE001
            return None

    def _binding(self, session, cancelled, deadline) -> str:
        """'' while this session's own window, in the same run of its application, can be used now; else why not."""
        if cancelled():
            return 'cancelled'
        if self._sessions.get(session['session_id']) is not session or self._over(session):
            return 'session_ended'
        if not self._same_app(session):
            return 'process_changed_or_unknown'
        if session['capture'] == 'none':
            problem = session['held'].presence(deadline - self._clock())
        else:
            problem = {True: '', False: 'window_gone'}.get(self._listed(*self._ids(session)), 'window_lookup_unavailable')
        if problem == 'window_gone':
            self._gone(session)
        if problem:
            return problem
        if self._clock() >= deadline:
            return 'budget_exhausted'
        return 'cancelled' if cancelled() else ''

    def _accessibility(self):
        if self._ax is None:
            self._ax = self._native._AX()
        return self._ax

    def _trusted(self) -> bool | None:
        """Whether this process holds the Accessibility grant, asked without a prompt; None when that cannot be read."""
        try:
            value = self._accessibility().AXIsProcessTrusted()
            return bool(value) if type(value) in (bool, int) else None  # the ctypes binding returns an unsigned byte
        except Exception:  # noqa: BLE001
            return None

    def _element(self, session, deadline, cancelled) -> tuple[Any, Any] | None:
        """Borrow the exact held element, or give the controller the typed trust refusal when trust cannot be proved.

        Binding needs the window number (``ax_window``); no answer to that lookup means no element, never a match
        by title or position. What the borrower asks inside the window has this call's messaging timeout, set by the
        membership check. Re-read trust after AX binding and membership checks, including failed reads."""
        def trusted_now():
            trusted = self._trusted()
            if trusted is not True and (refusal := session.get("ax_refusal")) is not None:
                raise refusal("accessibility_untrusted" if trusted is False else "accessibility_unavailable")
            return trusted is True

        if not trusted_now():
            return None
        bound = None
        try:
            if self._binding(session, cancelled, deadline):
                return None
            if session['held'] is None:
                window_id, pid = self._ids(session)
                session['held'], _ = ax_window.HeldWindow.bind(
                    self._native, self._ax, pid, {'window_id': window_id}, budget_s=deadline - self._clock(), cancelled=cancelled)
            held = session['held']
            if held is not None and not held.presence(deadline - self._clock()):
                bound = self._ax, held.element
        except Exception:  # noqa: BLE001 - an element that cannot be proven is no element
            pass
        if not trusted_now() or self._clock() >= deadline or cancelled():
            return None
        return bound

    def _pump(self, seconds, *, heavy: bool = False) -> None:
        """Service the run loop and a shown pointer; a process that never captured has no loop to service. A wait slice
        also runs the viewers' waiting jobs: the light ones always, the heavy ones only where the call merely waits
        for a frame (``heavy``)."""
        if self._bridge is not None:
            self._bridge.pump(seconds)
        elif seconds > 0:
            time.sleep(seconds)
        if self._shown():
            self._pointer.tick()
        if seconds > 0 and self.poll_preview is not None:
            self.poll_preview(heavy=heavy)

    # -- frame --------------------------------------------------------------------------------------------------

    def frame(self, raw: Any, cancelled=lambda: False, *, step=None) -> tuple[dict[str, Any], bytes | None]:
        """The held frame as PNG bytes with its facts, or the facts alone when there is no newer or no current image.

        An input session's served image says ``click``: ``ready`` when its ``click_frame`` can be used now, else why a
        click would be refused. A semantic session first settles the evidence for that image (``WindowInput.pair``), in
        ``click_evidence_ms``; a request that serves no image reads nothing. ``step`` is this tools/call's host Stop
        check: a frame never asks it (no latency is added to a poll), it only reads whether the call carried one.
        With an image, ``frame_age_ms`` (its own sample) and ``confirmed_age_ms`` (the last word that the window still
        showed it) are ages as this answer leaves: encoding and Accessibility reads count."""
        spec, error = parse_frame(raw)
        if error:
            return _refusal("bad_option", error), None
        if not self._sessions and raw.get("session_id") is None:
            return _refusal("no_session", "no window session is held; begin one first"), None
        session, refusal = self._addressed(raw, lone=True)
        if refusal:
            return refusal, None
        bridge, store, clock = self._bridge, session["store"], self._clock
        controller = session["controller"]
        if store is None:
            return {**self._no_pictures(), "image": False, **self._identity(session)}, None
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
            store.wait(floor, min(deadline, clock() + _LOOKUP_SLICE_S), pump=lambda s: self._pump(s, heavy=True),
                       clock=clock, cancelled=cancelled)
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
                # listed, and a missing image proves nothing either way. Delivery ends for good, and the native stream
                # gets one stop request now, while the task and server live; its answer is separate evidence.
                gone = self._gone(session)
            elif listed is None:
                lookup_unknown = True  # an authoritative lookup that stopped answering: unknown, not absence
        aged = clock()  # before the snapshot dates the image: the time from here to the answer is added to its ages
        waited_ms = round((aged - waited) * 1000, 1)
        held, state = store.snapshot()  # the image and its discard count come from one critical section

        def described() -> dict[str, Any]:
            return {**state, **self._identity(session), "waited_ms": waited_ms, "mapped_input_available": False,
                    **({"input_held": True} if self._held(session) else {})}

        facts = described()

        def withhold(reason: str, error: str, *, keep: bool = False) -> tuple[dict[str, Any], None]:
            # ``keep``: this call learnt nothing new about the window, so only the token is spent and its surveys stay.
            if controller is not None:
                (getattr(controller, "spend", controller.invalidate) if keep else controller.invalidate)()
            return {"ok": False, "reason": reason, "error": error, "image": False, **facts, **_grant_stop(facts)}, None

        def ended() -> tuple[dict[str, Any], None]:
            self._revoke(session)  # a refused grant may have closed delivery before this thread acted on it
            # The witness remains answerable until release; reading it asks for no new stop.
            facts["cleanup"] = gone if gone is not None else session["life"].witness()
            reason = facts["stop"]["reason"]
            if reason == "window_gone":
                return withhold("window_gone", "the window server stopped listing this window for the application; "
                                "this session serves nothing again: release it")
            return withhold("stream_stopped", f"the stream ended ({reason}); it is not restarted: "
                            "release this session, then begin again if the window should still be watched")

        def unserved() -> tuple[dict[str, Any], None] | None:  # why the held image cannot be served now, or None
            if state["state"] != "live":
                return ended()
            if cancelled():
                return withhold("cancelled", "The frame request ended before an image was served.", keep=True)
            if lookup_unknown:
                return withhold("window_lookup_unavailable", "the window server gave no answer about this window for "
                                "this call, so its existence is unknown and no image is served; this is not evidence "
                                "that the window is gone: ask again", keep=True)
            if held is None and state.get("withheld"):
                return withhold("frame_withheld", f"the stream last reported {state['withheld']['status']}: the earlier "
                                "image is not the window's content now")
            if held is None:
                return withhold("no_frame_yet", "the stream has delivered no image yet; ask again with wait_ms",
                                keep=True)
            return None

        if refused := unserved():
            return refused
        if spec["after_seq"] is not None and held["seq"] <= spec["after_seq"]:
            return {"ok": True, "image": False, "reason": "no_newer_frame", "after_seq": spec["after_seq"], **facts}, None
        mapped = controller is not None and controller.live_geometry()
        if mapped and not facts.get("input_held") and controller is not None and not controller.problem:
            settling = clock()
            controller.pair(cancelled, lambda ready, seconds: lifetime.wait_until(
                ready, clock() + seconds, pump=self._pump, clock=clock, cancelled=cancelled))
            aged = clock()
            held, state = store.snapshot()  # the image served is the one its evidence was settled for
            facts = {**described(), "click_evidence_ms": round((aged - settling) * 1000, 1)}
            if refused := unserved():
                return refused
        discards = state["discards"]
        at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(milliseconds=facts["frame_age_ms"])
        try:
            data = self.preview_frame(session, held, discards) if self.preview_frame is not None else None
            if data is None:
                data = self._encode(bridge, held)
        except Exception as exc:  # noqa: BLE001 - the session stays; the model may ask again
            return withhold("encode_failed", f"{type(exc).__name__}: {exc}", keep=True)
        input_facts = {"note": _NOTE}
        if controller is not None and (facts.get("input_held") or self._held(session)):
            # Nothing served while the person holds the window is clicked after they give it back: the frame after
            # the give is the one a click may name.
            facts["input_held"] = True
            controller.invalidate()
            input_facts = {"window_input": "input_held", "click": "input_held"}
        elif controller is not None:
            if mapped:
                input_facts = controller.serve(held, discards, data, cancelled=cancelled)
            else:
                controller.invalidate()
                input_facts = {"window_input": "stale_geometry"}
            served = input_facts.get("window_input")
            if served == "ready":  # the token stands: what would refuse a click with it now
                stop = actions.stops.unavailable(actions._stop_check(step))
                trusted = self._trusted()
                read = {True: "available", False: "accessibility_untrusted"}.get(trusted, "accessibility_unavailable")
                if read == "available" and not stop and not controller.problem:
                    binding = input_facts.get("click_binding")
                    if input_facts.get("click_anchor") != "served_pixels":
                        read = "visual_anchor_unavailable"
                    elif binding and binding != "ax_observed":
                        read = binding
                input_facts["click"] = self._click(session, stop, read)
            else:
                input_facts["click"] = served
        # This is the delivery boundary, after encoding, the controller's crop/compression and any AX reads.
        # A later complete sample cannot erase a discard of the picture in flight. Withholding also retires a
        # token already prepared by serve; a newer complete sample without any discard need not block delivery.
        bridge.pump(0)
        # The grant is asked after every read that may block and before the snapshot: a denial found here ends the
        # store and is answered as any other end, even while the system's own stop for it is still on its way.
        unpermitted = self._picture_permission(session)
        _latest, after = store.snapshot()
        if after["state"] != "live" or after.get("withheld") or after["discards"] != discards:
            facts.update({key: after[key] for key in ("state", "stop", "stream_end", "withheld", "stream", "discards")
                          if key in after})
            if after["state"] != "live":
                return ended()
            return withhold("frame_withheld", "the stream dropped this frame while it was being written or prepared")
        if unpermitted:  # a denial ended the store above; here the grant could not be read, which proves neither
            return withhold(unpermitted, "the Screen Recording grant could not be read for this call, so no image is "
                            "served; this is not evidence that it was refused: ask again", keep=True)
        if cancelled():
            return withhold("cancelled", "The frame request ended before an image was served.", keep=True)
        late = (clock() - aged) * 1000
        facts["frame_age_ms"] = round(facts["frame_age_ms"] + late, 1)
        if (confirmed := held.get("confirmed_age_ms")) is not None:  # as of the same snapshot; a Guide carries both
            facts["confirmed_age_ms"] = round(confirmed + late, 1)
        return {"ok": True, "image": True, "frame_at_utc": at.isoformat(timespec="milliseconds"), **facts,
                **input_facts}, data

    # -- the person watching ---------------------------------------------------------------------------------------

    def preview_sessions(self) -> list[dict[str, Any]]:
        """The begun, live image sessions a viewer may watch, with what it reads each one by. Main thread.

        A viewer thread reads the locked store, copies its held surface and makes the prompt-free recording preflight
        before delivery; after it, ``wake`` may ask for one still picture. A known denial can end the store; other
        session work stays on the main thread."""
        bridge = self._bridge
        crop, pool = getattr(bridge, "crop_rgb", None), getattr(bridge, "pool", None)
        listed = []
        for session in self._sessions.values():
            store = session["store"]
            if session["capture"] != "image" or not session["begun"] or store is None or store.stop is not None:
                continue
            (window_id, pid), still = self._ids(session), session.get("still")
            listed.append({"session_id": session["session_id"], "record": session, "window_id": window_id, "pid": pid,
                           "app": str(session["app"].get("app") or ""), "app_id": session["app"].get("app_id") or "",
                           "hold_key": self._hold_key(session), "store": store, "crop": crop, "pool": pool,
                           "png": frames.png, "profile": getattr(bridge, "preview_profile", None),
                           "picture_permission": lambda session=session: self._picture_permission(session),
                           "wake": None if still is None else lambda store=store, still=still: store.wake(still, crop)})
        return listed

    def preview_refresh(self) -> None:
        """A viewer asked for the live window: what the run loop holds is taken in, and each watched window is looked
        up at most once a second, so a window destroyed while no call runs ends here as ``idle_check`` would end it.
        Main thread; nothing is captured."""
        if self._bridge is None:
            return
        self._bridge.pump(0)
        now = self._clock()
        for session in list(self._sessions.values()):
            if session["capture"] != "image" or not session["begun"] or self._over(session):
                continue
            if now - self._preview_looks.get(session["session_id"], -1e18) < 1.0:
                continue
            self._preview_looks[session["session_id"]] = now
            if self._listed(*self._ids(session)) is False:
                self._gone(session)
        for session_id in set(self._preview_looks) - set(self._sessions):
            del self._preview_looks[session_id]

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

    # -- between calls --------------------------------------------------------------------------------------------

    def tick(self) -> None:
        """Step the pointer and service a due stream check, including when jobs keep the queue from idling.

        The monotonic cadence belongs to the watched streams, not to a particular queue wait or another begin.
        Close delivery on proven destruction and submit due stops without waiting for any stream's reply here."""
        shown = self._shown()
        if shown:
            self._pump(0)
        if not self._sessions:
            self._looked_at = None
            return
        for session in list(self._sessions.values()):
            self._revoke(session)  # a late refusal does not wait for the next due look
        now = self._clock()
        if self._looked_at is not None and now < self._looked_at + IDLE_S:
            return
        self._looked_at = now
        watched = self._watched()
        if watched and not shown:
            self._bridge.pump(0)
        for session in watched:
            controller = session["controller"]
            if session["begun"] and self._over(session):
                if controller is not None:  # an ended session keeps no survey, token or served pixels; nothing is read
                    controller.invalidate()
                continue
            prune = getattr(controller, "prune", None)
            if prune is not None:
                prune()
            if not session["begun"]:
                self._settle(session, wait=False)
            elif self._listed(*self._ids(session)) is False:
                self._gone(session, wait=False)

    def idle_interval(self) -> float:
        """Sleep until the next pointer step or due stream check; 0 means only a job needs to wake the server."""
        waits = [self._pointer.wake_s()] if self._shown() else []
        if self._watched():
            looked = self._looked_at
            waits.append(IDLE_S if looked is None else max(0.001, looked + IDLE_S - self._clock()))
        return min(waits, default=0.0)

    def _watched(self) -> list[dict[str, Any]]:
        """Live streams, failed begins still awaiting proof, ended sessions whose input still holds evidence (let go
        at the next look) and a refused grant not yet acted on; other ended sessions only retry on release."""
        return [s for s in self._sessions.values()
                if s["life"] and (not (s["begun"] and self._over(s)) or self._retains(s) or self._owes_revoke(s))]

    @staticmethod
    def _retains(session: dict[str, Any]) -> bool:
        """Whether the session's click controller still holds a token, served pixels or an Accessibility survey."""
        controller = session["controller"]
        return controller is not None and bool(getattr(controller, "retains", lambda: False)())

    @staticmethod
    def _owes_revoke(session: dict[str, Any]) -> bool:
        """Whether Screen Recording was refused after the start and the session thread has not acted on it yet."""
        stop = session["store"].stop if session["store"] is not None else None
        return bool(session["begun"] and stop and stop["reason"] == "screen_recording_denied"
                    and not session.get("revoked"))

    def _revoke(self, session: dict[str, Any]) -> None:
        """Once per session: drop its token and survey and ask the stream to stop, without waiting. ``release`` still
        reports and settles it."""
        if not self._owes_revoke(session):
            return
        session["revoked"] = True
        self._close(session, "screen_recording_denied")
        if not session["life"].witness()["confirmed"]:
            session["life"].ask_stop()

    def idle_check(self) -> None:
        """A quiet queue services the same cadence as a busy queue."""
        self.tick()

    # -- the end of a session -------------------------------------------------------------------------------------

    def release(self, raw: Any = None, *, timeout_ms: int | None = None) -> tuple[dict[str, Any], None]:
        """End one held session; with none held this is a successful no-op."""
        raw = {} if raw is None else raw
        if error := _unknown(raw, ("session_id",)):
            return _refusal("bad_option", error), None
        if not self._sessions:
            return {"ok": True, "released": False, "state": "none"}, None
        session, refusal = self._addressed(raw, lone=True)
        if refusal:
            return refusal, None
        cleanup = self._end(session, "released", STOP_TIMEOUT_MS if timeout_ms is None else timeout_ms)
        facts = {"released": cleanup["confirmed"], **self._identity(session), **self._state(session), "cleanup": cleanup,
                 **({"native": session["life"].facts()} if session["life"] else {})}
        if cleanup["confirmed"]:
            return {"ok": True, **facts}, None
        return {**_refusal("stop_unconfirmed", "the stream did not confirm its stop; no image is served and this window "
                           "cannot be begun again in image mode until release is confirmed or this task's server ends"),
                **facts}, None

    def shutdown(self) -> None:
        """The server is ending: the pointer goes, every stream is asked to stop before any is waited for, then the
        scratch folder goes. The process's exit ends any stream and any window it still had."""
        self._hide_pointer()
        try:
            held = list(self._sessions.values())
            for session in held:
                self._close(session, "released")
            asked = {s["session_id"] for s in held if s["life"] and not s["life"].witness()["confirmed"]}
            for session in held:
                if session["session_id"] in asked:
                    session["life"].ask_stop()
            until = self._clock() + SHUTDOWN_STOP_MS / 1000
            for session in held:
                self._finish(session, until, asked=session["session_id"] in asked)
        finally:
            if self._scratch is not None:
                shutil.rmtree(self._scratch, ignore_errors=True)
                self._scratch = None

    def _gone(self, session: dict[str, Any], *, wait: bool = True) -> dict[str, Any]:
        """Close delivery on proven disappearance and ask for one stop. The held session reports its witness until
        release. The periodic scan submits the request without waiting; an addressed call may await its own stop."""
        self._close(session, "window_gone")
        if wait:
            return self._finish(session, self._clock() + STOP_TIMEOUT_MS / 1000, keep=True)
        life = session["life"]
        if not life.witness()["confirmed"]:
            life.ask_stop()
        return life.witness()

    def _settle(self, session: dict[str, Any], *, wait: bool = True) -> bool:
        """Retire a failed begin only when its native stream is proved over. Submit the one stop owed after a late
        start; only an addressed retry may wait for it. The periodic scan already pumped the main run loop."""
        if session["begun"]:
            return False
        if wait:
            self._bridge.pump(0)
        life = session["life"]
        if life.ask_owed_stop() and wait:
            life.stop(self._clock() + STOP_TIMEOUT_MS / 1000, pump=self._pump, asked=True)
        if not life.witness()["confirmed"]:
            return False
        self._let_go(session)
        return True

    def _end(self, session: dict[str, Any], reason: str, timeout_ms: int, *, keep: bool = False) -> dict[str, Any]:
        """Close delivery, then learn that no stream runs; only then does the session leave (unless ``keep``)."""
        self._close(session, reason)
        return self._finish(session, self._clock() + timeout_ms / 1000, keep=keep)

    def _close(self, session: dict[str, Any], reason: str) -> None:
        """From here this session serves and does nothing, whatever its stream still does; an earlier end keeps its
        reason. The pointer goes with the session it last moved for."""
        if session["controller"] is not None:
            session["controller"].invalidate()
        if self._pointer_session in ("", session["session_id"]):
            self._hide_pointer()
        if session["store"] is None:
            session["ended"] = session["ended"] or reason
            return
        self._bridge.pump(0)  # a stream's own end already queued for this thread is taken in before the session's reason
        session["store"].end(reason, by="session")

    def _finish(self, session: dict[str, Any], until: float, *, asked: bool = False, keep: bool = False) -> dict[str, Any]:
        cleanup = (session["life"].stop(until, pump=self._pump, asked=asked) if session["life"] else
                   {"confirmed": True, "detail": "no stream was started"})
        if cleanup["confirmed"] and not keep:
            self._let_go(session)
        return cleanup

    def _let_go(self, session: dict[str, Any]) -> None:
        """The session leaves the registry with its native objects and references."""
        if session["controller"] is not None:
            session["controller"].invalidate()  # includes an input survey abandoned before the native start
        session.pop("still", None)  # it holds the stream's filter and configuration
        if session["life"]:
            session["life"].let_go()
        if session["held"]:
            session["held"].close()
        self._sessions.pop(session["session_id"], None)
