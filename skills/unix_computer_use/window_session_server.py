"""Task-owned MCP stdio server for exact macOS windows.

The skill's Connect declaration (SKILL.md ``optional_mcp_servers``, ``task_session: true``) binds the installed
entry to the agent's Python under -I -B. The host starts one process for a task loop's first call, keeps it for that
loop's later calls and ends it with the loop (``ouroboros/mcp_task_session.py``); no other lifetime exists here.
Discovery touches no Apple frameworks: they are reached by ``begin`` alone, and off macOS every ``begin`` is a typed
refusal.

The protocol thread admits jobs while the main thread owns ScreenCaptureKit, Accessibility, AppKit and every effect.
After each job and at a quiet-queue timeout the sessions step the pointer and service due stream checks. Window looks
and late-start cleanup use a monotonic cadence across jobs; they submit native stops without waiting for replies.
With nothing watched or shown the main thread sleeps until a call. EOF closes admission before queued jobs can post.
Shutdown hides the pointer and gives the native streams one shared bounded stop wait, then exits without interpreter
teardown even if cleanup raised. Killing the process also ends its streams: they belong to the process.
"""

from __future__ import annotations

import base64
import collections
import concurrent.futures
import importlib.util
import io
import json
import os
import pathlib
import queue
import sys
import threading
import traceback
from typing import Any, Callable

SERVER_NAME = "mac_window_session"
IDLE_CHECK_S = 2.0  # the pause before an idle look when the sessions name no interval of their own
INSTRUCTIONS = (
    "Exact windows of running applications on this Mac, for this task. begin(app, window) binds a session to one window "
    "once and returns its session_id: name it in every later call. Sessions on different windows live side by side; none "
    "is ended for another. release(session_id) ends one, the task's end all. begin's capabilities say what each tool can "
    "do for that session, or why not. "
    "capture='image' (the default; macOS 14+, Screen Recording granted): frame() returns the latest complete image with "
    "seq and frame_age_ms; frame(after_seq=<last seq>, wait_ms=...) waits for a newer image and sends none when nothing "
    "changed. stream.last_report is separate evidence: idle means the window had not changed at that moment. A stopped "
    "stream, a withheld frame or a gone window gives no image and nothing restarts by itself. cleanup.confirmed is true "
    "only from a native answer or the stream's own end; an unconfirmed stop is release's to retry. "
    "capture='none' holds the window through Accessibility alone: no pictures and no Screen Recording grant. "
    "Without input a session is read-only and its images are capture-only: they carry no input coordinates. "
    "begin(input=true) acts without moving the user's pointer or typing. An open native menu can take the keys a person "
    "types in any app, so an action that may open one is refused (modal_menu_tracking_refused) unless that very call or "
    "step carries modal_tracking='allow'; a MenuItem without a submenu opens nothing: press it directly. act(do, select) "
    "performs one element's own Accessibility action; click(click_frame, x, y) acts at a pixel of the PNG that issued "
    "click_frame. It presses the one control shown there through Accessibility even while another window is focused. "
    "If the image, identity or permission has changed, observe the window again; no other input is substituted. "
    "Begin and each input frame say click: ready when an attempt can "
    "be made, else the reason it would be refused. Before an action a crimson Ouroboros pointer sets off to the spot; "
    "its pointer facts are separate from the action's. The task's Stop is checked before each effect's final target "
    "checks. An admitted effect can still be submitted until cancellation or EOF arrives; a refusal is never replayed. "
    "Use window_tree and computer_execute for dependent "
    "semantic steps; watch samples one small region around an action. Dispatch alone does not confirm an effect, and "
    "an error after it leaves the outcome unknown: observe the window."
)


def load_stream(file="macos_stream.py") -> Any:
    """``macos_stream.py`` beside this file, by its path (``-I`` keeps this folder off ``sys.path``)."""
    path = pathlib.Path(__file__).resolve().with_name(file)
    spec = importlib.util.spec_from_file_location("_unix_computer_use_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


program = load_stream("window_program.py")  # the steps and the Accessibility verbs, named once for both tools
preview = load_stream('window_preview.py')
stops = load_stream("window_stop.py")  # the host's per-call Stop check, read from each tools/call's own _meta
EFFECTS = ("act", "click", "computer_execute")  # each effect they make is checked against the host's Stop
_STEPPED = ("begin", "frame", *EFFECTS)  # begin and frame only read whether the check exists, to say what can act
_WATCH = {"type": "object", "additionalProperties": False,
          "description": "Capture a small region in held PNG pixels (top left); return ordered contact sheet, "
                         "including samples during AX and wait_ms after readback. No second stream or input mapping.",
          "required": ["x", "y", "width", "height", "wait_ms"],
          "properties": {"x": {"type": "integer", "minimum": 0}, "y": {"type": "integer", "minimum": 0},
                         "width": {"type": "integer", "minimum": 1, "maximum": 320},
                         "height": {"type": "integer", "minimum": 1, "maximum": 200},
                         "wait_ms": {"type": "integer", "minimum": 0, "maximum": 2000}}}
_SESSION = {"type": "string", "description": "session_id returned by begin"}
_LONE = {"type": "string", "description": "session_id returned by begin; needed once several sessions are held"}
_BASE = {"type": "string", "description": "Last complete window_tree revision for diff, empty string for full"}
_WINDOW = {"type": ["integer", "string"], "description": "Positive integer window_id or exact title string, as window_list prints "
                                                         "them; with capture='none' the exact title"}
TOOLS: tuple[dict[str, Any], ...] = (
    {"name": "begin",
     "description": "Open a session on one window: resolve app (name, bundle id or pid:<n>; never launched), select "
                    "exactly one of its windows and stream it (at most 1280x800, 5 fps, no cursor), or hold it through "
                    "Accessibility alone with capture='none'. Refused without a unique match or grant, or if held in "
                    "the same capture mode. No permission prompt. Other sessions stay. Returns session_id, "
                    "capabilities and stage_ms, no image; a refusal from begin names its failed stage.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["app", "window"],
                     "properties": {"app": {"type": "string"}, "window": _WINDOW,
                                    "capture": {"type": "string", "enum": ["image", "none"], "default": "image",
                                                "description": "none: no pictures and no Screen Recording grant; "
                                                               "window_tree, act and programs work"},
                                    "input": {"type": "boolean", "default": False,
                                              "description": "Let this session act on the window: act, programs "
                                                             "that act and, with images, click (capabilities say "
                                                             "whether each can)."}}}},
    {"name": "frame",
     "description": "The session's latest complete image with its facts (seq, frame_age_ms, stream.last_report). With "
                    "after_seq, only a newer image is sent; wait_ms (at most 10000) waits for one. Binding an image "
                    "for semantic clicks has its own measured click_evidence_ms. On ax_frame_unproven request frame "
                    "without after_seq, or use act by selector. No image when the stream stopped, the frame was "
                    "withheld (blank, suspended) or the window is gone.",
     "inputSchema": {"type": "object", "additionalProperties": False,
                     "properties": {"session_id": _LONE, "after_seq": {"type": "integer", "minimum": 0},
                                    "wait_ms": {"type": "integer", "minimum": 0, "default": 0}}}},
    {"name": "act",
     "description": "In an input-enabled session, do one semantic action of one element of the held window through "
                    "its own Accessibility interface (the app may raise itself: see front_before/front_after). "
                    "show_menu, or a press that may open a native menu (popup, menu button, bar item, submenu, no role), "
                    "needs modal_tracking='allow'. The element must offer it; set_value writes a field's text, "
                    "select_item selects a row or another selectable element. Name the element from a fresh window_tree "
                    "by role, exact label and/or identifier (nth among matches, includes web unless include_web=false). "
                    "Returns it read before and after.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["session_id", "do", "select"],
                     "properties": {"session_id": _SESSION, "watch": _WATCH,
                                    "do": {"type": "string", "enum": list(program.AX_ACTIONS)},
                                    "select": {"type": "object", "additionalProperties": False,
                                               "properties": {"role": {"type": "string"}, "label": {"type": "string"},
                                                              "identifier": {"type": "string"},
                                                              "nth": {"type": "integer", "minimum": 1},
                                                              "include_web": {"type": "boolean"}}},
                                    "text": {"type": "string", "description": "set_value only; \"\" clears"},
                                    "modal_tracking": program.MODAL_TRACKING}}},
    {"name": "click",
     "description": "Press one control through Accessibility, at top-left pixel coordinates of the PNG that issued "
                    "click_frame. Requires the held window, Accessibility, Stop and an input frame marked "
                    "click: ready; refuses changed pixels, an ambiguous control or, without modal_tracking='allow', a "
                    "press that may open a native menu. One-use token: observe after dispatch, never replay a lost call.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["session_id", "click_frame", "x", "y"],
                     "properties": {"session_id": _SESSION, "click_frame": {"type": "string"}, "x": {"type": "number"},
                                    "y": {"type": "number"}, "modal_tracking": program.MODAL_TRACKING}}},
    {"name": "release",
     "description": "End one session and its stream; safe to call without one. If the stop is not confirmed, call it "
                    "again: another image session on that window must wait for confirmation.",
     "inputSchema": {"type": "object", "additionalProperties": False, "properties": {"session_id": _LONE}}},
    {"name": "window_tree", "description": "Read the held window's Accessibility tree, with or without input. Full by default, "
     "or changes against base if complete and comparable. Node numbers never authorize input.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["session_id"],
                     "properties": {"session_id": _SESSION, "base": _BASE}}},
    {"name": "computer_execute", "description": "Run a bounded conditional Accessibility program on this window. "
     "Use for known low-risk steps only. No shell, pointer or keyboard. Stop on ambiguity, error or uncertainty; "
     "inspect receipts and re-observe before deciding what to do. Do not replay a lost call. A session without input, "
     "or a server without the host's Stop check, runs programs that only read. A step that may open a native menu needs "
     "its own modal_tracking='allow'; if the step itself names one, the program does not start. Omit base to return "
     "just the program result; pass base to also compare the final tree. watch_step is a zero-based action index.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["session_id", "steps"],
                     "properties": {"session_id": _SESSION, "steps": program.STEPS_SCHEMA,
                                    "base": _BASE, "watch": _WATCH, "watch_step": {"type": "integer", "minimum": 0},
                                    "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 15000}}}},
    preview.ANNOTATE_TOOL,
)


def dispatch(sessions: Any, name: str, arguments: Any, cancelled: Callable[[], bool] = lambda: False,
             step: Callable[..., str] | None = None, *, viewer=None) -> tuple[dict[str, Any], bytes | None]:
    """One tool call on the main thread -> (facts, png or None); nothing raised leaves here.

    ``step`` is this call's own host Stop check (``window_stop.step_stop`` of its ``_meta``). Without one the
    environment alone decides, and no call's authority stands in for another's: an effect is then refused."""
    if name not in {tool["name"] for tool in TOOLS}:
        return {"ok": False, "reason": "unknown_tool", "error": f"no tool {name!r}"}, None
    try:
        args = arguments if arguments is not None else {}
        if name == 'annotate':
            if viewer is None:
                return {'ok': False, 'reason': 'preview_unavailable'}, None
            return viewer.annotate(args)
        if name in _STEPPED:
            facts, png = getattr(sessions, name)(args, cancelled, step=step if step is not None else stops.step_stop(None))
        elif name == "window_tree":
            facts, png = getattr(sessions, name)(args, cancelled)
        else:
            facts, png = getattr(sessions, name)(args)
    except Exception as exc:  # noqa: BLE001 - the model reads the failure; the server and its session stay
        return {"ok": False, "reason": "server_error", "error": f"{type(exc).__name__}: {exc}"}, None
    if viewer is not None:
        try:
            viewer.observe(name, facts, png)
        except Exception:  # an optional viewer must not erase an input receipt
            facts = {**facts, 'preview': viewer.after_error()}
    return facts, png


class MainThread:
    """Calls handed to the process's main thread, run there one at a time in the order they were handed over.

    ``idle`` runs when the queue stays empty for ``idle_s``; ``tick`` runs after every job. The sessions use both
    callbacks for pointer steps and a monotonic stream check, which does not restart its timer when a job arrives.
    Neither callback waits for native stop replies. An exception in either is reported without ending the loop.

    The viewers' jobs (``preview_call``) wait in their own queue, in order, each with its own future: between two
    calls every one of them runs, and while a call waits natively (``poll_preview`` from its wait slices) the light
    ones do, so a person's take is confirmed while a program or a frame wait is under way. A heavy one (an
    Accessibility read, a look that may wait) runs only where a call merely waits for a frame, or between calls.
    None runs inside another, and none inside an MCP job's effect."""

    def __init__(self, idle: Callable[[], None] | None = None, idle_s: float | Callable[[], float] = 0.0,
                 tick: Callable[[], None] | None = None) -> None:
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._idle, self._idle_s, self._tick = idle, idle_s, tick
        self.closing = threading.Event()
        self._admission = threading.Lock()
        self._previews: collections.deque = collections.deque()  # (work, future, heavy), oldest first
        self._polling = False
        self._wake_preview = object()  # a queued wake must not retain a completed future and its PNG

    def call(self, work: Callable[[], Any]) -> Any:
        """Run ``work`` on the main thread and return its result (from any other thread)."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._admission:
            if self.closing.is_set():
                return _cancelled()
            self._jobs.put((work, future))
        return future.result()

    def preview_call(self, work: Callable[[], Any], *, heavy: bool = False, wait: bool = True,
                     timeout: float | None = None) -> Any:
        """Hand a viewer's ``work`` to the main thread -> its result, or with ``wait=False`` its future.

        After ``close`` the future is cancelled at once. A ``timeout`` that passes cancels a job that has not
        started, and raises ``concurrent.futures.TimeoutError``; a started one finishes unobserved."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._admission:
            if self.closing.is_set():
                future.cancel()
            else:
                self._previews.append((work, future, heavy))
                self._jobs.put(self._wake_preview)
        if not wait:
            return future
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise

    def poll_preview(self, *, heavy: bool = True) -> None:
        """Run the viewers' waiting jobs on this thread, in order: all of them, or with ``heavy=False`` (inside a
        native wait slice of a call) only the light ones. Never nested."""
        if self._polling:
            return
        self._polling = True
        try:
            while True:
                with self._admission:
                    job = next((job for job in self._previews if heavy or not job[2]), None)
                    if job is None:
                        return
                    self._previews.remove(job)
                work, future, _heavy = job
                if not future.set_running_or_notify_cancel():
                    continue  # its waiter gave up before it started
                try:
                    if self.closing.is_set():
                        future.set_exception(concurrent.futures.CancelledError())
                    else:
                        future.set_result(work())
                except BaseException as exc:  # noqa: BLE001 - the viewer thread is waiting on this future
                    future.set_exception(exc)
                    if not isinstance(exc, Exception):
                        raise
                del job, work, future
        finally:
            self._polling = False

    def close(self) -> None:
        with self._admission:
            if not self.closing.is_set():
                self.closing.set()
                self._jobs.put(None)
            pending, self._previews = list(self._previews), collections.deque()
        for _work, future, _heavy in pending:
            future.cancel()

    def run(self) -> None:
        """Serve calls until ``close``; a waiting main thread costs nothing."""
        while True:
            job = self._next_job()
            if job is None:
                return
            if job is self._wake_preview:
                self.poll_preview(heavy=True)
            else:
                self._perform(job)
            if self._tick is not None:
                self._quietly(self._tick)

    @staticmethod
    def _quietly(look: Callable[[], None]) -> None:
        try:
            look()
        except Exception:  # noqa: BLE001 - what happens between calls may never end the server
            traceback.print_exc()

    def _perform(self, job):
        work, future = job
        try:
            future.set_result(_cancelled() if self.closing.is_set() else work())
        except BaseException as exc:  # noqa: BLE001 - the caller is waiting on this future
            future.set_exception(exc)
            if not isinstance(exc, Exception):
                raise

    def _next_job(self) -> Any:
        """The next job, or ``None`` at ``close``; a jobless moment runs the idle look, if one is set."""
        while True:
            idle_s = self._idle_s() if callable(self._idle_s) else self._idle_s
            if self._idle is None or idle_s <= 0:
                return self._jobs.get()
            try:
                return self._jobs.get(timeout=idle_s)
            except queue.Empty:
                self._quietly(self._idle)


def _cancelled():
    """The answer to any tool call that ended before it ran (begin, frame and release as well as act and click)."""
    return {"ok": False, "reason": "cancelled", "dispatch": "not_sent",
            "error": "The call ended before it ran."}, None


def build_server(call: Callable[[str, Any, threading.Event, Callable[..., str]], tuple[dict[str, Any], bytes | None]]) -> Any:
    """The MCP server whose tools answer through the main thread with a per-request cancellation signal and the
    request's own host Stop check, read from the ``_meta`` of exactly this tools/call (the SDK's request context).

    A result is an error result exactly when its facts say ``ok`` is not true; an image rides beside them only when
    they say ``image: true``."""
    import anyio
    import mcp.types as types
    from mcp.server.lowlevel import Server

    server = Server(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.list_tools()
    async def list_tools() -> list[Any]:
        return [types.Tool(**tool) for tool in TOOLS]

    @server.call_tool(validate_input=False)  # WindowSessions validates: one owner, typed refusals
    async def call_tool(name: str, arguments: Any) -> Any:
        meta = server.request_context.meta  # this request's own: another call's authority never stands in
        step = stops.step_stop(meta.model_dump() if meta is not None else None)
        cancelled = threading.Event()
        try:
            facts, png = await anyio.to_thread.run_sync(call, name, arguments, cancelled, step, abandon_on_cancel=True)
        finally:
            cancelled.set()
        content: list[Any] = [types.TextContent(type="text", text=json.dumps(facts, ensure_ascii=False))]
        if png is not None and facts.get("image") is True:
            content.append(types.ImageContent(type="image", mimeType="image/png",
                                              data=base64.b64encode(png).decode("ascii")))
        return types.CallToolResult(content=content, isError=facts.get("ok") is not True)

    return server


def serve(call: Callable, close: Callable[[], None]) -> None:
    """Speak MCP over this process's stdio until the host closes stdin."""
    import anyio
    from mcp.server.stdio import stdio_server

    server = build_server(call)

    def stdin_line():
        line = stdin.readline()
        if not line:  # Signal from the reading thread, before MCP waits for any handlers.
            close()
        return line

    async def stdin_lines():
        while line := await anyio.to_thread.run_sync(stdin_line):
            yield line

    stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")

    async def run() -> None:
        async with stdio_server(stdin=stdin_lines()) as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(run)


def main() -> int:
    import mcp  # noqa: F401 - a missing SDK is named on stderr before anything starts

    sessions = load_stream().WindowSessions()
    def idle():
        if hasattr(sessions, 'idle_check'):
            sessions.idle_check()
        viewer.check()

    main_thread = MainThread(idle=idle,
                             idle_s=getattr(sessions, "idle_interval", IDLE_CHECK_S), tick=getattr(sessions, "tick", None))
    viewer = preview.Preview(sessions, main_thread.preview_call)
    sessions.poll_preview = main_thread.poll_preview
    sessions.preview_hold = viewer.handoff  # the person's hold and its takes, read before every effect
    sessions.preview_action = viewer.action  # where an action lands, for the person watching
    failed: list[bool] = []

    def call(name, arguments, cancelled, step):
        def stopped():
            return cancelled.is_set() or main_thread.closing.is_set()

        return main_thread.call(lambda: _cancelled() if stopped() else dispatch(sessions, name, arguments, stopped, step, viewer=viewer))

    def protocol() -> None:
        try:
            serve(call, main_thread.close)
        except BaseException:  # noqa: BLE001 - reported, then the process ends as on a closed stdin
            failed.append(True)
            traceback.print_exc()
        finally:
            main_thread.close()

    protocol_thread = threading.Thread(target=protocol, name="mcp-protocol", daemon=True)
    protocol_thread.start()
    try:
        main_thread.run()
    finally:
        try:
            viewer.close()
        finally:
            sessions.shutdown()
    protocol_thread.join(timeout=0.1)
    return 1 if failed else 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:  # noqa: BLE001 - reported; whatever ended main, the exit below must still happen
        traceback.print_exc()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except ValueError:  # the SDK's transport closed the stdout buffer it had wrapped
            pass
    # A callback of a stream that did not confirm its stop may still be held by a framework queue: ending without
    # interpreter teardown keeps it from running into a finalizing interpreter (as macos_capture.py ends).
    os._exit(code)
