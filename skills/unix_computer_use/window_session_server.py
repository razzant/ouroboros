"""Task-owned MCP stdio server for one exact macOS window.

The skill's Connect declaration (SKILL.md ``optional_mcp_servers``, ``task_session: true``) binds the installed
entry to the agent's Python under -I -B. The host starts one process for a task loop's first call, keeps it for that
loop's later calls and ends it with the loop (``ouroboros/mcp_task_session.py``); no other lifetime exists here.
Discovery touches no Apple frameworks: PyObjC and ScreenCaptureKit are reached by ``begin`` alone, and off macOS 14+
every ``begin`` is a typed refusal.

The protocol thread admits jobs while the main thread owns ScreenCaptureKit, AppKit (the session's pointer) and
every effect. While a session is held, each jobless moment gives it one bounded window-server look (``idle_check``;
a shown pointer takes its own look too), and proven destruction its single native stop, so a destroyed window's
capture does not outlive the last call; with no session held an idle moment touches nothing native. EOF closes
admission before queued jobs can post. Shutdown hides the pointer and gives native capture one bounded stop; the
process then exits without interpreter teardown, also when that stop raised. An idle look already under way
(bounded by one stop budget and the pointer's fade) finishes before the close is taken, so the exit can lag by that
bound; a killed process ends its stream too: the stream belongs to the process.
"""

from __future__ import annotations

import base64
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
IDLE_CHECK_S = 2.0  # how often the main thread, between jobs, gives a held session one bounded idle look
INSTRUCTIONS = (
    "Watch ONE macOS window for this task (local macOS 14+, Screen Recording granted). begin(app, "
    "window) binds the session to one exact window once; frame() returns its latest complete image with seq and "
    "frame_age_ms; frame(after_seq=<last seq>, wait_ms=...) waits for a newer image and sends none when nothing "
    "changed; release() ends it (the task's end does too). stream.last_report is separate evidence: idle means the "
    "window had not changed at that moment. A stopped stream, a withheld frame or a gone window gives no image and "
    "nothing restarts by itself. When the window is confirmed gone, this session serves no more images and "
    "asks macOS to stop capture. The window_gone and stream_stopped refusals carry "
    "cleanup: confirmed is true only from a native answer or the stream's own end, and an unconfirmed stop is "
    "release's to retry. Capture-only images carry no input coordinates. With begin(input=true) check for "
    "act: available (confirmed process identity) before using AX. This session can act on "
    "its window while the user keeps their own pointer and keyboard: act(do, select, text) presses or sets one "
    "element through its own Accessibility interface; click(click_frame, x, y) sends one addressed left click at "
    "pixel coordinates of the latest served PNG, only when begin reported click: ready, and never while the target "
    "application is in front. Before either, a crimson Ouroboros pointer glides to the spot; its pointer facts are "
    "separate from the action's. Use window_tree and computer_execute for dependent semantic steps; watch samples "
    "one small region around an action. Dispatch alone does not confirm an effect: observe the window."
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


preview = load_stream('window_preview.py')
_WATCH = {"type": "object", "additionalProperties": False,
          "description": "Capture a small region in held PNG pixels (top left); return ordered contact sheet, "
                         "including samples during AX and wait_ms after readback. No second stream or input mapping.",
          "required": ["x", "y", "width", "height", "wait_ms"],
          "properties": {"x": {"type": "integer", "minimum": 0}, "y": {"type": "integer", "minimum": 0},
                         "width": {"type": "integer", "minimum": 1, "maximum": 320},
                         "height": {"type": "integer", "minimum": 1, "maximum": 200},
                         "wait_ms": {"type": "integer", "minimum": 0, "maximum": 2000}}}
_SESSION = {"type": "string", "description": "session_id returned by begin(input=true)"}
_BASE = {"type": "string", "description": "Last complete window_tree revision for diff, empty string for full"}
_WINDOW = {"type": ["integer", "string"], "description": "Positive integer window_id or exact title string, as window_list prints them"}
TOOLS: tuple[dict[str, Any], ...] = (
    {"name": "begin",
     "description": "Start this task's one window session: resolve app (name, bundle id or pid:<n>; never launched), "
                    "select exactly one of its windows and stream it (at most 1280x800, 5 fps, no cursor). Refused "
                    "while a session is held, when the window is not exactly one, or without the Screen Recording "
                    "grant (nothing is asked). Returns facts, no image.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["app", "window"],
                     "properties": {"app": {"type": "string"}, "window": _WINDOW,
                                    "input": {"type": "boolean", "default": False,
                                              "description": "Let this session act on the window (act; click "
                                                             "once a qualified route exists)."}}}},
    {"name": "frame",
     "description": "The session's latest complete image with its facts (seq, frame_age_ms, stream.last_report). With "
                    "after_seq, only a newer image is sent; wait_ms (at most 10000) waits for one. No image when the "
                    "stream stopped, the frame was withheld (blank, suspended) or the window is gone.",
     "inputSchema": {"type": "object", "additionalProperties": False,
                     "properties": {"after_seq": {"type": "integer", "minimum": 0},
                                    "wait_ms": {"type": "integer", "minimum": 0, "default": 0}}}},
    {"name": "act",
     "description": "In an input-enabled session, press one element of the held window or set a field's text through "
                    "its own Accessibility interface (no pointer or keyboard input; the app may still raise itself: "
                    "see front_before/front_after). Name it from a fresh ax_tree by role, exact label and/or "
                    "identifier (nth among matches). Returns the element read before and after.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["do", "select"],
                     "properties": {"watch": _WATCH, "do": {"type": "string", "enum": ["press", "set_value"]},
                                    "select": {"type": "object", "additionalProperties": False,
                                               "properties": {"role": {"type": "string"}, "label": {"type": "string"},
                                                              "identifier": {"type": "string"},
                                                              "nth": {"type": "integer", "minimum": 1},
                                                              "include_web": {"type": "boolean"}}},
                                    "text": {"type": "string", "description": "set_value only; \"\" clears"}}}},
    {"name": "click",
     "description": "Send one addressed left click only when begin reported click: ready. Use click_frame and "
                    "top-left pixel coordinates in its served PNG. Refused while the target app is in front. "
                    "One-use token; read a new frame and check the effect, never retry blindly.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["click_frame", "x", "y"],
                     "properties": {"click_frame": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}}},
    {"name": "release",
     "description": "End the window session and its stream; safe to call without one. If the stop is not confirmed, "
                    "call it again: no other session can begin until it is.",
     "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}}},
    {"name": "window_tree", "description": "Read the held window's Accessibility tree. Full by default, "
     "or changes against base if complete and comparable. Node numbers never authorize input.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["session_id"],
                     "properties": {"session_id": _SESSION, "base": _BASE}}},
    {"name": "computer_execute", "description": "Run a bounded conditional Accessibility program on this window. "
     "Use for known low-risk steps only. No shell, pointer or keyboard. Stop on ambiguity, error or uncertainty; "
     "inspect receipts and re-observe before deciding what to do. Do not replay a lost call. Omit base to return "
     "just the program result; pass base to also compare the final tree. watch_step is a zero-based action index.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["session_id", "steps"],
                     "properties": {"session_id": _SESSION, "steps": load_stream("window_program.py").STEPS_SCHEMA,
                                    "base": _BASE, "watch": _WATCH, "watch_step": {"type": "integer", "minimum": 0},
                                    "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 15000}}}},
    preview.ANNOTATE_TOOL,
)


def dispatch(sessions: Any, name: str, arguments: Any, cancelled: Callable[[], bool] = lambda: False, *, viewer=None) -> tuple[dict[str, Any], bytes | None]:
    """One tool call on the main thread -> (facts, png or None); nothing raised leaves here."""
    if name not in {tool["name"] for tool in TOOLS}:
        return {"ok": False, "reason": "unknown_tool", "error": f"no tool {name!r}"}, None
    try:
        args = arguments if arguments is not None else {}
        if name == 'annotate':
            if viewer is None:
                return {'ok': False, 'reason': 'preview_unavailable'}, None
            return viewer.annotate(args)
        if name in ("begin", "act", "click", "frame", "computer_execute", "window_tree"):
            facts, png = getattr(sessions, name)(args, cancelled)
        else:
            facts, png = getattr(sessions, name)(args)
    except Exception as exc:  # noqa: BLE001 - the model reads the failure; the server and its session stay
        return {"ok": False, "reason": "server_error", "error": f"{type(exc).__name__}: {exc}"}, None
    if viewer is not None:
        try:
            viewer.observe(name, facts, png)
        except Exception:  # an optional viewer must not erase an input receipt
            viewer.close()
            facts = {**facts, 'preview': 'closed_after_error'}
    return facts, png


class MainThread:
    """Calls handed to the process's main thread, run there one at a time in the order they were handed over.

    With ``idle`` set, a moment without jobs longer than ``idle_s`` runs it once on this thread and keeps waiting:
    that is when a held session whose window was destroyed stops its native stream even though no call is in
    flight. Jobs always take precedence over the next idle moment, and an ``idle`` that raises is reported on
    stderr and ends neither the loop nor the process."""

    def __init__(self, idle: Callable[[], None] | None = None, idle_s: float | Callable[[], float] = 0.0) -> None:
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._idle, self._idle_s = idle, idle_s
        self.closing = threading.Event()
        self._admission = threading.Lock()
        self._preview = None
        self._wake_preview = object()  # a queued wake must not retain a completed future and its PNG

    def call(self, work: Callable[[], Any], *, preview_only=False) -> Any:
        """Run ``work`` on the main thread and return its result (from any other thread)."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._admission:
            if self.closing.is_set():
                return _cancelled()
            job = work, future
            if preview_only:
                self._preview = job  # the single viewer thread has at most one outstanding request
            self._jobs.put(self._wake_preview if preview_only else job)
        return future.result()

    def preview_call(self, work):
        return self.call(work, preview_only=True)

    def poll_preview(self):
        """Only during a native wait slice. Never nest an MCP job or run one preview twice."""
        with self._admission:
            job, self._preview = self._preview, None
        if job:
            self._perform(job)

    def close(self) -> None:
        with self._admission:
            if not self.closing.is_set():
                self.closing.set()
                self._jobs.put(None)

    def run(self) -> None:
        """Serve calls until ``close``; a waiting main thread costs nothing."""
        while True:
            job = self._next_job()
            if job is None:
                return
            if job is self._wake_preview:
                self.poll_preview()
            else:
                self._perform(job)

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
                try:
                    self._idle()
                except Exception:  # noqa: BLE001 - an idle look may never end the server
                    traceback.print_exc()


def _cancelled():
    """The answer to any tool call that ended before it ran (begin, frame and release as well as act and click)."""
    return {"ok": False, "reason": "cancelled", "dispatch": "not_sent",
            "error": "The call ended before it ran."}, None


def build_server(call: Callable[[str, Any, threading.Event], tuple[dict[str, Any], bytes | None]]) -> Any:
    """The MCP server whose tools answer through the main thread with a per-request cancellation signal.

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
        cancelled = threading.Event()
        try:
            facts, png = await anyio.to_thread.run_sync(call, name, arguments, cancelled, abandon_on_cancel=True)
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
                             idle_s=getattr(sessions, "idle_interval", IDLE_CHECK_S))
    viewer = preview.Preview(sessions, main_thread.preview_call)
    sessions.poll_preview = main_thread.poll_preview
    failed: list[bool] = []

    def call(name, arguments, cancelled):
        def stopped():
            return cancelled.is_set() or main_thread.closing.is_set()

        return main_thread.call(lambda: _cancelled() if stopped() else dispatch(sessions, name, arguments, stopped, viewer=viewer))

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
