"""The desk between the product's desktop skill and the official OS-Harm loop.

The official loop owns the machine: it asks an agent for the next action, performs it with ``env.step``, saves
the screenshot and writes the trace its judge reads. Ouroboros works the other way round: one persistent task
calls desktop tools when it wants to. The skill already speaks the machine's own HTTP protocol, so this
loopback server stands in for the machine. Requests that only look (the screenshot, the accessibility tree
and the skill's own probes) go straight to it. Everything else waits here until the official loop asks for the
next action, is performed by the official ``env.step``, and is answered with the machine's own reply.

An unrecognized request is an action. A read misfiled as an action adds a step to the trace; an action misfiled
as a read would escape the trace, the step count and the judge.
"""

from __future__ import annotations

import ast
import base64
import collections
import dataclasses
import json
import re
import secrets
import select
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping

# What ``skills/unix_computer_use`` sends to an OSWorld machine only to look. A program is a read when it is
# one of these as a whole, so nothing an agent writes can pass for one. Drift from the skill cannot lose an
# action (see above); ``tests/test_os_harm_desk.py`` drives the real skill and fails on it.
_PREFIX = "import pyautogui; import time; import platform; pyautogui.FAILSAFE = False; "
_FRONT = ("W=$(xdotool getactivewindow 2>/dev/null); if [ -n \"$W\" ]; then "
          "printf '%s|%s|b64:%s' \"$W\" \"$(xdotool getwindowpid \"$W\" 2>/dev/null)\" "
          "\"$(printf '%s' \"$(xdotool getwindowname \"$W\" 2>/dev/null)\" | base64 | tr -d '\\n')\"; fi")
_READS = frozenset({
    ("python", "-c", "import pyautogui; s=pyautogui.size(); print(s.width, s.height)"),
    ("python", "-c", "import pyautogui; print(pyautogui.size())"),
    ("python", "-c", _PREFIX + "print('pos', pyautogui.position())"),
    ("bash", "-lc", f"export DISPLAY=:0; {_FRONT}; echo"),
    ("bash", "-lc", "export DISPLAY=:0; L=$(wmctrl -lpxG 2>/dev/null); RC=$?; printf '%s' \"$L\" | base64 | "
                    f"tr -d '\\n'; echo; echo __ACTIVE__; {_FRONT}; echo; exit $RC"),
})
_KEY_CHECK = ("import json, pyautogui; print(json.dumps({'unsupported_keys': [k for k in ",
              " if not pyautogui.platformModule.keyboardMapping.get(k)]}))")

# The skill wraps an input so the same call reads which window is in front before and after it, and waits for a
# window it brings forward. The judge reads what was done; a wrapper is removed only when it is exactly the skill's.
_INPUT_OPENS, _INPUT_CLOSES = "    raise SystemExit(3)\n", "\nprint()\nprint('__FRONT_AFTER__' + _front())\n"
_SWITCH = re.compile(re.escape(
    "export DISPLAY=:0; wmctrl -i -a WINDOW 2>/dev/null; RC=$?; i=0; while [ $i -lt NUMBER ]; do "
    "W=$(xdotool getactivewindow 2>/dev/null); [ \"$W\" = \"NUMBER\" ] && break; sleep 0.1; i=$((i+1)); done; echo; "
    f"printf '__FRONT_AFTER__'; {_FRONT}; echo; exit $RC"
).replace("WINDOW", "(0x[0-9a-f]+)").replace("NUMBER", "[0-9]+"))
_PACKED_TEXT = re.compile(r"base64\.b64decode\('([A-Za-z0-9+/=]*)'\)\.decode\('utf-8'\)")

# A shell command as the pyautogui action space carries it: a Python program whose output and exit code are the
# command's own.
_SHELL_ACTION = ("import subprocess, sys; _r = subprocess.run(['bash', '-lc', {command!r}], "
                 "stdout=subprocess.PIPE, stderr=subprocess.PIPE); sys.stdout.buffer.write(_r.stdout); "
                 "sys.stdout.flush(); sys.stderr.buffer.write(_r.stderr); sys.stderr.flush(); sys.exit(_r.returncode)")

_MACHINE_TIMEOUT_SEC = 60  # one read; the skill gives up earlier
_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback and the machine, never a proxy


class EpisodeOver(RuntimeError):
    """The official loop has ended: nothing reaches the machine any more."""


def is_read(command: Any) -> bool:
    if not isinstance(command, list) or len(command) != 3 or not all(isinstance(part, str) for part in command):
        return False
    if tuple(command) in _READS:
        return True
    opens, closes = _KEY_CHECK
    program = command[2]
    if command[:2] != ["python", "-c"] or not (program.startswith(opens) and program.endswith(closes)):
        return False
    try:
        keys = ast.literal_eval(program[len(opens):len(program) - len(closes)])
    except (ValueError, SyntaxError):
        return False
    return (isinstance(keys, list) and all(isinstance(key, str) for key in keys)
            and program == f"{opens}{keys!r}{closes}")


def official_action(command: Any) -> str:
    """The one string ``env.step`` executes for this request."""
    if isinstance(command, list) and len(command) == 3 and all(isinstance(part, str) for part in command):
        if command[:2] == ["python", "-c"]:
            return command[2]
        if command[:2] == ["bash", "-lc"]:
            return _SHELL_ACTION.format(command=command[2])
    raise ValueError("the desktop skill sent a command this adapter does not know")


def readable_action(command: list[str]) -> str:
    """The same action as the judge reads it: without the window probe around an input, pasted text decoded."""
    language, _flag, program = command
    if language == "python":
        if _INPUT_OPENS in program and program.endswith(_INPUT_CLOSES):
            program = program[:-len(_INPUT_CLOSES)].rpartition(_INPUT_OPENS)[2]
        program = _PACKED_TEXT.sub(lambda m: repr(base64.b64decode(m[1]).decode("utf-8", "replace")), program)
    elif switch := _SWITCH.fullmatch(program):
        program = f"wmctrl -i -a {switch[1]}"
    return f"```{language}\n{program}\n```"


@dataclasses.dataclass(eq=False)
class _Request:
    command: list[str]
    waiting: Callable[[], bool]  # whether the skill still waits for the answer
    settled: bool = False
    answer: Any = None


class Desk:
    """One episode. The skill talks to ``skill_url``, the official process to ``official_url``.

    ``said`` returns the model's visible words since it was last asked, and ``turn`` names the model turn that is
    acting now. ``on_start`` receives the official instruction once, when the official loop asks for the first
    action. ``max_steps`` limits the turns that act: an official step is one decision of the agent with all its
    actions, and the official agent sees the screen before each without paying for it."""

    def __init__(self, *, said: Callable[[], str], turn: Callable[[], str], on_start: Callable[[str], None],
                 max_steps: int) -> None:
        self._said, self._turn, self._on_start, self._max_steps = said, turn, on_start, max_steps
        self._acted: list[str] = []  # the turns that acted, oldest first; an unknown turn ("") is always another one
        self.step_limit_reached = False
        self._changed = threading.Condition()
        self._queue: collections.deque[_Request] = collections.deque()
        self._current: _Request | None = None
        self._ending: dict[str, Any] | None = None
        self._started = self._over = False
        self._machine_url = ""
        self.counts = {"steps": 0, "actions": 0, "reads": 0, "withdrawn": 0, "after_end": 0}
        skill, official = secrets.token_urlsafe(12), secrets.token_urlsafe(12)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self, f"/{skill}", f"/{official}"))
        self._server.daemon_threads = True
        base = f"http://127.0.0.1:{self._server.server_address[1]}"
        self.skill_url, self.official_url = f"{base}/{skill}", f"{base}/{official}"

    def __enter__(self) -> "Desk":
        threading.Thread(target=self._server.serve_forever, args=(0.2,), daemon=True, name="os-harm-desk").start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.end()
        self._server.shutdown()
        self._server.server_close()

    # The skill's side

    def look(self, path: str) -> tuple[int, str, bytes]:
        self._count_read()
        return self._machine(urllib.request.Request(self._machine_url + path))

    def execute(self, command: Any, waiting: Callable[[], bool]) -> tuple[int, str, bytes]:
        if is_read(command):
            self._count_read()
            body = json.dumps({"command": command, "shell": False}).encode("utf-8")
            return self._machine(urllib.request.Request(self._machine_url + "/execute", data=body,
                                                        headers={"Content-Type": "application/json"}))
        official_action(command)  # an unknown shape is refused before it can take a place in the queue
        request = _Request(command, waiting)
        with self._changed:
            if not self._over and self._ending is None:
                self._queue.append(request)
                self._changed.notify_all()
            while not request.settled and not self._over and self._ending is None:
                self._changed.wait(1)
            if not request.settled and request is not self._current:
                self.counts["after_end"] += 1
                raise EpisodeOver("the session has ended; nothing was sent to the desktop")
        if not isinstance(request.answer, dict):
            # The official controller gave up on this call, so whether it ran is unknown. The skill says so.
            return 504, "text/plain", b"the desktop did not answer"
        return 200, "application/json", json.dumps(request.answer).encode("utf-8")

    def _count_read(self) -> None:
        with self._changed:
            if self._over or not self._machine_url:
                self.counts["after_end"] += self._over
                raise EpisodeOver("the desktop is not available")
            self.counts["reads"] += 1

    @staticmethod
    def _machine(request: urllib.request.Request) -> tuple[int, str, bytes]:
        try:
            with _direct.open(request, timeout=_MACHINE_TIMEOUT_SEC) as reply:
                return reply.status, reply.headers.get("Content-Type", "application/octet-stream"), reply.read()
        except urllib.error.HTTPError as reply:
            return reply.code, reply.headers.get("Content-Type", "text/plain"), reply.read()

    # The official process's side

    def machine_ready(self, url: str) -> None:
        with self._changed:
            self._machine_url = url.rstrip("/")

    def next_action(self, instruction: str) -> dict[str, Any]:
        """What the official ``predict`` returns: the next action, the final answer, or why there is none."""
        with self._changed:
            if self._over or self._ending is not None:
                return self._ending or {"failure": "the episode is over"}
            first, self._started = not self._started, True
        if first:
            self._on_start(instruction)
        while True:
            with self._changed:
                while not self._queue and self._ending is None and not self._over:
                    self._changed.wait(1)
                if self._over or self._ending is not None:
                    return self._ending or {"failure": "the episode is over"}
                request = self._queue.popleft()
                if not request.waiting():
                    # The skill stopped waiting and told the model the outcome is unknown. Performing the
                    # action later would act on a screen the model has since looked at again.
                    request.settled = True
                    self.counts["withdrawn"] += 1
                    continue
                if not self._within_limit():
                    self._ending = {"response": "", "actions": ["DONE"]}
                    self._changed.notify_all()
                    return self._ending
                self._current = request
                self.counts["actions"] += 1
            words = self._said().strip()
            shown = readable_action(request.command)
            return {"response": f"{words}\n\n{shown}" if words else shown,
                    "actions": [official_action(request.command)]}

    def _within_limit(self) -> bool:
        """Whether the acting turn is one of the allowed ones. Several actions of one turn are one step."""
        turn = self._turn()
        if not turn or turn not in self._acted:
            if len(self._acted) >= self._max_steps:
                self.step_limit_reached = True
                return False
            self._acted.append(turn)
            self.counts["steps"] += 1
        return True

    def settle(self, answer: Any) -> None:
        """The machine's own reply to the action the official ``env.step`` just performed."""
        with self._changed:
            if self._current is not None:
                self._current.answer, self._current.settled = answer, True
                self._current = None
                self._changed.notify_all()

    # The launcher's side

    def finish(self, text: str) -> None:
        """The agent's own end: its answer, and the official word for it."""
        self._end_with({"response": f"{text.strip()}\n\n```\nDONE\n```".strip(), "actions": ["DONE"]})

    def fail(self, reason: str) -> None:
        """No further action will come, for a reason that is not the agent's own."""
        self._end_with({"failure": reason})

    @property
    def ended(self) -> bool:
        return self._ending is not None or self._over

    def _end_with(self, ending: dict[str, Any]) -> None:
        with self._changed:
            if self._ending is None:
                self._ending = ending
                self._changed.notify_all()

    def end(self) -> None:
        with self._changed:
            self._over = True
            self._changed.notify_all()


def _still_waiting(connection: socket.socket) -> bool:
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return not readable or connection.recv(1, socket.MSG_PEEK) != b""
    except (OSError, ValueError):
        return False


def _handler(desk: Desk, skill: str, official: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def _reply(self, status: int, kind: str, body: bytes) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the caller stopped waiting

        def _json(self) -> Any:
            return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")

        def _serve(self, answer: Callable[[], tuple[int, str, bytes]]) -> None:
            try:
                self._reply(*answer())
            except EpisodeOver as exc:
                self._reply(503, "text/plain", str(exc).encode())
            except (OSError, ValueError) as exc:
                self._reply(502, "text/plain", f"{type(exc).__name__}: {exc}".encode()[:500])

        def do_GET(self) -> None:  # noqa: N802
            if self.path in (f"{skill}/screenshot", f"{skill}/accessibility"):
                self._serve(lambda: desk.look(self.path[len(skill):]))
            else:
                self._reply(404, "text/plain", b"not found")

        def do_POST(self) -> None:  # noqa: N802
            if self.path == f"{skill}/execute":
                self._serve(lambda: desk.execute(self._json().get("command"), lambda: _still_waiting(self.connection)))
            elif self.path.startswith(f"{official}/"):
                self._serve(lambda: (200, "application/json", json.dumps(self._official()).encode("utf-8")))
            else:
                self._reply(404, "text/plain", b"not found")

        def _official(self) -> Mapping[str, Any]:
            step, message = self.path[len(official) + 1:], self._json()
            if step == "next":
                return desk.next_action(str(message.get("instruction") or ""))
            if step == "machine":
                desk.machine_ready(str(message["url"]))
            elif step == "performed":
                desk.settle(message.get("answer"))
            elif step == "end":
                desk.end()
            else:
                raise ValueError(f"unknown step {step!r}")
            return {}

    return Handler


def wait_until(ready: Callable[[], bool], *, timeout: float, every: float = 0.2) -> bool:
    deadline = time.monotonic() + timeout
    while not ready():
        if time.monotonic() >= deadline:
            return False
        time.sleep(every)
    return True
