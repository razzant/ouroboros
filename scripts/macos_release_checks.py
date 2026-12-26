"""The checks of the installed macOS app, and of one Stop inside the core, for one release.

macos_release_smoke.py imports this module only on a disposable Mac and only after replacing
its own environment, because the scenario harness below imports the product. Each check
returns what it observed or raises. Where the system can be asked, the app's own word is not
taken: a process is known by its pid and birth, its program by the kernel, a commit by Git.
"""
from __future__ import annotations

import ctypes
import hashlib
import http.client
import json
import os
import plistlib
import queue
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Callable, Iterable, NamedTuple
from xml.etree import ElementTree

from devtools.benchmarks.common.server_runner import _FINAL_STATUSES, _api_status, supervisor_state_is_ready
from ouroboros.config import AGENT_SERVER_PORT as PORT, PANIC_EXIT_CODE
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.platform_layer import kill_process_group_id, subprocess_new_group_kwargs
from ouroboros.process_containment import pids_with_env_marker
from ouroboros.process_scope import installation_marker
from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from ouroboros.update_channels import UPDATE_CHANNEL_BRANCHES
from tests.system_e2e.harness import (
    ArtifactOracle, LoopbackModelServer, assert_settings_keyless, conversation_turn_row, keyless_settings,
    message_text, scripted_completion, stand_inputs, stand_marker, wait_until, write_settings_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNER_CHAT = 1
APP_PORTS = (PORT, SETTINGS_DEFAULTS["LOCAL_MODEL_PORT"], SETTINGS_DEFAULTS["OUROBOROS_HOST_SERVICE_PORT"])
NOT_ASKED = "Nothing to add."  # the local model's answer to every request these checks did not script
# Seconds. A first start unpacks the repository and compiles the core on a cold runner.
START, REPLY, SETTLE = 480, 240, 120
PANIC_ANSWER = 2  # then the page tells its owner that Panic was not confirmed (web/modules/panic.js)


class CheckFailed(Exception):
    """The release does not do what its proof would say."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def git(folder: Path, *command: str) -> str:
    """One Git command in *folder*, under an author that exists only for these checks."""
    done = subprocess.run(
        ["git", "-C", str(folder), "-c", "user.name=Release check", "-c", "user.email=release-check@localhost",
         *command], capture_output=True, text=True, errors="replace", timeout=300)
    require(done.returncode == 0, f"git {command[0]} in {folder.name} failed: {done.stderr.strip()[-400:]}")
    return done.stdout.strip()


# —— Processes, as the system names them ——


class Process(NamedTuple):
    pid: int
    ppid: int
    born: str
    command: str


def process_table(listing: str) -> dict[int, Process]:
    """The live processes of one ``ps`` listing by pid; a zombie has already ended."""
    table = {}
    for line in listing.splitlines():
        # pid, parent, state, the five words of lstart ("Fri Dec 25 03:32:02 2026"), the command.
        fields = line.split(None, 8)
        if not fields or fields[2:3] and fields[2].startswith("Z"):
            continue
        # A row dropped in silence would pass for a process that has ended.
        require(len(fields) >= 8, f"the list of processes has an unreadable row: {line[:200]}")
        table[int(fields[0])] = Process(int(fields[0]), int(fields[1]), " ".join(fields[3:8]), "".join(fields[8:]))
    return table


def read_processes() -> dict[int, Process]:
    """Every live process of this computer; a list without its own reader is not the whole list."""
    columns = [word for name in ("pid", "ppid", "stat", "lstart", "command") for word in ("-o", f"{name}=")]
    table = process_table(subprocess.run(["/bin/ps", "-axww", *columns], env={"LC_ALL": "C"}, capture_output=True,
                                         text=True, errors="replace", check=True, timeout=60).stdout)
    require({1, os.getpid()} <= set(table), "the list of processes is incomplete")
    return table


def tree_below(root: int, table: dict[int, Process]) -> dict[int, Process]:
    """*root* and every live process below it."""
    tree, waiting = {}, [root]
    while waiting:
        pid = waiting.pop()
        if pid in table and pid not in tree:
            tree[pid] = table[pid]
            waiting += [process.pid for process in table.values() if process.ppid == pid]
    return tree


def still_alive(seen: Iterable[Process], table: dict[int, Process]) -> list[Process]:
    """Those of *seen* that still run: the same pid with another birth is another process."""
    return [process for process in seen if process.pid in table and table[process.pid].born == process.born]


def program_of(pid: int) -> Path:
    """The program file the kernel runs as *pid*."""
    path = ctypes.create_string_buffer(4096)  # PROC_PIDPATHINFO_MAXSIZE
    length = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidpath(pid, path, len(path))
    require(length > 0, f"the system names no program for process {pid}: {os.strerror(ctypes.get_errno())}")
    return Path(os.fsdecode(path.value))


def listeners(*ports: int) -> set[int] | None:
    """The processes that listen on one of *ports*; None when the system did not say.

    lsof ends with 1 both when nobody listens and when it could not look. So it is also asked for a port of this
    very process, and an answer without this process is none. Nor is one that ended neither with 0 nor with 1: lsof
    was cut off and may have left a listener out.
    """
    with socket.create_server(("127.0.0.1", 0)) as own:
        asked = [f"-iTCP:{port}" for port in (*ports, own.getsockname()[1])]
        answer = subprocess.run(["/usr/sbin/lsof", "-nP", "-t", *asked, "-sTCP:LISTEN"],
                                capture_output=True, text=True, timeout=60)
    found = {int(pid) for pid in answer.stdout.split()}
    return found - {os.getpid()} if answer.returncode in (0, 1) and os.getpid() in found else None


def panic_exit_codes(logs: Path) -> list[int]:
    """The server's exit code in every Panic the launcher logged; the launcher itself always ends with 0."""
    return [int(code) for path in sorted(logs.glob("launcher.log*")) for code in re.findall(
        r"Panic stop \(exit code (-?\d+),", path.read_text(encoding="utf-8", errors="replace"))]


# —— The app and the person in front of it ——


class InstalledApp:
    """One installation: the app copied into an empty folder, its HOME, and the processes below its launcher."""

    def __init__(self, source: Path, root: Path, environment: dict[str, str], *, commit: str, tag: str) -> None:
        self.root, self.environment, self.commit, self.tag = root, environment, commit, tag
        self.home = Path(environment["HOME"])
        self.repo, self.data = self.home / "Ouroboros/repo", self.home / "Ouroboros/data"
        self.feed = root / "feed"  # where the app's official address leads; empty until check_update fills it
        self.output = root / "app-output.log"
        # The job makes the release's SBOM from *source* afterwards, so the app runs from a copy of its own, as a
        # person copies it out of the DMG. The copy takes as much as the app, 1.6 GB for 7.9.0, and
        # macos_release_smoke.py removes it with *root*.
        self.bundle = root / source.name
        subprocess.run(["/usr/bin/ditto", str(source), str(self.bundle)], check=True, timeout=600)
        contents = self.bundle / "Contents"
        program = plistlib.loads((contents / "Info.plist").read_bytes())["CFBundleExecutable"]
        self.executable = contents / "MacOS" / program
        self.manifest = json.loads((contents / "Resources/repo_bundle_manifest.json").read_text(encoding="utf-8"))
        self.launcher: subprocess.Popen | None = None
        self.seen: dict[tuple[int, str], Process] = {}  # every process met below the launcher, by pid and birth

    def configure(self, model: LoopbackModelServer) -> None:
        """What setup would leave: a model connection that needs no account, and no network source."""
        built_in = {"id": "builtin", "name": "Built in", "kind": "builtin", "trust": "trusted", "confirmed": True}
        settings = keyless_settings(model, OUROBOROS_MAX_WORKERS=1, OUROBOROS_SKILL_SOURCES=json.dumps([built_in]))
        assert_settings_keyless(settings)
        self.data.mkdir(parents=True)
        write_settings_file(self.data / "settings.json", settings)
        # Git itself sends the official address to the local feed, so the app's own Update runs unchanged.
        official = self.manifest["managed_remote_url"].removesuffix(".git")
        (self.home / ".gitconfig").write_text(
            f'[url "{self.feed}"]\n\tinsteadOf = {official}.git\n\tinsteadOf = {official}\n'
            '[protocol]\n\tallow = never\n[protocol "file"]\n\tallow = always\n', encoding="utf-8")

    def start(self) -> None:
        with self.output.open("ab") as output:
            self.launcher = subprocess.Popen(
                [str(self.executable), "--no-ui"], cwd=self.home, env=self.environment, stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT, **subprocess_new_group_kwargs())

    def quit(self, server: Process) -> None:
        """The app's ordinary end: its launcher is asked once, ends by itself and takes its server along."""
        self.launcher.terminate()
        try:
            code = self.launcher.wait(timeout=SETTLE)
        except subprocess.TimeoutExpired:
            raise CheckFailed(f"the app was asked to quit and still runs after {SETTLE} s") from None
        require(code == 0, f"the app exited with {code} when it was asked to quit")
        require(not still_alive([server], read_processes()), f"the app has quit and its server {server.pid} still runs")

    def close(self) -> None:
        """End an app that still runs after its last check or a failed one.

        Only its launcher and the group that start() gave the launcher get a signal.
        """
        if self.launcher is None or self.launcher.poll() is not None:
            return
        self.launcher.terminate()
        try:
            self.launcher.wait(timeout=60)
        except subprocess.TimeoutExpired:
            kill_process_group_id(self.launcher.pid)
            self.launcher.wait(timeout=30)

    def show_logs(self) -> None:
        logs = self.data / "logs"
        for path in (self.output, logs / "launcher.log", logs / "agent_stdout.log", logs / "supervisor.jsonl"):
            if path.is_file():
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
                print(f"—— the end of {path.name}", *(line[:600] for line in lines), sep="\n", flush=True)

    def wait_for(self, what: str, probe: Callable[[], object], timeout: float):
        """The first true answer of *probe*; an app that ended meanwhile can never give one."""
        deadline = time.monotonic() + timeout
        while not (found := probe()):
            require(self.launcher.poll() is None, f"the app exited with {self.launcher.returncode}; expected {what}")
            require(time.monotonic() < deadline, f"no {what} within {timeout:.0f} s")
            time.sleep(0.5)
        return found

    def ask(self, method: str, path: str, body: dict | None = None, *, timeout: float = 60) -> dict:
        """``{"status", "body"}`` of one request; status 0 when the app gave no answer."""
        try:
            return _api_status(f"http://127.0.0.1:{PORT}", method, path, body, timeout=timeout)
        except http.client.HTTPException as lost:
            return {"status": 0, "body": {}, "error": repr(lost)}

    def file(self, path: str, kind: str) -> str:
        """The text of one file of the page; a browser refuses a script or a style that comes as another *kind*."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=60) as answer:
                came, text = answer.headers.get_content_type(), answer.read().decode("utf-8")
        except OSError as lost:
            raise CheckFailed(f"the app does not serve {path}: {lost}") from None
        require(came == kind and text.strip(), f"the app serves {path} as {came} with {len(text)} characters")
        return text

    def state(self) -> dict:
        return self.ask("GET", "/api/state")["body"]

    def history(self) -> list[dict]:
        return self.ask("GET", f"/api/chat/history?chat_id={OWNER_CHAT}")["body"].get("messages") or []

    def _remember(self, tree: dict[int, Process]) -> dict[int, Process]:
        self.seen.update({(process.pid, process.born): process for process in tree.values()})
        return tree

    def tree(self) -> dict[int, Process]:
        return self._remember(tree_below(self.launcher.pid, read_processes()))

    def survivors(self, scope: str) -> list[str]:
        """What still runs of this installation and who holds its ports; only a census read to its end can be empty.

        A process is the app's own when it was ever met below the launcher or descends from one that was, when it
        names the installation's folder, or when it carries *scope*, the marker the server gives its children.
        macOS hides the environment of its own programs (/bin/sleep), so the marker alone would miss those.
        """
        marked, table, holders = pids_with_env_marker(scope), read_processes(), listeners(*APP_PORTS)
        for process in still_alive(self.seen.values(), table):
            self._remember(tree_below(process.pid, table))
        left = [f"{process.pid} {process.command}" for process in table.values()
                if (process.pid, process.born) in self.seen or process.pid in (marked or [])
                or str(self.root) in process.command]
        if holders:
            left.append(f"the listeners {sorted(holders)} on the app's ports {APP_PORTS}")
        if marked is None:
            left.append("unknown: the environments of the processes could not be read")
        if holders is None:
            left.append("unknown: the system did not say who listens on the app's ports")
        return left

    def wait_gone(self, scope: str) -> None:
        """Until one census is read to its end and empty. A census that a busy Mac did not finish proves nothing."""
        deadline, left = time.monotonic() + SETTLE, []
        while True:
            try:
                left = self.survivors(scope)
                if not left:
                    return
            except (CheckFailed, subprocess.SubprocessError) as unread:
                left = left or [f"unknown: {unread}"]
            require(time.monotonic() < deadline, f"still running after Panic: {left}")
            time.sleep(0.5)

    def server(self) -> Process | None:
        """The launcher's child that runs the installed repository's server, once it alone holds the app's port."""
        script, holders = str(self.repo / "server.py"), listeners(PORT)
        return next((process for process in self.tree().values() if process.ppid == self.launcher.pid
                     and script in process.command and holders == {process.pid}), None)

    def wait_ready(self, replaced: Process | None = None) -> Process:
        """The server that takes work now, after *replaced* when an update restarts it."""
        def ready():
            server = self.server()
            return server if server and server != replaced and supervisor_state_is_ready(self.state()) else None

        server = self.wait_for("server ready for work", ready, START)
        program = program_of(server.pid)
        require(program.is_relative_to(self.bundle), f"the server runs {program}, not a program of the installed app")
        return server

    def wait_quiet(self, task_id: str) -> str:
        """How the turn ended, once the chat is quiet and the next message opens a turn of its own."""
        def ended():
            status = self.ask("GET", f"/api/tasks/{task_id}")["body"].get("status")
            return status if status in _FINAL_STATUSES and self.state().get("active_chat_activities") == [] else ""

        return self.wait_for(f"end of turn {task_id}", ended, SETTLE)

    def wait_completed(self, task_id: str) -> str:
        """A turn that has to succeed: its reply can reach the chat and the task still end as failed."""
        ended = self.wait_quiet(task_id)
        require(ended == "completed", f"the turn {task_id} answered and then ended as {ended}")
        return ended

    def press_stop(self, task_id: str) -> dict:
        """Stop now, as the page asks for it (requestStop in web/modules/task_control_menu.js); each press has its id."""
        return self.ask("POST", f"/api/tasks/{task_id}/cancel",
                        {"cascade": True, "stop_action_id": f"stop-{uuid.uuid4()}"}, timeout=300)

    def running(self) -> dict:
        """The version and commit the serving process itself runs, beside the commit its repository holds."""
        return {"version": self.ask("GET", "/api/health")["body"].get("runtime_version"),
                "commit": self.ask("GET", "/api/update/status", timeout=180)["body"].get("running_sha"),
                "head": git(self.repo, "rev-parse", "HEAD")}

    def running_as_released(self) -> dict:
        """``running()`` of the app as it came out of the DMG: its version, the tag's commit and its own launcher."""
        running, version = self.running(), self.manifest["app_version"]
        require(running == {"version": version, "commit": self.commit, "head": self.commit},
                f"the installed app runs {running}, not {version} at {self.commit}")
        launcher = program_of(self.launcher.pid)
        require(launcher == self.executable, f"process {self.launcher.pid} runs {launcher}, not the app's executable")
        return running


class Chat:
    """The owner's chat page: the one WebSocket it opens and every frame that arrived."""

    def __init__(self) -> None:
        self.frames: list[dict] = []
        self._panic_answers = queue.SimpleQueue()  # of (when it came, whether it says that Panic is saved)

    def __enter__(self) -> "Chat":
        from websockets.sync.client import connect

        self._socket = connect(f"ws://127.0.0.1:{PORT}/ws", open_timeout=30, max_size=None, proxy=None)
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def __exit__(self, *_error) -> None:
        self._socket.close()

    def _read(self) -> None:
        from websockets.exceptions import ConnectionClosed

        try:
            for raw in self._socket:
                frame = json.loads(raw)
                if isinstance(frame, dict):
                    self.frames.append(frame)
                    if frame.get("type") == "panic_accepted":
                        self._panic_answers.put((time.monotonic(), frame.get("persisted") is True))
        except ConnectionClosed:
            return

    def say(self, text: str) -> str:
        """Send one owner message; the id the page gave it."""
        message_id = f"release-check-{secrets.token_hex(8)}"
        self._socket.send(json.dumps(
            {"type": "chat", "content": text, "chat_id": OWNER_CHAT, "client_message_id": message_id}))
        return message_id

    def press_panic(self) -> bool:
        """Panic, sent once as a page without the desktop window sends it; whether that page would call it accepted.

        As there, the time runs from before the sending, and the first answer decides. A longer wait could not help:
        the server answers within PANIC_ACK_BOUND_SEC (ouroboros/server_control.py) or not at all.
        """
        deadline = time.monotonic() + PANIC_ANSWER
        self._socket.send(json.dumps({"type": "command", "cmd": "/panic", "client_surface": {"channel": "web"}}))
        try:
            came, saved = self._panic_answers.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            return False
        return saved and came <= deadline

    def heard(self, words: str) -> str:
        """The app's reply that contains *words*, "" until it arrives."""
        return next((str(frame["content"]) for frame in list(self.frames) if frame.get("type") == "chat"
                     and frame.get("role") == "assistant" and words in str(frame.get("content") or "")), "")


class Turn:
    """What the local model does in the turn that opens with one marked message."""

    def __init__(self, steps: tuple) -> None:
        self._steps, self.rounds = list(steps), 0

    def step(self, _body: dict):
        """The next step; the last one stands for every later round."""
        self.rounds += 1
        return self._steps.pop(0) if len(self._steps) > 1 else self._steps[0]


class TurnModel(LoopbackModelServer):
    """A model on this Mac that answers only the messages these checks send.

    A message opens with its own marker word, and the rounds of its turn take that marker's steps. Every other
    request gets one neutral sentence, so a scripted answer can only come out of a real round of its own turn.
    """

    def __init__(self) -> None:
        super().__init__()
        self._turns: dict[str, Turn] = {}

    def expect(self, *steps) -> tuple[str, Turn]:
        """A fresh marker word and the turn that will open with it."""
        marker = f"check-{secrets.token_hex(6)}"
        self._turns[marker] = Turn(steps)
        return marker, self._turns[marker]

    def _turn(self, body: dict) -> Turn | None:
        if not body.get("tools"):
            return None  # a title or a summary about the message, not a round of its turn
        marker = stand_marker(stand_inputs(body), lambda line: line.partition(":")[0]
                              if line.partition(":")[0] in self._turns else "")
        return self._turns.get(marker)

    def _answer(self, body: dict, seq: int) -> tuple[str, dict]:
        turn = self._turn(body)
        return scripted_completion(body, seq, turn.step if turn else lambda _body: None, NOT_ASKED,
                                   select_retained=turn is not None)


# —— The six checks of the installed app, in the order they run ——


def check_install(app: InstalledApp, _model: TurnModel) -> dict:
    """The app as packaged starts from an empty HOME and serves the release's own version and commit."""
    packaged = {"commit": app.manifest.get("source_sha"), "tag": app.manifest.get("release_tag")}
    require(packaged == {"commit": app.commit, "tag": app.tag}, f"the app was packaged from {packaged}")
    app.start()
    server = app.wait_ready()
    running = app.running_as_released()
    # The local model needs no certificate, so without this an app that reaches no provider would pass.
    trust = subprocess.run([str(app.bundle / "Contents/Frameworks/python-standalone/bin/python3"), "-I", "-B", "-c",
                            "import certifi, ssl; ssl.create_default_context(cafile=certifi.where())"],
                           env=app.environment, capture_output=True, text=True, errors="replace", timeout=120)
    require(trust.returncode == 0, f"the app's Python cannot load its certificates: {trust.stderr.strip()[-400:]}")
    return {**running, "launcher": app.launcher.pid, "server": server.pid}


def conversation(messages: list[dict]) -> set[tuple]:
    """What the two sides said, without the host's own notes and progress lines."""
    return {(row.get("role"), row.get("text")) for row in messages
            if row.get("role") in ("user", "assistant") and not row.get("is_progress")}


def require_chat(app: InstalledApp, said: set[tuple], after: str) -> None:
    """The chat still holds all that was *said*; an app that has just started may put off its history (503)."""
    lost = said - conversation(app.wait_for("history of the chat", app.history, SETTLE))
    require(said and not lost, f"{after} lost messages of the chat: {sorted(map(str, lost))}")


def exchange(messages: list[dict], message_id: str, words: str) -> str:
    """The task that answered, once the history holds this message and a reply with *words*."""
    asked = any(row.get("client_message_id") == message_id for row in messages)
    return next((str(row.get("task_id") or "") for row in messages if asked and row.get("role") == "assistant"
                 and words in str(row.get("text") or "")), "")


def open_page(app: InstalledApp) -> int:
    """Ask for the page and for the scripts and styles its own tags name, as a browser does; how many came."""
    page = app.file("/", "text/html")
    scripts = re.findall(r'<script\b[^>]* src="([^"]+)"', page)
    styles = re.findall(r'<link rel="stylesheet" href="([^"]+)"', page)
    require(scripts and styles, f"the page names the scripts {scripts} and the styles {styles}")
    for kind, paths in (("text/javascript", scripts), ("text/css", styles)):
        for path in paths:
            app.file(path, kind)
    return len(scripts + styles)


def check_chat(app: InstalledApp, model: TurnModel) -> dict:
    """The page comes with its files, and a message in its chat gets the model's reply there and in the history."""
    files = open_page(app)
    answer = f"answer-{secrets.token_hex(8)}"
    marker, turn = model.expect({"final": f"The local model says {answer}."})
    with Chat() as chat:
        message_id = chat.say(f"{marker}: what does the local model say?")
        app.wait_for("reply in the chat", lambda: chat.heard(answer), REPLY)
    task_id = app.wait_for("exchange in the history", lambda: exchange(app.history(), message_id, answer), SETTLE)
    return {"task": task_id, "ended": app.wait_completed(task_id), "model_rounds": turn.rounds, "page_files": files}


def start_long_command(app: InstalledApp, model: TurnModel, chat: Chat) -> tuple[Turn, str, Process]:
    """A turn that runs a command far longer than these checks: the turn, its message and the command's process."""
    command = f"/bin/sleep {100_000 + secrets.randbelow(900_000)}"
    marker, turn = model.expect(
        {"tool": "run_command", "arguments": {"cmd": command.split(), "cwd": "task_drive", "timeout_sec": 900}},
        {"final": "This answer must never arrive."})
    message_id = chat.say(f"{marker}: run the long command.")
    return turn, message_id, app.wait_for("long command below the app", lambda: next(
        (process for process in app.tree().values() if process.command == command), None), REPLY)


def check_stop(app: InstalledApp, model: TurnModel) -> dict:
    """Stop ends a turn at work: its process, the command it runs, its task and its place in the chat."""
    with Chat() as chat:
        turn, message_id, command = start_long_command(app, model, chat)

        def working():
            rows = app.state().get("active_chat_activities") or []
            return next((row["activity_id"] for row in rows if row.get("client_message_id") == message_id
                         and row.get("phase") == "working"), "")

        task_id = app.wait_for("working turn", working, SETTLE)
        carrier = app.tree().get(conversation_turn_row(ArtifactOracle(app.data), task_id)["carrier_pid"])
        require(carrier, f"no process below the installed app carries turn {task_id}")
        stopped = app.press_stop(task_id)
        require(stopped["status"] in (200, 202) and stopped["body"].get("ok") is True,
                f"Stop was answered {stopped}")  # 202: recorded; what follows proves the cancellation
        app.wait_for("end of the stopped turn's process and command",
                     lambda: not still_alive([carrier, command], read_processes()), SETTLE)
        ended = app.wait_quiet(task_id)
        require(ended == "cancelled", f"the stopped turn {task_id} ended as {ended}")
        app.wait_for("receipt of Stop in the chat", lambda: any(
            row.get("system_type") == "cancel_receipt" and row.get("task_id") == task_id for row in app.history()),
            SETTLE)
        again = app.press_stop(task_id)
        require(again["status"] == 404, f"a second Stop still found something to stop: {again}")
        # A turn that goes on asks its model what to do after the command; it gets ten seconds to do so.
        late = wait_until(lambda: turn.rounds > 1 or chat.heard("must never arrive"), 10)
        require(not late, "the stopped turn went on")
    return {"task": task_id, "ended": ended, "process": carrier.pid, "command": command.pid}


SKILL = "release-check"
SKILL_FILES = {
    "SKILL.md": """\
---
name: release-check
description: Seals one message, so that a release can see an installed skill at work.
version: 0.1.0
type: extension
entry: plugin.py
plugin_api: "2.0"
permissions: ["tool"]
---
# Release check

`seal` answers with a digest of the message and the id of the process that computed it.
""",
    "plugin.py": '''\
"""The one tool of the release-check skill."""
import hashlib
import os


def _seal(ctx, message=""):
    digest = hashlib.sha256(("release-check:" + message).encode("utf-8")).hexdigest()
    return f"seal={digest} pid={os.getpid()}"


def register(api):
    api.register_tool(
        "seal", _seal, description="Seal one message.",
        schema={"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]})
''',
}


def seal_of(message: str) -> str:
    """What the skill's own code must compute for *message*."""
    return hashlib.sha256(f"release-check:{message}".encode()).hexdigest()


def install_skill(app: InstalledApp) -> None:
    """Add a repository on this Mac as a trusted source and install its skill, as the Skills page does."""
    source = app.root / "skills"
    (source / SKILL).mkdir(parents=True)
    for name, text in SKILL_FILES.items():
        (source / SKILL / name).write_text(text, encoding="utf-8")
    git(source, "init", "--quiet", "--initial-branch=main")
    git(source, "add", "--all")
    git(source, "commit", "--quiet", "--message", "A fixed skill")
    added = app.ask("POST", "/api/skill-sources", {"url": str(source), "name": "Release check", "trust": "trusted"},
                    timeout=180)
    require(added["status"] == 200, f"the skill source was refused: {added}")
    item_id = f"{added['body']['source']['id']}/{SKILL}"
    item = app.wait_for("skill in the catalog", lambda: next(
        (row for row in app.ask("GET", "/api/skill-catalog")["body"].get("items") or [] if row.get("id") == item_id),
        None), SETTLE)
    accepted = app.ask("POST", "/api/skill-catalog/install", {
        "id": item_id, "turn_on_when_ready": True, "expected_source_key": item["source_key"],
        "expected_digest": item["digest"]}, timeout=180)
    require(accepted["status"] == 200 and accepted["body"].get("basis") == "trusted",
            f"the installation was refused: {accepted}")

    def live() -> bool:
        # The job is found by its skill: its id is missing from the answer when the queue was slow to take it.
        jobs = app.ask("GET", "/api/skills/lifecycle-queue")["body"].get("events") or []
        job = next((row for row in jobs if (row.get("kind"), row.get("target")) == ("install", SKILL)), {})
        require(job.get("status") not in ("failed", "cancelled"), f"the installation ended as {job}")
        body = app.ask("GET", "/api/extensions")["body"]
        return job.get("status") == "succeeded" and any(
            row.get("name") == SKILL and row.get("enabled") and row.get("live_loaded")
            for shelf in ("extensions", "skills") for row in body.get(shelf) or [])

    app.wait_for("skill installed and turned on", live, REPLY + SETTLE)


def check_skill_install(app: InstalledApp, model: TurnModel) -> dict:
    """A skill installed the ordinary way answers a chat turn from a process of the installed app."""
    install_skill(app)
    message, below = secrets.token_hex(16), {}
    seal = seal_of(message)

    def read_back(body: dict) -> dict:
        below.update(app.tree())  # while the process that ran the tool still carries the turn
        told = "\n".join(message_text(row) for row in body["messages"] if row.get("role") == "tool")
        found = re.search(r"seal=[0-9a-f]{64} pid=\d+", told)
        return {"final": f"The skill answered {found.group(0) if found else told[-400:]}."}

    marker, _turn = model.expect(
        {"tool": extension_surface_name(SKILL, "seal"), "arguments": {"message": message}}, read_back)
    with Chat() as chat:
        message_id = chat.say(f"{marker}: seal the message with the new skill.")
        reply = app.wait_for("reply about the skill", lambda: chat.heard("The skill answered"), REPLY)
    require(f"seal={seal} " in reply, f"the installed skill did not compute the seal: {reply}")
    pid = int(re.search(r"pid=(\d+)", reply).group(1))
    require(pid in below, f"the skill ran in process {pid}, which is not below the installed app")
    task_id = app.wait_for("exchange in the history", lambda: exchange(app.history(), message_id, seal), SETTLE)
    return {"skill": SKILL, "process": pid, "task": task_id, "ended": app.wait_completed(task_id)}


def check_panic(app: InstalledApp, model: TurnModel) -> dict:
    """Panic, pressed while a command runs, reaches the DMG's own launcher and leaves nothing of the app alive.

    Started again, as its owner would do, the app still has its chat.
    """
    said = conversation(app.history())
    with Chat() as chat:
        start_long_command(app, model, chat)
        server = app.wait_for("server on the app's port", app.server, SETTLE)
        scope = installation_marker(app.data, create=False)
        require(scope, "before Panic the app has no installation marker")
        running, launcher = app.running_as_released(), app.launcher.pid
        below, marked = app.tree(), pids_with_env_marker(scope) or []
        pressed = time.monotonic()
        saved = chat.press_panic()
        answered = time.monotonic() - pressed
        code = app.launcher.wait(timeout=180)  # whatever the page was told, what Panic did is read below
    require(saved, f"the page was not told within {PANIC_ANSWER} s that Panic is accepted and saved")
    require(code == 0, f"the app exited with {code} after Panic")
    codes = panic_exit_codes(app.data / "logs")
    require(codes == [PANIC_EXIT_CODE], f"the launcher logged Panic exits {codes}, expected one {PANIC_EXIT_CODE}")
    app.wait_gone(scope)
    flag = app.data / "state/panic_stop.flag"
    require(flag.is_file() and flag.read_text(encoding="utf-8").strip() == "panic", "Panic left no record of itself")
    # The start after a Panic is Panic's to answer for, so it is made here and not as the first step of the update.
    app.start()
    again = app.wait_ready()
    app.running_as_released()
    require_chat(app, said, "Panic")
    return {**running, "launcher": launcher, "server": server.pid, "server_exit_code": codes[0], "exit_code": code,
            "answered_in_s": round(answered, 2),
            "stopped_processes": len(below), "with_marker": len(marked), "next_server": again.pid}


def next_release(version: str) -> str:
    """A plain version above *version*, whatever prerelease suffix that one carries."""
    major, minor, patch = re.match(r"(\d+)\.(\d+)\.(\d+)", version).groups()
    return f"{major}.{minor}.{int(patch) + 1}"


def publish_update(installed: Path, branch: str, feed: Path, version: str) -> str:
    """Release one commit on top of the installed one in a local repository; its id.

    The commit touches ``launcher.py``, so the update also has to hand the running app over to the
    updated launcher inside the app's signed ``ouroboros-shell``.

    The feed is a separate clone, because the installed repository must not hold the commit before the app fetches it.
    It takes about 400 MB, 260 for the files and 130 for the history that the update continues (packed in 7.9.0), and
    macos_release_smoke.py removes it with the folder around it.
    """
    git(feed.parent, "clone", "--quiet", "--no-hardlinks", "--no-tags", "--single-branch", "--branch", branch,
        str(installed), str(feed))
    (feed / "VERSION").write_text(f"{version}\n", encoding="utf-8")
    with (feed / "launcher.py").open("a", encoding="utf-8") as launcher:
        launcher.write("\n# The release check of the installed app updates to this line.\n")
    git(feed, "commit", "--quiet", "--all", "--message", f"Release check update {version}")
    git(feed, "tag", "--annotate", f"v{version}", "--message", f"Release check update {version}")
    for name in sorted({*UPDATE_CHANNEL_BRANCHES.values()} - {branch}):
        git(feed, "branch", "--force", name)
    return git(feed, "rev-parse", "HEAD")


def check_update(app: InstalledApp, _model: TurnModel) -> dict:
    """The app's own Update moves it to another commit and keeps the chat; quit and started again, it stays there."""
    version, replaced = next_release(app.manifest["app_version"]), app.wait_ready()
    said = conversation(app.history())
    target = publish_update(app.repo, app.manifest["managed_local_branch"], app.feed, version)
    plan = app.ask("POST", "/api/update/preflight", {}, timeout=600)["body"].get("merge_plan") or {}
    offered = {key: plan.get(key) for key in ("base_sha", "target_sha", "recommended_strategy")}
    require(offered == {"base_sha": app.commit, "target_sha": target, "recommended_strategy": "auto_merge"},
            f"the app offers another update: {offered}, expected {target}")
    applied = app.ask("POST", "/api/update/apply", {
        "strategy": "auto_merge", "expected_base_sha": app.commit, "expected_target_sha": target}, timeout=900)
    require(applied["status"] == 200 and applied["body"].get("status") == "ok"
            and applied["body"].get("restarting") is True, f"the update was not applied: {str(applied)[:800]}")
    server = app.wait_ready(replaced)
    app.wait_for("finished update", lambda: not (app.repo / ".git/ouroboros-update-tx.json").exists() and any(
        row.get("head") == target for row in ArtifactOracle(app.data).supervisor_rows("managed_update_finalized")),
        REPLY)
    running = app.running()
    require(running == {"version": version, "commit": target, "head": target},
            f"after the update the app runs {running}, not {version} at {target}")
    launcher = program_of(app.launcher.pid)
    require(launcher == app.executable.with_name("ouroboros-shell"),
            f"the updated launcher did not take over inside the app: process {app.launcher.pid} runs {launcher}")
    require_chat(app, said, "the update")
    # A fresh start begins with the program inside the app, which is older than the repository it now finds.
    app.quit(server)
    app.start()
    server, again = app.wait_ready(), app.running()
    require(again == running, f"started again after the update, the app runs {again}, not {running}")
    return {**running, "launcher": app.launcher.pid, "server": server.pid}


# The update hands the app over to the launcher of its new source, so a Panic after it would never reach the one that
# the DMG ships.
INSTALLED_APP_CHECKS = {
    "install": check_install,
    "chat": check_chat,
    "stop": check_stop,
    "skill_install": check_skill_install,
    "panic": check_panic,
    "update": check_update,
}


# —— One Stop inside the core ——

STOP_RACE_TEST = ("tests/test_review_explicit_continuation.py::"
                  "test_mixed_wave_checks_the_original_live_start_as_well_as_the_selected_successor")
STOP_RACE_CASES = ("identity-less-stop-during-git", "identity-less-stop-under-launch-contention",
                   "identity-less-stop-during-second-git")


def junit_outcomes(report: bytes) -> dict[str, str]:
    """Each test of a JUnit report by name: "passed", "failure", "error" or "skipped"."""
    outcomes: dict[str, str] = {}
    for case in ElementTree.fromstring(report).iter("testcase"):
        problem = next((child.tag for child in case if child.tag in ("failure", "error", "skipped")), "passed")
        if outcomes.get(case.get("name"), "passed") == "passed":  # a failed teardown can add a second row
            outcomes[case.get("name")] = problem
    return outcomes


def check_stop_review_race(commit: str, folder: Path) -> dict:
    """The three tests of a Stop that meets a starting review (#5881), on the release commit's own code.

    The race is a matter of milliseconds inside the core, which no press in the installed app can aim at.
    """
    require(git(REPO_ROOT, "rev-parse", "HEAD") == commit, f"the checkout is not at {commit}")
    changed = git(REPO_ROOT, "status", "--porcelain", "--untracked-files=no")
    require(not changed, f"the checkout differs from the release commit: {changed[:400]}")
    report = folder / "stop-review-race.xml"
    cases = [f"{STOP_RACE_TEST}[{case}]" for case in STOP_RACE_CASES]
    done = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "-rs", "--timeout=300",
                           f"--junitxml={report}", *cases], cwd=REPO_ROOT, timeout=1200)
    require(done.returncode == 0, f"pytest exited with {done.returncode}")
    outcomes = junit_outcomes(report.read_bytes())
    require(outcomes == {case.partition("::")[2]: "passed" for case in cases}, f"not all three passed: {outcomes}")
    return {"passed": len(outcomes)}
