"""S47: an interactive terminal is an ordinary Project client, even after detach.

On an isolated Linux host with the candidate committed (e2e_clone runs HEAD):
    OUROBOROS_E2E_DEEP=mock python -m pytest -o addopts="" -q -s \
        tests/system_e2e/test_terminal_conversation.py::test_s47_terminal_rejoins_project_conversation

The two synthetic terminal text transcripts are under this case's pytest tmp_path.
"""

from __future__ import annotations

import errno
import os
import re
import selectors
import subprocess
import sys
import time
from contextlib import contextmanager
from unittest.mock import patch
from uuid import uuid4

import pytest

from devtools.benchmarks.common.server_runner import _api, _api_status
from ouroboros.server_process import read_verified_service_binding
from ouroboros.test_environment import isolated_environment, owned_process_temp
from tests._shared import suite_python
from tests.system_e2e.harness import (
    LANE_MOCK,
    ArtifactOracle,
    KeylessIsolatedServer,
    ModelGate,
    ScriptedStubModel,
    assert_settings_keyless,
    body_text,
    keyless_settings,
    message_text,
    require_lane,
    stand_inputs,
    turn_texts,
    wait_durable_result,
    wait_until,
    write_settings_file,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "linux", reason="real Linux PTY scenario"),
]

_ANSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_CURSOR_QUERY = b"\x1b[6n"


class _Terminal:
    def __init__(self, master: int, proc: subprocess.Popen) -> None:
        self.master = master
        self.proc = proc
        self.output = b""
        self.cursor = 0

    def visible(self) -> bytes:
        return _ANSI.sub(b"", self.output)

    def diagnostic(self) -> str:
        return f"rc={self.proc.poll()}; terminal tail={self.visible()[-3000:]!r}"

    def _pump(self, selector, timeout: float) -> bool:
        if not selector.select(timeout):
            return False
        try:
            chunk = os.read(self.master, 16384)
        except OSError as exc:
            if exc.errno != errno.EIO:  # Linux PTY master after the slave closes
                raise
            return False
        if not chunk:
            return False
        # A PTY is not a terminal emulator. Respond once per DSR, including a split query.
        pending = self.output[-(len(_CURSOR_QUERY) - 1):] + chunk
        self.output += chunk
        assert len(self.output) <= 2**20, "unbounded terminal output"
        for _ in range(pending.count(_CURSOR_QUERY)):
            os.write(self.master, b"\x1b[1;1R")
        return True

    def expect(self, text: str | re.Pattern[bytes], *, timeout: float = 60) -> None:
        pattern = re.compile(re.escape(text.encode("utf-8"))) if isinstance(text, str) else text
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.master, selectors.EVENT_READ)
            while True:
                match = pattern.search(self.visible(), self.cursor)
                if match:
                    self.cursor = match.end()
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._pump(selector, remaining):
                    break
        pytest.fail(f"terminal did not show {text!r} after the previous match; {self.diagnostic()}")

    def ready(self, url, title) -> None:
        # Require both the server sync banner and the editor's post-banner repaint.
        self.expect(f"Connected to {url} · {title}.")
        self.expect(re.compile(rb"\xe2\x80\xba|(?:^|[\r\n])>"))

    def send(self, line: str) -> None:
        import termios  # Linux only; see the scenario's platform marker.

        # Wait for the editor's raw input. In cooked mode a CR can turn into
        # Ctrl+J (newline), rather than submitting the draft.
        deadline = time.monotonic() + 5
        with selectors.DefaultSelector() as selector:
            selector.register(self.master, selectors.EVENT_READ)
            while True:
                attrs = termios.tcgetattr(self.master)
                if not (attrs[3] & (termios.ICANON | termios.ECHO)
                        or attrs[0] & (termios.ICRNL | termios.IGNCR)):
                    break
                remaining = deadline - time.monotonic()
                assert remaining > 0 and self.proc.poll() is None, (
                    f"terminal input did not become ready; {self.diagnostic()}")
                self._pump(selector, min(0.02, remaining))
        keystrokes = line.encode("utf-8") + b"\r"
        assert os.write(self.master, keystrokes) == len(keystrokes)

    def detach(self) -> None:
        self.send("/exit")
        # The optional activity hint depends on what the client last confirmed.
        # The held model round and the server checks below prove work survived.
        self.expect("Left the terminal.", timeout=20)
        try:
            assert self.proc.wait(timeout=20) == 0, self.diagnostic()
        except subprocess.TimeoutExpired:
            pytest.fail(f"/exit did not end the terminal; {self.diagnostic()}")


@contextmanager
def _terminal(python, cwd, env, transcript):
    # Linux scenario only; the package must still collect on Windows.
    import fcntl
    import pty
    import struct
    import termios

    master, slave = pty.openpty()
    proc = terminal = None
    try:
        try:
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 36, 120, 0, 0))
            proc = subprocess.Popen(
                [python, "-m", "ouroboros.cli"], cwd=cwd, env=env,
                stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
            )
        finally:
            os.close(slave)
        terminal = _Terminal(master, proc)
        yield terminal
    finally:
        try:
            if proc is not None:
                if proc.poll() is None:
                    proc.kill()  # Only the client this test spawned, never a process search or group.
                proc.wait(timeout=5)
        finally:
            os.close(master)
            if terminal is not None:
                text = terminal.visible().decode("utf-8", errors="replace")
                lines = (line.replace("\b", "").strip() for line in text.splitlines())
                transcript.write_text("\n".join(line for line in lines if line) + "\n", encoding="utf-8")


class _Conversation(ScriptedStubModel):
    """The follow-up recovers the code from what the server sends, not a shared answer variable."""

    def __init__(self, filename, note):
        self.opening = f"Please write a note in {filename} and give me a code to remember."
        self.clarification = "While you work, keep your reply to two short sentences."
        self.followup = "What was the code you gave me in your last reply?"
        code = "cobalt-" + uuid4().hex[:8]
        self.first_answer = f"Note written. Your code is {code}."
        self.next_answer = f"The earlier code was {code}."
        self.write = {"tool": "write_file", "arguments": {
            "root": "active_workspace", "path": filename, "content": note,
        }}
        self.write_sent = False
        self.before_write = ModelGate(lambda body: bool(body.get("tools"))
                                      and self.opening in "\n".join(turn_texts(body)), timeout=300)
        self.before_answer = ModelGate(lambda body: bool(body.get("tools")) and self._has_write_result(body))
        super().__init__(final_answer="Unexpected model request in terminal scenario", select_retained=True,
                         gate=self._hold)

    def _hold(self, body):
        self.before_write(body)
        self.before_answer(body)

    def _has_write_result(self, body):
        return any(m.get("role") == "tool" and self.write["arguments"]["path"] in message_text(m)
                   for m in body["messages"])

    def _next_step(self, body):
        owner = "\n".join(turn_texts(body))
        if self.followup in owner:
            earlier = re.search(r"Note written\. Your code is (cobalt-[a-f0-9]{8})\.", body_text(body))
            if earlier:
                return {"final": f"The earlier code was {earlier[1]}."}
            return {"final": "Could not find my earlier reply."}
        if self.opening in owner:
            if not self.write_sent:
                self.write_sent = True
                return self.write
            # A history quote is not steering. Demand both live owner words and this turn's tool result.
            if ("live", self.clarification) in stand_inputs(body) and self._has_write_result(body):
                return {"final": self.first_answer}
            return {"final": "Could not see the clarification in the writing turn."}
        return None


def _history(server, chat_id):
    return _api(server.base_url, "GET", f"/api/chat/history?chat_id={chat_id}&n_progress=0", timeout=10)["messages"]


def _read_dialogue(server, chat_id, expected, *, await_delivery=False):
    texts = {text for _, text in expected}
    last = []

    def matching_rows():
        nonlocal last
        rows = [row for row in _history(server, chat_id) if not row["is_progress"] and row["text"] in texts]
        last = [(r["role"], r["text"], r.get("ingress_dispatched"), r.get("chat_annotation")) for r in rows]
        if [(row["role"], row["text"]) for row in rows] != expected:
            return None
        owner_rows = [row for row in rows if row["role"] == "user"]
        if not all(row.get("ingress_accepted") is True and row.get("ingress_dispatched") is True for row in owner_rows):
            return None
        if await_delivery:
            receipt = rows[-1].get("chat_annotation") or {}
            if receipt.get("action") != "mailbox_delivery" or receipt.get("status") != "delivered":
                return None
        return rows

    rows = wait_until(matching_rows, 60)
    assert rows, (f"room {chat_id} did not publish {expected!r} (require live delivery: {await_delivery}); "
                  f"last matching rows={last!r}")
    ids = [row.get("client_message_id") for row in rows if row["role"] == "user"]
    assert all(ids) and len(ids) == len(set(ids)), f"missing or reused owner send ids: {ids!r}"
    return rows


def _completed(oracle, task_id, answer):
    assert task_id, "the answer did not name its work"
    result = wait_durable_result(oracle, task_id)
    assert result["status"] == "completed" and answer in str(result.get("result") or ""), (
        task_id, result["status"], str(result.get("result") or "")[-1000:])


def _answer_quote(answer, origin, text, where):
    """The stored answer quotes the owner message that began its turn (``answer_reference`` at the send seam):
    the opening, not the clarification that joined the turn while it ran."""
    quote = answer.get("reply_to") or {}
    assert quote.get("snippet") == text and quote.get("address") == origin.get("row_address"), (
        f"{where}: the answer does not quote the message that began its turn; "
        f"answer={ {k: answer.get(k) for k in ('role', 'text', 'task_id', 'reply_to')} } origin={origin.get('row_address')}")
    assert quote["author_label"], quote
    return quote["author_label"]


def _quoted_answer(label, text, answer):
    """One answer as the terminal draws it (``Terminal.show_message``): the author, its quote of the owner's
    message, then the answer on the next line. The quote must not replace or follow the answer."""
    return re.compile(rb"Ouroboros: Reply to " + re.escape(label.encode("utf-8")) + rb": "
                      + re.escape(text.encode("utf-8")) + rb"\r?\n" + re.escape(answer.encode("utf-8")))


class _TerminalServer(KeylessIsolatedServer):
    """A Project must be inside the user-files root but outside the server's data.

    Keep the strict settings check and give this case a separate, private root
    instead of the benchmark default under data/user_files.
    """

    def __init__(self, *args, user_files, **kwargs):
        self.user_files = user_files
        super().__init__(*args, **kwargs)

    def _env(self) -> dict:
        env = super()._env()
        deliverables = self.user_files / "Deliverables"
        deliverables.mkdir(parents=True, exist_ok=True)
        env.update(OUROBOROS_USER_FILES_ROOT=str(self.user_files), OUROBOROS_DELIVERABLES_ROOT=str(deliverables))
        return env


def _start_server(server, process_temp):
    try:
        server.start(ready_timeout=300)
    except (OSError, RuntimeError):
        # The harness has already stopped the failed process. Keep this keyless
        # stdio file private; CI prints only known failure markers, never log text.
        try:
            with server.stdio_path.open("rb") as log:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 65536))
                tail = log.read(65536)
            markers = [name for text, name in (
                (b"AF_UNIX path too long", "socket_path"),
                (b"No supported provider or local routing configured", "no_provider"),
                (b"The event bus head start failed", "event_bus"),
                (b"Supervisor initialization failed", "supervisor_init"),
                (b"ModuleNotFoundError:", "missing_module"),
            ) if text in tail]
        except OSError:
            markers = ["stdio_unavailable"]
        print(f"S47 server startup failed (TMPDIR bytes={len(os.fsencode(process_temp))}; "
              f"markers={','.join(markers) or 'unclassified'})", file=sys.stderr)
        raise


def test_s47_terminal_rejoins_project_conversation(e2e_clone, tmp_path, tmp_path_factory):
    require_lane(LANE_MOCK)
    files = tmp_path / "files"
    room = files / "terminal project"
    nested = room / "notes"
    nested.mkdir(parents=True)
    root = tmp_path / "server"
    # Only process temp must be short: the supervisor's multiprocessing manager
    # appends an AF_UNIX socket name that can overflow the case's descriptive path.
    process_temp = owned_process_temp() or tmp_path_factory.mktemp("s47-tmp")
    env = isolated_environment(root, e2e_clone, process_temp=process_temp,
                               source={"PATH": os.environ.get("PATH", os.defpath)})
    env.update(PYTHONPATH=str(e2e_clone), TERM="xterm-256color", LC_ALL="C.UTF-8")
    # Pass neither a URL nor a usable legacy port hint to the client. The server
    # itself still publishes its real endpoint and the verified main binding.
    port_hint = tmp_path / "stale-port-hint"
    port_hint.write_text("0\n", encoding="ascii")
    terminal_env = {**env, "OUROBOROS_PORT_FILE": str(port_hint)}
    subprocess.run(["git", "init", "-q"], cwd=room, env=env, check=True, capture_output=True, timeout=10)
    name = "Terminal Project Witness"
    filename = f"terminal-note-{uuid4().hex[:8]}.txt"
    note = "This file belongs to the Project root.\n"
    python = suite_python()
    # IsolatedServer builds its child environment from os.environ. Give it and
    # the driver the same private HOME, without ambient proxies or credentials.
    with patch.dict(os.environ, env, clear=True), _Conversation(filename, note) as stub:
        data = root / "data"
        settings = data / "settings.json"
        config = keyless_settings(stub, OUROBOROS_MAX_WORKERS=1,
                                  OUROBOROS_SUBAGENT_WORKTREE_ROOT=str(root / "worktrees"))
        assert_settings_keyless(config)
        write_settings_file(settings, config)
        server = _TerminalServer(e2e_clone, data, settings, settings_authoritative_env=True,
                                 stdio_path=root / "boot.log", user_files=files)
        _start_server(server, process_temp)
        try:
            oracle = ArtifactOracle(data)
            binding = read_verified_service_binding(data, "main")
            assert (binding["pid"], binding["host"], binding["port"]) == (
                server.proc.pid, "127.0.0.1", server.port), binding
            created = _api_status(server.base_url, "POST", "/api/projects", {"name": name, "path": str(room)},
                                  timeout=60)
            assert created["status"] == 200, created
            project = created["body"]["project"]
            chat_id = project["chat_id"]
            assert project.get("id") and chat_id != 1 and project["working_dir"] == str(room), project
            heading = f"Project {name} · {room}"
            expected = [("user", stub.opening), ("user", stub.clarification), ("assistant", stub.first_answer)]
            with _terminal(python, nested, terminal_env, tmp_path / "terminal-first.txt") as terminal:
                terminal.expect(heading)
                terminal.expect(str(nested))
                terminal.ready(server.base_url, f"Project {name}")
                terminal.send(stub.opening)
                terminal.expect(f"You: {stub.opening}")
                assert stub.before_write.arrived.wait(120), (
                    f"the terminal's first message did not reach the provider; {terminal.diagnostic()}")
                terminal.send(stub.clarification)
                terminal.expect(f"You: {stub.clarification}")
                # Mere persistence may precede dispatch. Send the clarification
                # before the first round returns, and require the routing receipt.
                delivered = _read_dialogue(server, chat_id, expected[:2], await_delivery=True)
                assert not stub.before_write.timed_out
                stub.before_write.release.set()
                # The CLI draws a progress bullet; the host may also prefix its
                # own speech-bubble glyph. Require the stub's actual narration.
                terminal.expect(re.compile("· (?:💬 )?still working".encode("utf-8")))
                assert stub.before_answer.arrived.wait(120), (
                    f"no model request carried the write result; {terminal.diagnostic()}")
                # The tool has actually run, but the final answer is still held.
                assert (room / filename).read_bytes() == note.encode("utf-8")
                terminal.detach()

            assert not stub.before_answer.release.is_set() and not stub.before_answer.timed_out
            assert server.proc.poll() is None, "detaching the terminal stopped its server"
            stub.before_answer.release.set()
            target = delivered[-1]["chat_annotation"]["target"]
            _completed(oracle, target, stub.first_answer)
            found = _read_dialogue(server, chat_id, expected)
            assert found[-1]["task_id"] == target, "the held turn did not publish the answer"
            label = _answer_quote(found[2], found[0], stub.opening, "the detached turn's answer")
            # A clean transcript alone would not distinguish filtering from a test
            # that reopened before the task's metadata was added to the same page.
            assert wait_until(lambda: any(row.get("system_type") == "task_summary" and row.get("task_id") == target
                                          for row in _history(server, chat_id)), 30), "no task-summary carrier to test"
            with _terminal(python, nested, terminal_env, tmp_path / "terminal-reopened.txt") as terminal:
                terminal.expect(heading)
                terminal.expect(f"You: {stub.opening}")
                terminal.expect(f"You: {stub.clarification}")
                terminal.expect(_quoted_answer(label, stub.opening, stub.first_answer))
                terminal.ready(server.base_url, f"Project {name}")
                terminal.send(stub.followup)
                terminal.expect(_quoted_answer(label, stub.followup, stub.next_answer), timeout=180)
                terminal.detach()

            expected += [("user", stub.followup), ("assistant", stub.next_answer)]
            found = _read_dialogue(server, chat_id, expected)
            assert found[2]["task_id"] != found[4]["task_id"], "the follow-up must be a new turn in the same room"
            assert _answer_quote(found[4], found[3], stub.followup, "the follow-up's answer") == label
            _completed(oracle, found[4]["task_id"], stub.next_answer)
            texts = {text for _, text in expected}
            assert not any(row["text"] in texts for row in _history(server, 1)), "Project dialogue leaked into Main"
            assert not (nested / filename).exists(), "write used the terminal cwd instead of the Project root"
            assert not (e2e_clone / filename).exists(), "write used the server checkout instead of the Project root"
        finally:
            stub.before_write.release.set()
            stub.before_answer.release.set()
            server.stop()
        assert not server.stop_unconfirmed, server.stop_unconfirmed
    for label in ("terminal-first.txt", "terminal-reopened.txt"):
        transcript = (tmp_path / label).read_text(encoding="utf-8").strip()
        print(f"\n--- {label}: keyless Linux PTY ---\n{transcript}")
        assert "System:" not in transcript.splitlines(), f"{label} printed a wordless System row"
        assert "System: Done. Root task " not in transcript, f"{label} printed task-card metadata"
