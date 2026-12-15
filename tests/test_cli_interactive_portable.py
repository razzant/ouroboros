"""Interactive transport and entry-point checks that don't require POSIX PTYs."""
from __future__ import annotations

import asyncio

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from ouroboros import cli
from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive import _session
from tests._terminal_gateway import Gateway


def test_explicit_terminal_mode_refuses_redirected_input_without_opening_connection(monkeypatch, capsys):
    with Gateway() as gateway:
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        assert cli.main(["--url", gateway.url, "interactive"]) == 2
        assert "needs a terminal" in capsys.readouterr().err.lower()
        assert gateway.requests == [] and gateway.connects == 0


def test_terminal_http_redirect_never_joins_another_origin():
    # Both origins are owned synthetic loopback, even if redirect handling regresses.
    with Gateway() as first, Gateway() as second:
        first.replies["GET", "/api/health"] = (307, {}, {"location": second.url + "/api/health"})

        async def check():
            async with wire.Gateway(first.url) as gateway:
                with pytest.raises(wire.WireError, match="redirects"):
                    await gateway.call("GET", "/api/health")

        asyncio.run(check())
        assert second.requests == [] and second.connects == 0


def test_terminal_text_answer_runs_through_real_editor_and_decision_wire():
    with Gateway() as gateway:
        task, quiz = "format-task", "format-quiz"
        block = {"quiz_id": quiz, "question": "How should the report read?", "options": ["Tabular"], "state": "open"}
        gateway.row(1, block["question"], task_id=task, msg_type="quiz", quiz=block)
        gateway.tasks[task] = {"task_id": task, "question_rooms": {quiz: {"state": "known", "chat_id": 1}},
                               "owner_quiz": {quiz: block}}
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "comment": "42"})

        async def drive():
            printed = []

            class Output(DummyOutput):
                def write_raw(self, data):
                    printed.append(data)

            async def rendered(words):
                for _ in range(250):
                    if words in "".join(printed):
                        return
                    await asyncio.sleep(0.02)
                raise AssertionError(f"Missing {words!r} in terminal output: {printed!r}")

            with create_pipe_input() as keys, create_app_session(input=keys, output=Output()):
                running = asyncio.create_task(_session(wire.Gateway(gateway.url), ""))
                try:
                    await rendered("Open another Project")
                    keys.send_text("1\r")
                    await rendered(" · Main.")
                    keys.send_text("/answer text: 42\r")
                    await rendered("Answer recorded: 42")
                    keys.send_text("/exit\r")
                    assert await asyncio.wait_for(running, 5) == 0
                finally:
                    if not running.done():
                        running.cancel()
                        await asyncio.gather(running, return_exceptions=True)

        asyncio.run(drive())
        [(method, path, body)] = [record for record in gateway.requests if record[0] == "POST"]
        assert (method, path) == ("POST", "/api/decisions")
        assert body["decision_id"] == f"quiz:{task}:{quiz}" and body["request_id"] and body["comment"] == "42"
        assert "option_index" not in body and gateway.frames == []
