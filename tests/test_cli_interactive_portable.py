"""Interactive transport and entry-point checks that don't require POSIX PTYs."""
from __future__ import annotations

import asyncio
import threading

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from ouroboros import cli, cli_questions
from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive import _session
from ouroboros.cli_interactive_view import Terminal
from tests._terminal_gateway import Gateway, editor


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


@pytest.mark.parametrize("term", [None, "dumb", "UnKnOwN"], ids=["ambient", "dumb", "unknown-mixed-case"])
def test_terminal_text_answer_runs_through_real_editor_and_decision_wire(monkeypatch, term):
    if term is not None:
        monkeypatch.setenv("TERM", term)
        monkeypatch.delenv("NO_COLOR", raising=False)
    with Gateway() as gateway:
        task, quiz = "format-task", "format-quiz"
        block = {"quiz_id": quiz, "question": "How should the report read?", "options": ["Tabular"], "state": "open"}
        gateway.row(1, block["question"], task_id=task, msg_type="quiz", quiz=block)
        gateway.tasks[task] = {"task_id": task, "question_rooms": {quiz: {"state": "known", "chat_id": 1}},
                               "owner_quiz": {quiz: block}}
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "comment": "42"})
        printed: list[str] = []

        async def drive():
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
        if term is not None:
            assert "\x1b" not in "".join(printed)


def _posts(gateway):
    return [(path, body) for method, path, body in gateway.requests if method == "POST"]


@pytest.mark.parametrize("term", ["xterm-256color", "dumb"])
def test_terminal_text_answer_binds_again_to_the_same_question_after_a_cancelled_form(monkeypatch, term):
    monkeypatch.setenv("TERM", term)
    monkeypatch.delenv("NO_COLOR", raising=False)
    with Gateway() as gateway:
        gateway.quiz("format-task", "format-quiz", "How should the report read?")
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "comment": "42"})

        async def answer_after_cancel():
            async with editor(gateway) as (send, shown):
                send("1\r")
                await shown(" · Main.")
                send("/answer\r")
                form = await shown("Option number or your own words:")
                send("\x03/answer text: 42")  # A new draft can start in the same read as cancellation.
                await shown("/answer text: 42", after=form)
                send("\r")
                await shown("Answer recorded: 42")

        asyncio.run(answer_after_cancel())
    [(path, body)] = _posts(gateway)
    assert path == "/api/decisions" and body["decision_id"] == "quiz:format-task:format-quiz"
    assert body["request_id"] and body["comment"] == "42" and "option_index" not in body
    assert gateway.frames == []


@pytest.mark.parametrize("term", ["xterm-256color", "dumb"], ids=["full-terminal", "simple-terminal"])
def test_terminal_reverse_search_cannot_submit_a_choice_that_is_not_visible(monkeypatch, term):
    # The host's own TERM may be dumb; the full terminal is chosen explicitly.
    monkeypatch.setenv("TERM", term)
    monkeypatch.delenv("NO_COLOR", raising=False)
    with Gateway() as gateway:

        async def type_between_choice_and_enter():
            async with editor(gateway) as (send, shown):
                send("1\r")
                await shown(" · Main.")
                send("/actions\r")
                first = await shown("Choose 1–4 (Esc goes back):")
                send("1\x12" "3\r")  # Ctrl+R between two digits must not send a hidden choice.
                if term == "dumb":
                    # A simple terminal has no search: both digits reach the visible choice, which is not one.
                    await shown("Choice › 13")
                    rejected = await shown("No option selected. The message draft is unchanged.", after=first)
                    send("/actions\r")
                    await shown("Choose 1–4 (Esc goes back):", after=rejected)
                    send("3\r")
                    await shown("Panic accepted")
                else:
                    gateway.push(gateway.live(gateway.row(1, "Update while choosing")))
                    update = await shown("Update while choosing", after=first)
                    await shown("Choice › 1", after=update)

        asyncio.run(type_between_choice_and_enter())
    # Neither a digit typed into a search nor Enter ends as a hidden press; the visible 3 still does.
    if term != "dumb":
        assert gateway.frames == []
    else:
        assert [frame.get("cmd") for frame in gateway.frames] == ["/panic"]
    assert _posts(gateway) == []


def test_terminal_fresh_answer_follows_the_older_question_shown_after_the_newer_one_closed():
    with Gateway() as gateway:
        gateway.quiz("older", "older-quiz", "Older question")
        gateway.older[1] = [[gateway.history[1].pop()]]
        gateway.quiz("newest", "newest-quiz", "Newest question")
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "comment": "42"})

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                gateway.push({"type": "quiz_state", "task_id": "newest", "quiz_id": "newest-quiz", "state": "closed",
                              "closed_reason": "Chosen in the app."})
                closed = await shown("Question closed: Newest question", after=ready)
                send("/history\r")
                await shown("Older question", after=closed)
                # Type only after the older question is displayed, without a second visit via /answer.
                send("/answer text: 42\r")
                await shown("Answer recorded: 42", after=closed)

        asyncio.run(run())
        [(path, body)] = _posts(gateway)
        assert path == "/api/decisions" and body["decision_id"] == "quiz:older:older-quiz"
        assert body["request_id"] and body["comment"] == "42" and "option_index" not in body
        assert gateway.frames == []


@pytest.mark.parametrize("race", ["withdrawn", "history-restores-id", "detail-overlapped"], ids=str)
def test_terminal_enter_does_not_resend_a_withdrawn_retry_but_can_recover_it(monkeypatch, race):
    with Gateway() as gateway:
        block = gateway.quiz("held", "q", "Which table layout?")
        task_path = wire.task_path("held")
        entered, release = threading.Event(), threading.Event()

        async def stale_detail(_body):
            stale = {**gateway.tasks["held"], "owner_quiz": {"q": dict(block)}}
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)
            return 200, stale

        replies = [(503, {"error": "HTTP reply lost"}),
                   (200, {"ok": True, "state": "answered", "answered_index": 0,
                          "question_delivery": {"kind": "answer", "state": "delivered"}})]
        gateway.replies["POST", "/api/decisions"] = lambda _body: replies[len(_posts(gateway)) - 1]

        async def run():
            finished = asyncio.Event()
            retry = cli_questions._retry

            async def watch_retry(*args):
                try:
                    return await retry(*args)
                finally:
                    finished.set()

            monkeypatch.setattr(cli_questions, "_retry", watch_retry)
            async with editor(gateway) as (send, shown):
                send("1\r")
                await shown(" · Main.")
                send("/answer 1\r")
                unconfirmed = await shown("Answer not confirmed")
                # This read still returns open. The next frame reports an owed answer with no request id.
                send("/answer\r")
                offer = await shown("Retry this exact answer?", after=unconfirmed)
                send("yes")
                typed = await shown("yes", after=offer)  # Rich terminals can echo after a toolbar repaint.
                owed = {"kind": "answer", "state": "owed", "reason_code": "mailbox_write_failed"}
                frame = {"type": "quiz_state", "task_id": "held", "quiz_id": "q", "state": "answered",
                         "question_delivery": owed, "answered_index": 0}
                try:
                    if race == "detail-overlapped":
                        gateway.replies["GET", task_path] = stale_detail
                        send("\r")
                        assert await asyncio.to_thread(entered.wait, 5)
                    request_id = _posts(gateway)[0][1]["request_id"]
                    block.update(state="answered", answered_index=0, delivery=owed)
                    if race != "detail-overlapped":
                        block["request_id"] = request_id
                    gateway.push(frame)  # The WS projection does not name the answer's request.
                    if race == "detail-overlapped":
                        marker = await shown("Question answered: Which table layout?", after=typed)
                    else:
                        marker = await shown("Retry is no longer offered here", after=typed)
                        if race == "history-restores-id":
                            gateway.row(1, "Recorded answer", role="system", system_type="quiz_answer", task_id="held",
                                        quiz={**block, "question_delivery": owed})
                            gateway.row(1, "Only in incremental history")
                            gateway.push({"type": "chat", "role": "user", "chat_id": 989, "source": "skill:telegram"})
                            marker = await shown("Only in incremental history", after=marker)
                            assert any("mode=after" in path for method, path, _ in gateway.requests if method == "GET")
                        send("\r")
                finally:
                    gateway.replies.pop(("GET", task_path), None)
                    release.set()
                await asyncio.wait_for(finished.wait(), 5)
                assert len(_posts(gateway)) == 1
                if race == "detail-overlapped":
                    # A newer detail also lacks identity: it is readable, but is not a retry offer.
                    finished.clear()
                    send("/answer\r")
                    await asyncio.wait_for(finished.wait(), 5)
                    marker = await shown("Answer recorded: Use two columns", after=marker)
                    assert len(_posts(gateway)) == 1
                    block["request_id"] = request_id
                else:
                    marker = await shown("Nothing was resent.", after=marker)
                # A fresh /answer can prove ownership from detail and offer the same request again.
                read = ("GET", task_path + "?quiz_id=q", None)
                reads = gateway.requests.count(read)
                send("/answer\r")
                again = await shown("Retry this exact answer?", after=marker)
                assert gateway.requests.count(read) == reads + 1
                send("y\r")
                await shown("Answer recorded: Use two columns", after=again)
                assert gateway.requests.count(read) == reads + 2

        asyncio.run(run())
        [first, again] = [body for _, body in _posts(gateway)]
        assert first == again and first["decision_id"] == "quiz:held:q"
        assert first["request_id"] and first["option_index"] == 0
        assert gateway.frames == [] and gateway.connects == 1


@pytest.mark.parametrize(("term", "early"), [
    ("xterm-256color", "3\r"), ("dumb", "3\r"), ("UnKnOwN", "3\r"),
    ("dumb", "/panic\r"), ("dumb", "/exit\r"), ("dumb", "\x03"), ("dumb", "\x1b"),
], ids=["rich-choice", "dumb-choice", "unknown-choice", "panic", "exit", "ctrl-c", "esc"])
def test_terminal_modal_enter_requires_written_choices_without_delaying_controls(monkeypatch, term, early):
    monkeypatch.setenv("TERM", term)
    printed, commands = [], []
    option = "3. Request emergency stop"

    class Output(DummyOutput):
        def write_raw(self, data):
            printed.append(data)

        write = write_raw

    async def drive():
        with create_pipe_input() as keys, create_app_session(input=keys, output=Output()):
            control = asyncio.Event()

            def special(text, echo):
                if text not in ("/panic", "/exit"):
                    return False
                commands.append(text)
                if echo:
                    echo()
                control.set()
                return True

            term_ui = Terminal(lambda _width: "", lambda *_: pytest.fail("Modal input reached chat"),
                               lambda: pytest.fail("Modal Escape reached chat"), special, lambda: ())
            app = term_ui.session.app
            redraw = app._redraw
            held = True
            painted, opened, pressed = (asyncio.Event() for _ in range(3))
            processed = 0

            def delayed_redraw(render_as_done=False):
                if not held or term_ui.question is None or render_as_done:
                    redraw(render_as_done=render_as_done)

            def after_key(_processor):
                nonlocal processed
                processed += 1
                if processed == 2:  # The digit and CR have both passed the real key processor.
                    pressed.set()

            async def choose():
                opened.set()
                return await term_ui.ask("Choose 1–4 (Esc goes back):", context=((option, ""),))

            monkeypatch.setattr(app, "_redraw", delayed_redraw)
            app.after_render += lambda _app: painted.set()
            app.key_processor.after_key_press += after_key
            running = asyncio.create_task(term_ui.run())
            modal = None
            try:
                await asyncio.wait_for(painted.wait(), 5)
                term_ui.keep("unsent chat draft")
                modal = asyncio.create_task(choose())
                await asyncio.wait_for(opened.wait(), 5)
                assert option not in "".join(printed)
                keys.send_text(early)
                if early == "3\r":
                    await asyncio.wait_for(pressed.wait(), 5)
                    assert term_ui.question is not None and not modal.done()
                    assert option not in "".join(printed)
                    held = False
                    painted.clear()
                    term_ui.refresh()
                    await asyncio.wait_for(painted.wait(), 5)
                    assert option in "".join(printed)
                    keys.send_text("\r")
                    assert await asyncio.wait_for(modal, 5) == "3"
                elif early.startswith("/"):
                    await asyncio.wait_for(control.wait(), 5)
                    assert commands == [early.strip()] and option not in "".join(printed)
                    keys.send_text("\x03")  # This test double records the control instead of stopping the client.
                    assert await asyncio.wait_for(modal, 5) is None
                else:
                    assert await asyncio.wait_for(modal, 5) is None
                    assert option not in "".join(printed)
                assert term_ui.session.default_buffer.text == "unsent chat draft"
                if term != "xterm-256color":
                    assert "\x1b" not in "".join(printed)
            finally:
                term_ui.finish()
                await asyncio.wait_for(running, 5)
                if modal is not None:
                    await asyncio.gather(modal, return_exceptions=True)

    asyncio.run(drive())
