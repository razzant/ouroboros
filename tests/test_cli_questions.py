"""Terminal decision flows with the gateway's published shapes, without running a real core."""
from __future__ import annotations

import asyncio
import json
import os
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput

from ouroboros import cli_interactive as cli
from ouroboros import cli_local_http, cli_questions
from ouroboros.cli_interactive_view import Terminal
from ouroboros.cli_rooms import Room
from ouroboros.project_dialogue import project_question_pointer
from tests._terminal_gateway import Gateway, Pty, editor

requires_pty = pytest.mark.skipif(not hasattr(os, "openpty"), reason="requires a POSIX pseudo-terminal")


def _decisions(gateway):
    return [body for method, path, body in gateway.requests if (method, path) == ("POST", "/api/decisions")]


def test_terminal_answer_retries_the_original_decision_and_reports_recorded_winner():
    with Gateway() as gateway:
        old = gateway.quiz("answer-task", "quiz-a", "Which table layout?")
        owed = {"kind": "answer", "state": "owed", "reason_code": "mailbox_write_failed"}
        words = "Use one long column"

        async def reply(body):
            if body["decision_id"] == "quiz:answer-task:quiz-a" and not old.get("request_id"):
                old.update(state="answered", request_id=body["request_id"], comment=words, delivery=owed)
                await gateway._broadcast({"type": "quiz_state", "task_id": "answer-task", "quiz_id": "quiz-a",
                                          "state": "answered", "question_delivery": owed, "comment": words})
                return 503, {"state": "answered", "reason_code": "mailbox_write_failed", "question_delivery": owed,
                             "comment": words, "error": "Delivery remains pending."}
            assert body["request_id"] == old["request_id"]
            return 200, {"ok": True, "state": "answered", "duplicate": True, "comment": words,
                         "question_delivery": {"kind": "answer", "state": "delivered"}}

        gateway.replies["POST", "/api/decisions"] = reply

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                send(f"/answer {words}\r")
                first = await shown("retry the same request", after=ready)
                assert len(_decisions(gateway)) == 1
                gateway.state.update(current_questions_complete=True, current_questions=[{
                    "task_id": "new-task", "quiz_id": "quiz-b", "chat_id": 1, "native": True, "quiz_state": "open",
                }])
                gateway.quiz("new-task", "quiz-b", "Which title?", publish=True)
                await shown("Which title?", after=first)
                send("/answer 1\r")
                await shown("1. Which title?", after=first)
                menu = await shown("2. Retry answer: Which table layout?", after=first)
                assert len(_decisions(gateway)) == 1
                send("2\r")
                await shown(f"Previous answer: {words}", after=menu)
                await shown("Retry this exact answer", after=menu)
                send("y\r")
                await shown(f"Answer recorded: {words}", after=menu)
                await shown("› /answer 1", after=menu)

        asyncio.run(run())
    first, second = _decisions(gateway)
    assert first == second and first["decision_id"] == "quiz:answer-task:quiz-a"
    assert first["comment"] == "Use one long column" and first["request_id"] and not gateway.frames


def test_terminal_answer_same_number_for_new_question_does_not_replay_old_question():
    with Gateway() as gateway:
        gateway.quiz("old-task", "old-quiz", "Old question")

        def reply(body):
            if body["decision_id"] == "quiz:new-task:new-quiz":
                return 200, {"ok": True, "state": "answered", "answered_index": 0}
            return 503, {"error": "Save could not be confirmed", "reason_code": "quiz_answer_unconfirmed"}

        gateway.replies["POST", "/api/decisions"] = reply

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                send("/answer 1\r")
                first = await shown("Answer not confirmed", after=ready)
                gateway.push({"type": "quiz_state", "task_id": "old-task", "quiz_id": "old-quiz", "state": "closed"})
                await shown("Question closed: Old question", after=first)
                gateway.quiz("new-task", "new-quiz", "New question", publish=True)
                new = await shown("New question", after=first)
                send("/answer 1\r")
                await shown("Answer recorded: Use two columns", after=new)

        asyncio.run(run())
    first, second = _decisions(gateway)
    assert first["decision_id"] == "quiz:old-task:old-quiz"
    assert second["decision_id"] == "quiz:new-task:new-quiz"
    assert first["option_index"] == second["option_index"] == 0 and second["request_id"] != first["request_id"]


@pytest.mark.parametrize("pointer", [False, True], ids=["native", "main-project-pointer"])
def test_visible_card_prevents_stale_census_from_binding_answer_draft(pointer):
    with Gateway() as gateway:
        if pointer:
            old, _ = _mirror(gateway, "first", "alpha", 53)
            second_key = "second", "q-table"
            _mirror(gateway, second_key[0], "beta", 54)
            second = gateway.live(gateway.history[1].pop())
            second.update(question="New card in Project", options=["New choice"])
        else:
            gateway.quiz("first", "a", "First card")
            old = {"task_id": "first", "quiz_id": "a", "chat_id": 1, "native": True, "quiz_state": "open"}
            second_key = "second", "b"
            second = {"type": "quiz", "chat_id": 1, "task_id": second_key[0], "quiz_id": second_key[1],
                      "state": "open", "question": "New card in Main", "options": ["New choice"]}
        gateway.state.update(current_questions_complete=True, current_questions=[old])
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "answered_index": 1})

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                gateway.push(second)
                new_card = await shown("New choice", after=ready)
                send("/answer 1")
                draft = await shown("/answer 1", after=new_card)
                # B is settled by another client. The census still offers A alone at Enter.
                gateway.push({"type": "quiz_state", "task_id": second_key[0], "quiz_id": second_key[1],
                              "state": "answered", "answered_index": 0})
                settled = await shown("Question answered: ", after=draft)
                send("\r")
                await shown("Option number or your own words", after=settled)
                assert _decisions(gateway) == []
                send("2\r")
                await shown("Answer recorded:", after=settled)

        asyncio.run(run())
    [press] = _decisions(gateway)
    assert press["decision_id"] == f"quiz:first:{old['quiz_id']}" and press["option_index"] == 1
    assert not gateway.frames


@pytest.mark.parametrize("raced_at", ["detail", "post"])
def test_answer_race_keeps_the_recorded_winner_and_unsent_draft(raced_at, monkeypatch):
    lines = []
    say = cli.Terminal.say

    def capture(term, text, tone=""):
        lines.append(text)
        say(term, text, tone)

    monkeypatch.setattr(cli.Terminal, "say", capture)
    pending = {"kind": "answer", "state": "owed", "reason_code": "late_answer_delivery_unknown"}
    winner = {"state": "answered", "answered_index": 1, "comment": "Desktop chose",
              "attachments": [{"name": "notes.txt", "kind": "document", "unavailable": "missing"}]}
    lifecycle = {"type": "quiz_state", "task_id": "race", "quiz_id": "q", **winner, "question_delivery": pending}
    release = threading.Event()
    with Gateway() as gateway:
        block = gateway.quiz("race", "q", "Which table layout?")
        gateway.state.update(current_questions_complete=True, current_questions=[{
            "task_id": "race", "quiz_id": "q", "chat_id": 1, "native": True, "quiz_state": "open",
        }])

        async def lost_reply(_body):
            await gateway._broadcast(lifecycle)
            assert await asyncio.to_thread(release.wait, 5)
            return 503, {"error": "HTTP reply lost"}

        gateway.replies["POST", "/api/decisions"] = lost_reply

        async def run():
            try:
                async with editor(gateway) as (send, shown):
                    send("1\r")
                    ready = await shown(" · Main.")
                    if raced_at == "detail":
                        send("/answer\r")
                        await shown("Option number or your own words", after=ready)
                        block.update(winner, delivery=pending)
                        send("1\r")
                    else:
                        send("/answer 1\r")
                        await shown("Recorded answer: Use three · Desktop chose", after=ready)
                        release.set()
                    kept = await shown("Answer draft kept in the editor.", after=ready)  # after the typed echo
                    await shown("› /answer 1", after=kept)
                    # Flush a buffered twin after the detail/POST response has been applied.
                    gateway.push(lifecycle)
                    gateway.push(gateway.live(gateway.row(1, "After the buffered quiz state")))
                    await shown("After the buffered quiz state", after=ready)
            finally:
                release.set()

        asyncio.run(run())
    rendered = "\n".join(lines)
    assert rendered.count("Use three · Desktop chose") == 1
    assert rendered.count("Answer file: notes.txt — not received: missing") == 1
    assert rendered.count("Delivery to the original room is unknown. Do not resend.") == 1
    assert "Answer not confirmed" not in rendered and "Answer refused" not in rendered
    assert len(_decisions(gateway)) == (1 if raced_at == "post" else 0) and not gateway.frames


@pytest.mark.parametrize("end", ["/exit\r", "\x04", "/panic\r"], ids=["exit", "eof", "panic"])
def test_end_during_answer_detail_reports_unsent_without_offering_recovery(end, monkeypatch):
    lines = []
    say = cli.Terminal.say

    def capture(term, text, tone=""):
        lines.append(text)
        say(term, text, tone)

    monkeypatch.setattr(cli.Terminal, "say", capture)
    entered, release = threading.Event(), threading.Event()
    with Gateway() as gateway:
        gateway.quiz("held", "q", "Which table layout?")

        async def held(_body):
            entered.set()
            await asyncio.to_thread(release.wait, 5)
            return 200, gateway.tasks["held"]

        gateway.replies["GET", "/api/tasks/held"] = held

        async def run():
            try:
                async with editor(gateway) as (send, shown):
                    send("1\r")
                    ready = await shown(" · Main.")
                    send("/answer 1\r")
                    assert await asyncio.to_thread(entered.wait, 5)
                    send(end)
                    if end == "/panic\r":
                        await shown("Panic accepted", after=ready)
                        send("/exit\r")
                    await shown("Left the terminal.", after=ready)
            finally:
                release.set()

        asyncio.run(run())
    assert not _decisions(gateway)
    assert [frame["cmd"] for frame in gateway.frames] == (["/panic"] if end == "/panic\r" else [])
    assert any("draft was not sent" in line for line in lines)
    assert not any("to recover" in line or "draft kept" in line or "outcome is unconfirmed" in line for line in lines)


def test_final_detail_return_after_exit_cannot_post_before_modal_cancellation(monkeypatch):
    # Force the precise same-loop order: the editor ends in the GET's last step,
    # before Session.run has been scheduled to cancel its outstanding handler.
    sessions = []
    submit, call = cli.Session.submit, cli.wire.Gateway.call

    def record_session(session, text, *args):
        if text == "/answer 1":
            sessions.append(session)
        return submit(session, text, *args)

    async def finish_on_detail(client, method, path, *args, **kwargs):
        result = await call(client, method, path, *args, **kwargs)
        if (method, path) == ("GET", "/api/tasks/held?quiz_id=q"):
            [session] = sessions
            session.special("/exit")
        return result

    monkeypatch.setattr(cli.Session, "submit", record_session)
    monkeypatch.setattr(cli.wire.Gateway, "call", finish_on_detail)
    with Gateway() as gateway:
        gateway.quiz("held", "q", "Which table layout?")

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                send("/answer 1\r")
                await shown("Left the terminal.", after=ready)

        asyncio.run(run())
    [session] = sessions
    assert session.term.ending and not session.view.answers and not _decisions(gateway)
    assert not session.gateway.unconfirmed_writes, "POST started even though the read ended in a closed editor"


class _Transcript(Terminal):
    """Keep the real presentation and editor state, without terminal I/O."""
    def __init__(self, *callbacks):
        with create_app_session(input=DummyInput(), output=DummyOutput()):
            super().__init__(*(callbacks or (Mock(return_value=""), Mock(), Mock(), Mock(return_value=False),
                                             Mock(return_value=()))))
        self.say = Mock()
        self.ask = AsyncMock()

    def text(self):
        return "\n".join(args[0] for args, _ in self.say.call_args_list)

    def check_form(self, title):
        self.ask.assert_awaited_once()
        assert self.ask.await_args.args == ("Option number or your own words: ",)
        assert (title, "") in self.ask.await_args.kwargs["context"]


def _ready_session(room=None, *, local=False):
    room = Room() if room is None else room
    with patch.object(cli, "Terminal", _Transcript):
        session = cli.Session(cli.wire.Gateway("http://127.0.0.1:1", local=local), "")
    session.rooms[room.chat_id] = session.view = cli.RoomView(room)
    session.ready = session.online = True
    session.profile, session.ws = Gateway.profile, object()
    session.refresh_state = Mock()
    return session


@pytest.mark.parametrize("legacy", [False, True], ids=["one-question", "legacy-full-detail"])
def test_answer_opens_only_the_named_question_even_if_the_server_ignores_the_query(legacy):
    session = _ready_session()
    quiz = "q+1 &review_wait=x#?"
    ref = {"task_id": "asker", "quiz_id": quiz, "chat_id": 1, "native": True, "quiz_state": "open"}
    session.read_state = AsyncMock(return_value={"current_questions_complete": True, "current_questions": [ref]})
    home = {"state": "known", "chat_id": 1, "project_id": ""}
    block = {"quiz_id": quiz, "state": "open", "question": "Which layout?", "options": ["Table"]}
    detail = {"task_id": "asker", "owner_quiz": {quiz: block}, "question_rooms": {quiz: home}}
    if legacy:
        detail["owner_quiz"] = {"other": {**block, "quiz_id": "other", "question": "Which title?"}, quiz: block}
        detail["question_rooms"] = {"other": home, quiz: home}
        detail["owner_wait"] = {"quiz_id": "other", "state": "waiting"}
    session.gateway.call = AsyncMock(return_value=detail)
    session.term.ask.return_value = None

    asyncio.run(session.answer(""))

    session.gateway.call.assert_awaited_once_with("GET", "/api/tasks/asker?quiz_id=q%2B1+%26review_wait%3Dx%23%3F")
    session.term.check_form("Which layout?")
    assert list(session.view.questions) == [("asker", quiz)]


@pytest.mark.parametrize("change", [
    pytest.param({"task_id": "retry"}, id="physical-retry"),
    pytest.param({"owner_quiz": [{"quiz_id": "q", "state": "open"}]}, id="list-only"),
    pytest.param({"owner_quiz": {"q": {"quiz_id": "other", "state": "open"}}}, id="wrong-quiz"),
    pytest.param({"owner_quiz": {"q": {"quiz_id": "q", "state": "replaced"}}}, id="legacy-replaced"),
    pytest.param({"question_rooms": {"q": {"state": "unknown", "chat_id": 1}}}, id="unknown-room"),
    pytest.param({"question_rooms": {"other": {"state": "known", "chat_id": 1}}}, id="missing-room"),
])
def test_answer_cannot_use_an_unconfirmed_card_from_full_detail(change):
    fixture = Gateway()
    fixture.quiz("first", "q", "Which layout?")
    session = _ready_session()
    session.apply_history(session.view, {"messages": fixture.history[1]}, newest=True)
    session.read_state = AsyncMock(return_value=fixture.state)
    session.gateway.call = AsyncMock(return_value={**fixture.tasks["first"], **change})
    draft = cli_questions.Draft("/answer 1", session.answer_target())
    restore = Mock(return_value=True)

    with pytest.raises(cli.wire.WireError, match="no longer confirmed in this room"):
        asyncio.run(cli_questions.answer(session, "1", draft, restore, "unsent"))

    session.gateway.call.assert_awaited_once_with("GET", "/api/tasks/first?quiz_id=q")
    session.term.ask.assert_not_awaited()
    restore.assert_called_once_with(draft.command, draft.target)
    assert not session.view.answers


@pytest.mark.parametrize("lost_at", ["question", "decision"])
@pytest.mark.parametrize("retry", [False, True], ids=["unsent-draft", "earlier-receipt-lost"])
def test_profile_change_before_decision_keeps_only_genuine_pending_answers(retry, lost_at):
    fixture = Gateway()
    fixture.quiz("held", "q", "Which layout?")
    session = _ready_session(local=True)
    view = session.view
    session.apply_history(view, {"messages": fixture.history[1]}, newest=True)
    detail = fixture.tasks["held"]
    target = session.answer_target()

    async def run():
        if retry:
            session.gateway.call = AsyncMock(side_effect=[fixture.state, detail, cli.wire.WireError("Lost reply")])
            session.submit("/answer 1", target, session.term.restore_slot())
            await session.modal
            prior = view.answers["held", "q"]
            session.term.say.reset_mock()
            session.term.ask.return_value = "y"
        reads = [fixture.state, detail, detail] if retry else [fixture.state, detail]
        if lost_at == "question":
            reads.pop()  # The final question read discovers the changed binding.
        session.gateway.call = AsyncMock(side_effect=[*reads, cli.wire.WrongProfile("Address changed")])
        session.submit("/answer" if retry else "/answer 1", target, session.term.restore_slot())
        await session.modal
        last = session.gateway.call.await_args.args
        if lost_at == "question":
            assert last == ("GET", "/api/tasks/held?quiz_id=q")
        else:
            assert last[:2] == ("POST", "/api/decisions")
        assert not session.ready and not session.online and session.ws is None
        assert "Answer not confirmed" not in session.term.text()
        if retry:
            assert view.answers["held", "q"] is prior
            if lost_at == "decision":
                assert last[2] == prior.body
            assert not session.term.has_draft()
        else:
            assert not view.answers and session.term.draft_target == target
            assert session.term.session.default_buffer.text == "/answer 1"

    asyncio.run(run())


@pytest.mark.parametrize("initial", ["pending", "failed"])
def test_older_displayed_question_cannot_retarget_a_draft_after_it_closes(initial):
    fixture = Gateway()
    fixture.quiz("older", "b", "Older question on this page")
    earlier = fixture.history.pop(1)
    fixture.quiz("newest", "a", "Newest question")
    current = {**fixture.state, "current_questions_complete": True, "current_questions": [{
        "task_id": "newest", "quiz_id": "a", "chat_id": 1, "native": True, "quiz_state": "open",
        "question": "Newest question",  # the census's words are the card's own, so a typed answer still binds to it
    }]}
    session = _ready_session()
    view = session.view
    session.state = current  # The last successful census knew A, but not the older page.
    session.apply_history(view, {"messages": fixture.history[1], "has_more": True, "next_cursor": "older"}, newest=True)
    assert "Newest question" in session.term.text()
    unambiguous = session.term.drawn_target
    assert unambiguous and unambiguous[0] == ("newest", "a")
    posts = []

    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        first = True

        async def call(method, path, body=None):
            nonlocal first
            if method == "POST":
                assert path == "/api/decisions"
                posts.append(body)
                return {"ok": True, "state": "answered", "answered_index": body["option_index"]}
            if path == "/api/state?view=compact":
                if first:
                    first = False
                    started.set()
                    if initial == "pending":
                        await release.wait()
                    raise cli.wire.WireError("Current questions unavailable", 503)
                return current
            if path.startswith("/api/chat/history?"):
                assert "cursor=older&mode=older" in path
                return {"messages": earlier, "profile_scope": fixture.profile}
            assert path == "/api/tasks/newest?quiz_id=a"  # The successful later census offers A, not B.
            return fixture.tasks["newest"]

        async def fresh_choice(_prompt, *, context, update, target):
            assert target == unambiguous
            assert not posts  # The old draft must not have made a press.
            return "2"

        session.gateway.call = call
        session.term.ask.side_effect = fresh_choice
        survey = asyncio.create_task(session.read_state(report=False))
        try:
            await started.wait()
            if initial == "failed":
                assert await survey == {}
            else:
                assert not survey.done()
            await session.history("")
            assert "Older question on this page" in session.term.text()
            assert session.term.drawn_target == ()
            session.term.keep("/answer 1")
            assert session.term.draft_target == ()
            session.receive({"type": "quiz_state", "task_id": "older", "quiz_id": "b", "state": "closed",
                             "closed_reason": "Closed on the desktop."})
            session.apply_history(view, {"messages": earlier}, newest=False, earlier=True)
            assert session.term.drawn_target == unambiguous  # A fresh draft can use the shortcut again.
            assert session.term.draft_target == ()  # Redrawing cannot bind an existing draft.
            draft = cli_questions.Draft("/answer 1", session.term.draft_target)
            session.term.keep("")  # Enter consumes the current buffer, leaving the restore slot available.
            await cli_questions.answer(session, "1", draft, session.term.restore_slot(), "after-history")
        finally:
            release.set()
            await survey

    asyncio.run(run())
    assert posts == [{"decision_id": "quiz:newest:a", "request_id": "after-history", "option_index": 1}]
    session.term.check_form("Newest question")
    assert view.questions[("older", "b")]["state"] == "closed"  # Revisit did not resurrect B.
    assert session.term.session.default_buffer.text == "/answer 1"


@pytest.mark.parametrize("blocked_at", ["connect", "response"])
def test_detach_during_checked_answer_reports_unsent_only_before_handoff(monkeypatch, blocked_at):
    fixture = Gateway()
    fixture.quiz("held", "q", "Which table layout?")
    session = _ready_session(local=True)
    session.apply_history(session.view, {"messages": fixture.history[1]}, newest=True)
    monkeypatch.setattr(session.gateway, "_bound", lambda: cli_local_http.LocalOwnerClient({"port": 1}))
    sent, gets = [], []
    release, worker_closed = threading.Event(), threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        entered, editor_running, exit_editor = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Connection:
            def __init__(self, _binding, timeout):
                self.write = timeout == 30

            def block(self, point):
                if self.write and point == blocked_at:
                    loop.call_soon_threadsafe(entered.set)
                    assert release.wait(5)

            def connect(self):
                self.block("connect")

            def request(self, method, path, *, body, headers):
                self.path = path
                if method == "POST":
                    sent.append((path, json.loads(body)))
                else:
                    assert method == "GET"
                    gets.append(path)

            def getresponse(self):
                self.block("response")
                value = ({"ok": True, "state": "answered", "answered_index": 0} if self.write
                         else fixture.state if self.path == "/api/state?view=compact" else fixture.tasks["held"])
                return SimpleNamespace(status=200, read=lambda: json.dumps(value).encode())

            def close(self):
                if self.write:
                    worker_closed.set()

        async def edit():
            editor_running.set()
            await exit_editor.wait()

        def finish():
            Terminal.finish(session.term)
            exit_editor.set()

        # Run the actual Session shutdown; replace only the editor I/O and the physical connection.
        monkeypatch.setattr(cli_local_http, "_VerifiedLocalHTTPConnection", Connection)
        session.term.run, session.term.finish = edit, finish
        session.network = lambda: asyncio.Event().wait()
        session.choose_room = AsyncMock()
        running = asyncio.create_task(session.run())
        try:
            await editor_running.wait()
            await session.modal
            assert session.answer_target()
            session.submit("/answer 1", session.answer_target(), session.term.restore_slot())
            await asyncio.wait_for(entered.wait(), 2)
            assert gets == ["/api/state?view=compact", "/api/tasks/held?quiz_id=q"]
            assert session.special("/exit")
            assert await asyncio.wait_for(running, 2) == 0 and not worker_closed.is_set()
            assert len(session.view.answers) == (blocked_at == "response")
        finally:
            if not running.done():
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)

    try:
        asyncio.run(run())
    finally:
        release.set()
    assert worker_closed.wait(2)
    after_write = blocked_at == "response"
    if after_write:
        [(path, body)] = sent
        assert path == "/api/decisions" and body["decision_id"] == "quiz:held:q" and body["option_index"] == 0
    else:
        assert not sent
    text = session.term.text()
    assert ("Answer draft was not sent. The terminal did not save it." in text) == (not after_write)
    assert ("action's outcome is unconfirmed" in text) == after_write
    assert "Left the terminal." in text and "Answer recorded" not in text


@pytest.mark.parametrize("first_closure", ["initial-get", "final-get", "websocket", "conflict"])
def test_closure_winner_reason_and_delivery_are_rendered_once_with_draft_kept(first_closure):
    fixture = Gateway()
    block = fixture.quiz("held", "q", "Which table layout?")
    session = _ready_session()
    view = session.view
    session.read_state = AsyncMock(return_value=fixture.state)
    session.apply_history(view, {"messages": fixture.history[1]}, newest=True)
    closed = {"state": "closed", "closed_actor": "owner", "closed_reason": "We already chose the layout."}
    owed = {"kind": "closure", "state": "owed", "reason_code": "mailbox_write_failed"}
    lifecycle = {"type": "quiz_state", "task_id": "held", "quiz_id": "q", **closed, "question_delivery": owed}
    delivered = {**lifecycle, "question_delivery": {"kind": "closure", "state": "delivered"}}
    reads = 0
    posts = []

    async def call(method, path, body=None):
        nonlocal reads
        if method == "GET":
            assert path == "/api/tasks/held?quiz_id=q"
            reads += 1
            original = fixture.tasks["held"]
            if first_closure == "initial-get" or (first_closure == "final-get" and reads == 2):
                return {**original, "owner_quiz": {"q": {**block, **closed, "delivery": owed}}}
            return original
        assert (method, path) == ("POST", "/api/decisions")
        posts.append(body)
        if first_closure == "websocket":
            session.receive(lifecycle)
        raise cli.wire.WireError("quiz_closed", 409, {"ok": False, "error": "quiz_closed",
                                 "decision_id": "quiz:held:q", **closed, "question_delivery": owed})

    session.gateway.call = call
    if first_closure == "final-get":
        session.term.ask.return_value = "1"
        asyncio.run(cli_questions.answer(session, "", None, None, "pending"))
        session.term.check_form("Which table layout?")
    else:
        draft = cli_questions.Draft("/answer 1", session.answer_target())
        asyncio.run(cli_questions.answer(session, "1", draft, session.term.restore_slot(), "pending"))
        session.term.ask.assert_not_awaited()
    for event in (lifecycle, delivered, lifecycle, delivered):
        session.receive(event)
    text = session.term.text()
    assert text.count("Question closed: Which table layout?") == 1
    assert text.count(closed["closed_reason"]) == 1
    assert text.count("Closure delivery remains pending.") == 1
    assert text.count("Delivery confirmed.") == 1
    assert "Answer recorded" not in text
    assert len(posts) == (first_closure in {"websocket", "conflict"})
    assert session.term.session.default_buffer.text == "/answer 1" and not view.answers
    assert view.questions[("held", "q")]["question_delivery"] == delivered["question_delivery"]


def _mirror(gateway, task, project_id, chat, *, state="open"):
    # Same authored question/options and Project display name; only origin and stakes distinguish the offers.
    block = {"quiz_id": "q-table", "question": "Which storage?", "options": ["Local", "Shared"], "state": state,
             "stake": f"Quota belongs to {project_id}.", "host_facts": f"Asked by task {task}."}
    pointer = project_question_pointer({"task_id": task, "quiz_id": "q-table"}, block,
                                       {"id": project_id, "chat_id": chat, "name": "Planning"})
    assert pointer is not None
    gateway.row(1, pointer["text"], role="system", **{k: v for k, v in pointer.items() if k not in {"chat_id", "role", "text"}})
    home = {"state": "known", "chat_id": chat, "project_id": project_id}
    gateway.tasks[task] = {"task_id": task, "project_id": "unrelated-context", "question_rooms": {"q-table": home},
                           # The narrower read must not erase the display facts already in the real mirror.
                           "owner_quiz": {"q-table": {k: v for k, v in block.items() if k not in {"host_facts", "stake"}}}}
    return pointer, home


@pytest.mark.parametrize("main", [True, False], ids=["main-copy", "project-native"])
def test_project_pointer_only_labels_the_main_copy_in_the_question_chooser(main):
    fixture = Gateway()
    alpha, _ = _mirror(fixture, "asker", "alpha", 53)
    other, _ = _mirror(fixture, "other", "alpha", 53)
    state = {**fixture.state, "current_questions_complete": True, "current_questions": [alpha, other]}
    session = _ready_session(Room() if main else Room(53, "alpha", "Planning"))
    session.read_state = AsyncMock(return_value=state)

    async def pick(_title, choices):
        assert len(choices) == 2
        for label, _ in choices:
            assert label.startswith("Project Planning · Which storage?" if main else "Which storage?")
        return choices[0][1]

    async def call(method, path, body=None):
        if method == "GET":
            assert path == "/api/tasks/asker?quiz_id=q-table"
            return fixture.tasks["asker"]
        assert (method, path, body) == ("POST", "/api/decisions", {
            "decision_id": "quiz:asker:q-table", "request_id": "same-form", "option_index": 1,
        })
        return {"ok": True, "state": "answered", "answered_index": 1}

    session.pick, session.gateway.call = pick, call
    session.term.ask.return_value = "2"
    asyncio.run(cli_questions.answer(session, "", None, None, "same-form"))
    assert (("From Project Planning", "strong") in session.term.ask.await_args.kwargs["context"]) == main
    assert "Answer recorded: Shared" in session.term.text()


@pytest.mark.parametrize(("address", "has_delivery"), [({"chat_id": 53}, True), ({}, True), ({}, False),
                                                        ("pointer", False), ("quiz_closed", False), ("quiz_answer", False)])
def test_quiz_state_updates_only_the_known_main_mirror(address, has_delivery):
    gateway = Gateway()
    pointer, _ = _mirror(gateway, "from-alpha", "alpha", 53)
    # Same quiz id, but another task's native card is only known to a different room.
    foreign = {"chat_id": 54, "task_id": "from-beta", "quiz_id": "q-table", "state": "open", "native": True}
    gateway.state.update(current_questions_complete=True, current_questions=[pointer, foreign])
    session = _ready_session()
    view, session.state = session.view, gateway.state
    [card] = gateway.history[1]
    session.apply_history(view, {"messages": [{**card, "question_delivery": {
        "kind": "publication", "state": "delivered",
    }}]}, newest=True)
    session.term.say.reset_mock()
    key = ("from-alpha", "q-table")
    view.answers[key] = cli_questions.PendingAnswer(view.questions[key], {"request_id": "unknown-press"})

    closure = {"type": "quiz_state", "state": "closed", "quiz_id": "q-table", "closed_reason": "Closed without an answer."}
    if isinstance(address, str):
        fact = {"state": "answered", "comment": "Desktop winner"} if address == "quiz_answer" else closure
        row = ({**card, "quiz_state": "closed", "closed_reason": closure["closed_reason"]} if address == "pointer"
               else {"system_type": address, "task_id": key[0], "quiz": {"quiz_id": key[1], **fact}})
        view.older = "older"
        session.gateway.call = AsyncMock(return_value={"messages": [row], "profile_scope": gateway.profile})
        asyncio.run(session.history(""))
        session.apply_history(view, {"messages": [card]}, newest=False, earlier=True)
        assert view.questions[key]["state"] == fact["state"] and not view.answers and not session.questions(view, gateway.state)
        assert (fact.get("comment") or fact.get("closed_reason")) in session.term.text()
        return
    if has_delivery:
        closure["question_delivery"] = {"kind": "closure", "state": "delivered"}
    session.receive({**closure, **address, "task_id": "from-alpha"})
    # No second broadcast, detail read or fresher census needed to hide the stale answer offer.
    assert session.questions(view, gateway.state) == {} and not view.answers
    assert view.questions[key]["project_chat_id"] == 53
    assert view.questions[key]["state"] == "closed"
    assert view.questions[key]["closed_reason"] == closure["closed_reason"]
    assert view.questions[key].get("question_delivery") == closure.get("question_delivery")
    text = "Question closed: Project Planning · Which storage?\nReason: Closed without an answer."
    session.term.say.assert_called_once_with(text + ("\nDelivery confirmed." if has_delivery else ""))
    session.refresh_state.assert_called_once_with()

    for unrelated_address in ({"chat_id": 54}, {}):
        session.receive({**closure, **unrelated_address, "task_id": "from-beta"})
    assert list(view.questions) == [key]
    session.term.say.assert_called_once()
    session.refresh_state.assert_called_once()


@pytest.mark.parametrize("moved", [False, True], ids=["late-original-room", "moved-during-answer"])
@requires_pty
def test_terminal_actions_preserve_the_identified_project_question_through_detail(tmp_path, moved):
    with Gateway() as gateway:
        alpha, _ = _mirror(gateway, "from-alpha", "alpha", 53)
        beta, home = _mirror(gateway, "from-beta", "beta", 54, state="expired_terminal")
        gateway.state.update(current_questions_complete=True, current_questions=[alpha, beta])
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "forwarded": True,
                                                          "answered_after_terminal": True, "answered_index": 1})
        with Pty(tmp_path, gateway.url) as tty:
            tty.expect(r"Choose 1-2")
            tty.send("1\r")
            welcome = tty.expect(r"Connected to .*Main\.")
            start = tty.expect("›", after=welcome)
            tty.send("/actions\r")
            action = tty.expect(r"1\. Answer a question", after=start)
            tty.expect(r"Esc goes back", after=action)
            tty.send("1\r")
            alpha_offer = tty.expect(r"Which storage\? \[from-alpha/q-table\] · At stake: Quota belongs to alpha\.", after=action)
            beta_offer = tty.expect(r"Which storage\? \[from-beta/q-table\] · At stake: Quota belongs to beta\.", after=alpha_offer)
            tty.expect(r"Esc goes back", after=beta_offer)
            tty.send("2\r")
            origin = tty.expect(r"From Project Planning\s*Question reference: from-beta/q-table", after=beta_offer)
            tty.expect(r"At stake: Quota belongs to beta\.", after=origin)
            tty.expect(r"Host facts: Asked by task from-beta\.", after=origin)
            read = tty.expect(r"Option number or your own words", after=origin)
            if moved:
                home.update(chat_id=55, project_id="gamma")
            tty.send("2\r")
            if moved:
                tty.expect("no longer confirmed", after=read)
                tty.expect(r"› /answer 2", after=read)
                assert _decisions(gateway) == []
            else:
                tty.expect(r"Answer recorded: Shared", after=read)
                tty.expect(r"Answer forwarded to the original room", after=read)
                [body] = _decisions(gateway)
                assert body["decision_id"] == "quiz:from-beta:q-table" and body["option_index"] == 1
                assert "chat_id" not in body and "project_id" not in body
            tty.send("\x03/exit\r")
            assert tty.wait() == 0


def test_failed_question_read_retains_exact_answer_without_overwriting_new_editor_input():
    entered, release = threading.Event(), threading.Event()

    async def unavailable(_):
        entered.set()
        assert await asyncio.to_thread(release.wait, 5), "test did not release the detail read"
        return 503, {"error": "Question source temporarily unavailable"}

    with Gateway() as gateway:
        quiz = {"quiz_id": "q-editor", "state": "open", "options": [{"label": "Accept"}]}
        gateway.row(1, "What should be kept?", msg_type="quiz", system_type="quiz", task_id="editor-task", quiz=quiz)
        gateway.replies["GET", "/api/tasks/editor-task"] = unavailable
        async def run():
            try:
                async with editor(gateway) as (send, shown):
                    send("1\r")
                    begun = await shown(" · Main.")
                    send("/answer Keep the exact paragraph\r")
                    assert await asyncio.to_thread(entered.wait, 5)
                    send("A newer composer draft stays here")
                    newer = await shown("A newer composer draft stays here", after=begun)
                    release.set()
                    held = await shown("Use /answer there to recover it.", after=newer)
                    await shown("› A newer composer draft stays here", after=held)
                    assert not _decisions(gateway) and not gateway.frames

                    # Finish the unrelated input, then recover the exact unsent answer in the same room.
                    send("\r")
                    await asyncio.to_thread(gateway.wait_for, lambda: gateway.frames)
                    send("/answer\r")
                    menu = await shown("2. Recover unsent draft 1: What should be kept?", after=held)
                    send("2\r")
                    await shown("› /answer Keep the exact paragraph", after=menu)
                    assert not _decisions(gateway)
            finally:
                release.set()

        asyncio.run(run())
    assert [path for method, path, _ in gateway.requests if method == "GET" and path.startswith("/api/tasks/")] == [
        "/api/tasks/editor-task?quiz_id=q-editor",
    ]
    assert [frame["content"] for frame in gateway.frames] == ["A newer composer draft stays here"]


def test_replayed_settled_secret_cards_have_outcomes_and_no_protected_form_offer():
    with Gateway() as gateway:
        for task, state, event in (("saved", "answered", "secret_replaced"), ("cancelled", "closed", "secret_cancelled")):
            block = {"quiz_id": f"q-{task}", "state": state, "options": [],
                     "secret_request": {"plugin_name": task.capitalize() + " integration",
                                        "fields": [{"id": "token", "setting_key": "EXAMPLE_TOKEN"}]},
                     "secret_outcome": {"event": event, "interrupted_save": state == "closed"}}
            gateway.row(1, "A protected request", task_id=task, msg_type="quiz", system_type="quiz", quiz=block)
            gateway.tasks[task] = {"task_id": task, "owner_quiz": {block["quiz_id"]: block},
                                   "question_rooms": {block["quiz_id"]: {"state": "known", "chat_id": 1}}}

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                await shown("Secret for Saved integration replaced in Settings.")
                await shown("Secret request for Cancelled integration was closed. An earlier save was not confirmed.")
                start = await shown(" · Main.")
                send("/secret\r")
                await shown("No open secret request is confirmed", after=start)

        offered = []
        present = cli.Terminal.show_secret_request

        def show_secret_request(terminal, quiz):
            if quiz.get("state") in cli.wire.ANSWERABLE:
                offered.append(quiz["quiz_id"])
            present(terminal, quiz)

        with patch.object(cli.Terminal, "show_secret_request", show_secret_request):
            asyncio.run(run())
        assert not offered
        assert not any(path.startswith("/api/tasks/") for _, path, _ in gateway.requests)
        assert _decisions(gateway) == [] and gateway.frames == []


@pytest.mark.parametrize("with_option", [True, False], ids=["words-and-choice", "file-only"])
def test_competing_answer_shows_the_recorded_winner_and_its_own_delivery_fact(with_option):
    with Gateway() as gateway:
        block = {"quiz_id": "q", "question": "Which table layout?", "options": ["Use two columns", "Use three"],
                 "state": "open"}
        gateway.row(1, block["question"], task_id="competing", msg_type="quiz", system_type="quiz", quiz=block)
        gateway.tasks["competing"] = {"task_id": "competing", "owner_quiz": {"q": block},
                                      "question_rooms": {"q": {"state": "known", "chat_id": 1}}}
        winner = {"answered_index": 1, "comment": "Answer from another client"} if with_option else {}
        gateway.replies["POST", "/api/decisions"] = (409, {
            "ok": False, "error": "quiz_already_answered", "decision_id": "quiz:competing:q", "state": "answered",
            "question_delivery": {"kind": "answer", "state": "owed", "reason_code": "late_answer_delivery_unknown"},
            "attachments": [{"name": "clip.mp4", "kind": "video", "unavailable": "too_large", "limit_bytes": 10000}],
            **winner,
        })

        async def run():
            async with editor(gateway) as (send, shown):
                start = await shown("›")
                send("1\r")
                start = await shown(" · Main.", after=start)
                send("/answer 1\r")
                answer = ("Already answered: Use three · Answer from another client" if with_option else "Already answered")
                await shown(answer, after=start)
                await shown("Answer file: clip.mp4 — not received: too large (limit: 10,000 bytes)", after=start)
                end = await shown("In the app, use Remove from pending if offered.", after=start)
                # The losing press does not become the source of a retry or overwrite the winner.
                send("\x03/answer\r")
                await shown("No answerable question", after=end)

        lines = []
        emit = cli.Terminal.say

        def say(terminal, text, tone=""):
            lines.append(text)
            emit(terminal, text, tone)

        with patch.object(cli.Terminal, "say", say):
            asyncio.run(run())
        assert not any(line.startswith("Answer recorded") for line in lines)
    [body] = _decisions(gateway)
    assert body["option_index"] == 0 and body["decision_id"] == "quiz:competing:q"
    assert not gateway.frames and "attachments" not in body


@pytest.mark.parametrize(("transport", "moved"), [("live", False), ("history", False), ("history", True)],
                         ids=["live", "history", "lost-project-proof"])
def test_project_census_keeps_the_exact_observed_private_main_question(transport, moved):
    gateway = Gateway()
    native, _ = _mirror(gateway, "project-native", "alpha", 53)
    key = ("presence-origin", "q-table")  # deliberately shares the other task's quiz_id
    path_to_question = f"/api/tasks/{key[0]}?quiz_id={key[1]}"
    origin = {"task_id": key[0], "binding_id": "place-1", "source_event_id": "event-1",
              "url": "https://example.invalid/thread/21", "label": "Work chat"}
    question = "Which storage?"
    private = {"quiz_id": key[1], "state": "expired_terminal", "options": ["Local", "Shared"],
               "presence_contact": origin, "publication_chat_id": 1}
    home = {"state": "known", "chat_id": 1, "project_id": "", "also_project_ids": ["alpha"]}
    # The complete global list never has a Project pointer or Project turn for the private card.
    gateway.state.update(current_questions_complete=True, current_questions=[native, {
        "task_id": key[0], "quiz_id": key[1], "chat_id": 1, "native": True, "quiz_state": "expired_terminal",
    }], rooms={"53": {"turn": [{"kind": "open_question", "task_id": "project-native", "quiz_id": "q-table"}]}})
    with patch.object(cli, "Terminal", _Transcript):
        session = cli.Session(cli.wire.Gateway("http://127.0.0.1:1"), "")
    session.view = view = cli.RoomView(Room(53, "alpha", "Alpha"))
    session.state, session.ready = gateway.state, True
    session.refresh_state = Mock()
    if transport == "history":
        row = gateway.row(1, question, task_id=key[0], msg_type="quiz", system_type="quiz", quiz=private)
        session.apply_history(view, {"messages": [row]}, newest=True)
    else:
        session.receive({"type": "quiz", "chat_id": 1, "also_rooms": [53], "task_id": key[0],
                         **private, "question": question})
    assert set(session.questions(view, session.state)) == {("project-native", "q-table"), key}
    assert session.answer_target() == ()
    session.term.say.assert_any_call("Private Presence source: Work chat · https://example.invalid/thread/21", "strong")

    calls = []

    async def call(method, path, body=None):
        calls.append((method, path, body))
        if method == "POST":
            return {"ok": True, "decision_id": f"quiz:{key[0]}:{key[1]}", "state": "answered", "answered_index": 1}
        assert path == path_to_question
        return {"task_id": key[0], "question_rooms": {key[1]: home},
                "owner_quiz": {key[1]: {**private, "question": question}}}

    async def pick(_title, choices):
        assert len(choices) == 2 and not calls
        for label, item in choices:
            if item[0] == key:
                assert "Private · Work chat" in label
                if moved:
                    home["also_project_ids"] = ["beta"]
                return item
        pytest.fail("Private card lost from the chooser")

    session.read_state = AsyncMock(return_value=session.state)
    session.gateway.call, session.pick = call, pick
    session.term.ask.return_value = "2"
    keep = Mock(return_value=True)
    answer = cli_questions.answer(session, "1", cli_questions.Draft("/answer 1", ()), keep, "request-1")
    if moved:
        with pytest.raises(cli.wire.WireError, match="no longer confirmed in this room"):
            asyncio.run(answer)
        keep.assert_called_once_with("/answer 1", ())
        assert calls == [("GET", path_to_question, None)]
        session.term.ask.assert_not_awaited()
        return
    asyncio.run(answer)
    keep.assert_called_once_with("/answer 1", ())
    session.term.check_form("Which storage?")
    assert calls == [("GET", path_to_question, None)] * 2 + [
        ("POST", "/api/decisions", {"decision_id": f"quiz:{key[0]}:{key[1]}", "request_id": "request-1", "option_index": 1}),
    ]

@pytest.mark.parametrize(("older", "worded"), [(True, False), (False, False), (False, True)],
                         ids=["observed-older-card", "identity-only", "worded-by-the-census"])
def test_secret_can_find_a_native_form_outside_the_newest_history_page(older, worded):
    with Gateway() as gateway:
        block = {"quiz_id": "q-secret", "question": "The integration needs a key", "options": [], "state": "open",
                 "secret_request": {"plugin_name": "Example integration",
                                    "fields": [{"id": "token", "setting_key": "EXAMPLE_TOKEN"}]}}
        gateway.older[1] = [[gateway.row(1, block["question"], store=False, task_id="example-work", msg_type="quiz",
                                         system_type="quiz", quiz=block)]]
        gateway.tasks["example-work"] = {"task_id": "example-work", "owner_quiz": {"q-secret": block},
                                         "question_rooms": {"q-secret": {"state": "known", "chat_id": 1}}}
        gateway.state.update(current_questions_complete=True, current_questions=[{
            "task_id": "example-work", "quiz_id": "q-secret", "chat_id": 1, "native": True, "quiz_state": "open",
            # A host that words Main's own questions says which one is a secret request; an older one says neither.
            **({key: block[key] for key in ("question", "secret_request")} if worded else {}),
        }])

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                start = await shown(" · Main.")
                if older:
                    send("/history\r")
                    start = await shown("Example integration requested a secret", after=start)
                    # A typed value offered to this protected form is not an ordinary answer draft.
                    send("/answer synthetic-value\r")
                    start = await shown("No answerable question", after=start)
                assert not any(path.startswith("/api/tasks/") for _, path, _ in gateway.requests)
                send("/secret\r")
                end = await shown("secret request’s protected form", after=start)
                await shown("Do not paste the value in this terminal or in chat.", after=start)
                send("/answer\r")
                await shown("No answerable question", after=end)

        asyncio.run(run())
        assert [path for method, path, _ in gateway.requests if method == "GET" and path.startswith("/api/tasks/")] == [
            "/api/tasks/example-work?quiz_id=q-secret",
        ]
        assert not _decisions(gateway) and not gateway.frames


def test_secret_lookup_does_not_bind_an_unshown_ordinary_form():
    with Gateway() as gateway:
        block = {"quiz_id": "q", "question": "An older ordinary question", "options": ["Choose this"], "state": "open"}
        gateway.tasks["unknown-kind"] = {"task_id": "unknown-kind", "owner_quiz": {"q": block},
                                         "question_rooms": {"q": {"state": "known", "chat_id": 1}}}
        gateway.state.update(current_questions_complete=True, current_questions=[{
            "task_id": "unknown-kind", "quiz_id": "q", "chat_id": 1, "native": True, "quiz_state": "open",
        }])
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "answered_index": 0})

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                main = await shown(" · Main.")
                send("/secret\r")
                not_secret = await shown("This question is not a protected form.", after=main)
                send("/answer 1\r")
                await shown("Option number or your own words", after=not_secret)
                assert not _decisions(gateway)
                send("1\r")
                await shown("Answer recorded: Choose this", after=not_secret)

        asyncio.run(run())
    [body] = _decisions(gateway)
    assert body["decision_id"] == "quiz:unknown-kind:q" and body["option_index"] == 0 and not gateway.frames


@pytest.mark.parametrize("transition", ["unknown", "delivered", "forgotten"])
def test_answer_replay_and_addressless_update_render_delivery_without_a_second_press(transition):
    gateway = Gateway()
    contact, _ = _mirror(gateway, "asker", "alpha", 53)
    key = "asker", "q-table"
    pending = {"kind": "answer", "state": "owed", "reason_code": "mailbox_write_failed"}
    missing = [{"name": "notes.pdf", "unavailable": "missing"}, {"name": "map.png", "unavailable": "download_failed"}]
    card = {**contact, "quiz_state": "answered", "comment": "Keep my words", "question_delivery": pending,
            "attachments": missing}
    session = _ready_session()
    view, session.state = session.view, gateway.state
    session.apply_history(view, {"messages": [card]}, newest=True)
    replay = session.term.text()
    assert ("Answer recorded: Keep my words\nAnswer file: notes.pdf — not received: missing\n"
            "Answer file: map.png — not received: the download failed\n"
            "Answer delivery remains pending: the task's mailbox could not be written.") in replay
    view.answers[key] = cli_questions.PendingAnswer(view.questions[key], {"request_id": "request-held"})
    latest = {"kind": "answer", "state": "delivered"} if transition == "delivered" else {"kind": "answer", "state": "owed",
        "reason_code": "awaiting_recipient_read" if transition == "forgotten" else "late_answer_delivery_unknown"}
    frame = {"type": "quiz_state", "task_id": key[0], "quiz_id": key[1], "state": "answered"}
    read_order = session.next_observation()
    omitted = {k: v for k, v in card.items() if k != "question_delivery"}
    session.receive({**frame, "question_delivery": latest})
    assert "Recorded answer: Keep my words" in session.term.text()
    assert {"delivered": "Delivery confirmed.", "unknown": "Delivery to the original room is unknown.",
            "forgotten": "Waiting for the task to read the answer."}[transition] in session.term.text()
    assert not view.answers
    before = session.term.say.call_count
    # A stale projection and a duplicate lifecycle frame must not reenable the old retry or reannounce an outcome.
    session.receive({**frame, "question_delivery": latest})
    session.receive(frame)  # An omission on a partial frame says nothing.
    session.apply_history(view, {"messages": [card, omitted]}, newest=False, read_order=read_order)
    assert session.term.say.call_count == before and view.questions[key]["question_delivery"] == latest
    if transition == "forgotten":
        session.apply_history(view, {"messages": [omitted]}, newest=False)
        assert "question_delivery" not in view.questions[key]


def test_an_explicit_retry_reads_an_unknown_late_answer_without_resending():
    gateway = Gateway()
    _mirror(gateway, "asker", "alpha", 53, state="expired_terminal")
    key = "asker", "q-table"
    body = {"decision_id": "quiz:asker:q-table", "request_id": "first", "option_index": 0}
    session = _ready_session()
    view = session.view
    session.read_state = AsyncMock(return_value={"current_questions_complete": True, "current_questions": []})
    session.apply_history(view, {"messages": gateway.history[1]}, newest=True)
    view.answers[key] = cli_questions.PendingAnswer(view.questions[key], body)
    # A real task-detail read gets raw delivery (not the projection the WS/POST/pointer supplies).
    detail = gateway.tasks[key[0]]
    detail["owner_quiz"][key[1]].update(state="answered", request_id=body["request_id"], answered_index=0,
        delivery={"kind": "answer", "state": "owed", "reason_code": "late_answer_delivery_unknown", "route": "fresh_head", "attempts": 2})
    session.gateway.call = AsyncMock(return_value=detail)
    asyncio.run(cli_questions.answer(session, "", None, None, "do-not-send"))
    session.gateway.call.assert_awaited_once_with("GET", "/api/tasks/asker?quiz_id=q-table")
    session.term.ask.assert_not_awaited()
    assert "Answer recorded: Local\nDelivery to the original room is unknown. Do not resend." in session.term.text()
    assert "Remove from pending" in session.term.text() and not view.answers
