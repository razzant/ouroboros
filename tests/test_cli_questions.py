"""Terminal decision flows with the gateway's published shapes, without running a real core."""
from __future__ import annotations

import asyncio
import os
import threading
from unittest.mock import AsyncMock, Mock, patch

import pytest

from ouroboros import cli_interactive as cli, cli_questions
from ouroboros.cli_rooms import Room
from ouroboros.project_dialogue import project_question_pointer
from tests._terminal_gateway import Gateway, Pty
from tests.test_cli_interactive_session import editor

requires_pty = pytest.mark.skipif(not hasattr(os, "openpty"), reason="requires a POSIX pseudo-terminal")


def _main(tty):
    tty.expect(r"Choose 1-2")
    tty.send("1\r")
    welcome = tty.expect(r"Connected to .*Main\.")
    return tty.expect("›", after=welcome)


def _leave(tty):
    tty.send("\x03/exit\r")
    assert tty.wait() == 0


def _decisions(gateway):
    return [body for method, path, body in gateway.requests if (method, path) == ("POST", "/api/decisions")]


class _Transcript:
    # The real presentation methods without an editor, providing no secret or answer input.
    show_question = cli.Terminal.show_question
    show_secret_request = cli.Terminal.show_secret_request

    def __init__(self):
        self.say = Mock()
        self.refresh = Mock()
        self.restore_slot = Mock(return_value=None)
        self.ask = AsyncMock()

    def text(self):
        return "\n".join(args[0] for args, _ in self.say.call_args_list)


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


@pytest.mark.parametrize("address", [{"chat_id": 53}, {}], ids=["publication-room", "addressless"])
def test_quiz_state_updates_only_the_known_main_mirror(address):
    gateway = Gateway()
    pointer, _ = _mirror(gateway, "from-alpha", "alpha", 53)
    # Same quiz id, but another task's native card is only known to a different room.
    foreign = {"chat_id": 54, "task_id": "from-beta", "quiz_id": "q-table", "state": "open", "native": True}
    gateway.state.update(current_questions_complete=True, current_questions=[pointer, foreign])
    session = cli.Session(cli.wire.Gateway("http://127.0.0.1:1"), "")
    session.view = view = cli.RoomView(Room())
    session.state, session.ready = gateway.state, True
    session.term, session.refresh_state = Mock(), Mock()
    session.apply_history(view, {"messages": gateway.history[1]}, newest=True)
    session.term.reset_mock()
    key = ("from-alpha", "q-table")
    view.answers[key] = cli_questions.PendingAnswer(view.questions[key], {"request_id": "unknown-press"})

    closure = {"type": "quiz_state", "state": "closed", "quiz_id": "q-table",
               "closed_reason": "Closed without an answer.", "question_delivery": {"state": "delivered"}}
    session.receive({**closure, **address, "task_id": "from-alpha"})
    # No second broadcast, detail read or fresher census needed to hide the stale answer offer.
    assert session.questions(view, gateway.state) == {} and not view.answers
    assert view.questions[key]["project_chat_id"] == 53
    assert view.questions[key]["state"] == "closed"
    assert view.questions[key]["closed_reason"] == closure["closed_reason"]
    session.term.say.assert_called_once_with("Question closed: Project Planning · Which storage?")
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
            start = _main(tty)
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
            _leave(tty)


@requires_pty
def test_failed_question_read_retains_exact_answer_without_overwriting_new_editor_input(tmp_path):
    entered, release = threading.Event(), threading.Event()

    def unavailable(_):
        entered.set()
        assert release.wait(7), "test did not release the detail read"
        return 503, {"error": "Question source temporarily unavailable"}

    with Gateway() as gateway:
        quiz = {"quiz_id": "q-editor", "state": "open", "options": [{"label": "Accept"}]}
        gateway.row(1, "What should be kept?", msg_type="quiz", system_type="quiz", task_id="editor-task", quiz=quiz)
        gateway.replies["GET", "/api/tasks/editor-task"] = unavailable
        with Pty(tmp_path, gateway.url) as tty:
            begun = _main(tty)
            tty.send("/answer Keep the exact paragraph\r")
            try:
                assert entered.wait(5)
                tty.send("A newer composer draft stays here")
                newer = tty.expect("A newer composer draft stays here", after=begun)
            finally:
                release.set()
            held = tty.expect(r"Answer draft kept in Main", after=newer)
            tty.expect(r"› A newer composer draft stays here", after=held)
            assert not _decisions(gateway) and not gateway.frames

            # Finish the unrelated composer input, then use the normal answer door to recover the unsent draft.
            tty.send("\r")
            gateway.wait_for(lambda: gateway.frames)
            tty.send("/answer\r")
            tty.expect(r"2\. Recover unsent draft 1: What should be kept\?", after=held)
            menu = tty.expect(r"Esc goes back", after=held)
            tty.send("2\r")
            tty.expect(r"› /answer Keep the exact paragraph", after=menu)
            assert _decisions(gateway) == []
            assert [frame["content"] for frame in gateway.frames] == ["A newer composer draft stays here"]
            _leave(tty)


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
    session = cli.Session(cli.wire.Gateway("http://127.0.0.1:1"), "")
    session.view = view = cli.RoomView(Room(53, "alpha", "Alpha"))
    session.state, session.ready = gateway.state, True
    session.refresh_state = Mock()
    session.term = _Transcript()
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
        assert path == f"/api/tasks/{key[0]}"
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

    async def read_state():
        return session.state

    session.gateway.call, session.read_state, session.pick = call, read_state, pick
    session.term.ask.return_value = "2"
    keep = Mock(return_value=True)
    answer = cli_questions.answer(session, "1", cli_questions.Draft("/answer 1", ()), keep, "request-1")
    if moved:
        with pytest.raises(cli.wire.WireError, match="no longer confirmed in this room"):
            asyncio.run(answer)
        keep.assert_called_once_with("/answer 1", ())
        assert calls == [("GET", f"/api/tasks/{key[0]}", None)]
        session.term.ask.assert_not_awaited()
        return
    asyncio.run(answer)
    keep.assert_called_once_with("/answer 1", ())
    session.term.ask.assert_awaited_once_with("Option number or your own words: ")
    assert calls == [("GET", f"/api/tasks/{key[0]}", None)] * 2 + [
        ("POST", "/api/decisions", {"decision_id": f"quiz:{key[0]}:{key[1]}", "request_id": "request-1", "option_index": 1}),
    ]

@pytest.mark.parametrize("older", [True, False], ids=["observed-older-card", "identity-only"])
def test_secret_can_find_a_native_form_outside_the_newest_history_page(older):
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
            "/api/tasks/example-work",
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


@pytest.mark.parametrize("transition", ["unknown", "delivered"])
def test_answer_replay_and_addressless_update_render_delivery_without_a_second_press(transition):
    gateway = Gateway()
    contact, _ = _mirror(gateway, "asker", "alpha", 53)
    key = "asker", "q-table"
    pending = {"kind": "answer", "state": "owed", "reason_code": "mailbox_write_failed"}
    missing = [{"name": "notes.pdf", "unavailable": "missing"}, {"name": "map.png", "unavailable": "download_failed"}]
    card = {**contact, "quiz_state": "answered", "comment": "Keep my words", "question_delivery": pending,
            "attachments": missing}
    session = cli.Session(cli.wire.Gateway("http://127.0.0.1:1"), "")
    session.view = view = cli.RoomView(Room())
    session.state, session.ready = gateway.state, True
    session.term, session.refresh_state = _Transcript(), Mock()
    session.apply_history(view, {"messages": [card]}, newest=True)
    replay = session.term.text()
    assert ("Answer recorded: Keep my words\nAnswer file: notes.pdf — not received: missing\n"
            "Answer file: map.png — not received: the download failed\n"
            "Answer delivery remains pending: the task's mailbox could not be written.") in replay
    view.answers[key] = cli_questions.PendingAnswer(view.questions[key], {"request_id": "request-held"})
    latest = {"kind": "answer", "state": "delivered"} if transition == "delivered" else {
        "kind": "answer", "state": "owed", "reason_code": "late_answer_delivery_unknown"}
    session.term.say.reset_mock()
    frame = {"type": "quiz_state", "task_id": key[0], "quiz_id": key[1], "state": "answered"}
    session.receive({**frame, "question_delivery": latest})
    update = session.term.text()
    assert "Recorded answer: Keep my words" in update
    assert ("Delivery confirmed." if transition == "delivered" else "Delivery to the original room is unknown.") in update
    assert not view.answers
    before = session.term.say.call_count
    # A stale projection and a duplicate lifecycle frame must not reenable the old retry or reannounce an outcome.
    session.receive({**frame, "question_delivery": latest})
    session.apply_history(view, {"messages": [card]}, newest=False)
    assert session.term.say.call_count == before and view.questions[key]["question_delivery"] == latest


def test_an_explicit_retry_reads_an_unknown_late_answer_without_resending():
    gateway = Gateway()
    card, home = _mirror(gateway, "asker", "alpha", 53, state="expired_terminal")
    key = "asker", "q-table"
    body = {"decision_id": "quiz:asker:q-table", "request_id": "first", "option_index": 0}
    session = cli.Session(cli.wire.Gateway("http://127.0.0.1:1"), "")
    session.view = view = cli.RoomView(Room())
    session.ready, session.term = True, _Transcript()
    session.read_state = AsyncMock(return_value={"current_questions_complete": True, "current_questions": []})
    session.apply_history(view, {"messages": [card]}, newest=True)
    view.answers[key] = cli_questions.PendingAnswer(view.questions[key], body)
    # A real task-detail read gets raw delivery (not the projection the WS/POST/pointer supplies).
    block = {"quiz_id": key[1], "question": card["question"], "options": card["options"],
             "state": "answered", "request_id": body["request_id"], "answered_index": 0,
             "delivery": {"kind": "answer", "state": "owed", "reason_code": "late_answer_delivery_unknown",
                          "route": "fresh_head", "attempts": 2}}
    session.gateway.call = AsyncMock(return_value={"task_id": key[0], "question_rooms": {key[1]: home},
                                                   "owner_quiz": {key[1]: block}})
    asyncio.run(cli_questions.answer(session, "", None, None, "do-not-send"))
    session.gateway.call.assert_awaited_once_with("GET", "/api/tasks/asker")
    session.term.ask.assert_not_awaited()
    assert "Answer recorded: Local\nDelivery to the original room is unknown. Do not resend." in session.term.text()
    assert "Remove from pending" in session.term.text() and not view.answers
