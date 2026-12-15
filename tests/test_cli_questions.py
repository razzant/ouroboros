"""Terminal decision flows with the gateway's published shapes, on a synthetic loopback."""
from __future__ import annotations

import os
import threading
from unittest.mock import Mock

import pytest

from ouroboros import cli_interactive as cli, cli_questions
from ouroboros.cli_rooms import Room
from ouroboros.project_dialogue import project_question_pointer
from tests._terminal_gateway import Gateway, Pty

pytestmark = pytest.mark.skipif(not hasattr(os, "openpty"), reason="requires a POSIX pseudo-terminal")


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
                tty.expect(r"Answer recorded; forwarded to the original room: Shared", after=read)
                [body] = _decisions(gateway)
                assert body["decision_id"] == "quiz:from-beta:q-table" and body["option_index"] == 1
                assert "chat_id" not in body and "project_id" not in body
            _leave(tty)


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


def test_replayed_settled_secret_cards_have_outcomes_and_no_protected_form_offer(tmp_path):
    with Gateway() as gateway:
        for task, state, event in (("saved", "answered", "secret_replaced"), ("cancelled", "closed", "secret_cancelled")):
            block = {"quiz_id": f"q-{task}", "state": state, "options": [],
                     "secret_request": {"plugin_name": task.capitalize() + " integration",
                                        "fields": [{"id": "token", "setting_key": "EXAMPLE_TOKEN"}]},
                     "secret_outcome": {"event": event, "interrupted_save": state == "closed"}}
            gateway.row(1, "A protected request", task_id=task, msg_type="quiz", system_type="quiz", quiz=block)
            gateway.tasks[task] = {"task_id": task, "owner_quiz": {block["quiz_id"]: block},
                                   "question_rooms": {block["quiz_id"]: {"state": "known", "chat_id": 1}}}
        with Pty(tmp_path, gateway.url) as tty:
            start = _main(tty)
            assert "Secret for Saved integration replaced in Settings." in tty.text
            assert "Secret request for Cancelled integration was closed. An earlier save was not confirmed." in tty.text
            assert "requested a secret" not in tty.text
            tty.send("/secret\r")
            tty.expect(r"No open secret request is confirmed", after=start)
            _leave(tty)
        assert _decisions(gateway) == [] and gateway.frames == []
