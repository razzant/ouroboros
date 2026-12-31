"""Acceptance tests of a real CLI in a PTY, against the ordinary gateway wire."""
from __future__ import annotations

import os
import re
from urllib.parse import parse_qs, urlsplit

import pytest

from tests._terminal_gateway import Gateway, Pty

pytestmark = pytest.mark.skipif(not hasattr(os, "openpty"), reason="requires a POSIX pseudo-terminal")


def _main(tty):
    tty.expect(r"Choose 1-2")
    tty.send("1\r")
    connected = tty.expect(r"Connected to .*Main\.")
    return tty.expect(r"›", after=connected)


def _leave(tty):
    tty.send("/exit\r")
    assert tty.wait() == 0
    assert "Left the terminal." in tty.text


def _chat(gateway):
    return [frame for frame in gateway.frames if frame["type"] == "chat"]


def _posts(gateway):
    return [(path, body) for method, path, body in gateway.requests if method == "POST"]


@pytest.mark.parametrize(("cols", "bare"), [(100, True), (48, False)], ids=["bare-wide", "explicit-narrow"])
def test_terminal_edits_while_output_arrives_and_bracketed_paste_waits_for_enter(tmp_path, cols, bare):
    with Gateway() as gateway, Pty(tmp_path, gateway.url, cols=cols, bare=bare) as tty:
        _main(tty)
        assert gateway.frames == []  # picker input was not sent as chat
        tty.send("Start a small note\r")
        tty.expect(r"You: Start a small note")
        gateway.wait_for(lambda: _chat(gateway))

        tty.send("Keep the ")
        after = tty.expect(r"Keep the")  # the draft is visible before the asynchronous output
        row = gateway.row(1, "Drafting the note.")
        gateway.push(gateway.live(row))
        tty.expect(r"Ouroboros: Drafting the note\.", after=after)
        tty.send("short title\r")
        gateway.wait_for(lambda: len(_chat(gateway)) == 2)

        tty.send("\x1b[200~first line\nsecond line\x1b[201~")
        tty.expect(r"second line")
        assert [frame["content"] for frame in _chat(gateway)] == ["Start a small note", "Keep the short title"]
        tty.send("\r")
        gateway.wait_for(lambda: len(_chat(gateway)) == 3)
        _leave(tty)
        assert [(row["content"], row["chat_id"]) for row in _chat(gateway)] == [
            ("Start a small note", 1), ("Keep the short title", 1), ("first line\nsecond line", 1),
        ]
        assert all(row.get("profile_scope") == gateway.profile for row in _chat(gateway))
        assert _posts(gateway) == []  # leaving the client is not a server control


def test_escape_restores_the_multiline_draft_and_caret(tmp_path):
    with Gateway() as gateway, Pty(tmp_path, gateway.url, cols=44) as tty:
        _main(tty)
        tty.send("one\x1b\rtwo\nthree\\\rlast line")
        draft = tty.expect("last line")
        tty.send("\x1b[D\x1b")  # left arrow, then open Actions without submitting the multiline draft
        menu = tty.expect(r"Esc goes back", after=draft)
        assert gateway.frames == []

        tty.send("\x1b")
        # Type at the restored editor; process scheduling on a busy host is not part of the contract.
        tty.expect("last line", after=menu)
        tty.send("!\r")
        gateway.wait_for(lambda: _chat(gateway))
        _leave(tty)

    [sent] = _chat(gateway)
    assert sent["content"] == "one\ntwo\nthree\nlast lin!e"
    assert (sent["chat_id"], _posts(gateway)) == (1, [])


def test_terminal_reconnect_reads_saved_gap_without_repeating_messages_or_sends(tmp_path):
    with Gateway() as gateway:
        gateway.echo = False
        gateway.older[1] = [[gateway.row(1, "Older saved note", store=False)]]
        current = gateway.row(1, "Recent note")
        with Pty(tmp_path, gateway.url) as tty:
            _main(tty)
            assert "Ouroboros: Recent note" in tty.text
            tty.send("/history\r")
            tty.expect(r"Ouroboros: Older saved note")
            tty.send("Save with no echo\r")
            sent = gateway.wait_for(lambda: _chat(gateway))[0]
            gateway.wait_for(lambda: any(row.get("client_message_id") == sent["client_message_id"]
                                         for row in gateway.history[1]))
            gateway.push(gateway.live(current))  # exact live/history twin
            missed = gateway.row(1, "Arrived out of view")
            gateway.drop()  # only the history reader can see the missed row
            reconnected = tty.expect(r"Reconnected to .*Main\.")
            connected = tty.expect(r"›", after=reconnected)
            assert "Ouroboros: Arrived out of view" in tty.text
            gateway.push(gateway.live(missed))

            tty.send("/again\r")
            tty.expect(r"No unconfirmed send", after=connected)
            _leave(tty)
            assert [row["content"] for row in _chat(gateway)] == ["Save with no echo"]
            assert [tty.text.count(f"Ouroboros: {words}") for words in (
                "Recent note", "Older saved note", "Arrived out of view",
            )] == [1, 1, 1]
            history_queries = [parse_qs(urlsplit(path).query) for method, path, _ in gateway.requests
                               if method == "GET" and path.startswith("/api/chat/history?")]
            assert any(query.get("mode") == ["after"] and query.get("chat_id") == ["1"]
                       for query in history_queries)


def _work(name, room, task, *controls):
    return {"work_id": task, "name": name, "room": str(room), "episode": {"task_id": task, "live": True},
            "live": True, "controls": list(controls)}


def test_terminal_switches_rooms_uploads_bytes_and_replies_to_current_work(tmp_path):
    project = {"id": "notebook", "name": "Notebook", "chat_id": 53, "working_dir": "/synthetic/notebook",
               "lifecycle": "active", "routing_generation": 7}
    with Gateway() as gateway:
        gateway.projects.append(project)
        gateway.row(1, "Main opening")
        gateway.row(53, "Project opening")
        gateway.state["works"] = [_work("Main analysis", 1, "maintask"),
                                  _work("Other project work", 53, "other-task"),
                                  _work("Notebook analysis", 53, "projecttask")]
        payload = b"A synthetic attachment\x00\xff\n"
        (tmp_path / "notes for work.txt").write_bytes(payload)
        with Pty(tmp_path, gateway.url) as tty:
            _main(tty)
            assert "Ouroboros: Main opening" in tty.text
            assert "Project opening" not in tty.text
            tty.send("/room\r")
            tty.expect(r"Talk where\?")
            tty.expect(r"Choose 1-2", after=tty.text.index("Talk where?"))
            tty.send("2\r")
            tty.expect(r"Project number, name or id")
            tty.send("1\r")
            connected = tty.expect(r"Connected to .*Project Notebook\.")
            tty.expect(r"›", after=connected)
            assert _posts(gateway) == [("/api/projects/page", {"mode": "cli", "limit": 30})]
            assert not any(path == "/api/projects?all=1" for _, path, _ in gateway.requests)
            assert "Ouroboros: Project opening" in tty.text
            assert "/synthetic/notebook" in tty.text
            gateway.push(gateway.live(gateway.row(1, "Main-only new arrival")))
            tty.send('/attach "notes for work.txt"\r')
            tty.expect(r"notes for work\.txt is attached")
            assert gateway.uploads == [{"name": "notes for work.txt", "data": payload, "mime": "text/plain"}]
            assert _chat(gateway) == []  # upload alone is not a send
            tty.send("/reply\r")
            options = tty.expect(r"2\. Notebook analysis")
            menu = tty.expect(r"Esc goes back", after=options)
            tty.send("2\r")
            tty.expect(r"Your next message replies to Notebook analysis", after=menu)
            tty.send("Check the attached note\r")
            sent = gateway.wait_for(lambda: _chat(gateway))[0]
            assert (sent["chat_id"], sent["project_id"], sent["reply_to"]) == (53, "notebook", "task:projecttask")
            assert sent["attachments"] == [{"filename": "saved-upload.txt", "display_name": "notes for work.txt",
                                             "mime": "text/plain"}]
            assert "Main-only new arrival" not in tty.text
            tty.send("One more thing\r")
            gateway.wait_for(lambda: len(_chat(gateway)) == 2)
            _leave(tty)
            assert "reply_to" not in _chat(gateway)[1] and "attachments" not in _chat(gateway)[1]
            assert "Main-only new arrival" not in tty.text and "1. Main analysis" not in tty.text


def test_terminal_handles_control_text_and_points_secrets_to_protected_form(tmp_path):
    with Gateway() as gateway:
        gateway.row(1, "Literal\x1b[2Jend\x1b]52;c;dGVzdA==\x07\u202e .")
        gateway.quiz("secret-task", "secret-quiz", "Secret needed", secret=True)
        with Pty(tmp_path, gateway.url) as tty:
            _main(tty)
            assert "Literal\\x1b[2Jend" in tty.text and b"\x1b]52;c;dGVzdA==\x07" not in tty.raw
            assert b"\xe2\x80\xae" not in tty.raw
            tty.expect(r"Example integration requested a secret")
            tty.send("/answer dummy-secret-value\r")
            offset = tty.expect(r"No answerable question")
            tty.send("/secret\r")
            tty.expect(r"protected form", after=offset)
            _leave(tty)
        assert gateway.frames == [] and _posts(gateway) == []


def test_plain_terminal_redisplays_the_current_draft_after_a_live_message(tmp_path):
    with Gateway() as gateway, Pty(tmp_path, gateway.url, plain_term="dumb", bare=True) as tty:
        _main(tty)
        tty.send("Discard me")
        tty.expect("Discard me")
        tty.send("\x03first\nseconD\x7fd")
        draft = tty.expect("first\nsecond")
        gateway.push(gateway.live(gateway.row(1, "An update.")))
        update = tty.expect(r"\nOuroboros: An update\.\n", after=draft)
        tty.expect("› first\nsecond", after=update)
        assert gateway.frames == []  # Neither Ctrl+C nor the line feed submits.
        tty.send("\x1b[D")
        edited = tty.expect(r"› first\nsecond \[cursor after 11 characters\]", after=update)
        tty.send("!\r")
        tty.expect("› first\nsecon!d\n", after=edited)  # No caret hint in the submitted line.
        gateway.wait_for(lambda: _chat(gateway))
        _leave(tty)
        assert [(f["content"], f["chat_id"]) for f in gateway.frames] == [("first\nsecon!d", 1)]
        assert b"\x1b" not in tty.raw and not _posts(gateway)


@pytest.mark.parametrize(("during", "term"), [
    ("selection", None), ("history-read", None), ("history-read", "UnKnOwN"),
], ids=["selection", "history-read", "history-read-minimal"])
def test_terminal_panic_does_not_wait_for_room_selection_or_history(tmp_path, during, term):
    with Gateway() as gateway, Pty(tmp_path, gateway.url, plain_term=term) as tty:
        gateway.history_release.clear()
        tty.expect(r"Choose 1-2")
        gateway.wait_for(lambda: gateway.connects == 1)
        if during == "history-read":
            tty.send("1\r")
            gateway.wait_for(lambda: any(path.startswith("/api/chat/history?") for _, path, _ in gateway.requests))
        tty.send("/panic\r")
        # If the client refuses, expose its actual reason immediately rather than wait on a missing frame.
        tty.expect(r"Panic (accepted|was not confirmed)")
        assert [frame.get("cmd") for frame in gateway.frames] == ["/panic"]
        assert gateway.frames[0]["type"] == "command"
        assert "Panic accepted" in tty.text and "shutdown is not yet confirmed" in tty.text
        if term:
            # Simple output echoes the typed second command once, before its synchronous notice.
            tty.send("/panic\r")
            again = tty.expect(r"› /panic\nPanic was already attempted in this session\.")
            assert tty.text[tty.text.index("shutdown is not yet confirmed."):again].count("/panic") == 1
            assert b"\x1b" not in tty.raw
        if tty.proc.poll() is None:
            tty.send("/exit\r" if term else "/panic\r/exit\r")
        assert tty.wait() == 0
        assert len(gateway.frames) == 1 and _posts(gateway) == []
        assert not gateway.history_release.is_set()


_ACTIONS = "Actions\n  1. Switch rooms\n  2. Find a protected form\n  3. Panic: stop everything now\n  4. Leave the terminal\n"
_FIRST_FORM = "Which table layout?\n  1. Use two columns\n  2. Use three\n"


@pytest.mark.parametrize(("term", "bare"), [("dumb", True), (None, False)], ids=["simple-terminal", "full-terminal"])
def test_terminal_shows_the_open_choice_again_above_a_later_question(tmp_path, term, bare):
    with Gateway() as gateway:
        with Pty(tmp_path, gateway.url, plain_term=term, bare=bare) as tty:
            start = _main(tty)
            tty.send("/actions\r")
            choice = tty.expect(r"Choose 1–4 \(Esc goes back\):", after=start)
            other = gateway.quiz("late-task", "late-quiz", "Which color?")
            other["options"] = ["Yellow", "Blue", "Red", "Green"]
            gateway.push(dict(type="quiz", chat_id=1, task_id="late-task", **other))
            asked = tty.expect(r"Which color\?\n  1\. Yellow\n  2\. Blue\n  3\. Red\n  4\. Green", after=choice)
            # The foreign options end; the choice the owner already had returns whole, in its own order, over the input.
            again = tty.expect(re.escape(_ACTIONS) + r"(?s:.*?)Choose 1–4 \(Esc goes back\):", after=asked)
            tty.send("2\r")
            tty.expect(r"No open secret request is confirmed in this room\.", after=again)
            _leave(tty)
        assert not gateway.frames and not _posts(gateway)


@pytest.mark.parametrize("term", ["UnKnOwN", None],
                         ids=["simple-terminal-explicit-entry", "full-terminal"])
def test_terminal_shows_the_question_being_answered_again_above_a_later_question(tmp_path, term):
    with Gateway() as gateway:
        gateway.quiz("first-task", "first-quiz", "Which table layout?")
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "answered_index": 1})
        with Pty(tmp_path, gateway.url, plain_term=term) as tty:
            start = _main(tty)
            tty.send("/answer\r")
            form = tty.expect(r"Option number or your own words:", after=start)
            gateway.quiz("second-task", "second-quiz", "Which title?", publish=True)
            asked = tty.expect(r"Which title\?\n  1\. Use two columns\n  2\. Use three", after=form)
            again = tty.expect(re.escape(_FIRST_FORM) + r"(?s:.*?)Option number or your own words:", after=asked)
            tty.send("2\r")
            tty.expect(r"Answer recorded: Use three", after=again)
            _leave(tty)
        [(path, body)] = _posts(gateway)
        assert (path, body["decision_id"], body["option_index"]) == (
            "/api/decisions", "quiz:first-task:first-quiz", 1)  # the second question stays unanswered
        assert gateway.frames == []  # Neither /answer nor the digit went to ordinary chat.


@pytest.mark.parametrize("batched", [True, False], ids=["same-input-batch", "after-composer-redraw"])
def test_closed_answer_form_cannot_bind_the_next_draft_to_a_new_question(tmp_path, batched):
    with Gateway() as gateway, Pty(tmp_path, gateway.url, plain_term="dumb") as tty:
        start = _main(tty)
        tty.send("/answer 1")  # Unbound before the first publication.
        unbound = tty.expect(r"/answer 1", after=start)
        old = gateway.quiz("old-task", "old-quiz", "Which table layout?", publish=True)
        open_card = tty.expect(re.escape(_FIRST_FORM), after=unbound)
        tty.send("\r")
        active = tty.expect(r"Option number or your own words:", after=open_card)
        tty.send("Table draft")
        draft = tty.expect(r"Choice › Table draft", after=active)
        old.update(state="closed", closed_reason="Settled in another window.")
        gateway.push({"type": "quiz_state", "task_id": "old-task", **old})
        second = gateway.quiz("new-task", "new-quiz", "Which heading?")
        second["options"] = ["Heading one", "Heading two"]
        gateway.push({"type": "quiz", "chat_id": 1, "task_id": "new-task", **second})
        arrived = tty.expect(r"Which heading\?\n  1\. Heading one\n  2\. Heading two", after=draft)
        retired = tty.expect(r"This form is no longer current\. Esc goes back\.\nChoice › Table draft", after=arrived)
        replay = tty.text[arrived:retired]
        assert "Question reference: old-task/old-quiz" in replay and "Question closed: Settled in another window." in replay
        assert "Use two columns" not in replay and "Option number or your own words" not in replay
        if batched:
            tty.send("\x03\x03/answer 1")  # Leave the modal, clear the restored composer, start a fresh draft.
        else:
            tty.send("\x03")
            retired = tty.expect(r"\n› /answer 1", after=retired)  # The previous composer draft survived.
            tty.send("\x03/answer 1")
        typed = tty.expect(r"\n› /answer 1", after=retired)
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "answered_index": 1})
        tty.send("\r")
        shown = tty.expect(r"Question reference: new-task/new-quiz\nWhich heading\?\n  1\. Heading one\n  2\. Heading two", after=typed)
        prompt = tty.expect(r"Option number or your own words:", after=shown)
        assert not _posts(gateway)  # The number typed before reopening this form did not press anything.
        tty.send("2\r")
        tty.expect(r"Answer recorded: Heading two", after=prompt)
        tty.send("\x03")  # The unused /answer 1 is still in the ordinary composer.
        _leave(tty)
    [(path, body)] = _posts(gateway)
    assert (path, body["decision_id"], body["option_index"]) == ("/api/decisions", "quiz:new-task:new-quiz", 1)
    assert not gateway.frames


def test_live_delivery_retires_the_active_retry_without_resending(tmp_path):
    with Gateway() as gateway:
        quiz = gateway.quiz("answer-task", "quiz-a", "Which table layout?")
        owed = {"kind": "answer", "state": "owed", "reason_code": "mailbox_write_failed"}
        delivered = {"kind": "answer", "state": "delivered"}
        previous = "Use one long column"

        def record(body):
            quiz.update(state="answered", request_id=body["request_id"], comment=previous, delivery=owed)
            return 503, {"state": "answered", "reason_code": "mailbox_write_failed", "question_delivery": owed,
                         "comment": previous, "error": "Delivery remains pending."}

        gateway.replies["POST", "/api/decisions"] = record
        with Pty(tmp_path, gateway.url, plain_term="dumb") as tty:
            start = _main(tty)
            tty.send(f"/answer {previous}\r")
            pending = tty.expect(r"retry the same request\.", after=start)
            tty.send("/answer\r")
            retry = tty.expect(r"Retry this exact answer\?", after=pending)
            tty.send("y")
            typed = tty.expect(r"Choice › y", after=retry)
            quiz["delivery"] = delivered
            gateway.push({"type": "quiz_state", "task_id": "answer-task", "quiz_id": "quiz-a",
                          "state": "answered", "question_delivery": delivered})
            confirmed = tty.expect(r"Delivery confirmed\.", after=typed)
            refreshed = tty.expect(r"Retry is no longer offered here\. Esc goes back\.\nChoice › y", after=confirmed)
            tape = tty.text[confirmed:refreshed]
            assert "Question reference: answer-task/quiz-a" in tape and f"Previous answer: {previous}" in tape
            assert "remains pending" not in tape and "Retry this exact answer?" not in tape
            tty.send("\r")  # Even an explicit y cannot replay an observed delivered answer.
            tty.expect(r"Nothing was resent\.", after=refreshed)
            _leave(tty)
    [(path, body)] = _posts(gateway)
    assert path == "/api/decisions" and body["decision_id"] == "quiz:answer-task:quiz-a" and body["comment"] == previous
    assert [path for method, path, _ in gateway.requests if method == "GET" and path.startswith("/api/tasks/")] == [
        "/api/tasks/answer-task?quiz_id=quiz-a",
    ] * 2
    assert not gateway.frames
