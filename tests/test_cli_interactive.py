"""Acceptance tests of a real CLI in a PTY, against the ordinary gateway wire."""
from __future__ import annotations

import os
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
    assert "Work goes on." in tty.text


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


def test_terminal_retries_unsaved_chat_only_on_explicit_request_with_original_id(tmp_path):
    with Gateway() as gateway, Pty(tmp_path, gateway.url) as tty:
        _main(tty)
        gateway.keep = False
        tty.send("Needs explicit resend\r")
        sent = gateway.wait_for(lambda: _chat(gateway))[0]
        gateway.drop()
        reconnected = tty.expect(r"Reconnected to .*Main\.")
        offset = tty.expect(r"›", after=reconnected)
        assert _chat(gateway) == [sent]
        assert "Send not confirmed as saved. Check /again; nothing was resent." in tty.text
        tty.send("/again\r")
        tty.expect(r"Resend one unconfirmed message", after=offset)
        tty.expect(r"Choose 1[–-]1", after=offset)
        gateway.keep = True
        tty.send("1\r")
        gateway.wait_for(lambda: len(_chat(gateway)) == 2)
        cmid = sent["client_message_id"]
        gateway.wait_for(lambda: any(row.get("client_message_id") == cmid for row in gateway.history[1]))
        gateway.push(gateway.live(gateway.row(1, "Resend checkpoint")))
        checkpoint = tty.expect(r"Ouroboros: Resend checkpoint", after=offset)
        tty.send("/again\r")
        tty.expect(r"No unconfirmed send", after=checkpoint)
        _leave(tty)
        assert _chat(gateway) == [sent, sent]
        assert tty.text.count("You: Needs explicit resend") == 1


def _work(name, room, task, *controls):
    return {"work_id": task, "name": name, "room": str(room), "episode": {"task_id": task, "live": True},
            "live": True, "controls": list(controls)}


def test_terminal_switches_rooms_uploads_bytes_and_replies_to_current_work(tmp_path):
    project = {"id": "notebook", "name": "Notebook", "chat_id": 53, "working_dir": "/synthetic/notebook",
               "lifecycle": "active"}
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


def _quiz(gateway, task, quiz_id, question, *, secret=False, publish=False):
    block = {"quiz_id": quiz_id, "question": question, "options": [] if secret else ["Use two columns", "Use three"],
             "state": "open"}
    if secret:
        block["secret_request"] = {"plugin_name": "Example integration", "fields": [{"id": "token", "setting_key": "EXAMPLE_TOKEN"}]}
    gateway.tasks[task] = {"task_id": task, "question_rooms": {quiz_id: {"state": "known", "chat_id": 1}},
                           "owner_quiz": {quiz_id: block}}
    if publish:
        gateway.push({"type": "quiz", "chat_id": 1, "task_id": task, **block})
    else:
        gateway.row(1, question, task_id=task, msg_type="quiz", system_type="quiz",
                    quiz={key: value for key, value in block.items() if key != "question"})
    return block


def test_terminal_answer_retries_the_original_decision_and_reports_recorded_winner(tmp_path):
    with Gateway() as gateway:
        old = _quiz(gateway, "answer-task", "quiz-a", "Which table layout?")
        owed = {"kind": "answer", "state": "owed", "reason_code": "mailbox_write_failed"}
        words = "Use one long column"

        def reply(body):
            if body["decision_id"] == "quiz:answer-task:quiz-a" and not old.get("request_id"):
                old.update(state="answered", request_id=body["request_id"], comment=words, delivery=owed)
                # The producer broadcasts the accepted winner before returning its delivery error.
                gateway.loop.create_task(gateway._broadcast({"type": "quiz_state", "task_id": "answer-task",
                    "quiz_id": "quiz-a", "state": "answered", "question_delivery": owed, "comment": words}))
                return 503, {"state": "answered", "reason_code": "mailbox_write_failed",
                             "question_delivery": owed, "comment": words, "error": "Delivery remains pending."}
            if body.get("request_id") == old.get("request_id"):
                return 200, {"ok": True, "state": "answered", "duplicate": True, "comment": words,
                             "question_delivery": {"kind": "answer", "state": "delivered"}}
            return 200, {"ok": True, "state": "answered", "answered_index": 0}

        gateway.replies["POST", "/api/decisions"] = reply
        with Pty(tmp_path, gateway.url) as tty:
            _main(tty)
            tty.send(f"/answer {words}\r")
            offset = tty.expect(r"delivery remains pending")
            assert len(_posts(gateway)) == 1
            _quiz(gateway, "new-task", "quiz-b", "Which title?", publish=True)
            gateway.state.update(current_questions_complete=True, current_questions=[{
                "task_id": "new-task", "quiz_id": "quiz-b", "chat_id": 1, "native": True, "quiz_state": "open",
            }])
            tty.expect(r"Which title\?", after=offset)
            tty.send("/answer 1\r")
            tty.expect(r"1\. .*Which title\?", after=offset)
            tty.expect(r"2\. Retry answer.*Which table layout\?", after=offset)
            menu = tty.expect(r"Esc goes back", after=offset)
            assert len(_posts(gateway)) == 1  # neither the old debt nor a new press is selected for us
            tty.send("2\r")
            tty.expect(r"Retry this exact answer", after=menu)
            assert words in tty.text[menu:]
            tty.send("y\r")
            tty.expect(r"Answer recorded[^\n]*Use one long column", after=offset)
            tty.expect(r"› /answer 1", after=offset)  # the number was neither sent nor applied to the retry
            tty.send("\x03")
            _leave(tty)
        first, second = _posts(gateway)
        assert first == second
        assert first[0] == "/api/decisions"
        assert first[1]["decision_id"] == "quiz:answer-task:quiz-a"
        assert first[1]["comment"] == "Use one long column" and first[1]["request_id"]
        assert gateway.frames == []


def test_terminal_competing_answer_does_not_claim_our_choice_won(tmp_path):
    with Gateway() as gateway:
        _quiz(gateway, "competing-task", "quiz-b", "Which table layout?")
        gateway.replies["POST", "/api/decisions"] = (409, {"ok": False, "state": "answered", "answered_index": 1,
                                                              "comment": "Answer from another client"})
        with Pty(tmp_path, gateway.url) as tty:
            _main(tty)
            tty.send("/answer 1\r")
            tty.expect(r"Already answered: Use three.*Answer from another client")
            tty.send("\x03")
            _leave(tty)
        assert len(_posts(gateway)) == 1 and _posts(gateway)[0][1]["option_index"] == 0
        assert "Answer recorded" not in tty.text


def test_terminal_answer_same_number_for_new_question_does_not_replay_old_question(tmp_path):
    with Gateway() as gateway:
        old = _quiz(gateway, "old-task", "old-quiz", "Old question")
        def reply(body):
            if body["decision_id"] == "quiz:new-task:new-quiz":
                return 200, {"ok": True, "state": "answered", "answered_index": 0}
            if old["state"] == "closed":
                return 409, {"ok": False, "state": "closed"}
            return 503, {"error": "Save could not be confirmed", "reason_code": "quiz_answer_unconfirmed"}

        gateway.replies["POST", "/api/decisions"] = reply
        with Pty(tmp_path, gateway.url) as tty:
            _main(tty)
            tty.send("/answer 1\r")
            tty.expect(r"Answer not confirmed")
            old["state"] = "closed"
            gateway.push({"type": "quiz_state", "task_id": "old-task", "quiz_id": "old-quiz", "state": "closed"})
            tty.expect(r"Question closed: Old question")
            _quiz(gateway, "new-task", "new-quiz", "New question", publish=True)
            tty.expect(r"New question")
            tty.send("/answer 1\r")
            gateway.wait_for(lambda: len(_posts(gateway)) == 2)
            _leave(tty)
        first, second = [body for _, body in _posts(gateway)]
        assert first["decision_id"] == "quiz:old-task:old-quiz"
        assert second["decision_id"] == "quiz:new-task:new-quiz"
        assert second["option_index"] == 0 and second["request_id"] != first["request_id"]


def test_terminal_handles_control_text_and_points_secrets_to_protected_form(tmp_path):
    with Gateway() as gateway:
        gateway.row(1, "Literal\x1b[2Jend\x1b]52;c;dGVzdA==\x07\u202e .")
        _quiz(gateway, "secret-task", "secret-quiz", "Secret needed", secret=True)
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


def test_terminal_rechecks_and_applies_only_server_offered_control(tmp_path):
    stop = {"action": "stop", "target": "worker", "scope": "single"}
    with Gateway() as gateway:
        selected = _work("Writing", 1, "episode", stop)
        gateway.state["works"] = [selected, _work("Hidden elsewhere", 39, "other", stop)]
        gateway.replies["POST", "/api/tasks/worker/cancel"] = (202, {"ok": True, "cancel_state": "pending"})
        with Pty(tmp_path, gateway.url) as tty:
            _main(tty)
            tty.send("/actions\r")
            options = tty.expect(r"Stop: Writing")
            first_menu = tty.expect(r"Esc goes back", after=options)
            tty.send("1\r")
            prompt = tty.expect(r"Writing\? \[y/N\]", after=first_menu)
            gateway.state["works"] = [{**selected, "controls": [{**stop, "target": "replacement"}]}]
            tty.send("y\r")
            stale = tty.expect(r"no longer confirmed", after=prompt)
            assert _posts(gateway) == []

            gateway.state["works"] = [selected]
            tty.send("/actions\r")
            second_menu = tty.expect(r"Choose 1[–-]\d+", after=stale)
            tty.send("1\r")
            tty.expect(r"Writing\? \[y/N\]", after=second_menu)
            tty.send("y\r")
            tty.expect(r"still stopping", after=second_menu)
            _leave(tty)
        assert "Hidden elsewhere" not in tty.text
        [(path, body)] = _posts(gateway)
        assert path == "/api/tasks/worker/cancel" and body["cascade"] is False and body["stop_action_id"]


@pytest.mark.parametrize("during", ["selection", "history-read"])
def test_terminal_panic_does_not_wait_for_room_selection_or_history(tmp_path, during):
    with Gateway() as gateway, Pty(tmp_path, gateway.url) as tty:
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
        if tty.proc.poll() is None:
            tty.send("/panic\r/exit\r")
        assert tty.wait() == 0
        assert len(gateway.frames) == 1 and _posts(gateway) == []
        assert not gateway.history_release.is_set()


def test_terminal_does_not_resend_panic_or_confirm_a_legacy_receipt(tmp_path):
    with Gateway() as gateway, Pty(tmp_path, gateway.url) as tty:
        gateway.panic_receipt = {"type": "panic_accepted"}
        _main(tty)
        tty.send("/panic\r")
        tty.expect(r"Panic was not confirmed")
        tty.send("/panic\r/exit\r")
        assert tty.wait() == 0
        assert [(f["type"], f.get("cmd")) for f in gateway.frames] == [("command", "/panic")]
        assert "Panic accepted" not in tty.text and _posts(gateway) == []
