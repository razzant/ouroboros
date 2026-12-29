"""Session reconciliation against loopback wire facts; no real core or provider."""

import asyncio
import threading
from urllib.parse import parse_qs, urlsplit

import pytest

from ouroboros.cli_interactive import Terminal
from tests._terminal_gateway import Gateway, editor


def _posts(gateway):
    return [(path, body) for method, path, body in gateway.requests if method == "POST"]


@pytest.fixture
def transcript(monkeypatch):
    """Capture both ordinary messages and the choice rows painted beside a prompt."""
    lines = []
    line = Terminal._line

    def capture(term, text, tone):
        lines.append(text)
        return line(term, text, tone)

    monkeypatch.setattr(Terminal, "_line", capture)
    return lines


def test_terminal_retries_unsaved_chat_only_on_explicit_request_with_original_id(transcript):
    with Gateway() as gateway:
        gateway.keep = False

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                send("Needs explicit resend\r")
                [sent] = await asyncio.to_thread(gateway.wait_for, lambda: gateway.frames)
                assert sent["type"] == "chat" and sent["content"] == "Needs explicit resend"
                assert "role" not in sent and "system_type" not in sent
                gateway.drop()
                reconnected = await shown("Reconnected to", after=ready)
                assert gateway.frames == [sent]
                await shown("Send not confirmed as saved. Check /again; nothing was resent.", after=ready)
                send("/again\r")
                prompt = await shown("Resend one unconfirmed message", after=reconnected)
                assert len(gateway.frames) == 1
                gateway.keep = True
                send("1\r")
                await asyncio.to_thread(gateway.wait_for, lambda: len(gateway.frames) == 2)
                cmid = sent["client_message_id"]
                await asyncio.to_thread(gateway.wait_for, lambda: any(row.get("client_message_id") == cmid
                                                                    for row in gateway.history[1]))
                gateway.push(gateway.live(gateway.row(1, "Resend checkpoint")))
                checkpoint = await shown("Ouroboros: Resend checkpoint", after=prompt)
                send("/again\r")
                await shown("No unconfirmed send", after=checkpoint)
                assert gateway.frames == [sent, sent]

        asyncio.run(run())
    assert sum("You: Needs explicit resend" in line for line in transcript) == 1


def test_terminal_rechecks_and_applies_only_server_offered_control(transcript):
    stop = {"action": "stop", "target": "worker", "scope": "single"}
    with Gateway() as gateway:
        selected = {"work_id": "episode", "name": "Writing", "room": "1", "live": True,
                    "episode": {"task_id": "episode", "live": True}, "controls": [stop]}
        other = {**selected, "room": "39", "name": "Hidden elsewhere", "work_id": "other"}
        gateway.state["works"] = [selected, other]
        gateway.replies["POST", "/api/tasks/worker/cancel"] = (202, {"ok": True, "cancel_state": "pending"})

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                send("/actions\r")
                await shown("Stop: Writing", after=ready)
                send("1\r")
                await shown("Writing? [y/N]", after=ready)
                gateway.state["works"] = [{**selected, "controls": [{**stop, "target": "replacement"}]}, other]
                send("y\r")
                stale = await shown("no longer confirmed", after=ready)
                assert _posts(gateway) == []
                gateway.state["works"] = [selected, other]
                send("/actions\r")
                await shown("Stop: Writing", after=stale)
                send("1\r")
                await shown("Writing? [y/N]", after=stale)
                send("y\r")
                await shown("still stopping", after=stale)

        asyncio.run(run())
    assert any(". Stop: Writing" in line for line in transcript)  # the menu row itself reached the transcript
    assert not any("Hidden elsewhere" in line for line in transcript)
    [(path, body)] = _posts(gateway)
    assert path == "/api/tasks/worker/cancel" and body["cascade"] is False and body["stop_action_id"]


def test_terminal_does_not_resend_panic_or_confirm_a_legacy_receipt(transcript):
    with Gateway() as gateway:
        gateway.panic_receipt = {"type": "panic_accepted"}

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                send("/panic\r")
                first = await shown("Panic was not confirmed", after=ready)
                send("/panic\r")
                await shown("Panic was already attempted", after=first)

        asyncio.run(run())
    assert [(f["type"], f.get("cmd")) for f in gateway.frames] == [("command", "/panic")]
    assert _posts(gateway) == [] and not any("Panic accepted" in line for line in transcript)


def test_draft_typed_during_health_read_survives_the_first_room_choice():
    release = threading.Event()

    def health(_body):
        assert release.wait(8), "test never released the initial read"
        return 200, {"status": "ok", "abi_version": "fixture", "boot": {"phase": "ready"}}

    with Gateway() as gateway:
        gateway.replies["GET", "/api/health"] = health

        async def run():
            try:
                async with editor(gateway, opening="›") as (send, shown):
                    send("Words typed while connecting")
                    await shown("Words typed while connecting")
                    assert gateway.frames == [] and gateway.connects == 0
                    release.set()
                    await shown("Open another Project")
                    send("\x1b")  # back out of the first picker without abandoning the draft or the terminal
                    await shown("Draft kept.")
                    send("\x1b")
                    await shown("Switch rooms")
                    send("1\r")
                    await shown("Open another Project", 2)
                    send("1\r")
                    await shown(" · Main.")
                    assert gateway.frames == []
                    send("\r")
                    await shown("You: Words typed while connecting")
                    await asyncio.to_thread(gateway.wait_for, lambda: gateway.frames)
            finally:
                release.set()

        asyncio.run(run())

    [frame] = gateway.frames
    assert (frame["type"], frame["chat_id"], frame["content"]) == ("chat", 1, "Words typed while connecting")


def test_terminal_does_not_apply_a_number_to_a_new_unshown_question():
    with Gateway() as gateway:
        old = {"quiz_id": "old", "question": "Old form", "options": ["Old option"], "state": "open"}
        gateway.row(1, "Old form", task_id="previous", msg_type="quiz", quiz=old)
        new = {"quiz_id": "now", "question": "New form", "options": ["New option"], "state": "open"}
        gateway.tasks["current"] = {"task_id": "current", "question_rooms": {
            "now": {"state": "known", "chat_id": 1, "project_id": ""}}, "owner_quiz": {"now": new}}
        gateway.state.update(current_questions_complete=True, current_questions=[{
            "task_id": "current", "quiz_id": "now", "chat_id": 1, "native": True, "quiz_state": "open",
        }])
        gateway.replies["POST", "/api/decisions"] = (200, {
            "ok": True, "state": "answered", "decision_id": "quiz:current:now", "answered_index": 0,
        })

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                await shown("Old option")
                await shown(" · Main.")
                send("/answer 1\r")
                await shown("New option")
                await shown("Choose an answer below")
                assert all(method != "POST" for method, _, _ in gateway.requests)
                send("1\r")
                await shown("Answer recorded: New option")

        asyncio.run(run())
    [(path, body)] = [(path, body) for method, path, body in gateway.requests if method == "POST"]
    assert (path, body["decision_id"], body["option_index"]) == ("/api/decisions", "quiz:current:now", 0)


@pytest.mark.parametrize("borrow_editor", [False, True], ids=["while-typing", "while-in-actions"])
def test_terminal_requires_a_new_choice_when_the_question_changes_while_typing(borrow_editor):
    with Gateway() as gateway:
        old = {"quiz_id": "a", "question": "First question", "options": ["First option"], "state": "open"}
        new = {"quiz_id": "b", "question": "Replacement question", "options": ["New option"], "state": "open"}
        gateway.row(1, old["question"], task_id="first", msg_type="quiz", quiz=old)
        gateway.tasks["second"] = {"task_id": "second", "question_rooms": {"b": {"state": "known", "chat_id": 1}},
                                   "owner_quiz": {"b": new}}
        gateway.replies["POST", "/api/decisions"] = (200, {"ok": True, "state": "answered", "answered_index": 0})

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                await shown(" · Main.")
                send("/answer 1")
                await shown("/answer 1")
                if borrow_editor:
                    send("\x1b")
                    await shown("Esc goes back")
                gateway.push({"type": "quiz_state", "task_id": "first", "quiz_id": "a", "state": "closed"})
                await shown("Question closed: First question")
                gateway.push({"type": "quiz", "chat_id": 1, "task_id": "second", **new})
                shown_new = await shown("New option")
                if borrow_editor:
                    send("\x03")  # return to the same draft and its original question, not to a new choice
                    await shown("› /answer 1", after=shown_new)
                send("\r")
                await shown("Option number or your own words")
                assert not any(method == "POST" for method, _, _ in gateway.requests)
                send("1\r")
                await shown("Answer recorded: New option")

        asyncio.run(run())
    [body] = [body for method, _, body in gateway.requests if method == "POST"]
    assert (body["decision_id"], body["option_index"]) == ("quiz:second:b", 0)


@pytest.mark.parametrize("gap", [False, True], ids=["unconfirmed", "unconfirmed-with-stream-gap"])
def test_terminal_can_page_older_and_find_a_missing_receipt_during_live_catchup(gap, transcript):
    with Gateway() as gateway:
        gateway.row(1, "Newest saved note")
        gateway.history_limits = ["chat_projection_failed"] if gap else []
        gateway.keep = False

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                await shown(" · Main.")
                send("Save after the live echo was lost\r")
                [frame] = await asyncio.to_thread(gateway.wait_for, lambda: gateway.frames)
                # By the next newest read, this exact receipt is below that window. A page of
                # new arrivals also cannot find it; the older cursor is how the user reaches it.
                gateway.older[1] = [[gateway.row(1, "First earlier page", store=False)], [
                    gateway.row(1, frame["content"], store=False, role="user", ingress_accepted=True,
                                ingress_dispatched=True, client_message_id=frame["client_message_id"]),
                    gateway.row(1, "Second earlier page", store=False),
                ]]
                gateway.row(1, "Latest read witness")
                send("/history latest\r")
                await shown("Ouroboros: Latest read witness")
                send("/history\r")
                await shown("Ouroboros: First earlier page")
                gateway.row(1, "Heartbeat read witness")
                gateway.push({"type": "heartbeat"})  # a newest read for the gap case; neither restarts earlier paging
                await shown("Ouroboros: Heartbeat read witness")
                send("/history\r")
                await shown("Ouroboros: Second earlier page")
                # Navigate twice with no new message in either window. Reprints belong to the
                # requested page, never to a received frame that matches a page already shown.
                send("/history latest\r")
                latest = await shown("Ouroboros: Heartbeat read witness", 2)
                send("/history\r")
                await shown("Ouroboros: First earlier page", after=latest)
                send("/history\r")
                await shown("Ouroboros: Second earlier page", 2)
                gateway.push(gateway.live(gateway.history[1][-1]))
                gateway.push(gateway.live(gateway.row(1, "After the duplicate live frame")))
                await shown("Ouroboros: After the duplicate live frame")
                send("/again\r")
                await shown("No unconfirmed send to retry")
                assert gateway.frames == [frame]

        asyncio.run(run())
    cursors = [parse_qs(urlsplit(path).query)["cursor"][0] for method, path, _ in gateway.requests
               if method == "GET" and "mode=older" in path]
    assert cursors == ["older-1-0", "older-1-1"] * 2
    assert sum("Ouroboros: Heartbeat read witness" in line for line in transcript) == 2


def test_terminal_leaves_an_open_socket_when_its_data_profile_changes(transcript):
    with Gateway() as gateway:
        gateway.keep = False  # the outcome of the first send stays unknown
        gateway.older[1] = [[gateway.row(1, "Words of another profile", store=False)]]

        async def run():
            async with editor(gateway) as (send, shown):
                send("1\r")
                ready = await shown(" · Main.")
                send("Sent before the change\r")
                await asyncio.to_thread(gateway.wait_for, lambda: gateway.frames)
                gateway.profile = "another-profile"  # other data answers at this address; the socket has not noticed
                assert gateway.connects == 1 and gateway.disconnects == 0
                send("/history\r")
                lost = await shown("The data profile has changed. Reopen the terminal.", after=ready)
                await asyncio.to_thread(gateway.wait_for, lambda: gateway.disconnects)
                send("Typed after the change\r")
                await shown("Nothing sent. The draft is still here.", after=lost)

        asyncio.run(run())
    assert [frame["content"] for frame in gateway.frames] == ["Sent before the change"] and gateway.connects == 1
    assert sum("Reopen the terminal" in line for line in transcript) == 1
    assert any("1 send(s) not confirmed as saved." in line for line in transcript)
    assert not any("Words of another profile" in line for line in transcript)


def test_terminal_keeps_its_draft_when_the_project_folder_changes(transcript):
    with Gateway() as gateway:
        project = {"id": "notes", "name": "Notes", "chat_id": 53,
                   "working_dir": "/synthetic/old", "lifecycle": "active", "routing_generation": 7}
        gateway.projects.append(project)

        async def run():
            async with editor(gateway) as (send, shown):
                send("2\r")
                await shown("Project Notes [notes]")
                send("1\r")
                await shown(" · Project Notes.")
                project["working_dir"] = "/synthetic/new"
                gateway.push({"type": "projects_changed", "project_id": "notes", "chat_id": 53})
                await shown("Use /room to choose again.")
                assert not any("/history latest" in line for line in transcript if "working folder changed" in line)
                send("Work on this note\r")
                await shown("The draft is still here.")
                assert gateway.frames == []
                send("\x1b")
                await shown("Switch rooms")
                send("1\r")
                await shown("Talk where?")
                send("2\r")
                await shown("Project Notes [notes]", 2)
                send("1\r")
                await shown("Project Notes · /synthetic/new")
                await shown(" · Project Notes.", 2)
                send(" after choosing the new folder\r")
                await shown("You: Work on this note after choosing the new folder")
                await asyncio.to_thread(gateway.wait_for, lambda: gateway.frames)

        asyncio.run(run())
        [frame] = gateway.frames
        assert (frame["chat_id"], frame["project_id"], frame["content"]) == (
            53, "notes", "Work on this note after choosing the new folder",
        )
