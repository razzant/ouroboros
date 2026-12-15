"""Session reconciliation against loopback wire facts; no real core or provider."""

import asyncio
import threading
from contextlib import asynccontextmanager

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from ouroboros.cli_interactive import _session
from ouroboros.cli_interactive_wire import Gateway as Client
from tests._terminal_gateway import Gateway


@asynccontextmanager
async def editor(gateway, opening="Open another Project"):
    chunks = []

    class Output(DummyOutput):
        def write_raw(self, data):
            chunks.append(data)

        write = write_raw

    async def shown(words, repeat=1):
        async def wait():
            while "".join(chunks).count(words) < repeat:
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait(), 5)
        except asyncio.TimeoutError:
            raise AssertionError(f"Missing {words!r}: {''.join(chunks)!r}") from None

    with create_pipe_input() as keys, create_app_session(input=keys, output=Output()):
        running = asyncio.create_task(_session(Client(gateway.url), ""))
        try:
            await shown(opening)
            yield keys.send_text, shown
            keys.send_text("\x03/exit\r")
            assert await asyncio.wait_for(running, 5) == 0
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)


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


def test_terminal_keeps_its_draft_when_the_project_folder_changes():
    with Gateway() as gateway:
        project = {"id": "notes", "name": "Notes", "chat_id": 53,
                   "working_dir": "/synthetic/old", "lifecycle": "active"}
        gateway.projects.append(project)

        async def run():
            async with editor(gateway) as (send, shown):
                send("2\r")
                await shown("Project Notes [notes]")
                send("1\r")
                await shown(" · Project Notes.")
                project["working_dir"] = "/synthetic/new"
                gateway.push({"type": "projects_changed", "project_id": "notes", "chat_id": 53})
                await shown("working folder changed")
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
