"""An ordinary terminal transcript consumes live frames and bounded saved rows in their own shapes."""

import asyncio
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from ouroboros import cli_interactive as cli
from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive_view import Terminal
from ouroboros.cli_rooms import Room

STAMP = "2026-12-15T10:00:00Z"
PROFILE = "synthetic-terminal"
PROJECT = Room(1503, "launch", "Launch", "/selected", 1)


class Transcript(Terminal):
    """Use the real transcript and escape path, without a running app or prompt loop."""

    def __init__(self, *_callbacks):
        self.lines, self.voices = [], []
        self.color = False
        self.ending = False
        self._shown_target, self._queued_target = (), None
        self.session = SimpleNamespace(app=SimpleNamespace(is_running=False))

    def _flush_lines(self):
        pass

    def _paint(self, text, tone):
        self.voices.append((text, tone))
        return super()._paint(text, tone)

    def width(self):
        return 92


def test_system_uses_terminal_foreground_without_losing_authorship_colors():
    term = Transcript()
    term.color = True
    assert term._paint("System: check this", "system") == "\033[1mSystem: check this\033[0m"
    assert term._paint("Words", "owner") != term._paint("Words", "mind")


class Gateway:
    base_url = "http://fixture"
    local = False

    def __init__(self):
        self.reads = []
        self.history = None

    async def call(self, method, address):
        assert method == "GET", "display must not write or retry a delivery"
        url = urlsplit(address)
        if url.path == "/api/state":
            return {"profile_scope": PROFILE, "works": [], "rooms": {}}
        assert url.path == "/api/chat/history"
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        self.reads.append(query)
        return await self.history(query)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(cli, "Terminal", Transcript)

    def attach(room=Room()):
        session = cli.Session(Gateway(), "")
        view = session.view = session.rooms.setdefault(room.chat_id, cli.RoomView(room))
        session.ws, session.ready, session.online, session.baseline = object(), True, True, True
        session.profile = session.socket_profile = PROFILE
        session.profile_heard.set()
        return session, view

    return attach


def saved(text, *, pos, system_type="", role="assistant", **facts):
    # gateway/history.py's ordinary rows do not repeat the written chat id.
    stream = "progress" if facts.get("is_progress") else "chat"
    return {"text": text, "ts": STAMP, "history_id": f"{stream}:{pos}", "task_id": "root", "role": role,
            "is_progress": False, "system_type": system_type, **facts}


def outbound(content, *, pos, written=1, role="assistant", **facts):
    return {"type": "chat", "content": content, "ts": STAMP, "stored_history_id": f"chat:{pos}",
            "chat_id": written, "role": role, "task_id": "root", "is_progress": False, **facts}


def page(*rows, after="next"):
    return {"messages": list(rows), "profile_scope": PROFILE, "after_cursor": after}


def test_history_walks_only_hidden_portions_of_the_current_batch(client):
    async def walk():
        session, view = client(PROJECT)
        view.older, view.after = "first+/=", "arrival"
        reply = view.reply = ("row:fixture", "Selected reply target")
        responses = {
            "first+/=": {**page(), "has_more": True, "next_cursor": "metadata", "continues_page": True},
            "metadata": {**page(saved("card receipt", pos=50, system_type="task_summary"),
                                saved("silent narration", pos=49, is_progress=True, narration=False)),
                         "has_more": True, "next_cursor": "words", "continues_page": True},
            "words": {**page(saved("Older visible words", pos=30)),
                      "has_more": True, "next_cursor": "next-batch", "continues_page": True},
            "next-batch": {**page(), "has_more": True, "next_cursor": "advanced"},
        }

        async def read(query):
            assert query["mode"] == "older" and query["chat_id"] == str(PROJECT.chat_id)
            return responses[query["cursor"]]

        session.gateway.history = read
        await session.history("")
        assert [read["cursor"] for read in session.gateway.reads] == ["first+/=", "metadata", "words"]
        text = "\n".join(line for line, _ in session.term.voices)
        assert text.count("Earlier messages") == 1 and "Older visible words" in text
        assert "card receipt" not in text and "silent narration" not in text
        assert (view.older, view.after, view.reply) == ("next-batch", "arrival", reply)

        await session.history("")
        assert session.gateway.reads[-1]["cursor"] == "next-batch" and view.older == "advanced"
        assert any("Run /history for the next batch." in line for line, _ in session.term.voices)

    asyncio.run(walk())


def test_history_escape_keeps_editor_reply_and_unread_cursor():
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.document import Document
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    async def walk():
        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
            gateway = Gateway()
            session = cli.Session(gateway, "")
            session.rooms[PROJECT.chat_id] = session.view = view = cli.RoomView(PROJECT)
            session.ws, session.ready, session.online, session.profile = object(), True, True, PROFILE
            view.older, view.after = "first", "arrival"
            reply = view.reply = ("row:fixture", "Selected reply target")
            waiting, retried = asyncio.Event(), asyncio.Event()
            late = asyncio.get_running_loop().create_future()

            async def read(query):
                assert query["mode"] == "older" and query["chat_id"] == str(PROJECT.chat_id)
                if query["cursor"] == "first":
                    return {**page(), "has_more": True, "next_cursor": "unread", "continues_page": True}
                assert query["cursor"] == "unread"
                if not waiting.is_set():
                    waiting.set()
                    return await asyncio.shield(late)  # a checked local read can outlive its cancelled waiter
                retried.set()
                return {**page(saved("Resumed transcript", pos=4)), "has_more": False}

            gateway.history = read
            session.term.open_room(view.chat)
            editor = asyncio.create_task(session.term.run())
            try:
                keys.send_text("/history\r")
                await asyncio.wait_for(waiting.wait(), 3)
                walk_task = session.modal
                buffer = session.term.session.default_buffer
                draft = buffer.document = Document("Unsent draft", cursor_position=4)
                keys.send_text("\x1b")
                await asyncio.wait({walk_task}, timeout=3)
                assert walk_task.cancelled(), "Escape must stop the read without waiting for its response"
                late.set_result({**page(saved("Abandoned response", pos=5)), "has_more": False})
                assert buffer.document == draft and view.reply == reply
                assert (view.older, view.after) == ("unread", "arrival") and not session.sync_task
                buffer.reset()  # explicitly replace the draft with the next command
                keys.send_text("/history\r")
                await asyncio.wait_for(retried.wait(), 3)
                assert view.older == "" and view.reply == reply
                assert [q["cursor"] for q in gateway.reads] == ["first", "unread", "unread"]
            finally:
                jobs = [task for task in (editor, session.modal) if task is not None]
                for task in jobs:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)

    asyncio.run(walk())


@pytest.mark.parametrize("interruption", ["failure", "cancel", "cycle", "connection-change"])
def test_history_keeps_the_last_confirmed_cursor_when_an_older_walk_stops(client, interruption):
    async def walk():
        session, view = client(PROJECT)
        view.older = "oldest-read"

        async def read(query):
            if query["cursor"] == "oldest-read":
                return {**page(), "has_more": True, "next_cursor": "unread", "continues_page": True}
            assert query["cursor"] == "unread"
            if interruption == "failure":
                raise wire.WireError("temporary error")
            if interruption == "cancel":
                raise asyncio.CancelledError
            if interruption == "cycle":
                return {**page(), "has_more": True, "next_cursor": "oldest-read", "continues_page": True}
            session.ws = object()
            return {**page(saved("Late words from the old connection", pos=4)), "has_more": False}

        session.gateway.history = read
        if interruption == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await session.history("")
        else:
            await session.history("")
        assert [read["cursor"] for read in session.gateway.reads] == ["oldest-read", "unread"]
        assert view.older == "unread"
        assert not any("Late words" in line for line, _ in session.term.voices)

    asyncio.run(walk())


def test_task_card_metadata_is_not_transcript_but_terminal_incidents_are(client):
    async def walk():
        session, view = client(PROJECT)
        incident = "The model could not start for this turn."
        projected = "Done. Root task root."
        session.apply_history(view, page(
            saved("", pos=5, role="system", system_type="task_summary", summary_kind="host_task_facts"),
            saved(projected, pos=6, role="system", system_type="task_summary", summary_kind="terminal_root_projection"),
            saved("", pos=7, role="system", system_type="task_summary", summary_kind="terminal_result_projection",
                  historical_terminal={"status": "completed"}),
            saved(incident, pos=8, role="system", system_type="terminal_incident", summary_kind="terminal_root_projection"),
            saved("Owners may quote Done. Root task root.", pos=9),
        ), True)
        session.receive(outbound("", pos=10, written=view.chat, role="system", system_type="task_summary"))
        session.receive(outbound("Done. Root task other.", pos=11, written=view.chat, role="system", system_type="task_summary"))
        session.receive(outbound(incident, pos=8, written=view.chat, role="system", system_type="terminal_incident"))
        await session.state_task
        text = "".join(session.term.lines)
        assert "System:" not in text.splitlines() and "System: Done. Root task " not in text
        assert text.count(f"System: {incident}") == 1
        assert "Ouroboros: Owners may quote Done. Root task root." in text

    asyncio.run(walk())


def test_host_progress_keeps_the_full_warning_and_system_voice(client):
    async def walk():
        session, view = client()
        warning = ("💬 🌐 Provider connection was lost after dispatch. The outcome and any unreported cost remain unknown. "
                   "Waiting for connectivity, then continuing from saved work with a new attempt; another charge is possible.")
        substitute = ("💬 ⚠️ backup-model answered instead of the requested primary-model (Claudexor account test); "
                      "this send was already admitted, so the round was not asked again.")
        host = {"role": "system", "system_type": "host_progress", "is_progress": True, "narration": False}
        session.receive(outbound(warning, pos=10, **{**host, "stored_history_id": "progress:10"}))
        session.apply_history(view, page(
            saved(warning, pos=10, **host),
            saved(substitute, pos=11, **host, card_row="timeline", card_row_id="private-timeline-key"),
            saved("Metadata only", pos=12, **host, suppress_bubble=True),
            saved("Hidden thought", pos=13, is_progress=True, narration=True, reasoning=True),
        ), True)
        session.receive(outbound(substitute, pos=11, **{**host, "stored_history_id": "progress:11"}))
        await session.state_task
        assert [(text.strip(), tone) for text, tone in session.term.voices] == [
            (f"System: {warning}", "system"), (f"System: {substitute}", "system")]

    asyncio.run(walk())


@pytest.mark.parametrize("first", ["live", "saved"])
@pytest.mark.parametrize("same_room", [False, True], ids=["main-and-project", "same-room"])
def test_project_transcript_keeps_distinct_saved_owner_rows(client, first, same_room):
    async def walk():
        session, view = client(PROJECT)
        # A legacy import can preserve two messages with the same client ID in the same physical room.
        left = "Previous Project message" if same_room else "Main Reply"
        written = view.chat if same_room else 1
        stamps = [STAMP, "2026-12-15T10:00:01Z" if same_room else STAMP]
        rows = [saved(text, pos=i, role="user", client_message_id="reused-id", ts=ts,
                      row_address=f"row:{chat}@{ts}#{i:012x}") for i, (chat, text, ts) in
                enumerate(zip((written, view.chat), (left, "Project message"), stamps), 1)]
        live = outbound(left, pos=1, role="user", written=written, client_message_id="reused-id", also_rooms=[view.chat])
        live.pop("stored_history_id")  # legacy WS shape, has neither persisted identity
        if first == "live":
            session.receive(live)
        session.apply_history(view, page(*rows), True)
        session.receive(live)
        await session.state_task
        assert [text.strip() for text, _ in session.term.voices] == [f"You: {left}", "You: Project message"]
        session.apply_history(view, page(*rows, *rows), True, latest=True)
        assert [text.strip() for text, _ in session.term.voices][-3:] == [
            "Latest saved messages", f"You: {left}", "You: Project message"]

    asyncio.run(walk())


def test_explicit_latest_redraws_the_recorded_question_without_reannouncing_its_answer(client):
    async def walk():
        session, view = client()
        quiz = {"quiz_id": "edition", "state": "open", "options": ["Full", "Short"]}
        card = saved("Which edition?", pos=5, msg_type="quiz", system_type="quiz", quiz=quiz)
        session.apply_history(view, page(card), True)
        session.receive({"type": "quiz_state", "chat_id": 1, "task_id": "root", "quiz_id": "edition",
                         "state": "answered", "answered_index": 1})
        census = session.state_task
        await census

        async def history(query):
            assert query["reason"] == "navigate" and "cursor" not in query
            return page(card, card)  # an older projection cannot reopen the settled question

        session.gateway.history = history
        await session.history("latest")
        await session.sync_task
        assert session.state_task is census  # showing this page did not request another census
        session.apply_history(view, page(card), True)  # automatic reads must still deduplicate
        text = "".join(session.term.lines)
        assert text.count("Ouroboros asks:") == 2
        assert text.count("Question answered:") == 1 and "Answer recorded" in text
        assert session.answer_target() == () and not view.answers

    asyncio.run(walk())


@pytest.mark.parametrize("first", ["live", "saved"])
def test_main_mirror_prints_the_actual_answer_and_a_separate_host_limitation_once(client, first):
    # project_completion_summary has a canonical System fallback. Actual answer and cause are separate fields.
    # The older/legacy pointer has no authored answer; its preserved excerpt must never get the mind's voice.
    async def walk():
        session, view = client()
        answer = "The final answer.\n\n```text\nexample\n```\x1b[2J"
        limit = "The source Project's delivery was not confirmed."
        mirror = {"role": "system", "system_type": "project_completion_summary", "project_name": "Launch\u202e",
                  "task_name": "Ship release", "target_label": "Launch\u202e › Ship release", "project_id": "launch",
                  "delivery_id": "project-completion:root", "completion_answer": answer,
                  "completion_reason": "Provider detail should stay off the transcript",
                  "completion_notice": {"cause": limit, "undescribed": ["internal_reason"], "phase": "warn"},
                  "attachment_access": [{"n": 1, "name": "release.mp4", "kind": "video", "access": "original"}]}
        pointer = {**{k: v for k, v in mirror.items() if not k.startswith("completion_")},
                   "task_id": "other-root", "delivery_id": "project-completion:other-root"}
        fallback = "Launch › Ship release · Done with warnings\nSaved output preview."
        live = outbound(fallback, pos=8, **mirror)
        replay = saved(fallback, pos=8, **mirror)
        if first == "live":
            session.receive(live)
            session.apply_history(view, page(replay), True)
        else:
            session.apply_history(view, page(replay), True)
            session.receive(live)
        # Terminal outbox may keep one delivery identity across observed attempts. No second authored answer.
        session.receive({**live, "ts": "2026-12-15T10:00:01Z", "stored_history_id": "chat:23"})
        session.receive(outbound("Launch › Other work · Failed\nPreserved output excerpt", pos=9, **pointer))
        session.apply_history(view, page(saved("Launch › Other work · Failed\nPreserved output excerpt", pos=9,
                                               **pointer)), True)
        await session.state_task
        lines = "".join(session.term.lines)
        assert lines.count("The final answer.") == lines.count(limit) == lines.count("Preserved output excerpt") == 1
        assert "Launch\\u202e › Ship release" in lines and "```text\nexample\n```\\x1b[2J" in lines
        assert not any(text in lines for text in ("\x1b", "\u202e", "Saved output preview", "internal_reason",
                                                  "Provider detail should stay off"))
        assert [tone for text, tone in session.term.voices if "The final answer." in text] == ["mind"]
        assert [tone for text, tone in session.term.voices if limit in text or "Preserved output excerpt" in text] == [
            "system", "system"]
        # One receipt, under the mirrored answer: the status-only pointer carries the same rows and says none.
        assert lines.count("release.mp4: original received") == 1
        assert lines.index("The final answer.") < lines.index("release.mp4: original received") < lines.index(limit)

    asyncio.run(walk())


def test_card_words_keep_their_attribution_without_fabricating_a_parent_or_hiding_deliveries(client):
    async def walk():
        session, view = client()
        lineage = {"task_id": "leaf", "subagent_task_id": "leaf", "root_task_id": "root",
                   "parent_task_id": "absent-parent", "delegation_role": "subagent", "subagent_role": "reader"}
        child = outbound("Whole child report.", pos=16, **lineage)
        session.receive(child)  # live send may have lineage before there is a readable terminal receipt
        session.receive(outbound("Not delivered.", pos=17, role="system", system_type="steer_not_delivered", **lineage))
        session.apply_history(view, page(
            saved("Whole child report.", pos=16, task_terminal_status="completed", **lineage),
            saved("Earlier words from the child.", pos=12, system_type="proactive_message", **lineage),
            saved("A draft finding.", pos=10, task_phase="unfinished", **lineage),
            saved("Checking sources.", pos=3, is_progress=True, narration=True, **lineage),
            saved("Not delivered.", pos=17, role="system", system_type="steer_not_delivered", **lineage),
            saved("Here is the file.", pos=18, msg_type="document", display_name="table.csv",
                  download_url="/api/files/table.csv", **lineage),
            saved("The root digest.", pos=19),
            saved("Private reasoning should not appear", pos=20, is_progress=True, reasoning=True, **lineage),
            saved("Replay-only evidence should not appear", pos=22, system_type="task_evidence", **lineage),
            saved("Stored quiet report should not appear", pos=24, system_type="task_summary", schedule_report_only=True),
        ), True)
        await session.state_task
        text = "".join(session.term.lines)
        assert text.count("Whole child report.") == 1
        assert "absent-parent" not in text and "should not appear" not in text
        for phrase in ("Whole child report.", "Earlier words from the child.", "A draft finding.", "Checking sources."):
            assert any("Subagent · reader" in line and phrase in line for line, _ in session.term.voices)
        assert text.count("Not delivered.") == 1
        assert any("System: Not delivered." in line and tone == "system" for line, tone in session.term.voices)
        assert "Ouroboros: The root digest." in text
        assert "table.csv: http://fixture/api/files/table.csv" in text

    asyncio.run(walk())


@pytest.mark.parametrize("room", [Room(), PROJECT], ids=["main", "project-copy"])
@pytest.mark.parametrize("first", ["live", "saved"])
def test_private_presence_report_shows_only_the_bound_source(client, room, first):
    async def walk():
        session, view = client(room)
        source = {"task_id": "root", "binding_id": "place-1", "source_event_id": "letter-2",
                  "label": "A private source\u202e", "url": "https://example.com/original"}
        meta = {"system_type": "main_notice", "presence_contact": source,
                "row_address": "row:1@2026-12-15T10:00:00Z#0123456789ab"}
        live = outbound("A private report.", pos=25, also_rooms=[PROJECT.chat_id], **meta)
        replay = saved("A private report.", pos=25, **meta)
        if first == "live":
            session.receive(live)
            session.apply_history(view, page(replay), True)
        else:
            session.apply_history(view, page(replay), True)
            session.receive(live)
        session.apply_history(view, page(
            saved("An unbound report.", pos=26, system_type="main_notice",
                  presence_contact={**source, "task_id": "different", "label": "Wrong source"}),
            saved("Another report.", pos=27, system_type="main_notice",
                  presence_contact={**source, "label": "Another source", "url": "file:///must-not-render"}),
        ), True)
        await session.state_task
        text = "".join(session.term.lines)
        heading = "Private Presence source: A private source\\u202e · https://example.com/original"
        assert text.count(heading) == text.count("Ouroboros: A private report.") == 1
        assert "Private Presence source: Another source" in text and "must-not-render" not in text
        assert "Wrong source" not in text and "Ouroboros: An unbound report." in text

    asyncio.run(walk())


@pytest.mark.parametrize("collision", [False, True])
def test_physical_telegram_reply_arriving_during_the_first_read_owes_a_followup(client, collision):
    async def walk():
        session, view = client()
        view.after = "before"
        started, release = asyncio.Event(), asyncio.Event()
        number = PROJECT.chat_id if collision else 419
        mid = f"tg:700:{number}:1"
        owner = outbound("Physical owner request", pos=30, written=number, role="user", source="skill:telegram",
                         client_message_id=mid, **({"project_thread": True} if collision else {}))
        reply = outbound("Physical owner answer", pos=31, written=number, logical_room_chat_id=1,
                         **({"project_thread": True} if collision else {}))

        async def history(query):
            if query["cursor"] == "before":
                started.set()
                await release.wait()
                return page(saved(owner["content"], pos=30, role="user", source="skill:telegram", client_message_id=mid),
                            after="after-owner")
            assert query["cursor"] == "after-owner"
            return page(saved(reply["content"], pos=31), after="after-reply")

        session.gateway.history = history
        session.receive(owner)
        await asyncio.wait_for(started.wait(), 1)
        first = session.sync_task
        session.receive(reply)
        assert not session.term.lines  # neither broadcast can prove this room's placement
        release.set()
        await asyncio.wait_for(first, 1)
        assert session.sync_task is not first, "the first page was captured before the answer was saved"
        await asyncio.wait_for(session.sync_task, 1)
        await session.state_task
        text = "".join(session.term.lines)
        assert text.count("Physical owner request") == text.count("Physical owner answer") == 1
        assert [(q["chat_id"], q["cursor"], q["mode"]) for q in session.gateway.reads] == [
            ("1", "before", "after"), ("1", "after-owner", "after")]
        assert all(q["n_human"] == "15" and q["n_progress"] == "12" for q in session.gateway.reads)

    asyncio.run(walk())


def test_history_refusal_never_exposes_a_colliding_reply_but_proven_project_deliveries_still_show(client):
    async def walk():
        session, view = client(PROJECT)
        view.after = "older-known"
        omitted = outbound("Wrong-room answer", pos=40, written=PROJECT.chat_id, project_thread=True,
                           logical_room_chat_id=1)

        async def refused(_query):
            raise wire.WireError("Cannot read project registry", 503, {"reason_code": "history_source_unavailable"})

        session.gateway.history = refused
        session.receive(omitted)
        assert session.sync_task is not None
        await session.sync_task
        assert view.history_gap and session.ready and not session.term.lines

        async def verified(query):
            assert query["cursor"] == "older-known"
            return page(after="now")  # the selected history confirms no such row here, even after recovery

        session.gateway.history = verified
        session.receive(omitted)
        await session.sync_task
        session.receive(outbound("The Project's ordinary answer", pos=41, written=PROJECT.chat_id,
                                 project_thread=True, project_id=PROJECT.project_id))
        session.receive(outbound("An explicit second appearance", pos=42, written=1, system_type="main_notice",
                                 also_rooms=[PROJECT.chat_id]))
        for hidden in (0, -11):
            session.receive(outbound("Private partition words", pos=43, written=hidden, also_rooms=[PROJECT.chat_id]))
        await session.state_task
        lines = "".join(session.term.lines)
        assert "Wrong-room answer" not in lines and "Private partition words" not in lines
        assert "The Project's ordinary answer" in lines and "An explicit second appearance" in lines
        assert len(session.gateway.reads) == 2 and all(q["chat_id"] == str(PROJECT.chat_id) for q in session.gateway.reads)

    asyncio.run(walk())


@pytest.mark.parametrize("collision", [False, True], ids=["physical-owner-main", "selected-project"])
def test_ambiguous_outbound_media_read_selected_history_once_per_batch(client, monkeypatch, tmp_path, collision):
    from ouroboros import chat_references, projects_registry
    from ouroboros.card_store import write_card
    from ouroboros.chat_chain import format_address, row_address
    from supervisor import card_delivery, message_bus, state
    from tests._dialogue import chat_rows

    # The real producers save their rows and the card here; only the registry's stamp and the connectors are stand-ins.
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    for module in (message_bus, state):
        monkeypatch.setattr(module, "load_state", lambda: {"owner_id": 7})
    monkeypatch.setattr(message_bus.LocalChatBridge, "_publish_turn", lambda *_: None)
    number = PROJECT.chat_id if collision else 777

    def reservation(_root, frame):
        if collision:
            frame["project_thread"] = True

    monkeypatch.setattr(message_bus, "stamp_project_thread", reservation)
    monkeypatch.setattr(projects_registry, "stamp_project_thread", reservation)
    monkeypatch.setattr(chat_references, "program_turn", lambda *_: True)  # skip external delivery, after WS broadcast
    frames = []
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = frames.append
    card = write_card(tmp_path, chat_id=number, task_id="sender", title="Card caption", fallback_text="Card text",
                      kind="components", body={"components": [{"type": "markdown", "text": "Card body"}]})
    assert card_delivery.send_card(bridge, card, number, task_id="sender", interactive=True) == (True, "ok")
    bridge.send_photo(number, b"synthetic", caption="Photo caption", task_id="sender")
    bridge.send_video(number, b"synthetic", caption="Video caption", task_id="sender")
    bridge.send_document(number, b"synthetic", filename="picture.txt", caption="Document caption", task_id="sender")
    bridge.send_links(number, [{"label": "Link label", "url": "https://example.invalid/report"}],
                      title="Links caption", task_id="sender")
    assert [f["type"] for f in frames] == ["card", "photo", "video", "document", "links"]
    assert [f["row_address"] for f in frames] == [format_address(row_address(row)) for row in chat_rows(tmp_path)]
    assert not any({"logical_room_chat_id", "also_rooms", "source"} & f.keys() for f in frames)

    async def walk():
        session, view = client(PROJECT) if collision else client()
        # Each saved frame names only a number that Telegram may share: this room's history alone decides.
        assert all(wire.history_wakeup(f, view.chat) and not wire.visible(f, view.chat) for f in frames)
        view.after = "before"
        started, release = asyncio.Event(), asyncio.Event()
        media_rows = [saved(f.get("caption", f.get("title", f.get("fallback_text"))), pos=i, msg_type=f["type"],
                            actions=f.get("actions", []), card=f.get("card")) for i, f in enumerate(frames, 1)]

        async def history(query):
            if query["cursor"] == "before":
                started.set()
                await release.wait()
                return page(*([] if collision else media_rows[:1]), after="middle")
            assert query["cursor"] == "middle"
            # Main receives the producer rows; a colliding physical number is not itself the server's proof.
            return page(*([] if collision else media_rows[1:]), after="after")

        session.gateway.history = history
        session.receive(frames[0])
        assert not session.term.lines and session.sync_task is not None
        await asyncio.wait_for(started.wait(), 1)
        first = session.sync_task
        for frame in frames[1:]:
            session.receive(frame)
        assert not session.term.lines
        release.set()
        await asyncio.wait_for(first, 1)
        assert session.sync_task is not first
        await asyncio.wait_for(session.sync_task, 1)
        text = "".join(session.term.lines)
        for title in ("Card caption", "Card text", "Photo caption", "Video caption", "Document caption",
                      "Link label: https://example.invalid/report"):
            assert text.count(title) == (0 if collision else 1)
        assert [(q["chat_id"], q["cursor"], q["mode"]) for q in session.gateway.reads] == [
            (str(view.chat), "before", "after"), (str(view.chat), "middle", "after")]

    asyncio.run(walk())
