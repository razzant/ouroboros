"""Gemini native boundaries on fake sockets; no keys, network or device capture."""
from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import socket
from pathlib import Path

import pytest

from ouroboros.contracts.live_conversation import Audio, LiveOptions, ToolOutputs
from tests._socket_seal import block_network_except_socketpair
from tests._live_wire import Wire, selected


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("Gemini tests must use fake sockets")
    block_network_except_socketpair(monkeypatch, refused)
    monkeypatch.setattr(socket, "create_connection", refused)


@pytest.fixture
def gemini():
    path = Path(__file__).resolve().parents[1] / "skills/gemini_live/plugin.py"
    spec = importlib.util.spec_from_file_location("gemini_test_plugin", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module




def make_session(gemini, options=None, **kwargs):
    wire = Wire()
    session = gemini.GeminiSession(selected(**kwargs), options or LiveOptions(),
                                  connect=wire.connect, observe=lambda *_: None)
    return session, wire


async def receive(session, wire, event):
    wire.put(event)
    return await asyncio.wait_for(session.receive(), 1)


def audio_content(text="Spoken words", *, finished=True):
    return {"serverContent": {
        "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000",
            "data": base64.b64encode(b"\x00\x00" * 480).decode()}}]},
        "outputTranscription": {"text": text, "finished": finished}}}


def test_continuous_silent_microphone_does_not_rearm_completed_input(gemini):
    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()
            await receive(session, wire, {"serverContent": {
                "inputTranscription": {"text": "Hello", "finished": True}}})
            await receive(session, wire, audio_content())
            await receive(session, wire, {"serverContent": {"turnComplete": True}})
            for _ in range(200):
                await session.send(Audio(b"\x00\x00" * 320, 16000))
                assert session.renewal_ready
            events = await receive(session, wire, {"goAway": {"timeLeft": "1s"}})
            assert any(e.kind == "renew" for e in events)
            assert session.renewal_ready
            assert len([r for r in wire.sent if "realtimeInput" in r]) == 200
        finally:
            await session.close()
    asyncio.run(run())


def test_native_activity_and_late_transcript_hold_renewal(gemini):
    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()
            assert session.renewal_ready
            events = await receive(session, wire, {"voiceActivity": {"type": "ACTIVITY_START"}})
            assert [e.kind for e in events] == ["input_started"]
            assert not session.renewal_ready
            await receive(session, wire, {"voiceActivity": {"type": "ACTIVITY_END"}})
            assert not session.renewal_ready  # VAD end is not the missing caption.
            await receive(session, wire, {"serverContent": {"turnComplete": True}})
            assert not session.renewal_ready
            events = await receive(session, wire, {"serverContent": {
                "inputTranscription": {"text": "Late words", "finished": True}}})
            assert any(e.kind == "caption" and e.data["final"] for e in events)
            assert any(e.kind == "input_done" for e in events)
            assert session.renewal_ready
        finally:
            await session.close()
    asyncio.run(run())


@pytest.mark.parametrize("handle", ["", "previous"], ids=["fresh", "resumed"])
def test_vad_offsets_follow_each_input(gemini, handle):
    async def run():
        session, wire = make_session(gemini, LiveOptions(resume_handle=handle))
        try:
            await session.open()
            await session.receive()
            await receive(session, wire, {"sessionResumptionUpdate": {"resumable": True, "newHandle": "next"}})
            for start, end, start_ms, end_ms in (
                ({}, {}, None, None),
                ({"audioOffset": "0.446812500s"}, {"audioOffset": "0.665s"}, 446.8125, 665),
                ({"audioOffset": "1.080s"}, {"audioOffset": "1.101s"}, 1080, 1101),
                ({"audioOffset": "-1s"}, {}, None, None),
            ):
                await session.send(Audio(b"\x00\x00" * 6400, 16000))  # 400 ms of PCM per input
                opened = await receive(session, wire, {"voiceActivity": {"type": "ACTIVITY_START", **start}})
                assert [(e.kind, e.data) for e in opened] == [
                    ("input_started", {"audio_ms": start_ms} if not handle and start_ms is not None else {})]
                assert await receive(session, wire, {"voiceActivity": {"type": "ACTIVITY_END", **end}}) == []
                await receive(session, wire, {"serverContent": {"inputTranscription": {"text": "Hello"}}})
                closed = await receive(session, wire, {"serverContent": {"turnComplete": True}})
                assert [e.kind for e in closed] == ["caption", "input_done"]
                assert closed[0].data["final"]
                assert closed[1].data == ({"audio_ms": end_ms} if not handle and end_ms is not None else {})
                assert closed[0].data.get("audio_ms") == closed[1].data.get("audio_ms")
        finally:
            await session.close()
    asyncio.run(run())


@pytest.mark.parametrize("ending", [
    pytest.param({"serverContent": {"inputTranscription": {"finished": True}}}, id="finished"),
    pytest.param({"serverContent": {"turnComplete": True}}, id="turn-complete"),
    pytest.param({"voiceActivity": {"type": "ACTIVITY_START"}}, id="next-start"),
    pytest.param(None, id="teardown"),
])
def test_final_input_caption_uses_the_reported_recording_end(gemini, ending):
    from ouroboros import call_protocol as cp
    from skills.live_conversation.driver import _Call
    from tests._live_conversation_host import Host

    async def run():
        session, _ = make_session(gemini)
        call = _Call(Host())
        start, = await session.convert({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0s"}})
        call.words_begun = 1
        call.inputs.start(start.data.get("item_id"), start.data["audio_ms"])
        pcm = b"\0\0" * 320  # 20 ms each. Only the first frame is inside the recording.
        call.inputs.audio(cp.PeerAudio("meeting", cp.PEER_MEETING, pcm, frozenset({("Mira", 1)})), 16000)
        call.inputs.audio(cp.PeerAudio("mic", cp.PEER_OWNER, pcm), 16000)
        await session.convert({"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "0.020s"}})
        part, = await session.convert({"serverContent": {"inputTranscription": {"text": "Blue."}}})
        await call.caption(part.data)
        events = session.final_captions() if ending is None else await session.convert(ending)
        final, = [e for e in events if e.kind == "caption" and e.data["final"]]
        assert final.data["audio_ms"] == 20
        if ending is not None:
            assert events.index(final) < [e.kind for e in events].index("input_done")
        await call.caption(final.data)
        assert call.rows.get_nowait() == dict(speaker="owner", item_id=part.data["item_id"], heard=True,
            speaker_label="Mira", text="[Partial transcript] Blue." if ending is None else "Blue.", _speech_index=1)

    asyncio.run(run())


def test_partial_input_is_pending_without_vad_and_finishes_at_turn(gemini):
    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()
            events = await receive(session, wire, {"serverContent": {
                "inputTranscription": {"text": "A partial sentence"}}})
            assert any(e.kind == "input_started" for e in events)
            assert not session.renewal_ready
            events = await receive(session, wire, {"serverContent": {"turnComplete": True}})
            assert any(e.kind == "input_done" for e in events)
            assert session.renewal_ready
        finally:
            await session.close()
    asyncio.run(run())


def test_an_old_utterances_tail_cannot_close_new_barge_in_input(gemini):
    async def scenario():
        session, wire = make_session(gemini)
        try:
            await session.open(); await session.receive()
            await receive(session, wire, {'voiceActivity': {'type': 'ACTIVITY_START'}})
            first = await receive(session, wire, {'serverContent': {'inputTranscription': {'text': 'First owner words.'}}})
            first_id = next(e.data['item_id'] for e in first if e.kind == 'caption')
            await receive(session, wire, {'voiceActivity': {'type': 'ACTIVITY_END'}})
            boundary = await receive(session, wire, {'voiceActivity': {'type': 'ACTIVITY_START'}})
            assert [e.kind for e in boundary] == ['caption', 'input_done', 'input_started']
            assert boundary[0].data == dict(speaker='owner', text='First owner words.', item_id=first_id, final=True)
            events = await receive(session, wire, {'serverContent': {'interrupted': True, 'turnComplete': True}})
            assert not any(e.kind == 'input_done' for e in events)
            assert session.input_pending and not session.renewal_ready
            await receive(session, wire, {'serverContent': {'inputTranscription': {'text': 'New owner words.'}}})
            await receive(session, wire, {'voiceActivity': {'type': 'ACTIVITY_END'}})
            last = await receive(session, wire, {'serverContent': {'turnComplete': True}})
            caption = next(e.data for e in last if e.kind == 'caption' and e.data['final'])
            assert caption['text'] == 'New owner words.' and caption['item_id'] != first_id
            assert session.renewal_ready
        finally:
            await session.close()
    asyncio.run(scenario())


def test_late_output_and_outstanding_tool_keep_their_boundaries(gemini):
    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()
            events = await receive(session, wire, audio_content("First ", finished=False))
            item = next(e.data["item_id"] for e in events if e.kind == "audio")
            await receive(session, wire, {"toolCall": {"functionCalls": [
                {"id": "call-1", "name": "read_file", "args": {}}]}})
            await receive(session, wire, {"serverContent": {"turnComplete": True}})
            assert not session.renewal_ready
            events = await receive(session, wire, {"serverContent": {
                "outputTranscription": {"text": "ending.", "finished": True}}})
            caption = next(e for e in events if e.kind == "caption" and e.data["final"])
            assert caption.data["item_id"] == item
            assert caption.data["text"] == "First ending."
            assert not session.renewal_ready  # The tool is still unanswered.
            await session.send(ToolOutputs(({"role": "tool", "tool_call_id": "call-1", "content": "Done"},), ()))
            assert session.renewal_ready
        finally:
            await session.close()
    asyncio.run(run())


@pytest.mark.parametrize('model', ['gemini-3.8-live', 'gemini-3.8-live-extended-thinking'])
def test_completed_caption_without_finished_releases_quiet_and_late_tail_revises(gemini, model):
    async def run():
        session, wire = make_session(gemini, model=model)
        try:
            await session.open()
            await session.receive()
            await receive(session, wire, {"serverContent": {"outputTranscription": {"text": "First "}}})
            assert not session.renewal_ready
            await receive(session, wire, {"serverContent": {"turnComplete": True}})
            if 'thinking' in model:
                assert not session.renewal_ready, 'thinking still needs its native IDLE'
                await receive(session, wire, {"serverContent": {"turnComplete": True, "interactionStatus": "IDLE"}})
            assert session.renewal_ready
            events = await receive(session, wire, {"serverContent": {
                "outputTranscription": {"text": "last.", "finished": True}}})
            assert next(e.data["text"] for e in events if e.kind == "caption" and e.data["final"]) == "First last."
            assert next(e.data['replace'] for e in events if e.kind == 'caption' and e.data['final'])
            assert session.renewal_ready
        finally:
            await session.close()
    asyncio.run(run())


def test_schema_wakeup_keeps_a_socket_frame_that_arrived_together(gemini):
    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()
            receiving = asyncio.create_task(session.receive())
            await asyncio.sleep(0)
            wire.put({"serverContent": {"inputTranscription": {"text": "Must survive", "finished": True}}})
            schema = {"type": "function", "function": {"name": "added", "parameters": {"type": "object"}}}
            await session.send(ToolOutputs((), (schema,)))
            events = await asyncio.wait_for(receiving, 1)
            assert [e.kind for e in events] == ["renew"]
            events = await asyncio.wait_for(session.receive(), 1)
            assert any(e.kind == "caption" and e.data["text"] == "Must survive" for e in events)
        finally:
            await session.close()
    asyncio.run(run())


def test_a_live_update_carries_images_as_inline_parts_not_base64_text(gemini):
    """A screenshot's image row in a Gemini call went as JSON text, its base64 counted as words (I1 review, 27.10)."""
    from ouroboros.contracts.live_conversation import ContextUpdate
    async def scenario():
        session, wire = make_session(gemini)
        await session.open()
        data = base64.b64encode(b"\x89PNG fake").decode()
        await session.send(ContextUpdate(({"role": "user", "content": [
            {"type": "text", "text": "[image: shot.png]"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}]},)))
        turn = wire.sent[-1]["clientContent"]["turns"][0]
        assert turn["parts"][1] == {"inlineData": {"mimeType": "image/png", "data": data}}
        assert data not in turn["parts"][0]["text"] and "[Attached image 1 follows]" in turn["parts"][0]["text"]
        await session.send(ContextUpdate(({"role": "user", "content": "Plain words"},)))
        await session.close()
    asyncio.run(scenario())


def test_a_live_update_carries_the_models_answer_as_its_own_turn_in_order(gemini):
    """Paid run EM3 (E3): an answer written after a successor's seal reached it inside the user-role "Host context
    update" text, and Gemini said it again as if the person had asked (the paid A/B: REPORT_E3_MODEL_ROLE). The model's
    answer now goes as a model-role turn with its exact words; the owner's words and a host fact keep today's labelled
    user-role text, an image stays an inline part of its own turn, everything in one frame in order, no turn asked."""
    from ouroboros.contracts.live_conversation import ContextUpdate
    labelled = "Host context update; preserve each original role and trust boundary:\n"
    async def scenario():
        session, wire = make_session(gemini)
        await session.open()
        data = base64.b64encode(b"\x89PNG fake").decode()
        fact = "[Host fact; not owner words]\nThe owner started showing the screen."
        await session.send(ContextUpdate((
            {"role": "user", "content": "Owner: when is the meeting?"},
            {"role": "assistant", "content": "On Thursday at 14:10."},
            {"role": "user", "content": fact, "_canonical": True},
            {"role": "user", "content": [{"type": "text", "text": "[image: shot.png]"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}]},
            {"role": "assistant", "content": "I see the screen."}), respond=False))
        frame = wire.sent[-1]["clientContent"]
        assert frame["turnComplete"] is False
        assert [turn["role"] for turn in frame["turns"]] == ["user", "model", "user", "model"]
        assert frame["turns"][1] == {"role": "model", "parts": [{"text": "On Thursday at 14:10."}]}
        assert frame["turns"][3] == {"role": "model", "parts": [{"text": "I see the screen."}]}
        owner, later = frame["turns"][0]["parts"], frame["turns"][2]["parts"]
        assert len(owner) == 1 and owner[0]["text"].startswith(labelled)
        assert json.loads(owner[0]["text"][len(labelled):]) == [{"role": "user", "content": "Owner: when is the meeting?"}]
        assert later[0]["text"].startswith(labelled) and later[1] == {"inlineData": {"mimeType": "image/png", "data": data}}
        records = json.loads(later[0]["text"][len(labelled):])
        assert [r["role"] for r in records] == ["user", "user"] and records[0]["content"] == fact
        assert "[Attached image 1 follows]" in json.dumps(records[1]) and "assistant" not in later[0]["text"]
        await session.close()
    asyncio.run(scenario())


def test_an_answer_the_host_labelled_not_completed_stays_a_labelled_record(gemini):
    """E3REV2 Opus F5a: an answer not completed carries the host's own label ("[Generated speech; interrupted] ...");
    as a model-role turn that label would become the model's own words, so such a row stays today's labelled user-role
    record, while a completed answer beside it still goes as the model's turn."""
    from ouroboros.contracts.live_conversation import ContextUpdate
    from ouroboros.contracts.realtime import canonical_json
    from ouroboros.live_conversation import GENERATED_SPEECH
    labelled = "Host context update; preserve each original role and trust boundary:\n"
    cut = GENERATED_SPEECH + "interrupted] On Thursday at"
    async def scenario():
        session, wire = make_session(gemini)
        await session.open()
        await session.send(ContextUpdate(({"role": "assistant", "content": cut},
                                          {"role": "assistant", "content": "On Thursday at 14:10."}), respond=False))
        assert wire.sent[-1]["clientContent"] == {"turnComplete": False, "turns": [
            {"role": "user", "parts": [{"text": labelled + canonical_json([{"content": cut, "role": "assistant"}])}]},
            {"role": "model", "parts": [{"text": "On Thursday at 14:10."}]}]}
        await session.close()
    asyncio.run(scenario())


def test_a_tool_change_is_named_as_needing_a_new_session(gemini):
    """28.10: a live Gemini session keeps its declarations; the driver asks this before delivering a result."""
    tool = {"type": "function", "function": {"name": "send_user_message", "description": "Send",
                                             "parameters": {"type": "object", "properties": {}}}}
    added = {"type": "function", "function": {"name": "newly_enabled", "description": "New",
                                              "parameters": {"type": "object", "properties": {}}}}
    session, _wire = make_session(gemini, tools=(tool,))
    assert session.tools_need_renewal((tool,)) is False
    assert session.tools_need_renewal((tool, added)) is True


def test_a_live_update_carries_no_host_delivery_marks(gemini):
    """The call driver marks its own rows (canonical facts, a requested look); Gemini serializes a whole update as
    text, so those marks reached the model as words until they were left out (28.10)."""
    from ouroboros.contracts.live_conversation import ContextUpdate
    async def scenario():
        session, wire = make_session(gemini)
        await session.open()
        await session.send(ContextUpdate(({"role": "user", "content": "[Host fact; not owner words]\nThe owner started "
                                           "showing the screen.", "_canonical": True, "_requested_look": True},)))
        text = wire.sent[-1]["clientContent"]["turns"][0]["parts"][0]["text"]
        assert "started showing the screen" in text and '"role":"user"' in text.replace(" ", "")
        assert "_canonical" not in text and "_requested_look" not in text
        await session.close()
    asyncio.run(scenario())


@pytest.mark.parametrize('model', ['gemini-3.8-live', 'gemini-3.8-live-extended-thinking'])
@pytest.mark.parametrize('new_caption_first', [False, True])
def test_old_turn_complete_cannot_finish_a_new_active_owner_caption(gemini, model, new_caption_first):
    """R19-1: while native VAD reports speech, an interrupted answer's completion leaves the words open."""
    async def scenario():
        session, wire = make_session(gemini, model=model)
        try:
            await session.open(); await session.receive()
            await receive(session, wire, {'voiceActivity': {'type': 'ACTIVITY_START'}})
            await receive(session, wire, {'serverContent': {'inputTranscription': {'text': 'First utterance.'}}})
            await receive(session, wire, {'voiceActivity': {'type': 'ACTIVITY_END'}})
            boundary = await receive(session, wire, {'voiceActivity': {'type': 'ACTIVITY_START'}})
            assert any(e.kind == 'caption' and e.data['final'] for e in boundary)
            fragment = {'serverContent': {'inputTranscription': {'text': 'New unfinished words'}}}
            if new_caption_first:
                await receive(session, wire, fragment)
            old = await receive(session, wire, {'serverContent': {'interrupted': True, 'turnComplete': True}})
            assert not any(e.kind == 'input_done' for e in old), 'old answer ended the current owner input'
            assert session.input_pending and not session.renewal_ready
            if not new_caption_first:
                await receive(session, wire, fragment)
            await receive(session, wire, {'voiceActivity': {'type': 'ACTIVITY_END'}})
            final = await receive(session, wire, {'serverContent': {'turnComplete': True}})
            assert [e.data['text'] for e in final if e.kind == 'caption' and e.data['final']] == ['New unfinished words']
            assert any(e.kind == 'input_done' for e in final) and session.renewal_ready
        finally:
            await session.close()
    asyncio.run(scenario())
