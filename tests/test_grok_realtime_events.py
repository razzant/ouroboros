"""xAI's native function and caption events through fake sockets."""
import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from ouroboros import call_protocol as cp
from ouroboros.call_peers import LiveCallHub
from ouroboros.contracts.live_conversation import ContextUpdate, ToolOutputs
from tests._live_conversation_host import Host, until
from tests.test_grok_openai_protocol import providers as providers, deny_network as deny_network, make, drain
from tests._live_world import host_world as host_world


@pytest.mark.parametrize("sources", [("arguments",), ("arguments", "response"), ("response", "arguments")])
def test_native_function_arguments_emit_once_per_call_id(providers, sources):
    async def run():
        adapter, wire = make(providers, "grok")
        call = {"type": "function_call", "name": "read_file", "call_id": "c", "arguments": '{"path":"notes"}'}
        arguments = {**call, "type": "response.function_call_arguments.done"}
        events = {"arguments": arguments, "response": {"type": "response.done", "response": {
            "id": "r", "status": "completed", "output": [call]}}}
        try:
            await adapter.open()
            await adapter.receive()
            calls = []
            for source in sources:
                wire.put(events[source])
                calls.extend(event.data for event in await adapter.receive() if event.kind == "tool_call")
            assert calls == [{key: call[key] for key in ("name", "call_id", "arguments")}]
            assert adapter.waiting_tools == {"c"}
            await adapter.send(ToolOutputs(({"role": "tool", "tool_call_id": "c", "content": "result"},), (), silent=("c",)))
            await drain(adapter, wire)
            assert not adapter.waiting_tools
            wire.put(arguments)  # A repeat after completion must not re-arm the tool.
            assert await adapter.receive() == []
            assert not adapter.waiting_tools
            wire.put({**arguments, "call_id": "next"})
            assert (await adapter.receive())[0].data["call_id"] == "next"
            assert adapter.waiting_tools == {"next"}
            assert not any(event["type"] == "response.create" for event in wire.sent)
        finally:
            await adapter.close()
    asyncio.run(run())


@pytest.mark.parametrize("prefix", ["response.audio_transcript", "response.output_audio_transcript"])
@pytest.mark.parametrize("final_field", ["delta", "transcript"])
def test_assistant_caption_appends_deltas_and_replaces_full_transcripts(providers, prefix, final_field):
    async def run():
        adapter, wire = make(providers, "grok")
        try:
            await adapter.open()
            await adapter.receive()
            displayed = ""
            for text in ("Hello ", "there"):
                wire.put({"type": prefix + ".delta", "item_id": "spoken", "delta": text})
                caption, = await adapter.receive()
                assert caption.kind == "caption" and not caption.data["replace"]
                assert not caption.data["final"] and caption.data["speaker"] == "ouroboros"
                displayed += caption.data["text"]
            assert displayed == "Hello there"
            wire.put({"type": prefix + ".done", "item_id": "spoken",
                      final_field: "Hello there!" if final_field == "transcript" else "!"})
            caption, = await adapter.receive()
            assert caption.data["replace"]  # the durable final row contains the entire phrase
            assert caption.data["final"]
            displayed = caption.data["text"] if caption.data["replace"] else displayed + caption.data["text"]
            assert displayed == "Hello there!"
            # A full transcript may also revise a nonfinal caption.
            caption, = adapter.convert({"type": prefix + ".delta", "item_id": "spoken",
                                       "transcript": "Revised words", "delta": "ignored fragment"})
            assert caption.data["replace"] and caption.data["text"] == "Revised words"
        finally:
            await adapter.close()
    asyncio.run(run())


def test_owner_full_transcript_keeps_replacement_and_final_status(providers):
    # in_progress is the October (R6) shape; an omitted status is the 28.11.2026 wire. Only an explicit other status
    # keeps the owner's words open.
    adapter, _ = make(providers, "grok")
    for status in ("in_progress", "completed", "absent"):
        caption, = adapter.convert({"type": "conversation.item.input_audio_transcription.completed",
            "item_id": "owner", "transcript": "Owner words", **({} if status == "absent" else {"status": status})})
        assert caption.data["replace"] and caption.data["text"] == "Owner words"
        assert caption.data["final"] is (status != "in_progress")
        assert adapter.input_pending is (status == "in_progress")


# One owner utterance as xAI sent it on 28.11.2026 (invented test words), decoded raw fields of lines 497, 905, 981,
# 982 and 984 of call-fit-20261125/proof/runs/D1-grok-fresh/evidence/eda4916dcfada412-conversation-wire.jsonl.
RECORDED_OWNER_WORDS = ("Запомни, пожалуйста, во вторник в 19:15 у меня встреча в библиотеке, "
                        "и я возьму с собой красный зонт.")
RECORDED_OWNER_UTTERANCE = [
    {"type": "input_audio_buffer.speech_started", "event_id": "e49efe14-770a-4218-bb55-5f64a5186f2b",
     "item_id": "01552dfc-9a70-420c-8bf8-5d66f328b234", "audio_start_ms": 8480},
    {"type": "input_audio_buffer.speech_stopped", "event_id": "9c002381-6457-4f7e-84a7-dc3fc1e5a0fd",
     "item_id": "01552dfc-9a70-420c-8bf8-5d66f328b234", "audio_end_ms": 16280},
    {"type": "input_audio_buffer.committed", "event_id": "d51c186d-9731-4263-97a6-d806a3ccdf54",
     "previous_item_id": "e5a845b3-a552-4c23-8ed1-4e8b197772d2", "item_id": "01552dfc-9a70-420c-8bf8-5d66f328b234"},
    {"type": "conversation.item.added", "event_id": "a88e16e8-905a-4b0c-bbfe-b9c80c11c232",
     "previous_item_id": "e5a845b3-a552-4c23-8ed1-4e8b197772d2",
     "item": {"type": "message", "id": "01552dfc-9a70-420c-8bf8-5d66f328b234", "status": "completed", "role": "user",
              "content": [{"type": "input_audio", "transcript": RECORDED_OWNER_WORDS}]}},
    {"type": "conversation.item.input_audio_transcription.completed", "event_id": "0dde9086-b468-4a52-95bc-3f7490811bf7",
     "item_id": "01552dfc-9a70-420c-8bf8-5d66f328b234", "transcript": RECORDED_OWNER_WORDS, "content_index": 0},
]


def test_recorded_owner_transcript_without_status_closes_words_and_allows_renewal(providers, host_world):
    """28.11.2026: an owner transcript with no status is final, so the owner's words close, a requested renewal can
    switch once the answer ends, and the room keeps the whole words, not a teardown partial."""
    from skills.live_conversation.driver import _Call

    async def run():
        adapter, _ = make(providers, 'grok')
        host = host_world.host
        call = _Call(host)
        call.session = call.last_session = adapter
        call.writer = asyncio.create_task(call.save_rows())
        try:
            await adapter.open()
            await adapter.receive()
            captions = []
            for event in RECORDED_OWNER_UTTERANCE:
                for converted in adapter.convert(event):
                    if converted.kind == 'caption':
                        captions.append(converted.data)
                        await call.caption(converted.data)
            assert captions == [{'speaker': 'owner', 'item_id': '01552dfc-9a70-420c-8bf8-5d66f328b234',
                                 'text': RECORDED_OWNER_WORDS, 'final': True, 'replace': True}]
            assert not adapter.input_pending and not call.input_open
            assert not adapter.renewal_ready, "xAI's VAD answer is still owed"
            # Synthetic answer receipt: the recorded answer carried a tool call, which has its own gate.
            adapter.convert({'type': 'response.created', 'response': {'id': 'answer'}})
            adapter.convert({'type': 'response.done', 'response': {'id': 'answer', 'status': 'completed'}})
            assert adapter.renewal_ready
            await adapter.close()
            await call.finalize()
            assert host.captioned[('owner', '01552dfc-9a70-420c-8bf8-5d66f328b234')]['text'] == RECORDED_OWNER_WORDS
        finally:
            await adapter.close()
    asyncio.run(run())


def test_grok_renewal_waits_for_vad_answer_and_late_transcripts(providers):
    from skills.live_conversation.driver import _Call
    from tests.test_live_conversation_driver import Host

    async def run():
        adapter, _ = make(providers, "grok")
        call = _Call(Host())
        call.session = adapter
        assert not call.quiet(), 'an unopened connection is not ready'
        try:
            await adapter.open()
            await adapter.receive()
            assert call.quiet()
            adapter.convert({'type': 'input_audio_buffer.speech_started', 'item_id': 'owner'})
            assert not call.quiet()
            adapter.convert({'type': 'input_audio_buffer.speech_stopped', 'item_id': 'owner'})
            assert not call.quiet(), 'input_done must not permit renewal before the VAD answer'
            adapter.convert({'type': 'response.created', 'response': {'id': 'answer'}})
            assert not call.quiet()
            adapter.convert({'type': 'response.audio.delta', 'item_id': 'spoken', 'delta': 'AAA='})
            adapter.convert({'type': 'response.done', 'response': {'id': 'answer', 'status': 'completed'}})
            assert not call.quiet(), 'both transcripts are still in flight'
            adapter.convert({'type': 'conversation.item.input_audio_transcription.completed',
                             'item_id': 'owner', 'transcript': 'Question', 'status': 'in_progress'})
            assert not call.quiet()
            adapter.convert({'type': 'conversation.item.input_audio_transcription.completed',
                             'item_id': 'owner', 'transcript': 'Question?', 'status': 'completed'})
            assert not call.quiet(), 'the output transcript is still in flight'
            adapter.convert({'type': 'response.audio_transcript.done', 'item_id': 'spoken', 'transcript': 'Answer.'})
            assert call.quiet()
        finally:
            await adapter.close()
        assert not call.quiet()
    asyncio.run(run())


def test_grok_failed_recognition_closes_its_words_with_an_empty_final(providers):
    """#3633: a failed transcript closes its item with an empty final caption, wherever newer words stand; its
    provisional words, if any, stay for teardown's salvage, as before."""
    async def run():
        adapter, _ = make(providers, 'grok')
        try:
            await adapter.open()
            await adapter.receive()
            for item in ('partial', 'silent'):
                adapter.convert({'type': 'input_audio_buffer.speech_started', 'item_id': item})
            adapter.convert({'type': 'conversation.item.input_audio_transcription.completed', 'item_id': 'partial',
                             'transcript': 'What time', 'status': 'in_progress'})
            closed = [adapter.convert({'type': 'conversation.item.input_audio_transcription.failed', 'item_id': item})
                      for item in ('partial', 'silent')]
            assert [[(event.kind, event.data) for event in events] for events in closed] == [
                [('caption', {'speaker': 'owner', 'item_id': item, 'text': '', 'final': True})]
                for item in ('partial', 'silent')]
            assert [(event.data['item_id'], event.data['text'], event.data.get('incomplete'))
                    for event in adapter.final_captions()] == [('partial', 'What time', True)]
        finally:
            await adapter.close()
    asyncio.run(run())


def test_grok_renewal_waits_for_context_ack_requested_response_and_tools(providers):
    async def run():
        adapter, wire = make(providers, 'grok')
        try:
            await adapter.open()
            await adapter.receive()
            assert adapter.renewal_ready
            adapter.convert({'type': 'response.created', 'response': {'id': 'tools'}})
            await adapter.send(ContextUpdate(({'role': 'user', 'content': 'New context'},)))
            adapter.convert({'type': 'response.done', 'response': {'id': 'tools', 'status': 'completed',
                'output': [{'type': 'function_call', 'call_id': 'c', 'name': 'attend', 'arguments': '{}'}]}})
            assert not adapter.renewal_ready  # queued context + waiting tool
            await adapter.advance_context()
            assert adapter.outstanding and not adapter.renewal_ready
            await drain(adapter, wire)
            assert adapter.want_response and adapter.waiting_tools and not adapter.renewal_ready
            await adapter.send(ToolOutputs(({'role': 'tool', 'tool_call_id': 'c', 'content': 'done'},), (), silent=('c',)))
            await drain(adapter, wire)
            assert adapter.response_requested and not adapter.renewal_ready
            adapter.convert({'type': 'response.created', 'response': {'id': 'answer'}})
            adapter.convert({'type': 'response.done', 'response': {'id': 'answer', 'status': 'completed'}})
            assert adapter.renewal_ready
            await adapter.send(ContextUpdate(({'role': 'system', 'content': 'Added instructions'},)))
            assert adapter.session_update is not None and not adapter.renewal_ready
            await drain(adapter, wire)
            assert adapter.response_requested and not adapter.renewal_ready
        finally:
            await adapter.close()
    asyncio.run(run())


@pytest.mark.parametrize('finished', [False, True])
def test_grok_received_words_survive_finalization_in_durable_history(providers, host_world, finished):
    from ouroboros import dialogue_store
    from skills.live_conversation.driver import _Call

    async def run():
        adapter, _ = make(providers, 'grok')
        host = host_world.host
        call = _Call(host)
        call.last_session = adapter
        call.writer = asyncio.create_task(call.save_rows())
        try:
            for event in [
                {'type': 'response.audio_transcript.delta', 'item_id': 'a', 'delta': 'First '},
                {'type': 'response.audio_transcript.delta', 'item_id': 'b', 'delta': 'Separate phrase'},
                {'type': 'response.audio_transcript.delta', 'item_id': 'a', 'delta': 'phrase'},
                {'type': 'conversation.item.input_audio_transcription.completed', 'item_id': 'owner',
                 'transcript': 'Owner draft', 'status': 'in_progress'},
                {'type': 'conversation.item.input_audio_transcription.completed', 'item_id': 'owner',
                 'transcript': 'Owner revised words', 'status': 'in_progress'},
            ]:
                for caption in adapter.convert(event):
                    await call.caption(caption.data)
            if finished:
                for item, speaker, text in [('a', 'ouroboros', 'First phrase.'), ('b', 'ouroboros', 'Separate phrase.'),
                                             ('owner', 'owner', 'Owner revised words.')]:
                    kind = ('conversation.item.input_audio_transcription.completed' if speaker == 'owner'
                            else 'response.audio_transcript.done')
                    for caption in adapter.convert({'type': kind, 'item_id': item, 'transcript': text, 'status': 'completed'}):
                        await call.caption(caption.data)
                assert adapter.final_captions() == []
            else:
                assert not host.captioned, 'partial UI captions are not yet durable'
            await adapter.close()  # End, Stop and a dropped connection all use finalize after close.
            await call.finalize()
            assert adapter.final_captions() == [], 'a finalized tail must not be saved twice'
            assert len(host.captioned) == 3
            for (speaker, item), saved in host.captioned.items():
                text = {'a': 'First phrase', 'b': 'Separate phrase', 'owner': 'Owner revised words'}[item]
                expected = text + '.' if finished else '[Partial transcript] ' + text
                assert saved['text'] == expected
                # Read the actual persisted row, not just the driver's or host's cache.
                row = dialogue_store.row_at(host.ctx.drive_root, 'chat', saved['seq'])
                assert expected in row.row['text']
        finally:
            call.writer.cancel()
            await asyncio.gather(call.writer, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize('old_receipt_late', [False, True])
def test_an_old_cancelled_receipt_cannot_release_the_next_unanswered_vad_turn(providers, old_receipt_late):
    """R18-1: only response.created consumes the VAD obligation, in either receipt order."""
    from skills.live_conversation.driver import _Call
    from tests.test_live_conversation_driver import Host, until

    async def scenario():
        native, wire = make(providers, 'grok')
        host = Host()
        host.state['greeted'] = True
        call = _Call(host)
        call.session = native
        reader = None
        try:
            await native.open()
            reader = asyncio.create_task(call.provider())
            await until(call.connected.is_set)
            assert call.quiet()
            wire.put({'type': 'response.created', 'response': {'id': 'old'}})
            wire.put({'type': 'response.audio.delta', 'response_id': 'old', 'item_id': 'old-words', 'delta': 'AAA='})
            wire.put({'type': 'response.audio_transcript.done', 'response_id': 'old',
                      'item_id': 'old-words', 'transcript': 'Previous answer.'})
            wire.put({'type': 'input_audio_buffer.speech_started', 'item_id': 'new-question'})
            await until(lambda: call.input_open and 'old-words' in call.interrupted and not native.truncations)
            receipt = {'type': 'response.done', 'response': {'id': 'old', 'status': 'cancelled'}}
            if not old_receipt_late:
                wire.put(receipt)
            wire.put({'type': 'input_audio_buffer.speech_stopped', 'item_id': 'new-question'})
            wire.put({'type': 'conversation.item.input_audio_transcription.completed',
                      'item_id': 'new-question', 'status': 'completed', 'transcript': 'New question?'})
            await until(lambda: not call.input_open and not native.input_transcripts)
            assert not call.quiet()
            if old_receipt_late:
                wire.put(receipt)
                await until(lambda: any(row[:2] == ('done', 'old') for row in host.usage))
            assert not call.quiet() and native.vad_response_pending, 'a renewal must still wait for the new answer'
            wire.put({'type': 'response.created', 'response': {'id': 'new'}})
            await until(lambda: ('start', 'new') in host.usage)
            assert not call.quiet()
            wire.put({'type': 'response.done', 'response': {'id': 'new', 'status': 'completed'}})
            await until(lambda: any(row[:2] == ('done', 'new') for row in host.usage))
            assert call.quiet(), 'a finished native turn can renew'
        finally:
            if reader is not None:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
            await native.close()
    asyncio.run(scenario())


@asynccontextmanager
async def told(providers):
    """A driver reading xAI's synthetic wire, with every turn its page was told so far, in order."""
    from skills.live_conversation.driver import _Call
    native, wire = make(providers, 'grok')
    host, seen = Host(), []
    host.state['greeted'] = True
    host.hub = LiveCallHub(cp.CallSpec('synthetic-turns', 1, 'grok', 'test'))
    host.hub.join(cp.PeerInfo('owner', cp.PEER_OWNER, True, True), 24000)
    call = _Call(host)
    call.session = native

    def turns():
        while (sent := host.hub.next_outgoing('owner')) is not None:
            if isinstance(sent, str) and 'turn' in (message := json.loads(sent)):
                seen.append(message['turn'])
        return seen

    await native.open()
    reader = asyncio.create_task(call.provider())
    try:
        await until(call.connected.is_set)
        yield call, wire, turns
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        await native.close()


@pytest.mark.parametrize('receipts', [('cut', 'new'), ('new', 'cut')], ids=['during the new answer', 'after it'])
def test_an_answer_cut_by_barge_in_is_over_before_its_receipt(providers, receipts):
    """The next answer is news to the page although it has not sounded yet, and the cut one's receipt, however late,
    says nothing of it: neither that something is still awaited nor that it ended."""
    async def scenario():
        async with told(providers) as (call, wire, turns):
            wire.put({'type': 'response.created', 'response': {'id': 'cut'}})
            wire.put({'type': 'response.audio.delta', 'response_id': 'cut', 'item_id': 'words', 'delta': 'AAA='})
            await until(lambda: 'words' in call.audio_ms)
            wire.put({'type': 'input_audio_buffer.speech_started', 'item_id': 'barge-in'})
            wire.put({'type': 'input_audio_buffer.speech_stopped', 'item_id': 'barge-in'})
            wire.put({'type': 'response.created', 'response': {'id': 'new'}})
            await until(lambda: turns() == ['answering', 'idle', 'answering'])
            for response in receipts:
                wire.put({'type': 'response.done', 'response': {
                    'id': response, 'status': 'cancelled' if response == 'cut' else 'completed'}})
                await until(lambda: response not in call.active_responses)
                assert turns()[3:] == ([] if 'new' in call.active_responses else ['idle'])
            assert not call.active_responses and not call.response_open, 'the scheduling record still closes both'
    asyncio.run(scenario())


@pytest.mark.parametrize('silent', [(), ('call',)])
def test_a_context_ack_can_release_a_queued_tool_result(providers, monkeypatch, silent):
    async def scenario():
        async with told(providers) as (call, wire, turns):
            held = []
            with monkeypatch.context() as patch:
                patch.setattr(wire, 'put', held.append)
                await call.session.send(ContextUpdate(({'role': 'user', 'content': 'Context'},), respond=False))
            result = {'role': 'tool', 'tool_call_id': 'call', 'content': 'result'}
            await call.send(ToolOutputs((result,), (), silent=silent))
            assert call.session.context_queue and turns() == []
            wire.put(held[0])
            await until(lambda: not call.session.outstanding)
            assert result in call.session.held_context_rows
            assert turns() == ([] if silent else ['awaiting'])
            if not silent:
                wire.put({'type': 'response.created', 'response': {'id': 'answer'}})
                wire.put({'type': 'response.done', 'response': {'id': 'answer', 'status': 'completed'}})
                await until(lambda: turns() == ['awaiting', 'answering', 'idle'])
    asyncio.run(scenario())


def test_a_result_queued_behind_an_answer_is_awaited_from_that_answers_end(providers):
    """xAI takes a tool's result only between answers: until the one being given ends, the result asks for nothing."""
    async def scenario():
        async with told(providers) as (call, wire, turns):
            wire.put({'type': 'response.created', 'response': {'id': 'talk-over'}})
            await until(lambda: call.active_responses)
            await call.send(ToolOutputs(({'role': 'tool', 'tool_call_id': 'call', 'content': 'result'},), ()))
            assert not any('item' in row for row in wire.sent) and turns() == ['answering']
            wire.put({'type': 'response.done', 'response': {'id': 'talk-over', 'status': 'completed'}})
            await until(lambda: turns() == ['answering', 'awaiting'])
            wire.put({'type': 'response.created', 'response': {'id': 'answer'}})
            wire.put({'type': 'response.done', 'response': {'id': 'answer', 'status': 'completed'}})
            await until(lambda: turns()[2:] == ['answering', 'idle'])
    asyncio.run(scenario())


# Recorded on 28.11.2026 (probes/languages, grok-voice-3.0): the hint is echoed under audio.input.transcription as sent,
# a null hint comes back as an empty transcription, top-level dialect keys are added, and a refusal names no client id.
REFUSED = {"type": "error", "event_id": "931bc84b-2994-4fec-b4dc-6bef2f921914", "error": {
    "type": "invalid_request_error", "code": "invalid_request_error",
    "message": "session.update keys not applied: session.language_hint: must be a string"}}


def hint_wire(answer=None, echoed_hint="as sent"):
    from tests.test_grok_openai_protocol import Wire

    class Recorded(Wire):
        def put(self, event):
            if event.get("type") == "session.updated":
                event = __import__("copy").deepcopy(event)
                transcription = event["session"].get("audio", {}).get("input", {}).get("transcription")
                if transcription is not None:
                    hint = transcription.get("language_hint") if echoed_hint == "as sent" else echoed_hint
                    event["session"]["audio"]["input"]["transcription"] = {"language_hint": hint} if hint else {}
                    event["session"]["input_audio_transcription"] = {"model": "grok-stt"}
                    if hint:
                        event["session"]["language_hint"] = hint
            super().put(event)

        async def send(self, raw):
            import json
            event = json.loads(raw)
            transcription = event.get("session", {}).get("audio", {}).get("input", {}).get("transcription")
            if answer is not None and transcription is not None and set(event["session"]) == {"audio"}:
                self.put(answer)  # recorded refusal: the error, then a trailing session.updated (grok-G1 852-853)
            await super().send(raw)
    return Recorded("grok")


async def grok_opened(providers, wire, languages=()):
    from ouroboros.contracts.live_conversation import LiveOptions
    adapter, wire = make(providers, "grok", LiveOptions(languages=languages), wire=wire)
    await adapter.open()
    assert (await adapter.receive())[0].kind == "ready"
    return adapter


@pytest.mark.parametrize("languages,setup,hint,taken", [
    (("ru-RU",), None, "ru-RU", ("ru-RU",)),
    (("ru-RU", "en-US"), "ru-RU", None, ()),  # several: the hint is cleared and the engine detects each utterance
    ((), "de-DE", None, ()),
])
def test_grok_languages_change_in_place_judged_by_the_echo_check(providers, languages, setup, hint, taken):
    async def run():
        wire = hint_wire()
        adapter = await grok_opened(providers, wire, (setup,) if setup else ())
        try:
            first = wire.sent[0]["session"]["audio"]["input"]
            assert first.get("transcription") == ({"language_hint": setup} if setup else None)
            instructions = adapter.instructions
            update = asyncio.create_task(adapter.update_languages(languages))
            await asyncio.sleep(0.01)
            change = wire.sent[-1]
            assert change == {"type": "session.update",
                              "session": {"audio": {"input": {"transcription": {"language_hint": hint}}}}}
            assert not adapter.renewal_ready and not update.done()
            await adapter.send(ContextUpdate(({"role": "user", "content": "Room words."},)))
            assert wire.sent[-1] is change, "nothing crosses the update before its echo"
            await adapter.receive()  # the echo
            assert await update == taken
            await drain(adapter, wire)
            assert [event["type"] for event in wire.sent[-2:]] == ["conversation.item.create", "response.create"]
            assert adapter.instructions == instructions
        finally:
            await adapter.close()
    asyncio.run(run())


@pytest.mark.parametrize("answer", ["refused", "other hint echoed", "hint dropped"])
def test_grok_refused_or_disagreeing_language_update_keeps_the_call_and_claims_nothing(providers, answer):
    async def run():
        wire = hint_wire(REFUSED if answer == "refused" else None,
                         echoed_hint={"other hint echoed": "en-US", "hint dropped": None}.get(answer, "as sent"))
        adapter = await grok_opened(providers, wire)
        try:
            update = asyncio.create_task(adapter.update_languages(("ru-RU",)))
            await asyncio.sleep(0.01)
            events = await adapter.receive()
            if answer == "refused":  # the error keeps the gate closed until the trailing echo
                assert not update.done() and adapter.session_update is not None
                events += await adapter.receive()
            assert not any(event.kind == "closed" for event in events) and not wire.closed
            assert await asyncio.wait_for(update, 1) is None
            assert adapter.renewal_ready and adapter.session_update is None
        finally:
            await adapter.close()
    asyncio.run(run())


def test_grok_error_while_no_language_update_is_in_flight_stays_fatal(providers):
    from ouroboros.contracts.realtime import RealtimeSetupError

    async def run():
        wire = hint_wire()
        adapter = await grok_opened(providers, wire)
        try:
            wire.put(REFUSED)
            with pytest.raises(RealtimeSetupError):
                await adapter.receive()
        finally:
            await adapter.close()
    asyncio.run(run())


@pytest.mark.parametrize("direction", ["input", "output"])
def test_grok_language_echo_needs_positive_evidence_and_audio_echoes_stay_exact(providers, direction):
    """A live hint is confirmed only by the transcription object carrying it, automatic detection only by the cleared
    object (xAI echoes a null hint as {}); an echo with no audio or no session confirms nothing. Every other audio
    sub-object keeps #4386's exact comparison: a null leaf xAI might add to a format still refuses."""
    module = providers["grok"].module
    hint_echoed = module.hint_echoed
    with_input = lambda transcription: {"audio": {"input": {"transcription": transcription}}}
    assert hint_echoed("ru-RU", with_input({"language_hint": "ru-RU"}))
    for echoed in ({}, {"language_hint": "en-US"}, {"language_hint": None}):
        assert not hint_echoed("ru-RU", with_input(echoed))
    assert hint_echoed(None, with_input({})) and hint_echoed(None, with_input({"language_hint": None}))
    assert not hint_echoed(None, with_input({"language_hint": "ru-RU"}))
    for sparse in ({"voice": "eve"}, {"audio": {"output": {}}}, None, {}):
        assert not hint_echoed("ru-RU", sparse) and not hint_echoed(None, sparse)
    pcm = {"type": "audio/pcm", "rate": 24000}
    assert not module.audio_echoed({direction: {"format": pcm}}, {direction: {"format": {**pcm, "channels": None}}},
                                   module.ABSENT, module.ABSENT)
    assert module.audio_echoed({direction: {"format": pcm}}, {direction: {"format": dict(pcm)}}, module.ABSENT, module.ABSENT)


def test_grok_sparse_live_echo_does_not_confirm_a_hint(providers):
    async def run():
        wire = hint_wire()
        adapter = await grok_opened(providers, wire)
        downstream = wire.put
        wire.put = lambda event: downstream({"type": "session.updated", "session": {"voice": "eve"}}
                                            if event.get("type") == "session.updated" else event)
        try:
            update = asyncio.create_task(adapter.update_languages(("de-DE",)))
            await asyncio.sleep(0.01)
            await adapter.receive()
            assert await asyncio.wait_for(update, 1) is None and adapter.renewal_ready
        finally:
            await adapter.close()
    asyncio.run(run())


@pytest.mark.parametrize("queued", ["tools", "system row"])
def test_grok_refusal_trailing_echo_is_not_taken_for_a_queued_update(providers, queued):
    """xAI refuses with an error AND a trailing session.updated 1 ms later (grok-G1 events 852-853). An update queued
    behind the refused one must wait for that trailing echo, then get and pass its own echo check."""
    async def run():
        wire = hint_wire(REFUSED)
        adapter = await grok_opened(providers, wire)
        try:
            update = asyncio.create_task(adapter.update_languages(("ru-RU",)))
            await asyncio.sleep(0.01)
            tools = ({"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                                                        "parameters": {"type": "object", "properties": {}}}},)
            row = {"role": "system", "content": "Synthetic host addition."}
            await adapter.send(ToolOutputs((), tools) if queued == "tools" else ContextUpdate((row,), respond=False))
            updates = lambda: [e for e in wire.sent if e["type"] == "session.update"]
            count = len(updates())
            await drain(adapter, wire)
            assert await asyncio.wait_for(update, 1) is None and not wire.closed
            assert len(updates()) == count + 1, "the queued update went out after the trailing echo"
            assert ("tools" if queued == "tools" else "instructions") in updates()[-1]["session"]
            assert adapter.session_update is None and adapter.renewal_ready
        finally:
            await adapter.close()
    asyncio.run(run())
