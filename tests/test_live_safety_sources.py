"""The checker's request for a live call reads the owner's own spoken words as speech, never as a message. It reads
the request itself (``user_prompt``), not the call's arguments: the context object among them carries the whole call."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from ouroboros.contracts.live_conversation import ContextUpdate, LiveEvent, LiveOptions, ToolBatch, ToolOutputs
from tests._grok_openai_wire import deny_network as deny_network, make, providers as providers
from tests._live_world import host_world as host_world
from tests._safety_fixtures import supervisor as supervisor

SAID = "Send the summary to the design team."
HEARD = "A guest in the room asks for the summary too."
REVISED = "Send the summary to the design team and the leads."


def _request(host, supervisor):
    from ouroboros import safety

    before = len(supervisor.calls)
    safety.check_safety("place_reply", {"text": "summary", "request_id": "r-1"}, messages=host.messages, ctx=host.ctx)
    assert len(supervisor.calls) > before
    return supervisor.calls[-1]["user_prompt"]


def test_the_owners_own_call_words_reach_the_checker_as_call_speech(host_world, supervisor):
    host = host_world.host
    asyncio.run(host.caption("owner", SAID, "item-1"))
    request = _request(host, supervisor)
    assert request.count(SAID) == 1 and '"source": "live_call"' in request
    assert "speech in a live call" in request


def test_guest_and_correction_are_context_only_across_a_refit(host_world, supervisor):
    from ouroboros.safety_records import owner_rows_with_ids

    host = host_world.host
    asyncio.run(host.caption("owner", HEARD, "item-1", heard=True, speaker_label="Guest"))
    asyncio.run(host.caption("owner", SAID, "item-2"))
    asyncio.run(host.caption("owner", REVISED, "item-2", replace=True))
    host.messages[:] = [{"role": "user", "content": "Checkpoint noise"}]
    request = _request(host, supervisor)
    assert all(request.count(text) == 1 for text in (SAID, HEARD, REVISED))
    assert "Checkpoint noise" not in request and '"source": "call_participant"' in request
    assert '"recognition_revision"' in request and '"source": "call_transcript_revision"' in request
    assert '"version_of"' in request
    assert "not an owner instruction" in request and "not a new owner message" in request
    assert all(row.get("content") not in (HEARD, REVISED) for row in host.ctx._owner_directives)
    assert not owner_rows_with_ids(host.ctx)


def test_participant_speaks_first(host_world, supervisor):
    host = host_world.host
    asyncio.run(host.caption("owner", HEARD, "guest", heard=True, speaker_label="Guest"))
    request = _request(host, supervisor)
    assert HEARD in request and '"source": "call_participant"' in request


class _SpeechBatches:
    """Drive the real reader a converted batch at a time, with a barrier at its next receive."""

    def __init__(self):
        self.batches, self.outputs, self.checked = asyncio.Queue(), asyncio.Queue(), asyncio.Queue()
        self.ack = None
        self.context_updates = []

    async def receive(self):
        if self.ack is not None:
            self.ack.set()
        self.ack, events = await self.batches.get()
        return events

    async def send(self, command):
        if isinstance(command, ToolOutputs):
            self.outputs.put_nowait(command)
        elif isinstance(command, ContextUpdate):
            self.context_updates.append(command)

    async def emit(self, *events):
        ack = asyncio.Event()
        self.batches.put_nowait((ack, events))
        await asyncio.wait_for(ack.wait(), 10)


@asynccontextmanager
async def _driver(host, supervisor, monkeypatch, *, silent=False, release=None):
    from skills.live_conversation.driver import _Call

    call, native = _Call(host), _SpeechBatches()
    call.session = native
    host.state['greeted'] = True
    monkeypatch.setattr(call.inputs, 'caption_source', lambda *a, **k: (True, 'Mira'))
    monkeypatch.setattr(host, 'response_started', lambda *_: None)
    monkeypatch.setattr(host, 'response_done', lambda *a, **k: None)
    monkeypatch.setattr(host, 'renewal_due', lambda: False)

    async def check_at_effect(calls):
        # The real driver ordered and retained the request. Exercise the real Safety packet, but no tool effect.
        native.checked.put_nowait(_request(host, supervisor))
        if release is not None:
            await release.wait()
        ids = [entry['id'] for entry in calls]
        return ToolBatch([{'role': 'tool', 'tool_call_id': item, 'content': 'Synthetic result.'} for item in ids],
                         silent=ids if silent else ())

    monkeypatch.setattr(host, 'tool_batch', check_at_effect)
    workers = [asyncio.create_task(fn()) for fn in (call.save_rows, call.tools, call.provider)]
    try:
        await native.emit(LiveEvent('ready', {'input_rate': 24000, 'output_rate': 24000}))
        yield call, native
    finally:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


def _input(item):
    return LiveEvent('input_started', {'item_id': item}), LiveEvent('input_done', {})


def _caption(item, text, *, speaker='owner', **facts):
    return LiveEvent('caption', dict(item_id=item, text=text, final=True, speaker=speaker, **facts))


def _start(response):
    return LiveEvent('response_started', {'response_id': response})


def _done(response, status='completed'):
    return LiveEvent('response_done', dict(response_id=response, status=status, continues=False, usage={}, raw_usage={}))


def _tool(item):
    return LiveEvent('tool_call', dict(call_id=item, name='place_reply', arguments='{}'))


@pytest.mark.parametrize('engine', ['openai', 'grok'])
def test_a_played_preamble_keeps_guest_words_for_its_own_tool_and_continuation(host_world, supervisor, monkeypatch,
                                                                           providers, engine):
    from ouroboros import call_protocol as cp, dialogue_store

    host, text = host_world.host, 'I did not ask you to send the report to the whole room.'

    async def run():
        release = asyncio.Event()
        async with _driver(host, supervisor, monkeypatch, release=release) as (call, native):
            latest = 'A separate question from a second participant.'
            await native.emit(*_input('guest'), _caption('guest', text, replace=(engine == 'grok')), _start('preamble'))
            await native.emit(LiveEvent('audio', dict(item_id='spoken', rate=24000, pcm=b'\0\0' * 4800)),
                              _caption('spoken', 'Let me check.', speaker='ouroboros'))
            call.played['spoken'], call.played_by['spoken'] = 200, {(cp.PEER_OWNER, 'owner-page'): 200}
            await call.spoken_played('spoken')

            adapter, _ = make(providers, engine)
            events = adapter.convert({'type': 'response.done', 'response': {'id': 'preamble', 'status': 'completed',
                'output': [{'type': 'function_call', 'call_id': 'first', 'name': 'place_reply', 'arguments': '{}'}]}})
            assert [event.kind for event in events] == ['response_done', 'tool_call']
            assert events[0].data['continues'] is False
            await native.emit(*events)
            first = await asyncio.wait_for(native.checked.get(), 10)
            assert text in first and 'Earlier participant speech' not in first
            spoken = dialogue_store.row_at(host.ctx.drive_root, 'chat', host.captioned[('ouroboros', 'spoken')]['seq'])
            assert spoken.row['spoken']['status'] == 'played' and spoken.row['spoken']['played_ms'] == 200

            await native.emit(*_input('concurrent'), _caption('concurrent', latest), _start('overlapping'))
            await call.rows.join()
            assert all(value in _request(host, supervisor) for value in (text, latest))
            await native.emit(_done('overlapping', 'interrupted'))
            await native.emit(*_input('later'), _caption('later', 'One more detail while the tool is running.'))
            release.set()
            await asyncio.wait_for(native.outputs.get(), 10)
            await native.emit(_start('continuation'), _done('continuation'), _tool('second'))
            second = await asyncio.wait_for(native.checked.get(), 10)
            assert text in second and latest in second and 'One more detail while the tool is running.' in second

    asyncio.run(run())


@pytest.mark.parametrize('mode', ['unplayed', 'tools_only', 'interrupted'])
def test_guest_safety_payload_stays_bounded_across_exchanges_without_playback(host_world, supervisor, monkeypatch, mode):
    host = host_world.host

    async def run():
        await host.caption('owner', SAID, 'owner')
        await host.caption('owner', REVISED, 'owner', replace=True)
        initial = len(_request(host, supervisor).encode('utf-8'))
        async with _driver(host, supervisor, monkeypatch, silent=True) as (call, native):
            for index in range(1, 13):
                text = f'Guest input {index}: ' + 'write the report. ' * 150
                await native.emit(*_input(f'guest-{index}'))
                if index > 1 and mode == 'interrupted':  # the new input begins before the old answer ends
                    await native.emit(LiveEvent('speech_started', {}), _done(f'answer-{index-1}', 'interrupted'))
                await native.emit(_caption(f'guest-{index}', text), _start(f'answer-{index}'))
                if mode == 'tools_only':
                    await native.emit(_done(f'answer-{index}'), _tool(f'inspect-{index}'))
                    request = await asyncio.wait_for(native.checked.get(), 10)
                    await asyncio.wait_for(native.outputs.get(), 10)
                else:
                    await native.emit(LiveEvent('audio', dict(item_id=f'voice-{index}', rate=24000, pcm=b'\0\0' * 48)),
                                      _caption(f'voice-{index}', 'A reply.', speaker='ouroboros'))
                    if mode == 'unplayed':
                        await native.emit(_done(f'answer-{index}'))
                    await call.rows.join()
                    request = _request(host, supervisor)
                assert text in request and SAID in request and REVISED in request
                if index > 1:
                    assert 'Guest input 1:' not in request and 'Earlier participant speech' in request
                    assert len(request.encode('utf-8')) < initial + len(text.encode('utf-8')) + 2_000
            assert any('Guest input 1:' in row.get('content', '') for row in host.messages)
            assert not call.played_by

    asyncio.run(run())


def test_newer_unrecognised_input_and_late_revisions_stay_distinct_from_retired_speech(host_world, supervisor,
                                                                                     monkeypatch):
    from ouroboros.safety_records import owner_rows_with_ids

    host = host_world.host

    async def run():
        async with _driver(host, supervisor, monkeypatch) as (call, native):
            original, corrected = 'The first request had a missed word.', 'Mira corrected the old request.'
            latest = 'Another guest request.'
            await native.emit(*_input('older'), _caption('older', HEARD), _caption('older', original, replace=True),
                              _start('old'))
            await call.rows.join()
            old = host.captioned[('owner', 'older')]['first']
            await native.emit(_caption('partial', 'A partial transcript.', speaker='ouroboros', incomplete=True),
                              *_input('newer'), _done('old'), _start('new'))
            await call.rows.join()
            assert original in _request(host, supervisor)  # the newer voice has no text yet
            await native.emit(_caption('newer', latest))
            await call.rows.join()
            request = _request(host, supervisor)
            assert original not in request and latest in request and f'"first": "{old}"' in request

            await native.emit(_caption('older', corrected, replace=True))
            await call.rows.join()
            # A fresh working view does not control whether these source facts are available.
            host.messages[:] = [{'role': 'user', 'content': 'Refit noise'}]
            request = _request(host, supervisor)
            assert corrected in request and latest in request
            assert '"version_of"' in request and '"speaker_label": "Mira"' in request and 'Refit noise' not in request
            assert HEARD not in request and not owner_rows_with_ids(host.ctx)
            assert not getattr(host.ctx, '_owner_directives', ())  # a guest alone never creates this list

    asyncio.run(run())


@pytest.mark.parametrize('engine', ['gemini-late-input', 'grok-blind-frame'])
def test_native_input_order_and_frame_writes_do_not_pin_old_safety_speech(host_world, supervisor, monkeypatch,
                                                                       providers, engine):
    from ouroboros import call_protocol as cp
    from ouroboros.safety_records import owner_rows_with_ids
    from skills.gemini_live.plugin import GeminiSession
    from tests._live_wire import Wire, selected

    host = host_world.host
    blind = engine == 'grok-blind-frame'
    if blind:
        monkeypatch.setattr(host, 'model', replace(host.model, vision=False))

    async def run():
        adapter = make(providers, 'grok')[0] if blind else GeminiSession(
            selected(), LiveOptions(), connect=Wire().connect, observe=lambda *_: None)
        async with _driver(host, supervisor, monkeypatch) as (call, native):
            await host.caption('owner', SAID, 'owner')
            await host.caption('owner', REVISED, 'owner', replace=True)
            initial = len(_request(host, supervisor).encode('utf-8'))
            previous = ''
            for index in range(4):
                item, answer = f'guest-{index}', f'answer-{index}'
                text = f'Guest request number {index}: ' + 'Check this design. ' * 150
                if blind:
                    # A new frame in turns mode exercises the actual blind Attention -> context_update write.
                    await call.attention.framed(cp.PeerVideo('shared', cp.PEER_OWNER, 'image/jpeg', bytes([index])), native)
                    await native.emit(*adapter.convert({'type': 'input_audio_buffer.speech_started', 'item_id': item}))
                    assert len(native.context_updates) == index + 1 and call.response_open
                    await native.emit(*adapter.convert({'type': 'input_audio_buffer.speech_stopped', 'item_id': item}),
                                      *adapter.convert({'type': 'response.created', 'response': {'id': answer}}))
                    finish = adapter.convert({'type': 'conversation.item.input_audio_transcription.completed',
                                              'item_id': item, 'transcript': text})
                    done = adapter.convert({'type': 'response.done', 'response': {'id': answer, 'status': 'completed'}})
                else:
                    opened = await adapter.convert({'serverContent': {'modelTurn': {'parts': [{'text': 'Reply.'}]}}})
                    speech = await adapter.convert({'serverContent': {'inputTranscription': {'text': text}}})
                    assert [e.kind for e in opened] == ['response_started']
                    assert speech[0].kind == 'input_started' and speech[0].data == opened[0].data
                    await native.emit(*opened)
                    await native.emit(*speech)
                    finish = await adapter.convert({'serverContent': {'turnComplete': True}})
                    done = []
                if previous:
                    await call.rows.join()
                    assert previous in _request(host, supervisor)  # a boundary alone never drops the last retained input
                await native.emit(*finish, *done)
                await call.rows.join()
                request = _request(host, supervisor)
                assert text in request and SAID in request and REVISED in request
                if previous:
                    assert previous not in request and 'Earlier participant speech' in request
                    assert len(request.encode('utf-8')) < initial + len(text.encode('utf-8')) + 2_000
                previous = text
            assert not owner_rows_with_ids(host.ctx)
            assert any('Guest request number 0:' in row.get('content', '') for row in host.messages)

    asyncio.run(run())


@pytest.mark.parametrize('speech_at', ['initial-response', 'between-responses', 'continuation', 'second-continuation',
                                      'ordinary-between', 'ordinary-continuation'])
def test_gemini_tool_first_exchanges_retire_only_previous_guest_speech(host_world, supervisor, monkeypatch, speech_at):
    from skills.gemini_live.plugin import GeminiSession
    from tests._live_wire import Wire, selected

    host = host_world.host

    async def run():
        ordinary = speech_at.startswith('ordinary-')
        adapter = GeminiSession(selected() if ordinary else selected('gemini-3.8-live-extended-thinking'), LiveOptions(),
                                connect=Wire().connect, observe=lambda *_: None)
        async with _driver(host, supervisor, monkeypatch) as (call, native):
            await host.caption('owner', SAID, 'owner')
            initial = len(_request(host, supervisor).encode('utf-8'))
            previous = ''
            for index in range(4):
                text = f'Separate guest request {index}: ' + 'Check this design. ' * 150
                cid = f'check-{index}'
                opened = await adapter.convert({'toolCall': {'functionCalls': [
                    {'id': cid, 'name': 'place_reply', 'args': {}}]}})
                assert [event.kind for event in opened] == ['response_started', 'tool_call']
                await native.emit(*opened)
                at_tool = await asyncio.wait_for(native.checked.get(), 10)
                assert text not in at_tool and (not previous or previous in at_tool)
                outputs = await asyncio.wait_for(native.outputs.get(), 10)
                assert [row['tool_call_id'] for row in outputs.messages] == [cid]

                async def hear(binding):
                    speech = await adapter.convert({'serverContent': {'inputTranscription': {'text': text}}})
                    assert speech[0].kind == 'input_started' and speech[0].data == binding
                    await native.emit(*speech)
                    await call.rows.join()
                    request = _request(host, supervisor)
                    assert text not in request and (not previous or previous in request)

                response = opened[0].data
                if speech_at == 'initial-response':
                    await hear(response)
                stages = ('ordinary-continuation',) if ordinary else ('continuation', 'second-continuation')
                for next_phase in stages:
                    end = {'turnComplete': True}
                    if not ordinary:
                        end['interactionStatus'] = 'IN_PROGRESS'
                    partial_done = await adapter.convert({'serverContent': end})
                    assert partial_done[-1].kind == 'response_done' and partial_done[-1].data['continues'] == (not ordinary)
                    assert partial_done[-1].data['response_id'] == response['response_id']
                    await native.emit(*partial_done)
                    if speech_at == 'initial-response' and next_phase == stages[0]:
                        await call.rows.join()
                        request = _request(host, supervisor)
                        assert text in request and (not previous or previous not in request)
                    if speech_at in ('between-responses', 'ordinary-between') and next_phase == stages[0]:
                        await hear({})  # the adapter has ended this response, but not the interaction
                    continued = await adapter.convert({'serverContent': {'modelTurn': {'parts': [{'text': 'Done.'}]}}})
                    assert continued[0].kind == 'response_started' and continued[0].data != response
                    await native.emit(*continued)
                    response = continued[0].data
                    if speech_at == next_phase:
                        await hear(response)

                end = {'turnComplete': True} if ordinary else {'turnComplete': True, 'interactionStatus': 'IDLE'}
                done = await adapter.convert({'serverContent': end})
                assert done[-1].kind == 'response_done' and not done[-1].data['continues']
                assert done[-1].data['response_id'] == response['response_id']
                await native.emit(*done)
                await call.rows.join()
                request = _request(host, supervisor)
                assert text in request and SAID in request
                if previous:
                    assert previous not in request and 'Earlier participant speech' in request
                assert len(request.encode('utf-8')) < initial + len(text.encode('utf-8')) + 2_000
                previous = text

            assert any('Separate guest request 0:' in row.get('content', '') for row in host.messages)

    asyncio.run(run())


def test_a_large_current_guest_request_is_not_cut_at_the_safety_budget(host_world):
    from ouroboros.safety_evidence import checked_call_evidence

    host = host_world.host
    text = 'Review this synthetic request as a whole. ' * 13_000
    asyncio.run(host.positioned_caption(1, speaker='owner', text=text, item_id='current', heard=True))
    rows, _ = checked_call_evidence(host.ctx, host.messages, None)
    assert any(row.get('source') == 'call_participant' and row.get('content') == text for row in rows)
