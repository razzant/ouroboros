"""Feature driver contract tests: fake admitted ports, no provider or credentials."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import call_protocol as cp
from ouroboros.contracts.live_conversation import LiveEvent, LiveOptions, Respond, Video
from ouroboros.contracts.realtime import CatalogModel, RealtimeSetupError
from tests._grok_openai_wire import providers as providers
from tests._live_conversation_host import Host, Session, started, until
from tests._live_conversation_host import Hub as Hub
from tests._live_wire import Batch


def test_port_greeting_options_usage_and_context():
    async def scenario():
        host = Host()
        task, session = await started(host)
        try:
            options = host.options[0]
            assert isinstance(options, LiveOptions)
            assert (options.voice, options.pause, options.interruptions) == ('test-voice', 'long', False)
            assert (options.thinking, options.search) == ('', False)
            assert options.instructions.startswith('## Live calls')
            assert options.instructions.endswith(host.config.instructions)
            assert 'no languages recorded' in options.instructions
            # The model learns its engine and senses here, not in the owner-visible opening row.
            assert 'This call runs on Test; it hears speech and sees images' in options.instructions
            session.emit('ready', input_rate=24000, output_rate=24000, vision=False)
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.emit('response_started', response_id='r1')
            session.emit('response_done', response_id='r1', usage={'audio_output_tokens': 42},
                         raw_usage={'vendor': 42}, status='interrupted', continues=False)
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'context', 'text':'A peer observation'}))
            host.hub.events.append(cp.PeerVideo('peer', cp.PEER_OWNER, 'image/jpeg', b'fake-image'))
            await until(lambda: len(host.usage) == 2 and host.context and any(isinstance(x, Video) for x in session.sent))
            assert [x for x in session.sent if isinstance(x, Respond)] == [Respond(host.opening)]
            assert host.usage[-1] == ('done', 'r1', {'usage': {'audio_output_tokens':42}, 'raw_usage':{'vendor':42}, 'status':'interrupted'})
            assert 'not an owner instruction' in host.context[0]['content']
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
        assert not any(state[0] == cp.STATE_CLOSED for state in host.hub.states)
    asyncio.run(scenario())


@pytest.mark.parametrize('reason', ['host', 'refit', 'resume'])
def test_renewal_waits_for_a_quiet_boundary_and_greets_only_once(reason):
    async def scenario():
        host = Host()
        task, first = await started(host)
        try:
            first.emit('ready', input_rate=24000, output_rate=24000)
            first.emit('resumable', handle='old-handle')
            first.emit('resumable', handle='latest-handle')
            first.renewal_ready = False
            if reason == 'host': host.due = True
            else: first.emit('renew', within_s=2, reason='rotate', resume=reason == 'resume')
            await asyncio.sleep(.05)
            assert len(host.sessions) == 1
            first.renewal_ready = True
            await until(lambda: len(host.sessions) == 2)
            assert host.options[1].resume_handle == ('latest-handle' if reason == 'resume' else '')
            assert any(state[0] == cp.STATE_RECONNECTING for state in host.hub.states)
            second = host.sessions[1]
            second.emit('ready', input_rate=24000, output_rate=24000)
            await asyncio.sleep(.03)
            assert [x for x in first.sent if isinstance(x, Respond)] == [Respond(host.opening)]
            assert not any(isinstance(x, Respond) for x in second.sent)
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_resumable_close_ends_native_work_and_refit_discards_the_old_handle():
    async def scenario():
        host = Host()
        task, first = await started(host)
        first.emit('ready', input_rate=24000, output_rate=24000)
        first.emit('resumable', handle='old-conversation')
        first.emit('input_started')
        first.renewal_ready = False
        first.emit('closed', resumable=True, reason='rotate')
        try:
            await until(lambda: len(host.sessions) == 2)
            # A loss says "reconnecting" when it is read; the lost connection's teardown adds no reason of a planned switch.
            assert host.hub.states[-2:] == [(cp.STATE_RECONNECTING, 'provider_renewal'), (cp.STATE_RECONNECTING, '')]
            second = host.sessions[1]
            second.emit('ready', input_rate=24000, output_rate=24000)
            second.emit('renew', within_s=2, resume=False, reason='refit')
            await until(lambda: len(host.sessions) == 3)
            # A planned switch says it once, at consume's commitment (after the peers worker handed it over).
            assert host.hub.states[-2:] == [(cp.STATE_LIVE,), (cp.STATE_RECONNECTING, 'provider_renewal')], host.hub.states
            assert host.options[2].resume_handle == ''
            host.sessions[2].emit('closed', resumable=True, reason='lost-before-new-handle')
            with pytest.raises(RealtimeSetupError, match='provider_closed'):
                await asyncio.wait_for(task, 2)
            assert len(host.sessions) == 3
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_a_nonresumable_close_refuses_without_retry():
    async def scenario():
        host = Host()
        task, session = await started(host)
        session.emit('ready', input_rate=24000, output_rate=24000)
        session.emit('closed', reason='lost', resumable=False)
        with pytest.raises(RealtimeSetupError, match='provider_closed'):
            await asyncio.wait_for(task, 2)
        assert len(host.sessions) == 1
    asyncio.run(scenario())


def test_a_blind_engines_shared_screen_keeps_the_call_and_tells_the_voice_once(tmp_path):
    """A shared screen ended a blind engine's call (I1 opus-1); the owner's 27.10 answer is captions, so the call goes on."""
    async def scenario():
        host = Host()
        host.model = replace(host.model, vision=False)
        async def retain(data, mime, *, source=""):
            path = tmp_path / "frame.jpg"
            path.write_bytes(data)
            return str(path)
        host.retain_frame = retain
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            for _ in range(3):
                host.hub.events.append(cp.PeerVideo('peer', cp.PEER_OWNER, 'image/jpeg', b'fake-image'))
            await until(lambda: not host.hub.events)
            assert not host.context, "a frame cannot offer a turn"
            session.emit("input_started")
            await until(lambda: host.context)
            await asyncio.sleep(.05)
            assert not task.done() and not any(isinstance(x, Video) for x in session.sent)
            assert len(host.context) == 1 and 'This engine is blind' in host.context[0]['content']
            assert str(tmp_path / 'frame.jpg') in host.context[0]['content']
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_languages_are_validated_persisted_and_separate_for_each_binding(tmp_path):
    from skills.live_conversation.call_setup import record_call_languages, recorded_call_languages
    assert recorded_call_languages(tmp_path) == ()
    assert record_call_languages(tmp_path, ['ru-RU', 'en-us', 'ru-RU']) == ('ru-RU', 'en-US')
    assert record_call_languages(tmp_path, ['de-DE'], binding_id='binding-one') == ('de-DE',)
    assert recorded_call_languages(tmp_path) == ('ru-RU', 'en-US')
    assert recorded_call_languages(tmp_path, 'binding-one') == ('de-DE',)
    assert recorded_call_languages(tmp_path, 'binding-two') == ()
    for invalid in (['Russian'], ['en-US', 42], 'ru-RU'):
        with pytest.raises(ValueError): record_call_languages(tmp_path, invalid)
        assert recorded_call_languages(tmp_path) == ('ru-RU', 'en-US')
    assert record_call_languages(tmp_path, []) == ()
    assert recorded_call_languages(tmp_path) == ()


def install_tools(host, state_dir):
    import json
    from skills.live_conversation.call_setup import call_tools
    tools = {tool.name: tool for tool in call_tools(state_dir)}
    async def batch(calls):
        return Batch([{'role':'tool', 'tool_call_id':call['id'],
                 'content':await tools[call['function']['name']].handler(host, json.loads(call['function']['arguments']))}
                for call in calls], silent=[call['id'] for call in calls if tools[call['function']['name']].silent])
    host.tool_batch = batch
    return tools


class InPlaceSession(Session):
    """An engine that changes recognition in place answers with the tags it took, or None when it refused."""
    def __init__(self, answer):
        super().__init__()
        self.answer, self.asked = answer, []

    async def update_languages(self, languages):
        self.asked.append(languages)
        return self.answer(languages)


class NextConnectionSession(Session):
    """An engine that sets recognition only in a fresh connection's setup and says so."""
    languages_take_effect = 'next_connection'


@pytest.mark.parametrize('engine,languages,said,renews', [
    ('no method', ['ru-RU'], 'a short reconnection at the next pause applies it', True),
    ('next connection', ['ru-RU'], 'only when it starts a fresh connection for another reason, or on the next call', False),
    ('refuses', ['ru-RU'], 'a short reconnection at the next pause applies it', True),
    ('takes', ['ru-RU'], 'The engine accepted ru-RU for speech recognition now', False),
    ('takes', ['ru-RU', 'en-US'], 'takes one language at a time, so with several recorded it now detects', False),
])
def test_language_tool_takes_languages_in_place_or_renews_and_later_calls_start_with_record(
        tmp_path, engine, languages, said, renews):
    import json
    from ouroboros.contracts.live_conversation import ToolOutputs
    answers = {'refuses': lambda tags: None, 'takes': lambda tags: tags if len(tags) == 1 else ()}
    async def scenario():
        host = Host()
        host.model = replace(host.model, honours=frozenset({'languages'}))
        if engine != 'no method':
            host.make_session = (NextConnectionSession if engine == 'next connection'
                                 else lambda: InPlaceSession(answers[engine]))
        tools = install_tools(host, tmp_path)
        assert not tools['set_call_languages'].silent
        task, session = await started(host, state_dir=tmp_path)
        try:
            assert host.options[0].languages == ()
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.renewal_ready = False
            session.emit('response_done', response_id='tool-response', usage={}, raw_usage={}, status='completed', continues=True)
            session.emit('tool_call', call_id='lang', name='set_call_languages', arguments=json.dumps({'languages': languages}))
            await until(lambda: any(isinstance(x, ToolOutputs) for x in session.sent))
            outputs = next(x for x in session.sent if isinstance(x, ToolOutputs))
            assert outputs.silent == ()
            assert said in outputs.messages[0]['content']
            assert getattr(session, 'asked', [tuple(languages)]) == [tuple(languages)]
            assert host.state['languages'] == tuple(languages)  # any later connection carries the list
            # The result leaves the turn open: the engine answers it before the boundary that applies the languages.
            session.emit('response_started', response_id='after-languages')
            session.emit('response_done', response_id='after-languages', usage={}, raw_usage={}, status='completed')
            assert len(host.sessions) == 1
            session.renewal_ready = True
            if renews:
                await until(lambda: len(host.sessions) == 2)
                assert host.options[1].languages == tuple(languages)
                assert host.options[1].resume_handle == ''
                assert 'You recorded ru-RU' in host.options[1].instructions
            else:
                await asyncio.sleep(.1)
                assert len(host.sessions) == 1 and not host.state.get('refit_after_answer')
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
        later = Host()
        later.model = host.model
        task, _ = await started(later, state_dir=tmp_path)
        assert later.options[0].languages == tuple(languages)
        later.hub.ended_by_owner = True
        await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('engine', ['openai', 'grok'])
def test_language_update_written_and_never_answered_switches_to_a_fresh_connection(tmp_path, monkeypatch, engine):
    """The real adapters hold everything behind an unanswered update (the tool result included), so the call must not
    wait for a quiet moment that cannot come: it switches now, and the fresh connection starts with the list."""
    import importlib.util
    import json
    import pathlib
    import sys
    from skills.live_conversation import driver
    from tests._grok_openai_wire import Wire, selected
    monkeypatch.setattr(driver, 'LANGUAGE_ECHO_S', .05)
    directory = pathlib.Path(driver.__file__).resolve().parents[2] / 'skills' / (engine + '_realtime')
    spec = importlib.util.spec_from_file_location('_unanswered_' + engine, directory / 'plugin.py',
                                                  submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, '_unanswered_' + engine, module)
    spec.loader.exec_module(module)
    registered = {}
    module.register(SimpleNamespace(register_realtime_provider=lambda name, **kw: registered.update(kw),
                                    get_settings=lambda _: {}))

    class FirstLanguageUnanswered(Wire):
        def __init__(self, drop):
            super().__init__(engine)
            self.drop = drop

        async def send(self, raw):
            event = json.loads(raw)
            if (self.drop and event.get('type') == 'session.update'
                    and 'transcription' in event['session'].get('audio', {}).get('input', {})
                    and set(event['session']) <= {'type', 'audio'}):
                self.sent.append(event)  # written; the engine never answers it
                return
            await super().send(raw)

    async def scenario():
        host = Host()
        host.model = replace(host.model, honours=frozenset({'languages'}))
        install_tools(host, tmp_path)
        results, batch = [], host.tool_batch
        async def recorded(calls):
            outcome = await batch(calls)
            results.extend(row['content'] for row in outcome)
            return outcome
        host.tool_batch = recorded
        wires = []
        async def open_real(consume, options):
            wires.append(wire := FirstLanguageUnanswered(drop=not wires))
            session = registered['session'](selected(tools=host.schemas), options, connect=wire.connect,
                                            observe=lambda *_: None)
            host.sessions.append(session)
            host.options.append(options)
            await session.open()
            try:
                return await consume(session)
            finally:
                await session.close()
        host.session = open_real
        task, _ = await started(host, state_dir=tmp_path)
        try:
            await asyncio.sleep(.05)
            wires[0].put({'type': 'response.created', 'response': {'id': 'r1'}})
            wires[0].put({'type': 'response.done', 'response': {'id': 'r1', 'status': 'completed', 'usage': {},
                'output': [{'type': 'function_call', 'call_id': 'lang-1', 'name': 'set_call_languages',
                            'arguments': '{"languages":["ru-RU"]}'}]}})
            await until(lambda: len(host.sessions) == 2)
            assert host.options[1].languages == ('ru-RU',) and host.state['recognition'] == ('ru-RU',)
            assert results and 'reconnects now' in results[0], results
            setup = wires[1].sent[0]['session']['audio']['input']['transcription']
            assert setup.get('language', setup.get('language_hint')) == ('ru' if engine == 'openai' else 'ru-RU')
            assert not host.state.get('refit_after_answer')
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_end_call_is_silent_and_waits_until_goodbye_audio_was_played(tmp_path):
    from ouroboros.contracts.live_conversation import ToolOutputs
    async def scenario():
        host = Host()
        tools = install_tools(host, tmp_path)
        assert tools['end_call'].silent
        task, session = await started(host, state_dir=tmp_path)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.emit('audio', item_id='goodbye', rate=24000, pcm=b'\0' * 48000)
            session.emit('response_done', response_id='goodbye', usage={}, raw_usage={}, status='completed', continues=True)
            session.emit('tool_call', call_id='hangup', name='end_call', arguments='{}')
            await until(lambda: any(isinstance(x, ToolOutputs) for x in session.sent))
            assert next(x for x in session.sent if isinstance(x, ToolOutputs)).silent == ('hangup',)
            assert host.hub.ended_by_ouroboros and not task.done()
            assert not any(state[0] == cp.STATE_CLOSED for state in host.hub.states)
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'played', 'item_id':'goodbye', 'played_ms':300}))
            await asyncio.sleep(.03)
            assert not task.done(), 'partial playback is not a completed goodbye'
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'played', 'item_id':'goodbye', 'played_ms':1000}))
            await asyncio.wait_for(task, 2)
            assert host.hub.states[-1] == (cp.STATE_CLOSED, 'ouroboros_bye')
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('honoured', [False, True])
def test_options_only_forward_honoured_knobs(honoured):
    from skills.live_conversation.call_setup import session_options
    host = Host()
    host.state['languages'] = ('ru-RU',)
    host.model = CatalogModel('fixture','Fixture', thinking_levels=('low','high') if honoured else (),
        honours=frozenset({'pause','interruptions','thinking','search','languages'}) if honoured else frozenset())
    options = session_options(host)
    assert (options.pause,options.interruptions,options.thinking,options.search,options.languages) == (
        ('long',False,'high',True,('ru-RU',)) if honoured else ('normal',True,'',False,()))


@pytest.mark.parametrize('levels', [('none', 'high'), ('minimal', 'low', 'medium', 'high', 'xhigh'), ('low', 'medium', 'high'), ()])
@pytest.mark.parametrize('configured', ['', 'none', 'low', 'high', 'xhigh', 'obsolete'])
def test_thinking_requires_a_catalog_level(levels, configured):
    from skills.live_conversation.call_setup import session_options
    host = Host()
    host.model = replace(host.model, honours=frozenset({'thinking'}) if levels else frozenset(), thinking_levels=levels)
    host.config = replace(host.config, thinking=configured)
    assert session_options(host).thinking == (configured if configured in levels else levels[0] if levels else '')


@pytest.mark.parametrize('silent', [(), ('call-id',)])
def test_tool_outputs_use_host_silent_ids_without_opening_a_response(silent):
    from ouroboros.contracts.live_conversation import ToolOutputs
    async def scenario():
        host = Host()
        changes = Batch([{'role': 'tool', 'tool_call_id': 'call-id', 'content': 'result'}], silent=silent)
        async def batch(calls): return changes
        host.tool_batch = batch
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            # Deliberately disagree with a feature tool name: the port owns silence.
            session.emit('tool_call', call_id='call-id', name='end_call' if not silent else 'another_silent_tool', arguments='{}')
            await until(lambda: any(isinstance(x, ToolOutputs) for x in session.sent))
            outputs = next(x for x in session.sent if isinstance(x, ToolOutputs))
            assert outputs == ToolOutputs(tuple(changes), tuple(host.schemas), silent=silent)
            assert [x for x in session.sent if isinstance(x, Respond)] == [Respond(host.opening)]
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_resume_keeps_playback_captions_and_response_identity_until_completion():
    async def scenario():
        host = Host()
        task, first = await started(host)
        finalized = []
        first.final_captions = lambda: finalized.append('first') or []
        try:
            first.emit('ready', input_rate=24000, output_rate=24000)
            first.emit('resumable', handle='continuation')
            first.emit('response_started', response_id='r1')
            first.emit('audio', item_id='spoken', rate=24000, pcm=b'\0' * 48000)
            first.emit('caption', speaker='ouroboros', item_id='spoken', text='A continuing thought.', final=True)
            await until(lambda: host.hub.audio)
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'played', 'item_id':'spoken', 'played_ms':400}))
            first.emit('closed', resumable=True, reason='transport_lost')
            await until(lambda: len(host.sessions) == 2)
            assert not finalized, 'a resumed connection must retain its parser captions'
            assert not host.captions, 'the unfinished spoken row still belongs to the call'
            assert host.usage == [('start', 'r1')], 'do not settle the response at connection close'
            second = host.sessions[1]
            second.emit('ready', input_rate=24000, output_rate=24000)
            second.emit('response_started', response_id='r1')
            second.emit('audio', item_id='spoken', rate=24000, pcm=b'\0' * 48000)
            second.emit('response_done', response_id='r1', usage={'audio_output_tokens':42}, raw_usage={'vendor':42}, status='completed', continues=True)
            await until(lambda: any(x[0] == 'done' for x in host.usage))
            assert [x for x in host.usage if x[0] == 'start'] == [('start', 'r1')]
            host.due = True
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'played', 'item_id':'spoken', 'played_ms':1500}))
            await asyncio.sleep(.04)
            assert not host.captions and len(host.sessions) == 2
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'played', 'item_id':'spoken', 'played_ms':2000}))
            await until(lambda: host.captions)
            assert host.captions[0]['played_ms'] == 2000
            assert host.captions[0]['completed'] is False, 'an answer that continues is not yet proven whole'
            assert len(host.sessions) == 2, 'continues holds the interaction open after playback'
            second.emit('response_done', response_id='r1', usage={'audio_output_tokens':42}, raw_usage={'vendor':42}, status='completed', continues=False)
            await until(lambda: len(host.sessions) == 3)
            assert [(row['completed'], row.get('played_by'), row['played_ms']) for row in host.captions] == [
                (False, None, 2000), (True, cp.PEER_OWNER, 2000)], 'the terminal receipt brings the page proof once'
            assert len([x for x in host.usage if x[0] == 'done']) == 1, 'liveness alone is not another receipt'
            assert host.options[2].resume_handle == ''
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def _played(host, peer, played_ms, *, role=cp.PEER_MEETING, item='said'):
    host.hub.events.append(cp.PeerControl(peer, role, {'type': 'played', 'item_id': item, 'played_ms': played_ms}))


def _receipt(session, status='completed', **extra):
    session.emit('response_done', response_id='r1', usage={}, raw_usage={}, status=status, **extra)


async def _skill_call_speaking(*items):
    """A skill-opened call whose answer r1 sent 1,000 ms of audio and a final caption for each item."""
    host = Host()
    host.hub.spec.opened_by = cp.OPENED_BY_SKILL
    task, session = await started(host)
    session.emit('ready', input_rate=24000, output_rate=24000)
    session.emit('response_started', response_id='r1')
    for item in items:
        session.emit('audio', item_id=item, rate=24000, pcm=b'\0' * 48000)
        session.emit('caption', speaker='ouroboros', item_id=item, text=f'Fictional words of {item}.', final=True)
    await until(lambda: len(host.hub.audio) == len(items))
    return host, task, session


@pytest.mark.parametrize('order', ['receipt_first', 'receipt_last', 'later_partial_reports', 'continued_then_ended'])
def test_a_meeting_peers_playback_is_named_only_once_the_answers_audio_is_whole(order):
    """A skill-opened call's meeting peer confirms a completed answer with its role and opaque id only once the answer's
    terminal receipt proved its audio whole, in whatever order caption, playback reports and receipt arrive: a played
    caption waits for that receipt. A later partial report of the same item, by another meeting peer or the owner,
    neither replaces the peer whose own reports covered all of it nor is credited; a receipt that continues the
    answer proves nothing yet. A playback report says the audio played, not that anyone understood it."""
    async def scenario():
        host, task, session = await _skill_call_speaking('said')
        try:
            if order == 'receipt_first':
                _receipt(session)
            _played(host, 'meeting-7', 1000)
            if order == 'later_partial_reports':
                _played(host, 'meeting-8', 400)
                _played(host, 'owner-tab', 300, role=cp.PEER_OWNER)
            if order != 'receipt_first':
                await asyncio.sleep(.05)
                assert not host.captions, 'a played caption waits for its answer\'s terminal receipt'
                if order == 'continued_then_ended':
                    _receipt(session, continues=True)
                    await asyncio.sleep(.05)
                    assert not host.captions, 'a continued answer has not proved its audio whole'
                _receipt(session)
            await until(lambda: host.captions)
            [caption] = host.captions
            assert caption['completed'] is True and caption['played_ms'] == 1000
            assert (caption.get('played_by'), caption.get('played_peer')) == (cp.PEER_MEETING, 'meeting-7')
        finally:
            host.hub.ended_by_owner = True
            if not task.done():
                await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('case', ['peers_never_joined', 'other_item', 'cut_short', 'interrupted', 'no_report'])
def test_a_meeting_playback_confirms_only_what_one_peer_itself_played_whole(case):
    """Reports are never joined: two meeting peers that each played part of an item, a peer that played another item
    whole, a receipt that cut the answer short (though all its audio played), an answer interrupted while it played,
    or no report at all name no peer and prove nothing whole, whatever else arrived; the caption is still written,
    unconfirmed."""
    async def scenario():
        host, task, session = await _skill_call_speaking('said', 'next')
        try:
            if case == 'peers_never_joined':
                _played(host, 'meeting-7', 600)
                _played(host, 'meeting-8', 500)
            elif case == 'other_item':
                _played(host, 'meeting-7', 500)
                _played(host, 'meeting-7', 1000, item='next')
            elif case == 'interrupted':
                _played(host, 'meeting-7', 600)
                await asyncio.sleep(.05)
                session.emit('speech_started')
                await until(lambda: host.captions)
                _played(host, 'meeting-7', 1000)  # a late report of the cut-off audio
            elif case != 'no_report':
                _played(host, 'meeting-7', 1000)
            await asyncio.sleep(.05)
            _receipt(session, 'incomplete' if case == 'cut_short' else 'completed')
            await asyncio.sleep(.05)
            host.hub.ended_by_owner = True  # what is still unconfirmed is written as the call ends
            await asyncio.wait_for(task, 2)
            captions = {caption['item_id']: caption for caption in host.captions}
            said = captions['said']
            assert (said.get('played_by'), said.get('played_peer')) == (None, None)
            assert said['interrupted'] is (case == 'interrupted')
            assert said['completed'] is False, 'only one peer whole and a completed receipt prove the words played'
            if case == 'other_item':  # that peer's whole playback confirms the item it played, and only that one
                assert (captions['next'].get('played_by'), captions['next'].get('played_peer')) == (
                    cp.PEER_MEETING, 'meeting-7')
        finally:
            host.hub.ended_by_owner = True
            if not task.done():
                await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def _proven(caption, played_ms, peer):
    return {**caption, 'completed': True, 'played_ms': played_ms, 'played_by': cp.PEER_MEETING, 'played_peer': peer}


@pytest.mark.parametrize('first', ['short_of_whole', 'owner_page'])
def test_a_meetings_whole_playback_after_its_caption_was_written_follows_once(first):
    """The owner page's rounding schedules (heard) and proves nothing: 980 of 1,000 ms from a meeting peer writes the
    caption unconfirmed, the owner's page reporting the whole length writes it as that page's proof; the meeting
    peer's later whole report follows as one row with the same words and its proof; a repeat, another peer's whole
    report or one peer's smaller report adds nothing and never makes the item unheard again, so the call still reaches
    its quiet boundary."""
    async def scenario():
        host, task, session = await _skill_call_speaking('said')
        try:
            _receipt(session)
            if first == 'short_of_whole':
                _played(host, 'meeting-7', 980)
            else:
                _played(host, 'owner-tab', 1000, role=cp.PEER_OWNER)
            await until(lambda: host.captions)
            [written] = host.captions
            assert written['completed'] is (first == 'owner_page')
            assert written['played_ms'] == (980 if first == 'short_of_whole' else 1000)
            assert written.get('played_by') == (None if first == 'short_of_whole' else cp.PEER_OWNER)
            for peer, played in (('meeting-7', 1000), ('meeting-7', 1000), ('meeting-8', 1000), ('meeting-9', 400)):
                _played(host, peer, played)
            await until(lambda: len(host.captions) == 2)
            await asyncio.sleep(.05)
            assert host.captions[1:] == [_proven(written, 1000, 'meeting-7')]
            host.due = True  # one peer's 400 ms never undid another's whole playback
            await until(lambda: len(host.sessions) == 2)
            assert len(host.captions) == 2
        finally:
            host.hub.ended_by_owner = True
            if not task.done():
                await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_one_listeners_smaller_report_never_undoes_anothers_whole_playback():
    """Two meeting listeners: the greatest eligible report schedules the call, each keeps its own; a second listener's
    later 400 ms neither makes the item unheard again (the renewal still finds its quiet boundary) nor takes credit."""
    async def scenario():
        host, task, session = await _skill_call_speaking('said')
        try:
            _receipt(session)
            _played(host, 'meeting-7', 1000)
            await until(lambda: host.captions)
            _played(host, 'meeting-8', 400)
            await asyncio.sleep(.05)
            host.due = True
            await until(lambda: len(host.sessions) == 2)
            [caption] = host.captions
            assert (caption['played_by'], caption['played_peer'], caption['played_ms']) == (
                cp.PEER_MEETING, 'meeting-7', 1000)
        finally:
            host.hub.ended_by_owner = True
            if not task.done():
                await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('samples, reported, played_ms, proven', [
    (24001, 1000, 1000, False), (24001, 1001, 1001, True), (24001, 5000, 1001, True), (24000, 1000, 1000, True)])
def test_a_meeting_report_proves_whole_playback_against_the_exact_audio_length(samples, reported, played_ms, proven):
    """24,001 samples at 24 kHz last 1,000.04 ms: a meeting peer's whole-millisecond 1,000 is short of them and names
    no peer and leaves the words unconfirmed, its 1,001 covers them, and a larger report is bounded to that 1,001,
    never below the audio; 24,000 samples are covered by exactly 1,000. The owner page's rounding still schedules the
    call: each item is heard, so a renewal finds its quiet boundary whether or not the meeting proved it."""
    async def scenario():
        host = Host()
        host.hub.spec.opened_by = cp.OPENED_BY_SKILL
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.emit('response_started', response_id='r1')
            session.emit('audio', item_id='said', rate=24000, pcm=b'\0\0' * samples)
            session.emit('caption', speaker='ouroboros', item_id='said', text='Fictional words of said.', final=True)
            await until(lambda: host.hub.audio)
            _receipt(session)
            _played(host, 'meeting-7', reported)
            await until(lambda: host.captions)
            [caption] = host.captions
            assert caption['completed'] is proven and caption['played_ms'] == played_ms
            assert (caption.get('played_by'), caption.get('played_peer')) == (
                (cp.PEER_MEETING, 'meeting-7') if proven else (None, None))
            host.due = True
            await until(lambda: len(host.sessions) == 2)
        finally:
            host.hub.ended_by_owner = True
            if not task.done():
                await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('reports, proven', [
    ((('owner-tab', 980),), None), ((('owner-tab', 999),), None), ((('owner-tab', 600), ('owner-tab-2', 999)), None),
    ((('owner-tab', 999), ('owner-tab', 1000)), 'owner-tab'), ((('owner-tab', 1000),), 'owner-tab')],
    ids=['page_980', 'page_999', 'two_pages_short', 'page_whole_later', 'page_whole'])
def test_an_owner_calls_words_count_as_played_whole_only_by_one_pages_report_of_their_exact_length(reports, proven):
    """An ordinary owner call: 1,000 ms of audio. 980 or 999 ms from the owner's page (a whole first item can floor to
    999 after 24 -> 48 kHz: whole milliseconds cannot show the last sample) schedule the call, write the caption as
    played_ms progress and prove nothing whole; neither do two pages whose greatest report is short. One page's report
    of the exact length proves it, at once or as one later proof row beside the same words."""
    async def scenario():
        host = Host()
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.emit('response_started', response_id='r1')
            session.emit('audio', item_id='said', rate=24000, pcm=b'\0' * 48000)
            session.emit('caption', speaker='ouroboros', item_id='said', text='Fictional words of said.', final=True)
            await until(lambda: host.hub.audio)
            _receipt(session)
            for peer, played in reports:
                _played(host, peer, played, role=cp.PEER_OWNER)
            await until(lambda: host.captions)
            await asyncio.sleep(.05)
            first = host.captions[0]
            assert first['played_ms'] >= 980  # the scheduling progress the caption was written at
            proofs = [row for row in host.captions if row['completed']]
            assert [(row.get('played_by'), row.get('played_peer'), row['played_ms']) for row in proofs] == (
                [(cp.PEER_OWNER, proven, 1000)] if proven else [])
            assert all(row.get('played_by') is None for row in host.captions if not row['completed'])
            assert all(row['text'] == 'Fictional words of said.' for row in host.captions)
            host.due = True  # heard: the call still reaches its quiet boundary
            await until(lambda: len(host.sessions) == 2)
        finally:
            host.hub.ended_by_owner = True
            if not task.done():
                await asyncio.wait_for(task, 2)
    asyncio.run(scenario())



@pytest.mark.parametrize('peer, ms, samples, status, proven', [
    ('page', 999, 47999, 'completed', True), ('page', 999, 47998, 'completed', False),
    ('page', 1000, 48000, 'completed', False), ('late', 1000, 24000, 'completed', False),
    ('page', 999, 47999, 'incomplete', False), ('page', 1000, None, 'completed', True), ('page', 999, None, 'completed', False)],
    ids=['every_sample', 'one_sample_short', 'above_sent', 'late_join', 'not_whole_receipt', 'legacy_exact_ms', 'legacy_999'])
def test_an_owner_pages_exact_sample_count_proves_whole_playback_where_its_floored_ms_cannot(peer, ms, samples, status,
                                                                                            proven):
    """A first whole 1,000 ms item sent from 24 kHz to a 48 kHz page is 47,999 samples, which floor to 999 ms; 47,998
    floor to the same. The page's exact count proves the item only when it equals every sample the hub sent that
    connection for it, and only with a completed receipt; a count above it, or one from a page that joined after the
    first chunk, proves nothing even beside whole ms. A report without a count keeps the exact-length ms rule."""
    from ouroboros.call_peers import LiveCallHub

    async def scenario():
        host = Host()
        host.hub = LiveCallHub(cp.CallSpec('exact-samples', 1, 'test', 'test'))
        host.hub.join(cp.PeerInfo('page', cp.PEER_OWNER, True, True), 48000)
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.emit('response_started', response_id='r1')
            session.emit('audio', item_id='said', rate=24000, pcm=b'\0' * 24000)
            await until(lambda: host.hub.offered_samples('page', 'said', 12000) is not None)
            host.hub.join(cp.PeerInfo('late', cp.PEER_OWNER, True, True), 48000)
            session.emit('audio', item_id='said', rate=24000, pcm=b'\0' * 24000)
            session.emit('caption', speaker='ouroboros', item_id='said', text='Fictional words of said.', final=True)
            await until(lambda: host.hub.offered_samples('page', 'said', 24000) == 47999)
            _receipt(session, status=status)
            report = {'type': 'played', 'item_id': 'said', 'played_ms': ms}
            host.hub.receive_control(peer, report if samples is None else {**report, 'played_samples': samples})
            await until(lambda: host.captions)
            await asyncio.sleep(.05)
            assert [(row['completed'], row.get('played_peer')) for row in host.captions if row['completed']] == (
                [(True, peer)] if proven else [])
        finally:
            host.hub.receive_control('page', {'type': 'bye'})
            await asyncio.wait_for(task, 2)
            host.hub.close('finished')
    asyncio.run(scenario())

def test_a_caption_a_closing_connection_wrote_unconfirmed_gains_a_later_whole_playback_once():
    """A connection lost before the meeting reported an answer's whole audio writes its caption unconfirmed as it ends;
    the whole playback that peer reports on the next connection follows once with the same words and its proof."""
    async def scenario():
        host, task, session = await _skill_call_speaking('said')
        try:
            _receipt(session)
            _played(host, 'meeting-7', 500)
            await asyncio.sleep(.05)
            session.emit('closed', transport_loss=True, reason='transport_lost')
            await until(lambda: len(host.sessions) == 2 and host.captions)
            [unconfirmed] = host.captions
            assert (unconfirmed['completed'], unconfirmed['played_ms'], unconfirmed.get('played_by')) == (False, 500, None)
            host.sessions[1].emit('ready', input_rate=24000, output_rate=24000)
            for played in (900, 1000, 1000):
                _played(host, 'meeting-7', played)
            await until(lambda: len(host.captions) == 2)
            await asyncio.sleep(.05)
            assert host.captions[1:] == [_proven(unconfirmed, 1000, 'meeting-7')]
        finally:
            host.hub.ended_by_owner = True
            if not task.done():
                await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_a_correction_after_written_words_keeps_their_proof_and_a_later_proof_follows_it():
    """A replacement of words already written brings only its words, with the proof written before; a meeting's whole
    report after it proves the corrected words once."""
    async def scenario():
        host, task, session = await _skill_call_speaking('said')
        try:
            _receipt(session)
            _played(host, 'owner-tab', 1000, role=cp.PEER_OWNER)
            await until(lambda: host.captions)
            session.emit('caption', speaker='ouroboros', item_id='said', text='Corrected fictional words.', final=True,
                         replace=True)
            await until(lambda: len(host.captions) == 2)
            first, corrected = host.captions
            assert corrected == {**first, 'text': 'Corrected fictional words.', 'replace': True}
            _played(host, 'meeting-7', 1000)
            await until(lambda: len(host.captions) == 3)
            await asyncio.sleep(.05)
            assert host.captions[2:] == [_proven({**first, 'text': 'Corrected fictional words.'}, 1000, 'meeting-7')]
        finally:
            host.hub.ended_by_owner = True
            if not task.done():
                await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_tool_finishing_during_resume_goes_to_the_new_session():
    from ouroboros.contracts.live_conversation import ToolOutputs
    async def scenario():
        host = Host()
        running, release = asyncio.Event(), asyncio.Event()
        cancelled = []
        async def batch(calls):
            running.set()
            try: await release.wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            return Batch([{'role':'tool', 'tool_call_id':'work', 'content':'Finished'}], silent=('work',))
        host.tool_batch = batch
        task, first = await started(host)
        try:
            first.emit('ready', input_rate=24000, output_rate=24000)
            first.emit('tool_call', call_id='work', name='slow_tool', arguments='{}')
            await running.wait()
            # Published after the call, this handle resumes a conversation that holds it.
            first.emit('resumable', handle='tool-continuation')
            first.emit('closed', resumable=True, reason='transport_lost')
            await until(lambda: len(host.sessions) == 2)
            release.set()
            await asyncio.sleep(.03)
            assert not cancelled
            assert not any(isinstance(x, ToolOutputs) for x in first.sent)
            second = host.sessions[1]
            assert not second.sent, 'outputs wait for the new ready event'
            second.emit('ready', input_rate=24000, output_rate=24000)
            await until(lambda: any(isinstance(x, ToolOutputs) for x in second.sent))
            assert next(x for x in second.sent if isinstance(x, ToolOutputs)).silent == ('work',)
            assert not any(isinstance(x, Respond) for x in second.sent)
        finally:
            release.set()
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_failed_resume_finalizes_only_on_failure_and_keeps_the_unfinished_reservation():
    async def scenario():
        host = Host()
        original_session = host.session
        finalized, at_reopen = [], []
        async def session(consume, options):
            if host.sessions:
                at_reopen.append((list(finalized), list(host.usage)))
                raise RealtimeSetupError('reopen_failed', 'fake failure')
            return await original_session(consume, options)
        host.session = session
        task, first = await started(host)
        def final_captions():
            finalized.append(True)
            return [LiveEvent('caption', {'speaker':'ouroboros', 'item_id':'partial', 'text':'Unfinished', 'final':True, 'incomplete':True})]
        first.final_captions = final_captions
        first.emit('ready', input_rate=24000, output_rate=24000)
        first.emit('resumable', handle='handle')
        first.emit('response_started', response_id='unfinished')
        first.emit('closed', resumable=True, reason='transport_lost')
        with pytest.raises(RealtimeSetupError, match='reopen_failed'):
            await asyncio.wait_for(task, 2)
        assert at_reopen == [([], [('start', 'unfinished')])]
        assert finalized == [True]
        assert host.captions[0]['text'] == '[Partial transcript] Unfinished'
        assert host.captions[0]['completed'] is False
    asyncio.run(scenario())


def test_interrupted_audio_stays_silent_after_resume_while_cancelled_usage_drains():
    async def scenario():
        host = Host()
        task, first = await started(host)
        try:
            first.emit('ready', input_rate=24000, output_rate=24000)
            first.emit('resumable', handle='handle')
            first.emit('response_started', response_id='interrupted')
            first.emit('audio', item_id='cut-off', rate=24000, pcm=b'\0' * 48000)
            first.emit('speech_started')
            first.emit('closed', resumable=True, reason='transport_lost')
            await until(lambda: len(host.sessions) == 2)
            second = host.sessions[1]
            second.emit('ready', input_rate=24000, output_rate=24000)
            second.emit('audio', item_id='cut-off', rate=24000, pcm=b'\0' * 48000)
            second.emit('response_done', response_id='interrupted', usage={'audio_output_tokens':12}, raw_usage={'cancelled':12}, status='cancelled', continues=False)
            await until(lambda: len(host.usage) == 2)
            assert len(host.hub.audio) == 1
            assert host.usage[-1] == ('done', 'interrupted', {'usage':{'audio_output_tokens':12}, 'raw_usage':{'cancelled':12}, 'status':'cancelled'})
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_end_call_stops_extended_thinking_followup_after_goodbye(tmp_path):
    from ouroboros.contracts.live_conversation import ToolOutputs
    async def scenario():
        host = Host()
        install_tools(host, tmp_path)
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.emit('audio', item_id='goodbye', rate=24000, pcm=b'\0' * 48000)
            session.emit('tool_call', call_id='hangup', name='end_call', arguments='{}')
            await until(lambda: any(isinstance(x, ToolOutputs) for x in session.sent))
            session.renewal_ready = False
            session.emit('response_started', response_id='unwanted-followup')
            session.emit('audio', item_id='followup', rate=24000, pcm=b'\0' * 48000)
            await asyncio.sleep(.03)
            assert [item for _, item in host.hub.audio] == ['goodbye']
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'played', 'item_id':'goodbye', 'played_ms':300}))
            await asyncio.sleep(.03)
            assert not task.done()
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'played', 'item_id':'goodbye', 'played_ms':1000}))
            await asyncio.wait_for(task, 2)
            assert len(host.sessions) == 1
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_pending_refit_survives_a_transport_resume_until_the_response_finishes():
    async def scenario():
        host = Host()
        task, first = await started(host)
        try:
            first.emit('ready', input_rate=24000, output_rate=24000)
            first.emit('resumable', handle='handle')
            first.emit('response_started', response_id='r1')
            host.state['refit'] = True
            first.emit('closed', resumable=True, reason='transport_lost')
            await until(lambda: len(host.sessions) == 2)
            second = host.sessions[1]
            second.emit('ready', input_rate=24000, output_rate=24000)
            await asyncio.sleep(.03)
            assert host.options[1].resume_handle == 'handle'
            assert len(host.sessions) == 2
            second.emit('response_done', response_id='r1', usage={}, raw_usage={}, status='completed', continues=False)
            await until(lambda: len(host.sessions) == 3)
            assert host.options[2].resume_handle == ''
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_final_caption_writer_failure_does_not_leave_teardown_waiting():
    from skills.live_conversation.driver import _Call
    async def scenario():
        host = Host()
        async def failed_caption(**row): raise RuntimeError('fake caption storage failure')
        host.caption = failed_caption
        call = _Call(host)
        session = Session()
        session.final_captions = lambda: [LiveEvent('caption', {'speaker':'owner', 'item_id':str(i), 'text':'partial', 'final':True}) for i in range(2)]
        call.last_session = session
        call.writer = asyncio.create_task(call.save_rows())
        flushing = asyncio.create_task(call.finalize())
        try:
            done, _ = await asyncio.wait([flushing], timeout=.2)
            assert flushing in done, 'writer failure must not strand queued final captions'
            with pytest.raises(RuntimeError, match='caption storage failure'): await flushing
        finally:
            flushing.cancel()
            call.writer.cancel()
            await asyncio.gather(flushing, call.writer, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize('speaker', ['owner', 'ouroboros'])
def test_malformed_final_cannot_poison_valid_teardown_words(speaker):
    from ouroboros.call_peers import LiveCallHub
    from skills.live_conversation.driver import _Call

    async def scenario():
        host = Host()
        host.hub = LiveCallHub(cp.CallSpec('malformed-caption', 1, 'synthetic', 'synthetic'))
        async def store_caption(**row):
            # Like the dialogue store, persistence cannot carry an unpaired surrogate.
            row['text'].encode('utf-8')
            host.captions.append(row)
        host.caption = store_caption
        call, session = _Call(host), Session()
        session.final_captions = lambda: [LiveEvent('caption', {
            'speaker': 'ouroboros', 'item_id': 'valid', 'text': 'Valid teardown words.', 'final': True})]
        call.last_session = session
        call.writer = asyncio.create_task(call.save_rows())
        try:
            with pytest.raises(UnicodeEncodeError):
                await call.caption({'speaker': speaker, 'item_id': 'malformed', 'text': '\ud800', 'final': True})
            await asyncio.wait_for(call.finalize(), 2)
            assert [(row['speaker'], row['text'], row['item_id']) for row in host.captions] == [
                ('ouroboros', 'Valid teardown words.', 'valid')]
        finally:
            call.writer.cancel()
            await asyncio.gather(call.writer, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize(("barrier", "source"), [
    ('response', 'host'),
    ('input', 'provider'),
    ('playback', 'host'),
    ('caption', 'provider'),
    ('native', 'host'),
])
def test_fresh_renewal_waits_for_every_quiet_barrier(source, barrier):
    async def scenario():
        host = Host()
        task, first = await started(host)
        try:
            first.emit('ready', input_rate=24000, output_rate=24000)
            first.emit('resumable', handle='must-not-refit-with-this')
            if barrier == 'response': first.emit('response_started', response_id='busy')
            if barrier == 'input': first.emit('input_started')
            if barrier == 'playback': first.emit('audio', item_id='spoken', rate=24000, pcm=b'\0' * 48000)
            if barrier == 'caption': first.emit('caption', speaker='ouroboros', item_id='spoken', text='Waiting for audio', final=True)
            if barrier == 'native': first.renewal_ready = False
            await asyncio.sleep(.03)
            if source == 'host': host.due = True
            else: first.emit('renew', within_s=2, resume=False, reason='audio_span')
            await asyncio.sleep(.05)
            assert len(host.sessions) == 1
            if barrier == 'response': first.emit('response_done', response_id='busy', usage={}, raw_usage={}, status='completed', continues=False)
            if barrier == 'input': first.emit('input_done')
            if barrier == 'caption': first.emit('audio', item_id='spoken', rate=24000, pcm=b'\0' * 48000)
            if barrier in {'caption', 'playback'}:
                # A peer can acknowledge only PCM the driver has delivered.
                # emit() queues provider input; the peer task may run first.
                await until(lambda: any(item == 'spoken' for _, item in host.hub.audio))
                host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'played', 'item_id':'spoken', 'played_ms':1000}))
            if barrier == 'native': first.renewal_ready = True
            await until(lambda: len(host.sessions) == 2)
            assert host.options[1].resume_handle == ''
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('reason', ['audio_span', 'tools', 'languages'])
def test_refit_reasons_never_reuse_a_resumption_handle(reason):
    async def scenario():
        host = Host()
        task, first = await started(host)
        try:
            first.emit('ready', input_rate=24000, output_rate=24000)
            first.emit('resumable', handle='old')
            first.emit('resumable', handle='latest')
            first.emit('renew', within_s=2, resume=False, reason=reason)
            await until(lambda: len(host.sessions) == 2)
            assert host.options[1].resume_handle == ''
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('revoked', [False, True])
def test_goaway_without_a_current_handle_does_not_claim_a_resume(revoked):
    async def scenario():
        host = Host()
        task, session = await started(host)
        session.emit('ready', input_rate=24000, output_rate=24000)
        if revoked:
            session.emit('resumable', handle='stale')
            session.emit('resumable', handle='')
        session.emit('renew', within_s=2, resume=True, reason='go_away')
        try:
            # The engine cannot resume this conversation: a fresh fit continues it instead of ending the call.
            await until(lambda: len(host.sessions) == 2 or task.done())
            assert not task.done() and host.options[1].resume_handle == ''
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('trigger', ['host', 'provider', 'provider_resume_without_handle'])
def test_a_renewal_waits_for_quiet_past_its_deadline(trigger):
    """28.10: a Gemini call ended mid-sentence ("session expired while work was pending") when the talk
    left no quiet moment within 30 s of an audio-span renewal. Every renewal waits for the next quiet
    moment; a requested resume that no handle can serve becomes a fresh one instead of ending the call."""
    async def scenario():
        host = Host()
        task, first = await started(host)
        final_calls = []
        def final_captions():
            final_calls.append(True)
            return [LiveEvent('caption', {'speaker':'owner', 'item_id':'pending', 'text':'tail', 'final':True, 'incomplete':True})]
        first.final_captions = final_captions
        first.emit('ready', input_rate=24000, output_rate=24000)
        if trigger == 'provider_resume_with_handle':
            first.emit('resumable', handle='kept')
        first.renewal_ready = False
        if trigger == 'host':
            host.due = True
        else:
            first.emit('renew', within_s=.02, resume=trigger != 'provider',
                       reason='audio_span' if trigger == 'provider' else 'go_away')
        try:
            await asyncio.sleep(.06)
            assert not task.done() and len(host.sessions) == 1
            first.emit('input_started')
            await asyncio.sleep(.03)
            first.renewal_ready = True
            await asyncio.sleep(.03)
            assert not task.done() and len(host.sessions) == 1, 'expired deadline cannot cut owner speech'
            first.emit('input_done')
            await until(lambda: len(host.sessions) == 2)
            assert host.options[1].resume_handle == ('kept' if trigger == 'provider_resume_with_handle' else '')
            if trigger == 'provider_resume_with_handle':
                assert host.options[1].resume_handle == 'kept'  # the engine's own session goes on
            else:
                assert final_calls == [True]
                assert host.captions[0]['text'] == '[Partial transcript] tail'
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('stop', ['end', 'cancel'])
def test_final_teardown_saves_partial_captions_once(stop):
    async def scenario():
        host = Host()
        task, session = await started(host)
        final_calls = []
        def final_captions():
            final_calls.append(True)
            return [LiveEvent('caption', {'speaker':'ouroboros', 'item_id':'partial', 'text':'Still talking', 'final':True, 'incomplete':True})]
        session.final_captions = final_captions
        session.emit('ready', input_rate=24000, output_rate=24000)
        session.emit('response_started', response_id='pending')
        await until(lambda: host.usage)
        if stop == 'cancel':
            task.cancel()
            with pytest.raises(asyncio.CancelledError): await asyncio.wait_for(task, 2)
        else:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
        assert final_calls == [True]
        assert host.captions == [{'speaker':'ouroboros', 'text':'[Partial transcript] Still talking', 'item_id':'partial',
                                  'heard':False, 'played_ms':0, 'interrupted':False, 'completed':False}]
        assert host.usage == [('start', 'pending')], 'host teardown owns the unreceipted reservation'
    asyncio.run(scenario())


@pytest.mark.parametrize('source', ['mailbox', 'peer'])
@pytest.mark.parametrize('crosses_window', [False, True])
def test_context_additions_refit_before_delivery_when_the_window_is_full(source, crosses_window):
    from ouroboros.contracts.live_conversation import ContextUpdate
    async def scenario():
        host = Host()
        queued = []
        async def mailbox():
            rows, queued[:] = list(queued), []
            if rows:
                host.context.extend(rows)
                host.due = crosses_window
            return rows
        async def observe(row):
            host.context.append(row)
            host.due = crosses_window
        host.mailbox, host.observe_context = mailbox, observe
        task, first = await started(host)
        try:
            first.emit('ready', input_rate=24000, output_rate=24000)
            first.emit('resumable', handle='must-not-resume-a-refit')
            first.renewal_ready = False
            await until(lambda: bool(first.sent))
            if source == 'mailbox': queued.append({'role':'user', 'content':'New room message'})
            else: host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type':'context', 'text':'Observed context'}))
            await until(lambda: bool(host.context))
            await asyncio.sleep(.04)
            additions = [x for x in first.sent if isinstance(x, ContextUpdate)]
            if crosses_window or source == 'peer':
                assert additions == [], 'an over-window addition must be kept for the fresh fit'
            else:
                assert additions == [ContextUpdate(tuple(host.context))]
            assert len(host.sessions) == 1, 'the native quiet boundary still owns replacement'
            first.renewal_ready = True
            if crosses_window:
                await until(lambda: len(host.sessions) == 2)
                assert host.options[1].resume_handle == ''
                assert not any(isinstance(x, ContextUpdate) for x in first.sent)
                # The addition joined the fresh fit; the replacement answers it, as a delivered update would be (I1 m2).
                second = host.sessions[1]
                second.emit('ready', input_rate=24000, output_rate=24000)
                await until(lambda: any(isinstance(x, ContextUpdate) for x in second.sent))
                content = str(next(x for x in second.sent if isinstance(x, ContextUpdate)).messages)
                assert 'completed tool results' not in content
                if source == 'mailbox':
                    assert 'New room context' in content
                else:  # the observed row is canonical and in the fresh fit: one pointer, not the row twice
                    assert 'new facts are in the fitted history' in content and 'Observed context' not in content
            else:
                await asyncio.sleep(.05)
                assert len(host.sessions) == 1
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('refused', [False, True])
def test_response_refusal_drains_received_accounting_and_final_captions(refused):
    async def scenario():
        host = Host()
        batches = []
        def start(response):
            host.usage.append(('start', response))
            if refused:
                raise RealtimeSetupError('budget_exhausted', 'The shared spending limit has been reached.')
        async def tools(calls):
            batches.extend(calls)
            return Batch()
        host.response_started, host.tool_batch = start, tools
        task, session = await started(host)
        try:
            session.final_captions = lambda: [LiveEvent('caption', dict(speaker='owner', item_id='tail', text='Final tail', final=True))]
            session.emit('ready', input_rate=24000, output_rate=24000)
            await until(lambda: bool(session.sent))
            receipt = dict(usage={'audio_output_tokens':17}, raw_usage={'test':17}, status='completed')
            session.events.put_nowait([
                LiveEvent('response_started', {'response_id':'r1'}),
                LiveEvent('caption', dict(speaker='owner', item_id='heard', text='Already received', final=True)),
                LiveEvent('audio', dict(item_id='answer', rate=24000, pcm=b'\0' * 480)),
                LiveEvent('tool_call', dict(call_id='work', name='work', arguments='{}')),
                LiveEvent('response_done', dict(response_id='r1', continues=False, **receipt)),
                LiveEvent('caption', dict(speaker='ouroboros', item_id='answer', text='Final words', final=True)),
            ])
            if refused:
                with pytest.raises(RealtimeSetupError, match='budget_exhausted'):
                    await asyncio.wait_for(task, 2)
            else:
                await until(lambda: bool(batches))
                host.hub.ended_by_owner = True
                await asyncio.wait_for(task, 2)
            assert host.usage == [('start', 'r1'), ('done', 'r1', receipt)]
            assert {row['text'] for row in host.captions} == {'Already received', 'Final words', 'Final tail'}
            if refused:
                assert host.hub.audio == []
                assert batches == []
            else:
                assert [item for _, item in host.hub.audio] == ['answer']
                assert len(batches) == 1
            assert not any(state == (cp.STATE_CLOSED, 'ouroboros_bye') for state in host.hub.states)
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('configured', ['', 'obsolete', 'high'])
def test_grok_feature_options_put_the_lowest_default_on_the_wire(configured):
    from ouroboros.contracts.realtime import RealtimeInput
    from skills.grok_realtime.plugin import CATALOG, GrokSession
    from skills.live_conversation.call_setup import session_options
    host = Host()
    host.model = CATALOG.models[0]
    host.config = replace(host.config, thinking=configured, voice='')
    selected = RealtimeInput(host.model.id, '[]', '[]', 256, 'nano', 'core', 'view')
    def never_connect(*args, **kwargs):
        raise AssertionError('This test only inspects the physical setup; no network is allowed')
    session = GrokSession(selected, session_options(host), connect=never_connect, observe=lambda *args: None)
    assert session.events[0]['session']['reasoning'] == {'effort': 'high' if configured == 'high' else 'none'}


@pytest.mark.parametrize('transport_closed', [False, True])
def test_peer_poll_defers_a_pending_refit_after_the_transport_requests_resume(transport_closed):
    from skills.live_conversation.driver import _Call
    async def scenario():
        host = Host()
        async def check(): raise AssertionError('the peer loop must not repeat the host control watcher')
        host.check = check
        host.state.update(refit=True, resume_handle='latest-handle')
        call = _Call(host)
        call.session = Session()
        call.response_open = True
        call.renewing = call.resume = True
        call.provider_closed = transport_closed
        peer = asyncio.create_task(call.peers())
        try:
            await until(lambda: peer.done() or not call.resume)
            if peer.done(): await peer
            assert call.resume is transport_closed, 'a dead transport must resume its active response before refitting'
            assert host.state['refit'] is True, 'resumption must retain the later refit obligation'
        finally:
            peer.cancel()
            await asyncio.gather(peer, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize('check_delay', [0, .08])
def test_owner_audio_at_fifty_frames_per_second_survives_slow_control_reads(check_delay):
    from ouroboros.call_peers import LiveCallHub
    from ouroboros.contracts.live_conversation import Audio
    async def scenario():
        host = Host()
        host.hub = LiveCallHub(cp.CallSpec('audio-burst', 1, 'test', 'test'))
        host.hub.join(cp.PeerInfo('owner', cp.PEER_OWNER, True, True), 24000)
        async def check(): await asyncio.sleep(check_delay)
        host.check = check
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            await until(lambda: bool(session.sent))
            # Each frame has a distinct PCM value, so count, order and content
            # catch both dropped audio and duplicated/replaced frames.
            expected = [index.to_bytes(2, 'little') * 480 for index in range(1, 121)]
            clock = asyncio.get_running_loop()
            start = clock.time()
            for index, pcm in enumerate(expected):
                await asyncio.sleep(max(0, start + index / 50 - clock.time()))
                assert host.hub.receive_audio('owner', cp.AudioFrame(cp.FRAME_AUDIO_IN, 0, index, 24000, 0, pcm))
            deadline = clock.time() + 1.5
            while len([x for x in session.sent if isinstance(x, Audio)]) < len(expected) and clock.time() < deadline:
                await asyncio.sleep(.01)
            delivered = [x.pcm for x in session.sent if isinstance(x, Audio)]
            assert delivered == expected, f'{len(delivered)}/{len(expected)} owner frames reached the provider'
        finally:
            host.hub.receive_control('owner', {'type': 'bye'})
            await asyncio.wait_for(task, 2)
            host.hub.close('finished')
    asyncio.run(scenario())


@pytest.mark.parametrize('maintenance', ['offer', 'revisit', 'renewal', 'context_view', 'preparation_failure', 'native_quiet',
                                         'tool_refit'])
def test_continuous_due_audio_reaches_outer_call_maintenance(maintenance):
    from ouroboros.call_peers import LiveCallHub
    from ouroboros.contracts.live_conversation import Audio, ContextUpdate
    from skills.live_conversation.driver import _Call

    async def scenario():
        host = Host()
        host.hub = LiveCallHub(cp.CallSpec('maintenance', 1, 'test', 'test'))
        host.hub.join(cp.PeerInfo('owner', cp.PEER_OWNER, True, True), 24000)
        call = _Call(host)
        call.session, call.input_rate = Session(), 24000
        call.connected.set()
        delivered, expected, reached, states = [], [], [], []
        send_state = host.hub.send_state
        host.hub.send_state = lambda state, *args, **kwargs: states.append(state) or send_state(state, *args, **kwargs)

        def enqueue():
            index = len(expected) + 1
            pcm = index.to_bytes(2, 'little') * 480
            expected.append(pcm)
            assert host.hub.receive_audio('owner', cp.AudioFrame(cp.FRAME_AUDIO_IN, 0, index, 24000, 0, pcm))

        async def send(command):
            if isinstance(command, Audio):
                delivered.append(command.pcm)
                if len(delivered) == 3:
                    if maintenance == 'offer':
                        call.pending_offers.append({'role': 'user', 'content': 'Fresh room fact'})
                    elif maintenance == 'revisit':
                        call.attention.revisit_at = 0
                    elif maintenance in ('renewal', 'native_quiet'):
                        host.due = True
                        call.session.renewal_ready = maintenance != 'native_quiet'
                    elif maintenance == 'preparation_failure':
                        call.preparing = asyncio.get_running_loop().create_future()
                        call.preparing.set_exception(RealtimeSetupError('credentials', 'Synthetic preparation refusal'))
                    elif maintenance == 'tool_refit':
                        # A withheld result asks for its fit; its open native call never lets the session go quiet.
                        call.session.renewal_ready, call.renewing = False, True
                        call.tool_refit.set()
                if maintenance == 'native_quiet' and len(delivered) == 12:
                    assert not reached
                    call.session.renewal_ready = True
                if len(delivered) >= 80:
                    host.hub.close('finite negative control')
                else:
                    enqueue()  # Keep three frames buffered, so the real mixer never runs out.
                await asyncio.sleep(.001)  # A nonempty drain may outlive its maintenance cadence.
            elif isinstance(command, ContextUpdate):
                reached.append('offer')
                host.hub.close('offer observed')

        async def apply_context_view():
            reached.append('context_view')
            host.hub.close('context view observed')
            return False

        host.context_view_pending = lambda: maintenance == 'context_view' and len(delivered) >= 3
        host.apply_context_view = apply_context_view
        call.session.send = send
        for _ in range(3):
            enqueue()
        try:
            if maintenance == 'preparation_failure':
                with pytest.raises(RealtimeSetupError, match='Synthetic preparation refusal'):
                    await asyncio.wait_for(call.peers(), 2)
                reached.append('preparation_failure')
            else:
                await asyncio.wait_for(call.peers(), 2)
                if maintenance in ('renewal', 'native_quiet'):
                    assert call.renewing
                    reached.append('renewal')
                elif maintenance == 'tool_refit' and not host.hub.closed:
                    reached.append('tool_refit')
            assert reached and 3 <= len(delivered) < 80, (maintenance, len(delivered), reached)
            # The peers worker hands every switch to consume, whose last check may still keep the incumbent: the page
            # hears "reconnecting" only from consume, once the switch is committed (EDGEREV2 Neon F6).
            assert cp.STATE_RECONNECTING not in states, states
            assert delivered == expected[:len(delivered)]
            if maintenance == 'revisit':
                assert call.attention.revisit_at is None
            if maintenance == 'native_quiet':
                assert len(delivered) >= 12
        finally:
            host.hub.close('finished')
            if call.preparing is not None and call.preparing.done():
                call.preparing.exception()
    asyncio.run(scenario())


def test_short_audio_burst_is_drained_within_one_maintenance_slice(monkeypatch):
    from types import SimpleNamespace
    from ouroboros.contracts.live_conversation import Audio
    from skills.live_conversation import driver
    from skills.live_conversation.driver import _Call
    # Driver-local time, not asyncio's clock: scheduler delays do not end this slice.
    monkeypatch.setattr(driver, 'time', SimpleNamespace(monotonic=lambda: 100.0))
    async def scenario():
        host = Host()
        call = _Call(host)
        call.session, call.input_rate = Session(), 24000
        history = []
        frames = [index.to_bytes(2, 'little') * 480 for index in range(1, 9)]
        host.hub.events = [cp.PeerAudio('owner', cp.PEER_OWNER, pcm) for pcm in frames]
        async def check(): history.append('check')
        def renewal_due():
            history.append('renewal')
            return False
        def next_event(_timeout):
            if host.hub.events:
                history.append('audio')
                return host.hub.events.pop(0)
            host.hub.ended_by_owner = True
            return None
        host.check, host.renewal_due, host.hub.next_event = check, renewal_due, next_event
        await asyncio.wait_for(call.peers(), 2)
        assert [x.pcm for x in call.session.sent if isinstance(x, Audio)] == frames
        first, last = history.index('audio'), len(history) - 1 - history[::-1].index('audio')
        assert history[first:last + 1] == ['audio'] * len(frames), history
        assert 'check' not in history, 'the host owns continuous control monitoring'
    asyncio.run(scenario())


@pytest.mark.parametrize('reason', ['owner_stop', 'panic', 'budget_exhausted'])
def test_host_control_watcher_ends_busy_audio_promptly_and_joins_the_driver(reason):
    from ouroboros.contracts.live_conversation import Audio
    from ouroboros.live_conversation import ConversationHost
    async def scenario():
        host = Host()
        stop, checked = asyncio.Event(), asyncio.Event()
        async def check():
            await asyncio.sleep(.08)  # a strict store/budget read may be slow
            if stop.is_set(): raise RealtimeSetupError(reason, 'Test control ended the call.')
            checked.set()
        host.check = check
        task, session = await started(host)
        controls = asyncio.create_task(ConversationHost.watch_controls(host))
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            await until(lambda: bool(session.sent))
            # All frames are already due. Even a send that completes without
            # suspending must give the independent control watcher a turn.
            frame = cp.PeerAudio('owner', cp.PEER_OWNER, b'\x01\x00' * 480)
            host.hub.events = [frame] * 100_000
            await checked.wait()
            await until(lambda: any(isinstance(x, Audio) for x in session.sent))
            assert not task.done(), 'ordinary control reads must keep the call alive'
            checked.clear()
            await asyncio.wait_for(checked.wait(), .4)
            stop.set()
            start = asyncio.get_running_loop().time()
            with pytest.raises(RealtimeSetupError, match=reason):
                await asyncio.wait_for(controls, .4)
            # The real host cancels and joins the feature when its watcher ends.
            task.cancel()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), .4)
            assert asyncio.get_running_loop().time() - start < .4
            assert host.hub.events, 'draining media must not starve the control watcher'
            sent = len(session.sent)
            await asyncio.sleep(.03)
            assert len(session.sent) == sent, 'no audio can escape after the driver is joined'
        finally:
            for child in (task, controls): child.cancel()
            await asyncio.gather(task, controls, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize('source', ['instructions', 'tool'])
def test_call_guidance_distinguishes_interrupting_an_answer_from_ending_the_call(tmp_path, source):
    from skills.live_conversation.call_setup import call_tools, session_options
    if source == 'instructions':
        text = session_options(Host()).instructions
    else:
        text = next(tool.description for tool in call_tools(tmp_path) if tool.name == 'end_call')
    text = ' '.join(text.split())
    for distinction in (
        'Use end_call only when the owner wants the whole call to end',
        'says goodbye or asks to hang up',
        "An interruption such as 'stop', 'enough' or 'wait' ends the current answer, not the call",
        'acknowledge briefly and listen for the next request',
    ):
        assert distinction in text, (source, distinction)


def test_call_text_allows_initiative_and_silence_and_keeps_the_language_caveat():
    from skills.live_conversation.call_setup import CALL_INSTRUCTIONS, languages_opening_sentence

    # The owner's 18.10 remarks: silence while a tool runs, and a voice unaware it could ask to see.
    text = " ".join(CALL_INSTRUCTIONS.split())  # the block is wrapped by hand
    assert "first say in a few words what I am doing, then call it" not in text
    assert "Silence is a finished choice" in text
    assert "I may speak first when it helps" in text
    assert "tools never pause the talk" not in text  # OpenAI withholds a response while a tool runs (I1 astra F7)
    assert "`attend` chooses how I watch and lets me look now" in text
    # 27.10: the OpenAI voice told the owner three times it had no desktop tools before it ever looked.
    assert "so I never say I cannot do something before I have looked" in text
    assert "never changes the language I speak" in text
    recorded = languages_opening_sentence(["ru-RU"])
    assert "You recorded ru-RU" in recorded and "ask rather than switch" in recorded
    assert "ask when unsure" in languages_opening_sentence([])


def test_repeated_drops_without_an_answer_end_the_call_instead_of_resuming_forever():
    from skills.live_conversation.driver import UNPROVEN_RESUMES

    async def scenario():
        host = Host()
        task, session = await started(host)
        try:
            for n in range(1, UNPROVEN_RESUMES + 2):
                session.emit('ready', input_rate=24000, output_rate=24000)
                session.emit('resumable', handle=f'handle-{n}')
                session.emit('closed', resumable=True, reason='lost')
                if n <= UNPROVEN_RESUMES:
                    await until(lambda: len(host.sessions) == n + 1)  # resumed on a fresh session
                    session = host.sessions[n]
            with pytest.raises(RealtimeSetupError, match='reconnect_failed'):
                await asyncio.wait_for(task, 2)
            assert len(host.sessions) == UNPROVEN_RESUMES + 1
        finally:
            host.hub.ended_by_owner = True
            if not task.done(): await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_recording_languages_before_any_speech_leaves_the_opening_turn_open(tmp_path):
    """Grok's first answer on 27.10 recorded the call languages and nothing more: the language tool was silent, so its
    result opened no answer and the owner heard silence. Recording languages is ordinary work now: its result leaves
    the turn open for the first words, and the reconnect that applies the languages manufactures no words of its own
    (silence is the mind's choice through attend)."""
    from ouroboros.contracts.live_conversation import ToolOutputs
    async def scenario():
        host = Host()
        host.model = replace(host.model, honours=frozenset({'languages'}))
        tools = install_tools(host, tmp_path)
        assert not tools['set_call_languages'].silent
        task, session = await started(host, state_dir=tmp_path)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.renewal_ready = False
            session.emit('response_done', response_id='tool-response', usage={}, raw_usage={}, status='completed', continues=True)
            session.emit('tool_call', call_id='lang', name='set_call_languages', arguments='{"languages":["ru-RU"]}')
            await until(lambda: any(isinstance(x, ToolOutputs) for x in session.sent))
            assert [x for x in session.sent if isinstance(x, Respond)] == [Respond(host.opening)]
            assert next(x for x in session.sent if isinstance(x, ToolOutputs)).silent == ()  # the engine opens the next answer
            session.emit('response_started', response_id='first-words')
            session.emit('audio', item_id='greeting', rate=24000, pcm=b'\0' * 4800)
            session.emit('response_done', response_id='first-words', usage={}, raw_usage={}, status='completed')
            await until(lambda: any(item == 'greeting' for _, item in host.hub.audio))  # a receipt before its audio is never heard
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type': 'played', 'item_id': 'greeting', 'played_ms': 100}))
            session.renewal_ready = True
            await until(lambda: len(host.sessions) == 2)
            second = host.sessions[1]
            second.emit('ready', input_rate=24000, output_rate=24000)
            await asyncio.sleep(.04)
            assert not second.sent, 'a silent result does not offer a new turn'
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_recording_languages_after_ouroboros_spoke_asks_nothing_more(tmp_path):
    from ouroboros.contracts.live_conversation import ContextUpdate, ToolOutputs
    async def scenario():
        host = Host()
        host.model = replace(host.model, honours=frozenset({'languages'}))
        install_tools(host, tmp_path)
        task, session = await started(host, state_dir=tmp_path)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.renewal_ready = False
            session.emit('audio', item_id='greeting', rate=24000, pcm=b'\0' * 4800)
            session.emit('response_done', response_id='greeting', usage={}, raw_usage={}, status='completed', continues=True)
            session.emit('tool_call', call_id='lang', name='set_call_languages', arguments='{"languages":["ru-RU"]}')
            await until(lambda: any(isinstance(x, ToolOutputs) for x in session.sent))
            session.emit('response_started', response_id='after-languages')  # the result's own answer
            session.emit('response_done', response_id='after-languages', usage={}, raw_usage={}, status='completed')
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type': 'played', 'item_id': 'greeting', 'played_ms': 100}))
            session.renewal_ready = True
            await until(lambda: len(host.sessions) == 2)
            second = host.sessions[1]
            second.emit('ready', input_rate=24000, output_rate=24000)
            await asyncio.sleep(.05)
            assert not any(isinstance(x, (Respond, ContextUpdate)) for x in second.sent)
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_a_blind_engine_is_told_so_in_its_instructions():
    """A Grok call named an invented vendor and took a screenshot it could not see (27.10)."""
    from dataclasses import replace
    from skills.live_conversation.call_setup import session_options
    host = Host()
    host.model = replace(host.model, vision=False)
    text = session_options(host).instructions
    assert 'This call runs on Test; it hears speech and does not see images' in text
    # 28.10: analyze_screenshot reads only this task's browser screenshot; a desktop screenshot's file
    # is read with vlm_query, and the voice that followed the old wording got a refusal.
    assert 'vlm_query with that file_path describes it in text' in text
    assert 'A desktop screenshot is not the remote shared source' in text
    seeing = session_options(Host()).instructions
    assert 'vlm_query' not in seeing.split('This call runs on', 1)[1].split('.', 1)[0]


@pytest.mark.parametrize('joined', [False, True])
def test_nobody_joining_ends_as_not_connected_and_leaving_as_peers_left(monkeypatch, joined):
    """The same empty hub meant two things (27.10): a call nobody ever joined and a call everyone left."""
    from skills.live_conversation import driver as module
    monkeypatch.setattr(module, 'EMPTY_CALL_GRACE_S', 0.05)
    async def scenario():
        host = Host()
        present = {'on': joined}
        host.hub.peers = lambda: [SimpleNamespace(role=cp.PEER_OWNER, mic=True)] if present['on'] else []
        task, session = await started(host)
        session.emit('ready', input_rate=24000, output_rate=24000)
        if joined:
            await asyncio.sleep(0.1)
            present['on'] = False
        with pytest.raises(RealtimeSetupError, match='peers_left' if joined else 'not_connected'):
            await asyncio.wait_for(task, 3)
    asyncio.run(scenario())


def test_a_silent_batch_that_finds_renewal_due_after_speech_asks_nothing_more(tmp_path):
    """The other direction of the R15 conditional: once Ouroboros was heard, a silent tool batch that renews the
    session for capacity opens no response on the replacement."""
    async def scenario():
        host = Host()
        host.model = replace(host.model, honours=frozenset({'languages'}))
        install_tools(host, tmp_path)
        task, session = await started(host, state_dir=tmp_path)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.emit('audio', item_id='greeting', rate=24000, pcm=b'\0' * 4800)
            session.emit('response_done', response_id='greeting', usage={}, raw_usage={}, status='completed', continues=True)
            # A page reports playback only of audio it was sent: wait for the driver to take the item, then for it to
            # consume the receipt (a receipt that comes first is clamped to 0 ms and the item is never heard).
            await until(lambda: host.hub.audio)
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type': 'played', 'item_id': 'greeting', 'played_ms': 100}))
            await until(lambda: not host.hub.events)
            host.due = True  # capacity: the batch takes the renewal branch
            session.emit('tool_call', call_id='lang', name='set_call_languages', arguments='{"languages":["ru-RU"]}')
            await until(lambda: len(host.sessions) == 2)
            second = host.sessions[1]
            second.emit('ready', input_rate=24000, output_rate=24000)
            await asyncio.sleep(.05)
            assert not any(isinstance(x, Respond) for x in second.sent)
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_a_fully_played_item_is_heard_though_its_report_floors_a_millisecond_short():
    """27.10 (383ca566): 9,800 ms of speech reports 9,799 played after the 24 -> 48 kHz resample. The item
    stayed "unheard", so the call was never quiet for a renewal and a barge-in truncated a finished item."""
    from skills.live_conversation.driver import _Call
    call = _Call(Host())
    call.audio_ms['said'] = 9800.0
    call.played['said'] = 9799
    assert call.heard('said') and not call.unheard()
    call.played['said'] = 9400
    assert not call.heard('said') and call.unheard()  # control: a real remainder is still unheard
    call.interrupted.add('said')
    assert not call.unheard()  # an interrupted item is never waited for


@pytest.mark.parametrize('engine', ['gemini-one-batch', 'transcript-after-the-answer', 'response-named-for-the-words',
                                    'never-recognised'])
def test_history_keeps_speaking_order_between_the_owners_words_and_the_answer(monkeypatch, engine):
    """#3633. An answer's row follows the owner's words begun before its response, even when recognition closes them
    after the answer was heard: ordinary Gemini closes both captions at one turn completion paced to the end of
    playback (28.10), its answer's first; OpenAI and xAI transcribe beside the response. Words begun after an answer
    (a barge-in, or the owner speaking right after hearing it) never hold its row, and owner rows are never held."""
    from skills.live_conversation import driver
    calls = []

    class Observed(driver._Call):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            calls.append(self)
    monkeypatch.setattr(driver, '_Call', Observed)

    def caption(speaker, item, text, final=True):
        return LiveEvent('caption', {'speaker': speaker, 'item_id': item, 'text': text, 'final': final})

    def done(response):
        return LiveEvent('response_done', {'response_id': response, 'usage': {}, 'raw_usage': {}, 'status': 'completed',
                                           'continues': False})

    async def heard(host, session, response, item, text, *, before=()):
        session.events.put_nowait([*before, LiveEvent('response_started', {'response_id': response}),
                                   LiveEvent('audio', {'item_id': item, 'rate': 24000, 'pcm': b'\0' * 960}),
                                   caption('ouroboros', item, text, final=False)])
        await until(lambda: item in calls[0].audio_ms)
        host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type': 'played', 'item_id': item, 'played_ms': 20}))
        await until(lambda: calls[0].heard(item))

    def texts(host):  # first rows only: a proof the receipt brings after a caption is a version of the same words
        firsts = {}
        for row in host.captions:
            firsts.setdefault((row['speaker'], row['item_id']), row['text'])
        return list(firsts.values())

    async def scenario():
        host = Host()
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.input_pending = True  # the adapter's fact: words said or awaiting their transcript
            if engine == 'response-named-for-the-words':  # no VAD start: the transcript names the answer under way
                await heard(host, session, 'r1', 'noon', 'Noon.')
                session.events.put_nowait([LiveEvent('input_started', {'response_id': 'r1'}),
                                           caption('owner', 'asked', 'What time is it?', final=False)])
            else:
                start = [LiveEvent('input_started'), caption('owner', 'asked', 'What time is it?', final=False)]
                if engine != 'gemini-one-batch':
                    start.append(LiveEvent('input_done'))  # speech stopped; its transcript is still to come
                await heard(host, session, 'r1', 'noon', 'Noon.', before=start)
            if engine in ('gemini-one-batch', 'response-named-for-the-words'):
                session.input_pending = False
                session.events.put_nowait([caption('ouroboros', 'noon', 'Noon.'), caption('owner', 'asked', 'What time is it?'),
                                           LiveEvent('input_done'), done('r1')])
            else:
                session.events.put_nowait([caption('ouroboros', 'noon', 'Noon.'), done('r1')])
                await until(lambda: 'noon' not in calls[0].pending_spoken)
                await asyncio.sleep(.05)
                assert not host.captions, 'a heard answer waits for the words begun before it'
                assert 'pending_spoken' in calls[0].quiet_blockers(), 'a held answer keeps the call from switching'
                session.input_pending = False
                # A failed transcript reported with no caption: the words close once nothing is said or awaited.
                session.events.put_nowait([] if engine == 'never-recognised' else [caption('owner', 'asked', 'What time is it?')])
            expected = ['Noon.'] if engine == 'never-recognised' else ['What time is it?', 'Noon.']
            await until(lambda: len(texts(host)) == len(expected))
            assert texts(host) == expected, 'the answer is written after the words it answers'
            await heard(host, session, 'r2', 'more', 'Anything else?')
            session.input_pending = True
            session.events.put_nowait([LiveEvent('input_started'), caption('owner', 'after', 'No, thanks.', final=False),
                                       caption('ouroboros', 'more', 'Anything else?')])
            await until(lambda: len(texts(host)) == len(expected) + 1)
            assert texts(host)[-1] == 'Anything else?', 'words begun after an answer never hold it'
            assert 'pending_spoken' not in calls[0].quiet_blockers()
            session.input_pending = False
            session.events.put_nowait([caption('owner', 'after', 'No, thanks.'), LiveEvent('input_done'), done('r2')])
            await until(lambda: len(texts(host)) == len(expected) + 2)
            assert texts(host) == [*expected, 'Anything else?', 'No, thanks.']
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_an_answer_held_for_newer_words_never_holds_an_older_answer(monkeypatch):
    """#3633, both answers held: R1 answers A, R2 began after B began. R2's final caption came first and R1's late.
    A's words release R1 at once though R2 still waits for B's; B's words then release R2."""
    from skills.live_conversation import driver
    calls = []

    class Observed(driver._Call):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            calls.append(self)
    monkeypatch.setattr(driver, '_Call', Observed)

    def caption(speaker, item, text, final=True):
        return LiveEvent('caption', {'speaker': speaker, 'item_id': item, 'text': text, 'final': final})

    async def heard(host, session, before, response, item, text):
        session.events.put_nowait([*before, LiveEvent('response_started', {'response_id': response}),
                                   LiveEvent('audio', {'item_id': item, 'rate': 24000, 'pcm': b'\0' * 960}),
                                   caption('ouroboros', item, text, final=False)])
        await until(lambda: item in calls[0].audio_ms)
        host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type': 'played', 'item_id': item, 'played_ms': 20}))
        await until(lambda: calls[0].heard(item))

    async def scenario():
        host = Host()
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.input_pending = True  # both utterances await their transcripts
            await heard(host, session, [LiveEvent('input_started'), LiveEvent('input_done')], 'r1', 'one', 'First answer.')
            await heard(host, session, [LiveEvent('input_started'), LiveEvent('input_done')], 'r2', 'two', 'Second answer.')
            session.events.put_nowait([caption('ouroboros', 'two', 'Second answer.'), caption('ouroboros', 'one', 'First answer.')])
            await until(lambda: len(calls[0].spoken_rows) == 2)
            session.events.put_nowait([caption('owner', 'a', 'First words.')])
            await until(lambda: len(host.captions) == 2)
            assert [row['text'] for row in host.captions] == ['First words.', 'First answer.'], 'R2 holds no older answer'
            assert [row['text'] for _, row in calls[0].spoken_rows] == ['Second answer.'], 'R2 still waits for B'
            session.input_pending = False
            session.events.put_nowait([caption('owner', 'b', 'Second words.')])
            await until(lambda: len(host.captions) == 4)
            assert [row['text'] for row in host.captions] == ['First words.', 'First answer.', 'Second words.',
                                                             'Second answer.']
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_a_final_for_an_item_never_matched_closes_no_later_words(monkeypatch):
    """#3633. A final whose item matched no open words (a stray failure while only named words were open) closes
    nothing, and neither does its repeat once newer, unnamed words have begun: they still release their answer only
    with their own caption."""
    from skills.live_conversation import driver
    calls = []

    class Observed(driver._Call):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            calls.append(self)
    monkeypatch.setattr(driver, '_Call', Observed)

    def caption(speaker, item, text, final=True):
        return LiveEvent('caption', {'speaker': speaker, 'item_id': item, 'text': text, 'final': final})

    def texts(host):
        return [row['text'] for row in host.captions]

    async def scenario():
        host = Host()
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.input_pending = True
            session.events.put_nowait([LiveEvent('input_started', {'item_id': 'asked'}), LiveEvent('input_done'),
                                       caption('owner', 'stray', '')])  # matches no words that no item names
            session.events.put_nowait([caption('owner', 'asked', 'What time is it?'),
                                       LiveEvent('input_started'), LiveEvent('input_done'),
                                       LiveEvent('response_started', {'response_id': 'r2'}),
                                       LiveEvent('audio', {'item_id': 'two', 'rate': 24000, 'pcm': b'\0' * 960}),
                                       caption('ouroboros', 'two', 'Two.')])
            await until(lambda: 'two' in calls[0].audio_ms)
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type': 'played', 'item_id': 'two', 'played_ms': 20}))
            await until(lambda: calls[0].spoken_rows)
            session.events.put_nowait([caption('owner', 'stray', '')])  # the stray final again
            await asyncio.sleep(.05)
            assert texts(host) == ['What time is it?'], 'a repeat of an unmatched final closes no later words'
            session.input_pending = False
            session.events.put_nowait([caption('owner', 'more', 'One more thing.')])
            await until(lambda: len(host.captions) == 3)
            assert texts(host) == ['What time is it?', 'One more thing.', 'Two.']
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('recognition', ['newer-first', 'newer-unnamed', 'older-failed'])
def test_a_newer_transcript_landing_first_never_releases_an_older_answer(monkeypatch, recognition):
    """#3633, OpenAI and xAI: transcripts of different utterances land in any order, so the adapter names each
    utterance's item as it begins. The owner asked, heard the answer and spoke again while the question still awaited
    its transcript. The newer words are written as they come and never release the answer, also when their start named
    no item; its own words do, as does their failed recognition (an empty final), ahead of newer words, and that empty
    final leaves the meeting's evidence to the words it describes."""
    from skills.live_conversation import driver
    calls = []

    class Observed(driver._Call):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            calls.append(self)
    monkeypatch.setattr(driver, '_Call', Observed)

    def caption(speaker, item, text, final=True):
        return LiveEvent('caption', {'speaker': speaker, 'item_id': item, 'text': text, 'final': final})

    def texts(host):
        return [row['text'] for row in host.captions]

    async def scenario():
        host = Host()
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            session.input_pending = True  # the adapter's fact: words awaiting their transcript
            session.events.put_nowait([LiveEvent('input_started', {'item_id': 'asked'}), LiveEvent('input_done'),
                                       LiveEvent('response_started', {'response_id': 'r1'}),
                                       LiveEvent('audio', {'item_id': 'noon', 'rate': 24000, 'pcm': b'\0' * 960}),
                                       caption('ouroboros', 'noon', 'Noon.')])
            await until(lambda: 'noon' in calls[0].audio_ms)
            host.hub.events.append(cp.PeerControl('peer', cp.PEER_OWNER, {'type': 'played', 'item_id': 'noon', 'played_ms': 20}))
            await until(lambda: calls[0].spoken_rows)
            named = {} if recognition == 'newer-unnamed' else {'item_id': 'more'}  # xAI may name no item at its start
            session.events.put_nowait([LiveEvent('input_started', named), LiveEvent('input_done')])
            if recognition in ('newer-first', 'newer-unnamed'):
                session.events.put_nowait([caption('owner', 'more', 'One more thing.')])
                await until(lambda: texts(host))
                await asyncio.sleep(.05)
                assert texts(host) == ['One more thing.'], 'newer words never release the answer to older ones'
                session.input_pending = False
                session.events.put_nowait([caption('owner', 'asked', 'What time is it?')])
                expected = ['One more thing.', 'What time is it?', 'Noon.']
            else:
                await until(lambda: calls[0].words_begun == 2 and not calls[0].input_open)
                host.hub.events.extend([  # the platform report and frame arrive after the newer recording ended
                    cp.PeerControl('meeting', cp.PEER_MEETING, {'type': 'participant', 'label': 'Alice', 'speaking': True}),
                    cp.PeerAudio('meeting', cp.PEER_MEETING, b'\0\0'),
                    cp.PeerControl('meeting', cp.PEER_MEETING, {'type': 'participant', 'label': 'Alice', 'speaking': False})])
                await until(lambda: not host.hub.events)
                session.events.put_nowait([caption('owner', 'asked', '')])  # its recognition failed
                await until(lambda: texts(host))
                assert texts(host) == ['Noon.'], 'its own words, closed without text, release it at once'
                session.input_pending = False
                session.events.put_nowait([caption('owner', 'more', 'One more thing.')])
                expected = ['Noon.', 'One more thing.']
            await until(lambda: len(host.captions) == len(expected))
            assert texts(host) == expected
            if recognition == 'older-failed':
                assert host.captions[-1]['heard'] and 'speaker_label' not in host.captions[-1]
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
    asyncio.run(scenario())


def test_a_resume_keeps_the_recognition_its_session_holds_and_a_fresh_connection_takes_the_list():
    """#4426 Gemini: a resume sends the setup its session was created with; a fresh connection takes the recorded list."""
    from skills.live_conversation.call_setup import session_options
    host = Host()
    host.model = replace(host.model, honours=frozenset({'languages'}))
    host.state.update(languages=(), recognition=())
    host.state['languages'] = ('ru-RU',)  # recorded on an engine that takes it only with a fresh connection
    assert session_options(host, 'handle').languages == ()
    assert 'no languages recorded' in session_options(host, 'handle').instructions
    assert session_options(host, '').languages == ('ru-RU',)


def test_language_results_say_only_what_the_session_reported():
    """The mind decides from these words: a retry promises no pin, an echo is an acceptance, several languages mean
    per-utterance detection, and no branch is unreachable."""
    from skills.live_conversation.call_setup import NEXT_CONNECTION, RECONNECTING, languages_result
    several = ('ru-RU', 'en-US')
    retry = languages_result(several, None)
    assert 'reconnection at the next pause applies it, and later calls start with the list' in retry and 'expects' not in retry
    assert languages_result(('ru-RU',), ('ru-RU',)) == (
        'Recorded: ru-RU. The engine accepted ru-RU for speech recognition now; later calls start with the list.')
    detection = languages_result(several, ())
    assert 'takes one language at a time' in detection and 'detects the language of each utterance' in detection
    refused = languages_result(('ru-RU',), ())  # #4446: the engine did not take the one recorded code
    assert 'did not take ru-RU' in refused and 'detects the language of each utterance itself' in refused
    assert 'later calls start with the list' in refused, 'the saved list survives the refusal'
    assert 'detects the language of each utterance' in languages_result((), ())
    assert 'reconnects now' in languages_result(several, RECONNECTING)
    assert 'only when it starts a fresh connection' in languages_result(several, NEXT_CONNECTION)
    assert languages_result(several, 'unchanged') == 'Recorded: unchanged (ru-RU, en-US); later calls start with the list.'


def test_one_recorded_language_its_engine_did_not_take_leaves_this_call_detecting(tmp_path, providers):
    """#4446: the tool records the list -- it stays for the next call -- reports detection for this one and asks
    for no renewal. The next call opens with that list on the OpenAI adapter, whose transcriber refuses the code:
    once the echo of the setup asked again with no code confirms detection, the call records that recognition
    beside the unchanged list, and the call ends as any call does."""
    import json
    from skills.live_conversation.call_setup import (call_tools, languages_waiting, recorded_call_languages,
                                                     session_options)
    from tests._grok_openai_wire import Wire, selected

    host = SimpleNamespace(state={}, hub=SimpleNamespace(spec=SimpleNamespace(presence_binding_id='')))
    async def refused_the_code(languages):
        return ()  # the engine did not take the one code: detection, in place
    host.state['take_languages'] = refused_the_code
    tools = {tool.name: tool for tool in call_tools(str(tmp_path))}
    result = asyncio.run(tools['set_call_languages'].handler(host, {'languages': ['ru-RU']}))
    assert host.state['languages'] == ('ru-RU',) and host.state['recognition'] == ()
    assert not host.state.get('refit_after_answer'), 'detection in place needs no renewal'
    assert not languages_waiting(host.state), 'a fresh connection would answer that list the same'
    assert 'did not take ru-RU' in result and 'detects the language of each utterance itself' in result
    assert 'later calls start with the list' in result
    again = asyncio.run(tools['set_call_languages'].handler(host, {'languages': ['ru-RU']}))
    assert again == result, 'the same list again says what recognition holds, not merely "unchanged"'
    help_text = ' '.join(tools['set_call_languages'].description.split())
    assert 'The list is saved and later calls start with it' in help_text
    assert 'names detection only once the engine has confirmed it' in help_text

    class RefusedAtSetup(Wire):
        """The transcriber's answer recorded 28.11.2026 for a code it does not take, naming the setup's event."""
        async def send(self, raw):
            event = json.loads(raw)
            if event.get('event_id') != 'setup_session':
                return await super().send(raw)
            self.sent.append(event)
            self.put({'type': 'error', 'error': {'type': 'invalid_request_error', 'code': 'invalid_value',
                      'param': 'session.audio.input.transcription.language', 'event_id': 'setup_session'}})

    async def scenario():
        call = Host()
        call.model = replace(call.model, honours=frozenset({'languages'}))
        wires = []
        async def open_real(consume, options):
            wires.append(wire := RefusedAtSetup())
            session = providers['openai'].session(selected(tools=call.schemas), options, connect=wire.connect,
                                                  observe=lambda *_: None)
            call.sessions.append(session)
            call.options.append(options)
            await session.open()
            try:
                return await consume(session)
            finally:
                await session.close()
        call.session = open_real
        task, session = await started(call, state_dir=tmp_path)
        try:
            await until(lambda: call.state.get('recognition') == ())  # the record a fresh open made was the list
            assert call.options[0].languages == ('ru-RU',) and session.recognition_held == ()
            assert not languages_waiting(call.state), 'the list its engine answered waits for no fresh connection'
            assert call.state['languages'] == ('ru-RU',) == recorded_call_languages(tmp_path)
            assert session_options(call).languages == ('ru-RU',), 'a fresh connection still opens with the list'
        finally:
            call.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)
        assert len(call.sessions) == 1 and wires[0].closed
    asyncio.run(scenario())


def test_returning_to_a_previously_refused_language_is_reported_if_renewal_fails(tmp_path):
    from skills.live_conversation.call_setup import call_tools, languages_waiting, recorded_call_languages
    from skills.live_conversation.driver import _Call

    async def scenario():
        host = Host()
        call = _Call(host)
        call.connected.set()
        host.state["recognition"] = ()
        requested, notices = [], []
        answers = iter(((), (), None))  # confirmed fallback, accepted detection, then no update applied

        async def update(languages):
            requested.append(languages)
            return next(answers)

        async def refuse(_options):
            raise RealtimeSetupError('rate_limit', 'synthetic candidate refusal')

        async def record_fact(text):
            notices.append(text)

        host.prepare_session, host.record_fact = refuse, record_fact
        incumbent = call.session = SimpleNamespace(update_languages=update, silent_context_updates=True)
        call.delivered_catalog = tuple(host.schemas)
        tool = next(tool for tool in call_tools(tmp_path) if tool.name == 'set_call_languages')
        language = {'languages': ['bn-BD']}

        fallback = await tool.handler(host, language)
        assert 'did not take bn-BD' in fallback and 'now detects' in fallback
        assert await tool.handler(host, language) == fallback
        assert not languages_waiting(host.state), 'the unchanged selection retains its confirmed fallback'
        assert 'now detects' in await tool.handler(host, {'languages': []})
        assert 'next pause' in await tool.handler(host, language)
        assert requested == [('bn-BD',), (), ('bn-BD',)]
        assert recorded_call_languages(tmp_path) == ('bn-BD',) and host.state['recognition'] == ()
        assert host.state['refit_after_answer'] and not call.language_switch

        call.request_renewal()
        await asyncio.gather(call.preparing, return_exceptions=True)
        await call.check_preparation()
        assert call.session is incumbent and not call.renewing
        assert sum('the recorded recognition languages' in notice for notice in notices) == 1, notices

    asyncio.run(scenario())
