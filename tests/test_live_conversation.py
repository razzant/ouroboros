"""Isolated consumers only. No credentials, provider sockets or device capture.

Run through scripts/safe_test.py. Echoes prove our consumers, not vendor acceptance.
Raw wire/ledger receipts are exported even when assertions fail.
"""
from __future__ import annotations
from ouroboros.memory_view_job import canonical_view
import asyncio
import base64
import copy
import json
import shutil
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests._extension_loader_shared import _clear_loader_state  # noqa: F401
from tests._live_world import host_world as host_world

ROOT = Path(__file__).resolve().parents[1]
ENGINES = [('openai_realtime', 'openai'), ('grok_realtime', 'grok'), ('gemini_live', 'gemini')]


def wait_for(predicate, timeout=10):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        value = predicate()
        if value:
            return value
        time.sleep(.01)
    raise AssertionError("timed out waiting for live call evidence")


@pytest.fixture
def packages(tmp_path):
    from ouroboros import extension_loader
    from ouroboros.skill_loader import (find_skill, save_enabled, SkillReviewState,
                                       requested_skill_permissions, save_skill_grants)
    drive = tmp_path / 'packages'
    found = {}
    for name in ['live_conversation', *(name for name, _ in ENGINES)]:
        directory = drive / 'skills/external' / name
        shutil.copytree(ROOT / 'skills' / name, directory)
        skill = find_skill(drive, name)
        save_enabled(drive, name, True)
        skill = replace(skill, enabled=True, manifest=replace(skill.manifest, env_from_settings=[]),
                        review=SkillReviewState(status='pass', content_hash=skill.content_hash))
        permissions = requested_skill_permissions(skill.manifest.permissions, skill.manifest.subscribe_events)
        save_skill_grants(drive, name, [], content_hash=skill.content_hash, requested_keys=[],
                          granted_permissions=permissions, requested_permissions=permissions)
        assert extension_loader.load_extension(skill, lambda: {}, drive_root=drive) is None
        found[name] = skill
    yield drive, found
    for name in found:
        extension_loader.unload_extension(name)


class VoiceWire:
    """Synthetic vendor-dialect fixture with one ordinary read_file tool call."""
    def __init__(self, engine, path):
        self.engine, self.path = engine, path
        self.sent, self.received = [], []
        self.events = asyncio.Queue()
        self.session = {}
        self.invoked = False
        self.result_received = threading.Event()
        self.closed = False

    def put(self, value):
        self.events.put_nowait(value)

    async def recv(self):
        value = await self.events.get()
        self.received.append(value)
        return json.dumps(value)

    def start_tool(self):
        if self.invoked:
            return
        self.invoked = True
        args = {'path': str(self.path)}
        if self.engine == 'gemini':
            self.put({'serverContent': {'inputTranscription': {'text': 'Read the synthetic canary.', 'finished': True}}})
            self.put({'toolCall': {'functionCalls': [{'id': 'read-1', 'name': 'read_file', 'args': args}]}})
        else:
            self.put({'type': 'conversation.item.input_audio_transcription.completed', 'item_id': 'owner-1',
                      'transcript': 'Read the synthetic canary.', 'status': 'completed'})
            self.put({'type': 'response.created', 'response': {'id': 'tools-1'}})
            self.put({'type': 'response.done', 'usage': {'input_audio_duration': 2}, 'response': {
                'id': 'tools-1', 'status': 'completed', 'usage': {'input_tokens': 100, 'output_tokens': 5},
                'output': [{'type': 'function_call', 'call_id': 'read-1', 'name': 'read_file',
                            'arguments': json.dumps(args)}]}})

    def answer(self):
        pcm = base64.b64encode(b'\x00\x00' * 480).decode()
        if self.engine == 'gemini':
            self.put({'serverContent': {'modelTurn': {'parts': [{'inlineData': {
                'mimeType': 'audio/pcm;rate=24000', 'data': pcm}}]},
                'outputTranscription': {'text': 'Synthetic canary read.'}}})
            self.put({'usageMetadata': {'promptTokenCount': 120, 'responseTokenCount': 12},
                      'serverContent': {'turnComplete': True}})
        else:
            self.put({'type': 'response.created', 'response': {'id': 'answer-1'}})
            self.put({'type': 'response.output_audio.delta', 'item_id': 'answer-item', 'delta': pcm})
            self.put({'type': 'response.output_audio_transcript.done', 'item_id': 'answer-item',
                      'transcript': 'Synthetic canary read.'})
            self.put({'type': 'response.done', 'usage': {'input_audio_duration': 3}, 'response': {
                'id': 'answer-1', 'status': 'completed', 'usage': {'input_tokens': 120, 'output_tokens': 12}, 'output': []}})

    async def send(self, raw):
        event = json.loads(raw)
        self.sent.append(event)
        kind = event.get('type')
        if 'setup' in event:
            self.put({'setupComplete': {}})
        elif kind == 'session.update':
            # Records and echoes are copies: a later update never rewrites an earlier request or echo.
            for key, value in copy.deepcopy(event['session']).items():
                if key == 'audio' and key in self.session:
                    for direction, fields in value.items():
                        self.session['audio'].setdefault(direction, {}).update(fields)
                else:
                    self.session[key] = value
            echo = copy.deepcopy(self.session)
            transcription = echo.get('audio', {}).get('input', {}).get('transcription')
            if isinstance(transcription, dict):  # the recorded dialects (probes/languages, 28.11.2026)
                if self.engine == 'openai':  # the whole object, prompt null added, an omitted language null
                    echo['audio']['input']['transcription'] = {'language': None, 'prompt': None, **transcription}
                elif self.engine == 'grok' and transcription.get('language_hint') is None:
                    echo['audio']['input']['transcription'] = {}  # a cleared hint
            self.put({'type': 'session.updated', 'session': echo})
        elif kind == 'conversation.item.create':
            self.put({'type': 'conversation.item.done', 'item': event['item'],
                      'previous_item_id': event.get('previous_item_id')})
            if event['item']['type'] == 'function_call_output':
                self.result_received.set()
        elif kind == 'response.create':
            self.answer()
        elif kind == 'input_audio_buffer.append' or 'audio' in event.get('realtimeInput', {}):
            self.start_tool()
        elif 'toolResponse' in event:
            self.result_received.set()
            self.answer()
        elif kind == 'conversation.item.truncate':
            self.put({'type': 'conversation.item.truncated', 'item_id': event['item_id'], 'audio_end_ms': event['audio_end_ms']})

    @asynccontextmanager
    async def connect(self, model):
        try:
            yield self
        finally:
            self.closed = True



def test_typed_port_default_model_offer_and_unknown_model(host_world):
    from ouroboros.live_conversation import call_offer, LiveConversationTurn
    from ouroboros.contracts.realtime import RealtimeSetupError
    state, host = host_world, host_world.host
    assert host.config is state.config and host.model.id == 'voice-test'
    assert host.state == {} and host.opening
    assert call_offer(state.config)['offered'] is True
    assert call_offer(replace(state.config, enabled=False))['reason'] == 'calls_disabled'
    assert call_offer(replace(state.config, provider='missing:voice'))['reason'] == 'provider_unavailable'
    state.settings.clear()
    assert call_offer(state.config)['reason'] == 'credential'
    state.settings['TEST_CREDENTIAL'] = 'test-credential'
    with pytest.raises(RealtimeSetupError, match='model_unavailable'):
        LiveConversationTurn(state.feature, replace(state.config, model='unknown'), host.turn.spec, publish=lambda _: None)


@pytest.mark.parametrize('host_world', [(mode, window, basis) for mode in ('max', 'low', 'nano')
                                      for window, basis in ((80000, 'estimator'), (92000, 'provider'),
                                                            (500000, 'provider'))], indirect=True)
def test_real_books_call_uses_ordinary_owner_mode_and_window_ladder(host_world):
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.loop_model_call import _main_context_profile
    from ouroboros.tool_policy import initial_tool_schemas
    from skills.live_conversation.call_setup import CALL_INSTRUCTIONS, languages_opening_sentence

    host = host_world.host
    original = host.plan
    facts = host.model.facts
    options = LiveOptions(instructions=CALL_INSTRUCTIONS + '\n' + languages_opening_sentence(('en-US',)),
                          languages=('en-US',))
    rows = [*host.messages, {'role': 'system', 'content': options.instructions}]
    args = dict(window_tokens=facts.conversation_window_tokens, known_window=True, ratio=1.0,
                output_reserve=original.output_reserve_tokens, tool_schemas=host.schemas,
                current_messages=rows)
    ordinary = original.reproject_for_route(**args, start_mode=original.initial_mode)
    projected = ordinary.reproject_transcript(host.messages, ordinary.initial_mode)
    if (ordinary.initial_mode == 'max'
            and estimate_context_prompt_tokens(projected, host.schemas) + facts.working_reserve_tokens > facts.conversation_window_tokens):
        projected = [*projected, {'role': 'system', 'content': options.instructions}]
        ordinary = ordinary.reproject_for_route(**{**args, 'current_messages': projected},
                                                start_mode='max', select_mode='low')
        ordinary = ordinary.reproject_for_route(**{**args, 'current_messages': ordinary.reproject_transcript(projected, 'low')},
                                                start_mode='low')
    from ouroboros.llm_messages import project_wire_messages
    expected = project_wire_messages(ordinary.reproject_transcript(host.messages, ordinary.initial_mode))[0]
    expected_tools = initial_tool_schemas(host.tools, context_mode=ordinary.initial_mode, standing=False)
    expected_tools.extend(schema for schema in host.schemas if schema['function']['name'] in host.call_tools)

    async def consume(session):
        assert session.opened
        assert json.loads(session.selected.messages_json)[0] == expected
        assert json.loads(session.selected.tools_json) == expected_tools
        assert session.selected.mode == ordinary.initial_mode
        assert host._physical_context.profile == _main_context_profile(ordinary, ordinary.initial_mode)
    asyncio.run(host.session(consume, options))
    assert host_world.sessions[-1].closed
    assert host.plan.preferred_mode == original.preferred_mode
    if facts.conversation_window_tokens == 500000:
        assert host.plan.initial_mode == original.preferred_mode


def test_every_session_refits_current_canonical_rows_and_options(host_world, monkeypatch):
    from ouroboros.contracts.live_conversation import LiveOptions
    host = host_world.host
    opened = []
    async def consume(session):
        assert session.opened
        opened.append(session)
    async def run():
        await host.session(consume, LiveOptions(instructions='Feature then owner instructions', languages=('ru-RU',)))
        await host.observe_context({'content': 'NEW PEER FACT'})
        await host.session(consume, LiveOptions(instructions='Updated instructions'))
    asyncio.run(run())
    assert len(opened) == 2
    assert 'NEW PEER FACT' not in canonical(opened[0].wire) and 'NEW PEER FACT' in canonical(opened[1].wire)
    assert 'Feature then owner instructions' in canonical(opened[0].wire)
    assert 'Updated instructions' in canonical(opened[1].wire)
    assert all(session.closed for session in opened)
    assert opened[0].options.languages == ('ru-RU',)
    assert any(row.get('_host_context_kind') == 'call_observation' for row in host.messages)


def canonical(value):
    return json.dumps(value, ensure_ascii=False)


def test_physical_dispatch_minus_one_refuses_and_positive_passes(host_world, monkeypatch):
    from ouroboros.context_fit import ContextFitPlan
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.realtime_setup import session_candidate
    host = host_world.host
    host.model = replace(host.model, facts=replace(host.model.facts, basis='estimator'))
    # Freeze the passive window sentence here so changing W alone tests the
    # exact +/-1 guard, independently of the digits printed in the facts row.
    from ouroboros.context_budget import bound_host_row
    monkeypatch.setattr('ouroboros.context_measurement.room_fact',
        lambda *a, **kw: bound_host_row('ouroboros_context_facts', 'Fixture room facts.'))
    # An irreducible ordinary projection: the physical guard must still refuse.
    monkeypatch.setattr(ContextFitPlan, 'reproject_for_route', lambda plan, **kw: plan)
    _, request, _ = session_candidate(host, host_world.provider['session'], LiveOptions())
    raw = request.prompt_tokens_bounded_estimate
    host.model = replace(host.model, facts=replace(host.model.facts,
        conversation_window_tokens=raw + 10000 - 1))
    async def consume(session):
        pytest.fail('known overflowing physical request was dispatched')
    with pytest.raises(RealtimeSetupError, match='context_capacity'):
        asyncio.run(host.session(consume, LiveOptions()))
    assert not any(session.opened for session in host_world.sessions)
    host.model = replace(host.model, facts=replace(host.model.facts,
        conversation_window_tokens=raw + 10000 + 1))
    notices = []
    host.ctx.emit_progress_fn = notices.append
    async def allowed(session):
        assert session.opened
        host.response_started('fits')
        host.response_done('fits', usage={}, raw_usage={}, status='completed')
    asyncio.run(host.session(allowed, LiveOptions()))
    from ouroboros.usage_accounting import read_usage_records
    row, = read_usage_records(host.ctx.drive_root)
    assert row['physical_context']['capacity_total_tokens'] == raw + 10001
    assert row['physical_context']['measurement_density'] == 1.0
    assert any('Start room is smaller than requested' in notice for notice in notices)
    assert host._prepared_view[0]['work_room']['reason'] == 'start_room_shortfall'


def test_provider_density_uses_only_selected_text_and_estimator_stays_raw(host_world):
    from ouroboros.capability_evidence import resolve_main_token_density
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import session_candidate
    host = host_world.host
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=500000))
    options = LiveOptions(instructions='Feature instructions', languages=('ru-RU', 'en-US'))
    _, cold, _ = session_candidate(host, host_world.provider['session'], options)
    assert cold.physical_context.measurement_density == 1.0
    # A caption describes native audio; it is not an addition to selected TEXT.
    host.messages.append({'role': 'user', 'content': 'Native audio caption ' * 300})
    host.response_started('density')
    estimate = host._response_text_estimates['density']
    assert estimate == host._selected_raw_estimate  # the complete text-only provider envelope
    host.messages.pop()
    host.response_done('density', usage={'text_input_tokens': estimate * 2,
        'audio_input_tokens': 99999, 'image_input_tokens': 88888, 'video_input_tokens': 77777},
        raw_usage={'input_tokens_details': {'text_tokens': estimate * 2, 'audio_tokens': 99999}}, status='completed')
    assert resolve_main_token_density(host.ctx.drive_root, host.plan.route_fp, host.turn.model, view_kind=host.plan.view_kind,
                                      tokenizer=host.plan.density_scope)[0] == 2
    _, warm, _ = session_candidate(host, host_world.provider['session'], options)
    assert warm.physical_context.measurement_density == 2
    assert warm.prompt_tokens_estimate == warm.prompt_tokens_bounded_estimate * 2
    host.model = replace(host.model, facts=replace(host.model.facts, basis='estimator'))
    _, raw, _ = session_candidate(host, host_world.provider['session'], options)
    assert raw.physical_context.measurement_density == 1
    assert raw.prompt_tokens_estimate == raw.prompt_tokens_bounded_estimate
    host.response_started('grok')
    host.response_done('grok', usage={'text_input_tokens': estimate * 3},
        raw_usage={'input_tokens_details': {'text_tokens': estimate * 3}}, status='completed')
    host.model = replace(host.model, facts=replace(host.model.facts, basis='provider'))
    host.response_started('audio-only')
    host.response_done('audio-only', usage={'audio_input_tokens': estimate * 4}, raw_usage={}, status='completed')
    assert resolve_main_token_density(host.ctx.drive_root, host.plan.route_fp, host.turn.model, view_kind=host.plan.view_kind,
                                      tokenizer=host.plan.density_scope)[0] == 2


def test_instructions_and_provider_language_sentence_are_inside_fit(host_world):
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import session_candidate
    host = host_world.host
    _, plain, _ = session_candidate(host, host_world.provider['session'], LiveOptions())
    _, instructed, _ = session_candidate(host, host_world.provider['session'], LiveOptions(instructions='Owner instructions ' * 200))
    _, language, _ = session_candidate(host, host_world.provider['session'], LiveOptions(
        instructions='Owner instructions ' * 200, languages=('ru-RU', 'en-US')))
    assert plain.prompt_tokens_bounded_estimate < instructed.prompt_tokens_bounded_estimate < language.prompt_tokens_bounded_estimate


def test_call_tool_silent_replay_and_existing_row_change_receipt(host_world):
    host = host_world.host
    original = host.messages[0]
    async def edit(host, args):
        original['content'] = 'Changed existing system row.'
        return 'done'
    host.call_tools['set_test_language'] = replace(host.call_tools['set_test_language'], handler=edit)
    call = {'id': 'local-1', 'type': 'function', 'function': {'name': 'set_test_language', 'arguments': '{}'}}
    async def run():
        rows = await host.tool_batch([call])
        assert rows.silent == ('local-1',)
        assert any(row['content'] == 'Changed existing system row.' for row in rows)
        assert any(row.get('tool_call_id') == 'local-1' for row in rows)
        replay = await host.tool_batch([call])
        assert replay.silent == ('local-1',) and host.rounds == 1
    asyncio.run(run())


def test_tool_collision_refuses_but_distinct_feature_tools_join(host_world):
    from ouroboros.live_conversation import ConversationHost
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host
    assert 'set_test_language' in {s['function']['name'] for s in host.schemas}
    colliding = replace(host.call_tools['set_test_language'], name='read_file')
    host.turn.feature = {**host.turn.feature, 'call_tools': (colliding,)}
    with pytest.raises(RealtimeSetupError, match='tool_collision'):
        ConversationHost(host.turn, host.ctx, host.messages, host.tools, host.task, '', host.hub)


def test_captions_are_crash_durable_but_checkpoint_at_completed_turn(host_world, monkeypatch):
    from ouroboros.dialogue_store import iter_rows
    host = host_world.host
    checkpoints = []
    monkeypatch.setattr(host, 'checkpoint', checkpoints.append)
    async def run():
        await host.caption('owner', 'Durable owner speech', 'owner-1')
        await host.caption('owner', 'Durable owner speech', 'owner-1')
        await host.caption('ouroboros', 'Durable reply', 'answer-1', completed=True)
    asyncio.run(run())
    assert not checkpoints
    rows = list(iter_rows(host.ctx.drive_root, 'chat'))
    assert sum('Durable owner speech' in str(row) for row in rows) == 1
    spoken = [entry.row for entry in iter_rows(host.ctx.drive_root, 'chat') if entry.row.get('spoken')]
    assert len(spoken) == 1 and spoken[0]['text'] == 'Durable reply'
    assert spoken[0]['spoken']['status'] == 'played' and spoken[0]['role'] == 'assistant'
    assert spoken[0]['narration'] is True and spoken[0]['system_type'] == 'model_narration'
    assert not [entry for entry in iter_rows(host.ctx.drive_root, 'progress') if entry.row.get('spoken')]
    # No start event still leaves a settled, unknown-priced response.
    host.response_done('answer-1', usage={}, raw_usage={}, status='completed')
    assert checkpoints == ['ready']


def test_a_spoken_row_records_the_attempt_of_its_call_and_no_heard_row_does(host_world):
    """What I said in a call records which attempt of the call's work generated it, by that attempt's host-stamped
    owner (a first launch's is 0); my human's caption and words the call only heard record none."""
    from ouroboros.dialogue_store import iter_rows
    host = host_world.host
    host.ctx.task_metadata['_execution_owner'] = {'kind': 'direct', 'task_id': host.ctx.task_id, 'task_attempt': 0}
    async def run():
        await host.caption('owner', 'What I asked.', 'owner-9')
        await host.caption('owner', 'What the room said.', 'room-9', heard=True)
        await host.caption('ouroboros', 'What I answered.', 'answer-9', completed=True)
    asyncio.run(run())
    said = {entry.row['text']: entry.row.get('reply_attempt', 'none') for entry in iter_rows(host.ctx.drive_root, 'chat')
            if entry.row.get('source') == 'live_call'}
    assert said == {'What I asked.': 'none', 'Heard in the call: What the room said.': 'none', 'What I answered.': 0}


def test_finished_call_both_halves_reach_later_turn_memory(host_world):
    from tests._memory_view_context import room_text
    host = host_world.host
    async def run():
        await host.caption('owner', 'Remember the sapphire telescope?', 'owner-memory')
        await host.caption('ouroboros', 'The sapphire telescope is in the attic.', 'reply-memory', completed=True)
        host.response_done('reply-memory', usage={}, raw_usage={}, status='completed')
        await host.finish()
    asyncio.run(run())
    later = room_text(host.ctx.drive_root, {'id': 'later-text-turn', 'chat_id': host.turn.spec.chat_id})
    assert 'Remember the sapphire telescope?' in later
    assert 'The sapphire telescope is in the attic.' in later


def test_selected_opening_is_one_labelled_host_fact(host_world):
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import session_candidate
    host = host_world.host
    session, _, _ = session_candidate(host, host_world.provider['session'], LiveOptions())
    rows = json.loads(session.selected.messages_json)
    openings = [row for row in rows if host.opening in str(row['content'])]
    assert len(openings) == 1
    assert '[Host fact: a live call opened; not the owner\'s words]' in str(openings[0]['content'])
    assert any(row['role'] == 'system' for row in rows)


def test_renewal_uses_reported_held_input_and_growth(host_world):
    host = host_world.host
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=20000, working_reserve_tokens=10000))
    assert host.renewal_due() is False
    host.response_done('one', usage={'text_input_tokens': 4000}, raw_usage={}, status='completed')
    assert host.renewal_due() is False
    host.response_done('two', usage={'text_input_tokens': 8000}, raw_usage={}, status='completed')
    assert host.renewal_due() is True


@pytest.mark.parametrize(("action", "surface"), [('reload', 'provider'), ('disable', 'feature')])
def test_active_call_reload_waits_and_owner_disable_cancels(host_world, monkeypatch, surface, action):
    from concurrent.futures import ThreadPoolExecutor
    import contextvars
    from ouroboros import call_peers, extension_loader as loader, extension_registry_state as registry
    from ouroboros.contracts.live_conversation import LiveOptions
    host = host_world.host
    provider_name, feature_name = 'fixture', 'fixture-feature'
    api_instances = registry._extensions[provider_name].api_instances  # a loaded skill's api carries its drive root
    provider_bundle = registry._ExtensionRegistrations(generation_digest='generation',
        realtime_providers=['fixture:voice'], api_instances=api_instances)
    feature_bundle = registry._ExtensionRegistrations(generation_digest='generation',
        conversation_features=['fixture:call'], api_instances=api_instances)
    monkeypatch.setitem(registry._extensions, provider_name, provider_bundle)
    monkeypatch.setitem(registry._extensions, feature_name, feature_bundle)
    monkeypatch.setitem(host.turn.feature, 'skill', feature_name)
    monkeypatch.setattr(call_peers, 'get_hub', lambda call_id: host.hub)
    started, release, ended = threading.Event(), threading.Event(), threading.Event()
    sessions = []
    async def handler(port):
        async def consume(session):
            sessions.append(session)
            started.set()
            while not release.is_set():
                await asyncio.sleep(.01)
        try:
            await port.session(consume, LiveOptions())
        finally:
            ended.set()
    monkeypatch.setitem(host.turn.feature, 'handler', handler)
    name = provider_name if surface == 'provider' else feature_name
    subject = SimpleNamespace(name=name)
    current = {'skill': name, 'enabled': True, 'desired_live': True,
               'loaded_present': True, 'live_loaded': False, 'reason': 'ready'}
    monkeypatch.setattr(loader, 'runtime_state_for_skill_name', lambda *a, **kw: dict(current))
    monkeypatch.setattr(loader, '_finalize_extension_reconcile', lambda *a, **kw: None)
    loaded = []
    monkeypatch.setattr(loader, 'load_extension', lambda *a, **kw: loaded.append(a[0]) or None)
    def reconcile():
        return loader.reconcile_extension(name, host.ctx.drive_root, lambda: {}, skills=[subject], repo_path='')
    with ThreadPoolExecutor(max_workers=1) as executor:
        running = executor.submit(contextvars.copy_context().run, host.turn.run,
            host.ctx, list(host.messages), host.tools, task=host.task, initial_effort='')
        try:
            wait_for(started.is_set, timeout=30)
            if action == 'reload':
                refused = reconcile()
                assert refused['reason'] == 'live_call_active'
                assert refused['action'] == 'extension_reload_pending'
                assert not loaded and not ended.is_set()
                release.set()
                running.result(timeout=10)
                assert reconcile()['action'] == 'extension_loaded'
                assert loaded == [subject]
            else:
                current.update(enabled=False, desired_live=False, reason='disabled')
                assert reconcile()['action'] == 'extension_unloaded'
                result = running.result(timeout=10)
                assert result[1]['reason_code'] == 'cancelled'
                assert name not in registry._extensions and ended.is_set()
            assert sessions[-1].closed
        finally:
            release.set()
            running.result(timeout=10)


def test_selected_text_estimator_excludes_media():
    from ouroboros.realtime_setup import text_input_estimate
    text = {'type': 'text', 'text': 'Selected text'}
    def estimate(parts):
        return text_input_estimate([{'role': 'user', 'content': parts}], [])
    baseline = estimate([text])
    assert estimate([text, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + 'eA==' * 5000}},
                     {'type': 'input_audio', 'input_audio': {'data': 'eA==' * 5000}}]) == baseline
    assert estimate([{'type': 'text', 'text': 'More selected text ' * 100}]) > baseline


def test_call_observations_are_bound_to_the_granted_account(host_world):
    from ouroboros.context_window import record_observation
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import session_candidate

    host = host_world.host
    first = host.plan.route_fp
    record_observation(host.ctx.drive_root, first, refused=50_000)
    _, request, _ = session_candidate(host, host_world.provider["session"], LiveOptions())
    assert request.physical_context.capacity_total_tokens == 50_000
    host_world.settings["TEST_CREDENTIAL"] = "another-test-credential"
    _, request, _ = session_candidate(host, host_world.provider["session"], LiveOptions())
    assert host.plan.route_fp != first
    assert request.physical_context.window_observation_fp == host.plan.route_fp
    assert request.physical_context.capacity_total_tokens == host.model.facts.conversation_window_tokens


@pytest.mark.parametrize('vision', [False, True])
def test_a_blind_engine_receives_tool_images_as_captions(host_world, vision):
    """A screenshot in a Grok call raised vision_unsupported and closed the call (27.10 stand);
    the engine's catalog decides what it receives, the ordinary history keeps the image."""
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import session_candidate
    host = host_world.host
    host.model = replace(host.model, vision=vision)
    image = {'role': 'user', 'content': [
        {'type': 'text', 'text': '[image: shot.png; original: /tmp/shot.png]'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'},
         '_caption': '[image: shot.png; original: /tmp/shot.png]', '_source_path': '/tmp/shot.png'}]}
    async def shoot(host, args):
        host.messages.append(copy.deepcopy(image))
        return '{"ok": true}'
    host.call_tools['set_test_language'] = replace(host.call_tools['set_test_language'], handler=shoot)
    call = {'id': 'shot-1', 'type': 'function', 'function': {'name': 'set_test_language', 'arguments': '{}'}}
    rows = asyncio.run(host.tool_batch([call]))
    sent = [row for row in rows if row.get('role') == 'user']
    parts = sent[-1]['content']
    assert any(part.get('type') == 'image_url' for part in parts) is vision
    if not vision:
        text = ' '.join(part['text'] for part in parts)
        assert 'does not see images' in text and text.count('/tmp/shot.png') == 1  # the file is named once
    kept = [row for row in host.messages if row.get('role') == 'user' and isinstance(row.get('content'), list)][-1]
    assert any(part.get('type') == 'image_url' for part in kept['content'])  # the ordinary history keeps the image
    session, _, _ = session_candidate(host, host_world.provider['session'], LiveOptions())
    assert ('"image_url"' in session.selected.messages_json) is vision
    assert ('does not see images' in session.selected.messages_json) is not vision


def test_the_opening_is_the_cue_plus_the_engine_line_and_the_turn_tells_its_vision(host_world):
    """The opening is the call's first chat row: the cue for the model plus one owner-facing "Engine:" sentence
    that the room's call card shows (owner's choice 27.10); model instructions never ride in it (a long opening
    showed up as System bubbles). gateway/call_ws.py answers the call-open request with `supports_images`;
    dropping it broke every call on the stand ("The call could not start")."""
    host = host_world.host
    assert host.turn.opening == ('The owner has just opened this call and can hear you now. '
                                 'Engine: Fixture engine, Voice test; sees the shared screen.')
    assert host.turn.supports_images is host.turn.catalog_model.vision is True


def _stored(*_args, **_kwargs):
    """The store's answer for a stubbed Presence write: its row's sequence and the row (the host keeps its address)."""
    return [SimpleNamespace(seq=1, row={'chat_id': 1, 'ts': 'synthetic', 'text': 'stored'})]


@pytest.mark.parametrize('kind', ['own', 'heard', 'presence'])
def test_only_the_owners_own_call_speech_can_be_cited(host_world, monkeypatch, kind):
    from ouroboros.owner_words import cited_owner_basis, carried_owner_corpus
    host = host_world.host
    words = 'Keep the complete report. Use the other one for this task.'
    before = carried_owner_corpus(host.ctx)
    if kind == 'presence':
        host.turn.spec = replace(host.turn.spec, presence_binding_id='place')
        host.task['metadata']['presence'] = {'event': {'source_event_id': 'call-event'}}
        monkeypatch.setattr('ouroboros.presence_call.record_call_utterance', lambda *a, **kw: True)
        monkeypatch.setattr('ouroboros.dialogue_store.rows_by_client_id', _stored)
    asyncio.run(host.caption('owner', words, 'citation-item', heard=kind == 'heard'))
    assert cited_owner_basis(host.ctx, 'Use the other one')[0] is None
    basis, _error = cited_owner_basis(host.ctx, 'Use the other one', call_speech=True)
    assert bool(basis) is (kind == 'own')
    if basis:
        assert basis['cited'] == 'Use the other one' and basis['source'] == 'live_call'
    assert carried_owner_corpus(host.ctx) == before


@pytest.mark.parametrize('played_by,completed,confirmed', [('meeting', True, True), ('owner', True, False),
                                                           ('meeting', False, False), ('', True, False)])
def test_only_a_meeting_peers_reported_playback_makes_my_spoken_words_delivered(host_world, monkeypatch, played_by,
                                                                                completed, confirmed):
    """A Presence call's spoken caption is ``authored``; only a completed answer the meeting peer reported played reaches
    the receipt as ``delivered`` (its ``played_ms``). An interrupted answer, the owner's own peer, or no report confirms
    nothing, whatever the caption says."""
    host, recorded = host_world.host, []
    host.turn.spec = replace(host.turn.spec, presence_binding_id='place')
    host.task['metadata']['presence'] = {'event': {'source_event_id': 'call-event'}}
    monkeypatch.setattr('ouroboros.presence_call.record_call_utterance', lambda *a, **kw: recorded.append(kw) or True)
    monkeypatch.setattr('ouroboros.dialogue_store.rows_by_client_id', _stored)
    asyncio.run(host.caption('ouroboros', 'The agenda comes first.', 'said-1', played_ms=900, interrupted=not completed,
                             completed=completed, played_by=played_by, played_peer='peer-7' if played_by else ''))
    [kwargs] = recorded
    assert kwargs['direction'] == 'out' and kwargs['played_ms'] == (900 if confirmed else 0)
    assert kwargs['played_peer'] == ('peer-7' if played_by else '')




# Before the resident Body Map (26.11.2026) the premise was a Max start the window lowered to Low beside whole books
# (365k), whose Low frame carried both detailed chapter maps. A lowered Low now stands the Map at its parts from the
# start, so the Map has nothing left to spare there; the successor premise is a start that holds Max with the Map and
# every page whole (1M), whose first call request the voice window refuses: the floor rung of that unsent start is
# where the Map is spared (or not) while the old pages pay. The 80 pages stay as they are: they pay the frame below.
@pytest.mark.parametrize('host_world', [('max', 1_000_000, 'estimator')], indirect=True)
def test_primary_voice_start_room_policy_pays_its_frames_keeps_opened_sessions_untouched(host_world, monkeypatch):
    """The original case of the book maps (#3649) through the real ``session_candidate``, one world and one stub
    session: a story of long old pages a Max start holds whole beside the whole Body Map, and a voice window that
    refuses the first request. Before the call opens, the physical frame (reply reserve and the first send's own room
    kept) is paid by the old pages' written beginnings and the Body Map stays whole; the same preparation without the
    ``unsent_start`` that ``session_candidate`` hands its floor rung keeps the Map whole too, while this window holds
    my tellings beside it. An opened session whose request fits asks no start room and is not touched."""
    from ouroboros import context_fit as fit
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import measure_session_wire, session_candidate
    from tests import _memory_view_synthetic as syn

    host, factory = host_world.host, host_world.provider['session']
    host.model = replace(host.model, facts=replace(host.model.facts, basis='estimator'))
    story = [dict(page, lead_rule=1, text=f'Old project {n} ended with its decision. Detail {n}: ' + syn.prose(6_000))
             for n, page in enumerate(syn.pages(80, 0))]
    real = host.plan.core
    assert real.body_map_parts and real.section_root and real.section_task_id  # the Map can step to its parts here
    core = replace(real, memory_view=canonical_view(syn.snapshot(story=story)))
    base = fit.build_context_fit_plan(host_world.env, core, host_world.task, preferred_mode='max', tool_schemas=host.schemas,
                                      nano_base=host.plan.start_nano_base, route_resolver=host.turn.resolve_route)
    options = LiveOptions(instructions='Call feature instructions. ' * 20, languages=('en-US',))
    maps = [core.body_map]  # the whole Body Map as the repository's own books render it

    def text_of(messages):
        content = messages[0]['content']
        return content if isinstance(content, str) else '\n'.join(block['text'] for block in content)

    def pages_of(text):  # old pages shown whole, and at their written beginning alone
        began = [n for n in range(80) if f'Old project {n} ended with its decision.' in text]
        return sum(f'Detail {n}:' in text for n in began), sum(f'Detail {n}:' not in text for n in began)

    def prepare(window, *, opened=False, unsent_start=True):
        host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=window))
        host.plan = host.ctx.context_fit_plan = base
        host.messages[:] = copy.deepcopy(base.messages_for(base.initial_mode))
        host._session_opened = opened
        with monkeypatch.context() as patch:
            if not unsent_start:  # exactly the experimental argument, as an older ``session_candidate`` called it
                reproject = fit.ContextFitPlan.reproject_for_route
                patch.setattr(fit.ContextFitPlan, 'reproject_for_route', lambda self, **kw: reproject(
                    self, **{key: value for key, value in kw.items() if key != 'unsent_start'}))
            session, _, evidence = session_candidate(host, factory, options)
        return text_of(session.wire['messages']), evidence

    assert base.initial_mode == 'max' and base.preferred_mode == 'max'  # no owner target: only a window folds this view
    base_text = text_of(base.messages_for('max'))
    assert all(whole_map in base_text for whole_map in maps) and pages_of(base_text) == (80, 0)
    host.messages[:] = copy.deepcopy(base.messages_for('max'))
    whole = measure_session_wire(host, base, host.messages, host.schemas, factory, options)[2]['fit']['measurement'][
        'estimated_input_tokens']
    reserve = host.model.facts.working_reserve_tokens
    refused = whole + reserve - whole // 16  # the first request exceeds the window by a sixteenth: a physical refusal

    text, evidence = prepare(refused)
    assert [row['rung'] for row in evidence['recovery']] == ['floor']  # the wire refused; the floor rung walked
    assert all(whole_map in text for whole_map in maps)  # the whole Body Map, as rendered from the books
    assert pages_of(text)[1]  # at least one old page stepped to its written beginning
    room, measurement = evidence['work_room'], evidence['fit']['measurement']
    assert room['first_send'] and 0 < room['requested_tokens'] <= room['remaining_tokens'] and room['deficit_tokens'] == 0
    assert measurement['capacity_deficit_tokens'] == 0 and measurement['response_reserve_tokens'] == reserve

    bare, evidence = prepare(refused, unsent_start=False)  # the same preparation, only that argument removed
    assert [row['rung'] for row in evidence['recovery']] == ['floor']
    # Without it too: below Max the Map answers to the window in every frame, a sent view's
    # reprojection included, so it stays whole while this window holds my tellings beside it.
    assert all(whole_map in bare for whole_map in maps) and pages_of(bare)[1]

    for window, opened in ((whole + reserve, True), (None, False)):  # an open session whose request fits; an unknown window
        text, evidence = prepare(window, opened=opened)
        assert text == base_text and evidence['recovery'] == [] and evidence['work_room']['requested_tokens'] == 0
