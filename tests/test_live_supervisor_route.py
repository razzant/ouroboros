"""A speaking parent delegates cognition to the room's ordinary text route."""
import asyncio
import json
import queue
import socket

import pytest

from tests._live_world import host_world as host_world
from tests._shared import saved_settings
from tests._socket_seal import block_network_except_socketpair
from tests._helper_owner_words_shared import _session_row, _settings, _supervisor, cognition_row, root_context, schedule


@pytest.mark.parametrize('call', [False, True])
@pytest.mark.parametrize('explicit', [False, True])
def test_call_delegation_keeps_speech_parent_and_text_supervisor(tmp_path, monkeypatch, call, explicit):
    from ouroboros.subagent_runtime import subagent_supervision_fact_line

    settings = {**_settings(_session_row(), cognition_row()), 'OUROBOROS_MODEL': 'openai::room-text'}
    ctx = root_context(tmp_path, settings, monkeypatch)
    if call:
        ctx.task_metadata['execution_transport'] = {'kind': 'live_conversation', 'model': 'gpt-realtime-2.1'}
        ctx.task_metadata['model'] = ctx.active_model = 'openai::gpt-realtime-2.1'
    parent_model = ctx.active_model
    result = schedule(ctx, **({'supervisor': 'cognition'} if explicit else {}))
    assert result.startswith('Subagent request queued'), result
    event = next(e for e in ctx.pending_events if e['type'] == 'schedule_subagent')
    route = event['parent_cognitive_route']
    expected = 'claudexor::codex=gpt-5.6-sol' if explicit else 'openai::room-text' if call else parent_model
    assert route['model'] == expected, route
    assert route['chosen_by'] == ('delegator' if explicit else 'inherited')
    assert ctx.active_model == parent_model, 'Delegation must not retarget the talking parent.'
    fact = subagent_supervision_fact_line(ctx=ctx, catalog={'rows': [{'route_class': 'Agent session'}]})
    assert ('openai::room-text' if call else parent_model) in fact
    if call:
        assert 'gpt-realtime' not in fact


@pytest.mark.parametrize('room', ['project-own', 'main-chat-own', 'project-follows-main', 'presence-in-main',
                                  'unmapped-chat', 'project-rules-own', 'main-chat-rules-own', 'project-rules-main'])
def test_call_supervisor_takes_the_rooms_own_model_not_mains(tmp_path, monkeypatch, room):
    """A real owner call carries its speech model and no ``lead`` (``inline_carrier`` seeds ``task['model']`` and
    ``capture_lead`` skips such a task). Its supervisor still takes the model ordinary work in that room starts
    on as saved: the Project's or the Main chat's own, as a text turn there hands down, never Main's."""
    from ouroboros.composer_cognition import MAIN_CHAT_MODEL_KEY, MAIN_CHAT_RULES_KEY, MAIN_REFERENCE, _update_room, update_project_model_choice
    from ouroboros.projects_registry import create_project
    from ouroboros.subagent_runtime import subagent_supervision_fact_line

    rules = '-rules-' in room
    own = room.endswith('-own')
    local = rules and own
    room_model = 'qwen-local' if local else 'openai::room-own'
    settings = {**_settings(_session_row(), cognition_row()), 'OUROBOROS_MODEL': 'openai::main-text',
                **({MAIN_CHAT_MODEL_KEY: room_model + (' (local)' if local else '')} if not room.startswith('project') else {}),
                **({MAIN_CHAT_RULES_KEY: True} if room == 'main-chat-rules-own' else {})}
    ctx = root_context(tmp_path, settings, monkeypatch)
    if room.startswith('project'):
        create_project(tmp_path, 'alpha', origin='owner_ui')
        ordinary = {'kind': 'model', 'model': room_model, 'use_local': local} if own else MAIN_REFERENCE
        if rules:  # saved before rules were removed from Settings, so the fallback remains on the room row
            _update_room(tmp_path, 'alpha', lambda project: project.update(model_choice={'kind': 'rules', 'fallback': ordinary}))
        else:
            update_project_model_choice(tmp_path, 'alpha', ordinary)
        ctx.project_id = 'alpha'
    ctx.current_chat_id = 4242 if room == 'unmapped-chat' else 1
    if room == 'presence-in-main':
        ctx.task_metadata['presence'] = {'binding_id': 'synthetic-place'}
    ctx.task_metadata.update(execution_transport={'kind': 'live_conversation', 'model': 'gpt-realtime-2.1'},
                             model='openai::gpt-realtime-2.1')
    ctx.active_model = 'openai::gpt-realtime-2.1'
    assert 'lead' not in ctx.task_metadata
    assert schedule(ctx).startswith('Subagent request queued')
    route = next(e for e in ctx.pending_events if e['type'] == 'schedule_subagent')['parent_cognitive_route']
    expected = room_model if own else 'openai::main-text'
    assert (route['model'], route['use_local_model']) == (expected, local), route
    if own:
        assert route['source_role'] == 'lead' and route['chosen_by'] == 'parent_switch'
        assert route['credential_profile_id'] == ''  # Auto, never Main's pin
    else:
        assert route['chosen_by'] == 'inherited'
    fact = subagent_supervision_fact_line(ctx=ctx, catalog={'rows': [{'route_class': 'Agent session'}]})
    assert expected in fact and 'gpt-realtime' not in fact
    assert ('main-text' not in fact) if own else ('room-own' not in fact)
    assert ctx.active_model == 'openai::gpt-realtime-2.1' and 'lead' not in ctx.task_metadata


def test_preparation_fact_uses_text_cognition_before_a_call_host_exists(monkeypatch):
    from ouroboros.subagent_runtime import current_cognitive_route_and_billing
    monkeypatch.setenv('OUROBOROS_MODEL', 'openai::room-text')
    task = {'model': 'openai::gpt-realtime-2.1',
            'metadata': {'execution_transport': {'kind': 'live_conversation'}}}
    assert current_cognitive_route_and_billing(task)[0] == 'openai::room-text'


@pytest.mark.parametrize('role, expected', [('consciousness', 'openai::wake-text'), ('main', 'openai::main-text')])
def test_a_work_reads_its_own_roles_supervisor_before_its_route_is_open(monkeypatch, role, expected):
    """The line stands in a work's first context, built before its loop: a wake once read Main's model there."""
    from types import SimpleNamespace

    from ouroboros.subagent_runtime import subagent_supervision_fact_line

    monkeypatch.setenv('OUROBOROS_MODEL', 'openai::main-text')
    monkeypatch.setenv('OUROBOROS_MODEL_CONSCIOUSNESS', 'openai::wake-text')
    fact = subagent_supervision_fact_line({}, ctx=SimpleNamespace(task_metadata={'model_role': role}),
                                          catalog={'rows': [{'route_class': 'Agent session'}]})
    assert f'a supervising child on {expected}; its calls bill as' in fact


def test_call_supervisor_uses_durable_move_before_execution_readmission(tmp_path, monkeypatch):
    from ouroboros.composer_cognition import update_project_model_choice
    from ouroboros.projects_registry import bind_task_to_project, create_project

    ctx = root_context(tmp_path, {**_settings(_session_row()), 'OUROBOROS_MODEL': 'openai::main-text'}, monkeypatch)
    ctx.current_chat_id, ctx.project_id = 1, ''
    ctx.task_metadata['execution_transport'] = {'kind': 'live_conversation'}
    ctx.active_model = 'openai::gpt-realtime-fixture'
    create_project(tmp_path, 'alpha', origin='owner_ui')
    update_project_model_choice(tmp_path, 'alpha', {'kind': 'model', 'model': 'qwen-local', 'use_local': True})
    bind_task_to_project(tmp_path, ctx.task_id, 'alpha', origin={'absent': 'mid_task_no_origin'})
    assert schedule(ctx).startswith('Subagent request queued')
    event, = [e for e in ctx.pending_events if e['type'] == 'schedule_subagent']
    route = event['parent_cognitive_route']
    assert event['project_id'] == 'alpha'
    assert (route['model'], route['use_local_model']) == ('qwen-local', True)
    assert (ctx.current_chat_id, ctx.project_id, ctx.active_model) == (1, '', 'openai::gpt-realtime-fixture')


def _assign_while_moving(drive, monkeypatch, move_after, **extra):
    """An owner call in the Main chat appoints a helper; the call is moved to Project alpha right after the
    ``move_after``-th read of the room bindings inside that one ``schedule_subagent`` (0: never). Returns the
    queued request, the reads it took and the call's context."""
    from ouroboros import store_bindings
    from ouroboros.composer_cognition import MAIN_CHAT_MODEL_KEY, update_project_model_choice
    from ouroboros.projects_registry import bind_task_to_project, create_project

    drive.mkdir()
    settings = {**_settings(_session_row(), cognition_row()), 'OUROBOROS_MODEL': 'openai::main-text',
                MAIN_CHAT_MODEL_KEY: 'openai::main-chat-own'}
    ctx = root_context(drive, settings, monkeypatch)
    ctx.current_chat_id, ctx.project_id = 1, ''
    ctx.task_metadata.update(execution_transport={'kind': 'live_conversation'}, model='openai::gpt-realtime-fixture')
    ctx.active_model = 'openai::gpt-realtime-fixture'
    create_project(drive, 'alpha', origin='owner_ui')
    update_project_model_choice(drive, 'alpha', {'kind': 'model', 'model': 'qwen-local', 'use_local': True})
    real, reads = store_bindings.projection, []

    def racing(root):
        answer = real(root)
        reads.append(root)
        if len(reads) == move_after:  # the owner moves the call while this assignment is in flight
            bind_task_to_project(drive, ctx.task_id, 'alpha', origin={'absent': 'mid_task_no_origin'})
        return answer

    with monkeypatch.context() as during:
        during.setattr(store_bindings, 'projection', racing)
        answer = schedule(ctx, **extra)
    assert answer.startswith('Subagent request queued'), answer
    event, = [e for e in ctx.pending_events if e['type'] == 'schedule_subagent']
    return event, len(reads), ctx


def test_a_call_moved_during_an_assignment_gives_its_helper_one_room(tmp_path, monkeypatch):
    """Whenever the move lands inside the assignment, the request names the room its supervisor's model came
    from: Main chat's own model with no Project, or Project alpha's local model in alpha. A request prepared for
    the room read before the move is refused at admission, never re-glued to alpha."""
    from supervisor import events
    from ouroboros.task_results import load_task_result

    _event, reads, _ctx = _assign_while_moving(tmp_path / 'unmoved', monkeypatch, 0)
    assert reads >= 1
    seen = set()
    for move_after in range(1, reads + 1):
        drive = tmp_path / f'moved-after-read-{move_after}'
        event, _reads, ctx = _assign_while_moving(drive, monkeypatch, move_after)
        route = event['parent_cognitive_route']
        pair = (event['project_id'], route['model'], route['use_local_model'])
        assert pair in {('', 'openai::main-chat-own', False), ('alpha', 'qwen-local', True)}, (move_after, pair)
        seen.add(event['project_id'])
        if event['project_id'] == '':
            supervisor = _supervisor(drive)
            supervisor.RUNNING['root'] = {'task': {'id': 'root', 'root_task_id': 'root', 'chat_id': 1}}
            events._handle_schedule_task(event, supervisor)
            assert supervisor.PENDING == []
            assert load_task_result(drive, event['task_id'])['reason_code'] == 'project_routing_fence_changed'
    assert '' in seen  # a move after the room's one read was met, and admission refused it
    # A supervisor the delegator names keeps its row whichever room the call is in.
    event, _reads, _ctx = _assign_while_moving(tmp_path / 'named', monkeypatch, 1, supervisor='cognition')
    assert event['parent_cognitive_route']['chosen_by'] == 'delegator'
    assert event['parent_cognitive_route']['model'] == 'claudexor::codex=gpt-5.6-sol'


@pytest.mark.parametrize('hybrid', [False, True], ids=['built-in-main', 'hybrid-with-ollama'])
def test_call_offers_and_queues_the_exact_local_executor(hybrid, request, tmp_path, monkeypatch):
    from ouroboros import capability_evidence as evidence, config
    from ouroboros.llm_ollama_policy import native_target_key
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_concurrency import stated_local_engine
    from ouroboros.provider_models import CONNECTIONS_KEY
    from ouroboros.subagent_runtime import configured_actor_route, model_visible_subagent_catalog, subagent_catalog_section
    from ouroboros.task_results import load_task_result
    from skills.live_conversation.call_setup import INITIAL_TOOLS, session_options
    from tests._helper_owner_words_shared import _api_row
    from tests._window_history import store_server_window

    def no_network(*args, **kwargs):
        pytest.fail('a call catalog and a queued task require no network')

    # Exercise the Windows event loop's TCP self-pipe wherever Python provides it.
    monkeypatch.setattr(socket, 'socketpair', getattr(socket, '_fallback_socketpair', socket.socketpair))
    block_network_except_socketpair(monkeypatch, no_network)
    monkeypatch.setenv('OUROBOROS_SAFETY_MODE', 'off')
    monkeypatch.setenv('OUROBOROS_MAX_SUBAGENT_DEPTH', '4')
    monkeypatch.setenv('LOCAL_MODEL_SOURCE', 'fixture/model.gguf')
    monkeypatch.setattr(evidence, 'canonical_evidence_root', lambda: tmp_path)
    ollama_url = 'http://192.168.23.4:11434/v1'
    gateway_url = 'http://192.168.23.5:11434/v1'
    local_target = 'qwen-local (local)'
    rows = []
    if hybrid:
        local_target = 'openai-compatible::qwen:9b'
        rows = [_api_row('own-server', local_target), _api_row('ollama-cloud', 'openai-compatible::qwen:cloud'),
                _api_row('private-proxy', 'openai-compatible@gateway::qwen:9b'),
                _api_row('missing', 'openai-compatible@missing::qwen:9b'),
                _api_row('cloud', 'openai::qwen-local'), _session_row(),
                {**_api_row('disabled', 'other (local)'), 'enabled': False}]
    settings = {**_settings(*rows), 'OUROBOROS_MODEL': 'qwen-local', 'USE_LOCAL_MAIN': True,
                'LOCAL_MODEL_SOURCE': 'fixture/model.gguf', 'OUROBOROS_SUBAGENTS_MODE': 'auto',
                'OUROBOROS_SAFETY_MODE': 'off'}
    if hybrid:
        settings.update(OPENAI_COMPATIBLE_BASE_URL=ollama_url, OPENAI_API_KEY='synthetic-voice-test-key')
        settings[CONNECTIONS_KEY] = [{'kind': 'openai-compatible', 'name': 'gateway', 'base_url': gateway_url}]
        for route, local in ((local_target, True), ('openai-compatible::qwen:cloud', False)):
            target = resolve_target(route, settings)
            evidence._store_evidence(tmp_path, 'native_protocols', native_target_key(target),
                                     {'protocol': 'ollama', 'local_model': local})
        relay = resolve_target('openai-compatible@gateway::qwen:9b', settings)
        store_server_window(tmp_path, relay)
        assert stated_local_engine(relay)  # has only capacity evidence, sufficient for queue policy
    saved_settings(monkeypatch, tmp_path, **settings)
    world = request.getfixturevalue('host_world')
    host = world.host
    world.feature['initial_tools'] = INITIAL_TOOLS
    host.schemas[:] = host._tool_schemas_for_mode(host.plan.initial_mode)
    host.ctx.event_queue = queue.Queue()  # capture the request; never let a supervisor start it
    voice_model = host.turn.model

    async def consume(session):
        def parts(content):
            return content if isinstance(content, str) else ''.join(p.get('text', '') for p in content or [])

        text = '\n'.join(parts(row.get('content')) for row in session.wire['messages'])
        catalog_text = text.partition('## Available subagents\n\n')[2]
        assert catalog_text, (session.selected.mode, [type(r.get('content')).__name__ for r in session.wire['messages']])
        roster, _ = json.JSONDecoder().raw_decode(catalog_text)
        offered = [row for row in roster['rows'] if row.get('local_engine')]
        local_row, = offered
        handle = local_row['subagent_id']
        assert local_row.get('requested_model', handle) == local_target
        if hybrid:
            assert len(roster['rows']) == 6  # all five unmarked routes still offered; the disabled row stays out
            assert any(row.get('requested_model', row['subagent_id']) == 'openai-compatible@gateway::qwen:9b'
                       and 'local_engine' not in row for row in roster['rows'])
        else:
            assert len(roster['rows']) == 1  # exact built-in Main row from the empty enabled roster
        assert not any(secret in json.dumps(roster) for secret in (ollama_url, gateway_url, 'synthetic-voice-test-key'))
        assert any(tool['function']['name'] == 'schedule_subagent' for tool in session.wire['tools'])

        replies = await host.tool_batch([{'id': 'queued-local', 'type': 'function', 'function': {
            'name': 'schedule_subagent', 'arguments': json.dumps({
                'subagent_id': handle, 'objective': 'Count the sections locally.', 'expected_output': 'Count'})}}])
        assert any('Subagent request queued' in row['content'] for row in replies if row['role'] == 'tool')
        events = [host.ctx.event_queue.get_nowait() for _ in range(host.ctx.event_queue.qsize())]
        event, = [e for e in events if e.get('type') == 'schedule_subagent']
        snapshot = event['configured_subagent']
        assert snapshot['route']['target_id'] == local_target
        assert configured_actor_route(snapshot, event['parent_cognitive_route']) == (
            local_target if hybrid else 'qwen-local', not hybrid)
        retained = load_task_result(event['budget_drive_root'], event['task_id'])
        assert retained['configured_subagent']['route'] == snapshot['route']
        assert host.turn.model == voice_model  # speaking still uses the separate realtime actor

    asyncio.run(host.session(consume, session_options(host)))
    plain = model_visible_subagent_catalog(config.load_settings())
    assert plain['rows'] and all('local_engine' not in row for row in plain['rows'])
    call_catalog = model_visible_subagent_catalog(config.load_settings(), local_facts=True)
    assert subagent_catalog_section(call_catalog).operative_view.count('local_engine=true') == 1
