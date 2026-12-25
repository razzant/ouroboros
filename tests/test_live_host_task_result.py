"""A task started by the live voice must return through ordinary chat delivery."""
import asyncio
import json
import queue
import socket
import time
from types import SimpleNamespace

import pytest

from tests._live_world import host_world as host_world
from tests._shared import saved_settings
from tests._socket_seal import block_network_except_socketpair


# Where the call is (a Project or the Main chat) and the model ordinary new work there starts on; Main itself is
# the built-in local model throughout, so a room that follows Main is local and the Main chat's own model is not.
# A Presence call in that same Main chat speaks for a place, not the owner: it is told nothing.
@pytest.mark.parametrize('choice', ['built-in', 'own-ollama', 'cloud', 'project-changes-model', 'project-follows-main',
                                    'main-chat-default', 'main-chat-cloud', 'presence-in-main'])
def test_started_task_result_reaches_live_call_but_other_room_does_not(choice, request, tmp_path, monkeypatch):
    from ouroboros import agent_task_pipeline, context
    from ouroboros.composer_cognition import MAIN_CHAT_MODEL_KEY, update_project_model_choice
    from ouroboros.projects_registry import get_project
    from ouroboros.route_choice import capture_lead, following_route
    from ouroboros.supervisor_route import cognitive_parent_context
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.utils import append_jsonl
    from supervisor import active_activity, message_bus, workers
    from supervisor.events import _handle_send_message, _handle_task_done
    from tests._dialogue import chat_rows
    from tests._helper_owner_words_shared import _api_row, _settings
    from skills.live_conversation.call_setup import CALL_INSTRUCTIONS, INITIAL_TOOLS, session_options

    def no_network(*args, **kwargs):
        pytest.fail('a call catalog and an ordinary queued task require no network')

    # Exercise the Windows event loop's TCP self-pipe wherever Python provides it.
    monkeypatch.setattr(socket, 'socketpair', getattr(socket, '_fallback_socketpair', socket.socketpair))
    block_network_except_socketpair(monkeypatch, no_network)
    monkeypatch.setenv('OUROBOROS_SAFETY_MODE', 'off')
    presence = choice == 'presence-in-main'
    in_main = choice.startswith('main-chat') or presence
    changes = choice == 'project-changes-model'
    route = {'built-in': 'qwen-local', 'own-ollama': 'openai-compatible::qwen:9b', 'cloud': 'openai::room-cloud',
             'project-changes-model': 'qwen-local',
             'main-chat-cloud': 'openai::room-cloud'}.get(choice)  # None: new work follows Main
    local_lane = choice == 'built-in' or changes
    settings = {**_settings(_api_row('cloud-helper', 'openai::cloud-helper')),
                'OUROBOROS_MODEL': 'qwen-local', 'USE_LOCAL_MAIN': True, 'LOCAL_MODEL_SOURCE': 'fixture/model.gguf',
                'OUROBOROS_SAFETY_MODE': 'off', 'OPENAI_COMPATIBLE_BASE_URL': 'http://192.168.23.4:11434/v1'}
    if choice == 'main-chat-cloud':
        settings[MAIN_CHAT_MODEL_KEY] = route  # the Main chat's own model, not Main's
    saved_settings(monkeypatch, tmp_path, **settings)
    build = context.build_llm_messages

    def prepare_room(env, memory, task, *, ctx, **kwargs):
        # This fixture jumps straight to context construction. The real direct lane already supplies the room.
        if in_main:
            task['chat_id'] = ctx.current_chat_id = 1
            task['origin_message_ref'] = {**task['origin_message_ref'], 'chat_id': 1}
            if presence:
                task['metadata']['presence'] = {'binding_id': 'synthetic-place'}
            # host_world seeds an alpha call. Change its durable admitted room too, not just its in-memory copy.
            write_task_result(env.drive_root, task['id'], 'running', chat_id=1, metadata=task['metadata'])
        else:
            task['project_id'] = ctx.project_id = 'alpha'
            update_project_model_choice(env.drive_root, 'alpha',
                {'kind': 'model', 'model': 'openai::old-cloud', 'use_local': False} if changes else
                {'kind': 'model', 'model': route, 'use_local': local_lane} if route else {'kind': 'main'})
        return build(env, memory, task, ctx=ctx, **kwargs)

    with monkeypatch.context() as setup:
        setup.setattr(context, 'build_llm_messages', prepare_room)
        state = request.getfixturevalue('host_world')
    host = state.host
    state.feature['initial_tools'] = INITIAL_TOOLS
    host.schemas[:] = host._tool_schemas_for_mode(host.plan.initial_mode)
    root, chat_id = state.env.drive_root, state.ctx.current_chat_id
    result_text = 'The call-started task found the synthetic answer: 42.'
    foreign_text = 'Only the unrelated beta room should receive this result.'
    started = []

    class WorkerEvents(queue.Queue):
        def put_nowait(self, event):
            if event['type'] == 'promote_chat_to_task':
                # Fake worker admission only; tool discovery/emission and the
                # matching-token receipt read are real. No result mail is seeded.
                task = dict(id=event['task_id'], type='task', text=event['objective'],
                    chat_id=event['chat_id'], root_task_id=event['task_id'],
                    project_id=event['project_id'],
                    delegation_role='root', objective_author=event['objective_author'],
                    origin_message_ref=event['source_ref'])
                assert not event.get('model') and not (event.get('metadata') or {}).get('lead')
                capture_lead(task, root)  # same room-choice stamp the real queue applies at admission
                started.append(task)
                write_task_result(root, task['id'], 'scheduled', **{
                    key: value for key, value in task.items() if key != 'id'},
                    promotion_admission={'status': 'scheduled', 'routing_token': event['routing_token']})
            super().put_nowait(event)

    events = WorkerEvents()
    host.incoming, host.event_queue = queue.Queue(), events
    state.ctx.event_queue = events
    state.ctx.task_metadata['origin_message_ref'] = state.task['origin_message_ref']
    actor = SimpleNamespace(_realtime_turn=host.turn, _busy=True, _accepting_owner_messages=True,
        _current_task_id=state.ctx.task_id, _current_chat_id=chat_id,
        _current_task_metadata=state.ctx.task_metadata, _incoming_messages=host.incoming,
        _event_queue=events, tools=host.tools)
    registry = active_activity.DirectActivityRegistry()
    monkeypatch.setattr(active_activity, '_DIRECT_ACTIVITY_REGISTRY', registry)
    registry.register(state.ctx.task_id, chat_id, actor=actor,
                      origin_message_ref=state.task['origin_message_ref'])
    assert workers.direct_chat_turn(state.ctx.task_id)['chat_id'] == chat_id
    # Optional paid post-task processing is outside this result-delivery proof.
    monkeypatch.setattr(agent_task_pipeline, '_run_post_task_processing_async', lambda *a, **kw: None)
    supervisor = SimpleNamespace(DRIVE_ROOT=root, RUNNING={}, PENDING=[], WORKERS={}, EVENT_Q=events,
        bridge=message_bus.get_bridge(), send_with_budget=message_bus.send_with_budget,
        append_jsonl=append_jsonl, persist_queue_snapshot=lambda **kw: None)

    def finish_task(task, text):
        pending = []
        # The ordinary text producer constructs the final send_message and task_done and persists the result.
        # A Project root publishes the answer on the live bus first; a Main root's nonblocking lane leaves it
        # buffered for the worker's drain (``_deliver_answer_first``).
        agent_task_pipeline.emit_task_results(state.env, None, None, pending, task, text,
            {'rounds': 1}, {'tool_calls': [], 'reasoning_notes': []}, time.time(), root / 'logs',
            event_queue=events)
        live = []
        while not events.empty():
            live.append(events.get_nowait())
        assert any(event['type'] == 'send_message' and event['text'] == text
                   for event in (live if task.get('project_id') else live + pending))
        # Both live and buffered copies traverse the production dedupe/room route.
        for event in live + pending:
            if event['type'] == 'send_message':
                assert _handle_send_message(event, supervisor) is not False
            elif event['type'] == 'task_done':
                _handle_task_done(event, supervisor)
        stored = load_task_result(root, task['id'])
        assert stored['status'] == 'completed' and stored['result'] == text
        delivered = [row for row in chat_rows(root) if row.get('text') == text]
        assert len(delivered) == 1 and delivered[0]['chat_id'] == task['chat_id']

    calls = iter(range(1, 100))

    async def invoke(name, arguments):  # a fresh call id each time: one id is one call, never a replay
        return await host.tool_batch([{'id': f'call-{name}-{next(calls)}', 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments)}}])

    async def converse(session):
        assert session.opened and not session.closed and not host.hub.closed
        assert session.selected.mode == 'nano'
        assert CALL_INSTRUCTIONS in session.wire['instructions']
        if changes:
            before = cognitive_parent_context(state.ctx, state.task)
            assert before.active_model == 'openai::old-cloud'
            update_project_model_choice(root, 'alpha', {'kind': 'model', 'model': route, 'use_local': True})
        # The call task carries its speech model and no ``lead``; its helpers' supervisor is still the room's.
        assert 'lead' not in state.task['metadata'] and state.task['model'] == host.turn.model
        supervising = cognitive_parent_context(state.ctx, state.task)
        assert (supervising.active_model, supervising.active_use_local) == (
            (route, local_lane) if route and not presence else following_route('main'))
        if presence:
            return  # only the opening context is in question here
        await invoke('enable_tools', {'tools': 'start_task'})
        assert 'start_task' in {schema['function']['name'] for schema in host.schemas}
        receipt = await invoke('start_task', {'objective': 'Find the synthetic answer while we talk.',
                                            'title': 'Call research', 'workspace': 'none'})
        receipt = receipt[0]['content']
        assert receipt.startswith('Queued to start: separate task') and 'its whole assignment is saved' in receipt
        # A call reads the result without parking: its receipt names get_task_result, never wait_task.
        [task] = started
        assert 'wait_task' not in receipt and f"get_task_result(task_id={task['id']!r})" in receipt
        assert task['chat_id'] == chat_id
        assert task['project_id'] == ('' if in_main else 'alpha')
        # What the new work will run on is decided at admission, including a change during this same call.
        assert task['metadata']['lead'] == ({'source': 'room', 'model': route, 'use_local': local_lane}
                                            if route else {'source': 'main'})
        assert task['objective_author'] == {'kind': 'task', 'task_id': state.ctx.task_id}
        assert task['origin_message_ref'] == state.task['origin_message_ref']
        assert await host.mailbox() == []

        # Install the production inline wait callback's shape: a result read must not arm that path.
        def no_parking(*_a, **_kw):
            pytest.fail('a result read parked the live call')

        state.ctx.owner_wait_callback = no_parking
        unfinished = str(await invoke('get_task_result', {'task_id': task['id'], 'view': 'answer'}))
        assert task['id'] in unfinished and 'scheduled' in unfinished and result_text not in unfinished
        assert session.opened and not session.closed and not host.hub.closed

        if changes:
            helper = await invoke('schedule_subagent', {'subagent_id': 'cloud-helper', 'objective': 'Synthetic help.',
                                                        'expected_output': 'Count'})
            assert 'Subagent request queued' in str(helper)
            while (event := events.get_nowait())['type'] != 'schedule_subagent':
                pass
            assert event['configured_subagent']['route']['target_id'] == 'openai::cloud-helper'
            pending = await invoke('get_task_result', {'task_id': event['task_id'], 'view': 'answer'})
            assert event['task_id'] in str(pending)
            assert 'requested' in str(pending)
            assert session.opened and not session.closed and not host.hub.closed

        other_chat = get_project(root, 'beta')['chat_id']
        assert other_chat != chat_id
        foreign_id = 'unrelated-room-task-' + choice
        finish_task(dict(id=foreign_id, type='task', text='Other room work',
                         root_task_id=foreign_id, project_id='beta', chat_id=other_chat), foreign_text)
        assert await host.mailbox() == [], 'another room leaked into the live call'
        assert foreign_text not in str(host.messages)

        finish_task(task, result_text)
        rows = await host.mailbox()
        assert session.opened and not session.closed and not host.hub.closed
        assert foreign_text not in str(rows) and foreign_text not in str(host.messages)
        matching = [row for row in rows if result_text in str(row.get('content'))]
        [row] = matching
        assert row in host.messages and row['role'] == 'user'
        assert task['id'] in row['content'] and '[System task message]' in row['content']
        # A reply from another task is addressed context, never owner authority.
        assert row.get('_host_context_kind') != 'owner_words'
        assert result_text not in str(getattr(state.ctx, '_owner_directives', []))
        assert await host.mailbox() == []
        finished = str(await invoke('get_task_result', {'task_id': task['id'], 'view': 'answer'}))
        assert result_text in finished and 'completed' in finished
        assert session.opened and not session.closed and not host.hub.closed

    asyncio.run(host.session(converse, session_options(host)))
