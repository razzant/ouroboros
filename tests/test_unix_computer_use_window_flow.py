"""The public MCP contract, with just the window, native input and stream faked."""
import base64
import json
import time

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from tests.test_unix_computer_use_window_input import Native, scene  # noqa: F401
from tests.test_unix_computer_use_window_samples import WATCH, pixel
from tests.test_unix_computer_use_window_session import desk, feed, stream  # noqa: F401
from tests.test_unix_computer_use_window_session_server import server  # noqa: F401

QUERY = {'identifier': 'query'}
GREEN = {'role': 'Button', 'identifier': 'green'}
DETAILS = {'identifier': 'details'}
STEPS = [
    {'op': 'match', 'select': DETAILS, 'if_found': 4, 'if_missing': 1},
    {'op': 'set_value', 'select': QUERY, 'text': 'Green', 'expect': {'select': QUERY, 'state': 'value', 'value': 'Green'}},
    {'op': 'wait', 'select': GREEN, 'timeout_ms': 500},
    {'op': 'press', 'select': GREEN, 'expect': {'select': DETAILS, 'state': 'present'}},
    {'op': 'read', 'select': DETAILS},
]


def install(s, fault):
    state = {'value': 'old', 'pressed': False, 'ready': False, 'cancel': False}
    s.sessions._clock = time.monotonic
    s.bridge.crop_rgb = lambda buffer, rect: bytes([buffer]) * (rect[2] * rect[3] * 3)

    def tree(pid, *, window, **kw):
        assert pid == 11 and window == 7 and kw['include_web']
        assert kw['ax'] is state.setdefault('ax', kw['ax'])
        nodes = [{'id': 1, 'role': 'Window', 'depth': 0},
                 {'id': 2, 'role': 'TextField', 'depth': 1, 'parent_id': 1, **QUERY, 'value': state['value']}]
        if state['ready']:
            for color in ('blue', 'green', 'green' if fault == 'ambiguous' else 'red'):
                nodes.append({'id': len(nodes) + 1, 'role': 'Button', 'depth': 1, 'parent_id': 1, 'identifier': color})
        if state['pressed']:
            nodes += [{'id': 6, 'role': 'Group', 'depth': 1, 'parent_id': 1, **DETAILS},
                      {'id': 7, 'role': 'Link', 'depth': 2, 'parent_id': 6, 'url': 'local://detail', 'focused': True}]
        incomplete = state['ready'] and fault == 'partial'
        return {'ok': True, 'pid': pid, 'window_id': 7, 'root': 'AXWindows', 'window': 'Editor', 'nodes': nodes,
                'visited': len(nodes), 'truncated': incomplete, 'truncated_by': ['max_nodes'] if incomplete else [],
                'errors': {}, 'marks': []}

    def act(pid, do, select, **kwargs):
        assert kwargs['ax'] is state['ax']
        response = Native(s.log)(pid, do, select, **kwargs)
        if not response['ok']:
            return response
        if do == 'set_value':
            state['value'] = select['text']
            if fault == 'unknown':
                return {**response, 'ok': False, 'action_outcome': 'unknown'}
            if fault == 'cancel':
                state['cancel'] = True
            if fault != 'timeout':
                state['at'] = time.monotonic() + .012
        else:
            assert select['identifier'] == 'green' and state['ready']
            state['pressed'] = True
            s.clock.now += .1
            feed(s.bridge, buffer=144)
            s.bridge.on_pump = lambda: feed(s.bridge, buffer=1)
        return response

    original = s.bridge.pump

    def pump(delay):
        original(delay)
        if delay > 0:
            time.sleep(delay)
            state['ready'] = time.monotonic() >= state.get('at', float('inf'))

    s.bridge.pump = pump
    s.sessions._native.op_tree = tree
    s.sessions._native.op_act = act
    return state


@pytest.mark.parametrize('fault,reason', [('', 'completed'), ('ambiguous', 'ambiguous'), ('partial', 'incomplete_tree'),
                                          ('cancel', 'cancelled'), ('unknown', 'action_unknown'), ('timeout', 'wait_timeout')])
def test_program_over_sdk(scene, server, fault, reason):  # noqa: F811
    s = scene
    state = install(s, fault)

    def call(name, args, cancelled):
        return server.dispatch(s.sessions, name, args, lambda: cancelled.is_set() or state['cancel'])

    async def run():
        async with create_connected_server_and_client_session(server.build_server(call)) as client:
            async def invoke(name, **args):
                reply = await client.call_tool(name, args)
                facts = json.loads(reply.content[0].text)
                assert reply.isError != facts['ok']
                return facts, reply.content[1:]

            opened, _ = await invoke('begin', app='Editor', window=7, input=True)
            sid = opened['session_id']
            feed(s.bridge, buffer=1)
            first, _ = await invoke('window_tree', session_id=sid)
            assert first['view'] == 'full' and first['revision']
            bad, _ = await invoke('computer_execute', session_id='wrong', steps=STEPS)
            assert bad['reason'] == 'session_mismatch' and 'perform' not in s.log
            result, pictures = await invoke('computer_execute', session_id=sid, base=first['revision'], steps=STEPS,
                                             watch_step=3, watch={**WATCH, 'wait_ms': 120})
            assert result['reason'] == reason, result
            assert s.log.count('perform') == (1 if fault else 2)
            if fault:
                assert not pictures and not result['ok']
                return
            assert result['receipts'][-1]['panel'][1]['url'] == 'local://detail'
            assert result['receipts'][3]['postcondition']['after']
            assert result['view']['revision'] and pictures[0].type == 'image'
            assert pixel(base64.b64decode(pictures[0].data), 3, 0) == 144
            second, _ = await invoke('computer_execute', session_id=sid, steps=STEPS)
            assert [r['step'] for r in second['receipts']] == [0, 4] and s.log.count('perform') == 2
            await invoke('release')
            opened, _ = await invoke('begin', app='Editor', window=7, input=True)
            assert opened['session_id'] != sid
            stale, _ = await invoke('window_tree', session_id=opened['session_id'], base=result['view']['revision'])
            assert stale['view'] == 'full'

    anyio.run(run)


@pytest.mark.parametrize('event', ['replace', 'edit', 'modal', 'partial', 'met'])
def test_surprise_during_glide_stops_before_write(scene, event):  # noqa: F811
    s = scene
    state = install(s, '')
    sid = s.sessions.begin({'app': 'Editor', 'window': 7, 'input': True})[0]['session_id']
    feed(s.bridge, buffer=1)
    original = s.sessions._native.op_tree

    def changed(*args, **kwargs):
        raw = original(*args, **kwargs)
        if event == 'replace':
            raw['nodes'][1]['description'] = 'another query'
        elif event == 'modal':
            raw['nodes'][0]['subrole'] = 'AXDialog'
        elif event == 'partial':
            raw['errors'] = {'AXSubrole': 1}
        else:
            raw['nodes'][1]['value'] = 'Green' if event == 'met' else 'edit'
        return raw

    s.pointer.during = lambda: setattr(s.sessions._native, 'op_tree', changed)
    answer, _ = s.sessions.computer_execute({'session_id': sid, 'steps': [STEPS[1]]})
    assert answer['reason'] == 'action_refused' and not answer['receipts'][0]['native']['dispatched']
    assert state['value'] == 'old' and 'perform' not in s.log


def test_cancelled_begin_and_impossible_watch_budget(scene):  # noqa: F811
    s = scene
    args = {'app': 'Editor', 'window': 7, 'input': True}
    result, _ = s.sessions.begin(args, lambda: True)
    assert result['reason'] == 'cancelled' and 'start' not in s.bridge.calls and s.sessions._session is None
    sid = s.sessions.begin(args)[0]['session_id']
    answer, _ = s.sessions.computer_execute({'session_id': sid, 'steps': STEPS, 'watch_step': 1,
                                             'watch': WATCH, 'timeout_ms': 350})
    assert answer['reason'] == 'bad_option' and not s.log.count('perform')
    feed(s.bridge, buffer=1)
    answer, _ = s.sessions.computer_execute({'session_id': sid, 'steps': STEPS, 'watch_step': 3,
                                             'watch': {**WATCH, 'x': 30}})
    assert answer['reason'] == 'bad_option' and not s.log.count('perform')


def test_window_grant_and_ended_receipts(scene):  # noqa: F811
    s = scene
    install(s, '')
    opened, _ = s.sessions.begin({'app': 'Editor', 'window': 7, 'input': True})
    sid = {'session_id': opened['session_id']}
    denied = {'ok': False, 'dispatched': False, 'reason': 'accessibility_untrusted'}
    s.sessions._native.op_tree = s.sessions._native.op_act = lambda *a, **kw: dict(denied)
    action, _ = s.sessions.act({'do': 'press', 'select': GREEN})
    tree, _ = s.sessions.window_tree(sid)
    program, _ = s.sessions.computer_execute({**sid, 'steps': STEPS})
    for result in [action, tree, program['receipts'][0]['detail']['native']]:
        assert result['refusal']['permission'] == 'accessibility'
    s.bridge.listed = False
    s.sessions.idle_check()
    for call in [s.sessions.window_tree, s.sessions.computer_execute]:
        assert call(sid)[0]['reason'] == 'session_ended'
        assert call({'session_id': 'old'})[0]['reason'] == 'session_mismatch'
    assert 'perform' not in s.log


def test_preview_wait_slice_never_nests_or_reorders_inputs(server):  # noqa: F811
    import threading

    main = server.MainThread()
    log = []
    ready = threading.Event()

    def program():
        log.append('start')
        ready.set()
        until = time.monotonic() + 2
        while 'preview' not in log and time.monotonic() < until:
            main.poll_preview()
            time.sleep(.005)
        log.append('end')

    def client():
        try:
            main.call(program)
            main.call(lambda: log.append('next input'))
        finally:
            main.close()

    def viewer():
        assert ready.wait(2)
        main.preview_call(lambda: log.append('preview'))

    threads = [threading.Thread(target=job) for job in (client, viewer)]
    for worker in threads:
        worker.start()
    main.run()
    for worker in threads:
        worker.join(2)
    assert log == ['start', 'preview', 'end', 'next input']


def test_fill_and_clear_have_explicit_empty_values():
    from skills.unix_computer_use import window_program
    from tests.test_unix_computer_use_window_changes import E, read, window

    snapshots = [read(window(E('TextField', identifier='query', value=value))) for value in ('', 'Green')]
    assert snapshots[0]['nodes'][1]['value'] == ''
    answers = iter([*snapshots, snapshots[1], snapshots[0]])
    clear = {**STEPS[1], 'text': '', 'expect': {**STEPS[1]['expect'], 'value': ''}}
    result, _ = window_program.run([STEPS[1], clear], read=lambda: next(answers),
                                    act=lambda *_: dict(ok=True, dispatched=True, action_outcome='completed'),
                                    cancelled=lambda: False, deadline=time.monotonic() + 1, pump=time.sleep)
    assert result['ok'] and result['receipts'][-1]['postcondition']['after']


@pytest.mark.parametrize('do,control,select,change,reason', [
    ('press', 'play', {'identifier': 'toolbar.play'}, {'title': 'Pause', 'identifier': 'toolbar.pause'}, 'element_changed'),
    ('press', 'play', {'identifier': 'toolbar.play'}, {'actions': []}, 'action_unsupported'),
    ('set_value', 'field', {'role': 'TextField', 'text': 'x'}, {'title': 'Different field'}, 'element_changed'),
    ('set_value', 'field', {'role': 'TextField', 'text': 'x'}, {'settable': False}, 'value_not_settable'),
])
def test_redraw_during_session_guard(do, control, select, change, reason):
    from tests.test_unix_computer_use_element_act import FakeAX, deck, hooked

    nodes = deck()
    ax = FakeAX(nodes, windows=['win'], focused='win')
    out = hooked(ax, do, select, guard=lambda: nodes[control].update(change) or '')
    assert not out['dispatched'] and out['reason'] == reason
    assert not ax.performed and not ax.sets and ax.balanced()


def test_ordinary_session_act_ignores_unrelated_attribute_errors_but_not_a_program(scene):  # noqa: F811
    from functools import partial

    from skills.unix_computer_use import macos_native as native
    from tests.test_unix_computer_use_element_act import FakeAX, deck

    nodes = deck()
    nodes['win']['window_id'] = 7
    nodes['play2']['unread'] = ['value']
    ax = FakeAX(nodes, windows=['win'], focused='win')
    s = scene.sessions
    s._ax = ax
    s._native.op_act = partial(native.op_act, front=lambda: None, settle=lambda _: None)
    s.begin({'app': 'Editor', 'window': 7, 'input': True})
    args = {'do': 'press', 'select': {'identifier': 'toolbar.play'}}
    plain, _ = s.act(args)
    assert plain['errors'] and plain['dispatched'] and plain['ok']
    strict, _ = s.act(args, check=lambda: '')
    assert not strict['dispatched'] and strict['reason'] == 'window_not_fully_read'
    assert ax.performed == [('play', 'AXPress')] and ax.balanced()


@pytest.mark.parametrize('during_glide,reason', [
    ({}, 'completed'),
    ({'value': 'typed meanwhile'}, 'action_refused'),
    ({'subrole': 'AXDialog'}, 'action_refused'),
    ({'unread': ['description', 'value']}, 'action_refused'),
])
def test_textedit_description_gap_through_real_native_guards(scene, during_glide, reason):  # noqa: F811
    from functools import partial

    from skills.unix_computer_use import macos_native as native
    from tests.test_unix_computer_use_element_act import FakeAX

    selector = {'role': 'TextArea', 'identifier': 'First Text View'}
    field = {**selector, 'role': 'AXTextArea', 'value': 'old', 'settable': True, 'enabled': True,
             'pos': (2, 4), 'size': (10, 10)}
    filler = {f'row{i}': {'role': 'AXStaticText', 'value': str(i)} for i in range(29)}
    nodes = {'win': {'role': 'AXWindow', 'window_id': 7, 'title': 'TextEdit', 'children': ['scroll', *filler]},
             'scroll': {'role': 'AXScrollArea', 'children': ['field']}, 'field': field, **filler}
    ax = FakeAX(nodes, windows=['win'])
    session = scene.sessions
    session._clock = time.monotonic
    session._ax = ax
    session._native.op_tree = native.op_tree
    session._native.op_act = partial(native.op_act, front=lambda: None, settle=lambda _: None)
    args = {'session_id': session.begin({'app': 'Editor', 'window': 7, 'input': True})[0]['session_id']}
    base = session.window_tree(args)[0]['revision']
    field['unread'] = ['description']
    gap = {'AXDescription:Failure': 1}

    def read_partial():
        view, _ = session.window_tree({**args, 'base': base})
        assert view['visited'] == 32 and view['errors'] == gap and not view['truncated_by']
        assert view['full_because'] == 'partial' and view['incomplete'] == ['errors']
        assert 'revision' not in view and 'changes' not in view

    read_partial()
    scene.pointer.during = lambda: field.update(during_glide)
    read = {'op': 'read', 'select': selector}
    write = {'op': 'set_value', 'select': selector, 'text': 'new',
             'expect': {'select': selector, 'state': 'value', 'value': 'new'}}
    result, _ = session.computer_execute({**args, 'base': base, 'steps': [read, write, read]})
    assert result['reason'] == reason and result['rechecks'] == 1, result
    assert result['receipts'][0]['panel'][0]['value'] == 'old' and result['receipts'][0]['tree_errors'] == gap
    action = result['receipts'][1]['native']
    assert action['searched_whole_window'] and action['errors'] == gap
    if reason == 'completed':
        assert ax.sets == [('field', 'new')] and action['verified']
        assert result['receipts'][1]['postcondition']['after'] is True
        assert result['receipts'][1]['postcondition']['tree_errors'] == gap
        assert result['receipts'][2]['panel'][0]['value'] == 'new'
        assert result['view']['incomplete'] == ['errors'] and 'revision' not in result['view']
        del field['unread']
        recovered, _ = session.window_tree({**args, 'base': base})
        assert recovered['view'] == 'changes' and recovered['base'] == base
        assert [change['set'] for change in recovered['changes']] == [{'value': 'new'}]
    else:
        assert not ax.sets and not action['dispatched'] and len(result['receipts']) == 2
        assert field['value'] == during_glide.get('value', 'old')
    assert not ax.performed and not scene.poster.events and ax.balanced()


@pytest.mark.parametrize('known', [True, False])
def test_ax_binding_without_click_birth(scene, known):  # noqa: F811
    from unittest.mock import Mock

    s = scene
    app = Mock() if known else None
    if known:
        app.isEqual_.side_effect = lambda candidate: candidate is app
        app.isTerminated.return_value = False
    s.live.birth = None
    s.sessions._running_app = lambda pid: app
    state = install(s, '')
    opened, _ = s.sessions.begin({'app': 'Editor', 'window': 7, 'input': True})
    assert opened['click'] == 'input_geometry_unavailable'
    assert opened['act'] == ('available' if known else 'process_changed_or_unknown')
    args = {'session_id': opened['session_id']}
    if known:
        assert s.sessions.window_tree(args)[0]['ok']
        assert s.sessions.computer_execute({**args, 'steps': [STEPS[1]]})[0]['ok']
        assert state['value'] == 'Green'
        s.sessions._running_app = lambda pid: Mock()  # same PID and window id, different application instance
    assert s.sessions.window_tree(args)[0]['reason'] == 'process_changed_or_unknown'
    refused, _ = s.sessions.act({'do': 'press', 'select': GREEN})
    assert not refused['dispatched'] and refused['reason'] == 'process_changed_or_unknown'
    assert s.log.count('perform') == int(known) and not s.poster.events
