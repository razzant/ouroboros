"""A folded row's printed reader uses its room membership, not an endpoint's room."""
from dataclasses import replace
import re

import pytest

from ouroboros import chat_chain, dialogue_store as ds, memory_forms as forms, memory_view as mv
from ouroboros.memory_view_conversation_forms import _fold_line
from tests import _memory_inventory_shared as shared
from tests._dialogue import resume_import_behind_live_rows
from tests.test_memory_waiting import _ctx, _memory_read


def _read_unit(root, description):
    call = description.split('memory_read(', 1)[1].split(')', 1)[0]
    args = dict(re.findall(r"(\w+)='([^']*)'", call))
    return _memory_read(_ctx(root, 'root0001'), rows=True, **args), args


@pytest.mark.parametrize('inherited', [False, True])
def test_folded_line_reads_all_related_rows_and_no_unrelated_room_words(tmp_path, inherited):
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project, create_project

    rooms = shared.world(tmp_path)
    project = create_project(tmp_path, 'fold-range', name='Fold range')
    room_id = int(project['chat_id'])
    owner = shared.msg('2026-09-10T00:00:00+00:00', 'Keep my own words whole.', chat_id=room_id,
                       client_message_id='fold-owner')
    ds.append(tmp_path, 'chat', owner)
    ref = build_owner_message_ref(chat_id=room_id, client_message_id='fold-owner', ts=owner['ts'], text=owner['text'])
    bind_task_to_project(tmp_path, 'fold0001', project['id'], origin={'ref': ref, 'text': owner['text']})
    source_rooms = [1, room_id, 777] if inherited else [room_id] * 3
    rows = []
    for n, source_room in enumerate(source_rooms, 1):
        row = shared.msg(f'2026-09-10T00:0{n}:00+00:00', f'Related answer {n}.',
                         chat_id=source_room, direction='out', task_id='fold0001')
        ds.append(tmp_path, 'chat', row)
        rows.append(row)
        if n == 1:
            ds.append(tmp_path, 'chat', shared.msg('2026-09-10T00:01:30+00:00', 'Unrelated Main answer.',
                                                  direction='out', task_id='other001'))
    ds.append(tmp_path, 'chat', shared.msg('2026-09-10T00:04:00+00:00', 'Finished.', chat_id=room_id,
        direction='system', type='task_summary', task_id='fold0001', wake_summary='The related exchange is settled.',
        fold_read=True, status='completed', summary_kind='terminal_root_projection'))
    task = {'id': 'reader01', 'chat_id': rooms['beta']}
    captured = mv.capture_memory_view(tmp_path, task, replace(mv.ROLE_DEFAULTS['integrator'], room_id=str(rooms['beta'])))
    group = next(g for g in captured.conversations if any(r['room_id'] == str(room_id) for r in g['rooms']))
    room = next(r for r in group['rooms'] if r['room_id'] == str(room_id))
    [fold] = room['folds']
    assert fold['count'] == 3
    shown = _fold_line(room)
    assert shown.count(' → ') == (0 if inherited else 1)
    if inherited:
        assert 'memory_read(' in shown  # the two endpoints name different rooms; the membership room is explicit
        returned, reader = _read_unit(tmp_path, shown)
    else:
        assert shown == f"[{fold['from']} → {fold['to']}] «The related exchange is settled.»: 3 words read and folded"
        reader = {'room_id': str(chat_chain.parse_address(fold['from'])['chat_id']),
                  'from': fold['from'], 'to': fold['to']}
        returned = _memory_read(_ctx(tmp_path, 'root0001'), rows=True, **reader)
    assert reader == {'room_id': str(room_id), 'from': fold['from'], 'to': fold['to']}
    assert all(row['text'] in returned for row in rows)
    assert owner['text'] not in returned and 'Unrelated Main answer.' not in returned
    snap = replace(captured, story=[], room=None, conversations=[group])
    assert owner['text'] in mv.render_room(snap)
    held = forms.holding_room(snap, mv.FULL_VIEW)
    unit = next(text for _tokens, text in held['largest'] if text.startswith('read and folded,'))
    held_text, held_reader = _read_unit(tmp_path, unit)
    assert held_reader == reader and held_text == returned


def test_map_separates_display_order_stored_bounds_and_the_finish_that_supplied_the_sentence(tmp_path):
    from ouroboros.memory_form_facts import memory_composition

    rooms = shared.world(tmp_path)
    room = 87436
    def append(minute, words, direction, **facts):
        row = shared.msg(f'2026-09-10T00:{minute:02d}:00+00:00', words, chat_id=room, direction=direction,
                         **{"source": "presence:test", **facts})
        ds.append(tmp_path, 'chat', row)
        return chat_chain.format_address(chat_chain.row_address(row))

    first_task = append(8, 'First task fact.', 'system', type='task_summary', task_id='work-a')
    first_reply = append(7, 'First stored reply.', 'out', task_id='work-a')
    other_task = append(6, 'Foreign task fact.', 'system', type='task_summary', task_id='work-b')
    append(5, 'Keep these owner words whole.', 'in', source='web')
    last_reply = append(4, 'Second stored reply.', 'out', task_id='work-a')
    append(3, 'Child task fact.', 'system', type='task_summary', task_id='child-a', root_task_id='work-a')
    finish = append(2, 'Terminal row.', 'system', type='task_summary', task_id='work-a',
                    summary_kind='terminal_root_projection', fold_read=True, wake_summary='Both replies settled.')
    # An imported arrival makes this room read by send time, even for the other rows.
    append(1, 'Imported arrival.', 'in', type='place_arrival', historical_import={'authorship': 'platform_account'})

    def capture(focus):
        task = {'id': 'reader01', 'chat_id': focus}
        snapshot = mv.capture_memory_view(tmp_path, task, replace(mv.ROLE_DEFAULTS['integrator'], room_id=str(focus)))
        return mv.snapshot_from_json(mv.snapshot_json(snapshot))

    remote, local = capture(rooms['beta']), capture(room)
    printed = next(line for line in mv.render_room(remote).splitlines()
                   if '«Both replies settled.»: 2 words read and folded' in line)
    assert f"[memory_read(room_id='{room}', rows=true, from='{first_reply}', to='{last_reply}')]" in printed
    held = forms.holding_room(replace(remote, story=[], room=None), mv.FULL_VIEW)
    held_fold = next(text for _tokens, text in held['largest'] if text.startswith('read and folded,'))
    assert f"from='{first_reply}', to='{last_reply}'" in held_fold
    parts = memory_composition(remote, mv.FULL_VIEW)['blocks']['room']['parts']
    fold = next(s for p in parts if p['kind'] == 'conversation_fold' for s in p['sources'] if s['room_id'] == str(room))
    assert (fold['from'], fold['to'], fold['count']) == (last_reply, first_reply, 2)
    args = fold['range_read']['arguments']
    assert args == {'room_id': str(room), 'rows': True, 'from': first_reply, 'to': last_reply}
    ctx = _ctx(tmp_path, 'reader01')
    bounded = _memory_read(ctx, **args)
    assert all(text in bounded for text in ('First stored reply.', 'Second stored reply.', 'Keep these owner words whole.'))
    assert _read_unit(tmp_path, held_fold) == (bounded, {k: v for k, v in args.items() if k != 'rows'})
    assert _read_unit(tmp_path, printed) == _read_unit(tmp_path, held_fold)
    assert 'excluding owner speech' in fold['selection'] and fold['row_membership_gap']
    gist = fold['gist_source']['read']['arguments']
    assert gist == {'room_id': str(room), 'rows': True, 'from': finish, 'to': finish}
    assert 'Terminal row.' in _memory_read(ctx, **gist) and 'Terminal row.' not in bounded
    local_parts = memory_composition(local, mv.FULL_VIEW)['blocks']['room']['parts']
    for source_parts, kind in ((parts, 'conversation_task'), (local_parts, 'task_fact')):
        task = next(s for p in source_parts if p['kind'] == kind for s in p['sources'] if s['task'] == 'work-a')
        assert (task['first'], task['last']) == (finish, first_task)
        args = task['range_read']['arguments']
        assert args == {'room_id': str(room), 'rows': True, 'from': first_task, 'to': finish, 'task_id': 'work-a'}
        rows = _memory_read(ctx, **args)
        assert all(text in rows for text in ('First task fact.', 'Child task fact.', 'Terminal row.', 'First stored reply.'))
        assert 'Foreign task fact.' not in rows and 'lane-2' in task['selection'] and task['row_membership_gap']

    task_line = next(line for line in mv.render_room(local).splitlines() if '; host; task work-a]' in line)
    assert task_line.startswith('[2026-09-10T00:02:00+00:00; host; task work-a]')
    match = re.search(r"get_task_result\(task_id='work-a'\); (row:\S+)\.\.(row:\S+?)(?:;|$)", task_line)
    assert match and match.groups() == (first_task, finish)
    observed = _memory_read(ctx, room_id=str(room), rows=True, task_id='work-a',
                            **dict(zip(('from', 'to'), match.groups())))
    assert observed == rows  # the printed full task line reads the same scope as its composition

    # The final work gist is drawn at the last displayed reply, but its reader follows storage order.
    replies = [word for word in local.room['lane1'] if word.get('work_id') == 'work-a']
    assert [word['address'] for word in replies] == [last_reply, first_reply]
    assert all(type(word['pos']) is int and 'reader_rank' not in word for word in replies)
    work_level = mv.FloorLevel((('F2', ('work:work-a:final',)),))
    shown = mv.render_room(local, work_level)
    line = next(line for line in shown.splitlines() if '; work work-a]' in line)
    match = re.fullmatch(r'\[(row:.+?) → (row:.+?); work work-a\] «Both replies settled\.»; 2 replies, \d+ chars', line)
    assert match is not None, line
    start, end = match.groups()
    assert (start, end) == (first_reply, last_reply)
    assert shown.index('Keep these owner words whole.') < shown.index(line)
    assert 'First stored reply.' not in shown and 'Second stored reply.' not in shown
    observed = _memory_read(ctx, room_id=str(room), rows=True, **{'from': start, 'to': end})
    assert observed.index('First stored reply.') < observed.index('Second stored reply.')
    assert 'Terminal row.' not in observed and 'Imported arrival.' not in observed
    held = forms.holding_room(replace(local, story=[], conversations=[]), work_level)
    unit = next(text for _tokens, text in held['largest'] if text.startswith('work gists,'))
    assert _read_unit(tmp_path, unit) == (observed, {'room_id': str(room), 'from': start, 'to': end})
    assert f'{first_task}..{finish}' in shown and f'{finish}..{first_task}' not in shown

    # Finishes sort by presentation time here. The earlier task facts must still read their enclosing stored range.
    task_lines = [task for task in local.room['lane2'] if task['task'] in ('work-a', 'work-b')]
    assert {task['first'] for task in task_lines} == {finish, other_task}
    level = mv.FloorLevel((('F1', tuple(task['first'] for task in task_lines)),))
    count = next(line for line in mv.render_room(local, level).splitlines() if '2 earlier tasks' in line)
    rows, args = _read_unit(tmp_path, count)
    assert args == {'room_id': str(room), 'from': first_task, 'to': finish}
    assert all(text in rows for text in ('First task fact.', 'Foreign task fact.', 'Child task fact.', 'Terminal row.'))
    assert 'Imported arrival.' not in rows


def test_fold_label_uses_literal_reader_when_a_stored_edge_is_inside_display_order(tmp_path):
    rooms = shared.world(tmp_path)
    room_id = 87436
    for minute, text, direction, facts in (
        (2, 'First in storage.', 'out', {'delegation_role': 'root'}),
        (1, 'First by send time.', 'out', {'delegation_role': 'root'}),
        (3, 'Last in both orders.', 'out', {'delegation_role': 'root'}),
        (4, 'Finished.', 'system', {'type': 'task_summary', 'summary_kind': 'terminal_root_projection',
                                    'fold_read': True, 'wake_summary': 'The three replies settled.'}),
    ):
        ds.append(tmp_path, 'chat', shared.msg(f'2026-09-10T00:0{minute}:00Z', text, chat_id=room_id,
                                              direction=direction, source='presence:test', task_id='fold0001', **facts))
    ds.append(tmp_path, 'chat', shared.msg('2026-09-10T00:00:00Z', 'Imported arrival.', chat_id=room_id,
        source='presence:test', type='place_arrival', historical_import={'authorship': 'platform_account'}))
    snapshot = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': rooms['beta']},
                                      replace(mv.ROLE_DEFAULTS['integrator'], room_id=str(rooms['beta'])))
    room = next(r for group in snapshot.conversations for r in group['rooms'] if r['room_id'] == str(room_id))
    [fold] = room['folds']
    line = next(line for line in mv.render_room(snapshot).splitlines()
                if '«The three replies settled.»: 3 words read and folded' in line)
    observed, args = _read_unit(tmp_path, line)
    assert fold['count'] == 3 and args['from'] != fold['from'] and args['to'] == fold['to']
    assert args == {'room_id': str(room_id), 'from': fold['stored_bounds'][0], 'to': fold['stored_bounds'][1]}
    assert observed.index('First in storage.') < observed.index('First by send time.') < observed.index('Last in both orders.')
    assert 'Finished.' not in observed and 'Imported arrival.' not in observed


@pytest.mark.parametrize('same_work', [True, False])
def test_f1_and_composition_read_late_import_by_coordinate(tmp_path, monkeypatch, same_work):
    from ouroboros.memory_form_facts import memory_composition

    first = shared.msg('2026-11-29T00:01:00Z', 'First words.')
    delayed = shared.msg('2026-11-29T00:02:00Z', 'Earlier task fact.', direction='system',
                         type='task_summary', task_id='older', status='completed')
    live = {**delayed, 'ts': '2026-11-29T00:03:00Z', 'text': 'Later task fact.',
            'task_id': 'older' if same_work else 'newer'}
    excluded = shared.msg('2026-11-29T00:04:00Z', 'Outside the task range.')
    resume_import_behind_live_rows(tmp_path, monkeypatch, first, delayed, [live, excluded])
    # No time-sorted room or synthetic position overrides: the durable coordinate and ordinal really disagree.
    assert [(row['text'], pos) for _address, row, pos in chat_chain.iter_room_rows(tmp_path, '1')] == [
        (first['text'], 0), (delayed['text'], 3), (live['text'], 1), (excluded['text'], 2)]
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 1},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='1'))
    snap = mv.snapshot_from_json(mv.snapshot_json(snap))  # same selection when read from a retained capture
    start, end = [chat_chain.format_address(chat_chain.row_address(row)) for row in (delayed, live)]
    level = mv.FloorLevel((('F1', tuple(task['first'] for task in snap.room['lane2'])),))
    count = next(line for line in mv.render_room(snap, level).splitlines() if 'earlier task' in line)
    observed, args = _read_unit(tmp_path, count)
    assert args == {'room_id': '1', 'from': start, 'to': end}
    assert delayed['text'] in observed and live['text'] in observed and excluded['text'] not in observed
    if same_work:
        parts = memory_composition(snap, mv.FULL_VIEW)['blocks']['room']['parts']
        source = next(s for p in parts if p['kind'] == 'task_fact' for s in p['sources'] if s['task'] == 'older')
        recipe = source['range_read']['arguments']
        assert recipe == {**args, 'rows': True, 'task_id': 'older'}
        observed = _memory_read(_ctx(tmp_path, 'reader01'), **recipe)
        assert delayed['text'] in observed and live['text'] in observed and excluded['text'] not in observed


def test_a_works_range_ending_at_a_later_copy_of_its_first_row_reads_the_row_between(tmp_path):
    """One work's host fact stored twice (one event delivered again), another of its facts between the copies. The row
    address of the later copy reads back the first, so the work's range ends at the later copy as a reader names it
    (``copy:``): its line and its earlier-task reader read the fact between, from a retained capture too, while
    ``stored_bounds`` keep the row identities."""
    from ouroboros.chronicle_store import ChronicleStore
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()['kind'] == 'activation'
    twice = shared.msg('2026-11-29T00:01:00Z', 'The fact stored twice.', direction='system', type='task_summary',
                       task_id='twice01', status='completed')
    between = {**twice, 'ts': '2026-11-29T00:02:00Z', 'text': 'The fact between.'}
    for row in (twice, between, twice):
        ds.append(tmp_path, 'chat', dict(row))
    first, later = [entry for entry in chat_chain.iter_room_rows(tmp_path, '1') if entry[1]['text'] == twice['text']]
    start, end = chat_chain.format_address(first[0]), f"copy:{later[2]}#{later[0]['row_sha256']}"
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 1},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='1'))
    snap = mv.snapshot_from_json(mv.snapshot_json(snap))
    [task] = [item for item in snap.room['lane2'] if item['task'] == 'twice01']
    assert task['stored_bounds'] == [start, start] and task['reader_bounds'] == [start, end]
    assert f"{start}..{end}" in task['line']
    level = mv.FloorLevel((('F1', (task['first'],)),))
    count = next(line for line in mv.render_room(snap, level).splitlines() if 'earlier task' in line)
    observed, args = _read_unit(tmp_path, count)
    assert args == {'room_id': '1', 'from': start, 'to': end}
    assert twice['text'] in observed and between['text'] in observed


def test_coalesced_notice_ranges_read_both_occurrences_after_an_interrupted_import(tmp_path, monkeypatch):
    from ouroboros import host_notice
    from ouroboros.memory_form_facts import memory_composition

    first = shared.msg('2026-11-29T00:01:00Z', 'Before the notices.')
    older = shared.msg('2026-11-29T00:02:00Z', 'The checkout moved.', direction='system',
                       type='worker_readiness_notice',
                       notice=host_notice.notice('worker_checkout_drift', step='restart', details='Moved.'))
    middle = shared.msg('2026-11-29T00:03:00Z', 'Between the notices.')
    later = {**older, 'ts': '2026-11-29T00:04:00Z'}
    outside = shared.msg('2026-11-29T00:05:00Z', 'After the notices.')
    resume_import_behind_live_rows(tmp_path, monkeypatch, first, older, [middle, later, outside])
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 1},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='1'))
    [repeat] = [word for word in snap.room['lane1'] if word.get('occurrences') == 2]
    start, end = [chat_chain.format_address(chat_chain.row_address(row)) for row in (older, later)]
    assert repeat['address'] == end and repeat['pos'] == 2  # the representative keeps its original ordinal
    parts = memory_composition(snap, mv.FULL_VIEW)['blocks']['room']['parts']
    source = next(s for p in parts for s in p['sources'] if s.get('occurrences') == 2)
    bounds = {'room_id': '1', 'from': start, 'to': end}
    assert source['read']['arguments'] == {**bounds, 'rows': True}
    level = mv.FloorLevel((('F7p', (repeat['address'],)), ('F7a', ('1',))))
    line = next(line for line in mv.render_room(snap, level).splitlines() if 'earlier rows, oldest first' in line)
    observed, args = _read_unit(tmp_path, line)
    assert args == bounds and start in observed and end in observed
    assert middle['text'] in observed and outside['text'] not in observed


def test_the_combined_reader_for_earlier_folds_uses_coordinate_extents(tmp_path, monkeypatch):
    def spoken(minute, words):
        return shared.msg(f'2026-11-29T00:0{minute}:00Z', words, direction='out', task_id='speaker01',
                          root_task_id='speaker01', delegation_role='root')

    first, delayed, second, newest = [spoken(n, label) for n, label in enumerate(
        ('Opening.', 'Delayed words.', 'Next words.', 'Newest folded words.'), 1)]
    resume_import_behind_live_rows(tmp_path, monkeypatch, first, delayed, [second, newest])
    assert [pos for _address, _row, pos in chat_chain.iter_room_rows(tmp_path, '1')] == [0, 3, 1, 2]
    for n, pos in enumerate((3, 1, 2), 5):
        ds.append(tmp_path, 'chat', shared.msg(f'2026-11-29T00:0{n}:00Z', 'Finished.', direction='system',
                  type='task_summary', task_id=f'fold{n}', status='completed', wake_summary=f'Fold {n}.', fold_read=True,
                  summary_kind='terminal_root_projection', wake_summary_own=True,
                  read_spans={'room': '1', 'spans': [[pos, pos]], 'events': [], 'messages': []}))
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 999},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='999'))
    room = next(room for group in snap.conversations for room in group['rooms'] if room['room_id'] == '1')
    assert [fold['count'] for fold in room['folds']] == [1, 1, 1]
    line = next(line for line in _fold_line(room).splitlines() if 'earlier folds' in line)
    observed, args = _read_unit(tmp_path, line)
    start, end = [chat_chain.format_address(chat_chain.row_address(row)) for row in (delayed, second)]
    assert args == {'room_id': '1', 'from': start, 'to': end}
    assert delayed['text'] in observed and second['text'] in observed and newest['text'] not in observed


@pytest.mark.parametrize('seal_delayed', [False, True], ids=['open', 'open-and-sealed'])
def test_event_reader_uses_coordinate_bounds_but_keeps_ordinal_samples(tmp_path, monkeypatch, seal_delayed):
    from ouroboros import memory_inventory as mi
    from ouroboros.memory_form_facts import memory_composition
    from ouroboros.places import conversation_chat_id
    from ouroboros.presence_bindings import conversation_key

    key = conversation_key('slack', 'T1', 'C1', '1730700000.000000')
    room_id = conversation_chat_id(key)
    route = {'provider': 'slack', 'account_id': 'T1', 'conversation_id': 'C1',
             'thread_id': '1730700000.000000', 'conversation_key': key}

    def arrival(minute, text, actor):
        return shared.msg(f'2026-11-29T00:0{minute}:00Z', text, chat_id=room_id, source='presence:slack',
                          type='place_arrival', client_message_id=f'arrival-{minute}', transport={**route, 'actor': actor})

    bot = {'platform_actor_id': 'B1', 'display_name': 'Tracker', 'is_bot': True}
    delayed = arrival(2, 'Delayed bot update.', bot)
    earlier = arrival(3, 'First by ordinal.', bot)
    unknown = arrival(4, 'Unknown arrival.', {})
    later = arrival(5, 'Last by coordinate.', bot)
    outside = shared.msg('2026-11-29T00:06:00Z', 'Outside the arrival interval.', chat_id=room_id,
                         direction='system', type='task_summary', source='presence:slack', transport=route)
    first = shared.msg('2026-11-29T00:01:00Z', 'Outside this thread.')
    chronicle = resume_import_behind_live_rows(tmp_path, monkeypatch, first, delayed, [earlier, unknown, later, outside])
    entries = list(chat_chain.iter_room_rows(tmp_path, str(room_id)))
    assert [(row['text'], pos) for _address, row, pos in entries] == [
        (delayed['text'], 5), (earlier['text'], 1), (unknown['text'], 2), (later['text'], 3), (outside['text'], 4)]
    first_addr, _row, first_pos = entries[0]
    assert first_addr['hint'].get('gen') and 'seq' not in first_addr['hint']
    if seal_delayed:
        page = chronicle.publish_page(room_id=str(room_id), text='An earlier update.', author=shared.MIND,
                                      covers={'rows': [first_addr['row_sha256']], 'stream_span': [first_pos, first_pos]})
        assert page.ok, page

    task = {'id': 'reader01', 'chat_id': 1}
    spec = replace(mv.ROLE_DEFAULTS['integrator'], room_id='1')
    start, end = [chat_chain.format_address(e[0]) for e in (entries[0], entries[3])]

    def check():
        snap = mv.capture_memory_view(tmp_path, task, spec)
        group = next(g for g in snap.conversations if g['key'] == 'slack:T1:C1')
        [room] = group['rooms']
        assert not room['engaged'] and not room['overheard'] and not room['words']
        event = room['events']
        assert event['count'] == 4 and event['unknown_count'] == 1 and event['unknown_chars'] == len(unknown['text'])
        assert [event[k]['opening'] for k in ('first', 'last', 'unknown_first')] == [
            earlier['text'], delayed['text'], unknown['text']]
        assert event['last']['pos'] == 5 and event['first']['pos'] == 1
        snap = mv.snapshot_from_json(mv.snapshot_json(snap))
        parts = memory_composition(snap, mv.FULL_VIEW)['blocks']['room']['parts']
        source = next(s for part in parts if part['kind'] == 'conversation_events' for s in part['sources']
                      if s['room_id'] == str(room_id))['events']
        reader = source['range_read']['arguments']
        assert reader == {'room_id': str(room_id), 'rows': True, 'from': start, 'to': end}
        assert [b['pos'] for b in source['bounds']] == [5, 3]
        text = _memory_read(_ctx(tmp_path, 'reader01'), **reader)
        assert all(entry['text'] in text for entry in (delayed, earlier, unknown, later))
        assert first['text'] not in text and outside['text'] not in text
        return event

    cold = check()
    with monkeypatch.context() as fill:
        fill.setattr(mi, '_FILL_ROWS', 2)
        assert mi.fill_tail(tmp_path, lambda: True) == {'state': 'pending', 'items': 2}
        assert check() == cold
        assert mi.fill_tail(tmp_path, lambda: False)['state'] == 'done'
        assert check() == cold


def _redelivered_reply_room(tmp_path):
    """My replies A, B and A again in Main (one outbound row delivered twice, no client id: a second stored copy)."""
    from ouroboros.chronicle_store import ChronicleStore
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()['kind'] == 'activation'
    said = dict(direction='out', task_id='speaker01', root_task_id='speaker01', delegation_role='root')
    a, b = [shared.msg(f'2026-11-29T00:0{n}:00Z', words + 'x' * 300, **said)
            for n, words in ((1, 'Said. '), (2, 'Between. '))]
    for row in (a, b, a):
        ds.append(tmp_path, 'chat', dict(row))
    return a, b


@pytest.mark.parametrize('retained', [False, True], ids=['captured', 'retained'])
def test_a_folded_range_ending_at_a_later_copy_reads_the_row_between(tmp_path, retained):
    """The range of folded replies A, B, A' ends at the later copy as a reader names it (``copy:``): its row address
    reads back the first copy, and the range would lose B. ``stored_bounds`` keep the row identities."""
    from ouroboros import memory_floor as mf

    a, b = _redelivered_reply_room(tmp_path)
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 1},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='1'))
    if retained:
        snap = mv.snapshot_from_json(mv.snapshot_json(snap))
    start = chat_chain.format_address(chat_chain.row_address(a))
    copies = [word for word in snap.room['lane1'] if word['address'] == start]
    assert [word['pos'] for word in copies] == [0, 2]
    level = mf.level_with(snap, mv.FULL_VIEW, ['F2:' + chat_chain.format_address(chat_chain.row_address(row))
                                               for row in (a, b)] + ['F7a:1'])
    line = next(line for line in mv.render_room(snap, level).splitlines() if 'earlier rows, oldest first' in line)
    observed, args = _read_unit(tmp_path, line)
    assert args == {'room_id': '1', 'from': start, 'to': f"copy:2#{chat_chain.source_row_id(a)}"}
    assert observed.count('Said. ') == 2 and 'Between. ' in observed


def test_folds_over_a_later_copy_read_it_on_their_own_and_together(tmp_path):
    """Three finishes fold my replies A, B, A' (a second stored copy of A) and C: [A], [B, A'], [C]. The second fold
    ends at the copy as a reader names it, though the copy's earlier one is another fold's row (its row address reads A
    back: a reversed range); the earlier folds' joint reader spans A..A' and reads B between them."""
    a, b = _redelivered_reply_room(tmp_path)
    said = dict(direction='out', task_id='speaker01', root_task_id='speaker01', delegation_role='root')
    ds.append(tmp_path, 'chat', shared.msg('2026-11-29T00:04:00Z', 'After. ' + 'x' * 300, **said))
    for n, span in enumerate(([0, 0], [1, 2], [3, 3]), 5):
        ds.append(tmp_path, 'chat', shared.msg(f'2026-11-29T00:0{n}:00Z', 'Finished.', direction='system',
                  type='task_summary', task_id=f'fold{n}', status='completed', wake_summary=f'Fold {n}.', fold_read=True,
                  summary_kind='terminal_root_projection', wake_summary_own=True,
                  read_spans={'room': '1', 'spans': [span], 'events': [], 'messages': []}))
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 999},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='999'))
    room = next(room for group in snap.conversations for room in group['rooms'] if room['room_id'] == '1')
    assert [fold['count'] for fold in room['folds']] == [1, 2, 1]
    start, between = [chat_chain.format_address(chat_chain.row_address(row)) for row in (a, b)]
    copy = f"copy:2#{chat_chain.source_row_id(a)}"
    assert room['folds'][1]['stored_bounds'] == [between, start] and room['folds'][1]['reader_bounds'] == [between, copy]
    observed, _args = _read_unit(tmp_path, f"memory_read(room_id='1', from='{between}', to='{copy}')")
    assert observed.count('Said. ') == 1 and 'Between. ' in observed
    line = next(line for line in _fold_line(room).splitlines() if 'earlier folds' in line)
    observed, args = _read_unit(tmp_path, line)
    assert args == {'room_id': '1', 'from': start, 'to': copy}
    assert observed.count('Said. ') == 2 and 'Between. ' in observed and 'After. ' not in observed


def test_an_exact_copy_of_a_coalesced_notice_bounds_its_range_as_a_reader_names_it(tmp_path, monkeypatch):
    """As ``test_coalesced_notice_ranges_read_both_occurrences_after_an_interrupted_import``, with the later notice an
    exact copy of the delayed one: its row address reads the delayed copy back, so the notice's note, its composition
    reader and the folded range all end at the later copy's ``copy:`` and read the row between."""
    from ouroboros import host_notice
    from ouroboros.memory_form_facts import memory_composition

    first = shared.msg('2026-11-29T00:01:00Z', 'Before the notices.')
    older = shared.msg('2026-11-29T00:02:00Z', 'The checkout moved.', direction='system',
                       type='worker_readiness_notice',
                       notice=host_notice.notice('worker_checkout_drift', step='restart', details='Moved.'))
    middle = shared.msg('2026-11-29T00:03:00Z', 'Between the notices.')
    outside = shared.msg('2026-11-29T00:05:00Z', 'After the notices.')
    resume_import_behind_live_rows(tmp_path, monkeypatch, first, older, [middle, dict(older), outside])
    assert [pos for _address, _row, pos in chat_chain.iter_room_rows(tmp_path, '1')] == [0, 4, 1, 2, 3]
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 1},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='1'))
    [repeat] = [word for word in snap.room['lane1'] if word.get('occurrences') == 2]
    start, copy = chat_chain.format_address(chat_chain.row_address(older)), f"copy:2#{chat_chain.source_row_id(older)}"
    assert repeat['stored_bounds'] == (start, start) and repeat['reader_bounds'] == (start, copy)
    assert f"first {start} .. last {copy};" in repeat['line'] and f"repeated ×2, {start}..{copy}" in mv._repeat_tag(repeat)
    parts = memory_composition(snap, mv.FULL_VIEW)['blocks']['room']['parts']
    source = next(s for p in parts for s in p['sources'] if s.get('occurrences') == 2)
    bounds = {'room_id': '1', 'from': start, 'to': copy}
    assert source['read']['arguments'] == {**bounds, 'rows': True}
    level = mv.FloorLevel((('F7p', (repeat['address'],)), ('F7a', ('1',))))
    line = next(line for line in mv.render_room(snap, level).splitlines() if 'earlier rows, oldest first' in line)
    observed, args = _read_unit(tmp_path, line)
    assert args == bounds and observed.count('The checkout moved.') == 2
    assert middle['text'] in observed and outside['text'] not in observed


def _redelivered_arrivals(tmp_path, sealed):
    """A place's arrivals A, B and A again (delivered twice, no client id: a second stored copy) in a room I never
    spoke in, the copies of A sealed beside an open B when ``sealed``; the capture of Main's view of it."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.places import conversation_chat_id
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.tools.chronicle import page_covers
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()['kind'] == 'activation'
    key = conversation_key('slack', 'T1', 'C1', '1730700000.000000')
    room_id = str(conversation_chat_id(key))
    route = {'provider': 'slack', 'account_id': 'T1', 'conversation_id': 'C1',
             'thread_id': '1730700000.000000', 'conversation_key': key}
    bot = {'platform_actor_id': 'B1', 'display_name': 'Tracker', 'is_bot': True}
    said, between = [shared.msg(f'2026-11-29T00:0{n}:00Z', text, chat_id=int(room_id), source='presence:slack',
                                type='place_arrival', transport={**route, 'actor': bot})
                     for n, text in ((1, 'Build failed.'), (2, 'Build fixed.'))]
    for row in (said, between, said):
        ds.append(tmp_path, 'chat', dict(row))
    entries = list(chat_chain.iter_room_rows(tmp_path, room_id))
    assert [pos for _address, _row, pos in entries] == [0, 1, 2]
    assert entries[2][0]['row_sha256'] == entries[0][0]['row_sha256']
    start, copy = chat_chain.format_address(entries[0][0]), f"copy:2#{chat_chain.source_row_id(said)}"
    if sealed:
        covers = page_covers(tmp_path, room_id, from_addr=start, to_addr=start)['covers']
        assert ChronicleStore(tmp_path).publish_page(room_id=room_id, text='A failed build.', covers=covers,
                                                     author=shared.MIND).ok
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 1},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='1'))
    [room] = next(g for g in snap.conversations if g['key'] == 'slack:T1:C1')['rooms']
    assert not room['engaged'] and room['events']['count'] == 3
    return room_id, (said, between), (start, copy), room, snap


def _event_source(snap, room_id):
    from ouroboros.memory_form_facts import memory_composition

    parts = memory_composition(mv.snapshot_from_json(mv.snapshot_json(snap)), mv.FULL_VIEW)['blocks']['room']['parts']
    return next(s for part in parts if part['kind'] == 'conversation_events' for s in part['sources']
                if s['room_id'] == room_id)['events']


@pytest.mark.parametrize('sealed', [False, True], ids=['open', 'copies-sealed'])
def test_event_bounds_ending_at_a_redelivered_arrival_read_the_arrival_between(tmp_path, sealed):
    """The last bound of A, B, A' is the later copy, whose row address reads A back: the events' range names it by its
    ``copy:`` and reads B, whether the copies are open or sealed beside an open B."""
    room_id, (said, between), (start, copy), room, snap = _redelivered_arrivals(tmp_path, sealed)
    assert [bound['address'] for bound in room['events']['bounds']] == [start, start]  # the row identities
    reader = _event_source(snap, room_id)['range_read']['arguments']
    assert reader == {'room_id': room_id, 'rows': True, 'from': start, 'to': copy}
    text = _memory_read(_ctx(tmp_path, 'reader01'), **reader)
    assert between['text'] in text and text.count(said['text']) == 2


@pytest.mark.parametrize('sealed', [False, True], ids=['open', 'copies-sealed'])
def test_an_event_sample_at_a_redelivered_arrival_reads_that_copy(tmp_path, sealed):
    """The last sample of A, B, A' (its latest recorded arrival) is the later copy: the room line and the sample's
    reader name it by its ``copy:``, as the last bound does, and read that one arrival, never the first copy alone;
    the sample keeps its row identity, and the first sample, a first copy, keeps its row address."""
    from ouroboros.memory_view_events import room_line

    room_id, (said, _between), (start, copy), room, snap = _redelivered_arrivals(tmp_path, sealed)
    first, last = room['events']['first'], room['events']['last']
    assert (first['address'], first['pos'], 'reader' in first) == (start, 0, False)
    assert (last['address'], last['pos'], last.get('reader')) == (start, 2, copy)  # identity kept, reader beside it
    assert f"; last [{copy}; " in room_line(room) and f"first [{start}; " in room_line(room)
    samples = _event_source(snap, room_id)['samples']
    assert samples['first']['read']['arguments'] == {'room_id': room_id, 'rows': True, 'from': start, 'to': start}
    reader = samples['last']['read']['arguments']
    assert reader == {'room_id': room_id, 'rows': True, 'from': copy, 'to': copy}
    assert _event_source(snap, room_id)['bounds'][-1]['read'] == samples['last']['read']
    assert _memory_read(_ctx(tmp_path, 'reader01'), **reader).count(said['text']) == 1


def _gisted_redelivered_replies(tmp_path):
    """My replies A, B and A again in Main, then the work's telling without a fold; the capture of a view from another
    room, Main's conversation group in it, and A's row address and its later copy's ``copy:``."""
    a, b = _redelivered_reply_room(tmp_path)
    ds.append(tmp_path, 'chat', shared.msg('2026-11-29T00:05:00Z', 'Finished.', direction='system',
              type='task_summary', task_id='speaker01', status='completed', wake_summary='Said, then between.',
              summary_kind='terminal_root_projection', wake_summary_own=True))
    captured = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 999},
                                      replace(mv.ROLE_DEFAULTS['integrator'], room_id='999'))
    group = next(g for g in captured.conversations if any(r['room_id'] == '1' for r in g['rooms']))
    return (a, b), captured, group, (chat_chain.format_address(chat_chain.row_address(a)),
                                     f"copy:2#{chat_chain.source_row_id(a)}")


def test_a_gist_of_redelivered_replies_seen_from_another_room_reads_the_reply_between(tmp_path):
    """My replies A, B and A again in Main, then the work's telling without a fold; a view from another room shows
    Main's gist (F6g). The gist line's reply range and the holding unit's reader take each edge as the capture named
    that occurrence, so both end at the later copy's ``copy:`` and read B between, never collapse to A..A."""
    from ouroboros.memory_view_conversation_forms import _gist_lines, source_index

    _rows, captured, group, (start, copy) = _gisted_redelivered_replies(tmp_path)
    for snap in (captured, mv.snapshot_from_json(mv.snapshot_json(captured))):
        group = next(g for g in snap.conversations if g['key'] == group['key'])
        data = source_index(replace(snap, story=[], room=None, conversations=[group]))[group['key']]
        [line] = _gist_lines(group, gists=data['gists'], replies=data['replies'])
        assert line.startswith(f"[{start} → {copy}] «Said, then between.»"), line
        level = mv.FloorLevel((('F6g', (group['key'],)),))
        held = forms.holding_room(replace(snap, story=[], room=None, conversations=[group]), level)
        [description] = [text for _n, text in held['largest'] if text.startswith('work gists,')]
        observed, args = _read_unit(tmp_path, description)
        assert args == {'room_id': '1', 'from': start, 'to': copy}, description
        assert observed.count('Said. ') == 2 and 'Between. ' in observed


def test_a_gists_composition_reads_each_redelivered_reply_as_the_capture_named_that_occurrence(tmp_path):
    """The same gist drawn at F6g: the composition part that prices its line names its sources, the telling and the
    replies A, B and A again. Each reply reads as the capture named that occurrence, the later copy by its ``copy:``,
    never the first copy twice; each keeps its row identity, for quotes, and its position."""
    from ouroboros.memory_form_facts import memory_composition

    (a, b), captured, group, (start, copy) = _gisted_redelivered_replies(tmp_path)
    between = chat_chain.format_address(chat_chain.row_address(b))
    level = mv.FloorLevel((('F6g', (group['key'],)),))
    for snap in (captured, mv.snapshot_from_json(mv.snapshot_json(captured))):
        group = next(g for g in snap.conversations if g['key'] == group['key'])
        parts = memory_composition(replace(snap, story=[], room=None, conversations=[group]), level)['blocks']['room']['parts']
        [gist] = [part for part in parts if part['kind'] == 'conversation_gist']
        telling, *replies = gist['sources']
        assert telling['work_id'] == 'speaker01' and telling['gist_source']['room_id'] == '1', telling
        assert [s['read']['arguments'] for s in replies] == [{'room_id': '1', 'rows': True, 'from': reader, 'to': reader}
                                                             for reader in (start, between, copy)], replies
        assert [(s['address'], s.get('pos')) for s in replies] == [(start, 0), (between, 1), (start, 2)], replies
        for reply in replies:
            observed = _memory_read(_ctx(tmp_path, 'reader01'), **reply['read']['arguments'])
            assert observed.count('Said. ') + observed.count('Between. ') == 1, reply


def test_a_task_summary_saved_without_its_task_and_stored_twice_reads_each_copy_as_the_room_names_it(tmp_path):
    """A task summary saved without its task (an older body's) and stored twice in Main, a message between: each copy
    is its own task-fact line keeping its row identity, and its composition source reads that occurrence, the later
    one by its ``copy:`` (its stored reader bounds), never the first copy twice."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_form_facts import memory_composition
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()['kind'] == 'activation'
    fact = shared.msg('2026-11-29T00:01:00Z', 'A summary without its task.', direction='system', type='task_summary',
                      status='completed')
    for row in (fact, shared.msg('2026-11-29T00:02:00Z', 'A message between.'), fact):
        ds.append(tmp_path, 'chat', dict(row))
    start, copy = chat_chain.format_address(chat_chain.row_address(fact)), f"copy:2#{chat_chain.source_row_id(fact)}"
    captured = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 1},
                                      replace(mv.ROLE_DEFAULTS['integrator'], room_id='1'))
    for snap in (captured, mv.snapshot_from_json(mv.snapshot_json(captured))):
        loose = [item for item in snap.room['lane2'] if not item['task']]
        assert [(item['first'], item.get('reader_bounds')) for item in loose] == [(start, None), (start, [copy, copy])]
        parts = memory_composition(snap, mv.FULL_VIEW)['blocks']['room']['parts']
        sources = [source for part in parts if part['kind'] == 'task_fact' for source in part['sources']]
        assert [source['read']['arguments'] for source in sources] == [
            {'room_id': '1', 'rows': True, 'from': reader, 'to': reader} for reader in (start, copy)], sources
        for source in sources:
            observed = _memory_read(_ctx(tmp_path, 'reader01'), **source['read']['arguments'])
            assert observed.count(fact['text']) == 1 and 'A message between.' not in observed, source


def test_a_later_copy_another_room_holds_whole_is_named_there_by_that_rooms_reader(tmp_path):
    """My human's message in Main that Alpha's binding names as its origin, stored twice: the second archive opens
    with the first's line, and only the first archive is behind the frontier. Seen from a third room, Main holds the
    open copy whole and Alpha names it as the same row as in room 1, by Main's reader of that occurrence: its
    ``copy:``, never its row address, which reads the first copy behind the frontier back."""
    import json

    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_form_facts import memory_composition
    from ouroboros.utils import jsonl_generation_signature
    from tests._dialogue import import_all

    rooms = shared.projects(tmp_path)  # Alpha's binding names my human's origin-a message in Main
    alpha, beta = str(rooms['alpha']), str(rooms['beta'])
    origin = shared.msg('2026-09-01T00:05:00+00:00', shared.ORIGIN, client_message_id='origin-a')
    shared.append(tmp_path / 'archive' / shared.ARCHIVE_ONE, origin)
    shared.append(tmp_path / 'archive' / shared.ARCHIVE_TWO, origin,
                  shared.msg('2026-09-01T00:06:00+00:00', 'And the rest.', client_message_id='m1'))
    memory = tmp_path / 'memory'
    memory.mkdir(parents=True, exist_ok=True)
    (memory / 'dialogue_blocks.json').write_text(json.dumps([
        {'ts': '2026-09-01T01:00:00+00:00', 'type': 'summary', 'range': '00:05 - 00:05', 'message_count': 1,
         'content': '### Block zero', 'rooms': [{'room_id': '1', 'label': 'Main', 'message_count': 1,
                                                 'content': 'Main asked.'}]}]), encoding='utf-8')
    (memory / 'dialogue_meta.json').write_text(json.dumps(
        {'chat_log_signature': jsonl_generation_signature(tmp_path / 'archive' / shared.ARCHIVE_ONE),
         'last_consolidated_offset': 1}), encoding='utf-8')
    import_all(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()['kind'] == 'activation'
    for row in (shared.msg('2026-09-01T00:07:00+00:00', 'My answer in Main.', direction='out', task_id='root1'),
                shared.msg('2026-09-01T00:08:00+00:00', 'My answer in Alpha.', chat_id=int(alpha), direction='out',
                           task_id='ta1')):
        ds.append(tmp_path, 'chat', row)
    address, sha = chat_chain.format_address(chat_chain.row_address(origin)), chat_chain.source_row_id(origin)
    found = [entry for entry in chat_chain.iter_room_rows(tmp_path, '1') if entry[0]['row_sha256'] == sha]
    assert [entry[2] for entry in found] == [0, 1]
    copy = f"copy:1#{sha}"
    task = {'id': 'betaroot', 'type': 'task', 'chat_id': int(beta)}
    snapshot = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    shown = {item['room_id']: word for group in snapshot.conversations for item in group['rooms']
             for word in item['words'] if word['address'] == address}
    assert set(shown) == {'1', alpha} and shown['1'].get('pos') == 1 and not shown['1'].get('again'), shown
    assert shown[alpha]['again'] == copy and shown[alpha]['line'].endswith(
        f"delivered again: the same row as in room 1: {copy}; "
        f"memory_read(room_id='1', rows=true, from='{copy}', to='{copy}')"), shown[alpha]['line']
    parts = memory_composition(snapshot, mv.FULL_VIEW)['blocks']['room']['parts']
    [earlier] = [s['earlier']['read']['arguments'] for p in parts if p['kind'] == 'conversation_row'
                 for s in p['sources'] if s['room_id'] == alpha and s.get('again')]
    assert earlier == {'room_id': '1', 'rows': True, 'from': copy, 'to': copy}
    assert shared.ORIGIN in _memory_read(_ctx(tmp_path, 'reader01'), **earlier)
