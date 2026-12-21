"""A holding unit and a folded line read the source rooms of their counted words; a copy a room's read does not
hold keeps its row identity and gets no reader, in the composition map as in the holding receipt."""
from dataclasses import replace
import re

import pytest

from ouroboros import chat_chain, dialogue_store as ds, memory_forms as forms, memory_view as mv
from tests import _memory_inventory_shared as shared
from tests.test_memory_waiting import _ctx, _event_group, _event_row, _memory_read, view


def _read_unit(root, description):
    call = description.split('memory_read(', 1)[1].split(')', 1)[0]
    args = dict(re.findall(r"(\w+)='([^']*)'", call))
    return _memory_read(_ctx(root, 'root0001'), rows=True, **args), args


@pytest.mark.parametrize('rooms', [1, 3])
@pytest.mark.parametrize('kind', ['untold in other conversations', 'owner words in other rooms',
                                 'work gists', 'unread host facts', 'read and folded'])
def test_holding_reader_returns_its_sources_instead_of_the_newest_room(tmp_path, rooms, kind):
    from ouroboros import places
    from ouroboros.memory_floor import view_tokens

    shared.world(tmp_path)
    if kind == 'owner words in other rooms':
        place = places.connect_place(tmp_path, connector='bridge', provider='harbor', account_id='account', label='Garden')
        places.edit_place(tmp_path, place.place_id, 'confirm_owner_account', author='owner',
                          platform_actor_id='Ann', account_id='account')
    incoming = kind in ('owner words in other rooms', 'unread host facts')
    rows = [_event_row('harbor', 'older', i, 'Ann', direction='in' if incoming else 'out',
                       task_id='read0001', text=f'Source word {i}. ' + 'The older exchange stays addressable. ' * 20)
            for i in (1, 2)]
    if kind == 'owner words in other rooms':
        for row in rows:
            row.update(place_id=place.place_id, presence_provenance={'place_id': place.place_id})
    for row in rows:
        ds.append(tmp_path, 'chat', row)
    if kind in ('work gists', 'read and folded'):
        ds.append(tmp_path, 'chat', _event_row('harbor', 'older', 3, direction='system', type='task_summary',
            task_id='read0001', status='completed', wake_summary='I kept the older exchange.',
            fold_read=kind == 'read and folded'))
    for i in range(1, rooms):
        ds.append(tmp_path, 'chat', _event_row('harbor', f'newer-{i}', 10 + i, text=f'Unrelated arrival {i}.'))
    captured = view(tmp_path)
    group = _event_group(captured)
    snap = replace(captured, story=[], room=None, conversations=[group])
    level = mv.FloorLevel((('F6g', (group['key'],)),)) if kind in ('work gists', 'unread host facts') else mv.FULL_VIEW
    held = forms.holding_room(snap, level)
    units = [(n, description) for n, description in held['largest'] if description.startswith(kind + ',')]
    assert len(units) == 1, held
    tokens, description = units[0]
    assert tokens == held['tokens'][kind] and group['label'] in description
    returned, reader = _read_unit(tmp_path, description)
    assert reader['room_id'] == str(rows[0]['chat_id'])
    assert all(row['text'] in returned for row in rows)
    assert 'Unrelated arrival' not in returned
    assert reader['from'] == chat_chain.format_address(chat_chain.row_address(rows[0]))
    assert reader['to'] == chat_chain.format_address(chat_chain.row_address(rows[-1]))
    if kind in ('untold in other conversations', 'owner words in other rooms'):
        words = group['rooms'][0]['words']
        assert held['tokens'][kind] == view_tokens('\n'.join(w['line'] for w in words))
    assert mv.snapshot_json(snap) == mv.snapshot_json(replace(captured, story=[], room=None, conversations=[group]))


def _composed_rows(root, reader_room):
    """``{(shown room, position): composition source}`` of the rows one focus's retained capture draws."""
    from ouroboros.memory_form_facts import memory_composition

    snap = mv.capture_memory_view(root, {'id': 'reader01', 'chat_id': int(reader_room)},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id=str(reader_room)))
    snap = mv.snapshot_from_json(mv.snapshot_json(snap))
    parts = memory_composition(snap, mv.FULL_VIEW)['blocks']['room']['parts']
    return snap, {(source['room_id'], source['pos']): source for part in parts
                  if part['kind'] in ('room_row', 'conversation_row') for source in part['sources']}


def _positions(root, read):
    """The stored positions the emitted reader returns in its own room: identical words cannot tell copies apart."""
    args = read['arguments']
    return [pos for _address, _row, pos in
            chat_chain.iter_room_rows(root, args['room_id'], from_addr=args['from'], to_addr=args['to'])]


def _unavailable(source, address):
    return source['address'] == address and 'read' not in source and 'identity only' in source['read_gap']


def test_a_bound_copy_a_project_does_not_hold_keeps_identity_and_no_reader(tmp_path, monkeypatch):
    """My human's opening stored twice in Main; the Project that binds it reads only the first stored copy. Main names
    the other by its ``copy:``; the Project's row and its repeat line emit nothing that reads the twin instead."""
    from ouroboros.projects_registry import create_project
    from tests._dialogue import confirm_first_use, resume_import_behind_live_rows
    from tests._bindings import _bindings, _owner_ref

    confirm_first_use(tmp_path)
    project = create_project(tmp_path, 'opened-twice')
    room = str(project['chat_id'])
    first = shared.msg('2026-11-29T00:00:30Z', 'Before the opening.')
    opening = shared.msg('2026-11-29T00:01:00Z', 'Open this project.')
    resume_import_behind_live_rows(tmp_path, monkeypatch, first, opening, [dict(opening)])
    ds.append(tmp_path, 'chat', shared.msg('2026-11-29T00:02:00Z', 'Its work.', chat_id=int(room),
                                           direction='out', task_id='kept0001'))
    _bindings(tmp_path, project, {'kept0001': _owner_ref(opening)})
    address = chat_chain.format_address(chat_chain.row_address(opening))

    _snap, main = _composed_rows(tmp_path, 1)
    assert [_positions(tmp_path, main['1', pos]['read']) for pos in (1, 2)] == [[1], [2]]
    assert main['1', 1]['read']['arguments']['from'].startswith('copy:1#')
    _snap, own = _composed_rows(tmp_path, room)
    assert _positions(tmp_path, own[room, 2]['read']) == [2]
    assert _unavailable(own[room, 1], address), own[room, 1]
    _snap, third = _composed_rows(tmp_path, 999)
    assert _unavailable(third[room, 1], address), third[room, 1]
    assert _positions(tmp_path, third[room, 1]['earlier']['read']) == [1]


@pytest.mark.parametrize('delivered_again', [False, True], ids=['only-unheld', 'held-twin'])
def test_an_unindexed_bridge_row_gets_no_reader_in_map_or_holding_receipt(tmp_path, delivered_again):
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import create_project
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()['kind'] == 'activation'
    chat = int(create_project(tmp_path, 'alpha')['chat_id'])
    bridge = shared.msg('2026-11-29T00:01:00Z', 'The bridge answer.', chat_id=chat, direction='out',
                        logical_room_chat_id=1, source='skill:telegram',
                        transport={'kind': 'telegram', 'conversation_id': str(chat), 'bot_id': '123'})
    ds.append(tmp_path, 'chat', dict(bridge), appearances=None)
    if delivered_again:
        ds.append(tmp_path, 'chat', dict(bridge), appearances=['room:1'])
    address = chat_chain.format_address(chat_chain.row_address(bridge))
    for reader_room in (1, 999):
        snap, rows = _composed_rows(tmp_path, reader_room)
        assert _unavailable(rows['1', 0], address), rows
        if delivered_again:
            assert _positions(tmp_path, rows['1', 1]['read']) == [1]
            continue
        [(_tokens, description)] = forms.holding_room(snap, mv.FULL_VIEW)['largest']
        assert description.endswith(f"no reader in room '1' holds {address}"), description


def test_only_a_known_empty_reader_or_bound_is_unavailable_an_absent_field_is_the_row_address():
    from ouroboros.memory_form_facts import _composition_source, _rows_reader

    address = 'row:1@2026-11-29T00:01:00Z#000000000000'
    row = {'address': address, 'first': address, 'last': address}
    repeat = {**row, 'occurrences': 2}
    task = {'task': 'work0001', 'first': address, 'last': address, 'stored_bounds': [address, address]}
    for legacy, key in ((row, 'read'), (repeat, 'read'), (task, 'range_read')):
        args = _composition_source(legacy, '1')[key]['arguments']
        assert (args['from'], args['to']) == (address, address), legacy
    for blank in ({**row, 'reader': ''}, {**repeat, 'reader': ''}, {**repeat, 'reader_bounds': [address, '']},
                  {**task, 'reader_bounds': ['', '']}):
        drawn = _composition_source(blank, '1')
        assert not {'read', 'range_read'} & drawn.keys() and 'identity only' in drawn['read_gap'], drawn
    assert _composition_source({**task, 'reader_bounds': ['', '']}, '1')['navigation']['tool'] == 'get_task_result'
    assert f"from='{address}'" in _rows_reader('1', [row])
    for unheld in (_rows_reader('1', [{**row, 'reader': ''}]), _rows_reader('1', bounds=('', address))):
        assert 'memory_read(' not in unheld, unheld


def _bridged(tmp_path):
    """An active store and the fields of a Project's bridge row that Main shows (written elsewhere)."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import create_project
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()['kind'] == 'activation'
    chat = int(create_project(tmp_path, 'alpha')['chat_id'])
    return dict(chat_id=chat, logical_room_chat_id=1, direction='out', source='skill:telegram',
                transport={'kind': 'telegram', 'conversation_id': str(chat), 'bot_id': '123'})


@pytest.mark.parametrize('indexed', [False, True], ids=['pending', 'held'])
def test_f6g_gist_keeps_a_pending_reply_without_inventing_a_reader(tmp_path, indexed):
    from ouroboros.memory_form_facts import memory_composition

    reply = shared.msg('2026-11-29T00:01:00Z', 'Bridge reply.', task_id='speaker01', **_bridged(tmp_path))
    ds.append(tmp_path, 'chat', reply, appearances=['room:1'] if indexed else None)
    ds.append(tmp_path, 'chat', shared.msg('2026-11-29T00:02:00Z', 'Finished.', direction='system',
              type='task_summary', task_id='speaker01', status='completed', wake_summary='I kept the exchange.',
              summary_kind='terminal_root_projection', wake_summary_own=True))
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 999},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='999'))
    group, room = next((g, r) for g in snap.conversations for r in g['rooms'] if r['room_id'] == '1')
    snap = replace(snap, story=[], room=None, conversations=[{**group, 'rooms': [room]}])
    level = mv.FloorLevel((('F6g', (group['key'],)),))
    word = next(w for w in room['words'] if w['text'] == 'Bridge reply.')
    address = word['address']
    line = next(s for s in mv.render_room(snap, level).splitlines() if '«I kept the exchange.»' in s)
    [description] = [s for _n, s in forms.holding_room(snap, level)['largest'] if s.startswith('work gists,')]
    parts = memory_composition(snap, level)['blocks']['room']['parts']
    [source] = [s for p in parts if p['kind'] == 'conversation_gist' for s in p['sources'] if s.get('address') == address]
    assert source['pos'] == word['pos']
    if indexed:
        assert f'[{address}]' in line, line
        observed, args = _read_unit(tmp_path, description)
        assert args == {'room_id': '1', 'from': address, 'to': address} and 'Bridge reply.' in observed, description
        assert _positions(tmp_path, source['read']) == [word['pos']], source
    else:
        assert word['reader'] == '' and _unavailable(source, address), source
        assert address not in line and word['gist']['address'] in line, line
        assert 'memory_read(' not in description and "no reader in room '1' holds these rows" in description, description
    for full_or_address in (mv.FULL_VIEW, mv.FloorLevel((('F7', (group['key'],)),))):
        rendered = mv.render_room(snap, full_or_address)
        row_line = next(s for s in rendered.splitlines() if address in s)
        assert ("this room's read does not hold this copy" in row_line) is (not indexed), row_line


@pytest.mark.parametrize('indexed', [False, True], ids=['pending', 'held'])
def test_other_conversation_repeat_reads_its_earlier_occurrence(tmp_path, indexed):
    from ouroboros.memory_form_facts import memory_composition

    first = shared.msg('2026-11-29T00:01:00Z', 'Repeated bridge reply.', task_id='speaker01', **_bridged(tmp_path))
    replay = {**first, 'ts': '2026-11-29T00:02:00Z'}
    ds.append(tmp_path, 'chat', first, appearances=['room:1'] if indexed else None)
    ds.append(tmp_path, 'chat', replay, appearances=['room:1'])
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 999},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='999'))
    group, room = next((g, r) for g in snap.conversations for r in g['rooms'] if r['room_id'] == '1')
    snap = replace(snap, story=[], room=None, conversations=[{**group, 'rooms': [room]}])
    # Bridge answers are outbound and don't select the 'same words' ingress branch. Exercise the repeat renderer's
    # earlier-entry contract here; the separate conversational resend test exercises selection of this branch.
    from ouroboros import memory_inventory, memory_view_conversations
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_view_work import Readers

    by_room = memory_inventory.open_rows_by_room(tmp_path, gaps=(gaps := {}))
    one, other = [entry for entry in by_room['1'] if entry[1].get('task_id') == 'speaker01']
    assert one[2] != other[2]
    source = {'room_id': '1', 'words': []}
    readers = Readers(ChronicleStore(tmp_path), tmp_path, by_room, gaps=gaps)
    memory_view_conversations._write_lines([(source, other, {'kind': 'ouroboros', 'label': 'test', 'rank': 1},
                                            (one, None))], [], {}, tmp_path, readers)
    [word] = source['words']
    room['words'] = [word]
    line = next(s for s in mv.render_room(snap, mv.FULL_VIEW).splitlines() if 'delivered again:' in s)
    parts = memory_composition(snap, mv.FULL_VIEW)['blocks']['room']['parts']
    [earlier] = [s['earlier'] for p in parts if p['kind'] == 'conversation_row'
                 for s in p['sources'] if s.get('pos') == other[2] and s.get('again')]
    assert chat_chain.format_address(one[0]) in line
    if indexed:
        assert _positions(tmp_path, earlier['read']) == [one[2]], line
        _, args = _read_unit(tmp_path, line)
        assert _read_positions(tmp_path, args['from'], args['to']) == [one[2]], line
    else:
        assert "this room's read does not hold this copy" in line and 'memory_read(' not in line, line
        assert 'read_gap' in earlier and 'read' not in earlier, earlier


@pytest.mark.parametrize('case', ['plain', 'quiet', 'quiet-across-rooms', 'quiet-sealed'])
def test_other_conversation_terminal_gist_reads_its_captured_copy(tmp_path, case):
    from ouroboros import memory_inventory
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_form_facts import memory_composition
    from ouroboros.tools.chronicle import page_covers
    from tests._dialogue import import_all

    quiet, across = case != 'plain', case == 'quiet-across-rooms'
    chat = 987655 if across else 1
    room_id = str(chat)
    first = shared.msg('2026-11-29T00:01:00Z', 'Start the exchange.', chat_id=chat,
                       **({'source': 'web', 'kind': 'room_echo'} if across else {}))
    finish = shared.msg('2026-11-29T00:03:00Z', 'Finished.', chat_id=chat, direction='system', type='task_summary',
                        task_id='speaker01', root_task_id='speaker01', status='completed',
                        summary_kind='terminal_root_projection', wake_summary_own=True,
                        wake_summary='A finished exchange.', quiet_effective=quiet, wake_silent=quiet)
    before, after = [first], [finish]
    if across:
        # Main appears later in the open groups but first among quiet summaries.
        before.append({**finish, 'chat_id': 1, 'ts': '2026-11-29T00:02:00Z', 'task_id': 'separate01',
                       'root_task_id': 'separate01', 'wake_summary': ''})
    if case == 'quiet-sealed':
        after.append({**finish, 'ts': '2026-11-29T00:04:00Z', 'summary_kind': 'host_task_facts',
                      'wake_summary': '', 'quiet_effective': False, 'wake_silent': False})
    shared.append(tmp_path / 'archive' / shared.ARCHIVE_ONE, *before, finish)
    shared.append(tmp_path / 'archive' / shared.ARCHIVE_TWO, *after)
    import_all(tmp_path)
    store = ChronicleStore(tmp_path)
    assert store.ensure_activated()['kind'] == 'activation'
    sha = chat_chain.source_row_id(finish)
    earlier, later = [pos for address, _row, pos in chat_chain.iter_room_rows(tmp_path, room_id)
                      if address['row_sha256'] == sha]
    address = chat_chain.format_address(chat_chain.row_address(finish))
    copy = f'copy:{later}#{sha}'
    if case == 'quiet-sealed':
        covers = page_covers(tmp_path, room_id, from_addr=copy, to_addr=copy)['covers']
        assert store.publish_page(room_id=room_id, text='The finish is recorded here.', author=shared.MIND,
                                  covers=covers).ok
    open_rows = memory_inventory.open_rows_by_room(tmp_path, quiet=(finishes := {}), gaps={}, sealed={})
    if across:
        assert list(open_rows) == [room_id, '1'] and list(finishes) == ['1', room_id]
    if case == 'quiet-sealed':
        from ouroboros.memory_view_work import Readers, gists

        assert all(a['row_sha256'] != sha for a, _meta, _pos in open_rows['1'])
        assert [p for a, _meta, p in finishes['1'] if a['row_sha256'] == sha] == [earlier, later]
        # Exercise the retained-only naming path even when another projection can name the finish from its open lane.
        readers = Readers(store, tmp_path, open_rows)
        captured, _proof = gists(open_rows, chat_chain.format_address, finishes, readers=readers)
        assert captured['speaker01']['reader'] == copy
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 999},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='999'))
    group, room = next((g, r) for g in snap.conversations for r in g['rooms'] if r['room_id'] == '1')
    snap = replace(snap, story=[], room=None, conversations=[{**group, 'rooms': [room]}])
    level = mv.FloorLevel((('F6g', (group['key'],)),))
    line = next(s for s in mv.render_room(snap, level).splitlines() if '«A finished exchange.»' in s)
    parts = memory_composition(snap, level)['blocks']['room']['parts']
    [source] = [s['gist_source'] for p in parts if p['kind'] == 'conversation_gist'
                for s in p['sources'] if s.get('gist_source', {}).get('address') == address]
    expected = {'room_id': room_id, 'from': copy, 'to': copy}
    assert _positions(tmp_path, {'arguments': {**expected, 'from': address, 'to': address}}) == [earlier]
    assert (source['room_id'], source['pos']) == (room_id, later), source
    assert _positions(tmp_path, source['read']) == [later], source
    _, args = _read_unit(tmp_path, line)
    assert args == expected, line
    [description] = [s for _, s in forms.holding_room(snap, level)['largest'] if s.startswith('work gists,')]
    _, args = _read_unit(tmp_path, description)
    assert args == expected, description
    assert _positions(tmp_path, {'arguments': args}) == [later]

    if not quiet:
        local = replace(_main_snapshot(tmp_path), story=[], conversations=[])
        [task] = [t for t in local.room['lane2'] if t.get('task') == 'speaker01']
        assert task['gist']['pos'] == later
        [description] = [s for _, s in forms.holding_room(local, mv.FULL_VIEW)['largest'] if s.startswith('task gists,')]
        _, args = _read_unit(tmp_path, description)
        assert args == {'room_id': '1', 'from': copy, 'to': copy}, description
        assert _read_positions(tmp_path, args['from'], args['to']) == [later]


@pytest.mark.parametrize('seal_finish', [False, True], ids=['open', 'sealed'])
def test_fold_composition_keeps_the_finish_occurrence(tmp_path, seal_finish):
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_form_facts import memory_composition
    from ouroboros.tools.chronicle import page_covers
    from tests._dialogue import import_all

    words = shared.msg('2026-11-29T00:01:00Z', 'This reply stays in the fold.', direction='out', task_id='speaker01',
                       root_task_id='speaker01', delegation_role='root')
    finish = shared.msg('2026-11-29T00:02:00Z', 'This fact supplied the fold.', direction='system', type='task_summary',
                        task_id='speaker01', root_task_id='speaker01', status='completed', quiet_effective=True,
                        wake_silent=True, wake_summary='I have kept this reply.', fold_read=True,
                        summary_kind='terminal_root_projection',
                        read_spans={'room': '1', 'spans': [[0, 0]], 'events': [], 'messages': []})
    shared.append(tmp_path / 'archive' / shared.ARCHIVE_ONE, words, finish)
    shared.append(tmp_path / 'archive' / shared.ARCHIVE_TWO, finish)
    import_all(tmp_path)
    store = ChronicleStore(tmp_path)
    assert store.ensure_activated()['kind'] == 'activation'
    identity = chat_chain.format_address(chat_chain.row_address(finish))
    sha = chat_chain.source_row_id(finish)
    earlier, later = [p for a, _row, p in chat_chain.iter_room_rows(tmp_path, '1') if a['row_sha256'] == sha]
    copy = f'copy:{later}#{sha}'
    if seal_finish:
        covers = page_covers(tmp_path, '1', from_addr=copy, to_addr=copy)['covers']
        assert store.publish_page(room_id='1', text='The earlier work ended.', author=shared.MIND, covers=covers).ok
        from ouroboros.memory_inventory import open_rows_by_room

        assert all(a['row_sha256'] != sha for a, _m, _p in open_rows_by_room(tmp_path)['1'])
    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 999},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='999'))
    snap = mv.snapshot_from_json(mv.snapshot_json(snap))
    parts = memory_composition(snap, mv.FULL_VIEW)['blocks']['room']['parts']
    [fold] = [source for part in parts if part['kind'] == 'conversation_fold' for source in part['sources']
              if source.get('room_id') == '1']
    assert fold['count'] == 1 and _positions(tmp_path, fold['range_read']) == [0]
    gist = fold['gist_source']
    assert gist['address'] == identity and _read_positions(tmp_path, identity, identity) == [earlier]
    assert _positions(tmp_path, gist['read']) == [later], gist
    assert gist['pos'] == later


def test_f7_names_the_native_copy_after_the_legacy_frontier(tmp_path):
    from ouroboros.chronicle_store import ChronicleStore
    from tests._dialogue import import_all

    owner = shared.msg('2026-11-29T00:01:00Z', 'The shared opening.', client_message_id='shared-opening')
    first = shared.msg('2026-11-29T00:02:00Z', 'Only in the first archive.')
    second = shared.msg('2026-11-29T00:03:00Z', 'Only in the second archive.')
    shared.append(tmp_path / 'archive' / shared.ARCHIVE_ONE, owner, first)
    shared.append(tmp_path / 'archive' / shared.ARCHIVE_TWO, owner, second)
    import_all(tmp_path)
    store = ChronicleStore(tmp_path)
    assert store.ensure_activated()['kind'] == 'activation'
    assert store.publish([], scan_state={'legacy_frontier': {'status': 'exact', 'pos': 2}}).ok
    address = chat_chain.format_address(chat_chain.row_address(owner))
    assert _read_positions(tmp_path, address, address) == [0]

    snap = mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 999},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='999'))
    group, room = next((g, r) for g in snap.conversations for r in g['rooms'] if r['room_id'] == '1')
    [word] = [w for w in room['words'] if w['pos'] == 2]
    assert word['owner_side'] and word['address'] == address
    assert all('this copy reads as' not in w['line'] for w in room['words'] if w['pos'] == 3)
    snap = replace(snap, story=[], room=None, conversations=[{**group, 'rooms': [room]}])
    level = mv.FloorLevel((('F7', (word['id'],)),))
    pointer = next(line for line in mv.render_room(snap, level).splitlines() if address in line and '(words,' in line)
    match = re.search(r'; this copy reads as (copy:\d+#[0-9a-f]{64})', pointer)
    assert match, pointer
    named = match.group(1)
    assert named in word['line'] and word['text'] not in pointer
    assert _read_positions(tmp_path, named, named) == [2]


def _main_snapshot(tmp_path):
    return mv.capture_memory_view(tmp_path, {'id': 'reader01', 'chat_id': 1},
                                  replace(mv.ROLE_DEFAULTS['integrator'], room_id='1'))


@pytest.mark.parametrize('indexed', [False, True], ids=['pending', 'held'])
def test_f2_folded_work_names_a_reply_only_where_the_reader_holds_it(tmp_path, indexed):
    from ouroboros.memory_form_facts import memory_composition

    reply = shared.msg('2026-11-29T00:01:00Z', 'Folded bridge reply.', task_id='speaker01', **_bridged(tmp_path))
    ds.append(tmp_path, 'chat', reply, appearances=['room:1'] if indexed else None)
    ds.append(tmp_path, 'chat', shared.msg('2026-11-29T00:02:00Z', 'Finished.', direction='system',
              type='task_summary', task_id='speaker01', status='completed', wake_summary='I kept the exchange.',
              summary_kind='terminal_root_projection', wake_summary_own=True))
    snap = _main_snapshot(tmp_path)
    word = next(w for w in snap.room['lane1'] if w.get('text') == 'Folded bridge reply.')
    level = mv.FloorLevel((('F2', ('work:speaker01:final',)),))
    line = next(line for line in mv.render_room(snap, level).splitlines() if '«I kept the exchange.»' in line)
    [description] = [s for _n, s in forms.holding_room(snap, level)['largest'] if s.startswith('work gists,')]
    parts = memory_composition(snap, level)['blocks']['room']['parts']
    [source] = [s for p in parts if p['kind'] == 'work' for s in p['sources'] if s.get('address') == word['address']]
    if indexed:
        assert word['address'] in line and _positions(tmp_path, source['read']) == [word['pos']], line
        assert 'Folded bridge reply.' in _read_unit(tmp_path, description)[0], description
    else:
        assert word['reader'] == '' and _unavailable(source, word['address']), source
        assert word['address'] not in line and "holds none of these replies" in line, line
        assert 'memory_read(' not in description and "no reader in room '1' holds" in description, description


def _read_positions(tmp_path, first, last):
    """The stream positions Main's row read returns between two addresses."""
    return [pos for _address, _row, pos in chat_chain.iter_room_rows(tmp_path, '1', from_addr=first, to_addr=last)]


@pytest.mark.parametrize('work', [False, True], ids=['lane-row', 'task-head'])
def test_a_pending_later_copy_is_printed_as_a_gap_not_as_its_delivered_twin(tmp_path, work):
    """One row stored twice, only the first delivered to Main: the second one's row address reads the first, so its
    lane head and line, and its task line's last row, say this room's read does not hold it; the first stays plain."""
    child = dict(task_id='child001', root_task_id='root0001', delegation_role='subagent') if work else {}
    row = shared.msg('2026-11-29T00:01:00Z', 'The bridge answer.', **_bridged(tmp_path), **child)
    ds.append(tmp_path, 'chat', dict(row), appearances=['room:1'])
    ds.append(tmp_path, 'chat', dict(row), appearances=None)
    address = chat_chain.format_address(chat_chain.row_address(row))
    delivered, _pending = (pos for _address, stored, pos in chat_chain.iter_rows(tmp_path)
                           if stored.get('text') == row['text'])
    assert _read_positions(tmp_path, address, address) == [delivered]  # the bare row address reads the first copy
    text = mv.render_room(_main_snapshot(tmp_path), mv.FULL_VIEW)
    gap = "this room's read does not hold this copy"
    if work:
        assert f'chars, {address} ({gap}' in text and f'; {address}..{address}' in text, text
    else:
        held, pending = [line for line in text.splitlines() if address in line]
        assert gap not in held and f'{address}; {gap}' in pending, text


def test_the_reduced_task_facts_reader_orders_a_group_by_the_rows_its_room_holds(tmp_path):
    """Work X's first copy is not delivered to Main, work Y's fact follows, then X's second copy is: X bounds the F1
    reader by the copy Main holds, so the printed reader still reads Y."""
    x = shared.msg('2026-11-29T00:01:00Z', 'X fact.', task_id='child001', root_task_id='root000x',
                   delegation_role='subagent', **_bridged(tmp_path))
    y = shared.msg('2026-11-29T00:02:00Z', 'Y fact.', direction='system', type='task_summary', task_id='root000y',
                   status='completed')
    ds.append(tmp_path, 'chat', dict(x), appearances=None)
    ds.append(tmp_path, 'chat', dict(y))
    ds.append(tmp_path, 'chat', dict(x), appearances=['room:1'])
    captured = _main_snapshot(tmp_path)
    x0, middle, x2 = (pos for _address, stored, pos in chat_chain.iter_rows(tmp_path)
                      if stored.get('text') in (x['text'], y['text']))
    ends = {'room_id': '1', 'from': chat_chain.format_address(chat_chain.row_address(y)),
            'to': f"copy:{x2}#{chat_chain.row_address(x)['row_sha256']}"}
    level = mv.FloorLevel((('F1', tuple(task['first'] for task in captured.room['lane2'])),))
    for snap in (captured, mv.snapshot_from_json(mv.snapshot_json(captured))):
        line = next(line for line in mv.render_room(snap, level).splitlines() if 'earlier task' in line)
        returned, args = _read_unit(tmp_path, line)
        assert _read_positions(tmp_path, args['from'], args['to']) == [middle, x2], line
        assert 'X fact.' in returned and 'Y fact.' in returned
        assert args == ends and '2026-11-29 00:02Z → 2026-11-29 00:01Z' in line, line  # Y's time, then X's
    group = next(task for task in captured.room['lane2'] if task['task'] == 'root000x')
    # ``stored_rank`` stays with ``stored_bounds`` (``memory_floor`` reads them as one identity).
    assert (group['stored_rank'], group['reader_ranks']) == ([x0, x2], [x2, x2])
    older = mv.snapshot_from_json(mv.snapshot_json(captured))  # captured before the reader keys: still renders
    for task in older.room['lane2']:
        task.pop('reader_ranks', None)
        task.pop('reader_times', None)
    assert 'earlier task' in mv.render_room(older, level)
