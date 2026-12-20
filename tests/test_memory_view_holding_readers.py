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
    from tests.test_memory_page_coverage import _bindings, _owner_ref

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
