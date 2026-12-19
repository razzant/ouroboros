"""Saved coverage keeps physical reader bounds apart from stream ordinals."""

import json
import re
from collections import Counter

import pytest

from ouroboros import chat_chain, dialogue_import, dialogue_store, memory_coverage, memory_reading, store
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.tool_call_log import _ACTIVE_CALL
from ouroboros.tools.chronicle import _chronicle_write, _memory_read
from ouroboros.tools.registry import ToolContext
from tests import _dialogue, _memory_inventory_shared as shared

_ROOM = '1'
_WORK = 'writer01'
_ROW = re.compile(r'^\[[^\n]*?; (row:-?\d+@[^\s;\]]+#[0-9a-f]{12})\] ([^\n]*)', re.M)
_CALL = re.compile(r'memory_read\(([^\n()]*)\)')
_ROW_ARGS = re.compile(r"room_id='([^']+)', rows=true, from='([^']+)', to='([^']+)'")
_NODE_ARGS = re.compile(r"node_id='([^']+)'")


def _row(minute, text, **fields):
    return shared.msg(f'2026-09-05T10:{minute:02d}:00+00:00', text, **fields)


def _address(row):
    return chat_chain.format_address(chat_chain.row_address(row))


def _resume_import(root, monkeypatch, delayed, fresh):
    """Reserve the old coordinate, interrupt import, then write fresh rows before resuming."""
    def interrupt(*_args):
        raise SystemExit('interrupted import')

    _dialogue.confirm_first_use(root)
    dialogue_import.cutover(root)
    dialogue_store.append(root, 'chat', _row(1, 'Before the chronicle frontier.'))
    dialogue_import.export_for_older_body(root)
    _dialogue.seed(root, live={'chat': [delayed]})
    with monkeypatch.context() as stopped:
        stopped.setattr(dialogue_import, 'import_segment', interrupt)
        with pytest.raises(SystemExit, match='interrupted import'):
            dialogue_import.cutover(root)
    store.close_connections()
    for row in fresh:
        dialogue_store.append(root, 'chat', row)
    dialogue_import.cutover(root)
    journal = ChronicleStore(root)
    assert journal.ensure_activated()['kind'] == 'activation'
    assert journal.publish([], scan_state={'legacy_frontier': {'status': 'exact', 'pos': 0}}).ok
    return journal


def _context(root, task='reader01', room=_ROOM):
    return ToolContext(repo_dir=root, drive_root=root, task_id=task, current_chat_id=int(room))


def _read_rows(ctx, room, first, last):
    return _memory_read(ctx, room_id=room, rows=True, **{'from': first, 'to': last})


def _read_items(text, room):
    lines = text.splitlines()
    assert len(lines) >= 2, text
    head, continuation = lines[:2]
    assert head.startswith(f'room {room}; rows') and 'incomplete:' not in head, text
    assert continuation.startswith('complete: no further rows'), text
    return _ROW.findall(text)


def _credit(ctx, *, row=None, node=None):
    """Record an actual read and deliver its whole result, without crediting its neighbours."""
    call_id = _address(row) if row is not None else node
    token = _ACTIVE_CALL.set({'tool_call_id': call_id})
    try:
        if row is None:
            text = _memory_read(ctx, node_id=node)
        else:
            address = _address(row)
            room = str(row['chat_id'])
            text = _read_rows(ctx, room, address, address)
            assert [ref for ref, _words in _read_items(text, room)] == [address], text
    finally:
        _ACTIVE_CALL.reset(token)
    memory_reading.note_view(ctx, messages=[{'role': 'tool', 'tool_call_id': call_id, 'content': text}])


def _write(ctx, kind, text='A tale of three saved messages.', **kwargs):
    receipt = json.loads(_chronicle_write(ctx, kind=kind, text=text, **kwargs))
    assert receipt['ok'], receipt
    return receipt


def _assert_printed_sources(ctx, listing, rooms, *, notes=None):
    rows, nodes = Counter(), Counter()
    expected = {(room, _address(row)): row['text'] for room, wanted in rooms.items() for row in wanted}
    for args in _CALL.findall(listing):
        if match := _ROW_ARGS.fullmatch(args):
            room, first, last = match.groups()
            for address, words in _read_items(_read_rows(ctx, room, first, last), room):
                key = room, address
                if key in expected:
                    assert expected[key] in words
                rows[key] += 1
        elif match := _NODE_ARGS.fullmatch(args):
            node = match[1]
            text = _memory_read(ctx, node_id=node)
            assert node in (notes or {}) and notes[node] in text, text
            nodes[node] += 1
        else:
            pytest.fail(f'Unexpected reader in coverage listing: {args}\n{listing}')
    assert rows == Counter(expected.keys()), listing
    assert nodes == Counter((notes or {}).keys()), listing


def _assert_members(ctx, node, rooms, *, notes=None):
    listing = _memory_read(ctx, node_id=node, members=True)
    _assert_printed_sources(ctx, listing, rooms, notes=notes)
    for room, wanted in rooms.items():
        count = len(wanted)
        assert f'room:{room} {count} recorded, {count} found, 0 missing' in listing, listing


@pytest.fixture
def reordered_room(tmp_path, monkeypatch):
    work = {'task_id': _WORK, 'root_task_id': _WORK}
    delayed = _row(2, 'First selected message.', direction='out', **work)
    skipped = _row(3, 'Unread between the first two messages.')
    middle = _row(4, 'Middle selected message.', direction='out', **work)
    unread = _row(5, 'Unread between the last two messages.')
    last = _row(6, 'Last selected message.', direction='out', **work)
    tail = _row(7, 'Unread after the last selected message.')
    journal = _resume_import(tmp_path, monkeypatch, delayed, [skipped, middle, unread, last, tail])
    observed = [(chat_chain.format_address(address), pos) for address, _row, pos
                in chat_chain.iter_room_rows(tmp_path, _ROOM)]
    assert observed[1:] == list(zip(map(_address, (delayed, skipped, middle, unread, last, tail)), (6, 1, 2, 3, 4, 5)))
    return journal, (delayed, middle, last), tail


@pytest.mark.parametrize('selector', ['task-page', 'telling', 'range', 'open-to', 'delegated-bound'])
def test_new_coverage_keeps_both_coordinate_edges_and_ordinal_extrema(reordered_room, tmp_path, selector):
    journal, wanted, tail = reordered_room
    ctx = _context(tmp_path)
    first, last = map(_address, (wanted[0], wanted[-1]))
    selection = {'from': first, 'to': _address(tail)}
    for row in wanted:
        _credit(ctx, row=row)

    if selector == 'telling':
        receipt = _write(ctx, 'telling', over=[selection])
    elif selector == 'delegated-bound':
        # Use the fallback's coverage seam with the same selected rows and reading evidence.
        entries = list(chat_chain.iter_room_rows(tmp_path, _ROOM, from_addr=first, to_addr=selection['to']))
        covers, _, left = memory_coverage.bound_delegated(
            tmp_path, memory_reading.record_of(ctx), _ROOM, {'room_id': _ROOM, 'mode': 'range', 'request': selection},
            entries,
        )
        assert left[memory_coverage.UNREAD_LEFT]['count'] == 3, left
        helper = {'kind': 'helper', 'task_id': 'helper01', 'focus': {'role': 'subagent', 'task_id': 'helper01'}}
        result = journal.publish_page(room_id=_ROOM, text='A delegated page.', covers=covers, author=helper)
        assert result.ok, result
        receipt = {'node_id': result.record['id']}
    else:
        requested = {'task-page': {'task_ids': [_WORK]}, 'range': selection, 'open-to': {'to': selection['to']}}
        receipt = _write(ctx, 'page', covers=requested[selector])

    node = receipt['node_id']
    saved_bytes = journal.log_path.read_bytes()
    _assert_members(ctx, node, {_ROOM: wanted})
    record = journal.get(node)
    if selector == 'telling':
        scope = record['over']['scope']
        limits = scope['rooms'][_ROOM]
        assert (limits['from'], limits['to']) == (first, last), scope
        refs = record['over']['rooms'][_ROOM]
    else:
        scope = record['covers']
        assert (chat_chain.address_text(scope['first']), chat_chain.address_text(scope['last'])) == (first, last), scope
        refs = scope['rows']
        if selector != 'delegated-bound':
            assert (receipt['first'], receipt['last']) == (first, last), receipt
    assert scope['stream_span'] == [2, 6], scope
    assert Counter(refs) == Counter(map(chat_chain.source_row_id, wanted)), record
    assert journal.log_path.read_bytes() == saved_bytes


@pytest.mark.parametrize('bounds', [(1, 0), (1, 2), (0, 2)], ids=['reversed', 'clipped', 'exact'])
def test_saved_telling_reads_its_exact_members_without_rewriting_legacy_bounds(reordered_room, tmp_path, bounds):
    journal, wanted, _tail = reordered_room
    first, last = (_address(wanted[index]) for index in bounds)
    scope = {'rooms': {_ROOM: {'from': first, 'to': last}}}  # old record, no stream_span
    refs = list(map(chat_chain.source_row_id, wanted))
    result = journal.publish_telling(room_id=_ROOM, text='A retained telling without an ordinal span.',
                                     author=shared.MIND, rooms={_ROOM: refs}, scope=scope)
    assert result.ok, result
    node = result.record['id']
    saved_bytes = journal.log_path.read_bytes()
    _assert_members(_context(tmp_path), node, {_ROOM: wanted})
    assert journal.get(node)['over']['scope'] == scope
    assert journal.get(node)['over']['rooms'] == {_ROOM: refs}
    assert journal.log_path.read_bytes() == saved_bytes


@pytest.mark.parametrize('surface', ['members', 'node'])
def test_conversation_page_readers_find_each_rooms_exact_members(tmp_path, monkeypatch, surface):
    def issue(room, minute, text):
        return _row(minute, text, chat_id=room, task_id=_WORK, source='presence:github',
                    transport={'provider': 'github', 'account_id': 'fixture', 'conversation_id': 'repo.fixture',
                               'thread_id': f'issue.{room}', 'actor': {'platform_actor_id': 'reader'}})

    delayed = issue(701, 2, 'First issue, recovered message.')
    second_room = issue(702, 3, 'Second issue, selected message.')
    unread = issue(701, 4, 'First issue, unread intervening message.')
    last = issue(701, 5, 'First issue, selected last message.')
    journal = _resume_import(tmp_path, monkeypatch, delayed, [second_room, unread, last])
    note_text = 'A retained note on the second issue.'
    note = _write(_context(tmp_path, _WORK, '702'), 'note', text=note_text)['node_id']
    ctx = _context(tmp_path, room='701')
    for row in (delayed, second_room, last):
        _credit(ctx, row=row)
    _credit(ctx, node=note)
    receipt = _write(ctx, 'page', covers={'to': _address(last), 'conversation': True})
    node = receipt['node_id']
    saved_bytes = journal.log_path.read_bytes()
    rooms = {'701': (delayed, last), '702': (second_room,)}
    if surface == 'members':
        _assert_members(ctx, node, rooms, notes={note: note_text})
    else:
        document = _memory_read(ctx, node_id=node)
        _, heading, sources = document.partition('Rooms this page covers:\n')
        assert heading, document
        _assert_printed_sources(ctx, sources, rooms)
    covers = journal.get(node)['covers']
    expected = {room: Counter(map(chat_chain.source_row_id, rows)) for room, rows in rooms.items()}
    expected['702'][f'note:{note}'] += 1
    assert {room: Counter(refs) for room, refs in covers['rooms'].items()} == expected, covers
    assert Counter(covers['rows']) == expected['701'] + expected['702'], covers
    assert chat_chain.source_row_id(unread) not in journal.sealed_row_refs('701')
    assert (chat_chain.address_text(covers['first']), chat_chain.address_text(covers['last'])) == (
        _address(delayed), _address(last))
    assert covers['stream_span'] == [1, 4], covers
    assert journal.log_path.read_bytes() == saved_bytes
