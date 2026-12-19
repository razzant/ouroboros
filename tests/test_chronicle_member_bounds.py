"""Saved coverage keeps physical reader bounds apart from stream ordinals."""

import json
import re
from collections import Counter

import pytest

from ouroboros import chat_chain, dialogue_store, memory_coverage, memory_reading
from ouroboros.tool_call_log import _ACTIVE_CALL
from ouroboros.tools.chronicle import _chronicle_write, _memory_read
from ouroboros.tools.registry import ToolContext
from tests import _memory_inventory_shared as shared
from tests._dialogue import resume_import_behind_live_rows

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
    return resume_import_behind_live_rows(root, monkeypatch, _row(1, 'Before the chronicle frontier.'), delayed, fresh)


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


# --- a byte-identical copy inside the recorded bounds (#5697) ----------------------------------------


@pytest.fixture
def copied_room(tmp_path, monkeypatch):
    """A resumed import lands the delayed answer after its own byte-identical copy.

    The opening beside the task's recorded bounds is no row of the task. The copy is stored while the import
    holds the delayed row reserved, so the two answers share one address, the copy inside the bounds with it."""
    work = {'task_id': _WORK, 'root_task_id': _WORK}
    opening = _row(1, 'An opening the task never seals.')
    delayed = _row(2, 'Delayed outbound answer.', direction='out', **work)
    early = _row(3, 'Early outbound answer.', direction='out', **work)
    closing = _row(4, 'Closing outbound answer.', direction='out', **work)
    journal = resume_import_behind_live_rows(tmp_path, monkeypatch, opening, delayed, [early, dict(delayed)])
    dialogue_store.append(tmp_path, 'chat', closing)
    observed = [(chat_chain.format_address(address), pos) for address, _row, pos
                in chat_chain.iter_room_rows(tmp_path, _ROOM)]
    assert observed == [(_address(opening), 0), (_address(delayed), 3), (_address(early), 1),
                        (_address(delayed), 2), (_address(closing), 4)]
    return journal, (delayed, early, closing), opening


def test_a_retained_task_page_reads_each_recorded_answer_once_despite_the_copy_within_its_bounds(
        copied_room, tmp_path):
    """Old B..C bounds contain every digest but the address for A lands *before* B, at position 3."""
    journal, (delayed, early, closing), _opening = copied_room
    addresses = {pos: address for address, _, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)}
    covers = {'mode': 'tasks', 'rows': [addresses[pos]['row_sha256'] for pos in (1, 2, 4)],
              'first': addresses[1], 'last': addresses[4], 'stream_span': [1, 4], 'count': 3}
    page = journal.publish_page(room_id=_ROOM, text='The task, retained across the resumed import.',
                                 covers=covers, author=shared.MIND)
    assert page.ok, page
    node, saved = page.record['id'], journal.log_path.read_bytes()
    listing = _memory_read(_context(tmp_path), node_id=node, members=True)
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    _assert_printed_sources(_context(tmp_path), listing, {_ROOM: (delayed, early, closing)})
    assert 'at position 2: a copy of a recorded row' in listing, listing
    assert set(journal.sealed_row_refs(_ROOM)) == set(map(chat_chain.source_row_id, (early, delayed, closing)))
    assert journal.log_path.read_bytes() == saved


@pytest.mark.parametrize('kind', ['page', 'telling'])
def test_new_task_coverage_by_a_second_reader_credits_each_read_row_without_its_neighbours(
        copied_room, tmp_path, kind):
    """A page and a telling by a writer other than the task's own, over rows that writer read one by one, keep
    exactly the credited answers: the delayed one is not lost to its copy, and the opening beside their bounds
    stays open. Following the readers each read-back prints returns the three answers once."""
    journal, (delayed, early, closing), opening = copied_room
    ctx = _context(tmp_path, task='reader02')
    for row in (delayed, early, closing):
        _credit(ctx, row=row)  # one row's whole result: neither its duplicate nor the opening is credited with it
    if kind == 'page':
        node = _write(ctx, 'page', text='The task, read anew.', covers={'task_ids': [_WORK]})['node_id']
        bounds = journal.get(node)['covers']
        assert (chat_chain.address_text(bounds['first']), chat_chain.address_text(bounds['last']),
                bounds['stream_span']) == (_address(delayed), _address(closing), [1, 4]), bounds
        refs = bounds['rows']
    else:
        node = _write(ctx, 'telling', text='The task, read anew.',
                      over=[{'room_id': _ROOM, 'task_ids': [_WORK]}])['node_id']
        scope = journal.get(node)['over']['scope']
        assert (scope['rooms'][_ROOM]['from'], scope['rooms'][_ROOM]['to'], scope['stream_span']) == (
            _address(delayed), _address(closing), [1, 4]), scope
        refs = journal.get(node)['over']['rooms'][_ROOM]
    assert Counter(refs) == Counter(map(chat_chain.source_row_id, (early, delayed, closing)))
    assert chat_chain.source_row_id(opening) not in journal.sealed_row_refs(_ROOM)
    saved = journal.log_path.read_bytes()
    _assert_members(ctx, node, {_ROOM: (delayed, early, closing)})
    assert journal.log_path.read_bytes() == saved


@pytest.mark.parametrize('kind', ['page', 'telling'])
def test_the_first_copys_credit_does_not_transfer_to_an_unread_copy_in_a_selected_range(copied_room, tmp_path, kind):
    journal, (delayed, early, closing), _ = copied_room
    ctx = _context(tmp_path, task='reader02')
    for row in (delayed, early, closing):
        _credit(ctx, row=row)
    # Only B,A(copy),C fall inside this physical selection; A's read was outside it.
    selection = {'from': _address(early), 'to': _address(closing)}
    args = {'covers': selection} if kind == 'page' else {'over': [selection]}
    node = _write(ctx, kind, **args)['node_id']
    assert chat_chain.source_row_id(delayed) not in journal.sealed_row_refs(_ROOM)
    _assert_members(ctx, node, {_ROOM: (early, closing)})
