"""Saved coverage keeps physical reader bounds apart from stream ordinals."""

import json
import re
from collections import Counter

import pytest

from ouroboros import chat_chain, dialogue_positions, dialogue_store, memory_coverage, memory_reading
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.tool_call_log import _ACTIVE_CALL
from ouroboros.tools import chronicle
from ouroboros.tools.chronicle import _chronicle_write, _memory_read
from ouroboros.tools.registry import ToolContext
from tests import _dialogue
from tests import _memory_inventory_shared as shared
from tests._dialogue import resume_import_behind_live_rows
from tests._memory_inventory_shared import copied as _copied
from tests._memory_inventory_shared import copied_room_fixture  # noqa: F401 (pytest fixture)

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


def _read_items(text, room, *, pending_appearances=False):
    lines = text.splitlines()
    assert len(lines) >= 2, text
    head, continuation = lines[:2]
    assert head.startswith(f'room {room}; rows'), text
    gap = 'incomplete: Rows this room shows but that were written elsewhere are still being indexed'
    assert (gap in head if pending_appearances else 'incomplete:' not in head), text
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


def _follow(ctx, room, first, last, *, pending_appearances=False):
    """Run one printed reader, record its delivered result as a work's read, and return the rows it returned."""
    token = _ACTIVE_CALL.set({'tool_call_id': first})
    try:
        text = _read_rows(ctx, room, first, last)
    finally:
        _ACTIVE_CALL.reset(token)
    memory_reading.note_view(ctx, messages=[{'role': 'tool', 'tool_call_id': first, 'content': text}])
    return [ref for ref, _words in _read_items(text, room, pending_appearances=pending_appearances)]


def _follow_all(ctx, listing, room=_ROOM):
    """Follow every reader a members listing prints, then inspect the stream positions read in ``room``."""
    opened = []
    for args in _CALL.findall(listing):
        match = _ROW_ARGS.fullmatch(args)
        assert match, listing
        opened.extend(_follow(ctx, *match.groups()))
    return opened, memory_reading.record_of(ctx)['rooms'][room]['read']


def _reader(first, last):
    return f"room_id='{_ROOM}', rows=true, from='{first}', to='{last}'"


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


def _stored(root, *rows):
    """The chronicle of a room whose ``rows`` are stored live in this order."""
    for row in rows:
        dialogue_store.append(root, 'chat', row)
    journal = ChronicleStore(root)
    journal.ensure_activated()
    return journal


def test_a_retained_task_page_reads_each_recorded_answer_once_despite_the_copy_within_its_bounds(
        copied_room, tmp_path):
    """Old B..C bounds contain every digest but the address for A lands *before* B, at position 3. The released
    page writer (615398e98) took the task's rows in stream order and kept the first copy of each there, so the
    page's A is the copy at position 2, and its readers return that one."""
    journal, (delayed, early, closing), _opening = copied_room
    addresses = {pos: address for address, _, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)}
    covers = {'mode': 'tasks', 'request': {'task_ids': [_WORK]}, 'task_ids': [_WORK],
              'rows': [addresses[pos]['row_sha256'] for pos in (1, 2, 4)],
              'first': addresses[1], 'last': addresses[4], 'stream_span': [1, 4], 'count': 3}
    page = journal.publish_page(room_id=_ROOM, text='The task, retained across the resumed import.',
                                 covers=covers, author=shared.MIND)
    assert page.ok, page
    node, saved = page.record['id'], journal.log_path.read_bytes()
    ctx = _context(tmp_path)
    listing = _memory_read(ctx, node_id=node, members=True)
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    _assert_printed_sources(_context(tmp_path), listing, {_ROOM: (delayed, early, closing)})
    assert 'at position 3: a copy of a recorded row' in listing, listing
    assert _CALL.findall(listing) == [_reader(_address(early), _address(closing))], listing
    opened, read = _follow_all(ctx, listing)
    assert opened == list(map(_address, (early, delayed, closing))), listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == [False, True, True, False, True], read
    assert set(journal.sealed_row_refs(_ROOM)) == set(map(chat_chain.source_row_id, (early, delayed, closing)))
    assert journal.log_path.read_bytes() == saved


@pytest.mark.parametrize('surface', ['members', 'node'])
def test_a_retained_conversation_page_reads_the_copy_its_writer_took_first_in_the_stream(copied_room, tmp_path,
                                                                                         surface):
    """A conversation page's writer (``_conversation_rows``) took the conversation's rows in stream order up to its
    ``to`` and kept the first copy of each there, as a task page's writer did: a page released without ``copies``
    took A's copy at position 2, never the one A's row address reads (position 3), and its readers return that one."""
    journal, (delayed, early, closing), _opening = copied_room
    addresses = {pos: address for address, _, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)}
    refs = [addresses[pos]['row_sha256'] for pos in (1, 2, 4)]
    covers = {'mode': 'conversation', 'request': {'to': _address(closing), 'conversation': True}, 'rows': refs,
              'first': addresses[1], 'last': addresses[4], 'stream_span': [1, 4], 'count': 3,
              'conversation': 'main', 'rooms': {_ROOM: refs}}
    page = journal.publish_page(room_id=_ROOM, text='The conversation, retained across the resumed import.',
                                covers=covers, author=shared.MIND)
    assert page.ok, page
    node, saved = page.record['id'], journal.log_path.read_bytes()
    ctx = _context(tmp_path)
    listing = _memory_read(ctx, node_id=node, members=True)
    if surface == 'node':  # the page's own reading names its rooms' readers the same way
        listing = _memory_read(ctx, node_id=node).partition('Rooms this page covers:\n')[2]
    else:
        assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    assert 'at position 3: a copy of a recorded row' in listing, listing
    assert 'at position 2' not in listing, listing
    assert _CALL.findall(listing) == [_reader(_address(early), _address(closing))], listing
    opened, read = _follow_all(ctx, listing)
    assert opened == list(map(_address, (early, delayed, closing))), listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == [False, True, True, False, True], read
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


# --- copies a reader names by their stream position (#5697) ------------------------------------------


def _copy(row, pos):
    """The address a reader prints for the copy of ``row`` at stream position ``pos``."""
    return f'copy:{pos}#{chat_chain.source_row_id(row)}'


def _returned(ctx, room, first, last):
    """The row addresses rows=true returns from ``first`` to ``last``, in stored order."""
    return [ref for ref, _words in _read_items(_read_rows(ctx, room, first, last), room)]


def test_a_page_that_ends_before_a_later_copy_continues_from_that_copy(copied_room, tmp_path):
    """From the early answer to the closing one the room holds the delayed answer's later copy, whose row address
    reads the first copy, stored before the early answer. A page that ends just before the later copy continues from
    its copy address, and the next page returns exactly the rows a whole read returns after it."""
    _journal, (delayed, early, closing), _opening = copied_room
    bounds = {'from': _address(early), 'to': _address(closing)}
    head, done, *lines = chronicle._read_rows(tmp_path, _ROOM, bounds, 0, 100_000).split('\n')
    assert done == f'complete: no further rows ({chronicle._ROW_ORDER})'
    assert [_ROW.match(line)[1] for line in lines] == list(map(_address, (early, delayed, closing)))
    resume = f'next: from={_copy(delayed, 2)} (same room and filters; {chronicle._ROW_ORDER})'
    limit = len(head) + len(resume) + len(lines[0]) + 2  # room for the early answer and the continuation alone
    assert chronicle._read_rows(tmp_path, _ROOM, bounds, 0, limit).split('\n') == [head, resume, lines[0]]
    _head, done, *rest = chronicle._read_rows(tmp_path, _ROOM, {**bounds, 'from': _copy(delayed, 2)}, 0,
                                              100_000).split('\n')
    assert done == f'complete: no further rows ({chronicle._ROW_ORDER})' and rest == lines[1:]


def test_a_copy_address_reads_its_own_copy_and_refuses_any_other(copied_room, tmp_path):
    """A copy address names one copy by its stream position and full digest, in its room. It returns that copy,
    never the first copy the row address reads, and refuses a short digest, a position holding another row or none,
    another room, and the same position once that copy is revised."""
    _journal, (delayed, early, closing), _opening = copied_room
    ctx, copy = _context(tmp_path), _copy(delayed, 2)
    assert _returned(ctx, _ROOM, copy, copy) == [_address(delayed)]
    assert _returned(ctx, _ROOM, _address(early), copy) == [_address(early), _address(delayed)]
    refused = {f'copy:2#{chat_chain.source_row_id(delayed)[:12]}': 'a copy address reads copy:<stream position>#',
               _copy(delayed, 1): 'does not resolve: row_mismatch', _copy(delayed, 99): 'does not resolve: row_missing'}
    for address, why in refused.items():
        text = _read_rows(ctx, _ROOM, address, _address(closing))
        assert 'TOOL_ARG_ERROR' in text and why in text, text
    text = _read_rows(_context(tmp_path, room='702'), '702', copy, copy)
    assert 'TOOL_ARG_ERROR' in text and 'does not resolve: row_not_in_room' in text, text
    dialogue_store.revise_text(tmp_path, 'chat', dialogue_positions.row_at_position(tmp_path, 2).seq, 'Revised copy.')
    text = _read_rows(ctx, _ROOM, copy, _address(closing))
    assert 'does not resolve: row_mismatch' in text and delayed['text'] not in text, text


@pytest.mark.parametrize('selection', ['tasks', 'range'])
@pytest.mark.parametrize('kind', ['page', 'telling'])
def test_rows_left_unread_have_one_reader_that_runs_forward_over_them(copied_room, tmp_path, kind, selection):
    """Only the closing answer was read. The task holds both copies of the delayed answer and leaves the first one
    open, stored before the early answer; a range from the early answer holds only the later copy, which the reader
    names by its copy address. Either way the one reader printed for what stays open returns those rows once each."""
    journal, (delayed, early, closing), _opening = copied_room
    ctx = _context(tmp_path, task='reader02')
    _credit(ctx, row=closing)
    chosen = {'task_ids': [_WORK]} if selection == 'tasks' else {'from': _address(early), 'to': _address(closing)}
    if kind == 'page':
        receipt = _write(ctx, 'page', covers=chosen)
        readers = receipt['coverage_facts']['left_open'][memory_coverage.UNREAD_LEFT]['readers']
    else:
        receipt = _write(ctx, 'telling', over=[{'room_id': _ROOM, **chosen}])
        readers = [span['reader'] for span in receipt['left'][memory_coverage.UNREAD]]
    unread = (delayed, early) if selection == 'tasks' else (early, delayed)
    ends = (_address(unread[0]), _address(early) if selection == 'tasks' else _copy(delayed, 2))
    assert readers == [f"memory_read(room_id='{_ROOM}', rows=true, from='{ends[0]}', to='{ends[1]}')"], receipt
    assert _returned(ctx, *_ROW_ARGS.search(readers[0]).groups()) == list(map(_address, unread))
    assert set(journal.sealed_row_refs(_ROOM)) == {chat_chain.source_row_id(closing)}
    _assert_members(ctx, receipt['node_id'], {_ROOM: (closing,)})


@pytest.mark.parametrize('kind', ['page', 'telling'])
def test_rows_another_record_holds_are_left_with_a_reader_that_runs_forward(copied_room, tmp_path, kind):
    """A first writer's record over the task takes the early answer and the delayed one at its first copy, and names
    that copy, its selection having held two. A second writer's telling over the whole range takes the closing answer
    and leaves the other two with their holder under one reader that returns each once, the first copy first."""
    journal, (delayed, early, closing), _opening = copied_room
    first, task = _context(tmp_path, task='reader02'), {'task_ids': [_WORK]}
    for row in (delayed, early):
        _credit(first, row=row)
    if kind == 'page':
        holder = _write(first, 'page', text='The first two answers.', covers=task)['node_id']
        named = journal.get(holder)['covers']['copies']
    else:
        holder = _write(first, 'telling', text='The first two answers.', over=[{'room_id': _ROOM, **task}])['node_id']
        named = journal.get(holder)['over']['scope']['rooms'][_ROOM]['copies']
    assert named == {chat_chain.source_row_id(delayed): 3}
    _assert_members(first, holder, {_ROOM: (delayed, early)})
    second = _context(tmp_path, task='reader03')
    _credit(second, row=closing)
    # task_ids selects only open rows when any remain. A range also names the two already held.
    receipt = _write(second, 'telling', text='The rest of the task.',
                     over=[{'room_id': _ROOM, 'from': _address(delayed), 'to': _address(closing)}])
    held = receipt['left']['held']
    assert [(span['holder'], span['count'], span['from'], span['to']) for span in held] == [
        (holder, 2, _address(delayed), _address(early))], held
    assert _returned(second, *_ROW_ARGS.search(held[0]['reader']).groups()) == [_address(delayed), _address(early)]
    assert 'copies' not in journal.get(receipt['node_id'])['over']['scope']['rooms'][_ROOM]
    _assert_members(second, receipt['node_id'], {_ROOM: (closing,)})


def test_a_row_under_two_coverage_names_keeps_the_stronger_and_a_tie_the_first_copy_by_coordinate(copied_room,
                                                                                                 tmp_path):
    """Copies under one name coalesce to the first by physical coordinate, so a group's bounds and readers run
    forward (the delayed answer stays at position 3, before the early answer); of two names the stronger keeps its
    own copy, wherever it stands."""
    entries = sorted(chat_chain.iter_room_rows(tmp_path, _ROOM), key=lambda entry: entry[2])[1:]  # positions 1..4

    def kept(*names):
        classified = [(name, _ROOM, entry) for name, entry in zip(names, entries, strict=True)]
        groups = memory_coverage._representatives(tmp_path, classified)
        return {name: [entry[2] for _room, entry in rows] for name, rows in groups.items() if rows}

    assert kept(*[memory_coverage.UNREAD] * 4) == {memory_coverage.UNREAD: [1, 3, 4]}
    for strong, weak in ((memory_coverage.RUNNING, memory_coverage.READ),
                         (memory_coverage.READ, memory_coverage.GIST),
                         (memory_coverage.GIST, memory_coverage.UNREAD)):
        # The delayed answer's two copies are the entries at positions 2 and 3.
        assert kept(weak, strong, weak, weak) == {strong: [2], weak: [1, 4]}
        assert kept(weak, weak, strong, weak) == {strong: [3], weak: [1, 4]}


def test_the_fallback_writer_names_the_copies_it_keeps_and_leaves(copied_room, tmp_path):
    """The fallback writer's covers name the copy they keep of a row their selection held twice, and the bounds of
    what they leave read forward, to the delayed answer's later copy by its copy address."""
    _journal, (delayed, early, closing), _opening = copied_room
    ctx = _context(tmp_path, task='reader02')
    for row in (delayed, closing):
        _credit(ctx, row=row)

    def bound(start):
        selection = {'from': _address(start), 'to': _address(closing)}
        entries = list(chat_chain.iter_room_rows(tmp_path, _ROOM, from_addr=selection['from'], to_addr=selection['to']))
        return memory_coverage.bound_delegated(tmp_path, memory_reading.record_of(ctx), _ROOM,
                                               {'room_id': _ROOM, 'mode': 'range', 'request': selection}, entries)

    covers, kept, left = bound(delayed)  # A, B, A', C: the delayed answer at both of its copies
    assert [entry[2] for entry in kept] == [3, 4] and covers['copies'] == {chat_chain.source_row_id(delayed): 3}
    assert left == {memory_coverage.UNREAD_LEFT: {'count': 1, 'from': _address(early), 'to': _address(early)}}
    covers, kept, left = bound(early)  # B, A', C: only the later copy, which no row address reaches
    assert [entry[2] for entry in kept] == [4] and 'copies' not in covers, covers
    assert left == {memory_coverage.UNREAD_LEFT: {'count': 2, 'from': _address(early), 'to': _copy(delayed, 2)}}


def test_a_room_search_keeps_the_range_edge_the_record_still_proves(tmp_path):
    """Two archives open with the same line, so a range page's first edge names two copies and proves neither; its
    last edge still proves where the range ends. Once the row between is revised and a copy of its old words is
    stored after the range, the search of the room ends at that edge: the row is named as not found, never read
    from the late copy."""
    from ouroboros import dialogue_import

    first, between, last = (shared.msg(f'2026-10-01T00:00:0{n}+00:00', f'Archived line {n}.', direction='out')
                            for n in (1, 2, 3))
    _dialogue.confirm_first_use(tmp_path)
    _dialogue.seed(tmp_path, archives={'chat_20261001T000000.jsonl': [first, between],
                                       'chat_20261002T000000.jsonl': [first, last]})
    dialogue_import.cutover(tmp_path)
    _dialogue.import_all(tmp_path)
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    covers = chronicle.page_covers(tmp_path, _ROOM, from_addr=_address(first), to_addr=_address(last))['covers']
    assert {'gen', 'line'} <= covers['first']['hint'].keys()
    page = journal.publish_page(room_id=_ROOM, text='Both archives, read as one range.', covers=covers,
                                author=shared.MIND)
    assert page.ok, page
    late = dialogue_store.append(tmp_path, 'chat', dict(between))
    original = next(entry.seq for entry in dialogue_store.iter_rows(tmp_path, 'chat')
                    if entry.row.get('text') == between['text'])
    dialogue_store.revise_text(tmp_path, 'chat', original, 'Revised archived line.')
    assert chat_chain.resolve_row(tmp_path, _address(between))[1]['seq'] == late.seq
    ctx = _context(tmp_path)
    listing = _memory_read(ctx, node_id=page.record['id'], members=True)
    assert f'room:{_ROOM} 3 recorded, 2 found, 1 missing' in listing, listing
    assert (f"- sealed rows of room:{_ROOM} not found in the room up to the record's last row: 1 recorded row: "
            f"{chat_chain.source_row_id(between)[:12]}") in listing, listing
    _assert_printed_sources(ctx, listing, {_ROOM: (first, last)})


def test_a_shared_line_is_credited_at_the_copy_inside_the_proven_edge_never_before_it(tmp_path):
    """An older range page kept its answer at the second archive's copy. Three archives open with one line and the
    first two repeat the answer's line, so the first edge's address reads the earlier copy, before the page; two rows
    of the last edge's slot leave the page no window. The first edge still proves the later copy: the read takes
    that one, names it by its copy address and lists no copy of the answer as left over."""
    from ouroboros import dialogue_import

    def archived(minute, text):
        return shared.msg(f'2026-10-01T00:{minute:02d}:00+00:00', text, direction='out')

    opening, answer, other, second, final, aside = (
        archived(0, 'Opening line of every archive.'), archived(1, 'An answer both early archives hold.'),
        archived(2, 'Third line of the first archive.'), archived(3, 'Answer saved in the second archive.'),
        archived(3, 'Answer saved in the third archive.'), archived(4, 'Second line of the third archive.'))
    _dialogue.confirm_first_use(tmp_path)
    _dialogue.seed(tmp_path, archives={'chat_20261001T000000.jsonl': [opening, answer, other],
                                       'chat_20261002T000000.jsonl': [opening, answer, second],
                                       'chat_20261003T000000.jsonl': [opening, aside, final]})
    dialogue_import.cutover(tmp_path)
    _dialogue.import_all(tmp_path)
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    stored = {pos: address for address, _row, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)}
    assert [chat_chain.format_address(stored[pos]) for pos in sorted(stored)] == list(map(_address, (
        opening, answer, other, opening, answer, second, opening, aside, final)))
    assert {'gen', 'line'} <= stored[4]['hint'].keys() and chat_chain.row_slot(second) == chat_chain.row_slot(final)
    assert chat_chain.stream_position_of(tmp_path, stored[4]) == 1  # the address reads the copy before the page
    covers = {'mode': 'range', 'rows': [stored[pos]['row_sha256'] for pos in (4, 5, 8)], 'first': stored[4],
              'last': stored[8], 'stream_span': [4, 8], 'count': 3}  # as an older body saved it: no copies named
    page = journal.publish_page(room_id=_ROOM, text='The answers it kept from the second archive on.', covers=covers,
                                author=shared.MIND)
    assert page.ok, page
    ctx = _context(tmp_path)
    listing = _memory_read(ctx, node_id=page.record['id'], members=True)
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    assert f"from='{_copy(answer, 4)}'" in listing, listing
    assert 'which no reader here returns' not in listing, listing
    _assert_printed_sources(ctx, listing, {_ROOM: (answer, second, final)})


# --- records a released body wrote, which name no copy (#5697) ----------------------------------------


@pytest.mark.parametrize('asked', ['range', 'range-and-task', 'task'])
def test_a_released_telling_is_read_within_the_range_its_request_proves(copied_room, tmp_path, asked):
    """A released telling (6ceeed551d5f) kept its request, and the least and greatest position of the rows it took as
    its span, naming no copy. A request of {from, to} selectors alone proves where those rows stood: the delayed
    answer is read at its copy inside that range, not at the first copy, which its span also holds. A task selector
    took its rows in stream order (``chronicle_task_coverage.task_rows``) and kept the first copy of each there, so
    the delayed answer it took, alone or after a range that holds none of it, is the copy at position 2 too."""
    journal, (delayed, early, closing), _opening = copied_room
    ranged = {'from': _address(early if asked == 'range' else closing), 'to': _address(closing)}
    request = {'range': [ranged], 'range-and-task': [ranged, {'task_ids': [_WORK]}],
               'task': [{'task_ids': [_WORK]}]}[asked]
    taken, unread = 2, 3
    saved = journal.publish_telling(
        room_id=_ROOM, text='Told over what was asked.', author=shared.MIND, request=request,
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in (early, delayed, closing)]},
        scope={'rooms': {_ROOM: {'from': _address(early), 'to': _address(closing)}}, 'stream_span': [1, 4]})
    assert saved.ok, saved
    before = journal.log_path.read_bytes()
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=saved.record['id'], members=True)
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    assert _CALL.findall(listing) == [_reader(_address(early), _address(closing))], listing
    opened, read = _follow_all(ctx, listing)
    assert Counter(opened) == Counter(map(_address, (early, delayed, closing))), listing
    assert memory_reading.inside(read, taken) and not memory_reading.inside(read, unread), read
    assert journal.log_path.read_bytes() == before


def test_a_copy_between_two_requested_ranges_is_not_a_tellings_source(copied_room, tmp_path):
    journal, (delayed, early, closing), opening = copied_room
    request = [{'from': _address(a), 'to': _address(b)} for a, b in ((opening, opening), (early, closing))]
    saved = journal.publish_telling(
        room_id=_ROOM, text='Two separate ranges.', author=shared.MIND, request=request,
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in (opening, early, delayed, closing)]},
        scope={'rooms': {_ROOM: {'from': _address(opening), 'to': _address(closing)}}, 'stream_span': [0, 4]})
    assert saved.ok, saved
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=saved.record['id'], members=True)
    opened, read = _follow_all(ctx, listing)
    assert Counter(opened) == Counter(map(_address, (opening, early, delayed, closing))), listing
    assert memory_reading.inside(read, 2) and not memory_reading.inside(read, 3), read


@pytest.mark.parametrize(('case', 'taken'), [('later-selector', 2), ('open-to', 2), ('empty-first', 2),
                                             ('task-first', 2), ('task-over-both', 2), ('range-over-both', 3),
                                             ('other-task-first', 3)])
def test_a_released_telling_takes_the_copy_its_first_selector_to_hold_one_yielded(copied_room, tmp_path, case, taken):
    """A released telling kept of each row the copy the first of its request's selectors to hold one yielded first,
    and names no copy. Its reader keeps that order: a later selector over the first copy (A..A after B..C), a later
    {to} ending before it, or an earlier selector its write recorded as empty takes nothing from the copy B..C took.
    A range yields its copies in stored order and a task selector its rows in stream order (615398e98's
    ``chronicle_task_coverage.task_rows``): over both copies, O..C first takes the one at position 3 and the task
    first the one at position 2, and a task selector over other work holds neither, so O..C after it decides."""
    journal, (delayed, early, closing), opening = copied_room
    ranged, both = ({'from': _address(first), 'to': _address(closing)} for first in (early, opening))
    nobody, work = {'room_id': _ROOM, 'task_ids': ['nobody01']}, {'task_ids': [_WORK]}
    request = {'later-selector': [ranged, {'from': _address(delayed), 'to': _address(delayed)}],
               'open-to': [ranged, {'to': _address(opening)}], 'empty-first': [nobody, ranged],
               'task-first': [work, ranged], 'task-over-both': [work, both], 'range-over-both': [both, work],
               'other-task-first': [{'task_ids': ['other01']}, both]}[case]
    whole = case in ('open-to', 'task-over-both', 'range-over-both', 'other-task-first')  # the opening told too
    told = (opening, early, delayed, closing) if whole else (early, delayed, closing)
    left = {'empty': [{'selector': json.dumps(nobody, ensure_ascii=False, sort_keys=True),
                       'why': 'no rows of task nobody01 here'}]} if case == 'empty-first' else None
    saved = journal.publish_telling(
        room_id=_ROOM, text='Told in the order asked.', author=shared.MIND, request=request, left=left,
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in told]},
        scope={'rooms': {_ROOM: {'from': _address(told[0]), 'to': _address(closing)}},
               'stream_span': [0 if whole else 1, 4]})
    assert saved.ok, saved
    before = journal.log_path.read_bytes()
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=saved.record['id'], members=True)
    assert f'room:{_ROOM} {len(told)} recorded, {len(told)} found, 0 missing' in listing, listing
    runs = ([(opening, early), (closing, closing)] if taken == 3 else
            [(opening, opening), (early, closing)] if whole else [(early, closing)])
    unread = 5 - taken  # the other copy of the delayed answer
    assert _CALL.findall(listing) == [_reader(_address(a), _address(b)) for a, b in runs], listing
    opened, read = _follow_all(ctx, listing)
    assert Counter(opened) == Counter(map(_address, told)), listing
    assert memory_reading.inside(read, taken) and not memory_reading.inside(read, unread), read
    assert journal.log_path.read_bytes() == before


@pytest.mark.parametrize(('frontier', 'legacy', 'taken', 'foreign_open'), [
    (4, False, 3, False), (4, True, 3, False), (2, True, 2, False), (5, True, 2, False), (5, True, 2, True),
], ids=['new-task-open', 'retained-task-open', 'retained-open-digest', 'retained-task-full-fallback',
        'retained-fallback-with-another-task-open'])
def test_a_task_selector_before_a_range_respects_what_was_open(copied_room, tmp_path, monkeypatch,
                                                              frontier, legacy, taken, foreign_open):
    journal, (delayed, early, closing), opening = copied_room
    assert journal.publish([], scan_state={'legacy_frontier': {'status': 'exact', 'pos': frontier}}).ok
    if legacy:
        _omit_new_copy_pins(monkeypatch)
    start, stop, end = map(_address, (opening, early, closing))
    writer = _context(tmp_path)
    if frontier == 4:
        _follow(writer, _ROOM, start, stop)  # only A3 had read credit when the range took it
        _credit(writer, row=closing)
    else:
        _credit(writer, row=opening)
        _follow(writer, _ROOM, stop, end)  # only A2 had credit; legacy still chose it by stream position
    requested = [{'task_ids': [_WORK]}, {'from': start, 'to': stop}]
    told, expected = [opening, delayed, early, closing], {0, 1, 4, taken}
    if foreign_open:
        # The room was open at 5. The selected task had no open lines, so its first selector used the full selection.
        other = _row(43, 'A different task remains open.', direction='out', task_id='other01', root_task_id='other01')
        dialogue_store.append(tmp_path, 'chat', other)
        _credit(writer, row=other)
        requested.append({'from': _address(other), 'to': _address(other)})
        told.append(other)
        expected.add(5)
    node = _write(writer, 'telling', over=requested)['node_id']
    record = journal.get(node)
    saved, end_pos = record['over'], max(expected)
    assert record['metadata']['terminal_after_pos'][_ROOM] == end_pos
    assert saved['scope']['stream_span'] == [0, end_pos]
    assert Counter(saved['rooms'][_ROOM]) == Counter(map(chat_chain.source_row_id, told))
    before = journal.log_path.read_bytes()
    listing = _memory_read(_context(tmp_path), node_id=node, members=True)
    _, reading = _follow_all(_context(tmp_path, task='reader03'), listing)
    assert {pos for pos in range(end_pos + 1) if memory_reading.inside(reading, pos)} == expected, listing
    assert f'room:{_ROOM} {len(told)} recorded, {len(told)} found, 0 missing' in listing, listing
    assert saved['scope']['rooms'][_ROOM].get('copies', {}) == ({} if legacy else {chat_chain.source_row_id(delayed): 3})
    assert journal.log_path.read_bytes() == before


@pytest.mark.parametrize('legacy', [True, False], ids=['retained', 'pinned'])
def test_task_moved_after_telling_does_not_change_another_tasks_copy(copied_room, tmp_path, monkeypatch, legacy):
    from ouroboros.projects_registry import bind_task_to_project, create_project

    journal, (delayed, early, _closing), opening = copied_room
    other = _row(43, 'Unread output later moved to a project.', direction='out', task_id='other01')
    keep = _row(44, 'An independent line staying in Main.', direction='out', task_id='kept01')
    assert journal.publish([], scan_state={'legacy_frontier': {'status': 'exact', 'pos': 5}}).ok
    for row in (other, keep):
        dialogue_store.append(tmp_path, 'chat', row)
    if legacy:
        _omit_new_copy_pins(monkeypatch)
    writer = _context(tmp_path)
    start, stop, last = map(_address, (opening, early, keep))
    _follow(writer, _ROOM, start, stop)
    _follow(writer, _ROOM, last, last)
    node = _write(writer, 'telling', over=[{'task_ids': [_WORK, 'other01']}, {'from': start, 'to': stop},
                                          {'from': last, 'to': last}])['node_id']
    record = journal.get(node)
    assert record['metadata']['terminal_after_pos'][_ROOM] == 6
    assert record['over']['scope']['stream_span'] == [0, 6]
    assert set(record['over']['rooms'][_ROOM]) == set(map(chat_chain.source_row_id, (opening, delayed, early, keep)))
    assert sum(span['count'] for span in record['over']['left']['unread']) == 1
    project = create_project(tmp_path, 'after', name='After publication')
    bind_task_to_project(tmp_path, 'other01', project['id'], origin={'absent': 'post_hoc_unresolved'})
    assert [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)] == [0, 3, 1, 2, 4, 6]
    before = journal.log_path.read_bytes()
    reader = _context(tmp_path, task='reader03')
    listing = _memory_read(reader, node_id=node, members=True)
    _, reading = _follow_all(reader, listing)
    observed = {pos for pos in range(7) if memory_reading.inside(reading, pos)}
    # The current room cannot prove the historical fallback. A saved exact pin still reads its original.
    assert observed == ({0, 1, 6} if legacy else {0, 1, 3, 6}), listing
    assert ('4 recorded, 3 found, 1 missing' if legacy else '4 recorded, 4 found, 0 missing') in listing, listing
    assert journal.log_path.read_bytes() == before


@pytest.mark.parametrize('legacy', [True, False], ids=['retained', 'pinned'])
@pytest.mark.parametrize(('kind', 'selection', 'origin'), [
    (kind, selection, origin) for kind in ('page', 'telling')
    for origin, selections in [('message', ('tasks', 'lineage', 'conversation', 'open_to')),
                               ('quiz', ('lineage', 'conversation'))] for selection in selections
] + [('telling', 'ranges', 'message'), ('telling', 'old_projection', 'message'), ('page', 'old_projection', 'message')])
def test_a_later_project_binding_does_not_substitute_a_saved_opening(tmp_path, monkeypatch, kind, legacy, selection, origin):
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import bind_task_to_project, create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, 'source-members', name='Saved source members')
    room = str(project['chat_id'])
    work = {'chat_id': int(room), 'direction': 'out', 'task_id': _WORK, 'root_task_id': _WORK}
    start, middle, end = (_row(minute, text, **work) for minute, text in (
        (1, 'Start of the task.'), (3, 'Middle of the task.'), (4, 'End of the task.')))
    opening = _row(2, 'One opening, two identical copies.', direction='in', task_id='other01')
    if origin == 'quiz':
        opening = _row(2, 'The host records an answer.', direction='system', type='quiz_answer',
                       source='owner_quiz_answer', task_id='other01', root_task_id='other01',
                       client_message_id='quiz_answer:other01:q-1', quiz={
                           'quiz_id': 'q-1', 'state': 'answered', 'options': ['Skip'], 'comment': 'Keep the outline.',
                       })
    journal = resume_import_behind_live_rows(tmp_path, monkeypatch, start, opening, [middle, dict(opening)])
    dialogue_store.append(tmp_path, 'chat', end)
    ref, text = owner_row_source(opening)
    if origin == 'quiz':
        assert text == 'Keep the outline.'
    bind_task_to_project(tmp_path, _WORK, project['id'], origin={'ref': ref, 'text': text, 'snapshot': {'projectable': True}})
    assert [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, room)] == [0, 3, 1, 4]
    writer = _context(tmp_path, room=room)
    assert _follow(writer, room, _address(start), _address(end)) == list(map(_address, (start, opening, middle, end)))
    if selection == 'old_projection':
        # The released conversation writer kept X@2 through its view projection, while the ordinary reader held X@3.
        # The fixture's durable shape matches that writer; neither copy is rebound after publication.
        rows = [chat_chain.source_row_id(row) for row in (start, middle, opening, end)]
        args = dict(room_id=room, text='An old conversation selection.', author=shared.MIND,
                    metadata={'terminal_after_pos': {room: 4}})
        request = {'to': _address(end), 'conversation': True}
        if kind == 'page':
            saved = journal.publish_page(**args, covers={'mode': 'conversation', 'room_id': room,
                'request': request, 'rows': rows, 'count': 4, 'rooms': {room: rows}, 'stream_span': [0, 4],
                'first': _address(start), 'last': _address(end)})
        else:
            saved = journal.publish_telling(**args, rooms={room: rows}, request=[dict(request, room_id=room)],
                scope={'conversations': [f'project:{room}'], 'stream_span': [0, 4],
                       'rooms': {room: {'from': _address(start), 'to': _address(end)}}})
        assert saved.ok, saved
        before = journal.log_path.read_bytes()
        reader = _context(tmp_path, task='reader03', room=room)
        listing = _memory_read(reader, node_id=saved.record['id'], members=True)
        addresses, read = _follow_all(reader, listing, room)
        assert Counter(addresses) == Counter(map(_address, (start, middle, end))), listing
        assert {pos for pos in range(5) if memory_reading.inside(read, pos)} == {0, 1, 4}, listing
        assert '4 recorded, 3 found, 1 missing' in listing and journal.log_path.read_bytes() == before
        return
    selector = {'tasks': {'task_ids': [_WORK]}, 'lineage': {'task_ids': [_WORK, 'other01']},
                'conversation': {'to': _address(end), 'conversation': True},
                'open_to': {'to': _address(end)}}.get(selection)
    if selection == 'ranges':
        args = {'over': [{'room_id': room, 'from': _address(row), 'to': _address(end)} for row in (middle, start)]}
    else:
        args = {'covers': selector} if kind == 'page' else {'over': [dict(selector, room_id=room)]}
    with monkeypatch.context() as retained:
        if legacy:
            retained.setattr(memory_coverage, 'copy_hints', lambda *_args, **_kwargs: {})
        node = _write(writer, kind, room_id=room, **args)['node_id']
    record = journal.get(node)
    stored = record['covers'] if kind == 'page' else record['over']['scope']['rooms'][room]
    original = {0, 1, 3, 4}
    bind_task_to_project(tmp_path, 'other01', project['id'], origin={'absent': 'post_hoc_unresolved'})
    assert [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, room)] == [0, 3, 1, 2, 4]
    before = journal.log_path.read_bytes()
    reader = _context(tmp_path, task='reader03', room=room)
    listing = _memory_read(reader, node_id=node, members=True)
    for printed in _CALL.findall(listing):
        match = _ROW_ARGS.fullmatch(printed)
        assert match and match[1] == room, listing
        _follow(reader, *match.groups())
    read = memory_reading.record_of(reader)['rooms'][room]['read']
    # Both bindings now make the copies plausible, including in a plain range. Neither the room's old membership
    # nor an interior occurrence can be inferred from that range's unchanged endpoints.
    missing = legacy
    assert {pos for pos in range(5) if memory_reading.inside(read, pos)} == (original - {3} if missing else original), listing
    assert ('4 recorded, 3 found, 1 missing' if missing else '4 recorded, 4 found, 0 missing') in listing, listing
    assert stored.get('copies', {}) == ({} if legacy else {chat_chain.source_row_id(opening): 3})
    assert journal.log_path.read_bytes() == before


@pytest.mark.parametrize(('selector', 'ingress', 'legacy'), [
    ('tasks', 'native', True), ('conversation', 'native', True),
    ('conversation', 'stamped-telegram-reply', True), ('conversation', 'stamped-telegram-reply', False),
    ('range', 'stamped-telegram-reply', True), ('range', 'work-notice', True),
    ('page-range', 'work-notice', True),
])
def test_retained_project_input_keeps_the_provable_first_stream_copy(tmp_path, monkeypatch, selector, ingress, legacy):
    from ouroboros import room_appearances
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import bind_task_to_project, create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, 'native-coverage', name='Native coverage')
    chat = project['chat_id']
    room = str(chat)
    start, middle, end = (_row(minute, text, chat_id=chat, direction='out', task_id=_WORK) for minute, text in (
        (1, 'Start.'), (3, 'Middle.'), (4, 'End.')))
    if ingress == 'native':
        owner = _row(2, 'Native owner line stored twice.', chat_id=chat, direction='in')
        journal = resume_import_behind_live_rows(tmp_path, monkeypatch, start, owner, [middle, dict(owner)])
        ref, text = owner_row_source(owner)
        bind_task_to_project(tmp_path, _WORK, project['id'], origin={'ref': ref, 'text': text, 'snapshot': {'projectable': True}})
    else:
        if ingress == 'work-notice':
            from ouroboros.task_results import write_task_result

            write_task_result(tmp_path, _WORK, 'running', chat_id=chat, title='Project work')
            owner = _row(2, 'The Project work sent a notice to Main.', chat_id=1, direction='out',
                         type='main_notice', task_id=_WORK)
        else:
            owner = _row(2, 'Exact Telegram Reply.', chat_id=777, direction='in', source='skill:telegram',
                         client_message_id='tg:888:777:42', transport={
                             'kind': 'telegram', 'conversation_id': '777', 'bot_id': '888', 'owner_message_id': 42,
                         }, reply_to={'address': _address(start), 'chat_id': chat, 'task_id': _WORK,
                                      'target_home': 'work', 'telegram_room_chat_id': chat})
        append = dialogue_store.append

        def append_with_ingress(root, stream, row, **kw):
            if stream == 'chat' and row == owner:
                appearances, shown = room_appearances.write_facts(root, row)
                assert f'room:{chat}' in appearances and chat in shown
                kw.update(appearances=appearances, shown_in=shown)
            return append(root, stream, row, **kw)

        with monkeypatch.context() as accepted:
            accepted.setattr(dialogue_store, 'append', append_with_ingress)
            if selector.endswith('range'):
                from ouroboros import dialogue_import

                import_keys = dialogue_import.import_keys
                accepted.setattr(dialogue_import, 'import_keys', lambda root, lines: (
                    None if any(line.row == owner for line in lines) else import_keys(root, lines)))
            fresh = [dict(owner), middle] if selector.endswith('range') else [middle, dict(owner)]
            journal = resume_import_behind_live_rows(tmp_path, monkeypatch, start, owner, fresh)
    dialogue_store.append(tmp_path, 'chat', end)
    if ingress != 'native' and not selector.endswith('range'):
        room_appearances.run(tmp_path, lambda: False)
    gaps = set()
    visible = [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, room, gaps=gaps)]
    writer = _context(tmp_path, room=room)
    if selector.endswith('range'):
        # The room rule names the Project for either copy. Only the live copy has been indexed at publication.
        assert visible == [0, 1, 2, 4] and room_appearances.APPEARANCES_DERIVING in gaps, (visible, gaps)
        _follow(writer, room, _address(start), _address(end), pending_appearances=True)
        bounds = {'from': _address(start), 'to': _address(end)}
        with monkeypatch.context() as retained:
            if selector == 'page-range':
                retained.setattr(memory_coverage, 'copy_hints', lambda *_args, **_kwargs: {})
                node = _write(writer, 'page', room_id=room, covers=bounds)['node_id']
                assert chat_chain.source_row_id(owner) in journal.get(node)['covers']['rows']
            else:
                _omit_new_copy_pins(retained)
                node = _write(writer, 'telling', over=[{'room_id': room, **bounds}])['node_id']
                assert journal.get(node)['over']['rooms'][room] == [chat_chain.source_row_id(row)
                                                                   for row in (start, owner, middle, end)]
        room_appearances.run(tmp_path, lambda: False)
        assert [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, room)] == [0, 3, 1, 2, 4]
    else:
        assert visible == [0, 3, 1, 2, 4] and not gaps
        _follow(writer, room, _address(start), _address(start))
        _follow(writer, room, _address(middle), _address(end))
        covers = {'task_ids': [_WORK]} if selector == 'tasks' else {'to': _address(end), 'conversation': True}
        with monkeypatch.context() as retained:
            if legacy:
                retained.setattr(memory_coverage, 'copy_hints', lambda *_args, **_kwargs: {})
            node = _write(writer, 'page', room_id=room, covers=covers)['node_id']
        pins = journal.get(node)['covers'].get('copies', {})
        assert pins.get(chat_chain.source_row_id(owner)) == (None if legacy else 2)
    before = journal.log_path.read_bytes()
    reader = _context(tmp_path, task='reader03', room=room)
    listing = _memory_read(reader, node_id=node, members=True)
    opened, read = _follow_all(reader, listing, room)
    # The old conversation-page writer projected both copies of the fixed Telegram Reply and took the
    # least ordinal. A pre-index range page could have read either; its unordered endpoints prove neither.
    missing = selector == 'page-range'
    expected = (start, middle, end) if missing else (start, middle, owner, end)
    expected_positions = {0, 1, 2, 4}
    if missing:
        expected_positions.remove(1 if ingress == 'work-notice' else 2)
    assert Counter(opened) == Counter(map(_address, expected)), listing
    assert {pos for pos in range(5) if memory_reading.inside(read, pos)} == expected_positions, listing
    assert ('4 recorded, 3 found, 1 missing' if missing else '4 recorded, 4 found, 0 missing') in listing, listing
    assert journal.log_path.read_bytes() == before


def test_a_retained_task_telling_can_fall_back_to_rows_below_the_frontier(copied_room, tmp_path, monkeypatch):
    journal, (delayed, early, closing), _ = copied_room
    assert journal.publish([], scan_state={'legacy_frontier': {'status': 'exact', 'pos': 5}}).ok
    _omit_new_copy_pins(monkeypatch)
    writer = _context(tmp_path)
    _follow(writer, _ROOM, _address(early), _address(closing))
    node = _write(writer, 'telling', over=[{'task_ids': [_WORK]}])['node_id']
    listing = _memory_read(_context(tmp_path), node_id=node, members=True)
    opened, reading = _follow_all(_context(tmp_path, task='reader03'), listing)
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    assert Counter(opened) == Counter(map(_address, (delayed, early, closing))), listing
    assert {pos for pos in range(5) if memory_reading.inside(reading, pos)} == {1, 2, 4}, listing


@pytest.mark.parametrize('bound', [False, True], ids=['range-first-copy', 'task-second-copy'])
def test_owner_words_no_task_names_are_read_at_the_copy_the_range_held(tmp_path, monkeypatch, bound):
    """A mixed telling remembers the copy it took: the range's first copy (3), or the task's other copy (2)
    when bound owner words were actually read there. Following the printed reader credits only that occurrence."""
    from tests._bindings import _owner_ref

    owner = _row(2, 'Owner words delivered twice.')
    journal, (_, early, closing), opening = _copied(tmp_path, monkeypatch, owner,
                                                   opening_ref=_owner_ref(owner) if bound else None)
    ctx = _context(tmp_path)
    if bound:
        _follow(ctx, _ROOM, _address(opening), _address(opening))
        _follow(ctx, _ROOM, _address(early), _address(closing))
    else:
        _follow(ctx, _ROOM, _address(opening), _address(closing))
    over = [{'room_id': _ROOM, 'task_ids': [_WORK]}, {'room_id': _ROOM, 'to': _address(early)}]
    node = _write(ctx, 'telling', text='The task and its opening.', over=over)['node_id']
    assert journal.get(node)['over']['scope']['rooms'][_ROOM]['copies'] == {chat_chain.source_row_id(owner): 2 if bound else 3}
    follower = _context(tmp_path, task='reader03')
    listing = _memory_read(follower, node_id=node, members=True)
    assert f'room:{_ROOM} 4 recorded, 4 found, 0 missing' in listing, listing
    opened, read = _follow_all(follower, listing)
    assert Counter(opened) == Counter(map(_address, (opening, owner, early, closing))), listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == [True, True, bound, not bound, True], read


def test_a_single_selector_pins_the_owner_words_it_took(tmp_path, monkeypatch):
    journal, (owner, early, closing), opening = _copied(tmp_path, monkeypatch, _row(2, 'Owner words delivered twice.'))
    ctx = _context(tmp_path)
    _follow(ctx, _ROOM, _address(opening), _address(closing))
    node = _write(ctx, 'telling', text='Up to the early answer.', over=[{'room_id': _ROOM, 'to': _address(early)}])['node_id']
    assert journal.get(node)['over']['scope']['rooms'][_ROOM]['copies'] == {chat_chain.source_row_id(owner): 3}
    follower = _context(tmp_path, task='reader03')
    listing = _memory_read(follower, node_id=node, members=True)
    opened, read = _follow_all(follower, listing)
    assert Counter(opened) == Counter(map(_address, (opening, owner, early))), listing
    assert {pos for pos in range(5) if memory_reading.inside(read, pos)} == {0, 1, 3}, listing


@pytest.mark.parametrize('case', ['ambiguous', 'sole', 'same'])
def test_a_released_telling_over_owner_words_and_a_task_reads_the_copy_it_can_prove(tmp_path, monkeypatch, case):
    """A released telling kept no binding of owner words to the task. Over [task, {to: early}] the write read position 2
    where a binding tied them to the task and position 3 where none did: the record cannot say, so the row is not found
    and neither copy is read. Over the task alone, or with a range holding only position 2, one copy is possible: the
    one at position 2 is read."""
    journal, (owner, early, closing), opening = _copied(tmp_path, monkeypatch, _row(2, 'Owner words delivered twice.'))
    work, ambiguous = {'room_id': _ROOM, 'task_ids': [_WORK]}, case == 'ambiguous'
    request = {'ambiguous': [work, {'room_id': _ROOM, 'to': _address(early)}], 'sole': [work],
               'same': [work, {'room_id': _ROOM, 'from': _address(early), 'to': _address(closing)}]}[case]
    told = (opening, owner, early, closing) if ambiguous else (early, owner, closing)
    saved = journal.publish_telling(
        room_id=_ROOM, text='Told over owner words.', author=shared.MIND, request=request,
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in told]},
        scope={'rooms': {_ROOM: {'from': _address(told[0]), 'to': _address(closing)}},
               'stream_span': [0 if ambiguous else 1, 4]})
    assert saved.ok, saved
    before = journal.log_path.read_bytes()
    follower = _context(tmp_path, task='reader03')
    listing = _memory_read(follower, node_id=saved.record['id'], members=True)
    found = len(told) - ambiguous
    assert f'room:{_ROOM} {len(told)} recorded, {found} found, {int(ambiguous)} missing' in listing, listing
    opened, read = _follow_all(follower, listing)
    assert Counter(opened) == Counter(map(_address, (told if not ambiguous else (opening, early, closing)))), listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == (
        [True, True, False, False, True] if ambiguous else [False, True, True, False, True]), read
    assert journal.log_path.read_bytes() == before


@pytest.mark.parametrize(('kind', 'selection'), [('telling', 'range'), ('page', 'range'), ('telling', 'to'),
                                                  ('page', 'to'), ('telling', 'up-to'), ('page', 'conversation')])
def test_a_revised_copy_is_missing_never_read_at_a_copy_its_selector_did_not_hold(copied_room, tmp_path, kind,
                                                                                  selection):
    """A selector over the delayed answer's first copy (position 3) alone, from it to the early answer or up to it,
    names no copy. Once that copy is revised, the delayed answer's address reads its later copy, past the early answer,
    where the selector never held it: the row is not found, and no reader returns that copy."""
    journal, (delayed, early, _closing), opening = copied_room
    ctx = _context(tmp_path, task='reader02')
    _follow(ctx, _ROOM, _address(opening), _address(early))  # the opening, the first copy and the early answer
    first, last = {'range': (delayed, early), 'up-to': (opening, delayed)}.get(selection, (None, delayed))
    chosen = {'to': _address(last), **({'from': _address(first)} if first else {}),
              **({'conversation': True} if selection == 'conversation' else {})}
    node = _write(ctx, kind, **({'covers': chosen} if kind == 'page' else {'over': [chosen]}))['node_id']
    kept = early if selection == 'range' else opening
    _assert_members(_context(tmp_path, task='reader03'), node, {_ROOM: (delayed, kept)})
    dialogue_store.revise_text(tmp_path, 'chat', dialogue_positions.row_at_position(tmp_path, 3).seq, 'Revised.')
    follower = _context(tmp_path, task='reader04')
    listing = _memory_read(follower, node_id=node, members=True)
    assert f'room:{_ROOM} 2 recorded, 1 found, 1 missing' in listing, listing
    opened, read = _follow_all(follower, listing)
    assert opened == [_address(kept)], listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == [pos == (1 if kept is early else 0)
                                                                      for pos in range(5)], read


@pytest.mark.parametrize('home', ['writer', 'project'])
@pytest.mark.parametrize('named', [False, True], ids=['own-room', 'named-room'])
def test_a_selector_naming_no_room_holds_rows_of_its_writers_room_alone(tmp_path, home, named):
    """A Project holds an answer twice (positions 0 and 2) around Main's own rows. A writer in Main tells Main's two
    rows by a range naming no room, then the Project's answer and closing by ranges naming it. The range naming no
    room read its writer's room, Main, whichever room the telling is kept in: in the Project the answer is its first
    copy, never the later one that lies between Main's rows; naming Main is the control."""
    rows = [_row(1, 'Project answer.', chat_id=501, direction='out'), _row(2, 'Main question.'),
            _row(1, 'Project answer.', chat_id=501, direction='out'), _row(3, 'Main reply.', direction='out'),
            _row(4, 'Project closing.', chat_id=501, direction='out')]
    _stored(tmp_path, *rows)
    ctx = _context(tmp_path)
    answer, question, _copy_row, reply, closing = rows
    for row in (answer, question, reply, closing):
        _credit(ctx, row=row)
    main = {'from': _address(question), 'to': _address(reply), **({'room_id': _ROOM} if named else {})}
    over = [main, *({'room_id': '501', 'from': _address(row), 'to': _address(row)} for row in (answer, closing))]
    node = _write(ctx, 'telling', over=over, **({'room_id': '501'} if home == 'project' else {}))['node_id']
    listing = _memory_read(ctx, node_id=node, members=True)
    returned = {(room, pos) for room, first, last in _ROW_ARGS.findall(listing)
                for _a, _r, pos in chat_chain.iter_room_rows(tmp_path, room, from_addr=first, to_addr=last)}
    assert returned == {('501', 0), (_ROOM, 1), (_ROOM, 3), ('501', 4)}, listing


_AUTHORS = {'own': _ROOM, 'unknown': None, 'place': _ROOM, 'foreign': '501'}  # the writer's signed room, if any


def _author(who):
    """``knowledge.focus_signature`` of a writer in Main, a writer whose room was not recorded, a place's Presence (its
    room is the place's, not signed) and a writer in another room."""
    focus = {**shared.MIND['focus'], **({'room_id': _AUTHORS[who]} if _AUTHORS[who] else {}),
             **({'place_id': 'place01'} if who == 'place' else {})}
    return {**shared.MIND, 'focus': focus}


@pytest.mark.parametrize('who', list(_AUTHORS))
def test_a_selector_naming_no_room_yields_a_copy_only_where_its_writers_room_may_be_this_one(copied_room, tmp_path, who):
    """B..C naming no room, then O..C in Main: B..C read its writer's room. A writer in Main took the copy at position 2
    there, one in another room left the choice to O..C (position 3). A writer whose room is unknown may have taken either:
    O..C holding position 3 surely does not decide, so the row is not found and neither copy is read."""
    journal, (delayed, early, closing), opening = copied_room
    told = (opening, early, delayed, closing)
    saved = journal.publish_telling(
        room_id=_ROOM, text='From the early answer, then the whole.', author=_author(who),
        request=[{'from': _address(early), 'to': _address(closing)},
                 {'room_id': _ROOM, 'from': _address(opening), 'to': _address(closing)}],
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in told]},
        scope={'rooms': {_ROOM: {'from': _address(opening), 'to': _address(closing)}}, 'stream_span': [0, 4]})
    assert saved.ok, saved
    before = journal.log_path.read_bytes()
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=saved.record['id'], members=True)
    sure = who in ('own', 'foreign')
    assert f'room:{_ROOM} 4 recorded, {3 + sure} found, {int(not sure)} missing' in listing, listing
    opened, read = _follow_all(ctx, listing)
    assert Counter(opened) == Counter(map(_address, told if sure else (opening, early, closing))), listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == [True, True, who == 'own', who == 'foreign', True], read
    assert journal.log_path.read_bytes() == before


def _place_row(conversation, thread, minute, text):
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    transport = dict(provider='github', account_id='me', conversation_id=conversation, thread_id=thread,
                     actor={'platform_actor_id': 'u7'})
    room = presence_chat_id(conversation_key('github', 'me', conversation, thread))
    return _row(minute, text, chat_id=room, source='presence:github', transport=transport)


def _omit_new_copy_pins(monkeypatch):
    publish = ChronicleStore.publish_telling

    def without_pins(self, **kwargs):
        for bounds in kwargs['scope'].get('rooms', {}).values():
            bounds.pop('copies', None)
        return publish(self, **kwargs)

    monkeypatch.setattr(ChronicleStore, 'publish_telling', without_pins)


@pytest.mark.parametrize('legacy', [False, True], ids=['pinned', 'retained'])
def test_a_derived_main_appearance_does_not_replace_a_told_copy(tmp_path, monkeypatch, legacy):
    from ouroboros import room_appearances
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, 'alpha')['chat_id']
    first, middle, last = (_row(n, f'Main remark {n}.') for n in (1, 3, 5))
    bridge = _row(2, 'Answer originally shown once in Main.', chat_id=project, direction='out',
                  logical_room_chat_id=1, source='skill:telegram',
                  transport={'kind': 'telegram', 'conversation_id': str(project), 'bot_id': '123'})
    for row in (first, bridge, middle):
        dialogue_store.append(tmp_path, 'chat', row, appearances=None)
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    assert room_appearances.run(tmp_path, lambda: False)['state'] == 'done'
    writer = _context(tmp_path, task=_WORK)
    for row in (first, bridge, middle):
        ref = _address(row)
        assert _follow(writer, _ROOM, ref, ref) == [ref]
    dialogue_store.append(tmp_path, 'chat', dict(bridge), appearances=None)
    dialogue_store.append(tmp_path, 'chat', last)
    _credit(writer, row=last)
    assert [pos for _a, _row, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)] == [0, 1, 2, 4]
    if legacy:
        _omit_new_copy_pins(monkeypatch)
    node = _write(writer, 'telling', over=[{'from': _address(middle), 'to': _address(last)},
                                         {'from': _address(first), 'to': _address(middle)}])['node_id']
    before = journal.log_path.read_bytes()
    assert room_appearances.run(tmp_path, lambda: False)['state'] == 'done'
    assert [pos for _a, _row, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)] == [0, 1, 2, 3, 4]
    reader = _context(tmp_path)
    listing = _memory_read(reader, node_id=node, members=True)
    addresses, positions = _follow_all(reader, listing)
    # The old writer's room list is in stream order, placing the answer before the unique middle row.
    assert journal.get(node)['over']['rooms'][_ROOM] == list(map(chat_chain.source_row_id, (first, bridge, middle, last)))
    assert addresses == list(map(_address, (first, bridge, middle, last))), listing
    assert {pos for pos in range(5) if memory_reading.inside(positions, pos)} == {0, 1, 2, 4}, listing
    assert 'room:1 4 recorded, 4 found, 0 missing' in listing, listing
    assert journal.log_path.read_bytes() == before


@pytest.mark.parametrize(('kind', 'selector', 'case'), [
    ('page', 'range', 'legacy'), ('page', 'open_to', 'legacy'), ('telling', 'range', 'legacy'),
    ('telling', 'open_to', 'legacy'), ('page', 'range', 'different-text'),
    ('page', 'open_to', 'new'), ('telling', 'range', 'new'),
])
def test_a_later_indexed_earlier_copy_does_not_replace_a_range_member(tmp_path, monkeypatch, kind, selector, case):
    from ouroboros import room_appearances
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, 'alpha')['chat_id']
    first, middle, last = (_row(n, f'Main remark {n}.') for n in (1, 3, 4))
    bridge = _row(2, 'The answer originally shown in Main.', chat_id=project, direction='out',
                  logical_room_chat_id=1, source='skill:telegram',
                  transport={'kind': 'telegram', 'conversation_id': str(project), 'bot_id': '123'})
    dialogue_store.append(tmp_path, 'chat', first)
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    other = dict(bridge, text='Different answer with the same stamp.') if case == 'different-text' else dict(bridge)
    dialogue_store.append(tmp_path, 'chat', other, appearances=None)
    dialogue_store.append(tmp_path, 'chat', bridge, appearances=['room:1'])
    for row in (middle, last):
        dialogue_store.append(tmp_path, 'chat', row)
    assert [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)] == [0, 2, 3, 4]
    writer = _context(tmp_path, task=_WORK)
    pin = f"copy:2#{chat_chain.source_row_id(bridge)}"
    assert _follow(writer, _ROOM, pin, pin, pending_appearances=True) == [_address(bridge)]
    for row in (first, middle, last):
        _credit(writer, row=row)
    bounds = {'to': _address(last), **({'from': _address(first)} if selector == 'range' else {})}
    if case != 'new':
        monkeypatch.setattr(memory_coverage, 'copy_hints', lambda *_args, **_kwargs: {})
    args = {'covers': bounds} if kind == 'page' else {'over': [bounds]}
    node = _write(writer, kind, room_id=_ROOM, **args)['node_id']
    before = journal.log_path.read_bytes()
    assert room_appearances.run(tmp_path, lambda: False)['state'] == 'done'
    assert [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)] == [0, 1, 2, 3, 4]
    reader = _context(tmp_path, task='reader03')
    listing = _memory_read(reader, node_id=node, members=True)
    _, read = _follow_all(reader, listing)
    expected = {0, 3, 4} if case == 'legacy' else {0, 2, 3, 4}
    assert {p for p in range(5) if memory_reading.inside(read, p)} == expected, listing
    assert f'4 recorded, {len(expected)} found, {4 - len(expected)} missing' in listing, listing
    assert journal.log_path.read_bytes() == before


@pytest.mark.parametrize('case', ['new', 'legacy', 'legacy-revised'])
@pytest.mark.parametrize('related', [True, False], ids=['one-conversation', 'two-conversations'])
def test_a_place_telling_distinguishes_a_room_range_from_a_conversation(tmp_path, monkeypatch, case, related):
    legacy = case.startswith('legacy')
    conversation = 'repo.1' if related else 'repo.2'
    opening, start, end = (_place_row('repo.1', 'a', minute, text) for minute, text in (
        (1, 'Opening in A.'), (4, 'Start of the room range.'), (6, 'End of the room range.')))
    first = _place_row(conversation, 'b', 2, 'One message with two stored occurrences.')
    closing = _place_row(conversation, 'b', 7, 'Separate closing.')
    anchor = first if related else _place_row(conversation, 'q', 3, 'Bound of the other conversation.')
    rows = [opening, first, *([] if related else [anchor]), start, dict(first), end, closing]
    store = _stored(tmp_path, *rows)
    a, b = str(opening['chat_id']), str(first['chat_id'])
    # The assigned Place label can name a room other than the writer's actual room.
    writer = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=_WORK, current_chat_id=int(a),
                         task_metadata={'focus': {'place_id': 'place01', 'room_chat_id': b}})
    over = [{'from': _address(start), 'to': _address(end)}, {'to': _address(anchor), 'conversation': True},
            {'room_id': b, 'from': _address(closing), 'to': _address(closing)}]
    if not related:
        over[1]['room_id'] = str(anchor['chat_id'])
        over.append({'from': _address(opening), 'to': _address(opening)})
    for pos, message in enumerate(rows):
        if pos != len(rows) - 3:
            _credit(writer, row=message)
    if legacy:
        from ouroboros.tools.chronicle_telling import write_telling

        _omit_new_copy_pins(monkeypatch)
        saved = json.loads(write_telling(writer, tmp_path, store, _author('place'),
                                         {'text': 'A retained Place telling.', 'room_id': a, 'over': over}))
        assert saved['ok'], saved
    else:
        saved = _write(writer, 'telling', room_id=a, over=over)
    record = store.get(saved['node_id'])
    assert record['over']['scope']['stream_span'] == [0, len(rows) - 1], record['over']
    if case == 'legacy-revised':
        dialogue_store.revise_text(tmp_path, 'chat', dialogue_positions.row_at_position(tmp_path, 1).seq,
                                   'The first occurrence was edited after the telling.')
    before = store.log_path.read_bytes()
    reader = _context(tmp_path, task='reader03', room=b)
    listing = _memory_read(reader, node_id=saved['node_id'], members=True)
    assert f'room:{b} 2 recorded, {1 if legacy else 2} found, {int(legacy)} missing' in listing, listing
    read_positions = {pos for room, first_addr, last_addr in _ROW_ARGS.findall(listing)
                      for _a, _row, pos in chat_chain.iter_room_rows(tmp_path, room, from_addr=first_addr, to_addr=last_addr)}
    assert read_positions == set(range(len(rows))) - ({len(rows) - 3, 1} if legacy else {len(rows) - 3}), listing
    copies = record['over']['scope']['rooms'][b].get('copies', {})
    assert copies == ({} if legacy else {chat_chain.source_row_id(first): 1})
    assert store.log_path.read_bytes() == before


@pytest.mark.parametrize('case', ['new', 'legacy', 'one-room'])
def test_plain_place_ranges_keep_the_first_copy_the_writer_took(tmp_path, monkeypatch, case):
    a0, b0, x, a1, a2, b3 = (_place_row('repo.1', thread, minute, text) for thread, minute, text in (
        ('a', 1, 'Opening in A.'), ('b', 2, 'Opening in B.'), ('b', 3, 'Stored twice.'),
        ('a', 4, 'First in A.'), ('a', 6, 'Last in A.'), ('b', 7, 'Closing in B.')))
    store = _stored(tmp_path, a0, b0, x, a1, dict(x), a2, b3)
    a, b = str(a0['chat_id']), str(b0['chat_id'])
    home = b if case == 'one-room' else a
    writer = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=_WORK, current_chat_id=int(home),
                         task_metadata={'focus': {'place_id': 'place01', 'room_chat_id': b}})
    over = [{'room_id': b, 'from': _address(b0), 'to': _address(x)},
            {'room_id': b, 'from': _address(b3), 'to': _address(b3)}]
    if case != 'one-room':
        over.insert(0, {'from': _address(a1), 'to': _address(a2)})
        for row in (a1, a2):
            _credit(writer, row=row)
    for row in (b0, x, b3):
        _credit(writer, row=row)
    if case == 'legacy':
        _omit_new_copy_pins(monkeypatch)
    node = _write(writer, 'telling', room_id=home, over=over)['node_id']
    saved = store.get(node)['over']
    sha = chat_chain.source_row_id
    assert saved['request'] == over
    assert saved['rooms'][b] == [sha(b0), sha(x), sha(b3)]
    before = store.log_path.read_bytes()
    reader = _context(tmp_path, task='reader03', room=b)
    listing = _memory_read(reader, node_id=node, members=True)
    for room, first, last in _ROW_ARGS.findall(listing):
        _follow(reader, room, first, last)
    read = memory_reading.record_of(reader)['rooms'][b]['read']
    missing = int(case == 'legacy')
    assert {pos for pos in range(7) if memory_reading.inside(read, pos)} == ({1, 6} if missing else {1, 2, 6}), listing
    assert f'room:{b} 3 recorded, {3 - missing} found, {missing} missing' in listing, listing
    assert saved['scope']['rooms'][b].get('copies', {}) == ({} if case == 'legacy' else {sha(x): 2})
    assert store.log_path.read_bytes() == before


@pytest.mark.parametrize('case', ['retained-conversation', 'retained-range', 'new-open-to'])
def test_conversation_sources_do_not_take_a_copy_before_the_legacy_frontier(tmp_path, monkeypatch, case):
    opening, repeated, closing = (_row(minute, text) for minute, text in (
        (1, 'Before the frontier.'), (2, 'Both sides of the frontier.'), (3, 'After the frontier.')))
    journal = _stored(tmp_path, opening, repeated, dict(repeated), closing)
    assert journal.publish([], scan_state={'legacy_frontier': {'status': 'exact', 'pos': 2}}).ok
    writer = _context(tmp_path, task=_WORK)
    addr0, addr3 = _address(opening), _address(closing)
    _follow(writer, _ROOM, addr0, addr3)  # both copies are readable; the selector must decide
    chosen = {'room_id': _ROOM, 'to': addr3}
    if case == 'retained-conversation':
        chosen['conversation'] = True
    elif case == 'retained-range':
        chosen['from'] = addr0
    if case.startswith('retained'):
        _omit_new_copy_pins(monkeypatch)
    node = _write(writer, 'telling', over=[chosen, {'room_id': _ROOM, 'from': addr0, 'to': addr0}])['node_id']
    record = journal.get(node)
    saved = record['over']
    assert saved['scope']['stream_span'] == [0, 3]  # the legacy span alone cannot distinguish the copies
    assert saved['request'][0] == chosen
    before = journal.log_path.read_bytes()
    follower = _context(tmp_path, task='reader03')
    listing = _memory_read(follower, node_id=node, members=True)
    _, read = _follow_all(follower, listing)
    assert {pos for pos in range(4) if memory_reading.inside(read, pos)} == (
        {0, 1, 3} if case == 'retained-range' else {0, 2, 3}), listing
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    assert journal.log_path.read_bytes() == before


@pytest.mark.parametrize('who', ['own', 'unknown', 'foreign'])
def test_a_task_selector_of_another_room_binds_no_owner_words_here(tmp_path, monkeypatch, who):
    """Owner words stored twice (positions 3 and 2), told by a task selector naming no room, then {to: early} in Main.
    Read in Main, the task selector may have held either copy (``_holds`` cannot say), so {to} cannot decide; written in
    another room, it read none of Main's rows, and {to} alone took position 3. A closing range pins the span's end
    past both copies, so the reader must reconstruct the choice rather than trusting a recorded endpoint."""
    journal, (owner, early, closing), opening = _copied(tmp_path, monkeypatch, _row(2, 'Owner words delivered twice.'))
    told = (opening, owner, early, closing)
    saved = journal.publish_telling(
        room_id=_ROOM, text='The task, then up to the early answer.', author=_author(who),
        request=[{'task_ids': [_WORK]}, {'room_id': _ROOM, 'to': _address(early)},
                 {'room_id': _ROOM, 'from': _address(closing), 'to': _address(closing)}],
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in told]},
        scope={'rooms': {_ROOM: {'from': _address(opening), 'to': _address(closing)}}, 'stream_span': [0, 4]})
    assert saved.ok, saved
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=saved.record['id'], members=True)
    sure = who == 'foreign'
    assert f'room:{_ROOM} 4 recorded, {3 + sure} found, {int(not sure)} missing' in listing, listing
    opened, read = _follow_all(ctx, listing)
    assert Counter(opened) == Counter(map(_address, told if sure else (opening, early, closing))), listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == [True, True, False, sure, True], read


@pytest.mark.parametrize('home', ['writer', 'project'])
@pytest.mark.parametrize('foreign_project', [False, True], ids=['main', 'other-project'])
def test_a_foreign_conversation_holds_no_copy_of_another_rooms_row(tmp_path, monkeypatch, home, foreign_project):
    """A resumed import stores a Project's answer at position 4 before its copy at position 2. The writer takes an
    independent conversation, then includes the Project from its opening to its early answer and its closing. The
    foreign conversation holds neither copy. The Project range took the first one in physical order (position 4)."""
    from ouroboros.projects_registry import create_project

    room = str(create_project(tmp_path, 'Outside Main')['chat_id'])
    work = {'chat_id': int(room), 'direction': 'out'}
    opening, answer, early, closing = (_row(minute, text, **work) for minute, text in (
        (1, 'Project opening.'), (2, 'Project answer.'), (3, 'Project early answer.'), (4, 'Project closing.')))
    resume_import_behind_live_rows(tmp_path, monkeypatch, opening, answer, [early, dict(answer), closing])
    other = str(create_project(tmp_path, 'Independent conversation')['chat_id']) if foreign_project else _ROOM
    question = _row(5, 'Another conversation’s question.', chat_id=int(other))
    dialogue_store.append(tmp_path, 'chat', question)
    observed = [pos for _address_row, _row_data, pos in chat_chain.iter_room_rows(tmp_path, room)]
    assert observed == [0, 4, 1, 2, 3], observed
    ctx = _context(tmp_path)
    for row in (opening, answer, early, closing, question):
        _credit(ctx, row=row)
    over = [{'room_id': other, 'conversation': True, 'to': _address(question)},
            {'room_id': room, 'from': _address(opening), 'to': _address(early)},
            {'room_id': room, 'from': _address(closing), 'to': _address(closing)}]
    node = _write(ctx, 'telling', over=over, **({'room_id': room} if home == 'project' else {}))['node_id']
    listing = _memory_read(_context(tmp_path, task='reader03'), node_id=node, members=True)
    assert f'room:{room} 4 recorded, 4 found, 0 missing' in listing, listing
    returned = {pos for where, first, last in _ROW_ARGS.findall(listing) if where == room
                for _a, _r, pos in chat_chain.iter_room_rows(tmp_path, where, from_addr=first, to_addr=last)}
    assert returned == {0, 1, 3, 4}, listing


@pytest.mark.parametrize('kind', ['page', 'telling'])
def test_task_ids_are_read_as_the_task_selector_read_them(tmp_path, kind):
    """A task's answer shares its time with another row, so its record's read is contested. The selector named the task
    with surrounding spaces, which its writer stripped (``chronicle_task_coverage.task_rows``): so does its reader."""
    stamp = '2026-09-05T11:00:00+00:00'
    mine = shared.msg(stamp, 'Said by the task.', direction='out', task_id=_WORK, root_task_id=_WORK)
    _stored(tmp_path, mine, shared.msg(stamp, 'Said beside it.', direction='out'))
    ctx = _context(tmp_path)
    _credit(ctx, row=mine)
    task = {'task_ids': [f' {_WORK} ']}
    node = _write(ctx, kind, **({'covers': task} if kind == 'page' else {'over': [{'room_id': _ROOM, **task}]}))
    _assert_members(ctx, node['node_id'], {_ROOM: (mine,)})


def test_a_tellings_bounds_reaching_a_copy_outside_its_ranges_first_take_the_copy_a_range_holds(tmp_path, monkeypatch):
    """An ordinary room holds O, A, B, A again (byte-identical) and C. A released telling asked for O..O and B..C and
    took O and the copy of A that B..C holds (B and C were left); its bounds, from O to A, name A by the row address,
    which reads the first copy, and its span is [0, 3]. That first copy, the read's only one, lies in neither range:
    the key it is filed under holds another row, so the read is not taken as whole, and the copy at position 3 is
    read. The edges the request names that were read cost no resolution of their own."""
    rows = [_row(minute, text, direction='out') for minute, text in
            ((1, 'Opening.'), (2, 'An answer stored twice.'), (3, 'Between.'), (4, 'Closing.'))]
    opening, answer, between, closing = rows
    journal = _stored(tmp_path, opening, answer, between, dict(answer), closing)
    stored = [(chat_chain.format_address(address), pos)
              for address, _row, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)]
    assert stored == list(zip(map(_address, (opening, answer, between, answer, closing)), range(5)))
    saved = journal.publish_telling(
        room_id=_ROOM, text='Told over two ranges.', author=shared.MIND,
        request=[{'from': _address(opening), 'to': _address(opening)},
                 {'from': _address(between), 'to': _address(closing)}],
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in (opening, answer)]},
        scope={'rooms': {_ROOM: {'from': _address(opening), 'to': _address(answer)}}, 'stream_span': [0, 3]})
    assert saved.ok, saved
    before = journal.log_path.read_bytes()
    resolved, real = [], chat_chain.resolve_row
    monkeypatch.setattr(chat_chain, 'resolve_row',
                        lambda root, address, **kwargs: resolved.append(address) or real(root, address, **kwargs))
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=saved.record['id'], members=True)
    assert f'room:{_ROOM} 2 recorded, 2 found, 0 missing' in listing, listing
    assert Counter(resolved) == Counter(map(_address, (opening, answer, between, closing))), resolved
    assert _CALL.findall(listing) == [_reader(_address(opening), _address(opening)),
                                      _reader(_copy(answer, 3), _copy(answer, 3))], listing
    opened, read = _follow_all(ctx, listing)
    assert opened == [_address(opening), _address(answer)], listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == [True, False, False, True, False], read
    assert journal.log_path.read_bytes() == before


def test_a_contested_read_takes_its_requests_edges_from_the_rows_it_read(tmp_path, monkeypatch):
    """Three rows stored at one time, and the first again after them. A released telling asked for A..B and B..C and
    took A and C (B was left). The later copy is filed under the key of all three, so the read from A to C is not
    taken as whole; every edge its request names was read there, so listing its members resolves none of them
    alone, which would read every row of that key once per edge. The copies its ranges hold are read."""
    stamp = '2026-09-05T11:00:00+00:00'
    first, middle, last = (shared.msg(stamp, f'Said at once, {n}.', direction='out') for n in range(3))
    journal = _stored(tmp_path, first, middle, last, dict(first))
    saved = journal.publish_telling(
        room_id=_ROOM, text='Two ranges meeting at one row.', author=shared.MIND,
        request=[{'from': _address(first), 'to': _address(middle)}, {'from': _address(middle), 'to': _address(last)}],
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in (first, last)]},
        scope={'rooms': {_ROOM: {'from': _address(first), 'to': _address(last)}}, 'stream_span': [0, 2]})
    assert saved.ok, saved
    resolved, real = [], chat_chain.resolve_row
    monkeypatch.setattr(chat_chain, 'resolve_row',
                        lambda root, address, **kwargs: resolved.append(address) or real(root, address, **kwargs))
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=saved.record['id'], members=True)
    assert f'room:{_ROOM} 2 recorded, 2 found, 0 missing' in listing, listing
    assert Counter(resolved) == Counter(map(_address, (first, last))), resolved  # the read's own bounds only
    opened, read = _follow_all(ctx, listing)
    assert set(opened) >= {_address(first), _address(last)}, listing
    assert memory_reading.inside(read, 0) and memory_reading.inside(read, 2), read
    assert not memory_reading.inside(read, 3), read


@pytest.mark.parametrize('shared_time', [False, True], ids=['own-times', 'one-time'])
def test_a_tellings_single_ranges_resolve_nothing_when_no_read_copy_is_contested(tmp_path, monkeypatch, shared_time):
    """Three live rows told by three one-row ranges, each its only copy: listing the telling's members reads its
    bounds no more than the same telling without a request, whether or not the rows share a time."""
    stamp = '2026-09-05T11:00:00+00:00'
    rows = [shared.msg(stamp if shared_time else f'2026-09-05T11:0{n}:00+00:00', f'Said alone, {n}.', direction='out')
            for n in range(3)]
    resolved, real = [], chat_chain.resolve_row
    monkeypatch.setattr(chat_chain, 'resolve_row', lambda *args, **kwargs: resolved.append(1) or real(*args, **kwargs))
    counts = []
    for request in ([{'from': _address(row), 'to': _address(row)} for row in rows], None):
        root = tmp_path / ('asked' if request else 'unasked')
        journal = _stored(root, *rows)
        saved = journal.publish_telling(
            room_id=_ROOM, text='Three rows.', author=shared.MIND, request=request,
            rooms={_ROOM: [chat_chain.source_row_id(row) for row in rows]},
            scope={'rooms': {_ROOM: {'from': _address(rows[0]), 'to': _address(rows[-1])}}, 'stream_span': [0, 2]})
        assert saved.ok, saved
        resolved.clear()
        listing = _memory_read(_context(root), node_id=saved.record['id'], members=True)
        assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
        counts.append(len(resolved))
    assert counts[0] == counts[1], counts


@pytest.mark.parametrize('shared_time', [False, True], ids=['own-times', 'one-time'])
def test_a_revised_telling_end_leaves_its_unique_interior_readable(tmp_path, shared_time):
    """A revised edge no longer proves the selector's endpoint, but cannot replace an unchanged interior member."""
    first, middle, last = _row(1, 'Opening.'), _row(1 if shared_time else 2, 'Interior.', direction='out'), _row(3, 'Old ending.')
    journal = _stored(tmp_path, first, middle, last)
    ctx = _context(tmp_path)
    _follow(ctx, _ROOM, _address(first), _address(last))
    node = _write(ctx, 'telling', over=[{'from': _address(first), 'to': _address(last)}])['node_id']
    before = journal.log_path.read_bytes()
    dialogue_store.revise_text(tmp_path, 'chat', dialogue_positions.row_at_position(tmp_path, 2).seq, 'New ending.')
    follower = _context(tmp_path, task='reader03')
    listing = _memory_read(follower, node_id=node, members=True)
    assert f'room:{_ROOM} 3 recorded, 2 found, 1 missing' in listing, listing
    opened, read = _follow_all(follower, listing)
    assert opened == [_address(first), _address(middle)], listing
    assert [memory_reading.inside(read, pos) for pos in range(3)] == [True, True, False], read
    assert journal.log_path.read_bytes() == before


def test_a_wider_read_moves_an_edges_earliest_place_with_the_rows_it_holds(tmp_path):
    """Three rows at one time, told by A..C, its stored bounds clipped to B..C; another row's text was revised since. Read
    within those bounds, A stands elsewhere, so C's earliest place is A's and A..C surely held nothing past A. The read of
    the recorded span holds A too: C's earliest place is its own again and B is found, not left missing by the first."""
    stamp = '2026-09-05T11:00:00+00:00'
    first, middle, last = (shared.msg(stamp, f'Said at once, {n}.', direction='out') for n in range(3))
    journal = _stored(tmp_path, first, middle, last, _row(30, 'Said later, revised since.'))
    dialogue_store.revise_text(tmp_path, 'chat', dialogue_positions.row_at_position(tmp_path, 3).seq, 'Revised.')
    saved = journal.publish_telling(
        room_id=_ROOM, text='Three rows of one time.', author=shared.MIND,
        request=[{'room_id': _ROOM, 'from': _address(first), 'to': _address(last)}],
        rooms={_ROOM: [chat_chain.source_row_id(row) for row in (first, middle, last)]},
        scope={'rooms': {_ROOM: {'from': _address(middle), 'to': _address(last)}}, 'stream_span': [0, 2]})
    assert saved.ok, saved
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=saved.record['id'], members=True)
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    opened, read = _follow_all(ctx, listing)
    assert Counter(opened) == Counter(map(_address, (first, middle, last))), listing
    assert [memory_reading.inside(read, pos) for pos in range(4)] == [True, True, True, False], read


def _shared_openings(root):
    """Two archives open with one line, so its (gen, line) address names both openings: the positions hold the opening,
    a second line, the opening again and another second line."""
    from ouroboros import dialogue_import

    rows = tuple(shared.msg(f'2026-10-01T00:00:0{n}+00:00', f'Archived line {n}.', direction='out') for n in (1, 2, 3))
    opening, saved, later = rows
    _dialogue.confirm_first_use(root)
    _dialogue.seed(root, archives={'chat_20261001T000000.jsonl': [opening, saved],
                                   'chat_20261002T000000.jsonl': [opening, later]})
    dialogue_import.cutover(root)
    _dialogue.import_all(root)
    journal = ChronicleStore(root)
    journal.ensure_activated()
    stored = {pos: address for address, _row, pos in chat_chain.iter_room_rows(root, _ROOM)}
    assert [chat_chain.format_address(stored[pos]) for pos in sorted(stored)] == list(map(_address, (
        opening, saved, opening, later)))
    return journal, stored, rows


def _released_range_page(journal, stored):
    """A range page as a released fallback writer (6ceeed551d5f) saved it: its request the two addresses it read
    between, its rows the first copies read there, its span the positions it held for the first and last of them,
    [2, 3]: the later opening's for the first."""
    covers = {'mode': 'range', 'request': {'from': stored[0], 'to': stored[3]}, 'first': stored[0], 'last': stored[3],
              'rows': [stored[pos]['row_sha256'] for pos in (0, 1, 3)], 'stream_span': [2, 3], 'count': 3}
    page = journal.publish_page(room_id=_ROOM, text='Both archives, read as one range.', covers=covers,
                                author=shared.MIND)
    assert page.ok, page
    return page.record['id']


def test_a_released_range_page_reads_the_row_its_span_picked_opening_would_fence_out(tmp_path):
    """The released fallback writer read from the first opening but kept the later copy's position for it, so its
    span, [2, 3], starts past the row after that opening. The opening's hint names both copies and the span picks
    the later one: the page's request still names where the writer read from, so the row between is read."""
    journal, stored, (opening, saved, later) = _shared_openings(tmp_path)
    node = _released_range_page(journal, stored)
    before = journal.log_path.read_bytes()
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=node, members=True)
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    assert 'at position 2: a copy of a recorded row, which no reader here returns' in listing, listing
    assert _CALL.findall(listing) == [_reader(_address(opening), _address(saved)),
                                      _reader(_address(later), _address(later))], listing
    opened, read = _follow_all(ctx, listing)
    assert opened == list(map(_address, (opening, saved, later))), listing
    assert [memory_reading.inside(read, pos) for pos in range(4)] == [True, True, False, True], read
    assert journal.log_path.read_bytes() == before


def test_a_released_range_page_keeps_its_window_when_reaching_to_its_request_finds_no_more(tmp_path):
    """The second line is revised and a copy of its old words is stored after the range. Reading from the request's
    bound finds no more of the page's rows, so the stored window stays: the row is named as not found, and the late
    copy is never read."""
    journal, stored, (opening, saved, later) = _shared_openings(tmp_path)
    node = _released_range_page(journal, stored)
    original = next(entry.seq for entry in dialogue_store.iter_rows(tmp_path, 'chat')
                    if entry.row.get('text') == saved['text'])
    dialogue_store.append(tmp_path, 'chat', dict(saved))
    dialogue_store.revise_text(tmp_path, 'chat', original, 'Revised second line.')
    ctx = _context(tmp_path, task='reader03')
    listing = _memory_read(ctx, node_id=node, members=True)
    assert f'room:{_ROOM} 3 recorded, 2 found, 1 missing' in listing, listing
    assert (f"not found within the record's stored row bounds: 1 recorded row: "
            f"{chat_chain.source_row_id(saved)[:12]}") in listing, listing
    assert _CALL.findall(listing) == [_reader(_copy(opening, 2), _address(later))], listing
    opened, read = _follow_all(ctx, listing)
    assert opened == list(map(_address, (opening, later))), listing
    assert [memory_reading.inside(read, pos) for pos in range(5)] == [False, False, True, True, False], read


def test_records_of_one_answer_share_a_rooms_read_at_their_recorded_positions(reordered_room, tmp_path, monkeypatch):
    """Two tellings whose reversed bounds hold nothing recover their rows at the same recorded positions: one read of
    those positions, kept for the answer, serves both."""
    from ouroboros import memory_inventory, memory_members

    journal, (delayed, middle, last), _tail = reordered_room
    scope = {'rooms': {_ROOM: {'from': _address(middle), 'to': _address(delayed)}}, 'stream_span': [2, 6]}
    records = [journal.publish_telling(room_id=_ROOM, text='A retained telling.', author=shared.MIND, scope=scope,
                                       rooms={_ROOM: [chat_chain.source_row_id(row) for row in rows]}).record
               for rows in ((delayed,), (middle, last))]
    spans, real = [], memory_inventory._room_entries
    monkeypatch.setattr(memory_inventory, '_room_entries',
                        lambda *args, **kwargs: spans.append(args[3]) or real(*args, **kwargs))
    whole: dict = {}
    listed = [memory_members.sealed_readers(tmp_path, journal, record, _ROOM, record['over']['rooms'][_ROOM], whole)[1]
              for record in records]
    assert spans == [(2, 7)], listed
    assert [len(_CALL.findall(text)) for text in listed] == [1, 2], listed


def test_a_confirmed_window_bounds_its_read_without_asking_for_coordinates(tmp_path, monkeypatch):
    """Both edges of this page prove their rows, so its stored window already holds exactly its rows: members of it
    ask the store for no row coordinates, which only a read without a window spends on the edges it proves."""
    rows = [_row(minute, f'Said at minute {minute}.', direction='out') for minute in (1, 2, 3)]
    journal = _stored(tmp_path, *rows)
    covers = chronicle.page_covers(tmp_path, _ROOM, from_addr=_address(rows[0]), to_addr=_address(rows[-1]))['covers']
    page = journal.publish_page(room_id=_ROOM, text='Three messages in a row.', covers=covers, author=shared.MIND)
    assert page.ok, page
    asked, real = [], dialogue_positions.chat_coordinates
    monkeypatch.setattr(dialogue_positions, 'chat_coordinates',
                        lambda root, positions: asked.append(positions) or real(root, positions))
    listing = _memory_read(_context(tmp_path), node_id=page.record['id'], members=True)
    assert f'room:{_ROOM} 3 recorded, 3 found, 0 missing' in listing, listing
    assert asked == []


def test_records_sharing_a_time_read_its_rows_once_in_one_answer(tmp_path, monkeypatch):
    """Six one-row pages, each over its own row stored at the same time, folded into one part. A row's address reads
    it back only when no row stored before it under that time holds the same words, so listing the part reads that
    time's rows and the bodies stored before each listed row: each once for the whole answer. Each row's address
    prints its coordinate, so no position is read."""
    import sys

    rows = [shared.msg('2026-09-05T11:00:00+00:00', f'Said at the same moment, {n}.', direction='out')
            for n in range(6)]
    seqs = [dialogue_store.append(tmp_path, 'chat', row).seq for row in rows]
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    pages = []
    for row in rows:
        covers = chronicle.page_covers(tmp_path, _ROOM, from_addr=_address(row), to_addr=_address(row))['covers']
        page = journal.publish_page(room_id=_ROOM, text=row['text'], covers=covers, author=shared.MIND)
        assert page.ok, page
        pages.append(page.record['id'])
    part = journal.publish_part(room_id=_ROOM, text='Six things said at once.', member_ids=pages, author=shared.MIND,
                                expected_sequence=journal.room_head(_ROOM))
    assert part.ok, part
    reads, inside = {'calls': 0, 'keys': 0, 'positions': [], 'bodies': []}, []
    real = (chat_chain.first_copies, dialogue_store.transaction, dialogue_positions.ordinals_of, dialogue_store.rows_at)

    def first_copies(root, entries, memo=None):
        reads['calls'] += 1
        inside.append(True)
        try:
            return real[0](root, entries, memo)
        finally:
            inside.pop()

    def transaction(*args, **kwargs):
        reads['keys'] += sys._getframe(1).f_code.co_name == 'first_copies'  # its one indexed read of the keys
        return real[1](*args, **kwargs)

    def counted(name, read):
        def counting(root, stream, wanted):
            wanted = list(wanted)
            reads[name] += wanted if inside else []
            return read(root, stream, wanted)
        return counting

    monkeypatch.setattr(chat_chain, 'first_copies', first_copies)
    monkeypatch.setattr(dialogue_store, 'transaction', transaction)
    monkeypatch.setattr(dialogue_positions, 'ordinals_of', counted('positions', real[2]))
    monkeypatch.setattr(dialogue_store, 'rows_at', counted('bodies', real[3]))
    listing = _memory_read(_context(tmp_path), node_id=part.record['id'], members=True)
    for page, row in zip(pages, rows):
        assert f'\nunder page {page}:\n' in listing, listing
        assert f"rows=true, from='{_address(row)}', to='{_address(row)}')" in listing, listing
    assert 'copy of a recorded row' not in listing, listing
    assert reads['calls'] >= len(rows) and reads['keys'] == 1 and reads['positions'] == [], reads
    # Bodies already supplied by earlier pages need no reread, even in a different expansion order.
    assert len(reads['bodies']) == len(set(reads['bodies'])) and set(reads['bodies']) <= set(seqs[:-1]), reads


@pytest.mark.parametrize('view', ['head', 'tail', 'whole'])
def test_duplicate_rows_are_credited_at_the_positions_delivered(tmp_path, monkeypatch, view):
    from ouroboros.tool_result_delivery import render_result_view

    delayed = _row(2, 'Repeated answer.', direction='out')
    between = _row(3, 'Between copies. ' + 'x' * 3000, direction='out')
    closing = _row(4, 'Closing answer.', direction='out')
    journal = _resume_import(tmp_path, monkeypatch, delayed, [between, dict(delayed)])
    dialogue_store.append(tmp_path, 'chat', closing)
    assert [(row['text'], pos) for _, row, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)][1:] == [
        (delayed['text'], 3), (between['text'], 1), (delayed['text'], 2), (closing['text'], 4)]

    ctx = _context(tmp_path, task='reader02')
    call_id = 'duplicate-read'
    token = _ACTIVE_CALL.set({'tool_call_id': call_id})
    try:
        text = _memory_read(ctx, room_id=_ROOM, rows=True)
    finally:
        _ACTIVE_CALL.reset(token)

    def start_of_row(words, start=0):
        return text.rfind('\n', 0, text.index(words, start)) + 1

    first = start_of_row(delayed['text'])
    second = start_of_row(delayed['text'], text.index(delayed['text']) + len(delayed['text']))
    head, tail = {
        'head': (start_of_row(between['text']), start_of_row(closing['text'])),
        'tail': (first, second),
        'whole': (len(text), len(text)),
    }[view]
    delivered, projection = render_result_view(text, head_chars=head, tail_chars=len(text) - tail,
                                               tool_name='memory_read')
    assert (projection is None) == (view == 'whole')
    assert delivered.count(delayed['text']) == (2 if view == 'whole' else 1)
    memory_reading.note_view(ctx, messages=[{'role': 'tool', 'tool_call_id': call_id, 'content': delivered}])
    assert memory_reading.record_of(ctx)['rooms'][_ROOM]['read'] == {
        'head': [[0, 0], [3, 4]], 'tail': [[0, 0], [2, 2], [4, 4]], 'whole': [[0, 4]],
    }[view]

    if view == 'head':
        _credit(ctx, row=between)
        _write(ctx, 'page', covers={'from': _address(between), 'to': _address(closing)})
        assert journal.sealed_row_refs(_ROOM) == set(map(chat_chain.source_row_id, (between, closing)))


@pytest.mark.parametrize('copies', [1, 2])
def test_legacy_identical_staged_rows_need_a_whole_copy_for_each_position(copies):
    from types import SimpleNamespace

    ctx = SimpleNamespace()
    row = _row(2, 'Identically rendered.')
    address = chat_chain.row_address(row)
    line = f'[Fixture; {_address(row)}] {row["text"]}'
    token = _ACTIVE_CALL.set({'tool_call_id': 'old'})
    try:
        memory_reading.note_read(ctx, _ROOM, [(address, row, pos, line) for pos in (4, 2)])
    finally:
        _ACTIVE_CALL.reset(token)
    memory_reading.note_view(ctx, messages=[{'role': 'tool', 'tool_call_id': 'old',
                                             'content': '\n'.join([line] * copies)}])
    assert memory_reading.record_of(ctx)['rooms'][_ROOM]['read'] == ([[2, 2], [4, 4]] if copies == 2 else [])


@pytest.mark.parametrize('kind', ['page', 'telling'])
def test_the_copy_read_in_a_range_opens_at_that_position(copied_room, tmp_path, kind):
    """Read B..C in physical A,B,A,C. The first A was outside that range."""
    journal, (delayed, early, closing), _ = copied_room
    first, last = _address(early), _address(closing)
    writer = _context(tmp_path, task='reader02')
    want = [first, _address(delayed), last]
    assert _follow(writer, _ROOM, first, last) == want
    selection = {'from': first, 'to': last}
    args = {'covers': selection} if kind == 'page' else {'over': [selection]}
    node = _write(writer, kind, **args)['node_id']
    saved = journal.log_path.read_bytes()
    follower = _context(tmp_path, task='reader03')
    listing = _memory_read(follower, node_id=node, members=True)
    assert 'room:1 3 recorded, 3 found, 0 missing' in listing
    opened, read = _follow_all(follower, listing)
    assert Counter(opened) == Counter(want), listing
    assert memory_reading.inside(read, 2) and not memory_reading.inside(read, 3), read
    assert journal.log_path.read_bytes() == saved


def test_a_long_later_copy_keeps_its_position_across_character_windows(tmp_path, monkeypatch):
    row = _row(3, 'Later copy. ' + 'a' * 3400, direction='out')
    _resume_import(tmp_path, monkeypatch, row, [_row(4, 'Outside.'), dict(row)])
    ctx, copy = _context(tmp_path), _copy(row, 2)
    start, fingerprint, parts = 0, '', []
    with monkeypatch.context() as small:
        small.setattr(chronicle, 'tool_result_limit', lambda name: 1100)
        for i in range(12):
            call = f'window-{i}'
            token = _ACTIVE_CALL.set({'tool_call_id': call})
            try:
                page = _memory_read(ctx, room_id=_ROOM, rows=True, start=start, fingerprint=fingerprint,
                                    **{'from': copy, 'to': copy})
            finally:
                _ACTIVE_CALL.reset(token)
            _, after, words = page.split('\n', 2)
            parts.append(words.split(') ', 1)[1] if '] (chars ' in words else words.split('] ', 1)[1])
            memory_reading.note_view(ctx, messages=[{'role': 'tool', 'tool_call_id': call, 'content': page}])
            if after.startswith('complete:'):
                break
            match = re.match(r'next: from=(\S+) start=(\d+) fingerprint=(\S+)', after)
            assert match and match[1] == copy and int(match[2]) > start, page
            start, fingerprint = int(match[2]), match[3]
    assert len(parts) > 1 and ''.join(parts) == row['text']
    assert memory_reading.record_of(ctx)['rooms'][_ROOM]['read'] == [[2, 2]]
    out = _write(ctx, 'page', covers={'from': copy, 'to': copy})
    assert out['first'] == out['last'] == copy
    assert f'{copy} – {copy}' in _memory_read(ctx, node_id=out['node_id'])
    _assert_members(ctx, out['node_id'], {_ROOM: (row,)})


@pytest.mark.parametrize('kind', ['page', 'telling'])
def test_exclusion_readers_split_at_the_taken_answer_and_its_neighbouring_copy(copied_room, tmp_path, kind):
    journal, (delayed, early, closing), _ = copied_room
    writer = _context(tmp_path, task='reader02')
    _credit(writer, row=early)
    selection = {'task_ids': [_WORK]}
    if kind == 'page':
        receipt = _write(writer, kind, covers=selection)
        left = receipt['coverage_facts']['left_open'][memory_coverage.UNREAD_LEFT]
        assert left['count'] == 2
        readers = left['readers']
    else:
        receipt = _write(writer, kind, over=[selection])
        spans = receipt['left']['unread']
        assert sum(span['count'] for span in spans) == 2
        readers = [span['reader'] for span in spans]
    assert [_returned(_context(tmp_path), *_ROW_ARGS.search(reader).groups()) for reader in readers] == [
        [_address(delayed)], [_address(closing)]]
    assert set(journal.sealed_row_refs(_ROOM)) == {chat_chain.source_row_id(early)}


def test_oversized_later_copy_reads_its_rival_once_for_the_continuation(tmp_path, monkeypatch):
    row = _row(3, 'Later copy. ' + 'a' * 3400, direction='out')
    _resume_import(tmp_path, monkeypatch, row, [_row(4, 'Outside.'), dict(row)])
    rival = dialogue_positions.row_at_position(tmp_path, 3).seq
    reads, original = [], dialogue_store.rows_at

    def counted(root, stream, seqs):
        result = original(root, stream, seqs)
        if stream == 'chat' and rival in result:
            reads.append(rival)
        return result

    monkeypatch.setattr(dialogue_store, 'rows_at', counted)
    copy = _copy(row, 2)
    page = chronicle._read_rows(tmp_path, _ROOM, {'from': copy, 'to': copy}, 0, 1100)
    assert f'next: from={copy} start=' in page, page
    assert len(reads) <= 1, reads


@pytest.mark.parametrize('delayed_reply', [True, False])
def test_telling_receipt_checks_the_last_question_and_the_reply_in_stored_order(tmp_path, monkeypatch, delayed_reply):
    question = _row(32, 'Will the box ship today?')
    reply = _row(31, 'It will ship on Friday.', direction='out', task_id=_WORK, root_task_id=_WORK, delegation_role='root')
    # Either a delayed answer followed by its copy and the question, or a delayed question followed by the answer.
    journal = _resume_import(tmp_path, monkeypatch, reply if delayed_reply else question,
                             [dict(reply), question] if delayed_reply else [reply])
    assert [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, _ROOM)] == (
        [0, 3, 1, 2] if delayed_reply else [0, 2, 1])
    writer = _context(tmp_path, task=_WORK)
    _credit(writer, row=question)
    result = _write(writer, 'telling', over=[{'to': _address(question), 'conversation': True}])
    facts = journal.get(result['node_id'])['metadata']['coverage_facts']
    assert facts['last_human'] == ([_ROOM] if delayed_reply else [])
    assert ("rooms whose last taken row is my human's with no reply of mine after it: 1" in result['effect']) == delayed_reply


@pytest.mark.parametrize('legacy', [False, True], ids=['new', 'legacy'])
def test_shared_digest_keeps_each_rooms_copy(tmp_path, monkeypatch, legacy):
    x, y = _row(1, 'Shared message.', chat_id=777), _row(2, 'Main only.')
    journal = resume_import_behind_live_rows(tmp_path, monkeypatch, x, dict(x), [y])
    for room, expected in ((_ROOM, [0, 2, 1]), ('777', [0, 2])):
        assert [pos for _, _, pos in chat_chain.iter_room_rows(tmp_path, room)] == expected
    writer = _context(tmp_path, task=_WORK)
    selections = [(_ROOM, _address(x)), (_ROOM, _address(y)), ('777', _copy(x, 2))]
    for room, addr in selections:
        _follow(writer, room, addr, addr)
    if legacy:
        _omit_new_copy_pins(monkeypatch)
    node = _write(writer, 'telling', over=[{'room_id': room, 'from': addr, 'to': addr}
                                          for room, addr in selections])['node_id']
    reader = _context(tmp_path, task='reader03')
    listing = _memory_read(reader, node_id=node, members=True)
    before = journal.log_path.read_bytes()
    for room, first, last in _ROW_ARGS.findall(listing):
        _follow(reader, room, first, last)
    reads = memory_reading.record_of(reader)['rooms']
    for room, expected in ((_ROOM, {0, 1}), ('777', {2})):
        assert {pos for pos in range(3) if memory_reading.inside(reads[room]['read'], pos)} == expected, listing
    assert journal.log_path.read_bytes() == before
    scope = journal.get(node)['over']['scope']
    assert scope['stream_span'] == [0, 2]
    for room, pos in ((_ROOM, 0), ('777', 2)):
        assert scope['rooms'][room].get('copies', {}) == ({} if legacy else {chat_chain.source_row_id(x): pos})


@pytest.mark.parametrize('frontier, append_copy, expected', [
    pytest.param(3, False, {0, 1, 2, 4}, id='open-copy'),
    pytest.param(4, False, {0, 2, 3, 4}, id='no-open-copy'),
    pytest.param(4, True, {0, 2, 4}, id='open-copy-without-provenance'),
    pytest.param(4, 'after-publication', {0, 2, 3, 4}, id='open-copy-after-publication'),
    pytest.param(4, 'other', {0, 2, 3, 4}, id='open-but-different-row'),
])
def test_retained_open_to_considers_open_digest(tmp_path, frontier, append_copy, expected):
    o, x, b, t = (_row(minute, text) for minute, text in (
        (1, 'Opening.'), (2, 'A repeated row.'), (3, 'Later range opening.'), (5, 'Newest.')))
    journal = _stored(tmp_path, o, x, b, dict(x), t)
    assert journal.publish([], scan_state={'legacy_frontier': {'status': 'exact', 'pos': frontier}}).ok
    # A79cdfe2 wrote the first occurrence per digest. {to:T} either held both X copies or held neither.
    up_to, later, singleton = ({'room_id': _ROOM, 'to': _address(t)},
                               {'room_id': _ROOM, 'from': _address(b), 'to': _address(t)},
                               {'room_id': _ROOM, 'from': _address(o), 'to': _address(o)})
    saved = journal.publish_telling(room_id=_ROOM, text='A retained telling with an ordinary open prefix.',
                                    author=_author('own'), request=[up_to, later, singleton],
                                    rooms={_ROOM: [chat_chain.source_row_id(row) for row in (t, x, b, o)]},
                                    scope={'rooms': {_ROOM: {'from': _address(o), 'to': _address(t)}},
                                           'stream_span': [0, 4]},
                                    metadata={'terminal_after_pos': {_ROOM: 4}} if append_copy == 'after-publication' else {})
    assert saved.ok, saved
    if append_copy:  # outside the span one needs the recorded end to prove the copy postdates the telling
        appended = dict(x, text='Different words sent at the same time.') if append_copy == 'other' else dict(x)
        dialogue_store.append(tmp_path, 'chat', appended)
    reader = _context(tmp_path, task='reader03')
    listing = _memory_read(reader, node_id=saved.record['id'], members=True)
    _, read = _follow_all(reader, listing)
    assert {pos for pos in range(6) if memory_reading.inside(read, pos)} == expected, listing
