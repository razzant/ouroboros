"""Private #3179 probe; run explicitly from the project root with python -m pytest."""

import json
import re
from collections import Counter

import pytest

from ouroboros import chat_chain
from ouroboros.tools.chronicle import _chronicle_write, _memory_read
from tests import _memory_inventory_shared as shared
from tests.test_chronicle_telling import ctx_for, tell
from tests.test_memory_reading_follows_delivery import _finish, read
from tests.test_memory_view_readers import resume_import_behind_live_rows
from tests.test_memory_view_room import _addr, _ts

ROOM = '1'
WRITER = 'writer01'
READER = re.compile(r"memory_read\(room_id='([^']+)', rows=true, from='([^']+)', to='([^']+)'\)")
ROW = re.compile(r'^\[[^\n]*?; (row:-?\d+@[^\s;\]]+#[0-9a-f]{12})\] ')


def _result_rows(text):
    head, continuation, *lines = text.splitlines()
    assert head.startswith('room 1; rows') and 'incomplete:' not in head, text
    assert continuation.startswith('complete: no further rows'), text
    return [match[1] for line in lines if (match := ROW.match(line))]


@pytest.mark.parametrize('kind', [
    'telling', 'task-page', 'stored-reversed', 'stored-clipped', 'stored-exact',
])
def test_members_readers_follow_recorded_members_after_resumed_import(tmp_path, monkeypatch, kind):
    first = shared.msg(_ts(1), 'Probe opening.', direction='out')
    older = _finish(2, ROOM, WRITER)
    middle = shared.msg(_ts(3), 'Probe middle.', direction='out',
                        **({'task_id': WRITER, 'root_task_id': WRITER} if kind == 'task-page' else {}))
    newer = _finish(4, ROOM, WRITER, outcome='finished')
    unread = shared.msg(_ts(5), 'Probe unread sentinel.')
    store = resume_import_behind_live_rows(tmp_path, monkeypatch, first, older, [middle, newer, unread])
    wanted = (older, middle, newer)
    addresses = list(map(_addr, wanted))
    wanted_shas = Counter(map(chat_chain.source_row_id, wanted))
    observed = [(chat_chain.format_address(address), pos) for address, _row, pos
                in chat_chain.iter_room_rows(tmp_path, ROOM)]
    assert observed == list(zip([_addr(first), *addresses, _addr(unread)], [0, 4, 1, 2, 3])), observed

    ctx = ctx_for(tmp_path, 'reader01')
    text = _memory_read(ctx, room_id=ROOM, rows=True, **{'from': addresses[0], 'to': addresses[-1]})
    assert _result_rows(text) == addresses, text
    if kind.startswith('stored-'):
        # Retained records need to resolve even when a newer writer would emit better bounds.
        first_index, last_index = {'stored-reversed': (1, 0), 'stored-clipped': (0, 1), 'stored-exact': (0, 2)}[kind]
        result = store.publish_telling(room_id=ROOM, text='A retained probe telling.', author=shared.MIND,
                                       rooms={ROOM: list(wanted_shas)},
                                       scope={'rooms': {ROOM: {'from': addresses[first_index],
                                                               'to': addresses[last_index]}}})
        assert result.ok, result
        node = result.record['id']
    else:
        # Credit exact deliveries separately so a failure in range credit cannot explain a members-reader miss.
        for i, addr in enumerate(addresses):
            exact = read(ctx, call_id=f'source-{i}', room_id=ROOM, rows=True, **{'from': addr, 'to': addr})
            assert _result_rows(exact) == [addr], exact
        if kind == 'telling':
            written = tell(ctx, text='The three delivered probe rows.',
                           over=[{'room_id': ROOM, 'from': addresses[0], 'to': addresses[-1]}])
        else:
            written = json.loads(_chronicle_write(ctx, kind='page', room_id=ROOM, text='Selected work rows.',
                                                  covers={'task_ids': [WRITER]}))
        assert written['ok'], written
        node = written['node_id']

    record = store.get(node)
    if record['kind'] == 'telling':
        persisted = record['over']['scope']['rooms'][ROOM]
        refs = record['over']['rooms'][ROOM]
    else:
        covers = record['covers']
        persisted = {edge: chat_chain.address_text(covers[side]) for edge, side in (('from', 'first'), ('to', 'last'))}
        refs = covers['rows']
    assert Counter(refs) == wanted_shas, f'{kind}: writer sealed the wrong rows: {record}'
    journal = store.log_path.read_bytes()
    members = _memory_read(ctx, node_id=node, members=True)
    found, by_reader = [], []
    for room, start, end in READER.findall(members):
        rows = _result_rows(_memory_read(ctx, room_id=room, rows=True, **{'from': start, 'to': end}))
        by_reader.append((room, start, end, rows))
        found.extend(rows)
    assert store.log_path.read_bytes() == journal, 'Reading members changed the journal.'
    diagnostic = (f'{kind}, node={node}, stored bounds={persisted}\n'
                  f'expected={addresses}; emitted readers and returned rows={by_reader}\n{members}')
    assert 'room:1 3 recorded, 3 found, 0 missing' in members and Counter(found) == Counter(addresses), diagnostic
