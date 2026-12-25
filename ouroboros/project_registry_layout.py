"""Slot layout for the cloned Project registry, still ordinary JSON for every reader.

Only a real clone uses this layout. A space after ``true`` gives a pin the
width of ``false``. Other values keep their ordinary JSON spelling. Structural
writes and older bodies may remove the space; an eligible full rewrite gives
every true pin room again, not one full rewrite for each older pinned room.
"""

from ouroboros.utils import machine_json


def _pin_parts(row):
    return [f'{machine_json(key)}:{machine_json(value)}' + (' ' if key == 'pinned' and value is True else '')
            for key, value in row.items()]


def padded_pins(data):
    return ('{' + ','.join(
        f'{machine_json(key)}:' + ('[' + ','.join('{' + ','.join(_pin_parts(row)) + '}' for row in value) + ']'
                                  if key == 'projects' else machine_json(value))
        for key, value in data.items()) + '}').encode('utf-8')


def cell_edit(raw, previous, data, index, field):
    """Find one exact ordinary or padded row, and change only that field's JSON bytes.

    Verify the complete semantic result against the registry writer's desired
    document. A different layout or normalization that changes another value
    falls back to a full save. Untouched legacy rows need no normalization.
    """
    row = previous['projects'][index]
    if field not in row:
        return None
    position = list(row).index(field)
    parts = _pin_parts(row)
    encoded = ('{' + ','.join(parts) + '}').encode('utf-8')
    start = raw.find(encoded)
    if start < 0 and row.get('pinned') is True:
        parts[list(row).index('pinned')] = '"pinned":true'
        encoded = ('{' + ','.join(parts) + '}').encode('utf-8')
        start = raw.find(encoded)
    if start < 0 or raw.find(encoded, start + 1) >= 0:
        return None
    key = machine_json(field) + ':'
    old = parts[position][len(key):].encode('utf-8')
    value = data['projects'][index][field]
    new = (machine_json(value) + (' ' if field == 'pinned' and value is True else '')).encode('utf-8')
    if len(new) != len(old):
        return None
    row[field] = value
    # _load preserves raw neighbours and only normalizes the addressed row.
    # Python equality can hide a type change there (False == 0, True == 1).
    normalized = (('pinned', bool), ('visible_revision', int), ('delete_error', str))
    if previous != data or any(type(row.get(key)) is not kind for key, kind in normalized):
        return None
    prefix = '{' + (','.join(parts[:position]) + ',' if position else '') + key
    return start + len(prefix.encode('utf-8')), new
