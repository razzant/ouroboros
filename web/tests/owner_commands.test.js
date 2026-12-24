import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { ownerCommand } from '../modules/owner_commands.js';

// The same table holds the host's reader (tests/test_owner_commands.py).
const { cases } = JSON.parse(readFileSync(new URL('../../tests/fixtures/owner_commands.json', import.meta.url), 'utf8'));

test('the page reads every message of the shared table as the host does', () => {
    const read = Object.fromEntries(cases.map(([text]) => [text, ownerCommand(text)]));
    assert.deepEqual(read, Object.fromEntries(cases.map(([text, name]) => [text, name])));
    assert.equal(ownerCommand(undefined), '');
});
