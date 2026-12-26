// Who a room's helpers are and whose card a newly learned fact renames (child_lineage.js).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { createChildLineage } from '../modules/child_lineage.js';
import { carrier, helperRoom, lineage, ROOT, rootRow, row, said, UNENDED } from './helpers/helper_room.js';

// The room's cards as the lineage meets them; `repaints` is every set of cards it had said again, by their ids.
function family(ids = []) {
    const records = new Map(ids.map((id) => [id, { groupId: id, isSubagent: true }]));
    const repaints = [], nested = [];
    return { ...createChildLineage({ records, nest: (id, { parentId }) => nested.push([id, parentId]),
        repaint: (cards) => repaints.push([...cards].map((card) => card.groupId)) }), records, repaints, nested };
}
const ids = Array.from({ length: 53 }, (_, i) => `kid-${String(i).padStart(2, '0')}`);

test('a page that tells of 53 helpers has their cards said again once, when all are known', () => {
    const team = family(ids);
    team.learnPage(ids.map((id, i) => carrier(id, UNENDED, `helper ${i}`)), { [ROOT]: ids });
    assert.equal(team.repaints.length, 1);
    assert.deepEqual(team.repaints[0], ids);
    team.learnPage(ids.map((id, i) => carrier(id, UNENDED, `helper ${i}`)), { [ROOT]: ids });
    assert.equal(team.repaints.length, 1, 'the same page again tells nothing new');
    // A page that fails on its way still leaves the lineage open for the next one.
    assert.throws(() => team.learnPage([carrier('kid-00', UNENDED, 'renamed'), { get delegation_role() { throw new Error('torn'); } }]));
    assert.deepEqual(team.repaints[1], ['kid-00']);
    team.registerChild(carrier('kid-01', UNENDED, 'renamed too'));
    assert.deepEqual(team.repaints[2], ['kid-01']);
});

test('a live frame has its own card said again, and those whose title it tells apart or leaves alone', () => {
    const team = family(['a', 'b', 'c', 'd']);
    for (const [id, role] of [['a', 'reader'], ['b', 'writer'], ['c', 'reader']]) team.registerChild(said(id, 'x', 1, lineage(id, role)));
    assert.deepEqual(team.repaints, [['a'], ['b'], ['a', 'c']], 'the second reader gives both a short id');
    assert.deepEqual(['a', 'b', 'c'].map((id) => team.childTitle(team.records.get(id))), ['reader (a)', 'writer', 'reader (c)']);
    team.registerChild(said('c', 'x', 2, lineage('c', 'counter')));
    assert.deepEqual(team.repaints[3], ['a', 'c'], 'renamed, it gives the first its plain name back');
    assert.equal(team.childTitle(team.records.get('a')), 'reader');
    team.registerChild(said('a', 'x', 3, { ...lineage('a', 'reader'), model: 'gpt-6' }));
    assert.deepEqual(team.repaints[4], ['a'], 'a model is its own card\'s alone');
    team.registerChild(said('a', 'x', 4, lineage('a', '')));
    assert.equal(team.repaints.length, 5, 'a frame that states less changes nothing');
    assert.equal(team.children.get('a').model, 'gpt-6');
});

test('a card made as a root is put under its parent the moment its lineage is known', () => {
    const team = family();
    team.records.set('kid', { groupId: 'kid', isSubagent: false });
    team.learnPage([carrier('kid', UNENDED)]);
    assert.deepEqual(team.nested, [['kid', ROOT]]);
});

test('a team is the server\'s list in its order, then the members heard since', () => {
    const team = family();
    for (const id of ['late', 'c', 'a']) team.registerChild(said(id, 'x', 1));
    assert.deepEqual(team.teamOf(ROOT), ['late', 'c', 'a'], 'an older server lists none: whom the page learned, as it learned them');
    team.learnPage([carrier('b', UNENDED)], { [ROOT]: ['a', 'b', 'c', 'cardless'], lead: ['leaf'] });
    assert.deepEqual(team.teamOf(ROOT), ['a', 'b', 'c', 'cardless', 'late'], 'everyone once, one with no row here too');
    team.registerChild(said('newest', 'x', 2));
    assert.deepEqual(team.teamOf(ROOT).slice(-2), ['late', 'newest']);
    // A page whose rows no longer hold a task says nothing of its team.
    team.learnPage([], { [ROOT]: ['a', 'b', 'c', 'cardless', 'late', 'newest'] });
    assert.deepEqual([team.teamOf(ROOT).length, team.teamOf('lead')], [6, ['leaf']]);
    team.learnPage([]);
    assert.deepEqual([team.teamOf(ROOT).length, team.teamOf('lead'), team.teamOf('nobody')], [6, ['leaf'], []]);
    team.registerChild(said('heard', 'x', 3));
    assert.equal(team.teamOf(ROOT).at(-1), 'heard');
    for (const id of ['heard', 'lead']) team.forget(id);
    assert.deepEqual([team.children.has('heard'), team.teamOf(ROOT).includes('heard'), team.teamOf('lead')], [false, false, []]);
});

test('an ended helper is known as ended by its event or its stored end; a refusal and an interruption end none', () => {
    const team = family();
    const learn = (id, extra) => team.learnSubagentLineage(said(id, 'x', 1, extra));
    assert.deepEqual([learn('a', { subagent_event: 'completed' }), learn('b', { task_terminal_status: 'failed', outcome_final: true, subagent_event: '' }),
        learn('c', { subagent_event: 'interrupted', task_terminal_status: 'interrupted' }), learn('d', { system_type: 'subagent_admission_notice' })],
    ['a', 'b', 'c', '']);
    assert.deepEqual([...team.ended], ['a', 'b']);
    assert.deepEqual([...team.children.keys()], ['a', 'b', 'c']);
});

test('the room feeds the lineage from both of its history readers and hands whole teams to the map', async (t) => {
    // The map's own tests read teamOf; here only the wiring that has no other face.
    const source = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8');
    assert.match(source, /createTaskMaps\(\{[\s\S]{0,700}teamOf: id => lineage\.teamOf\(id\)/);
    assert.match(source, /applyHistoryMessages\(messages, \{ \.\.\.descriptor, /, 'the pager\'s descriptor carries `window` (chat_history.js)');
    assert.match(source, /applyHistoryMessages\(messages, \{ requestedAt: data\.requestedAt[^}]*window: data\.window \}\)/);
    // Namesakes of one page are told apart on the first paint, and a live one that joins them too.
    const team = ['aaaaaaaa-1', 'bbbbbbbb-2'];
    const room = helperRoom(t, () => ({ messages: [rootRow(), ...team.map((id, i) => row(said(id, `Words ${i}.`, 5 + i), 5 + i))], teams: { [ROOT]: team } }));
    await room.refresh();
    assert.deepEqual(team.map(room.title), ['reader (aaaaaaaa)', 'reader (bbbbbbbb)']);
    room.chat(said('cccccccc-3', 'Three.', 9));
    assert.equal(room.title('cccccccc-3'), 'reader (cccccccc)');
});
