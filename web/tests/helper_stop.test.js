// `Stop this one…` on a helper's own card: who gives it, whose button it is, and what a press does when answers are lost
// (work_status.js memberOffer and syncCardControls, chat.js cancelRunFromCard).
import assert from 'node:assert/strict';
import test from 'node:test';

import { closeTaskControlMenu } from '../modules/task_control_menu.js';
import { ElementStub, toastMessages } from './chat_dom_fixture.js';
import { at, helperRoom, lineage, member, ROOT, rootRow, said } from './helpers/helper_room.js';

const stopOf = (id) => ({ action: 'stop', target: id, scope: 'cascade' });
const both = (id) => ({ controls: [{ action: 'wrap_up', target: id }, stopOf(id)] });
const settle = async (rounds = 12) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };
const press = (node) => { for (const fn of node.listeners.get('click') || []) fn({ target: node, stopPropagation() {}, preventDefault() {} }); };
const collect = (node, predicate, out = []) => {
    if (predicate(node)) out.push(node);
    for (const child of node?.children || []) collect(child, predicate, out);
    return out;
};

/** A task with its helper `a`, which leads `b`. `cancels` are the Stops sent, `answer(cancel)` answers each. */
async function room(t, { answer = () => ({ ok: true, status: 202, json: async () => ({ ok: true, cancel_state: 'pending' }) }), tasks = {} } = {}) {
    const cancels = [];
    t.after(closeTaskControlMenu);  // before the room takes its page away
    const made = helperRoom(t, () => ({ messages: [rootRow()] }), tasks, (url, init) => {
        const id = /^\/api\/tasks\/([^/]+)\/cancel$/.exec(url)?.[1];
        if (id) { cancels.push({ id, ...JSON.parse(init.body) }); return answer(cancels.at(-1)); }
        return tasks[url.split('/').at(-1)] instanceof Error ? Promise.reject(tasks[url.split('/').at(-1)]) : undefined;
    });
    const prior = globalThis.IntersectionObserver, body = new ElementStub('body', globalThis.document);
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    body.isConnected = true;
    globalThis.document.body = body;
    t.after(() => { globalThis.IntersectionObserver = prior; });
    await made.refresh();
    made.chat(said('a', 'I lead', 1));
    made.chat(said('b', 'I read', 2, lineage('b', 'writer', 'a')));
    const menu = () => collect(body, (node) => node?.dataset?.taskControl).map((node) => node.dataset.taskControl);
    const choose = (action) => press(collect(body, (node) => node?.dataset?.taskControl === action)[0]);
    const note = () => collect(body, (node) => node?.classList?.contains('ui-menu-note')).map((node) => node.textContent);
    return { ...made, cancels, body, menu, choose, note };
}

test('an older server states no controls, so no helper has a Stop; a newer one gives it to exactly the helper it names', async (t) => {
    const page = await room(t);
    page.state({ a: member('working'), b: member('working') });
    assert.deepEqual([page.stopOf('a'), page.stopOf('b')], [null, null]);
    page.state({ a: member('working', both('b')), b: member('working', { controls: [{ action: 'pause', target: 'b' }, { action: 'hurry', target: 'b' }] }) });
    assert.deepEqual([page.stopOf('a'), page.stopOf('b')], [null, null], 'another card\'s control, and doors a helper does not have');
    page.state({ a: member('working', both('a')), b: member('queued', { controls: [stopOf('b')] }) });
    assert.deepEqual([page.stopOf('a').textContent, page.stopOf('b').textContent], ['Stop this one…', 'Stop this one…']);
    press(page.stopOf('b'));
    // A helper alone now can lead a team before the press: the Stop takes that team too, so the menu always says it.
    const says = ['Its own subagents stop too, if it has any.'];
    assert.deepEqual([page.menu(), page.note()], [['stop_now'], says]);
    press(page.stopOf('a'));
    assert.deepEqual([page.menu(), page.note()], [['finalize', 'stop_now'], says]);
});

test('a lead without an offer never takes its helper\'s button, nor does the task; the button stays the same through every body', async (t) => {
    const page = await room(t);
    page.state({ a: member('working'), b: member('working', both('b')) });
    const button = page.stopOf('b');
    assert.ok(button);
    for (const tokens of [1, 2, 3]) {
        page.state({ a: member('working'), b: member('working', { ...both('b'), usage: { total_tokens: tokens } }) });
        assert.equal(page.stopOf('b'), button);
        assert.equal(page.stopOf('a'), null);
    }
    page.state({ a: member('working', both('a')), b: member('working', both('b')) });
    assert.notEqual(page.stopOf('a'), button);
    press(page.stopOf('a'));
    page.choose('stop_now');
    await settle();
    assert.deepEqual(page.cancels.map(({ id }) => id), ['a']);
    page.state({ a: member('working'), b: member('working', both('b')) });
    assert.deepEqual([page.stopOf('a'), page.stopOf('b')], [null, button], 'the lead\'s offer goes with its own button');
});

test('an outage takes the helper\'s Stop away and the next body brings it back', async (t) => {
    const page = await room(t);
    const body = { a: member('working'), b: member('working', both('b')) };
    page.state(body);
    press(page.stopOf('b'));
    page.offline();
    assert.equal(page.stopOf('b'), null);
    if (page.menu().length) page.choose('stop_now');
    await settle();
    assert.deepEqual(page.cancels, [], 'a menu left open sends nothing');
    page.online();
    page.state(body);
    assert.ok(page.stopOf('b'));
});

test('when both the Stop and the reading of the result are lost the button comes back, and a repeat is the same Stop', async (t) => {
    let lost = true;
    const tasks = { b: new Error('offline') };
    const page = await room(t, { tasks, answer: () => (lost ? Promise.reject(new Error('Failed to fetch'))
        : { ok: true, status: 202, json: async () => ({ ok: true, cancel_state: 'pending' }) }) });
    page.state({ a: member('working'), b: member('working', both('b')) });
    const chip = page.chip('b');
    press(page.stopOf('b'));
    page.choose('stop_now');
    assert.equal(page.stopOf('b').disabled, true);
    assert.match(page.chip('b'), /Cancelling/);
    await settle();
    assert.deepEqual([page.stopOf('b').disabled, page.chip('b')], [false, chip]);
    assert.match(toastMessages(page.body).join(), /Cancel failed: Failed to fetch/);
    lost = false;
    tasks.b = { task_id: 'b', status: 'running', cancel_state: 'pending' };
    press(page.stopOf('b'));
    page.choose('stop_now');
    await settle();
    assert.equal(page.cancels.length, 2);
    assert.equal(page.cancels[0].stop_action_id, page.cancels[1].stop_action_id);
    assert.match(page.chip('b'), /Cancelling/);
});

test('a Stop refused after another attempt began leaves that attempt its phase and its button', async (t) => {
    let answer;
    const page = await room(t, { answer: () => new Promise((resolve) => { answer = resolve; }) });
    const body = (attempt) => page.state({ a: member('working'), b: member('working', { ...both('b'), task_attempt: attempt, queue_attempt: attempt }) });
    body(1);
    press(page.stopOf('b'));
    page.choose('stop_now');
    page.record('b').controlEpisode = {};   // the state body told the card of the next attempt (noteControlQueue)
    body(2);
    answer({ ok: false, status: 503, json: async () => ({ error: 'busy' }) });
    await settle();
    body(2);
    assert.match(toastMessages(page.body).join(), /Cancel failed/);
    assert.deepEqual([page.stopOf('b').disabled, page.chip('b')], [false, 'Working']);
});

test('a refused Stop now leaves an accepted Wrap up as it was', async (t) => {
    let refuse = false;
    const tasks = { b: { task_id: 'b', status: 'running', cancel_state: 'pending', stop_policy: 'finalize_then_cancel', ...lineage('b', 'writer', 'a') } };
    const page = await room(t, { tasks, answer: () => (refuse ? { ok: false, status: 503, json: async () => ({ error: 'busy' }) }
        : { ok: true, status: 202, json: async () => ({ ok: true, cancel_state: 'pending' }) }) });
    page.state({ a: member('working'), b: member('working', both('b')) });
    press(page.stopOf('b'));
    page.choose('finalize');
    await settle();
    const chip = page.chip('b');
    assert.match(chip, /Finalizing/);
    refuse = true;
    tasks.b = new Error('offline');
    press(page.stopOf('b'));
    page.choose('stop_now');
    await settle();
    assert.deepEqual([page.chip('b'), page.stopOf('b').disabled], [chip, false]);
    press(page.stopOf('b'));
    assert.deepEqual(page.menu(), ['stop_now'], 'the Wrap up is not offered again');
    tasks.b = { task_id: 'b', status: 'running', ...lineage('b', 'writer', 'a') };
    page.choose('stop_now');
    await settle();
    assert.deepEqual([page.chip('b'), page.stopOf('b').disabled], ['Working', false], 'the record answered: it knows of no Wrap up any more');
});

test('a card that learns late that it is a helper asks for its buttons then', async (t) => {
    const page = await room(t);
    page.state({ a: member('working'), late: member('working', both('late')) });
    page.chat({ role: 'assistant', is_progress: true, narration: true, content: 'I start', text: 'I start', task_id: 'late', ts: at(3), task_attempt: 1 });
    assert.equal(page.stopOf('late'), null);
    page.chat(said('late', 'I go on', 4));
    assert.equal(page.stopOf('late')?.textContent, 'Stop this one…');
});

test('a helper stopped from another window settles from its stored result, with its own cause and no complaint', async (t) => {
    const page = await room(t, { answer: () => ({ ok: false, status: 404, json: async () => ({ error: 'not running' }) }),
        tasks: { b: { task_id: 'b', status: 'cancelled', reason_code: 'owner_cancelled', task_attempt: 1, updated_at: at(30), result: '', ...lineage('b', 'writer', 'a') } } });
    page.state({ [ROOT]: member('working'), a: member('working'), b: member('working', both('b')) });
    press(page.stopOf('b'));
    page.choose('stop_now');
    await settle();
    assert.equal(page.record('b').finished, true);
    assert.match(page.chip('b'), /Stopped/);
    assert.equal(page.record('b').childFailure !== undefined, true, 'told as a child\'s ending, not as a task\'s summary');
    assert.deepEqual([page.stopOf('b'), toastMessages(page.body)], [null, []]);
});
