import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
const door = source.slice(source.indexOf('async function revealQuotedSource('), source.indexOf('\nfunction freshProjectRow'));
function harness() {
    const calls = [], notices = [];
    const context = {
        projectNavigationGeneration: 0, state: { activePage: 'chat' }, canShow: true,
        pageNavigation: { capture: () => ({}) },
        page: { anchor: { state: 'found', task_id: '214a31b6', history_id: 'chat:42' } },
        window: { addEventListener: (name, fn) => { assert.equal(name, 'ouro:open-task'); context.listener = fn; } },
        showPage: async name => { calls.push(name); return context.canShow; },
        apiClient: { chatHistory: async ({ chatId, around }) => { calls.push(['read', chatId, around]); return context.page; } },
        fetchJson: async url => { calls.push(['registry', url]); return { projects: context.rooms || [] }; },
        openProjectPanel: async (room, { sourceReveal }) => {
            assert.equal(sourceReveal.page, context.page);
            calls.push(['project', room.id, sourceReveal.address, sourceReveal.current()]);
            return { state: 'found' };
        },
        drawn: new Set(),
        // `claim`: one on Main's reading, none: the reveal claims the navigation it begins in (chat_reply.js `reveal`).
        mainChat: { drawsSource: address => context.drawn.has(address), revealSource: async (address, claim, page) => {
            assert.equal(page, context.page, 'reuse the pre-read page');
            calls.push(['reveal', address, claim]); return { state: 'found' };
        } },
        closeProjectPanel: () => calls.push('main'),
        showToast: text => notices.push(text), tr: (_, english) => english,
    };
    vm.createContext(context); vm.runInContext(door, context);
    return { context, calls, notices, press: (id = '214a31b6', chatId = 1) => context.listener({ detail: { task_id: id, chat_id: chatId } }) };
}

test('the Dashboard door lands through the real task anchor and keeps the pre-read page', async () => {
    const { context, calls, notices, press } = harness();
    await press();
    assert.deepEqual(calls, ['chat', ['read', 1, 'task:214a31b6'], 'chat', ['reveal', 'task:214a31b6', undefined]]);
    assert.deepEqual(notices, []);
    calls.length = 0;
    await press('focus', 0);
    assert.deepEqual(calls, []);
    context.canShow = false;
    await press();
    assert.deepEqual(calls, ['chat']);
});

test('a known Project receives the exact task anchor; the request never falls back to Main', async () => {
    const { context, calls, notices, press } = harness();
    const room = { id: 'reference', chat_id: 4132, lifecycle: 'active' };
    context.rooms = [room];
    await press('214a31b6', 4132);
    assert.deepEqual(calls, [['registry', '/api/projects?chat_id=4132'], ['read', 4132, 'task:214a31b6'],
        ['project', 'reference', 'task:214a31b6', true]]);
    assert.deepEqual(notices, []);
    context.rooms = [{ ...room, chat_id: 4133 }];
    calls.length = 0;
    await press('214a31b6', 4132);
    assert.deepEqual(calls, [['registry', '/api/projects?chat_id=4132']]);
    assert.deepEqual(notices, ['This task is unavailable.']);
});

test('a card Main already draws is the destination without a read; Main lands on it itself', async () => {
    const { context, calls, notices, press } = harness();
    context.drawn.add('task:214a31b6');
    context.mainChat.revealSource = async (address, claim, page) => {
        calls.push(['reveal', address, claim, page]); return { state: 'found' };
    };
    await press();
    assert.deepEqual(calls, ['chat', 'chat', ['reveal', 'task:214a31b6', undefined, null]]);
    assert.deepEqual(notices, []);
});

test('missing, mismatched and failed task reads never land and explain unavailability', async () => {
    for (const anchor of [{ state: 'absent' }, { state: 'found', task_id: 'another' },
        { state: 'found', row_address: 'task:214a31b6', chat_id: 1 }, null]) {
        const { context, calls, notices, press } = harness();
        context.page = { anchor };
        await press();
        assert.equal(calls.some(call => call[0] === 'reveal'), false);
        assert.deepEqual(notices, ['This task is unavailable.']);
    }
    const { context, notices, press } = harness();
    context.apiClient.chatHistory = async () => { throw new Error('offline'); };
    await press();
    assert.deepEqual(notices, ['This task is unavailable.']);
});

test('row quotes still require both the exact row address and chat identity', async () => {
    for (const anchor of [
        { state: 'found', row_address: 'row:chat:42', chat_id: 1 },
        { state: 'found', row_address: 'row:chat:43', chat_id: 1 },
        { state: 'found', row_address: 'row:chat:42', chat_id: 2 },
        { state: 'found', task_id: '214a31b6', history_id: 'chat:42' },
    ]) {
        const { context, calls } = harness();
        context.page = { anchor };
        const result = await context.revealQuotedSource('row:chat:42', 1, () => true);
        const matches = anchor.row_address === 'row:chat:42' && anchor.chat_id === 1;
        assert.equal(result.state, matches ? 'found' : 'unknown');
        assert.equal(calls.some(call => call[0] === 'reveal'), matches);
    }
});

test('a jump is the navigation it was pressed in: one after the press drops it before any read or switch', async () => {
    const { context, calls } = harness();
    context.page = { anchor: { state: 'found', row_address: 'row:chat:42', chat_id: 1 } };
    const claim = context.revealQuotedSource.claim(true);  // begun at the press (chat_reply.js `jump`)
    assert.deepEqual([claim.navigation, claim.layer, context.projectNavigationGeneration], [1, null, 1]);
    assert.equal(context.revealQuotedSource.current(claim), true);
    context.projectNavigationGeneration += 1;  // a press in the sidebar while the room read the row's address
    for (const chatId of [1, 4132]) assert.equal(await context.revealQuotedSource('row:chat:42', chatId, () => true, null, claim), null);
    assert.deepEqual([calls, context.revealQuotedSource.current(claim)], [[], false]);
    // A claim still current (its own navigation's, or a door's it continues) lands as before.
    const result = await context.revealQuotedSource('row:chat:42', 1, () => true, null, context.revealQuotedSource.claim());
    assert.equal(result.state, 'found');
    assert.deepEqual(calls, [['read', 1, 'row:chat:42'], 'chat', ['reveal', 'row:chat:42', undefined]]);
});

test('navigation that changes during the pre-read cancels landing', async () => {
    const { context, calls, notices, press } = harness();
    context.apiClient.chatHistory = async () => { context.projectNavigationGeneration++; return context.page; };
    await press();
    assert.deepEqual(calls, ['chat']);
    assert.deepEqual(notices, []);
});
