import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { cardRowView, createRoomWork as mountRoomWork, hangUnderCapsules, latestRepresentedRoot, rowDetailLines, workCard } from '../modules/room_work.js';
import { createTimelineAnchors } from '../modules/chat_render_batch.js';
import { createHistoryReveal, protectedHistoryRows } from '../modules/chat_history_reveal.js';
import { createChatHistoryPager } from '../modules/chat_history.js';
import { createReviewHydrator, createReviewPresentationController, planReviewGroupFromTaskDetail, reviewGroupFromHistoryRow } from '../modules/review_presentation.js';
import { reconcileDelegatedItems } from '../modules/delegated_activity.js';
import { buildTimelineItemHtml } from '../modules/chat_activity.js';
import { markView } from '../modules/status_mark.js';
import { desiredLiveCardPhase } from '../modules/task_phase_chip.js';
import { emptyWorkState, reconcileWorkState, roomStatusView } from '../modules/work_status.js';
import { installDom, modelChromeOverlay, nextFrame, restoreDom } from './chat_dom_fixture.js';
import { createHostStart } from '../modules/host_starting_status.js';
import { createStateSnapshotSequencer } from '../modules/state_snapshots.js';
import { applyPayload, currentPayload, pendingMisses, setMissTransport, SCOPE_SEPARATOR, tx } from '../modules/i18n.js';
import { createTaskEpisodes, namedFacts } from '../modules/task_episodes.js';
import { SERVER_CASES, projection, room, work } from './work_fixture.js';
const work_ = work;  // a test-local name where `work` is a mounted list

function createRoomWork({ historyPager, surfaceRow, ...props }) {
    return mountRoomWork({ ...props, historyReveal: props.historyReveal || (historyPager && createHistoryReveal({
        pager: historyPager, feed: props.messagesDiv, reading: props.reading, records: props.liveCardRecords || new Map(),
        present: () => props.page.isConnected && !props.page.hidden, surface: surfaceRow,
    })) });
}

// The instance's work state for one room, from the works a test states (the server's shapes).
// The current complete, supervisor-ready read over an open socket: the only one that proves a room has no work.
const PROVEN = { latest: () => ({ supervisor_ready: true, works: [], works_complete: true }) };

function workState(works = [], activeRoom = null, chatId = 1) {
    return reconcileWorkState(emptyWorkState(), { supervisor_ready: true, ...projection(chatId, works, activeRoom) }, chatId);
}
const running = (id, extra = {}) => work({ activity_id: id, chat_id: 1, kind: 'managed_task' }, {
    controls: [{ action: 'wrap_up', target: id }, { action: 'hurry', target: id }, { action: 'pause', target: id },
        { action: 'stop', target: id, scope: 'cascade' }], ...extra });
const asking = (id, quizId) => work({ activity_id: id, chat_id: 1, kind: 'managed_task' }, { activity: 'waiting',
    release: 'owner', because: [{ code: 'owner_answer', text: 'Waiting for your answer' }],
    turn: [{ kind: 'question', task_id: id, quiz_id: quizId }], controls: [{ action: 'stop', target: id }] });
// A row's or the control's one mark, as painted: its shape and its hue.
const markOf = (node) => { const mark = node.querySelector('.status-mark'); return [mark.dataset.shape, mark.dataset.hue]; };

test('a Project keeps its latest represented root: an unfinished one first, never a child or a removed card', () => {
    const done = { root: { isConnected: true }, finished: true };
    const active = { root: { isConnected: true }, finished: false };
    const child = { root: { isConnected: true }, isSubagent: true };
    const removed = { root: { isConnected: false } };
    const folded = { root: { isConnected: true, hidden: true, dataset: { ts: '2000', episodeOf: 'active' } } };
    assert.equal(latestRepresentedRoot([done, active, child, removed, folded]), active);
    active.finished = true;
    assert.equal(latestRepresentedRoot([done, active, child]), active);
    assert.equal(latestRepresentedRoot([child, removed]), null);
});

test('the latest root follows the feed order within the same millisecond', () => {
    const card = (offset, tsTail = '') => ({ root: { isConnected: true,
        dataset: { ts: '1000', tsTail, historySource: 'progress', historyOffset: String(offset) } }, finished: true });
    const newer = card(500), older = card(100);
    assert.equal(latestRepresentedRoot([newer, older]), newer);
    const laterTail = card(20, '7'), earlierTail = card(900, '4');
    assert.equal(latestRepresentedRoot([laterTail, earlierTail]), laterTail, 'decimal time precedes append order');
});

test('a card\'s own words as a row keep the outcome\'s tone and dot; an unfinished card that leads nowhere is a ring', () => {
    const settled = (phase) => {
        const view = cardRowView(desiredLiveCardPhase({ finished: true }, phase), { settled: true });
        return [view.word, view.tone, markView(view)];
    };
    assert.deepEqual(settled('error'), ['Failed', 'failed', { shape: 'dot', hue: 'failed' }]);
    assert.deepEqual(settled('done'), ['Done', 'done', { shape: 'dot', hue: 'ok' }]);
    // Done with warnings succeeded (its word says the warnings); Stopped was someone's decision, neither good nor bad.
    assert.deepEqual(settled('warn'), ['Done with warnings', 'done', { shape: 'dot', hue: 'ok' }]);
    assert.deepEqual(settled('cancelled'), ['Stopped', 'stopped', { shape: 'dot', hue: 'neutral' }]);
    const ended = cardRowView({ phase: 'ended', text: 'No longer listed as active' }, { settled: true });
    assert.deepEqual([ended.tone, markView(ended)], ['ended', { shape: 'ring', hue: 'ink' }]);
    const unknown = cardRowView(desiredLiveCardPhase({}), {});
    assert.deepEqual([unknown.tone, markView(unknown)], ['unknown', { shape: 'ring', hue: 'ink' }]);
    assert.deepEqual(cardRowView({ phase: 'error', text: 'Failed', secondary: 'Finalizing…' }),
        { word: 'Failed', secondary: 'Finalizing…', tone: 'failed', mark: 'none', owner: false, outcome: 'error', focus: '' });
});

test('a work\'s row goes to its current episode\'s card, else another shown episode card; never a helper\'s', () => {
    const held = SERVER_CASES.held_continue.works[0];
    const card = (extra = {}) => ({ root: { isConnected: true, hidden: false }, ...extra });
    const current = card(), first = card(), helper = card({ isSubagent: true });
    assert.equal(workCard(held, new Map([['c', current], ['p', first]])), current);
    assert.equal(workCard(held, new Map([['p', first], ['h0', helper]])), first, 'the work\'s first card stands for it');
    assert.equal(workCard(held, new Map([['h0', helper]])), null, 'a helper card is never the work\'s place');
    assert.equal(workCard(held, new Map([['c', card({ root: { isConnected: true, hidden: true } })]])), null,
        'an earlier episode hidden under the chain\'s card is not shown');
    // A folded earlier episode keeps a hidden shell naming the card shown in its place: that card is the work\'s.
    const shell = card({ root: { isConnected: true, hidden: true, dataset: { episodeOf: 'mid' } } }), shown = card();
    assert.equal(workCard({ work_id: 'first' }, new Map([['first', shell], ['mid', shown]])), shown);
    const folded = card({ root: { isConnected: true, hidden: true, dataset: { episodeOf: 'later' } } });
    assert.equal(workCard({ work_id: 'first' }, new Map([['first', shell], ['mid', folded]])), null,
        'a shell folded under another shell lands nowhere');
    assert.equal(workCard({ work_id: 'first' }, new Map([['first', shell], ['mid', card({ isSubagent: true })]])), null,
        'a helper is never the place, folded or not');
});

// Both sheets under a bar (the work list, the consciousness chip's Shade) hang from one measure (DESIGN "Room work
// status"; owner 27.11, right-to-left variant A): from the status capsule's start to the bar's last control, mirrored.
test('a sheet hangs from the status capsule to the bar\'s last control either way; a lone title lends it the bar\'s end', () => {
    const rect = (left, right, top = 8, bottom = 40) => ({ left, right, top, bottom, width: right - left, height: bottom - top });
    const hang = (title, controls, direction = 'ltr') => {
        const written = {};
        const node = (box, listed = false) => ({ getBoundingClientRect: () => box, getClientRects: () => [box],
            closest: () => (listed ? {} : null) });
        const titleRow = { getBoundingClientRect: () => title, contains: () => false };
        // A 1000 px bar; a control inside an open list (the list's own rows) never counts as the bar's edge.
        const bar = { querySelector: () => titleRow, querySelectorAll: () => [...controls.map((box) => node(box)), node(rect(0, 1000), true)] };
        const anchor = { isConnected: true, getBoundingClientRect: () => rect(0, 1000, 0, 0),
            style: { setProperty: (name, value) => { written[name] = value; } } };
        const prior = globalThis.getComputedStyle;
        globalThis.getComputedStyle = () => ({ direction });
        try { hangUnderCapsules(bar, anchor); } finally { globalThis.getComputedStyle = prior; }
        return [written['--rw-left'], written['--rw-right'], written['--rw-top']];
    };
    // Left to right: from the status capsule's left edge to the last control's right edge, under the capsule; a
    // control leading the bar (a Project's named return) stays outside the span.
    assert.deepEqual(hang(rect(60, 300), [rect(16, 52), rect(700, 760), rect(768, 984)]), ['60px', '16px', '40px']);
    // Right to left, mirrored: from the last control's left edge to the status capsule's right edge (a measure from the
    // capsule's left edge to the controls' right one left a 2 px sheet here).
    assert.deepEqual(hang(rect(700, 940), [rect(948, 984), rect(16, 232), rect(240, 300)], 'rtl'), ['16px', '60px', '40px']);
    // A bar of its title alone: from the title to the bar's end, its left one right to left.
    assert.deepEqual(hang(rect(16, 300), []), ['16px', '0px', '40px']);
    assert.deepEqual(hang(rect(700, 984), [], 'rtl'), ['0px', '16px', '40px']);
});

test('the mounted list holds its order while open, settles ended work and only navigates to a question', async () => {
    const calls = [];
    const { prior, mount } = installDom(async (url, init) => {
        calls.push([String(url), init?.method || 'GET']);
        return { ok: true, json: async () => ({}) };
    });
    let shade = null;
    try {
        const doc = globalThis.document;
        const node = (className, parent) => { const el = doc.createElement('div'); el.className = className; parent.appendChild(el); return el; };
        const page = node('page', mount);
        const input = doc.createElement('textarea');
        input.id = 'chat-input'; // Main has the id; only namespaced Project inputs gain its mirror class.
        page.appendChild(input);
        const header = node('chat-page-header', page);
        // The product's bar: the title row (where the status goes) and the trailing commands (where it was).
        const titleRow = node('app-page-title-row', node('app-page-title-block', header));
        const group = node('app-page-actions ui-chrome-group', header);
        const badge = doc.createElement('span');
        badge.className = 'status-badge thinking';
        badge.textContent = 'Working';
        Object.assign(badge.dataset, { tone: 'live', mark: 'moving', owner: '', amber: '' });  // what setStatus writes
        group.appendChild(badge);
        const messages = node('chat-messages', page);
        let works = [running('t-run')];
        const reveals = [];
        shade = createRoomWork({
            page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { stick: true, cancel() {}, scroll() {} },
            works: () => workState(works, room('working')), liveCardRecords: new Map(), pendingSubmissions: new Map(),
            revealQuestion: async (...args) => { reveals.push(args); return true; },
        });
        // The status follows the room's title (1A) and its Shade hangs from the bar's bottom edge (one Shade).
        const trigger = titleRow.children.find((child) => child.classList.contains('rw-trigger'));
        assert.equal(group.children.some((child) => child.classList.contains('rw-trigger')), false);
        const anchor = header.children.find((child) => child.classList.contains('rw-shade-anchor'));
        const surface = anchor.children.find((child) => child.classList.contains('rw-surface'));
        assert.ok(surface.classList.contains('rw-shade'));
        assert.equal(surface.classList.contains('scroll-fade-y'), false);
        assert.ok(surface.querySelector('.rw-shade-body').classList.contains('scroll-fade-y'));
        const list = surface.querySelector('.rw-list');
        const ids = () => list.children.map((row) => row.dataset.id);
        assert.ok(trigger.contains(badge), 'the real status badge is the control’s word');
        assert.equal(trigger.dataset.tone, 'live');
        assert.equal(trigger.disabled, false);

        trigger.click();
        assert.equal(shade.isOpen(), true);
        assert.deepEqual(ids(), ['t-run']);
        // A question arriving while open joins at the end: order holds under the reader.
        works = [running('t-run'), asking('t-ask', 'q-ask')];
        shade.update(); nextFrame();
        assert.deepEqual(ids(), ['t-run', 't-ask']);
        // Each row's one mark: moving work in its word's ink, the owner's amber dot where the question waits.
        assert.deepEqual([markOf(list.children[0]), markOf(list.children[1])], [['moving', 'ink'], ['dot', 'owner']]);
        // Work that ends while open keeps its row, says so, and offers nothing.
        works = [asking('t-ask', 'q-ask')];
        shade.update(); nextFrame();
        const ended = list.children[0];
        assert.equal(ended.dataset.settled, '1');
        assert.equal(ended.dataset.tone, 'ended');
        assert.deepEqual(markOf(ended), ['ring', 'ink'], 'its outcome is not known here: a ring');
        assert.equal(ended.querySelectorAll('.status-mark').length, 1, 'one mark node, repainted in place');
        assert.equal(ended.children.find((child) => child.classList.contains('rw-more-slot')).children.length, 0);
        // View question goes to the exact waited question, closes the list and posts nothing.
        const verb = list.children[1].children.find((child) => child.classList.contains('rw-verb'));
        verb.children[0].click();
        await Promise.resolve();
        assert.deepEqual(reveals, [['t-ask', 'q-ask', { focus: 'question' }]]);
        assert.equal(shade.isOpen(), false);
        assert.ok(calls.every(([url, method]) => method === 'GET' && !url.includes('/api/decisions')), JSON.stringify(calls));
        // Closed, the list sorts again: the owner's turn first.
        works = [running('t-run'), asking('t-ask', 'q-ask')];
        trigger.click();
        assert.deepEqual(ids(), ['t-ask', 't-run']);
        // Reconcile ended-only Main membership before returning focus: a now-disabled
        // status trigger cannot be the keyboard owner's next place.
        works = [];
        shade.update(); nextFrame();
        assert.equal(shade.isOpen(), true);
        trigger.click();
        assert.equal(shade.isOpen(), false);
        assert.equal(trigger.disabled, true);
        assert.ok(doc.activeElement === input, 'closing an ended-only list returns focus to the composer');
    } finally {
        shade?.destroy();
        restoreDom(prior);
    }
});

// A Continue or a helper asks: View question goes to the task that asked, never the work's first root.
test('View question reaches the asking task of a work, not its first root', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade = null;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const group = node('div', 'app-page-actions ui-chrome-group', header);
        const badge = node('span', 'status-badge online', group);
        Object.assign(badge.dataset, { tone: 'wait', mark: 'still', owner: '1', amber: '' });
        const messages = node('div', 'chat-messages', page);
        const reveals = [];
        const asked = (taskId) => ({ ...asking('w-first', 'q-next'), episode: { task_id: 'c-next', live: true },
            turn: [{ kind: 'question', task_id: taskId, quiz_id: 'q-next' }] });
        let works = [asked('c-next')];
        shade = createRoomWork({
            page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { stick: true, cancel() {}, scroll() {} },
            works: () => workState(works, room('waiting')), liveCardRecords: new Map(), pendingSubmissions: new Map(),
            revealQuestion: async (...args) => { reveals.push(args); return true; },
        });
        const trigger = titleRow.children.find((child) => child.classList.contains('rw-trigger'));
        const list = header.children.find((child) => child.classList.contains('rw-shade-anchor')).children
            .find((child) => child.classList.contains('rw-surface')).querySelector('.rw-list');
        const ask = async () => {
            trigger.click();
            list.children[0].children.find((child) => child.classList.contains('rw-verb')).children[0].click();
            await Promise.resolve();
        };
        await ask();
        works = [asked('h-helper')];
        await ask();
        works = [asked('w-first')];
        await ask();
        assert.deepEqual(reveals.map((args) => args.slice(0, 2)),
            [['c-next', 'q-next'], ['h-helper', 'q-next'], ['w-first', 'q-next']]);
    } finally {
        shade?.destroy();
        restoreDom(prior);
    }
});

test('two questions of one work have two reachable rows: the work\'s row leads to one, a row of its own to the other', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade = null;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge online', node('div', 'app-page-actions ui-chrome-group', header));
        const messages = node('div', 'chat-messages', page);
        const first = { kind: 'question', task_id: 'w', quiz_id: 'q1' };
        const second = { kind: 'open_question', task_id: 'w', quiz_id: 'q2' };
        const reveals = [];
        let turn = [first, second];
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { stick: true, cancel() {}, scroll() {} },
            works: () => workState([{ ...asking('w', 'q1'), turn }],
                room('waiting', { turn: turn.map((item) => ({ work_id: 'w', ...item })) })),
            liveCardRecords: new Map(), pendingSubmissions: new Map(),
            revealQuestion: async (...args) => { reveals.push(args.slice(0, 2)); return true; } });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        trigger.click();
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        assert.deepEqual(list.children.map((el) => el.dataset.id).sort(), ['question:w:q2', 'w']);
        for (const id of ['w', 'question:w:q2']) {
            list.children.find((el) => el.dataset.id === id).children
                .find((child) => child.classList.contains('rw-verb')).children[0].click();
            await Promise.resolve();
        }
        assert.deepEqual(reveals, [['w', 'q1'], ['w', 'q2']]);
        // One question only: the work's row alone leads to it.
        turn = [first];
        trigger.click();
        trigger.click();
        assert.deepEqual(list.children.map((el) => el.dataset.id), ['w']);
    } finally { shade?.destroy(); restoreDom(prior); }
});

test('a known question keeps a door while its work is unconfirmed; a confirmed work keeps one door, no duplicate', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade = null;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge online', node('div', 'app-page-actions ui-chrome-group', header));
        const messages = node('div', 'chat-messages', page);
        const item = { kind: 'open_question', task_id: 'w', quiz_id: 'q1' };
        const reveals = [];
        let confirmed = true;
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { stick: true, cancel() {}, scroll() {} },
            works: () => workState([{ ...running('w'), turn: [item], confirmed }],
                room('working', { turn: [{ work_id: 'w', ...item }] })),
            liveCardRecords: new Map(), pendingSubmissions: new Map(),
            revealQuestion: async (...args) => { reveals.push(args.slice(0, 2)); return true; } });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const shut = () => { if (trigger.getAttribute('aria-expanded') === 'true') trigger.click(); };
        const doors = async () => {
            shut();
            trigger.click();
            const pills = list.children.map((row) => [row.dataset.id, row.children
                .find((child) => child.classList.contains('rw-verb'))?.children
                .find((child) => child.classList.contains('rw-pill-question'))]).filter(([, pill]) => pill);
            for (const [, pill] of pills) { pill.click(); await Promise.resolve(); }
            shut();
            return pills.map(([id]) => id);
        };
        // Confirmed: the work's own row is the one door to its question.
        assert.deepEqual(await doors(), ['w']);
        // Unconfirmed: the work's row offers no way there, so the question's own row is its door.
        confirmed = false;
        assert.deepEqual(await doors(), ['question:w:q1']);
        assert.deepEqual(reveals, [['w', 'q1'], ['w', 'q1']]);
    } finally { shade?.destroy(); restoreDom(prior); }
});

test('a question row\'s name leads to its question, never to a history read; a work row\'s name still reads its task', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade = null;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge thinking', node('div', 'app-page-actions ui-chrome-group', header));
        const messages = node('div', 'chat-messages', page);
        const asked = [], reveals = [];
        const historyPager = { pageOf: () => 'replay:recent', revisit: async () => ({ status: 'applied' }),
            around: async (address) => { asked.push(address); return { status: 'anchor', anchor: { state: 'absent', task_id: address.slice(5) } }; } };
        const item = { kind: 'open_question', task_id: 't-ended', quiz_id: 'format' };
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { stick: false, cancel() {}, scroll() {}, claim: () => () => true }, historyPager,
            captureVisibleTimelineAnchor: () => null,
            works: () => workState([running('t-run')], room('working', { turn: [item] })),
            liveCardRecords: new Map(), pendingSubmissions: new Map(),
            revealQuestion: async (...args) => { reveals.push(args); return true; } });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const main = (id) => list.children.find((el) => el.dataset.id === id).querySelector('.rw-main');
        const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
        trigger.click();
        assert.equal(main('question:t-ended:format').dataset.target, 'question');
        assert.match(main('question:t-ended:format').getAttribute('aria-label'), /^View question: /);
        main('question:t-ended:format').click();
        await settle();
        assert.deepEqual([reveals, asked], [[['t-ended', 'format', { focus: 'question' }]], []]);
        // A work row's name still reads the page around its task.
        trigger.click();
        main('t-run').click();
        await settle();
        assert.deepEqual(asked, ['task:t-run']);
        assert.equal(reveals.length, 1);
    } finally { shade?.destroy(); restoreDom(prior); }
});

// DESIGN "Room work status": after Continue a Project's one card stands at the current episode, Main's portal at the
// original request. A row goes to where its card stands, and a hidden earlier shell never takes the keyboard.
test('a continued work\'s row reads its current episode in a Project and its own id in Main; the shown card\'s Details take focus', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    const shades = [];
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const run = async (asPanel, loaded, portal = false) => {
            let page, badge, messages;
            const holder = node('div', 'holder', mount);
            if (asPanel) ({ page, badge, messages } = projectRoom(holder));
            else {
                page = node('div', 'page', holder);
                const header = node('div', 'chat-page-header', page);
                node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
                badge = node('span', 'status-badge thinking', node('div', 'app-page-actions ui-chrome-group', header));
                messages = node('div', 'chat-messages', page);
            }
            const asked = [], focused = [];
            const card = (id, shown) => {
                const root = node('div', 'chat-live-card', messages), disclosure = node('button', 'details', root);
                root.dataset.taskId = id;
                if (portal) root.dataset.portal = '1';
                root.hidden = !shown;
                disclosure.getClientRects = () => (shown && !portal ? [{}] : []);
                disclosure.focus = () => focused.push(`${id}:details`);
                root.focus = () => focused.push(`${id}:card`);
                return { root, disclosureEl: disclosure };
            };
            const records = new Map();
            if (loaded) { records.set('t-first', card('t-first', false)); records.set('t-cur', card('t-cur', true)); }
            const historyPager = { pageOf: () => 'replay:recent', revisit: async () => ({ status: 'applied' }),
                around: async (address) => { asked.push(address); return { status: 'anchor', anchor: { state: 'absent' } }; } };
            const shade = createRoomWork({ page, asPanel, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
                reading: { stick: false, cancel() {}, scroll() {}, claim: () => () => true }, historyPager,
                captureVisibleTimelineAnchor: () => null,
                works: () => workState([running('t-first', { episode: { task_id: 't-cur', live: true } })], room('working')),
                liveCardRecords: records, pendingSubmissions: new Map() });
            shades.push(shade);
            holder.querySelector('.rw-trigger').click();
            const list = holder.querySelector('.rw-list');
            list.children.find((el) => el.dataset.id === 't-first').querySelector('.rw-main').click();
            await new Promise((resolve) => setTimeout(resolve, 0));
            return { asked, focused };
        };
        // A Project reads the page of the card it shows; a confirmed absent of a live episode falls back to the work's
        // own message (here absent too: the row then says none of it is saved in this chat).
        assert.deepEqual((await run(true, false)).asked, ['task:t-cur', 'task:t-first'],
            'a Project reads the card it shows, then the work\'s own message when none of the episode is saved');
        assert.deepEqual((await run(false, false)).asked, ['task:t-first'], 'Main keeps its portal\'s place: the work\'s own id');
        assert.deepEqual((await run(true, true)).focused, ['t-cur:details'], 'the shown card\'s Details, never the hidden shell\'s');
        assert.deepEqual((await run(false, true)).focused, ['t-cur:details'], 'a native Main card has its own keyboard Details');
        assert.deepEqual((await run(false, true, true)).focused, ['t-cur:card'], 'a Main portal has no keyboard Details');
    } finally { shades.forEach((shade) => shade.destroy()); restoreDom(prior); }
});

// DESIGN "Room work status": the current episode\'s card may be let go with its page while an earlier episode\'s shell,
// folded under a shown successor, stays. The row then leads to that successor without reading history and takes the
// keyboard to its own Details; no row lands on a hidden shell, the Project\'s latest one included.
test('a work whose current card left the page goes to the card its folded earlier episode stands under, without a read', async () => {
    const { prior, mount } = installDom(async () => ({ ok: false, json: async () => ({}) }));
    const shades = [];
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const holder = node('div', 'holder', mount);
        const { page, badge, messages } = projectRoom(holder);
        const focused = [], asked = [];
        const card = (id, shown) => {
            const root = node('div', 'chat-live-card', messages), disclosure = node('button', 'details', root);
            root.dataset.taskId = id;
            root.hidden = !shown;
            disclosure.getClientRects = () => (shown ? [{}] : []);
            disclosure.focus = () => focused.push(`${id}:details`);
            root.focus = () => focused.push(`${id}:card`);
            return { root, disclosureEl: disclosure };
        };
        const first = card('t-first', false), mid = card('t-mid', true);
        first.root.dataset.episodeOf = 't-mid';
        const shade = createRoomWork({ page, asPanel: true, statusBadge: badge, messagesDiv: messages,
            ws: { isConnected: () => false },  // offline: no read could answer
            reading: { stick: false, cancel() {}, scroll() {}, claim: () => () => true },
            historyPager: { pageOf: () => null, revisit: async () => ({}),
                around: async (address) => { asked.push(address); return { status: 'error' }; } },
            captureVisibleTimelineAnchor: () => null,
            works: () => workState([running('t-first', { episode: { task_id: 't-cur', live: true } })], room('working')),
            liveCardRecords: new Map([['t-first', first], ['t-mid', mid]]), pendingSubmissions: new Map() });
        shades.push(shade);
        holder.querySelector('.rw-trigger').click();
        const row = holder.querySelector('.rw-list').children.find((el) => el.dataset.id === 't-first');
        assert.equal(row.querySelector('.rw-main').dataset.target, 'card', 'the row names a card on screen, not a history lookup');
        row.querySelector('.rw-main').click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual([asked, focused], [[], ['t-mid:details']], 'no read; the shown successor\'s Details take the keyboard');
        assert.deepEqual(focused.filter((at) => at !== 't-mid:details'), [], 'neither hidden shell is ever a landing');
    } finally { shades.forEach((shade) => shade.destroy()); restoreDom(prior); }
});

// DESIGN "Room work status": the room reads history around the work's first message. A Project's live episode can
// stand before any of its rows are saved: the row's read that confirmed none of it here falls back to the work's own
// first message under the same gesture — never a read that could not tell, and never over a navigation that came between.
test('a live episode with no saved row yet falls back to the work\'s own message; an unknown read is not re-asked and a superseded gesture keeps its own landing', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    const shades = [];
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const settle = async () => { for (let i = 0; i < 4; i++) await new Promise((resolve) => setTimeout(resolve, 0)); };
        const run = async (answer, superseded = false) => {
            let page, badge, messages;
            const holder = node('div', 'holder', mount);
            ({ page, badge, messages } = projectRoom(holder));
            const asked = [], focused = [];
            // The work's card is drawn nowhere: its current episode's root was let go with the page that held it.
            const goneRoot = node('div', 'chat-live-card', node('div', 'away', holder));
            goneRoot.remove();
            // Another work with its card drawn: its row navigates at once, and a press on it between the two reads
            // is the gesture this lookup must not take over.
            const otherRoot = node('div', 'chat-live-card', messages);
            otherRoot.dataset.taskId = 't-other';
            const otherDisclosure = node('button', 'details', otherRoot);
            otherDisclosure.getClientRects = () => [{}];
            otherDisclosure.focus = () => focused.push('t-other:details');
            // The page the fallback read draws: the work's own first message, in this room once that read drew it.
            const firstRow = node('div', 'chat-bubble user', holder);
            firstRow.dataset.taskId = 't-first';
            firstRow.focus = () => focused.push('work:first-message');
            let supersedeNow = null;
            const historyPager = { pageOf: () => 'replay:recent', revisit: async () => ({ status: 'applied' }),
                around: async (address) => {
                    asked.push(address);
                    if (address === 'task:t-first' && supersedeNow) supersedeNow();
                    const drawn = answer(address);
                    if (address === 'task:t-first' && drawn?.status === 'applied') messages.appendChild(firstRow);
                    return drawn;
                } };
            const shade = createRoomWork({ page, asPanel: true, statusBadge: badge, messagesDiv: messages,
                ws: { isConnected: () => true },
                reading: { stick: false, cancel() {}, scroll() {}, claim: () => () => true }, historyPager,
                captureVisibleTimelineAnchor: () => null,
                works: () => workState([running('t-first', { episode: { task_id: 't-cur', live: true } }),
                    running('t-other')], room('working')),
                liveCardRecords: new Map([['t-cur', { root: goneRoot }], ['t-other', { root: otherRoot, disclosureEl: otherDisclosure }]]),
                pendingSubmissions: new Map() });
            shades.push(shade);
            holder.querySelector('.rw-trigger').click();
            const list = holder.querySelector('.rw-list');
            const rowOf = (id) => list.children.find((el) => el.dataset.id === id);
            if (superseded) supersedeNow = () => rowOf('t-other').querySelector('.rw-main').click();
            rowOf('t-first').querySelector('.rw-main').click();
            await settle();
            return { asked, focused, rowOf };
        };
        const absent = { status: 'anchor', anchor: { state: 'absent' } };
        const drawn = { status: 'applied', anchor: { state: 'found', history_id: 'r-first' } };
        // The episode's read confirmed none of it here: the same gesture reads the work's own first message and lands there.
        assert.deepEqual((await run((address) => (address === 'task:t-cur' ? absent : drawn))).asked,
            ['task:t-cur', 'task:t-first'], 'a confirmed absent falls back to the work\'s own message');
        assert.deepEqual((await run((address) => (address === 'task:t-cur' ? absent : drawn))).focused,
            ['work:first-message'], 'the fallback lands on the work\'s message, not on a told-absent row');
        // A read that could not tell is not retried under the same press.
        assert.deepEqual((await run(() => ({ status: 'error', error: new Error('the read could not tell') }))).asked,
            ['task:t-cur'], 'an unknown read answers once; the fallback is only for a confirmed absent');
        // A navigation that came between the two reads keeps its own landing; the dropped lookup takes over nothing.
        const between = await run((address) => (address === 'task:t-cur' ? absent : drawn), true);
        assert.deepEqual(between.asked, ['task:t-cur', 'task:t-first']);
        assert.deepEqual(between.focused, ['t-other:details'], 'the superseding gesture\'s landing stands');
        // Both reads confirmed none: the answer holds, and a press opens the row's details instead of asking again.
        const neither = await run(() => absent);
        neither.rowOf('t-first').querySelector('.rw-main').click();
        await settle();
        assert.deepEqual(neither.asked, ['task:t-cur', 'task:t-first'], 'a confirmed answer holds while the work\'s facts stay');
    } finally { shades.forEach((shade) => shade.destroy()); restoreDom(prior); }
});

test('a question row says its own words as long as its turn item makes the row, read or no read', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade = null;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge', node('div', 'app-page-actions ui-chrome-group', header));
        const messages = node('div', 'chat-messages', page);
        const item = { kind: 'open_question', task_id: 't-ended', quiz_id: 'format' };
        const asked = { task_id: 't-ended', quiz_id: 'format', quiz_state: 'open', question: 'Which output format?' };
        const read = (turn, questions) => ({ supervisor_ready: true, works: [], works_complete: true,
            rooms: { 1: room('idle', { turn }) }, current_questions: questions });
        let state = reconcileWorkState(emptyWorkState(), read([item], [asked]), 1);
        // The page's newest body is gone (a retire or a failed read): the row's words never came from it.
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { cancel() {}, scroll() {} }, works: () => state, stateSnapshots: { latest: () => null },
            liveCardRecords: new Map(), pendingSubmissions: new Map() });
        titleRow.children.find((el) => el.classList.contains('rw-trigger')).click();
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const names = () => list.children.filter((el) => el.dataset.id?.startsWith('question:'))
            .map((el) => el.querySelector('.rw-name').textContent);
        assert.deepEqual(names(), ['Which output format?']);
        // A body that still lists the item but did not carry its row keeps the row the item came with.
        state = reconcileWorkState(state, read([item], []), 1);
        shade.update(); nextFrame();
        assert.deepEqual(names(), ['Which output format?']);
        // The item gone, its words go with it: nothing holds a row for a question the turn no longer lists.
        state = reconcileWorkState(state, read([], []), 1);
        assert.equal(state.questions.size, 0);
        // An item that never had its row says what the item itself says: an answer whose delivery is unknown is
        // not an unanswered question (a carried item across a read with a gap).
        state = reconcileWorkState(emptyWorkState(), read([{ ...item, quiz_id: 'sent', code: 'delivery_unknown' }, item], []), 1);
        shade.update(); nextFrame();
        const words = Object.fromEntries(list.children.filter((el) => el.dataset.id?.startsWith('question:'))
            .map((el) => [el.dataset.id, el.querySelector('.rw-word').textContent]));
        assert.deepEqual(words, { 'question:t-ended:sent': 'Answer recorded · delivery unknown',
            'question:t-ended:format': 'Unanswered' });
    } finally { shade?.destroy(); restoreDom(prior); }
});

// A progress card can be painted before the slow projection lists the work that answers the same send.
test('a pending send keeps its slot until its work is listed; the work takes the same node, never a ghost', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const group = node('div', 'app-page-actions ui-chrome-group', header);
        const badge = node('span', 'status-badge thinking', group);
        const messages = node('div', 'chat-messages', page);
        let works = [];
        const records = new Map();
        const pending = new Map([['send-1', { timestamp: 1000 }]]);
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: messages,
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(works), liveCardRecords: records, pendingSubmissions: pending });
        const trigger = titleRow.children.find(el => el.classList.contains('rw-trigger'));
        const list = header.children.find(el => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const turns = () => list.children.filter(el => el.dataset.id === 'turn-1');
        trigger.click();
        const card = node('div', 'chat-live-block', messages);
        records.set('turn-1', { root: card, groupId: 'turn-1', phase: 'working' });
        // The send's own row takes the slot until the work that answers it is listed.
        work.update(); nextFrame();
        const sendRow = list.children.find(el => el.dataset.id === 'pending:send-1');
        assert.ok(sendRow, 'the owner\'s own unconfirmed send has its row');
        works = [work_({ activity_id: 'turn-1', kind: 'direct_chat', chat_id: 1, client_message_id: 'send-1' })];
        pending.clear();
        work.update(); nextFrame();
        const existing = turns()[0];
        assert.equal(turns().length, 1, 'the send and its work converge to one tracked view');
        assert.equal(existing, sendRow, 'the work takes the send\'s own node and slot');
        assert.equal(existing.dataset.settled, '0');
        assert.equal(existing.querySelector('.rw-main').dataset.target, 'card', 'the listed work goes to its card');
        trigger.click(); trigger.click();
        assert.equal(turns().length, 1, 'reopening leaves no orphan Working row');
        assert.equal(turns()[0].dataset.settled, '0');
    } finally { work?.destroy(); restoreDom(prior); }
});

test('a work the server lists but cannot confirm keeps its Stop; a work kept from an incomplete body offers nothing', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade = null;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge', node('div', 'app-page-actions ui-chrome-group', header));
        const messages = node('div', 'chat-messages', page);
        // The server's own shape for an unconfirmed member: unknown, unconfirmed, and still its Stop.
        const unknown = work_({ activity_id: 't-unknown', chat_id: 1, kind: 'managed_task' }, { activity: 'unknown',
            confirmed: false, controls: [{ action: 'stop', target: 't-unknown', scope: 'cascade' }] });
        let state = workState([unknown], room('unknown'));
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { cancel() {}, scroll() {} }, works: () => state, liveCardRecords: new Map(), pendingSubmissions: new Map() });
        titleRow.children.find((el) => el.classList.contains('rw-trigger')).click();
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const row = () => list.children.find((el) => el.dataset.id === 't-unknown');
        const more = () => row().children.find((el) => el.classList.contains('rw-more-slot')).children.length;
        assert.equal(row().dataset.tone, 'unknown');
        assert.equal(more(), 1, 'the server offers Stop for work it lists, confirmed or not');
        // The next body is incomplete and omits it: the row stays unconfirmed, with nothing to press.
        state = reconcileWorkState(state, { supervisor_ready: true, ...projection(1, [], null, false) }, 1);
        shade.update(); nextFrame();
        assert.equal(row().dataset.tone, 'unknown');
        assert.equal(more(), 0, 'a work no current body lists has no controls');
    } finally { shade?.destroy(); restoreDom(prior); }
});

test('a row names its card\'s coined name first, then its work\'s own name; a host not ready leaves every row unknown', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade = null;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge', node('div', 'app-page-actions ui-chrome-group', header));
        const messages = node('div', 'chat-messages', page);
        const card = node('div', 'chat-live-block', messages);
        const record = { root: card, groupId: 't-run', suggestedName: 'Compare the cited pages' };
        let ready = true, workName = 'Source comparison';
        const pendingSuggestedNames = new Map();
        let runTitle, workAttempt = 1;
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { cancel() {}, scroll() {} }, works: () => reconcileWorkState(emptyWorkState(), {
                ...projection(1, [running('t-run', { name: workName })], room('working')), supervisor_ready: true,
                active_chat_activities: [{ activity_id: 't-run', task_attempt: workAttempt, run_title: runTitle }],
            }, 1), liveCardRecords: new Map([['t-run', record]]), pendingSubmissions: new Map(),
            hostReady: () => ready, pendingSuggestedNames });
        titleRow.children.find((el) => el.classList.contains('rw-trigger')).click();
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const row = () => list.children.find((el) => el.dataset.id === 't-run');
        const name = () => row().querySelector('.rw-name').textContent;
        const more = () => row().children.find((el) => el.classList.contains('rw-more-slot')).children.length;
        // The card's coined name is the newest: the server's work name may still lag behind it.
        assert.equal(name(), 'Compare the cited pages');
        record.suggestedName = '';
        shade.update(); nextFrame();
        assert.equal(name(), 'Source comparison', 'without a coined name, the work\'s own name');
        assert.deepEqual([row().dataset.tone, more()], ['live', 1]);
        // A host that is not ready proves nothing current: the row stays, unknown and with nothing to press.
        ready = false;
        shade.update(); nextFrame();
        assert.deepEqual([row().dataset.tone, more()], ['unknown', 0]);
        ready = true;
        shade.update(); nextFrame();
        assert.deepEqual([row().dataset.tone, more()], ['live', 1]);
        // A task_named may arrive while the room still has neither a card name nor a named census row.
        setMissTransport(() => Promise.resolve(null));
        applyPayload({ language: 'ru', english: false, entries: { 'code:task.title.own_time': { text: 'Своё время' } } });
        workName = '';
        // Before the first census name, the notification's own stamped words are still usable.
        pendingSuggestedNames.set('t-run', namedFacts(undefined, 'Own time', undefined, false, { own_time_title: true }));
        shade.update(); nextFrame();
        assert.equal(name(), 'Своё время');
        workName = 'Own time';
        // Now the unnumbered notification cannot vouch for the origin of census work.name.
        shade.update(); nextFrame();
        assert.equal(name(), 'Own time');
        runTitle = { text: 'Own time', task_attempt: 1, own_time_title: true };
        shade.update(); nextFrame();
        assert.equal(name(), 'Своё время');
        workAttempt = 2;
        shade.update(); nextFrame();
        assert.equal(name(), 'Own time', 'another attempt cannot lend its host provenance');
        runTitle = { text: 'Own time', task_attempt: 2 };  // identical, but authored
        shade.update(); nextFrame();
        assert.equal(name(), 'Own time');
        workName = '';
        runTitle = undefined;
        shade.update(); nextFrame();
        assert.equal(name(), 'Own time', 'an old early stamp cannot name a resumed attempt as a host title');
        pendingSuggestedNames.set('t-run', namedFacts(pendingSuggestedNames.get('t-run'), 'Own time'));
        shade.update(); nextFrame();
        assert.equal(name(), 'Own time');
    } finally { applyPayload({ language: '', english: true, entries: {} }); shade?.destroy(); restoreDom(prior); }
});

// What the status control draws, in order: its hidden nodes and the words kept for its name (.rw-sr) draw nothing.
const drawnIn = (trigger) => trigger.children.filter((el) => !el.hidden && !el.classList.contains('rw-sr'));

test('the one mark after the word is the room\'s shape, in the owner\'s hue while the owner\'s move stands, Online\'s own dot at rest', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const group = node('div', 'app-page-actions ui-chrome-group', header);
        const badge = node('span', 'status-badge thinking', group);
        const messages = node('div', 'chat-messages', page);
        const works = [work_({ activity_id: 't-q', kind: 'managed_task', chat_id: 1 }, { activity: 'queued' }), asking('t-ask', 'q-1')];
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: messages,
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(works, room('queued')), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        const trigger = titleRow.children.find(el => el.classList.contains('rw-trigger'));
        // The word leads and its one mark ends the control: no caret and no ⋯ follow it (owner 25.12.2026).
        const mark = trigger.children.find(el => el.classList.contains('status-mark'));
        assert.equal(mark.getAttribute('aria-hidden'), 'true', 'the mark is drawn; the word and the note say it');
        const waitNote = trigger.children.find(el => el.classList.contains('rw-sr'));
        // The producer (work_status.roomStatusView) hands its view through setStatus: word, tone, mark and the
        // owner's move together, as chat.js writes them.
        const name = () => trigger.getAttribute('aria-label');
        const paint = (view) => {
            badge.textContent = view.text;
            badge.title = view.title || '';  // a failed start's cause (chat.js setStatus), the list's Details
            Object.assign(badge.dataset, { tone: view.tone, mark: view.mark, owner: view.owner ? '1' : '', amber: view.amber,
                step: view.step || '' });
            work.update(); nextFrame();
            return [trigger.dataset.tone, mark.hidden ? 'hidden' : mark.dataset.shape, mark.dataset.hue,
                waitNote.hidden ? '' : waitNote.textContent];
        };
        const inRoom = (activity, extra = {}) => ({ ...emptyWorkState(), room: room(activity, extra) });
        const question = { turn: [{ kind: 'question', task_id: 't-ask', quiz_id: 'q-1' }] };
        const action = { turn: [{ kind: 'action', task_id: 't-q' }] };
        // Before the producer's first answer (no tone on the badge) the control never claims Online.
        work.update(); nextFrame();
        assert.deepEqual([trigger.dataset.tone, mark.hidden], ['offline', true]);
        // The work's shape in the word's ink: it moves, holds still, stands paused, is unconfirmed.
        assert.deepEqual(paint(roomStatusView(inRoom('working'))), ['live', 'moving', 'ink', '']);
        assert.deepEqual(paint(roomStatusView(inRoom('queued'))), ['queued', 'still', 'ink', '']);
        assert.deepEqual(paint(roomStatusView(inRoom('waiting'))), ['held', 'still', 'ink', '']);
        assert.deepEqual(paint(roomStatusView(inRoom('paused'))), ['held', 'pause', 'ink', ''], 'a Pause is not the owner\'s move');
        assert.deepEqual(paint(roomStatusView(inRoom('unknown'))), ['unknown', 'ring', 'ink', '']);
        // Something waits for the owner: moving work keeps its shape in the owner's hue, anything else is the amber
        // dot in the mark's place, beside any word, said in words too.
        assert.deepEqual(paint(roomStatusView(inRoom('working', question))),
            ['live', 'moving', 'owner', 'A question waits for your answer'], 'Working keeps its word and ink');
        assert.deepEqual(drawnIn(trigger), [badge, mark], 'the note is said, not drawn');
        assert.equal(name(), 'Working · A question waits for your answer', 'the control\'s name says the status, then what waits');
        assert.deepEqual(paint(roomStatusView(inRoom('queued', question))), ['queued', 'dot', 'owner', 'A question waits for your answer']);
        assert.deepEqual(paint(roomStatusView(inRoom('paused', action))), ['held', 'dot', 'owner', 'Something here waits for you']);
        // The word already says it: the amber dot beside the amber word, and no note repeats it.
        assert.deepEqual(paint(roomStatusView(inRoom('waiting', question))), ['wait', 'dot', 'owner', '']);
        assert.equal(name(), 'Waiting for your answer', 'said once');
        // At rest the room says Online beside its green dot; the client's own facts lay their marks over the room.
        assert.deepEqual(paint(roomStatusView(emptyWorkState())), ['online', 'dot', 'ok', '']);
        // A question whose work ended keeps the room the owner's turn: Online stands beside the owner's dot, said in words.
        const unanswered = { turn: [{ kind: 'open_question', task_id: 't-ask', quiz_id: 'q-1' }] };
        assert.deepEqual(paint(roomStatusView(inRoom('idle', unanswered))),
            ['online', 'dot', 'owner', 'An unanswered question is here']);
        assert.deepEqual(paint(roomStatusView(inRoom('working', question), { connected: false })), ['offline', 'ring', 'ink', '']);
        assert.deepEqual(paint(roomStatusView(emptyWorkState(), { ready: false })), ['starting', 'hidden', 'ink', '']);
        // A failed start says its word and cause beside its red dot, its list heading with the failure and Restart. A
        // question still waiting there keeps the owner's dot instead (DESIGN "One mark per place": the owner's move
        // comes first, then an outcome), said in words too, and the failure's word, cause and Restart stay.
        const failedStart = { ready: false, boot: { phase: 'failed', dialogue_ready: true, steps: [],
            error: 'Supervisor init failed: boot dependency refused' } };
        const failure = header.querySelector('.rw-failure');
        assert.deepEqual(paint(roomStatusView(emptyWorkState(), failedStart)), ['failed', 'dot', 'failed', '']);
        assert.deepEqual(paint(roomStatusView(inRoom('idle', unanswered), failedStart)),
            ['failed', 'dot', 'owner', 'An unanswered question is here']);
        assert.deepEqual([badge.textContent, badge.dataset.step, trigger.disabled],
            ['Start failed', failedStart.boot.error, false]);
        assert.deepEqual([failure.hidden, failure.querySelector('.rw-failure-lead').textContent,
            failure.querySelector('.btn').textContent, failure.querySelector('.ui-result-details').textContent],
            [false, 'Ouroboros could not finish starting.', 'Restart', failedStart.boot.error]);
        assert.deepEqual(paint(roomStatusView(emptyWorkState(), { sending: true })), ['live', 'moving', 'ink', '']);
        assert.deepEqual(paint(roomStatusView(inRoom('working'), { stopping: 'finalize' })), ['live', 'moving', 'ink', '']);
        // One mark node throughout, repainted in place.
        assert.equal(trigger.children.filter(el => el.classList.contains('status-mark')).length, 1);
        assert.equal(trigger.children.find(el => el.classList.contains('status-mark')), mark);
    } finally { work?.destroy(); restoreDom(prior); }
});

// DESIGN "Shell" on a phone (375 px), where the bar leaves the status about 90 px: a preparing room's start step goes
// first, then the word whole; the mark stays and the control's name keeps the whole status (touch has no hover).
test('on a phone-width bar a preparing room drops its start step before its word, and the name keeps both', () => {
    const css = readFileSync(new URL('../room_work.css', import.meta.url), 'utf8');
    for (const rule of ['.status-badge[data-step]:not([data-step=""])::after { content: " · " attr(data-step); }',
        '.rw-trigger[data-step="off"] .status-badge::after { content: none; }',
        '.rw-trigger[data-word="off"] .status-badge { display: none; }']) assert.ok(css.includes(rule), rule);
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }), { windowEvents: true });
    let work, resized = null;
    try {
        globalThis.ResizeObserver = class { constructor(fn) { resized = fn; } observe() {} disconnect() {} };
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge thinking', node('div', 'app-page-actions ui-chrome-group', header));
        // Those rules at 7 px a character: the step shows unless the control drops it, the word unless the control
        // drops it whole, and the badge clips at the width the bar leaves it.
        let space = 600, measured = 0;
        const shown = () => {
            const off = badge.parentNode.dataset;
            if (off.word === 'off') return '';
            return badge.textContent + (badge.dataset.step && off.step !== 'off' ? ` · ${badge.dataset.step}` : '');
        };
        Object.defineProperty(badge, 'scrollWidth', { get: () => { measured += 1; return 7 * shown().length; } });
        Object.defineProperty(badge, 'clientWidth', { get: () => Math.min(7 * shown().length, space) });
        Object.defineProperty(titleRow, 'clientWidth', { get: () => space });
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page), search: { open() {} },
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        const trigger = titleRow.children.find(el => el.classList.contains('rw-trigger'));
        const paint = (state, options) => {
            const view = roomStatusView(state, options);
            badge.textContent = view.text;
            Object.assign(badge.dataset, { tone: view.tone, mark: view.mark, owner: view.owner ? '1' : '', amber: view.amber,
                step: view.step || '' });
            badge.statusTitle = view.stepSource ? { source: `${view.wordSource} · ${view.stepSource}` } : null;
            work.update(); nextFrame();
            return [shown(), trigger.title];
        };
        const resize = (width) => { space = width; resized([{ target: header }]); nextFrame(); return [shown(), trigger.title]; };
        const whole = 'Preparing · Building context';
        const preparing = reconcileWorkState(emptyWorkState(),
            { supervisor_ready: true, ...structuredClone(SERVER_CASES.direct_preparing) }, 1);
        assert.deepEqual(paint(preparing), [whole, whole], 'a wide bar says both');
        assert.deepEqual(resize(90), ['Preparing', whole], 'room for the word, not for its step');
        assert.equal(trigger.getAttribute('aria-label'), whole, 'the step not drawn is still said');
        assert.deepEqual(resize(40), ['', whole], 'narrower still: the word goes whole, the mark stays');
        assert.equal(trigger.getAttribute('aria-label'), whole, 'so is a word not drawn');
        assert.deepEqual(resize(90), ['Preparing', whole], 'a wider bar brings the word back first');
        assert.deepEqual(resize(600), [whole, whole]);
        // A room without a step is fitted by its word alone.
        assert.deepEqual(paint(workState([], room('working'))), ['Working', 'Working']);
        assert.deepEqual(resize(40), ['', 'Working']);
        // With no mark drawn the word is all the capsule says: its step goes, and the word stays however narrow the row.
        const starting = [emptyWorkState(), { ready: false, boot: { phase: 'starting', dialogue_ready: true, jobs: {}, error: null,
            steps: [{ name: 'startup:prune', state: 'running' }] } }];
        const [start, startName] = paint(...starting);
        assert.deepEqual([start, trigger.dataset.word, trigger.dataset.step], ['Chat ready', 'cut', 'off']);
        assert.ok(startName.startsWith('Chat ready · '), startName);
        assert.equal(trigger.getAttribute('aria-label'), startName);
        resize(600);
        // The stack layout in a desk's narrow window (a mouse) still fits the word; under a finger (a phone) it is the mark
        // alone in every marked state, however wide the row, and no word is measured. The switch moves it both ways.
        const shell = document.documentElement.dataset;
        const turn = (facts) => { Object.assign(shell, facts); window.dispatchEvent(new Event('ouro:layout-changed')); nextFrame(); };
        turn({ layout: 'stack', pointer: 'fine' });
        assert.deepEqual(paint(workState([], room('working'))), ['Working', 'Working'], 'a mouse: the word that fits shows');
        assert.deepEqual(resize(40), ['', 'Working']);
        assert.deepEqual(resize(600), ['Working', 'Working']);
        turn({ pointer: 'coarse' });
        assert.deepEqual([shown(), trigger.getAttribute('aria-label')], ['', 'Working'], 'a finger: the mark alone, still named');
        turn({ pointer: 'fine' });
        assert.equal(shown(), 'Working', 'and back');
        turn({ pointer: 'coarse' });
        const unmeasured = measured;
        for (const state of [preparing, workState([], room('working')), workState([], room('queued')), workState()]) {
            assert.equal(paint(state)[0], '');
        }
        assert.equal(measured, unmeasured, 'a phone fits no marked word');
        assert.equal(paint(...starting)[0], startName, 'a markless state keeps its word there too');
        delete shell.layout; delete shell.pointer;
        paint(preparing);
        modelChromeOverlay(document, [trigger, badge], [badge]);
        const badgeTitle = 'Preparation details';
        badge.title = badgeTitle;
        const wordScope = '.rw-trigger[data-word="off"]', stepScope = '.rw-trigger[data-step="off"]';
        const closest = trigger.closest.bind(trigger);
        trigger.closest = selector => ((selector === wordScope && trigger.dataset.word === 'off')
            || (selector === stepScope && trigger.dataset.step === 'off')) ? trigger : closest(selector);
        const badgeScope = `${stepScope} .status-badge`, hiddenBadgeScope = `${wordScope} .status-badge`;
        const openBadgeScope = `.rw-trigger[data-open="1"]:not([data-step="off"]) .status-badge`;
        const badgeClosest = badge.closest.bind(badge);
        badge.closest = selector => ((selector === badgeScope && trigger.dataset.step === 'off')
            || (selector === hiddenBadgeScope && trigger.dataset.word === 'off')
            || (selector === openBadgeScope && trigger.dataset.open === '1' && trigger.dataset.step !== 'off'))
            ? badge : badgeClosest(selector);
        const entries = {
            [`${whole}${SCOPE_SEPARATOR}${wordScope}`]: { text: 'Aucun mot affiché', provenance: 'imported' },
            [`${whole}${SCOPE_SEPARATOR}${stepScope}`]: { text: 'Étape masquée', provenance: 'imported' },
            [whole]: { text: 'Préparation complète' },
            [`Preparing${SCOPE_SEPARATOR}${badgeScope}`]: { text: 'En cours' },
            [`${badgeTitle}${SCOPE_SEPARATOR}${badgeScope}`]: { text: 'Détails de l’étape masquée' },
        };
        applyPayload({ language: 'fr', revision: 1, entries });
        const writes = [];
        const set = trigger.setAttribute.bind(trigger);
        trigger.setAttribute = (attr, value) => { if (attr === 'title') writes.push(value); set(attr, value); };
        assert.deepEqual(resize(60), ['En cours', 'Étape masquée'], 'the 56 px scoped word fits; the 63 px wide word does not');
        assert.equal(badge.title, 'Détails de l’étape masquée');
        const fittedLabel = badge.firstChild;
        work.update(); nextFrame();
        assert.equal(badge.firstChild, fittedLabel, 'an equal paint preserves the fitted translation');
        assert.deepEqual(resize(190), ['En cours', 'Étape masquée'], 'the full phrase is 196 px, not 189 px');
        assert.deepEqual(resize(40), ['', 'Aucun mot affiché']);
        assert.deepEqual(resize(60), ['En cours', 'Étape masquée']);
        assert.deepEqual(resize(600), [whole, 'Préparation complète']);
        assert.equal(badge.title, badgeTitle);
        assert.deepEqual(writes, ['Étape masquée', 'Aucun mot affiché', 'Étape masquée', 'Préparation complète']);

        assert.deepEqual(resize(190), ['En cours', 'Étape masquée']);
        const beforeRevision = measured;
        applyPayload({ language: 'fr', revision: 2, entries: { ...entries, Preparing: { text: 'Prêt' },
            [`Preparing${SCOPE_SEPARATOR}${openBadgeScope}`]: { text: 'Préparation' } } });
        assert.equal(badge.textContent, 'En cours', 'the dictionary still says the same thing in the folded scope');
        assert.equal(measured, beforeRevision, 'the language event only schedules the fit');
        nextFrame();  // No resize and no status update: take the language event alone.
        assert.deepEqual([shown(), trigger.title, badge.title], ['Prêt · Building context', 'Préparation complète', badgeTitle]);
        assert.equal(measured, beforeRevision + 1, 'the 161 px whole label fits on the first measure');
        resized([{ target: titleRow }]); // The content-sized capsule can report its own fitted width.
        work.update(); nextFrame();
        assert.equal(measured, beforeRevision + 1, 'a matching resize delivery and equal poll do not refit');
        trigger.click();
        assert.equal(shown(), 'En cours', 'the open scope makes the full label too wide again');
        work.close();
        assert.equal(shown(), 'Prêt · Building context', 'closing the list retries fit even with the same folded word');

        applyPayload({ language: 'fr', entries: {
            Preparing: { text: 'En route' },
            [`Preparing${SCOPE_SEPARATOR}${badgeScope}`]: { text: 'Préparation en cours' },
        } });
        assert.equal(resize(600)[0], 'En route · Building context');
        assert.equal(resize(90)[0], '', 'the longer scoped word does not fit even though the ordinary word does');
        assert.equal(resize(150)[0], 'Préparation en cours');
        assert.equal(resize(600)[0], 'En route · Building context');

        applyPayload({ language: 'fr', entries: {
            [`Working${SCOPE_SEPARATOR}${hiddenBadgeScope}`]: { text: 'Actif' },
            [`Sending${SCOPE_SEPARATOR}${hiddenBadgeScope}`]: { text: 'Actif' },
            Sending: { text: 'Envoi' },
        } });
        const working = workState([], room('working'));
        paint(working);
        assert.equal(resize(40)[0], '', 'Working is wider than the bar');
        assert.equal(badge.textContent, 'Actif');
        const beforeSend = measured;
        assert.equal(paint(workState(), { sending: true })[0], 'Envoi', 'the same hidden translation cannot mask a new source');
        assert.equal(measured, beforeSend + 1, 'the shorter ordinary translation fits, with the same live dots');

        applyPayload({ language: 'fr', entries: {
            [`Working${SCOPE_SEPARATOR}${hiddenBadgeScope}`]: { text: 'Actif' },
            Sending: { text: 'Envoi' },
        } });
        paint(working);
        assert.equal(shown(), '', 'Working still clips with its original hidden scope');
        assert.equal(badge.textContent, 'Actif');
        const beforeLiteral = measured;
        assert.equal(paint(workState(), { sending: true })[0], 'Envoi', '35 px fits on the first paint without a scoped Sending entry');
        assert.equal(measured, beforeLiteral + 1);
        assert.equal(trigger.dataset.word, undefined);
        const fittedNode = badge.firstChild, titlesAfterFit = writes.length;
        work.update(); nextFrame();
        assert.equal(measured, beforeLiteral + 1, 'an equal poll does not measure again');
        assert.equal(badge.firstChild, fittedNode, 'an equal poll keeps the translated word in its node');
        assert.equal(writes.length, titlesAfterFit, 'an equal poll does not rewrite the title');
    } finally { applyPayload({ language: 'en' }); work?.destroy(); restoreDom(prior); }
});

// Main behind another page keeps its room mounted while its bar has no box (style.css): a status painted there is
// fitted against no width, and one unchanged is not fitted again, so its return would paint it clipped until a resize
// delivery's frame. page_header.js places Restart and the budget on the return, then fits the status here, in the
// switch's own task.
test('Main\'s status fits on its return in the switch\'s own task, changed while away or not', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }), { windowEvents: true });
    let work;
    try {
        globalThis.ResizeObserver = class { observe() {} disconnect() {} };
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge thinking', node('div', 'app-page-actions ui-chrome-group', header));
        // 7 px a character, as above; away, the bar and all in it have no box.
        let space = 600, away = false, measured = 0;
        const shown = () => {
            const off = badge.parentNode.dataset;
            if (off.word === 'off') return '';
            return badge.textContent + (badge.dataset.step && off.step !== 'off' ? ` · ${badge.dataset.step}` : '');
        };
        Object.defineProperty(badge, 'scrollWidth', { get: () => { measured += 1; return away ? 0 : 7 * shown().length; } });
        Object.defineProperty(badge, 'clientWidth', { get: () => (away ? 0 : Math.min(7 * shown().length, space)) });
        badge.getClientRects = () => (away ? [] : [badge.getBoundingClientRect()]);
        for (const box of [header, titleRow]) Object.defineProperty(box, 'clientWidth', { get: () => (away ? 0 : space) });
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page), search: { open() {} },
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        const trigger = titleRow.children.find(el => el.classList.contains('rw-trigger'));
        const paint = (state) => {
            const view = roomStatusView(state);
            badge.textContent = view.text;
            Object.assign(badge.dataset, { tone: view.tone, mark: view.mark, owner: view.owner ? '1' : '', amber: view.amber,
                step: view.step || '' });
            badge.statusTitle = view.stepSource ? { source: `${view.wordSource} · ${view.stepSource}` } : null;
            work.update(); nextFrame();
        };
        const whole = 'Preparing · Building context';
        const preparing = reconcileWorkState(emptyWorkState(),
            { supervisor_ready: true, ...structuredClone(SERVER_CASES.direct_preparing) }, 1);
        paint(preparing);
        assert.equal(shown(), whole, 'a wide bar says both');
        // Unchanged: Settings was shown meanwhile and the window narrowed, with nothing painted or delivered since.
        space = 90;
        let before = measured;
        work.fit();
        assert.equal(shown(), 'Preparing', 'the step goes before any frame');
        assert.ok(measured > before, 'measured in this task');
        assert.equal(trigger.title, whole, 'the name keeps both');
        // Changed while away: fitted against no width, which cuts nothing.
        paint(workState([], room('working')));
        away = true;
        paint(preparing);
        assert.equal(shown(), whole, 'nothing measured away: no part dropped');
        space = 40;
        away = false;
        work.fit();
        assert.equal(shown(), '', 'back narrower still: the word goes whole, the mark stays');
        // The frame after the return paints the same fit without measuring again.
        before = measured;
        work.update(); nextFrame();
        assert.equal(measured, before);
        assert.equal(shown(), '');
        work.destroy();
        work.fit();
        assert.equal(measured, before, 'a room taken down fits nothing');
    } finally { work?.destroy(); restoreDom(prior); }
});

// A Project's bar and its room, as app.js and chat.js mount them: the name in the title row, the consciousness chip,
// and the instance's page whose status badge the room's control takes.
function projectRoom(mount) {
    const node = (tag, cls, parent) => {
        const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
    };
    const panel = node('div', 'project-panel', mount);
    const bar = node('div', 'project-panel-bar', panel);
    const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', bar));
    const name = node('h2', 'app-page-title', titleRow);
    const chip = node('button', 'cx-chip', bar);
    const page = node('div', 'chat-instance-panel', node('div', 'project-panel-body', panel));
    page.closest = (selector) => (selector === '.project-panel' ? panel : null);
    const badge = node('span', 'status-badge online', node('div', 'chat-panel-statusbar', page));
    return { bar, titleRow, name, chip, page, badge, messages: node('div', 'chat-messages', page) };
}

// DESIGN "Shell": a Project's name keeps one line and wins its bar. Where the room covers Main (a phone, a finger's docked
// column) a name that line still cuts makes the consciousness chip show its brain alone (the chip's name keeps the whole
// state); a desk keeps the chip's word while the cut name still shows its start (here unmeasured, so shown; the browser
// measures the start, tests/test_room_work_browser.py); a name that fits leaves the chip whole.
test('a Project bar gives its one-line name the chip\'s word where the room covers Main, only while the name is cut', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work, resized = null, relayout = null;
    try {
        globalThis.ResizeObserver = class { constructor(fn) { resized = fn; } observe() {} disconnect() {} };
        globalThis.window.addEventListener = (type, fn) => { if (type === 'ouro:layout-changed') relayout = fn; };
        const root = document.documentElement;
        root.dataset.layout = 'stack';
        const { bar, titleRow, name, chip, page, badge, messages } = projectRoom(mount);
        // At 7 px a character the name's one line holds 30 characters beside the whole chip, 40 beside its brain alone;
        // a longer name is cut (its box narrower than its text).
        let length = 20, width = 200;
        Object.defineProperty(name, 'scrollWidth', { get: () => 7 * length });
        Object.defineProperty(name, 'clientWidth', { get: () => 7 * Math.min(length, chip.dataset.fit === 'mark' ? 40 : 30) });
        Object.defineProperty(badge, 'scrollWidth', { get: () => 0 });
        Object.defineProperty(badge, 'clientWidth', { get: () => 0 });
        Object.defineProperty(titleRow, 'clientWidth', { get: () => width });
        work = createRoomWork({ page, asPanel: true, statusBadge: badge, messagesDiv: messages,
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        const fit = () => chip.dataset.fit || 'whole';
        const named = (chars) => { length = chars; width += 1; resized([{ target: bar }]); nextFrame(); return fit(); };
        assert.equal(named(20), 'whole', 'a name that fits leaves the chip whole');
        assert.equal(named(36), 'mark', 'a name its one line would cut: the chip shows its brain alone');
        assert.equal(named(60), 'mark', 'still cut beside the brain: the name ends in an ellipsis, the chip stays small');
        assert.equal(named(12), 'whole', 'a short name gives the chip its word back');
        // A desk keeps the chip's word while the name, ending in an ellipsis, still shows its start; a layout switch
        // fits again.
        length = 60;
        root.dataset.layout = 'docked';
        relayout(); nextFrame();
        assert.equal(fit(), 'whole', 'a desk keeps the chip\'s word beside a cut name');
        root.dataset.pointer = 'coarse';
        relayout(); nextFrame();
        assert.equal(fit(), 'mark', 'a finger\'s docked Project covers Main: the cut name takes the word');
        root.dataset.pointer = 'fine';
        relayout(); nextFrame();
        assert.equal(fit(), 'whole', 'a mouse again: the panel beside Main keeps the chip\'s word');
        root.dataset.layout = 'stack';
        relayout(); nextFrame();
        assert.equal(fit(), 'mark', 'back on a phone the cut name takes the word again');
    } finally { work?.destroy(); restoreDom(prior); }
});

// DESIGN "Room work status" and "Shell": a Project's list starts with the room's whole name, which its one-line title
// may cut, so the title opens it even when the room has no work; the list then says so in Activity's words.
test('a Project\'s list opens on its whole name, also with no work, and says when nothing is listed', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const { bar, titleRow, name, page, badge, messages } = projectRoom(mount);
        const whole = 'Archive — reconcile every cited source with its appendix / Appendix B';
        name.textContent = whole;
        Object.assign(badge.dataset, { tone: 'online', mark: 'none', owner: '', amber: '' });
        badge.textContent = 'Online';
        let works = [];
        work = createRoomWork({ page, asPanel: true, statusBadge: badge, messagesDiv: messages,
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} }, stateSnapshots: PROVEN,
            works: () => workState(works), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const surface = bar.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0];
        const [head, list, note] = ['.rw-title', '.rw-list', '.rw-note'].map((selector) => surface.querySelector(selector));
        assert.ok(head.classList.contains('rw-title') && list.classList.contains('rw-list'), 'the name comes first');
        assert.equal(trigger.disabled, false, 'an empty Project\'s title still opens its list');
        titleRow.click();
        assert.equal(work.isOpen(), true, 'a press on the name opens the list');
        assert.deepEqual([head.textContent, head.hidden], [whole, false], 'the whole name, never cut');
        assert.equal(list.children.length, 0);
        assert.deepEqual([note.textContent, note.hidden], ['Nothing running or queued.', false]);
        // With work listed the name still leads and the empty sentence goes.
        works = [running('t-run')];
        work.update(); nextFrame();
        assert.deepEqual(list.children.map((row) => row.dataset.id), ['t-run']);
        assert.equal(surface.querySelector('.rw-shade-body').children[0], head);
        assert.equal(note.hidden, true, 'nothing to say while work is listed');
        work.close();
        assert.equal(work.isOpen(), false);
        assert.equal(trigger.disabled, false, 'the title stays a door once the work ends');
        works = [];
        work.update(); nextFrame();
        assert.equal(trigger.disabled, false);
    } finally { work?.destroy(); restoreDom(prior); }
});

// DESIGN "Room work status": the socket's own observation (ws.js serverAnswersWhileDown) is said, never a cause, and
// ends with the outage.
test('an open list says the socket is down, and that the server answers once the socket says so', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const { bar, titleRow, page, badge, messages } = projectRoom(mount);
        let connected = false, answers = false;
        work = createRoomWork({ page, asPanel: true, statusBadge: badge, messagesDiv: messages,
            ws: { isConnected: () => connected, serverAnswersWhileDown: () => answers }, stateSnapshots: PROVEN,
            reading: { cancel() {}, scroll() {} }, works: () => workState(), liveCardRecords: new Map(),
            pendingSubmissions: new Map() });
        const note = bar.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0]
            .querySelector('.rw-note');
        titleRow.click();
        assert.deepEqual([note.textContent, note.hidden], ['Reconnecting — showing the last known state.', false]);
        answers = true;
        work.update(); nextFrame();
        assert.equal(note.textContent, 'The server answers, but live updates cannot connect. Retrying automatically. If you use a proxy, check WebSocket forwarding and the server log.');
        connected = true;
        work.update(); nextFrame();
        assert.equal(note.textContent, 'Nothing running or queued.', 'an open socket ends it, whatever was observed');
    } finally { work?.destroy(); restoreDom(prior); }
});

// DESIGN "Room work status": only the room's current complete, supervisor-ready read over an open socket proves it has
// no work; a read without its work, an explicitly incomplete one and a failed poll (none held, the host still ready)
// leave the list unconfirmed, and Room commands keeps Search in every case (review P1).
test('a room says Nothing running or queued only on a complete current read; otherwise its list may be incomplete', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    const made = [];
    const partial = 'Not all current work could be confirmed; this list may be incomplete.';
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const mainRoom = () => {
            const page = node('div', 'page', mount);
            const header = node('div', 'chat-page-header', page);
            node('div', 'app-page-title-row', header);
            const badge = node('span', 'status-badge online', node('div', 'app-page-actions', header));
            Object.assign(badge.dataset, { tone: 'online', mark: 'none', owner: '', amber: '' });
            const host = createHostStart();
            let state = emptyWorkState(), work = null;
            const apply = (data, time) => { state = reconcileWorkState(state, data, 1, true, time); host.read(data); work?.update(); nextFrame(); };
            const source = createStateSnapshotSequencer(apply, () => Date.now(), (time) => apply(null, time));
            work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page), search: { open() {} },
                ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} }, works: () => state,
                hostReady: host.ready, stateSnapshots: source, liveCardRecords: new Map(), pendingSubmissions: new Map() });
            made.push(work);
            return { source, open: () => header.querySelector('.rw-trigger').click(),
                said: () => [header.querySelector('.rw-note').textContent,
                    header.querySelector('.rw-extras').children.map((el) => el.dataset.roomCommand)] };
        };
        for (const [body, note] of [[{ supervisor_ready: true }, partial],
            [{ supervisor_ready: true, works: [], works_complete: false }, partial],
            [{ supervisor_ready: true, works: [], works_complete: true }, 'Nothing running or queued.']]) {
            const room = mainRoom();
            room.source.apply(room.source.begin(), body);
            room.open();
            assert.deepEqual(room.said(), [note, ['search']], JSON.stringify(body));
        }
        const room = mainRoom();
        room.source.apply(room.source.begin(), { supervisor_ready: true, works: [], works_complete: true });
        room.open();
        assert.equal(room.said()[0], 'Nothing running or queued.');
        assert.equal(room.source.fail(room.source.begin()), true, 'the next poll fails with the socket open');
        assert.deepEqual(room.said(), [partial, ['search']], 'a failed poll proves nothing: none is held');
    } finally { made.forEach((work) => work.destroy()); restoreDom(prior); }
});

// Search this chat is one label in two doors, the composer's "+" and the room's list: the list reads it through its
// source translation (the overlay never walks the list), so a memory holding only that translation serves both; the
// group's label is the list's own key (review P2).
test('the room\'s Search this chat reads the install\'s translation of the composer\'s words', () => {
    const prior = currentPayload();
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'de', english: false, entries: { 'Search this chat': { text: 'Diesen Chat durchsuchen' } } });
    const { prior: dom, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        node('div', 'app-page-title-row', header);
        const badge = node('span', 'status-badge online', node('div', 'app-page-actions', header));
        Object.assign(badge.dataset, { tone: 'online', mark: 'none', owner: '', amber: '' });
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page), search: { open() {} },
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} }, stateSnapshots: PROVEN,
            works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        assert.deepEqual([header.querySelector('.rw-extras').children[0].textContent, header.querySelector('.rw-commands').textContent],
            ['Diesen Chat durchsuchen', 'Room commands']);
    } finally { work?.destroy(); restoreDom(dom); applyPayload(prior); }
});

test('Main with no work opens its list for that sentence, and closes it when the socket opens', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge offline', node('div', 'app-page-actions ui-chrome-group', header));
        let connected = false, answers = false;
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page),
            ws: { isConnected: () => connected, serverAnswersWhileDown: () => answers },
            reading: { cancel() {}, scroll() {} }, works: () => workState(), liveCardRecords: new Map(),
            pendingSubmissions: new Map() });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        work.update(); nextFrame();
        assert.equal(trigger.disabled, true, 'a plain reconnect in an empty Main has nothing to list');
        answers = true;
        work.update(); nextFrame();
        assert.equal(trigger.disabled, false);
        trigger.click();
        assert.equal(work.isOpen(), true);
        const note = header.querySelector('.rw-note');
        assert.deepEqual([note.textContent, note.hidden],
            ['The server answers, but live updates cannot connect. Retrying automatically. If you use a proxy, check WebSocket forwarding and the server log.', false]);
        connected = true;
        work.update(); nextFrame();
        assert.deepEqual([work.isOpen(), trigger.disabled], [false, true], 'the open socket ends the sentence and its list');
    } finally { work?.destroy(); restoreDom(prior); }
});

test('a starting host opens even an empty Main\'s list, which says in words what runs; readiness ends it', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge starting', node('div', 'app-page-actions ui-chrome-group', header));
        let ready = false, connected = true;
        let latest = { supervisor_ready: false, boot: { phase: 'serving', dialogue_ready: true, steps: [
            { name: 'extensions', state: 'running' }, { name: 'startup:event_queue', state: 'running' }] } };
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page),
            ws: { isConnected: () => connected }, hostReady: () => ready, hostBoot: () => latest.boot || null,
            reading: { cancel() {}, scroll() {} }, works: () => workState(), liveCardRecords: new Map(),
            pendingSubmissions: new Map() });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        work.update(); nextFrame();
        assert.equal(trigger.disabled, false, 'the start is something to say, without a pointer over the title');
        trigger.click();
        assert.equal(work.isOpen(), true);
        const note = header.querySelector('.rw-note');
        assert.deepEqual([note.textContent, note.hidden], ['Messages are saved and answered once the start finishes. '
            + 'Now: loading extensions, preparing task transport.', false]);
        latest = { ...latest, boot: { ...latest.boot, steps: [{ name: 'startup:worker_spawn', state: 'running' }] } };
        work.update(); nextFrame();
        assert.equal(note.textContent, 'Messages are saved and answered once the start finishes. Now: starting executors.',
            'the open list follows the start');
        connected = false;
        work.update(); nextFrame();
        assert.deepEqual([work.isOpen(), trigger.disabled], [false, true], 'a plain reconnect in an empty Main lists nothing, as before');
        connected = true;
        work.update(); nextFrame();
        assert.equal(trigger.disabled, false, 'the socket back, the start is said again');
        ready = true;
        latest = { supervisor_ready: true };
        work.update(); nextFrame();
        assert.deepEqual([work.isOpen(), trigger.disabled], [false, true], 'readiness ends the sentence and its list');
    } finally { work?.destroy(); restoreDom(prior); }
});

// DESIGN "Room work status" and "A room's bar is the law of places" (owner 27.11.2026, #4371 item 6, #4369 item 3):
// one status button opens the room's list, whose last group, Room commands, starts with Search this chat in every
// room at every width; so a room at rest opens for it too, and the search it opens gives Escape back to the status.
test('Search this chat heads Room commands in every room: an idle Main opens for it and its search returns to the status', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    const made = [];
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const opened = [];
        const searchOf = (room) => ({ open: () => opened.push([room, document.activeElement]) });
        let works = [];
        const mainRoom = (search) => {
            const page = node('div', 'page', mount);
            const header = node('div', 'chat-page-header', page);
            const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
            const badge = node('span', 'status-badge online', node('div', 'app-page-actions ui-chrome-group', header));
            Object.assign(badge.dataset, { tone: 'online', mark: 'none', owner: '', amber: '' });
            made.push(createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page), search,
                ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} }, stateSnapshots: PROVEN,
                works: () => workState(works), liveCardRecords: new Map(), pendingSubmissions: new Map() }));
            const parts = Object.fromEntries(['rw-trigger', 'rw-commands', 'rw-extras', 'rw-note', 'rw-shade-body']
                .map((name) => [name, [titleRow, header].map((root) => (root.classList.contains(name) ? root
                    : root.querySelector(`.${name}`))).find(Boolean)]));
            return { work: made.at(-1), ...parts };
        };
        const commands = (room) => room['rw-extras'].children.map((el) => el.dataset.roomCommand || el.className);
        // Without the room's search (a bare instance) an idle Main has nothing to list: its status stays a plain word.
        const bare = mainRoom(null);
        assert.deepEqual([bare['rw-trigger'].disabled, bare['rw-commands'].hidden, commands(bare)], [true, true, []]);
        const main = mainRoom(searchOf('main'));
        const { work, 'rw-trigger': trigger } = main;
        assert.equal(trigger.disabled, false, 'an idle Main opens for its commands');
        assert.deepEqual(commands(main), ['search']);
        assert.deepEqual([main['rw-commands'].textContent, main['rw-commands'].hidden, main['rw-extras'].getAttribute('role'),
            main['rw-extras'].getAttribute('aria-labelledby')], ['Room commands', false, 'group', main['rw-commands'].id]);
        assert.equal(main['rw-extras'].children[0].textContent, 'Search this chat', 'the composer\'s own words');
        // A keyboard open lands on the first command, never on the label; nothing listed is said above the commands.
        trigger.listeners.get('keydown')[0]({ key: 'ArrowDown', preventDefault() {} });
        assert.equal(work.isOpen(), true);
        assert.equal(document.activeElement, main['rw-extras'].children[0]);
        assert.deepEqual([main['rw-note'].textContent, main['rw-note'].hidden], ['Nothing running or queued.', false]);
        const order = main['rw-shade-body'].children.map((el) => el.className.split(' ').at(-1));
        assert.deepEqual(order.slice(-3), ['rw-note', 'rw-commands', 'rw-extras'], 'the commands come last, under their label');
        // Search this chat ends this look on the status, which the search then remembers as its Escape's return.
        main['rw-extras'].children[0].click();
        assert.equal(work.isOpen(), false);
        assert.deepEqual(opened, [['main', trigger]]);
        // Work comes and goes: the one Search row stays, and the status stays a door.
        works = [running('t-run')];
        work.update();
        trigger.click();
        assert.deepEqual([commands(main), main['rw-note'].hidden], [['search'], true]);
        work.close();
        works = [];
        work.update();
        assert.deepEqual([commands(main), trigger.disabled], [['search'], false]);
        // A Project's list has its own Search, which opens that room's search, never Main's.
        const { bar, titleRow, page, badge, messages } = projectRoom(mount);
        Object.assign(badge.dataset, { tone: 'online', mark: 'none', owner: '', amber: '' });
        made.push(createRoomWork({ page, asPanel: true, statusBadge: badge, messagesDiv: messages, search: searchOf('project'),
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() }));
        const projectTrigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        projectTrigger.click();
        bar.querySelector('.rw-extras').children[0].click();
        assert.deepEqual(opened.at(-1), ['project', projectTrigger]);
    } finally { for (const work of made) work.destroy(); restoreDom(prior); }
});

// DESIGN "Room work status" (owner 27.11.2026, #4371 item 6; 25.12.2026): a narrow bar draws a question waiting for the
// owner's answer as the question glyph in the owner's dot's place, whether or not it folded its own controls into the
// room's list, and a bar out of sight keeps its last answer. Moving work keeps its moving dots, an action only the owner
// takes and an answer whose delivery is unknown keep the dot, and a wide bar keeps its dot and its word. A folded
// command adds nothing to the status.
test('a narrow bar draws a waiting question as the question glyph; an action, moving work and a wide bar do not, and a folded command adds no sign', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge online', node('div', 'app-page-actions ui-chrome-group', header));
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page), search: { open() {} },
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const part = (name) => trigger.children.find((el) => el.classList.contains(name));
        const [mark, question] = ['status-mark', 'rw-question'].map(part);
        assert.equal(question.getAttribute('aria-hidden'), 'true', 'drawn; the word and the note say it');
        assert.ok(question.innerHTML.startsWith('<svg') && question.innerHTML.includes('M9.09 9a3 3 0 0 1 5.83 1'),
            'the shared question glyph (page_icons.js), never one cloned from the page');
        const paint = (view) => {
            badge.textContent = view.text;
            Object.assign(badge.dataset, { tone: view.tone, mark: view.mark, owner: view.owner ? '1' : '', amber: view.amber });
            work.update(); nextFrame();
            return [mark.hidden ? '' : `${mark.dataset.shape} ${mark.dataset.hue}`, question.hidden ? '' : 'question'];
        };
        const inRoom = (activity, turn = []) => roomStatusView({ ...emptyWorkState(), room: room(activity, { turn }) });
        const asked = [{ kind: 'question', task_id: 't-ask', quiz_id: 'q-1' }];
        const unanswered = [{ kind: 'open_question', task_id: 't-ask', quiz_id: 'q-1' }];
        const delivery = [{ kind: 'open_question', task_id: 't-ask', quiz_id: 'q-1', code: 'delivery_unknown' }];
        const action = [{ kind: 'action', task_id: 't-q' }];
        const root = document.documentElement;
        const cases = () => [inRoom('waiting', asked), inRoom('queued', asked), inRoom('idle', unanswered),
            inRoom('working', asked), inRoom('paused', action), inRoom('idle', delivery), inRoom('idle')].map(paint);
        // A wide bar: the owner's dot wherever nothing moves.
        assert.deepEqual(cases(), [['dot owner', ''], ['dot owner', ''], ['dot owner', ''], ['moving owner', ''],
            ['dot owner', ''], ['dot owner', ''], ['dot ok', '']]);
        // A narrow bar that folds nothing (a Project's, only Search in its list) keeps the question glyph's own rule.
        root.dataset.layout = 'stack';
        assert.deepEqual(paint(inRoom('waiting', asked)), ['', 'question']);
        assert.deepEqual(drawnIn(trigger), [badge, question], 'the glyph stands in the mark\'s place');
        // A narrow bar that folded its Restart into the list (page_header.js placement, which then updates the room): the
        // question glyph only where the producer says a question waits on the owner's dot, and no sign for the fold.
        const restart = document.createElement('button');
        restart.dataset.chatCommand = 'restart';
        header.querySelector('.rw-extras').appendChild(restart);
        work.update(); nextFrame();
        assert.deepEqual(drawnIn(trigger), [badge, question]);
        assert.deepEqual(cases(), [['', 'question'], ['', 'question'], ['', 'question'], ['moving owner', ''],
            ['dot owner', ''], ['dot owner', ''], ['dot ok', '']]);
        assert.equal(trigger.children.filter((el) => el.classList.contains('status-mark')).length, 1, 'one mark node still');
        // Wide again, its Restart back in the bar: the dot comes back.
        restart.remove();
        delete root.dataset.layout;
        assert.deepEqual(paint(inRoom('waiting', asked)), ['dot owner', '']);
        // A desk bar measured under a full row is narrow; out of sight (no width, an update in the background) it decides
        // nothing and keeps its last answer until it has a width again (review P9).
        let width = 500;
        Object.defineProperty(header, 'clientWidth', { get: () => width, configurable: true });
        assert.deepEqual(paint(inRoom('waiting', asked)), ['', 'question']);
        width = 0;
        assert.deepEqual(paint(inRoom('waiting', asked)), ['', 'question'], 'out of sight: still narrow');
        width = 900;
        assert.deepEqual(paint(inRoom('waiting', asked)), ['dot owner', '']);
        width = 0;
        assert.deepEqual(paint(inRoom('waiting', asked)), ['dot owner', ''], 'out of sight: still wide');
    } finally { delete document.documentElement.dataset.layout; work?.destroy(); restoreDom(prior); }
});

// A command folded into the list or returned to the bar changes nothing the status draws, so it measures no word, like a
// paint that changes nothing; a new word is measured (tests/test_floating_shell_browser.py status fitting).
test('folding a command into the list and back, like a paint that changes nothing, measures no word', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge online', node('div', 'app-page-actions ui-chrome-group', header));
        let measured = 0;  // each fit reads the word's scrollWidth (fitWord's cut)
        Object.defineProperty(badge, 'scrollWidth', { get: () => { measured += 1; return 0; } });
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page), search: { open() {} },
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        const paint = (state) => {
            const view = roomStatusView(state);
            badge.textContent = view.text;
            Object.assign(badge.dataset, { tone: view.tone, mark: view.mark, owner: view.owner ? '1' : '', amber: view.amber });
            work.update(); nextFrame();
            return measured;
        };
        const working = workState([], room('working'));
        const fitted = paint(working);
        assert.ok(fitted > 0, 'a new word is measured');
        assert.equal(paint(working), fitted, 'a paint that changes nothing measures nothing');
        // The bar folds its Restart into the list (page_header.js placement, which then updates the room).
        const restart = document.createElement('button');
        restart.dataset.chatCommand = 'restart';
        header.querySelector('.rw-extras').appendChild(restart);
        work.update(); nextFrame();
        assert.equal(measured, fitted, 'a folded command measures nothing');
        assert.equal(paint(working), fitted, 'nor does an unchanged paint after it');
        restart.remove();
        work.update(); nextFrame();
        assert.equal(measured, fitted, 'nor its return to the bar');
        assert.ok(paint(workState([], room('idle'))) > fitted, 'a new word is measured again');
    } finally { work?.destroy(); restoreDom(prior); }
});

// A closed list folds away the way it unfolded, and its host keeps the open sheet's layer over the composer
// (room_work.css) until the list is gone: at once where nothing moves, when its fade ends where it fades, and still
// while it is open again (review P7; the drawn layer is measured in tests/test_room_work_browser.py, a short room).
test('a closed list keeps its layer over the composer until its fade ends; with no motion both go at once', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge online', node('div', 'app-page-actions ui-chrome-group', header));
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page), search: { open() {} },
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} }, stateSnapshots: PROVEN,
            works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const surface = header.querySelector('.rw-surface');
        const layer = () => [header.hasAttribute('data-rw-open'), surface.hidden];
        // No element animations: closed, the list and its layer go at once. The marker names the list that set it.
        trigger.click();
        assert.deepEqual(layer(), [true, false]);
        assert.equal(header.getAttribute('data-rw-open'), surface.id);
        trigger.click();
        assert.deepEqual(layer(), [false, true]);
        // A fade (the stylesheet's token, an element animation that ends when told): the layer stays while the list is
        // still drawn, and goes with it when the fade ends.
        window.getComputedStyle = () => ({ getPropertyValue: (name) => (name === '--motion-fade' ? '180ms' : '') });
        const fade = () => {
            let end;
            const fold = { cancelled: false, finished: new Promise((resolve) => { end = resolve; }), cancel() { this.cancelled = true; } };
            surface.animate = () => fold;
            return [fold, end];
        };
        const settle = () => new Promise((resolve) => setImmediate(resolve));
        const [fold, end] = fade();
        trigger.click();
        trigger.click();
        assert.deepEqual(layer(), [true, false], 'still drawn: still over the composer');
        end();
        await settle();
        assert.deepEqual([...layer(), fold.cancelled], [false, true, true]);
        // Opened again while it fades: it stops folding and keeps its layer, whenever that fade would have ended.
        const [again, endAgain] = fade();
        trigger.click();
        trigger.click();
        trigger.click();
        assert.deepEqual([...layer(), again.cancelled], [true, false, true]);
        endAgain();
        await settle();
        assert.deepEqual([...layer(), header.getAttribute('data-rw-open')], [true, false, surface.id]);
    } finally { work?.destroy(); restoreDom(prior); }
});

// Every Project's room shares the panel that carries the open list's marker. A Project left with its list open folds it
// away; the next Project's list, opened before that fade ends, keeps the panel's cover when the fade ends and when the
// room left is torn down: a list takes back only the marker that names it (review P12).
test('a Project left while its list fades leaves the next Project\'s open list its cover, to the end and at teardown', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    const made = [];
    try {
        const a = projectRoom(mount), b = projectRoom(mount);
        const panel = a.page.closest('.project-panel');
        panel.appendChild(b.page);
        b.page.closest = a.page.closest;  // both rooms live in the one panel, as app.js mounts them
        const make = ({ page, badge, messages }) => {
            const work = createRoomWork({ page, asPanel: true, statusBadge: badge, messagesDiv: messages, search: { open() {} },
                ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} }, stateSnapshots: PROVEN,
                works: () => workState(), liveCardRecords: new Map(), pendingSubmissions: new Map() });
            made.push(work);
            return work;
        };
        const triggers = () => a.titleRow.children.filter((el) => el.classList.contains('rw-trigger'));
        const marker = () => (panel.hasAttribute('data-rw-open') ? panel.getAttribute('data-rw-open') : null);
        window.getComputedStyle = () => ({ getPropertyValue: (name) => (name === '--motion-fade' ? '180ms' : '') });
        const roomA = make(a);
        const surfaceA = a.bar.querySelector('.rw-surface');
        let endA;
        surfaceA.animate = () => ({ finished: new Promise((resolve) => { endA = resolve; }), cancel() {} });
        triggers()[0].click();
        assert.equal(marker(), surfaceA.id);
        // Project A is left with its list open (app.js leaves its room and hides its page): its list starts folding.
        roomA.leave();
        a.page.hidden = true;
        const roomB = make(b);
        const surfaceB = a.bar.querySelectorAll('.rw-surface').find((node) => node !== surfaceA);
        triggers().at(-1).click();
        assert.deepEqual([roomB.isOpen(), marker()], [true, surfaceB.id], 'B\'s list names the cover');
        // A's fade ends after B opened: B keeps the cover.
        endA();
        await new Promise((resolve) => setImmediate(resolve));
        assert.deepEqual([roomB.isOpen(), marker()], [true, surfaceB.id], 'the fade of the room left never uncovers B');
        // A's teardown leaves it too; B's own teardown takes it.
        roomA.destroy();
        assert.equal(marker(), surfaceB.id, 'the room left, torn down, never uncovers B');
        roomB.destroy();
        assert.equal(marker(), null);
    } finally { for (const work of made) work.destroy(); restoreDom(prior); }
});

// DESIGN "Room work status": View question takes its row's end where the row has no ⋯ (its producer says so), and the
// list's narrow width puts it under the row's words (room_work.css work-list).
// Which rows have their ⋯; where each View question is drawn (the row's end, or under its words in a narrow list) is
// measured in the browser (tests/test_room_work_browser.py, a question row without its ⋯).
test('a question row without ⋯ gives View question its end; a work row keeps its ⋯ slot', () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge online', node('div', 'app-page-actions ui-chrome-group', header));
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: node('div', 'chat-messages', page),
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState([asking('t-ask', 'q-ask'), running('t-run')],
                room('waiting', { turn: [{ kind: 'open_question', task_id: 't-old', quiz_id: 'q-old' }] })),
            liveCardRecords: new Map(), pendingSubmissions: new Map() });
        titleRow.children.find((el) => el.classList.contains('rw-trigger')).click();
        const rows = header.querySelector('.rw-list').children.map((row) => [row.dataset.id, row.dataset.verb, row.dataset.more]);
        assert.deepEqual(rows, [['question:t-old:q-old', 'question', '0'], ['t-ask', 'question', '1'], ['t-run', '', '1']]);
    } finally { work?.destroy(); restoreDom(prior); }
});

// DESIGN "Room work status": a row goes to its message wherever it lies in the room's history.
test('an unloaded row reads the page around its task and lands on its card; one with no message says so', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const group = node('div', 'app-page-actions ui-chrome-group', header);
        const badge = node('span', 'status-badge thinking', group);
        const messages = node('div', 'chat-messages', page);
        const records = new Map(), asked = [];
        const turn = (id, extra = {}, row = {}) => work_({ activity_id: id, kind: 'direct_chat', chat_id: 1, ...row },
            { controls: [{ action: 'stop', target: id }], ...extra });
        const paused = { activity: 'paused', because: [{ code: 'paused_by_owner', text: 'You paused it' }] };
        const works = new Map([['t-old', turn('t-old', paused)], ['t-wake', turn('t-wake')],
            ['t-own', turn('t-own', {}, { client_message_id: 'msg-1' })]]);
        const historyPager = {
            pageOf: () => 'replay:recent', revisit: async () => ({ status: 'applied' }),
            around: async (address, wanted) => {
                asked.push([address, wanted()]);
                if (address !== 'task:t-old') return { status: 'anchor', anchor: { state: 'absent', task_id: address.slice(5) } };
                const card = node('div', 'chat-live-card', messages);  // the page around it mounts its card
                records.set('t-old', { root: card, groupId: 't-old' });
                return { status: 'applied', anchor: { state: 'found', task_id: 't-old', history_id: 'chat:100' } };
            },
        };
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { stick: false, cancel() {}, scroll() {}, claim: () => () => true }, historyPager,
            captureVisibleTimelineAnchor: () => ({ historyId: 'chat:900' }),
            works: () => workState([...works.values()]), liveCardRecords: records, pendingSubmissions: new Map() });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const anchor = header.children.find((el) => el.classList.contains('rw-shade-anchor'));
        const list = anchor.children.find((el) => el.classList.contains('rw-surface')).querySelector('.rw-list');
        const row = (id) => list.children.find((el) => el.dataset.id === id);
        const main = (id) => row(id).querySelector('.rw-main');
        const text = (el) => [el.textContent, ...el.children.map(text)].join(' ');
        const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
        trigger.click();
        // Before it asks, a row claims nothing about where its message is.
        assert.match(main('t-old').getAttribute('aria-label'), /^Open: /);
        assert.doesNotMatch(main('t-old').getAttribute('aria-label'), /loaded/);
        assert.equal(main('t-old').dataset.target, 'history');
        assert.doesNotMatch(text(list), /Not in loaded messages|cannot take you to it/);

        main('t-old').click();
        await settle();
        assert.deepEqual(asked, [['task:t-old', true]]);
        assert.equal(work.isOpen(), false, 'landed: the reader came to read it');
        assert.equal(page.children.find((el) => el.classList.contains('rw-back')).hidden, false, 'Back returns to the passage left');

        trigger.click();
        assert.match(main('t-old').getAttribute('aria-label'), /^Go to task: /, 'its card is loaded now');
        main('t-wake').click();
        await settle();
        assert.equal(work.isOpen(), true, 'nothing to land on: the list stays and says so');
        assert.match(text(row('t-wake')), /No message yet\./);
        assert.match(main('t-wake').getAttribute('aria-label'), /^Details: /);
        main('t-wake').click();  // its details close; it does not ask again
        await settle();
        assert.equal(asked.length, 2);
        // Work whose facts change may have a message now: its row claims nothing again and a press asks.
        works.set('t-wake', turn('t-wake', paused));
        work.update();
        await new Promise((resolve) => setTimeout(resolve, 20));
        assert.match(main('t-wake').getAttribute('aria-label'), /^Open: /);
        main('t-wake').click();
        await settle();
        assert.equal(asked.length, 3);
        assert.match(text(row('t-wake')), /No message yet\./, 'the press answered again');
        // Its details are open now: another change keeps them open, without the stale answer.
        works.set('t-wake', turn('t-wake'));
        work.update();
        await new Promise((resolve) => setTimeout(resolve, 20));
        assert.equal(main('t-wake').getAttribute('aria-expanded'), 'true', 'opened details survive');
        assert.match(main('t-wake').getAttribute('aria-label'), /^Open: /, 'without the stale answer: a press asks again');
        main('t-own').click();
        await settle();
        assert.match(text(row('t-own')), /Its message could not be checked\./, 'an owner’s message is never “no message”');
        assert.doesNotMatch(text(list), /Not in loaded messages|cannot take you to it/);
        trigger.click();
        trigger.click();
        assert.match(main('t-wake').getAttribute('aria-label'), /^Open: /, 'a later open asks again');
        // A list dismissed while a row looks drops that look: nothing moves when it answers later.
        let answer, wantedThen = null;
        historyPager.around = (address, wanted) => new Promise((resolve) => {
            answer = () => { wantedThen = wanted(); resolve({ status: 'superseded' }); };
        });
        main('t-wake').click();
        await settle();
        trigger.click();  // dismissed
        answer();
        await settle();
        assert.equal(wantedThen, false, 'the dismissed list no longer wants that page');
        // Pressed again after the list reopened, then dismissed again: the first look's late answer never undoes
        // the second look's cancellation.
        const answers = [], wanted = [];
        historyPager.around = (address, isWanted) => new Promise((resolve) => {
            answers.push(() => { wanted.push(isWanted()); resolve({ status: 'superseded' }); });
        });
        trigger.click();
        main('t-wake').click();
        await settle();
        trigger.click();  // dismissed
        trigger.click();
        main('t-wake').click();  // the same row again
        await settle();
        answers[0]();
        await settle();
        trigger.click();  // dismissed again
        answers[1]();
        await settle();
        assert.deepEqual(wanted, [false, false], 'neither look applies once its list closed');
    } finally { work?.destroy(); restoreDom(prior); }
});

test('Back reads the page it left again, stays after a failed read and takes a follower back to the present', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let work;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge thinking', node('div', 'app-page-actions ui-chrome-group', header));
        const messages = node('div', 'chat-messages', page);
        const records = new Map(), revisits = [], presents = [];
        let mounted = false, fails = 1, gone = false;
        const historyPager = {
            pageOf: () => 'replay:left',
            revisit: async (cursor, wanted) => {
                revisits.push([cursor, wanted()]);
                if (gone) return { status: 'error', error: { status: 409 } };
                if (fails-- > 0) return { status: 'error' };
                mounted = true;  // the page the reader left is drawn again
                return { status: 'applied' };
            },
            around: async () => {
                records.set('t-old', { root: node('div', 'chat-live-card', messages), groupId: 't-old' });
                return { status: 'applied', anchor: { state: 'found', task_id: 't-old', history_id: 'chat:100' } };
            },
        };
        const reading = { stick: false, nearBottom: () => false, cancel() {}, scroll() {}, claim: () => () => true };
        work = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true }, reading,
            historyPager, showLatest: async () => presents.push('newest'),
            captureVisibleTimelineAnchor: () => ({ historyId: 'chat:900' }),
            restoreVisibleTimelineAnchor: (_anchor, { exact } = {}) => Boolean(exact && mounted),
            works: () => workState([work_({ activity_id: 't-old', kind: 'direct_chat', chat_id: 1 })]),
            liveCardRecords: records, pendingSubmissions: new Map() });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const main = () => list.children.find((el) => el.dataset.id === 't-old').querySelector('.rw-main');
        const back = page.children.find((el) => el.classList.contains('rw-back'));
        const live = page.children.find((el) => el.getAttribute('role') === 'status');
        const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
        trigger.click();
        main().click();
        await settle();
        back.click();
        await settle();
        assert.deepEqual(revisits, [['replay:left', true]], 'the passage was let go: its page is read again, once');
        assert.equal(back.hidden, false, 'a failed read keeps Back for another try');
        assert.match(live.textContent, /could not be read/);
        back.click();
        await settle();
        assert.equal(revisits.length, 2);
        assert.equal(back.hidden, true);
        assert.equal(live.textContent, 'Returned to where you were reading.');
        assert.deepEqual(presents, []);
        // A page that cannot be read again (the room's view changed) ends Back instead of asking for a retry.
        mounted = false;
        gone = true;
        trigger.click();
        main().click();
        await settle();
        back.click();
        await settle();
        assert.equal(revisits.length, 3);
        assert.equal(live.textContent, 'The earlier reading place is no longer loaded.');
        gone = false;
        // A reader following the present goes back to it and reads no left page.
        Object.assign(reading, { stick: true, nearBottom: () => true });
        trigger.click();
        main().click();
        await settle();
        back.click();
        await settle();
        assert.deepEqual(presents, ['newest']);
        assert.equal(revisits.length, 3);
    } finally { work?.destroy(); restoreDom(prior); }
});

for (const source of ['offline bubble', 'predecessor speech', 'changed predecessor speech', 'standalone helper speech', 'predecessor full output',
    'split Skill review', 'partly evicted Skill review', 'retired Skill attempt', 'pending Plan details',
    'superseded Plan details']) test(`Back restores ${source} after history replaces its chain`, async () => {
    const { prior, mount } = installDom();
    const make = (cls, parent, tag = 'div') => {
        const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
    };
    const page = make('page', mount), header = make('chat-page-header', page);
    const title = make('app-page-title-row', make('app-page-title-block', header));
    const badge = make('status-badge thinking', make('app-page-actions ui-chrome-group', header));
    const feed = make('chat-messages', page), records = new Map(), reads = [];
    feed.clientHeight = feed.offsetHeight = 300; feed.scrollTop = 200;
    Object.defineProperty(feed, 'scrollHeight', { get: () => 5000, set: () => {} });
    feed.getBoundingClientRect = () => ({ top: 0, bottom: 300, width: 600, height: 300 });
    const drawn = el => !el || el === feed || (!el.hidden && (el.parentElement?.tagName !== 'DETAILS' || el.parentElement.open)
        && !(el.dataset.liveTimeline !== undefined && el.parentElement.dataset.expanded === '0')
        && drawn(el.parentElement));
    const matches = (el, selector) => selector.split(',').map(s => s.trim()).some(s => {
        const key = /^\[data-([a-z-]+)\]$/.exec(s)?.[1]?.replace(/-([a-z])/g, (_, x) => x.toUpperCase());
        return s === '[hidden]' ? el.hidden : key ? Object.hasOwn(el.dataset, key) : el.matches(s);
    });
    const box = (el, at, size, scrollParent) => {
        el.closest = selector => { for (let p = el; p && p !== feed; p = p.parentElement) if (matches(p, selector)) return p; return null; };
        const query = el.querySelectorAll.bind(el);
        el.querySelectorAll = selector => selector.includes(',') ? query('*').filter(node => matches(node, selector)) : query(selector);
        el.getBoundingClientRect = () => {
            const top = at - feed.scrollTop - (scrollParent?.scrollTop || 0), height = drawn(el) ? size : 0;
            return { top, bottom: top + height, width: 600, height };
        };
        return el;
    };
    const first = { history_id: 'chat:5' }, earlier = { history_id: 'chat:1' }, middle = { history_id: 'chat:3' };
    const retired = source === 'retired Skill attempt', split = retired || source === 'partly evicted Skill review';
    const plan = source.endsWith('Plan details'), cancelled = source === 'superseded Plan details';
    const batch = (rows, cursor, next = null) => ({ messages: rows, page_cursor: cursor,
        has_more: Boolean(next), next_cursor: next });
    const seed = batch([{ history_id: 'chat:7' }], 'recent-separate', 'before-newest');
    const p0 = batch([first], 'newest', 'before'), p1 = batch([split ? middle : earlier], 'older', split ? 'before-again' : null);
    const p2 = batch([earlier], 'oldest');
    const groupId = plan ? 'plan:visual' : 'task:visual:alpha', offline = source === 'offline bubble', speech = source.includes('speech');
    const full = source === 'predecessor full output', notes = speech || full;
    const changed = source === 'changed predecessor speech';
    const standalone = source === 'standalone helper speech';
    let shownFromMap = 0, openedDirectly = 0;
    let passage, mounted, firstPaint = true, hydrates = 0, byPage = [], current = true, resolveDetail;
    const revision = 'a'.repeat(64), fingerprint = 'b'.repeat(64);
    const fullWords = 'Exact fetched output beyond the preview';
    const detail = { task_id: 'visual', plan_review_state: { current_attempt: { fingerprint, status: 'closed' },
        waves: [{ request_fingerprint: fingerprint, cycle_index: 1, aggregate: 'GREEN', closed: true }] } };
    const hydrator = createReviewHydrator({
        fetchDetail() {
            hydrates += 1;
            return firstPaint ? detail : new Promise(resolve => { resolveDetail = resolve; });
        },
        applyDetail(_id, result) { return Boolean(mounted?.reviewController.update(planReviewGroupFromTaskDetail(result))); },
    });
    function drawNotes(record) {
        // Mount the relevant descendants from the real Notes formatter. The DOM double cannot parse nested HTML.
        const item = record.items[0];
        if (!item) return;
        const markup = buildTimelineItemHtml(item, record);
        passage.dataset.expanded = /data-expanded="1"/.test(markup) ? '1' : '0';
        passage.replaceChildren();
        if (full) {
            if (markup.includes('chat-live-line-body-full')) {
                const output = box(make('chat-live-line-body-full', passage), 230, 70);
                output.textContent = markup.includes(fullWords) ? fullWords : 'different output';
            }
            return;
        }
        const body = make('chat-delegated-activity', passage);
        if (markup.includes('chat-delegated-events')) make('chat-delegated-events', body).textContent = 'Observed tool event';
        if (markup.includes('chat-delegated-source')) make('chat-delegated-source', body, 'a');
        if (markup.includes('chat-delegated-thinking')) make('chat-delegated-thinking', body, 'details').open = false;
    }
    function paint(rows, pageCursor) {
        if (retired && pageCursor === seed.page_cursor) return;
        byPage.push(...rows);
        if (offline) { passage = box(make('chat-bubble', feed), 223, 30); passage.dataset.historyId = first.history_id; return; }
        if (!mounted) {
            const root = box(make('chat-live-card', feed), 150, 160); root.dataset.taskId = 'visual';
            root.dataset.expanded = firstPaint ? '1' : '0';
            if (split || plan) Object.assign(root.dataset, { historySource: 'chat', historyOffset: plan ? '5' : '1' });
            mounted = { root, groupId: 'visual', items: [] }; records.set('visual', mounted);
            if (notes) {
                // The cold page may bring the helper's rows but none of its parent's (A5).
                const foundParent = !standalone || firstPaint;
                let home = feed;
                if (foundParent) {
                    const shell = box(make('chat-live-card', feed), 0, 0);
                    shell.dataset.taskId = 'physical'; shell.dataset.episodeOf = 'visual'; shell.hidden = true;
                    const episode = box(make('chat-episode-history', root, 'details'), 182, 112);
                    episode.dataset.episodeTask = 'physical'; episode.open = firstPaint;
                    home = box(make('chat-subagents', episode), 182, 112);
                    home.dataset.map = ''; home.dataset.subagentsFor = 'physical';
                    records.set('physical', { root: shell, groupId: 'physical', episodeDisclosure: episode, items: [] });
                }
                const child = box(make('chat-live-card subagent', home), 185, 140);
                child.dataset.taskId = 'helper'; child.dataset.expanded = firstPaint ? '1' : '0';
                const timeline = box(make('chat-live-timeline', child), 185, 140); timeline.dataset.liveTimeline = '';
                passage = box(make('chat-live-line', timeline), 223, 30, timeline);
                passage.dataset.liveLineKey = firstPaint ? 'initial-key' : 'rebuilt-key'; passage.dataset.historyId = earlier.history_id;
                const find = passage.querySelector.bind(passage);
                passage.querySelector = selector => find(selector.replace(':scope > ', ''));
                if (!foundParent) passage.remove(); // a collapsed helper's timeline paint is deferred
                records.set('helper', { root: child, groupId: 'helper', parentGroupId: 'physical', isSubagent: true,
                    timelineEl: timeline, items: [], expandedLineKeys: new Set(firstPaint ? [passage.dataset.liveLineKey] : []),
                    _timelineDirty: !firstPaint });
            } else {
                const host = box(make('review-host', root), 185, 140), door = make('review-door', root, 'button');
                mounted.reviewsHostEl = host;
                mounted.reviewController = createReviewPresentationController({ host, summary: door,
                    disclosure: { sectionExpanded: firstPaint, expandedGroups: new Set(firstPaint ? [groupId] : []) },
                    onHydrate: () => { hydrates += 1; }, onDomWrite: mutate => {
                        mutate(); // The DOM double cannot parse this nesting; project the actual renderer's keys and disclosure.
                        const markup = host.innerHTML; host.replaceChildren();
                        const group = box(make('review-group', host), 185, 140);
                        group.dataset.reviewGroup = groupId;
                        group.dataset.open = /data-review-group="[^"]+" data-open="1"/.test(markup) ? '1' : '0';
                        group.hidden = group.dataset.open === '0' || /data-expanded="0"/.test(markup);
                        const keys = [...markup.matchAll(/data-review-attempt="([^"]+)"/g)];
                        keys.forEach(([, key], i) => {
                            const at = retired ? ({ 'chat:1': 185, 'chat:3': 263, 'chat:5': 223 })[key.split(':').slice(-2).join(':')]
                                : split ? ({ 'chat:1': 185, 'chat:3': 223, 'chat:5': 263 })[key.split(':').slice(-2).join(':')]
                                : keys.length === 2 && i === 0 ? 185 : 223;
                            const attempt = box(make('review-attempt', group), at, 30);
                            attempt.dataset.reviewAttempt = key;
                            if (at === 223) passage = attempt;
                        });
                    },
                });
            }
        }
        if (full) {
            const helper = records.get('helper');
            helper.items = byPage.includes(earlier) ? [{ historyId: earlier.history_id, lineKey: passage.dataset.liveLineKey,
                body: 'Preview', truncated: true, fullRef: 'child-result', fetchedFull: firstPaint ? fullWords : '' }] : [];
            drawNotes(helper);
        } else if (speech) {
            const helper = records.get('helper');
            helper.items = [...byPage].reverse().map(row => {
                const seq = row === earlier ? 1 : 4;
                const technical = seq === 1 && { count: 1, seqs: [[3, 3]], recent: [{ seq: 3, label: 'Observed tool event' }] };
                return { historyId: row.history_id, lineKey: seq === 1 ? passage.dataset.liveLineKey : 'continuation',
                    activity: { task_id: 'helper', run_id: 'run', after_seq: seq - 1, through_seq: technical ? 3 : seq,
                        technical, source: { kind: 'run_events', read_through: technical ? 3 : seq, events: technical ? 3 : 1,
                            ref: { root: 'artifact_store', kind: 'task_source', sha256: revision, size: 18,
                                path: `source_handles/delegated_activity/slice-${seq}.json` } },
                        parts: [{ kind: 'message', actor: 'claude/a01', seq, last_seq: seq, delta: true, fragments: 1,
                            text: seq === 1 ? 'First' : changed && !firstPaint ? ' and changed' : ' and last', speech: { key: 'utterance', op: 'fragment' } },
                        ...(technical ? [{ kind: 'thinking', actor: 'claude/a01', seq: 2, last_seq: 2, text: 'Recorded thought' }] : [])] } };
            });
            if (!helper._timelineDirty) { reconcileDelegatedItems(helper); drawNotes(helper); }
        } else if (plan) {
            if (rows.includes(first)) void hydrator.hydrate('visual', revision);
        } else for (const row of rows) mounted.reviewController.update(reviewGroupFromHistoryRow({
            system_type: 'skill_review', review_group: { id: groupId, surface: 'skill', skill: 'alpha',
                presentation_owner_task_id: 'visual', attempts: [{ ...row, id: row.history_id, status: 'clean', ts: '2026-12-15T10:00:00Z',
                    history_position: { source: 'chat', offset: Number(row.history_id.at(-1)) }, text: `Legacy text from ${row.history_id}` }] },
        }, pageCursor));
    }
    const pager = createChatHistoryPager({
        fetchPage(cursor, { around }) {
            reads.push(around || cursor);
            if (around) return { ...batch([], 'far'), anchor: { state: 'found', task_id: 'far' } };
            if (offline && cursor === 'newest') throw new Error('offline');
            return ['newest', 'before-newest'].includes(cursor) ? p0 : ['oldest', 'before-again'].includes(cursor) ? p2 : p1;
        },
        applyPage(rows, descriptor) {
            if (descriptor.direction !== 'around') paint(rows, descriptor.requestCursor);
            else records.set('far', { groupId: 'far', root: box(make('chat-live-card', feed), 3000, 100) });
        },
        releasePages(pages) {
            if (offline || (split ? [first, middle, earlier].some(row => pager.pageOf(row.history_id))
                : !pages.some(p => p.requestCursor === 'newest'))) return;
            mounted.root.remove(); mounted.reviewController?.destroy(); records.delete('visual');
            if (plan) hydrator.invalidateApplied('visual'); // the card owner's per-task disposal seam
            records.get('physical')?.root.remove(); records.delete('physical');
            if (standalone) records.get('helper')?.root.remove();
            records.delete('helper');
            firstPaint = false; mounted = null; byPage = [];
        },
        maxPages: split ? 2 : 3,
        yieldBetweenPages: async () => {},
    });
    const reading = { stick: false, nearBottom: () => false, cancel() {}, scroll() {}, claim: () => () => current };
    const historyReveal = createHistoryReveal({ pager, reading, feed, records, present: () => true,
        expand(record) {
            record.root.dataset.expanded = '1';
            if (record.groupId === 'helper') {
                openedDirectly++;
                if (!record.timelineEl.contains(passage)) record.timelineEl.append(passage);
                record._timelineDirty = false;
                drawNotes(record);
            }
        },
        expandLine(record, key) {
            record.expandedLineKeys.add(key); drawNotes(record);
            if (full && !record.items[0].fetchedFull) return new Promise(resolve => {
                resolveDetail = () => { record.items[0].fetchedFull = fullWords; drawNotes(record); resolve(); };
            });
        },
        readReview: (id, missing) => (hydrator.pending?.(id) || (missing ? hydrator.hydrate(id) : null)),
        reviewReady: hydrator.ready,
        surface(node) {
            if (node?.dataset.liveTimeline !== undefined && notes) {
                const helper = records.get('helper');
                const parent = records.get('physical');
                if (!parent) return node; // task map has no instance for an unparented helper
                shownFromMap++;
                parent.episodeDisclosure.open = true;
                helper.root.dataset.expanded = '1';
                reconcileDelegatedItems(helper);
                helper._timelineDirty = false;
                drawNotes(helper);
            }
            return node;
        } });
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records });
    let shade;
    try {
        pager.acceptRecent(retired ? seed : p0);
        if (retired) await pager.older();
        if (!offline) await pager.older();
        if (split) {
            await pager.older();
            assert.equal(pager.pageOf(first.history_id), null);
            assert.ok(mounted.reviewController.groups.get(groupId).attempts.some(a => a.historyId === first.history_id));
        }
        if (full) passage.querySelector('.chat-live-line-body-full').scrollTop = 27;
        const left = anchors.captureVisibleTimelineAnchor(null, { inPlace: false });
        assert.strictEqual(left.node, passage);
        if (speech) {
            assert.equal(left.cardChain[0].taskId, 'helper');
            assert.equal(left.cardChain.at(-1).taskId, 'visual');
            assert.deepEqual(records.get('helper').items[0].delegatedView.parts.map(part => part.text), ['First and last', 'Recorded thought']);
            assert.ok(protectedHistoryRows(feed, records).has(first.history_id), 'visible speech protects the joined source');
            assert.ok(passage.querySelector('.chat-delegated-events'));
            passage.querySelector('.chat-delegated-thinking').open = true;
        }
        shade = mountRoomWork({ page, statusBadge: badge, messagesDiv: feed, reading, historyReveal,
            liveCardRecords: records, works: () => workState([running('far')], room('working')),
            captureVisibleTimelineAnchor: anchors.captureVisibleTimelineAnchor,
            restoreVisibleTimelineAnchor: anchors.restoreVisibleTimelineAnchor });
        title.querySelector('.rw-trigger').click();
        header.querySelector('.rw-main').click();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(pager.pageOf(first.history_id), null, 'the old page is not in the new chain');
        assert.equal(feed.contains(left.node), offline, 'orphaned bubble versus actual card retirement');
        page.querySelector('.rw-back').click();
        await pager.whenIdle();
        await new Promise(resolve => setImmediate(resolve));
        if (full) {
            assert.equal(page.querySelector('.rw-back').hidden, false, 'the original full output is not mounted yet');
            assert.equal(passage.querySelector('.chat-live-line-body-full'), null);
            assert.equal(typeof resolveDetail, 'function', 'Back starts the necessary full-output read');
            resolveDetail(); resolveDetail = null;
            await new Promise(resolve => setImmediate(resolve));
        }
        if (plan) {
            assert.equal(hydrates, 2, 'one original and one cold review detail read');
            assert.equal(page.querySelector('.rw-back').hidden, false, 'the detail has not reached the mounted Review yet');
            assert.notEqual(page.children.find(el => el.getAttribute('role') === 'status').textContent, 'Returned to where you were reading.');
            if (cancelled) current = false;
            resolveDetail(detail);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(hydrates, 2, 'Back joined the replayed revision rather than starting a second read');
            if (cancelled) {
                assert.equal(passage.closest('[data-review-group]').dataset.open, '0', 'a superseded Back does not open the newly hydrated Review');
                assert.notEqual(page.children.find(el => el.getAttribute('role') === 'status').textContent, 'Returned to where you were reading.');
                return;
            }
        }
        assert.deepEqual(reads, offline ? ['task:far'] : plan || full ? ['before', 'task:far', plan ? 'newest' : 'older']
            : retired ? ['before-newest', 'before', 'before-again', 'task:far', 'newest']
            : split ? ['before', 'before-again', 'task:far', 'older', 'oldest']
            : ['before', 'task:far', 'newest', 'older']);
        assert.equal(page.children.find(el => el.getAttribute('role') === 'status').textContent,
            changed ? 'Returned to the nearest loaded place.' : 'Returned to where you were reading.');
        if (changed) {
            assert.equal(records.get('physical').episodeDisclosure.open, false, 'a changed line does not open the off-target disclosure');
            return;
        }
        assert.equal(passage.getBoundingClientRect().top, 23);
        if (speech) {
            if (standalone) {
                assert.equal(records.has('physical'), false, 'does not mint the missing parent');
                assert.equal(records.get('helper').root.parentElement, feed, 'the recovered helper stands on its own');
                assert.equal(records.get('visual').root.dataset.expanded, '0', 'leaves the unrelated card closed');
            } else assert.ok(records.get('physical').episodeDisclosure.open, 'reopens the physical episode');
            assert.deepEqual([shownFromMap, openedDirectly], standalone ? [0, 1] : [1, 0], 'one owner opens the card');
            assert.equal(passage.dataset.expanded, '1', 'the rebuilt Notes line itself is expanded');
            assert.ok(passage.querySelector('.chat-delegated-events'), 'the expanded technical event is mounted');
            assert.ok(passage.querySelector('.chat-delegated-source'), 'the expanded source link is mounted');
            assert.equal(passage.querySelector('.chat-delegated-thinking').open, true, 'the originally opened native details are restored');
        }
        if (full) {
            const output = passage.querySelector('.chat-live-line-body-full');
            assert.equal(output.textContent, fullWords);
            assert.equal(output.scrollTop, 27, 'Back settled the original scroll offset inside the full output');
        }
        if (!offline && !notes) {
            assert.equal(passage.dataset.reviewAttempt, left.reviewValue);
            if (retired) assert.deepEqual(mounted.reviewController.groups.get(groupId).attempts.map(a => a.historyId), ['chat:5']);
            else if (!plan) assert.deepEqual(mounted.reviewController.groups.get(groupId).attempts.map(a => a.summary),
                ['Legacy text from chat:1', `Legacy text from ${split ? 'chat:3' : 'chat:5'}`]);
            assert.equal(passage.closest('[data-review-group]').dataset.open, '1');
            if (!plan) assert.equal(hydrates, 0, 'the saved attempts were not substituted by a detail read');
        }
    } finally { resolveDetail?.(null); shade?.destroy(); mounted?.reviewController?.destroy(); hydrator.clear(); restoreDom(prior); }
});

test('Back reopens a nested helper at the page that still held its collapsed heading', async () => {
    const { prior, mount } = installDom();
    const make = (cls, parent, tag = 'div') => {
        const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
    };
    const page = make('page', mount), header = make('chat-page-header', page);
    const title = make('app-page-title-row', make('app-page-title-block', header));
    const badge = make('status-badge thinking', make('app-page-actions ui-chrome-group', header));
    const feed = make('chat-messages', page), records = new Map(), reads = [];
    feed.clientHeight = feed.offsetHeight = 300; feed.scrollHeight = 5000;
    feed.getBoundingClientRect = () => ({ top: 0, bottom: 300, height: 300, width: 600 });
    const size = { parent: [970, 150], helper: [1023, 55], sibling: [1700, 50], far: [3000, 100] };
    const box = (el, at, height) => {
        el.getBoundingClientRect = () => ({ top: at - feed.scrollTop, bottom: at - feed.scrollTop + height, height, width: 600 });
        const query = el.querySelectorAll.bind(el), matches = el.matches.bind(el);
        el.matches = selector => selector === '[data-live-summary-button]' ? 'liveSummaryButton' in el.dataset : matches(selector);
        el.querySelectorAll = selector => selector.includes(',') ? query('*').filter(child =>
            selector.split(',').some(part => child.matches(part))) : query(selector);
        el.closest = selector => { for (let p = el; p && p !== feed; p = p.parentElement) if (p.matches(selector)) return p; return null; };
        return el;
    };
    const row = (task_id, history_id) => ({ task_id, history_id });
    const batch = (page_cursor, messages, next_cursor = null) => ({ page_cursor, messages, next_cursor, has_more: Boolean(next_cursor) });
    const newest = row('helper', 'progress:120'), surviving = row('helper', 'progress:110');
    const p0 = batch('newest', [newest], 'before-helper');
    const p1 = batch('older-helper', [row('parent', 'chat:11'), surviving], 'before-sibling');
    const p2 = batch('older-sibling', [row('sibling', 'chat:7')]);
    const far = { ...batch('far', [row('far', 'chat:520')]), anchor: { state: 'found', task_id: 'far' } };
    const savedPages = Object.fromEntries([p0, p1, p2, far].map(data => [data.page_cursor, data.messages]));
    const pager = createChatHistoryPager({
        maxPages: 2,
        fetchPage(cursor, { around }) {
            reads.push(around || cursor);
            return around ? far : ['before-helper', 'older-helper'].includes(cursor) ? p1 : p2;
        },
        applyPage(rows) {
            for (const { history_id: id, task_id: taskId } of rows) {
                let record = records.get(taskId);
                const isSubagent = taskId === 'helper', parent = isSubagent && records.get('parent')?.root;
                if (!record) {
                    const root = box(make(isSubagent ? 'chat-live-card subagent' : 'chat-live-card', parent || feed), ...size[taskId]);
                    const [historySource, historyOffset] = id.split(':');
                    Object.assign(root.dataset, { taskId, expanded: '0', historySource, historyOffset });
                    record = { root, groupId: taskId, isSubagent, historyIds: new Set(), items: [] };
                    if (isSubagent) {
                        record.summaryButtonEl = box(make('helper-heading', root, 'button'), size.helper[0], 27);
                        record.summaryButtonEl.dataset.liveSummaryButton = '';
                    }
                    records.set(taskId, record);
                } else if (parent && record.root.parentElement !== parent) parent.appendChild(record.root);
                record.historyIds.add(id);
            }
        },
        isPageProtected: (_page, ids, sample) => [...(sample.ids ??= protectedHistoryRows(feed, records))].some(id => ids.has(id)),
        releasePages(pages) {
            for (const { requestCursor } of pages) for (const { task_id, history_id } of savedPages[requestCursor]) {
                const record = records.get(task_id);
                if (record?.historyIds.delete(history_id) && !record.historyIds.size) { record.root.remove(); records.delete(task_id); }
            }
        },
    });
    const reading = { stick: false, nearBottom: () => false, cancel() {}, scroll() {}, claim: () => () => true };
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records });
    let shade;
    try {
        pager.acceptRecent(p0);
        const child = records.get('helper');
        await pager.older(); await pager.older();
        assert.strictEqual(child.root.parentElement, records.get('parent').root, 'the standalone helper was nested');
        assert.equal(child.root.dataset.historyOffset, '120', 'nesting left its original placement stamp');
        assert.equal(pager.pageOf(newest.history_id), null);
        assert.deepEqual([...child.historyIds], [surviving.history_id]);
        feed.scrollTop = 1000;
        const left = anchors.captureVisibleTimelineAnchor(null, { inPlace: false });
        assert.strictEqual(left.node, child.summaryButtonEl);
        assert.ok(protectedHistoryRows(feed, records).has(surviving.history_id));
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: feed, reading, historyPager: pager,
            liveCardRecords: records, works: () => workState([running('far')], room('working')), ...anchors });
        title.querySelector('.rw-trigger').click();
        header.querySelector('.rw-main').click();
        await new Promise(resolve => setImmediate(resolve));
        pager.trim(); // the reader reached the far work and no longer protects the old heading
        assert.equal(child.root.isConnected, false, 'the old helper has actually been let go');
        page.querySelector('.rw-back').click();
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(reads, ['before-helper', 'before-sibling', 'task:far', 'older-helper']);
        assert.equal(page.children.find(el => el.getAttribute('role') === 'status').textContent, 'Returned to where you were reading.');
        const restored = records.get('helper');
        assert.notEqual(restored, child);
        assert.equal(restored.root.dataset.expanded, '0');
        assert.equal(restored.summaryButtonEl.getBoundingClientRect().top, left.offset);
    } finally { shade?.destroy(); pager.destroy(); restoreDom(prior); }
});

for (const asPanel of [false, true]) for (const [words, expected] of [
    [{ wakeSummary: 'Export fixed.' }, 'Export fixed.'],
    [{ wakeSummary: 'Export fixed.', suggestedName: 'Export fixed.' }, ''],
    [{ wakeSummary: 'Export fixed.', causeHeld: true, collapsedActivity: 'The upload failed.' }, 'The upload failed.'],
    [{}, ''],
]) test(`settled room row keeps its closing words, never its old focus (${asPanel}, ${expected})`, () => {
    const { prior, mount } = installDom();
    let shade;
    try {
        const node = (cls, parent) => { const el = document.createElement('div'); el.className = cls; parent.appendChild(el); return el; };
        const panel = asPanel ? node('project-panel', mount) : mount;
        const page = node('page', panel), header = node(asPanel ? 'project-panel-bar' : 'chat-page-header', page);
        if (asPanel) page.closest = selector => selector === '.project-panel' ? panel : null;
        const titleRow = node('app-page-title-row', node('app-page-title-block', header));
        const badge = node('status-badge', node('app-page-actions', header));
        const messages = node('chat-messages', page);
        const record = { root: node('chat-live-card', messages), groupId: 't-run', phase: 'working',
            collapsedActivity: 'Old activity.', ...words };
        let works = [running('t-run', { focus: { text: 'Testing the export.', at: null } })];
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, asPanel,
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState(works), liveCardRecords: new Map([['t-run', record]]), pendingSubmissions: new Map() });
        titleRow.children.find(el => el.classList.contains('rw-trigger')).click();
        const list = header.children.find(el => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        assert.equal(list.children[0].querySelector('.rw-focus').textContent, 'Testing the export.');
        Object.assign(record, { finished: true, phase: words.causeHeld ? 'error' : 'done' });
        works = [];
        shade.update(); nextFrame();
        assert.equal(list.children[0].dataset.settled, '1');
        assert.equal(list.children[0].querySelector('.rw-focus').textContent, expected);
        assert.equal(list.children[0].querySelector('.rw-focus').hidden, !expected);
    } finally { shade?.destroy(); restoreDom(prior); }
});

test('a Project\'s latest task that was cut off says why while its wrap-up still runs, never its last step', () => {
    const { prior, mount } = installDom();
    let shade;
    try {
        const node = (cls, parent) => { const el = document.createElement('div'); el.className = cls; parent.appendChild(el); return el; };
        const panel = node('project-panel', mount), page = node('page', panel), header = node('project-panel-bar', page);
        page.closest = selector => selector === '.project-panel' ? panel : null;
        const titleRow = node('app-page-title-row', node('app-page-title-block', header));
        const badge = node('status-badge', node('app-page-actions', header)), messages = node('chat-messages', page);
        const record = { root: node('chat-live-card', messages), groupId: 't-run', phase: 'working', finalizingHold: true, collapsedActivity: 'Reading the map.',
            observedOutcome: 'cancelled', observedCause: { outcome: 'cancelled', text: 'The workers restarted.' } };
        shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, asPanel: true,
            ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} },
            works: () => workState([]), liveCardRecords: new Map([['t-run', record]]), pendingSubmissions: new Map() });
        titleRow.children.find(el => el.classList.contains('rw-trigger')).click();
        const list = header.children.find(el => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const focus = () => list.querySelector('.rw-focus');
        assert.deepEqual([focus().textContent, focus().hidden], ['The workers restarted.', false]);
        Object.assign(record, { finalizingHold: false, observedOutcome: '', observedCause: null });
        shade.update(); nextFrame();
        assert.equal(focus().hidden, true, 'a task still at work says no closing words');
    } finally { shade?.destroy?.(); restoreDom(prior); }
});

test('a settled row of a work named by its closing sentence says the longer line once, as its name; another name keeps its line', () => {
    const line = 'Проверил оба формата, в т. ч. таблицы.';
    const cut = 'Проверил оба формата, в т.';
    for (const [name, shown, focus] of [[cut, line, ''], ['Проверил оба формата', 'Проверил оба формата', line]]) {
        const { prior, mount } = installDom();
        let shade;
        try {
            const node = (cls, parent) => { const el = document.createElement('div'); el.className = cls; parent.appendChild(el); return el; };
            const page = node('page', mount), header = node('chat-page-header', page);
            const titleRow = node('app-page-title-row', node('app-page-title-block', header));
            const badge = node('status-badge', node('app-page-actions', header));
            const messages = node('chat-messages', page);
            const record = { root: node('chat-live-card', messages), groupId: 't-run', phase: 'working', isSubagent: false,
                suggestedName: '', titleEl: { textContent: '' } };
            const records = new Map([['t-run', record]]);
            const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
            let works = [running('t-run')];
            shade = createRoomWork({ page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
                reading: { cancel() {}, scroll() {} }, works: () => workState(works), liveCardRecords: records,
                pendingSubmissions: new Map() });
            titleRow.children.find(el => el.classList.contains('rw-trigger')).click();
            const list = header.children.find(el => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
            // The ending lands as chat.js lands it: the name, then its closing sentence and episode facts.
            episodes.rename(record, name);
            Object.assign(record, { finished: true, phase: 'done', wakeSummary: cut, wakeLine: line });
            episodes.note(record, { suggested_name: name, wake_summary: cut, wake_line: line });
            works = [];
            shade.update(); nextFrame();
            assert.equal(list.children[0].querySelector('.rw-name').textContent, shown);
            assert.equal(list.children[0].querySelector('.rw-focus').textContent, focus);
        } finally { shade?.destroy(); restoreDom(prior); }
    }
});

test('Back to reading and bookmark serialization keep a straddling top card when a temporary neighbour below it disappears', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade;
    try {
        const node = (cls, parent) => { const el = document.createElement('div'); el.className = cls; parent.appendChild(el); return el; };
        const page = node('page', mount);
        const header = node('chat-page-header', page);
        const titleRow = node('app-page-title-row', node('app-page-title-block', header));
        const badge = node('status-badge thinking', node('app-page-actions ui-chrome-group', header));
        const messages = node('chat-messages', page);
        messages.offsetHeight = 750;
        messages.clientHeight = 750;
        let scrollTop = 2000;
        Object.defineProperty(messages, 'scrollTop', {
            get: () => scrollTop,
            set: (value) => { scrollTop = Math.max(0, Math.min(4250, value)); },
        });
        messages.getBoundingClientRect = () => ({ top: 0, bottom: 750, left: 0, right: 600, width: 600, height: 750 });

        const placeRow = (el, y, height) => {
            el.getBoundingClientRect = () => ({ top: y - scrollTop, bottom: y - scrollTop + height, left: 0, right: 600, width: 600, height });
            el.getClientRects = () => [el.getBoundingClientRect()];
            el.closest = (selector) => {
                if (selector === '[data-history-id]' && el.dataset.historyId) return el;
                if (selector === '.chat-live-card' && el.classList.contains('chat-live-card')) return el;
                return null;
            };
            return el;
        };

        const topCard = placeRow(node('chat-bubble chat-card-bubble', messages), 1700, 380);
        topCard.dataset.historyId = 'card:top';
        const tempQuestion = placeRow(node('chat-bubble project-question', messages), 2094, 140);
        const targetCard = placeRow(node('chat-live-card', messages), 3800, 200);
        targetCard.dataset.taskId = 't-jump';
        messages.scrollHeight = 5000;

        const records = new Map([['t-jump', { root: targetCard, groupId: 't-jump', phase: 'working' }]]);
        const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });
        const pageLookups = [];
        const historyPager = {
            pageOf: (id) => { pageLookups.push(id); return id === 'card:top' ? 'replay:top-card' : null; },
            revisit: async () => ({ status: 'applied' }),
            around: async () => ({ status: 'applied' }),
        };
        let landing;
        const reading = { stick: false, nearBottom: () => false, cancel() {}, scroll(node) { landing = node; }, claim: () => () => true };
        shade = createRoomWork({
            page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true }, reading, historyPager,
            captureVisibleTimelineAnchor: anchors.captureVisibleTimelineAnchor,
            restoreVisibleTimelineAnchor: anchors.restoreVisibleTimelineAnchor,
            works: () => workState([running('t-jump', { name: 'Target work' })], room('working')),
            liveCardRecords: records, pendingSubmissions: new Map(),
        });

        assert.equal(anchors.captureVisibleTimelineAnchor().node, tempQuestion, 'in-place capture still steps to the visible neighbour');
        const serialized = anchors.serializeTimelineAnchor();
        assert.equal(serialized.historyId, 'card:top');
        assert.equal(serialized.offset, -300);

        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const back = page.children.find((el) => el.classList.contains('rw-back'));
        const live = page.children.find((el) => el.getAttribute('role') === 'status');

        trigger.click();
        list.children[0].querySelector('.rw-main').click();
        assert.equal(scrollTop, 3780);
        assert.equal(landing, targetCard, 'the card takes over from any saved preview');
        assert.equal(back.hidden, false);
        assert.deepEqual(pageLookups, ['card:top']);

        tempQuestion.remove();
        back.click();
        await new Promise((resolve) => setTimeout(resolve, 0));

        assert.equal(back.hidden, true);
        assert.equal(live.textContent, 'Returned to where you were reading.');
        assert.equal(scrollTop, 2000);
    } finally { shade?.destroy(); restoreDom(prior); }
});

test('Back to a let-go card lands on its moved work\'s portal when the work facts tie them, else reads its page before a neighbour', async () => {
    // The reader read a card (`saved`) and went to another work; that card's page was let go, a neighbouring message
    // stays. The work went on in an attempt now in a Project (`r-last`), its portal shown here. Back lands on the portal,
    // reading nothing, when the work facts tie it to the saved card (the census's work id, its first root: listed now, or
    // kept by the portal once listed, as after that attempt ended), directly or through the Continue links this chat saw
    // either way. Otherwise it reads the page left again first: drawn (200), the card itself; refused (409, the room's
    // view changed), the neighbour.
    const after = (id) => ({ 'r-next': 'r-last' })[id], before = (id) => ({ 'r-next': 'r-root' })[id];
    // [saved, the census's work id of r-last (none: it ended, no snapshot lists it), the work id its portal kept, links, read, lands]
    for (const [saved, workId, kept, episodes, read, lands, pageHeld] of [
        ['r-root', 'r-root', '', undefined, 409, 'portal'], ['r-root', 'r-last', '', undefined, 409, 'neighbour'],
        ['r-root', 'r-root', '', undefined, 409, 'portal', true],
        ['r-next', 'r-root', '', { predecessorOf: before }, 409, 'portal'], ['r-next', 'r-root', '', { successorOf: after }, 409, 'portal'],
        ['r-next', 'r-root', '', undefined, 409, 'neighbour'], ['r-root', '', 'r-root', undefined, 409, 'portal'],
        ['r-next', '', 'r-root', { predecessorOf: before }, 409, 'portal'], ['r-next', '', '', { successorOf: after }, 409, 'portal'],
        ['r-next', '', 'r-root', undefined, 409, 'neighbour'], ['r-root', '', 'r-last', undefined, 409, 'neighbour'],
        ['r-root', 'r-last', '', undefined, 200, 'card']]) {
        const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
        let shade;
        try {
            const node = (cls, parent) => { const el = document.createElement('div'); el.className = cls; parent.appendChild(el); return el; };
            const page = node('page', mount);
            const header = node('chat-page-header', page);
            const titleRow = node('app-page-title-row', node('app-page-title-block', header));
            const badge = node('status-badge thinking', node('app-page-actions ui-chrome-group', header));
            const messages = node('chat-messages', page);
            messages.offsetHeight = 750;
            messages.clientHeight = 750;
            let scrollTop = 2000;
            Object.defineProperty(messages, 'scrollTop', { get: () => scrollTop, set: (value) => { scrollTop = Math.max(0, Math.min(5250, value)); } });
            messages.getBoundingClientRect = () => ({ top: 0, bottom: 750, left: 0, right: 600, width: 600, height: 750 });
            messages.scrollHeight = 6000;
            const placeRow = (el, y, height) => {
                el.getBoundingClientRect = () => ({ top: y - scrollTop, bottom: y - scrollTop + height, left: 0, right: 600, width: 600, height });
                el.getClientRects = () => [el.getBoundingClientRect()];
                el.closest = (selector) => ((selector === '[data-history-id]' && el.dataset.historyId)
                    || (selector === '.chat-live-card' && el.classList.contains('chat-live-card')) ? el : null);
                return el;
            };
            const card = (id, y, height) => { const el = placeRow(node('chat-live-card', messages), y, height); el.dataset.taskId = id; return el; };
            const savedCard = card(saved, 1700, 900);
            const neighbour = placeRow(node('chat-bubble', messages), 2600, 80);
            neighbour.dataset.historyId = 'chat:after';
            const portal = card('r-last', 4300, 120);
            portal.dataset.portal = '1';
            const records = new Map([[saved, savedCard], ['r-far', card('r-far', 3800, 200)], ['r-last', portal]]
                .map(([id, root]) => [id, { root, groupId: id }]));
            const ownSource = `progress:${saved === 'r-root' ? 12 : 34}`;
            const savedRecord = records.get(saved);
            savedRecord.historyIds = new Set([ownSource]);
            if (kept) records.get('r-last').portalWork = kept;
            const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });
            const revisits = [];
            let letGo = false;
            const revisit = async (cursor) => {
                revisits.push(cursor);
                if (read !== 200) return { status: 'error', error: { status: read } };
                messages.insertBefore(savedCard, neighbour);  // the page read again draws the card left
                records.set(saved, savedRecord);
                letGo = false;
                return { status: 'applied' };
            };
            const reading = { stick: false, nearBottom: () => false, cancel() {}, scroll() {}, claim: () => () => true };
            const listed = workId ? [work_({ activity_id: 'r-last', chat_id: 7, kind: 'managed_task', project_id: 'alpha' }, { work_id: workId })] : [];
            shade = createRoomWork({
                page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true }, reading, episodes,
                historyPager: { pageOf: (id) => id === ownSource && (!letGo || pageHeld) ? 'replay:left'
                    : id === neighbour.dataset.historyId ? 'replay:neighbour' : null, revisit },
                captureVisibleTimelineAnchor: anchors.captureVisibleTimelineAnchor, restoreVisibleTimelineAnchor: anchors.restoreVisibleTimelineAnchor,
                works: () => workState([running('r-far'), ...listed], room('working')),
                liveCardRecords: records, pendingSubmissions: new Map(),
            });
            titleRow.children.find((el) => el.classList.contains('rw-trigger')).click();
            header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list').children[0]
                .querySelector('.rw-main').click();
            savedCard.remove();  // its page let go
            records.delete(saved);
            letGo = true;
            page.children.find((el) => el.classList.contains('rw-back')).click();
            await new Promise((resolve) => setTimeout(resolve, 0));
            assert.deepEqual([page.children.find((el) => el.getAttribute('role') === 'status').textContent, scrollTop, revisits],
                [lands === 'card' ? 'Returned to where you were reading.' : 'Returned to the nearest loaded place.',
                    lands === 'portal' ? 4300 : 2000, lands === 'portal' ? [] : ['replay:left']], `${saved} ${workId} ${kept} ${read} ${lands}`);
        } finally { shade?.destroy(); restoreDom(prior); }
    }
});

test('Back to reading restores the +74 px neighbour message when a straddling temporary card above it disappears', async () => {
    for (const viaQuestion of [false, true]) {
        const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
        let shade;
        try {
            const node = (cls, parent) => { const el = document.createElement('div'); el.className = cls; parent.appendChild(el); return el; };
            const page = node('page', mount);
            const header = node('chat-page-header', page);
            const titleRow = node('app-page-title-row', node('app-page-title-block', header));
            const badge = node('status-badge thinking', node('app-page-actions ui-chrome-group', header));
            const messages = node('chat-messages', page);
            messages.offsetHeight = 750;
            messages.clientHeight = 750;
            let scrollTop = 2000;
            Object.defineProperty(messages, 'scrollTop', {
                get: () => scrollTop,
                set: (value) => { scrollTop = Math.max(0, Math.min(4250, value)); },
            });
            messages.getBoundingClientRect = () => ({ top: 0, bottom: 750, left: 0, right: 600, width: 600, height: 750 });

            const placeRow = (el, state) => {
                el.getBoundingClientRect = () => ({ top: state.y - scrollTop, bottom: state.y - scrollTop + state.h, left: 0, right: 600, width: 600, height: state.h });
                el.getClientRects = () => [el.getBoundingClientRect()];
                el.closest = (selector) => {
                    if (selector === '[data-history-id]' && el.dataset.historyId) return el;
                    if (selector === '.chat-live-card' && el.classList.contains('chat-live-card')) return el;
                    return null;
                };
                return el;
            };

            const tempPos = { y: 1760, h: 300 }; // [-240..+60], tail visible at top
            const msgPos = { y: 2074, h: 120 }; // +74 px
            const targetPos = { y: 3800, h: 200 };
            const tempCard = placeRow(node('chat-live-card', messages), tempPos);
            tempCard.dataset.taskId = 't-temp';
            const message = placeRow(node('chat-bubble', messages), msgPos);
            message.dataset.historyId = 'chat:42';
            const targetCard = placeRow(node('chat-live-card', messages), targetPos);
            targetCard.dataset.taskId = 't-jump';
            messages.scrollHeight = 5000;

            const records = new Map([
                ['t-temp', { root: tempCard, groupId: 't-temp', phase: 'working', items: [] }],
                ['t-jump', { root: targetCard, groupId: 't-jump', phase: 'working', items: [] }],
            ]);
            const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });
            const reading = { stick: false, nearBottom: () => false, cancel() {}, scroll() {}, claim: () => () => true };
            shade = createRoomWork({
                page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true }, reading,
                revealQuestion: async () => { scrollTop = 3600; return true; },
                captureVisibleTimelineAnchor: anchors.captureVisibleTimelineAnchor,
                restoreVisibleTimelineAnchor: anchors.restoreVisibleTimelineAnchor,
                works: () => workState([viaQuestion ? asking('t-jump', 'q-1') : running('t-jump', { name: 'Target work' })], room('working')),
                liveCardRecords: records, pendingSubmissions: new Map(),
            });

            const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
            const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
            const back = page.children.find((el) => el.classList.contains('rw-back'));

            trigger.click();
            if (viaQuestion) list.children[0].querySelector('.rw-verb').children[0].click();
            else list.children[0].querySelector('.rw-main').click();
            await new Promise((resolve) => setTimeout(resolve, 0));
            assert.equal(back.hidden, false);

            // Temporary card vanishes while away; message shifts up in flow, still loaded in the feed.
            tempCard.remove();
            records.delete('t-temp');
            msgPos.y = 1760;

            back.click();
            await new Promise((resolve) => setTimeout(resolve, 0));
            assert.equal(back.hidden, true, `Back succeeds (${viaQuestion ? 'View question' : 'work'}) instead of reporting unloaded`);
            assert.equal(message.getBoundingClientRect().top, 74, 'neighbour message is restored to its original +74 px');
        } finally { shade?.destroy(); restoreDom(prior); }
    }
});

// Main lets a silent work's card go once the reader has left it (task_origin.js) and keeps its record, until its page goes too.
for (const [name, start, kept, words] of [
    ['stands the card he read again', 2000, true, 'Returned to where you were reading.'],
    ['stands the card he had below the last line of a message again', 1940, true, 'Returned to where you were reading.'],
    ['to a card let go with its page takes the row below it', 2000, false, 'Returned to the nearest loaded place.'],
]) {
    test(`Back from View question ${name}, and reads no page`, async () => {
        const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
        let shade;
        try {
            const node = (cls, parent) => { const el = document.createElement('div'); el.className = cls; parent.appendChild(el); return el; };
            const page = node('page', mount);
            const header = node('chat-page-header', page);
            const titleRow = node('app-page-title-row', node('app-page-title-block', header));
            const badge = node('status-badge thinking', node('app-page-actions ui-chrome-group', header));
            const messages = node('chat-messages', page);
            messages.offsetHeight = messages.clientHeight = 750;
            messages.scrollHeight = 5000;
            let scrollTop = start;
            Object.defineProperty(messages, 'scrollTop', { get: () => scrollTop, set: (value) => { scrollTop = Math.max(0, Math.min(4250, value)); } });
            messages.getBoundingClientRect = () => ({ top: 0, bottom: 750, left: 0, right: 600, width: 600, height: 750 });
            const placed = (cls, y, height) => {
                const el = node(cls, messages);
                el.y = y;
                el.getBoundingClientRect = () => ({ top: el.y - scrollTop, bottom: el.y - scrollTop + height, left: 0, right: 600, width: 600, height });
                el.getClientRects = () => [el.getBoundingClientRect()];
                el.closest = (selector) => ((selector === '[data-history-id]' && el.dataset.historyId)
                    || (selector === '.chat-live-card' && el.classList.contains('chat-live-card')) ? el : null);
                return el;
            };
            const above = placed('chat-bubble', 1700, 250), card = placed('chat-live-card', 1960, 300), below = placed('chat-bubble', 2274, 120);
            card.dataset.taskId = 't-wake';
            above.dataset.historyId = 'chat:41';
            below.dataset.historyId = 'chat:42';
            const record = { root: card, groupId: 't-wake', items: [] }, records = new Map([['t-wake', record]]);
            const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });
            const reading = { stick: false, nearBottom: () => false, cancel() {}, scroll() {}, claim: () => () => true };
            const read = [];
            shade = createRoomWork({
                page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true }, reading,
                historyReveal: createHistoryReveal({ feed: messages, records, reading, present: () => true,
                    pager: { pageOf: () => 'replay:left', revisit: async (cursor) => { read.push(cursor); return { status: 'applied' }; } },
                    show: () => { messages.insertBefore(card, below); below.y = 2274; } }),
                revealQuestion: async () => { scrollTop = 3600; return true; },
                captureVisibleTimelineAnchor: anchors.captureVisibleTimelineAnchor, restoreVisibleTimelineAnchor: anchors.restoreVisibleTimelineAnchor,
                works: () => workState([asking('t-ask', 'q-1')], room('working')), liveCardRecords: records, pendingSubmissions: new Map(),
            });
            titleRow.children.find((el) => el.classList.contains('rw-trigger')).click();
            header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list').children[0]
                .querySelector('.rw-verb').children[0].click();
            await new Promise((resolve) => setTimeout(resolve, 0));
            card.remove();
            below.y = 1960;  // the rows below close up
            if (!kept) records.delete('t-wake');
            page.children.find((el) => el.classList.contains('rw-back')).click();
            await new Promise((resolve) => setTimeout(resolve, 0));
            assert.equal(card.isConnected, kept);
            assert.equal((kept ? card : below).getBoundingClientRect().top, (kept ? 1960 : 2274) - start, 'where he read it');
            assert.equal(page.children.find((el) => el.getAttribute('role') === 'status').textContent, words);
            assert.deepEqual(read, []);
        } finally { shade?.destroy(); restoreDom(prior); }
    });
}

test('navigating from the bottom edge through View question and Back keeps auto-follow for the next 160 px reply', async () => {
    const { prior, mount } = installDom(async () => ({ ok: true, json: async () => ({}) }));
    let shade;
    try {
        const node = (cls, parent) => { const el = document.createElement('div'); el.className = cls; parent.appendChild(el); return el; };
        const page = node('page', mount);
        const header = node('chat-page-header', page);
        const titleRow = node('app-page-title-row', node('app-page-title-block', header));
        const badge = node('status-badge', node('app-page-actions ui-chrome-group', header));
        const messages = node('chat-messages', page);
        messages.offsetHeight = 400;
        let scrollHeight = 2000, scrollTop = 1600;
        Object.defineProperty(messages, 'clientHeight', { get: () => 400 });
        Object.defineProperty(messages, 'scrollHeight', { get: () => scrollHeight, set: (v) => { scrollHeight = v; } });
        Object.defineProperty(messages, 'scrollTop', {
            get: () => scrollTop,
            set: (value) => { scrollTop = Math.max(0, Math.min(scrollHeight - 400, value)); },
        });
        messages.getBoundingClientRect = () => ({ top: 0, bottom: 400, left: 0, right: 600, width: 600, height: 400 });
        const bottomRow = node('chat-bubble', messages);
        bottomRow.dataset.historyId = 'chat:99';
        bottomRow.getBoundingClientRect = () => ({ top: 1900 - scrollTop, bottom: 2000 - scrollTop, left: 0, right: 600, width: 600, height: 100 });
        bottomRow.getClientRects = () => [bottomRow.getBoundingClientRect()];
        scrollHeight = 2000;

        const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: new Map() });
        const reading = {
            stick: true,
            nearBottom: () => messages.scrollHeight - messages.scrollTop - messages.clientHeight <= 48,
            cancel() {},
            scroll() {},
            claim: () => () => true,
        };
        shade = createRoomWork({
            page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true }, reading,
            historyPager: { pageOf: () => 'replay:present', revisit: async () => ({ status: 'applied' }), around: async () => ({ status: 'applied' }) },
            showLatest: async () => { messages.scrollTop = messages.scrollHeight; reading.stick = true; },
            revealQuestion: async () => { reading.stick = false; messages.scrollTop = 400; return true; },
            captureVisibleTimelineAnchor: anchors.captureVisibleTimelineAnchor,
            restoreVisibleTimelineAnchor: anchors.restoreVisibleTimelineAnchor,
            works: () => workState([asking('t-ask', 'q-present')], room('waiting')),
            liveCardRecords: new Map(), pendingSubmissions: new Map(),
        });

        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const back = page.children.find((el) => el.classList.contains('rw-back'));

        trigger.click();
        list.children[0].querySelector('.rw-verb').children[0].click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(reading.stick, false);
        assert.equal(messages.scrollTop, 400);

        back.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(reading.stick, true, 'Back from View question restores present auto-follow');
        // Next 160 px reply arrives while following.
        messages.scrollHeight += 160;
        if (reading.stick) messages.scrollTop = messages.scrollHeight;
        assert.equal(messages.scrollHeight - messages.scrollTop - messages.clientHeight, 0, 'zero gap after 160 px reply');
    } finally { shade?.destroy(); restoreDom(prior); }
});

test('a queued row\'s details say behind which work it stands only while it is listed; an ended row never does', () => {
    // Review round 1 (B2): a row that left the list keeps its place and old facts; its details must not still claim
    // that it stands behind another work.
    const queued = SERVER_CASES.queued_behind_folder.works[1];
    const row = { kind: 'task', confirmed: true, settled: false, view: {}, work: queued };
    const behind = (lines) => lines.filter(([label]) => label === 'Behind').map(([, words]) => words);
    assert.deepEqual(behind(rowDetailLines(row)), ['qh keeps the folder /work/shared']);
    assert.deepEqual(behind(rowDetailLines({ ...row, settled: true })), [], 'an ended row');
    assert.deepEqual(behind(rowDetailLines({ ...row, confirmed: false })), [], 'an unconfirmed row');
});

test('an open room menu withdraws actions whose target changed under the same label while keeping unchanged commands actionable', async () => {
    const posts = [];
    let failing = null;  // a task read that fails, by its answer or by none
    const { prior, mount } = installDom(async (url, init) => {
        if ((init?.method || 'GET') === 'POST') posts.push([String(url), init?.body ? JSON.parse(init.body) : null]);
        else if (failing) return failing();
        return { ok: true, json: async () => ({ ok: true, status: 'completed', state: 'paused' }) };
    });
    const priorObserver = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    globalThis.window.innerWidth = 1024;
    globalThis.window.setTimeout = setTimeout;
    globalThis.window.clearTimeout = clearTimeout;
    let shade = null;
    try {
        const node = (tag, cls, parent) => {
            const el = document.createElement(tag); el.className = cls; parent.appendChild(el); return el;
        };
        const page = node('div', 'page', mount);
        const header = node('div', 'chat-page-header', page);
        const titleRow = node('div', 'app-page-title-row', node('div', 'app-page-title-block', header));
        const badge = node('span', 'status-badge thinking', node('div', 'app-page-actions ui-chrome-group', header));
        const messages = node('div', 'chat-messages', page);
        const answeredWork = (pauseTarget, stopTargets) => work_({ activity_id: 'w-chain', chat_id: 1, kind: 'managed_task' }, {
            name: 'Release follow-up', episode: { task_id: 's-latest', live: false }, outcome: 'completed', members: { ids: [] },
            controls: [
                { action: 'pause', target: pauseTarget },
                ...stopTargets.map((target) => ({ action: 'stop', target, scope: 'cascade' })),
            ],
        });
        let works = [answeredWork('p-1', ['p-1', 'p-2'])];
        shade = createRoomWork({
            page, statusBadge: badge, messagesDiv: messages, ws: { isConnected: () => true },
            reading: { cancel() {}, scroll() {} },
            works: () => workState(works, room('working')),
            liveCardRecords: new Map(), pendingSubmissions: new Map(),
        });
        const trigger = titleRow.children.find((el) => el.classList.contains('rw-trigger'));
        const list = header.children.find((el) => el.classList.contains('rw-shade-anchor')).children[0].querySelector('.rw-list');
        const more = () => list.children.find((el) => el.dataset.id === 'w-chain')?.querySelector('.rw-more');
        const menu = () => document.body.querySelector('.task-control-menu');
        const press = (el) => {
            for (const fn of el.listeners.get('click') || []) fn({ stopPropagation() {}, target: el });
        };
        const settle = async () => { for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };
        const openMenu = async () => {
            press(more());
            await settle();
            const portal = menu();
            assert.ok(portal, 'room menu opened');
            return portal;
        };

        trigger.click();
        assert.equal(shade.isOpen(), true);

        // Fresh state shifts Pause from p-1 to p-2 under the exact same labels (Pause, Stop now) and episode (s-latest):
        // before repaint, pressing stale Pause dispatches nothing.
        let portal = await openMenu();
        assert.deepEqual(portal.querySelectorAll('[data-task-control]').map((item) => [item.dataset.taskControl, item.textContent]),
            [['pause', 'Pause'], ['stop_now', 'Stop now']]);
        works = [answeredWork('p-2', ['p-1', 'p-2'])];
        press(portal.querySelector('[data-task-control="pause"]'));
        await settle();
        assert.deepEqual(posts, [], 'stale Pause whose target moved p-1 -> p-2 sends no control request');

        // Same target shift on Pause (p-2 -> p-1) while Stop now keeps identical targets (['p-1', 'p-2']):
        // before repaint, unchanged Stop now stays actionable on its recorded targets.
        portal = await openMenu();
        works = [answeredWork('p-1', ['p-1', 'p-2'])];
        press(portal.querySelector('[data-task-control="stop_now"]'));
        await settle();
        assert.deepEqual(posts.map(([url]) => url), ['/api/tasks/p-1/cancel', '/api/tasks/p-2/cancel'],
            'unchanged Stop now stays actionable on its exact targets');
        posts.length = 0;

        // Repaint with unchanged targets keeps the open portal mounted; repaint after Pause target changes under
        // the same labels withdraws it immediately, and flapping back cannot revive the withdrawn menu.
        portal = await openMenu();
        shade.update(); nextFrame();
        assert.equal(menu(), portal, 'repaint with unchanged targets keeps the open menu mounted');
        assert.equal(more().getAttribute('aria-expanded'), 'true');
        works = [answeredWork('p-2', ['p-1', 'p-2'])];
        shade.update(); nextFrame();
        assert.equal(menu(), null, 'repaint after Pause target change withdraws the stale portal');
        assert.equal(more().getAttribute('aria-expanded'), 'false');
        works = [answeredWork('p-1', ['p-1', 'p-2'])];
        press(portal.querySelector('[data-task-control="pause"]'));
        await settle();
        assert.deepEqual(posts, [], 'withdrawn menu item cannot regain authority even if state flaps back');

        // Reopening after withdrawal binds the current target (p-2), and with unchanged state Pause acts on p-2.
        works = [answeredWork('p-2', ['p-1', 'p-2'])];
        shade.update(); nextFrame();
        portal = await openMenu();
        press(portal.querySelector('[data-task-control="pause"]'));
        await settle();
        assert.deepEqual(posts.map(([url]) => url), ['/api/tasks/p-2/pause'],
            'reopened menu dispatches Pause to the fresh proven target p-2');

        // A read that fails says so. On another interface language the server's reason is never asked for; the page's own is.
        const speak = (payload) => { const page = globalThis.document; globalThis.document = undefined; try { applyPayload(payload); } finally { globalThis.document = page; } };
        const warn = console.warn; console.warn = () => {};
        setMissTransport(() => Promise.resolve(null));
        speak({ language: 'ru', english: false, revision: 1, entries: {} });
        try {
            const said = [];
            for (const answer of [() => ({ ok: false, status: 500, json: async () => ({ error: 'Quill 7 keeps this record' }) }),
                () => { throw new TypeError('Load failed'); }]) {
                failing = answer;
                press(more());
                await settle();
                said.push(document.body.querySelectorAll('.toast-words').map((node) => node.textContent).find((words) => words.startsWith('Task state') && !said.includes(words)));
            }
            assert.deepEqual(said.map((words) => tx(words)), ['Task state did not refresh. Quill 7 keeps this record.', "Task state did not refresh. Couldn't reach Ouroboros."]);
            assert.deepEqual(pendingMisses().filter((key) => /quill|^Task state|reach/i.test(key)), ['Task state did not refresh. {reason}', "Couldn't reach Ouroboros."]);
        } finally { console.warn = warn; speak({ language: '', english: true, entries: {} }); }
    } finally {
        shade?.destroy();
        for (const toast of document.body.querySelectorAll('.toast')) toast.dispose?.();
        globalThis.IntersectionObserver = priorObserver;
        restoreDom(prior);
    }
});
