// Dashboard › Costs under a monthly limit: the month's calendar (cost_month.js) and the two levels it makes of the page (costs.js).
import assert from 'node:assert/strict';
import test from 'node:test';

import { dayRows, mindRow, monthDays, monthLead, partWords } from '../modules/cost_month.js';
import { monthAnswer } from '../modules/limit_words.js';
import { homeAnswers } from '../modules/settings_home.js';
import { MIND, MONTH, costsPage, december, plain, response, settle } from './helpers/costs_page.js';
import { inZone } from './helpers/time_zone.js';

// `accounting.month` of a state body, and days of that month: for the words alone. The page itself stands beside a ledger that adds up.
const facts = (more = {}) => ({ key: '2026-12', zone: 'Europe/Moscow', limit_usd: 40000, counting: false, spent_usd: 27800, left_usd: 12200, unpriced: 3,
    lasts_until: '2026-12-31T02:24:00+00:00', starts_at: '2026-11-30T21:00:00+00:00', resets_at: '2026-12-31T21:00:00+00:00', since: '2026-11', ...more });
const row = (day, spent_usd, more = {}) => ({ day, spent_usd, unpriced: 0, pending_usd: 0, ...more });
const DAYS = [row('2026-12-01', 950), row('2026-12-02', 0), row('2026-12-03', 3530), row('2026-12-04', null, { unpriced: 2 }), row('2026-12-05', 12.4)];
const awake = { enabled: true, status: 'scheduled', dailyUsd: 300, spentUsd: 122.2, allowanceStatus: 'ok', liveWakeHeld: false, liveWakeTaskId: '' };

test('the month leads with what is left, until when, and what lets the stopped work go on', (t) => {
    inZone(t, 'Europe/Moscow');
    const said = (more) => { const lead = monthLead(facts(more)); return [lead.figure, plain(lead.line), lead.side, lead.tone, lead.ends, lead.out]; };
    assert.deepEqual(said(), ['$12,200', 'Lasts until about Dec 31. Starts over on January 1', 'Spent $27,800 so far', '', '2026-12-31', false]);
    assert.deepEqual(said({ lasts_until: '2026-12-31T21:00:00+00:00' }).slice(1, 5), ['Enough for all of December. Starts over on January 1', 'Spent $27,800 so far', '', '']);
    assert.equal(said({ lasts_until: null })[1], 'Starts over on January 1', 'no pace yet, so no day is foreseen');
    assert.deepEqual(said({ spent_usd: 40000, left_usd: 0, lasts_until: null, waiting: 7 }),
        ['$0', 'Starts over on January 1. 7 paid tasks wait until then.', 'Spent $40,000 so far', 'warn', '', true]);
    assert.equal(said({ spent_usd: 40000.2, left_usd: 0, waiting: 1 })[1], 'Over the limit by less than $1. Starts over on January 1. 1 paid task waits until then.');
    assert.equal(said({ spent_usd: 40001, left_usd: 0 })[1], 'Over the limit by $1. Starts over on January 1');
    assert.equal(said({ left_usd: 0.4 })[0], 'Less than $1');
    // Whether a limit is passed is one comparison: a tenth of a cent over is over on the page and in the lists alike, a float's hair is not.
    for (const [spent_usd, words] of [[40000.001, 'Over the limit by less than $1'], [40000 + 1e-9, '']]) {
        const month = facts({ spent_usd, left_usd: 0, lasts_until: null }), line = plain(monthLead(month).line);
        assert.deepEqual([line, monthAnswer(month)], words ? [`${words}. Starts over on January 1`, words] : ['Starts over on January 1', '$0 left of $40,000']);
    }
    assert.deepEqual(said({ spent_usd: null, left_usd: null }).slice(0, 3), ['Unavailable', 'Starts over on January 1', ''], 'an amount nobody knows is never $0');
    assert.equal(monthLead(null).figure, 'Reading…');
});

test('the zone is named only to a reader whose own month turns at another midnight, and every date stays the month\'s own', (t) => {
    inZone(t, 'America/New_York');
    const lead = monthLead(facts());
    assert.deepEqual([plain(lead.line), lead.ends], ['Lasts until about Dec 31. Starts over on January 1 (Europe/Moscow)', '2026-12-31']);
});

test('Consciousness says the state the host has it in, its day and what a full month of such days could take', () => {
    const say = (more, context = {}) => { const mind = mindRow({ ...awake, ...more }, { facts: facts(), key: '2026-12', room: '10:51', ...context }); return [mind.text, mind.tone, mind.spent, mind.share]; };
    assert.deepEqual(say({}), ['Awake, $177 left now', '', '$123 of', 'At most $9,300 of the $40,000 in a full month']);
    assert.deepEqual(say({ spentUsd: 322.4, allowanceStatus: 'exhausted' }).slice(0, 3), ['Resting until about 10:51', 'warn', '$323 of']);
    assert.equal(say({ spentUsd: 322.4, allowanceStatus: 'exhausted' }, { room: '' })[0], 'Resting: its 24 hours are spent', 'no time is guessed');
    assert.equal(say({ dailyUsd: 2000 })[3], 'Could take all of the $40,000 a month');
    assert.deepEqual([say({ dailyUsd: 0 })[0], say({ enabled: false })[0], say({ enabled: false })[3]], ['Does not wake by itself', 'Off', '']);
    assert.deepEqual([mindRow(null, { facts: facts(), key: '2026-12' }).text, mindRow(null).spent], ['Not checked', '— of']);
    // The month's money stops only what the host stopped for it: a wake on a plan or a local model goes on, thinks or is held.
    const rests = { status: 'month_exhausted' }, held = { status: 'wake_paused', liveWakeHeld: true, liveWakeTaskId: 'wake-1' };
    assert.equal(say(rests, { out: true })[0], 'Rests with the month until January\u00a01');
    assert.deepEqual([say({}, { out: true })[0], say({ status: 'thinking', dailyUsd: 100 }, { out: true })[0], say({ ...held, holdCause: 'owner' }, { out: true })[0]],
        ['Awake, $177 left now', 'Awake, $0 left now', 'Paused']);
    assert.equal(say(rests)[0], 'Awake, $177 left now', 'a stop of the month before is not this month\'s');
    // What the host could not read is not known, whatever it spent.
    assert.deepEqual([say({ allowanceStatus: 'allowance_unknown', spentUsd: null }), say({ status: 'allowance_unknown', allowanceStatus: '' })[0]],
        [['Not known now', '', '— of', 'At most $9,300 of the $40,000 in a full month'], 'Not known now']);
    // What the last wake met is said only while nothing is said of now: the sum may have been raised, or the ledger not read, since.
    const skipped = { status: 'allowance_exhausted' };
    assert.deepEqual([say({ ...skipped, allowanceStatus: 'available' })[0], say({ ...skipped, allowanceStatus: 'allowance_unknown', spentUsd: null })[0], say({ ...skipped, allowanceStatus: '' })[0]],
        ['Awake, $177 left now', 'Not known now', 'Resting until about 10:51']);
    // Of a month to come only its day is said: what it spent and does is today's.
    assert.deepEqual(say({ spentUsd: 322.4, allowanceStatus: 'exhausted' }, { ahead: true, key: '2027-02' }), ['', '', '', 'At most $8,400 of the $40,000 in a full month']);
});

test('every day of the month stands with its own kind: spent, nothing, no price, today, to come, the day the money runs out and after', () => {
    const days = monthDays('2026-12', { days: DAYS, today: '2026-12-05', lead: { ends: '2026-12-29' } });
    assert.equal(days.length, 31);
    assert.deepEqual(days.slice(0, 6).map(({ kind, words }) => [kind, words]), [['spent', '$950'], ['none', ''], ['spent', '$3,530'], ['spent', '—'], ['today', 'Today'], ['open', '']]);
    assert.deepEqual(days.slice(27).map(({ kind, words }) => [kind, words]), [['open', ''], ['ends', 'Runs out'], ['dry', ''], ['dry', '']]);
    assert.equal(days[2].share, 1, 'a day is filled by its share of the dearest');
    assert.deepEqual(monthDays('2026-12', { days: DAYS, today: '2026-12-05', lead: { out: true } }).slice(4, 6).map(({ kind }) => kind), ['out', 'dry']);
    // Money that is still out is a day to press, whatever is known of it; a day that is over and was not read is not a day without spending.
    const open = monthDays('2026-12', { days: [row('2026-12-01', 950), row('2026-12-02', 0, { pending_usd: 0.45 })], today: '2026-12-04' });
    assert.deepEqual(open.slice(0, 4).map(({ kind, words }) => [kind, words]), [['spent', '$950'], ['spent', '$0'], ['spent', '—'], ['today', 'Today']]);
    assert.equal(monthDays('2026-12', { today: '2026-12-04' })[0].kind, 'none', 'no day of it was read: the status says so once');
    const cents = monthDays('2026-02', { days: [row('2026-02-01', 1.5), row('2026-02-02', 0.004)], today: '2026-02-03' });
    assert.deepEqual([cents.length, cents[0].words, cents[1].words], [28, '$1.50', '<$0.01'], 'an install that spends cents sees cents');
});

test('a day\'s rows add up to its cell in the words shown, the rest and Consciousness among them', () => {
    assert.deepEqual(partWords([1.4, 1.4, 1.2], 4, 1), ['$2', '$1', '$1']);
    assert.deepEqual(partWords([0.6, 0.6], 1.2, 1), ['$1', '<$1'], 'a part that is rounded away never says a dollar more than the day has');
    assert.deepEqual(partWords([0.006, 0.006, 0, null], 0.012, 0.01), ['$0.01', '<$0.01', '$0.00', null]);
    const work = (task_id, spent_usd, more = {}) => ({ task_id, name: `Work ${task_id}`, chat_id: 1, spent_usd, unpriced: 0, ...more });
    const rows = dayRows({ spent_usd: 3530, unpriced: 1, works: [work('a', 1060.6), work('b', 705.5), work('c', 100.3, { chat_id: null, name: null }), work('d', null)],
        consciousness: { spent_usd: 300.4 }, outside: { spent_usd: 4.2 }, more: { works: 6, spent_usd: 1359 } }, 1);
    assert.deepEqual(rows.map(({ name, say, sum, task }) => [name || say, sum, Boolean(task)]), [['Work a', '$1,061', true], ['Work b', '$706', true], ['Consciousness', '$300', false],
        ['A task without a name', '$100', false], ['Outside any task', '$4', false], ['Work d', 'No price', true], ['and 6 more', '$1,359', false]]);
    const dollars = rows.map(({ sum }) => Number(sum.replace(/[^\d]/g, '')) || 0).reduce((a, b) => a + b, 0);
    assert.equal(dollars, 3530);
});

const VIEW = '/api/cost-breakdown?view=month';
/** The dollars of words like `$3,530`, zero for a word that names none. */
const dollars = (words) => Number(String(words).replace(/[^\d.]/g, '')) || 0;

test('under a monthly limit the page opens on the month and asks for its own view alone; Full breakdown reads the rest when it is opened', async (t) => {
    const page = await costsPage(t);
    assert.deepEqual([page.handle.level(), page.handle.hasLevels(), page.full.hidden, page.calendar.hidden], ['month', true, true, false]);
    assert.deepEqual(page.asked(), [VIEW]);
    assert.deepEqual([page.text('[data-costs-figure]'), page.text('[data-costs-of]'), page.now(MONTH).textContent, page.text('[data-costs-name]')], ['$12,200', 'left of', '$40,000', 'December']);
    assert.deepEqual([page.text('[data-costs-mind]'), page.text('[data-costs-mind-spent]'), page.now(MIND).textContent], ['Awake, $177 left now', '$123 of', '$300']);
    const days = page.at('[data-costs-days]').children;
    assert.equal(days.length, 31);
    assert.deepEqual([1, 2, 3, 4, 22, 23].map((n) => page.day(n).tagName), ['button', 'div', 'button', 'button', 'button', 'div'],
        'the days drawn before their sums were known are buttons once they can be pressed');
    assert.match(days[0].getAttribute('style'), /--day-start:2;/, 'December 2026 begins on a Tuesday');
    assert.equal(page.text('[data-costs-note]'), '3 calls without a price.');
    const shown = days.reduce((sum, day) => sum + dollars(day.querySelector('span').textContent), 0);
    assert.deepEqual([shown, page.text('[data-costs-side]')], [27800, 'Spent $27,800 so far'], 'the days on the screen add up to the sum above them');
    await page.poll();
    assert.deepEqual(page.asked(), [VIEW], 'the state\'s word asks for no day again');
    const levels = [];
    page.window.addEventListener('ouro:costs-level', (event) => levels.push(event.detail.level));
    await page.press(page.at('[data-costs-full]'));
    assert.deepEqual([page.handle.level(), page.full.hidden, page.calendar.hidden, levels], ['breakdown', false, true, ['breakdown']], 'without a door of the app the page turns by itself');
    assert.ok(['/api/cost-breakdown', '/api/claudexor/status?view=quota'].every((url) => page.asked().includes(url)));
    page.handle.showLevel('month');
    assert.deepEqual([page.full.hidden, page.calendar.hidden], [true, false]);
});

test('the app\'s own door opens Full breakdown, and a row searched for is the one of the limits card', async (t) => {
    const opened = [];
    const page = await costsPage(t, { app: { openBreakdown: (opener) => opened.push(opener) } });
    await page.press(page.at('[data-costs-full]'));
    assert.deepEqual([opened, page.handle.level()], [[page.at('[data-costs-full]')], 'month'], 'the level is the app\'s to turn');
    assert.ok(page.full.contains(page.mount.querySelector(`[data-setting-row="${MONTH}"]`)), 'the first row of that name in the page');
});

test('a press on the number turns it into its field; leaving it saves through the one writer, and Undo stands beside it', async (t) => {
    const page = await costsPage(t, { tokens: false });
    await page.press(page.now(MONTH));
    assert.deepEqual([page.now(MONTH).hidden, page.field(MONTH).value, page.document.activeElement === page.field(MONTH), page.at('[data-costs-lift]').hidden], [true, '40000', true, false]);
    await page.type(MONTH, '50000');
    await page.leaveField(MONTH);
    assert.deepEqual(page.server.posts, [{ [MONTH]: 50000, OUROBOROS_BUDGET_TIMEZONE: 'Europe/Moscow' }]);
    assert.deepEqual([page.now(MONTH).hidden, page.now(MONTH).textContent, page.text('[data-costs-figure]'), page.at('[data-costs-lift]').hidden], [false, '$50,000', '$22,200', true]);
    assert.equal(page.said(MONTH), 'Saved · was $40,000 · Undo', 'written as every sum of this page is');
    await page.press(page.node(MONTH).querySelector('[data-setting-undo]'));
    assert.deepEqual([page.server.posts[1][MONTH], page.now(MONTH).textContent], [40000, '$40,000']);
    await page.type(MIND, '500');
    await page.leaveField(MIND);
    assert.deepEqual([page.server.posts[2], page.now(MIND).textContent, page.text('[data-costs-mind]')], [{ [MIND]: 500 }, '$500', 'Awake, $377 left now']);
});

test('Escape gives the old number back and is spent on that; an emptied field saves nothing', async (t) => {
    const page = await costsPage(t);
    await page.type(MONTH, '5');
    assert.equal(await page.key(page.field(MONTH), 'Escape'), true, 'the window does not hear this press');
    assert.deepEqual([page.now(MONTH).hidden, page.now(MONTH).textContent, page.document.activeElement === page.now(MONTH)], [false, '$40,000', true]);
    await page.type(MONTH, ' ');
    await page.leaveField(MONTH);
    assert.deepEqual([page.now(MONTH).textContent, page.server.posts], ['$40,000', []]);
});

test('a sum that is none is refused where it was typed: `40k` and `+500` stand in the field with the reason, until it is changed or taken back', async (t) => {
    const page = await costsPage(t);
    for (const words of ['40k', '+500']) {
        await page.type(MONTH, words);
        await page.leaveField(MONTH);
        assert.deepEqual([page.now(MONTH).hidden, page.field(MONTH).value], [true, words]);
        assert.match(page.said(MONTH), /^Not saved\. Enter a number/);
        await page.key(page.field(MONTH), 'Escape');
        assert.deepEqual([page.now(MONTH).textContent, page.said(MONTH)], ['$40,000', '']);
    }
    assert.deepEqual(page.server.posts, []);
});

test('Remove the monthly limit gives today\'s page back at once, at the limit\'s row where Undo stands; a new sum opens the month', async (t) => {
    const page = await costsPage(t, { tokens: false });
    await page.press(page.now(MONTH));
    page.now(MONTH).focus = () => { page.document.activeElement = page.document.body; };  // an engine that lets the focus go here
    await page.press(page.at('[data-setting-no-limit]'));
    delete page.now(MONTH).focus;
    assert.deepEqual(page.server.posts, [{ [MONTH]: 'unlimited' }]);
    assert.deepEqual([page.handle.hasLevels(), page.full.hidden, page.calendar.hidden], [false, false, true]);
    const field = page.mount.querySelector(`#setting-${MONTH}`), button = page.mount.querySelector('[data-costs-set-month]');
    assert.deepEqual([page.document.activeElement === field, page.mount.querySelector(`#setting-${MONTH}-result`).textContent], [true, 'Saved · was 40000 · Undo']);
    assert.deepEqual([button.hidden, button.textContent], [false, 'Set a limit for each month']);
    assert.ok(page.asked().includes('/api/cost-breakdown'), 'the one page reads all it shows');
    page.document.activeElement = null;
    await button.fire('click');
    assert.equal(page.document.activeElement, field, 'the button leads to the row');
    field.value = '30000';
    const card = page.mount.querySelector('.costs-budget');
    await card.fire('input', { target: field });
    await card.fire('change', { target: field });
    await settle();
    assert.deepEqual([page.full.hidden, page.calendar.hidden, page.now(MONTH).textContent, page.document.activeElement === page.now(MONTH)], [true, false, '$30,000', true]);
});

test('Remove is the next stop after the field, and the editor stays open between the two: what was typed is saved as both are left', async (t) => {
    const page = await costsPage(t), lift = page.at('[data-setting-no-limit]'), head = page.node(MONTH);
    const stops = head.querySelectorAll('button').concat(head.querySelectorAll('input'));
    const order = (node) => { const all = []; const walk = (at) => { all.push(at); at.children.forEach(walk); }; walk(head); return all.indexOf(node); };
    const after = stops.filter((stop) => order(stop) > order(page.field(MONTH))).sort((a, b) => order(a) - order(b));
    assert.equal(after[0], lift);
    const go = async (from, to) => { page.document.activeElement = to; await page.calendar.fire('focusout', { target: from, relatedTarget: to }); await settle(); };
    const seen = () => [page.now(MONTH).hidden, page.at('[data-costs-lift]').hidden, page.server.posts.length];
    await page.type(MONTH, '5');
    await go(page.field(MONTH), lift);
    assert.deepEqual(seen(), [true, false, 0], 'on the way to Remove nothing is saved and nothing closes');
    await go(lift, page.field(MONTH));
    assert.deepEqual([...seen(), page.field(MONTH).value], [true, false, 0, '5']);
    // Escape on Remove gives the old number back, as in the field, and the window does not hear it.
    await go(page.field(MONTH), lift);
    assert.equal(await page.key(lift, 'Escape'), true);
    assert.deepEqual([...seen(), page.now(MONTH).textContent, page.document.activeElement === page.now(MONTH)], [false, true, 0, '$40,000', true]);
    // Passed by, Remove changes nothing: the typed sum is saved as the pair is left.
    await page.type(MONTH, '50000');
    await go(page.field(MONTH), lift);
    await go(lift, page.turns[0]);
    assert.deepEqual([...seen(), page.server.limit], [false, true, 1, 50000]);
    // Pressed, it lifts the limit, and what its field held is no sum.
    await page.type(MONTH, '7');
    await go(page.field(MONTH), lift);
    assert.equal(await page.key(lift, 'Enter'), false, 'Enter presses the button');
    await page.press(lift);
    await go(lift, page.document.body);
    assert.deepEqual([page.server.posts.length, page.server.posts.at(-1)[MONTH], page.server.limit], [2, 'unlimited', null]);
});

test('a Remove the server refuses says so and leaves an editor that closes as any other', async (t) => {
    const page = await costsPage(t);
    page.server.answer = () => response({ error: 'The disk is full.', saved: false }, 500);
    await page.press(page.now(MONTH));
    await page.press(page.at('[data-setting-no-limit]'));
    assert.deepEqual([page.now(MONTH).textContent, page.said(MONTH), page.now(MONTH).hidden], ['$40,000', 'Not saved. The disk is full.', false]);
    await page.press(page.now(MONTH));
    await page.key(page.field(MONTH), 'Escape');
    assert.equal(page.now(MONTH).hidden, false);
});

test('without a monthly limit, and beside a server that knows none, the page is today\'s and never asks for the month', async (t) => {
    const none = await costsPage(t, { limit: null });
    assert.deepEqual([none.handle.hasLevels(), none.full.hidden, none.calendar.hidden, none.mount.querySelector('[data-costs-set-month]').hidden], [false, false, true, false]);
    assert.equal(none.asked().includes(VIEW), false);
    none.handle.showLevel('breakdown');
    assert.deepEqual([none.full.hidden, none.calendar.hidden], [false, true]);
});

test('the first read says so over the calendar without taking a line; what stands is not touched by a read after it', async (t) => {
    const page = await costsPage(t, { hold: { path: 'month', out: [] } }), { out } = page.server.hold;
    const status = page.at('.costs-month-status');
    assert.deepEqual([page.text('[data-costs-status]'), status.hidden, status.hasAttribute('data-reading')], ['Reading the days…', false, true]);
    assert.equal(page.node(MIND).hasAttribute('data-unread'), false, 'Consciousness has answered: its row keeps no place for the answer');
    out.shift()();
    await settle();
    assert.deepEqual([status.hidden, status.hasAttribute('data-reading')], [true, false]);
    const [day, words] = [page.day(1), page.text('[data-costs-days]')];
    await page.show('logs');
    await page.show();
    assert.equal(out.length, 1, 'read again');
    assert.deepEqual([status.hidden, page.day(1) === day, page.text('[data-costs-days]'), page.text('[data-costs-figure]')], [true, true, words, '$12,200']);
});

test('the page says of the month for its row in the list what the row says while the page is closed', async (t) => {
    const said = [];
    const page = await costsPage(t, { app: { onTabAnswer: (answer) => said.push(answer) } });
    assert.deepEqual([plain(said.at(-1).text), said.at(-1).text], ['Lasts until about Dec 31', homeAnswers({ state: { spent_usd: 27800, budget_limit: 40000, accounting: { month: page.server.facts() } } }).costs.text]);
    await page.press(page.at('[data-costs-full]'));
    assert.equal(plain(said.at(-1).text), 'Lasts until about Dec 31', 'on Full breakdown too');
});

test('the key names only the colours the days shown have', async (t) => {
    const page = await costsPage(t);
    const key = () => page.calendar.querySelectorAll('[data-key]').filter((node) => !node.hidden).map((node) => node.dataset.key);
    assert.deepEqual(key(), ['spent', 'today', 'covered', 'ends']);
    for (const [more, shown] of [[{ lasts: '2026-12-31T21:00:00+00:00' }, ['spent', 'today', 'covered']], [{ lasts: null }, ['spent', 'today']], [{ limit: 27800 }, ['spent', 'out']]]) {
        Object.assign(page.server, more);
        await page.poll();
        assert.deepEqual(key(), shown);
    }
    assert.equal(page.at('[data-key="out"]').textContent, 'limit reached', 'the key names no day the money ended on');
    await page.press(page.turns[1]);
    assert.deepEqual(key(), ['spent']);
});

test('a pressed day\'s answer is its cell too: a late price never leaves two sums on the page', async (t) => {
    const page = await costsPage(t, { days: { ...december(), '2026-11-03': { usd: 5480 }, '2026-12-04': { usd: 0, unpriced: 1 } } });
    const head = () => page.pressed()[0];
    assert.equal(page.words(4), '—');
    page.server.days['2026-12-04'] = { usd: 975 };  // the provider's price came after the days were read
    await page.press(page.day(4));
    assert.deepEqual([page.words(4), head(), page.day(4).getAttribute('aria-expanded')], ['$975', '$975', 'true']);
    page.server.days['2026-12-04'] = { usd: 980 };  // and the month is read again under the open sheet
    page.clock('2026-12-22T21:10:00Z');
    await page.poll();
    assert.deepEqual([page.words(4), head(), todayIs(page)], ['$980', '$980', ['2026-12-23']], 'the older reading of the sheet does not stand over the newer month');
    assert.match(page.pressed()[1], /\$980$/, 'the sheet is read again with it: its works add up to its sum');
    // Money that was held and came to nothing leaves the day its button, which the sheet stands on; a read of the day that fails, its works.
    page.server.down.add('day');
    page.server.days['2026-12-04'] = { usd: 0 };
    const anchor = page.day(4), works = page.pressed()[1];
    page.clock('2026-12-23T21:10:00Z');
    await page.poll();
    assert.deepEqual([page.words(4), head(), page.day(4) === anchor, page.pressed()[1]], ['$0', '$0', true, works]);
    page.server.down.clear();
    page.server.days['2026-12-04'] = { usd: 990 };
    await page.close();
    await page.open();
    assert.equal(page.words(4), '$990', 'read anew each time the page is shown');
    // A past month's own sum is the sum of the days under it.
    await page.press(page.turns[0]);
    page.server.days['2026-11-03'] = { usd: 5500.4, unpriced: 1 };
    await page.press(page.day(3));
    assert.deepEqual([page.words(3), page.text('[data-costs-figure]')], ['$5,500', '$5,500']);
    assert.match(page.text('[data-costs-note]'), /^1 call without a price\./);
});

test('a day pressed with a finger or a mouse opens a sheet without the keyboard\'s ring; pressed with Enter it has one', async (t) => {
    const page = await costsPage(t), open = async (detail) => { await page.calendar.fire('click', { target: page.day(8), detail }); await settle(); return page.sheet(); };
    const pressed = await open(1);
    assert.equal(pressed.dataset.pointerFocus, '', 'said by the press itself: WebKit hands on the ring of whatever had the focus before');
    await pressed.fire('keydown', { target: pressed, key: 'Tab' });
    assert.equal(pressed.dataset.pointerFocus, undefined, 'the first key brings the ring back');
    await page.calendar.fire('click', { target: page.day(8), detail: 1 });
    assert.equal(page.sheet(), null);
    assert.equal((await open(0)).dataset.pointerFocus, undefined, 'a click made by a key counts none');
});

test('an open sheet follows the unit of its month: a first day of a hundred dollars turns both to whole dollars', async (t) => {
    const page = await costsPage(t, { days: { '2026-12-20': { usd: 12.6 }, '2026-12-22': { usd: 3 } } });
    await page.press(page.day(20));
    const said = () => [page.day(20).querySelector('span').textContent, page.pressed()[0]], body = page.sheet().querySelector('.costs-day-body'), row = body.children[0];
    assert.deepEqual(said(), ['$12.60', '$12.60']);
    await page.poll();
    assert.equal(body.children[0], row, 'said again without a change, its rows stand, and the focus in them');
    page.server.days['2026-12-22'].usd = 500;
    page.clock('2026-12-23T09:00:00Z');
    await page.poll();
    assert.deepEqual(said(), ['$13', '$13']);
});

test('a day with money still out says so for any amount of it, and a sum of nothing but calls without a price is a dash', async (t) => {
    const page = await costsPage(t, { days: { '2026-12-20': { usd: 950 }, '2026-12-21': { usd: 0, pending: 0.45 }, '2026-12-22': { usd: 0, pending: 0.35 } } });
    for (const n of [21, 22]) {
        await page.press(page.day(n));
        assert.deepEqual(page.pressed(), ['$0', 'Still being counted: up to $1 more.'], String(n));
    }
    page.server.days = { '2026-12-19': { unpriced: 1 }, '2026-12-20': { unpriced: 2 } };
    await page.close();
    await page.open();
    assert.deepEqual([page.text('[data-costs-last-sum]'), page.words(20)], ['—', '—']);
});

test('the month says beside what is left how much its calls may still add, a past month of its own days, a month to come nothing', async (t) => {
    const page = await costsPage(t, { days: { ...december(), '2026-11-28': { usd: 900, pending: 40 }, '2026-12-08': { usd: 3530, pending: 800 }, '2026-12-22': { usd: 0, pending: 12.4 } } });
    const said = () => page.text('[data-costs-note]').match(/Up to (\S+) unconfirmed\./)?.[1] || '';
    assert.equal(said(), '$813', 'both days, rounded up as the days are written');
    assert.deepEqual([page.day(8), page.day(7)].map((day) => day.getAttribute('aria-label')), ['December 8, $3,530, still being counted', 'December 7, $950'], 'a day with money still out never sounds settled');
    await page.press(page.turns[1]);
    assert.equal(said(), '');
    await page.press(page.turns[0]);
    await page.press(page.turns[0]);
    assert.equal(said(), '$40');
    // The running month's is the word of the same state as what it has spent, so a call that settles is never counted twice.
    await page.press(page.turns[1]);
    const asked = page.asked().length;
    page.server.days['2026-12-08'] = { usd: 4330 };
    await page.poll();
    assert.deepEqual([page.text('[data-costs-figure]'), said()], ['$11,400', '$13']);
    page.server.days['2026-12-22'] = { usd: 0, pending: 80, unresolved: 10 };
    await page.poll();
    assert.deepEqual([said(), page.asked().length], ['$90', asked], 'held for running calls and left by ended ones, without a read of the days');
    page.server.accounting = { reserved_usd: null, unresolved_upper_bound_usd: null };
    await page.poll();
    assert.equal(said(), '$813', 'a state that does not say leaves what the days have');
});

test('a first limit says what the calls of its month may still add, not what all the calls before it may', async (t) => {
    const page = await costsPage(t, { limit: null, days: { ...december(), '2026-11-28': { usd: 900, unresolved: 500 }, '2026-12-08': { usd: 3530, pending: 40 } } }), { out } = page.server.hold = { path: 'state', out: [] };
    const card = page.mount.querySelector('.costs-budget'), field = card.querySelector(`#setting-${MONTH}`), note = () => page.text('[data-costs-note]');
    field.value = '40000';
    await card.fire('input', { target: field });
    await card.fire('change', { target: field });
    await settle();
    assert.deepEqual([page.calendar.hidden, note(), out.length], [false, '3 calls without a price. Up to $40 unconfirmed.', 1], 'the state has not answered for the new limit yet');
    out.shift()();
    await settle();
    assert.equal(note(), '3 calls without a price. Up to $40 unconfirmed.');
});

test('days that were never read leave the word of the state on what is unconfirmed', async (t) => {
    const page = await costsPage(t, { down: new Set(['month']), days: { ...december(), '2026-12-22': { usd: 0, unresolved: 40 } } });
    assert.deepEqual([page.text('[data-costs-status]'), page.text('[data-costs-note]')], ['The days could not be read.', '3 calls without a price. Up to $40.00 unconfirmed.']);
});

test('small sums keep their cents: a past month is rounded as its days are, never up to a dollar', async (t) => {
    const page = await costsPage(t, { limit: 20, days: { '2026-11-10': { usd: 1.01 }, '2026-12-01': { usd: 0.4 } } });
    await page.press(page.turns[0]);
    assert.deepEqual([page.text('[data-costs-figure]'), page.words(10)], ['$1.01', '$1.01']);
});

test('a month and a day outside the running year carry their year', async (t) => {
    const page = await costsPage(t, { now: '2027-01-05T09:00:00Z', lasts: null, days: { ...december(), '2027-01-02': { usd: 100 } } });
    assert.equal(page.text('[data-costs-name]'), 'January');
    await page.press(page.turns[0]);
    assert.deepEqual([page.text('[data-costs-name]'), page.text('[data-costs-of]'), page.text('[data-costs-last-name]')], ['December 2026', 'spent in December 2026', 'Last days of December 2026']);
    await page.press(page.day(8));
    assert.deepEqual([page.sheet().querySelector('h3').textContent, page.day(8).getAttribute('aria-label')], ['Tuesday, December 8, 2026', 'December 8, 2026, $3,530']);
    await page.press(page.turns[0]);
    assert.match(page.text('[data-costs-note]'), /^Counted by day from November 1, 2026, /);
});

test('the arrows stop at the first counted month and one month ahead; a past month says what was spent and never of what limit', async (t) => {
    const page = await costsPage(t, { days: { ...december(), '2026-11-01': { usd: 5480, unpriced: 1 } } });
    const [back, on] = page.turns;
    await page.press(back);
    assert.deepEqual([page.text('[data-costs-name]'), page.text('[data-costs-figure]'), page.text('[data-costs-of]'), page.node(MIND).hidden, back.disabled], ['November', '$5,480', 'spent in November', true, true]);
    assert.equal(page.text('[data-costs-note]'), '1 call without a price. Counted by day from November 1, $66,133 before.');
    await page.press(on);
    await page.press(on);
    assert.deepEqual([page.text('[data-costs-name]'), page.text('[data-costs-figure]'), page.text('[data-costs-of]'), on.disabled], ['January 2027', '$40,000', 'for January 2027', true]);
    assert.equal(page.text('[data-costs-line]'), 'Starts over on January 1, 2027, whatever is left before it');
    assert.equal(page.asked().length, 2, 'a month to come has nothing to ask for');
});

test('days that could not be read, or are not counted yet, say so; the month\'s own sum stands', async (t) => {
    const page = await costsPage(t), { server } = page, whole = server.view;
    server.view = () => ({ cost_month: { available: false, month: '2026-12', error_code: 'ledger_unavailable' } });
    await page.close();
    await page.open();
    assert.deepEqual([page.text('[data-costs-status]'), page.at('[data-costs-again]').hidden, page.text('[data-costs-figure]')], ['The days could not be read.', false, '$12,200']);
    server.view = (key) => ({ cost_month: { ...whole(key).cost_month, days: null, no_days: 'counting', spent_usd: null, unpriced: null } });
    await page.press(page.at('[data-costs-again]'));
    assert.deepEqual([page.text('[data-costs-status]'), page.at('[data-costs-again]').hidden], ['Counting this month…', true]);
    server.view = whole;
    await page.close();
    await page.open();
    assert.equal(page.at('.costs-month-status').hidden, true, 'the next visit reads them again');
});

/* ---- The clock: a new day is asked about once, on the state's word, by a calendar somebody can see -------------------- */

const MINUTE = 60e3;
/** The page left open from 23:57 to 00:03 by its own clock, the state read every 20 s: what it asked of Costs meanwhile. */
async function overnight(page, midnight) {
    const from = page.asked().length;
    for (let at = -3 * MINUTE; at <= 3 * MINUTE; at += 20e3) {
        page.clock(new Date(Date.parse(midnight) + at).toISOString());
        await page.poll();
    }
    return page.asked().slice(from).length;
}
const todayIs = (page) => page.at('[data-costs-days]').children.filter((day) => ['today', 'out'].includes(day.dataset.kind)).map((day) => day.dataset.day);
const PLACES = {
    'the running month': async () => {},
    'the month to come': (page) => page.press(page.turns[1]),
    'a past month': (page) => page.press(page.turns[0]),
    'Full breakdown': (page) => page.press(page.at('[data-costs-full]')),
    'the window closed': (page) => page.close(),
};
for (const [clock, skew] of [['ahead of', -MINUTE], ['behind', MINUTE]]) {
    test(`over a midnight a page left open asks for its days once at most, this device a minute ${clock} the server`, async (t) => {
        for (const [place, go] of Object.entries(PLACES)) await t.test(place, async (t) => {
            const page = await costsPage(t, { now: '2026-12-22T20:50:00Z', skew, days: { ...december(), '2026-12-22': { usd: 975 }, '2026-11-03': { usd: 5480 } } });
            await go(page);
            const stood = page.text('[data-costs-name]'), once = place === 'the running month' ? 1 : 0;
            assert.equal(await overnight(page, '2026-12-22T21:00:00Z'), once);
            assert.equal(page.text('[data-costs-name]'), stood);
            const asked = page.asked().length;
            if (place === 'a past month') await page.press(page.turns[1]);
            if (place === 'the month to come') await page.press(page.turns[0]);
            if (place === 'Full breakdown') page.handle.showLevel('month');
            if (place === 'the window closed') await page.open();
            await settle();
            await page.poll();
            assert.equal(page.asked().length - asked, 1 - once, 'come back to, the running month is read for its new day, once');
            assert.deepEqual([page.text('[data-costs-name]'), todayIs(page), page.words(22), page.at('.costs-month-status').hidden], ['December', ['2026-12-23'], '$975', true]);
        });
    });

    test(`the month itself turns once, on the server's word, this device a minute ${clock} it`, async (t) => {
        for (const [place, go] of Object.entries(PLACES)) await t.test(place, async (t) => {
            const page = await costsPage(t, { now: '2026-12-31T20:50:00Z', skew, lasts: null, days: { ...december(), '2026-12-31': { usd: 500 }, '2026-11-03': { usd: 5480 } } });
            await go(page);
            const seen = ['the running month', 'the month to come'].includes(place);
            assert.equal(await overnight(page, '2026-12-31T21:00:00Z'), seen ? 1 : 0);
            if (!seen) return;
            assert.deepEqual([page.text('[data-costs-name]'), page.text('[data-costs-figure]'), page.now(MONTH).textContent, todayIs(page)], ['January', '$40,000', '$40,000', ['2027-01-01']]);
            page.clock('2027-01-01T09:00:00Z');
            await page.poll();
            assert.equal(page.asked().filter((url) => url === VIEW).length, 2, 'the first day of January is asked about once');
        });
    });
}

test('a hidden calendar and one that is only said again ask for nothing: an undrawn page, a hidden window, another language', async (t) => {
    const page = await costsPage(t, { now: '2026-12-22T20:50:00Z' });
    const body = page.mount.querySelector('#page-costs');
    page.clock('2026-12-22T21:10:00Z');
    page.document.hidden = true;
    await page.poll();
    page.document.hidden = false;
    body.getClientRects = () => [];  // one column's list holds the page undrawn
    await page.poll();
    page.window.dispatchEvent(new CustomEvent('ouro:language-changed'));
    await settle();
    assert.deepEqual(page.asked(), [VIEW]);
    delete body.getClientRects;
    page.window.dispatchEvent(new CustomEvent('ouro:language-changed'));
    await settle();
    assert.deepEqual(page.asked(), [VIEW], 'painting never reads, whatever the clock says');
    await page.poll();
    assert.deepEqual(page.asked(), [VIEW, VIEW]);
});

test('a night whose read failed says so and calls no old day today; Try again reads whatever failed', async (t) => {
    const page = await costsPage(t, { now: '2026-12-22T20:50:00Z', days: { ...december(), '2026-12-22': { usd: 950 } } });
    page.server.down.add('month');
    assert.equal(await overnight(page, '2026-12-22T21:00:00Z'), 1, 'a failed read is not asked for again and again');
    assert.deepEqual([page.text('[data-costs-status]'), page.at('[data-costs-again]').hidden, page.words(1), page.words(22), todayIs(page)],
        ['The days could not be read.', false, '$950', '$950', ['2026-12-23']], 'the days read before stand, and yesterday is over');
    const asked = page.asked().length;
    page.server.days['2026-12-22'].usd = 975;
    page.server.down.clear();
    await page.press(page.at('[data-costs-again]'));
    assert.deepEqual([page.asked().length - asked, page.at('.costs-month-status').hidden, page.words(22)], [1, true, '$975']);
});

test('Try again reads the settings and the state that failed beside the days, and nothing that did not', async (t) => {
    const page = await costsPage(t);
    for (const [down, reads] of [[['month'], [VIEW]], [['month', 'settings', 'state'], [VIEW, '/api/settings', '/api/state']]]) {
        await page.close();
        down.forEach((path) => page.server.down.add(path));
        await page.open();
        await page.poll();
        page.server.down.clear();
        const from = page.calls.length;
        await page.press(page.at('[data-costs-again]'));
        assert.deepEqual(page.calls.slice(from).sort(), [...reads].sort());
        assert.equal(page.at('.costs-month-status').hidden, true);
    }
});

test('Consciousness speaks from the same word of the state as the month: another window\'s day and a new month reach it with their own limit', async (t) => {
    const page = await costsPage(t), row = () => [page.text('[data-costs-mind]'), page.text('[data-costs-mind-spent]'), page.text('[data-costs-mind-share]')];
    assert.equal(page.calls.includes('/api/consciousness'), false, 'no second reading beside it');
    page.server.other({ [MIND]: 0 });
    await page.close();
    await page.open();  // the settings are read first: another sum than the state's is asked about at once
    assert.deepEqual(row(), ['Does not wake by itself', '$123 of', '']);
    page.server.other({ [MIND]: 300 });
    page.server.mind = { allowance_status: 'allowance_unknown', spent_24h_usd: null };
    await page.poll();
    assert.deepEqual(row().slice(0, 2), ['Not known now', '— of']);
    // December stopped it for its money. On January 1 the clock may not have looked yet: the old month's stop is not the new one's.
    Object.assign(page.server, { limit: 27800, mind: { status: 'month_exhausted' } });
    await page.poll();
    assert.equal(row()[0], 'Rests with the month until January 1');
    page.server.month = { spent_usd: null, left_usd: null, lasts_until: null };  // whether anything is left is not known: the host's word stands
    await page.poll();
    assert.equal(row()[0], 'Rests with the month until January 1');
    page.server.month = {};
    page.clock('2026-12-31T21:00:20Z');
    await page.poll();
    assert.deepEqual([page.text('[data-costs-name]'), row()[0]], ['January', 'Awake, $177 left now']);
});

test('another window in front leaves an open field alone: half a sum is not saved, and the person goes on typing when back', async (t) => {
    const page = await costsPage(t);
    for (const [key, half, whole] of [[MONTH, '5', '50000'], [MIND, '2', '250']]) {
        const sent = page.server.posts.length;
        await page.type(key, half);
        // An engine tells the field that its focus went with the window, while the document keeps the field as its active element.
        page.document.activeElement = page.field(key);
        await page.calendar.fire('focusout', { target: page.field(key), relatedTarget: null });
        await settle();
        assert.deepEqual([page.now(key).hidden, page.field(key).value, page.server.posts.length], [true, half, sent], key);
        page.field(key).value = whole;
        await page.calendar.fire('input', { target: page.field(key) });
        await page.leaveField(key);
        assert.deepEqual([page.now(key).hidden, page.server.posts.length, page.server.posts.at(-1)[key]], [false, sent + 1, Number(whole)], key);
    }
});

test('a limit another window moved reaches the number, an open field once it is left', async (t) => {
    const page = await costsPage(t);
    await page.press(page.now(MONTH));
    page.server.other({ [MONTH]: 60000 });
    await page.poll();
    assert.deepEqual([page.text('[data-costs-figure]'), page.field(MONTH).value], ['$32,200', '40000'], 'a field somebody stands in is left alone');
    page.document.activeElement = null;  // nothing was typed, so the engine says no change
    await page.calendar.fire('focusout', { target: page.field(MONTH) });
    assert.deepEqual([page.now(MONTH).textContent, page.server.posts], ['$60,000', []]);
});

test('Full breakdown closes the sheet and the editor and nothing else: the receipt, a refused text and the month turned to stay on both levels', async (t) => {
    const page = await costsPage(t, { days: { ...december(), '2026-11-03': { usd: 5480 } } }), card = page.mount.querySelector('.costs-budget');
    const twin = (key) => plain(card.querySelector(`#setting-${key}-result`).textContent);
    const undo = async (view, key) => { await view.fire('click', { target: view.querySelector(`[data-setting-row="${key}"]`).querySelector('[data-setting-undo]') }); await settle(); };
    for (const [key, sum, was] of [[MONTH, '45000', 40000], [MIND, '500', 300]]) {
        await page.type(key, sum);
        await page.leaveField(key);
        page.handle.showLevel('breakdown');
        await settle();
        const words = `$${was.toLocaleString('en-US')}`;
        assert.deepEqual([twin(key), page.said(key)], [`Saved · was ${was} · Undo`, `Saved · was ${words} · Undo`], 'one receipt, each level in its own writing');
        await undo(card, key);
        assert.deepEqual([page.server.posts.at(-1)[key], page.now(key).textContent], [was, words], 'the Undo beside those words is no dead button');
        page.handle.showLevel('month');
        await settle();
        assert.deepEqual([twin(key), page.said(key)], [`Saved · was ${sum} · Undo`, `Saved · was $${Number(sum).toLocaleString('en-US')} · Undo`]);
    }
    // A sum refused on Full breakdown is said on the month too, beside the limit in force and never as it.
    const field = card.querySelector(`#setting-${MONTH}`);
    page.handle.showLevel('breakdown');
    field.value = '0';
    await card.fire('input', { target: field });
    await card.fire('change', { target: field });
    page.handle.showLevel('month');
    await settle();
    assert.deepEqual([page.now(MONTH).textContent, page.said(MONTH)], ['$40,000', 'Not saved. Enter a number, 0.01 or more.']);
    await page.press(page.now(MONTH));
    assert.equal(page.field(MONTH).value, '0', 'the text is in its editor');
    await page.key(page.field(MONTH), 'Escape');
    assert.deepEqual([page.now(MONTH).hidden, page.said(MONTH), twin(MONTH)], [false, '', '']);
    // The month turned to stays, its sheet and an open field do not.
    await page.press(page.turns[0]);
    await page.press(page.day(3));
    assert.ok(page.sheet());
    page.handle.showLevel('breakdown');
    assert.equal(page.sheet(), null);
    page.handle.showLevel('month');
    await settle();
    assert.deepEqual([page.text('[data-costs-name]'), page.words(3)], ['November', '$5,480']);
    // All of it ends with the visit to Costs, on both copies of a row.
    await page.press(page.turns[1]);
    await page.type(MONTH, '45000');
    await page.leaveField(MONTH);
    await page.press(page.turns[0]);
    await page.close();
    await page.open();
    assert.deepEqual([page.said(MONTH), twin(MONTH), page.text('[data-costs-name]')], ['', '', 'December']);
});

test('a return from a work\'s chat brings the month and the pressed day back, and a visit of its own begins on the running month', async (t) => {
    const page = await costsPage(t, { days: { ...december(), '2026-11-03': { usd: 5480 } } });
    await page.press(page.turns[0]);
    const day = page.day(3);
    await page.press(day);
    const back = page.handle.capture();  // the shell keeps the place as the work's door is pressed
    await page.close();
    // The way back shows the kept page first, then puts the place back, in one transition.
    page.state.activePage = 'dashboard';
    page.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    back();
    assert.deepEqual([page.text('[data-costs-name]'), page.day(3) === day], ['November', true], 'the day pressed is the same button, for the focus to return to');
    const asked = page.asked().length;
    await settle();
    assert.deepEqual([page.text('[data-costs-name]'), page.asked().slice(asked)], ['November', [`${VIEW}&month=2026-11`]]);
    await page.close();
    await page.open();
    assert.equal(page.text('[data-costs-name]'), 'December');
});

test('before the state\'s first word nobody knows whether the page has one level or two: neither scan starts, and a row stays with the keyboard in it', async (t) => {
    const heavy = (page) => page.calls.filter((url) => url === '/api/cost-breakdown' || /period|project_days|quota/.test(url));
    await t.test('the page of one level stands and waits; the month comes with the word', async (t) => {
        const page = await costsPage(t, { read: false });
        assert.deepEqual([heavy(page), page.asked(), page.full.hidden], [[], [], false]);
        await page.poll();
        assert.deepEqual([heavy(page), page.asked(), page.calendar.hidden], [[], [VIEW], false]);
    });
    await t.test('a row a link asked for is on Full breakdown from the first, and the word moves nothing', async (t) => {
        const page = await costsPage(t, { read: false }), field = page.mount.querySelector(`#setting-${MIND}`);
        page.handle.showLevel('breakdown');
        field.focus();
        field.value = '2';
        await page.mount.querySelector('.costs-budget').fire('input', { target: field });
        let hidden = 0;
        Object.defineProperty(page.full, 'hidden', { get: () => false, set(value) { if (value) hidden += 1; } });
        await page.poll();
        assert.deepEqual([page.document.activeElement === field, field.value, hidden, page.handle.level(), page.handle.hasLevels()], [true, '2', 0, 'breakdown', true]);
        assert.ok(heavy(page).length, 'and what it alone shows is read now');
    });
    await t.test('one level: the row was on the page itself, and a limit set later opens the month', async (t) => {
        const page = await costsPage(t, { read: false, limit: null });
        page.handle.showLevel('breakdown');
        await page.poll();
        assert.deepEqual([page.handle.level(), page.handle.hasLevels(), heavy(page).length > 0], ['month', false, true]);
    });
    await t.test('no state came: the full page, as it is without a limit; a retired state is no failure, for its read is on its way', async (t) => {
        const page = await costsPage(t, { read: false, limit: null });
        page.snapshots.retire();
        await settle();
        assert.deepEqual(heavy(page), []);
        page.server.down.add('state');
        await page.poll();
        assert.deepEqual([page.full.hidden, heavy(page).length > 0], [false, true]);
    });
});

test('a page kept on Full breakdown that a door turns to the month reads the month alone, once', async (t) => {
    const page = await costsPage(t);
    page.handle.showLevel('breakdown');
    await settle();
    await page.close();
    const from = page.calls.length;
    // The head's budget: the window announces the page it kept, then its door names Costs itself, in one transition.
    page.state.activePage = 'dashboard';
    page.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    page.handle.showLevel('month');
    await page.show();
    assert.deepEqual(page.calls.slice(from).sort(), ['/api/settings', VIEW].sort());
});

test('leaving the page ends its read, closes a field and comes back to the running month', async (t) => {
    const page = await costsPage(t);
    let signal;
    page.routes.set('/api/cost-breakdown?view=month&month=2026-11', (_url, init) => { signal = init.signal; return new Promise(() => {}); });
    await page.press(page.turns[0]);
    await page.press(page.now(MIND));
    await page.show('logs');
    assert.deepEqual([signal.aborted, page.now(MIND).hidden], [true, false]);
    await page.show();
    assert.equal(page.text('[data-costs-name]'), 'December');
});

test('the calendar\'s sentences go through the page\'s dictionary: a language change says them again and asks nothing', async (t) => {
    const { applyPayload, setMissTransport } = await import('../modules/i18n.js');
    setMissTransport(() => Promise.resolve(null));
    const page = await costsPage(t), asked = page.calls.length;
    const language = (payload) => { const kept = globalThis.document; globalThis.document = undefined; try { applyPayload(payload); } finally { globalThis.document = kept; } };
    language({ language: 'ru', english: false, revision: 81, entries: { 'left of': { text: 'осталось из' }, December: { text: 'декабрь' }, 'Lasts until about {date}.': { text: 'Хватит примерно до {date}.' }, 'Dec 31': { text: '31 дек.' } } });
    try {
        page.window.dispatchEvent(new CustomEvent('ouro:language-changed'));
        assert.deepEqual([page.text('[data-costs-of]'), page.text('[data-costs-name]')], ['осталось из', 'декабрь']);
        assert.match(page.text('[data-costs-line]'), /^Хватит примерно до 31 дек\./);
        assert.equal(page.calls.length, asked);
    } finally {
        language({ language: '', english: true, revision: 82, entries: {} });
    }
});

test('the number beside the balance is the limit that balance was reckoned with, whatever was typed: while a save is out, after a lost answer', async (t) => {
    const page = await costsPage(t), pair = () => [page.text('[data-costs-figure]'), page.now(MONTH).textContent];
    let answer;
    page.server.answer = (body, save) => new Promise((resolve) => { answer = () => resolve(response({ status: 'saved', changes: save(body) })); });
    await page.type(MONTH, '30000');
    await page.leaveField(MONTH);
    assert.deepEqual([page.now(MONTH).hidden, ...pair(), page.said(MONTH)], [false, '$12,200', '$40,000', ''], 'the save is out');
    answer();
    await settle();
    assert.deepEqual([...pair(), page.said(MONTH)], ['$2,200', '$30,000', 'Saved · was $40,000 · Undo']);
    page.server.answer = () => { throw new TypeError('Failed to fetch'); };
    await page.type(MONTH, '50000');
    await page.leaveField(MONTH);
    assert.deepEqual([...pair(), page.said(MONTH)], ['$2,200', '$30,000', '$50,000 is not confirmed yet']);
    await page.poll();
    assert.deepEqual(pair(), ['$2,200', '$30,000']);
    await page.press(page.now(MONTH));
    assert.equal(page.field(MONTH).value, '50000', 'the text waits in its editor');
    // The day's number, by the same word as what it has spent and what it has left.
    const day = () => [page.text('[data-costs-mind]'), page.now(MIND).textContent, page.text('[data-costs-mind-share]')];
    const before = day();
    await page.type(MIND, '500');
    await page.leaveField(MIND);
    assert.deepEqual([...day(), page.said(MIND)], [...before, '$500 is not confirmed yet']);
    assert.deepEqual(before, ['Awake, $177 left now', '$300', 'At most $9,300 of the $30,000 in a full month']);
    // Sent from Full breakdown, where the field beside the words shows it, the month still names it.
    const card = page.mount.querySelector('.costs-budget'), field = card.querySelector(`#setting-${MONTH}`);
    page.handle.showLevel('breakdown');
    field.value = '55000';
    await card.fire('input', { target: field });
    await card.fire('change', { target: field });
    await settle();
    assert.deepEqual([field.value, card.querySelector(`#setting-${MONTH}-result`).textContent, page.said(MONTH), page.now(MONTH).textContent],
        ['55000', 'Not confirmed yet', '$55,000 is not confirmed yet', '$30,000']);
});

test('settings that could not be read leave the known limits in the text, not to be pressed, and Try again beside the reason', async (t) => {
    const page = await costsPage(t, { down: new Set(['settings']) });
    const numbers = () => [MONTH, MIND].map((key) => [page.now(key).textContent, page.now(key).disabled]);
    assert.deepEqual(numbers(), [['$40,000', true], ['$300', true]]);
    assert.deepEqual([page.text('[data-costs-status]'), page.at('[data-costs-again]').hidden], ['Settings could not be read.', false]);
    page.server.down.clear();
    const asked = page.asked().length;
    await page.press(page.at('[data-costs-again]'));
    assert.deepEqual([numbers(), page.at('.costs-month-status').hidden, page.asked().length], [[['$40,000', false], ['$300', false]], true, asked]);
});

test('raising, lowering and removing go over the sum the field showed: another window\'s newer one is never undone without a word', async (t) => {
    const page = await costsPage(t), { server } = page, elsewhere = 'Changed on another device. This is the current value.';
    const acts = { [MONTH]: { raised: '50000', lowered: '30000', removed: '' }, [MIND]: { raised: '500', lowered: '100' } };
    for (const level of ['month', 'breakdown']) {
        page.handle.showLevel(level);
        await settle();
        const view = level === 'month' ? page.calendar : page.mount.querySelector('.costs-budget');
        for (const key of [MONTH, MIND]) for (const [how, words] of Object.entries(acts[key])) {
            const node = view.querySelector(`[data-setting-row="${key}"]`), field = node.querySelector('[data-setting-control]'), at = `${level}, ${key} ${how}`;
            if (level === 'month') await page.press(page.now(key)); else field.focus();
            const newer = (key === MONTH ? 60000 : 200) + server.posts.length;
            server.other({ [key]: newer });  // another window, while this one's field is open
            if (words) {
                field.value = words;
                await view.fire('input', { target: field });
                page.document.activeElement = null;
                await view.fire('change', { target: field });
                await view.fire('focusout', { target: field });
            } else await view.fire('click', { target: node.querySelector('[data-setting-no-limit]') });
            await settle();
            assert.ok(server.posts.at(-1).if_unchanged?.[key], at);
            assert.equal(key === MONTH ? server.limit : server.daily, newer, at);
            assert.deepEqual([plain(node.querySelector('[data-setting-result]').textContent), field.value], [elsewhere, String(newer)], at);
            assert.equal(page.now(key).textContent, `$${newer.toLocaleString('en-US')}`, `${at}: and beside those words stands that value`);
        }
    }
});

test('a sum sent after a lost answer still goes over what its field showed, not over what a new read brought', async (t) => {
    const page = await costsPage(t), { server } = page;
    server.answer = () => { throw new TypeError('Failed to fetch'); };
    await page.type(MONTH, '50000');
    await page.leaveField(MONTH);
    server.answer = null;
    server.other({ [MONTH]: 60000 });
    await page.type(MONTH, '45000');
    await page.leaveField(MONTH);
    assert.deepEqual([server.limit, page.said(MONTH)], [60000, 'Changed on another device. This is the current value.']);
    // Its own write that landed without an answer is no other window's: the next sum goes over it.
    server.answer = (body, save) => { save(body); throw new TypeError('Failed to fetch'); };
    server.down.add('settings');
    await page.type(MONTH, '70000');
    await page.leaveField(MONTH);
    server.answer = null;
    server.down.clear();
    await page.type(MONTH, '80000');
    await page.leaveField(MONTH);
    assert.deepEqual([server.limit, page.now(MONTH).textContent], [80000, '$80,000']);
});

test('beside the month to come no number is to be pressed: what would change is today', async (t) => {
    const page = await costsPage(t);
    await page.press(page.turns[1]);
    assert.deepEqual([page.now(MIND).textContent, page.now(MIND).disabled, page.now(MONTH).disabled], ['$300', true, true]);
    assert.deepEqual(['[data-costs-mind]', '[data-costs-mind-spent]', '[data-costs-mind-share]'].map(page.text), ['', '', 'At most $9,300 of the $40,000 in a full month']);
    await page.press(page.turns[0]);
    assert.deepEqual([page.now(MIND).disabled, page.text('[data-costs-mind-spent]')], [false, '$123 of']);
});

test('a day\'s sum another window set is in the field too, before anything is typed over it', async (t) => {
    const page = await costsPage(t);
    page.server.other({ [MIND]: 120 });
    await page.poll();
    await page.press(page.now(MIND));
    assert.deepEqual([page.now(MIND).textContent, page.field(MIND).value, page.text('[data-costs-mind]')], ['$120', '120', 'Resting: its 24 hours are spent']);
});

/* ---- What may change a limit: the sum somebody meant, over the one they saw --------------------------------------------- */

const LEVELS = ['month', 'breakdown'];
/** A sum's editor on one of the page's two levels, handled as an engine does: one input for every key, then the change and the focus going. */
async function editorOn(page, level, key) {
    page.handle.showLevel(level);
    await settle();
    const view = level === 'month' ? page.calendar : page.mount.querySelector('.costs-budget'), node = view.querySelector(`[data-setting-row="${key}"]`), field = node.querySelector('[data-setting-control]');
    return { field, node, said: () => plain(node.querySelector('[data-setting-result]').textContent),
        async open() { if (level === 'month') await page.press(page.now(key)); else field.focus(); },
        async type(...words) { for (const each of words) { field.value = each; await view.fire('input', { target: field }); } },
        async leave() {
            page.document.activeElement = null;
            await view.fire('change', { target: field });
            await view.fire('focusout', { target: field });
            await settle();
        } };
}
/** No connection for the settings; a save that is sent lands all the same, and its answer is lost. Answers what brings the connection back. */
function offline(page) {
    const kept = page.routes.get('/api/settings'), lost = () => { throw new TypeError('Failed to fetch'); };
    page.server.answer = (body, save) => { save(body); return lost(); };
    page.routes.set('/api/settings', (url, init) => (init?.method === 'POST' ? kept(url, init) : lost()));
    return () => { page.server.answer = null; page.routes.set('/api/settings', kept); };
}
const SUMS = [[MONTH, 10000, 'limit'], [MIND, 100, 'daily']];

for (const level of LEVELS) for (const [key, sum, held] of SUMS) {
    test(`an emptied field is Escape, after a lost answer too: nothing is sent for it (${level}, ${key})`, async (t) => {
        const page = await costsPage(t), { server } = page, back = offline(page), editor = await editorOn(page, level, key);
        await editor.open();
        await editor.type(String(sum));
        await editor.leave();
        await page.poll();
        await editor.open();
        await editor.type('');
        back();  // the settings can be read again as the field is left
        await editor.leave();
        assert.deepEqual([server.posts.map((body) => body[key]), server[held]], [[sum], sum], 'the cut that landed stands');
        await page.poll();
        await page.close();
        await page.open();
        assert.deepEqual([editor.field.value, editor.said(), page.now(key).textContent, server.posts.length], [String(sum), '', `$${sum.toLocaleString('en-US')}`, 1]);
    });

    test(`a sum typed key by key goes over the one its field showed, though a newer one is what stood in it for a moment (${level}, ${key})`, async (t) => {
        const page = await costsPage(t), { server } = page, editor = await editorOn(page, level, key);
        await editor.open();
        await editor.type('5');
        server.other({ [key]: 50 });  // another window's cut, and this page hears of it
        await page.poll();
        await editor.type('50', '500');
        await editor.leave();
        assert.deepEqual([server.posts.at(-1)[key], server.posts.at(-1).if_unchanged[key], server[held]], [500, `${key}@0`, 50]);
        assert.deepEqual([editor.said(), editor.field.value], ['Changed on another device. This is the current value.', '50']);
    });

    test(`a sum that could not be sent is not saved and keeps its text; the read that comes settles the one sent before it alone (${level}, ${key})`, async (t) => {
        const page = await costsPage(t), { server } = page, back = offline(page), editor = await editorOn(page, level, key), next = sum * 2;
        await editor.open();
        await editor.type(String(sum));
        await editor.leave();
        assert.equal(editor.said(), level === 'month' ? `$${sum.toLocaleString('en-US')} is not confirmed yet` : 'Not confirmed yet');
        await editor.open();
        await editor.type(String(next));
        await editor.leave();
        const unsent = ['Not saved. Couldn\'t reach Ouroboros.', String(next)];
        assert.deepEqual([server.posts.map((body) => body[key]), editor.said(), editor.field.value], [[sum], ...unsent]);
        back();
        await page.poll();  // the state has the first sum, so the settings are read
        await page.poll();
        const twin = await editorOn(page, LEVELS.find((name) => name !== level), key);
        for (const each of [editor, twin]) assert.deepEqual([each.said(), each.field.value], unsent, 'the first sum is the one the read confirmed');
        await editorOn(page, level, key);
        await editor.open();
        await editor.type(String(next));
        await editor.leave();
        assert.deepEqual([server.posts.map((body) => body[key]), server.posts.at(-1).if_unchanged[key], server[held]], [[sum, next], `${key}@1`, next], 'over this window\'s own sum');
        assert.match(editor.said(), /^Saved · /);
    });
}

test('Enter on a refused text sends it once more, for the connection may be back; on one that is no sum it changes nothing', async (t) => {
    const page = await costsPage(t), { server } = page;
    const enter = async () => { assert.equal(await page.key(page.field(MONTH), 'Enter'), true); await page.leaveField(MONTH, page.now(MONTH)); };
    server.answer = () => response({ error: 'Another save is out.', saved: false }, 503);
    await page.type(MONTH, '50000');
    await enter();
    assert.deepEqual([page.said(MONTH), page.now(MONTH).hidden, page.field(MONTH).value], ['Not saved. Another save is out.', true, '50000']);
    server.answer = null;
    await enter();
    assert.deepEqual([server.posts.length, server.limit, page.now(MONTH).hidden, page.said(MONTH)], [2, 50000, false, 'Saved · was $40,000 · Undo']);
    await page.type(MONTH, '40k');
    await enter();
    await enter();
    assert.deepEqual([server.posts.length, page.now(MONTH).hidden, page.field(MONTH).value, page.said(MONTH)], [2, true, '40k', 'Not saved. Enter a number, 0.01 or more.']);
});

for (const [step, elsewhere] of [[0, 'a past month'], [1, 'the month to come']]) {
    test(`beside ${elsewhere} no act changes today's limits: the editors close, what was not saved is taken back, an answer waits for the return`, async (t) => {
        const page = await costsPage(t, { days: { ...december(), '2026-11-03': { usd: 5480 } } }), { server } = page;
        const at = (key, hook) => page.node(key).querySelector(hook), away = () => page.press(page.turns[step]), home = () => page.press(page.turns[1 - step]);
        const shut = () => [MONTH, MIND].map((key) => [at(key, '[data-costs-field]').hidden, at(key, '[data-setting-result]').hidden, page.now(key).disabled]);
        const closed = [[true, true, true], [true, true, true]], lift = at(MONTH, '[data-costs-lift]');
        for (const [key, words, was] of [[MONTH, '50000', '40000'], [MIND, '500', '300']]) {
            await page.type(key, 'letters');
            await page.leaveField(key);
            assert.equal(page.now(key).hidden, true, 'a refused text holds its field open');
            await away();
            assert.deepEqual([shut(), lift.hidden], [closed, true]);
            await home();
            assert.deepEqual([page.now(key).hidden, page.now(key).disabled, page.said(key), page.field(key).value], [false, false, '', was]);
            // Its answer comes while another month is on screen: a refusal opens no field there, and is said on the return.
            let answer;
            server.answer = (body, save) => new Promise((resolve) => { answer = (refused) => resolve(refused ? response({ error: 'The disk is full.', saved: false }, 500) : response({ status: 'saved', changes: save(body) })); });
            await page.type(key, words);
            await page.leaveField(key);
            await away();
            answer(true);
            await settle();
            assert.deepEqual([shut(), lift.hidden], [closed, true]);
            await home();
            assert.deepEqual([at(key, '[data-setting-result]').hidden, page.said(key), page.now(key).hidden, page.now(key).textContent], [false, 'Not saved. The disk is full.', false, `$${Number(was).toLocaleString('en-US')}`]);
            await page.type(key, words);
            await page.leaveField(key);
            await away();
            answer(false);
            await settle();
            assert.deepEqual(shut(), closed, 'and no Undo either');
            await home();
            assert.match(page.said(key), /^Saved · was \$[\d,]+ · Undo$/);
        }
        assert.deepEqual([server.posts.length, server.limit, server.daily], [4, 50000, 500], 'nothing was sent but the four saves');
    });
}

/* ---- One read at a time, each for its own month ------------------------------------------------------------------------- */

test('a month that was read while it ran is read again for its last charges when it is turned to, once', async (t) => {
    const page = await costsPage(t, { now: '2026-12-30T09:00:00Z', limit: 5000, days: { '2026-11-03': { usd: 5 }, '2026-12-01': { usd: 80 } } });
    await page.press(page.turns[0]);
    page.server.days['2026-12-31'] = { usd: 950 };
    page.clock('2027-01-01T09:00:00Z');
    await page.poll();
    const asked = page.asked().length, seen = () => [page.text('[data-costs-name]'), page.text('[data-costs-figure]'), page.words(31), page.asked().length - asked];
    page.server.down.add('month');
    await page.press(page.turns[1]);
    assert.deepEqual([...seen(), page.text('[data-costs-status]')], ['December 2026', '—', '', 1, 'The days could not be read.'], 'what it had spent by the 30th is not what it spent');
    page.server.down.clear();
    await page.press(page.at('[data-costs-again]'));
    assert.deepEqual(seen(), ['December 2026', '$1,030', '$950', 2]);
    await page.press(page.turns[1]);
    await page.press(page.turns[0]);
    assert.deepEqual(seen(), ['December 2026', '$1,030', '$950', 3], 'January was read once meanwhile, December no more');
});

test('a read under way is its own month\'s: the month to come names none, a turn back joins it, and a month that begins does not wait for it', async (t) => {
    const page = await costsPage(t, { now: '2026-12-31T20:50:00Z', lasts: null, hold: { path: 'month', out: [] } }), { out } = page.server.hold;
    const status = () => (page.at('.costs-month-status').hidden ? '' : page.text('[data-costs-status]'));
    assert.deepEqual([status(), out.length], ['Reading the days…', 1]);
    await page.press(page.turns[1]);
    assert.deepEqual([page.text('[data-costs-name]'), status()], ['January 2027', '']);
    await page.press(page.turns[0]);
    assert.deepEqual([page.text('[data-costs-name]'), status(), out.length], ['December', 'Reading the days…', 1], 'the read that is out is this one');
    page.clock('2026-12-31T21:00:20Z');
    await page.poll();
    assert.deepEqual([page.text('[data-costs-name]'), status(), out.length], ['January', 'Reading the days…', 2]);
    out.shift()();
    await settle();
    assert.deepEqual([status(), out.length], ['Reading the days…', 1], 'December\'s answer is nobody\'s now');
    out.shift()();
    await settle();
    assert.deepEqual([status(), todayIs(page), out.length], ['', ['2027-01-01'], 0]);
});

test('a day\'s sum cut in another window reaches the allowance card of Full breakdown, by the state or by the settings, in one read', async (t) => {
    const page = await costsPage(t), card = () => ['spent', 'of', 'left'].map((part) => page.mount.querySelector(`#costs-allowance-${part}`).textContent);
    await page.press(page.at('[data-costs-full]'));
    const reads = () => page.calls.filter((url) => url === '/api/consciousness').length;
    for (const [daily, hears] of [[150, () => page.poll()], [130, () => { page.ws.emit('open', { previouslyConnected: true }); return settle(); }]]) {
        const from = reads();
        page.server.other({ [MIND]: daily });
        await hears();
        await page.poll();
        assert.deepEqual([card(), reads() - from], [['$123', `of $${daily}`, `$${daily - 123} left`], 1]);
    }
});
