// Dashboard › Costs, its limits card: rows of settings_rows.js drawn and written by settings_controls.js, the one
// writer of a setting. Costs posts nothing to /api/settings itself and reads nothing of a save's answer.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { APP_SETTINGS_ORIGIN } from '../modules/api_client.js';
import { initCosts } from '../modules/costs.js';
import { forgetSettingRows } from '../modules/settings_controls.js';
import { rowById, rowsOf } from '../modules/settings_rows.js';
import { createStateSnapshotSequencer, readStateSnapshot } from '../modules/state_snapshots.js';
import { setup } from './dashboard_dom_fixture.js';
import { inZone } from './helpers/time_zone.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 8) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const costsJs = readFileSync(new URL('../modules/costs.js', import.meta.url), 'utf8');

// A module that writes settings itself or reads a save's answer in its own words: the shapes Costs had before its
// rows saved themselves (the excerpt below is from that Costs), each a second writer beside settings_controls.js.
const PRIVATE_WRITER = [/\/api\/settings['"`][^)]*method:\s*['"]POST/s, /jsonPost\(\s*['"`]\/api\/settings/, /saveSettings\(/,
    /\bimmediate_changed\b/, /\bnext_task_changed\b/, /\brestart_required\b/];
const privateWrites = (source) => PRIVATE_WRITER.filter((pattern) => pattern.test(source)).map(String);
const OLD_COSTS_EXCERPT = `
            const data = await jsonPost('/api/settings', body, { headers: APP_SETTINGS_ORIGIN });
            const saved = budgetSavePresentation(data || {}, { sent: Object.keys(body) });
        else if (data.immediate_changed && nextTask) {
        if (data.restart_required) text = 'Saved. Restart required.';`;

function costsPage(t, values = {}, meta = {}, app = {}) {
    forgetSettingRows();
    const env = setup(t);
    const stored = { TOTAL_BUDGET: 200, OUROBOROS_PER_TASK_COST_USD: 50, OUROBOROS_CONSCIOUSNESS_DAILY_USD: 20,
        OUROBOROS_MAX_ROUNDS: 'unlimited', OUROBOROS_TASK_ABS_CEILING_SEC: 3600, ...values };
    const posts = [];
    env.routes.set('/api/cost-breakdown', response({}, 503));
    env.routes.set('/api/consciousness', response({ enabled: true, spent_24h_usd: 1, daily_usd: 20 }));
    env.routes.set('/api/settings', (_url, init = {}) => {
        if (init.method !== 'POST') {
            return response({ ...stored, _meta: { ...meta, effects: { TOTAL_BUDGET: 'now', OUROBOROS_MONTHLY_BUDGET_USD: 'now' }, setup_contract: { budgetFields: [
                { stateKey: 'totalBudget', settingKey: 'TOTAL_BUDGET', min: '0.01', note: 'Budget limits use known spend: the root task tree.' },
                { stateKey: 'perTaskCostUsd', settingKey: 'OUROBOROS_PER_TASK_COST_USD', min: '0.01' }] } } });
        }
        const body = JSON.parse(init.body);
        posts.push({ body, headers: init.headers });
        const changes = Object.fromEntries(Object.entries(body).map(([key, value]) => [key, { old: stored[key], new: value, token: `${key}@1` }]));
        Object.assign(stored, body);
        return response({ status: 'saved', changes });
    });
    const handle = initCosts({ mount: env.mount, state: { activePage: 'dashboard' }, ...app });
    const card = env.mount.querySelector('.costs-budget');
    return {
        ...env, stored, posts, card, handle,
        field: (key) => env.mount.querySelector(`#setting-${key}`),
        line: (key) => env.mount.querySelector(`#setting-${key}-result`).textContent,
        async refresh() {
            env.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'costs' } }));
            await settle();
        },
    };
}

test('both sums say Reading… while they are read, a retry included; a known amount stays until its new answer', async (t) => {
    // Owner 27.11.2026 (#4373 item 3): the two meters wait in one word, and a figure already known never collapses into it.
    const page = costsPage(t);
    const lead = page.mount.querySelector('#cost-spent');
    const allowance = page.mount.querySelector('#costs-allowance-spent');
    const why = page.mount.querySelector('#costs-allowance-spend');  // the sentence that says why the 24 hours are unknown
    assert.deepEqual([lead.textContent, allowance.textContent], ['Reading…', 'Reading…'], 'the first read has no known amount');
    page.routes.set('/api/cost-breakdown', response({ total_calls: 1, accounting: {
        settled_usd: 12, confirmed_usd: 12, estimated_usd: 0, reserved_usd: 0,
        unresolved_upper_bound_usd: 0, unknown_unmetered: 0, limit_usd: 200 } }));
    page.routes.set('/api/consciousness', response({}, 503));
    page.routes.set('/api/state', response({}, 503));
    await page.refresh();
    const known = lead.textContent;
    assert.match(known, /12/);
    assert.deepEqual([allowance.textContent, why.hidden], ['Unknown', false], 'a failed read says so, and why');
    const sentence = why.textContent;
    const held = {};
    const hold = (url) => page.routes.set(url, () => new Promise((resolve) => { held[url] = resolve; }));
    hold('/api/cost-breakdown');
    hold('/api/consciousness');
    await page.refresh();
    assert.equal(lead.textContent, known, 'a return never collapses its known budget into the waiting word');
    assert.deepEqual([allowance.textContent, why.hidden, why.textContent], ['Reading…', false, sentence],
        'the retry of an unknown figure waits in the same word, over a sentence that keeps its line until the answer');
    held['/api/cost-breakdown'](response({}, 503));
    held['/api/consciousness'](response({ enabled: true, spent_24h_usd: 1, daily_usd: 20 }));
    await settle();
    const spent = allowance.textContent;
    assert.equal(lead.textContent, 'Unavailable');
    assert.match(spent, /1/);
    hold('/api/cost-breakdown');
    hold('/api/consciousness');
    await page.refresh();
    assert.deepEqual([lead.textContent, allowance.textContent], ['Reading…', spent], 'the other way round: each card by what it knows');
});

test('the limits card is the data module\'s Costs rows, each with its name, its meta and the notes that describe it', async (t) => {
    const page = costsPage(t);
    // Drawn before any read, a limit is no value yet: its meta line says so until the tab's read answers.
    assert.deepEqual([page.mount.querySelector('#setting-TOTAL_BUDGET-meta').textContent, page.field('TOTAL_BUDGET').disabled], ['Reading…', true]);
    await page.refresh();
    const ids = page.card.querySelectorAll('[data-setting-row]').map((row) => row.dataset.settingRow);
    assert.deepEqual(ids, rowsOf('costs').map((row) => row.id));
    assert.deepEqual(rowsOf('costs', { fold: true }).map((row) => row.id), ['OUROBOROS_MAX_ROUNDS', 'OUROBOROS_TASK_ABS_CEILING_SEC']);
    const fold = page.card.querySelectorAll('details').find((details) => details.querySelector('summary').textContent === 'More limits');
    assert.deepEqual(fold.querySelectorAll('[data-setting-row]').map((row) => row.dataset.settingRow), ['OUROBOROS_MAX_ROUNDS', 'OUROBOROS_TASK_ABS_CEILING_SEC']);
    for (const [key, label, meta, notes] of [
        ['TOTAL_BUDGET', 'Total budget', /Paid work stops/, ['costs-budget-help']],
        ['OUROBOROS_MONTHLY_BUDGET_USD', 'Limit for each month', /the month’s known spend/, ['costs-budget-help']],
        ['OUROBOROS_PER_TASK_COST_USD', 'One task', /A task and its subagents stop/, ['costs-budget-help']],
        ['OUROBOROS_CONSCIOUSNESS_DAILY_USD', 'Consciousness per 24 hours', /wake-ups, replies in places and the work they start/,
            ['costs-allowance-spend', 'costs-allowance-state', 'costs-allowance-help']]]) {
        const field = page.field(key);
        assert.equal(page.mount.querySelector(`[for="setting-${key}"]`).textContent, label);
        assert.equal(field.classList.contains('ui-control'), true);
        assert.deepEqual(field.getAttribute('aria-describedby').split(' '), [`setting-${key}-meta`, `setting-${key}-result`, ...notes]);
        assert.match(page.mount.querySelector(`#setting-${key}-meta`).textContent, meta);
        assert.equal(page.mount.querySelector(`#setting-${key}`).parentElement.querySelector('.settings-row-unit').textContent, '$');
    }
    const summaries = page.card.querySelectorAll('summary').map((summary) => summary.textContent);
    assert.deepEqual(summaries, ['How the total and per-task limits count', 'How the consciousness limit counts', 'More limits']);
    assert.match(page.mount.querySelector('#costs-budget-help').textContent, /root task tree/);
    assert.doesNotMatch(page.mount.querySelector('#costs-allowance-help').textContent, /root task tree/);
    assert.equal(page.card.querySelector('#btn-save-budget'), null, 'no Save: each row saves itself');
    assert.deepEqual(page.card.querySelectorAll('[data-setting-no-limit]').map((button) => button.textContent),
        ['Remove the monthly limit', 'No limit', 'No limit'], 'a month\'s limit is lifted by its own words; the two bounds that may be unlimited offer "No limit"');
});

test('one writer: Costs posts nothing to /api/settings itself and reads nothing of a save\'s answer', () => {
    assert.ok(privateWrites(OLD_COSTS_EXCERPT).length >= 3, 'the check sees the private writer Costs used to be');
    assert.deepEqual(privateWrites(costsJs), []);
    // What Costs takes from the one writer's module: the rows it draws and binds, a read, and the painting of what the
    // newest accepted document says (`paintWithRow`, `settingsSnapshot`); no function of it writes. Its monthly row names an
    // entry in two of that module's registries: what goes with the sum, and which server has no such row.
    assert.match(costsJs, /import \{ CODECS, HIDDEN_WHEN, bindSettingRows, inTurn, paintWithRow, readSettings, settingsRow, settingsSnapshot \} from '\.\/settings_controls\.js'/);
    assert.doesNotMatch(costsJs, /budgetSavePresentation|btn-save-budget|budget-save-status|Saving…/);
});

test('leaving a limit\'s field saves it with the app\'s origin and the row says what happened; its spend is read again', async (t) => {
    const page = costsPage(t);
    await page.refresh();
    const reads = page.calls.filter((url) => url === '/api/cost-breakdown').length;
    const field = page.field('TOTAL_BUDGET');
    assert.equal(field.value, '200');
    field.value = '250';
    await page.card.fire('input', { target: field });
    assert.equal(page.posts.length, 0, 'typing saves nothing');
    await page.card.fire('change', { target: field });
    await settle();
    assert.deepEqual(page.posts, [{ body: { TOTAL_BUDGET: 250 }, headers: { 'Content-Type': 'application/json', ...APP_SETTINGS_ORIGIN } }]);
    assert.equal(page.line('TOTAL_BUDGET'), 'Saved · was 200 · Undo');
    assert.equal(page.calls.filter((url) => url === '/api/cost-breakdown').length, reads + 1, 'the total moves the known-spend headline');
    const noLimit = (key) => page.card.querySelector(`[data-setting-row="${key}"]`).querySelector('[data-setting-no-limit]');
    await page.card.fire('click', { target: noLimit('OUROBOROS_MAX_ROUNDS') });
    await settle();
    assert.equal(page.posts.length, 1, 'rounds are already unlimited: nothing to send');
    await page.card.fire('click', { target: noLimit('OUROBOROS_TASK_ABS_CEILING_SEC') });
    await settle();
    assert.deepEqual(page.posts.at(-1).body, { OUROBOROS_TASK_ABS_CEILING_SEC: 'unlimited' });
    assert.equal(page.field('OUROBOROS_TASK_ABS_CEILING_SEC').value, '', 'the field is empty and "No limit" is the pressed choice');
    assert.equal(noLimit('OUROBOROS_TASK_ABS_CEILING_SEC').getAttribute('aria-pressed'), 'true');
});

test('0 is the allowance\'s own choice; an emptied field is no number, and the total keeps the contract\'s floor', async (t) => {
    const page = costsPage(t);
    await page.refresh();
    const type = async (key, text) => {
        const field = page.field(key);
        field.value = text;
        await page.card.fire('input', { target: field });
        await page.card.fire('change', { target: field });
        await settle();
    };
    await type('OUROBOROS_CONSCIOUSNESS_DAILY_USD', '0');
    assert.deepEqual(page.posts.map((post) => post.body), [{ OUROBOROS_CONSCIOUSNESS_DAILY_USD: 0 }], 'it may not spend: a real choice');
    await type('OUROBOROS_CONSCIOUSNESS_DAILY_USD', ' ');
    await type('TOTAL_BUDGET', '0');
    assert.equal(page.posts.length, 1, 'neither is sent');
    assert.equal(page.line('OUROBOROS_CONSCIOUSNESS_DAILY_USD'), 'Not saved. Enter a number, 0 or more.');
    assert.equal(page.line('TOTAL_BUDGET'), 'Not saved. Enter a number, 0.01 or more.');
    assert.equal(page.field('TOTAL_BUDGET').value, '0', 'the typed text stays');
});

test('a refresh never rewrites a field the owner is in or typed into; the other fields take the fresh values', async (t) => {
    const page = costsPage(t);
    await page.refresh();
    const allowance = page.field('OUROBOROS_CONSCIOUSNESS_DAILY_USD');
    allowance.value = '15.25';
    await page.card.fire('input', { target: allowance });
    const perTask = page.field('OUROBOROS_PER_TASK_COST_USD');
    perTask.focus();
    Object.assign(page.stored, { OUROBOROS_CONSCIOUSNESS_DAILY_USD: 30, OUROBOROS_PER_TASK_COST_USD: 75, TOTAL_BUDGET: 400 });
    await page.refresh();
    assert.equal(allowance.value, '15.25', 'the typed text stays');
    assert.equal(perTask.value, '50', 'the focused field is left alone');
    assert.equal(page.field('TOTAL_BUDGET').value, '400', 'an untouched field shows the fresh value');
    allowance.value = '';
    await page.card.fire('input', { target: allowance });
    await page.refresh();
    assert.equal(allowance.value, '', 'an emptied field is not refilled with a default');
    assert.equal(page.posts.length, 0);
    page.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'logs' } }));
    assert.equal(allowance.value, '', 'leaving the tab keeps an unsaved draft where it is');
});

test('under the limits one line names what they cannot count, in the page language; none when every route is priced', async (t) => {
    const { applyPayload, setMissTransport } = await import('../modules/i18n.js');
    setMissTransport(() => Promise.resolve(null));
    const view = costsPage(t, {}, { known_spend_gaps: ['Web search', 'Agents'] });
    await view.refresh();
    const line = view.card.querySelector('#costs-gaps');
    assert.equal(line.hidden, false);
    assert.equal(line.textContent, 'Not counted: Web search, Agents (price unknown).');
    // The words alone: without a document i18n.js leaves the fixture's page unwalked.
    const language = (payload) => { const kept = globalThis.document; globalThis.document = undefined; try { applyPayload(payload); } finally { globalThis.document = kept; } };
    language({ language: 'ru', english: false, revision: 61, entries: {
        'Not counted: {roles} (price unknown).': { text: 'Не учитываются: {roles} (цена неизвестна).' }, 'Web search': { text: 'Веб-поиск' } } });
    try {
        view.window.dispatchEvent(new CustomEvent('ouro:language-changed'));
        assert.equal(line.textContent, 'Не учитываются: Веб-поиск, Agents (цена неизвестна).');
    } finally {
        language({ language: '', english: true, revision: 62, entries: {} });
    }
    const priced = costsPage(t);
    await priced.refresh();
    assert.equal(priced.card.querySelector('#costs-gaps').hidden, true, 'every route has a price: the line is not drawn');
    // One line still: what is counted only under a condition follows what is not counted at all.
    const partly = costsPage(t, {}, { known_spend_gaps: ['Light'], partly_counted_spend: [
        { name: 'Main', condition: 'off_peak_usd' }, { name: 'Agents', condition: 'off_peak_usd' },
        { name: 'Web search', condition: 'usd' }, { name: 'Vision', condition: 'surge' }] });
    await partly.refresh();
    assert.equal(partly.card.querySelector('#costs-gaps').textContent, 'Not counted: Light, Vision (price unknown). '
        + 'Partly counted: Main, Agents (text only, off-peak, USD only); Web search (USD only).');
    const conditional = costsPage(t, {}, { known_spend_gaps: [], partly_counted_spend: [{ name: 'all model roles', condition: 'off_peak_usd' }] });
    await conditional.refresh();
    const only = conditional.card.querySelector('#costs-gaps');
    assert.equal(only.hidden, false);
    assert.equal(only.textContent, 'Partly counted: all model roles (text only, off-peak, USD only).');
    // AI/ML API: a call counts only when its reply states its price; the line says so, never "Not counted".
    const reported = costsPage(t, {}, { known_spend_gaps: [], partly_counted_spend: [{ name: 'Main', condition: 'reported' }] });
    await reported.refresh();
    assert.equal(reported.card.querySelector('#costs-gaps').textContent, 'Partly counted: Main (when AI/ML API reports a price).');
    // A name under two conditions is named once for each; roles that share the same conditions are one group.
    const mixed = costsPage(t, {}, { known_spend_gaps: ['Light'], partly_counted_spend: [
        { name: 'Fallback', condition: 'off_peak_usd' }, { name: 'Fallback', condition: 'reported' },
        { name: 'Agents', condition: 'off_peak_usd' }, { name: 'Agents', condition: 'reported' }, { name: 'Main', condition: 'reported' }] });
    await mixed.refresh();
    assert.equal(mixed.card.querySelector('#costs-gaps').textContent, 'Not counted: Light (price unknown). '
        + 'Partly counted: Fallback, Agents (text only, off-peak, USD only · when AI/ML API reports a price); Main (when AI/ML API reports a price).');
    // A group with unpriced members beside AI/ML API ones (and perhaps listed-price ones) is in both lists: one partly
    // counted entry names its gap, never claiming every other route is unpriced.
    const both = costsPage(t, {}, { known_spend_gaps: ['Light', 'Agents'], partly_counted_spend: [{ name: 'Agents', condition: 'reported' }] });
    await both.refresh();
    assert.equal(both.card.querySelector('#costs-gaps').textContent, 'Not counted: Light (price unknown). '
        + 'Partly counted: Agents (when AI/ML API reports a price · not counted where the price is unknown).');
    // Unpriced, off-peak and reply-priced members of one group: its gap and both conditions in one entry.
    const three = costsPage(t, {}, { known_spend_gaps: ['Agents'], partly_counted_spend: [
        { name: 'Agents', condition: 'off_peak_usd' }, { name: 'Agents', condition: 'reported' }] });
    await three.refresh();
    assert.equal(three.card.querySelector('#costs-gaps').textContent, 'Partly counted: Agents (text only, off-peak, USD only'
        + ' · when AI/ML API reports a price · not counted where the price is unknown).');
});

test('the limits line and a conditional price register their closed words as misses in another language', async () => {
    const { applyPayload, pendingMisses, setMissTransport } = await import('../modules/i18n.js');
    const { modelPriceWords, spendGapsWords } = await import('../modules/route_editor_primitives.js');
    setMissTransport(() => Promise.resolve(null));
    // Their hosts carry data-i18n-fmt, which the page walker skips: only the formatter can ask for the words.
    const language = (payload) => { const kept = globalThis.document; globalThis.document = undefined; try { applyPayload(payload); } finally { globalThis.document = kept; } };
    language({ language: 'ru', english: false, revision: 71, entries: {} });
    try {
        spendGapsWords(['all model roles', 'Fallback'], [{ name: 'Agents', condition: 'off_peak_usd' }, { name: 'Web search', condition: 'usd' },
            { name: 'Main', condition: 'reported' }, { name: 'Fallback', condition: 'reported' }]);
        modelPriceWords({ price_condition: 'off_peak_usd' });
        modelPriceWords(undefined, { kind: 'aimlapi' });
        const asked = pendingMisses();
        for (const words of ['all model roles', 'Agents', 'Web search', 'text only, off-peak, USD only', 'USD only',
            'when AI/ML API reports a price', 'not counted where the price is unknown', 'Estimated for text, off-peak',
            'Counted when AI/ML API reports a price']) assert.ok(asked.includes(words), words);
    } finally {
        language({ language: '', english: true, revision: 72, entries: {} });
    }
});

/* ---- The limit for each month --------------------------------------------------------------------------------------- */

const [TOTAL, MONTH, ZONE] = ['TOTAL_BUDGET', 'OUROBOROS_MONTHLY_BUDGET_USD', 'OUROBOROS_BUDGET_TIMEZONE'];
// Another reader's clock and calendar: the dates of the month never follow it.
const deviceZone = inZone;
// `accounting.month` of a state body (usage_days.month_facts): every key is always there.
const monthFacts = (more = {}) => ({ key: '2026-12', zone: 'Europe/Moscow', limit_usd: null, counting: false, spent_usd: 27799.996,
    left_usd: null, unpriced: 2, lasts_until: null, starts_at: '2026-11-30T21:00:00+00:00', resets_at: '2026-12-31T21:00:00+00:00',
    since: '2026-11', ...more });
const RULES = { limit_usd: 40000, left_usd: 12200.004, lasts_until: '2026-12-31T02:24:00+00:00' };
// The totals the breakdown reports are of all time, whatever limit is in force.
const ALL_TIME = { total_calls: 8, by_model: {}, accounting: { available: true, cost_final: true, non_final_rows: 0, unknown_unmetered: 0,
    settled_usd: 93932.52, confirmed_usd: 93932.52, estimated_usd: 0, reserved_usd: 0, unresolved_upper_bound_usd: 0, limit_usd: 94800, remaining_known_usd: 867.48 } };

/** The page beside a server that knows the monthly limit: `month` is what its state body says, `save(body)` its answer to a
 *  save, and `poll()` one of the app's own reads of the state. `month: null` with no stored key is an older server; `device` is
 *  the zone of the page. */
async function monthPage(t, { month = monthFacts(), stored = month?.limit_usd ?? 'unlimited', knows = true, device = 'Europe/Moscow', meta = {} } = {}) {
    deviceZone(t, device);
    const snapshots = createStateSnapshotSequencer(() => {});
    const page = costsPage(t, knows ? { [MONTH]: stored } : {}, meta, { stateSnapshots: snapshots,
        state: { activePage: 'dashboard', dashboardActiveSubtab: 'costs' } });
    const server = { month, reads: 0, answer: null, absent: stored === 'unlimited' };  // `absent`: the saved file never named a sum
    page.routes.set('/api/cost-breakdown', response(ALL_TIME));
    page.routes.set('/api/state', () => { server.reads += 1; return response({ accounting: { available: true, ...server.accounting, ...(server.month ? { month: server.month } : {}) } }); });
    const document = page.routes.get('/api/settings');
    page.routes.set('/api/settings', (url, init = {}) => {
        if (init.method !== 'POST') return document(url, init);
        const body = JSON.parse(init.body);
        page.posts.push({ body });
        if (server.answer) return server.answer(body);
        const [old, old_absent, sum] = [page.stored[MONTH], server.absent, body.unset ? 'unlimited' : body[MONTH]];
        server.absent = Boolean(body.unset);
        page.stored[MONTH] = sum;  // the zone is the server's to keep: its receipt names the one key the person changed
        server.month = monthFacts(sum === 'unlimited' ? {} : { ...RULES, limit_usd: sum, left_usd: sum - 27799.996 });
        const token = `${MONTH}@${page.posts.length}`;
        if (meta.tokens) meta.tokens[MONTH] = token;
        return response({ status: 'saved', changes: { [MONTH]: { old, old_absent, new: sum, token } } });
    });
    const text = (selector) => page.mount.querySelector(selector).textContent;
    const row = page.mount.querySelector(`[data-setting-row="${MONTH}"]`);
    await page.refresh();
    return { ...page, server, snapshots, row, text,
        meta: (key) => text(`#setting-${key}-meta`),
        act: row.querySelector('[data-setting-no-limit]'),
        lead: () => ['#costs-meter-total', '#cost-spent', '#cost-of', '#cost-left'].map(text),
        // A line no one is told is hidden, whatever it holds.
        when: () => (page.mount.querySelector('#cost-when').hidden ? null : text('#cost-when').replace(/\u00a0/g, ' ')),
        fold: () => [page.mount.querySelector('#cost-details').querySelector('summary').textContent, page.mount.querySelector('#cost-facts').children[0].textContent],
        async poll() { await readStateSnapshot(snapshots, await snapshots.gate()); await settle(); },
        async type(key, words) {
            const field = page.field(key);
            field.value = words;
            await page.card.fire('input', { target: field });
            await page.card.fire('change', { target: field });
            await settle();
        },
        async press(target) { await page.card.fire('click', { target }); await settle(); },
    };
}
const TODAY = ['Total budget', '$93,933', 'of $94,800', '$867 left'];

test('before a monthly sum the page is today\'s and one row, which says what the month has spent, dated in the month\'s own zone', async (t) => {
    const page = await monthPage(t);
    assert.deepEqual([page.row.hidden, page.meta(MONTH), page.field(MONTH).value, page.field(MONTH).disabled],
        [false, rowById(MONTH).meta, '', false], 'no state read yet: the row says what it is for');
    await page.poll();
    assert.equal(page.meta(MONTH), '$27,800 spent since December 1');
    assert.deepEqual(page.lead(), TODAY);
    assert.deepEqual([page.when(), page.fold(), page.meta(TOTAL)], [null, ['Details', 'Final'], rowById(TOTAL).meta]);
    assert.equal(page.act.hidden, true, 'nothing to remove yet');
    // A state the page could not read leaves the words of the last one.
    page.routes.set('/api/state', response({}, 503));
    await page.poll();
    assert.equal(page.meta(MONTH), '$27,800 spent since December 1');
    // The first sum would turn the month at this device's midnight, so money counted from another one is not offered.
    const elsewhere = await monthPage(t, { device: 'America/New_York' });
    await elsewhere.poll();
    assert.equal(elsewhere.meta(MONTH), rowById(MONTH).meta);
});

test('a sum goes with the page\'s zone, the first card turns to the month at once, and Undo gives the total its place back', async (t) => {
    const page = await monthPage(t);
    await page.poll();
    const reads = page.server.reads, how = () => page.card.querySelector('[data-costs-how]').textContent;
    const settingsReads = () => page.calls.filter((url) => url === '/api/settings').length - page.posts.length;
    const documents = settingsReads();
    await page.type(MONTH, '40000');
    assert.deepEqual(page.posts.map(({ body }) => body), [{ [MONTH]: 40000, [ZONE]: 'Europe/Moscow' }]);
    assert.equal(page.line(MONTH), 'Saved · was no limit · Undo');
    assert.equal(page.server.reads, reads + 1, 'the month is read again without waiting for the app\'s clock');
    assert.deepEqual([settingsReads(), how()], [documents + 1, 'How the monthly and per-task limits count'], 'and the server\'s note of how the limits count');
    assert.deepEqual(page.lead(), ['This month', '$27,800', 'of $40,000', '$12,200 left']);
    assert.equal(page.when(), 'Lasts until about Dec 31. Starts over on January 1 (Europe/Moscow).');
    assert.equal(page.text('#cost-open'), 'For 2 usage records without a complete price, only known amounts count.', 'the month\'s own calls');
    assert.deepEqual(page.fold(), ['All time', 'Spent']);
    assert.match(page.text('#cost-facts'), /\$93,932\.52/, 'what was spent in all stays on the page, by its name');
    assert.deepEqual([page.meta(MONTH), page.meta(TOTAL)], [rowById(MONTH).meta, 'Used when no monthly limit is set.']);
    assert.deepEqual([page.act.hidden, page.act.textContent, page.act.hasAttribute('aria-pressed')], [false, 'Remove the monthly limit', false]);
    await page.press(page.row.querySelector('[data-setting-undo]'));
    assert.deepEqual(page.posts[1].body, { unset: [MONTH], if_unchanged: { [MONTH]: `${MONTH}@1` } }, 'the first sum leaves the file as it was, and no zone goes');
    assert.deepEqual([page.lead(), page.when(), page.fold()], [TODAY, null, ['Details', 'Final']]);
    assert.deepEqual([page.meta(TOTAL), page.act.hidden, how()], [rowById(TOTAL).meta, true, 'How the total and per-task limits count']);
});

test('the monthly limit is removed by its own words and comes back by Undo; an emptied field is the server\'s to refuse', async (t) => {
    const page = await monthPage(t, { month: monthFacts(RULES) });
    await page.poll();
    assert.deepEqual([page.field(MONTH).value, page.act.hidden], ['40000', false]);
    await page.type(MONTH, '0');
    assert.deepEqual([page.posts.length, page.line(MONTH)], [0, 'Not saved. Enter a number, 0.01 or more.'], 'zero is no monthly limit and no removal');
    page.server.answer = () => response({ error: 'Enter a sum above zero.', saved: false }, 400);
    await page.type(MONTH, '');
    assert.deepEqual(page.posts.at(-1).body, { [MONTH]: '' }, 'an empty field is never taken for "no limit"');
    assert.equal(page.line(MONTH), 'Not saved. Enter a sum above zero.');
    assert.equal(page.lead()[0], 'This month');
    page.server.answer = null;
    await page.press(page.act);
    assert.deepEqual(page.posts.at(-1).body, { [MONTH]: 'unlimited' }, 'no zone goes with "no limit"');
    assert.deepEqual([page.line(MONTH), page.field(MONTH).value, page.act.hidden], ['Saved · was 40000 · Undo', '', true]);
    assert.deepEqual(page.lead(), TODAY);
    await page.press(page.row.querySelector('[data-setting-undo]'));
    assert.deepEqual(page.posts.at(-1).body, { [MONTH]: 40000, [ZONE]: 'Europe/Moscow', if_unchanged: { [MONTH]: `${MONTH}@2` } },
        'the sum that comes back is a first sum again');
    assert.equal(page.lead()[0], 'This month');
});

test('a sum set in another window reaches the open page whole: the card, the row and its act, with a half-typed total left alone', async (t) => {
    const page = await monthPage(t);
    await page.poll();
    const total = page.field(TOTAL);
    total.value = '95';
    await page.card.fire('input', { target: total });
    page.stored[MONTH] = 40000;
    page.server.month = monthFacts(RULES);
    await page.poll();
    assert.deepEqual([page.lead()[0], page.field(MONTH).value, page.act.hidden, page.meta(TOTAL)], ['This month', '40000', false, 'Used when no monthly limit is set.']);
    assert.deepEqual([total.value, page.posts], ['95', []]);
    const reads = page.calls.length;
    await page.poll();
    assert.deepEqual(page.calls.slice(reads), ['/api/state'], 'an unmoved limit asks for nothing more');
    // The field this person still stands in keeps its text; once left it shows the sum the card already names.
    const field = page.field(MONTH);
    field.focus();
    page.stored[MONTH] = 50000;
    page.server.month = monthFacts({ ...RULES, limit_usd: 50000 });
    await page.poll();
    assert.deepEqual([page.lead()[2], field.value], ['of $50,000', '40000']);
    page.document.activeElement = null;
    await page.card.fire('focusout', { target: field });
    assert.deepEqual([field.value, page.posts], ['50000', []]);
});

const NOBODY_KNOWS = ['Spent', 'Unavailable', '', ''];

test('a limit that is gone leaves no money on the card: Remove waits for the state and reads the totals again', async (t) => {
    const page = await monthPage(t, { month: monthFacts(RULES) });
    await page.poll();
    assert.deepEqual(page.lead(), ['This month', '$27,800', 'of $40,000', '$12,200 left']);
    // Spending went on since the totals were read, and the state cannot be read after the save.
    page.routes.set('/api/cost-breakdown', response({ ...ALL_TIME, accounting: { ...ALL_TIME.accounting, settled_usd: 94801, remaining_known_usd: 0 } }));
    const state = page.routes.get('/api/state');
    page.routes.set('/api/state', response({}, 503));
    await page.press(page.act);
    assert.deepEqual([page.line(MONTH), page.lead(), page.when()], ['Saved · was 40000 · Undo', NOBODY_KNOWS, null]);
    page.routes.set('/api/state', state);
    await page.poll();
    assert.deepEqual(page.lead(), ['Total budget', '$94,801', 'of $94,800', 'Limit reached: new paid work is refused'], 'not the $867 of the first read');
    assert.deepEqual(page.fold(), ['Details', 'Final']);
});

test('a state asked for before a save says nothing of the limit after it', async (t) => {
    const page = await monthPage(t, { month: monthFacts(RULES) });
    await page.poll();
    const state = page.routes.get('/api/state'), late = [];
    page.routes.set('/api/state', () => new Promise((resolve) => { late.push(resolve); }));
    const old = page.poll();
    await settle();
    const before = state();
    await page.press(page.act);
    assert.deepEqual(page.lead(), ['Spent', 'Reading…', '', '']);
    late[0](before);
    await settle();
    assert.deepEqual(page.lead(), ['Spent', 'Reading…', '', ''], 'the month that was just removed does not come back');
    late[1](state());
    await old;
    await settle();
    assert.deepEqual(page.lead(), TODAY);
});

test('which limit rules is said by the state alone; the settings read fills the field, and Refresh asks for it again', async (t) => {
    const page = await monthPage(t, { stored: 40000, month: monthFacts(RULES) });
    assert.deepEqual([page.field(MONTH).value, page.lead()], ['40000', ['Spent', 'Reading…', '', '']], 'no total beside a saved monthly sum');
    const state = page.routes.get('/api/state');
    page.routes.set('/api/state', response({}, 503));
    await page.poll();
    page.handle.showLevel('breakdown');  // the saved sum makes the page of two levels; the totals are read on the second
    await settle();
    assert.deepEqual([page.lead(), page.fold()], [NOBODY_KNOWS, ['All time', 'Spent']]);
    page.routes.set('/api/state', state);
    await page.poll();
    assert.deepEqual(page.lead(), ['This month', '$27,800', 'of $40,000', '$12,200 left']);
    // Another window set the sum between this page's settings read and its first state; its own read of it is then lost.
    const open = await monthPage(t);
    const document = open.routes.get('/api/settings');
    open.stored[MONTH] = 40000;
    open.server.month = monthFacts(RULES);
    open.routes.set('/api/settings', response({}, 503));
    await open.poll();
    assert.deepEqual([open.lead()[0], open.field(MONTH).value, open.act.hidden], ['This month', '', true]);
    open.routes.set('/api/settings', document);
    await open.mount.querySelector('#btn-refresh-costs').fire('click');
    await settle();
    assert.deepEqual([open.field(MONTH).value, open.act.hidden], ['40000', false]);
});

test('beside the month stands what its spend leaves out, and a held wake speaks of the limit another window set', async (t) => {
    const page = await monthPage(t);
    page.routes.set('/api/consciousness', response({ enabled: true, status: 'wake_paused', spent_24h_usd: 1, daily_usd: 20, live_wake_task_id: 'wake-1',
        live_wake_held: true, live_wake_hold: { cause: 'total_budget', ceiling_usd: null } }));
    await page.poll();
    await page.refresh();
    assert.match(page.text('#cost-total-state'), /Raising Total budget alone does not resume it/);
    page.server.month = monthFacts(RULES);
    page.server.accounting = { unresolved_upper_bound_usd: 15.2 };
    await page.poll();
    page.handle.showLevel('breakdown');  // what it alone shows is read there
    await settle();
    assert.match(page.text('#cost-total-state'), /Raising the limit alone does not resume it/);
    assert.equal(page.text('#cost-open'), 'For 2 usage records without a complete price, only known amounts count. '
        + 'Not counted: up to $16 in tracked unresolved charges');
});

test('a sum typed over one that another window has changed since is refused, and the row shows what stands', async (t) => {
    const tokens = { [MONTH]: 'read-1' };
    const page = await monthPage(t, { month: monthFacts(RULES), meta: { tokens } });
    await page.poll();
    const field = page.field(MONTH);
    field.value = '45000';
    await page.card.fire('input', { target: field });
    [page.stored[MONTH], tokens[MONTH]] = [100, 'read-2'];
    page.server.month = monthFacts({ ...RULES, limit_usd: 100, left_usd: 0, lasts_until: null });
    await page.poll();
    assert.deepEqual([page.lead()[3], field.value], ['Limit reached: new paid work is refused', '45000'], 'the typed text is this person\'s');
    page.server.answer = (body) => (body.if_unchanged?.[MONTH] === 'read-2' ? null
        : response({ error: 'Changed elsewhere.', code: 'settings_changed_elsewhere', saved: false }, 409));
    await page.card.fire('change', { target: field });
    await settle();
    assert.deepEqual(page.posts.at(-1).body, { [MONTH]: 45000, [ZONE]: 'Europe/Moscow', if_unchanged: { [MONTH]: 'read-1' } });
    assert.deepEqual([page.line(MONTH), field.value], ['Changed on another device. This is the current value.', '100']);
    // What was typed after that is typed over what the row shows now, and Remove goes over that sum too.
    page.server.answer = null;
    await page.type(MONTH, '45000');
    assert.deepEqual(page.posts.at(-1).body.if_unchanged, { [MONTH]: 'read-2' });
    await page.press(page.act);
    assert.deepEqual(page.posts.at(-1).body, { [MONTH]: 'unlimited', if_unchanged: { [MONTH]: `${MONTH}@${page.posts.length - 1}` } });
});

test('a sum goes over the one its field shows: focused before another window\'s cut, typed after it, it is refused', async (t) => {
    const tokens = { [MONTH]: 'read-1' };
    const page = await monthPage(t, { month: monthFacts(RULES), meta: { tokens } });
    await page.poll();
    const field = page.field(MONTH);
    field.focus();
    [page.stored[MONTH], tokens[MONTH]] = [100, 'read-2'];
    page.server.month = monthFacts({ ...RULES, limit_usd: 100, left_usd: 0, lasts_until: null });
    await page.poll();
    assert.deepEqual([page.lead()[2], field.value], ['of $100', '40000']);
    page.server.answer = () => response({ error: 'Changed elsewhere.', code: 'settings_changed_elsewhere', saved: false }, 409);
    await page.type(MONTH, '40001');
    assert.deepEqual(page.posts.at(-1).body.if_unchanged, { [MONTH]: 'read-1' }, 'the sum it was typed over, not the cut');
    assert.deepEqual([page.line(MONTH), field.value], ['Changed on another device. This is the current value.', '100']);
    // Its own save is no other window's: typed on in the same field, a sum goes over the one just saved.
    page.server.answer = null;
    await page.type(MONTH, '200');
    await page.type(MONTH, '2000');
    assert.deepEqual(page.posts.slice(-2).map(({ body }) => body.if_unchanged), [{ [MONTH]: 'read-2' }, { [MONTH]: `${MONTH}@${page.posts.length - 1}` }]);
    // Taken back with Escape, the field shows what stands now, and the next sum goes over that.
    [page.stored[MONTH], tokens[MONTH]] = [300, 'read-3'];
    field.value = '20005';
    await page.card.fire('input', { target: field });
    await page.refresh();
    await page.card.fire('keydown', { target: field, key: 'Escape', preventDefault() {} });
    assert.equal(field.value, '300');
    await page.type(MONTH, '400');
    assert.deepEqual(page.posts.at(-1).body.if_unchanged, { [MONTH]: 'read-3' });
});

test('a month removed before the page has seen any state leaves none of the money read before it', async (t) => {
    const page = await monthPage(t, { month: monthFacts(RULES) });
    const state = page.routes.get('/api/state');
    page.routes.set('/api/state', response({}, 503));
    await page.poll();
    assert.deepEqual(page.lead(), NOBODY_KNOWS);
    page.routes.set('/api/cost-breakdown', response({ ...ALL_TIME, accounting: { ...ALL_TIME.accounting, settled_usd: 94801, remaining_known_usd: 0 } }));
    page.routes.set('/api/state', state);
    await page.press(page.act);
    assert.deepEqual(page.lead(), ['Total budget', '$94,801', 'of $94,800', 'Limit reached: new paid work is refused']);
});

test('a month removed elsewhere between the settings and the first state leaves neither its sum nor its act on the row', async (t) => {
    const page = await monthPage(t, { month: monthFacts(RULES) });
    assert.deepEqual([page.field(MONTH).value, page.act.hidden], ['40000', false]);
    [page.stored[MONTH], page.server.month] = ['unlimited', monthFacts()];
    await page.poll();
    assert.deepEqual([page.lead(), page.field(MONTH).value, page.act.hidden], [TODAY, '', true]);
});

test('settings that name another sum than the last state leave no amount until a state confirms one, asked for once', async (t) => {
    const page = await monthPage(t, { month: monthFacts(RULES) });
    await page.poll();
    const state = page.routes.get('/api/state');
    page.routes.set('/api/state', response({}, 503));
    await page.poll();
    assert.equal(page.lead()[3], '$12,200 left', 'a failed read alone keeps the last word');
    page.stored[MONTH] = 100;
    await page.refresh();
    assert.deepEqual([page.lead(), page.when(), page.field(MONTH).value], [NOBODY_KNOWS, null, '100']);
    page.server.month = monthFacts({ ...RULES, limit_usd: 100, left_usd: 0, lasts_until: null });
    page.routes.set('/api/state', state);
    await page.poll();
    assert.deepEqual(page.lead().slice(0, 3), ['This month', '$27,800', 'of $100']);
    // The limit in force may stay another than the saved one (a run's own cap): the state is the word, and nothing goes round.
    const capped = await monthPage(t, { stored: 40000, month: monthFacts() });
    await capped.poll();
    await capped.poll();
    assert.deepEqual(capped.lead(), TODAY);
    const calls = capped.calls.length;
    await capped.poll();
    assert.deepEqual(capped.calls.slice(calls), ['/api/state']);
});

test('a decimal comma is a sum\'s point in every dollar row; a thousands comma is not read', async (t) => {
    const page = await monthPage(t);
    for (const [key, typed, sum] of [[MONTH, '25,50', 25.5], [MONTH, '30,5', 30.5], [TOTAL, '95,25', 95.25], ['OUROBOROS_CONSCIOUSNESS_DAILY_USD', '7,5', 7.5]]) {
        await page.type(key, typed);
        assert.equal(page.posts.at(-1).body[key], sum, typed);
    }
    const sent = page.posts.length;
    for (const typed of ['1,000', '1,2,3', ',']) {
        await page.type(MONTH, typed);
        assert.deepEqual([page.posts.length, page.line(MONTH)], [sent, 'Not saved. Enter a number, 0.01 or more.'], typed);
    }
});

test('a reached month counts the work that goes on by itself, and says it of a held wake among them', async (t) => {
    const out = { limit_usd: 40000, spent_usd: 40000, left_usd: 0 };
    const page = await monthPage(t, { month: monthFacts({ ...out, waiting: 7 }) });
    const held = (hold) => page.routes.set('/api/consciousness', response({ enabled: true, status: 'wake_paused', spent_24h_usd: 1, daily_usd: 20,
        live_wake_task_id: 'wake-1', live_wake_held: true, live_wake_hold: { cause: 'total_budget', ceiling_usd: null, ...hold } }));
    held({ returns_on: '2026-12-31T21:00:00+00:00' });
    await page.poll();
    page.handle.showLevel('breakdown');
    await page.refresh();
    assert.equal(page.when(), 'Starts over on January 1 (Europe/Moscow). 7 stopped tasks go on by themselves then, or as soon as you raise the limit above what is spent.');
    assert.match(page.text('#cost-total-state'), /It goes on by itself when the month starts over, or as soon as you raise the limit above what is spent\./);
    assert.doesNotMatch(page.text('#cost-total-state'), /does not resume/);
    // An older server says neither: no count, and a held wake waits for a person.
    page.server.month = monthFacts(out);
    held({});
    await page.poll();
    await page.refresh();
    assert.equal(page.when(), 'Starts over on January 1 (Europe/Moscow).');
    assert.match(page.text('#cost-total-state'), /Raising the limit alone does not resume it/);
});

test('while the days are counted the row says so and takes no sum', async (t) => {
    const counting = { counting: true, spent_usd: null, unpriced: null, since: '' };
    const page = await monthPage(t, { month: monthFacts(counting) });
    await page.poll();
    assert.deepEqual([page.meta(MONTH), page.field(MONTH).disabled, page.field(TOTAL).disabled], ['Counting this month…', true, false]);
    assert.deepEqual(page.lead(), TODAY);
    page.server.month = monthFacts();
    await page.poll();
    assert.deepEqual([page.meta(MONTH), page.field(MONTH).disabled], ['$27,800 spent since December 1', false]);
});

test('an older server sends no month and knows no such setting: the page is today\'s, without the row', async (t) => {
    const page = await monthPage(t, { month: null, knows: false });
    await page.poll();
    assert.equal(page.row.hidden, true);
    assert.deepEqual([page.lead(), page.when(), page.fold(), page.meta(TOTAL)], [TODAY, null, ['Details', 'Final'], rowById(TOTAL).meta]);
});
