// The Dashboard tabs' own settings (dashboard.js mountTabSettings): rows of settings_rows.js that save themselves, drawn
// once outside every region a tab repaints, in the cards the approved picture gives them; the way back to Settings
// (the page layer); Costs' subscriptions from the passive quota read. The fake server below answers as the server does:
// the receipt (`changes`), `_meta.effects`, a token per key, a refused `if_unchanged` and `unset`.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { STATUS_READ_LIFETIME_MS, accountRows } from '../modules/claudexor_status_store.js';
import { normalizeConsciousness } from '../modules/consciousness_api.js';
import { AUTONOMY_LEVELS } from '../modules/consciousness_autonomy.js';
import { cardWords, initConsciousnessDashboard, waitWords } from '../modules/consciousness_dashboard.js';
import { allowancePresentation, costDashboardPresentation, initCosts } from '../modules/costs.js';
import { subscriptionDoors } from '../modules/costs_subscriptions.js';
import { focusSettingRow, initDashboard, mountTabSettings } from '../modules/dashboard.js';
import { hostLivePage, mountLivePage, settingsShows } from '../modules/live_pages.js';
import { SAFETY_LEVELS } from '../modules/consciousness_words.js';
import { CODE_PREFIX, applyPayload, setMissTransport } from '../modules/i18n.js';
import { campaignView, initEvolution, whenMode, whenName, whenWords } from '../modules/evolution.js';
import { CODECS, GUARDED_WRITERS, HIDDEN_WHEN, bindSettingRows, commitSetting, forgetSettingRows, outcomeLine, readSettings, settingsReadMessage, settingsRow,
    settingsSnapshot } from '../modules/settings_controls.js';
import { quotaSummary } from '../modules/harness_accounts.js';
import { spendGapsWords } from '../modules/route_editor_primitives.js';
import { quotaBars } from '../modules/settings_accounts.js';
import { ROWS, rowById, rowsOf } from '../modules/settings_rows.js';
import { initStorage } from '../modules/storage.js';
import { initUpdateStatus } from '../modules/update_status.js';
import { initUpdates, updateReadingForDashboard, updateVerdict } from '../modules/updates.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 8) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };
const source = (name) => readFileSync(new URL(`../modules/${name}`, import.meta.url), 'utf8');
const FIXTURE = JSON.parse(readFileSync(new URL('./fixtures/consciousness_contract.json', import.meta.url), 'utf8'));
const shown = (window, tab) => window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab } }));
const rowNode = (root, id) => root.querySelectorAll('[data-setting-row]').find((node) => node.dataset.settingRow === id);
const result = (root, id) => rowNode(root, id).querySelector('[data-setting-result]').textContent;

// When a key's change applies, as GET /api/settings `_meta.effects` says it (settings_scales.setting_effect).
const EFFECTS = { OUROBOROS_BG_WAKEUP_MIN: 'next_wake', OUROBOROS_BG_WAKEUP_MAX: 'next_wake', OUROBOROS_CONSCIOUSNESS_MAX_TASKS: 'next_wake' };

/** /api/settings over `stored`, answering as the server does: a read gives the values with `_meta.effects` and a token
 *  per key; a save stores its body and answers the receipt (`changes`: old, new and the installed value's token). A
 *  save that carries `if_unchanged` is refused whole with 409 when a token is no longer the key's, and writes nothing;
 *  `unset` removes its keys. */
function settingsServer(t, values = {}) {
    forgetSettingRows();
    const env = setup(t);
    const stored = { ...values };
    const posts = [];
    const tokens = Object.fromEntries(Object.keys(stored).map((key) => [key, `${key}@0`]));
    let version = 0;
    env.routes.set('/api/settings', (_url, init = {}) => {
        if (init.method !== 'POST') return response({ ...stored, _meta: { effects: EFFECTS, tokens: { ...tokens } } });
        const { if_unchanged: expected = {}, unset = [], ...body } = JSON.parse(init.body);
        posts.push(JSON.parse(init.body));
        const stale = Object.keys(expected).find((key) => tokens[key] !== expected[key]);
        if (stale) return response({ error: `${stale} changed since it was read.`, saved: false, code: 'settings_changed_elsewhere' }, 409);
        const changes = {};
        for (const key of [...Object.keys(body), ...unset]) {
            tokens[key] = `${key}@${version += 1}`;
            changes[key] = { old: stored[key], new: body[key], token: tokens[key], ...(key in stored ? {} : { old_absent: true }) };
            if (unset.includes(key)) delete stored[key]; else stored[key] = body[key];
        }
        return response({ status: 'saved', changes });
    });
    return { ...env, stored, posts, tokens };
}

const MOVED = {
    'consciousness': ['OUROBOROS_CONSCIOUSNESS_AUTONOMY', 'OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX',
        'OUROBOROS_CONSCIOUSNESS_MAX_TASKS', 'OUROBOROS_PRESENCE_MAX_ACTIVE'],
    'evolution': ['OUROBOROS_POST_TASK_EVOLUTION', 'OUROBOROS_POST_TASK_EVOLUTION_CADENCE',
        'OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD', 'OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE'],
    'updates': ['OUROBOROS_UPDATE_CHANNEL'],
    'storage': ['OUROBOROS_GC_RETENTION_DAYS'],
};

test('each moved key is written by exactly one row, on its own tab; the doors write none and are found elsewhere', () => {
    for (const [page, keys] of Object.entries(MOVED)) {
        for (const key of keys) assert.deepEqual(ROWS.filter((row) => row.keys.includes(key)).map((row) => row.page), [page], key);
        assert.deepEqual(rowsOf(page).flatMap((row) => row.keys).sort(), [...keys].sort(), `${page} writes nothing else`);
    }
    assert.deepEqual(rowById('OUROBOROS_BG_WAKEUP').keys, ['OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX'], 'the wake range is one row');
    assert.deepEqual(rowsOf('consciousness').map((row) => row.id), ['OUROBOROS_CONSCIOUSNESS_AUTONOMY', 'OUROBOROS_BG_WAKEUP',
        'OUROBOROS_CONSCIOUSNESS_MAX_TASKS', 'consciousness-allowance', 'OUROBOROS_PRESENCE_MAX_ACTIVE', 'consciousness-model', 'consciousness-safety',
        'consciousness-places', 'consciousness-evolution']);
    assert.deepEqual(rowsOf('consciousness', { fold: true }).map((row) => row.id), ['OUROBOROS_PRESENCE_MAX_ACTIVE']);
    for (const id of ['consciousness-allowance', 'consciousness-model', 'consciousness-safety', 'consciousness-places', 'consciousness-evolution']) {
        const door = rowById(id);
        assert.deepEqual([door.control.kind, door.keys, door.aliases], ['door', [], []], `${id}: search finds its setting in its own home`);
    }
    // The strip is the levels' one list, and the row says the chosen level in that list's own sentence.
    const autonomy = rowById('OUROBOROS_CONSCIOUSNESS_AUTONOMY');
    assert.deepEqual(autonomy.control.options, AUTONOMY_LEVELS.map(({ value, label }) => ({ value, label })));
    for (const level of AUTONOMY_LEVELS) {
        assert.equal(cardWords({ OUROBOROS_CONSCIOUSNESS_AUTONOMY: level.value }).OUROBOROS_CONSCIOUSNESS_AUTONOMY.caption, level.note);
    }
    assert.equal(cardWords({ OUROBOROS_CONSCIOUSNESS_AUTONOMY: 'nonsense' }).OUROBOROS_CONSCIOUSNESS_AUTONOMY.caption, '', 'an unknown level says nothing');
    // No row of these tabs hides a fact behind a per-row More: the picture has one line under a name.
    for (const page of Object.keys(MOVED)) assert.deepEqual(rowsOf(page).filter((row) => row.more).map((row) => row.id), [], page);
    const channel = rowById('OUROBOROS_UPDATE_CHANNEL');
    assert.equal(channel.hiddenWhen, 'managedDeployment', 'a managed deployment leaves the channel out');
    assert.deepEqual(channel.control.options.map((option) => [option.value, option.label, Boolean(option.note)]),
        [['stable', 'Stable', true], ['qa', 'QA', true], ['development', 'Development', true]], 'each choice carries its sentence');
});

test('the evolution choice is one row over two keys: one body carries both, and they read back as the choice', async (t) => {
    const server = settingsServer(t, { OUROBOROS_POST_TASK_EVOLUTION: 'false', OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'llm' });
    const row = rowById('OUROBOROS_POST_TASK_EVOLUTION');
    assert.deepEqual(row.keys, ['OUROBOROS_POST_TASK_EVOLUTION', 'OUROBOROS_POST_TASK_EVOLUTION_CADENCE']);
    assert.deepEqual(CODECS.evolutionWhen.read(await readSettings(), row), [false, 'llm']);
    const saved = await commitSetting(row, [true, 'every_n:5']);
    assert.deepEqual(server.posts, [{ OUROBOROS_POST_TASK_EVOLUTION: true, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'every_n:5' }]);
    assert.equal(outcomeLine(row, saved).text, 'Saved · applies to new tasks · was Never', 'it names the choice it replaced');
    assert.deepEqual(CODECS.evolutionWhen.read(await readSettings(), row), [true, 'every_n:5']);
    assert.equal(outcomeLine(row, await commitSetting(row, [false, 'llm'])).text, 'Saved · applies to new tasks · was Every 5 tasks');
    assert.deepEqual(server.posts.at(-1), { OUROBOROS_POST_TASK_EVOLUTION: false, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'llm' });
    // The server's reading of what it stores: words for on, a cadence in any case, a malformed one as "after each task".
    const read = (on, cadence) => CODECS.evolutionWhen.read({ OUROBOROS_POST_TASK_EVOLUTION: on, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: cadence }, row);
    assert.deepEqual(read('True', ' EVERY_N:3 '), [true, 'every_n:3']);
    assert.deepEqual(read(true, 'every_n:0'), [true, 'llm']);
    assert.deepEqual(read('0', 'off'), [false, 'off']);
    assert.equal(CODECS.evolutionWhen.read(null, row), undefined, 'nothing read is not Off');
    assert.deepEqual([[true, 'llm'], [true, 'every_n:3'], [true, 'off'], [false, 'every_n:3']].map(whenMode), ['llm', 'every_n', 'off', 'off']);
    // A count that is no whole number above 0 is refused here and never sent.
    for (const bad of ['every_n:0', 'every_n:', 'every_n:2.5', 'every_n:abc', 'every_n:-1']) {
        const refused = await commitSetting(row, [true, bad]);
        assert.equal(outcomeLine(row, refused).text, 'Not saved. Enter a whole number of tasks, 1 or more.', bad);
    }
    assert.equal(server.posts.length, 2);
    // The row says its choice in its own sentence: "every N" is when it asks itself, never a promise of a cycle.
    const said = (on, cadence) => whenWords({ OUROBOROS_POST_TASK_EVOLUTION: on, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: cadence }).OUROBOROS_POST_TASK_EVOLUTION.caption;
    assert.deepEqual([said(false, 'every_n:3'), said(true, 'llm'), said(true, 'every_n:3'), said(true, 'every_n:1')], [
        'It starts no cycle by itself.',
        'After each task it decides whether one improvement is worth a cycle.',
        'After every 3 tasks, chats included, it decides whether one improvement is worth a cycle.',
        'After every task, chats included, it decides whether one improvement is worth a cycle.']);
    assert.equal(whenWords(null).OUROBOROS_POST_TASK_EVOLUTION.caption, '', 'nothing read says nothing');
});

test('the wake range is one row of two numbers; a first number above the second is refused before anything is sent', async (t) => {
    const server = settingsServer(t, { OUROBOROS_BG_WAKEUP_MIN: 300, OUROBOROS_BG_WAKEUP_MAX: 7200 });
    const row = rowById('OUROBOROS_BG_WAKEUP');
    await readSettings();
    const refused = await commitSetting(row, [7200, 300]);
    assert.equal(outcomeLine(row, refused).text, 'Not saved. The shortest wait is above the longest.');
    assert.equal(server.posts.length, 0);
    const saved = await commitSetting(row, [600, 3600]);
    assert.deepEqual(server.posts, [{ OUROBOROS_BG_WAKEUP_MIN: 600, OUROBOROS_BG_WAKEUP_MAX: 3600 }], 'both numbers in one body');
    assert.equal(outcomeLine(row, saved).text, 'Saved · applies from the next wake · was 5 to 120 min');
    await commitSetting(row, [900, 900]);
    assert.deepEqual(server.posts.at(-1), { OUROBOROS_BG_WAKEUP_MIN: 900, OUROBOROS_BG_WAKEUP_MAX: 900 }, 'one fixed wait is a range too');
    // The caption says the seconds in minutes or hours; the doors say their values.
    assert.deepEqual([60, 300, 90, 3600, 5400, 86400, 0, '', 'x'].map(waitWords),
        ['1 minute', '5 minutes', '1.5 minutes', '1 hour', '1.5 hours', '24 hours', '', '', '']);
    const words = (settings) => Object.fromEntries(Object.entries(cardWords(settings)).map(([id, said]) => [id, said.caption ?? said.value]));
    assert.deepEqual(words({ OUROBOROS_CONSCIOUSNESS_AUTONOMY: 'act', OUROBOROS_BG_WAKEUP_MIN: 300, OUROBOROS_BG_WAKEUP_MAX: 7200,
        OUROBOROS_CONSCIOUSNESS_DAILY_USD: 20, OUROBOROS_MODEL_CONSCIOUSNESS: '', OUROBOROS_CONSCIOUSNESS_SAFETY_MODE: 'light',
        OUROBOROS_POST_TASK_EVOLUTION: 'true', OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'every_n:3' }), {
        OUROBOROS_CONSCIOUSNESS_AUTONOMY: AUTONOMY_LEVELS[1].note, OUROBOROS_BG_WAKEUP: 'It picks a moment between 5 minutes and 2 hours.',
        'consciousness-allowance': '$20', 'consciousness-model': '',
        'consciousness-safety': SAFETY_LEVELS.find((level) => level.value === 'light').label, 'consciousness-evolution': 'Every 3 tasks' });
    assert.equal(cardWords({ OUROBOROS_BG_WAKEUP_MIN: 900, OUROBOROS_BG_WAKEUP_MAX: '' }).OUROBOROS_BG_WAKEUP.caption, 'It picks a moment at least 15 minutes ahead.');
    assert.equal(cardWords({ OUROBOROS_BG_WAKEUP_MIN: 900 }).OUROBOROS_BG_WAKEUP.caption, '', 'a document without the key says nothing of it');
    assert.deepEqual(words({ OUROBOROS_BG_WAKEUP_MIN: 900, OUROBOROS_BG_WAKEUP_MAX: 900, OUROBOROS_CONSCIOUSNESS_DAILY_USD: '12.5',
        OUROBOROS_MODEL_CONSCIOUSNESS: 'anthropic::claude-test', OUROBOROS_CONSCIOUSNESS_SAFETY_MODE: 'off',
        OUROBOROS_POST_TASK_EVOLUTION: false, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'every_n:3' }), {
        OUROBOROS_CONSCIOUSNESS_AUTONOMY: '', OUROBOROS_BG_WAKEUP: 'It wakes every 15 minutes.',
        'consciousness-allowance': '$12.50', 'consciousness-model': '', 'consciousness-safety': 'Off', 'consciousness-evolution': 'Never' });
    assert.deepEqual(words({}), { OUROBOROS_CONSCIOUSNESS_AUTONOMY: '', OUROBOROS_BG_WAKEUP: '', 'consciousness-allowance': '',
        'consciousness-model': '', 'consciousness-safety': '', 'consciousness-evolution': '' },
    'a value that was not read is not said: no "$0", no level and no "Off" the document did not carry');
    // The model door says the route the next wake takes, as the consciousness read publishes it and Costs words it:
    // the slot's text alone does not say its lane (its box checked under a cloud Main is the local runtime).
    const model = (route, settings = {}) => cardWords(settings, route)['consciousness-model'].value;
    assert.equal(model({ value: 'claudexor::codex=gpt-6-astra', layer: 'main', local: false }), 'gpt-6-astra (Main model)');
    assert.equal(model({ value: 'anthropic::claude-test', layer: 'consciousness', local: false }), 'claude-test');
    assert.equal(model({ value: 'openai/gpt-6', layer: 'consciousness', local: true }, { OUROBOROS_MODEL_CONSCIOUSNESS: '' }), 'Local model');
    assert.equal(model(null, { OUROBOROS_MODEL_CONSCIOUSNESS: 'anthropic::claude-test' }), '', 'a route that was not read is not guessed from the slot');
    // The Safety door speaks the scale's one list, whatever its words are, and the evolution door the choice's own names.
    for (const level of SAFETY_LEVELS) assert.equal(cardWords({ OUROBOROS_CONSCIOUSNESS_SAFETY_MODE: level.value })['consciousness-safety'].value, level.label);
    assert.deepEqual([[true, 'llm'], ['1', 'every_n:1'], [true, 'every_n:12'], ['false', 'llm']].map(whenName),
        ['After each task', 'Every task', 'Every 12 tasks', 'Never']);
    // The frequency is named Never on its strip, in Undo and on Consciousness' row; the campaign's own status stays Off
    // (owner 27.11.2026): one word no longer names both.
    assert.deepEqual(rowById('OUROBOROS_POST_TASK_EVOLUTION').control.options.map((option) => option.label), ['Never', 'After each task', 'Every N tasks']);
    assert.equal(campaignView({ evolution_state: { status: 'disabled', enabled: false } }).chip.text, 'Off');
});

test('Consciousness: its cards are drawn once beside the summary; a refresh leaves them and a typed field alone', async (t) => {
    const server = settingsServer(t, { OUROBOROS_CONSCIOUSNESS_AUTONOMY: 'act', OUROBOROS_BG_WAKEUP_MIN: 300, OUROBOROS_BG_WAKEUP_MAX: 7200,
        OUROBOROS_CONSCIOUSNESS_MAX_TASKS: 2, OUROBOROS_PRESENCE_MAX_ACTIVE: 3, OUROBOROS_CONSCIOUSNESS_DAILY_USD: 20, OUROBOROS_MODEL_CONSCIOUSNESS: '',
        OUROBOROS_CONSCIOUSNESS_SAFETY_MODE: 'full', OUROBOROS_POST_TASK_EVOLUTION: 'true', OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'llm' });
    const opened = [];
    const controller = initConsciousnessDashboard({
        mount: server.mount, state: { activePage: 'dashboard', dashboardActiveSubtab: 'consciousness' },
        read: async () => ({ ...normalizeConsciousness({ ...FIXTURE.consciousness,
            model_route: { value: 'openai/gpt-6', layer: 'consciousness', local: true } }), recentWakes: [] }),
        readPlacesFn: async () => ({ places: [] }),
        openSettings: (path, options) => { opened.push(['settings', path, options]); },
        openDashboardTab: (tab, options) => { opened.push(['tab', tab, options]); },
    });
    await controller.refresh();
    await settle();
    const card = server.mount.querySelector('[data-cx-settings]');
    assert.equal(server.mount.querySelector('[data-cx-summary]').querySelector('[data-setting-row]'), null);
    // Two cards as the picture draws them: what it does on its own (with its fold), then the doors around it.
    const sections = card.querySelectorAll('section');
    const ids = (node) => node.querySelectorAll('[data-setting-row]').map((row) => row.dataset.settingRow);
    assert.deepEqual(sections.map((section) => [section.getAttribute('aria-label'), section.querySelector('.dashboard-card-title').textContent]),
        [['On its own', 'On its own'], ['Around it', 'Around it']]);
    assert.deepEqual(sections.map(ids), [['OUROBOROS_CONSCIOUSNESS_AUTONOMY', 'OUROBOROS_BG_WAKEUP', 'OUROBOROS_CONSCIOUSNESS_MAX_TASKS',
        'consciousness-allowance', 'OUROBOROS_PRESENCE_MAX_ACTIVE'],
    ['consciousness-model', 'consciousness-safety', 'consciousness-places', 'consciousness-evolution']], 'the doors in the picture\'s order');
    assert.deepEqual(ids(card).sort(), rowsOf('consciousness').map((row) => row.id).sort(), 'every row of the tab is drawn once');
    const fold = card.querySelector('[data-settings-fold]');
    assert.equal(fold.querySelector('summary').textContent, 'More: conversations at once');
    assert.deepEqual(ids(fold), ['OUROBOROS_PRESENCE_MAX_ACTIVE']);
    const autonomy = rowNode(card, 'OUROBOROS_CONSCIOUSNESS_AUTONOMY');
    assert.deepEqual(autonomy.querySelectorAll('[data-setting-value]').map((button) => button.textContent), ['Advises', 'Acts', 'Changes itself'],
        'what a row says of itself never overwrites a choice of its strip');
    assert.equal(autonomy.querySelector('.active').textContent, 'Acts');
    assert.equal(autonomy.querySelector('[data-row-caption]').textContent, AUTONOMY_LEVELS[1].note, 'the chosen level in its own sentence');
    assert.equal(autonomy.hasAttribute('data-no-meta'), false, 'drawn with no meta, its caption is its line (settings.css: two lines)');
    const range = rowNode(card, 'OUROBOROS_BG_WAKEUP');
    // Both bounds are whole minutes: the range reads and is typed in minutes (owner 27.11.2026).
    assert.deepEqual(range.querySelectorAll('[data-setting-control]').map((input) => input.value), ['5', '120']);
    assert.equal(range.querySelectorAll('.settings-row-unit').map((unit) => unit.textContent).join(' '), 'to min', '[5] to [120] min');
    assert.equal(range.querySelector('[data-row-caption]').textContent, 'It picks a moment between 5 minutes and 2 hours.');
    // One name for one limit: the door carries the name its row has on Costs (a rolling 24 hours), and the sum alone.
    assert.equal(rowNode(card, 'consciousness-allowance').querySelector('.ui-row-title').textContent, rowById('OUROBOROS_CONSCIOUSNESS_DAILY_USD').name);
    assert.equal(rowNode(card, 'consciousness-allowance').querySelector('[data-row-value]').textContent, '$20');
    assert.equal(rowNode(card, 'consciousness-model').querySelector('[data-row-value]').textContent, 'Local model',
        'an empty slot whose box is checked under a cloud Main: the published route, not the slot\'s text');
    assert.deepEqual(['consciousness-model', 'consciousness-safety'].map((id) => rowNode(card, id).querySelector('[data-row-value]').hasAttribute('data-i18n-authored')),
        [true, false], 'a model\'s name never reaches the translator; a level\'s name does');
    assert.equal(rowNode(card, 'consciousness-places').querySelector('[data-row-value]'), null, 'a door with nothing to say says nothing');
    assert.deepEqual(['consciousness-safety', 'consciousness-evolution'].map((id) => [rowNode(card, id).querySelector('.ui-row-title').textContent,
        rowNode(card, id).querySelector('[data-row-value]').textContent]),
    [['Safety checks', '+ Commands'], ['Improving itself', 'After each task']]);
    const safetyDoor = rowNode(card, 'consciousness-safety');
    const safetyMeta = safetyDoor.querySelector('.ui-row-meta');
    const safetyCaption = safetyMeta.querySelector('[data-row-caption]');
    assert.equal(safetyCaption.textContent, 'Checks selected commands and edits. It does not inspect files a command loads or restrict program access.');
    assert.equal(safetyDoor.hasAttribute('data-no-meta'), false, 'the caption is shown');
    for (const [stored, value] of [['light', 'Outgoing'], ['off', 'Off'], ['unrecognized', ''], [undefined, ''], ['full', '+ Commands']]) {
        if (stored === undefined) delete server.stored.OUROBOROS_CONSCIOUSNESS_SAFETY_MODE;
        else server.stored.OUROBOROS_CONSCIOUSNESS_SAFETY_MODE = stored;
        server.window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings' } }));
        await settle();
        assert.equal(rowNode(card, 'consciousness-safety'), safetyDoor, 'the same door survives a settings read');
        assert.equal(safetyMeta.querySelector('[data-row-caption]'), safetyCaption);
        assert.equal(safetyDoor.querySelector('[data-row-value]').textContent, value);
        assert.equal(safetyCaption.textContent, stored === 'full' ? 'Checks selected commands and edits. It does not inspect files a command loads or restrict program access.' : '');
        assert.equal(safetyDoor.hasAttribute('data-no-meta'), stored !== 'full');
    }
    // The summary's refresh (every 20 s) and a save elsewhere repaint around the card: its nodes and a typed draft stay.
    const tasks = rowNode(card, 'OUROBOROS_CONSCIOUSNESS_MAX_TASKS').querySelector('[data-setting-control]');
    tasks.focus();
    tasks.value = '4';
    await card.fire('input', { target: tasks });
    server.stored.OUROBOROS_CONSCIOUSNESS_MAX_TASKS = 5;
    await controller.refresh();
    server.window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings' } }));
    await settle();
    assert.equal(rowNode(card, 'OUROBOROS_CONSCIOUSNESS_MAX_TASKS').querySelector('[data-setting-control]'), tasks, 'the same field');
    assert.equal(tasks.value, '4', 'the draft stays through the refresh');
    // Leaving the field saves it and the row says what happened.
    await card.fire('change', { target: tasks });
    await settle();
    assert.deepEqual(server.posts, [{ OUROBOROS_CONSCIOUSNESS_MAX_TASKS: 4 }]);
    assert.equal(result(card, 'OUROBOROS_CONSCIOUSNESS_MAX_TASKS'), 'Saved · applies from the next wake · was 5 · Undo');
    // A range upside down is refused in its row; nothing is sent.
    const [shortest, longest] = range.querySelectorAll('[data-setting-control]');
    const type = async (field, value) => {
        field.value = value;
        await card.fire('input', { target: field });
        await card.fire('change', { target: field });
        await settle();
    };
    await type(longest, '3');
    assert.equal(result(card, 'OUROBOROS_BG_WAKEUP'), 'Not saved. The shortest wait is above the longest.');
    assert.equal(server.posts.length, 1);
    // A saved range says itself anew in minutes or hours.
    await type(longest, '10');
    await type(shortest, '10');
    assert.equal(range.querySelector('[data-row-caption]').textContent, 'It wakes every 10 minutes.');
    // The allowance door opens its row in Costs; the model door its role in Models, which leads back here; the places
    // door opens Circles.
    let circles = 0;
    const onCircles = () => { circles += 1; };
    server.window.addEventListener('ouro:open-circles', onCircles);
    await card.fire('click', { target: rowNode(card, 'consciousness-allowance') });
    await card.fire('click', { target: rowNode(card, 'consciousness-model') });
    await card.fire('click', { target: rowNode(card, 'consciousness-places') });
    server.window.removeEventListener('ouro:open-circles', onCircles);
    assert.deepEqual(opened.slice(0, 1), [['tab', 'costs', { row: 'OUROBOROS_CONSCIOUSNESS_DAILY_USD' }]]);
    assert.deepEqual(opened[1], ['settings', 'models/role/consciousness', undefined]);
    assert.deepEqual([opened.length, circles], [2, 1], 'the places door leaves through Circles alone');
    await card.fire('click', { target: rowNode(card, 'consciousness-safety') });
    await card.fire('click', { target: rowNode(card, 'consciousness-evolution') });
    assert.deepEqual(opened[2], ['settings', 'permissions', { row: 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE' }]);
    assert.deepEqual(opened[3], ['tab', 'evolution', { row: 'OUROBOROS_POST_TASK_EVOLUTION' }]);
    controller.destroy();
});

// The wake range in minutes (owner 27.11.2026): while both bounds are whole minutes the fields read and are typed in
// minutes, else in seconds as stored; seconds stay what is sent, what a receipt says and what Undo puts back.
test('the wake range reads in minutes while both bounds are whole minutes; seconds go out, come back and never change under a field in use', async (t) => {
    const [MIN, MAX] = ['OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX'];
    const range = rowById('OUROBOROS_BG_WAKEUP');
    const server = settingsServer(t, { [MIN]: 300, [MAX]: 3600 });
    const mount = async ([shortest, longest]) => {
        forgetSettingRows();
        Object.assign(server.stored, { [MIN]: shortest, [MAX]: longest });
        const host = new NodeStub();
        server.mount.appendChild(host);
        host.innerHTML = settingsRow(range);
        const rows = bindSettingRows(host);
        await readSettings();
        rows.paint();
        const node = rowNode(host, range.id);
        const fields = node.querySelectorAll('[data-setting-control]');
        const type = async (a, b) => {
            for (const [i, value] of [a, b].entries()) if (fields[i].value !== value) {
                fields[i].value = value;
                await host.fire('input', { target: fields[i] });
            }
            await host.fire('change', { target: fields[1] }); await settle();
        };
        return { host, rows, fields, type, seen: () => [...fields.map((input) => input.value), node.querySelector('[data-setting-unit]').textContent],
            names: () => fields.map((input) => input.getAttribute('aria-label')), line: () => result(host, range.id) };
    };
    const [inMinutes, inSeconds] = [['Shortest wait, in minutes', 'Longest wait, in minutes'], ['Shortest wait, in seconds', 'Longest wait, in seconds']];
    // Whole minutes, the shipped defaults among them, read in minutes; either bound that is not, the shortest or the
    // longest alone, keeps the pair in seconds.
    for (const [stored, seen] of [[[300, 3600], ['5', '60', 'min']], [[900, 14400], ['15', '240', 'min']], [[900, 900], ['15', '15', 'min']],
        [[301, 3600], ['301', '3600', 's']], [[90, 300], ['90', '300', 's']], [[300, 3601], ['300', '3601', 's']]]) {
        const view = await mount(stored);
        assert.deepEqual(view.seen(), seen, String(stored));
        assert.deepEqual(view.names(), seen[2] === 'min' ? inMinutes : inSeconds, 'a screen reader hears the unit too');
    }
    // Typed in minutes, seconds go out: a decimal reaches any second. A pair no longer in whole minutes reads in seconds
    // once saved, and "was" says the old pair as it read.
    let view = await mount([300, 7200]);
    await view.type('1.5', '120');
    assert.deepEqual(server.posts.at(-1), { [MIN]: 90, if_unchanged: { [MIN]: `${MIN}@0`, [MAX]: `${MAX}@0` } });
    assert.deepEqual([view.seen(), view.names()], [['90', '7200', 's'], inSeconds]);
    assert.equal(view.line(), 'Saved · applies from the next wake · was 5 to 120 min · Undo');
    // Undo puts back the exact seconds, on the tokens the save installed, and they read in minutes again.
    const installed = { [MIN]: server.tokens[MIN], [MAX]: server.tokens[MAX] };
    await view.host.fire('click', { target: rowNode(view.host, range.id).querySelector('[data-setting-undo]') });
    await settle();
    assert.deepEqual(server.posts.at(-1), { [MIN]: 300, if_unchanged: installed });
    assert.deepEqual([server.stored[MIN], server.stored[MAX]], [300, 7200]);
    assert.deepEqual(view.seen(), ['5', '120', 'min']);
    assert.equal(view.line(), 'Saved · applies from the next wake · was 90 to 7200 s · Undo');
    // A blank, a zero, a word or less than a minute is refused in the row in the unit it reads; nothing is sent. So is
    // a range upside down, and a number with more than one decimal separator.
    const sent = server.posts.length;
    for (const typed of [['', '120'], ['0', '120'], ['x', '120'], ['0.5', '120'], ['1,5.0', '120'], ['1,,5', '120'], ['1.5,0', '120']]) {
        await view.type(...typed);
        assert.equal(view.line(), 'Not saved. Enter a number, 1 or more.', typed.join(' to '));
    }
    await view.type('120', '5');
    assert.equal(view.line(), 'Not saved. The shortest wait is above the longest.');
    assert.equal(server.posts.length, sent);
    // A decimal comma, as a phone's decimal key types it in many languages, reads as the point in minutes.
    await view.type('1,5', '120');
    const patch = () => Object.fromEntries(Object.entries(server.posts.at(-1)).filter(([key]) => key !== 'if_unchanged'));
    assert.deepEqual(patch(), { [MIN]: 90 }, 'one and a half minutes, typed with a comma');
    // In seconds the seconds go out as typed, and the bound is said in seconds.
    view = await mount([301, 3600]);
    for (const typed of [['59', '3600'], ['90,5', '3600']]) {
        await view.type(...typed);
        assert.equal(view.line(), 'Not saved. Enter a number, 60 or more.', `${typed.join(' to ')}: seconds read as before`);
    }
    await view.type('301', '7200');
    assert.deepEqual(patch(), { [MAX]: 7200 });
    assert.equal(view.line(), 'Saved · applies from the next wake · was 301 to 3600 s · Undo');
    // No longest wait is the shipped default: an empty field that says so, in the unit of the shortest; it is typed by
    // emptying the field, never compared as a zero, and "was" says it in words. The shortest may not be emptied.
    view = await mount([900, '']);
    assert.deepEqual([view.seen(), view.fields.map((input) => input.getAttribute('placeholder'))], [['15', '', 'min'], [null, 'No limit']]);
    await view.type('30', '');
    assert.deepEqual(patch(), { [MIN]: 1800 }, 'the shortest wait alone, with no longest one to compare');
    await view.type('30', '240');
    assert.deepEqual(patch(), { [MAX]: 14400 });
    assert.equal(view.line(), 'Saved · applies from the next wake · was 30 min to no limit · Undo');
    await view.type('30', '');
    assert.deepEqual([patch(), view.line()], [{ [MAX]: '' }, 'Saved · applies from the next wake · was 30 to 240 min · Undo']);
    await view.type('', '');
    assert.equal(view.line(), 'Not saved. Enter a number, 1 or more.');
    // A decimal minute goes out as the whole second it names: 1.01 min is 60.6 s, so 61 s.
    view = await mount([300, 3600]);
    await view.type('1.01', '60');
    assert.deepEqual(patch(), { [MIN]: 61 }, 'rounded to a whole second');
    // Undo from a pair that was not whole minutes puts its exact seconds back, on the tokens the save installed, and the
    // pair reads in seconds again.
    view = await mount([300, 3601]);
    await view.type('300', '3600');
    assert.deepEqual([patch(), view.seen(), view.names()], [{ [MAX]: 3600 }, ['5', '60', 'min'], inMinutes]);
    assert.equal(view.line(), 'Saved · applies from the next wake · was 300 to 3601 s · Undo');
    const fromSave = { [MIN]: server.tokens[MIN], [MAX]: server.tokens[MAX] };
    await view.host.fire('click', { target: rowNode(view.host, range.id).querySelector('[data-setting-undo]') });
    await settle();
    assert.deepEqual(server.posts.at(-1), { [MAX]: 3601, if_unchanged: fromSave }, 'the exact old seconds, on the installed tokens');
    assert.deepEqual([view.seen(), view.names()], [['300', '3601', 's'], inSeconds]);
    assert.equal(view.line(), 'Saved · applies from the next wake · was 5 to 60 min · Undo');
    // The unit never changes under a field in use: from 90 to 300 s the shortest becomes 120 s (whole minutes now)
    // while the longest has the focus; a refresh keeps seconds, so the longest's 300 is never read as 300 minutes.
    view = await mount([90, 300]);
    view.fields[0].value = '120';
    await view.host.fire('input', { target: view.fields[0] });
    view.fields[1].focus();
    await view.host.fire('change', { target: view.fields[0] });
    await settle();
    assert.deepEqual(patch(), { [MIN]: 120 });
    view.rows.paint();
    assert.deepEqual(view.seen(), ['120', '300', 's'], 'the unit holds while a field of the range is in use');
    view.fields[1].value = '600';
    await view.host.fire('change', { target: view.fields[1] });
    await settle();
    assert.deepEqual(patch(), { [MAX]: 600 }, 'its 600 is seconds, as it read');
    // Moving between its two fields keeps the unit (while focus moves, the engine has no focused element)...
    globalThis.document.activeElement = null;
    await view.host.fire('focusout', { target: view.fields[1], relatedTarget: view.fields[0] });
    assert.deepEqual(view.seen(), ['120', '600', 's'], 'moving between the fields of the range keeps its unit');
    // ...and leaving them, to its Undo or anywhere, it reads in the unit its stored values call for.
    const undo = rowNode(view.host, range.id).querySelector('[data-setting-undo]');
    await view.host.fire('focusout', { target: view.fields[1], relatedTarget: undo });
    assert.deepEqual([view.seen(), view.names()], [['2', '10', 'min'], inMinutes]);
});

// Another language's overlay (i18n.js) translates the fields' names and the unit word where they stand; the row writes
// them only when its unit changes, so neither typing nor a repaint puts the English back (review of 02.12.2026). The
// browser module shows the same under the real overlay.
test('the wake range writes its fields\' names and its unit word only when its unit changes, so a translation stays', async (t) => {
    const [MIN, MAX] = ['OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX'];
    const range = rowById('OUROBOROS_BG_WAKEUP');
    const server = settingsServer(t, { [MIN]: 300, [MAX]: 7200 });
    const host = new NodeStub();
    server.mount.appendChild(host);
    host.innerHTML = settingsRow(range);
    const rows = bindSettingRows(host);
    await readSettings();
    rows.paint();
    const node = rowNode(host, range.id);
    const fields = node.querySelectorAll('[data-setting-control]');
    const word = node.querySelector('[data-setting-unit]');
    const RU = { min: 'мин', s: 'с', 'Shortest wait, in minutes': 'Самое короткое ожидание, в минутах',
        'Longest wait, in minutes': 'Самое долгое ожидание, в минутах', 'Shortest wait, in seconds': 'Самое короткое ожидание, в секундах',
        'Longest wait, in seconds': 'Самое долгое ожидание, в секундах' };
    const overlay = () => {  // as the overlay leaves them: translated in place
        fields.forEach((input) => input.setAttribute('aria-label', RU[input.getAttribute('aria-label')] ?? input.getAttribute('aria-label')));
        word.textContent = RU[word.textContent] ?? word.textContent;
    };
    const words = () => [...fields.map((input) => input.getAttribute('aria-label')), word.textContent];
    overlay();
    // Every name and word written from here on.
    const writes = [];
    fields.forEach((input) => {
        const set = input.setAttribute.bind(input);
        input.setAttribute = (key, value) => { if (key === 'aria-label') writes.push(value); return set(key, value); };
    });
    let proto = word;
    while (proto && !Object.getOwnPropertyDescriptor(proto, 'textContent')) proto = Object.getPrototypeOf(proto);
    const text = Object.getOwnPropertyDescriptor(proto, 'textContent');
    Object.defineProperty(word, 'textContent', { configurable: true, get() { return text.get.call(this); }, set(value) { writes.push(value); text.set.call(this, value); } });
    // Typing, a read and a repaint with the unit unchanged write nothing.
    for (const typed of ['1', '10', '105']) {
        fields[0].value = typed;
        await host.fire('input', { target: fields[0] });
    }
    await readSettings();
    rows.paint();
    assert.deepEqual(writes, [], 'typing and a repaint write no name and no word');
    assert.deepEqual(words(), ['Самое короткое ожидание, в минутах', 'Самое долгое ожидание, в минутах', 'мин']);
    // A change of unit writes each once, in English, for the overlay to translate; then nothing again.
    fields[0].value = '1.5';
    await host.fire('change', { target: fields[0] });
    await settle();
    assert.deepEqual(server.posts.at(-1), { [MIN]: 90, if_unchanged: { [MIN]: `${MIN}@0`, [MAX]: `${MAX}@0` } });
    assert.deepEqual(writes.splice(0).sort(), ['Longest wait, in seconds', 'Shortest wait, in seconds', 's'], 'a unit change writes once');
    overlay();
    writes.splice(0);
    rows.paint();
    assert.deepEqual([writes, words()], [[], ['Самое короткое ожидание, в секундах', 'Самое долгое ожидание, в секундах', 'с']]);
    rows.dispose();
});

test('Undo on the wake range and the evolution choice sends the old values back with their tokens; a stale token writes nothing', async (t) => {
    const [MIN, MAX, ON, CADENCE] = ['OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX', 'OUROBOROS_POST_TASK_EVOLUTION', 'OUROBOROS_POST_TASK_EVOLUTION_CADENCE'];
    const server = settingsServer(t, { [MIN]: 300, [MAX]: 7200, [ON]: 'false', [CADENCE]: 'every_n:4' });
    // Both writers hand the precondition and the unset keys to the generic write, so they are in the guarded set.
    assert.deepEqual(['wakeRange', 'evolutionWhen'].map((name) => GUARDED_WRITERS.has(name)), [true, true]);
    const host = new NodeStub();
    server.mount.appendChild(host);
    const [range, when] = [rowById('OUROBOROS_BG_WAKEUP'), rowById('OUROBOROS_POST_TASK_EVOLUTION')];
    host.innerHTML = settingsRow(range) + settingsRow(when);
    const rows = bindSettingRows(host);
    await readSettings();
    rows.paint();
    const undo = (id) => rowNode(host, id).querySelector('[data-setting-undo]');
    const press = async (id) => { await host.fire('click', { target: undo(id) }); await settle(); };
    // The range: both old numbers go back in one body, each key under the token its own save installed.
    const [shortest, longest] = rowNode(host, range.id).querySelectorAll('[data-setting-control]');
    const type = async (a, b) => {
        shortest.value = a;
        await host.fire('input', { target: shortest });
        longest.value = b;
        await host.fire('input', { target: longest });
        await host.fire('change', { target: longest }); await settle();
    };
    await type('10', '60');
    assert.deepEqual(server.posts.at(-1), { [MIN]: 600, [MAX]: 3600, if_unchanged: { [MIN]: `${MIN}@0`, [MAX]: `${MAX}@0` } },
        'both edited bounds in seconds, each protected');
    assert.equal(result(host, range.id), 'Saved · applies from the next wake · was 5 to 120 min · Undo');
    const installed = { [MIN]: server.tokens[MIN], [MAX]: server.tokens[MAX] };
    await press(range.id);
    assert.deepEqual(server.posts.at(-1), { [MIN]: 300, [MAX]: 7200, if_unchanged: installed });
    assert.deepEqual([server.stored[MIN], server.stored[MAX]], [300, 7200]);
    assert.deepEqual([shortest.value, longest.value], ['5', '120'], 'the fields show what Undo put back');
    // A stale token: another device changed the shortest wait meanwhile. Undo is refused whole and writes nothing.
    await type('15', '30');
    Object.assign(server.stored, { [MIN]: 1200 });
    Object.assign(server.tokens, { [MIN]: 'elsewhere' });
    const before = server.posts.length;
    await press(range.id);
    assert.deepEqual([server.posts.length, Object.keys(server.posts.at(-1).if_unchanged)], [before + 1, [MIN, MAX]]);
    assert.deepEqual([server.stored[MIN], server.stored[MAX]], [1200, 1800], 'neither number was written');
    assert.equal(result(host, range.id), 'Changed on another device. This is the current value.');
    assert.equal(undo(range.id), null, 'no Undo is offered over a value this page did not install');
    // The evolution choice: "was" names the old choice, and Undo sends the stored pair itself back, the word 'false' as off.
    await commitSetting(when, [true, 'llm']);
    await settle();
    assert.equal(result(host, when.id), 'Saved · applies to new tasks · was Never · Undo');
    const pair = { [ON]: server.tokens[ON], [CADENCE]: server.tokens[CADENCE] };
    await press(when.id);
    assert.deepEqual(server.posts.at(-1), { [ON]: false, [CADENCE]: 'every_n:4', if_unchanged: pair }, 'the count it had comes back with it');
    assert.equal(result(host, when.id), 'Saved · applies to new tasks · was After each task · Undo', 'and that Undo can be undone');
    await commitSetting(when, [true, 'every_n:2']);
    await settle();
    Object.assign(server.tokens, { [CADENCE]: 'elsewhere' });
    const stored = { ...server.stored };
    await press(when.id);
    assert.deepEqual(server.stored, stored, 'a stale token on one key of the pair writes neither');
    assert.equal(result(host, when.id), 'Changed on another device. This is the current value.');
    rows.dispose();
});

test('wake bounds keep refused and queued edits, but validate a clean bound against its new read', async (t) => {
    const [MIN, MAX] = ['OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX'];
    const range = rowById('OUROBOROS_BG_WAKEUP');
    const server = settingsServer(t, { [MIN]: 300, [MAX]: 600 });
    const host = new NodeStub();
    server.mount.appendChild(host);
    host.innerHTML = settingsRow(range);
    const rows = bindSettingRows(host);
    await readSettings();
    const [shortest, longest] = host.querySelectorAll('[data-setting-control]');
    const type = async (field, value) => {
        field.value = value;
        await host.fire('input', { target: field });
        await host.fire('change', { target: field });
        await settle();
    };
    await type(shortest, '15');
    assert.deepEqual([shortest.value, longest.value, server.posts], ['15', '10', []]);
    assert.match(result(host, range.id), /shortest wait is above/);
    await type(longest, '20');
    assert.deepEqual(server.posts, [{ [MIN]: 900, [MAX]: 1200, if_unchanged: { [MIN]: `${MIN}@0`, [MAX]: `${MAX}@0` } }]);
    const tokens = { ...server.tokens };
    await host.fire('click', { target: host.querySelector('[data-setting-undo]') });
    await settle();
    assert.deepEqual(server.posts.at(-1), { [MIN]: 300, [MAX]: 600, if_unchanged: tokens });
    assert.deepEqual([shortest.value, longest.value], ['5', '10']);

    longest.focus();  // a field may still display its previous text while it has focus
    server.stored[MAX] = 1200;
    server.tokens[MAX] = 'another-device';
    await readSettings();
    assert.equal(longest.value, '10');
    const before = server.tokens[MIN];
    await type(shortest, '15');
    assert.deepEqual(server.posts.at(-1), { [MIN]: 900, if_unchanged: { [MIN]: before, [MAX]: 'another-device' } });
    assert.equal(server.stored[MAX], 1200);
    globalThis.document.activeElement = null;
    await host.fire('focusout', { target: longest });
    assert.equal(longest.value, '20');

    const gate = deferred(), route = server.routes.get('/api/settings');
    t.after(() => gate.resolve());
    server.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST') await gate.promise;
        return route(url, init);
    });
    const count = server.posts.length;
    await type(shortest, '10');
    assert.equal(shortest.disabled || longest.disabled, false, 'the pair can still be edited');
    await type(longest, '25');
    await type(shortest, '15');  // as it was before the pending write, not as it will be afterwards
    await type(longest, '30');
    assert.deepEqual([shortest.value, longest.value], ['15', '30']);
    gate.resolve();
    await settle();
    assert.deepEqual(server.posts.slice(count).map(({ if_unchanged, ...body }) => body), [{ [MIN]: 600 }, { [MIN]: 900, [MAX]: 1800 }]);
    assert.equal(server.posts.at(-1).if_unchanged[MIN], `${MIN}@6`, 'the follow-up uses the landed first write’s token');
    assert.deepEqual([server.stored[MIN], server.stored[MAX], shortest.value, longest.value], [900, 1800, '15', '30']);
    rows.dispose();
});

test('a wake bound taken back with Escape leaves no draft behind: the row reads again in the unit its saved pair calls for', async (t) => {
    const [MIN, MAX] = ['OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX'], range = rowById('OUROBOROS_BG_WAKEUP');
    const server = settingsServer(t, { [MIN]: 300, [MAX]: 600 }), host = new NodeStub();
    server.mount.appendChild(host);
    host.innerHTML = settingsRow(range);
    const rows = bindSettingRows(host);
    await readSettings();
    const [shortest, longest] = host.querySelectorAll('[data-setting-control]');
    const shown = () => [shortest.value, longest.value, host.querySelector('[data-setting-unit]').textContent, result(host, range.id)];
    shortest.focus();
    shortest.value = '15';
    await host.fire('input', { target: shortest });
    await host.fire('change', { target: shortest });
    await settle();
    assert.match(shown().at(-1), /^Not saved\. .*shortest wait is above/);
    let spent = 0;
    await host.fire('keydown', { target: shortest, key: 'Escape', preventDefault: () => { spent += 1; } });
    assert.deepEqual([spent, shown(), server.posts], [1, ['5', '10', 'min', ''], []]);
    Object.assign(server.stored, { [MIN]: 90 });
    await readSettings();
    document.activeElement = document.body;
    await host.fire('focusout', { target: shortest, relatedTarget: null });
    await settle();
    assert.deepEqual([shown(), server.posts], [['90', '600', 's', ''], []]);

    // Both bounds refused, one taken back: the other would be taken by now, but only an edit sends it.
    Object.assign(server.stored, { [MIN]: 300 });
    await readSettings();
    const enter = async (input, text) => {
        input.focus();
        input.value = text;
        await host.fire('input', { target: input });
        await host.fire('change', { target: input });
        await settle();
    };
    await enter(shortest, '15');
    await enter(longest, '9');
    shortest.focus();
    await host.fire('keydown', { target: shortest, key: 'Escape', preventDefault() {} });
    document.activeElement = document.body;
    await host.fire('focusout', { target: shortest, relatedTarget: null });
    await settle();
    assert.deepEqual([shown().slice(0, 3), server.posts], [['5', '9', 'min'], []]);
    assert.match(shown().at(-1), /^Not saved\. /);
    await enter(longest, '8');
    assert.deepEqual([server.posts.length, server.stored[MIN], server.stored[MAX]], [1, 300, 480]);
    rows.dispose();
});

test('Undo of the evolution choice restores a key that was absent by unsetting it', async (t) => {
    const [ON, CADENCE] = ['OUROBOROS_POST_TASK_EVOLUTION', 'OUROBOROS_POST_TASK_EVOLUTION_CADENCE'];
    const server = settingsServer(t, { [ON]: false });
    const host = new NodeStub();
    server.mount.appendChild(host);
    const when = rowById(ON);
    host.innerHTML = settingsRow(when);
    const rows = bindSettingRows(host);
    await readSettings();
    await commitSetting(when, [true, 'every_n:2']);
    await settle();
    const installed = { [ON]: server.tokens[ON], [CADENCE]: server.tokens[CADENCE] };
    await host.fire('click', { target: rowNode(host, ON).querySelector('[data-setting-undo]') });
    await settle();
    assert.deepEqual(server.posts.at(-1), { [ON]: false, unset: [CADENCE], if_unchanged: installed });
    assert.deepEqual(server.stored, { [ON]: false }, 'the cadence is absent again, not stored as a word');
    rows.dispose();
});

test('Evolution: the cycles card presses one choice; "Every N tasks" shows its count, and both keys go in one body', async (t) => {
    const server = settingsServer(t, { OUROBOROS_POST_TASK_EVOLUTION: true, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'every_n:7',
        OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD: 0, OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE: '' });
    await readSettings();
    // The fixture's nodes lack two calls the history's painter makes; the card does not use them.
    for (const [name, body] of [['replaceChildren', function (...nodes) { this.textContent = ''; this.append(...nodes); }],
        ['prepend', function (...nodes) { nodes.reverse().forEach((node) => this.insertBefore(node, this.firstChild)); }]]) {
        if (!NodeStub.prototype[name]) {
            NodeStub.prototype[name] = body;
            t.after(() => { delete NodeStub.prototype[name]; });
        }
    }
    server.routes.set('/api/state', response({ runtime_mode: 'advanced', evolution_state: { status: 'disabled', enabled: false } }));
    server.routes.set('/api/evolution-data', () => new Promise(() => {}));
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'evolution' };
    const { dispose } = initEvolution({ ws: { on: () => () => {} }, mount: server.mount, state });
    const card = server.mount.querySelector('[data-evo-settings]');
    // The choice and the floor are one card's rows; the standing direction is a card of its own, its row drawn solo.
    const sections = card.querySelectorAll('section');
    assert.deepEqual(sections.map((section) => [section.getAttribute('aria-label'), section.hasAttribute('data-solo'),
        section.querySelectorAll('[data-setting-row]').map((node) => node.dataset.settingRow)]), [
        ['Cycles after your tasks', false, ['OUROBOROS_POST_TASK_EVOLUTION', 'OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD']],
        ['What to work on', true, ['OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE']]]);
    assert.match(card.querySelector('#setting-OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE').getAttribute('placeholder'), /^For example: /);
    const caption = () => rowNode(card, 'OUROBOROS_POST_TASK_EVOLUTION').querySelector('[data-row-caption]').textContent;
    const choices = card.querySelectorAll('[data-evo-when]');
    const pressed = () => choices.filter((button) => button.getAttribute('aria-pressed') === 'true').map((button) => button.textContent);
    const count = card.querySelector('[data-evo-n]');
    const painted = (n) => {
        assert.equal(count.value, String(n));
        assert.equal(caption(), `After every ${n} tasks, chats included, it decides whether one improvement is worth a cycle.`);
    };
    painted(7);  // bind uses the snapshot, before this tab's own read answers
    assert.deepEqual(pressed(), ['Every N tasks']);
    assert.deepEqual(choices.map((button) => button.textContent), ['Never', 'After each task', 'Every N tasks'], 'a frequency, not Off');
    assert.equal(count.parentElement.hidden, false);
    assert.equal(count.parentElement.querySelector('.settings-row-unit').textContent, 'N');
    await settle();
    const click = (target) => card.fire('click', { type: 'click', target });
    const leave = (target) => card.fire('change', { type: 'change', target });
    const type = async (n) => { count.value = String(n); await card.fire('input', { target: count }); document.activeElement = document.body; };
    // A read from elsewhere paints both halves, even without this tab's own read or a showing event.
    server.stored.OUROBOROS_POST_TASK_EVOLUTION_CADENCE = 'every_n:11';
    await readSettings();
    painted(11);
    server.stored.OUROBOROS_POST_TASK_EVOLUTION_CADENCE = 'every_n:7';
    await readSettings();
    painted(7);
    await type(9);
    await readSettings();
    assert.equal(count.value, '9', 'an unsubmitted draft also survives a landed read');
    const originalSettings = server.routes.get('/api/settings');
    const held = deferred();
    const followup = deferred();
    let writeMode = 'hold';
    let holdRead = false;
    server.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method !== 'POST' && holdRead) return followup.promise;
        if (init.method === 'POST' && writeMode === 'hold') return held.promise;
        if (init.method === 'POST' && writeMode === 'unknown') return response({ error: 'answer lost' }, 500);
        return originalSettings(url, init);
    });
    await leave(count);
    await settle();
    assert.deepEqual([count.value, count.disabled], ['9', true], 'the write holds the typed count');
    await readSettings();
    assert.equal(count.value, '9', 'a landed read during the write keeps it too');
    held.resolve(response({ saved: false, error: 'the document refused this value' }, 500));
    await settle();
    await readSettings();
    assert.deepEqual([count.value, count.disabled], ['9', false], 'a refusal and a later read keep the edit');
    assert.match(result(card, 'OUROBOROS_POST_TASK_EVOLUTION'), /Not saved\. The document refused this value/);
    await type(9);
    writeMode = 'unknown';
    const beforeRecovery = server.calls.length;
    await leave(count);
    await settle();
    assert.equal(server.calls.length, beforeRecovery + 2, 'an unconfirmed write starts its recovery read');
    await readSettings();
    assert.equal(count.value, '9', 'both the recovery read and a later read keep an unconfirmed draft');
    assert.equal(result(card, 'OUROBOROS_POST_TASK_EVOLUTION'), 'Not confirmed yet');
    writeMode = 'normal';
    // Clear the unknown outcome's prerequisite read, then hold just the read after the accepted write.
    const write = server.routes.get('/api/settings');
    server.routes.set('/api/settings', async (url, init = {}) => {
        const answer = await write(url, init);
        if (init.method === 'POST') holdRead = true;
        return answer;
    });
    await leave(count);
    await settle();
    painted(9);
    assert.deepEqual(server.posts.at(-1), { OUROBOROS_POST_TASK_EVOLUTION: true, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'every_n:9' });
    assert.match(result(card, 'OUROBOROS_POST_TASK_EVOLUTION'), /^Saved/);
    followup.resolve(response({ error: 'read failed' }, 500));
    await settle();
    painted(9);
    holdRead = false;
    server.routes.set('/api/settings', originalSettings);
    server.stored.OUROBOROS_POST_TASK_EVOLUTION_CADENCE = 'every_n:11';
    await readSettings();
    painted(11);  // nothing pending: a later external value wins over the last save
    await type(0);
    await leave(count);
    await settle();
    assert.equal(result(card, 'OUROBOROS_POST_TASK_EVOLUTION'), 'Not saved. Enter a whole number of tasks, 1 or more.');
    assert.equal(server.posts.length, 1, 'a count of 0 is never sent');
    await readSettings();
    assert.equal(count.value, '0');
    state.dashboardActiveSubtab = 'logs';
    shown(server.window, 'logs');
    painted(11);  // leaving ends the rejected draft
    state.dashboardActiveSubtab = 'evolution';
    shown(server.window, 'evolution');
    await settle();
    await click(choices[2]);
    assert.equal(server.posts.length, 1, 'pressing the pressed choice sends nothing');
    server.routes.set('/api/settings', (url, init = {}) => init.method === 'POST' ? originalSettings(url, init) : response({}, 500));
    await click(choices[1]);
    await settle();
    assert.deepEqual(server.posts.at(-1), { OUROBOROS_POST_TASK_EVOLUTION: true, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'llm' });
    assert.deepEqual(pressed(), ['After each task']);
    assert.equal(count.parentElement.hidden, true);
    assert.equal(caption(), 'After each task it decides whether one improvement is worth a cycle.');
    dispose();
});

test('Updates marks its accepted channel while the follow-up read is held, and keeps it when that read fails', async (t) => {
    const server = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
    initUpdates({ mount: server.mount, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' }, ws: server.ws });
    await settle();
    const card = server.mount.querySelector('[data-updates-settings]');
    const choices = card.querySelectorAll('[data-setting-value]');
    const pressed = () => choices.filter((button) => button.getAttribute('aria-pressed') === 'true').map((button) => button.dataset.settingValue);
    assert.deepEqual(pressed(), ['stable']);
    assert.deepEqual(choices.map((button) => button.querySelector('.settings-choice-label').textContent),
        rowById('OUROBOROS_UPDATE_CHANNEL').control.options.map((option) => option.label), 'each choice\'s name is its label');
    const original = server.routes.get('/api/settings');
    const followup = deferred();
    server.routes.set('/api/settings', (url, init = {}) => init.method === 'POST' ? original(url, init) : followup.promise);
    await card.fire('click', { target: choices[1] });
    await settle();
    assert.deepEqual(pressed(), ['qa'], 'the accepted write paints before the GET answers');
    assert.match(result(card, 'OUROBOROS_UPDATE_CHANNEL'), /^Saved/);
    followup.resolve(response({ error: 'read failed' }, 500));
    await settle();
    assert.deepEqual(pressed(), ['qa'], 'a failed follow-up cannot put Stable back');
    // Another device moves the channel; Undo is refused as changed elsewhere, and the card shows the value that stands.
    server.routes.set('/api/settings', original);
    Object.assign(server.stored, { OUROBOROS_UPDATE_CHANNEL: 'development' });
    Object.assign(server.tokens, { OUROBOROS_UPDATE_CHANNEL: 'elsewhere' });
    await card.fire('click', { target: rowNode(card, 'OUROBOROS_UPDATE_CHANNEL').querySelector('[data-setting-undo]') });
    await settle();
    assert.match(result(card, 'OUROBOROS_UPDATE_CHANNEL'), /^Changed on another device/);
    assert.deepEqual(pressed(), ['development'], 'a write refused as changed elsewhere paints the current value at once');
});

test('Storage: how long finished work is kept is a row of its Cleanup card, read only while the tab is shown', async (t) => {
    const server = settingsServer(t, { OUROBOROS_GC_RETENTION_DAYS: 7 });
    server.routes.set('/api/storage', response({ count: null, counting: null, error: null, volume: null, retention_days: 7 }));
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'storage' };
    const storage = initStorage({ state, mount: server.mount });
    await settle();
    const cleanup = server.mount.querySelector('[aria-label="Cleanup"]');
    const row = rowNode(cleanup, 'OUROBOROS_GC_RETENTION_DAYS');
    const field = row.querySelector('[data-setting-control]');
    // The row leads the card, above the tray the tab repaints, as the picture has it.
    const parts = cleanup.children.filter((child) => child.nodeType !== 3);
    assert.deepEqual(parts.slice(0, 3).map((child) => child.className.split(' ')[0]), ['storage-card-title', 'storage-retention', 'storage-tray']);
    assert.equal(cleanup.querySelector('[data-storage-tray]').querySelector('[data-setting-row]'), null);
    assert.equal(field.value, '7');
    assert.equal(row.querySelector('.settings-row-unit').textContent, 'days');
    const reads = () => server.calls.filter((url) => url === '/api/settings').length;
    assert.equal(reads(), 1);
    // Saving reads the tab again: the server's retention shapes the cleanup it plans.
    const storageReads = () => server.calls.filter((url) => url === '/api/storage').length;
    const before = storageReads();
    field.value = '30';
    await cleanup.querySelector('[data-storage-settings]').fire('change', { target: field });
    await settle();
    assert.deepEqual(server.posts, [{ OUROBOROS_GC_RETENTION_DAYS: 30 }]);
    assert.equal(storageReads(), before + 1);
    assert.equal(rowNode(cleanup, 'OUROBOROS_GC_RETENTION_DAYS'), row, 'the read repainted the card around the row');
    const hidden = reads();
    state.dashboardActiveSubtab = 'logs';
    shown(server.window, 'logs');
    server.window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings' } }));
    await settle();
    assert.equal(reads(), hidden, 'a hidden tab reads nothing on a save elsewhere');
    storage.destroy();
    state.dashboardActiveSubtab = 'storage';
    shown(server.window, 'storage');
    await settle();
    assert.equal(reads(), hidden, 'a destroyed tab reads nothing');
});

test('Updates: the channel is a card of three choices with their sentences; a press saves it; a managed deployment has none', async (t) => {
    const server = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
    const host = new NodeStub();
    server.mount.appendChild(host);
    const saved = [];
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    // The card as updates.js mounts it (its custom control is that module's own markup, checked in the browser test).
    const row = rowById('OUROBOROS_UPDATE_CHANNEL');
    const mounted = mountTabSettings(host, 'updates', { state, cards: [{ label: 'Which updates', solo: true }], onSaved: (id) => saved.push(id),
        onPaint: (settings) => host.querySelectorAll('[data-setting-value]').forEach((choice) =>
            choice.setAttribute('aria-pressed', String(choice.dataset.settingValue === String(settings?.OUROBOROS_UPDATE_CHANNEL ?? '')))),
        custom: () => row.control.options.map((option) => `<button data-setting-value="${option.value}" aria-pressed="false">${option.label}</button>`).join('') });
    await settle();
    const card = host.querySelector('section');
    assert.deepEqual([card.getAttribute('aria-label'), card.hasAttribute('data-solo'), card.hidden], ['Which updates', true, false]);
    assert.equal(rowNode(card, 'OUROBOROS_UPDATE_CHANNEL').querySelector('.ui-row-title').textContent, 'Which updates', 'the row names the card');
    const choices = card.querySelectorAll('[data-setting-value]');
    const chosen = () => choices.filter((choice) => choice.getAttribute('aria-pressed') === 'true').map((choice) => choice.dataset.settingValue);
    assert.deepEqual(chosen(), ['stable']);
    await host.fire('click', { target: choices[1] });
    await settle();
    assert.deepEqual(server.posts, [{ OUROBOROS_UPDATE_CHANNEL: 'qa' }]);
    assert.deepEqual([chosen(), saved], [['qa'], ['OUROBOROS_UPDATE_CHANNEL']], 'the saved choice is the marked one, and the tab hears its own save');
    assert.equal(result(card, 'OUROBOROS_UPDATE_CHANNEL'), 'Saved · applies to new tasks · was Stable · Undo', 'a delayed choice names what it replaced');
    await host.fire('click', { target: choices[1] });
    await settle();
    assert.equal(server.posts.length, 1, 'pressing the chosen one sends nothing');
    // A deployment that updates the installation itself: the row is left out, and its card takes no room.
    assert.equal(HIDDEN_WHEN.managedDeployment({ _meta: { policy_state: { deployment: { managed: true } } } }), true);
    server.routes.set('/api/settings', () => response({ OUROBOROS_UPDATE_CHANNEL: 'qa', _meta: { policy_state: { deployment: { managed: true } } } }));
    shown(server.window, 'updates');
    await settle();
    assert.deepEqual([rowNode(card, 'OUROBOROS_UPDATE_CHANNEL').hidden, card.hidden], [true, true]);
    mounted.dispose();
});

test('an installed package leaves the settings of its own evolution out, and Consciousness says it never runs', async (t) => {
    const stored = { OUROBOROS_POST_TASK_EVOLUTION: true, OUROBOROS_POST_TASK_EVOLUTION_CADENCE: 'llm',
        OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD: 0, OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE: '' };
    const server = settingsServer(t, stored);
    const host = new NodeStub();
    server.mount.appendChild(host);
    const mounted = mountTabSettings(host, 'evolution', { state: { activePage: 'dashboard', dashboardActiveSubtab: 'evolution' }, custom: () => '',
        cards: [{ label: 'Cycles after your tasks' }, { label: 'What to work on', solo: true, rows: ['OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE'] }] });
    const hidden = () => [...host.querySelectorAll('[data-setting-row]'), ...host.querySelectorAll('section')].map((node) => Boolean(node.hidden));
    await settle();
    assert.deepEqual(hidden(), Array(5).fill(false), 'a checkout keeps its three rows and both cards');
    const packaged = { ...stored, _meta: { policy_state: { packaged_installation: 'how' } } };
    server.routes.set('/api/settings', () => response(packaged));
    shown(server.window, 'evolution');
    await settle();
    assert.deepEqual(hidden(), Array(5).fill(true));
    assert.deepEqual([stored, packaged].map((settings) => cardWords(settings)['consciousness-evolution'].value), [[true, 'llm'], [false]].map(whenName));
    mounted.dispose();
});

test('a card says what its rows add from the last read, and only then: captions and door values are spans made once', async (t) => {
    const server = settingsServer(t, { OUROBOROS_CONSCIOUSNESS_MAX_TASKS: 2 });
    const host = new NodeStub();
    server.mount.appendChild(host);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'consciousness' };
    let said = { OUROBOROS_CONSCIOUSNESS_MAX_TASKS: { caption: 'first' }, 'consciousness-allowance': { value: '$1 a day' } };
    const mounted = mountTabSettings(host, 'consciousness', { state, words: () => said,
        cards: [{ title: 'A', rows: ['OUROBOROS_CONSCIOUSNESS_MAX_TASKS', 'consciousness-allowance'] }, { title: 'B <b>', lead: 'L & l' }] });
    assert.equal(host.querySelector('[data-row-caption]'), null, 'nothing is said before a read');
    await settle();
    const tasks = rowNode(host, 'OUROBOROS_CONSCIOUSNESS_MAX_TASKS');
    const caption = tasks.querySelector('[data-row-caption]');
    assert.equal(caption.textContent, 'first');
    assert.equal(caption.parentElement.children.at(-1), caption, 'the caption ends the meta line');
    assert.equal(tasks.querySelector('.ui-row-actions').nextElementSibling, tasks.querySelector('[data-setting-result]'),
        'the result line stands after the control, never inside the words');
    const door = rowNode(host, 'consciousness-allowance');
    assert.equal(door.querySelector('.ui-row-actions').firstChild, door.querySelector('[data-row-value]'), 'a value stands before the chevron');
    said = { OUROBOROS_CONSCIOUSNESS_MAX_TASKS: { caption: 'second' } };
    shown(server.window, 'consciousness');
    await settle();
    assert.equal(tasks.querySelector('[data-row-caption]'), caption, 'the same span');
    assert.deepEqual([caption.textContent, door.querySelector('[data-row-value]').textContent], ['second', ''], 'what is no longer said goes');
    // A card without `rows` takes every row no other card names; its title and lead are text, never markup.
    const [first, rest] = host.querySelectorAll('section');
    assert.deepEqual(first.querySelectorAll('[data-setting-row]').map((node) => node.dataset.settingRow), ['OUROBOROS_CONSCIOUSNESS_MAX_TASKS', 'consciousness-allowance']);
    assert.equal(rest.querySelectorAll('[data-setting-row]').length, rowsOf('consciousness').length - 2);
    assert.deepEqual([rest.querySelector('.dashboard-card-title').textContent, rest.querySelector('.dashboard-settings-lead').textContent, rest.querySelector('b')],
        ['B &lt;b&gt;', 'L &amp; l', null]);
    mounted.dispose();
});

test('one writer: these tabs post nothing to /api/settings themselves and read no old save booleans', () => {
    const code = (name) => source(name).split('\n').filter((line) => !/^\s*(\/\/|\*|\/\*)/.test(line)).join('\n');
    for (const name of ['consciousness_dashboard.js', 'evolution.js', 'updates.js', 'storage.js', 'dashboard.js', 'costs.js']) {
        const text = code(name);
        assert.doesNotMatch(text, /\/api\/settings/, `${name} reaches settings only through settings_controls.js`);
        assert.doesNotMatch(text, /\b(immediate_changed|next_task_changed|saveSettings|jsonPost)\b/, name);
        // Updates also gets restart_required from Apply. Its channel save is checked below on the receipt itself.
        if (name !== 'updates.js') assert.doesNotMatch(text, /\brestart_required\b/, name);
    }
    // The links into the old Settings tabs are gone.
    assert.doesNotMatch(source('consciousness_dashboard.js'), /openSettingsTab|data-cx-act="settings"|settings-consciousness/);
    assert.doesNotMatch(source('updates.js'), /openSettingsTab|data-open-settings-advanced/);
    for (const [name, tab] of [['consciousness_dashboard.js', 'consciousness'], ['evolution.js', 'evolution'], ['updates.js', 'updates'], ['storage.js', 'storage']]) {
        assert.match(source(name), new RegExp(`mountTabSettings\\([^]*?'${tab}'`), `${name} mounts its card`);
    }
});

test('returning to a Settings level preserves its history entry, including a refused return', async (t) => {
    const { createLayerStack } = await import('../modules/layers.js');
    const { createPageNavigation } = await import('../modules/page_navigation.js');
    const { bindPageBack, renderPageHeader } = await import('../modules/page_header.js');
    for (const trigger of ['button', 'escape']) for (const allowed of [true, false]) {
        await t.test(`${trigger}/${allowed}`, async (sub) => {
            const { mount, document, window } = setup(sub);
            const calls = [], order = [];
            const layers = createLayerStack({ win: window, doc: document, history: {
                pushState: () => calls.push('push'), back: () => calls.push('back'),
            } });
            sub.after(() => layers.destroy());
            let decide, returning = false;
            const decision = new Promise(resolve => { decide = resolve; });
            const nav = createPageNavigation({ layers, doc: document, page: () => 'settings', canLeave: () => returning ? decision : true,
                capture: () => ({ key: 'settings:tools', label: 'Settings', title: 'Settings › Tools', restore() {
                    order.push('restore');
                    layers.push({ id: 'settings-level-1', page: true, modal: false, focus: false });
                } }) });
            sub.after(() => nav.destroy());
            const panel = new NodeStub('section'); mount.append(panel);
            panel.innerHTML = renderPageHeader({ page: 'widgets' }) + '<input data-setting-control>';
            const off = bindPageBack({ layers, currentHeader: () => panel.querySelector('.app-page-header'), doc: document, win: window });
            sub.after(off);
            await nav.go('widgets', () => {});
            returning = true;
            const field = panel.querySelector('input');
            field.blur = () => { order.push('blur'); document.activeElement = document.body; };
            field.focus();
            await settle();
            const button = panel.querySelector('[data-shell-back]');
            assert.equal(button.getAttribute('aria-label'), 'Back to Settings › Tools');
            if (trigger === 'button') button.dispatchEvent({ type: 'click' });
            else layers.back('escape');
            await settle();
            assert.deepEqual(calls, ['push'], 'a pending leave retains the return entry');
            assert.equal(panel.querySelector('[data-shell-back]'), button);
            decide(allowed);
            await settle();
            assert.deepEqual(calls, ['push'], 'a return never consumes and replaces the entry');
            assert.deepEqual(layers.ids(), [allowed ? 'settings-level-1' : 'page-return-1']);
            assert.equal(panel.querySelector('[data-shell-back]'), allowed ? null : button);
            assert.deepEqual(order, allowed ? ['blur', 'restore'] : [], 'a refused return leaves the field alone; an accepted return blurs before restoring');
            if (allowed) {
                layers.back('escape'); await settle();
                assert.deepEqual(calls, ['push', 'back'], 'the Settings level consumes only its own entry');
            }
        });
    }
});

test('a Dashboard page read beside its list stays when the list gives way, and Back still returns to the list', (t) => {
    const { mount, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    window.CSS = { supports: () => true };
    window.ouroLayout = { layout: 'docked' };
    let width = 1000;
    const before = { box: NodeStub.prototype.getBoundingClientRect, observer: globalThis.ResizeObserver };
    NodeStub.prototype.getBoundingClientRect = () => ({ width });
    const observers = [];
    globalThis.ResizeObserver = class { constructor(fn) { observers.push(fn); } observe() {} disconnect() {} };
    t.after(() => { NodeStub.prototype.getBoundingClientRect = before.box; globalThis.ResizeObserver = before.observer; });
    const layers = new Map();
    const dashboard = initDashboard({ state: { activePage: 'dashboard', dashboardActiveSubtab: 'costs' },
        layers: { push: layer => layers.set(layer.id, layer), remove: id => layers.delete(id) } });
    const shell = dashboard.page.querySelector('.dashboard-shell');
    const header = dashboard.page.querySelector('.app-page-header');
    const list = dashboard.page.querySelector('.dashboard-tabs');
    const band = () => ['data-empty', 'data-controls'].map((name) => header.hasAttribute(name));
    try {
        for (const [layout, pixels] of [['stack', 390], ['docked', 1000], ['stack', 390]]) {
            width = pixels;
            assert.deepEqual([dashboard.page.dataset.sectionView, shell.dataset.sectionView], ['page', 'page'],
                'nobody chose it: it is the page the Dashboard opened on, and it stands before either callback');
            window.ouroLayout.layout = layout;
            window.dispatchEvent(new CustomEvent('ouro:layout-changed', { detail: { layout } }));
            assert.equal(dashboard.page.querySelector('.dashboard-tabs'), list, 'the same list stays mounted');
            observers.forEach(fn => fn([{ target: dashboard.page }]));
            assert.equal(shell.dataset.sectionView, 'page', 'the later observer keeps the page');
            assert.equal(layers.has('dashboard-level'), pixels < 640, 'alone it has the way back to the list');
            assert.deepEqual(band(), [false, false], 'the band carries no measured fact: the two-pane query decides it is empty');
        }
        const controls = new NodeStub(); controls.setAttribute('data-dashboard-controls', 'costs');  // the stub reads attributes
        dashboard.setControls('costs', controls);
        assert.deepEqual(band(), [false, true], 'the open page\'s controls are the one fact the band reads');
        dashboard.activateTab('costs');
        for (const pixels of [1000, 390]) {
            width = pixels;
            observers.forEach(fn => fn([{ target: dashboard.page }]));
            assert.equal(shell.dataset.sectionView, 'page', 'an explicit page stays open in either layout');
        }
        layers.get('dashboard-level').onClose();
        observers.forEach(fn => fn([{ target: dashboard.page }]));
        assert.equal(shell.dataset.sectionView, 'auto', 'Back restores the list, which stands');
    } finally { dashboard.destroy(); }
});

test('the Dashboard owns only its list level; a jump keeps its return while its pages change', (t) => {
    const { mount } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const stack = new Map();
    let jump = null;
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs' };
    const dashboard = initDashboard({ state, layers: {
        push: layer => stack.set(layer.id, layer), remove: id => stack.delete(id), returnPage: () => jump,
    } });
    dashboard.activateTab('costs');
    assert.equal(stack.get('dashboard-level').back.label, 'Dashboard');
    stack.get('dashboard-level').onClose();
    assert.equal(dashboard.page.dataset.sectionView, 'auto');
    jump = { id: 'return', back: { label: 'Settings' } };
    dashboard.activateTab('costs');
    dashboard.activateTab('logs');
    assert.deepEqual([...stack.keys()], [], 'a jump has no second list Back');
    assert.equal(jump.back.label, 'Settings', 'its section choices leave the return alone');
    const saved = dashboard.capture();
    // A return names the section, then its page, as Settings does ("Back to Dashboard › Logs").
    assert.deepEqual([saved.label, saved.title], ['Logs', 'Dashboard › Logs']);
    dashboard.activateTab('activity');
    saved.restore();
    assert.equal(state.dashboardActiveSubtab, 'logs');
    const panel = dashboard.page.querySelector('#dashboard-panel-costs');
    // An act the row's line holds stands before its control and never takes the landing (Costs' "Remove the monthly limit").
    panel.innerHTML = '<details><summary>More</summary><div data-setting-row="rounds"><button>Lift it</button><input data-setting-control></div></details>';
    let view;
    panel.querySelector('[data-setting-row]').scrollIntoView = () => { view = dashboard.page.dataset.sectionView; };
    dashboard.activateTab('costs', { row: 'rounds' });
    assert.equal(view, 'page', 'reveal happens after the level is visible');
    assert.equal(panel.querySelector('details').open, true);
    assert.equal(document.activeElement, panel.querySelector('input'));
    assert.equal(focusSettingRow(panel, 'missing'), false);
    const field = new NodeStub('textarea'), control = panel.querySelector('[data-setting-control]');
    globalThis.document.activeElement = field;
    assert.equal(focusSettingRow(panel, 'rounds', () => false), true, 'a row that comes late is shown');
    assert.equal(globalThis.document.activeElement, field, 'and leaves the focus where the person has put it');
    focusSettingRow(panel, 'rounds');
    assert.equal(globalThis.document.activeElement, control);
    dashboard.destroy();
});

// ---- The list's answers: one reading of each quantity on one screen ----------------------------------------------

test('the Updates row says its open page; left, the newer of the page\'s and the header\'s answers: a newer check wins, an older never', (t) => {
    const { mount } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const row = dashboard.page.querySelector('[data-dashboard-tab="updates"]');
    const said = () => row.querySelector('[data-dashboard-answer]').textContent;
    const status = (latest, at) => ({ current_version: '7.13.2', latest_version: latest, available: true, safe_to_apply: true,
        behind: 7, local_changes: 'absent', checked_at: at });
    const [first, second, third] = ['2026-11-29T17:00:00Z', '2026-11-29T18:00:00Z', '2026-11-29T19:00:00Z'];
    dashboard.noteUpdateStatus(status('7.13.3', first));
    assert.equal(said(), '7.13.2 → 7.13.3', 'before the page answers, the header\'s reading');
    dashboard.setTabAnswer('updates', { text: '7.13.2 → 7.13.3', owner: true, checkedAt: first });
    dashboard.noteUpdateStatus(status('7.13.4', second));
    assert.equal(said(), '7.13.2 → 7.13.3', 'while the page is open the row says what the page says');
    dashboard.activateTab('costs');
    assert.equal(said(), '7.13.2 → 7.13.4', 'left, the header\'s newer check is not held behind the page\'s older answer');
    dashboard.setTabAnswer('updates', { text: 'Loading update status…', owner: false, checkedAt: first });
    assert.equal(said(), '7.13.2 → 7.13.4', 'a later answer about an older check takes nothing back');
    dashboard.setTabAnswer('updates', { text: 'Ouroboros needs a restart before updates can continue', owner: false, checkedAt: second });
    dashboard.noteUpdateStatus(status('7.13.4', second));
    assert.equal(said(), 'Ouroboros needs a restart before updates can continue',
        'of one check, the answer that changed last; the header painting the same status again is nothing new');
    dashboard.noteUpdateStatus(status('7.13.5', third));
    assert.equal(said(), '7.13.2 → 7.13.5');
    dashboard.activateTab('updates');
    assert.equal(said(), 'Ouroboros needs a restart before updates can continue', 'open again, the page\'s own answer until it reads');
    dashboard.destroy();
});

test('the closed Dashboard Updates row drops an offer on a fresh checkout refusal', (t) => {
    const { mount } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const dashboard = initDashboard({ state: { activePage: 'dashboard', dashboardActiveSubtab: 'costs' } });
    const row = dashboard.page.querySelector('[data-dashboard-tab="updates"]');
    const said = () => row.querySelector('[data-dashboard-answer]').textContent;
    const offer = { managed: true, update_channel: 'development', current_version: '7.13.2', current_sha: 'a'.repeat(40),
        latest_version: '7.13.3', available: true, safe_to_apply: true, check_ok: true, checked_at: '2026-12-06T12:00:00Z',
        local_changes: 'absent' };
    const refused = { ...offer, current_sha: '', latest_version: '', available: false, safe_to_apply: false,
        check_ok: false, checked_at: '', warnings: ['git_checkout_unverified:proof unavailable'] };
    dashboard.noteUpdateStatus(offer, { ticket: 2 });
    assert.equal(said(), '7.13.2 → 7.13.3');
    dashboard.noteUpdateStatus(refused, { ticket: 1 });
    assert.equal(said(), '7.13.2 → 7.13.3');
    dashboard.noteUpdateStatus(refused, { ticket: 3 });
    assert.equal(said(), 'Updates are waiting for Git');
    dashboard.noteUpdateStatus(offer, { ticket: 2 });
    assert.equal(said(), 'Updates are waiting for Git');
    const checked = { ...offer, checked_at: '2026-12-06T12:10:00Z' };
    dashboard.noteUpdateStatus(checked, { ticket: 4 });
    dashboard.noteUpdateStatus(checked, { ticket: 6 }); // New observation even though the printed offer is unchanged.
    dashboard.noteUpdateStatus(refused, { ticket: 5 });
    assert.equal(said(), '7.13.2 → 7.13.3');
    dashboard.destroy();
});

test('the Updates row follows the channel the header read even under an older stamp; a late answer of the channel it left changes nothing', (t) => {
    const { mount } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const row = dashboard.page.querySelector('[data-dashboard-tab="updates"]');
    const said = () => row.querySelector('[data-dashboard-answer]').textContent;
    const status = (channel, latest, at) => ({ update_channel: channel, current_version: '7.13.2', latest_version: latest,
        available: true, safe_to_apply: true, behind: 7, local_changes: 'absent', checked_at: at });
    const page = (channel, latest, at) => ({ text: `7.13.2 → ${latest}`, owner: true, checkedAt: at, channel });
    dashboard.noteUpdateStatus(status('development', '7.13.5', '2026-11-29T18:00:00Z'));
    dashboard.setTabAnswer('updates', page('development', '7.13.5', '2026-11-29T18:00:00Z'));
    dashboard.activateTab('costs');
    assert.equal(said(), '7.13.2 → 7.13.5');
    dashboard.noteUpdateStatus(status('stable', '7.13.3', '2026-11-29T17:00:00Z'));
    assert.equal(said(), '7.13.2 → 7.13.3', 'a check of another channel is that channel\'s first reading, not an older one');
    dashboard.setTabAnswer('updates', page('development', '7.13.6', '2026-11-29T18:30:00Z'));
    assert.equal(said(), '7.13.2 → 7.13.3', 'a late page answer of the channel the header left takes nothing back');
    dashboard.activateTab('updates');
    assert.equal(said(), '7.13.2 → 7.13.6', 'open, the row says what its page says');
    dashboard.setTabAnswer('updates', page('stable', '7.13.3', '2026-11-29T17:00:00Z'));
    dashboard.activateTab('costs');
    assert.equal(said(), '7.13.2 → 7.13.3', 'the page caught up with the channel');
    dashboard.destroy();
});

test('Dashboard short answers reformat the same Updates and Storage readings without another read or losing selection', async (t) => {
    const { mount, routes, document, window, ws, calls } = settingsServer(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const panel = (tab) => dashboard.page.querySelector(`#dashboard-panel-${tab}`);
    const answer = (tab) => dashboard.page.querySelector(`[data-dashboard-tab="${tab}"]`).querySelector('[data-dashboard-answer]');
    const publish = (tab) => (reading) => dashboard.setTabAnswer(tab, reading);
    const seen = { update_channel: 'stable', current_version: '7.13.3', available: false, checked_at: '2026-12-05T12:00:00Z' };
    routes.set('/api/update/status', response({ ...seen, check_ok: true }));
    const failed = { ...seen, check_ok: false };
    dashboard.noteUpdateStatus(failed);
    initUpdates({ mount: panel('updates'), state, ws, onTabAnswer: publish('updates') });
    shown(window, 'updates');
    await settle();
    const heading = panel('updates').querySelector('#updates-summary');
    const check = panel('updates').querySelector('#btn-update-primary');
    const order = [];
    const language = (payload) => {
        globalThis.document = undefined; // the DOM stub tests the event consumers, not the overlay's browser traversal
        try { applyPayload(payload); } finally { globalThis.document = document; }
        window.dispatchEvent(new CustomEvent('ouro:language-changed'));
    };
    setMissTransport(() => Promise.resolve(null));
    t.after(() => {
        const previous = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window, document });
        try { dashboard.destroy(); } finally { Object.assign(globalThis, previous); }
        applyPayload({ language: 'en', english: true });
    });
    const ru = { language: 'ru', english: false, entries: {
        'Up to date · {version}': { text: 'Актуальна {version}' },
        'Could not check': { text: 'Проверка не удалась' },
        '{count} bytes': { text: '{count} байта' },
        'This count stopped: {reason}. Showing the count from {when}.': { text: 'Сбой: {reason}. Замер от {when}.' },
        'Literal fixture reason': { text: 'A raw diagnostic must not become chrome' },
    } };
    check.focus();
    const beforeUpdate = calls.length;
    language(ru);
    order.push([heading.textContent, answer('updates').textContent]);
    assert.ok(panel('updates').querySelector('#updates-summary') === heading);
    assert.ok(document.activeElement === check);
    assert.equal(calls.length, beforeUpdate);
    language({ ...ru, entries: { ...ru.entries, 'Up to date · 7.13.3': { text: 'Авторская строка 7.13.3', provenance: 'owner' } } });
    order.push([heading.textContent, answer('updates').textContent]);
    assert.equal(calls.length, beforeUpdate);

    routes.set('/api/storage', response({ count: { bytes: 23, finished_at: seen.checked_at, places: [] }, error: { message: 'Literal fixture reason.' } }));
    const storage = initStorage({ mount: panel('storage'), state, onTabAnswer: publish('storage') });
    dashboard.activateTab('storage');
    await settle();
    const total = panel('storage').querySelector('.storage-total');
    const measure = panel('storage').querySelector('[data-storage-action="measure"]');
    const detail = panel('storage').querySelector('[data-storage-status]');
    const leaf = document.createTextNode(total.textContent);
    Object.defineProperty(leaf, 'length', { get: () => leaf.data.length });
    total.textContent = ''; total.appendChild(leaf); // NodeStub stores ordinary HTML words inline; make this one a DOM Text.
    let restored;
    document.getSelection = () => ({ rangeCount: 1, anchorNode: leaf, focusNode: leaf, anchorOffset: leaf.length, focusOffset: 0,
        setBaseAndExtent: (...args) => { restored = args; } });
    measure.focus();
    const beforeStorage = calls.length;
    language({ language: 'en', english: true });
    order.push([total.textContent, answer('storage').textContent]);
    assert.equal(calls.length, beforeStorage);
    assert.equal(detail.textContent.includes('Literal fixture reason'), true, 'the real reason is a literal in a translated sentence');
    assert.ok(panel('storage').querySelector('.storage-total') === total);
    assert.ok(document.activeElement === measure);
    language(ru);
    order.push([total.textContent, answer('storage').textContent]);
    // Repeating the header after a dictionary change is still the same observation, even at equal checked_at.
    dashboard.noteUpdateStatus(failed);
    order.push(answer('updates').textContent);
    dashboard.noteUpdateStatus({ ...failed, update_channel: 'development', checked_at: '2026-12-05T11:00:00Z' });
    dashboard.setTabAnswer('updates', { text: 'Stale channel', channel: 'stable', checkedAt: seen.checked_at });
    order.push(answer('updates').textContent);
    assert.equal(calls.length, beforeStorage);
    storage.destroy();
    const diagnostic = JSON.stringify(order);
    assert.deepEqual(order, [['Актуальна 7.13.3', 'Актуальна 7.13.3'], ['Авторская строка 7.13.3', 'Авторская строка 7.13.3'],
        ['23 bytes', '23 bytes'], ['23 байта', '23 байта'], 'Актуальна 7.13.3', 'Проверка не удалась'], diagnostic);
    assert.ok(total.firstChild === leaf);
    assert.ok(restored?.length === 4 && restored[0] === leaf && restored[2] === leaf, 'both ends on the same Text');
    assert.deepEqual([restored[1], restored[3]], ['23 байта'.length, 0], 'preserve the backward selection');
});

test('the Updates row keeps a selected version on its words when the words around it change language or repeat', (t) => {
    const { mount, document, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    setMissTransport(() => Promise.resolve(null));
    const quietly = (payload) => {
        const kept = globalThis.document;
        globalThis.document = undefined; // the DOM stub tests the event consumers, not the overlay's browser traversal
        try { applyPayload(payload); } finally { globalThis.document = kept; }
    };
    t.after(() => quietly({ language: 'en', english: true }));
    const language = (payload) => { quietly(payload); window.dispatchEvent(new CustomEvent('ouro:language-changed')); };
    const current = { update_channel: 'stable', current_version: '7.13.3', available: false, check_ok: true, checked_at: '2026-12-05T12:00:00Z' };
    dashboard.noteUpdateStatus(current);
    const words = dashboard.page.querySelector('[data-dashboard-tab="updates"]').querySelector('[data-dashboard-answer]');
    let data = words.textContent, writes = 0;
    const leaf = document.createTextNode('');
    Object.defineProperty(leaf, 'data', { get: () => data, set: (value) => { writes += 1; data = value; } });
    words.textContent = ''; words.appendChild(leaf); // NodeStub stores ordinary words inline; make these one DOM Text.
    const selection = { rangeCount: 1, anchorNode: leaf, focusNode: leaf, anchorOffset: 0, focusOffset: 0,
        setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) { Object.assign(selection, { anchorNode, anchorOffset, focusNode, focusOffset }); } };
    document.getSelection = () => selection;
    const select = (backward) => {
        const from = data.indexOf('7.13.3');
        Object.assign(selection, backward ? { anchorOffset: from + 6, focusOffset: from } : { anchorOffset: from, focusOffset: from + 6 });
    };
    const selected = () => [data.slice(Math.min(selection.anchorOffset, selection.focusOffset), Math.max(selection.anchorOffset, selection.focusOffset)),
        selection.anchorOffset > selection.focusOffset];
    assert.equal(data, 'Up to date · 7.13.3');
    select(false);
    language({ language: 'ru', english: false, entries: { 'Up to date · {version}': { text: 'Актуальна {version}' } } });
    assert.deepEqual([data, ...selected(), words.firstChild === leaf], ['Актуальна 7.13.3', '7.13.3', false, true],
        'the version keeps its selection when the words before it are said in another language');
    select(true);
    language({ language: 'en', english: true });
    assert.deepEqual([data, ...selected()], ['Up to date · 7.13.3', '7.13.3', true], 'a backward selection stays backward');
    const held = [writes, selection.anchorOffset, selection.focusOffset];
    dashboard.noteUpdateStatus({ ...current });
    assert.deepEqual([writes, selection.anchorOffset, selection.focusOffset], held, 'the same reading again writes nothing');
    dashboard.destroy();
});

for (const list of ['Dashboard', 'Settings']) {
    test(`Which updates under ${list} is named by its row and described by the line and the result the row shows: reading, unread, read, saved, refused`, async (t) => {
        const server = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
        const state = list === 'Dashboard' ? { activePage: 'dashboard', dashboardActiveSubtab: 'updates', settingsPath: '' }
            : { activePage: 'settings', dashboardActiveSubtab: 'activity', settingsPath: 'updates' };
        const ordinary = server.routes.get('/api/settings');
        const first = deferred();
        server.routes.set('/api/settings', () => first.promise);
        const panel = new NodeStub(), level = new NodeStub('section');
        server.mount.append(panel, level);
        initUpdates({ mount: panel, state, ws: server.ws });
        if (list === 'Settings') { hostLivePage('updates', level); settingsShows('updates', 'opened'); }
        await settle();
        const row = rowNode(list === 'Settings' ? level : panel, 'OUROBOROS_UPDATE_CHANNEL');
        const group = row.querySelector('[role="group"]');
        const title = row.querySelector('.ui-row-title'), meta = row.querySelector('[data-setting-meta]'), line = row.querySelector('[data-setting-result]');
        const reads = (name, parts) => {
            const nodes = (group.getAttribute(name) || '').split(' ').map((id) => document.getElementById(id));
            return nodes.length === parts.length && nodes.every((node, i) => node && node === parts[i]);
        };
        /** What stands under the choice now, once it is sure that it is read out with it. */
        const heard = (when) => {
            assert.deepEqual([reads('aria-labelledby', [title]), reads('aria-describedby', [meta, line])], [true, true], when);
            return [meta.textContent, line.textContent];
        };
        const press = async (value) => {
            await row.closest('[data-updates-settings]').fire('click', { target: group.querySelectorAll('[data-setting-value]').find((choice) => choice.dataset.settingValue === value) });
            await settle();
        };
        const reading = heard('reading');
        first.resolve(response({ error: 'offline' }, 500));
        await settle();
        const unread = heard('unread');
        server.routes.set('/api/settings', ordinary);
        await readSettings();
        const known = heard('read');
        assert.equal(new Set([reading, unread, known].map(([words]) => words)).size, 3, 'each state of the read says so');
        assert.deepEqual([reading, unread, known].map(([, result]) => result), ['', '', '']);
        // A restart pending for another setting can appear on this save too.
        const restart = t.mock.fn(() => true);
        server.routes.set('/api/settings', (url, init) => {
            const reply = ordinary(url, init);
            if (init?.method !== 'POST') return reply;
            return { ...reply, json: async () => Object.defineProperty(await reply.json(), 'restart_required', { get: restart }) };
        });
        await press('qa');
        const saved = heard('saved');
        assert.equal(restart.mock.callCount(), 0, 'Updates never reads restart_required from a settings save');
        assert.deepEqual([saved[0] === known[0], Boolean(saved[1])], [true, true], 'the result joins the row\'s own line');
        server.routes.set('/api/settings', (url, init = {}) => (init.method === 'POST' ? response({ saved: false, error: 'Fixed by this deployment.' }, 403) : ordinary(url, init)));
        await press('development');
        assert.match(heard('refused')[1], /Fixed by this deployment\./);
    });
}

test('a channel saved while the page and the version row have answers out: nothing of the channel left returns, on the page or its closed row, and the new selection\'s reading follows', async (t) => {
    const { mount, routes, window, ws, calls } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    // The column's version row, where the header (update_status.js) puts its check.
    const foot = new NodeStub(); foot.className = 'sidebar-foot-meta'; mount.append(foot);
    const version = new NodeStub('span'); version.id = 'nav-version'; version.textContent = '7.13.3'; foot.append(version);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const panel = dashboard.page.querySelector('#dashboard-panel-updates');
    const row = () => dashboard.page.querySelector('[data-dashboard-tab="updates"]').querySelector('[data-dashboard-answer]').textContent;
    const summary = () => panel.querySelector('#updates-summary').textContent;
    const checks = () => calls.filter((url) => url === '/api/update/check').length;
    // A description writer that can still save: its door stands through the change of selection (afterChannelSave).
    const writer = { request: { task_id: 'describe-1', status: 'requested' } };
    const stable = { update_channel: 'stable', current_version: '7.13.3', available: false, check_ok: true,
        checked_at: '2026-12-05T12:00:00Z', letter: writer };
    const pageReads = [], posts = [], headerReads = [], published = [];
    routes.set('/api/update/status', () => new Promise((resolve) => pageReads.push(resolve)));
    routes.set('/api/update/check', () => new Promise((resolve) => posts.push(resolve)));
    initUpdates({ mount: panel, state, ws, onTabAnswer: (reading) => { published.push(reading.key); dashboard.setTabAnswer('updates', reading); } });
    // The header reads on its own; its presses go through api_client.updateCheck, which coalesces them by selection.
    const header = initUpdateStatus({ readStatus: () => new Promise((resolve) => headerReads.push(resolve)),
        onStatus: dashboard.noteUpdateStatus });
    const checker = mount.querySelector('#nav-version-check');
    headerReads.shift()({ ...stable });
    shown(window, 'updates');
    await settle();
    pageReads.shift()(response({ ...stable }));
    await settle();
    const primary = panel.querySelector('#btn-update-primary');
    assert.deepEqual([published.at(-1), primary.dataset.action], ['Up to date · 7.13.3', 'check']);
    // The version row's check of Stable fails: the row holds that failure, and the closed Dashboard row would say it.
    checker.dispatchEvent({ type: 'click' });
    await settle();
    posts.shift()(response({ update_channel: 'stable', current_version: '7.13.3', available: false, check_ok: false,
        warnings: ['E_OLD_CHANNEL'], checked_at: stable.checked_at }));
    await settle();
    // Then, all for Stable: the page's passive read is out, its Check waits behind it, and the version row checks again.
    ws.emit('update_progress_changed');
    await primary.fire('click', { target: primary });
    checker.dispatchEvent({ type: 'click' });
    await settle();
    const card = panel.querySelector('[data-updates-settings]');
    const at = published.length;
    await card.fire('click', { target: card.querySelectorAll('[data-setting-value]').find((choice) => choice.dataset.settingValue === 'qa') });
    await settle();
    assert.deepEqual([published.at(-1), panel.querySelector('#updates-meta').textContent.includes('stable'),
        Boolean(panel.querySelector('#updates-letter-task').querySelector('[data-open-task="describe-1"]'))],
    ['Loading update status…', false, true], 'the save keeps the writer\'s door and nothing of Stable');
    dashboard.activateTab('costs');
    assert.equal(row(), 'Update status is unknown', 'the closed row keeps no failure of the channel left');
    const before = checks();
    // The page's read of Stable answers late and is dropped; its waiting Check runs for the new selection with a POST
    // of its own, never joining the version row's Stable check still out.
    pageReads.shift()(response({ ...stable }));
    await settle();
    assert.deepEqual([checks() - before, summary(), row()], [1, 'Checking the official channel…', 'Checking the official channel…']);
    // The version row's own first read names QA; then its Stable check answers late, with an offer.
    headerReads.shift()({ update_channel: 'qa', current_version: '7.13.3', available: false, check_ok: null,
        warnings: ['official_status_requires_check'] });
    await settle();
    assert.equal(row(), 'Not checked');
    posts.shift()(response({ update_channel: 'stable', current_version: '7.13.3', latest_version: '7.13.9', available: true,
        safe_to_apply: true, local_changes: 'absent', check_ok: true, checked_at: '2026-12-05T12:01:00Z' }));
    await settle();
    assert.deepEqual([row(), mount.querySelector('#update-pill').hidden], ['Not checked', true], 'the late offer of Stable shows nowhere');
    posts.shift()(response({ update_channel: 'qa', current_version: '7.13.3', latest_version: '7.14.0', available: true,
        safe_to_apply: true, local_changes: 'absent', check_ok: true, checked_at: '2026-12-05T12:05:00Z', letter: writer }));
    await settle();
    const stale = ['Could not check', 'Up to date · 7.13.3', '7.13.3 → 7.13.9'];
    assert.deepEqual([published.slice(at).some((key) => stale.includes(key)), summary(), row()],
        [false, 'Update available: 7.13.3 → 7.14.0', '7.13.3 → 7.14.0'], 'the first check of QA is the page\'s and the row\'s');
    header.dispose();
    dashboard.destroy();
});

test('a late unchecked header read of the same channel keeps the closed Updates offer, but newer facts still speak', async (t) => {
    const { mount, routes, window, document, ws, calls } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'qa' });
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const foot = new NodeStub(); foot.className = 'sidebar-foot-meta'; mount.append(foot);
    const version = new NodeStub('span'); version.id = 'nav-version'; version.textContent = '7.13.3'; foot.append(version);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const panel = dashboard.page.querySelector('#dashboard-panel-updates');
    const tab = dashboard.page.querySelector('[data-dashboard-tab="updates"]');
    const row = () => [tab.querySelector('[data-dashboard-answer]').textContent, tab.querySelector('.dashboard-row-mark').hidden];
    const unchecked = { update_channel: 'qa', current_version: '7.13.3', available: false, check_ok: null,
        warnings: ['official_status_requires_check'] };
    const writer = { request: { task_id: 'describe-1', status: 'requested' } };
    const offer = { ...unchecked, latest_version: '7.14.0', available: true, safe_to_apply: true,
        local_changes: 'absent', checked_at: '2026-12-05T12:05:00Z', check_ok: true, letter: writer };
    routes.set('/api/update/status', response({ ...unchecked, letter: writer }));
    routes.set('/api/update/check', response(offer));
    initUpdates({ mount: panel, state, ws, onTabAnswer: (answer) => dashboard.setTabAnswer('updates', answer) });
    const reads = [];
    const header = initUpdateStatus({ readStatus: () => new Promise((resolve) => reads.push(resolve)), onStatus: dashboard.noteUpdateStatus });
    t.after(() => {
        const previous = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window, document });
        try {
            header.dispose();
            dashboard.destroy();
        } finally { Object.assign(globalThis, previous); }
    });
    shown(window, 'updates');
    await settle();
    assert.deepEqual(row(), ['Not checked', true]);
    await panel.querySelector('#btn-update-primary').fire('click');
    await settle();
    dashboard.activateTab('costs');
    assert.deepEqual(row(), ['7.13.3 → 7.14.0', false]);
    const before = calls.length;
    reads.shift()(unchecked); // its snapshot was captured before the panel's check
    await settle();
    const afterLate = row();
    assert.equal(calls.length, before, 'publishing the delayed status causes no new request');
    assert.equal(reads.length, 0, 'neither reader retries to arbitrate the closed row');

    const observe = async (status) => {
        const read = header.refresh();
        reads.shift()(status);
        await read;
        return row();
    };
    const restart = await observe({ ...unchecked, update_progress: { operation_id: 'update-1', result: 'restart_required' } });
    const upToDate = await observe({ ...unchecked, warnings: [], checked_at: '2026-12-05T12:06:00Z',
        update_progress: { operation_id: 'update-1', outcome: 'applied' }, update_tx: { active: false } });
    const otherChannel = await observe({ ...unchecked, update_channel: 'stable' });
    assert.deepEqual([afterLate, restart, upToDate, otherChannel], [
        ['7.13.3 → 7.14.0', false], ['The update needs a restart that could not be requested automatically', true],
        ['Up to date · 7.13.3', true], ['Not checked', true],
    ]);
});

test('the closed Updates row keeps a checked channel during an unread panel snapshot, but follows newer installation stages', async (t) => {
    const { mount, routes, window, ws } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'qa' });
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const panel = dashboard.page.querySelector('#dashboard-panel-updates');
    const tab = dashboard.page.querySelector('[data-dashboard-tab="updates"]');
    const row = () => tab.querySelector('[data-dashboard-answer]').textContent;
    const summary = () => panel.querySelector('#updates-summary').textContent;
    const pending = deferred();
    const old = { update_channel: 'qa', current_version: '7.13.3', available: false, check_ok: null,
        warnings: ['official_status_requires_check'], update_tx: { active: false }, update_progress: {} };
    const offer = { ...old, current_version: '7.13.3', latest_version: '7.14.0', available: true, safe_to_apply: true,
        check_ok: true, checked_at: '2026-12-06T12:10:00Z', warnings: [] };
    initUpdates({ mount: panel, state, ws, onTabAnswer: (answer) => dashboard.setTabAnswer('updates', answer) });
    routes.set('/api/update/status', () => pending.promise);
    shown(window, 'updates');
    dashboard.activateTab('costs');
    dashboard.noteUpdateStatus(offer);
    pending.resolve(response(old));
    await settle();
    assert.deepEqual([summary(), row()], ['Official update status has not been checked yet.', '7.13.3 → 7.14.0']);
    const failed = deferred();
    routes.set('/api/update/status', () => failed.promise);
    dashboard.activateTab('updates');
    dashboard.activateTab('costs');
    assert.equal(row(), '7.13.3 → 7.14.0', 'a new panel read does not make a checked channel unknown');
    failed.resolve(response({ error: 'unreadable test snapshot' }, 503));
    await settle();
    assert.deepEqual([/unknown|Could not refresh/i.test(summary()), row()], [true, '7.13.3 → 7.14.0']);
    const observe = async (value) => {
        routes.set('/api/update/status', response(value));
        ws.emit('update_progress_changed');
        await settle();
        return row();
    };
    const earlier = { ...offer, checked_at: '2026-12-06T12:00:00Z' };
    const applying = { operation_id: 'test-operation', active: true, stage: 'applying', current_generation: true,
        started_at: '2026-12-06T12:11:00Z', stage_started_at: '2026-12-06T12:12:00Z' };
    assert.equal(await observe({ ...earlier, update_progress: applying }), 'Applying the update…');
    assert.equal(await observe({ ...earlier, update_progress: { operation_id: 'state_unreadable', outcome: 'unknown', current_generation: false } }),
        'Applying the update…', 'an unorderable attempt is not a later stage');
    dashboard.noteUpdateStatus({ ...offer, checked_at: '2026-12-06T12:13:00Z' });
    assert.equal(row(), 'Applying the update…', 'a check of the offer does not settle an attempt');
    const finished = { ...applying, active: false, outcome: 'applied', outcome_at: '2026-12-06T12:14:00Z' };
    const current = { ...offer, available: false, current_version: '7.14.0', checked_at: '2026-12-06T12:15:00Z', update_progress: finished };
    dashboard.noteUpdateStatus(current);
    assert.equal(row(), 'Up to date · 7.14.0');
    assert.equal(await observe({ ...earlier, update_progress: applying }), 'Up to date · 7.14.0', 'a late old stage cannot replace a settled attempt');
    const next = { ...applying, operation_id: 'test-next-operation', started_at: '2026-12-06T12:16:00Z', active: false,
        stage: 'checking', stage_started_at: '2026-12-06T12:17:00Z' };
    assert.equal(await observe({ ...earlier, update_progress: next,
        update_tx: { active: true, phase: 'pending_boot_smoke', pre_restart_smoke: 'passed' } }),
    'An update is waiting for a restart to finish');
    dashboard.destroy();
});

test('the closed Updates row keeps an attempt its executor ended, or a restart it waits for, against a late running record or an earlier snapshot; a later operation or a shown transaction still speaks', async (t) => {
    const { mount, routes, window, ws, calls } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'qa' });
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const panel = dashboard.page.querySelector('#dashboard-panel-updates');
    const row = () => dashboard.page.querySelector('[data-dashboard-tab="updates"]').querySelector('[data-dashboard-answer]').textContent;
    const offer = { update_channel: 'qa', current_version: '7.13.3', latest_version: '7.14.0', available: true, safe_to_apply: true,
        local_changes: 'absent', check_ok: true, checked_at: '2026-12-06T12:10:00Z', warnings: [], update_tx: { active: false }, update_progress: {} };
    routes.set('/api/update/status', response(offer));
    initUpdates({ mount: panel, state, ws, onTabAnswer: (answer) => dashboard.setTabAnswer('updates', answer) });
    shown(window, 'updates');
    await settle();
    dashboard.activateTab('costs');
    // The panel's late reads: each answers a status captured earlier than the header's.
    const late = async (facts) => {
        routes.set('/api/update/status', response({ ...offer, ...facts }));
        ws.emit('update_progress_changed');
        await settle();
        return row();
    };
    const restart = 'The update needs a restart that could not be requested automatically';
    // A restart record without stamps, then a late answer that read no attempt and no open transaction.
    dashboard.noteUpdateStatus({ ...offer, update_progress: { operation_id: 'op-0', active: false, result: 'restart_required' } });
    assert.deepEqual([row(), await late({ update_progress: {}, update_tx: { active: false } })], [restart, restart]);
    // The executor ends an attempt (`active: false` and its result) without a new stamp: the same moment, a further step.
    const running = { operation_id: 'op-1', active: true, stage: 'applying', current_generation: true,
        started_at: '2026-12-06T12:11:00Z', stage_started_at: '2026-12-06T12:12:00Z' };
    dashboard.noteUpdateStatus({ ...offer, update_progress: { ...running, active: false, result: 'restart_required', restart_required: true } });
    const seen = [row(), await late({ update_progress: running }), await late({ update_progress: {} }),
        await late({ update_progress: { operation_id: 'op-1', active: true, current_generation: true } })];
    assert.deepEqual(seen, [restart, restart, restart, restart],
        'neither the running record of that moment, a snapshot from before the attempt nor an unstamped running copy takes the restart back');
    // A reviewed resolution: its admission ends the next operation's executor while the transaction stays open.
    const assisted = { ...running, operation_id: 'op-2', started_at: '2026-12-06T12:20:00Z', stage_started_at: '2026-12-06T12:21:00Z' };
    dashboard.noteUpdateStatus({ ...offer, update_progress: { ...assisted, active: false, result: 'assisted_started' },
        update_tx: { active: true, phase: 'assisted_resolution' } });
    const resolving = 'A conflicting update is being resolved under review';
    assert.deepEqual([row(), await late({ update_progress: assisted })], [resolving, resolving]);
    // A later operation is not held back by the one that ended, and a transaction shown without a readable record speaks.
    const next = { operation_id: 'op-4', active: true, stage: 'applying', current_generation: true,
        started_at: '2026-12-06T12:30:00Z', stage_started_at: '2026-12-06T12:30:00Z' };
    assert.equal(await late({ update_progress: next }), 'Applying the update…');
    const reads = () => calls.filter((url) => url === '/api/update/status').length;
    const before = reads();
    assert.equal(await late({ update_progress: { operation_id: 'state_unreadable', active: false, outcome: 'unknown',
        reason: 'state_unreadable', current_generation: false }, update_tx: { active: true, phase: 'gate_blocked' } }),
    'An update attempt stopped mid-flight and needs recovery');
    assert.deepEqual([reads() - before, calls.includes('/api/update/check')], [1, false], 'the row asks for nothing: the one read is the panel\'s own');
    dashboard.destroy();
});

test('the closed Updates row keeps a failed first check and a known check against a passive or unread answer of the same channel; a healthy header reading replaces an unread one', (t) => {
    const { mount } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'costs' };
    const dashboard = initDashboard({ state });
    const row = () => dashboard.page.querySelector('[data-dashboard-tab="updates"]').querySelector('[data-dashboard-answer]').textContent;
    // What the open page publishes (updates.js render), here for a read under way or one that did not arrive.
    const page = (status, phase = '') => dashboard.setTabAnswer('updates', updateReadingForDashboard(status, updateVerdict(status, phase), phase));
    const unread = (facts = {}) => ({ warnings: ['status_error:Failed to fetch'], letter_unavailable: true, check_ok: null, checked_at: null, ...facts });
    const unchecked = { update_channel: 'qa', current_version: '7.13.3', available: false, check_ok: null,
        warnings: ['official_status_requires_check'] };
    page(unread());
    const first = row();
    dashboard.noteUpdateStatus(unchecked);
    const healed = row();
    page(unread());
    page({ ...unchecked }, 'loading');
    assert.deepEqual([first, healed, row()], ['Update status is unknown', 'Not checked', 'Not checked'],
        'an unread or loading page never takes "Not checked" back; the header\'s reading replaced the unread one');
    // The first explicit check of the channel fails: nothing older or passive of that channel takes the failure back.
    dashboard.noteUpdateStatus({ ...unchecked, check_ok: false, warnings: ['E_NETWORK'] });
    const failed = row();
    page({ ...unchecked });
    page(unread());
    assert.deepEqual([failed, row()], ['Could not check', 'Could not check']);
    // A checked channel stays through the page's own unread Check (which names no channel) and a passive read.
    const offer = { ...unchecked, latest_version: '7.14.0', available: true, safe_to_apply: true, local_changes: 'absent',
        check_ok: true, checked_at: '2026-12-06T12:10:00Z', warnings: [] };
    dashboard.noteUpdateStatus(offer);
    page(unread({ check_ok: false, checked_at: offer.checked_at }));
    page({ ...unchecked });
    assert.equal(row(), '7.13.3 → 7.14.0');
    dashboard.noteUpdateStatus({ ...offer, check_ok: false, warnings: ['E_NETWORK'] });
    assert.equal(row(), 'Could not check', 'a failed check that names the channel is that channel\'s reading');
    dashboard.destroy();
});

test('the closed Updates row orders installation readings with no attempt record to compare by when they were asked: an earlier read answering late takes no recovery back, a later one does', async (t) => {
    const { mount, routes, window, ws } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'qa' });
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const panel = dashboard.page.querySelector('#dashboard-panel-updates');
    const row = () => dashboard.page.querySelector('[data-dashboard-tab="updates"]').querySelector('[data-dashboard-answer]').textContent;
    const offer = { update_channel: 'qa', current_version: '7.13.3', latest_version: '7.14.0', available: true, safe_to_apply: true,
        local_changes: 'absent', check_ok: true, checked_at: '2026-12-06T12:10:00Z', warnings: [], update_tx: { active: false }, update_progress: {} };
    // The server's own shapes: an open transaction beside no attempt record, and beside an unreadable one (no stamps).
    const blocked = { ...offer, update_tx: { active: true, phase: 'gate_blocked' } };
    const unreadable = { ...blocked, update_progress: { operation_id: 'state_unreadable', active: false, outcome: 'unknown',
        reason: 'state_unreadable', current_generation: false } };
    const replies = [];
    routes.set('/api/update/status', () => new Promise((resolve) => replies.push(resolve)));
    initUpdates({ mount: panel, state, ws, onTabAnswer: (answer) => dashboard.setTabAnswer('updates', answer) });
    const header = initUpdateStatus({ onStatus: dashboard.noteUpdateStatus }); // reads through api_client, as in the app
    await settle();
    replies.shift()(response(offer));
    shown(window, 'updates');
    await settle();
    replies.shift()(response(offer));
    await settle();
    dashboard.activateTab('costs');
    const ask = async (reader) => {
        if (reader === 'page') shown(window, 'updates'); else void header.refresh();
        await settle();
        return replies.shift();
    };
    const answer = async (reply, status) => { reply(response(status)); await settle(); return row(); };
    const recovery = 'An update attempt stopped mid-flight and needs recovery';
    // The page asks first, the header second; the header's answer comes first and shows the open transaction.
    let page = await ask('page');
    let head = await ask('header');
    const seen = [await answer(head, blocked), await answer(page, offer), await answer(await ask('header'), offer)];
    // Reversed after an unreadable record: the page's later read shows it; the header's earlier one answers after it.
    head = await ask('header');
    page = await ask('page');
    seen.push(await answer(page, unreadable), await answer(head, offer), await answer(await ask('header'), offer));
    assert.deepEqual(seen, [recovery, recovery, '7.13.3 → 7.14.0', recovery, recovery, '7.13.3 → 7.14.0']);
    assert.equal(replies.length, 0, 'every read the row shows was asked for by its reader');
    header.dispose();
    dashboard.destroy();
});

for (const press of ['describe', 'check']) {
    test(`a first ${press} that failed with no readable answer, on the page or the version row, ends the closed row's "Not checked" for that channel only`, async (t) => {
        const { mount, routes, window, ws } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'qa' });
        const content = new NodeStub(); content.id = 'content'; mount.append(content);
        const foot = new NodeStub(); foot.className = 'sidebar-foot-meta'; mount.append(foot);
        const version = new NodeStub('span'); version.id = 'nav-version'; version.textContent = '7.13.3'; foot.append(version);
        const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
        const dashboard = initDashboard({ state });
        const panel = dashboard.page.querySelector('#dashboard-panel-updates');
        const row = () => dashboard.page.querySelector('[data-dashboard-tab="updates"]').querySelector('[data-dashboard-answer]').textContent;
        // A description writer that can still save makes the page's press the plain Check (headlineAction).
        const letter = press === 'check' ? { letter: { request: { task_id: 'describe-1', status: 'requested' } } } : {};
        const unchecked = (channel) => ({ update_channel: channel, current_version: '7.13.3', available: false, check_ok: null,
            warnings: ['official_status_requires_check'], ...letter });
        const gateway = response({ error: 'Bad gateway' }, 502);
        routes.set('/api/update/status', response(unchecked('qa')));
        routes.set('/api/update/check', gateway);
        routes.set('/api/update/description', gateway);
        initUpdates({ mount: panel, state, ws, onTabAnswer: (answer) => dashboard.setTabAnswer('updates', answer) });
        const header = initUpdateStatus({ onStatus: dashboard.noteUpdateStatus });
        shown(window, 'updates');
        await settle();
        const seen = [];
        const closed = () => { dashboard.activateTab('costs'); seen.push(row()); };
        closed();
        dashboard.activateTab('updates');
        await settle();
        const primary = panel.querySelector('#btn-update-primary');
        assert.equal(primary.dataset.action, press);
        await primary.fire('click', { target: primary });
        await settle();
        const pageSaid = panel.querySelector('#updates-summary').textContent;
        closed();
        void header.refresh(); // a passive read of the same channel does not take the failure back
        await settle();
        seen.push(row());
        // Another window chose Stable and the header reads it first: QA's failure says nothing of Stable, then or later.
        routes.set('/api/update/status', response(unchecked('stable')));
        void header.refresh();
        await settle();
        seen.push(row());
        window.dispatchEvent(new CustomEvent('ouro:language-changed'));
        seen.push(row());
        // The version row's own check of Stable fails the same way.
        mount.querySelector('#nav-version-check').dispatchEvent({ type: 'click' });
        await settle();
        seen.push(row());
        assert.deepEqual([pageSaid, seen], ['Could not check the official update channel.',
            ['Not checked', 'Could not check', 'Could not check', 'Not checked', 'Not checked', 'Could not check']]);
        header.dispose();
        dashboard.destroy();
    });
}

for (const outcome of ['queued', 'check_failed', 'unreadable']) {
    test(`late Check and describe ${outcome} cannot speak once the header's read shows the channel another window chose`, async (t) => {
        const { mount, routes, window, ws, calls, document } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
        const content = new NodeStub(); content.id = 'content'; mount.append(content);
        const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
        const dashboard = initDashboard({ state });
        const panel = dashboard.page.querySelector('#dashboard-panel-updates');
        const row = () => dashboard.page.querySelector('[data-dashboard-tab="updates"]').querySelector('[data-dashboard-answer]').textContent;
        const stable = { update_channel: 'stable', current_version: '7.13.3', available: false, check_ok: null,
            warnings: ['official_status_requires_check'] };
        const pending = deferred();
        routes.set('/api/update/status', response(stable));
        routes.set('/api/update/description', () => pending.promise);
        initUpdates({ mount: panel, state, ws, onTabAnswer: (answer) => dashboard.setTabAnswer('updates', answer) });
        const header = initUpdateStatus({ onStatus: dashboard.noteUpdateStatus });
        shown(window, 'updates');
        await settle();
        const primary = panel.querySelector('#btn-update-primary');
        const click = primary.fire('click');
        await settle();
        // No save here and no read of the page's own: only the header's read shows the new selection.
        routes.set('/api/update/status', response({ ...stable, update_channel: 'qa', check_ok: true,
            checked_at: '2026-12-06T12:05:00Z', warnings: [] }));
        await header.refresh();
        await settle();
        const held = [primary.dataset.action, primary.disabled];
        const before = calls.length;
        pending.resolve(outcome === 'unreadable' ? response({ error: 'Old receipt not readable', reason: 'task_status_unknown', task_id: 'old-press' }, 503)
            : response({ status: outcome, task_id: outcome === 'queued' ? 'old-press' : undefined,
                update: { ...stable, check_ok: false, warnings: ['OLD_CHECK_REASON'], official_tags: [{ tag: 'v7.13.9-old' }] } }));
        await click;
        await settle();
        assert.equal(/old-press|Old receipt|OLD_CHECK_REASON|v7\.13\.9-old|This check found|Description is up to date|No new update to describe|Could not check/
            .test(panel.textContent + document.body.textContent), false, 'nothing of the old reply on the page or in a toast');
        assert.deepEqual(held, ['describe', true], 'the one request still out holds the description controls');
        assert.deepEqual([primary.dataset.action, primary.disabled], ['describe', false], 'after it settles the new selection can be checked');
        dashboard.activateTab('costs');
        assert.equal(row(), 'Up to date · 7.13.3', 'the closed row says the channel the header read');
        assert.deepEqual([calls.filter((url) => url === '/api/update/description').length, calls.length - before], [1, 0],
            'a late old reply needs no extra request to reproduce or cancel it');
        header.dispose();
        dashboard.destroy();
    });
}

for (const outcome of ['queued', 'current', 'no_update', 'check_failed', 'unreadable']) {
    test(`late Check and describe ${outcome} cannot speak for a saved selection`, async (t) => {
        const { mount, window, ws, routes, calls, document } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
        const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
        const stable = { update_channel: 'stable', current_version: '7.13.3', available: false, check_ok: null,
            warnings: ['official_status_requires_check'] };
        const qa = { ...stable, update_channel: 'qa', letter_unavailable: true };
        const pending = deferred();
        routes.set('/api/update/status', response(stable));
        routes.set('/api/update/description', () => pending.promise);
        initUpdates({ mount, state, ws });
        shown(window, 'updates');
        await settle();
        const primary = mount.querySelector('#btn-update-primary');
        assert.equal(primary.dataset.action, 'describe');
        const click = primary.fire('click');
        await settle();
        routes.set('/api/update/status', response(qa));
        const card = mount.querySelector('[data-updates-settings]');
        const choice = card.querySelectorAll('[data-setting-value]').find((item) => item.dataset.settingValue === 'qa');
        await card.fire('click', { target: choice });
        await settle();
        const before = calls.length;
        pending.resolve(outcome === 'unreadable' ? response({ error: 'Old receipt not readable', reason: 'task_status_unknown', task_id: 'old-press' }, 503)
            : response({ status: outcome, task_id: outcome === 'queued' ? 'old-press' : undefined,
                update: { ...stable, check_ok: false, warnings: ['OLD_CHECK_REASON'] } }));
        await click;
        await settle();
        assert.equal(primary.dataset.action, 'describe');
        assert.equal(mount.querySelector('#updates-meta').textContent.includes('qa'), true);
        assert.equal(/old-press|Old receipt|OLD_CHECK_REASON|This check found|Description is up to date|No new update to describe/.test(document.body.textContent), false);
        assert.equal(calls.filter((url) => url === '/api/update/description').length, 1);
        assert.equal(calls.length, before, 'a late old reply needs no extra request to reproduce or cancel it');
    });
}

for (const outcome of ['queued', 'check_failed', 'unreadable']) {
    test(`late Check and describe ${outcome} cannot speak once a read shows the channel another window chose`, async (t) => {
        const { mount, window, ws, routes, calls, document } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
        const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
        const stable = { update_channel: 'stable', current_version: '7.13.3', available: false, check_ok: null,
            warnings: ['official_status_requires_check'] };
        const pending = deferred();
        routes.set('/api/update/status', response(stable));
        routes.set('/api/update/description', () => pending.promise);
        initUpdates({ mount, state, ws });
        shown(window, 'updates');
        await settle();
        const primary = mount.querySelector('#btn-update-primary');
        const click = primary.fire('click');
        await settle();
        // No save here: this tab learns of the new selection only by its next read.
        routes.set('/api/update/status', response({ ...stable, update_channel: 'qa', check_ok: true,
            checked_at: '2026-12-06T12:05:00Z', warnings: [] }));
        ws.emit('update_progress_changed');
        await settle();
        const held = [primary.dataset.action, primary.disabled];
        const before = calls.length;
        pending.resolve(outcome === 'unreadable' ? response({ error: 'Old receipt not readable', reason: 'task_status_unknown', task_id: 'old-press' }, 503)
            : response({ status: outcome, task_id: outcome === 'queued' ? 'old-press' : undefined,
                update: { ...stable, check_ok: false, warnings: ['OLD_CHECK_REASON'], official_tags: [{ tag: 'v7.13.9-old' }] } }));
        await click;
        await settle();
        assert.deepEqual(held, ['describe', true], 'the one request still out holds the description controls');
        assert.deepEqual([primary.dataset.action, primary.disabled, mount.querySelector('#updates-summary').textContent,
            mount.querySelector('#updates-meta').textContent.includes('qa')],
        ['describe', false, 'Up to date · 7.13.3', true], 'the new channel\'s check stays');
        assert.equal(/old-press|Old receipt|OLD_CHECK_REASON|v7\.13\.9-old|This check found|Description is up to date|No new update to describe/
            .test(mount.textContent + document.body.textContent), false, 'nothing of the old reply on the page or in a toast');
        assert.equal(calls.filter((url) => url === '/api/update/description').length, 1);
        assert.equal(calls.length, before, 'a late old reply needs no extra request to reproduce or cancel it');
    });
}

test('an accepted channel save redraws without losing the local Restart now action while its new status is pending', async (t) => {
    const { mount, window, document, ws, routes, calls } = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const dashboard = initDashboard({ state });
    const panel = dashboard.page.querySelector('#dashboard-panel-updates');
    const tab = dashboard.page.querySelector('[data-dashboard-tab="updates"]');
    const stable = { update_channel: 'stable', current_version: '7.13.3', check_ok: true,
        checked_at: '2026-12-05T12:00:00Z', available: false };
    routes.set('/api/update/status', response(stable));
    routes.set('/api/update/preflight', response({ merge_plan: { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) } }));
    routes.set('/api/update/apply', response({ status: 'restart_required' }));
    initUpdates({ mount: panel, state, ws, onTabAnswer: (answer) => dashboard.setTabAnswer('updates', answer) });
    shown(window, 'updates');
    await settle();
    dashboard.noteUpdateStatus({ ...stable, checked_at: '2026-12-05T12:01:00Z' });
    const replace = mount.querySelector('#btn-update-replace');
    const replacing = replace.fire('click');
    await settle();
    const dialog = document.body.querySelector('.confirm-dialog-backdrop');
    assert.ok(Boolean(dialog), 'the existing Replace confirmation is shown');
    await dialog.fire('click', { target: dialog.querySelector('[data-confirm-ok]') });
    await replacing;
    await settle();
    const read = deferred();
    routes.set('/api/update/status', () => read.promise);
    const saved = mount.querySelector('[data-updates-settings]');
    const qa = saved.querySelectorAll('[data-setting-value]').find((choice) => choice.dataset.settingValue === 'qa');
    const action = () => mount.querySelector('#btn-update-primary').dataset.action;
    const statusReads = () => calls.filter((url) => url === '/api/update/status').length;
    assert.equal(action(), 'restart', 'the Apply reply, before any status receipt, offers Restart');
    const before = statusReads();
    await saved.fire('click', { target: qa });
    dashboard.activateTab('costs');
    await settle();
    assert.match(tab.querySelector('[data-dashboard-answer]').textContent, /needs a restart/);
    const pending = [action(), statusReads() - before, mount.querySelector('#updates-meta').textContent.includes('stable')];
    read.resolve(response({ update_channel: 'qa', check_ok: null, warnings: ['official_status_requires_check'],
        update_progress: { operation_id: 'update-1', result: 'restart_required' } }));
    await settle();
    assert.deepEqual([pending, action()], [['restart', 1, false], 'restart']);
    dashboard.destroy();
});

test('the Costs row says its open meter\'s amount; its owner mark is work the limit stopped, never a meter at its limit', (t) => {
    const { mount, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    let snapshot = { spent_usd: 18, budget_limit: 100, accounting: { available: true }, main_attention: [] };
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'costs' };
    const dashboard = initDashboard({ state, stateSnapshots: { latest: () => snapshot } });
    const row = dashboard.page.querySelector('[data-dashboard-tab="costs"]');
    const mark = row.querySelector('.dashboard-row-mark');
    const said = () => [row.querySelector('[data-dashboard-answer]').textContent, mark.hidden ? '' : mark.dataset.hue];
    dashboard.setTabAnswer('costs', { text: '$100 of $100' });
    assert.deepEqual(said(), ['$100 of $100', ''], 'the meter\'s amount; a spent limit alone waits for no one');
    snapshot = { ...snapshot, main_attention: [{ task_id: 'stopped', attention_reason: 'budget' }] };
    dashboard.setTabAnswer('costs', { text: '$13 of $100' });
    assert.deepEqual(said(), ['$13 of $100', 'owner'], 'a task the limit stopped waits for the owner, whatever the meter says');
    dashboard.activateTab('logs');
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'logs' } }));
    assert.deepEqual(said(), ['$18 of $100', 'owner'], 'closed, the state\'s reading with the same mark');
    dashboard.destroy();
});

// ---- Costs › Subscriptions: the passive quota read --------------------------------------------------------------

const NOW = Date.parse('2026-11-11T12:00:00Z');
const inHours = (hours) => new Date(NOW + hours * 3_600_000).toISOString();
const profile = (harness, id, name, enabled = true) => ({ profile: { harness_id: harness, profile_id: id, display_name: name, enabled }, status: {}, identity: {} });
const windowOf = (harness, id, used, resets) => ({ subject: { harness, subject_id: id }, freshness: 'fresh', constraints: [{ id: 'w', used_ratio: used, resets_at: resets }] });
const passive = (overrides = {}) => ({
    view: 'quota', reads: { catalog: 'not_read', accounts: 'ok', quota: 'ok' }, read_errors: [], quota_absences: [],
    profiles: { profiles: [profile('codex', 'work', 'Work'), profile('codex', 'home', 'Home'), profile('codex', 'old', 'Old', false),
        profile('claude', 'max', 'Max plan')] },
    quota: [windowOf('codex', 'work', 0.2, inHours(2)), windowOf('codex', 'home', 1, inHours(5)), windowOf('claude', 'max', 0.8, inHours(30))],
    ...overrides,
});

test('Subscriptions: one door per kind of account in counted facts (never an average), then Accounts and keys', () => {
    const general = (meta) => ({ path: 'accounts', name: 'Accounts and keys', meta, value: '', tone: '', harness: '' });
    const doors = subscriptionDoors(passive(), { nowMs: NOW });
    assert.deepEqual(doors, [
        { path: 'accounts/codex', name: 'Codex', harness: 'codex', value: '1 of 2 have room', tone: '',
            meta: '2 in rotation · 1 at the limit · next reset in 5h · 1 out of rotation' },
        { path: 'accounts/claude', name: 'Claude Code', harness: 'claude', value: 'Has room', tone: '', meta: '1 in rotation' },
        general('Sign in, add an account or take one out of rotation.'),
    ]);
    assert.doesNotMatch(JSON.stringify(doors), /%/, 'no share of several accounts is said, so none is averaged');
    // Every account of a kind at its limit is the owner's to read (amber); the first to return is named.
    const spent = subscriptionDoors(passive({ quota: [windowOf('codex', 'work', 1, inHours(9)), windowOf('codex', 'home', 1, inHours(5)),
        windowOf('claude', 'max', 1, inHours(30))] }), { nowMs: NOW });
    assert.deepEqual(spent.slice(0, 2).map(({ value, tone, meta }) => [value, tone, meta]), [
        ['0 of 2 have room', 'warn', '2 in rotation · 2 at the limit · next reset in 5h · 1 out of rotation'],
        ['At its limit', 'warn', '1 in rotation · next reset in 30h']]);
    // An account whose window was not observed is counted as not checked, never as having room; so is a full window
    // whose reset has passed ("availability not proven").
    const partial = subscriptionDoors(passive({ quota: [windowOf('codex', 'work', 0.2, inHours(2))] }), { nowMs: NOW });
    assert.deepEqual(partial.slice(0, 2).map(({ value, tone, meta }) => [value, tone, meta]), [
        ['1 of 2 have room', '', '2 in rotation · 1 not checked · 1 out of rotation'], ['Usage not checked', '', '1 in rotation']]);
    const stale = subscriptionDoors(passive({ quota: [windowOf('codex', 'work', 0.2, inHours(2)), windowOf('codex', 'home', 1, inHours(-1)),
        windowOf('claude', 'max', 1, inHours(-1))] }), { nowMs: NOW });
    assert.deepEqual(stale.slice(0, 2).map(({ value, tone, meta }) => [value, tone, meta]), [
        ['1 of 2 have room', '', '2 in rotation · 1 not checked · 1 out of rotation'], ['Usage not checked', '', '1 in rotation']]);
    // A quota that was not read licenses no usage claim; a kind with every account out of rotation says so.
    assert.deepEqual(subscriptionDoors(passive({ reads: { catalog: 'not_read', accounts: 'ok', quota: 'failed' } }), { nowMs: NOW })
        .slice(0, 2).map(({ value, meta }) => [value, meta]), [['Limits not checked', '2 in rotation · 1 out of rotation'], ['Limits not checked', '1 in rotation']]);
    assert.deepEqual(subscriptionDoors(passive({ profiles: { profiles: [profile('cursor', 'c', 'C', false)] }, quota: [] }), { nowMs: NOW })[0],
        { path: 'accounts/cursor', name: 'Cursor', harness: 'cursor', value: 'None in rotation', tone: '', meta: '1 out of rotation' });
    // A roster that was not read lists no account.
    for (const unread of [passive({ reads: { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' }, profiles: {}, quota: [] }),
        passive({ reads: { catalog: 'not_read', accounts: 'failed', quota: 'ok' } })]) {
        assert.deepEqual(subscriptionDoors(unread, { nowMs: NOW }), [general('The accounts could not be read now.')]);
    }
    assert.deepEqual(subscriptionDoors(null, { transportError: 'HTTP 502' }).map((door) => door.meta), ['The accounts could not be read now.']);
    assert.deepEqual(subscriptionDoors(passive({ profiles: { profiles: [] }, quota: [] }), { nowMs: NOW }).map((door) => door.meta), ['No subscription account yet.']);
});

test('Subscriptions: an account Google refuses where it runs takes no turn and has no room, said apart from the owner\'s switch (#793)', () => {
    // Claudexor #793, synthetic: Google refuses "abroad" where the engine runs, typed on its own status; "home" has room.
    const refused = { availability: 'available', verification: 'failed', verification_source: 'vendor', verification_reason: 'unsupported_location',
        detail: 'Your current account is not eligible for Antigravity, because it is not currently available in your location.' };
    const agy = (id, name, status = {}, enabled = true) => ({ profile: { harness_id: 'agy', profile_id: id, display_name: name, enabled },
        status: { harness_id: 'agy', profile_id: id, ...status }, identity: {} });
    const doors = subscriptionDoors(passive({ profiles: { profiles: [agy('home', 'Home'), agy('abroad', 'Abroad', refused),
        agy('spare', 'Spare', refused, false)] }, quota: [windowOf('agy', 'home', 0.3, inHours(4))],
        quota_absences: [{ subject: { harness: 'agy', subject_id: 'abroad' }, reason: 'refresh_failed', detail: refused.detail }] }), { nowMs: NOW });
    assert.deepEqual(doors[0], { path: 'accounts/agy', name: 'Antigravity', harness: 'agy', value: 'Has room', tone: '',
        meta: '1 in rotation · 1 unavailable in this location · 1 out of rotation' });
    // Alone it leaves none in rotation, and its failed usage read is no measurement of room.
    const alone = subscriptionDoors(passive({ profiles: { profiles: [agy('abroad', 'Abroad', refused)] }, quota: [] }), { nowMs: NOW });
    assert.deepEqual([alone[0].value, alone[0].tone, alone[0].meta], ['None in rotation', '', '1 unavailable in this location']);
});

test('Subscriptions count a failed sign-in as Accounts does: waiting for its owner, never in rotation or room by its older window (#793)', () => {
    // Synthetic Antigravity accounts: two signed in, one Google refuses where the engine runs, one whose sign-in expired.
    const typed = { availability: 'available', verification: 'failed', verification_source: 'vendor', verification_reason: 'unsupported_location',
        detail: 'Your current account is not eligible for Antigravity, because it is not currently available in your location.' };
    const untyped = { availability: 'available', verification: 'failed', verification_source: 'vendor', detail: typed.detail };
    const expired = { availability: 'unavailable', verification: 'failed', verification_source: 'vendor', detail: 'Session expired.' };
    const passed = { availability: 'available', verification: 'passed', verification_source: 'vendor' };
    const agy = (id, status, enabled = true) => ({ profile: { harness_id: 'agy', profile_id: id, display_name: id, enabled },
        status: { harness_id: 'agy', profile_id: id, ...status }, identity: {} });
    const quota = [windowOf('agy', 'home', 0.3, inHours(4)), windowOf('agy', 'work', 1, inHours(6)), windowOf('agy', 'lapsed', 0.1, inHours(3))];
    const mixed = passive({ profiles: { profiles: [agy('home', passed), agy('work', passed), agy('abroad', typed), agy('lapsed', expired)] }, quota });
    const [door] = subscriptionDoors(mixed, { nowMs: NOW });
    assert.deepEqual([door.value, door.tone, door.meta], ['1 of 2 have room', '',
        '2 in rotation · 1 at the limit · next reset in 6h · 1 unavailable in this location · 1 needs sign-in']);
    const { words } = quotaBars(accountRows(mixed), mixed);
    for (const fact of ['2 in rotation', '1 unavailable in this location', '1 needs sign-in']) assert.ok(words.includes(fact), words);
    // The expired account's window stays its own reading; only this summary no longer counts it as room.
    assert.match(quotaSummary(quota, 'agy', 'lapsed', { nowMs: NOW }).label, /^10% used/);
    // Google's words without the type (an older engine) are an ordinary failed sign-in; an unknown login stays in rotation,
    // not checked, and a switched-off account stays out of rotation whatever its sign-in.
    const plain = passive({ profiles: { profiles: [agy('home', passed), agy('fresh', { availability: 'unknown', verification: 'not_run' }),
        agy('abroad', untyped), agy('lapsed', expired), agy('spare', expired, false)] }, quota });
    assert.deepEqual(subscriptionDoors(plain, { nowMs: NOW }).slice(0, 1).map(({ value, meta }) => [value, meta]),
        [['1 of 2 have room', '2 in rotation · 1 not checked · 2 need sign-in · 1 out of rotation']]);
});

test('Subscriptions: a failed token or key check takes no turn and asks for no native sign-in (#793)', () => {
    // Only config_dir_login supports native login. An older engine may name no kind at all.
    const failed = { availability: 'unavailable', verification: 'failed', verification_source: 'vendor', detail: 'Session expired.' };
    const passed = { availability: 'available', verification: 'passed', verification_source: 'vendor' };
    const claude = (id, kind, status, enabled = true) => ({ profile: { harness_id: 'claude', profile_id: id, display_name: id, enabled,
        ...(kind ? { credential_kind: kind } : {}) }, status: { harness_id: 'claude', profile_id: id, ...status }, identity: {} });
    const quota = [windowOf('claude', 'max', 0.4, inHours(3)), windowOf('claude', 'key', 0.1, inHours(4)), windowOf('claude', 'token', 0.1, inHours(5))];
    const mixed = passive({ profiles: { profiles: [
        claude('max', 'config_dir_login', passed), claude('key', 'api_key', failed), claude('token', 'oauth_token', failed),
        claude('lapsed', 'config_dir_login', failed), claude('legacy', '', failed), claude('spare', 'api_key', failed, false)] }, quota });
    assert.deepEqual(subscriptionDoors(mixed, { nowMs: NOW }).slice(0, 1).map(({ value, meta }) => [value, meta]),
        [['Has room', '1 in rotation · 2 need sign-in · 2 failed verification · 1 out of rotation']]);
    // The window stays the account's own reading, even though it can no longer count as room.
    assert.match(quotaSummary(quota, 'claude', 'key', { nowMs: NOW }).label, /^10% used/);
});

test('Costs reads subscriptions only through the passive view, on show and Refresh, and its doors open Accounts with a way back', async (t) => {
    const { mount, routes, window, calls } = setup(t);
    const opened = [];
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/settings', response({ TOTAL_BUDGET: 200, OUROBOROS_PER_TASK_COST_USD: 50, OUROBOROS_CONSCIOUSNESS_DAILY_USD: 20 }));
    routes.set('/api/consciousness', response({ enabled: true, spent_24h_usd: 1, daily_usd: 20 }));
    // The tab reads against the real clock: these windows end after it.
    const ahead = (hours) => new Date(Date.now() + hours * 3_600_000).toISOString();
    routes.set('/api/claudexor/status?view=quota', response(passive({ quota: [windowOf('codex', 'work', 0.2, ahead(2)),
        windowOf('codex', 'home', 1, ahead(5)), windowOf('claude', 'max', 0.8, ahead(30))] })));
    initCosts({ mount, state: { activePage: 'dashboard' }, openSettings: (path, options) => { opened.push([path, options]); },
        openDashboardTab: (tab) => { opened.push([tab]); } });
    const block = mount.querySelector('.costs-subscriptions');
    assert.match(block.textContent, /Subscriptions/);
    assert.equal(calls.some((url) => url.startsWith('/api/claudexor')), false, 'nothing is read before the tab is shown');
    shown(window, 'costs');
    await settle();
    shown(window, 'logs');
    window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings' } }));
    await settle();
    mount.querySelector('#btn-refresh-costs').fire('click');
    await settle();
    assert.deepEqual(calls.filter((url) => url.startsWith('/api/claudexor')), ['/api/claudexor/status?view=quota', '/api/claudexor/status?view=quota'],
        'the passive view alone, on show and on Refresh; a save elsewhere reads none');
    const doors = block.querySelectorAll('[data-costs-account]');
    assert.deepEqual(doors.map((door) => door.dataset.costsAccount), ['accounts/codex', 'accounts/claude', 'accounts']);
    // Each door leads with its glyph and says its value before its chevron; the general door has no value to say.
    assert.deepEqual(doors.map((door) => [door.hasAttribute('data-lead'), Boolean(door.querySelector('.dashboard-settings-glyph')),
        door.querySelector('.settings-row-value')?.textContent ?? null]), [[true, true, '1 of 2 have room'], [true, true, 'Has room'], [true, true, null]]);
    await block.fire('click', { target: doors[0] });
    await block.fire('click', { target: doors[2] });
    assert.deepEqual(opened, [['accounts/codex', undefined], ['accounts', undefined]], 'links need no return callback');
    doors[0].focus();
    shown(window, 'costs');
    await settle();
    assert.equal(block.querySelector('[data-costs-account="accounts/codex"]'), doors[0], 'return refresh retains the pressed row');
    assert.equal(document.activeElement, doors[0], 'its focus survives the asynchronous answer');
    // A read that fails keeps the one door, saying why.
    routes.set('/api/claudexor/status?view=quota', response({ error: 'down' }, 502));
    mount.querySelector('#btn-refresh-costs').fire('click');
    await settle();
    assert.deepEqual(block.querySelectorAll('[data-costs-account]').map((door) => [door.dataset.costsAccount, door.querySelector('.ui-row-meta').textContent]),
        [['accounts', 'The accounts could not be read now.']]);
    assert.equal(document.activeElement, doors[2], 'a vanished account returns to its surviving Accounts anchor');
    const elsewhere = mount.querySelector('#btn-refresh-costs');
    elsewhere.focus();
    shown(window, 'costs');
    await settle();
    assert.equal(document.activeElement, elsewhere, 'a refresh does not take focus from elsewhere');
});

test('Costs › Subscriptions whose status body never comes ends at the status reads\' lifetime as a read that failed; Refresh reads anew', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // before the fixture, so the timers it keeps are these
    const { mount, routes, window } = setup(t);
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/settings', response({ TOTAL_BUDGET: 200, OUROBOROS_PER_TASK_COST_USD: 50, OUROBOROS_CONSCIOUSNESS_DAILY_USD: 20 }));
    routes.set('/api/consciousness', response({ enabled: true, spent_24h_usd: 1, daily_usd: 20 }));
    // The engine answered the request and its body never comes, abort or not: a stalled read, not a host that is offline.
    let bodies = 0;
    routes.set('/api/claudexor/status?view=quota', async () => ({ ok: true, status: 200,
        json: () => { bodies += 1; return new Promise(() => {}); } }));
    initCosts({ mount, state: { activePage: 'dashboard' }, openSettings() {}, openDashboardTab() {} });
    const block = mount.querySelector('.costs-subscriptions');
    const doors = () => block.querySelectorAll('[data-costs-account]').map((door) => [door.dataset.costsAccount,
        door.querySelector('.ui-row-meta').textContent]);
    shown(window, 'costs');
    await settle();
    t.mock.timers.tick(STATUS_READ_LIFETIME_MS - 1);
    await settle();
    assert.deepEqual([bodies, doors()], [1, []], 'within its lifetime the read is still out');
    assert.match(block.querySelector('[data-costs-subscriptions]').textContent, /Reading/);
    t.mock.timers.tick(1);
    await settle();
    assert.deepEqual(doors(), [['accounts', 'The accounts could not be read now.']],
        'at its lifetime it is a read that failed, said as such: no engine is called stopped');
    routes.set('/api/claudexor/status?view=quota', response(passive()));
    mount.querySelector('#btn-refresh-costs').fire('click');
    await settle();
    assert.deepEqual(doors().map(([path]) => path), ['accounts/codex', 'accounts/claude', 'accounts'], 'Refresh reads anew');
});

test('Costs › Subscriptions cancels its old quota body on Refresh and on either exit without painting it', async (t) => {
    const { mount, routes, window } = setup(t);
    const state = { activePage: 'dashboard' };
    routes.set('/api/settings', response({}));
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/consciousness', response({}));
    const pending = [];
    routes.set('/api/claudexor/status?view=quota', (_url, { signal }) => {
        const body = deferred();
        pending.push({ signal, ...body });
        return { ok: true, status: 200, json: () => body.promise };
    });
    initCosts({ mount, state });
    const doors = () => mount.querySelectorAll('[data-costs-account]').map((door) => door.dataset.costsAccount);
    const noAccounts = passive({ profiles: { profiles: [] }, quota: [] });
    shown(window, 'costs');
    await settle();
    const [old] = pending;
    assert.equal(old.signal.aborted, false);
    await mount.querySelector('#btn-refresh-costs').fire('click');
    assert.equal(old.signal.aborted, true, 'Refresh released the old transport while its body was pending');
    assert.equal(pending.length, 2);
    pending[1].resolve(passive());
    old.resolve(noAccounts);  // a body reader that ignores abort
    await settle();
    const expected = ['accounts/codex', 'accounts/claude', 'accounts'];
    assert.deepEqual(doors(), expected);

    for (const leave of [() => shown(window, 'logs'), () => {
        state.activePage = 'chat';
        window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } }));
    }]) {
        shown(window, 'costs');
        await settle();
        const latest = pending.at(-1);
        assert.equal(latest.signal.aborted, false);
        leave();
        assert.equal(latest.signal.aborted, true, 'leaving Costs frees the transport');
        latest.resolve(noAccounts);
        await settle();
        assert.deepEqual(doors(), expected, 'the hidden panel keeps its last completed read');
    }
});

test('Costs › Subscriptions resumes an unfinished read when Dashboard is shown again', async (t) => {
    const { mount, routes, window } = setup(t);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'costs' };
    routes.set('/api/settings', response({}));
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/consciousness', response({}));
    const pending = [];
    routes.set('/api/claudexor/status?view=quota', (_url, { signal }) => {
        const body = deferred();
        pending.push({ signal, ...body });
        return { ok: true, status: 200, json: () => body.promise };
    });
    initCosts({ mount, state });
    const host = mount.querySelector('[data-costs-subscriptions]');
    const doors = () => mount.querySelectorAll('[data-costs-account]').map((door) => door.dataset.costsAccount);
    shown(window, 'costs');
    await settle();
    assert.equal(pending.length, 1);
    assert.match(host.textContent, /Reading…/);

    state.activePage = 'chat';
    window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } }));
    assert.equal(pending[0].signal.aborted, true, 'leaving Dashboard still releases the transport');
    assert.match(host.textContent, /Reading…/, 'the cancelled first read has not replaced its placeholder');

    state.activePage = 'dashboard';
    window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    await settle();
    assert.equal(pending.length, 2, 'the page return starts one fresh read as it ends, without a subtab event');
    pending[1].resolve(passive({ profiles: { profiles: [] }, quota: [] }));
    await settle();
    assert.deepEqual(doors(), ['accounts']);
    assert.doesNotMatch(host.textContent, /Reading…/);

    pending[0].resolve(passive());
    await settle();
    assert.deepEqual(doors(), ['accounts'], 'the abandoned answer cannot repaint the resumed read');
});

// The Dashboard and Costs together, as app.js mounts them. The sheets draw one column's list over a hidden pane and a page
// opened as a level in it (ui.css @container sectionplace), which `getClientRects` stands for here as the existing tests do;
// the Costs page inside the pane has a box exactly while the pane has.
function costsInDashboard(t, { twoPanes = false, ws = undefined } = {}) {
    const { mount, routes, window, calls } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.appendChild(content);
    window.CSS = { supports: () => twoPanes };
    routes.set('/api/settings', response({}));
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/consciousness', response({}));
    const pending = [];
    routes.set('/api/claudexor/status?view=quota', (_url, { signal }) => {
        const body = deferred();
        pending.push({ signal, ...body });
        return { ok: true, status: 200, json: () => body.promise };
    });
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs' };
    const layers = new Map();
    const dashboard = initDashboard({ state, ws, layers: { push: (layer) => layers.set(layer.id, layer), remove: (id) => layers.delete(id) } });
    const panes = dashboard.page.querySelector('.dashboard-panels');
    panes.getClientRects = () => (twoPanes || dashboard.page.dataset.sectionView === 'page' ? [{ width: 390 }] : []);
    // Its Refresh goes to the band as app.js hands it over; a browser reflects the hook's dataset into the attribute the
    // band reads, which the stub does not, so the hand-over writes it too.
    const setControls = (tab, node) => { node.setAttribute('data-dashboard-controls', tab); dashboard.setControls(tab, node); };
    const costs = initCosts({ mount: dashboard.page.querySelector('#dashboard-panel-costs'), state, ws, openSettings() {}, openDashboardTab() {}, setControls });
    dashboard.page.querySelector('#page-costs').getClientRects = () => (state.dashboardActiveSubtab === 'costs' ? panes.getClientRects() : []);
    const list = dashboard.page.querySelector('.dashboard-tabs');
    const open = () => list.fire('click', { target: list.querySelector('[data-dashboard-tab="costs"]') });
    const doors = () => mount.querySelectorAll('[data-costs-account]').map((door) => door.dataset.costsAccount);
    return { dashboard, layers, pending, window, state, open, doors, calls, routes, costs };
}

test('Costs › Subscriptions ends its pending read when one column’s Back leaves Costs, and reads anew when it is opened', async (t) => {
    const { dashboard, layers, pending, open, doors } = costsInDashboard(t);
    for (const how of ['Back', 'Back again']) {
        const before = pending.length;
        await open();
        await settle();
        assert.equal(pending.length, before + 1, `${how}: opening Costs reads`);
        assert.equal(layers.has('dashboard-level'), true, 'Costs is a level of the one column');
        const read = pending.at(-1);
        assert.equal(read.signal.aborted, false);
        layers.get('dashboard-level').onClose();
        assert.equal(dashboard.page.dataset.sectionView, 'auto', `${how}: the list is back`);
        assert.equal(read.signal.aborted, true, `${how}: Costs is hidden, so its read is released as it is when another tab is chosen`);
    }
    await open();
    await settle();
    const [first, second, third] = pending;
    assert.equal(pending.length, 3, 'each opening starts its own read; none inherits the one left behind');
    third.resolve(passive({ profiles: { profiles: [] }, quota: [] }));
    first.resolve(passive());
    second.resolve(passive());  // bodies that ignore their abort
    await settle();
    assert.deepEqual(doors(), ['accounts'], 'only the read of this showing paints');
    dashboard.destroy();
});

test('Costs › Subscriptions reads anew when one column’s Dashboard returns with Costs open, and nothing when it returns as its list', async (t) => {
    const { dashboard, layers, pending, window, state, open, doors } = costsInDashboard(t);
    const show = (page) => {
        state.activePage = page;
        window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } }));
    };
    await open();
    await settle();
    assert.equal(pending.length, 1, 'opening Costs reads');
    show('chat');
    assert.equal(pending[0].signal.aborted, true, 'Chat in front releases the read');
    show('dashboard');
    await settle();
    assert.equal(dashboard.page.dataset.sectionView, 'page', 'one column: the Dashboard stands as it was left, on Costs');
    assert.equal(layers.has('dashboard-level'), true, 'with the way back to its list');
    assert.equal(pending.length, 2, 'and Costs reads anew, once, as a new showing');
    layers.get('dashboard-level').onClose();
    assert.equal(pending[1].signal.aborted, true, 'one column’s Back releases the read');
    show('chat');
    show('dashboard');
    await settle();
    assert.equal(pending.length, 2, 'a list that returns after Back reads nothing either');
    await open();
    await settle();
    assert.equal(pending.length, 3, 'each opening starts its own read');
    pending[2].resolve(passive({ profiles: { profiles: [] }, quota: [] }));
    pending[0].resolve(passive());
    pending[1].resolve(passive());  // bodies that ignore their abort
    await settle();
    assert.deepEqual(doors(), ['accounts'], 'only the read of this showing paints');
    dashboard.destroy();
});

test('Costs › Subscriptions reads nothing while the arrow keys only select Costs in one column’s list, and reads when a press opens it', async (t) => {
    const { dashboard, pending, state, open } = costsInDashboard(t);
    const list = dashboard.page.querySelector('.dashboard-tabs');
    // One ArrowDown from Activity, Logs and Consciousness reaches Costs, which the list selects without opening its page.
    for (const row of list.querySelectorAll('[data-dashboard-tab]').slice(0, 3)) await list.fire('keydown', { target: row, key: 'ArrowDown', preventDefault() {} });
    await settle();
    assert.deepEqual([state.dashboardActiveSubtab, dashboard.page.dataset.sectionView], ['costs', 'auto'], 'the keys chose Costs on the list, not its page');
    assert.equal(pending.length, 0, 'a page that is not drawn reads nothing');
    await open();
    await settle();
    assert.equal(pending.length, 1, 'the press that opens the page reads');
    dashboard.destroy();
});

test('Costs › Subscriptions resumes at once when Dashboard returns with Costs beside its list, with no subtab event', async (t) => {
    const { dashboard, pending, window, state, doors } = costsInDashboard(t, { twoPanes: true });
    const announced = [];
    window.addEventListener('ouro:dashboard-subtab-shown', (event) => announced.push(event.detail.tab));
    dashboard.activateTab('costs');
    await settle();
    assert.deepEqual([pending.length, announced], [1, ['costs']]);
    state.activePage = 'chat';
    window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } }));
    assert.equal(pending[0].signal.aborted, true, 'leaving the Dashboard releases the read');
    state.activePage = 'dashboard';
    window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    await settle();
    assert.equal(pending.length, 2, 'the page keeps its box beside the list: the return reads as it ends');
    assert.deepEqual(announced, ['costs'], 'and no tab was announced for it');
    pending[1].resolve(passive({ profiles: { profiles: [] }, quota: [] }));
    pending[0].resolve(passive());
    await settle();
    assert.deepEqual(doors(), ['accounts'], 'only the read of this showing paints');
    dashboard.destroy();
});

test('Costs › Subscriptions keeps its read while its page is on screen and ends it only when Costs’ own page is hidden', async (t) => {
    const two = costsInDashboard(t, { twoPanes: true });
    two.dashboard.activateTab('costs');
    await settle();
    assert.equal(two.pending.length, 1);
    two.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-hidden', { detail: { tab: 'logs' } }));
    assert.equal(two.pending[0].signal.aborted, false, 'another tab’s page hidden is not Costs’ page');
    two.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-hidden', { detail: { tab: 'costs' } }));
    assert.equal(two.pending[0].signal.aborted, true, 'Costs’ own page hidden ends the read');
    two.dashboard.destroy();
});

test('a Dashboard page that loses its box while the Dashboard stays is announced hidden, once, and never when the Dashboard itself is left', async (t) => {
    const { dashboard, layers, window, state, pending } = costsInDashboard(t);
    const hidden = [];
    window.addEventListener('ouro:dashboard-subtab-hidden', (event) => hidden.push(event.detail.tab));
    dashboard.activateTab('costs');
    await settle();
    assert.deepEqual(hidden, [], 'a page with its box is not hidden');
    layers.get('dashboard-level').onClose();  // one column's Back: the list takes the page's place
    dashboard.setControls('logs', new NodeStub());  // any later repaint of the list
    assert.deepEqual(hidden, ['costs'], 'announced once, for the page that was open');
    assert.equal(pending[0].signal.aborted, true);
    dashboard.activateTab('costs');
    dashboard.page.querySelector('.dashboard-panels').getClientRects = () => [];
    state.activePage = 'chat';
    window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } }));
    assert.deepEqual(hidden, ['costs'], 'leaving the Dashboard is the page event’s to announce');
    dashboard.destroy();
});

// ---- Costs: every read waits for a drawn page and ends with it -------------------------------------------------------
// What Costs asks when it is shown, by address; the answers the tests give carry a transport signal and a body to resolve.
const COSTS = { totals: '/api/cost-breakdown', period: '/api/cost-breakdown?period=24h', settings: '/api/settings',
    allowance: '/api/consciousness', quota: '/api/claudexor/status?view=quota' };
const asked = (calls) => Object.values(COSTS).map((url) => calls.filter((call) => call === url).length);
// Whether each read's transport was ended: false while it is out, true once ended; a request sent with no way to end it, or
// never sent, says so.
const ended = (reads) => reads.map((read) => (!read ? 'not sent' : read.signal ? read.signal.aborted : 'no signal'));
const totalsBody = (spent) => ({ accounting: { available: true, settled_usd: spent, confirmed_usd: spent, estimated_usd: 0, reserved_usd: 0,
    unresolved_upper_bound_usd: 0, unknown_unmetered: 0, limit_usd: 100, cost_final: true }, total_calls: 1 });
const periodBody = (model) => ({ period: { available: true, models: [{ model, calls: 1, cost: 1 }], cache_writes: [] } });
const allowanceBody = (spent) => ({ enabled: true, spent_24h_usd: spent, daily_usd: 10 });
function heldReads(routes, urls) {
    const held = Object.fromEntries(urls.map((url) => [url, []]));
    for (const url of urls) {
        routes.set(url, (_url, { signal }) => {
            const body = deferred();
            held[url].push({ signal, ...body });
            return { ok: true, status: 200, json: () => body.promise };
        });
    }
    return held;
}
const arrowsToCosts = async (dashboard) => {
    const list = dashboard.page.querySelector('.dashboard-tabs');
    for (const row of list.querySelectorAll('[data-dashboard-tab]').slice(0, 3)) await list.fire('keydown', { target: row, key: 'ArrowDown', preventDefault() {} });
};

test('Costs starts none of its reads while the arrow keys only select it in one column’s list, and the press that opens it starts each once', async (t) => {
    const { dashboard, calls, state, open } = costsInDashboard(t);
    const base = calls.length;
    await arrowsToCosts(dashboard);
    await settle();
    assert.deepEqual([state.dashboardActiveSubtab, dashboard.page.dataset.sectionView], ['costs', 'auto'], 'the keys chose Costs on the list, not its page');
    assert.deepEqual(asked(calls.slice(base)), [0, 0, 0, 0, 0], 'a page that is not drawn asks for no totals, no 24 hours, no limits, no allowance and no subscriptions');
    await open();
    await settle();
    assert.deepEqual(asked(calls.slice(base)), [1, 1, 1, 1, 1], 'the press that opens the page asks for each once');
    dashboard.destroy();
});

test('Costs ends every read it has out when one column’s Back hides it, so no late answer paints, and each opening reads anew', async (t) => {
    const { dashboard, layers, pending, routes, open, doors } = costsInDashboard(t);
    const held = heldReads(routes, [COSTS.totals, COSTS.period, COSTS.allowance]);
    const reads = (at) => [held[COSTS.totals][at], held[COSTS.period][at], held[COSTS.allowance][at], pending[at]];
    const painted = () => ['#cost-spent', '#costs-allowance-spent', '.costs-period-models'].map((selector) => dashboard.page.querySelector(selector).textContent).concat([doors()]);
    const back = () => layers.get('dashboard-level').onClose();
    // The first showing ends at Back: its four transports are released and its bodies come too late to paint.
    await open();
    await settle();
    const first = reads(0);
    assert.deepEqual(ended(first), [false, false, false, false], 'opened, the page has its four reads out, each with its own transport to end');
    back();
    assert.deepEqual(ended(first), [true, true, true, true], 'Back ends every one of them, not the subscriptions alone');
    first[0].resolve(totalsBody(11)); first[1].resolve(periodBody('late/first')); first[2].resolve(allowanceBody(1)); first[3].resolve(passive());
    await settle();
    assert.deepEqual(painted(), ['Reading…', 'Reading…', '', []], 'a page that was left paints no answer that comes after');
    // A second showing, ended by Back, and a third: whatever the earlier one answers, however late, the third's stands.
    await open();
    await settle();
    const second = reads(1);
    back();
    await open();
    await settle();
    const third = reads(2);
    assert.deepEqual([ended(second), ended(third)], [[true, true, true, true], [false, false, false, false]], 'each opening reads anew');
    third[0].resolve(totalsBody(7)); third[1].resolve(periodBody('current/model')); third[2].resolve(allowanceBody(2));
    third[3].resolve(passive({ profiles: { profiles: [] }, quota: [] }));
    await settle();
    const current = painted();
    assert.deepEqual(current, [costDashboardPresentation(totalsBody(7)).spent,
        allowancePresentation(normalizeConsciousness(allowanceBody(2))).meter.spent, current[2], ['accounts']]);
    assert.match(current[2], /current\/model/);
    second[0].resolve(totalsBody(99)); second[1].resolve(periodBody('stale/model')); second[2].resolve(allowanceBody(9)); second[3].resolve(passive());
    await settle();
    assert.deepEqual(painted(), current, 'an earlier showing paints nothing over the one on screen');
    dashboard.destroy();
});

test('Costs reads each of its reads at once when two columns show it, and its visible Refresh reads again at once', async (t) => {
    const { dashboard, calls } = costsInDashboard(t, { twoPanes: true });
    const base = calls.length;
    dashboard.activateTab('costs');
    await settle();
    assert.deepEqual(asked(calls.slice(base)), [1, 1, 1, 1, 1], 'beside its list the page asks for all five as it is shown');
    await dashboard.page.querySelector('#btn-refresh-costs').fire('click');
    await settle();
    assert.deepEqual(asked(calls.slice(base)), [2, 2, 1, 2, 2], 'Refresh asks again for the totals, the 24 hours, the allowance and the subscriptions; the limits are not its');
    dashboard.destroy();
});

test('Costs’ Refresh stands in the band’s page column as a word, only while Costs is the page; a card keeps only its own door', async (t) => {
    // Owner 27.11.2026 (#4373 item 3): the action for the whole page is apart from the way to one figure's page.
    const { dashboard, calls } = costsInDashboard(t, { twoPanes: true });
    const header = dashboard.page.querySelector('.app-page-header');
    const refresh = header.querySelector('#btn-refresh-costs');
    assert.equal(refresh?.parentElement, header.querySelector('.section-lead-page'), 'the page column of the band holds Refresh (dashboard.js setControls)');
    assert.deepEqual(['btn', 'btn-default', 'costs-refresh', 'btn-sm'].map((name) => refresh.classList.contains(name)), [true, true, true, false],
        'the header\'s button, as Logs\' Clear, never the small one (the classes in any order)');
    assert.deepEqual([refresh.textContent, refresh.getAttribute('aria-label'), refresh.dataset.dashboardControls], ['Refresh', null, 'costs'],
        'a visible word, the band\'s control of Costs');
    const body = dashboard.page.querySelector('#page-costs');
    assert.equal(body.querySelector('#btn-refresh-costs'), null, 'the tab body holds no Refresh of its own');
    assert.deepEqual(body.querySelectorAll('.costs-meter-head').flatMap((head) => head.querySelectorAll('button')).map((button) => button.getAttribute('aria-label')), ['Open Consciousness'],
        'a meter\'s head keeps only the door to its own figure\'s page');
    assert.deepEqual([refresh.hidden, header.hasAttribute('data-controls')], [true, false], 'another page is open: no Refresh of Costs in its band');
    dashboard.activateTab('costs');
    await settle();
    assert.deepEqual([refresh.hidden, header.hasAttribute('data-controls')], [false, true], 'Costs is the page: its Refresh shows');
    const base = calls.length;
    await refresh.fire('click');
    await settle();
    assert.deepEqual(asked(calls.slice(base)), [1, 1, 0, 1, 1], 'the press reads the page again from the band');
    dashboard.activateTab('activity');
    assert.deepEqual([refresh.hidden, header.hasAttribute('data-controls')], [true, false], 'another page without controls: none in the band');
    dashboard.destroy();
});

test('Costs ends its reads when the window narrows to one column and reads anew at once when it widens again', async (t) => {
    const observers = [];
    const before = globalThis.ResizeObserver;
    globalThis.ResizeObserver = class { constructor(fn) { observers.push(fn); } observe() {} disconnect() {} };
    t.after(() => { globalThis.ResizeObserver = before; });
    const { dashboard, pending, routes } = costsInDashboard(t, { twoPanes: true });
    const held = heldReads(routes, [COSTS.totals, COSTS.period, COSTS.allowance]);
    const pane = dashboard.page.querySelector('.dashboard-panels');
    let box = true;
    pane.getClientRects = () => (box ? [{ width: 390 }] : []);
    const reflow = () => observers.forEach((fn) => fn([{ target: dashboard.page }]));
    const reads = (at) => [held[COSTS.totals][at], held[COSTS.period][at], held[COSTS.allowance][at], pending[at]];
    dashboard.activateTab('costs');
    await settle();
    const beside = reads(0);
    assert.deepEqual(ended(beside), [false, false, false, false], 'beside its list the page has four reads out');
    box = false;  // one column: the open page loses the pane beside the list
    reflow();
    assert.deepEqual(ended(beside), [true, true, true, true], 'the page without its box holds no read');
    box = true;
    reflow();
    await settle();
    const again = reads(1);
    assert.deepEqual(ended(again), [false, false, false, false], 'widened, it reads anew at once');
    dashboard.destroy();
});

test('another place that opens has nothing of the Dashboard measured, which would lay the whole app out inside the press', async (t) => {
    const { dashboard, state, window, open } = costsInDashboard(t, { twoPanes: true });
    await open();
    const measured = [];
    for (const [name, box] of [['page', dashboard.page], ['panes', dashboard.page.querySelector('.dashboard-panels')]]) {
        for (const ask of ['getClientRects', 'getBoundingClientRect']) {
            const own = box[ask];
            box[ask] = (...args) => { measured.push(`${name}.${ask}`); return own?.apply(box, args) ?? { width: 0 }; };
        }
    }
    const show = (page) => {
        state.activePage = page;
        window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } }));
    };
    show('files');
    assert.deepEqual(measured, [], 'Files opens and the Dashboard asks for no box');
    show('dashboard');
    assert.ok(measured.length, 'its own opening asks whether its page stands beside the list');
    await settle();
    dashboard.destroy();
});

test('Costs reads nothing for a setting saved while its page is not drawn, its own rows’ late saves included, and reads what each moves when it is', async (t) => {
    const { dashboard, calls, window, open } = costsInDashboard(t);
    const base = calls.length;
    const saved = (detail = { source: 'settings' }) => window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail }));
    const own = (row) => ({ source: 'settings-row', page: 'costs', row });  // a save of Costs' own row that lands after Back
    await arrowsToCosts(dashboard);
    saved();
    saved(own('TOTAL_BUDGET'));
    saved(own('OUROBOROS_CONSCIOUSNESS_DAILY_USD'));
    await settle();
    assert.deepEqual(asked(calls.slice(base)), [0, 0, 0, 0, 0], 'the list holds Costs undrawn: no save, elsewhere or its own, reads any of it');
    await open();
    await settle();
    saved();
    await settle();
    assert.deepEqual(asked(calls.slice(base)), [2, 1, 2, 2, 1], 'drawn, a save elsewhere reads the totals, the limits and the allowance again');
    saved(own('TOTAL_BUDGET'));
    await settle();
    // Its own wake held by the total budget is said under that card from the consciousness read: a raise resumes
    // nothing, so the line is read again with the totals (owner 27.11).
    assert.deepEqual(asked(calls.slice(base)), [3, 1, 2, 3, 1], 'a saved total reads the totals and what holds its own wake');
    saved(own('OUROBOROS_CONSCIOUSNESS_DAILY_USD'));
    await settle();
    assert.deepEqual(asked(calls.slice(base)), [3, 1, 2, 4, 1], 'a saved allowance reads the allowance only');
    dashboard.destroy();
});

test('Costs reads each of its reads once when Dashboard returns with Costs beside its list after a real exit, answered or cut short, and the old paint stays until the new answers come', async (t) => {
    const show = (env, page) => {
        env.state.activePage = page;
        env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } }));
    };
    const env = costsInDashboard(t, { twoPanes: true });
    const held = heldReads(env.routes, [COSTS.totals, COSTS.period, COSTS.allowance]);
    const painted = () => ['#cost-spent', '#costs-allowance-spent', '.costs-period-models'].map((selector) => env.dashboard.page.querySelector(selector).textContent).concat([env.doors()]);
    const answer = (at, spent, model) => {
        held[COSTS.totals][at].resolve(totalsBody(spent)); held[COSTS.period][at].resolve(periodBody(model));
        held[COSTS.allowance][at].resolve(allowanceBody(spent)); env.pending[at].resolve(passive({ profiles: { profiles: [] }, quota: [] }));
    };
    env.dashboard.activateTab('costs');
    await settle();
    answer(0, 11, 'old/model');
    await settle();
    const old = painted();
    assert.match(old[2], /old\/model/, 'the first showing is answered and painted');
    const base = asked(env.calls);
    // A real exit and a return, every read of the old visit answered: the return is a new visit and reads each once. The
    // return is told twice in one transition (commitPage: its page, then the tab its `enter` restores): the tab's tells
    // the visit nothing new.
    show(env, 'chat');
    show(env, 'dashboard');
    shown(env.window, 'costs');
    await settle();
    const returned = base.map((count) => count + 1);
    assert.deepEqual(asked(env.calls), returned, 'the return reads again though the last showing was answered, once, whatever tells it');
    assert.deepEqual(painted(), old, 'and the old paint stays until the new answers come');
    // A show after the transition is another: a visible page's show reads what is not out, as it always did.
    shown(env.window, 'costs');
    await settle();
    assert.deepEqual(asked(env.calls), returned.map((count, at) => count + (at === 2 ? 1 : 0)),
        'only what is not out (the answered limits) is read');
    // Refresh is never held back by the visit: it reads again at once.
    await env.dashboard.page.querySelector('#btn-refresh-costs').fire('click');
    await settle();
    assert.deepEqual(asked(env.calls), returned.map((count) => count + 1),
        'Refresh reads the totals, the 24 hours, the allowance and the subscriptions again at once (the limits’ one more is the show before)');
    answer(2, 22, 'new/model');
    await settle();
    const fresh = painted();
    assert.match(fresh[2], /new\/model/, 'the new answers replace the old paint');
    assert.deepEqual(fresh.slice(0, 2), [costDashboardPresentation(totalsBody(22)).spent, allowancePresentation(normalizeConsciousness(allowanceBody(22))).meter.spent]);
    env.dashboard.destroy();
    const cut = costsInDashboard(t, { twoPanes: true });  // its quota read never answers
    cut.dashboard.activateTab('costs');
    await settle();
    assert.deepEqual(asked(cut.calls), [1, 1, 1, 1, 1]);
    show(cut, 'chat');
    assert.equal(cut.pending[0].signal.aborted, true);
    show(cut, 'dashboard');
    await settle();
    assert.deepEqual(asked(cut.calls), [2, 2, 2, 2, 2], 'a read cut short is replaced with the others, once each, and no tab was announced');
    cut.dashboard.destroy();
});

test('Costs coalesces only the tab announcement of the transition that entered the Dashboard: one that comes later is a show of its own', async (t) => {
    const env = costsInDashboard(t, { twoPanes: true });
    const show = (page) => {
        env.state.activePage = page;
        env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } }));
    };
    env.dashboard.activateTab('costs');
    await settle();
    env.pending[0].resolve(passive());
    await settle();
    const base = asked(env.calls);
    show('chat');
    show('dashboard');  // an ordinary entry into a Dashboard that shows Costs: no tab announcement follows it
    await settle();
    const entered = base.map((count) => count + 1);
    assert.deepEqual(asked(env.calls), entered, 'the entry reads each once');
    shown(env.window, 'costs');  // an announcement of the tab, later: not the pair of that entry
    await settle();
    assert.deepEqual(asked(env.calls), entered.map((count, at) => count + (at === 4 ? 0 : 1)), 'it reads what is not out (the quota read of the entry still is)');
    env.dashboard.destroy();
});

test('Costs gives back what it took when its owner destroys it: its socket, its page events, the reads it has out and its timer', async (t) => {
    forgetSettingRows();
    const ws = socket();
    const env = costsInDashboard(t, { twoPanes: true, ws });
    env.dashboard.activateTab('costs');
    await settle();
    assert.deepEqual(asked(env.calls), [1, 1, 1, 1, 1]);
    env.costs.destroy();
    assert.equal(env.pending[0].signal.aborted, true, 'the read it had out is ended');
    const base = asked(env.calls);
    ws.emit('open', { previouslyConnected: true });
    shown(env.window, 'costs');
    env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    env.window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings' } }));
    await settle();
    assert.deepEqual(asked(env.calls), base, 'nothing that reached it before reaches it now');
    env.dashboard.destroy();
});

test('the app that mounts Costs destroys it with its other pages when the window goes', () => {
    const app = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
    assert.ok(/const costs = initCostsPage\(\{ \.\.\.ctx, layers, mount: document\.getElementById\('dashboard-panel-costs'\), setControls: dashboardControls\.setControls, onTabAnswer: tabAnswer\('costs'\) \}\);/.test(app),
        'the owner keeps what initCostsPage answers, and hands it the band as it hands Logs');
    assert.ok(/costs\.destroy\(\);/.test(app.slice(app.indexOf("window.addEventListener('pagehide'"))), 'and gives it back where the other pages are');
});

test('Costs does not read the allowance again at the time it gave while its page is not drawn, and does while it is', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // before the fixture, so the timers it keeps are these
    const { dashboard, calls, routes } = costsInDashboard(t, { twoPanes: true });
    const pane = dashboard.page.querySelector('.dashboard-panels');
    let box = true;
    pane.getClientRects = () => (box ? [{ width: 390 }] : []);
    routes.set(COSTS.allowance, () => response({ enabled: true, spent_24h_usd: 12, daily_usd: 10, allowance_status: 'exhausted',
        allowance_room_after: new Date(Date.now() + 60_000).toISOString() }));
    const allowance = () => calls.filter((call) => call === COSTS.allowance).length;
    dashboard.activateTab('costs');
    await settle();
    assert.equal(allowance(), 1);
    box = false;  // the page is not drawn when its time comes
    t.mock.timers.tick(61_001);
    await settle();
    assert.equal(allowance(), 1, 'a page that is not drawn is not read at the time it named');
    box = true;
    dashboard.activateTab('costs');
    await settle();
    assert.equal(allowance(), 2, 'shown again, it reads');
    t.mock.timers.tick(61_001);
    await settle();
    assert.equal(allowance(), 3, 'drawn at the time it named, it reads once more');
    dashboard.destroy();
});

// ---- The settings read: its signal is opt-in, and a read it ended costs no other read its place ---------------------------
// `/api/settings` answers as the test says: each read keeps its transport signal and a body to resolve (`answer.status`
// set before the body fails it). `applied` lists the TOTAL_BUDGET of every document announced as applied.
function heldSettings(t, { post = null } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const held = [];
    const applied = [];
    env.routes.set('/api/settings', (url, init = {}) => {
        if (init.method === 'POST' && post) return post(url, init);
        const body = deferred();
        const answer = { status: 200, get ok() { return this.status < 400; }, json: () => body.promise };
        held.push({ signal: init.signal, answer, ...body });
        return answer;
    });
    document.addEventListener('settings-document:applied', (event) => applied.push(event.detail.TOTAL_BUDGET));
    return { ...env, held, applied };
}

test('a settings read its own signal ended changes nothing when its answer comes: no document, no announcement, no mark of failure', async (t) => {
    const { held, applied, routes } = heldSettings(t);
    const first = readSettings();
    held[0].resolve({ TOTAL_BUDGET: 100 });
    await first;
    assert.deepEqual([settingsSnapshot().TOTAL_BUDGET, applied], [100, [100]], 'an ordinary read lands as it always did');
    const control = new AbortController();
    const endedRead = readSettings({ signal: control.signal }).then(() => 'landed', (error) => error.name);
    await settle();
    assert.equal(held[1].signal?.aborted, false, 'a read that is given a signal carries it to the transport');
    control.abort();
    assert.equal(held[1].signal?.aborted, true, 'and the end reaches the transport');
    held[1].resolve({ TOTAL_BUDGET: 999 });  // a transport that ignores the end answers anyway
    assert.equal(await endedRead, 'AbortError');
    assert.deepEqual([settingsSnapshot().TOTAL_BUDGET, applied], [100, [100]], 'the answer of an ended read puts no document back and announces none');
    forgetSettingRows();  // nothing read yet: an ended read that fails is no failure of the page to read
    const lost = new AbortController();
    const failed = readSettings({ signal: lost.signal }).then(() => 'landed', (error) => error.message);
    await settle();
    lost.abort();
    held[2].answer.status = 500;
    held[2].resolve({ error: 'offline' });
    assert.equal(await failed, 'offline');
    assert.equal(settingsReadMessage(), 'Reading…', 'a read its own signal ended marks no failure and paints none');
    const plain = readSettings().catch(() => 'failed');
    await settle();
    held[3].answer.status = 500;
    held[3].resolve({ error: 'offline' });
    await plain;
    assert.equal(settingsReadMessage(), 'Could not be read', 'the same failure of an ordinary read still does');
    // A transport that honours the end rejects at once with its own abort: that too is no failure to read.
    forgetSettingRows();
    routes.set('/api/settings', (_url, init = {}) => new Promise((_resolve, reject) => {
        const refuse = () => reject(new DOMException('aborted', 'AbortError'));
        if (init.signal.aborted) refuse(); else init.signal.addEventListener('abort', refuse);  // as fetch does
    }));
    const honoured = new AbortController();
    const rejected = readSettings({ signal: honoured.signal }).catch((error) => error.name);
    await settle();
    honoured.abort();
    assert.equal(await rejected, 'AbortError');
    assert.equal(settingsReadMessage(), 'Reading…');
    await assert.rejects(readSettings({ signal: honoured.signal }), { name: 'AbortError' }, 'a signal already ended starts no read');
});

test('a settings read its own signal ended confirms no write: a row unconfirmed stays so until a read that counts shows its value', async (t) => {
    const { held, mount } = heldSettings(t, { post: () => response({ error: 'answer lost' }, 500) });
    const row = rowById('TOTAL_BUDGET');
    const host = new NodeStub();
    mount.appendChild(host);
    host.innerHTML = settingsRow(row);
    const rows = bindSettingRows(host);
    const first = readSettings();
    held[0].resolve({ TOTAL_BUDGET: 100 });
    await first;
    const writing = commitSetting(row, 150);  // the answer is lost, and so is the read that would settle it
    await settle();
    held[1].answer.status = 500;
    held[1].resolve({ error: 'offline' });
    await writing;
    assert.equal(result(host, 'TOTAL_BUDGET'), 'Not confirmed yet');
    const control = new AbortController();
    const endedRead = readSettings({ signal: control.signal }).catch((error) => error.name);
    await settle();
    control.abort();
    held[2].resolve({ TOTAL_BUDGET: 150 });  // it shows the value that was sent
    assert.equal(await endedRead, 'AbortError');
    assert.equal(result(host, 'TOTAL_BUDGET'), 'Not confirmed yet', 'an ended read confirms nothing');
    const counted = readSettings();
    held[3].resolve({ TOTAL_BUDGET: 150 });
    await counted;
    assert.match(result(host, 'TOTAL_BUDGET'), /^Saved/, 'a read that counts does');
    rows.dispose();
});

test('a read its own signal can end takes its place in the order only when it lands: ended it costs the reads before it nothing, first it stands over them, overtaken it lands nothing', async (t) => {
    const { held, applied } = heldSettings(t, { post: () => response({ status: 'saved', changes: { TOTAL_BUDGET: { old: 6, new: 7, token: 'TOTAL_BUDGET@1' } } }) });
    const answer = (index, spent) => held[index].resolve({ TOTAL_BUDGET: spent });
    const start = (signal) => readSettings(signal ? { signal } : undefined).then((data) => data.TOTAL_BUDGET, (error) => error.name);
    const base = start();
    answer(0, 1);
    await base;
    // An ordinary read is out, Costs reads after it and is ended: the ordinary answer still lands over the snapshot.
    const ordinary = start();
    const visit = new AbortController();
    const endedRead = start(visit.signal);
    await settle();
    visit.abort();
    answer(1, 2);
    await ordinary;
    assert.equal(settingsSnapshot().TOTAL_BUDGET, 2, 'the ordinary read lands: an ended read took no place in the order');
    answer(2, 99);
    assert.equal(await endedRead, 'AbortError');
    assert.deepEqual([settingsSnapshot().TOTAL_BUDGET, applied], [2, [1, 2]], 'the ended read changed and announced nothing');
    // An ordinary read is out, Costs reads after it and lands first: its document stands, and the older answer does not undo it.
    const older = start();
    const first = start(new AbortController().signal);
    await settle();
    answer(4, 4);
    assert.equal(await first, 4);
    answer(3, 3);
    await older;
    assert.equal(settingsSnapshot().TOTAL_BUDGET, 4, 'the older ordinary answer, after the one that landed first, puts nothing over it');
    // The ordinary answer first, then Costs': each lands in the order it answered, the newer stands.
    const early = start();
    const late = start(new AbortController().signal);
    await settle();
    answer(5, 5);
    await early;
    assert.equal(settingsSnapshot().TOTAL_BUDGET, 5);
    answer(6, 6);
    assert.equal(await late, 6);
    assert.equal(settingsSnapshot().TOTAL_BUDGET, 6);
    // Costs reads, an ordinary read begins after it: Costs' answer is overtaken and lands nothing.
    const overtaken = start(new AbortController().signal);
    const newer = start();
    await settle();
    answer(7, 7);
    assert.equal(await overtaken, 'AbortError', 'a read a newer one overtook is no answer');
    assert.equal(settingsSnapshot().TOTAL_BUDGET, 6);
    answer(8, 8);
    await newer;
    assert.equal(settingsSnapshot().TOTAL_BUDGET, 8);
    // Costs reads, a write lands after it: the write is the newer authority, Costs' answer lands nothing.
    const beforeWrite = start(new AbortController().signal);
    await settle();
    await commitSetting(rowById('TOTAL_BUDGET'), 7);
    answer(9, 9);
    assert.equal(await beforeWrite, 'AbortError');
    assert.equal(settingsSnapshot().TOTAL_BUDGET, 7, 'the write stands');
});

test('a read its own signal can end clears no standing failure: the pages left with "Could not be read" keep it until an answer, however the retry ends', async (t) => {
    const { held } = heldSettings(t);
    const plain = readSettings().catch(() => 'failed');
    held[0].answer.status = 500;
    held[0].resolve({ error: 'offline' });
    await plain;
    assert.equal(settingsReadMessage(), 'Could not be read', 'nothing was read and the newest read failed');
    const control = new AbortController();
    const retry = readSettings({ signal: control.signal }).catch((error) => error.name);
    await settle();
    assert.equal(settingsReadMessage(), 'Could not be read', 'a retry that may end clears the failure only by an answer');
    control.abort();
    held[1].resolve({ TOTAL_BUDGET: 5 });  // an answer that came after the end
    assert.equal(await retry, 'AbortError');
    assert.deepEqual([settingsReadMessage(), settingsSnapshot()], ['Could not be read', null], 'ended, it leaves the failure standing, and no page waits on a reader that is gone');
    const answered = readSettings({ signal: new AbortController().signal });
    held[2].resolve({ TOTAL_BUDGET: 6 });
    await answered;
    assert.deepEqual([settingsReadMessage(), settingsSnapshot().TOTAL_BUDGET], ['', 6], 'an answer clears it');
});

test('Costs’ retry after a failed read leaves that failure standing when one column’s Back ends it', async (t) => {
    forgetSettingRows();
    const env = costsInDashboard(t);
    const held = [];
    let reads = 0;
    env.routes.set(COSTS.settings, (_url, init = {}) => {
        reads += 1;
        if (reads === 1) return response({ error: 'offline' }, 500);  // a Settings page's read: it fails with nothing read
        const body = deferred();
        held.push({ signal: init.signal, ...body });
        return { ok: true, status: 200, json: () => body.promise };
    });
    await readSettings().catch(() => {});
    assert.equal(settingsReadMessage(), 'Could not be read');
    await env.open();  // Costs reads again, a retry that its Back may end
    await settle();
    assert.equal(held.length, 1);
    assert.equal(settingsReadMessage(), 'Could not be read', 'the retry clears the failure only by an answer');
    env.layers.get('dashboard-level').onClose();
    assert.equal(held[0].signal.aborted, true);
    assert.equal(settingsReadMessage(), 'Could not be read', 'Back leaves the other pages their failure, not a "Reading…" with no reader');
    env.dashboard.destroy();
});

// A settings document as GET /api/settings answers it, to the fields Costs' limits card reads: the budget, what its limits
// cannot count (`known_spend_gaps`, `partly_counted_spend`) and the setup contract's note of how its limits count.
const limitsDoc = (budget, { gaps = [], partly = [], note = '' } = {}) => ({ TOTAL_BUDGET: budget,
    _meta: { known_spend_gaps: gaps, partly_counted_spend: partly, setup_contract: { budgetFields: note ? [{ note }] : [] } } });
// What the limits card shows of such a document: its Total budget field and, under the rows, the line of what is not
// counted and the note of how the limits count.
const limitsCard = (page) => ({
    total: () => page.querySelector('#setting-TOTAL_BUDGET').value,
    gaps: () => page.querySelector('#costs-gaps').textContent,
    help: () => page.querySelector('#costs-budget-help').textContent,
});

test('the limits’ notes are the accepted document’s, as the rows are: a read a newer read overtook paints neither, the newer document leads both', async (t) => {
    forgetSettingRows();
    const env = costsInDashboard(t, { twoPanes: true });
    const held = heldReads(env.routes, [COSTS.settings])[COSTS.settings];
    const { total, gaps, help } = limitsCard(env.dashboard.page);
    const base = readSettings();  // a snapshot exists: held[0]
    held[0].resolve(limitsDoc(50, { note: 'Base note' }));
    await base;
    env.dashboard.activateTab('costs');  // Costs reads: held[1]
    await settle();
    const newer = readSettings();  // a Settings page reads after it: held[2]
    await settle();
    held[1].resolve(limitsDoc(111, { gaps: ['Stale tool'], note: 'Stale note' }));
    await settle();
    assert.deepEqual([gaps(), help(), total(), settingsSnapshot().TOTAL_BUDGET], ['', 'Base note', '50', 50],
        'a read the newer one overtook paints no note and puts nothing back');
    held[2].resolve(limitsDoc(60, { gaps: ['Current tool'], note: 'Current note' }));
    await newer;
    assert.deepEqual([total(), settingsSnapshot().TOTAL_BUDGET, gaps(), help()], ['60', 60, spendGapsWords(['Current tool']), 'Current note'],
        'the newer read’s document stands in the rows and, as one, in the notes under them');
    assert.equal(held.length, 3, 'no read was made for the notes: the three above are all');
    env.dashboard.destroy();
});

test('concurrent settings reads, in either order, leave the rows and the notes on the one document that was accepted', async (t) => {
    for (const order of ['the newer lands first', 'the older lands first']) {
        forgetSettingRows();
        const env = costsInDashboard(t, { twoPanes: true });
        const held = heldReads(env.routes, [COSTS.settings])[COSTS.settings];
        const { total, gaps, help } = limitsCard(env.dashboard.page);
        env.dashboard.activateTab('costs');  // Costs reads first: held[0]
        await settle();
        const other = readSettings();  // a Settings page reads after it: held[1]
        await settle();
        const [older, newer] = [() => held[0].resolve(limitsDoc(111, { gaps: ['Older tool'], note: 'Older note' })),
            () => held[1].resolve(limitsDoc(222, { gaps: ['Newer tool'], note: 'Newer note' }))];
        for (const answer of order === 'the newer lands first' ? [newer, older] : [older, newer]) {
            answer();
            await settle();
        }
        await other;
        assert.deepEqual([total(), settingsSnapshot().TOTAL_BUDGET, gaps(), help()], ['222', 222, spendGapsWords(['Newer tool']), 'Newer note'], order);
        env.dashboard.destroy();
    }
});

test('a limit saved while Costs reads stays saved: the older document that comes after puts nothing back, and a later opening reads the notes anew', async (t) => {
    forgetSettingRows();
    const env = costsInDashboard(t, { twoPanes: true });
    let server = limitsDoc(50, { gaps: ['Tool A'], note: 'Note A' });
    const held = [];
    env.routes.set(COSTS.settings, (_url, init = {}) => {
        if (init.method === 'POST') {
            const body = JSON.parse(init.body);
            server = { ...server, ...body };
            return response({ status: 'saved', changes: { TOTAL_BUDGET: { old: 50, new: body.TOTAL_BUDGET, token: 'TOTAL_BUDGET@1' } } });
        }
        const body = deferred();
        held.push({ signal: init.signal, ...body, asked: structuredClone(server) });  // the document as it stood when asked
        return { ok: true, status: 200, json: () => body.promise };
    });
    const { total, gaps, help } = limitsCard(env.dashboard.page);
    const base = readSettings();
    held[0].resolve(held[0].asked);
    await base;
    env.dashboard.activateTab('costs');  // Costs reads the document of 50: held[1]
    await settle();
    const saved = await commitSetting(rowById('TOTAL_BUDGET'), 120);
    assert.equal(saved.state, 'saved');
    held[1].resolve(held[1].asked);  // the older document comes after the write
    await settle();
    assert.deepEqual([total(), settingsSnapshot().TOTAL_BUDGET, gaps(), help()], ['120', 120, spendGapsWords(['Tool A']), 'Note A'],
        'the saved value stands, and the notes are still those of the accepted document');
    server = { ...server, _meta: { ...server._meta, known_spend_gaps: ['Tool B'] } };  // the server's own accounting moved on
    env.dashboard.activateTab('logs');
    env.dashboard.activateTab('costs');  // a later opening reads anew: held[2]
    await settle();
    held[2].resolve(held[2].asked);
    await settle();
    assert.deepEqual([total(), gaps()], ['120', spendGapsWords(['Tool B'])], 'the saved value is the server’s too, and the notes follow the new read');
    env.dashboard.destroy();
});

test('Costs hidden reads nothing for its notes and keeps what it showed; opened again it reads once, and the notes follow that read', async (t) => {
    forgetSettingRows();
    const env = costsInDashboard(t, { twoPanes: true });
    const held = heldReads(env.routes, [COSTS.settings])[COSTS.settings];
    const { gaps, help } = limitsCard(env.dashboard.page);
    env.dashboard.activateTab('costs');
    await settle();
    held[0].resolve(limitsDoc(1, { gaps: ['First tool'], note: 'First note' }));
    await settle();
    assert.deepEqual([gaps(), help()], [spendGapsWords(['First tool']), 'First note']);
    env.dashboard.activateTab('logs');  // Costs is hidden
    await settle();
    assert.deepEqual([held.length, gaps(), help()], [1, spendGapsWords(['First tool']), 'First note'], 'hiding asks for nothing and clears nothing');
    const other = readSettings();  // a Settings page reads while Costs is hidden: held[1]
    await settle();
    held[1].resolve(limitsDoc(2, { gaps: ['Second tool'], note: 'Second note' }));
    await other;
    assert.deepEqual([held.length, gaps(), help()], [2, spendGapsWords(['Second tool']), 'Second note'], 'its rows and its notes alike follow the accepted document, with no read of its own');
    env.dashboard.activateTab('costs');  // opened again: held[2]
    await settle();
    assert.equal(held.length, 3, 'one read for the opening');
    held[2].resolve(limitsDoc(3, { gaps: ['Third tool'], note: 'Third note' }));
    await settle();
    assert.deepEqual([gaps(), help()], [spendGapsWords(['Third tool']), 'Third note']);
    env.dashboard.destroy();
});

test('Costs’ settings read is its page’s: Back ends it, no body that comes after puts a document back or paints a row, and each opening reads anew', async (t) => {
    forgetSettingRows();
    const env = costsInDashboard(t);
    const held = heldReads(env.routes, [COSTS.settings])[COSTS.settings];
    const applied = [];
    document.addEventListener('settings-document:applied', (event) => applied.push(event.detail.TOTAL_BUDGET));
    const total = () => env.dashboard.page.querySelector('#setting-TOTAL_BUDGET').value;
    const back = () => env.layers.get('dashboard-level').onClose();
    const unread = total();
    await env.open();
    await settle();
    assert.deepEqual(ended([held[0]]), [false], 'opened, the page has its limits read out, with a transport to end');
    back();
    assert.deepEqual(ended([held[0]]), [true], 'Back ends it with the others');
    held[0].resolve({ TOTAL_BUDGET: 111 });
    await settle();
    assert.deepEqual([settingsSnapshot(), applied, total()], [null, [], unread], 'its late answer puts no document back and paints no row');
    // A second showing, ended by Back, and a third: the second's answer, however late, changes nothing over the third's.
    await env.open();
    await settle();
    back();
    await env.open();
    await settle();
    assert.deepEqual(ended([held[1], held[2]]), [true, false], 'each opening reads anew');
    held[2].resolve({ TOTAL_BUDGET: 333 });
    await settle();
    assert.deepEqual([settingsSnapshot().TOTAL_BUDGET, applied, total()], [333, [333], '333']);
    held[1].resolve({ TOTAL_BUDGET: 222 });
    await settle();
    assert.deepEqual([settingsSnapshot().TOTAL_BUDGET, applied, total()], [333, [333], '333'], 'an earlier showing’s answer changes nothing');
    env.dashboard.destroy();
});

// One socket for the Dashboard and Costs both, as the app has: the fixture's keeps the last listener of a kind only.
function socket() {
    const listeners = new Map();
    return {
        on(type, fn) {
            listeners.set(type, [...(listeners.get(type) || []), fn]);
            return () => listeners.set(type, (listeners.get(type) || []).filter((each) => each !== fn));
        },
        emit(type, data = {}) { (listeners.get(type) || []).forEach((fn) => fn(data)); },
    };
}

test('a reconnect starts no settings read for Costs while one column’s list holds it undrawn; drawn, Costs reads its limits once, as a read its Back ends', async (t) => {
    forgetSettingRows();
    const ws = socket();
    const env = costsInDashboard(t, { ws });
    const held = heldReads(env.routes, [COSTS.settings])[COSTS.settings];
    await arrowsToCosts(env.dashboard);
    await settle();
    ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(held.length, 0, 'a reconnect reads nothing for a page that the list holds undrawn');
    ws.emit('open', { previouslyConnected: false });  // the first connect is no reconnect
    await settle();
    assert.equal(held.length, 0);
    await env.open();
    await settle();
    assert.equal(held.length, 1, 'the press that opens the page reads its limits once');
    held[0].resolve({ TOTAL_BUDGET: 1 });
    await settle();
    ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(held.length, 2, 'drawn, a reconnect reads the limits once: Costs’ own read, and the Dashboard adds none beside it');
    assert.deepEqual(ended([held[1]]), [false], 'a read of the page, with a transport its Back can end');
    env.layers.get('dashboard-level').onClose();
    assert.deepEqual(ended([held[1]]), [true]);
    held[1].resolve({ TOTAL_BUDGET: 2 });
    await settle();
    assert.equal(settingsSnapshot().TOTAL_BUDGET, 1, 'and its late answer puts no document back');
    env.dashboard.destroy();
});

test('a reconnect still reads once for a neighbouring tab the Dashboard shows, and once for Costs beside its list in two columns', async (t) => {
    forgetSettingRows();
    const ws = socket();
    const env = costsInDashboard(t, { twoPanes: true, ws });
    const reads = () => env.calls.filter((call) => call === COSTS.settings).length;
    // The neighbour's rows, mounted in its panel as its page mounts them: a page on screen is one the app has mounted.
    const neighbour = mountTabSettings(env.dashboard.page.querySelector('#dashboard-panel-consciousness'), 'consciousness', { state: env.state });
    t.after(() => neighbour.dispose());
    env.dashboard.activateTab('consciousness');
    await settle();
    const base = reads();
    ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(reads(), base + 1, 'Consciousness, drawn beside the list, is read for as the Dashboard always did');
    env.dashboard.activateTab('costs');
    await settle();
    const costs = reads();
    ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(reads(), costs + 1, 'Costs, drawn beside the list, is read for once');
    env.dashboard.destroy();
});

test('the notes are painted inside every settings read, so a document with malformed notes breaks neither that read nor the rows', async (t) => {
    forgetSettingRows();
    const env = costsInDashboard(t, { twoPanes: true });
    const held = heldReads(env.routes, [COSTS.settings])[COSTS.settings];
    const { total, gaps, help } = limitsCard(env.dashboard.page);
    for (const [meta, shown] of [[{ known_spend_gaps: 'a string', partly_counted_spend: { not: 'a list' }, setup_contract: { budgetFields: 'bad' } }, 7],
        [{ known_spend_gaps: [null, 3], partly_counted_spend: [null, 5], setup_contract: { budgetFields: [null, {}, { note: 42 }] } }, 8], [null, 9]]) {
        const read = readSettings();  // an ordinary read, as any page makes it
        await settle();
        held.at(-1).resolve({ TOTAL_BUDGET: shown, _meta: meta });
        assert.equal(await read.then(() => 'landed', (error) => `rejected: ${error.message}`), 'landed');
        assert.deepEqual([total(), settingsSnapshot().TOTAL_BUDGET], [String(shown), shown], 'the rows hold the document');
        assert.equal(typeof gaps(), 'string');
        assert.ok(help().length > 0, 'the note of how the limits count is never left empty');
    }
    env.dashboard.destroy();
});

test('a visible reconnect replaces a limits read that is still out: the old answer lands nothing, the new one paints rows and notes, whichever answers first', async (t) => {
    for (const order of ['the old answers first', 'the new answers first']) {
        forgetSettingRows();
        const ws = socket();
        const env = costsInDashboard(t, { twoPanes: true, ws });
        const held = heldReads(env.routes, [COSTS.settings])[COSTS.settings];
        const { total, gaps, help } = limitsCard(env.dashboard.page);
        env.dashboard.activateTab('costs');  // Costs reads: held[0], asked on the connection that is about to drop
        await settle();
        assert.deepEqual(ended(held), [false], `${order}: one read is out`);
        ws.emit('open', { previouslyConnected: true });
        await settle();
        assert.equal(held.length, 2, `${order}: the reconnect asks again though the old read is still out`);
        assert.deepEqual(ended(held), [true, false], `${order}: the new read replaces the old, whose transport is ended`);
        const [old, now] = [() => held[0].resolve(limitsDoc(111, { gaps: ['Old tool'], note: 'Old note' })),
            () => held[1].resolve(limitsDoc(222, { gaps: ['New tool'], note: 'New note' }))];
        const answers = order === 'the old answers first' ? [old, now] : [now, old];
        answers[0]();
        await settle();
        if (answers[0] === old) {
            assert.deepEqual([settingsSnapshot(), gaps()], [null, ''], 'the ended read lands no document and paints no note');
        } else {
            assert.deepEqual([total(), gaps(), help()], ['222', spendGapsWords(['New tool']), 'New note'], 'the new answer paints rows and notes');
        }
        answers[1]();
        await settle();
        assert.deepEqual([total(), settingsSnapshot().TOTAL_BUDGET, gaps(), help()], ['222', 222, spendGapsWords(['New tool']), 'New note'],
            `${order}: what stands is the new read's document, in the rows and under them`);
        assert.equal(held.length, 2, 'and no other read was made');
        env.dashboard.destroy();
    }
});

test('a reconnect asks nothing for a Costs the Dashboard does not draw, and nothing once Costs is destroyed', async (t) => {
    forgetSettingRows();
    const ws = socket();
    const env = costsInDashboard(t, { twoPanes: true, ws });
    const held = heldReads(env.routes, [COSTS.settings])[COSTS.settings];
    env.dashboard.activateTab('costs');
    await settle();
    assert.deepEqual(ended(held), [false]);
    env.dashboard.activateTab('logs');  // Costs is hidden: the read it had out is ended with it
    await settle();
    assert.deepEqual(ended(held), [true]);
    ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(held.length, 1, 'a hidden Costs reads nothing on a reconnect');
    env.dashboard.activateTab('costs');
    await settle();
    assert.deepEqual([held.length, ended(held)], [2, [true, false]], 'opened, it reads once');
    ws.emit('open', { previouslyConnected: true });  // a read of the opening is out: the reconnect replaces it
    await settle();
    assert.deepEqual([held.length, ended(held)], [3, [true, true, false]]);
    env.costs.destroy();
    assert.deepEqual(ended(held), [true, true, true], 'destroyed, it ends what it has out');
    ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(held.length, 3, 'and a reconnect reaches it no more');
    env.dashboard.destroy();
});

test('in a wide window the Dashboard holds its list beside a page; an engine without container queries gets the list, then a page with Back', (t) => {
    // The sheets draw the two panes inside a container query. Where the engine has none, the module must not treat
    // the page as standing beside the list: it would hide Back and the list would never be seen.
    const { mount, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.appendChild(content);
    NodeStub.prototype.getBoundingClientRect = () => ({ width: 1200 });
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    const start = (queries) => {
        window.CSS = { supports: () => queries };
        const layers = [];
        const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs' };
        const dashboard = initDashboard({ state, openSettings: () => {},
            layers: { push: (layer) => layers.push(layer), remove: (id) => { layers.splice(0, layers.length, ...layers.filter((layer) => layer.id !== id)); } } });
        return { dashboard, layers };
    };
    const wide = start(true);
    assert.equal(wide.dashboard.page.dataset.sectionView, 'page', 'two panes: a page stands beside the list at once');
    assert.equal(wide.dashboard.page.querySelector('.app-page-header').hasAttribute('data-controls'), false, 'a pane named by its row puts nothing in the band');
    assert.equal(wide.dashboard.page.querySelector('[data-dashboard-lead-name]').tagName.toLowerCase(), 'h2', 'the pane keeps its accessible heading');
    wide.dashboard.activateTab('costs');
    assert.deepEqual(wide.layers, [], 'and is no layer over it');
    wide.dashboard.destroy();
    const old = start(false);
    assert.equal(old.dashboard.page.dataset.sectionView, 'auto', 'one column: the list first');
    old.dashboard.activateTab('costs');
    assert.equal(old.dashboard.page.dataset.sectionView, 'page');
    assert.equal(old.layers[0].back.label, 'Dashboard', 'the page that replaced the list leads back to it');
    assert.equal(old.layers.length, 1, 'as a level a system Back closes');
    old.dashboard.destroy();
});

test('the Dashboard lists Activity first and opens on it, and Activity and Logs say what they hold (owner 27.11.2026)', (t) => {
    const { mount, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.appendChild(content);
    window.CSS = { supports: () => true };
    const open = (state, more = {}) => initDashboard({ state: { activePage: 'dashboard', ...state }, ...more });
    const tabs = (dashboard) => dashboard.page.querySelector('.dashboard-tabs').querySelectorAll('[data-dashboard-tab]');
    const chosen = (dashboard) => tabs(dashboard).find((row) => row.getAttribute('aria-selected') === 'true').dataset.dashboardTab;
    const said = (dashboard) => Object.fromEntries(tabs(dashboard).map((row) => [row.dataset.dashboardTab, row.querySelector('[data-dashboard-answer]').textContent]));
    // The overlay walks a row's words unless they are marked as already said in the install's language (data-i18n-fmt).
    const marked = (dashboard) => tabs(dashboard).filter((row) => row.querySelector('[data-dashboard-answer]').dataset.i18nFmt)
        .map((row) => row.dataset.dashboardTab);
    // Nothing chosen yet in this window: the first page, what runs now, with the log under it.
    const fresh = open({});
    assert.deepEqual(tabs(fresh).slice(0, 2).map((row) => row.dataset.dashboardTab), ['activity', 'logs']);
    assert.equal(chosen(fresh), 'activity');
    const words = said(fresh);
    assert.deepEqual([words.activity, words.logs], ['Running, queued and scheduled work', 'Events, model requests and memory'],
        'a page whose row knows no answer says what it holds');
    assert.deepEqual([words.costs, words.storage], ['', ''], 'a page with neither an answer known nor a purpose says nothing');
    assert.deepEqual(marked(fresh), ['activity', 'logs'], 'a purpose is said through tr(): the overlay leaves it alone');
    fresh.activateTab('logs');
    assert.equal(chosen(fresh), 'logs', 'an explicit destination wins');
    fresh.destroy();
    const kept = open({ dashboardActiveSubtab: 'logs' });
    assert.equal(chosen(kept), 'logs', 'a page chosen earlier in this window wins');
    kept.destroy();
    // A row that knows its answer (Costs, from the app's state) shows the producer's English words, which the overlay
    // translates as it did before purposes existed: its words are not marked.
    const known = open({}, { stateSnapshots: { latest: () => ({ accounting: { available: false } }) } });
    assert.equal(said(known).costs, 'Unavailable');
    assert.deepEqual(marked(known), ['activity', 'logs'], 'an answer stays the overlay\'s to translate');
    known.destroy();
    // Another language: the two purposes come from the install's memory by their codes, as a closed table's words. The
    // memory is switched with no document (the stub has no root element for the overlay), and the switch's event follows.
    const language = (payload) => {
        const doc = globalThis.document;
        globalThis.document = undefined;
        try { applyPayload(payload); } finally { globalThis.document = doc; }
    };
    setMissTransport(() => Promise.resolve(null));
    const shown = open({});  // drawn before the memory answers, as at boot, or open while the language changes
    language({ language: 'ru', english: false, revision: 1, entries: {
        [`${CODE_PREFIX}dashboard.purpose.activity`]: { text: 'Работа: идёт, ждёт, по расписанию' },
        [`${CODE_PREFIX}dashboard.purpose.logs`]: { text: 'События и ошибки' } } });
    t.after(() => language({ language: 'en', english: true }));
    window.dispatchEvent(new CustomEvent('ouro:language-changed'));
    assert.deepEqual([said(shown).activity, said(shown).logs], ['Работа: идёт, ждёт, по расписанию', 'События и ошибки'],
        'the open Dashboard says its purposes again in the new language');
    shown.destroy();
});

test('reopening the selected Dashboard row announces its page after the one-column list gives way', async (t) => {
    const { mount, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.appendChild(content);
    window.CSS = { supports: () => false };
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs' };
    const layers = new Map();
    const dashboard = initDashboard({ state, layers: { push: (layer) => layers.set(layer.id, layer), remove: (id) => layers.delete(id) } });
    const shown = [];
    window.addEventListener('ouro:dashboard-subtab-shown', (event) => shown.push([event.detail.tab, dashboard.page.dataset.sectionView]));
    const list = dashboard.page.querySelector('.dashboard-tabs');
    const row = list.querySelector('[data-dashboard-tab="logs"]');
    await list.fire('click', { target: row, preventDefault() {} });
    layers.get('dashboard-level').onClose();
    await list.fire('click', { target: row, preventDefault() {} });
    assert.deepEqual(shown, [['logs', 'page'], ['logs', 'page']], 'each reopening restores the same selected reader while visible');
    dashboard.destroy();
});

test('a root font that moves the two panes\' 40rem repaints the Dashboard: the pane and the list are watched beside its box', (t) => {
    const { mount, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.appendChild(content);
    NodeStub.prototype.getBoundingClientRect = () => ({ width: 735 });  // the owner's window: the place's box
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    window.CSS = { supports: () => true };
    let font = 16;
    window.getComputedStyle = () => ({ fontSize: `${font}px` });
    const observers = [];
    const before = globalThis.ResizeObserver;
    globalThis.ResizeObserver = class { constructor(fn) { Object.assign(this, { fn, seen: [] }); observers.push(this); } observe(box) { this.seen.push(box); } disconnect() {} };
    t.after(() => { globalThis.ResizeObserver = before; });
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs' };
    const stack = new Map();
    const dashboard = initDashboard({ state, layers: { push: layer => stack.set(layer.id, layer), remove: id => stack.delete(id) } });
    const said = () => [dashboard.page.dataset.sectionView, [...stack.keys()], stack.get('dashboard-level')?.back.label];
    assert.equal(dashboard.page.dataset.sectionView, 'page', '735 px hold the list beside a page at 16 px');
    dashboard.activateTab('costs');
    assert.deepEqual(said(), ['page', [], undefined], 'a page chosen beside the list has no Back: the list is the way to it');
    // The browser's font grows to 20 px: 40rem is 800 px, so the sheets draw one column while the box keeps its width.
    // The pane, which loses the list beside it, says so: the page now stands alone and gains the round Back to the
    // list, instead of a page with no way to it. Only the pane's observer can say it: the place's box kept its width.
    font = 20;
    const pane = dashboard.page.querySelector('.dashboard-panels');
    const heard = (box) => observers.find((observer) => observer.seen.includes(box));
    assert.ok(heard(pane), 'the pane is watched');
    assert.deepEqual(said(), ['page', [], undefined], 'nothing moves before the pane is heard');
    heard(pane).fn([{ target: pane }]);
    assert.deepEqual(said(), ['page', ['dashboard-level'], 'Dashboard'], 'one column: the page that replaced the list leads back to it');
    // Back to 16 px: two panes again. The list comes back beside the page as its rail, and its observer says so.
    font = 16;
    const list = dashboard.page.querySelector('.dashboard-tabs');
    assert.ok(heard(list), 'the list is watched');
    heard(list).fn([{ target: list }]);
    assert.deepEqual(said(), ['page', [], undefined], 'beside the list again, without Back');
    dashboard.destroy();
});

test('a page that gains its box as one column widens to two is announced shown, once, so Logs draws', (t) => {
    const { mount, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    window.CSS = { supports: () => true };
    let width = 390;
    const before = { box: NodeStub.prototype.getBoundingClientRect, observer: globalThis.ResizeObserver };
    NodeStub.prototype.getBoundingClientRect = () => ({ width });
    const observers = [];
    globalThis.ResizeObserver = class { constructor(fn) { observers.push(fn); } observe() {} disconnect() {} };
    t.after(() => { NodeStub.prototype.getBoundingClientRect = before.box; globalThis.ResizeObserver = before.observer; });
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs' };
    const dashboard = initDashboard({ state });
    // The sheets: one column's list hides the pane; from 40rem the pane stands beside it (ui.css @container sectionplace).
    dashboard.page.querySelector('.dashboard-panels').getClientRects = () => (width >= 640 ? [{ width }] : []);
    const shown = [];
    window.addEventListener('ouro:dashboard-subtab-shown', (event) => shown.push(event.detail.tab));
    const resize = (value) => { width = value; observers.forEach((fn) => fn([{ target: dashboard.page }])); };
    try {
        resize(390);
        assert.deepEqual(shown, [], 'the list alone shows no page');
        resize(735);
        assert.deepEqual(shown, ['logs'], 'widened (900 -> 1087 px): the automatic page beside the list is shown');
        resize(800);
        assert.deepEqual(shown, ['logs'], 'a page already shown is not announced again');
        state.activePage = 'chat';
        resize(390); resize(735);
        assert.deepEqual(shown, ['logs'], 'another page in front: the Dashboard shows nothing');
    } finally { dashboard.destroy(); }
});

test('a page beside the Dashboard list survives narrowing, chosen or only opened on; one column\'s Back returns to the list', async (t) => {
    for (const gesture of ['same row', 'another row', 'keyboard']) await t.test(gesture, async (sub) => {
        const { mount, window, document } = setup(sub);
        const content = new NodeStub(); content.id = 'content'; mount.append(content);
        window.CSS = { supports: () => true };
        let width = 735;
        const before = { box: NodeStub.prototype.getBoundingClientRect, observer: globalThis.ResizeObserver };
        NodeStub.prototype.getBoundingClientRect = () => ({ width });
        const observers = [];
        globalThis.ResizeObserver = class { constructor(fn) { observers.push(fn); } observe() {} disconnect() {} };
        sub.after(() => { NodeStub.prototype.getBoundingClientRect = before.box; globalThis.ResizeObserver = before.observer; });
        const layers = new Map();
        const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs' };
        const dashboard = initDashboard({ state, layers: { push: layer => layers.set(layer.id, layer), remove: id => layers.delete(id) } });
        try {
            const list = dashboard.page.querySelector('.dashboard-tabs');
            const rows = list.querySelectorAll('[data-dashboard-tab]');
            const resize = value => { width = value; observers.forEach(fn => fn([{ target: dashboard.page }])); };
            resize(390);
            assert.deepEqual([dashboard.page.dataset.sectionView, [...layers.keys()]], ['page', ['dashboard-level']], 'the page it opened on stays');
            layers.get('dashboard-level').onClose();
            // In one column the arrow keys move along the list; only a press (or the keyboard beside it) chooses a page.
            await list.fire('keydown', { target: rows[0], key: 'ArrowDown', preventDefault() {} });
            assert.deepEqual([state.dashboardActiveSubtab, dashboard.page.dataset.sectionView, layers.size], [rows[1].dataset.dashboardTab, 'auto', 0]);
            await list.fire('keydown', { target: rows[1], key: 'ArrowUp', preventDefault() {} });  // the press below is on the selected row
            assert.equal(state.dashboardActiveSubtab, rows[0].dataset.dashboardTab);
            resize(735);
            const chosen = gesture === 'same row' ? rows[0] : gesture === 'another row' ? rows[5] : rows[6];
            if (gesture === 'keyboard') await list.fire('keydown', { target: rows[0], key: 'End', preventDefault() {} });
            else await list.fire('click', { target: chosen, preventDefault() {} });
            assert.equal(state.dashboardActiveSubtab, chosen.dataset.dashboardTab);
            assert.equal(layers.size, 0);
            const control = new NodeStub('button'); dashboard.page.querySelector('.dashboard-panels').append(control); control.focus();
            resize(390);
            assert.deepEqual([dashboard.page.dataset.sectionView, [...layers.keys()]], ['page', ['dashboard-level']]);
            assert.equal(document.activeElement, control, 'resizing keeps the focused page control');
            resize(735);
            assert.deepEqual([dashboard.page.dataset.sectionView, layers.size], ['page', 0]);
            resize(390);
            layers.get('dashboard-level').onClose();
            assert.deepEqual([dashboard.page.dataset.sectionView, layers.size], ['auto', 0]);
            assert.equal(document.activeElement, chosen, 'Back returns to the chosen row');
        } finally { dashboard.destroy(); }
    });
});

test('a Dashboard deep link keeps one Back entry when it replaces the phone drawer', async () => {
    const { createLayerStack } = await import('../modules/layers.js');
    const { runInNewContext } = await import('node:vm');
    const app = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
    const door = app.slice(app.indexOf('async function openDashboardTab('), app.indexOf('// A line elsewhere'));
    for (const drawer of [false, true]) for (const allowed of [false, true]) {
        const historyCalls = [], shown = [], opened = [];
        const layers = createLayerStack({ win: null, doc: null, history: {
            pushState: () => historyCalls.push('push'), back: () => historyCalls.push('back'),
        } });
        try {
            if (drawer) layers.push({ id: 'drawer', focus: false });
            await Promise.resolve();
            const open = runInNewContext(`${door}\nopenDashboardTab`, { layers,
                showPage: async (name, options = {}) => {
                    shown.push(name);
                    if (!allowed) return false;
                    layers.batch(() => {
                        if (options.closeDrawer !== false) layers.remove('drawer');
                        options.enter?.();
                    });
                    return true;
                },
                dashboardControls: { activateTab: (name, options) => {
                    opened.push([name, options]); layers.push({ id: 'dashboard-level', page: true, focus: false });
                } },
                setMobileDrawerOpen: value => { assert.equal(value, false); layers.remove('drawer'); },
            });
            const options = { row: 'updates' };
            await open('updates', options);
            await Promise.resolve();
            assert.deepEqual(shown, ['dashboard']);
            assert.deepEqual(opened, allowed ? [['updates', options]] : []);
            assert.deepEqual(historyCalls, allowed || drawer ? ['push'] : [],
                'the handover never consumes the entry it will still need');
            if (allowed) {
                layers.remove('dashboard-level');
                await Promise.resolve();
                assert.deepEqual(historyCalls, ['push', 'back'], 'Back consumes exactly the one layer entry');
            }
        } finally { layers.destroy(); }
    }
});

test('a tab drawn before any read is no value; a read made elsewhere paints its rows and its own choice by its painter, before it is shown', async (t) => {
    const server = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'qa' });
    const host = new NodeStub();
    server.mount.appendChild(host);
    // Drawn at the app's start, as every tab is; Settings is shown, so the tab reads nothing itself.
    const state = { activePage: 'settings', dashboardActiveSubtab: 'logs' };
    const row = rowById('OUROBOROS_UPDATE_CHANNEL');
    const mounted = mountTabSettings(host, 'updates', { state, cards: [{ label: 'Which updates', solo: true }],
        onPaint: (settings) => host.querySelectorAll('[data-setting-value]').forEach((choice) =>
            choice.setAttribute('aria-pressed', String(choice.dataset.settingValue === String(settings?.OUROBOROS_UPDATE_CHANNEL ?? '')))),
        custom: () => row.control.options.map((option) => `<button data-setting-value="${option.value}" aria-pressed="false">${option.label}</button>`).join('') });
    const choices = host.querySelectorAll('[data-setting-value]');
    const facts = () => [choices.filter((choice) => choice.getAttribute('aria-pressed') === 'true').map((choice) => choice.dataset.settingValue),
        choices.map((choice) => choice.disabled), rowNode(host, 'OUROBOROS_UPDATE_CHANNEL').querySelector('[data-setting-meta]').textContent];
    assert.deepEqual(facts(), [[], [true, true, true], 'Reading…']);
    assert.deepEqual(server.calls, [], 'a tab not shown reads nothing');
    await readSettings();  // Settings read it for one of its pages
    // The row's own line takes its words back in the place "Reading…" held: the choices under it stay where they were.
    assert.deepEqual(facts(), [['qa'], [false, false, false], 'What Update installs.']);
    // A row of another page saved: the tab repaints from the last read, which it never made itself.
    server.window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings-row', page: 'models', row: 'OUROBOROS_MODEL' } }));
    assert.deepEqual(facts(), [['qa'], [false, false, false], row.meta]);
    mounted.dispose();
});

test('a shown Dashboard tab recovers its failed first read on reconnect; first open, hidden tabs and disposal read nothing', async (t) => {
    const server = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'qa' });
    const content = new NodeStub(); content.id = 'content'; server.mount.appendChild(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const listeners = new Set();
    const ws = { on: (type, fn) => { assert.equal(type, 'open'); listeners.add(fn); return () => listeners.delete(fn); } };
    const reconnect = async (previouslyConnected = true) => { listeners.forEach((fn) => fn({ previouslyConnected })); await settle(); };
    const dashboard = initDashboard({ state, ws });
    const host = dashboard.page.querySelector('#dashboard-panel-updates');
    const original = server.routes.get('/api/settings');
    server.routes.set('/api/settings', () => response({ error: 'offline' }, 500));
    const settings = mountTabSettings(host, 'updates', { state, custom: (row) => row.control.options.map((option) =>
        `<button data-setting-value="${option.value}">${option.label}</button>`).join('') });
    await settle();
    const meta = host.querySelector('[data-setting-meta]');
    const choices = host.querySelectorAll('[data-setting-value]');
    assert.equal(meta.textContent, 'Could not be read');
    assert.ok(choices.every((button) => button.disabled));
    const reads = () => server.calls.filter((url) => url === '/api/settings').length;
    const failed = reads();
    server.routes.set('/api/settings', original);
    await reconnect(false);
    state.activePage = 'settings'; await reconnect();
    state.activePage = 'dashboard'; document.hidden = true; await reconnect();
    assert.equal(reads(), failed, 'no read at first open or while off screen');
    document.hidden = false;
    await reconnect();
    assert.equal(reads(), failed + 1);
    assert.equal(meta.textContent, rowById('OUROBOROS_UPDATE_CHANNEL').meta);
    assert.ok(choices.every((button) => !button.disabled), 'the shown tab recovered without reopening');
    state.dashboardActiveSubtab = 'logs'; await reconnect();
    assert.equal(reads(), failed + 1, 'a tab with no settings needs no read');
    dashboard.destroy(); settings.dispose();
    state.dashboardActiveSubtab = 'updates'; await reconnect();
    assert.equal(reads(), failed + 1, 'disposal releases the socket subscription');
});

test('a card whose rows are all left out takes no room after a reconnect read as after its own; a card with a row shown stays', async (t) => {
    const server = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
    const content = new NodeStub(); content.id = 'content'; server.mount.appendChild(content);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    const listeners = new Set();
    const ws = { on: (type, fn) => { listeners.add(fn); return () => listeners.delete(fn); } };
    const reconnect = async () => { listeners.forEach((fn) => fn({ previouslyConnected: true })); await settle(); };
    const dashboard = initDashboard({ state, ws });
    const host = dashboard.page.querySelector('#dashboard-panel-updates');
    const original = server.routes.get('/api/settings');
    server.routes.set('/api/settings', () => response({ error: 'offline' }, 500));
    const row = rowById('OUROBOROS_UPDATE_CHANNEL');
    const settings = mountTabSettings(host, 'updates', { state, cards: [{ label: 'Which updates', solo: true }],
        custom: () => row.control.options.map((option) => `<button data-setting-value="${option.value}">${option.label}</button>`).join('') });
    await settle();
    const card = host.querySelector('section');
    const facts = () => [rowNode(card, 'OUROBOROS_UPDATE_CHANNEL').hidden, card.hidden];
    assert.deepEqual(facts(), [false, false], 'the first read failed: the row says so and its card stands');
    // A deployment that updates the installation itself: the reconnect's read leaves the row out, and its card with it.
    server.routes.set('/api/settings', () => response({ OUROBOROS_UPDATE_CHANNEL: 'stable', _meta: { policy_state: { deployment: { managed: true } } } }));
    await reconnect();
    assert.deepEqual(facts(), [true, true], 'the reconnect read hides the card whose every row it left out');
    // The same document read on an ordinary install: the row returns and its card with it, whichever read brings it.
    server.routes.set('/api/settings', original);
    await reconnect();
    assert.deepEqual(facts(), [false, false], 'a card with a row shown stays');
    dashboard.destroy(); settings.dispose();
});

test('a card whose rows are all left out hides after a reconnect read whatever its row\'s write left: refused, unknown, or still out and then refused', async (t) => {
    for (const mode of ['refused', 'unknown', 'busy']) {
        const server = settingsServer(t, { OUROBOROS_UPDATE_CHANNEL: 'stable' });
        const content = new NodeStub(); content.id = 'content'; server.mount.appendChild(content);
        const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
        const listeners = new Set();
        const ws = { on: (type, fn) => { listeners.add(fn); return () => listeners.delete(fn); } };
        const reconnect = async () => { listeners.forEach((fn) => fn({ previouslyConnected: true })); await settle(); };
        const dashboard = initDashboard({ state, ws });
        const host = dashboard.page.querySelector('#dashboard-panel-updates');
        const ordinary = server.routes.get('/api/settings');
        let managed = false;
        let post = null;
        server.routes.set('/api/settings', async (url, init = {}) => {
            if (init.method === 'POST' && mode === 'unknown') throw new TypeError('Failed to fetch');
            if (init.method === 'POST' && mode === 'busy') { post = deferred(); await post.promise; }
            if (init.method === 'POST') return response({ saved: false, error: 'OUROBOROS_UPDATE_CHANNEL is fixed by this deployment.' }, 403);
            return managed ? response({ OUROBOROS_UPDATE_CHANNEL: 'stable', _meta: { policy_state: { deployment: { managed: true } } } }) : ordinary(url, init);
        });
        const row = rowById('OUROBOROS_UPDATE_CHANNEL');
        const settings = mountTabSettings(host, 'updates', { state, cards: [{ label: 'Which updates', solo: true }],
            custom: () => row.control.options.map((option) => `<button data-setting-value="${option.value}">${option.label}</button>`).join('') });
        await settle();
        const card = host.querySelector('section');
        const node = rowNode(card, 'OUROBOROS_UPDATE_CHANNEL');
        const facts = () => [node.hidden, card.hidden];
        assert.deepEqual(facts(), [false, false], `${mode}: read on an ordinary install, the row and its card stand`);
        await host.fire('click', { target: node.querySelectorAll('[data-setting-value]').find((choice) => choice.dataset.settingValue === 'qa') });
        await settle();
        assert.ok(mode === 'busy' ? post : result(card, 'OUROBOROS_UPDATE_CHANNEL'), `${mode}: the write is out or its outcome is said`);
        // The deployment starts to update the installation itself; the reconnect's read leaves the row out, its card with it.
        managed = true;
        await reconnect();
        assert.deepEqual(facts(), [true, true], `${mode}: the reconnect read hides the card whose every row it left out`);
        if (post) { post.resolve(); await settle(); assert.deepEqual(facts(), [true, true], `${mode}: the write refused after it changes nothing`); }
        // An ordinary document again: the row returns and its card with it.
        managed = false;
        await reconnect();
        assert.deepEqual(facts(), [false, false], `${mode}: a card with a row shown stays`);
        dashboard.destroy(); settings.dispose();
    }
});

test('a tab\'s settings are read when either list shows its page, left when it leaves, and read again at a reconnect for the page on screen', async (t) => {
    // Storage's one body with its row, in its Dashboard panel as storage.js mounts them, and Settings' level for it
    // (live_pages.js). The lists speak as the app's do: the shell's place, the Dashboard's tab, Settings' level.
    const server = settingsServer(t, { OUROBOROS_GC_RETENTION_DAYS: 7 });
    const content = new NodeStub(); content.id = 'content'; server.mount.appendChild(content);
    const state = { activePage: 'chat', dashboardActiveSubtab: 'activity', settingsPath: '' };
    const sockets = new Set();
    const ws = { on: (_type, fn) => { sockets.add(fn); return () => sockets.delete(fn); } };
    const reconnect = async () => { sockets.forEach((fn) => fn({ previouslyConnected: true })); await settle(); };
    const dashboard = initDashboard({ state, ws });
    const panel = dashboard.page.querySelector('#dashboard-panel-storage');
    const body = new NodeStub(); body.className = 'dashboard-body';
    panel.appendChild(body);
    const unmount = mountLivePage('storage', { state, body });
    const rows = mountTabSettings(body, 'storage', { state });
    const level = new NodeStub('section');
    hostLivePage('storage', level);
    t.after(() => { rows.dispose(); unmount(); dashboard.destroy(); });
    const reads = () => server.calls.filter((url) => url === '/api/settings').length;
    const place = (page) => { state.activePage = page; server.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } })); };
    const levelOf = (path) => { state.settingsPath = path; settingsShows(path, 'opened'); };
    // Settings saved from somewhere that names no row (another window, a page that writes the document whole).
    const savedElsewhere = async () => { server.window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings' } })); await settle(); };
    await settle();
    assert.equal(reads(), 0, 'no list shows the page: nothing is read');
    await reconnect();
    await savedElsewhere();
    assert.equal(reads(), 0, 'nor at a reconnect, nor for a save elsewhere');
    // Settings opens the page: its rows are read where the one body now stands.
    place('settings');
    levelOf('storage');
    await settle();
    assert.deepEqual([reads(), body.parentElement, rowNode(body, 'OUROBOROS_GC_RETENTION_DAYS') !== null], [1, level, true], 'read once under Settings, in the one body');
    await savedElsewhere();
    assert.equal(reads(), 2, 'a save elsewhere reads again for a page Settings shows');
    await reconnect();
    assert.equal(reads(), 3, 'and so does a reconnect');
    // Another level of Settings: the page has left, and nobody reads for it.
    levelOf('models');
    await reconnect();
    await savedElsewhere();
    assert.equal(reads(), 3, 'a page no list shows is read for by nobody');
    // The Dashboard takes the body back and reads; a reconnect reads once more there.
    place('dashboard');
    dashboard.activateTab('storage');
    await settle();
    assert.deepEqual([reads(), body.parentElement], [4, panel], 'read under the Dashboard, in its panel again');
    await reconnect();
    assert.equal(reads(), 5);
});

test('Costs keeps its Refresh in the page, in sight, where no band took it', async (t) => {
    // app.js hands Costs the Dashboard's band (`setControls`), and the control then goes with the page to the band of the
    // list that shows it (live_pages.js). Mounted without a band the page keeps its own button, shown or not.
    const { mount, routes, window } = setup(t);
    for (const path of ['/api/cost-breakdown', '/api/settings', '/api/consciousness', '/api/claudexor/status?view=quota']) routes.set(path, response({}, 503));
    const state = { activePage: 'chat', dashboardActiveSubtab: 'costs' };
    const costs = initCosts({ mount, state, openSettings() {}, openDashboardTab() {} });
    t.after(() => costs.destroy());
    const refresh = mount.querySelector('#page-costs').querySelector('#btn-refresh-costs');
    assert.deepEqual([Boolean(refresh), refresh.hidden], [true, false], 'in the page, not hidden, while no list shows the page');
    state.activePage = 'dashboard';
    shown(window, 'costs');
    await settle();
    assert.deepEqual([refresh.parentElement, refresh.hidden], [mount.querySelector('#page-costs'), false], 'and where the page is shown');
});
