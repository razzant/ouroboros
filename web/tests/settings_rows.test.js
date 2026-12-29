// The row that saves itself (settings_controls.js) and its data (settings_rows.js), against a fake settings server
// that answers like the server (gateway/owner_settings.py): a receipt (`changes`: old, new and the installed value's
// token) for each key the write changed and for no other, and a 409 when a key's `if_unchanged` token is stale.
import assert from 'node:assert/strict';
import test from 'node:test';

import { CONFIRMS, bindSettingRows, commitSetting, forgetSettingRows, inTurn, outcomeLine, readSettings, saveWords, sinceWords, settingsReadMessage, settingsRow, settingsSnapshot, writeEntry } from '../modules/settings_controls.js';
import { ENGLISH, RUSSIAN, overlayPage, speak } from './helpers/overlay_page.js';
import { STATE_READ_LIFETIME_MS } from '../modules/api_client.js';
import { setRowMeta } from '../modules/ui_primitives.js';
import { isLivePage } from '../modules/live_pages.js';
import { isDoorId } from '../modules/settings_pages.js';
import { HAND_WRITTEN, HOME_ROWS, ROWS, rowById, rowsOf } from '../modules/settings_rows.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 8) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };

const option = (value, label) => ({ value, label });
const testRow = (id, control, extra = {}) => ({ id, keys: [id], page: 'test', fold: false, name: id, meta: `${id} meta`, more: '',
    control, aliases: [], writer: 'generic', codec: '', confirm: '', hiddenWhen: '', ...extra });
const SWITCH = testRow('T_SWITCH', { kind: 'switch' }, { codec: 'bool' });
const STRIP = testRow('T_REVIEW', { kind: 'strip', options: [option('advisory', 'Advisory'), option('blocking', 'Blocking')] });
const SECRET = testRow('T_SECRET', { kind: 'secret' });
const ACCESS = testRow('T_ACCESS', { kind: 'strip', options: [option('light', 'Light'), option('pro', 'Pro'), option('cyber_pro', 'Cyber Pro')] },
    { writer: 'runtimeMode', confirm: 'raiseAccess' });
const CHECKER = testRow('OUROBOROS_MODEL_SAFETY', { kind: 'text' }, { writer: 'checker' });
const [WAKE_MIN, WAKE_MAX] = ['OUROBOROS_BG_WAKEUP_MIN', 'OUROBOROS_BG_WAKEUP_MAX'];
const WAKE = testRow('T_WAKE', { kind: 'pair', unit: 's', min: 60, labels: ['Shortest wait', 'Longest wait'] }, { keys: [WAKE_MIN, WAKE_MAX] });
// Options that each carry a line of meaning: drawn one under another (`choices`), or a strip that says the chosen one's.
const noted = (value, label, note) => ({ value, label, note });
const LADDER = testRow('T_ACCESS', { kind: 'choices', options: [noted('light', 'Light', 'Its own code is closed.'),
    noted('pro', 'Pro', 'Its core is open, through review.'), noted('cyber_pro', 'Cyber Pro', 'It decides.')] }, { writer: 'runtimeMode' });
const NOTED = testRow('T_REVIEW', { kind: 'strip', options: [noted('advisory', 'Advisory', 'It decides.'), noted('blocking', 'Blocking', 'It waits.')] });
const TEST_ROWS = [SWITCH, STRIP, SECRET, ACCESS, CHECKER, WAKE];
const [TOTAL, PER_TASK, ALLOWANCE, ROUNDS, MONTHLY] = ['TOTAL_BUDGET', 'OUROBOROS_PER_TASK_COST_USD', 'OUROBOROS_CONSCIOUSNESS_DAILY_USD',
    'OUROBOROS_MAX_ROUNDS', 'OUROBOROS_MONTHLY_BUDGET_USD'].map(rowById);

const EFFECTS = { TOTAL_BUDGET: 'now', OUROBOROS_PER_TASK_COST_USD: 'next_task', OUROBOROS_CONSCIOUSNESS_DAILY_USD: 'next_wake',
    OUROBOROS_MAX_ROUNDS: 'next_task', OUROBOROS_TASK_ABS_CEILING_SEC: 'next_task', T_SWITCH: 'now', T_REVIEW: 'next_task',
    T_SECRET: 'next_task', T_ACCESS: 'restart', OUROBOROS_MODEL_SAFETY: 'next_call', OUROBOROS_EXTRA_CA_BUNDLE: 'next_task_engine',
    [WAKE_MIN]: 'next_wake', [WAKE_MAX]: 'next_wake' };

function fakeServer(routes, values = {}) {
    const server = { log: [], posts: [], answers: [], version: 0, values: { TOTAL_BUDGET: 200, OUROBOROS_PER_TASK_COST_USD: 50,
        OUROBOROS_CONSCIOUSNESS_DAILY_USD: 10, OUROBOROS_MAX_ROUNDS: 'unlimited', OUROBOROS_TASK_ABS_CEILING_SEC: 600, T_SWITCH: false,
        T_REVIEW: 'advisory', T_SECRET: '', T_ACCESS: 'light', OUROBOROS_MODEL_SAFETY: 'model-a', [WAKE_MIN]: 1800, [WAKE_MAX]: 3600, ...values } };
    server.tokens = Object.fromEntries(Object.keys(server.values).map((key) => [key, `${key}@0`]));
    server.document = () => ({ ...structuredClone(server.values), _meta: { effects: EFFECTS, tokens: { ...server.tokens },
        setup_contract: { budgetFields: [{ stateKey: 'totalBudget', settingKey: 'TOTAL_BUDGET', min: '0.01' },
            { stateKey: 'perTaskCostUsd', settingKey: 'OUROBOROS_PER_TASK_COST_USD', min: '0.01' }] } } });
    const same = (a, b) => JSON.stringify(a) === JSON.stringify(b) || (typeof a !== 'object' && typeof b !== 'object' && String(a) === String(b));
    server.save = (body) => {
        const stale = Object.keys(body.if_unchanged || {}).filter((key) => body.if_unchanged[key] !== server.tokens[key]);
        if (stale.length) return response({ error: `${stale[0]} changed since it was read.`, saved: false, code: 'settings_changed_elsewhere' }, 409);
        const changes = {};
        for (const [key, value] of Object.entries(body)) {
            if (['if_unchanged', 'allow_empty_review_pool', 'unset', 'undo'].includes(key) || same(server.values[key], value)) continue;
            server.version += 1;
            changes[key] = { old: server.values[key], new: value, token: `${key}@${server.version}` };
            server.values[key] = value;
            server.tokens[key] = changes[key].token;
        }
        return response({ status: 'saved', changes });
    };
    routes.set('/api/settings', async (_url, init = {}) => {
        if (init.method !== 'POST') { server.log.push('GET'); return response(server.document()); }
        const body = JSON.parse(init.body);
        server.log.push('POST');
        server.posts.push(body);
        const answer = server.answers.shift();
        return answer ? answer(body) : server.save(body);
    });
    return server;
}

async function start(t, rows, { values = {}, ctx = {} } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, values);
    await readSettings();
    return { ...env, server, view: draw(rows, ctx) };
}

function draw(rows, ctx = {}) {
    const container = new NodeStub();
    container.innerHTML = rows.map((row) => settingsRow(row, ctx)).join('');
    const bound = bindSettingRows(container, { rows: TEST_ROWS, ...ctx });
    return {
        container, bound,
        field: (row) => container.querySelector(`#setting-${row.id}`),
        line: (row) => container.querySelector(`#setting-${row.id}-result`).textContent,
        meta: (row) => container.querySelector(`#setting-${row.id}-meta`).textContent,
        undo: () => container.querySelector('[data-setting-undo]'),
        async type(row, text) {
            const input = container.querySelector(`#setting-${row.id}`);
            input.value = text;
            await container.fire('input', { target: input });
            await container.fire('change', { target: input });
            await settle();
        },
        async press(target) { await container.fire('click', { target }); await settle(); },
        /** Words typed and not left yet. */
        async write(input, text) { input.focus(); input.value = text; await container.fire('input', { target: input }); },
        /** One press of Escape in a field; true: the row spent it, so nothing behind the row hears it (layers.js). */
        async escape(input) {
            let spent = false;
            await container.fire('keydown', { target: input, key: 'Escape', preventDefault: () => { spent = true; } });
            return spent;
        },
        /** The field is left for good. An engine may take the text put back for a change and say so first. */
        async leave(input, { change = true } = {}) {
            if (change) await container.fire('change', { target: input });
            globalThis.document.activeElement = globalThis.document.body;
            await container.fire('focusout', { target: input, relatedTarget: null });
            await settle();
        },
    };
}

test('a typed value commits on change, never on input, once; it says what it was and Undo re-posts it with the token', async (t) => {
    const { server, view } = await start(t, [TOTAL]);
    const input = view.field(TOTAL);
    assert.equal(input.value, '200');
    for (const text of ['2', '25', '250']) {
        input.value = text;
        await view.container.fire('input', { target: input });
    }
    await settle();
    assert.deepEqual(server.posts, [], 'typing sends nothing');
    await view.container.fire('change', { target: input });
    await settle();
    assert.deepEqual(server.posts, [{ TOTAL_BUDGET: 250 }], 'one body: the row\'s key, no token for an ordinary write');
    assert.equal(view.line(TOTAL), 'Saved · was 200 · Undo');
    await view.press(view.undo());
    assert.deepEqual(server.posts[1], { TOTAL_BUDGET: 200, if_unchanged: { TOTAL_BUDGET: 'TOTAL_BUDGET@1' } });
    assert.equal(input.value, '200');
    assert.equal(view.line(TOTAL), 'Saved · was 250 · Undo');
});

test('Undo presents the proof its receipt returned for a stored value no new save may write, and only then', async (t) => {
    const { server, view } = await start(t, [TOTAL, ALLOWANCE], { values: { TOTAL_BUDGET: 0, [ALLOWANCE.id]: 0 } });
    assert.equal(view.meta(TOTAL), 'No limit set');
    assert.equal(view.container.querySelector('[data-setting-no-limit]'), null);
    server.answers.push(async (body) => {
        const receipt = await server.save(body).json();
        receipt.changes.TOTAL_BUDGET.undo = 'proof-1';  // the server's proof of this change's inverse (#5233)
        return response(receipt);
    });
    await view.type(TOTAL, '250');
    assert.deepEqual(server.posts[0], { TOTAL_BUDGET: 250 });
    assert.equal(view.meta(TOTAL), TOTAL.meta);
    assert.equal(view.line(TOTAL), 'Saved · was no limit · Undo');
    await view.press(view.undo());
    assert.deepEqual(server.posts[1], { TOTAL_BUDGET: 0, if_unchanged: { TOTAL_BUDGET: 'TOTAL_BUDGET@1' },
        undo: { TOTAL_BUDGET: 'proof-1' } });
    assert.equal(view.meta(TOTAL), 'No limit set');
    assert.equal(view.line(TOTAL), 'Saved · was 250 · Undo');
    await view.press(view.undo());
    assert.deepEqual(server.posts[2], { TOTAL_BUDGET: 250, if_unchanged: { TOTAL_BUDGET: 'TOTAL_BUDGET@2' } });
    assert.equal(view.line(TOTAL), 'Saved · was no limit · Undo');
    assert.equal(view.meta(ALLOWANCE), ALLOWANCE.meta, 'a daily allowance of zero allows no spend');
    await view.type(ALLOWANCE, '4');
    assert.match(view.line(ALLOWANCE), /was 0/);
});

test('a row put away while a read repaints and shown again (a level kept for a return) still says its result', async (t) => {
    const { server, view } = await start(t, [TOTAL]);
    const [node] = view.container.querySelectorAll('[data-setting-row]');
    let away = true;
    Object.defineProperty(node, 'isConnected', { get: () => !away });
    await readSettings();  // a fresh read repaints the rows on screen while this one is away
    away = false;
    await view.type(TOTAL, '250');
    assert.deepEqual(server.posts, [{ TOTAL_BUDGET: 250 }]);
    assert.equal(view.line(TOTAL), 'Saved · was 200 · Undo', 'the row it is used through paints again');
});

test('Undo restores absence with unset, and restores a previously stored value with an assignment', async (t) => {
    for (const oldAbsent of [true, false]) await t.test(oldAbsent ? 'absent' : 'stored', async (t) => {
        const { server, view } = await start(t, [TOTAL]);
        server.answers.push(async (body) => {
            const receipt = await server.save(body).json();
            if (oldAbsent) receipt.changes.TOTAL_BUDGET.old_absent = true;
            return response(receipt);
        });
        const outcome = await commitSetting(TOTAL, 250);
        assert.deepEqual(outcome.unset, oldAbsent ? ['TOTAL_BUDGET'] : []);
        assert.equal(view.line(TOTAL), 'Saved · was 200 · Undo');
        // The real server resolves the omitted key to its effective default in the receipt.
        if (oldAbsent) server.answers.push(() => server.save({ TOTAL_BUDGET: 200 }));
        await view.press(view.undo());
        assert.deepEqual(server.posts[1], {
            ...(oldAbsent ? { unset: ['TOTAL_BUDGET'] } : { TOTAL_BUDGET: 200 }),
            if_unchanged: { TOTAL_BUDGET: 'TOTAL_BUDGET@1' },
        });
        assert.equal(server.posts.length, 2);
        assert.equal(view.field(TOTAL).value, '200');
        assert.equal(view.line(TOTAL), 'Saved · was 250 · Undo');
    });
});

test('Undo uses the effective inverse supplied by the fresh-limit receipt, not its stored absence', async (t) => {
    const { server, view } = await start(t, [ROUNDS]);
    server.answers.push(async (body) => {
        const receipt = await server.save(body).json();
        Object.assign(receipt.changes[ROUNDS.id], { old_absent: true, undo_unset: false });
        return response(receipt);
    });
    await view.type(ROUNDS, '15');
    await view.press(view.undo());
    assert.deepEqual(server.posts[1], { [ROUNDS.id]: 'unlimited', if_unchanged: { [ROUNDS.id]: `${ROUNDS.id}@1` } });
});

test('A former no-limit budget whose Undo proof is gone reports the unavailable action, not a new edit', async (t) => {
    const { server, view } = await start(t, [PER_TASK], { values: { [PER_TASK.id]: 0 } });
    assert.equal(view.meta(PER_TASK), 'No limit set');
    server.answers.push(async (body) => {
        const receipt = await server.save(body).json();
        receipt.changes[PER_TASK.id].undo = 'proof-1';
        return response(receipt);
    });
    await view.type(PER_TASK, '13');
    const text = 'This Undo is no longer available. Reload Settings to see the current value.';
    server.answers.push(() => response({ error: text, saved: false, code: 'settings_changed_elsewhere',
        reason_code: 'settings_undo_unavailable' }, 409));
    await view.press(view.undo());
    assert.equal(view.line(PER_TASK), text);
    assert.equal(view.field(PER_TASK).value, '13');
    assert.equal(server.log.at(-1), 'GET');
});

test('Undo of a value changed on another device says so, shows the current value and writes nothing more', async (t) => {
    const { server, view } = await start(t, [TOTAL]);
    await view.type(TOTAL, '250');
    Object.assign(server.values, { TOTAL_BUDGET: 300 });
    server.tokens.TOTAL_BUDGET = 'elsewhere';
    server.answers.push(() => response({ error: 'TOTAL_BUDGET changed since it was read.', saved: false, code: 'settings_changed_elsewhere' }, 409));
    await view.press(view.undo());
    assert.deepEqual(server.posts.at(-1), { TOTAL_BUDGET: 200, if_unchanged: { TOTAL_BUDGET: 'TOTAL_BUDGET@1' } });
    assert.equal(view.line(TOTAL), 'Changed on another device. This is the current value.');
    assert.equal(view.field(TOTAL).value, '300');
    assert.equal(server.posts.length, 2);
    assert.equal(server.log.at(-1), 'GET', 'the row read the current value after the refusal');
});

test('Undo of a pair writes only the bounds its receipt changed, each on its own token', async (t) => {
    const { server, view } = await start(t, [WAKE]);
    const [shortest, longest] = view.container.querySelectorAll('[data-setting-control]');
    const type = async (pair) => {
        for (const [i, input] of [shortest, longest].entries()) {
            if (input.value === pair[i]) continue;
            input.value = pair[i];
            await view.container.fire('input', { target: input });
        }
        await view.container.fire('change', { target: shortest });
        await settle();
    };
    assert.deepEqual([shortest.value, longest.value], ['1800', '3600']);
    // One bound changed: the other may be supplied only at launch and must not be stored.
    await type(['2400', '3600']);
    assert.deepEqual(server.posts[0], { [WAKE_MIN]: 2400 });
    assert.equal(view.line(WAKE), 'Saved · applies from the next wake · was 1800 to 3600 · Undo');
    // Another device sets the longest wait before Undo is pressed.
    Object.assign(server.values, { [WAKE_MAX]: 7200 });
    server.tokens[WAKE_MAX] = 'elsewhere';
    await view.press(view.undo());
    assert.deepEqual(server.posts[1], { [WAKE_MIN]: 1800, if_unchanged: { [WAKE_MIN]: `${WAKE_MIN}@1` } },
        'Undo writes the bound it undoes and nothing else');
    assert.deepEqual([server.values[WAKE_MIN], server.values[WAKE_MAX]], [1800, 7200], 'the other device\'s bound stands');
    // Both bounds changed: Undo writes both, each on the token its own change installed.
    await type(['600', '900']);
    assert.deepEqual(server.posts[2], { [WAKE_MIN]: 600, [WAKE_MAX]: 900 });
    await view.press(view.undo());
    assert.deepEqual(server.posts[3], { [WAKE_MIN]: 1800, [WAKE_MAX]: 7200, if_unchanged: { [WAKE_MIN]: `${WAKE_MIN}@3`, [WAKE_MAX]: `${WAKE_MAX}@4` } });
    assert.deepEqual([server.values[WAKE_MIN], server.values[WAKE_MAX]], [1800, 7200]);
    assert.equal(server.posts.length, 4);
});

test('one row is one queue: a value given during a write waits, the newest replaces it, and it goes after alone', async (t) => {
    const { server, view, document } = await start(t, [PER_TASK]);
    const gate = deferred();
    server.answers.push((body) => gate.promise.then(() => server.save(body)));
    const input = view.field(PER_TASK);
    input.focus();
    const first = commitSetting(PER_TASK, 60);
    await settle();
    assert.equal(input.disabled, true, 'the control in flight is disabled');
    assert.equal(input.getAttribute('aria-busy'), 'true');
    assert.equal(view.line(PER_TASK), '', 'nothing else is drawn for saving');
    document.activeElement = document.body;  // disabling took the focus away
    const second = commitSetting(PER_TASK, 70);
    const third = commitSetting(PER_TASK, 80);
    await settle();
    assert.deepEqual(server.posts, [{ OUROBOROS_PER_TASK_COST_USD: 60 }], 'never a second write beside the one in flight');
    gate.resolve();
    const outcomes = await Promise.all([first, second, third]);
    await settle();
    assert.deepEqual(server.posts.map((body) => body.OUROBOROS_PER_TASK_COST_USD), [60, 80], 'the newest waiting value, alone');
    assert.equal(outcomes[1], outcomes[2], 'the replaced value answers what replaced it');
    assert.equal(input.disabled, false);
    assert.equal(input.getAttribute('aria-busy'), null);
    assert.equal(document.activeElement, input, 'the focus comes back to the control when it is free');
    assert.equal(view.line(PER_TASK), 'Saved · applies to new tasks · was 60 · Undo');
});

test('a shared Settings queue writes each job’s own keys after an unanswered write', async (t) => {
    const { server } = await start(t, [], { values: { A: 1, B: 2 } });
    const on = testRow('one-editor', { kind: 'custom' }, { keys: ['A', 'B'] });
    const off = { ...on, keys: ['A'] };
    const waiting = deferred();
    server.answers.push(() => waiting.promise.then(() => response({ saved: null, error: 'The reply is missing.' }, 504)));
    const first = commitSetting(on, [10, 20]);
    await settle();
    const second = commitSetting(off, 30);
    waiting.resolve();
    assert.deepEqual((await Promise.all([first, second])).map((result) => result.state), ['unknown', 'saved']);
    assert.deepEqual(server.posts, [{ A: 10, B: 20 }, { A: 30 }]);
    assert.deepEqual([settingsSnapshot().A, settingsSnapshot().B], [30, 2]);
    assert.deepEqual(server.log, ['GET', 'POST', 'GET', 'GET', 'POST']);
});

test('a Settings write rereads only an unordered competing token, keeping any later document', async (t) => {
    for (const later of [false, true]) await t.test(later ? 'GET observed later commit' : 'GET observed earlier commit', async (t) => {
        const { server, view } = await start(t, [TOTAL]);
        const gate = deferred();
        server.answers.push(async (body) => {
            const answer = later ? server.save(body) : null;
            await gate.promise;
            return answer || server.save(body);
        });
        const saving = view.type(TOTAL, '400');
        await settle();
        server.values.TOTAL_BUDGET = 300;
        server.tokens.TOTAL_BUDGET = 'another-device';
        await readSettings();
        gate.resolve();
        await saving;
        await settle();
        assert.deepEqual(server.log, ['GET', 'POST', 'GET', 'GET'], 'one post-acknowledgement GET, no second write');
        assert.equal(view.field(TOTAL).value, later ? '300' : '400');
        assert.match(view.line(TOTAL), /^Saved/);
    });
});

test('a refusal keeps the typed text and says the server\'s sentence; a value refused here sends nothing', async (t) => {
    const { server, view } = await start(t, [TOTAL, ALLOWANCE, ROUNDS]);
    server.answers.push(() => response({ error: "OUROBOROS_MAX_ROUNDS must be a positive integer or 'unlimited'.", saved: false }, 400));
    await view.type(ROUNDS, '0');
    assert.deepEqual(server.posts, [{ OUROBOROS_MAX_ROUNDS: 0 }], 'a bound that may be unlimited goes to the server as typed');
    assert.equal(view.line(ROUNDS), "Not saved. OUROBOROS_MAX_ROUNDS must be a positive integer or 'unlimited'.");
    assert.equal(view.field(ROUNDS).value, '0');
    await readSettings();
    view.bound.paint();
    assert.equal(view.field(ROUNDS).value, '0', 'a refresh does not put the stored value over the refused text');
    await view.type(TOTAL, 'abc');
    await view.type(ALLOWANCE, '-1');
    assert.equal(server.posts.length, 1);
    assert.equal(view.line(TOTAL), 'Not saved. Enter a number, 0.01 or more.', 'the setup contract\'s bound');
    assert.equal(view.line(ALLOWANCE), 'Not saved. Enter a number, 0 or more.', 'the server would clamp it, so the row refuses it');
    assert.equal(view.field(ALLOWANCE).value, '-1');
    await view.container.fire('input', { target: view.field(ALLOWANCE) });
    assert.equal(view.line(ALLOWANCE), '', 'an edit of the row ends its result');
    // In another language the page's own reason is said in it, inside the same phrase; the server's stays as it came.
    speak({ ...RUSSIAN, entries: { 'Not saved. {message}': { text: 'Не сохранено. {message}' }, 'Enter a number, {n} or more.': { text: 'Введите число от {n}.' },
        '{line}. Changes made since are not saved yet.': { text: '{line}. Новое ещё не сохранено.' } } });
    t.after(() => speak(ENGLISH));
    await view.type(TOTAL, 'abc');
    assert.equal(view.line(TOTAL), 'Не сохранено. Введите число от 0.01.');
    assert.equal(sinceWords({ state: 'refused', message: 'quill refused it' }, true).text, 'Не сохранено. quill refused it. Новое ещё не сохранено.');
});

test('Escape puts the saved value back into the field being changed and sends nothing; the next Escape is the page’s', async (t) => {
    const { server, view } = await start(t, [TOTAL, ROUNDS, CHECKER, SECRET]);
    for (const [row, typed, saved] of [[TOTAL, '2500', '200'], [ROUNDS, '15', ''], [CHECKER, 'model-b', 'model-a'], [SECRET, 'sk-new', '']]) {
        const input = view.field(row);
        input.focus();
        assert.equal(await view.escape(input), false, `${row.id}: a field nobody typed in leaves the press to the page`);
        await view.write(input, typed);
        assert.equal(await view.escape(input), true, row.id);
        assert.deepEqual([input.value, input.dataset.settingDirty, view.line(row)], [saved, undefined, ''], row.id);
        assert.equal(await view.escape(input), false, `${row.id}: spent once`);
        await view.leave(input);
        assert.deepEqual([input.value, view.line(row)], [saved, ''], `${row.id}: left as it stood`);
    }
    assert.equal(view.container.querySelector('[data-setting-no-limit]').getAttribute('aria-pressed'), 'true');
    assert.deepEqual(server.posts, []);
    // A better value typed after it is saved on leaving, as ever; and what a save said is nothing to take back.
    const total = view.field(TOTAL);
    await view.write(total, '2500');
    await view.escape(total);
    await view.write(total, '250');
    await view.leave(total);
    assert.equal(await view.escape(total), false);
    assert.deepEqual([server.posts, view.line(TOTAL)], [[{ TOTAL_BUDGET: 250 }], 'Saved · was 200 · Undo']);
    await view.write(total, '2500');
    await view.write(total, '250');
    assert.equal(await view.escape(total), false, 'typed back by hand, nothing is left to take back');
    // A word an input method is still composing is that method's Escape.
    await view.write(total, '260');
    await view.container.fire('keydown', { target: total, key: 'Escape', isComposing: true, preventDefault: () => assert.fail('spent') });
    assert.equal(total.value, '260');
    // The field left, a value filled in at once (a password manager says no more than `change`) is a change again.
    await view.escape(total);
    await view.leave(total);
    total.value = '300';
    await view.container.fire('change', { target: total });
    await settle();
    assert.deepEqual(server.posts.slice(1), [{ TOTAL_BUDGET: 300 }]);
});

test('Escape takes a refused text back with its reason, typed over or not', async (t) => {
    let paints = 0;
    const { server, view } = await start(t, [TOTAL], { ctx: { onPaint: () => { paints += 1; } } });
    const input = view.field(TOTAL);
    for (const over of [null, 'abcd']) {
        await view.type(TOTAL, 'abc');
        assert.deepEqual([input.value, view.line(TOTAL)], ['abc', 'Not saved. Enter a number, 0.01 or more.']);
        if (over) await view.write(input, over);
        paints = 0;
        assert.equal(await view.escape(input), true);
        assert.deepEqual([input.value, view.line(TOTAL), paints], ['200', '', 1], 'the saved value, never the text refused before; the row is painted once');
        await view.leave(input);
    }
    await view.type(TOTAL, 'abc');
    await view.escape(input);
    view.bound.dispose();
    const again = draw([TOTAL]);
    assert.deepEqual([again.field(TOTAL).value, again.line(TOTAL), server.posts], ['200', '', []], 'nothing of it comes back with the page');
});

test('a text whose save got no answer may be saved: Escape leaves it and its words alone until it is typed over', async (t) => {
    const { server, view } = await start(t, [TOTAL]);
    const input = view.field(TOTAL);
    server.answers.push(() => response({ error: 'The save did not answer in time.', saved: null }, 503));
    await view.type(TOTAL, '250');
    assert.deepEqual([await view.escape(input), input.value, view.line(TOTAL)], [false, '250', 'Not confirmed yet']);
    await view.write(input, '2500');
    assert.deepEqual([await view.escape(input), input.value, server.posts.length], [true, '200', 1], 'what the last read shows');
});

test('Escape in one bound of a pair keeps the other: its text and its reason, which nothing sends again, and its write on the way', async (t) => {
    const { server, view } = await start(t, [WAKE]);
    const [shortest, longest] = view.container.querySelectorAll('[data-setting-control]');
    const shown = () => [shortest.value, longest.value, view.line(WAKE)];
    const commit = async (input, text) => { await view.write(input, text); await view.container.fire('change', { target: input }); await settle(); };
    await view.write(longest, '4000');
    assert.equal(await view.escape(longest), true);
    await view.leave(longest);
    assert.deepEqual([shown(), server.posts], [['1800', '3600', ''], []]);

    const above = () => response({ error: 'The shortest wait is above the longest.', saved: false }, 400);
    server.answers.push(above);
    await commit(shortest, '5000');
    const refused = ['5000', '3600', 'Not saved. The shortest wait is above the longest.'];
    longest.focus();
    assert.deepEqual([await view.escape(longest), shown()], [false, refused], 'the refused text is not in this field');
    await view.write(longest, '6000');
    assert.equal(await view.escape(longest), true);
    assert.deepEqual(shown(), refused, 'the refused bound says again why it is not saved');
    assert.equal(await view.escape(longest), false, 'this field holds nothing more');
    await view.leave(longest, { change: false });
    assert.deepEqual([shown(), server.posts.length], [refused, 1], 'and leaving the row sends nothing');
    shortest.focus();
    assert.equal(await view.escape(shortest), true);
    await view.leave(shortest);
    assert.deepEqual([shown(), server.posts.length], [['1800', '3600', ''], 1], 'and is taken back in its own field');

    const gate = deferred();
    server.answers.push((body) => gate.promise.then(() => server.save(body)));
    await commit(shortest, '2400');
    await view.write(longest, '9');
    await view.escape(longest);
    await view.write(shortest, '24000');
    assert.equal(await view.escape(shortest), true);
    assert.deepEqual(shown().slice(0, 2), ['2400', '3600'], 'what is on its way to the server is no draft');
    gate.resolve();
    await view.leave(shortest);
    assert.deepEqual([server.posts.at(-1), server.posts.length, shown().slice(0, 2)], [{ [WAKE_MIN]: 2400 }, 2, ['2400', '3600']]);
});

test('the model concurrency row refuses a fraction and accepts zero, negative and positive whole numbers, and a blank', async (t) => {
    const row = rowById('OUROBOROS_MODEL_MAX_CONCURRENCY');
    const { server, view } = await start(t, [row, TOTAL], { values: { [row.id]: 3 } });
    await view.type(row, '2.5');
    assert.equal(server.posts.length, 0, 'a fraction must not reach the server that rounds it');
    assert.match(view.line(row), /^Not saved\./);
    assert.equal(view.field(row).value, '2.5');
    for (const value of [0, -1, 7]) {
        await view.type(row, String(value));
        assert.deepEqual(server.posts.at(-1), { [row.id]: value });
        assert.match(view.line(row), /^Saved/);
    }
    // Not set is a value of this row (1 for a local engine, no limit for API models): a blank is sent, never refused,
    // and the field says so where it is empty. Money beside it still refuses a blank.
    await view.type(row, '');
    assert.deepEqual(server.posts.at(-1), { [row.id]: '' });
    assert.match(view.line(row), /^Saved.*was 7/);
    assert.equal(view.field(row).getAttribute('placeholder'), 'Not set');
    assert.match(view.meta(row), /Not set: 1 for the built-in model and for your own server once it has said it is a local engine \(llama\.cpp, vLLM, LM Studio, Ollama\) and the app reaches it directly, no limit for API models\. 0 or less: no limit for any\./);
    // A background request gives the model up only when every slot is taken (model_concurrency.must_yield).
    assert.match(row.more, /On a local engine the app reaches directly, your own turn goes first: when every slot is taken \(always, with Not set\), a background request already running gives the model up and runs again after it\./);
    // Room for its own word goes to this row alone: a row with a "No limit" button keeps its fixed width.
    assert.match(settingsRow(row, {}), / size="8"/);
    assert.doesNotMatch(settingsRow(rowById('OUROBOROS_MAX_WORKERS'), {}), / size="/);
    const posts = server.posts.length;
    await view.type(TOTAL, '');
    assert.equal(server.posts.length, posts, 'a number with no word for empty still refuses a blank');
    await view.type(TOTAL, '250.5');
    assert.deepEqual(server.posts.at(-1), { TOTAL_BUDGET: 250.5 }, 'money still accepts a fraction');
});

test('"No limit" is its own choice beside the number', async (t) => {
    const { server, view } = await start(t, [ROUNDS], { values: { OUROBOROS_MAX_ROUNDS: 40 } });
    const none = view.container.querySelector('[data-setting-no-limit]');
    assert.equal(none.getAttribute('aria-pressed'), 'false');
    await view.press(none);
    assert.deepEqual(server.posts, [{ OUROBOROS_MAX_ROUNDS: 'unlimited' }]);
    assert.equal(none.getAttribute('aria-pressed'), 'true');
    assert.equal(view.field(ROUNDS).value, '', 'the field clears when No limit is active');
    assert.equal(view.field(ROUNDS).hasAttribute('placeholder'), false, 'noLimit input carries no duplicate placeholder beside the No limit button');
    assert.equal(view.line(ROUNDS), 'Saved · applies to new tasks · was 40 · Undo');
    for (const [id, title] of [['OUROBOROS_MAX_WORKERS', 'Tasks at once'], ['OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT', 'At once, for one task']]) {
        const setting = rowById(id);
        const sub = await start(t, [setting], { values: { [id]: 4 } });
        const field = sub.view.field(setting);
        const btn = sub.view.container.querySelector('[data-setting-no-limit]');
        assert.equal(sub.view.container.querySelector(`label[for="${field.id}"]`).textContent, title);
        assert.equal(field.hasAttribute('placeholder'), false);
        assert.equal(btn.getAttribute('aria-pressed'), 'false');
        await sub.view.press(btn);
        assert.deepEqual(sub.server.posts, [{ [id]: 'unlimited' }]);
        assert.equal(btn.getAttribute('aria-pressed'), 'true');
        assert.equal(field.value, '');
    }
});

test('a limit lifted by its row\'s own words is an act: there while there is one to lift, never a pressed state', async (t) => {
    const SUM = testRow('T_SUM', { kind: 'number', unit: '$', min: 0.01, noLimit: 'Lift it', empty: 'none' });
    const { server, view } = await start(t, [SUM, ROUNDS], { values: { T_SUM: 'unlimited' }, ctx: { rows: [SUM] } });
    const [lift, none] = view.container.querySelectorAll('[data-setting-no-limit]');
    assert.deepEqual([lift.textContent, lift.hidden, lift.getAttribute('aria-pressed'), view.field(SUM).value], ['Lift it', true, null, '']);
    assert.deepEqual([SUM, ROUNDS].map((row) => view.field(row).getAttribute('placeholder')), ['None', null], 'with no button to say it, the empty field does');
    assert.deepEqual([none.textContent, none.hidden, none.getAttribute('aria-pressed')], ['No limit', false, 'true'], 'a state beside its number stays one');
    // Dollars are typed on the decimal keypad whether or not their limit can be lifted; a count is whole.
    assert.deepEqual([SUM, ROUNDS].map((row) => view.field(row).getAttribute('inputmode')), ['decimal', 'numeric']);
    await view.type(SUM, '0');
    assert.deepEqual([server.posts, view.line(SUM)], [[], 'Not saved. Enter a number, 0.01 or more.']);
    await view.type(SUM, '12.50');
    assert.deepEqual([server.posts, view.line(SUM), lift.hidden, lift.disabled], [[{ T_SUM: 12.5 }], 'Saved · applies to new tasks · was no limit · Undo', false, false]);
    await view.press(lift);
    assert.deepEqual([server.posts[1], view.field(SUM).value, view.line(SUM), lift.hidden], [{ T_SUM: 'unlimited' }, '', 'Saved · applies to new tasks · was 12.5 · Undo', true]);
    await view.press(view.undo());
    assert.deepEqual([server.posts[2], view.field(SUM).value, lift.hidden], [{ T_SUM: 12.5, if_unchanged: { T_SUM: 'T_SUM@2' } }, '12.5', false]);
});

test('a page may hold its own row for a moment: the row says why and takes nothing until the page lets it go', async (t) => {
    const SUM = testRow('T_SUM', { kind: 'number', unit: '$', noLimit: 'Lift it' }, { locked: true, meta: 'Counting…' });
    const { view } = await start(t, [SUM, TOTAL], { values: { T_SUM: 40 }, ctx: { rows: [SUM] } });
    const lift = view.container.querySelector('[data-setting-no-limit]');
    assert.deepEqual([view.meta(SUM), view.field(SUM).disabled, lift.disabled, view.field(TOTAL).disabled], ['Counting…', true, true, false]);
    await readSettings();
    assert.equal(view.field(SUM).disabled, true, 'a fresh read does not let it go');
    Object.assign(SUM, { locked: false, meta: 'Forty of it.' });
    view.bound.paint();
    assert.deepEqual([view.meta(SUM), view.field(SUM).disabled, lift.disabled, view.field(SUM).value], ['Forty of it.', false, false, '40']);
});

test('an unknown outcome says "Not confirmed yet", reads again before anything else is sent, then says what happened', async (t) => {
    const { server, view } = await start(t, [ALLOWANCE]);
    server.answers.push(() => response({ error: 'The save did not answer in time.', saved: null }, 503));
    await view.type(ALLOWANCE, '12');
    assert.equal(view.line(ALLOWANCE), 'Not confirmed yet');
    assert.deepEqual(server.log, ['GET', 'POST', 'GET'], 'the row read again at once');
    await view.type(ALLOWANCE, '13');
    assert.deepEqual(server.log, ['GET', 'POST', 'GET', 'GET', 'POST'], 'a read before the next write');
    assert.equal(view.line(ALLOWANCE), 'Saved · applies from the next wake · was 10 · Undo');

    server.answers.push(() => response({ error: 'The save did not answer in time.', saved: null }, 503));
    await view.type(ALLOWANCE, '14');
    assert.equal(view.line(ALLOWANCE), 'Not confirmed yet');
    server.values.OUROBOROS_CONSCIOUSNESS_DAILY_USD = 14;  // the timed-out save did land
    await readSettings();
    assert.equal(view.line(ALLOWANCE), 'Saved', 'a later read that shows the value says it saved, without a receipt');
});

test('Images for models settles once from the full reconnect read that overtakes its recovery GET', async (t) => {
    const key = 'OUROBOROS_IMAGE_INPUT_MODE', row = rowById(key);
    const { routes, server, view, window } = await start(t, [row], { values: { [key]: 'auto' } });
    const saved = [];
    window.addEventListener('ouro:settings-updated', ({ detail }) => saved.push(detail));
    const route = routes.get('/api/settings'), recovery = deferred();
    routes.set('/api/settings', (url, init = {}) => {
        if (init.method) return route(url, init);
        routes.set('/api/settings', route);
        server.log.push('GET');
        return recovery.promise;
    });
    server.answers.push(() => response({ error: 'reply lost' }, 502));
    await view.type(row, 'caption');
    const older = server.document();
    assert.deepEqual(server.log, ['GET', 'POST', 'GET']);
    server.save(server.posts[0]);  // the original request reaches disk while its readback waits
    await readSettings();
    assert.deepEqual(saved, [], 'the row is still busy while the older readback is out');
    recovery.resolve(response(older));
    await settle();
    assert.deepEqual(server.log, ['GET', 'POST', 'GET', 'GET']);
    assert.deepEqual([view.field(row).value, view.line(row), view.undo()], ['caption', 'Saved', null]);
    assert.deepEqual(saved.map(({ row, keys }) => [row, keys]), [[key, [key]]]);
});

test('defaults from an unreadable document cannot confirm a lost Safety clear or replace the accepted read', async (t) => {
    const { routes, server, view } = await start(t, [CHECKER]);
    const key = CHECKER.id, accepted = settingsSnapshot(), posts = [];
    const endpoint = routes.get('/api/settings');
    const defaults = server.document();
    defaults[key] = '';
    defaults._meta.unreadable = true;
    routes.set('/api/settings', () => response(defaults));
    routes.set('/api/owner/safety-model', (_url, init) => {
        posts.push(JSON.parse(init.body).settings);
        return response({ saved: null, error: 'reply lost' }, 502);
    });

    await view.type(CHECKER, '');
    assert.equal(view.line(CHECKER), 'Not confirmed yet');
    assert.equal(view.field(CHECKER).value, '', 'the unsaved clear stays in the editor');
    assert.equal(settingsSnapshot(), accepted, 'the defaults never become the accepted document');
    await assert.rejects(readSettings(), { unreadable: true });

    server.values[key] = '';  // The original request did land, as the now-readable file proves.
    routes.set('/api/settings', endpoint);
    await readSettings();
    assert.equal(view.line(CHECKER), 'Saved');
    assert.deepEqual(posts, [{ [key]: '' }], 'recovery only reads');
});

test('an outcome without an answer carries the sum of a limit that was sent and nothing else that was typed', async (t) => {
    const { server } = await start(t, [], { values: { T_KEY: '', T_KEYS: [] } });
    const lost = async (row, value) => {
        server.answers.push(() => response({ error: 'The save did not answer in time.', saved: null }, 504));
        const outcome = await commitSetting(row, value);
        assert.equal(outcome.state, 'unknown');
        assert.deepEqual(server.posts.at(-1)[row.id], value, 'it was sent');
        return { outcome, kept: await inTurn(row.id, (standing) => standing) };
    };
    for (const { sent } of Object.values(await lost(ALLOWANCE, 300))) assert.equal(sent, 300);
    // A provider's key is typed into rows of its page's own, alone or in a list: neither the answer nor what the row keeps repeats it.
    const text = 'sk-just-typed', custom = { kind: 'custom' };
    for (const [row, value] of [[SECRET, text], [testRow('T_KEY', custom), text], [testRow('T_KEYS', custom), [{ name: 'a', key: text }]], [MONTHLY, 'unlimited'], [TOTAL, 300]]) {
        const said = await lost(row, value);
        assert.deepEqual([Object.hasOwn(said.outcome, 'sent'), Object.hasOwn(said.kept, 'sent'), JSON.stringify(said).includes(text)], [false, false, false], row.id);
    }
});

test('a sum waiting behind another goes over the one just saved, not over the one its field showed', async (t) => {
    const { server } = await start(t, [ALLOWANCE]);
    const saved = await Promise.all([commitSetting(ALLOWANCE, 400), commitSetting(ALLOWANCE, 500)]);
    assert.deepEqual([saved.map(({ state }) => state), server.posts.map((body) => body.if_unchanged[ALLOWANCE.id]), server.values[ALLOWANCE.id]],
        [['saved', 'saved'], [`${ALLOWANCE.id}@0`, `${ALLOWANCE.id}@1`], 500]);
});

test('an unknown outcome of a list or a map is judged field by field: an entry that did not land is never called saved', async (t) => {
    const LIST = testRow('T_LIST', { kind: 'custom' });
    const MAP = testRow('T_MAP', { kind: 'custom' });
    const timedOut = () => response({ error: 'The save did not answer in time.', saved: null }, 504);
    const { server } = await start(t, [], { values: { T_LIST: [{ name: 'a', url: 'https://old.example' }], T_MAP: { items: [{ id: 'a', on: true }] } } });
    // The write did not land: the read shows the old entry, so the outcome stays unknown and nothing is sent again.
    server.answers.push(timedOut);
    const next = [{ name: 'a', url: 'https://new.example' }];
    const lost = await commitSetting(LIST, next);
    assert.equal(lost.state, 'unknown');
    assert.equal(outcomeLine(LIST, lost).text, 'Not confirmed yet');
    assert.deepEqual(server.log, ['GET', 'POST', 'GET']);
    await readSettings();
    server.answers.push(timedOut);
    assert.equal((await commitSetting(MAP, { items: [{ id: 'a', on: false }] })).state, 'unknown', 'a map is no different');
    // The same answer for a write that did land: the read shows every field as sent.
    server.answers.push((body) => { server.save(body); return timedOut(); });
    const landed = await commitSetting(LIST, next);
    assert.equal(landed.state, 'saved');
    assert.deepEqual(server.values.T_LIST, next);
    assert.equal(server.posts.filter((body) => 'T_LIST' in body).length, 2, 'one write each time');
});

test('saved, then a later step failed: the line says both', async (t) => {
    const { server, view } = await start(t, [TOTAL]);
    server.answers.push((body) => {
        server.save(body);
        return response({ error: 'Settings were saved to disk, but the restart_state step failed afterwards: OSError: disk',
            status: 'saved_with_post_commit_error', saved: true, post_commit_failed: 'restart_state' }, 500);
    });
    await view.type(TOTAL, '210');
    const result = view.container.querySelector('#setting-TOTAL_BUDGET-result');
    assert.match(view.line(TOTAL), /^Saved\. The restart_state step failed afterwards\./);
    assert.match(result.querySelector('.ui-result-details').textContent, /OSError: disk/, 'the raw text, one disclosure away');
    assert.equal(view.undo(), null);
    assert.equal(server.posts.length, 1, 'never re-saved');
});

test('no timer ends a result: it stays until the next result, an edit, or the page being left', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    const { view } = await start(t, [TOTAL]);
    await view.type(TOTAL, '220');
    t.mock.timers.tick(60 * 60 * 1000);
    await settle();
    assert.equal(view.line(TOTAL), 'Saved · was 200 · Undo');
    view.bound.leave();
    assert.equal(view.line(TOTAL), '', 'leaving the page ends a result the owner saw');
});

test('without a receipt a save says only "Saved"; a withheld value has no was and no Undo', async (t) => {
    const { server, view } = await start(t, [TOTAL, SECRET]);
    server.answers.push((body) => { server.save(body); return response({ status: 'saved', receipt: 'unavailable' }); });
    await view.type(TOTAL, '230');
    assert.equal(view.line(TOTAL), 'Saved');
    server.answers.push(() => response({ status: 'saved', changes: { T_SECRET: { withheld: 'secret' } } }));
    await view.type(SECRET, 'sk-new');
    assert.deepEqual(server.posts.at(-1), { T_SECRET: 'sk-new' });
    assert.equal(view.line(SECRET), 'Saved · applies to new tasks');
    assert.equal(view.field(SECRET).value, '', 'a secret field never shows the stored secret');
    assert.equal(view.undo(), null);
    // An older server (no `changes` at all) is the same honest "Saved".
    server.answers.push((body) => { server.save(body); return response({ status: 'saved', next_task_changed: true }); });
    await view.type(TOTAL, '240');
    assert.equal(view.line(TOTAL), 'Saved');
});

test('a switch or strip that acts now is quiet on success and speaks on refusal; a delayed one says when', async (t) => {
    const { server, view } = await start(t, [SWITCH, STRIP]);
    const box = view.field(SWITCH);
    assert.equal(box.checked, false);
    assert.equal(box.getAttribute('role'), 'switch');
    box.checked = true;
    await view.container.fire('click', { target: box });
    assert.deepEqual(server.posts, [], 'the press is not the commit; its change is');
    await view.container.fire('change', { target: box });
    await settle();
    assert.deepEqual(server.posts, [{ T_SWITCH: true }]);
    assert.equal(view.line(SWITCH), '', 'the control is its own confirmation');
    assert.equal(box.getAttribute('aria-checked'), 'true');
    server.answers.push(() => response({ error: 'Turning this off needs Cyber Pro.', saved: false }, 403));
    box.checked = false;
    await view.container.fire('change', { target: box });
    await settle();
    assert.equal(view.line(SWITCH), 'Not saved. Turning this off needs Cyber Pro.');
    assert.equal(box.checked, true, 'the switch shows what is stored');

    const blocking = view.container.querySelector('[data-setting-value="blocking"]');
    await view.press(blocking);
    assert.deepEqual(server.posts.at(-1), { T_REVIEW: 'blocking' });
    assert.equal(view.line(STRIP), 'Saved · applies to new tasks · was Advisory · Undo');
    assert.equal(blocking.getAttribute('aria-pressed'), 'true');
    assert.equal(blocking.classList.contains('active'), true);
});

test('a write waiting for a restart says so and shows both values; its owner endpoint takes no token, so no Undo', async (t) => {
    const { routes, server, view } = await start(t, [ACCESS], { ctx: { ask: async () => true } });
    const sent = [];
    routes.set('/api/owner/runtime-mode', async (_url, init) => {
        sent.push(JSON.parse(init.body));
        server.values.T_ACCESS = 'pro';
        return response({ ok: true, changes: { T_ACCESS: { old: 'light', new: 'pro', token: 'T_ACCESS@1' } },
            restart_state: { running: { T_ACCESS: 'light' } } });
    });
    const asked = [];
    view.bound.dispose();
    const again = draw([ACCESS], { ask: async (dialog) => { asked.push(dialog); return true; } });
    await again.press(again.container.querySelector('[data-setting-value="pro"]'));
    assert.deepEqual(sent, [{ mode: 'pro' }]);
    assert.deepEqual(asked.map((dialog) => dialog.title), ['Raise Access'], 'raising Access asks first');
    assert.equal(again.line(ACCESS), 'Saved · applies after restart');
    assert.equal(again.meta(ACCESS), 'Running: Light · after restart: Pro');
    assert.equal(again.undo(), null);
});

test('a page torn down before the answer shows the refusal and the typed text when drawn again, after one request', async (t) => {
    const { server, view } = await start(t, [PER_TASK]);
    const gate = deferred();
    server.answers.push(() => gate.promise.then(() => response({ error: 'The per-task cap must be at least $0.01.', saved: false }, 400)));
    view.field(PER_TASK).value = '0.5';
    await view.container.fire('change', { target: view.field(PER_TASK) });
    await settle();
    view.bound.dispose();  // the page is gone while the write is in flight
    gate.resolve();
    await settle();
    const again = draw([PER_TASK]);
    assert.equal(again.line(PER_TASK), 'Not saved. The per-task cap must be at least $0.01.');
    assert.equal(again.field(PER_TASK).value, '0.5');
    assert.equal(server.posts.length, 1, 'nothing submitted twice');
    again.bound.leave();
    assert.equal(again.line(PER_TASK), '');
});

test('a checker key goes through the owner\'s checker transaction; a roster with no reviewer asks, then sends the same', async (t) => {
    const { routes, server, view } = await start(t, [CHECKER]);
    const sent = [];
    routes.set('/api/owner/safety-model', async (_url, init) => {
        const body = JSON.parse(init.body);
        sent.push(body);
        const next = body.settings.OUROBOROS_MODEL_SAFETY;
        if (next === 'model-b' && !body.allow_empty_review_pool) {
            return response({ error: 'This leaves no agent that reviews.', saved: false, code: 'empty_review_pool' }, 400);
        }
        return response({ ok: true, changes: { OUROBOROS_MODEL_SAFETY: { old: next === 'model-b' ? 'model-a' : 'model-b', new: next, token: `S@${sent.length}` } } });
    });
    view.bound.dispose();
    const asked = [];
    const again = draw([CHECKER], { ask: async (dialog) => { asked.push(dialog); return true; } });
    await again.type(CHECKER, 'model-b');
    assert.deepEqual(server.posts, [], 'never the generic save');
    assert.deepEqual(sent, [{ settings: { OUROBOROS_MODEL_SAFETY: 'model-b' } },
        { settings: { OUROBOROS_MODEL_SAFETY: 'model-b' }, allow_empty_review_pool: true }]);
    assert.equal(asked[0].body, 'This leaves no agent that reviews.');
    assert.doesNotMatch(again.line(CHECKER), /was model-a/);
    const result = again.container.querySelector('[data-setting-result]');
    assert.equal(result.querySelector('.ui-result-details')?.textContent, 'model-a');
    await again.press(again.undo());
    assert.deepEqual(sent.at(-1), { settings: { OUROBOROS_MODEL_SAFETY: 'model-a' }, if_unchanged: { OUROBOROS_MODEL_SAFETY: 'S@2' } });
});

test('the Extra CA receipt keeps a previous path in raw Details and Undo, not in its translatable words', () => {
    const row = rowById('OUROBOROS_EXTRA_CA_BUNDLE');
    const old = '/tmp/My Bundle.pem';
    const line = outcomeLine(row, { state: 'saved', effect: 'next_task_engine', old, token: 't' });
    const taskOnly = outcomeLine(row, { state: 'saved', effect: 'next_task', old, token: 't' });
    for (const result of [line, taskOnly]) assert.match(result.text, /new tasks/i);
    assert.match(line.text, /Restart Claudexor/);
    assert.doesNotMatch(taskOnly.text, /Claudexor/);
    assert.doesNotMatch(line.text, /My Bundle|\/tmp\//, 'the previous path stays out of the translatable words');
    assert.equal(line.details, old);
    assert.equal(line.undo, true);
    const first = outcomeLine(row, { state: 'saved', effect: 'next_task_engine', old: '', token: 't' });
    assert.equal(first.text, `${line.text} · was none`);
    assert.deepEqual([first.details, first.undo], ['', true]);
});

test('Extra CA keeps the engine-start timing for a confirmed save with no receipt or a confirmed readback', async (t) => {
    const key = 'OUROBOROS_EXTRA_CA_BUNDLE';
    const row = rowById(key);
    const { server } = await start(t, [], { values: { [key]: '' } });
    for (const [observed, path] of [[false, '/tmp/first.pem'], [true, '/tmp/second.pem']]) {
        server.answers.push((body) => {
            server.save(body);
            return observed ? response({ error: 'Save did not answer', saved: null }, 503)
                : response({ status: 'saved', receipt: 'unavailable' });
        });
        const outcome = await commitSetting(row, path);
        assert.equal(outcome.state, 'saved');
        assert.equal(Boolean(outcome.observed), observed);
        assert.equal(outcome.old, undefined);
        const line = outcomeLine(row, outcome);
        assert.match(line.text, /^Saved · applies to new tasks and .*Restart Claudexor/);
        assert.equal(line.undo, false);
        assert.equal(line.details, '');
    }
    assert.deepEqual(server.posts, [{ [key]: '/tmp/first.pem' }, { [key]: '/tmp/second.pem' }]);
    assert.deepEqual(server.log, ['GET', 'POST', 'POST', 'GET']);
});

test('writeEntry changes one entry of a fresh read with its token, and a stale list is refused, never retried', async (t) => {
    const servers = [{ name: 'a', url: 'http://a' }, { name: 'b', url: 'http://b' }];
    const { server } = await start(t, [], { values: { MCP_SERVERS: JSON.stringify(servers) } });
    const outcome = await writeEntry('MCP_SERVERS', 'b', { url: 'http://b2' });
    assert.equal(outcome.state, 'saved');
    assert.deepEqual(server.posts, [{ MCP_SERVERS: [servers[0], { name: 'b', url: 'http://b2' }], if_unchanged: { MCP_SERVERS: 'MCP_SERVERS@0' } }]);
    server.answers.push(() => response({ error: 'MCP_SERVERS changed since it was read.', saved: false, code: 'settings_changed_elsewhere' }, 409));
    const stale = await writeEntry('MCP_SERVERS', 'a', { url: 'http://a2' });
    assert.equal(stale.state, 'changed_elsewhere');
    assert.equal(server.posts.length, 2, 'the refused list is not sent again');
    const asked = [];
    const removed = await writeEntry('MCP_SERVERS', 'a', null, { name: 'Tool server a', ask: async (dialog) => { asked.push(dialog.title); return false; } });
    assert.equal(removed.state, 'unchanged');
    assert.deepEqual(asked, ['Remove Tool server a?'], 'removing an entry asks first');
    assert.equal(server.posts.length, 2);
});

test('writeEntry skips empty identities and keeps a non-empty id ahead of slug and name', async (t) => {
    const servers = [{ id: '', slug: '', name: 'first', enabled: true },
        { id: '', slug: 'second', name: 'alias', enabled: true },
        { id: 'third', slug: 'second', name: 'first', enabled: true }];
    const { server } = await start(t, [], { values: { MCP_SERVERS: servers } });
    for (const [id, index] of [['second', 1], ['first', 0], ['third', 2]]) {
        assert.equal((await writeEntry('MCP_SERVERS', id, { enabled: false })).state, 'saved');
        servers[index].enabled = false;
        assert.deepEqual(server.posts.at(-1).MCP_SERVERS, servers);
    }
    const count = server.posts.length;
    assert.equal((await writeEntry('MCP_SERVERS', '', { enabled: true })).state, 'changed_elsewhere');
    assert.equal(server.posts.length, count, 'an empty identity cannot select the first empty id');
});

test('writeEntry: the empty-pool refusal asks and repeats the same body with the flag; an editor\'s adapter carries the write', async (t) => {
    const roster = { items: [{ subagent_id: 'helper', enabled: true, review: true }] };
    const { server } = await start(t, [], { values: { OUROBOROS_SUBAGENTS: JSON.stringify(roster) } });
    server.answers.push(() => response({ error: 'No row is marked Reviewer.', saved: false, code: 'empty_review_pool' }, 400));
    const asked = [];
    const outcome = await writeEntry('OUROBOROS_SUBAGENTS', 'helper', { review: false }, { ask: async (dialog) => { asked.push(dialog); return true; } });
    assert.equal(outcome.state, 'saved');
    assert.equal(asked[0].body, 'No row is marked Reviewer.');
    assert.deepEqual(server.posts[1], { ...server.posts[0], allow_empty_review_pool: true }, 'the same roster, never a newer one');
    assert.equal(server.log.filter((step) => step === 'GET').length, 2, 'one read for the write, none between the two posts');

    const carried = [];
    const viaChecker = await writeEntry('OUROBOROS_SUBAGENTS', 'helper', { enabled: false },
        { checker: async ({ body }) => { carried.push(body); return { ok: true }; } });
    assert.equal(viaChecker.state, 'saved');
    assert.equal(server.posts.length, 2, 'the adapter wrote it, not the generic save');
    assert.equal(carried[0].OUROBOROS_SUBAGENTS.items[0].enabled, false);
    assert.ok(carried[0].if_unchanged.OUROBOROS_SUBAGENTS);
});

test('writeEntry: an edit of the whole list names no entry; neither it nor a checker\'s write goes without the list\'s token', async (t) => {
    const servers = [{ name: '', url: 'http://unnamed' }, { name: 'b', url: 'http://b' }];
    const { server } = await start(t, [], { values: { MCP_SERVERS: JSON.stringify(servers) } });
    const asked = [], edit = (list) => [...list, { name: 'c', url: 'http://c' }], leave = (list) => list;
    const added = await writeEntry('MCP_SERVERS', null, null, { edit, ask: async (dialog) => { asked.push(dialog.title); return true; } });
    assert.deepEqual([added.state, added.list, asked], ['saved', edit(servers), []], 'the entry without an identity stays, and nothing was asked');
    assert.deepEqual(server.posts, [{ MCP_SERVERS: added.list, if_unchanged: { MCP_SERVERS: 'MCP_SERVERS@0' } }]);
    const same = await writeEntry('MCP_SERVERS', null, null, { edit: leave });
    assert.deepEqual([same.state, same.code, same.list, server.posts.length], ['unchanged', 'no_changes', added.list, 1], 'the very list answered back is nothing to write');
    const held = await writeEntry('MCP_SERVERS', 'b', { url: 'http://b' });
    assert.deepEqual([held.state, held.code, held.list, server.posts.length], ['unchanged', 'no_changes', added.list, 2], 'sent, and the server held it already: the list is known as well');
    // An edit with nothing to add holds back neither the entry's own change nor a setting that goes with the list.
    for (const [id, change, more] of [['b', { url: 'http://b1' }, {}], [null, null, { companions: () => ({ TOTAL_BUDGET: 250 }) }]])
        assert.equal((await writeEntry('MCP_SERVERS', id, change, { edit: leave, ...more })).state, 'saved');
    assert.deepEqual(server.posts.slice(2).map((sent) => [sent.MCP_SERVERS[1].url, sent.TOTAL_BUDGET]), [['http://b1', undefined], ['http://b1', 250]]);
    // Read whole but without the list's token: one entry of a plain list is written as it always was. The checker's
    // endpoint would take a list without one, so its write is not sent, and neither is a change of the whole list.
    const read = server.document, checked = [];
    server.document = () => { const doc = read(); delete doc._meta.tokens.MCP_SERVERS; return doc; };
    assert.equal((await writeEntry('MCP_SERVERS', 'b', { url: 'http://b2' })).state, 'saved');
    assert.equal(server.posts.at(-1).if_unchanged, undefined);
    for (const refused of [await writeEntry('MCP_SERVERS', 'b', { url: 'http://b3' }, { checker: async ({ body }) => { checked.push(body); return { ok: true }; } }),
        await writeEntry('MCP_SERVERS', null, null, { edit })]) assert.deepEqual([refused.state, refused.code], ['refused', 'settings_unread']);
    assert.deepEqual([checked, server.posts.length], [[], 5]);
});

test('writeEntry: an edit of the whole list is one value, sent, cached, announced and repeated with the flag', async (t) => {
    const key = 'OUROBOROS_SUBAGENTS';
    const roster = { enabled: true, items: [{ subagent_id: 'a', review: true }, { subagent_id: 'b' }] };
    const written = { enabled: false, items: [{ subagent_id: 'a' }, { subagent_id: 'b', review: true }] };
    const { server, document, window } = await start(t, [], { values: { [key]: JSON.stringify(roster) } });
    const announced = [], updated = [], edited = [], asked = [], carried = [];
    document.addEventListener('settings-document:applied', (event) => announced.push(structuredClone(event.detail[key])));
    window.addEventListener('ouro:settings-updated', () => updated.push(structuredClone(settingsSnapshot()[key])));
    server.answers.push(() => response({ error: 'No row is marked Reviewer.', saved: false, code: 'empty_review_pool' }, 400));
    const outcome = await writeEntry(key, null, null, { ask: async (dialog) => { asked.push(dialog.title); return true; },
        edit: (list, fresh) => { edited.push([list, fresh._meta.tokens[key]]); return written; } });
    assert.deepEqual([outcome.state, outcome.list, edited, asked.length], ['saved', written, [[roster, `${key}@0`]], 1], 'made once, of the list read afresh');
    const body = { [key]: written, if_unchanged: { [key]: `${key}@0` } };
    assert.deepEqual(server.posts, [body, { ...body, allow_empty_review_pool: true }]);
    // Until a page reads again, the last document is the one that was sent, beside the token it was installed with.
    assert.deepEqual([settingsSnapshot()[key], settingsSnapshot()._meta.tokens[key]], [written, server.tokens[key]]);
    assert.deepEqual([announced.at(-1), updated], [written, [written]]);
    // The editor's adapter is handed that value, never the list before the edit.
    await writeEntry(key, null, null, { edit: () => roster, checker: async ({ body: sent }) => { carried.push(sent[key]); return { ok: true }; } });
    assert.deepEqual([carried, server.posts.length], [[roster], 2]);
});

test('writeEntry writes the list on screen only where the read says none was saved, as the screen holds it when the write runs', async (t) => {
    const key = 'OUROBOROS_SUBAGENTS';
    const [older, newer] = [['a'], ['a', 'b']].map((ids) => ({ enabled: true, items: ids.map((id) => ({ subagent_id: id })) }));
    const { server } = await start(t, [], { values: { [key]: '' } });
    const read = server.document;
    let screen = older, asked = 0;
    const shown = () => { asked += 1; return screen; };
    const one = () => writeEntry(key, 'a', { review: true }, { shown });
    const whole = () => writeEntry(key, null, null, { shown, edit: (list) => ({ ...list, enabled: false }) });
    // A read that failed, was cut short or malformed, or has no token for the list proves none unsaved.
    for (const [what, spoil] of [['failed', () => { throw new TypeError('offline'); }], ['without the list', (doc) => { delete doc[key]; }],
        ['with half of it', (doc) => { doc[key] = '{"enabled": true, "items": ['; }], ['without its token', (doc) => { delete doc._meta.tokens[key]; }],
        ['without any token', (doc) => { delete doc._meta; }]]) {
        server.document = () => { const doc = read(); spoil(doc); return doc; };
        for (const outcome of [await one(), await whole()]) assert.deepEqual([outcome.state, outcome.code], ['refused', 'settings_unread'], what);
    }
    assert.deepEqual([server.posts.length, asked], [0, 0], 'nothing was sent, and the screen was not even asked');
    server.document = read;
    const pending = whole();
    screen = newer;  // it moved on while the write's own read was out
    assert.equal((await pending).state, 'saved');
    assert.deepEqual([server.posts, asked], [[{ [key]: { enabled: false, items: newer.items }, if_unchanged: { [key]: `${key}@0` } }], 1]);
    // Saved now: what is read is written, and the screen is not asked again.
    assert.equal((await one()).state, 'saved');
    assert.deepEqual([server.posts[1][key], asked], [{ enabled: false, items: [{ subagent_id: 'a', review: true }, { subagent_id: 'b' }] }, 1]);
});

test('the rows are data: they survive JSON, ids are unique, and every key has exactly one row', () => {
    assert.deepEqual(JSON.parse(JSON.stringify(ROWS)), ROWS);
    assert.deepEqual(JSON.parse(JSON.stringify(HAND_WRITTEN)), HAND_WRITTEN);
    const ids = [...ROWS, ...HAND_WRITTEN].map((row) => row.id);
    assert.equal(new Set(ids).size, ids.length);
    const keys = [...ROWS, ...HAND_WRITTEN].flatMap((row) => row.keys);
    assert.equal(new Set(keys).size, keys.length, 'one key, one control');
    for (const row of ROWS) {
        assert.equal(typeof row.name, 'string');
        assert.ok(row.name && row.page && row.control?.kind, row.id);
        assert.ok(Array.isArray(row.aliases), row.id);
    }
    assert.deepEqual(rowsOf('costs', { fold: false }).map((row) => row.id),
        ['TOTAL_BUDGET', 'OUROBOROS_MONTHLY_BUDGET_USD', 'OUROBOROS_PER_TASK_COST_USD', 'OUROBOROS_CONSCIOUSNESS_DAILY_USD']);
    assert.deepEqual(rowsOf('costs', { fold: true }).map((row) => row.id), ['OUROBOROS_MAX_ROUNDS', 'OUROBOROS_TASK_ABS_CEILING_SEC']);
    assert.deepEqual(ROWS.filter((row) => isDoorId(row.page)).map((row) => row.id), [], 'a row\'s home is a page Settings opens, never a door out of it');
    assert.equal(rowById('TOTAL_BUDGET').control.from, 'setup:totalBudget', 'the setup contract describes the budget fields');
    assert.equal(rowById('nope'), null);
    assert.deepEqual(HOME_ROWS.filter((row) => isDoorId(row.to)).map((row) => [row.to, row.reads]), [['page:circles', undefined]],
        'a door leaves Settings before its page is shown');
    assert.deepEqual(HOME_ROWS.find((row) => row.to === 'extensions').reads, [], 'a skill\'s change and a status of the servers reach the list as they happen');
    // The pages both lists show open here: their answers are read again when their page is left or saved, as any row's.
    // Updates reads none of its own: the home takes the status every reader shares (update_status.js shareStatusRead).
    assert.deepEqual(HOME_ROWS.filter((row) => isLivePage(row.to)).map((row) => [row.to, row.reads]),
        [['consciousness', ['state']], ['evolution', ['state']], ['costs', ['state']], ['updates', []], ['storage', ['storage']]]);
});

test('a choices row is a radio group of options with their lines; a restart that waits marks the one in force and the chosen one', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, { T_ACCESS: 'pro' });
    env.routes.set('/api/owner/runtime-mode', async (_url, init) => {
        const { mode } = JSON.parse(init.body);
        const old = server.values.T_ACCESS;
        server.values.T_ACCESS = mode;
        return response({ ok: true, runtime_mode: mode, changes: { T_ACCESS: { old, new: mode } }, restart_state: { running: { T_ACCESS: 'pro' } } });
    });
    await readSettings();
    const container = new NodeStub();
    container.innerHTML = settingsRow(LADDER);
    bindSettingRows(container, { rows: [LADDER] });
    const group = container.querySelector('[role="radiogroup"]');
    const options = container.querySelectorAll('[role="radio"]');
    const facts = () => options.map((option) => [option.getAttribute('aria-checked'), option.tabIndex, option.querySelector('[data-setting-mark]').textContent]);
    assert.equal(group.getAttribute('aria-labelledby'), 'setting-T_ACCESS-name');
    assert.deepEqual(options.map((option) => [option.dataset.settingValue, option.querySelector('.settings-choice-name').textContent,
        option.querySelector('.settings-choice-note').textContent]),
    [['light', 'Light', 'Its own code is closed.'], ['pro', 'Pro', 'Its core is open, through review.'], ['cyber_pro', 'Cyber Pro', 'It decides.']]);
    assert.deepEqual(facts(), [['false', -1, ''], ['true', 0, ''], ['false', -1, '']], 'the chosen option is the one tab stop; nothing is marked');
    assert.equal(container.querySelector('[data-setting-meta]').textContent, 'T_ACCESS meta', 'each option says its own line: the row keeps its meta');
    // The arrows move the focus between the options and write nothing; a press writes.
    let prevented = 0;
    await container.fire('keydown', { target: options[1], key: 'ArrowDown', preventDefault: () => { prevented += 1; } });
    assert.equal(globalThis.document.activeElement, options[2]);
    await container.fire('keydown', { target: options[2], key: 'ArrowDown', preventDefault: () => { prevented += 1; } });
    assert.equal(globalThis.document.activeElement, options[0], 'the last option wraps to the first');
    await container.fire('keydown', { target: options[0], key: 'End', preventDefault: () => { prevented += 1; } });
    assert.equal(globalThis.document.activeElement, options[2]);
    await container.fire('keydown', { target: options[2], key: 'x', preventDefault: () => { prevented += 1; } });
    assert.equal(prevented, 3);
    assert.deepEqual(server.log, ['GET']);
    await container.fire('click', { target: options[2] });
    await settle();
    assert.deepEqual(facts(), [['false', -1, ''], ['false', -1, 'Now'], ['true', 0, 'After restart']]);
    // The name is the option's label and the badge stands beside it, outside (forced colours underline the label alone).
    assert.deepEqual(options.map((option) => option.querySelector('.settings-choice-label').textContent), ['Light', 'Pro', 'Cyber Pro']);
    assert.equal(container.querySelector('[data-setting-meta]').textContent, 'Running: Pro · after restart: Cyber Pro');
});

test('a strip whose options carry a line says the chosen one\'s as the row\'s meta, and a plain strip keeps its own', async (t) => {
    const { view } = await start(t, [NOTED], { ctx: { rows: [NOTED] } });
    assert.equal(view.meta(NOTED), 'It decides.');
    await view.press(view.container.querySelectorAll('[data-setting-value]')[1]);
    assert.equal(view.meta(NOTED), 'It waits.', 'the line follows the choice');
    const plain = await start(t, [STRIP]);
    assert.equal(plain.view.meta(STRIP), 'T_REVIEW meta');
});

test('the newest read and each landed write announce the document to the lists that name model prices', async (t) => {
    const { server, view } = await start(t, [TOTAL]);
    const seen = [];
    const listen = (event) => seen.push(event.detail?.TOTAL_BUDGET);
    document.addEventListener('settings-document:applied', listen);
    t.after(() => document.removeEventListener('settings-document:applied', listen));
    await readSettings();
    assert.deepEqual(seen, [200], 'a read announces the document it keeps (model_catalog_store.js takes the tiers from it)');
    await view.type(TOTAL, '250');
    await settle();
    assert.deepEqual(server.posts, [{ TOTAL_BUDGET: 250 }]);
    assert.equal(seen.at(-1), 250, 'a landed write announces the patched document, with no read after it');
});

test('a wide control is marked to go under its words sooner; a door, a switch, a key and a short number are not', () => {
    const wide = (row) => / data-wide[ >]/.test(settingsRow(row, {}).split('>')[0] + '>');
    for (const row of [STRIP, CHECKER, WAKE, testRow('T_LIST', { kind: 'select', options: [option('a', 'A')] }),
        testRow('T_OWN', { kind: 'custom' }), testRow('T_BOUND', { kind: 'number', noLimit: true })]) assert.ok(wide(row), row.id);
    for (const row of [SWITCH, SECRET, LADDER, testRow('T_DOOR', { kind: 'door', page: 'models' }), testRow('T_N', { kind: 'number' }),
        testRow('T_DEVICE', { kind: 'custom', as: 'switch' })]) assert.ok(!wide(row), row.id);
});

test('a row says when its meta line has no words, drawn so and after every write: settings.css lays it on one line by it', () => {
    forgetSettingRows();
    const bare = testRow('T_BARE', { kind: 'switch' }, { keys: [], meta: '' });
    const first = (row) => settingsRow(row).split('>')[0];
    assert.deepEqual([/ data-no-meta$/.test(first(bare)), / data-no-meta/.test(first(SWITCH))], [true, false], 'the template says it as drawn');
    const container = new NodeStub();
    container.innerHTML = settingsRow(bare);
    const bound = bindSettingRows(container, { rows: [bare] });
    const row = container.querySelector('[data-setting-row]');
    const said = () => [row.querySelector('[data-setting-meta]').textContent, row.hasAttribute('data-no-meta')];
    assert.deepEqual(said(), ['', true]);
    bare.meta = 'Words that came after the row was drawn';
    bound.paint();
    assert.deepEqual(said(), ['Words that came after the row was drawn', false], 'words written later take the flag away');
    bare.meta = '';
    bound.paint();
    assert.deepEqual(said(), ['', true]);
    // Another part of the same line (a Dashboard tab's caption) is written through the same writer and speaks for the row.
    const caption = new NodeStub('span');
    row.querySelector('.ui-row-meta').append(caption);
    setRowMeta(caption, 'A caption');
    assert.equal(row.hasAttribute('data-no-meta'), false);
    setRowMeta(caption, '');
    assert.equal(row.hasAttribute('data-no-meta'), true);
    const loose = { textContent: '' };
    setRowMeta(loose, 'A line outside any row');
    setRowMeta(null, 'nowhere');
    assert.equal(loose.textContent, 'A line outside any row', 'outside a row only the words are written');
    bound.dispose();
});

test('a repeated Remove still shows the server’s warning about a copy outside Settings', async (t) => {
    const { server, view } = await start(t, [SECRET], { values: { T_SECRET: '***' } });
    t.after(() => view.bound.dispose());
    const message = 'A checkout still has a copy.';
    server.values.T_SECRET = '';
    server.answers.push(() => response({ status: 'saved', no_changes: true, changes: {}, warnings: [message] }));
    const outcome = await commitSetting(SECRET, '', { confirmed: true });
    const line = outcomeLine(SECRET, outcome);
    assert.deepEqual(server.posts, [{ T_SECRET: '' }]);
    assert.deepEqual([line.tone, line.note, line.undo], ['warn', message, false]);
    assert.equal(outcomeLine(SECRET, { state: 'unchanged' }), null);
});

test('a write that waits for a restart says why its line is yellow, with a receipt or without one', () => {
    assert.deepEqual(outcomeLine(ACCESS, { state: 'saved', effect: 'restart' }), { text: 'Saved · applies after restart', tone: 'warn', undo: false, note: '', details: '' });
    assert.deepEqual(outcomeLine(ACCESS, { state: 'saved', effect: 'restart', old: 'light' }).text, 'Saved · applies after restart');
    assert.equal(outcomeLine(CHECKER, { state: 'saved', effect: 'next_call' }).text, 'Saved', 'a quiet effect without a receipt still says nothing more');
});

test('a row not read yet is no value: inert, its meta says Reading…; the read that lands paints it and lifts only its own lock', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    fakeServer(env.routes, { T_SWITCH: true });
    const container = new NodeStub();
    container.innerHTML = [SWITCH, STRIP].map((row) => settingsRow(row)).join('');
    const option = (value) => container.querySelectorAll('[data-setting-value]').find((button) => button.dataset.settingValue === value);
    // A control its own module keeps disabled (an option this host cannot take): the row helper never lifts that lock.
    option('blocking').disabled = true;
    const bound = bindSettingRows(container, { rows: TEST_ROWS });
    t.after(() => bound.dispose());
    const field = container.querySelector('#setting-T_SWITCH');
    const meta = (row) => container.querySelector(`#setting-${row.id}-meta`).textContent;
    assert.deepEqual([field.disabled, option('advisory').disabled, meta(SWITCH), meta(STRIP)], [true, true, 'Reading…', 'Reading…']);
    await readSettings();  // made for another page: every row on screen is painted from it
    assert.deepEqual([field.disabled, field.checked, option('advisory').disabled, option('advisory').getAttribute('aria-pressed'),
        option('blocking').disabled, meta(SWITCH), meta(STRIP)], [false, true, false, 'true', true, 'T_SWITCH meta', 'T_REVIEW meta']);
    // A lock its page sets after a read is the page's as well.
    field.disabled = true;
    await readSettings();
    assert.equal(field.disabled, true);
    // Drawn after a read, a row shows that read as it is bound.
    const later = draw([STRIP]);
    const chosen = later.container.querySelectorAll('[data-setting-value]').filter((button) => button.getAttribute('aria-pressed') === 'true');
    assert.deepEqual([chosen.map((button) => button.dataset.settingValue), chosen[0].disabled, later.meta(STRIP)], [['advisory'], false, 'T_REVIEW meta']);
    later.bound.dispose();
});

test('a first read that fails says so and keeps the rows inert until a read starts again; an older failure never stands over a newer read', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    fakeServer(env.routes, { T_SWITCH: true });
    const answer = env.routes.get('/api/settings');
    const gates = [];
    env.routes.set('/api/settings', async (url, init = {}) => {
        const gate = deferred();
        gates.push(gate);
        return (await gate.promise) === 200 ? answer(url, init) : response({ error: 'offline' }, 500);
    });
    const container = new NodeStub();
    container.innerHTML = settingsRow(SWITCH);
    const bound = bindSettingRows(container, { rows: TEST_ROWS });
    t.after(() => bound.dispose());
    const field = container.querySelector('#setting-T_SWITCH');
    const said = () => [container.querySelector('#setting-T_SWITCH-meta').textContent, field.disabled];
    const failed = readSettings().catch(() => 'failed');
    await settle();
    gates[0].resolve(500);
    assert.equal(await failed, 'failed');
    assert.deepEqual(said(), ['Could not be read', true]);
    // Read again (the page shown again): an older read fails while the newer one runs, and the row still reads.
    const older = readSettings().catch(() => 'failed');
    const newer = readSettings();
    assert.deepEqual(said(), ['Reading…', true]);
    await settle();
    gates[1].resolve(500);
    await older;
    assert.deepEqual(said(), ['Reading…', true], 'an older failure is not the answer of the read still running');
    gates[2].resolve(200);
    await newer;
    assert.deepEqual([...said(), field.checked], ['T_SWITCH meta', false, true]);
    // A row that has an answer keeps it when a later read fails.
    const later = readSettings().catch(() => 'failed');
    await settle();
    gates[3].resolve(500);
    await later;
    assert.deepEqual([...said(), field.checked], ['T_SWITCH meta', false, true]);
});

test('a shared cold Settings read whose body stalls expires and permits one new read', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const server = fakeServer(env.routes, { T_SWITCH: true }), answer = env.routes.get('/api/settings');
    const held = deferred();
    let requests = 0, signal;
    env.routes.set('/api/settings', (url, init) => {
        if (++requests > 1) return answer(url, init);
        signal = init.signal;
        return { ok: true, status: 200, json: () => held.promise }; // headers arrived; body ignores abort
    });
    const failures = [];
    const joined = Array.from({ length: 2 }, () => readSettings({ join: true }).catch(error => failures.push(error.reason)));
    await settle();
    assert.deepEqual([requests, settingsReadMessage()], [1, 'Reading…']);
    t.mock.timers.tick(STATE_READ_LIFETIME_MS);
    await settle();
    assert.deepEqual([failures, signal.aborted, settingsReadMessage()], [['expired', 'expired'], true, 'Could not be read']);
    await Promise.all(joined);
    await readSettings({ join: true });
    held.resolve({ T_SWITCH: false });
    await settle();
    assert.deepEqual([requests, settingsSnapshot().T_SWITCH, settingsReadMessage()], [2, true, '']);
    assert.deepEqual(server.posts, []);
});

test('a result line quotes the host’s message as written and asks for its own words alone; Remove names an entry the same way', async (t) => {
    const page = overlayPage(t);
    const message = 'quill refused it';
    const said = [outcomeLine(SWITCH, { state: 'refused', message }), outcomeLine(SWITCH, { state: 'saved_then_failed', message }),
        saveWords({ state: 'refused', partly: true, message }), saveWords({ state: 'saved', effect: 'next_task', message }, 'Order saved')].map((line) => line.text);
    assert.deepEqual(said, ['Not saved. quill refused it', 'Saved. quill refused it', 'Partly saved. quill refused it', 'Order saved · applies to new tasks. quill refused it']);
    await CONFIRMS.removeEntry({ name: 'Settings' }, null, null, async ({ title }) => { said.push(title); return false; });
    assert.equal(said.at(-1), 'Remove Settings?', 'an entry may be called Settings');
    const root = page.draw(said.map((line) => `<p>${line}</p>`).join(''));
    assert.deepEqual(root.querySelectorAll('p').map((node) => node.textContent), said);
    assert.deepEqual(page.asked(), ['Not saved. {message}', 'Saved. {message}', 'Partly saved. {rest}', 'Order saved', 'applies to new tasks', 'Remove {name}?']);
});
