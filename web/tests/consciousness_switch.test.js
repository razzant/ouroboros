// The one switch of consciousness (consciousness_switch.js; owner 15.11, 5A): every Turn on / Turn off in the app asks
// first only where the install has places to name, in the host's words, and sends the same /bg every surface sends.
import assert from 'node:assert/strict';
import test from 'node:test';

import { switchActionWords, switchDialog, turnConsciousness } from '../modules/consciousness_switch.js';
import { readSwitchPreview } from '../modules/consciousness_api.js';
import { renderConfirmDialogDetails } from '../modules/confirm_dialog.js';
import { openAddSourceDialog } from '../modules/skill_dialogs.js';
import { setup } from './dashboard_dom_fixture.js';
import { overlayPage } from './helpers/overlay_page.js';

const PREVIEW = {
    lines: ['Ouroboros will act only when you write to it.', '3 places will be heard, not answered: Ops, Team and Home.'],
    places: [{ id: 'ops', label: 'Ops', state: 'active', people: 12 }, { id: 'home', label: 'Home', state: 'silent', people: 1 },
        { id: 'team', label: 'Team', state: 'active', people: null }],
};

test('the switch says what it does next by its buttons\' own words', () => {
    assert.equal(switchActionWords(true), 'Turn off');
    assert.equal(switchActionWords(false), 'Turn on');
});

test('the dialog names what changes, one sentence a line, every place behind its one disclosure', () => {
    const dialog = switchDialog('off', PREVIEW);
    assert.equal(dialog.title, 'Turn off consciousness?');
    assert.equal(dialog.body, PREVIEW.lines.join('\n'));
    assert.deepEqual([dialog.confirmLabel, dialog.cancelLabel], ['Turn off', 'Keep on']);
    assert.equal(dialog.details.summary, 'All 3 places');
    // A place's own name is authored: the page's translator leaves it as written (review r3).
    assert.deepEqual(dialog.details.rows, [{ label: '12 people', value: 'Ops', authored: true },
        { label: '1 person', value: 'Home · Silent', authored: true }, { label: '—', value: 'Team', authored: true }]);
    assert.equal(switchDialog('off', { ...PREVIEW, places: [{ id: 'big', label: 'Big', state: 'active', people: 2000, atLeast: true }] })
        .details.rows[0].label, 'at least 2000 people', 'a capped place says at least');
    assert.equal(switchDialog('off', { ...PREVIEW, places: [{ id: 'one', label: 'One', state: 'active', people: 1, atLeast: true }] })
        .details.rows[0].label, 'at least 1 person');
    assert.deepEqual([switchDialog('on', PREVIEW).confirmLabel, switchDialog('on', PREVIEW).cancelLabel], ['Turn on', 'Keep off']);
    // Nothing to name: no dialog. A preview that could not be read still asks, and says so.
    assert.equal(switchDialog('off', { lines: ['Ouroboros will act only when you write to it.'], places: [] }), null);
    assert.equal(switchDialog('off', null).body, 'What it would change could not be read.');
    // The host could not read the places (`places: null`): the dialog still asks, with the host's lines, no details.
    const unread = switchDialog('off', { lines: ['Ouroboros will act only when you write to it.', 'Its places will be heard, not answered; which ones could not be read.'], places: null });
    assert.equal(unread.body, 'Ouroboros will act only when you write to it.\nIts places will be heard, not answered; which ones could not be read.');
    assert.equal(unread.details, null);
});

test('a turn sends the same /bg after a yes, nothing after a no, and asks nothing where nothing is named', async () => {
    const sent = [];
    const ws = { send: (frame) => sent.push(frame) };
    let asked = 0;
    const yes = async () => { asked += 1; return true; };
    const no = async () => { asked += 1; return false; };
    assert.equal(await turnConsciousness('off', { ws, read: async () => PREVIEW, ask: yes }), true);
    assert.deepEqual(sent.pop(), { type: 'command', cmd: '/bg stop', ui_control: { name: 'consciousness_toggle' } });
    assert.equal(await turnConsciousness('on', { ws, read: async () => PREVIEW, ask: no }), false);
    assert.equal(sent.length, 0, 'a no sends nothing');
    assert.equal(await turnConsciousness('on', { ws, read: async () => ({ lines: [], places: [] }), ask: no }), true);
    assert.deepEqual(sent.pop(), { type: 'command', cmd: '/bg start', ui_control: { name: 'consciousness_toggle' } });
    assert.equal(asked, 2, 'no question where nothing is named');
    // A preview read that fails never holds the switch: the dialog asks without it.
    assert.equal(await turnConsciousness('off', { ws, read: async () => { throw new Error('down'); }, ask: yes }), true);
    assert.equal(sent.pop().cmd, '/bg stop');
    // The caller hears when the read is over, before any question (its button stops saying «Reading…»).
    const order = [];
    await turnConsciousness('off', { ws, read: async () => { order.push('read'); return PREVIEW; },
        onRead: () => order.push('onRead'), ask: async () => { order.push('ask'); return false; } });
    assert.deepEqual(order, ['read', 'onRead', 'ask']);
    // Places the host could not read are not «no places»: it asks before the turn.
    assert.equal(await turnConsciousness('on', { ws, read: async () => ({ lines: ['Where it may answer could not be read.'], places: null }), ask: no }), false);
    assert.equal(asked, 4);
    assert.equal(sent.length, 0);
});

test('the preview read keeps «could not be read» (null) apart from «no place» ([])', async () => {
    const previous = globalThis.fetch;
    try {
        for (const [places, expected] of [[null, null], [[], []]]) {
            globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ lines: ['x'], places }) });
            assert.deepEqual((await readSwitchPreview('off')).places, expected);
        }
    } finally {
        globalThis.fetch = previous;
    }
});

test('an answer the preview cannot read, or one that never ends, is never «no place»: the switch still asks', async () => {
    // A cut 200 body or an older host's answer has no lines: unread, so the dialog asks (review r3).
    const previous = globalThis.fetch;
    try {
        for (const body of [{ to: 'off' }, { places_brief: [{ place_id: 'lab' }] }, null]) {
            globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => body });
            await assert.rejects(readSwitchPreview('off'));
        }
        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ lines: ['x'], places: [{ place_id: 'b', label: 'Big', state: 'active', people: 2000, people_capped: true }] }) });
        assert.equal((await readSwitchPreview('off')).places[0].atLeast, true);
        // A row with its name keeps its place in the details; a row with neither id nor name makes the list
        // unreadable, never «no place» or a silently shorter list (reviews r3, r4).
        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ lines: ['x'], places: [{ place_id: 'lab', label: 'Lab', state: 'active' }, { label: 'Ops', state: 'active' }] }) });
        assert.deepEqual((await readSwitchPreview('off')).places.map((row) => row.label), ['Lab', 'Ops']);
        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ lines: ['x'], places: [{ place_id: 'lab', label: 'Lab' }, { state: 'active' }] }) });
        await assert.rejects(readSwitchPreview('off'));
        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ lines: ['x'], places: [{ label: '   ', state: 'active' }] }) });
        await assert.rejects(readSwitchPreview('off'), undefined, 'a name of blanks is no name (review r5)');
        // A preview that never answers ends at its lifetime (here shortened), so the switch is never held.
        globalThis.fetch = (_url, init) => new Promise((_resolve, reject) => {
            init?.signal?.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })));
        });
        await assert.rejects(readSwitchPreview('off', { lifetimeMs: 20 }));
    } finally {
        globalThis.fetch = previous;
    }
    const sent = [];
    let asked = 0;
    const turned = await turnConsciousness('off', { ws: { send: (frame) => sent.push(frame) },
        read: async () => { throw new Error('unreadable'); }, ask: async () => { asked += 1; return false; } });
    assert.deepEqual([turned, asked, sent.length], [false, 1, 0], 'an unread preview asks, and a no sends nothing');
});

test('the dialog keeps a place\'s own name out of the page\'s translator', () => {
    const html = renderConfirmDialogDetails(switchDialog('off', PREVIEW).details);
    assert.match(html, /<dd data-i18n-authored>Ops<\/dd>/);
    assert.match(renderConfirmDialogDetails({ rows: [{ label: 'Cause', value: 'host words' }] }), /<dd>host words<\/dd>/,
        'a host value stays translatable');
});

test('a question whose sentences name places is said by the host in the interface\'s language, never handed to the translator', async (t) => {
    const asks = [], previous = globalThis.fetch;
    globalThis.fetch = async (url) => { asks.push(String(url)); return { ok: true, status: 200, json: async () => ({ lines: ['x'], places: [] }) }; };
    t.after(() => { globalThis.fetch = previous; });
    await readSwitchPreview('off');
    const page = overlayPage(t);
    await readSwitchPreview('off');
    assert.deepEqual(asks, ['/api/consciousness?switch=off', '/api/consciousness?switch=off&localized=1'], 'another language asks the host for its own words');
    const dialog = switchDialog('off', { lines: ['1 place will be heard, not answered: Quill.'], places: [{ id: 'q', label: 'Settings', state: 'silent', people: 3 }] });
    assert.equal(dialog.composed, true, 'confirm_dialog.js keeps the overlay off a composed body, its labels and its button');
    const root = page.draw(renderConfirmDialogDetails(dialog.details, dialog.composed));
    assert.equal(root.querySelector('dd').textContent, 'Settings · Silent', 'a place may be called Settings');
    assert.ok(page.asked().includes('{n} people') && !page.asked().some((key) => /Quill|Settings/.test(key)));
    assert.equal(switchDialog('off', { lines: ['Its places will be heard.'], places: null }).composed, false, 'a sentence that names no place stays the page\'s');
});


// After Panic the current desktop shell turns consciousness on through one native OS confirmation dialog that may hand
// Ouroboros the choice of Panic-stopped tasks, and sends no WebSocket frame. Browsers, mobile/headless surfaces and older
// desktop shells ask as usual and send the plain `/bg start`, which hands over no choice (owner 27.11: as in 7.12.1);
// the handover alone (consciousness already on) they explain in an alert.
test('after Panic every surface turns consciousness on; only the current desktop shell hands over the choice', async () => {
    const line = 'Nothing starts right now: 2 tasks stopped by Panic stay stopped at this press.';
    const named = {
        lines: [
            'Ouroboros will also wake between your messages.',
            'Panic turned consciousness off.',
            line,
            'Confirmed in the desktop app, Ouroboros may on its later wakes decide which of them to resume, even one the Panic was pressed for.',
            'A task you stopped or paused separately stays stopped, and deadlines, money and autonomy limits stay in force.',
            'Turning consciousness off, or restarting Ouroboros, ends that choice.',
        ],
        places: [],
        afterPanic: { why: 'panic', choice: true, held: 2, basis: 'a'.repeat(32) },
    };
    const dialog = switchDialog('on', named);
    assert.equal(dialog.body, named.lines.join('\n'));
    assert.equal(dialog.details, null);

    const sent = [];
    const alerts = [];
    const ws = { send: (frame) => sent.push(frame) };
    const recordAlert = async (shown) => { alerts.push(shown); return false; };
    const START = { type: 'command', cmd: '/bg start', ui_control: { name: 'consciousness_toggle' } };

    // 1. Current desktop shell: one native bridge call reporting pipe submission, no duplicate HTML dialog, no WS frame.
    let nativeCalls = 0;
    const desktopWin = {
        pywebview: { api: { request_panic_consciousness_start: async () => { nativeCalls += 1; return { submitted: true, confirmed: false }; } } },
    };
    assert.equal(await turnConsciousness('on', { ws, win: desktopWin, read: async () => named, ask: recordAlert }), true);
    assert.equal(nativeCalls, 1);
    assert.equal(alerts.length, 0, 'no duplicate HTML dialog when native dialog submits');
    assert.equal(sent.length, 0, 'no WebSocket /bg start frame');

    // Cancelled native dialog: quiet false, no HTML alert, no WS frame.
    const cancelWin = {
        pywebview: { api: { request_panic_consciousness_start: async () => ({ submitted: false, cancelled: true }) } },
    };
    assert.equal(await turnConsciousness('on', { ws, win: cancelWin, read: async () => named, ask: recordAlert }), false);
    assert.equal(alerts.length, 0);
    assert.equal(sent.length, 0);

    // Transmission failure before/at private pipe: surfaces honest error in an alert, returns false.
    const unsentWin = {
        pywebview: { api: { request_panic_consciousness_start: async () => ({ submitted: false, error: 'The desktop shell could not send the confirmation to the local server; nothing was sent.' }) } },
    };
    assert.equal(await turnConsciousness('on', { ws, win: unsentWin, read: async () => named, ask: recordAlert }), false);
    assert.equal(alerts.length, 1);
    assert.equal(alerts[0].alert, true);
    assert.match(alerts[0].body, /nothing was sent/);
    assert.equal(sent.length, 0);

    // 2. Browser / mobile / headless (no pywebview bridge): the usual question with the host's words and a note that
    //    this Turn on hands over no choice; a no sends nothing, a yes sends the plain /bg start once.
    alerts.length = 0;
    const plainNote = 'Turning it on here hands Ouroboros no choice: the tasks stopped by Panic stay stopped until you resume them.';
    assert.equal(await turnConsciousness('on', { ws, win: {}, read: async () => named, ask: recordAlert }), false);
    assert.equal(alerts.length, 1);
    assert.notEqual(alerts[0].alert, true, 'a question, not an alert');
    assert.equal(alerts[0].title, 'Turn on consciousness?');
    assert.deepEqual([alerts[0].confirmLabel, alerts[0].cancelLabel], ['Turn on', 'Keep off']);
    assert.equal(alerts[0].body, [...named.lines, plainNote].join('\n'));
    assert.doesNotMatch(alerts[0].body, /open ouroboros in the desktop app/i, 'never sends the owner to the desktop to turn it on');
    assert.equal(sent.length, 0, 'a no sends nothing');
    const asked = [];
    assert.equal(await turnConsciousness('on', { ws, win: {}, read: async () => named, ask: async (shown) => { asked.push(shown); return true; } }), true);
    assert.equal(asked.length, 1);
    assert.deepEqual(sent, [START], 'a yes sends the plain /bg start once');
    sent.length = 0;
    // With no choice to hand over the host's words already say so: no extra note.
    const noChoice = { ...named, afterPanic: { ...named.afterPanic, choice: false } };
    asked.length = 0;
    assert.equal(await turnConsciousness('on', { ws, win: {}, read: async () => noChoice, ask: async (shown) => { asked.push(shown); return true; } }), true);
    assert.equal(asked[0].body, named.lines.join('\n'));
    assert.deepEqual(sent, [START]);
    sent.length = 0;

    // 3. Older desktop shell (pywebview bridge present, new method absent): the same plain Turn on, its note saying the
    //    shell is older and never promising that a restart updates an old binary.
    alerts.length = 0;
    const olderDesktopWin = { pywebview: { api: { panic_stop: () => ({ status: 'stopping' }) } } };
    assert.equal(await turnConsciousness('on', { ws, win: olderDesktopWin, read: async () => named, ask: recordAlert }), false);
    assert.equal(alerts.length, 1);
    assert.notEqual(alerts[0].alert, true);
    assert.ok(alerts[0].body.includes(line));
    assert.match(alerts[0].body, /older than the running version/i);
    assert.match(alerts[0].body, /update the desktop app/i);
    assert.doesNotMatch(alerts[0].body.split('\n').at(-1), /restart/i, 'never promise that restarting an old shell updates it');
    assert.equal(sent.length, 0);
    assert.equal(await turnConsciousness('on', { ws, win: olderDesktopWin, read: async () => named, ask: async () => true }), true);
    assert.deepEqual(sent, [START]);
    sent.length = 0;

    // 4. Already-on consciousness with remaining Panic-stopped tasks (`why: 'held'`): native bridge submits without `/bg start`;
    //    browser/older shell explain that only the desktop app hands the choice over, and send nothing.
    const heldPreview = {
        lines: [
            'Consciousness is already on; tasks stopped by Panic still wait for your decision in this run.',
            'Nothing starts right now: 1 task stopped by Panic stays stopped at this press.',
        ],
        places: [],
        afterPanic: { why: 'held', choice: true, held: 1, basis: 'b'.repeat(32) },
    };
    assert.equal(await turnConsciousness('on', { ws, win: desktopWin, read: async () => heldPreview, ask: recordAlert }), true);
    assert.equal(nativeCalls, 2);
    assert.equal(sent.length, 0);
    for (const win of [{}, olderDesktopWin]) {
        alerts.length = 0;
        assert.equal(await turnConsciousness('on', { ws, win, read: async () => heldPreview, ask: async (shown) => { alerts.push(shown); return true; } }), false);
        assert.equal(alerts.length, 1);
        assert.equal(alerts[0].alert, true);
        assert.equal(alerts[0].title, 'Allow wakes to resume Panic-stopped tasks?');
        assert.match(alerts[0].body, /resume individual tasks manually/i);
        assert.equal(sent.length, 0);
    }

    // 5. Ordinary Turn on (no afterPanic) and Turn off keep working across every surface.
    assert.equal(await turnConsciousness('on', { ws, win: {}, read: async () => { throw new Error('down'); }, ask: async () => true }), true);
    assert.equal(sent.pop().cmd, '/bg start');
    assert.equal(await turnConsciousness('off', { ws, win: {}, read: async () => ({ ...PREVIEW, afterPanic: named.afterPanic }), ask: async () => true }), true);
    assert.deepEqual(sent.pop(), { type: 'command', cmd: '/bg stop', ui_control: { name: 'consciousness_toggle' } });
});

test('the preview read validates after_panic facts and never carries a WebSocket offer', async () => {
    const previous = globalThis.fetch;
    try {
        const basis = '0123456789abcdef0123456789abcdef';
        globalThis.fetch = async () => ({
            ok: true, status: 200,
            json: async () => ({ lines: ['x'], places: [], after_panic: { why: 'panic', choice: true, held: 2, basis } }),
        });
        const parsed = await readSwitchPreview('on');
        assert.deepEqual(parsed.afterPanic, { why: 'panic', choice: true, held: 2, basis });
        assert.equal('panicStart' in parsed, false);

        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ lines: ['x'], places: [] }) });
        assert.equal((await readSwitchPreview('on')).afterPanic, null);

        globalThis.fetch = async () => ({
            ok: true, status: 200,
            json: async () => ({ lines: ['x'], places: [], after_panic: { why: 'held', choice: true, held: 1, basis } }),
        });
        assert.deepEqual((await readSwitchPreview('on')).afterPanic, { why: 'held', choice: true, held: 1, basis });

        globalThis.fetch = async () => ({
            ok: true, status: 200,
            json: async () => ({ lines: ['x'], places: [], after_panic: { why: 'unknown', choice: false, held: null, basis: 'not-hex' } }),
        });
        assert.deepEqual((await readSwitchPreview('on')).afterPanic, { why: 'unknown', choice: false, held: null, basis: '' });

        for (const bad of [{ why: 'other', choice: false, held: 0 }, { why: 'panic', choice: 'yes', held: 0 }, true]) {
            globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ lines: ['x'], places: [], after_panic: bad }) });
            await assert.rejects(readSwitchPreview('on'));
        }
    } finally {
        globalThis.fetch = previous;
    }
});

// The preview may be read after the owner has gone on. A form opened meanwhile keeps what is typed in it, and the turn ends
// unsent; over a field of the page the question opens on its safe answer. A button its caller draws again as the read ends
// and gives the keyboard back to is no move of the owner's: the question opens as ever.
test('a turn whose preview is read late leaves a form being filled, and takes no key meant for a field', async (t) => {
    const { document } = setup(t);
    const sent = [], shown = () => document.body.querySelector('[role="dialog"]');
    const press = (selector) => shown().parentElement.fire('click', { target: shown().querySelector(selector) });
    let answer;
    const turn = (to, onRead) => turnConsciousness(to, { ws: { send: (frame) => sent.push(frame) }, win: {}, onRead,
        read: () => new Promise((resolve) => { answer = resolve; }) });
    const late = turn('on');
    const added = openAddSourceDialog({ api: {} });
    const form = shown(), revision = form.querySelector('[data-source-revision]');
    revision.value = 'release/2.0';
    revision.focus();
    answer(PREVIEW);
    assert.equal(await late, false);
    assert.deepEqual([shown() === form, revision.value, document.activeElement === revision], [true, 'release/2.0', true]);
    await press('[data-dialog-cancel]');
    assert.equal(await added, null);

    const asked = turn('off');
    document.body.appendChild(document.createElement('textarea')).focus();
    answer(PREVIEW);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(document.activeElement === shown().querySelector('[data-confirm-cancel]'), true);
    await press('[data-confirm-cancel]');
    assert.deepEqual([await asked, sent], [false, []]);

    document.activeElement = document.body;  // the pressed button is disabled while it says «Reading…»
    const plain = turn('off', () => document.body.appendChild(document.createElement('button')).focus());
    answer(PREVIEW);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(document.activeElement === shown().querySelector('[data-confirm-ok]'), true);
    await press('[data-confirm-cancel]');
    assert.equal(await plain, false);
});

const afterPanic = (why) => ({ lines: ['One task stopped by Panic waits.'], places: [], afterPanic: { why, choice: true, held: 1, basis: 'a'.repeat(32) } });
const bridge = (request) => ({ pywebview: { api: { request_panic_consciousness_start: request } } });

// The desktop app asks its own question over every window of the page. A turn whose preview is read late, with a form being
// filled by then, asks nothing there either: the form keeps its words and the keyboard, and nothing is sent.
test('after Panic a turn read late opens no question of the app over the form being filled', async (t) => {
    const { document } = setup(t);
    const sent = [], dialogs = () => document.body.querySelectorAll('[role="dialog"]');
    let answer, asked = 0;
    const late = turnConsciousness('on', { ws: { send: (frame) => sent.push(frame) },
        win: bridge(async () => { asked += 1; return { submitted: true, confirmed: false }; }),
        read: () => new Promise((resolve) => { answer = resolve; }) });
    const added = openAddSourceDialog({ api: {} });
    const [form] = dialogs(), revision = form.querySelector('[data-source-revision]');
    revision.value = 'release/2.0';
    revision.focus();
    answer(afterPanic('panic'));
    assert.deepEqual([await late, asked, sent], [false, 0, []]);
    assert.deepEqual([dialogs().length, revision.value, document.activeElement === revision], [1, 'release/2.0', true]);
    await form.parentElement.fire('click', { target: form.querySelector('[data-dialog-cancel]') });
    assert.equal(await added, null);
});

// After Panic a turn may end in a warning alone: the desktop app could not send the request, or only the handover is left
// to do. The warning is never dropped, however late it comes; the form its owner is filling by then stays whole under it.
// The app takes the request while the page has nothing else open, and says what became of it later.
for (const [what, why, said] of [
    ['a request that was not sent', 'panic', /Nothing was sent/],
    ['a handover only the desktop app does', 'held', /resume individual tasks manually/i],
]) {
    test(`after Panic the late warning about ${what} stands over the form being filled and leaves it as it was`, async (t) => {
        const { document } = setup(t);
        const sent = [], dialogs = () => document.body.querySelectorAll('[role="dialog"]');
        const press = (dialog, selector) => dialog.parentElement.fire('click', { target: dialog.querySelector(selector) });
        const settle = () => new Promise((resolve) => setImmediate(resolve));
        let answer, unsent;
        const late = turnConsciousness('on', { ws: { send: (frame) => sent.push(frame) },
            win: why === 'panic' ? bridge(() => new Promise((resolve) => { unsent = () => resolve({ submitted: false, error: 'Nothing was sent.' }); })) : {},
            read: () => new Promise((resolve) => { answer = () => resolve(afterPanic(why)); }) });
        if (why === 'panic') { answer(); await settle(); }
        const added = openAddSourceDialog({ api: {} });
        const [form] = dialogs(), revision = form.querySelector('[data-source-revision]');
        revision.value = 'release/2.0';
        revision.focus();
        (unsent || answer)();
        await settle();
        const warning = dialogs()[1];
        assert.match(warning.querySelector('[data-confirm-body]').textContent, said);
        assert.equal(document.activeElement === warning, true, 'no key meant for the form confirms it');
        await press(warning, '[data-confirm-ok]');
        assert.deepEqual([await late, sent, dialogs().length], [false, [], 1]);
        assert.deepEqual([revision.value, document.activeElement === revision], ['release/2.0', true]);
        await press(form, '[data-dialog-cancel]');
        assert.equal(await added, null);
    });
}
