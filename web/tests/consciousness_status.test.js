// The consciousness chip in a room's bar and its Shade (docs/DESIGN.md "Page header", "Status marks"): the chip's
// word and one mark for every state the host tells apart, Evolving even with consciousness off, the host's own state
// sentence, the Shade's money line and three wakes in the Dashboard's phase words, and a chip that opens its Shade
// without switching anything.
import assert from 'node:assert/strict';
import test from 'node:test';
import { activityConsciousnessHtml, allowanceText, chipView, createConsciousnessStatus, wakeRows } from '../modules/consciousness_status.js';
import { normalizeConsciousness } from '../modules/consciousness_api.js';
import { turnConsciousness } from '../modules/consciousness_switch.js';
import { installDom, modelChromeOverlay, restoreDom } from './chat_dom_fixture.js';
import { createRoomHeader } from '../modules/chat_header.js';
import { createStateSnapshotSequencer } from '../modules/state_snapshots.js';
import { applyPayload, createTranslator, flushMisses, setMissTransport, SCOPE_SEPARATOR } from '../modules/i18n.js';

test('Activity shows saved On and startup detail without confirming that position', () => {
    const bg = { saved_enabled: true, enabled: null, status: 'starting',
        detail: 'Waits for Ouroboros to finish starting.' };
    const state = { bg_consciousness_enabled: true, bg_consciousness_state: bg };
    assert.equal(normalizeConsciousness(state.bg_consciousness_state, { enabled: true }).enabled, null);
    const html = activityConsciousnessHtml(state, { canTurn: true });
    assert.match(html, /Saved switch: On/);
    assert.match(html, /Waits for Ouroboros to finish starting/);
    assert.doesNotMatch(html, /data-act="bg-toggle"/);
});

test.beforeEach((t) => {
    const started = performance.now();
    t.mock.method(Date, 'now', () => new Date(2026, 9, 25, 14, 0).getTime() + performance.now() - started);
});

const at = (hours, minutes) => new Date(2026, 9, 25, hours, minutes).toISOString();
// The clock `at` must read as, in the device locale's digits (`14:20` in English); the host's sentences keep their own.
const clock = (hours, minutes) => new Date(Date.UTC(2026, 9, 25, hours, minutes))
    .toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'UTC' });
const answer = (bg = {}, extra = {}) => ({
    bg_consciousness_enabled: true,
    bg_consciousness_state: { status: 'sleeping', detail: 'Sleeping until 14:20.', next_wake_at: at(14, 20), spent_24h_usd: 1.5,
        daily_usd: 20, ...bg },
    evolution_enabled: false, evolution_state: { status: 'idle' },
    ...extra,
});
const shapeOf = (view) => `${view.mark.shape}/${view.mark.hue}`;

test('a due chip names its appointment with a still mark; a held wake has no time, its mark its cause\'s', () => {
    const due = chipView(answer({ status: 'due', detail: 'Due since 13:10; the wake-up has not started yet.',
        next_wake_at: at(13, 50), appointment_at: at(13, 10) }));
    assert.deepEqual([due.word, shapeOf(due)], [`since ${clock(13, 10)}`, 'still/ink']);
    assert.equal(due.said, 'Consciousness: Due since 13:10; the wake-up has not started yet.');
    const legacy = chipView(answer({ status: 'due', next_wake_at: at(13, 50) }));
    assert.deepEqual([legacy.word, shapeOf(legacy)], ['due', 'still/ink']);
    const held = chipView(answer({ status: 'wake_paused', live_wake_task_id: 'own', live_wake_held: true,
        detail: 'Its own wake-up is paused or waiting in the queue; its card shows why.', next_wake_at: at(13, 50),
        appointment_at: at(13, 10), live_wake_hold: { cause: 'owner', ceiling_usd: null } }));
    assert.deepEqual([held.word, shapeOf(held)], ['', 'pause/ink']);
    // No clock in any script's digits (`١٣:١٠` in Arabic), none of the device's clocks for its moments.
    assert.doesNotMatch(held.said, /\p{Nd}{2}:\p{Nd}{2}|since/u);
    for (const local of [clock(13, 10), clock(13, 50)]) assert.equal(held.said.includes(local), false, local);
});

test('the chip says the next wake, Off or Evolving, beside one mark of the status-mark family', () => {
    const sleeping = chipView(answer());
    assert.deepEqual([sleeping.word, shapeOf(sleeping), sleeping.off], [clock(14, 20), 'none/ink', false]);
    assert.equal(sleeping.said, 'Consciousness: Sleeping until 14:20.', 'the host\'s own sentence (consciousness_view.py)');
    const thinking = chipView(answer({ status: 'thinking', detail: 'Wake-up wake-1 is running.', live_wake_task_id: 'wake-1' }));
    assert.deepEqual([thinking.word, shapeOf(thinking)], ['', 'moving/ink'], 'awake: the moving dots, never a breathing glyph');
    const off = chipView(answer({ status: 'disabled', detail: 'Off: no own wakes; 2 places only hear.' }, { bg_consciousness_enabled: false }));
    assert.deepEqual([off.word, shapeOf(off), off.off], ['Off', 'none/ink', true]);
    // Evolving replaces the time while a campaign runs, even with consciousness off.
    const evolvingOff = chipView(answer({ status: 'disabled', detail: 'Off: no own wakes.' },
        { bg_consciousness_enabled: false, evolution_enabled: true }));
    assert.deepEqual([evolvingOff.word, evolvingOff.off, evolvingOff.evolving], ['Evolving', true, true]);
    assert.equal(evolvingOff.said, 'Consciousness: Off: no own wakes. · evolution campaign running');
    assert.equal(chipView(answer({}, { evolution_enabled: true })).word, 'Evolving');
    assert.equal(shapeOf(chipView(answer({ status: 'thinking', live_wake_task_id: 'w' }, { evolution_enabled: true }))), 'moving/ink');
});

test('amber only for the owner\'s move; a failure is the outcome\'s red dot, an unconfirmed state a ring', () => {
    const spent = chipView(answer({ status: 'allowance_exhausted', allowance_resets_at: at(15, 5), next_wake_at: at(15, 5),
        detail: 'Daily allowance spent ($20.00 of $20.00 in the last 24 h); next check at 15:05.' }));
    assert.deepEqual([spent.word, shapeOf(spent)], [clock(15, 5), 'dot/owner'], 'stopped by its spending limit: the time it frees');
    assert.match(spent.said, /next check at 15:05\. · waits for you$/);
    const expired = chipView(answer({ status: 'allowance_exhausted', next_wake_at: at(13, 5),
        detail: 'Daily allowance spent ($20.00 of $20.00 in the last 24 h); next check due since 13:05.' }));
    assert.deepEqual([expired.word, shapeOf(expired)], ['', 'dot/owner']);
    assert.equal(expired.said, 'Consciousness: Daily allowance spent ($20.00 of $20.00 in the last 24 h); next check due since 13:05. · waits for you');
    // A campaign that waits for the owner is the owner's move too, whatever consciousness does.
    const campaign = answer({ status: 'disabled' }, { bg_consciousness_enabled: false, evolution_enabled: true,
        evolution_state: { status: 'budget_stopped' } });
    assert.equal(shapeOf(chipView(campaign)), 'dot/owner');
    assert.equal(shapeOf(chipView({ ...campaign, evolution_enabled: false })), 'none/ink', 'no campaign, no campaign amber');
    for (const status of ['wake_failed', 'wake_rejected']) {
        const view = chipView(answer({ status }));
        assert.deepEqual([shapeOf(view), view.word], ['dot/failed', clock(14, 20)], status);
        assert.equal(chipView(answer({ status, next_wake_at: at(13, 20) })).word, '');
    }
    const stopped = chipView(answer({ enabled: null, saved_enabled: true, status: 'stopped',
        position: 'Saved switch: On', detail: 'Cannot wake: Ouroboros did not finish starting. Restart Ouroboros.' },
        { bg_consciousness_enabled: null }));
    assert.deepEqual([shapeOf(stopped), stopped.word, stopped.off], ['dot/failed', '', false]);
    assert.match(stopped.said, /Saved switch: On.*Cannot wake.*Restart Ouroboros/);
    // An owner chat that could not be read is unconfirmed, never the owner's move (a known empty one wakes in Main).
    for (const status of ['wake_outcome_unknown', 'allowance_unknown', 'owner_chat_unknown']) {
        assert.equal(shapeOf(chipView(answer({ status }))), 'ring/ink', status);
    }
    assert.equal(shapeOf(chipView(answer({ status: 'wake_paused' }))), 'pause/ink', 'a wake that returned while paused');
    // A wake held by any spending limit its records prove is the owner's move; the chip keeps no time.
    const held = { status: 'wake_paused', live_wake_task_id: 'w1', live_wake_held: true,
        detail: 'Its own wake-up stopped at its allowance ($2.99).' };
    const allowance = chipView(answer({ ...held, live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99 } }));
    assert.deepEqual([allowance.word, shapeOf(allowance)], ['', 'dot/owner']);
    assert.equal(allowance.said, `Consciousness: ${held.detail} · waits for you`);
    // The total budget that stopped it is amber too, never the two bars of a Pause someone chose (owner 27.11).
    for (const cause of ['allowance_and_cap', 'per_task_cap', 'launch_ceiling', 'total_budget', 'per_task_fence']) {
        const view = chipView(answer({ ...held, live_wake_hold: { cause, ceiling_usd: null } }));
        assert.deepEqual([shapeOf(view), view.said.endsWith(' · waits for you')], ['dot/owner', true], cause);
    }
    // A Pause is two bars; a sleep or a wake queued for a worker goes on by itself (still); an unproven hold a ring.
    for (const [cause, shape] of [['owner', 'pause/ink'], ['sleep', 'still/ink'], ['queued', 'still/ink'],
        ['technical', 'ring/ink'], ['', 'ring/ink']]) {
        const view = chipView(answer({ ...held, live_wake_hold: { cause, ceiling_usd: null } }));
        assert.deepEqual([shapeOf(view), view.said.includes('waits for you')], [shape, false], cause);
    }
    // An unknown control is never Off: a ring and no word.
    const unknown = chipView({ bg_consciousness_state: {}, bg_consciousness_enabled: null });
    assert.deepEqual([unknown.word, shapeOf(unknown), unknown.off], ['', 'ring/ink', false]);
    // What goes on by itself is never amber.
    for (const status of ['sleeping', 'thinking', 'wake_paused', 'wake_failed']) {
        assert.notEqual(chipView(answer({ status })).mark.hue, 'owner', status);
    }
});

test('the money of the last 24 hours, and the three last wakes in the Dashboard\'s phase words', () => {
    const snapshot = (bg) => normalizeConsciousness(bg, { enabled: true });
    // A whole-dollar limit reads in whole dollars, the spend rounded up (storage_format.js `formatLimitUsd`).
    assert.equal(allowanceText(snapshot({ spent_24h_usd: 1.5, daily_usd: 20 })), '$2 of $20 in the last 24 hours');
    // A partly priced row can already contribute to the total; call out the missing coverage, not the whole row.
    assert.equal(allowanceText(snapshot({ spent_24h_usd: 1.5, daily_usd: 20, unknown_unmetered: 2 })),
        '$2 of $20 in the last 24 hours. For 2 usage records without a complete price, only known amounts count.');
    assert.equal(allowanceText(snapshot({ spent_24h_usd: 1.5, daily_usd: 20, unknown_unmetered: 1, allowance_open_rows: 1 })),
        '$2 of $20 in the last 24 hours. For 1 usage record without a complete price, only known amounts count. The total may change as accounting settles.');
    assert.equal(allowanceText(snapshot({ daily_usd: 20 })), '', 'an unknown spend is unknown, never $0');
    const wakes = normalizeConsciousness({ recent_wakes: [
        { started_at: at(13, 52), summary: 'Reminded about the Swarm question', phase: 'done', ended_at: at(13, 53) },
        { started_at: at(12, 10), cause: 'focus', place_label: 'Slack · Acme', phase: 'done', quiet: true, ended_at: at(12, 11) },
        { started_at: at(11, 0), summary: 'Reading notes', phase: 'running', live: true },
        { started_at: at(10, 31), summary: 'Too old for the Shade', phase: 'done', ended_at: at(10, 32) },
    ] }).recentWakes;
    assert.deepEqual(wakeRows(wakes), [
        { time: clock(13, 52), text: 'Reminded about the Swarm question', outcome: 'Done' },
        { time: clock(12, 10), text: 'Slack · Acme', outcome: 'Done · no message' },
        { time: clock(11, 0), text: 'Reading notes', outcome: 'Working' },
    ]);
    assert.deepEqual(wakeRows(null), []);
});

test('the chip opens its Shade and switches nothing; the Shade reads the wakes once and holds Start/Stop and its doors', async () => {
    const env = installDom();
    try {
        const bar = document.createElement('div');
        const title = document.createElement('div');
        title.className = 'app-page-title-block';
        const actions = document.createElement('div');
        bar.append(title, actions);
        const sent = [];
        const tabs = [];
        let reads = 0;
        let refreshed = 0;
        let releaseRead = () => {};
        const status = createConsciousnessStatus({
            bar, ws: { send: (frame) => { sent.push(frame); return { status: 'sent' }; }, isConnected: () => true },
            openDashboardTab: (tab) => tabs.push(tab), refreshState: () => { refreshed += 1; },
            read: async () => {
                reads += 1;
                return normalizeConsciousness({ recent_wakes: [
                    { started_at: at(13, 52), summary: 'Reminded about the Swarm question', phase: 'done', ended_at: at(13, 53) },
                ] });
            },
            // The one switch with an install that has no place to name: no question, the same /bg (owner 15.11, 5A).
            // Its read is held open once, to see the button say so while it reads.
            turn: (to, options) => turnConsciousness(to, { ...options, read: () => new Promise((resolve) => {
                releaseRead = () => resolve({ lines: [], places: [] });
            }) }),
        });
        assert.equal(status.chip.hidden, true, 'nothing is said before the first answer');
        status.update({ accounting: { available: false } });
        assert.equal(status.chip.hidden, true, 'a failed read says nothing new');
        status.update(answer());
        assert.equal(bar.children.indexOf(status.chip), 1, 'right after the room\'s title and status');
        assert.equal(status.chip.querySelector('.cx-chip-word').textContent, clock(14, 20));
        assert.equal(status.chip.querySelector('.cx-chip-word').hidden, false);
        assert.equal(status.chip.getAttribute('aria-label'), 'Consciousness: Sleeping until 14:20.');

        status.chip.click();
        assert.equal(sent.length, 0, 'a tap on the chip never toggles anything');
        assert.equal(status.isOpen(), true);
        assert.equal(status.chip.getAttribute('aria-expanded'), 'true');
        assert.equal(bar.hasAttribute('data-cx-shade'), true, 'the open Shade covers the room: its notices leave (chat.js)');
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(reads, 1, 'one read of the wakes per opening, no poller');
        const shade = status.shade;
        assert.equal(shade.querySelector('.cx-state').textContent, 'Sleeping until 14:20.');
        assert.equal(shade.querySelector('.cx-money').textContent, '$2 of $20 in the last 24 hours');
        assert.deepEqual(shade.querySelectorAll('.cx-wake').map((row) => row.children.map((cell) => cell.textContent)),
            [[clock(13, 52), 'Reminded about the Swarm question', 'Done']]);
        const toggle = shade.querySelector('.cx-toggle');
        assert.equal(toggle.textContent, 'Turn off');
        const doors = shade.querySelectorAll('.cx-door');
        // Each door's words are its name and its sign is drawn after them, ↗: it leaves the Shade for a page of Dashboard.
        assert.deepEqual(doors.map((door) => [door.textContent, door.hidden, door.querySelector('.ui-door-sign')?.hasAttribute('data-out')]),
            [['Dashboard', false, true], ['Costs', true, true], ['Evolution', true, true]], 'Costs only while the allowance is the next step');

        toggle.click();
        await new Promise((resolve) => setTimeout(resolve, 0));  // the switch reads what it would change first
        assert.deepEqual([toggle.textContent, toggle.disabled, sent.length], ['Reading…', true, 0],
            'a read that takes seconds is never a silent pause');
        releaseRead();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(sent, [{ type: 'command', cmd: '/bg stop', ui_control: { name: 'consciousness_toggle' } }],
            'Turn off is the Dashboard\'s own command, not typed owner text');
        assert.equal(toggle.disabled, true, 'it waits for the readback');
        await new Promise((resolve) => setTimeout(resolve, 450));
        assert.equal(refreshed, 1, 'the room\'s state clock is asked again');
        status.update(answer({ status: 'disabled' }, { bg_consciousness_enabled: false, evolution_enabled: true }));
        assert.deepEqual([toggle.textContent, toggle.disabled], ['Turn on', false]);
        assert.equal(status.chip.querySelector('.cx-chip-word').textContent, 'Evolving');
        assert.equal(doors[2].hidden, false, 'Evolution while a campaign runs');

        // A door closes the Shade and opens its Dashboard tab.
        doors[2].parentElement.listeners.get('click')[0]({ target: { closest: () => doors[2] } });
        assert.deepEqual(tabs, ['evolution']);
        assert.equal(status.isOpen(), false);
        assert.equal(bar.hasAttribute('data-cx-shade'), false);

        status.destroy();
        assert.equal(bar.children.includes(status.chip), false, 'its nodes go with it');
    } finally {
        restoreDom(env.prior);
    }
});

test('the chip and open Shade relocalize owned words without rereading wakes or offering composed labels', async () => {
    const { prior, mount } = installDom();
    const seen = [];
    setMissTransport((batch) => { seen.push(batch); return Promise.resolve(null); });
    const listeners = new Map();
    window.addEventListener = (type, fn) => { listeners.set(type, fn); };
    const language = () => listeners.get('ouro:language-changed')?.();
    let status, reads = 0;
    try {
        const bar = document.createElement('div');
        mount.append(bar);
        const reason = 'E_DEMO "paper" & <literal>', time = '14:27';
        status = createConsciousnessStatus({ bar, read: async () => {
            reads += 1;
            return normalizeConsciousness({ recent_wakes: [{ cause: 'own', summary: 'Own time' }],
                recent_wakes_coverage: 'Read 37 wakes.', recent_wakes_coverage_notice: {
                    code: 'demo_coverage', template: 'Read {count} wakes.', values: { count: '37' },
                } });
        } });
        status.update(answer({ status: 'wake_failed', detail: `Wake failed (${reason}); retry ${time}.`, detail_notice: {
            code: 'wake_failed', template: 'Wake failed ({reason}); retry {time}.', values: { reason, time },
        } }, { evolution_enabled: true }));
        status.chip.click();
        await new Promise((r) => setTimeout(r, 0));
        const note = status.shade.querySelector('.cx-wakes-coverage');
        const own = status.shade.querySelector('.cx-wake-text');
        assert.equal(note.textContent, 'Read 37 wakes.');
        assert.equal(own.textContent, 'Own time');
        // Model only the installed skip-root selector omitted from ElementStub.closest; evaluate it from the actual mark.
        const closest = status.chip.closest.bind(status.chip);
        status.chip.closest = (selector) => selector.split(',').includes('[data-i18n-authored]')
            && status.chip.hasAttribute('data-i18n-authored') ? status.chip : closest(selector);
        applyPayload({ language: 'ru', english: false, entries: {
            Evolving: { text: 'Развитие' }, 'Consciousness: {state}': { text: 'Сознание: {state}' },
            'Wake failed ({reason}); retry {time}.': { text: 'Сбой ({reason}); снова в {time}.' },
            'Read {count} wakes.': { text: 'Прочитано: {count}.' },
            'code:task.title.own_time': { text: 'Своё время' },
        } });
        language();  // installDom does not dispatch window events
        assert.equal(status.chip.querySelector('.cx-chip-word').textContent, 'Развитие');
        assert.ok(status.chip.getAttribute('aria-label').includes(`Сознание: Сбой (${reason}); снова в ${time}.`));
        assert.equal(status.chip.getAttribute('title'), status.chip.getAttribute('aria-label'));
        assert.equal(note.textContent, 'Прочитано: 37.');
        assert.ok(status.shade.querySelector('.cx-wake-text') === own, 'an open row was not replaced');
        assert.equal(own.textContent, 'Own time', 'a wake’s own sentence is not its program label');
        assert.equal(reads, 1);
        createTranslator().applyTo(status.chip);
        await flushMisses();
        assert.doesNotMatch(JSON.stringify(seen), /E_DEMO|14:27|<literal>|Read 37 wakes/);
    } finally {
        status?.destroy();
        applyPayload({ language: '', english: true, entries: {} });
        restoreDom(prior);
    }
});

test('the open Shade keeps a selected literal reason through the same answer and through its sentence in another language', async () => {
    const { prior, mount } = installDom();
    setMissTransport(() => Promise.resolve(null));
    const listeners = new Map();
    window.addEventListener = (type, fn) => { listeners.set(type, fn); };
    const quietly = (payload) => { // the overlay's traversal is not under test; the Shade's own repaint is
        const kept = globalThis.document;
        globalThis.document = undefined;
        try { applyPayload(payload); } finally { globalThis.document = kept; }
    };
    let status;
    try {
        const bar = document.createElement('div');
        mount.append(bar);
        const reason = 'E_DEMO "paper" & <literal>', time = '14:27';
        const failed = answer({ status: 'wake_failed', detail: `Wake failed (${reason}); retry ${time}.`, detail_notice: {
            code: 'wake_failed', template: 'Wake failed ({reason}); retry {time}.', values: { reason, time },
        } });
        status = createConsciousnessStatus({ bar, read: async () => normalizeConsciousness({ recent_wakes: [] }) });
        status.update(failed);
        status.chip.click();
        await new Promise((r) => setTimeout(r, 0));
        const line = status.shade.querySelector('.cx-state');
        // The fixture keeps an element's words inline: give the line one Text, as a browser does, and count its writes.
        let data = line.textContent, writes = 0;
        const leaf = document.createTextNode('');
        Object.defineProperty(leaf, 'data', { get: () => data, set: (value) => { writes += 1; data = value; } });
        line.textContent = ''; line.appendChild(leaf);
        const selection = { rangeCount: 1, anchorNode: leaf, focusNode: leaf, anchorOffset: data.indexOf(reason),
            focusOffset: data.indexOf(reason) + reason.length, sets: 0,
            setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
                Object.assign(selection, { anchorNode, anchorOffset, focusNode, focusOffset });
                selection.sets += 1;
            } };
        document.getSelection = () => selection;
        const selected = () => data.slice(selection.anchorOffset, selection.focusOffset);
        status.update(structuredClone(failed));
        assert.deepEqual([writes, selection.sets, selected(), line.firstChild === leaf], [0, 0, reason, true],
            'the same answer again writes nothing and leaves the selection');
        quietly({ language: 'ru', english: false, entries: {
            'Wake failed ({reason}); retry {time}.': { text: 'Сбой ({reason}); снова в {time}.' },
        } });
        listeners.get('ouro:language-changed')();  // installDom does not dispatch window events
        assert.deepEqual([data, writes, selected(), line.firstChild === leaf, line.hasAttribute('data-i18n-skip')],
            [`Сбой (${reason}); снова в ${time}.`, 1, reason, true, true], 'the reason keeps its selection inside its new sentence');
    } finally {
        status?.destroy();
        quietly({ language: '', english: true, entries: {} });
        restoreDom(prior);
    }
});

test('the Costs door stands where its limit is the next step: under the Shade while new starts wait, in a held wake\'s block', async () => {
    const env = installDom();
    try {
        const bar = document.createElement('div');
        const tabs = [];
        const status = createConsciousnessStatus({ bar, ws: { send() {}, isConnected: () => true },
            openDashboardTab: (tab, options) => tabs.push([tab, options?.row || '']),
            read: async () => normalizeConsciousness({ recent_wakes: [] }) });
        status.update(answer({ status: 'allowance_exhausted', detail: 'Daily allowance spent.' }));
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        const costs = status.shade.querySelectorAll('.cx-door').find((door) => door.textContent === 'Costs');
        const block = status.shade.querySelector('.cx-held');
        assert.deepEqual([costs.hidden, block.hidden], [false, true], 'new starts wait for the allowance: the Shade\'s own door');
        const held = { status: 'wake_paused', live_wake_task_id: 'w1', live_wake_held: true, position: 'Also on its own and in places',
            detail: 'Its own wake-up stopped at its allowance ($2.99).', live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99 } };
        const blockCosts = () => status.shade.querySelector('.cx-held-actions').children
            .find((node) => node.classList.contains('cx-held-costs')) || null;
        // A wake held by a limit Costs edits: the door is its block's, the Shade's own gives way; a limit raised elsewhere
        // (the work's own cap, a fence of its own work) or a Pause has none.
        for (const [cause, shown] of [['allowance', true], ['allowance_and_cap', true], ['launch_ceiling', true],
            ['total_budget', true], ['per_task_cap', false], ['per_task_fence', false], ['owner', false], ['sleep', false]]) {
            status.update(answer({ ...held, live_wake_hold: { cause, ceiling_usd: null } }));
            assert.deepEqual([costs.hidden, block.hidden, Boolean(blockCosts())], [true, false, shown], cause);
        }
        status.update(answer({ status: 'allowance_exhausted', detail: 'Daily allowance spent.' }, { bg_consciousness_enabled: false }));
        assert.deepEqual([costs.hidden, block.hidden], [true, true], 'Off is no allowance step and holds no block');
        status.update(answer(held));
        blockCosts().click();
        assert.deepEqual(tabs, [['costs', 'OUROBOROS_CONSCIOUSNESS_DAILY_USD']], 'the allowance\'s own row');
        assert.equal(status.isOpen(), false, 'the door closes the Shade');
        status.update(answer({ status: 'allowance_exhausted', detail: 'Daily allowance spent.' }));
        status.chip.click();
        costs.parentElement.listeners.get('click')[0]({ target: { closest: () => costs } });
        assert.deepEqual(tabs.at(-1), ['costs', '']);
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

// The held own wake as its own block (owner 27.11, «Блок с кнопками»): what the switch's header says, what holds the wake
// and what the owner can do about it are two objects.
const WAKE = 'e629aa8e';
const wakeWork = (controls) => ({ work_id: WAKE, room: 1, episode: { task_id: WAKE, live: true }, activity: 'paused',
    confirmed: true, mark: 'pause', controls });
const OFFERED = [{ action: 'resume', target: WAKE }, { action: 'stop', target: WAKE, scope: 'cascade' }];
const heldBy = (cause, controls = OFFERED, bg = {}) => answer({ status: 'wake_paused', live_wake_task_id: WAKE,
    live_wake_held: true, position: 'Also on its own and in places', detail: `Its own wake-up is held (${cause}).`,
    detail_note: 'What follows from it.', live_wake_hold: { cause, ceiling_usd: null, started_at: at(13, 20) }, ...bg },
{ works: controls === null ? [] : [wakeWork(controls)] });

test('a held own wake is its own block under the switch: its start, mark and word, the host\'s cause and next step', async () => {
    const env = installDom();
    try {
        const bar = document.createElement('div');
        const status = createConsciousnessStatus({ bar, ws: { send() {}, isConnected: () => true },
            read: async () => normalizeConsciousness({ recent_wakes: [] }) });
        status.update(heldBy('total_budget'));
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        const shade = status.shade;
        const body = shade.querySelector('.cx-body');
        const block = shade.querySelector('.cx-held');
        assert.equal(body.children.indexOf(block), body.children.indexOf(shade.querySelector('.cx-head')) + 1,
            'directly under the switch\'s header');
        assert.equal(block.getAttribute('aria-labelledby'), block.querySelector('.cx-held-name').id);
        assert.equal(block.querySelector('.cx-held-name').textContent, `Own time · ${clock(13, 20)}`, 'its start in the viewer\'s clock');
        const mark = block.querySelector('.cx-held-mark');
        assert.deepEqual([mark.dataset.shape, mark.dataset.hue, block.querySelector('.cx-held-word').textContent],
            ['dot', 'owner', 'Paused'], 'a spending limit is the owner\'s move');
        assert.deepEqual([block.querySelector('.cx-held-text').textContent, block.querySelector('.cx-held-note').textContent],
            ['Its own wake-up is held (total_budget).', 'What follows from it.']);
        // The header keeps the switch: its position, money and Turn off; the hold is said once, in the block.
        assert.equal(shade.querySelector('.cx-state').textContent, 'Also on its own and in places');
        assert.equal(shade.querySelector('.cx-state-note').hidden, true);
        assert.equal(shade.querySelector('.cx-toggle').textContent, 'Turn off');
        for (const [cause, shape, word] of [['owner', 'pause', 'Paused'], ['sleep', 'still', 'Waiting'],
            ['queued', 'still', 'Queued'], ['technical', 'ring', 'Paused'], ['', 'ring', 'State unknown']]) {
            status.update(heldBy(cause));
            assert.deepEqual([mark.dataset.shape, mark.dataset.hue, block.querySelector('.cx-held-word').textContent],
                [shape, 'ink', word], cause || 'unproven');
        }
        // A wake with no start recorded (only queued) is named alone; no held wake, no block, and the state is the
        // header's again.
        status.update(heldBy('queued', OFFERED, { live_wake_hold: { cause: 'queued', ceiling_usd: null } }));
        assert.equal(block.querySelector('.cx-held-name').textContent, 'Own time');
        status.update(answer({ position: 'Also on its own and in places' }));
        assert.deepEqual([block.hidden, shade.querySelector('.cx-state-note').textContent], [true, 'Sleeping until 14:20.']);
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('the held wake\'s block offers exactly its work\'s controls on the shared task controls, Costs leading for the total budget', async () => {
    const posts = [];
    const env = installDom(async (url, init = {}) => {
        if (init.method === 'POST') posts.push(String(url));
        return { ok: true, status: 200, json: async () => ({ ok: true }) };
    });
    try {
        const bar = document.createElement('div');
        let online = true;
        let refreshed = 0;
        const status = createConsciousnessStatus({ bar, ws: { send() {}, isConnected: () => online },
            refreshState: () => { refreshed += 1; }, read: async () => normalizeConsciousness({ recent_wakes: [] }) });
        const actions = () => status.shade.querySelector('.cx-held-actions').children.map((node) => node.classList.contains('cx-held-door')
            ? `door:${node.querySelector('[data-open-task]')?.dataset.openTask}` : node.textContent);
        const button = (label) => status.shade.querySelector('.cx-held-actions').children.find((node) => node.textContent === label);
        status.update(heldBy('total_budget'));
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        // The total budget holds it: raising that budget leads, and Resume stays pressable, neutral (the server refuses
        // honestly while nothing is left).
        assert.deepEqual(actions(), ['Costs', 'Resume', 'Stop now', `door:${WAKE}`]);
        assert.deepEqual([button('Costs').classList.contains('btn-primary'), button('Resume').classList.contains('btn-primary'),
            button('Resume').classList.contains('btn-default'), button('Resume').disabled], [true, false, true, false]);
        assert.equal(button('Stop now').dataset.taskControlDirect, '1', 'its one action after the shared confirmation');
        assert.equal(button('Costs').querySelector('.ui-door-sign')?.hasAttribute('data-out'), true,
            'from the Shade, Costs is another section: its sign is ↗, drawn after its word');
        // Held at its allowance: Resume is the one primary, Costs follows the controls.
        status.update(heldBy('allowance'));
        assert.deepEqual(actions(), ['Resume', 'Stop now', 'Costs', `door:${WAKE}`]);
        assert.deepEqual([button('Resume').classList.contains('btn-primary'), button('Costs').classList.contains('btn-primary')],
            [true, false]);
        // Only what the server offers: a Pause someone chose with a Stop alone, then nothing but the door, then no work at all.
        status.update(heldBy('owner', [OFFERED[1]]));
        assert.deepEqual(actions(), ['Stop now', `door:${WAKE}`]);
        status.update(heldBy('owner', []));
        assert.deepEqual(actions(), [`door:${WAKE}`]);
        status.update(heldBy('owner', null));
        assert.deepEqual(actions(), [`door:${WAKE}`], 'a work the answer does not project offers no control');
        // A passed deadline offers its exact Close, never Resume.
        const token = 'a'.repeat(64);
        status.update(heldBy('owner', [{ action: 'close', target: WAKE, close_expired: token }, OFFERED[1]]));
        assert.deepEqual(actions(), ['Close', 'Stop now', `door:${WAKE}`]);
        // A closed socket leaves every control in place, disabled; the door still leads to the card.
        online = false;
        status.update(heldBy('allowance', [...OFFERED, { action: 'close', target: WAKE, close_expired: token }]));
        assert.deepEqual(['Resume', 'Close', 'Stop now'].map((label) => button(label).disabled), [true, true, true]);
        online = true;
        status.update(heldBy('allowance'));
        assert.equal(button('Resume').disabled, false);
        // The press is the shared Resume: the work's own task, once, then the room's state is read again.
        await button('Resume').listeners.get('click')[0]({ target: button('Resume'), stopPropagation() {} });
        assert.deepEqual(posts, [`/api/tasks/${WAKE}/resume`]);
        assert.ok(refreshed >= 1, 'the settling read');
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('own wakes are doors to their cards in Main, like the wakes in places to their sheets; the block\'s door too', async () => {
    const env = installDom();
    const events = [];
    globalThis.window.dispatchEvent = (event) => events.push([event.type, event.detail]);
    try {
        const bar = document.createElement('div');
        const status = createConsciousnessStatus({ bar, ws: { send() {}, isConnected: () => true },
            read: async () => normalizeConsciousness({ recent_wakes: [
                { task_id: 'own-1', chat_id: 1, summary: 'Read the notes', started_at: at(13, 5), phase: 'done', ended_at: at(13, 6) },
                { task_id: 'own-2', summary: 'An older row without its room', started_at: at(12, 5), phase: 'done', ended_at: at(12, 6) },
            ] }) });
        status.update(heldBy('owner'));
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        const own = status.shade.querySelector('[data-wakes="own"]');
        const doors = own.querySelectorAll('.cx-wake-door');
        assert.equal(doors.length, 1, 'a row whose room is unknown stays words');
        assert.equal(doors[0].getAttribute('aria-label'), `Open in Main: ${clock(13, 5)} · Read the notes · Done`);
        doors[0].click();
        const raised = ([type, { opener, ...task }]) => [type, task, opener];
        assert.deepEqual(raised(events[0]).slice(0, 2), ['ouro:open-task', { task_id: 'own-1', chat_id: 1 }]);
        assert.deepEqual([events.length, raised(events[0])[2] === doors[0]], [1, true], 'the pressed door goes along');
        assert.equal(status.isOpen(), false, 'the Shade gives way to Main');
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        const door = status.shade.querySelector('.cx-held-door');
        const link = door.querySelector('[data-open-task]');
        door.listeners.get('click')[0]({ target: { closest: () => link }, stopPropagation() {} });
        assert.deepEqual(raised(events.at(-1)).slice(0, 2), ['ouro:open-task', { task_id: WAKE, chat_id: 1 }]);
        assert.equal(raised(events.at(-1))[2] === link, true);
        assert.equal(status.isOpen(), false);
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('a wake in a place is a door to that place\'s sheet, read at the press; a failed read keeps it, a place gone disables it', async () => {
    // Owner 06.11: pausing one Slack took four presses in another section; the Shade's row is one press from its sheet.
    const env = installDom();
    let status;
    try {
        const bar = document.createElement('div');
        const opened = [];
        let places = [{ id: 'slack-1', label: 'Slack · Acme' }];
        let fail = false;
        status = createConsciousnessStatus({ bar,
            read: async () => normalizeConsciousness({ recent_wakes: [
                { cause: 'focus', place_id: 'slack-1', place_label: 'Slack · Acme', summary: 'Answered Ann',
                    started_at: at(13, 5), phase: 'done', ended_at: at(13, 6) },
                { cause: 'focus', place_label: 'Mail', summary: 'Read the inbox', started_at: at(12, 0), phase: 'done', ended_at: at(12, 1) },
                { cause: 'own', place_id: 'slack-1', summary: 'Own time', started_at: at(11, 0), phase: 'done', ended_at: at(11, 1) },
            ] }),
            readPlacesFn: async () => { if (fail) throw new Error('offline'); return { places }; },
            openSheet: (place, { returnFocus }) => opened.push([place.id, returnFocus === status.chip]),
        });
        status.update(answer());
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        let doors = status.shade.querySelectorAll('.cx-wake-door');
        assert.equal(doors.length, 1, 'only a place wake that names its place is a door; an own wake never is');
        assert.equal(doors[0].getAttribute('aria-label'), `Open Slack · Acme: ${clock(13, 5)} · Answered Ann · Done`);
        assert.deepEqual(doors[0].children.map((cell) => cell.textContent), [clock(13, 5), 'Answered Ann', 'Done'], 'it keeps its words');

        fail = true;
        doors[0].click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(opened, []);
        assert.equal(status.isOpen(), true);
        assert.equal(status.shade.querySelector('.cx-wakes-coverage').textContent, 'Places could not be read: offline');
        assert.equal(doors[0].disabled, false, 'a failed read keeps the door for another try');

        fail = false;
        doors[0].click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(opened, [['slack-1', true]], 'the place as it stands now, focus returning to the chip');
        assert.equal(status.isOpen(), false, 'the Shade gives way to the sheet');

        places = [];
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        doors = status.shade.querySelectorAll('.cx-wake-door');
        doors[0].focus();
        doors[0].click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(opened, [['slack-1', true]]);
        assert.equal(doors[0].disabled, true, 'a place gone since is no door');
        assert.equal(document.activeElement, status.shade.querySelector('.cx-wakes-coverage'), 'its focus moves to the line saying why');
        assert.equal(status.shade.querySelector('.cx-wakes-coverage').textContent, 'This place is disconnected.');
    } finally {
        status?.destroy();
        restoreDom(env.prior);
    }
});

test('Shade keeps three own wakes and three place wakes, with independent empty sentences on the next opening', async () => {
    const env = installDom();
    let status;
    try {
        const bar = document.createElement('div');
        let wakes = ['focus', 'own'].flatMap((cause) => Array.from({ length: 4 }, (_, n) => ({
            cause, summary: `${cause}-${n}`, started_at: at(13, n), phase: 'done',
        })));
        let coverage = 'wakes that reached a model call in the last 48 h';
        status = createConsciousnessStatus({ bar, read: async () => normalizeConsciousness({
            recent_wakes: wakes, recent_wakes_coverage: coverage }) });
        status.update(answer());
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(status.shade.querySelectorAll('.cx-wakes-title').map((node) => node.textContent),
            ['Its own wakes', 'Wakes in places']);
        const lists = status.shade.querySelectorAll('.cx-wakes');
        assert.deepEqual(lists.map((list) => list.getAttribute('aria-label')), ['Its own wakes', 'Wakes in places']);
        assert.deepEqual(lists.map((list) => list.querySelectorAll('.cx-wake-text').map((node) => node.textContent)),
            [['own-0', 'own-1', 'own-2'], ['focus-0', 'focus-1', 'focus-2']]);
        const note = status.shade.querySelector('.cx-wakes-coverage');
        assert.equal(note.textContent, coverage);
        assert.deepEqual(status.shade.querySelectorAll('.cx-wakes-coverage').map((node) => node.textContent), [coverage]);
        assert.ok(note.parentElement.children.indexOf(note) < note.parentElement.children.indexOf(lists[0]));
        status.chip.click();
        wakes = null;
        coverage = 'Recent wakes could not be read: dialogue store busy.';
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(status.shade.querySelectorAll('.cx-wakes-coverage').map((node) => node.textContent), [coverage]);
        assert.ok(status.shade.querySelectorAll('.cx-wakes-note').every((node) => node.hidden));
        assert.ok(status.shade.querySelector('.cx-wakes-coverage').hasAttribute('data-i18n-authored'));  // the host's words
        status.chip.click();
        coverage = '';
        status.chip.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        const fallback = status.shade.querySelector('.cx-wakes-coverage');
        assert.equal(fallback.textContent, 'Recent wakes could not be read.');
        assert.equal(fallback.hasAttribute('data-i18n-authored'), true);  // every coverage state is said by its producer
        coverage = 'wakes that reached a model call in the last 48 h';
        for (const cause of ['focus', 'own', 'none']) {
            status.chip.click();
            wakes = cause === 'none' ? [] : [{ cause, summary: cause, phase: 'running' }];
            status.chip.click();
            await new Promise((resolve) => setTimeout(resolve, 0));
            assert.equal(note.textContent, coverage, 'a readable response clears the failure');
            const notes = status.shade.querySelectorAll('.cx-wakes-note');
            assert.equal(notes[0].hidden, cause === 'own');
            assert.equal(notes[1].hidden, cause === 'focus');
            if (cause !== 'own') assert.equal(notes[0].textContent, 'No own wakes with a recorded model call in the last 48 h.');
            if (cause !== 'focus') assert.equal(notes[1].textContent, 'No wakes in places in the last 48 h.');
        }
    } finally {
        status?.destroy();
        restoreDom(env.prior);
    }
});

test('keyboard opening skips a disabled or hidden toggle and lands on Dashboard', () => {
    const env = installDom();
    let status = null;
    try {
        const doc = globalThis.document;
        const bar = doc.createElement('div');
        env.mount.appendChild(bar);
        let online = true;
        status = createConsciousnessStatus({
            bar,
            ws: { send() {}, isConnected: () => online },
            read: async () => normalizeConsciousness({ recent_wakes: [] }),
        });
        status.update(answer());
        assert.equal(status.chip.isConnected, true);

        // Offline: Turn off is disabled on open via paintShade(), so ArrowDown lands on Dashboard.
        online = false;
        status.update(answer());
        for (const fn of status.chip.listeners.get('keydown') || []) fn({ target: status.chip, key: 'ArrowDown', preventDefault() {} });
        assert.equal(status.isOpen(), true);
        assert.equal(status.shade.querySelector('.cx-toggle').disabled, true);
        assert.equal(doc.activeElement, status.shade.querySelector('.cx-door'), 'offline keyboard open skips disabled toggle');
        status.close();

        // Unknown enabled state: toggle is hidden, so Enter/Space (detail === 0) lands on Dashboard.
        online = true;
        status.update({ bg_consciousness_enabled: null, bg_consciousness_state: {} });
        for (const fn of status.chip.listeners.get('click') || []) fn({ target: status.chip, detail: 0 });
        assert.equal(status.isOpen(), true);
        assert.equal(status.shade.querySelector('.cx-toggle').hidden, true);
        assert.equal(doc.activeElement, status.shade.querySelector('.cx-door'), 'unknown-state keyboard open skips hidden toggle');

        // Already-on consciousness with remaining Panic-stopped tasks exposes Allow Panic resume beside Turn off.
        status.close();
        status.update(answer({ panic_choice_available: true }));
        status.chip.click();
        const panicBtn = status.shade.querySelector('.cx-panic-choice');
        assert.equal(panicBtn.hidden, false);
        assert.equal(panicBtn.textContent, 'Allow Panic resume');
        status.update(answer());
        assert.equal(panicBtn.hidden, true);
    } finally {
        status?.destroy();
        restoreDom(env.prior);
    }
});

// ---- fix round 1: authority, expiry, the client's lines, presses and focus

const openHeld = async (bg, { ws, fetchImpl, refreshState, read, confirmStop, windowEvents = false } = {}) => {
    const env = installDom(fetchImpl, { windowEvents });
    const bar = document.createElement('div');
    env.mount.appendChild(bar);
    const status = createConsciousnessStatus({ bar, ws: ws || { send() {}, isConnected: () => true }, confirmStop,
        refreshState: refreshState || (() => {}), read: read || (async () => normalizeConsciousness({ recent_wakes: [] })) });
    status.update(bg);
    status.chip.click();
    await new Promise((resolve) => setTimeout(resolve, 0));
    const block = status.shade.querySelector('.cx-held');
    const button = (label) => status.shade.querySelector('.cx-held-actions').children.find((node) => node.textContent === label);
    return { env, status, block, button };
};
// A press as a browser makes it: a disabled button dispatches no click; every listener of an enabled one runs in order.
const press = async (node) => {
    if (node.disabled) return;
    const evt = { target: node, stopPropagation() {}, preventDefault() {} };
    await Promise.all((node.listeners.get('click') || []).map((fn) => fn(evt)));
};

test('a failed or works-less state read leaves the last controls in place, disabled, and a press sends nothing', async () => {
    const posts = [];
    const { env, status, button } = await openHeld(heldBy('allowance'), { fetchImpl: async (url, init = {}) => {
        if (init.method === 'POST') posts.push(String(url));
        return { ok: true, status: 200, json: async () => ({ ok: true }) };
    } });
    try {
        assert.deepEqual([button('Resume').disabled, button('Stop now').disabled], [false, false]);
        // The room's failed read reaches the chip as a body without facts or works (chat.js): authority is withdrawn.
        status.update({ accounting: { available: false } });
        assert.deepEqual([Boolean(button('Resume')), button('Resume').disabled, button('Stop now').disabled], [true, true, true]);
        // Even a press the paint did not reach re-checks: the shared door asks the block's authority at the press.
        await button('Resume').listeners.get('click')[0]({ target: button('Resume'), stopPropagation() {} });
        assert.deepEqual(posts, [], 'no Resume on facts the newest read did not confirm');
        // A body with works alone renews them; one that no longer offers Resume removes it.
        status.update({ works: [wakeWork([OFFERED[1]])] });
        assert.deepEqual([Boolean(button('Resume')), button('Stop now').disabled], [false, false]);
        status.update(heldBy('allowance'));
        assert.equal(button('Resume').disabled, false);
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('a Stop now confirmed after the state read failed sends no stop; the confirmation keeps the Shade open', async () => {
    const posts = [];
    let answer = () => {};
    const asked = [];
    const { env, status, button } = await openHeld(heldBy('owner'), {
        confirmStop: (dialog) => { asked.push(dialog.title); return new Promise((resolve) => { answer = resolve; }); },
        fetchImpl: async (url, init = {}) => {
            if (init.method === 'POST') posts.push(String(url));
            return { ok: true, status: 200, json: async () => ({ ok: true }) };
        } });
    try {
        await press(button('Stop now'));
        assert.deepEqual(asked, ['Stop this work now?'], 'the shared confirmation asks first');
        // Focus moving into the modal and a press inside it are part of the Shade meanwhile (Cancel returns to Stop now).
        const inModal = { closest: (selector) => (selector.includes('aria-modal') ? {} : null) };
        for (const fn of status.shade.listeners.get('focusout') || []) fn({ relatedTarget: inModal });
        assert.equal(status.isOpen(), true, 'focus in its own confirmation does not close the Shade');
        status.update({ accounting: { available: false } });
        answer(true);
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(posts, [], 'the press re-checks authority after the confirmation');
        // With the read standing again, a confirmed Stop now reaches the work's own stop.
        status.update(heldBy('owner'));
        await press(button('Stop now'));
        answer(true);
        for (let turn = 0; turn < 4; turn += 1) await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(posts, [`/api/tasks/${WAKE}/cancel`]);
        // Elsewhere, focus leaving still closes it.
        for (const fn of status.shade.listeners.get('focusout') || []) fn({ relatedTarget: { closest: () => null } });
        assert.equal(status.isOpen(), false);
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('a passed deadline says the shared expired word and offers Close, without the continuation advice or Costs', async () => {
    const token = 'b'.repeat(64);
    const budget = { accounting: { available: true, limit_usd: 62700, remaining_known_usd: 0 } };
    const current = { ...heldBy('total_budget'), ...budget };
    const { env, status, block, button } = await openHeld(current);
    try {
        const said = () => [block.querySelector('.cx-held-word').textContent, block.querySelector('.cx-held-note').hidden,
            block.querySelector('.cx-held-advice').hidden, Boolean(button('Costs'))];
        assert.deepEqual(said(), ['Paused', false, false, true], 'a current pause keeps its advice and the Costs lead');
        status.update({ ...heldBy('total_budget', [{ action: 'close', target: WAKE, close_expired: token }, OFFERED[1]]), ...budget });
        assert.deepEqual(said(), ['Deadline expired', true, true, false]);
        assert.equal(block.querySelector('.cx-held-mark').dataset.hue, 'ink', 'nothing waits on the owner');
        assert.ok(button('Close') && !button('Resume'));
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('the block says Resume\'s estimated room at an allowance and whether the total budget has room now', async () => {
    const { env, status, block, button } = await openHeld(heldBy('allowance'));
    try {
        const advice = () => (block.querySelector('.cx-held-advice').hidden ? '' : block.querySelector('.cx-held-advice').textContent);
        for (const [hold, words] of [[{ resume_additional_usd: 7.6 }, 'Estimated room on Resume: $7.60'],
            [{ resume_additional_usd: 0 }, 'Estimated room on Resume: none'], [{}, '']]) {
            status.update(heldBy('allowance', OFFERED, { live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99, ...hold } }));
            assert.equal(advice(), words, JSON.stringify(hold));
        }
        // The total budget keeps its pause after a raise: the same body's budget decides the step and the lead.
        const byBudget = (accounting) => ({ ...heldBy('total_budget'), ...(accounting ? { accounting } : {}) });
        status.update(byBudget({ available: true, limit_usd: 62700, remaining_known_usd: 0 }));
        assert.equal(advice(), 'The total budget has nothing left now: raise it in Costs, then Resume.');
        assert.deepEqual([button('Costs').classList.contains('btn-primary'), button('Resume').classList.contains('btn-primary')], [true, false]);
        status.update(byBudget({ available: true, limit_usd: 62700, remaining_known_usd: 2379.5 }));
        assert.equal(advice(), 'The total budget has $2,379 left now: Resume continues it.');
        assert.deepEqual([button('Resume').classList.contains('btn-primary'), button('Costs').classList.contains('btn-primary')], [true, false]);
        assert.equal(status.shade.querySelector('.cx-held-actions').children[0], button('Resume'), 'Resume leads');
        status.update(byBudget(null));
        assert.equal(advice(), '', 'a body that does not say the budget claims neither');
        assert.equal(button('Costs').classList.contains('btn-primary'), true, 'the decided default: Costs leads');
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('the open Shade translates held-wake advice once and keeps the new words through a Resume press', async () => {
    const key = 'Estimated room on Resume: {additional} from the allowance, {available} available now because the total budget has less left';
    const english = 'Estimated room on Resume: $7.63 from the allowance, $3.21 available now because the total budget has less left';
    const translated = 'Оценка: из $7.63 сейчас доступно $3.21.';
    const input = heldBy('allowance', OFFERED, { live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99,
        started_at: at(13, 20), resume_additional_usd: 7.63, resume_available_usd: 3.21 } });
    const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
    const posts = [], seen = [];
    let reads = 0, refreshes = 0, release = () => {}, status;
    const reply = new Promise((resolve) => { release = resolve; });
    const env = installDom(async (url, init) => {
        posts.push([String(url), init?.method]);
        await reply;
        return { ok: true, status: 200, json: async () => ({ ok: true }) };
    }, { windowEvents: true });
    setMissTransport((payload) => { seen.push(...payload.items); return Promise.resolve(null); });
    const change = (revision, entries) => applyPayload({ language: 'ru', english: false, revision, entries });
    try {
        const bar = document.createElement('div');
        env.mount.append(bar);
        status = createConsciousnessStatus({ bar, ws: { send() {}, isConnected: () => true },
            refreshState: () => { refreshes += 1; },
            read: async () => { reads += 1; return normalizeConsciousness({ recent_wakes: [] }); } });
        status.update(input);
        status.chip.click();
        await tick();
        const shade = status.shade;
        const advice = shade.querySelector('.cx-held-advice');
        const actions = shade.querySelector('.cx-held-actions');
        const nodes = [...actions.children];
        const resume = nodes.find((node) => node.textContent === 'Resume');
        const stop = nodes.find((node) => node.textContent === 'Stop now');
        const taskDoor = () => shade.querySelector('.cx-held-door').querySelector('[data-open-task]');
        const door = taskDoor();
        assert.ok(door);
        // Let the real overlay walk this text as it would in the browser. The chat double omits attribute matching.
        modelChromeOverlay(document, [], [advice]);
        advice.closest = (selector) => selector.split(',').some((part) => /^\[data-i18n-[\w-]+\]$/.test(part)
            && advice.hasAttribute(part.slice(1, -1))) ? advice : advice.parentElement?.closest(selector);
        const overlay = createTranslator();
        const check = (words) => {
            overlay.applyTo(shade);
            assert.equal(shade.querySelector('.cx-held-advice'), advice);
            assert.equal(advice.textContent, words);
            assert.equal(shade.querySelector('.cx-held-actions'), actions);
            assert.deepEqual(actions.children.map((node, i) => node === nodes[i]), nodes.map(() => true));
            assert.equal(taskDoor(), door);
        };
        resume.focus();
        assert.equal(advice.textContent, english);

        change(1, {});
        status.update(input); // An ordinary state paint reports the missing English template.
        check(english);
        await flushMisses();
        assert.deepEqual(seen.filter(({ key }) => key.startsWith('Estimated room on Resume:')).map(({ key, context }) =>
            [key, context.params]), [[key, ['additional', 'available']]]);

        change(2, { [key]: { text: 'Оценка: из {additional} сейчас доступно {available}.' },
            [translated]: { text: 'Повторный перевод затёр суммы.' } });
        check(translated);
        assert.equal(document.activeElement, resume, 'a dictionary update keeps focus on Resume');
        const pressed = press(resume);
        await tick();
        assert.equal(stop.disabled, true);
        check(translated);
        release();
        await pressed;
        await tick();
        assert.equal(stop.disabled, false);
        check(translated);
        await flushMisses();
        resume.focus();
        change(3, { [english]: { text: 'Перевод старой строки без шаблона.' } });
        check(english);
        assert.equal(document.activeElement, resume, 'fallback keeps focus too');
        await flushMisses();
        assert.doesNotMatch(JSON.stringify(seen), /\$7\.63|\$3\.21|Оценка:|Повторный перевод/);
        assert.deepEqual(posts, [[`/api/tasks/${WAKE}/resume`, 'POST']]);
        assert.deepEqual([reads, refreshes], [1, 1], 'only opening the Shade and settling Resume read state');
    } finally {
        release();
        status?.destroy();
        applyPayload({ language: '', english: true, entries: {} });
        setMissTransport(() => Promise.resolve(null));
        restoreDom(env.prior);
    }
});

test('advice with no amount in it takes its pin scoped to .cx-held-advice, and a global generated translation arriving later does not replace it', async () => {
    const english = 'Estimated room on Resume: none';
    const { env, status, block } = await openHeld(heldBy('allowance', OFFERED,
        { live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99, resume_additional_usd: 0 } }), { windowEvents: true });
    setMissTransport(() => Promise.resolve(null));
    try {
        const advice = block.querySelector('.cx-held-advice');
        // The chat double's `closest` never matches a node by class, itself or an ancestor; this node answers as a browser's does.
        advice.closest = (selector) => (advice.matches(selector) ? advice : advice.parentElement?.closest?.(selector) ?? null);
        assert.equal(advice.textContent, english);
        const pin = { [`${english}${SCOPE_SEPARATOR}.cx-held-advice`]: { text: 'Оценка: нет', provenance: 'imported' } };
        applyPayload({ language: 'ru', english: false, revision: 1, entries: pin });
        assert.equal(advice.textContent, 'Оценка: нет', 'the pin of its own scope says it');
        applyPayload({ language: 'ru', english: false, revision: 2,
            entries: { ...pin, [english]: { text: 'Общая оценка: нет', provenance: 'generated' } } });
        assert.equal(advice.textContent, 'Оценка: нет', 'the global generated words do not outrank the scoped pin');
        assert.ok(block.querySelector('.cx-held-advice') === advice, 'the node stays');
        applyPayload({ language: '', english: true, entries: {} });
        assert.equal(advice.textContent, english);
    } finally {
        status.destroy();
        applyPayload({ language: '', english: true, entries: {} });
        restoreDom(env.prior);
    }
});

for (const expired of [false, true]) {
    const [label, code, german, french] = expired
        ? ['Close', 'task.control.close_expired', 'Schließen', 'Fermer']
        : ['Resume', 'task.control.resume', 'Fortsetzen', 'Reprendre'];
    test(`the open Shade keeps ${label} focused through German and French without reporting old translations`, async () => {
        const controls = expired ? [{ action: 'close', target: WAKE, close_expired: 'b'.repeat(64) }, OFFERED[1]] : OFFERED;
        const input = heldBy('owner', controls, { live_wake_hold: { cause: 'owner', ceiling_usd: null } });
        const { env, status, block, button } = await openHeld(input, { windowEvents: true });
        const sent = [];
        setMissTransport(({ items }) => { sent.push(...items.map(({ key }) => key)); return Promise.resolve(null); });
        try {
            const control = button(label), title = block.querySelector('.cx-held-name'), door = block.querySelector('[data-open-task]');
            const fields = [[control, `code:${code}`, german, french],
                [block.querySelector('.cx-held-word'), ...(expired
                    ? ['code:task.status.deadline_expired', 'Frist abgelaufen', 'Délai dépassé']
                    : ['code:task.phase.paused', 'Pausiert', 'En pause'])],
                [button('Stop now'), 'Stop now', 'Jetzt stoppen', 'Arrêter maintenant']];
            if (!expired) fields.push(
                [block.querySelector('.cx-held-text'), 'code:Its own wake-up is held (owner).', 'Der Wecklauf wartet.', 'Le réveil attend.'],
                [block.querySelector('.cx-held-note'), 'code:What follows from it.', 'Was daraus folgt.', 'Voici la suite.']);
            const textNodes = [title, door, ...fields.map(([node]) => node)];
            modelChromeOverlay(document, textNodes, textNodes);
            // Supply the selectors the mounted DOM double lacks; applyPayload runs the real overlay before the repaint.
            for (const node of textNodes) {
                const closest = node.closest.bind(node);
                node.closest = (selector) => selector.split(',').some((part) => {
                    const attr = /^\[(data-i18n-[\w-]+)\]$/.exec(part.trim());
                    return attr ? node.hasAttribute(attr[1]) : node.matches(part);
                }) ? node : closest(selector);
            }
            const change = (language, index, extra, revision = index) => applyPayload({ language, english: false, revision, entries: {
                ...Object.fromEntries(fields.map((field) => [field[1], { text: field[index] }])), ...extra,
            } });
            const imported = (text) => ({ text, provenance: 'imported' });
            // Text keys spell what is shown: the door's keeps its arrow wherever the translator put it.
            const scoped = { 'Own time': imported('Temps personnel'), [`Own time${SCOPE_SEPARATOR}.cx-held-name`]: imported('Temps propre'),
                [`Open in Main ↗${SCOPE_SEPARATOR}.consciousness-inline-link`]: imported('↗ Ouvrir ici') };
            control.focus();
            assert.equal(title.textContent, 'Own time', 'no start clock was recorded');
            change('de', 2, { 'Own time': imported('Eigenzeit') });
            await flushMisses();
            const firstTitle = title.textContent;
            assert.deepEqual(fields.map(([node]) => node.textContent), fields.map((field) => field[2]));
            assert.equal(button(german), control);
            assert.equal(document.activeElement, control);

            change('fr', 3, scoped);
            await flushMisses();
            assert.deepEqual(sent.filter((key) => [...fields.flatMap((field) => field.slice(2)), 'Eigenzeit', 'Temps propre']
                .includes(key.split(SCOPE_SEPARATOR)[0])), [], 'rendered words never become translation requests');
            assert.deepEqual(fields.map(([node]) => node.textContent), fields.map((field) => field[3]));
            assert.equal(button(french), control);
            assert.equal(document.activeElement, control);
            assert.equal(block.querySelector('.cx-held-name'), title);
            assert.deepEqual([firstTitle, title.textContent, door.textContent], ['Eigenzeit', 'Temps propre', '↗ Ouvrir ici']);

            // A later revision of the same language adds generated code words: the imported scoped words stay.
            const generated = (text, source) => ({ text, source, provenance: 'generated' });
            const codes = { 'code:task.title.own_time': generated('Mon temps', 'Own time'),
                'code:consciousness.open_main': generated('Ouvrir dans Main', 'Open in Main') };
            change('fr', 3, { ...scoped, ...codes }, 4);
            await flushMisses();
            assert.deepEqual([title.textContent, door.textContent], ['Temps propre', '↗ Ouvrir ici'], 'scope and pin outrank code words');
            assert.ok(block.querySelector('.cx-held-name') === title && block.querySelector('[data-open-task]') === door);
            assert.equal(document.activeElement, control);
            change('fr', 3, codes, 5);  // without the imports the code words apply, the door's with its arrow
            assert.deepEqual([title.textContent, door.textContent], ['Mon temps', 'Ouvrir dans Main ↗']);
        } finally {
            status.destroy();
            applyPayload({ language: '', english: true, entries: {} });
            setMissTransport(() => Promise.resolve(null));
            restoreDom(env.prior);
        }
    });
}

test('Costs and Stop taken out of the block during an English switch say English when they return', async () => {
    const { env, status, block } = await openHeld(heldBy('allowance'), { windowEvents: true });
    setMissTransport(() => Promise.resolve(null));
    try {
        const actions = block.querySelector('.cx-held-actions');
        const controls = ['cx-held-costs', 'cx-held-stop'].map((name) => actions.children.find((node) => node.classList.contains(name)));
        modelChromeOverlay(document, controls, controls);
        const said = () => controls.map((node) => node.textContent);
        applyPayload({ language: 'de', english: false, entries: { Costs: { text: 'Kosten' }, 'Stop now': { text: 'Anhalten' } } });
        assert.deepEqual(said(), ['Kosten', 'Anhalten']);
        status.update(heldBy('owner', []));
        assert.deepEqual(controls.map((node) => actions.contains(node)), [false, false]);
        applyPayload({ language: '', english: true, entries: {} });
        assert.deepEqual(said(), ['Kosten', 'Anhalten'], 'the switch restores only the document');
        status.update(heldBy('allowance'));
        assert.deepEqual([...controls.map((node) => actions.contains(node)), ...said()], [true, true, 'Costs', 'Stop now']);
    } finally {
        status.destroy();
        applyPayload({ language: '', english: true, entries: {} });
        restoreDom(env.prior);
    }
});

test('a press of one control disables its siblings until it settles; a press elsewhere is re-checked, not seen', async () => {
    let release = () => {};
    const { env, status, button } = await openHeld(heldBy('allowance'), { fetchImpl: async (url, init = {}) => {
        if (init.method === 'POST') await new Promise((resolve) => { release = resolve; });
        return { ok: true, status: 200, json: async () => ({ ok: true }) };
    } });
    try {
        const pressed = press(button('Resume'));
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual([button('Resume').disabled, button('Stop now').disabled], [true, true], 'while the Resume is out');
        release();
        await pressed;
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(button('Stop now').disabled, false, 'its settling read let the siblings go');
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('a keyboard open of the Shade lands on the held wake\'s first enabled control, before Turn off', async () => {
    const env = installDom();
    try {
        const bar = document.createElement('div');
        env.mount.appendChild(bar);
        const status = createConsciousnessStatus({ bar, ws: { send() {}, isConnected: () => true },
            read: async () => normalizeConsciousness({ recent_wakes: [] }) });
        status.update(heldBy('allowance'));
        for (const fn of status.chip.listeners.get('keydown') || []) fn({ target: status.chip, key: 'ArrowDown', preventDefault() {} });
        assert.equal(document.activeElement?.textContent, 'Resume');
        status.close();
        status.update(answer());
        for (const fn of status.chip.listeners.get('keydown') || []) fn({ target: status.chip, key: 'ArrowDown', preventDefault() {} });
        assert.equal(document.activeElement, status.shade.querySelector('.cx-toggle'), 'no block: the switch, as before');
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('an own wake written in an owner chat no Project holds is a door too: Main shows its card', () => {
    const rows = (chat, projects) => wakeRows(normalizeConsciousness({ recent_wakes: [
        { task_id: 'own-7', chat_id: chat, summary: 'Read notes', started_at: at(13, 5), phase: 'done', ended_at: at(13, 6) },
    ] }).recentWakes, projects)[0];
    assert.equal(rows(1, null).taskId, 'own-7');
    assert.equal(rows(7, [3, 4]).taskId, 'own-7', 'a bound owner chat, not a Project room');
    assert.equal(rows(7, [7]).taskId, undefined, 'a Project room keeps its own card');
    assert.equal(rows(7, null).taskId, undefined, 'unknown Projects: no door claimed');
});

// ---- fix round 2

test('a room header\'s Shade follows the page\'s state clock: a failed read or a retire withdraws its controls', async () => {
    const posts = [];
    const env = installDom(async (url, init = {}) => {
        if (init.method === 'POST') posts.push(String(url));
        return { ok: true, status: 200, json: async () => ({ ok: true, recent_wakes: [] }) };
    });
    try {
        const bar = document.createElement('div');
        env.mount.appendChild(bar);
        // A Project panel's bar as app.js wires it: applied bodies through the sequencer's callback, the rest by following.
        let header = null;
        const snapshots = createStateSnapshotSequencer((data) => header?.update(data));
        header = createRoomHeader({ bar, ws: { send() {}, isConnected: () => true } });
        header.followState(snapshots);
        const apply = async (body) => snapshots.apply(await snapshots.gate(), body);
        const button = (label) => bar.querySelector('.cx-held-actions')?.children.find((node) => node.textContent === label);
        await apply(heldBy('allowance'));
        bar.querySelector('.cx-chip').click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual([button('Resume').disabled, button('Stop now').disabled], [false, false]);
        // A failed read: the last controls stay, disabled, and a press sends nothing.
        snapshots.fail(await snapshots.gate());
        assert.deepEqual([Boolean(button('Resume')), button('Resume').disabled, button('Stop now').disabled], [true, true, true]);
        await button('Resume').listeners.get('click')[0]({ target: button('Resume'), stopPropagation() {} });
        assert.deepEqual(posts, [], 'no Resume on a read that failed');
        await apply(heldBy('allowance'));
        assert.equal(button('Resume').disabled, false, 'the next applied body stands again');
        // A retired body (a socket change, a confirmed change elsewhere) withdraws them the same way.
        snapshots.retire();
        assert.deepEqual([button('Resume').disabled, button('Stop now').disabled], [true, true]);
        // A replacement that no longer offers Resume removes it.
        await apply(heldBy('allowance', [OFFERED[1]]));
        assert.deepEqual([Boolean(button('Resume')), button('Stop now').disabled], [false, false]);
        header.destroy();
        snapshots.fail(await snapshots.gate());  // a destroyed header follows nothing
    } finally {
        restoreDom(env.prior);
    }
});

test('a passed deadline keeps no detail that promises the wake goes on; a live one keeps the host\'s words', async () => {
    const token = 'c'.repeat(64);
    const SLEEPS = 'Its own wake-up sleeps until what it waits for happens, then goes on by itself; its card shows what.';
    const sleeping = (controls) => heldBy('sleep', controls, { detail: SLEEPS });
    const { env, status, block, button } = await openHeld(sleeping(OFFERED));
    try {
        const text = block.querySelector('.cx-held-text');
        assert.deepEqual([text.hidden, text.textContent, block.querySelector('.cx-held-word').textContent], [false, SLEEPS, 'Waiting']);
        status.update(sleeping([{ action: 'close', target: WAKE, close_expired: token }, OFFERED[1]]));
        assert.deepEqual([text.hidden, block.querySelector('.cx-held-word').textContent, Boolean(button('Close'))],
            [true, 'Deadline expired', true], 'beside Close, no "goes on by itself"');
        status.update(sleeping(OFFERED));
        assert.deepEqual([text.hidden, text.textContent], [false, SLEEPS]);
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('after Close settles, a Stop its reconciling read still offers is pressable again once the shared lease is let go', async () => {
    const token = 'd'.repeat(64);
    const posts = [];
    let status = null;
    const opened = await openHeld(heldBy('owner', [{ action: 'close', target: WAKE, close_expired: token }, OFFERED[1]]), {
        fetchImpl: async (url, init = {}) => {
            if (init.method === 'POST') posts.push(String(url));
            return { ok: true, status: 200, json: async () => ({ ok: true }) };
        },
        // The reconciling read: the close is still being checked, so the work still offers Stop now.
        refreshState: async () => { status.update(heldBy('owner', [OFFERED[1]])); } });
    status = opened.status;
    const { env, button } = opened;
    try {
        assert.deepEqual([button('Close').disabled, button('Stop now').disabled], [false, false]);
        await press(button('Close'));
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(posts.length, 1, 'the close was sent');
        assert.deepEqual([Boolean(button('Close')), button('Stop now').disabled], [false, false],
            'Stop now is not left disabled by the lease Close held while it settled');
        status.destroy();
    } finally {
        restoreDom(env.prior);
    }
});

test('one mechanism says the Shade\'s coverage line: a real reading or failure and a place\'s notice are said again from what was kept, a place\'s reason is never a key; rows keep their nodes and focus', async () => {
    const env = installDom();
    const listeners = new Map();
    window.addEventListener = (type, fn) => { listeners.set(type, fn); };
    const language = () => listeners.get('ouro:language-changed')?.();
    const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
    const seen = [];
    setMissTransport((payload) => { seen.push(...payload.items); return Promise.resolve(null); });
    const wakes = normalizeConsciousness({ recent_wakes: [
        { cause: 'own', task_id: 'own-1', chat_id: 5, started_at: at(14, 0), phase: 'done', ended_at: at(14, 1) },
        { cause: 'own', summary: 'Own time', started_at: at(13, 0), phase: 'done', ended_at: at(13, 1) },
        { cause: 'focus', place_id: 'p1', started_at: at(12, 0), phase: 'done', ended_at: at(12, 1) }] });
    let status, reads = 0, pending = null, placesFail = false, placeReads = 0;
    try {
        const bar = document.createElement('div');
        status = createConsciousnessStatus({ bar,
            read: () => { reads += 1; return pending || Promise.resolve(wakes); },
            readPlacesFn: async () => { placeReads += 1; if (placesFail) throw new Error('offline'); return { places: [] }; } });
        const note = () => status.shade.querySelector('.cx-wakes-coverage');
        status.update(answer({}, { project_chat_ids: [] }));
        let fail;
        pending = new Promise((_, reject) => { fail = reject; });
        status.chip.click();
        assert.equal(note().textContent, 'Reading recent wakes…');
        applyPayload({ language: 'ru', english: false, entries: { 'Reading recent wakes…': { text: 'Читаю пробуждения…' },
            'Recent wakes could not be read.': { text: 'Пробуждения не прочитаны.' } } });
        language();
        assert.equal(note().textContent, 'Читаю пробуждения…', 'a real reading is said again');
        fail(new Error('down'));
        await tick();
        assert.equal(note().textContent, 'Пробуждения не прочитаны.');
        applyPayload({ language: 'en', english: true, entries: {} });
        language();
        assert.equal(note().textContent, 'Recent wakes could not be read.', 'and back, from the kept failure');
        status.chip.click();
        pending = null;
        status.chip.click();
        await tick();
        const texts = () => status.shade.querySelectorAll('.cx-wake-text').map((node) => node.textContent);
        const nodes = status.shade.querySelectorAll('.cx-wake-text');
        const own = status.shade.querySelector('.cx-wake-door');
        own.focus();
        status.update(answer({}, { project_chat_ids: [5] }));  // a newer answer files chat 5 under a Project
        applyPayload({ language: 'ru', english: false, entries: {
            'code:task.title.own_time': { text: 'Своё время' }, 'code:consciousness.wake.place': { text: 'Место' },
            'code:consciousness.own_wakes': { text: 'Свои пробуждения' },
            'Open in Main: {facts}': { text: 'Открыть в Main: {facts}' } } });
        language();
        assert.deepEqual(texts(), ['Своё время', 'Own time', 'Место'], 'the host\'s own line keeps its words');
        assert.equal(own.getAttribute('aria-label'), `Открыть в Main: ${clock(14, 0)} · Своё время · Done`);
        assert.equal(status.shade.querySelector('.cx-wakes-title').textContent, 'Свои пробуждения');
        assert.ok(status.shade.querySelectorAll('.cx-wake-text').every((node, i) => node === nodes[i]));
        assert.ok(status.shade.querySelector('.cx-wake-door') === own);
        assert.ok(document.activeElement === own);
        placesFail = true;
        status.shade.querySelectorAll('.cx-wake-door')[1].click();
        await tick();
        assert.equal(note().textContent, 'Places could not be read: offline');
        createTranslator().applyTo(status.shade);
        await flushMisses();
        assert.ok(seen.some((item) => item.key === 'Places could not be read: {reason}'), 'its words are asked by their template');
        assert.doesNotMatch(JSON.stringify(seen), /offline/, 'the reason is never a key');
        applyPayload({ language: 'de', english: false, entries: { 'Places could not be read: {reason}': { text: 'Orte nicht gelesen: {reason}' } } });
        language();
        assert.equal(note().textContent, 'Orte nicht gelesen: offline', 'said again from the kept words and value, never Reading…');
        assert.deepEqual([reads, placeReads], [2, 1], 'a language change requests neither source');
        placesFail = false;
        const transfer = [];
        const focus = note().focus.bind(note());
        note().focus = (...args) => { transfer.push([note().hidden, note().textContent]); focus(...args); };
        const placeDoor = status.shade.querySelectorAll('.cx-wake-door')[1];
        placeDoor.focus();
        placeDoor.click();
        await tick();
        applyPayload({ language: 'ru', english: false, entries: { 'code:places.disconnected': { text: 'Место отключено.' } } });
        language();
        assert.equal(note().textContent, 'Место отключено.');
        assert.ok(document.activeElement === note());
        assert.deepEqual(transfer, [[false, 'This place is disconnected.']], 'render and unhide before focus');
        assert.ok(placeDoor.disabled);
        assert.deepEqual([reads, placeReads], [2, 2]);
        let release;
        pending = new Promise(resolve => { release = resolve; });
        status.chip.click();
        status.chip.click();
        assert.equal(note().textContent, 'Reading recent wakes…', 'the old place notice ends when a new read starts');
        release(wakes);
        await tick();
        assert.equal(note().hidden, true, 'a new portion of real coverage takes the line back');
        assert.equal(reads, 3);
    } finally {
        setMissTransport(() => Promise.resolve(null));
        status?.destroy();
        applyPayload({ language: '', english: true, entries: {} });
        restoreDom(env.prior);
    }
});
