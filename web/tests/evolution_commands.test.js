import assert from 'node:assert/strict';
import test from 'node:test';
import { installDomDouble } from './dom_double.js';
import { createStateSnapshotSequencer } from '../modules/chat_activity.js';
import { campaignView, initEvolution } from '../modules/evolution.js';
import { WS } from '../modules/ws.js';
import { overlayPage } from './helpers/overlay_page.js';

const flush = async () => { for (let i = 0; i < 8; i++) await new Promise(setImmediate); };
const NO_HISTORY = { versions: [], saved_at: '', refresh: { state: 'idle' }, install: {} };

function mountEvolution(env, state = { activePage: 'dashboard', dashboardActiveSubtab: 'evolution' }, dialog = undefined) {
    const mount = env.doc.createElement('div');
    env.doc.body.append(mount);
    const ws = new WS('ws://unused');
    return { ws, dispose: initEvolution({ ws, mount, state, dialog }).dispose };
}

test('Stop stays disabled while its command is in flight, a refused send is said, and light mode keeps Start off', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // the toast's own dismissal timer
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    const commands = [];
    let answer;
    globalThis.fetch = async (url, init) => {
        if (String(url) === '/api/command') {
            commands.push(JSON.parse(init.body).cmd);
            return new Promise((resolve) => { answer = resolve; });
        }
        return Response.json(String(url).includes('evolution-data') ? NO_HISTORY
            : { runtime_mode: 'light', evolution_state: { status: 'state_unknown', enabled: null } });
    };
    let dispose;
    try {
        const mounted = mountEvolution(env);
        dispose = mounted.dispose;
        mounted.ws.emit('open');
        await flush();
        const start = env.doc.getElementById('evo-start');
        const pause = env.doc.getElementById('evo-stop');
        assert.equal(start.disabled, true, 'light mode blocks a campaign start');
        assert.equal(pause.disabled, false);
        assert.deepEqual([start.hidden, pause.hidden], [false, false], 'an unknown control offers both commands');
        assert.match(env.doc.getElementById('evo-campaign-chip').textContent, /^Unknown$/);

        pause.focus();
        pause.click();
        await flush();
        assert.deepEqual([pause.disabled, start.disabled], [true, true], 'both controls wait for the gateway');
        pause.dispatchEvent(new Event('click'));
        await flush();
        assert.deepEqual(commands, ['/evolve off'], 'a second press while in flight sends nothing');

        env.doc.activeElement = env.doc.body;  // what a browser does when the pressed button is disabled
        answer(Response.json({ error: 'Complete provider setup before sending this command.' }, { status: 409 }));
        await flush();
        assert.equal(pause.disabled, false);
        assert.equal(start.disabled, true, 'light mode still blocks Start after the command settles');
        assert.equal(env.doc.activeElement, pause, 'the pressed control gets keyboard focus back');
        const [toast] = env.doc.getElementById('toast-stack').children;
        assert.equal(toast.textContent, 'Could not send /evolve off: Complete provider setup before sending this command.');
        assert.equal(toast.getAttribute('role'), 'alert');
    } finally {
        dispose?.();
        globalThis.fetch = savedFetch;
        env.restore();
    }
});

test('the campaign offers the commands its state allows: Start when off, Stop and a new objective while one is on', async () => {
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    let runtime = { runtime_mode: 'advanced', evolution_state: { status: 'disabled', enabled: false, detail: 'Evolution mode is off.' } };
    globalThis.fetch = async (url) => Response.json(String(url).includes('evolution-data') ? NO_HISTORY : runtime);
    let dispose;
    try {
        const mounted = mountEvolution(env);
        dispose = mounted.dispose;
        mounted.ws.emit('open');
        await flush();
        const start = env.doc.getElementById('evo-start');
        const pause = env.doc.getElementById('evo-stop');
        // Stop keeps its place while there is nothing to stop: present and inactive, so no state change moves a neighbour.
        assert.deepEqual([start.hidden, start.disabled, pause.hidden, pause.disabled], [false, false, false, true]);
        assert.equal(env.doc.getElementById('evo-campaign-note').textContent, 'Improvement cycles run only during a campaign.');
        assert.equal(env.doc.getElementById('evo-campaign-chip').textContent, 'Off');

        runtime = { runtime_mode: 'advanced', evolution_state: { status: 'running', enabled: true, detail: 'Evolution task is running now.',
            cycle: 3, budget_remaining_usd: 12.5, campaign: { objective: 'Make the history tab fast', cycles_done: 2 } } };
        mounted.ws.emit('open');
        await flush();
        assert.deepEqual([start.hidden, start.textContent, start.disabled, pause.hidden, pause.disabled], [false, 'New objective…', false, false, false],
            'the same command gives a running campaign a new objective in place');
        const chip = env.doc.getElementById('evo-campaign-chip');
        assert.deepEqual([chip.textContent, chip.getAttribute('data-tone')], ['Running', 'ok']);
        assert.equal(env.doc.getElementById('evo-campaign-note').textContent, 'Evolution task is running now.');
        const lines = env.doc.body.querySelectorAll('.evo-campaign-lines p').map((node) => node.textContent);
        assert.deepEqual(lines, ['Objective: Make the history tab fast', 'Cycle 3 · 2 attempts · Budget left $12.50']);
    } finally {
        dispose?.();
        globalThis.fetch = savedFetch;
        env.restore();
    }
});

test('a Start the runtime refused says Starting… only for its window, then the state again with Start offered', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: Date.parse('2026-11-06T12:00:00Z') });
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    const runtime = { runtime_mode: 'advanced', evolution_state: { status: 'disabled', enabled: false } };
    globalThis.fetch = async (url) => (String(url).includes('/api/command') ? Response.json({ ok: true })
        : Response.json(String(url).includes('evolution-data') ? NO_HISTORY : runtime));
    let dispose;
    try {
        const mount = env.doc.createElement('div');
        env.doc.body.append(mount);
        const ws = new WS('ws://unused');
        ({ dispose } = initEvolution({ ws, mount, state: { activePage: 'dashboard', dashboardActiveSubtab: 'evolution' },
            dialog: async () => ({ confirmed: true, value: '' }) }));
        ws.emit('open');
        await flush();
        const chip = env.doc.getElementById('evo-campaign-chip');
        const off = chip.textContent;
        env.doc.getElementById('evo-start').click();
        await flush();
        assert.equal(chip.textContent, 'Starting…', 'the queued Start is said while the runtime may still apply it');
        t.mock.timers.tick(9000);
        ws.emit('open');  // a read inside the window still says off: still the Start
        await flush();
        assert.equal(chip.textContent, 'Starting…');
        t.mock.timers.tick(1000);  // the window's own read: still off, so the runtime refused it
        await flush();
        assert.equal(chip.textContent, off, 'a refused Start never says Starting… for ever');
        assert.equal(env.doc.getElementById('evo-start').disabled, false, 'and Start is offered again');
    } finally {
        dispose?.();
        globalThis.fetch = savedFetch;
        env.restore();
    }
});

test('a Start the runtime has not applied yet says Starting… beside the Stop it may need; no button moves', async () => {
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    let runtime = { runtime_mode: 'advanced', evolution_state: { status: 'disabled', enabled: false },
        bg_consciousness_enabled: true, bg_consciousness_state: { status: 'due' } };
    const commands = [];
    globalThis.fetch = async (url, init) => {
        if (String(url).includes('/api/command')) { commands.push(JSON.parse(init.body).cmd); return Response.json({ ok: true }); }
        return Response.json(String(url).includes('evolution-data') ? NO_HISTORY : runtime);
    };
    const opened = [];
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'evolution' };
    let dispose;
    try {
        const mount = env.doc.createElement('div');
        env.doc.body.append(mount);
        const ws = new WS('ws://unused');
        ({ dispose } = initEvolution({ ws, mount, state, dialog: async () => ({ confirmed: true, value: '' }),
            openDashboardTab: (tab) => opened.push(`Dashboard › ${tab}`), openSettings: (path) => opened.push(`Settings › ${path}`) }));
        ws.emit('open');
        await flush();
        const ids = () => env.doc.getElementById('evo-review').parent.children.filter((node) => !node.hidden).map((node) => node.id);
        const chip = env.doc.getElementById('evo-campaign-chip');
        const pause = env.doc.getElementById('evo-stop');
        assert.deepEqual(ids(), ['evo-start', 'evo-stop', 'evo-review']);
        env.doc.getElementById('evo-start').click();
        await flush();
        assert.deepEqual(commands, ['/evolve on']);
        // The state still says off: the chip says the Start, never "Off" beside an offered Stop (U072).
        assert.deepEqual([chip.textContent, chip.getAttribute('data-tone'), pause.disabled], ['Starting…', 'neutral', false]);
        assert.equal(env.doc.getElementById('evo-start').disabled, false, 'a Start that never applies stays retryable');
        assert.deepEqual(ids(), ['evo-start', 'evo-stop', 'evo-review'], 'every button keeps its place');
        runtime = { ...runtime, evolution_state: { status: 'running', enabled: true } };
        ws.emit('open');
        await flush();
        assert.deepEqual([chip.textContent, pause.disabled], ['Running', false]);
        // Consciousness is one quiet pointer: a due wake is neutral, and a press opens its tab (U071).
        const mind = env.doc.getElementById('evo-consciousness');
        assert.deepEqual([mind.textContent, mind.getAttribute('data-tone')], ['Consciousness: due', 'neutral']);
        // Its door's sign is drawn after its words: the chevron, for the Consciousness page beside it in Dashboard.
        assert.deepEqual([mind.children.length, mind.children[0]?.className, mind.children[0]?.getAttribute('data-out')], [1, 'ui-door-sign', null]);
        mind.click();
        assert.deepEqual(opened.splice(0), ['Dashboard › consciousness']);
        // Evolution shown under Settings' list: the same press opens Consciousness there, the page beside it in Settings.
        Object.assign(state, { activePage: 'settings', settingsPath: 'evolution' });
        mind.click();
        assert.deepEqual(opened.splice(0), ['Settings › consciousness'], 'the door stays under the list the person is in');
    } finally {
        dispose?.();
        globalThis.fetch = savedFetch;
        env.restore();
    }
});

test('Start waits for a current state: off while loading or after a failed read, and a stale answer says its age', async () => {
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    let answerState;
    let mode = 'pending';
    globalThis.fetch = (url) => {
        if (String(url).includes('evolution-data')) return Promise.resolve(Response.json(NO_HISTORY));
        if (mode === 'pending') return new Promise((resolve) => { answerState = resolve; });
        if (mode === 'fail') return Promise.reject(new TypeError('Failed to fetch'));
        return Promise.resolve(Response.json({ runtime_mode: 'advanced', evolution_enabled: true, bg_consciousness_enabled: true,
            evolution_state: { status: 'running', enabled: true, detail: 'Evolution task is running now.' },
            bg_consciousness_state: { status: 'sleeping', spent_24h_usd: 1.25, daily_usd: 10, unknown_unmetered: 1, integrity_degraded: true } }));
    };
    let dispose;
    try {
        const mounted = mountEvolution(env);
        dispose = mounted.dispose;
        const start = () => env.doc.getElementById('evo-start');
        const pause = () => env.doc.getElementById('evo-stop');
        const freshness = () => env.doc.getElementById('evo-campaign-freshness');
        mounted.ws.emit('open');
        await flush();
        assert.equal(env.doc.getElementById('evo-campaign-note').textContent, 'Reading the runtime state…');
        assert.equal(start().disabled, true, 'no paid start before the state is known');

        mode = 'fail';
        answerState(Response.json({}, { status: 503 }));
        await flush();
        assert.match(env.doc.getElementById('evo-campaign-note').textContent, /could not be read/);
        assert.equal(start().disabled, true, 'an unread state keeps Start off');
        assert.equal(freshness().hidden, true, 'nothing older to date');

        mode = 'ok';
        mounted.ws.emit('open');
        await flush();
        assert.deepEqual([start().textContent, pause().hidden, pause().disabled], ['New objective…', false, false]);
        // Consciousness is one pointer to its tab; its allowance is that tab's fact, never repeated here (U071).
        assert.equal(env.doc.getElementById('evo-consciousness-allowance'), null);
        assert.equal(env.doc.getElementById('evo-consciousness').textContent, 'Consciousness: sleeping');
        assert.equal(freshness().hidden, true);

        mode = 'fail';
        mounted.ws.emit('open');
        await flush();
        assert.equal(env.doc.getElementById('evo-campaign-chip').textContent, 'Running', 'the last answer stays readable');
        assert.equal(freshness().hidden, false, 'and is marked as not current');
        assert.match(freshness().textContent, /^Couldn’t read the runtime state again; this is the answer from today at \d\d:\d\d\.$/);
        assert.equal(freshness().getAttribute('data-tone'), 'warn');
        assert.equal(start().disabled, true, 'Start stays off until a current answer');
        assert.equal(pause().disabled, false, 'stopping stays possible');

        mode = 'ok';
        mounted.ws.emit('open');
        await flush();
        assert.equal(freshness().hidden, true, 'a new answer clears the mark');
    } finally {
        dispose?.();
        globalThis.fetch = savedFetch;
        env.restore();
    }
});

test('the campaign follows every state answer of the page: a Stop the runtime applies late arrives with a later page read', async () => {
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    const running = { runtime_mode: 'advanced', evolution_state: { status: 'running', enabled: true, detail: 'Evolution task is running now.' } };
    let runtime = running;
    const commands = [];
    const fetchState = async (url, init) => {
        if (String(url).includes('evolution-data')) return Response.json(NO_HISTORY);
        if (String(url) === '/api/command') {
            commands.push(JSON.parse(init.body).cmd);
            return Response.json({ status: 'ok' });  // queued: the runtime applies it later
        }
        return Response.json(runtime);
    };
    globalThis.fetch = fetchState;
    // app.js: one sequencer for every /api/state read on the page, its answers handed to the open rooms and to Evolution.
    let evolution = null;
    const applied = [];
    const snapshots = createStateSnapshotSequencer((data) => { applied.push(data); evolution?.hydrateStateSnapshot(data); },
        undefined, () => evolution?.hydrateStateSnapshot(null));
    const pageRead = async () => {  // app.js's own periodic read (refreshProjectsNav(false))
        const request = await snapshots.gate(false);
        if (!request) return;
        try {
            const response = await fetch('/api/state');
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            snapshots.apply(request, await response.json());
        } catch {
            snapshots.fail(request);
        }
    };
    try {
        const mount = env.doc.createElement('div');
        env.doc.body.append(mount);
        const ws = new WS('ws://unused');
        evolution = initEvolution({ ws, mount, state: { activePage: 'dashboard', dashboardActiveSubtab: 'evolution' }, stateSnapshots: snapshots });
        ws.emit('open');
        await flush();
        const start = env.doc.getElementById('evo-start');
        const pause = env.doc.getElementById('evo-stop');
        const chip = env.doc.getElementById('evo-campaign-chip');
        assert.deepEqual([chip.textContent, start.textContent, pause.hidden], ['Running', 'New objective…', false]);
        assert.equal(applied.length, 1, 'its own read runs on the page’s clock, so every consumer of the page has it');

        pause.click();
        await flush();
        assert.deepEqual(commands, ['/evolve off']);
        assert.equal(applied.length, 2, 'the read after the command');
        assert.deepEqual([chip.textContent, start.textContent, pause.hidden, pause.disabled], ['Running', 'New objective…', false, false],
            'the runtime has only queued the Stop');

        runtime = { runtime_mode: 'advanced', evolution_state: { status: 'disabled', enabled: false } };
        await pageRead();
        await flush();
        assert.deepEqual([chip.textContent, start.textContent, start.disabled, pause.hidden, pause.disabled],
            ['Off', 'Start campaign…', false, false, true],
            'the page’s next read brings what the runtime applied, without a poll of Evolution’s own');

        globalThis.fetch = async () => { throw new TypeError('Failed to fetch'); };
        await pageRead();
        await flush();
        const freshness = env.doc.getElementById('evo-campaign-freshness');
        assert.equal(freshness.hidden, false, 'a failed page read marks the answer on screen as not current');
        assert.equal(start.disabled, true, 'and a paid Start waits for a current one');
        globalThis.fetch = fetchState;
        await pageRead();
        await flush();
        assert.deepEqual([freshness.hidden, start.disabled], [true, false]);
        evolution.dispose();
        runtime = running;
        await pageRead();
        await flush();
        assert.equal(chip.textContent, 'Off', 'a disposed page paints nothing');
    } finally {
        evolution?.dispose();
        globalThis.fetch = savedFetch;
        env.restore();
    }
});

test('an installed package shows the way to a source checkout where a checkout offers Start and Pause', async () => {
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    let runtime = { runtime_mode: 'advanced', evolution_state: { status: 'packaged_installation', enabled: false, detail: 'Run it from a source checkout.' } };
    globalThis.fetch = async (url) => Response.json(String(url).includes('evolution-data') ? NO_HISTORY : runtime);
    let dispose;
    try {
        const mounted = mountEvolution(env);
        dispose = mounted.dispose;
        mounted.ws.emit('open');
        await flush();
        const parts = ['evo-start', 'evo-stop', 'evo-review', 'evo-campaign-guide'].map((id) => env.doc.getElementById(id));
        const hidden = () => parts.map((node) => Boolean(node.hidden));
        const empty = () => env.doc.body.querySelector('.evo-story-body').innerHTML;
        assert.deepEqual(hidden(), [true, true, false, false], 'a review of the code needs no change to it');
        assert.equal(env.doc.getElementById('evo-campaign-note').textContent, runtime.evolution_state.detail);
        assert.match(parts[3].innerHTML, /README\.md#run-from-source"/);
        assert.match(empty(), /package/i, 'whichever of the two reads came first');
        runtime = { runtime_mode: 'advanced', evolution_state: { status: 'disabled', enabled: false } };
        mounted.ws.emit('open');
        await flush();
        assert.deepEqual(hidden(), [false, false, false, true]);
        assert.match(empty(), /repository/i);
        assert.doesNotMatch(empty(), /package/i);
    } finally {
        dispose?.();
        globalThis.fetch = savedFetch;
        env.restore();
    }
});

test('Run review… stands beside the campaign and opens the one reviewer picker; only a confirmed choice sends /review', async () => {
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    globalThis.fetch = async (url) => Response.json(String(url).startsWith('/api/settings')
        ? { OUROBOROS_SUBAGENTS: { items: [{ subagent_id: 'row-a', enabled: true }] } }
        : String(url).includes('evolution-data') ? NO_HISTORY
            : { runtime_mode: 'advanced', evolution_state: { status: 'disabled', enabled: false } });
    const asked = [];
    let answer = { confirmed: false };
    let dispose;
    try {
        const mounted = mountEvolution(env, undefined, async (options) => { asked.push(options); return answer; });
        dispose = mounted.dispose;
        const sent = [];
        mounted.ws.send = (frame) => { sent.push(frame); return { status: 'sent' }; };
        mounted.ws.emit('open');
        await flush();
        const review = env.doc.getElementById('evo-review');
        assert.deepEqual(review.parent.children.map((node) => node.id), ['evo-start', 'evo-stop', 'evo-review']);
        assert.equal(review.textContent, 'Run review…');
        review.click();
        await flush();
        assert.equal(asked[0].title, 'Deep self-review', 'the picker /review uses');
        assert.deepEqual(asked[0].choices.map((choice) => choice.value), ['', 'row-a'], 'the Main model, then the enabled rows');
        assert.deepEqual(sent, [], 'a cancelled picker sends nothing');
        answer = { confirmed: true, value: 'row-a' };
        review.click();
        await flush();
        assert.deepEqual(sent, [{ type: 'command', cmd: '/review row-a', ui_control: { name: 'deep_review' } }]);
    } finally {
        dispose?.();
        globalThis.fetch = savedFetch;
        env.restore();
    }
});

test('the campaign, the clock and an error reach the translator as templates; the owner\'s objective and an error\'s words never do', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });  // the toast's own dismissal timer
    const env = installDomDouble();
    const savedFetch = globalThis.fetch;
    const guidance = "Select the candidate with prepare_self_change(resume='quill-7f3a').";
    let runtime = { runtime_mode: 'advanced', bg_consciousness_enabled: true, bg_consciousness_state: { status: 'sleeping', next_wake_at: '2020-01-02T10:00:00Z' },
        evolution_state: { status: 'running', enabled: true, detail: 'Evolution task is running now.', cycle: 3, last_task_at: '2020-01-01T10:00:00Z',
            campaign: { objective: 'Settings', progress_notes: 'Quill is waiting · Settings', cycles_done: 2 } } };
    let dispose;
    globalThis.fetch = async (url) => {
        if (String(url) === '/api/command') return Response.json({ error: 'Quill refused it' }, { status: 409 });
        if (String(url).includes('evolution-data')) return Response.json({ versions: [], install: {}, refresh: { state: 'failed', error: 'Quill: git failed' } });
        return Response.json(runtime);
    };
    try {
        const page = overlayPage(t, { doc: env.doc, entries: { 'Objective: {text}': { text: 'Цель: {text}' } } });
        const mounted = mountEvolution(env);
        dispose = mounted.dispose;
        mounted.ws.emit('open');
        await flush();
        const lines = () => env.doc.body.querySelectorAll('.evo-campaign-lines p').map((node) => node.textContent);
        page.read(env.doc.body);
        assert.deepEqual(lines().slice(0, 2), ['Цель: Settings', 'Progress: Quill is waiting · Settings'], 'an objective may be called Settings');
        runtime = { ...runtime, bg_consciousness_state: { status: 'wake_paused' },
            evolution_state: { ...runtime.evolution_state, status: 'waiting_for_restart_verify', enabled: false, detail: guidance,
                campaign: { status: 'paused', pause_reason: 'restart_refused', pause_detail: '/Users/quill', active_transaction: { restart_guidance: guidance } } } };
        env.doc.getElementById('evo-stop').click();
        await flush();
        page.read(env.doc.body);
        assert.equal(env.doc.getElementById('evo-campaign-note').textContent, guidance);
        assert.deepEqual([lines()[0], env.doc.getElementById('evo-stop').disabled], ['Paused because its restart was refused: /Users/quill', false],
            'a campaign the program paused says why and can be closed at once');
        const asked = page.asked();
        assert.deepEqual(asked.filter((key) => /quill|Settings|\d+ Jan\b/i.test(key)), []);
        for (const words of ['Progress: {text}', 'Paused because its restart was refused: {detail}', 'Evolution task is running now.', 'Cycle {n}', '{n} attempts', 'Last cycle {when}', 'New objective…',
            'Consciousness: sleeping until {when}', 'Consciousness: {state}', 'Could not send {command}: {error}']) assert.ok(asked.includes(words), words);
    } finally {
        dispose?.();
        globalThis.fetch = savedFetch;
        env.restore();
    }
    // A status whose word is its own whole sentence stays one label of the page.
    assert.equal(campaignView({ bg_consciousness_enabled: true, bg_consciousness_state: { status: 'thinking' } }).consciousness.text, 'Consciousness: thinking');
});
