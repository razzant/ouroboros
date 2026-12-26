// В9: until the host states `supervisor_ready: true`, the Main and Project
// headers say Starting… where they used to say Online — literally, so a
// readiness that is down with a named `supervisor_error` is still Starting….
// Work facts keep their words (Sending..., Queued..., Working...), a disconnect
// is still Reconnecting..., and the error text is never the header's.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createStateSnapshotSequencer } from '../modules/chat_activity.js';
import { createChatInstance } from '../modules/chat.js';
import { bootPhase, createStartFailure, startFailureCause, startingStatus, supervisorReady } from '../modules/host_starting_status.js';
import { applyPayload } from '../modules/i18n.js';
import { createRoomRetirement, roomSocket } from '../modules/room_retire.js';
import { emptyWorkState, roomStatusView } from '../modules/work_status.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';
import { socketListeners } from './helpers/socket_listeners.js';
import { projection, room, work } from './work_fixture.js';

test('a held start says its plain words beside Restart and keeps the technical cause behind Details', (t) => {
    applyPayload({ language: 'ru', english: false, entries: { 'The file is gone.': { text: 'Файла нет.' } } });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    const { prior } = installDom();
    t.after(() => restoreDom(prior));
    const { el, paint } = createStartFailure(globalThis.document, { restart: () => {} });
    const shown = () => ({ lead: el.querySelector('.rw-failure-lead').textContent, folded: el.querySelector('details').hidden,
        cause: el.querySelector('pre').textContent });
    paint('The file is damaged. Repair it.\nExpecting value: line 1 column 2', true);
    assert.deepEqual(shown(), { lead: 'The file is damaged. Repair it.', folded: false, cause: 'Expecting value: line 1 column 2' });
    paint('The file is empty.', true);
    assert.deepEqual(shown(), { lead: 'The file is empty.', folded: true, cause: '' });
    paint('The file is gone.\n[Errno 2]', true);
    assert.deepEqual(shown(), { lead: 'Файла нет.', folded: false, cause: '[Errno 2]' }, 'in the language of the page');
    paint('No space left on device', false);
    assert.equal(shown().cause, 'No space left on device', 'another failed start keeps its cause behind Details');
    assert.notEqual(shown().lead, 'No space left on device');
});

test('the room says Starting… only where it would say Online', () => {
    const idle = emptyWorkState();
    assert.deepEqual(roomStatusView(idle, { ready: false }),
        { kind: 'starting', text: 'Starting…', tone: 'starting', mark: 'none', owner: false, amber: '', step: '', title: '', detail: '' });
    assert.equal(roomStatusView(idle, { ready: true }).text, 'Online');
    assert.equal(roomStatusView(idle).text, 'Online', 'callers that state nothing keep Online');
    const inRoom = (activity, extra) => ({ ...idle, room: room(activity, extra) });
    const outranks = [
        [idle, { connected: false }, 'Reconnecting…'],
        [inRoom('working'), {}, 'Working'],
        [inRoom('working', { call: 'thinking' }), {}, 'Thinking'],
        [idle, { sending: true }, 'Sending'],
        [inRoom('queued'), {}, 'Queued'],
        [inRoom('waiting'), {}, 'Waiting'],
        [inRoom('working', { transition: 'pausing' }), {}, 'Pausing…'],
        [inRoom('paused'), {}, 'Paused'],
        [inRoom('unknown'), {}, 'Activity unconfirmed'],
    ];
    for (const [state, overlay, text] of outranks) {
        assert.equal(roomStatusView(state, { ...overlay, ready: false }).text, text,
            `${text} is a fact about work, not about the start`);
    }
});

const CRASH = 'Supervisor loop died after 3 consecutive crashes: boom';
// A restored queued root in Main: its census row beside the server's room for it.
function queuedBody() {
    const row = { activity_id: 'q-1', chat_id: 1, kind: 'managed_task', phase: 'queued' };
    return { active_chat_activities: [row], ...projection(1, [work(row, { activity: 'queued' })], room('queued')) };
}

test('readiness is the typed boolean alone; an error beside it changes nothing', () => {
    assert.equal(supervisorReady({ supervisor_ready: true }), true);
    assert.equal(supervisorReady({ supervisor_ready: true, supervisor_error: 'Supervisor init failed: x' }), true);
    assert.equal(supervisorReady({ supervisor_ready: false, supervisor_error: null }), false);
    assert.equal(supervisorReady({ supervisor_ready: false, supervisor_error: CRASH }), false,
        'a named error is not readiness');
    for (const body of [null, undefined, 'x', {}, { supervisor_error: CRASH }, { supervisor_ready: 'true' }, { supervisor_ready: 1 }]) {
        assert.equal(supervisorReady(body), null, `${JSON.stringify(body)} states nothing`);
    }
});

test('the page sequencer keeps its newest applied body until a read is unavailable', () => {
    const applied = [];
    const snapshots = createStateSnapshotSequencer((data) => applied.push(data));
    assert.equal(snapshots.latest(), null);
    const older = snapshots.begin();
    const newer = snapshots.begin();
    assert.equal(snapshots.apply(newer, { supervisor_ready: true }), true);
    assert.deepEqual(snapshots.latest(), { supervisor_ready: true });
    assert.equal(snapshots.apply(older, { supervisor_ready: false }), false, 'a stale body never becomes the newest');
    assert.deepEqual(snapshots.latest(), { supervisor_ready: true });
    snapshots.fail(snapshots.begin());
    assert.equal(snapshots.latest(), null, 'a disconnect episode retires what the page knew');
    assert.equal(applied.length, 1);
});

function mountChat({ asPanel = false, chatId = asPanel ? 7 : 1, latest = null, connected = true, snapshots = null, ws = null } = {}) {
    const env = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history') ? { messages: [], window: { complete: true } }
            : { active_chat_activities: [], active_chat_activities_complete: true } }));
    const handlers = socketListeners();
    let generation = 0;
    let isConnected = connected;
    const instance = createChatInstance({
        ws: ws || { on: handlers.on,
            isConnected: () => isConnected, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(asPanel ? [chatId] : []), unreadCount: 0 },
        updateUnreadBadge() {},
        // Fetched bodies are ignored: each test hands the instance its snapshot.
        stateSnapshots: snapshots || { begin: () => ({ generation: ++generation, requestedAt: Date.now() }),
            gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {}, fail() {}, latest: () => latest },
        chatId, idPrefix: 'chat', mountEl: env.mount, asPanel,
    });
    const badge = () => globalThis.document.byId.get('chat-status');
    return {
        instance, handlers,
        status: () => badge()?.textContent,
        kind: () => badge()?.className,
        snapshot: (patch) => instance.hydrateStateSnapshot({
            active_chat_activities: [], active_chat_activities_complete: true, ...projection(chatId), ...patch,
        }, Infinity, ++generation),
        setConnected(value, event = { previouslyConnected: true }) { isConnected = value; handlers.get(value ? 'open' : 'close')?.(event); },
        settle: async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); },
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

test('Main: Starting… until supervisor_ready is true, error or not, then Online', () => {
    const chat = mountChat();
    try {
        chat.snapshot({ supervisor_ready: false, supervisor_error: null });
        assert.equal(chat.status(), 'Starting…');
        assert.equal(chat.kind(), 'status-badge starting', 'the starting tone, not the green one');
        chat.snapshot({ supervisor_ready: true });
        assert.equal(chat.status(), 'Online');
        assert.equal(chat.kind(), 'status-badge online');
        chat.snapshot({ supervisor_ready: false, supervisor_error: CRASH });
        assert.equal(chat.status(), 'Starting…', 'readiness went down: never Online, whatever the error says');
        assert.equal(chat.kind(), 'status-badge starting');
        chat.snapshot({ supervisor_ready: false, supervisor_error: CRASH, ...queuedBody() });
        assert.equal(chat.status(), 'Queued', 'known work keeps its own word beside the error');
        chat.snapshot({ supervisor_ready: true, supervisor_error: CRASH });
        assert.equal(chat.status(), 'Online', 'only the typed readiness moves the pill; the error lives elsewhere');
    } finally { chat.close(); }
});

test('Main: a failed supervisor init is not ready — Starting…, never Online (TZ-1 host contract)', () => {
    // The host's failure rail (server.py `_run_supervisor`) publishes a failed
    // init as `supervisor_ready: false` beside its `supervisor_error`; the typed
    // boolean alone drives the pill, so the header never paints Online over it.
    const failed = { supervisor_ready: false, supervisor_error: 'Supervisor init failed: boot dependency refused' };
    assert.equal(supervisorReady(failed), false);
    const chat = mountChat();
    try {
        chat.snapshot(failed);
        assert.equal(chat.status(), 'Starting…');
        assert.equal(chat.kind(), 'status-badge starting');
        chat.snapshot(failed);
        assert.notEqual(chat.status(), 'Online', 'repeated failed-init bodies never settle into Online');
        chat.instance.hydrateStateSnapshot({ supervisor_error: failed.supervisor_error }, Infinity, 98);
        assert.equal(chat.status(), 'Starting…', 'an error without the readiness fact states nothing new');
    } finally { chat.close(); }
});

test('Main: a readiness-only body re-derives the header, and a body without the fact changes nothing', () => {
    const chat = mountChat();
    try {
        chat.snapshot({ supervisor_ready: true });
        assert.equal(chat.status(), 'Online');
        chat.instance.hydrateStateSnapshot({ supervisor_ready: false }, Infinity, 99);
        assert.equal(chat.status(), 'Starting…', 'no activity list is needed to state the start');
        chat.instance.hydrateStateSnapshot({ active_chat_activities: [], active_chat_activities_complete: true }, Infinity, 100);
        assert.equal(chat.status(), 'Starting…', 'silence is not readiness');
    } finally { chat.close(); }
});

test('Main: a disconnect forgets readiness, so a reconnect never flashes a stale Online', async () => {
    const chat = mountChat();
    try {
        chat.snapshot({ supervisor_ready: true });
        assert.equal(chat.status(), 'Online');
        chat.setConnected(false);
        assert.equal(chat.status(), 'Reconnecting…');
        chat.setConnected(true);
        assert.equal(chat.status(), 'Starting…', 'the host may have restarted: readiness is proven again');
        chat.snapshot({ supervisor_ready: true });
        assert.equal(chat.status(), 'Online');
        await chat.settle();
    } finally { chat.close(); }
});

test('Main: work during the start keeps its own word; only a ready census clears it', () => {
    const chat = mountChat();
    try {
        chat.snapshot({ supervisor_ready: false, ...queuedBody() });
        assert.equal(chat.status(), 'Queued', 'a restored queue row is a fact about work, not the start');
        chat.snapshot({ supervisor_ready: false });
        assert.equal(chat.status(), 'Activity unconfirmed', 'an incomplete census retains the row without claiming its old phase is current');
        chat.snapshot({ supervisor_ready: true });
        assert.equal(chat.status(), 'Online');
    } finally { chat.close(); }
});

test('Project panel: seeds from the page snapshot instead of a literal Online', () => {
    for (const [latest, expected] of [
        [{ supervisor_ready: true }, 'Online'],
        [{ supervisor_ready: false }, 'Starting…'],
        [{ supervisor_ready: false, supervisor_error: CRASH }, 'Starting…'],
        [{ supervisor_error: CRASH }, 'Starting…'],
        [null, 'Starting…'],
    ]) {
        const panel = mountChat({ asPanel: true, latest });
        try {
            assert.equal(panel.status(), expected, `latest=${JSON.stringify(latest)}`);
            panel.snapshot({ supervisor_ready: true });
            assert.equal(panel.status(), 'Online', 'the fan-out snapshot settles the panel');
        } finally { panel.close(); }
    }
    const offline = mountChat({ asPanel: true, latest: { supervisor_ready: true }, connected: false });
    try {
        // The markup keeps its Connecting... text (the stub does not parse it).
        assert.ok(!['Online', 'Starting…'].includes(offline.status()), 'no socket yet: the seed claims nothing');
    } finally { offline.close(); }
});

test('Project panel: a working room opened from its row says Working from its first paint, never a guessed Online', () => {
    const working = { activity: 'working', transition: 'none', call: '', turn: [], amber: false, mark: 'moving',
        confirmed: true, works: ['w1'] };
    const body = { supervisor_ready: true, works_complete: true, works: [{ work_id: 'w1', room: 7, activity: 'working' }],
        rooms: { 7: working } };
    const panel = mountChat({ asPanel: true, latest: body });
    try {
        assert.equal(panel.status(), 'Working', 'the page\'s latest body already says what this room does');
    } finally { panel.close(); }
    // Nothing listed for this room in a complete body: it is quiet.
    const quiet = mountChat({ asPanel: true, latest: { ...body, works: [], rooms: {} } });
    try { assert.equal(quiet.status(), 'Online'); } finally { quiet.close(); }
});

test('Project panel: a late mount after a reconnect never seeds from the body before the drop', async () => {
    // The page wiring (web/app.js): the one sequencer fans every applied body to
    // the open chats and retires its newest body on each socket close and open.
    const chats = [];
    const page = createStateSnapshotSequencer((data, requestedAt, generation) => {
        for (const chat of chats) chat.instance.hydrateStateSnapshot(data, requestedAt, generation);
    });
    const beforeDrop = page.begin();
    page.apply(page.begin(), { supervisor_ready: true });
    assert.equal(page.latest()?.supervisor_ready, true);
    page.fail(page.begin()); // socket close
    page.fail(page.begin()); // socket open
    const panel = mountChat({ asPanel: true, snapshots: page });
    chats.push(panel);
    try {
        assert.equal(panel.status(), 'Starting…', 'the pre-drop ready body is gone, so the seed is not Online');
        assert.equal(page.apply(beforeDrop, { supervisor_ready: true }), false, 'a read begun before the drop is stale');
        assert.equal(panel.status(), 'Starting…');
        page.apply(page.begin(), { supervisor_ready: false, supervisor_error: CRASH });
        assert.equal(panel.status(), 'Starting…');
        page.apply(page.begin(), { supervisor_ready: true });
        assert.equal(panel.status(), 'Online', 'a post-reconnect ready body settles it');
        panel.setConnected(false);
        assert.equal(panel.status(), 'Reconnecting…');
        panel.setConnected(true);
        assert.equal(panel.status(), 'Starting…', 'the panel re-proves readiness after its own reconnect');
        await panel.settle();
        assert.equal(panel.status(), 'Starting…', "the reconnect's census read states no readiness");
    } finally { panel.close(); }
});

// --- the boot phases (/api/state.boot, the same object as /api/health.boot) --------------

const SERVING = { phase: 'serving', since: 't', dialogue_ready: false, tasks_ready: false, steps: [], jobs: {}, error: null };
const CHAT_READY = { ...SERVING, dialogue_ready: true, steps: [{ name: 'extensions', state: 'running', started_at: 't', ended_at: null, error: null }] };
const FAILED = { ...SERVING, phase: 'failed', error: 'current-facts store not published: failed' };
const SOFT_FAILED = { ...CHAT_READY, steps: [{ name: 'extensions', state: 'failed', started_at: 't', ended_at: 't', error: 'ValueError: bad manifest' }] };

test('bootPhase reads the typed object alone', () => {
    assert.deepEqual(bootPhase({ boot: SERVING }), SERVING);
    for (const body of [null, undefined, {}, { boot: null }, { boot: 'serving' }, { boot: { dialogue_ready: true } }]) {
        assert.equal(bootPhase(body), null, `${JSON.stringify(body)} states no phase`);
    }
});

test('the Starting… header follows the phase: starting, chat ready, failed', () => {
    assert.deepEqual(startingStatus(null), { kind: 'starting', text: 'Starting…', step: '', title: '', detail: '' },
        'nothing known about the phase says nothing more');
    assert.deepEqual(startingStatus(SERVING), { kind: 'starting', text: 'Starting…', step: '', title: '',
        detail: 'The chat opens once the data store is ready; a message sent before that is not saved.' });
    assert.deepEqual(startingStatus(CHAT_READY), { kind: 'starting', text: 'Chat ready', step: 'loading extensions',
        stepSource: 'loading extensions',
        title: 'loading extensions', titleSource: 'loading extensions',
        detail: 'Messages are saved and answered once the start finishes. Now: loading extensions.' },
        'the step is said beside the word, so a short bar drops it first and keeps Chat ready');
    assert.deepEqual(startingStatus(FAILED),  // the word stays whole; the cause is the step a short bar drops first
        { kind: 'failed', text: 'Start failed', tone: 'failed', step: 'current-facts store not published: failed',
          title: 'current-facts store not published: failed', detail: 'current-facts store not published: failed' },
        'a failed start is its own state, never a starting one');
    assert.deepEqual(startingStatus({ ...SERVING, phase: 'failed' }),
        { kind: 'failed', text: 'Start failed', tone: 'failed', step: '', title: '', detail: '' });
    assert.deepEqual(startingStatus(SOFT_FAILED),
        { kind: 'starting', text: 'Chat ready', step: 'finishing startup', stepSource: 'finishing startup', title: 'extensions: ValueError: bad manifest',
          detail: 'Messages are saved and answered once the start finishes. A start step failed and the start goes on: extensions: ValueError: bad manifest' },
        'a fail-soft step shows its error while the start goes on');
    const idle = emptyWorkState();
    assert.deepEqual([roomStatusView(idle, { ready: false, boot: CHAT_READY }).text, roomStatusView(idle, { ready: false, boot: CHAT_READY }).step],
        ['Chat ready', 'loading extensions']);
    assert.equal(roomStatusView(idle, { ready: true, boot: FAILED }).text, 'Online',
        'readiness outranks the phase: a ready supervisor is Online whatever the boot said');
    assert.equal(roomStatusView({ ...idle, room: room('queued') }, { ready: false, boot: CHAT_READY }).text,
        'Queued', 'work keeps its own word beside the phase');
});

test('a room\'s list says a failed start whatever word its work puts in the bar, and only a failed start (U003)', () => {
    const badge = (tone, title = '') => ({ dataset: { tone }, title });
    assert.equal(startFailureCause({ badge: badge('failed', FAILED.error), ready: false, latest: null }), FAILED.error);
    // Work outranks the start's word in the bar ("Working"); the list still reads the same producer over the boot.
    assert.equal(startFailureCause({ badge: badge('live'), ready: false, latest: { boot: FAILED } }), FAILED.error);
    assert.equal(startFailureCause({ badge: badge('live'), ready: true, latest: { boot: FAILED } }), null,
        'readiness outranks the phase, as in the bar');
    for (const boot of [SERVING, CHAT_READY, SOFT_FAILED, null]) {
        assert.equal(startFailureCause({ badge: badge('starting'), ready: false, latest: { boot } }), null);
    }
});

test('Main: the header paints the phase from the snapshot and forgets it on disconnect', async () => {
    const chat = mountChat();
    try {
        chat.snapshot({ supervisor_ready: false, boot: SERVING });
        assert.equal(chat.status(), 'Starting…');
        chat.snapshot({ supervisor_ready: false, boot: CHAT_READY });
        assert.equal(chat.status(), 'Chat ready');
        assert.equal(globalThis.document.byId.get('chat-status').dataset.step, 'loading extensions');
        assert.equal(chat.kind(), 'status-badge starting', 'still the starting tone: tasks are not admitted yet');
        chat.instance.hydrateStateSnapshot({ supervisor_ready: false }, Infinity, 50);
        assert.equal(chat.status(), 'Chat ready', 'a body without the phase changes nothing');
        const page = chat.instance.page;
        const trigger = page.querySelector('.rw-trigger');
        const failure = page.querySelector('.rw-failure');
        // No hover needed: Main with nothing listed still opens while it starts, and its list says what runs.
        await chat.settle();
        assert.equal(trigger.disabled, false, 'Main while it starts: the start itself is something to open');
        assert.equal(page.querySelector('.rw-note').textContent,
            'Messages are saved and answered once the start finishes. Now: loading extensions.');
        assert.equal(failure.hidden, true, 'a start that goes on says no failure');
        chat.snapshot({ supervisor_ready: false, boot: FAILED });
        assert.equal(chat.status(), 'Start failed', 'the word alone, so a narrow bar never drops it with the cause');
        assert.equal(chat.kind(), 'status-badge failed');
        assert.equal(globalThis.document.byId.get('chat-status').dataset.step, FAILED.error, 'the cause is the step');
        assert.equal(globalThis.document.byId.get('chat-status').title, FAILED.error, 'the cause rides the badge title');
        // U001/U003: the capsule says the failure with its red dot and stays pressable; its list reads the same state
        // and heads with the failure's line, Restart beside it and the cause behind Details, never "starting".
        await chat.settle();
        assert.equal(trigger.dataset.tone, 'failed');
        assert.equal(trigger.disabled, false);
        const dot = trigger.querySelector('.status-mark');
        assert.deepEqual([dot.dataset.shape, dot.dataset.hue, dot.hidden], ['dot', 'failed', false]);
        assert.equal(failure.hidden, false);
        assert.equal(failure.querySelector('.rw-failure-lead').textContent, 'Ouroboros could not finish starting.');
        const restart = failure.querySelector('.btn');
        assert.equal(restart.textContent, 'Restart');
        assert.ok(Object.hasOwn(restart.dataset, 'primary'), 'the one action of the line');
        assert.equal(failure.querySelector('.ui-result-details').textContent, FAILED.error);
        assert.notEqual(page.querySelector('.rw-note').textContent, 'Ouroboros is starting…');
        // Held for its owner: Restart alone cures nothing, so the sentence that says what to do is the line itself.
        const reason = 'Ouroboros could not read settings.json (Permission denied). Repair it, then restart Ouroboros.';
        chat.snapshot({ supervisor_ready: false, boot: { ...FAILED, error: reason, steps: [{ name: 'settings', state: 'failed', error: reason }] } });
        await chat.settle();
        assert.equal(failure.querySelector('.rw-failure-lead').textContent, reason);
        assert.equal(failure.querySelector('.ui-disclosure').hidden, true, 'said once');
        // Any other failed start keeps its own line, also where a step says the whole error word for word: a Restart may help.
        chat.snapshot({ supervisor_ready: false, boot: { ...FAILED, steps: [{ name: 'supervisor', state: 'failed', error: FAILED.error }] } });
        await chat.settle();
        assert.notEqual(failure.querySelector('.rw-failure-lead').textContent, FAILED.error);
        assert.equal(failure.querySelector('.ui-disclosure').hidden, false, 'its cause stands behind Details');
        chat.snapshot({ supervisor_ready: true, boot: { ...CHAT_READY, phase: 'ready', tasks_ready: true } });
        assert.equal(chat.status(), 'Online');
        assert.equal(globalThis.document.byId.get('chat-status').title, '');
        chat.setConnected(false);
        chat.setConnected(true);
        assert.equal(chat.status(), 'Starting…', 'the host may have restarted: the phase is proven again');
        await chat.settle();
    } finally { chat.close(); }
});

// The reconnect contract (#3376): the page keeps polling while the socket is down, and the server from before a restart
// may answer ready; the socket then reopens on the new server, which may still be starting. A real reconnect forgets
// readiness as the close did, so only a body read after it proves readiness; the socket's first open and a room's
// return (`resumed`, room_retire.js) forget nothing.
test('Main: a reconnect forgets a readiness polled while the socket was down, so a restarted host is never Online', async () => {
    const chat = mountChat();
    try {
        chat.snapshot({ supervisor_ready: true });
        assert.equal(chat.status(), 'Online');
        chat.setConnected(false);
        chat.snapshot({ supervisor_ready: true });  // the page's poll still reaches the server before its restart
        assert.equal(chat.status(), 'Reconnecting…');
        chat.setConnected(true);  // the socket reopens on the new server
        assert.equal(chat.status(), 'Starting…', 'the old server\'s Online is not the new one\'s');
        chat.instance.hydrateStateSnapshot({ supervisor_error: 'not yet' }, Infinity, 70);
        assert.equal(chat.status(), 'Starting…', 'a body that states no readiness proves none');
        chat.snapshot({ supervisor_ready: false, boot: CHAT_READY });
        assert.equal(chat.status(), 'Chat ready', 'the new server\'s own start');
        chat.snapshot({ supervisor_ready: true, boot: { ...CHAT_READY, phase: 'ready', tasks_ready: true, steps: [] } });
        assert.equal(chat.status(), 'Online');
        await chat.settle();
    } finally { chat.close(); }
});

test('the socket\'s first open keeps the boot read, and a room\'s return is no reconnect', async () => {
    const chat = mountChat({ connected: false });
    try {
        chat.snapshot({ supervisor_ready: true });  // the boot read lands before the socket's first open
        chat.setConnected(true, { previouslyConnected: false });
        assert.equal(chat.status(), 'Online', 'a page load paints no Starting… over the boot read');
        await chat.settle();
    } finally { chat.close(); }
    const panel = mountChat({ asPanel: true, latest: { supervisor_ready: true } });
    try {
        assert.equal(panel.status(), 'Online');
        panel.instance.leave();  // away: its socket view hears no open meanwhile (room_retire.js)
        panel.instance.stay();
        panel.setConnected(true, { previouslyConnected: true, resumed: true });  // back: the room's own synthetic open
        assert.equal(panel.status(), 'Online', 'a return without an outage keeps what the room knew');
        await panel.settle();
    } finally { panel.close(); }
});

// The page's one socket (ws.js) under a room's own view of it (room_retire.js roomSocket). `previouslyConnected()` is
// the page's: true once any socket of it opened. `open()` goes as ws.js does: the fact is set, then `open` carries the
// earlier value.
function pageSocket({ connected = true, opened = connected } = {}) {
    const listeners = new Map();
    const socket = {
        ws: { readyState: 1 },
        on(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
            return () => listeners.get(type).delete(fn);
        },
        fire: (type, payload) => [...(listeners.get(type) || [])].forEach((fn) => fn(payload)),
        isConnected: () => connected,
        previouslyConnected: () => opened,
        send: () => ({ status: 'sent', clientMessageId: '' }),
        drop() { connected = false; socket.fire('close'); },
        open() { const previouslyConnected = opened; connected = opened = true; socket.fire('open', { previouslyConnected }); },
    };
    return socket;
}

// A room room_retire.js keeps over that socket: `away()` (a Project put away, Main suspended) and `back()`, which takes
// the page's newest body (`latest()`) as app.js offers it: retired at every socket open until a read after it lands.
function keptRoom(socket, { asPanel = true, seed = null, latest = () => null } = {}) {
    const chat = mountChat({ asPanel, latest: seed, ws: roomSocket(socket) });
    const rooms = createRoomRetirement({ instances: new Map([['p', chat.instance]]), latestSnapshot: () => ({ data: latest() }) });
    return {
        ...chat,
        away: () => (asPanel ? rooms.putAway('p') : rooms.suspend(chat.instance)),
        back() { chat.instance.page.hidden = false; if (asPanel) rooms.show('p'); else rooms.restore(chat.instance); },
    };
}

// The socket's first open is no reconnect for a room away across it either. Main lives from startup, so it may be away
// (another page, a hidden window) when that open comes and app.js retires the page's newest body; back before a read
// after it, Main still has the boot read.
test('a room away across the socket\'s first open keeps the boot read on its return', async () => {
    const socket = pageSocket({ connected: false });  // no socket of this page has opened yet
    const main = keptRoom(socket, { asPanel: false });
    try {
        main.snapshot({ supervisor_ready: true });  // the boot read lands before the socket's first open
        main.away();
        socket.open();  // the first open, unheard while away
        main.back();  // before any body read after it: only the room's own `resumed` open
        assert.equal(main.status(), 'Online', 'a page load paints no Starting… over the boot read');
        await main.settle();
    } finally { main.close(); }
});

// A room that leaves while the socket is down hears no reconnect while away (room_retire.js: its paused view keeps only
// its sends' custody, and a reconnect that opens at its first attempt leaves no close for its return). Through the real
// owners: it forgets readiness as it leaves, so its `resumed` open proves nothing and only a body read after it does.
test('a room left in an outage proves readiness again after a reconnect it did not hear', async () => {
    let latest = null;
    const socket = pageSocket();
    const panel = keptRoom(socket, { latest: () => latest });
    try {
        panel.snapshot({ supervisor_ready: true });
        panel.away();
        panel.back();
        assert.equal(panel.status(), 'Online', 'left and back without an outage: what the room knew stands');
        socket.drop();
        panel.snapshot({ supervisor_ready: true });  // the page's poll still reaches the server before its restart
        assert.equal(panel.status(), 'Reconnecting…');
        panel.away();  // left while the socket is still down
        socket.open();  // the reconnect, on the new server, while the room is away
        panel.back();  // before any body read after that reconnect: only the room's own `resumed` open
        assert.equal(panel.status(), 'Starting…', 'the old server\'s Online is not the new one\'s');
        panel.snapshot({ supervisor_ready: false, boot: CHAT_READY });
        assert.equal(panel.status(), 'Chat ready', 'the new server\'s own start');
        socket.drop();
        panel.away();
        socket.open();
        latest = { active_chat_activities: [], active_chat_activities_complete: true, ...projection(7), supervisor_ready: true };
        panel.back();  // a body read after that reconnect landed while it was away: the return takes it
        assert.equal(panel.status(), 'Online', 'a body read after the reconnect speaks for the new server');
        await panel.settle();
    } finally { panel.close(); }
});

// The socket's fact, not the room's: a Project opened during an outage heard no open of its own, yet the page's socket
// had opened, so its seed from a body polled in that outage is forgotten as it leaves before the reconnect.
test('a Project opened in an outage and left before the reconnect returns without the polled Online', async () => {
    const socket = pageSocket({ connected: false, opened: true });  // the page's socket opened earlier and is down
    const panel = keptRoom(socket, { seed: { supervisor_ready: true } });
    try {
        panel.away();
        socket.open();
        panel.back();
        assert.equal(panel.status(), 'Starting…', 'the body polled in the outage does not speak for the server now');
        await panel.settle();
    } finally { panel.close(); }
});

test('Project panel: mounted while the socket is down, its seed from a body polled then is forgotten at the reconnect', async () => {
    const panel = mountChat({ asPanel: true, latest: { supervisor_ready: true }, connected: false });
    try {
        panel.setConnected(true);  // the socket's reconnect: `previouslyConnected` holds for a room mounted meanwhile too
        assert.equal(panel.status(), 'Starting…', 'the body polled in the outage does not speak for the server now');
        panel.snapshot({ supervisor_ready: true });
        assert.equal(panel.status(), 'Online');
        await panel.settle();
    } finally { panel.close(); }
});

test('Project panel: seeds the phase from the page snapshot', () => {
    const panel = mountChat({ asPanel: true, latest: { supervisor_ready: false, boot: CHAT_READY } });
    try {
        assert.equal(panel.status(), 'Chat ready');
        panel.snapshot({ supervisor_ready: true });
        assert.equal(panel.status(), 'Online');
    } finally { panel.close(); }
});


test('a queue restore waiting for the saved queue is the step said first and the list says why (#5136)', () => {
    const waiting = (code) => ({ ...CHAT_READY, steps: [
        { name: 'extensions', state: 'running' },
        { name: 'startup:queue_restore', state: 'running', wait: { code } },
    ] });
    const reading = startingStatus(waiting('unreadable'));
    assert.deepEqual([reading.kind, reading.text, reading.step], ['starting', 'Chat ready', 'waiting for the saved queue']);
    assert.match(reading.detail, /unchanged.*retries/);
    assert.match(reading.detail, /saved and answered.*restarts first, send them again/);
    assert.match(reading.detail, /loading extensions/, 'the list still names the concurrent step');
    for (const [code, meaning] of [
        ['damaged', /damaged.*Emergency Stop could not be confirmed/],
        ['ambiguous', /unresolved reference/],
        ['unreported', /exact copy.*kept.*warning/],
        ['saved_work', /saved before the restart.*tries again/],
        ['unpreserved', /copy could not be kept.*retries/],
        ['newer', /newer version.*until Ouroboros is updated/],
        ['a-later-cause', /waits for the saved task queue/],
    ]) {
        const view = startingStatus(waiting(code));
        assert.match(view.detail, meaning, code);
        assert.equal(view.title, 'waiting for the saved queue · loading extensions', code);
        assert.doesNotMatch(view.detail, /pending|pressed|moved|remove|turn off/i, `${code}: no unconfirmed press or destructive advice`);
        if (['damaged', 'ambiguous'].includes(code)) {
            assert.match(view.detail, /stopped, restore the queue from a working backup and keep the current file/);
            assert.match(view.detail, /Some work may not return/);
            assert.doesNotMatch(view.detail, /retries/);
        }
    }
    const updating = { ...CHAT_READY, steps: [
        { name: 'startup:queue_restore', state: 'running', wait: { code: 'newer', step: 'restore_saved_queue' } }] };
    const instruction = startingStatus(updating).detail;
    assert.match(instruction, /newer version.*update now finishing.*stopped.*working backup.*keep the current file/);
    assert.doesNotMatch(instruction, /until Ouroboros is updated/, 'the in-progress update precludes another Apply');
    const restoring = { ...CHAT_READY, steps: [{ name: 'startup:queue_restore', state: 'running' }] };
    assert.equal(startingStatus(restoring).step, 'restoring the queue');
    assert.match(startingStatus(restoring).detail, /saved and answered/);
    assert.doesNotMatch(startingStatus(restoring).detail, /send them again|retries/);
    const ended = { ...CHAT_READY, steps: [{ name: 'startup:queue_restore', state: 'done', wait: { code: 'unreadable' } }] };
    assert.equal(startingStatus(ended).step, 'finishing startup', 'only a running step waits');
    const view = roomStatusView(emptyWorkState(), { ready: false, boot: waiting('unreadable') });
    assert.deepEqual([view.text, view.step], ['Chat ready', 'waiting for the saved queue']);
});

// R4-07/R4-21: the restart's records wait in the step that reads them, under their own words (the queue was read: nothing
// says it cannot be), and a newer queue on a deployment its administrator replaces asks that administrator, never Update.
test('a wait for the restart records or a managed newer queue says its own cause, on the step that waits (#5136)', () => {
    for (const name of ['startup:queue_restore', 'startup:delegate_pre_adopt']) {
        const view = startingStatus({ ...CHAT_READY, steps: [
            { name: 'extensions', state: 'running' }, { name, state: 'running', wait: { code: 'restart_record' } }] });
        assert.equal(view.step, 'waiting for the restart records', name);
        assert.equal(view.title, 'waiting for the restart records · loading extensions', name);
        assert.match(view.detail, /restart's records cannot be read or saved yet; tasks wait and Ouroboros retries/, name);
        assert.doesNotMatch(view.detail, /saved task queue/, `${name}: the queue was read`);
        assert.match(view.detail, /restarts first, send them again/, name);
    }
    const managed = startingStatus({ ...CHAT_READY, steps: [
        { name: 'startup:queue_restore', state: 'running', wait: { code: 'newer', step: 'deploy_newer_ouroboros' } }] });
    assert.equal(managed.step, 'waiting for the saved queue');
    assert.match(managed.detail, /newer version.*Ask the administrator of this deployment for a newer version/);
    assert.doesNotMatch(managed.detail, /until Ouroboros is updated|working backup/);
    const packaged = startingStatus({ ...CHAT_READY, steps: [
        { name: 'startup:queue_restore', state: 'running', wait: { code: 'newer', step: 'upgrade_ouroboros_package' } }] });
    assert.match(packaged.detail, /newer version.*run uv tool upgrade ouroboros/);
    assert.doesNotMatch(packaged.detail, /until Ouroboros is updated|administrator/);
    const ended = startingStatus({ ...CHAT_READY, steps: [
        { name: 'startup:delegate_pre_adopt', state: 'done', wait: { code: 'restart_record' } },
        { name: 'startup:custody', state: 'running' }] });
    assert.equal(ended.step, 'checking saved processes', 'a step that ended waits no more');
});

test('actual startup substeps replace generic restoration and concurrent work remains in the title', () => {
    const active = (names) => ({ ...CHAT_READY, steps: names.map((name) => ({ name, state: 'running' })) });
    for (const [name, text] of [
        ['startup:event_queue', 'preparing task transport'], ['startup:bootstrap', 'checking program files'],
        ['startup:queue_restore', 'restoring the queue'], ['startup:worker_spawn', 'starting executors'],
        ['startup:task_recovery', 'restoring saved work'], ['startup:resume', 'resuming saved work'],
    ]) {
        assert.deepEqual([startingStatus(active([name])).text, startingStatus(active([name])).step], ['Chat ready', text]);
    }
    const concurrent = startingStatus(active(['supervisor_outcome', 'startup:event_queue', 'extensions']));
    assert.equal(concurrent.step, 'loading extensions');
    assert.equal(concurrent.title, 'loading extensions · preparing task transport');
    assert.equal(startingStatus(active(['supervisor', 'supervisor_outcome', 'unknown-new-stage'])).step,
        'finishing startup', 'unknown or outer steps do not invent restoration');
    assert.equal(startingStatus({ ...active(['extensions']), phase: 'failed', error: 'transport failed' }).text, 'Start failed');
    const soft = startingStatus({ ...active(['startup:worker_spawn']), steps: [
        { name: 'extensions', state: 'failed', error: 'bad manifest' },
        { name: 'startup:worker_spawn', state: 'running' },
        { name: 'startup:task_recovery', state: 'done' },
    ] });
    assert.equal(soft.step, 'starting executors');
    assert.equal(soft.title, 'extensions: bad manifest · starting executors');
    // Where no pointer hovers (the room's list, Settings): every running step, never only the first.
    assert.equal(concurrent.detail, 'Messages are saved and answered once the start finishes. Now: loading extensions, preparing task transport.');
    assert.equal(startingStatus(active(['skills'])).step, 'preparing skills', 'a first install\'s long skills step is named');
});

// A head start that failed and was replaced (#3376: `startup:event_queue` stays a failed step of a start that goes
// on): while the start runs, its words say the step failed and the start goes on; once ready, nothing says it failed.
test('a recovered event-queue step is a failed step while the start goes on, and nothing once the host is ready', () => {
    const recovered = { phase: 'serving', dialogue_ready: true, steps: [
        { name: 'startup:event_queue', state: 'failed', error: 'OSError: the first event-bus Queue() RPC is refused' },
        { name: 'startup:worker_spawn', state: 'running' }] };
    const going = startingStatus(recovered);
    assert.deepEqual([going.kind, going.text, going.step], ['starting', 'Chat ready', 'starting executors']);
    assert.match(going.detail, /A start step failed and the start goes on: startup:event_queue: OSError/);
    const idle = emptyWorkState();
    assert.equal(roomStatusView(idle, { ready: false, boot: recovered }).tone, 'starting', 'never the failure tone');
    assert.equal(startFailureCause({ badge: { dataset: { tone: 'starting' }, title: going.title }, ready: false,
        latest: { supervisor_ready: false, boot: recovered } }), null, 'the list never says the start failed while it goes on');
    const ready = { supervisor_ready: true, boot: { ...recovered, phase: 'ready', tasks_ready: true,
        steps: [recovered.steps[0], { name: 'startup:worker_spawn', state: 'done' }] } };
    assert.equal(roomStatusView(idle, { ready: true, boot: ready.boot }).text, 'Online');
    assert.equal(startFailureCause({ badge: { dataset: { tone: 'online' }, title: '' }, ready: true, latest: ready }), null);
});
