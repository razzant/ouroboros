// Main's number and a Project row's unread fact count the same thing (owner Q1 = B, 19.10.2026; DESIGN "Unread"):
// unread standalone messages, from the room's revision against the shared read cursor and what was read ahead
// elsewhere. The Projects' summed total is gone with their heading (owner 13.11; commit 110cc7646).
// app.js is a boot script, so the functions are lifted out of its source and run against stubbed module state.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

import * as readAhead from '../modules/read_ahead.js';
import { IDLE_SUMMARY, pictureOwner } from '../modules/project_activity.js';
import { isDoorId, settingsAddress } from '../modules/settings_pages.js';
import { markView, paintStatusMark } from '../modules/status_mark.js';

const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');

function lift(name) {
    const from = source.search(new RegExp(`\\n(async )?function ${name}\\(`));
    const until = source.indexOf('\n}\n', from + 1);
    assert.ok(from >= 0 && until > from, `${name} is a top-level function in app.js`);
    return source.slice(from + 1, until + 2);
}

// One top-level block of app.js that ends at a line `});` (a listener it registers), by how it starts.
function liftBlock(start) {
    const from = source.indexOf(`\n${start}`);
    assert.ok(from >= 0, `${start}… is a top-level block in app.js`);
    return source.slice(from + 1, source.indexOf('\n});\n', from + 1) + 5);
}

// One top-level statement of app.js, by how it starts (a declaration or a listener it registers).
function liftLine(start) {
    const from = source.indexOf(`\n${start}`);
    assert.ok(from >= 0, `${start}… is a top-level line in app.js`);
    return source.slice(from + 1, source.indexOf('\n', from + 1) + 1);
}

// The unread fact app.js hands the Projects list (createProjectsNav `isUnread`) for a row the list reads itself, such as
// a room beyond the feed, the same rule its own rows and cursor merges use: pinned verbatim below and run here as they run it.
const IS_UNREAD = '(row) => unreadCount(row.visible_revision, state.projectSeenRevision?.[row.id], readAheadFor(row.chat_id)) > 0';

function harness({ revision = null, seen = null, loaded = true, page = 'files', project = null, answer = () => ({}),
    view = readAhead } = {}) {
    const posts = [], badges = [], acks = [], landings = [];
    const moves = {};
    const control = id => ({ addEventListener(type, move) { moves[`${id} ${type}`] = move; } });
    const context = vm.createContext({
        ...view,  // app.js imports these: a message read in full elsewhere, the observer mode (DESIGN "Unread")
        state: { mainVisibleRevision: revision, mainSeenRevision: seen, mainSeenLoaded: loaded, activePage: page },
        navState: { activeProjectId: project },  // a Project open over Main (owner 06.11)
        updateUnreadBadge: () => badges.push(context.mainUnreadCount()),
        refreshSharedProjectSeen: () => posts.push(['shared']),
        acknowledgeMainAfterPaint: () => acks.push(context.state.mainVisibleRevision),
        ctx: {}, ws: {}, roomSocket: ws => ws,
        initChat({ onNavigate }) { moves.navigation = onNavigate; return context.mainChat; },
        mainChat: { showLatest: (options) => landings.push(options?.arrive === true),
            resume: (arrive) => landings.push(['resume', arrive]) },
        document: { getElementById: control },
        fetchJson: async (url, init = {}) => {
            posts.push([url, init.method || 'GET', JSON.parse(init.body || '{}')]);
            return answer(JSON.parse(init.body || '{}'));
        },
    });
    vm.runInContext(liftLine('let mainBaselineRevision') + liftLine('let mainOpening') + ['mainOnScreen', 'mainUnreadCount', 'observeMainRevision', 'enterMain',
        'mergeMainSeenRevision', 'markMainViewed', 'seedMainCursor'].map(lift).join('\n') + '\n' + liftLine('mainChat = initChat(')
        + liftLine("for (const id of ['chat-messages'")
        + '\nglobalThis.mainUnreadCount = mainUnreadCount;'
        + ' globalThis.api = { observeMainRevision, mergeMainSeenRevision, markMainViewed, mainUnreadCount };', context);
    return { context, posts, badges, acks, landings, moves, api: context.api };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

// A view opened with `?observer=1` (DESIGN "Unread"): its own instance of read_ahead.js, in the observer mode.
async function observerView(t) {
    const view = await import('../modules/read_ahead.js?observer-main');
    const setMode = (flag) => view.captureObserverMode({ href: `http://example.test/?observer=${flag}` },
        { state: null, replaceState() {} });
    // Distinct module instances still share a tab's storage, including in Node with Web Storage enabled.
    t.after(() => setMode(0));
    setMode(1);
    return view;
}

test('an observer view writes no Main cursor, not even a first one; the revision stays offered', async (t) => {
    const view = await observerView(t);
    const first = harness({ revision: 161, seen: null, view, answer: (body) => ({ main_seen_revision: body.main_seen_revision }) });
    first.api.observeMainRevision(161);
    await flush();
    assert.deepEqual(first.posts, [['shared']], 'an observer can still discover a cursor another client set');
    assert.equal(first.context.state.mainSeenRevision, null);
    const held = harness({ revision: 5, seen: 2, view, answer: (body) => ({ main_seen_revision: body.main_seen_revision }) });
    assert.equal(await held.api.markMainViewed(5), false);  // "still unread here", as a failed write answers
    assert.deepEqual(held.posts, []);
    assert.equal(held.context.state.mainSeenRevision, 2);
});

test("Main's number is its room revision less its read cursor; unknown counts none", () => {
    assert.equal(harness({ revision: 42, seen: 40 }).api.mainUnreadCount(), 2);
    assert.equal(harness({ revision: 40, seen: 42 }).api.mainUnreadCount(), 0);
    assert.equal(harness({ revision: null, seen: 40 }).api.mainUnreadCount(), 0);
    assert.equal(harness({ revision: 42, seen: null }).api.mainUnreadCount(), 0);
});

test('a cursor the server never held is set once to what Main holds, never per arrival', async () => {
    const h = harness({ seen: null, answer: (body) => ({ main_seen_revision: body.main_seen_revision }) });
    h.api.observeMainRevision(161);
    await flush();
    assert.deepEqual(h.posts, [['/api/ui/preferences', 'POST', { main_seen_revision: 161 }]]);
    assert.equal(h.context.state.mainSeenRevision, 161);
    assert.equal(h.api.mainUnreadCount(), 0, 'the history before this version reads as read');
    h.api.observeMainRevision(163);
    await flush();
    assert.equal(h.api.mainUnreadCount(), 2, 'later messages count');
    assert.equal(h.posts.filter(([url]) => url === '/api/ui/preferences').length, 1, 'no second initial write');
});

test('before the shared cursors are read nothing is written and nothing counts; they are read again', async () => {
    const h = harness({ seen: null, loaded: false });
    h.api.observeMainRevision(7);
    await flush();
    assert.deepEqual(h.posts, [['shared']], 'a read, never a write');
    assert.equal(h.api.mainUnreadCount(), 0);
});

test('a first Main cursor seeds the first snapshot, never an arrival seen by a later background state read', async () => {
    const h = harness({ loaded: false, page: 'chat', answer: body => body });
    h.api.observeMainRevision(161);
    h.api.mergeMainSeenRevision({ main_seen_revision: null });
    h.context.document.hidden = true;
    h.api.observeMainRevision(162);
    h.context.document.hidden = false;
    h.context.document.hasFocus = () => false;
    h.api.observeMainRevision(163);
    assert.deepEqual(h.posts, [['shared'], ['shared']], 'only passive reads, no bootstrap write while hidden or unfocused');
    h.context.document.hasFocus = () => true;
    h.api.observeMainRevision(163);
    h.api.observeMainRevision(163);
    await flush();
    assert.deepEqual(h.posts.slice(2), [['/api/ui/preferences', 'POST', { main_seen_revision: 161 }]]);
    assert.deepEqual(h.acks, [163], 'the newer revision gets a separate paint decision');
    assert.equal(h.api.mainUnreadCount(), 2, 'the two new messages were not counted as bootstrap history');
});

test('a failed cursor read initializes nothing and is read again; an answer with the key then counts', () => {
    const h = harness({ seen: null, loaded: false });
    for (const failed of [null, undefined, {}, { error: 'busy' }, { main_seen_revision: 'invalid' },
        { main_seen_revision: null, unreadable: true }]) {
        assert.equal(h.api.mergeMainSeenRevision(failed), false);
        assert.equal(h.context.state.mainSeenLoaded, false, 'an answer without the key proves nothing');
    }
    h.api.observeMainRevision(5);
    assert.deepEqual(h.posts, [['shared']], 'the cursor is read again; no write sets it to what Main holds');
    assert.equal(h.api.mainUnreadCount(), 0);
    assert.equal(h.api.mergeMainSeenRevision({ main_seen_revision: 2 }), true);
    assert.equal(h.api.mainUnreadCount(), 3, 'the stored cursor, not the current revision');
});

test('an unreadable revision keeps the known one', () => {
    const h = harness({ revision: 9, seen: 5 });
    h.api.observeMainRevision(null);
    assert.equal(h.context.state.mainVisibleRevision, 9);
    assert.equal(h.api.mainUnreadCount(), 4);
});

test('a newer revision re-reads the shared cursors, and offers the read decision only while Main is shown', () => {
    const away = harness({ revision: 3, seen: 3, page: 'files' });
    away.api.observeMainRevision(5);
    assert.deepEqual(away.posts, [['shared']]);
    assert.deepEqual(away.acks, []);
    const shown = harness({ revision: 3, seen: 3, page: 'chat' });
    shown.api.observeMainRevision(5);
    assert.deepEqual(shown.acks, [5]);
    // A Project open over Main (a finger's column, the desk's drawer, the phone's card): Main is not the room on screen,
    // so its new message counts and nothing reads it until Main is back (owner 06.11; DESIGN "Unread").
    const covered = harness({ revision: 3, seen: 3, page: 'chat', project: 'p1' });
    covered.api.observeMainRevision(5);
    assert.deepEqual(covered.acks, []);
    assert.equal(covered.api.mainUnreadCount(), 2);
});

// A state snapshot answering after the window was hidden (Astra, RC2): Main shown under it reads and paints nothing,
// lands nothing and spends no opening; the count stays. Shown again, the state read that brings runs the same path once.
test('a snapshot that lands while the window is hidden reads, paints and lands nothing until it is shown', () => {
    for (const opening of [true, false]) {
        const h = harness({ revision: 3, seen: 3, page: 'chat' });
        if (!opening) h.api.observeMainRevision(3);  // the start already spent on a read Main
        h.context.document.hidden = true;
        h.api.observeMainRevision(5);
        assert.deepEqual([h.acks, h.landings, h.posts], [[], [], []], 'hidden: no read, no landing, no cursor read');
        assert.equal(h.api.mainUnreadCount(), 2, 'its count stays');
        h.context.document.hidden = false;
        h.api.observeMainRevision(5);
        assert.deepEqual([h.acks, h.landings], [[5], opening ? [true] : []], 'shown: offered once, the opening kept for it');
    }
});

// The app's start opens Main (DESIGN "Unread", owner 06.11): unread, it lands on what came, once; news that arrives
// while the owner is on Main never moves the reader, and a read Main opens at its bottom.
test('the app start lands an unread Main once; later arrivals never move it', () => {
    const opened = harness({ revision: 3, seen: 3, page: 'chat' });
    opened.api.observeMainRevision(5);
    opened.api.observeMainRevision(6);
    assert.deepEqual(opened.landings, [true], 'the first loaded snapshot is the opening, the next one only counts');
    assert.deepEqual(opened.acks, [5, 6]);
    const read = harness({ revision: 3, seen: 3, page: 'chat' });
    read.api.observeMainRevision(3);
    read.api.observeMainRevision(4);
    assert.deepEqual(read.landings, [], 'opened read: the bottom, and a later arrival does not jump');
    const unknown = harness({ revision: 3, seen: null, loaded: false, page: 'chat' });
    unknown.api.observeMainRevision(5);
    assert.deepEqual(unknown.landings, [], 'a cursor not yet read opens nothing yet');
    unknown.api.mergeMainSeenRevision({ main_seen_revision: 3 });
    unknown.api.observeMainRevision(5);
    assert.deepEqual(unknown.landings, [true], 'the opening waits for the cursor, then lands');
});

test("the reader's own first move in Main ends the start's opening; Main is still offered its read", () => {
    const moves = Object.keys(harness().moves);
    const gestures = ['chat-messages', 'chat-scroll-bottom'].flatMap((id) => ['keydown', 'pointerdown',
        'touchstart', 'wheel'].map((type) => `${id} ${type}`));
    assert.deepEqual(moves.sort(), [...gestures, 'navigation'], 'feed, ↓ and explicit navigation');
    for (const move of moves) {
        const moved = harness({ revision: 3, seen: null, loaded: false, page: 'chat' });
        moved.api.observeMainRevision(5);  // a slow cursor read: the opening still waits
        moved.moves[move]();
        moved.api.mergeMainSeenRevision({ main_seen_revision: 3 });
        moved.api.observeMainRevision(5);
        assert.deepEqual([moved.landings, moved.acks], [[], [5]], `${move}: no landing over the reader's place`);
    }
});

// The read itself: a revision is written only after a paint made while Main is the room on screen. Main's reader
// reaching its newest message calls it as well, so the gate is the read's own, not only its callers'.
function paintHarness({ project = null, hold = false } = {}) {
    const paints = [], writes = [];
    let release = () => {};
    const context = vm.createContext({
        ...readAhead,
        console,
        state: { mainVisibleRevision: 5, mainSeenRevision: 3, mainSeenLoaded: true, activePage: 'chat' },
        navState: { activeProjectId: project },
        document: { hidden: false },
        updateUnreadBadge: () => {},
        mainChat: { refreshHistory: ({ revision }) => {
            paints.push(revision);
            const painted = { read: true, revision };
            return hold ? new Promise((resolve) => { release = () => resolve(painted); }) : Promise.resolve(painted);
        } },
        fetchJson: async (url, init = {}) => {
            const body = JSON.parse(init.body || '{}');
            writes.push(body.main_seen_revision);
            return body;
        },
    });
    vm.runInContext(`let mainPaintRequest = null;\n${['mainOnScreen', 'mergeMainSeenRevision', 'markMainViewed',
        'acknowledgeMainAfterPaint'].map(lift).join('\n')}\nglobalThis.read = acknowledgeMainAfterPaint;`, context);
    return { context, paints, writes, release: () => release() };
}

test('Main is read only by a paint made while it is on screen; a Project over it, or opened meanwhile, takes none', async () => {
    const shown = paintHarness();
    await shown.context.read();
    assert.deepEqual([shown.paints, shown.writes], [[5], [5]], 'Main on screen: its newest revision is read');
    const covered = paintHarness({ project: 'p1' });
    await covered.context.read();
    assert.deepEqual([covered.paints, covered.writes], [[], []], 'a Project over Main: no paint for a read, no write');
    const hidden = paintHarness();
    hidden.context.document.hidden = true;
    await hidden.context.read();
    assert.deepEqual([hidden.paints, hidden.writes], [[], []], 'a hidden window: no paint, no write');
    const opened = paintHarness({ hold: true });
    const reading = opened.context.read();
    opened.context.navState.activeProjectId = 'p1';  // a Project opens while Main's paint is under way
    opened.release();
    await reading;
    assert.deepEqual([opened.paints, opened.writes], [[5], []], 'the paint ends under the Project: the read is withheld');
    const blurred = paintHarness({ hold: true });
    const inFlight = blurred.context.read();
    blurred.context.document.hasFocus = () => false;
    blurred.release();
    await inFlight;
    assert.deepEqual([blurred.paints, blurred.writes], [[5], []], 'focus lost before write: no read credit');
});

test('a Main paint already in flight earns no cursor credit if the archive covers it before the write', async () => {
    const f = paintHarness({ hold: true });
    let archive = false;
    f.context.mainChat.archiveOpen = () => archive;
    const reading = f.context.read();
    archive = true;
    f.release();
    await reading;
    await f.context.read();
    assert.deepEqual([f.paints, f.writes], [[5], []], 'covered Main neither posts the old receipt nor starts a new one');
    archive = false;
    const visible = f.context.read();
    f.release();
    await visible;
    assert.deepEqual([f.paints, f.writes], [[5, 5], [5]], 'the same revision is creditable on a visible paint');
});

test('the shared cursor only moves forward, and a write keeps what the server answers', async () => {
    const h = harness({ revision: 10, seen: 6, answer: () => ({ main_seen_revision: 8 }) });
    assert.equal(h.api.mergeMainSeenRevision({ main_seen_revision: 4 }), false, 'a stale answer never revives a read number');
    assert.equal(h.context.state.mainSeenRevision, 6);
    assert.equal(await h.api.markMainViewed(10), true);
    assert.equal(h.context.state.mainSeenRevision, 8, 'the clamped cursor the server confirmed');
    assert.equal(h.api.mainUnreadCount(), 2);
});

test('the start\'s landing on an unread Main waits under an open place, and is spent once Main is seen or read', () => {
    const landed = (h) => h.landings.length;
    const covered = harness({ revision: 9, seen: 6, page: 'files' });
    covered.api.observeMainRevision(9);
    assert.equal(landed(covered), 0, 'nothing lands off screen');
    covered.context.state.activePage = 'chat';
    covered.api.observeMainRevision(9);
    assert.equal(landed(covered), 1, 'and it was not spent there');
    covered.api.observeMainRevision(9);
    assert.equal(landed(covered), 1, 'the start opens Main once');
});

test('a failed write changes nothing', async () => {
    const h = harness({ revision: 10, seen: 6, answer: () => { throw new Error('offline'); } });
    assert.equal(await h.api.markMainViewed(10), false);
    assert.equal(h.context.state.mainSeenRevision, 6);
});

// A Project row's unread fact is the list's own (renderProjectsNav sets `_unread`, mergeProjectSeenRevisions clears
// it); a row it does not hold unread (one going away) is never revived. The ☰'s dot on Ouroboros's picture (the phone's
// places control, paintNavToggles) is now the one place that sums the Projects' unread: it is lit while any row the
// list counts is unread. The list module's own reads (`paint`, `unreadRows`) are stubbed at their seam; the rest is
// lifted from app.js and runs against this module state.
function listHarness({ host = {}, beyond = [], seen = {}, main = [90, 90], update = undefined } = {}) {
    const answers = [], paints = [];
    const mark = { dataset: { shape: 'none', hue: 'ink' }, hidden: true };
    const toggle = { attrs: {}, querySelector: (selector) => (selector === '.status-mark' ? mark : null),
        setAttribute(name, value) { this.attrs[name] = value; } };
    const context = vm.createContext({
        ...readAhead, markView, paintStatusMark, IDLE_SUMMARY, pictureOwner, beyond, paints,
        navState: { activeProjectId: null },
        state: { mainVisibleRevision: main[0], mainSeenRevision: main[1], mainSeenLoaded: true, activePage: 'files',
            projectSeenRevision: seen },
        navProjects: { hidden: true },
        document: { querySelectorAll: (selector) => (selector === '[data-mobile-nav-toggle]' ? [toggle] : []),
            documentElement: { dataset: { updateMark: update } } },  // update_status.js's word for the ☰
        closeProjectPanel() {}, syncNavigationState() {}, acknowledgeProjectAfterPaint() {}, acknowledgeMainAfterPaint() {},
        updateUnreadBadge() {}, rooms: { forget() {} },  // every read names the projects going away (room_retire.js)
        // This fixture observes which app events demand reconciliation and its applied effects;
        // project_history_ack.test.js also exercises the real reader's transport and timing.
        createSharedSeenReader: (apply) => () => { answers.push(apply); },
    });
    vm.runInContext(liftLine('let mainBaselineRevision') + liftLine('let mainOpening') + ['mainOnScreen', 'mainUnreadCount', 'observeMainRevision', 'enterMain',
        'renderProjectsNav', 'mergeMainSeenRevision', 'mergeProjectSeenRevisions',
        'paintProjectsNav', 'paintNavToggles', 'applySharedSeen'].map(lift).join('\n') + '\n' + liftLine('const awayMainUnread = ')
        + liftLine('const refreshSharedProjectSeen = ') + `
let knownProjectsJson = null, lastProjectRows = [];
const projectRooms = new Map(), projectActivityIndex = { aggregate: { owner: false } }, navToggleNames = new WeakMap();
const projectUnread = ${IS_UNREAD};
const projectsNav = { paint: () => paints.push('list'),
    unreadRows: () => [...lastProjectRows.filter((row) => row._unread), ...beyond.filter(projectUnread)] };
function patchProjectActivityMarkers() { paints.push('marks'); paintNavToggles(); }
globalThis.api = { renderProjectsNav, observeMainRevision, mainUnreadCount, rows: () => lastProjectRows,
    mainWaits: (waits) => { if (waits) projectRooms.set('1', { owner: true }); else projectRooms.delete('1'); paintNavToggles(); },
    projectsWait: (waits) => { projectActivityIndex.aggregate.owner = waits; paintNavToggles(); } };`, context);
    return {
        context, answers, paints, toggle, api: context.api,
        // Each row the list holds, by id: whether the list holds it unread.
        flags: () => Object.fromEntries(context.api.rows().map((row) => [row.id, row._unread])),
        // The dot on Ouroboros's picture, as painted.
        dot: () => (mark.hidden ? 'none' : `${mark.dataset.shape} ${mark.dataset.hue}`),
        // The host answers this client's oldest open read: as it stands now, or as an earlier read saw it.
        reply: (prefs = host) => answers.shift()(JSON.parse(JSON.stringify(prefs))),
    };
}

test('the Main-only unread count reconciles on every visible Project snapshot even without focus', () => {
    const h = listHarness({ main: [3, 2] });
    h.context.state.activePage = 'chat';
    h.context.navState.activeProjectId = 'p1';
    h.context.document.hasFocus = () => false;
    h.api.observeMainRevision(4);
    assert.deepEqual(h.flags(), {}, 'no Project unread row can trigger a second read');
    assert.equal(h.api.mainUnreadCount(), 2);
    assert.equal(h.answers.length, 1);
    h.reply({ main_seen_revision: 3 });
    assert.equal(h.api.mainUnreadCount(), 1);
    h.api.observeMainRevision(4);  // another device can read the same revision without a new arrival in Main
    assert.equal(h.answers.length, 1);
    h.reply({ main_seen_revision: 4 });
    assert.equal(h.api.mainUnreadCount(), 0);
    h.api.observeMainRevision(4);
    assert.equal(h.answers.length, 0, 'visible snapshots with neither missing nor unread cursors do not poll');
});

test("Main's new messages wait in the ☰ while a Project is the room chosen; a place over Main changes nothing there", () => {
    const h = listHarness({ main: [4, 2] }), name = () => h.toggle.attrs['aria-label'];
    for (const [page, project, said] of [['chat', null, 'Open navigation'], ['files', null, 'Open navigation'],
        ['chat', 'p1', 'Open navigation · new messages'], ['files', 'p1', 'Open navigation · new messages']]) {
        h.context.state.activePage = page;
        h.context.navState.activeProjectId = project;
        h.api.projectsWait(false);
        assert.equal(name(), said, `${page} over ${project || 'Main'}`);
    }
});

test("a Project row is unread by the same count as Main's number: its revision, its cursor, what was read ahead", () => {
    assert.ok(source.includes(`\nconst projectUnread = ${IS_UNREAD};\n`) && source.includes('isUnread: projectUnread,'));
    // The mark patch repaints the ☰ (its stub here does that alone).
    assert.match(lift('patchProjectActivityMarkers'), /\n {4}paintNavToggles\(\);\n/);
    const h = listHarness({ seen: { a: 1, b: 4, c: 0 } });
    h.api.renderProjectsNav([{ id: 'a', chat_id: 7311, visible_revision: 4 }, { id: 'b', chat_id: 7312, visible_revision: 4 },
        { id: 'c', chat_id: 7313, visible_revision: 2 }, { id: 'd', chat_id: 7314, visible_revision: 3, lifecycle: 'deleting' }],
    [7311, 7312, 7313, 7314]);
    assert.deepEqual(h.flags(), { a: true, b: false, c: true, d: false },
        'a and c pass their cursors, b is read, d is going away and is never held unread');
    assert.deepEqual(h.paints, ['list', 'marks']);
    assert.equal(h.dot(), 'dot unread', "an unread Project lights the dot on Ouroboros's picture");
    assert.equal(h.toggle.attrs['aria-label'], 'Open navigation · new messages');
    const read = listHarness({ seen: { b: 4 } });
    read.api.renderProjectsNav([{ id: 'b', chat_id: 7312, visible_revision: 4 },
        { id: 'd', chat_id: 7314, visible_revision: 3, lifecycle: 'deleting' }], [7312, 7314]);
    assert.deepEqual(read.flags(), { b: false, d: false });
    assert.equal(read.dot(), 'none', 'no Project unread, Main read: no dot');
    assert.equal(read.toggle.attrs['aria-label'], 'Open navigation');
    assert.equal(read.answers.length, 0, 'nothing unread asks after no other client');
    // Main's own wait lights the picture with no Project waiting, a Project's wait with Main at rest, and the
    // owner's move outranks new messages.
    for (const lit of [read, h]) {
        for (const waits of [lit.api.mainWaits, lit.api.projectsWait]) {
            waits(true);
            assert.deepEqual([lit.dot(), lit.toggle.attrs['aria-label']], ['dot owner', 'Open navigation · something waits for you']);
            waits(false);
        }
    }
    assert.deepEqual([read.dot(), h.dot()], ['none', 'dot unread']);
});

// A waiting update (update_status.js's html[data-update-mark], owner 8.12) lights the ☰ only where the shell shows no
// dot of its own: green for an offer, a caveat or a needed restart, red after a failure; its name says so.
test("a waiting update takes the ☰'s dot only where neither the owner's move nor new messages hold it", () => {
    const rows = [{ id: 'b', chat_id: 7312, visible_revision: 4 }];
    const paint = (options, unread = false) => {
        const h = listHarness({ seen: { b: unread ? 1 : 4 }, ...options });
        h.api.renderProjectsNav(rows, [7312]);
        return h;
    };
    const look = (h) => [h.dot(), h.toggle.attrs['aria-label']];
    assert.deepEqual(look(paint({ update: 'ok' })), ['dot ok', 'Open navigation · an update is waiting']);
    assert.deepEqual(look(paint({ update: 'warn' })), ['dot ok', 'Open navigation · an update is waiting']);
    assert.deepEqual(look(paint({ update: 'error' })), ['dot failed', 'Open navigation · the last update failed']);
    assert.deepEqual(look(paint({})), ['none', 'Open navigation']);
    assert.deepEqual(look(paint({ update: 'ok' }, true)), ['dot unread', 'Open navigation · new messages'],
        'new messages keep the one dot');
    const waits = paint({ update: 'error' });
    waits.api.projectsWait(true);
    assert.deepEqual(look(waits), ['dot owner', 'Open navigation · something waits for you'], "the owner's move keeps it");
    waits.api.projectsWait(false);
    assert.deepEqual(look(waits), ['dot failed', 'Open navigation · the last update failed']);
});

test('a message read in full in another room leaves the counts without moving a cursor', () => {
    readAhead.noteReadAhead({ read_ahead_revisions: { 1: [[42, 42]], 5551: [[4, 4]], 5552: [[4, 4]] } });
    try {
        const main = harness({ revision: 42, seen: 40 });
        assert.equal(main.api.mainUnreadCount(), 1);  // 41 still unread; 42 was read in its Project
        assert.equal(main.context.state.mainSeenRevision, 40);
        const seen = { nova: 1, mira: 3 };
        const h = listHarness({ seen });
        h.api.renderProjectsNav([{ id: 'nova', chat_id: 5551, visible_revision: 4 },
            { id: 'mira', chat_id: 5552, visible_revision: 4 }], [5551, 5552]);
        assert.deepEqual(h.flags(), { nova: true, mira: false }, "Nova's p1 and p2 stay unread, its m3 read in Main; "
            + "Mira's one new message was read there too");
        assert.deepEqual(seen, { nova: 1, mira: 3 }, 'no cursor moved');
    } finally {
        readAhead.noteReadAhead({ read_ahead_revisions: {} });  // answers join (read_ahead.js): this resets nothing, later cases use other revisions
    }
});

test("another client's read reaches this one at its next state snapshot, a late older answer taking nothing back", async () => {
    // The host as both clients share it: one client posts its shared read there; this client only polls state.
    const host = { main_seen_revision: 70, project_seen_revision: { nova: 1, mira: 3 }, read_ahead_revisions: {} };
    const h = listHarness({ host, seen: { nova: 1, mira: 3 }, main: [72, 70] });
    h.api.renderProjectsNav([{ id: 'nova', chat_id: 7302, visible_revision: 4 },
        { id: 'mira', chat_id: 7305, visible_revision: 4 },
        { id: 'gone', chat_id: 7306, visible_revision: 3, lifecycle: 'deleting' }], [7302, 7305, 7306]);
    assert.deepEqual([h.api.mainUnreadCount(), h.flags()], [2, { nova: true, mira: true, gone: false }]);
    const stale = JSON.parse(JSON.stringify(host));  // what an earlier read saw, before the other client read
    h.reply();  // the list's own read, answered before the other client read: nothing moves
    await flush();
    assert.deepEqual(h.flags(), { nova: true, mira: true, gone: false });
    h.paints.length = 0;
    // The other client read m3 (Main 72, Nova 4) and all of Mira.
    Object.assign(host, { read_ahead_revisions: { 1: [[72, 72]], 7302: [[4, 4]] }, project_seen_revision: { nova: 1, mira: 4 } });
    h.api.observeMainRevision(72);  // an ordinary snapshot: nothing new, Main still shows unread
    assert.equal(h.answers.length, 1, 'a snapshot that still shows unread reads the shared cursors again');
    h.reply();
    await flush();
    assert.deepEqual([h.api.mainUnreadCount(), h.flags()], [1, { nova: true, mira: false, gone: false }],
        'm3 read once and Mira read whole; p1, p2 and 71 stay; the row going away is not revived');
    assert.deepEqual(h.paints, ['list', 'marks'], 'a row read elsewhere repaints the list');
    h.paints.length = 0;
    h.api.observeMainRevision(72);
    h.reply(stale);  // an older answer arriving last
    await flush();
    assert.deepEqual([h.api.mainUnreadCount(), h.flags(), h.context.state.projectSeenRevision],
        [1, { nova: true, mira: false, gone: false }, { nova: 1, mira: 4 }], 'it takes nothing back');
});

test("a snapshot showing only a Project unread reads another client's record as well", async () => {
    const host = { main_seen_revision: 90, project_seen_revision: { vega: 2 }, read_ahead_revisions: { 7303: [[3, 5]] } };
    const h = listHarness({ host, seen: { vega: 2 } });
    h.api.renderProjectsNav([{ id: 'vega', chat_id: 7303, visible_revision: 5, lifecycle: 'active' }], [7303]);
    assert.deepEqual([h.flags(), h.dot()], [{ vega: true }, 'dot unread']);  // 3, 4 and 5, as this client knows
    assert.equal(h.answers.length, 1, 'Main shows nothing unread: the Project row alone reads the shared cursors again');
    h.paints.length = 0;
    h.reply();  // the other client read 3 to 5 in Main
    await flush();
    assert.deepEqual(h.flags(), { vega: false }, 'the row is read');
    assert.deepEqual(h.paints, ['list', 'marks'], 'and the list is painted again');
    assert.equal(h.dot(), 'none', "the dot on Ouroboros's picture goes with the last unread Project");
    assert.equal(h.toggle.attrs['aria-label'], 'Open navigation');
});

test("a room beyond the feed counts and asks after another client's read though the feed shows nothing unread", async () => {
    const host = { main_seen_revision: 90, project_seen_revision: { old: 3 }, read_ahead_revisions: {} };
    const old = { id: 'old', chat_id: 7304, visible_revision: 3 };
    const h = listHarness({ host, beyond: [old], seen: { old: 1 } });
    h.api.renderProjectsNav([{ id: 'vega', chat_id: 7303, visible_revision: 0, lifecycle: 'active' }], [7303, 7304]);
    assert.deepEqual([h.flags(), h.dot()], [{ vega: false }, 'dot unread'],
        'revisions 2 and 3 of the room a complete list showed light the dot');
    assert.equal(h.answers.length, 1, 'that room alone reads the shared cursors again');
    h.paints.length = 0;
    h.reply();
    await flush();
    assert.equal(h.context.state.projectSeenRevision.old, 3, "the other client's cursor is this one's");
    assert.deepEqual(h.paints, ['marks'], 'no held row changed: the marks alone are painted again');
    assert.equal(h.dot(), 'none', 'and the room beyond the feed reads as read');
});

// Main shown from elsewhere, or pressed again (DESIGN "Unread"; #2911 composed with the return rule of 3 Nov 2026).
// Shown from another page Main comes back from away in the navigation sync (`syncMainLifetime`), and that is a return:
// chat.js `resume` puts it as it was left (following: lands on what came; in older history: stays, ↓ marked, unread).
// Pressed again while it is the page shown, it is an opening that lands an unread Main. A Project opening over Main
// lands its own room.
// `sheet`: the place opened as a phone's sheet, under which the rooms rest; under a window they go on living.
function pageHarness({ unread = 0, page = 'files', project = null, sheet = false } = {}) {
    const claims = [];
    let placeOpen = page !== 'chat';
    const context = vm.createContext({
        state: { activePage: page },
        navState: { activeProjectId: project, mobileDrawerOpen: false },
        beforePageLeaveHandlers: [],
        // chat.js: `showLatest` goes to the present (with `arrive`, onto what came); `resume` is a return, as left.
        mainChat: { showLatest(options) { claims.push(options?.arrive === true ? 'land' : 'latest'); },
            resume(arrive) { claims.push(['resume', arrive]); }, closeOver() {}, ws: { paused: sheet && page !== 'chat' } },
        // The window over the rooms (place_window.js).
        placeWindow: { show(next) { placeOpen = next !== 'chat'; }, takeFocus() {}, letGo() {}, covers: () => placeOpen, asSheet: () => sheet },
        supersedeLandings() {},
        rooms: { suspend(room) { room.ws.paused = true; }, restore(room) { room.ws.paused = false; }, cover() {},
            forgetShownSelections(others, options) { context.forgottenSelections += 1; context.forgetOptions = options; } },
        // page_places.js: the page going reads its scrolls still waiting for their frame (commitPage).
        restorePlaces: { take() {} },
        projectInstances: new Map(),
        forgottenSelections: 0,
        roomCoversMain: () => true,
        document: { hidden: false, querySelectorAll: () => [], getElementById: () => ({ classList: { add() {} } }) },
        pageNavigation: { go: async (_key, commit) => { commit(() => context.turned()); return true; } }, turned() {},
        isDoorId, settingsAddress,
        window: { dispatchEvent() {} },
        CustomEvent: class { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
        updateUnreadBadge() {}, acknowledgeMainAfterPaint() {},
        syncNavigationState() { context.syncMainLifetime(); },
        // Its own return to Main is project_history_ack.test.js's; here it says only that it closed.
        closeProjectPanel(options) {
            if (context.navState.activeProjectId && !options?.reveal) claims.push('closed');
            context.navState.activeProjectId = null;
        },
        mainUnreadCount: () => unread,
    });
    vm.runInContext(`${['showPage', 'commitPage', 'mainOnScreen', 'enterMain', 'roomsOnScreen', 'underProject', 'covered', 'mayLive', 'coverRooms',
        'syncMainLifetime'].map(lift).join('\n')}
        Object.assign(globalThis, { show: showPage, syncMainLifetime, enterMain });`, context);
    return { context, claims };
}

test('Main shown from under a sheet is a return: chat.js `resume` puts it as left, unread on what came', async () => {
    const unread = pageHarness({ unread: 2, sheet: true });
    await unread.context.show('chat');
    assert.deepEqual(unread.claims, [['resume', true]], 'one claim, the return: no landing over a place left in older history');
    assert.equal(unread.context.mainChat.ws.paused, false, 'and Main is back from away');
    const read = pageHarness({ sheet: true });
    await read.context.show('chat');
    assert.deepEqual(read.claims, [['resume', false]], 'a read Main returns as left');
    const opening = pageHarness({ unread: 2, sheet: true });
    await opening.context.show('chat', { closeProject: false, sync: false });  // as openProjectPanel shows the page
    assert.deepEqual(opening.claims, [], 'a Project opening over Main: Main returns when it is shown again');
    const leaving = pageHarness({ unread: 2, page: 'chat', sheet: true });
    await leaving.context.show('settings');
    assert.deepEqual(leaving.claims, [], 'a place opened while Main has news claims nothing for Main');
    assert.equal(leaving.context.mainChat.ws.paused, true, 'Main under a sheet is away');
});

test('under a window Main goes on living: it closes with no return and no landing, news or none', async () => {
    for (const unread of [0, 2]) {
        const { context, claims } = pageHarness({ unread, page: 'chat' });
        await context.show('settings');
        assert.equal(context.mainChat.ws.paused, false, 'it hears and draws what comes');
        await context.show('files');
        await context.show('chat', { closeProject: false });  // as every way of closing the window commits it (leavePlace)
        assert.deepEqual([claims, context.mainChat.ws.paused], [[], false], 'the feed stands as if the window had never been');
    }
});

test('a place opens in one order: what lies over the app closes, the rooms are covered, the window, the returns, the place hears, the focus', async () => {
    // room_retire.js `cover` keeps a room's selection, which ends in WebKit as the focus goes; told twice, it does nothing.
    const { context, claims } = pageHarness({ page: 'chat', project: 'nova' }), order = [], room = (id) => ({ closeOver: () => order.push([id, 'closes']) });
    context.projectInstances.set('nova', Object.assign(room('nova'), { id: 'nova' }));
    Object.assign(context.mainChat, room('main'));
    context.rooms.cover = (each, covered) => order.push([each.id || 'main', covered]);
    context.window.dispatchEvent = (event) => order.push(['shown', event.detail?.page]);
    context.turned = () => order.push(['returns']);
    const { show } = context.placeWindow;
    Object.assign(context.placeWindow, { show: (page) => { order.push(['window', page]); show(page); }, takeFocus: () => order.push(['focus']), letGo: () => order.push(['the place left lets go']) });
    context.supersedeLandings = () => order.push(['landings end']);
    context.updateUnreadBadge = () => order.push(['a count of the list']);  // the navigation sync paints it, once
    await context.show('settings');
    assert.deepEqual(order.splice(0), [['main', 'closes'], ['nova', 'closes'], ['main', true], ['nova', true], ['window', 'settings'], ['returns'],
        ['shown', 'settings'], ['landings end'], ['focus']]);
    assert.deepEqual([context.navState.activeProjectId, claims], ['nova', []], 'the open Project stays under it');
    await context.show('files');
    assert.deepEqual(order.splice(0), [['the place left lets go'], ['main', true], ['nova', true], ['window', 'files'], ['returns'], ['shown', 'files'],
        ['landings end'], ['focus']], 'another place takes its room in the same window');
    await context.show('chat', { closeProject: false });
    assert.deepEqual(order, [['the place left lets go'], ['window', 'chat'], ['returns'], ['shown', 'chat']],
        'closed, the rooms hear nothing before the window has gone, and nothing of theirs takes the focus here');
});

test("Main pressed again while shown (its row) lands what came; read, under a Project, or for a task's place it does not", async () => {
    const pressed = pageHarness({ unread: 2, page: 'chat' });
    await pressed.context.show('chat');
    assert.deepEqual(pressed.claims, ['land'], 'no page change, so no return: the landing alone');
    const read = pageHarness({ page: 'chat' });
    await read.context.show('chat');
    assert.deepEqual(read.claims, [], 'a read Main keeps its reader where it is');
    const covered = pageHarness({ unread: 2, page: 'chat', project: 'p1' });
    await covered.context.show('chat');
    assert.deepEqual(covered.claims, ['closed'], 'the Project closes and Main returns from under it, not an opening');
    const task = pageHarness({ unread: 2, sheet: true });
    await task.context.show('chat', { reveal: true });
    assert.deepEqual(task.claims, [['resume', true]],
        "a task's place (ouro:open-task) lands nothing: Main comes back as left, and the reveal's own claim follows");
    const taskOverProject = pageHarness({ unread: 2, page: 'chat', project: 'p1' });
    await taskOverProject.context.show('chat', { reveal: true });
    assert.deepEqual(taskOverProject.claims, [], 'the Project closes for the reveal: it lands nothing of Main either');
});

// Every way onto Main but a reveal passes `enterMain`: the app's start and Main pressed again (`land`) and a
// notification land an unread Main on what came; a return (`return`, `window`) is chat.js `resume`, as it was left.
test('an opening and a notification land an unread Main; a return and a window shown again resume it as left', () => {
    const cases = [
        ['land', 2, ['land']], ['land', 0, []],
        ['notification', 2, ['land']], ['notification', 0, ['latest']],  // a notification leads to the present in any case
        ['return', 2, [['resume', true]]], ['return', 0, [['resume', false]]],
        ['window', 2, [['resume', true]]], ['window', 0, [['resume', false]]],
    ];
    for (const [how, unread, claims] of cases) {
        const h = pageHarness({ unread, page: 'chat' });
        let reads = 0;
        h.context.acknowledgeMainAfterPaint = () => { reads += 1; };
        h.context.enterMain(how);
        assert.deepEqual([h.claims, reads], [claims, 1], `${how}, ${unread ? 'unread' : 'read'}: offered its read too`);
    }
    const covered = pageHarness({ unread: 2, page: 'chat', project: 'p1' });
    let coveredReads = 0;
    covered.context.acknowledgeMainAfterPaint = () => { coveredReads += 1; };
    covered.context.enterMain('land');
    covered.context.enterMain();
    assert.deepEqual([covered.claims, coveredReads], [[['resume', false]], 0],
        'beside a Project Main is not the room on screen: nothing lands and nothing is read');
});

// Owner 2026-12-10: a hidden window suspends no room. Main shown in it stays live (chat.js reconciles it quietly once
// shown); Main away for another reason waits for the window to come back, which brings it back as a window return.
test('a hidden window leaves Main live, and only a Main already away returns when the window is shown', () => {
    for (const [covered, expected] of [[false, [[], []]], [true, [['window'], [['resume', true]]]]]) {
        const h = pageHarness({ unread: 2, page: 'chat', project: covered ? 'p1' : null });
        const hows = [], suspended = [], restored = [];
        let stateReads = 0;
        const enter = h.context.enterMain;
        h.context.enterMain = (how) => { hows.push(how); enter(how); };
        const { suspend, restore } = h.context.rooms;
        h.context.rooms.suspend = (room, ...rest) => { suspended.push(rest); suspend(room); };
        h.context.rooms.restore = (room) => { if (room) { restored.push(room); restore(room); } };
        h.context.roomCoversMain = () => covered;
        if (covered) h.context.mainChat.ws.paused = true;
        vm.runInContext(liftBlock("document.addEventListener('visibilitychange'"), Object.assign(h.context, {
            document: Object.assign(h.context.document, { addEventListener: (type, listener) => { h.context.shown = listener; } }),
            refreshProjectsNav: () => { stateReads += 1; },
        }));
        h.context.document.hidden = true;
        h.context.shown();
        h.context.syncNavigationState();  // a projects-list repaint while still hidden
        assert.equal(h.context.mainChat.ws.paused, covered, 'hidden, Main stays as it was');
        assert.equal(suspended.filter(([under]) => under !== 'room').length, 0, 'no window suspension exists any more');
        assert.equal(stateReads, 0, 'hidden, the page reads no state');
        if (covered) h.context.navState.activeProjectId = null;  // the Project went away while the window was hidden
        h.context.document.hidden = false;
        h.context.shown();
        assert.deepEqual([hows, h.claims], expected, covered ? 'away, it comes back as a window return' : 'live, nothing to bring back');
        assert.equal(h.context.mainChat.ws.paused, false);
        assert.equal(stateReads, 1, 'shown again, the page reads its state once');
        assert.equal(h.context.forgottenSelections, 1, 'shown again, the live selection is the rooms\' own');
        assert.equal(h.context.forgetOptions?.keepCovered, true, 'a room a layer still covers keeps its copy');
    }
});

test('a window shown again brings the open Project back, over Main or beside it, but not from its rest under a sheet', () => {
    for (const [page, covers, back, mainAway, sheet] of [['chat', false, ['nova'], false], ['chat', true, ['nova'], true],
        ['settings', false, ['nova'], false], ['settings', false, [], true, true]]) {
        const h = pageHarness({ page, project: 'nova', sheet }), restored = [];
        h.context.projectInstances.set('nova', { id: 'nova' });
        h.context.roomCoversMain = () => covers;
        h.context.mainChat.ws.paused = false;
        h.context.rooms.restore = (room) => { if (room) restored.push(room.id); };
        vm.runInContext(liftBlock("document.addEventListener('visibilitychange'"), Object.assign(h.context, {
            document: Object.assign(h.context.document, { addEventListener: (type, listener) => { h.context.shown = listener; } }),
            refreshProjectsNav() {},
        }));
        for (const hidden of [true, false]) { h.context.document.hidden = hidden; h.context.shown(); }
        assert.deepEqual([restored, h.context.mainChat.ws.paused], [back, mainAway], `${page}${sheet ? ' as a sheet' : ''}, ${covers ? 'covering' : 'beside'} Main`);
    }
});

// A notification is an explicit destination (DESIGN "History edges"): Main opens on what came, a Project at its latest.
test('a notification opens Main on what came and a Project at its latest, outranking where each was left', async () => {
    const shown = [], entered = [], opened = [];
    let activation = null;
    const context = vm.createContext({
        getNotifier: () => ({ configure: ({ onActivate }) => { activation = onActivate; } }),
        createNotificationActivation: (handlers) => handlers,
        showToast() {}, fetchJson: async () => ({}),
        showPage: async (...args) => { shown.push(args); return true; },
        enterMain: (how) => entered.push(how),
        openProjectPanel: (project, options) => opened.push([project.id, options]),
        closeNotificationReaders() {}, pageNavigation: { capture: () => 'the place left' },
    });
    vm.runInContext('let projectNavigationGeneration = 4; globalThis.goOn = () => { projectNavigationGeneration += 1; };\n' + liftBlock('getNotifier().configure('), context);
    await activation.openMain();
    assert.deepEqual([shown, entered], [[['chat']], ['notification']]);
    await activation.openProject({ id: 'p1' }, { taskId: 't1' });
    assert.deepEqual(JSON.parse(JSON.stringify(opened)), [['p1', { taskId: 't1', latest: true }]]);
    const left = activation.capture();
    assert.deepEqual([left.origin, left.current()], ['the place left', true]);
    context.goOn();
    assert.equal(left.current(), false, 'any navigation since the press outranks its answer');
});

test("a task opened in Main (ouro:open-task) shows Main as a reveal, never as an opening", async () => {
    const listeners = {}, shown = [];
    const revealed = [];
    const context = vm.createContext({
        window: { addEventListener: (type, listener) => { listeners[type] = listener; } },
        showPage: async (...args) => { shown.push(args); return false; },  // stop there: the reveal is another test's
        pageNavigation: { capture: (door) => `left at ${door}` },
        state: { activePage: 'chat' }, revealQuotedSource: async (...args) => { revealed.push(args); return { state: 'found' }; }, showToast() {}, tr: (_k, s) => s,
    });
    vm.runInContext(liftBlock("window.addEventListener('ouro:open-task'"), context);
    await listeners['ouro:open-task']({ detail: { task_id: 't1', chat_id: 1, opener: 'its row' } });
    assert.deepEqual(JSON.parse(JSON.stringify(shown)), [['chat', { reveal: true, origin: 'left at its row' }]], 'its return is held at the press, by the pressed door');
    await listeners['ouro:open-task']({ detail: { task_id: 't2', chat_id: 7, opener: 'its row' } });
    assert.deepEqual([shown.length, revealed.map(([address, chat, , , , origin]) => [address, chat, origin])], [1, [['task:t2', 7, 'left at its row']]],
        'a Project shows only after two reads: the same return waits for it');
});
