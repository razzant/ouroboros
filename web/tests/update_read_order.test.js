// The update status has three readers on one page: the version row (update_status.js), the Updates page (updates.js)
// and the Dashboard's closed Updates row (dashboard.js), which says what the other two read. These orders of ordinary
// answers run through the real three, wired as app.js wires them, over a fake server that answers when the test says.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { initDashboard } from '../modules/dashboard.js';
import { hostLivePage, settingsShows } from '../modules/live_pages.js';
import { forgetSettingRows } from '../modules/settings_controls.js';
import { showToast } from '../modules/toast.js';
import { initUpdateStatus, updateReadTicket } from '../modules/update_status.js';
import { initUpdates } from '../modules/updates.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';

// The fixture's node has `after` only; a concluded attempt's facts are placed with `before`.
NodeStub.prototype.before ??= function before(node) { this.parentElement.insertBefore(node, this); };

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 8) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const gateway = () => response({ error: 'Bad gateway' }, 502);
// What a reader sees: a hidden section keeps its last words in the tree.
const visible = (node) => (node.hidden ? '' : node.children?.length ? (node._text || '') + node.children.map(visible).join('') : node.textContent);

// The server's own shapes (ouroboros/gateway/control.py _managed_update_payload over supervisor/git_ops_updates.py).
const status = (channel, facts = {}) => ({ update_channel: channel, current_version: '7.13.3', latest_version: '', official_tags: [],
    available: false, safe_to_apply: false, check_ok: null, warnings: [], dirty: false, local_changes: 'absent',
    update_tx: { active: false }, update_progress: {}, letter: null, ...facts });
const unchecked = (channel, facts = {}) => status(channel, { warnings: ['official_status_requires_check'], ...facts });
const current = (channel, facts = {}) => status(channel, { checked_at: '2026-12-06T12:00:00Z', ...facts });
const offer = (channel, facts = {}) => current(channel, { latest_version: '7.14.0', available: true, safe_to_apply: true, behind: 3, ...facts });
// A passive read whose `git status` failed before the cache was read (HTTP 200): the channel's name, the version, the
// attempt and the letter the gateway adds to it; no check, no stamp and nothing of the checkout's local changes.
const gitFailed = (channel, facts = {}) => {
    const { local_changes: _unread, ...read } = status(channel, { ahead: 0, behind: 0, dirty_count: 0, warnings: ['status_error:fatal: Unable to create index.lock'], ...facts });
    return read;
};

const WAITING = 'An update is waiting for a restart to finish';
const CHECKING = 'Checking the update and dependencies…';
const RECOVERY = 'An update attempt stopped mid-flight and needs recovery';
const RESTART = 'The update needs a restart that could not be requested automatically';
const OLD_WORDS = /old-press|OLD_CHECK_REASON|This check found|Description is up to date|No new update to describe|Description requested/;
const OLD_REPLY = new RegExp(`${OLD_WORDS.source}|v7\\.13\\.9-old`);

/** The app's three readers over one socket and one server. Every status read waits in `asked` (in the order the
 *  page sent them) until the test answers it; `cue()` is the socket's progress notice, which both readers follow. */
function start(t, { channel = 'qa', first = null, settings = true, visualViewport } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const { mount, routes, window, document } = env;
    window.visualViewport = visualViewport;
    document.documentElement = Object.assign(new NodeStub('html'), { clientWidth: 1280, clientHeight: 800 });
    const handlers = new Map();
    let connected = true;
    const ws = { send() {}, isConnected: () => connected,
        on(type, fn) { handlers.set(type, [...(handlers.get(type) || []), fn]); return () => handlers.set(type, handlers.get(type).filter((each) => each !== fn)); },
        emit(type, data = {}) {
            if (type === 'open' || type === 'close') connected = type === 'open';
            for (const fn of handlers.get(type) || []) fn(data);
        } };
    // /api/settings as the server answers it: a read gives the stored channel with its token, a save stores it and
    // answers the receipt. `elsewhere` is another window's save; without `settings` no read of it answers.
    const stored = { OUROBOROS_UPDATE_CHANNEL: channel };
    let token = 0;
    routes.set('/api/settings', (_url, init = {}) => {
        if (init.method !== 'POST' && !settings) return response({ error: 'starting' }, 503);
        if (init.method !== 'POST') return response({ ...stored, _meta: { effects: {}, tokens: { OUROBOROS_UPDATE_CHANNEL: `c@${token}` } } });
        const old = stored.OUROBOROS_UPDATE_CHANNEL;
        stored.OUROBOROS_UPDATE_CHANNEL = JSON.parse(init.body).OUROBOROS_UPDATE_CHANNEL;
        return response({ status: 'saved', changes: { OUROBOROS_UPDATE_CHANNEL: { old, new: stored.OUROBOROS_UPDATE_CHANNEL, token: `c@${token += 1}` } } });
    });
    const asked = [];
    routes.set('/api/update/status', () => (first ? Promise.resolve(response(first)) : new Promise((resolve) => asked.push(resolve))));
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const drawerScrim = Object.assign(new NodeStub(), { id: 'nav-drawer-backdrop', hidden: true });
    mount.append(drawerScrim);
    const foot = new NodeStub(); foot.className = 'sidebar-foot-meta'; mount.append(foot);
    const version = new NodeStub('span'); version.id = 'nav-version'; version.textContent = '7.13.3'; foot.append(version);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'updates' };
    // web/app.js: the Dashboard, the Updates page in its panel answering the row, then the version row noting its status.
    const dashboard = initDashboard({ state, ws });
    const panel = dashboard.page.querySelector('#dashboard-panel-updates');
    initUpdates({ state, ws, mount: panel, onTabAnswer: (answer) => dashboard.setTabAnswer('updates', answer) });
    let headerRead;
    const header = initUpdateStatus({ ws, onStatus(status, options) {
        headerRead = { status, ...options };
        dashboard.noteUpdateStatus(status, options);
    } });
    t.after(() => {
        const previous = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window, document });
        try { header.dispose(); dashboard.destroy(); } finally { Object.assign(globalThis, previous); }
    });
    const tab = dashboard.page.querySelector('[data-dashboard-tab="updates"]');
    const primary = panel.querySelector('#btn-update-primary');
    const updates = panel.querySelector('#page-updates');
    primary.getBoundingClientRect = () => ({ left: 30, right: 180, top: 100, bottom: 140, width: 150, height: 40 });
    updates.getBoundingClientRect = () => ({ left: 0, right: 1280, top: 0, bottom: 800 });
    // A wide window: the list beside the open page, which has a box while the Dashboard is the page shown. `narrow`
    // makes it one column, whose list shows no page until a row opens one as a level.
    let wide = true;
    const paneBox = () => (state.activePage === 'dashboard' && (wide || dashboard.page.dataset.sectionView === 'page') ? [{ width: 1, height: 1 }] : []);
    dashboard.page.getBoundingClientRect = () => ({ width: wide ? 1280 : 320 });
    dashboard.page.querySelector('.dashboard-panels').getClientRects = paneBox;
    panel.getClientRects = () => (panel.hidden ? [] : paneBox());
    const app = { ...env, state, ws, asked, dashboard, header, panel, primary, drawerScrim, headerRead: () => headerRead,
        row: () => tab.querySelector('[data-dashboard-answer]').textContent,
        summary: () => panel.querySelector('#updates-summary').textContent,
        action: () => (primary.hidden ? '' : `${primary.dataset.action}${primary.disabled ? ' (held)' : ''}`),
        shown: () => visible(panel),
        said: () => visible(panel) + document.body.textContent,
        tags: () => panel.querySelector('#updates-official-tags').textContent,
        pill: () => { const pill = mount.querySelector('#update-pill'); return pill && !pill.hidden ? pill.textContent : ''; },
        posts: (url) => env.calls.filter((each) => each === url).length,
        open: async () => { dashboard.activateTab('updates'); await settle(); },
        close: () => dashboard.activateTab('costs'),
        answer: async (reply, body, code = 200) => { reply(response(body, code)); await settle(); },
        // The header's first read is out from its start; the page reads when its tab is shown.
        async boot(seen, page = seen) {
            await settle();
            if (first) return;
            await app.answer(asked.shift(), seen);
            window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
            await settle();
            await app.answer(asked.shift(), page);
        },
        // One progress notice: the page asks, then the version row (the order app.js subscribed them).
        async cue() { ws.emit('update_progress_changed'); await settle(); return { page: asked.shift(), row: asked.shift() }; },
        async askRow() { void header.refresh(); await settle(); return asked.shift(); },
        async press(node = primary) { const done = node.fire('click', { target: node }); await settle(); return done; },
        checkVersion: async () => { mount.querySelector('#nav-version-check').dispatchEvent({ type: 'click' }); await settle(); },
        async confirm() { const dialog = document.body.querySelector('.confirm-dialog-backdrop'); await dialog.fire('click', { target: dialog.querySelector('[data-confirm-ok]') }); await settle(); },
        language: () => window.dispatchEvent(new CustomEvent('ouro:language-changed')),
        marked: () => panel.querySelectorAll('[data-setting-value]').filter((choice) => choice.getAttribute('aria-pressed') === 'true').map((choice) => choice.dataset.settingValue).join(),
        choose: async (value) => { const card = panel.querySelector('[data-updates-settings]'); await card.fire('click', { target: card.querySelectorAll('[data-setting-value]').find((choice) => choice.dataset.settingValue === value) }); await settle(); },
        elsewhere(value) { stored.OUROBOROS_UPDATE_CHANNEL = value; token += 1; },
        narrow() { wide = false; },
        // web/app.js commitPage: the page shown changes and says so; the sidebar's Dashboard row then presses it again,
        // and a door to one of its pages (`jump`) names that page instead.
        async go(page, jump = '') {
            state.activePage = page;
            window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page, reveal: false } }));
            if (jump) dashboard.activateTab(jump); else if (page === 'dashboard') dashboard.pressedAgain();
            await settle();
        },
        openRow: async () => { const list = dashboard.page.querySelector('.dashboard-tabs'); await list.fire('click', { target: tab }); await settle(); },
    };
    return app;
}

test('the harness wires the three readers as app.js does, and a progress notice makes both of them read', async (t) => {
    const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
    assert.match(source, /const tabAnswer = \(tab\) => \(answer\) => dashboardControls\.setTabAnswer\(tab, answer\);\ninitUpdates\(\{ \.\.\.ctx, mount: document\.getElementById\('dashboard-panel-updates'\), onTabAnswer: tabAnswer\('updates'\) \}\);/);
    assert.match(source, /initUpdateStatus\(\{ \.\.\.ctx, onStatus: dashboardControls\.noteUpdateStatus \}\);/);
    assert.ok(source.indexOf('dashboardControls = initDashboard(') < source.indexOf('initUpdates({') && source.indexOf('initUpdates({') < source.indexOf('initUpdateStatus({'));
    const app = start(t);
    await app.boot(current('qa'));
    const { page, row } = await app.cue();
    assert.equal(app.asked.length, 0, 'one read each');
    // A read that failed is no one else's news, so it shows whose request was asked first; a whole one is every reader's at once.
    await app.answer(page, { error: 'starting' }, 503);
    assert.deepEqual([app.summary(), app.pill()], ['Could not refresh update status.', ''], 'the first asked is the page\'s');
    await app.answer(row, offer('qa'));
    assert.deepEqual([app.summary(), app.pill()], ['Update available: 7.13.3 → 7.14.0', 'Update']);
});

test('official releases: a successful check that read the list replaces it, and an unread or failed read keeps it', async (t) => {
    const app = start(t);
    const releases = app.panel.querySelector('#updates-official-tags');
    // The page keeps a shown list by its element count, which the fixture's node lacks.
    Object.defineProperty(releases, 'childElementCount', { get: () => releases.children.length });
    // The gateway sends `official_tags` only with a successful check that read the list.
    const { official_tags: _none, ...cached } = offer('qa');
    const checked = (facts = {}) => ({ ...cached, check_ok: true, ...facts });
    const failed = { ...cached, check_ok: false, available: false, warnings: ['fetch_error:timed out'] };
    await app.boot(cached);
    const seen = [app.tags()];
    const check = async (body, code) => {
        app.routes.set('/api/update/check', response(body, code));
        await app.press(app.panel.querySelector('#btn-update-check'));
        while (app.asked.length) await app.answer(app.asked.shift(), cached); // a failed check's passive reread
        seen.push(app.tags());
    };
    await check(failed);
    await check(checked({ official_tags: [] }));
    await check(failed);
    await check(checked({ official_tags: [{ tag: 'v7.14.0', sha: 'f'.repeat(40) }] }));
    await check(failed);
    await check(checked());
    await check({ error: 'Bad gateway' }, 502);
    const { page, row } = await app.cue();
    await app.answer(page, cached);
    await app.answer(row, cached);
    await check(checked({ official_tags: [] }));
    assert.equal(app.posts('/api/update/check'), 8, 'every press sent its check');
    const unread = 'Run a check to load official releases.';
    const empty = 'No official releases found.';
    assert.deepEqual(seen.map((text) => (text.includes('v7.14.0') ? 'v7.14.0' : text)),
        [unread, unread, empty, empty, 'v7.14.0', 'v7.14.0', 'v7.14.0', 'v7.14.0', empty]);
});

// ---- (1) One installation attempt read by two readers ----------------------------------------------------------------

test('a transaction that passed its check, or stopped for recovery, is not taken back by a late answer that still read the check running; a fresh attempt still appears', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    app.close();
    // A reviewed resolution: the executor ended at its admission, so the attempt record no longer changes while the
    // transaction commits, checks (`pending`) and passes (`passed`), or stops when its rollback fails (`gate_blocked`).
    const attempt = (id, at) => ({ operation_id: `op-${id}`, active: false, result: 'assisted_started', stage: 'applying', outcome: '',
        started_at: `2026-12-06T12:${at}:00Z`, stage_started_at: `2026-12-06T12:${at}:30Z`, tx_attempt_id: `tx-${id}`, current_generation: true });
    const tx = (id, facts) => ({ active: true, phase: 'pending_boot_smoke', task_id: 'resolve-1', restart_required: false, attempt_id: `tx-${id}`, ...facts });
    const read = (id, at, facts) => offer('qa', { update_progress: attempt(id, at), update_tx: tx(id, facts) });
    const pending = read(7, 11, { pre_restart_smoke: 'pending' });
    const passed = read(7, 11, { pre_restart_smoke: 'passed' });
    const blocked = read(7, 11, { phase: 'gate_blocked', pre_restart_smoke: 'pending' });
    const seen = {};
    let asks = await app.cue();
    await app.answer(asks.page, pending);
    await app.answer(asks.row, passed);
    seen.inOrder = app.row();
    asks = await app.cue();
    await app.answer(asks.row, passed);
    await app.answer(asks.page, pending);
    seen.askedEarlierAnswersLate = app.row();
    asks = await app.cue();
    await app.answer(asks.page, passed);
    await app.answer(asks.row, pending);
    seen.askedLaterReadEarlier = app.row();
    // The late pending reply keeps the passed transaction without adding absent boot keys.
    assert.deepEqual(app.headerRead().status, passed);
    asks = await app.cue();
    await app.answer(asks.row, blocked);
    await app.answer(asks.page, pending);
    seen.stopped = app.row();
    assert.deepEqual(seen, { inOrder: WAITING, askedEarlierAnswersLate: WAITING, askedLaterReadEarlier: WAITING, stopped: RECOVERY });
    // The transaction ended and its record did not change: no step orders that reading, so the one asked later speaks.
    asks = await app.cue();
    const gone = offer('qa', { update_progress: attempt(7, 11) });
    await app.answer(asks.page, gone);
    await app.answer(asks.row, gone);
    assert.equal(app.row(), '7.13.3 → 7.14.0', 'a later reading whose transaction is gone ends the recovery words');
    // The next attempt's transaction is a new one: its running check is the row's.
    asks = await app.cue();
    await app.answer(asks.row, read(8, 31, { pre_restart_smoke: 'pending' }));
    await app.answer(asks.page, passed);
    assert.equal(app.row(), CHECKING, 'a fresh transaction appears, and the attempt before it does not return');
    asks = await app.cue();
    const done = current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:40:00Z', update_progress:
        { ...attempt(8, 31), outcome: 'applied', outcome_at: '2026-12-06T12:39:00Z' } });
    await app.answer(asks.page, done);
    await app.answer(asks.row, done);
    await app.open();
    assert.equal(app.asked.length, 1, 'the opened page reads once');
    await app.answer(app.asked.shift(), done);
    assert.deepEqual([app.row(), app.summary(), app.pill()], ['Up to date · 7.14.0', 'Up to date · 7.14.0', '']);
});

test('a recovery snapshot with no readable attempt, asked before a running attempt was read, does not replace it; the same snapshot asked after it does', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    app.close();
    const running = offer('qa', { update_progress: { operation_id: 'op-2', active: true, stage: 'applying', current_generation: true,
        started_at: '2026-12-06T12:20:00Z', stage_started_at: '2026-12-06T12:21:00Z', tx_attempt_id: 'tx-2' } });
    const blocked = { update_tx: { active: true, phase: 'gate_blocked', task_id: '', restart_required: false } };
    const unreadable = offer('qa', { ...blocked, update_progress: { operation_id: 'state_unreadable', active: false, outcome: 'unknown',
        reason: 'state_unreadable', current_generation: false } });
    const seen = [];
    for (const old of [unreadable, offer('qa', blocked)]) {
        const asks = await app.cue();
        await app.answer(asks.row, running);
        await app.answer(asks.page, old);
        seen.push(app.row());
    }
    assert.deepEqual(seen, ['Applying the update…', 'Applying the update…'], 'the read asked first answered last');
    const asks = await app.cue();
    await app.answer(asks.page, running);
    await app.answer(asks.row, unreadable);
    assert.equal(app.row(), RECOVERY, 'a recovery read after the attempt is not lost');
    const after = await app.cue();
    const rolledBack = current('qa', { update_progress: { ...running.update_progress, active: false, result: 'failed', outcome: 'rolled_back',
        outcome_at: '2026-12-06T12:25:00Z' } });
    await app.answer(after.page, rolledBack);
    await app.answer(after.row, rolledBack);
    assert.equal(app.row(), 'Up to date · 7.13.3', 'the concluded attempt ends the recovery words');
});

for (const how of ['a page read already out', 'a reopened tab', 'a reconnect']) {
    test(`Apply answered "restart required": ${how} keeps Restart now; a read asked after it says what the server holds, and its confirmed outcome ends it`, async (t) => {
        const app = start(t);
        const { routes } = app;
        await app.boot(offer('qa', { check_ok: true }));
        const plan = { available: true, kind: 'clean', base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40), local_dirty_count: 0 };
        routes.set('/api/update/preflight', response({ merge_plan: plan }));
        let applied;
        routes.set('/api/update/apply', () => new Promise((resolve) => { applied = resolve; }));
        assert.equal(app.action(), 'update');
        const pressed = app.press();
        await settle();
        await app.confirm();
        assert.equal(app.summary(), 'Applying the update…');
        const running = { operation_id: 'op-9', active: true, stage: 'applying', current_generation: true, tx_attempt_id: 'tx-9',
            started_at: '2026-12-06T12:30:00Z', stage_started_at: '2026-12-06T12:30:10Z' };
        const ended = { ...running, active: false, result: 'restart_required', restart_required: true };
        const holds = offer('qa', { update_progress: ended, update_tx: { active: true, phase: 'pending_boot_smoke', task_id: '',
            restart_required: true, attempt_id: 'tx-9', pre_restart_smoke: 'passed' } });
        // The executor's first notice: both readers ask while the apply runs, and are answered only after its reply.
        const during = how === 'a page read already out' ? await app.cue() : null;
        applied(response({ status: 'restart_required' }));
        await pressed;
        await settle();
        const restart = ['restart', `${RESTART}.`];
        const seen = { told: [app.action(), app.summary()] };
        if (during) {
            await app.answer(during.page, offer('qa', { update_progress: running }));
            await app.answer(during.row, offer('qa', { update_progress: running }));
        } else if (how === 'a reopened tab') {
            app.close();
            await app.open();
        } else {
            app.ws.emit('open', { previouslyConnected: true });
            await settle();
        }
        seen.readOut = [app.action(), app.summary()];
        app.close();
        seen.closed = app.row();
        await app.open();
        while (app.asked.length) await app.answer(app.asked.shift(), holds);
        seen.durable = [app.action(), app.summary()];
        assert.deepEqual(seen, { told: restart, readOut: restart, closed: RESTART, durable: restart });
        // After the restart the next generation concludes the attempt: nothing of the local answer is left.
        const asks = await app.cue();
        const done = current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:45:00Z', update_progress:
            { ...ended, outcome: 'applied', outcome_at: '2026-12-06T12:44:00Z', current_generation: false } });
        await app.answer(asks.page, done);
        await app.answer(asks.row, done);
        assert.deepEqual([app.summary(), app.action().startsWith('restart')], ['Up to date · 7.14.0', false]);
        app.close();
        assert.equal(app.row(), 'Up to date · 7.14.0');
    });
}

// ---- (2) A first explicit check that failed -----------------------------------------------------------------------------

for (const failed of ['page', 'version row']) {
    test(`a first check that failed on the ${failed} is not taken back by the other reader's older read whose git status failed; a later check that succeeds replaces it`, async (t) => {
        const app = start(t);
        const { routes } = app;
        await app.boot(unchecked('qa'));
        routes.set('/api/update/check', gateway());
        routes.set('/api/update/description', gateway());
        // The other reader's passive read is out before the check is pressed, and answers after it failed.
        let old;
        if (failed === 'page') {
            old = await app.askRow();
            assert.equal(app.action(), 'describe');
            await app.press();
            await app.answer(app.asked.shift(), unchecked('qa')); // the press's own status read
        } else {
            const asks = await app.cue();
            old = asks.page;
            await app.answer(asks.row, unchecked('qa'));
            await app.checkVersion();
        }
        app.close();
        const seen = [app.row()];
        await app.answer(old, gitFailed('qa'));
        seen.push(app.row());
        app.language();
        seen.push(app.row());
        assert.deepEqual(seen, ['Could not check', 'Could not check', 'Could not check']);
        routes.set('/api/update/check', response(current('qa', { check_ok: true, checked_at: '2026-12-06T12:50:00Z' })));
        await app.checkVersion();
        assert.equal(app.row(), 'Up to date · 7.13.3', 'the later real check speaks');
    });
}

test('the open page keeps its failed first check through a passive read and a change of language, until a check succeeds', async (t) => {
    const app = start(t);
    const { routes } = app;
    await app.boot(unchecked('qa'));
    routes.set('/api/update/description', gateway());
    await app.press();
    await app.answer(app.asked.shift(), unchecked('qa')); // the press's own status read
    const failure = 'Could not check the official update channel.';
    const seen = [app.summary()];
    const asks = await app.cue();
    await app.answer(asks.page, unchecked('qa'));
    await app.answer(asks.row, unchecked('qa'));
    seen.push(app.summary());
    app.language();
    seen.push(app.summary(), app.row());
    assert.deepEqual(seen, [failure, failure, failure, 'Could not check']);
    routes.set('/api/update/description', response({ status: 'no_update', update: current('qa', { check_ok: true, checked_at: '2026-12-06T12:50:00Z' }) }));
    await app.press();
    await app.answer(app.asked.shift(), current('qa', { checked_at: '2026-12-06T12:50:00Z' }));
    app.language();
    assert.deepEqual([app.summary(), app.row()], ['Up to date · 7.13.3', 'Up to date · 7.13.3']);
});

// ---- (3) Check and describe while the channel is first named, or changes ---------------------------------------------

/** Check and describe pressed on the page; its reply waits. `knows`: which reader had named the channel (Stable): the
 *  page by its own reads (the settings' mark and the status), the version row by its status read. */
async function pressDescribe(t, knows) {
    const app = start(t, { channel: 'stable', settings: knows.page });
    const { routes } = app;
    await settle();
    await app.answer(app.asked.shift(), knows.row ? unchecked('stable') : { error: 'starting' }, knows.row ? 200 : 503);
    app.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    await settle();
    await app.answer(app.asked.shift(), knows.page ? unchecked('stable') : { error: 'starting' }, knows.page ? 200 : 503);
    let reply;
    routes.set('/api/update/description', () => new Promise((resolve) => { reply = resolve; }));
    assert.equal(app.action(), 'describe');
    const pressed = app.press();
    await settle();
    assert.equal(app.action(), 'describe (held)');
    return { app, pressed, reply: async (body, code = 200) => { reply(response(body, code)); await pressed; await settle(); } };
}
const oldReply = (outcome) => (outcome === 'unreadable' ? [{ error: 'Old receipt not readable', reason: 'task_status_unknown', task_id: 'old-press' }, 503]
    : [{ status: outcome, task_id: outcome === 'queued' ? 'old-press' : undefined,
        update: unchecked('stable', { check_ok: outcome === 'check_failed' ? false : true, warnings: outcome === 'check_failed' ? ['OLD_CHECK_REASON'] : [],
            checked_at: outcome === 'check_failed' ? undefined : '2026-12-06T11:00:00Z', official_tags: [{ tag: 'v7.13.9-old' }] }) }]);
const qaChecked = () => current('qa', { checked_at: '2026-12-06T12:05:00Z' });

for (const knows of [{ page: true, row: false }, { page: false, row: true }]) {
    for (const outcome of ['no_update', 'queued', 'check_failed', 'unreadable']) {
        test(`the channel changed in another window, known before only to the ${knows.page ? 'page' : 'version row'}: a late Check and describe (${outcome}) of the channel left says nothing, and the page in view reads the new channel once`, async (t) => {
            const { app, reply } = await pressDescribe(t, knows);
            // Another window chose QA. The version row's read names it: its first named reading, or a change from the
            // Stable it held. The page leaves what it held and reads; the old press answers while that read is out.
            app.elsewhere('qa');
            const reads = app.posts('/api/update/status');
            const row = await app.askRow();
            await app.answer(row, qaChecked());
            const named = [app.asked.length, app.summary()];
            await reply(...oldReply(outcome));
            const old = [OLD_REPLY.test(app.said()), app.tags().includes('old')];
            while (app.asked.length) await app.answer(app.asked.shift(), qaChecked());
            assert.deepEqual({ named, old: [...old, OLD_REPLY.test(app.said())], posts: app.posts('/api/update/description'), reads: app.posts('/api/update/status') - reads, action: app.action(), summary: app.summary() },
                { named: [1, 'Loading update status…'], old: [false, false, false], posts: 1, reads: 2, action: 'describe', summary: 'Up to date · 7.13.3' },
                'the page reads as the channel is named; nothing of the old reply on the page, in its tags or in a toast; no second request; the press released; one read by the page beside the version row\'s');
            app.close();
            assert.equal(app.row(), 'Up to date · 7.13.3', 'the closed row says the channel the version row read');
            // Health: the page reads the new channel and its own Check and describe speaks.
            await app.open();
            await app.answer(app.asked.shift(), qaChecked());
            app.routes.set('/api/update/description', response({ status: 'queued', task_id: 'new-press', update: { ...qaChecked(), check_ok: true,
                official_tags: [{ tag: 'v7.14.0-qa' }] } }));
            await app.press();
            await app.answer(app.asked.shift(), { error: 'unreadable test snapshot' }, 503); // its receipt stands until a status read
            assert.deepEqual([/Description requested \(task new-press\)/.test(app.said()), app.tags().includes('v7.14.0-qa')], [true, true]);
            const asks = await app.cue();
            await app.answer(asks.page, qaChecked());
            await app.answer(asks.row, qaChecked());
            assert.deepEqual([app.summary(), app.panel.querySelector('#updates-meta').textContent.includes('qa')], ['Up to date · 7.13.3', true]);
        });
    }
}

for (const order of ['the page reads QA first', 'the reply comes first']) {
    test(`no reader had named the channel: a Check and describe reply naming another channel than the page read says nothing (${order})`, async (t) => {
        const { app, reply } = await pressDescribe(t, { page: false, row: false });
        const [body] = oldReply('no_update');
        if (order === 'the page reads QA first') {
            const asks = await app.cue();
            await app.answer(asks.page, qaChecked());
            await app.answer(asks.row, qaChecked());
            await reply(body);
            while (app.asked.length) await app.answer(app.asked.shift(), qaChecked());
            assert.equal(OLD_REPLY.test(app.said()), false, 'nothing of the other channel\'s reply on the page or in a toast');
            assert.deepEqual([app.tags().includes('old'), app.action(), app.posts('/api/update/description'), app.summary()],
                [false, 'describe', 1, 'Up to date · 7.13.3'], 'no tags of the other channel, the press released, no second request');
        } else {
            // The reply is the page's first naming of the channel: its ordinary answer, until a read names another.
            await reply(body);
            await app.answer(app.asked.shift(), { error: 'still starting' }, 503);
            assert.deepEqual([/This check found no update to describe/.test(app.said()), app.tags().includes('v7.13.9-old')], [true, true]);
            const asks = await app.cue();
            await app.answer(asks.page, qaChecked());
            await app.answer(asks.row, qaChecked());
            assert.equal(app.shown().match(OLD_WORDS)?.[0], undefined, 'a read naming another channel leaves that reply\'s words');
            assert.deepEqual([app.action(), app.summary()], ['describe', 'Up to date · 7.13.3']);
        }
        app.close();
        assert.equal(app.row(), 'Up to date · 7.13.3');
    });
}

for (const outcome of ['queued', 'failed with no answer']) {
    test(`no reader had named the channel and none changed: Check and describe (${outcome}) says its ordinary first answer`, async (t) => {
        const { app, reply } = await pressDescribe(t, { page: false, row: false });
        // The version row's first reading names the channel the press was for.
        const row = await app.askRow();
        await app.answer(row, unchecked('stable'));
        if (outcome === 'queued') {
            await reply({ status: 'queued', task_id: 'first-press', update: current('stable', { check_ok: true, official_tags: [{ tag: 'v7.13.3' }] }) });
            await app.answer(app.asked.shift(), { error: 'unreadable test snapshot' }, 503); // its receipt stands until a status read
            assert.deepEqual([/Description requested \(task first-press\)/.test(app.said()), app.tags().includes('v7.13.3')], [true, true]);
            const asks = await app.cue();
            await app.answer(asks.page, current('stable'));
            await app.answer(asks.row, current('stable'));
            assert.equal(app.summary(), 'Up to date · 7.13.3');
        } else {
            await reply({ error: 'Bad gateway' }, 502);
            await app.answer(app.asked.shift(), unchecked('stable'));
            assert.deepEqual([/This press received no confirmation/.test(app.said()), app.summary()],
                [true, 'Could not check the official update channel.']);
            app.close();
            assert.equal(app.row(), 'Could not check');
        }
        assert.equal(app.action().startsWith('describe') || app.action().startsWith('check'), true);
    });
}

// ---- (4) A failed check and the checks recorded after it ------------------------------------------------------------

// One step as a reader meets it: the page's words, its row's, and whether the failure is said anywhere on the page (the
// headline, the hint or the description's Details). A change of language keeps all three, or what it said instead is added.
const failureSaid = (app) => /check failed|Could not check/.test(app.shown());
const told = (app) => {
    const said = [app.summary(), app.row(), failureSaid(app)];
    app.language();
    const again = [app.summary(), app.row(), failureSaid(app)];
    return again.join('|') === said.join('|') ? said : [...said, 'after a change of language:', ...again];
};
const FOUND = offer('qa', { checked_at: '2026-12-06T12:50:00Z' });
const OFFERED = ['Update available: 7.13.3 → 7.14.0', '7.13.3 → 7.14.0'];
const UNREAD = ['Update status is unknown.', 'Update status is unknown'];
// A passive read of the page failed after a confirmed reading of the channel: the page says it could not refresh (its
// hint keeps that reading as seen then), never the check failure. The version row answers first, so the page's own
// failure is the last word: a whole read the row asked after it would replace it (heldStatusOutranks).
const UNREFRESHED = ['Could not refresh update status.', 'Could not refresh update status'];
// The same with the failure said (a failed first check) or not said, as `told` gives a step.
const FAILED = ['Could not check the official update channel.', 'Could not check', true];
const FOUND_SAID = [...OFFERED, false], UNREFRESHED_SAID = [...UNREFRESHED, false];

for (const had of ['no check', 'a good check']) {
    test(`the page's check failed over ${had}: a passive read of a check recorded later ends the failure in the headline, the hint and the description's Details, and a read that fails afterwards does not bring it back`, async (t) => {
        const app = start(t);
        const held = had === 'no check' ? unchecked('qa') : current('qa');
        await app.boot(held);
        app.routes.set('/api/update/description', gateway());
        await app.press();                           // Check and describe: no answer of its own
        await app.answer(app.asked.shift(), held);   // the press's own status read
        const seen = { failed: told(app) };
        // The recorded check it left standing, read again, is no newer one: the failure stays said.
        let asks = await app.cue();
        await app.answer(asks.page, held);
        await app.answer(asks.row, held);
        seen.sameCheckRead = told(app);
        // Another window's check succeeds and is recorded; both readers read it passively.
        asks = await app.cue();
        await app.answer(asks.page, FOUND);
        await app.answer(asks.row, FOUND);
        seen.newerCheckRead = told(app);
        // A read that fails says only that it failed.
        asks = await app.cue();
        await app.answer(asks.row, FOUND);
        await app.answer(asks.page, { error: 'starting' }, 503);
        seen.readFailed = told(app);
        asks = await app.cue();
        await app.answer(asks.page, FOUND);
        await app.answer(asks.row, FOUND);
        seen.readAgain = told(app);
        app.close();
        seen.closed = app.row();
        // Over a good check the headline keeps that check and the hint and Details say the failure.
        const failed = had === 'no check' ? FAILED : ['Up to date · 7.13.3', 'Up to date · 7.13.3', true];
        assert.deepEqual(seen, { failed, sameCheckRead: failed, newerCheckRead: FOUND_SAID, readFailed: UNREFRESHED_SAID, readAgain: FOUND_SAID, closed: '7.13.3 → 7.14.0' });
    });
}

test('Check and describe got no answer of its own while its check was recorded: the status read after it says that check, and a read that fails later brings no failed check back', async (t) => {
    const app = start(t);
    await app.boot(unchecked('qa'));
    app.routes.set('/api/update/description', gateway());
    await app.press();
    await app.answer(app.asked.shift(), FOUND);   // the press's own status read: the check its request made is recorded
    const seen = { pressRead: [...told(app), /This press received no confirmation/.test(app.shown())] };
    const asks = await app.cue();
    await app.answer(asks.row, FOUND);
    await app.answer(asks.page, { error: 'starting' }, 503);
    seen.readFailed = told(app);
    assert.deepEqual(seen, { pressRead: [...FOUND_SAID, true], readFailed: UNREFRESHED_SAID }, 'the recorded check speaks and the press keeps its own uncertainty; a failed read revives no failed check');
});

test('the page\'s plain Check failed while a requested description is still being written: a passive read of a check recorded later ends that failure too, and a read that fails afterwards does not bring it back', async (t) => {
    const app = start(t);
    // A writer that can still save (management_contracts.UpdateLetter `request`): the headline's action is the check that writes nothing.
    const writing = { letter: { state: 'none', text: '', request: { task_id: 'writer-1', mode: 'latest', key: {}, status: 'running', saved: false } } };
    await app.boot(unchecked('qa', writing));
    const seen = { action: app.action() };
    app.routes.set('/api/update/check', gateway());
    await app.press();
    seen.failed = [...told(app), app.posts('/api/update/description')];
    let asks = await app.cue();
    await app.answer(asks.page, { ...FOUND, ...writing });
    await app.answer(asks.row, { ...FOUND, ...writing });
    seen.newerCheckRead = told(app);
    asks = await app.cue();
    await app.answer(asks.row, { ...FOUND, ...writing });
    await app.answer(asks.page, { error: 'starting' }, 503);
    seen.readFailed = told(app);
    assert.deepEqual(seen, { action: 'check', failed: [...FAILED, 0], newerCheckRead: FOUND_SAID, readFailed: UNREFRESHED_SAID });
});

// ---- (5) The channel named while the page is away, by the version row or by a settings read ------------------------

const QA_WORDS = /7\.14\.0|qa channel/;   // what the QA offer leaves on the page
const STABLE = ['Up to date · 7.13.3', 'Up to date · 7.13.3'];
const requests = (app) => app.posts('/api/update/description') + app.posts('/api/update/check');

for (const answers of ['the new channel', 'nothing']) {
    test(`a wide window returns from Settings to the Dashboard on Updates after another window chose Stable: with the new choice marked nothing of the QA result stays, and the page in view reads once (that read answers ${answers})`, async (t) => {
        const app = start(t);
        await app.boot(offer('qa'));
        assert.deepEqual([app.marked(), app.summary(), QA_WORDS.test(app.shown())], ['qa', OFFERED[0], true]);
        await app.go('settings');
        app.elsewhere('stable');
        const before = app.calls.length;
        await app.go('dashboard');   // the list beside the page: no tab event announces it
        assert.deepEqual([app.marked(), QA_WORDS.test(app.shown()), app.summary(), app.asked.length],
            ['stable', false, UNREAD[0], 1], 'the new mark, no QA words and no status made up, one read out');
        if (answers === 'the new channel') {
            await app.answer(app.asked.shift(), current('stable'));
            assert.deepEqual([app.summary(), app.row()], STABLE);
        } else {
            // Settings knows the name alone: no status is made up for it, and nothing of QA comes back.
            await app.answer(app.asked.shift(), { error: 'starting' }, 503);
            assert.deepEqual([[app.summary(), app.row()], QA_WORDS.test(app.shown())], [UNREAD, false]);
        }
        assert.deepEqual([app.action(), app.asked.length, requests(app), app.calls.slice(before).sort()],
            ['describe', 0, 0, ['/api/settings', '/api/update/status']], 'one settings read and one status read, no request');
    });
}

test('the version row reads the new channel first while the page is in view: the page leaves the old result and holds the new channel\'s after one read, whichever read of its own was out', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    // No page read is out: the version row's read names Stable.
    const row = await app.askRow();
    await app.answer(row, current('stable'));
    assert.deepEqual([app.asked.length, QA_WORDS.test(app.shown())], [1, false], 'the page in view reads once; nothing of QA stays');
    await app.answer(app.asked.shift(), current('stable'));
    assert.deepEqual([[app.summary(), app.row()], app.asked.length], [STABLE, 0]);
    // QA again elsewhere; the page's own read is out and answers after the version row's, for the channel left.
    let asks = await app.cue();
    await app.answer(asks.row, offer('qa'));
    assert.equal(app.asked.length, 0, 'the read already out is the page\'s read');
    await app.answer(asks.page, current('stable'));
    assert.equal(app.asked.length, 1, 'a read of the channel left is asked again, once');
    await app.answer(app.asked.shift(), offer('qa'));
    assert.deepEqual([[app.summary(), app.row()], app.asked.length], [OFFERED, 0]);
    // A read out that answers for the new channel is the page's as it is.
    asks = await app.cue();
    await app.answer(asks.row, current('stable'));
    await app.answer(asks.page, current('stable'));
    assert.deepEqual([[app.summary(), app.row()], app.asked.length, requests(app)], [STABLE, 0, 0]);
});

for (const away of ['on another page', 'on another tab']) {
    test(`the version row reads the new channel while the page is ${away}: no read is made for a page out of view, and it reads once when it comes into view`, async (t) => {
        const app = start(t);
        await app.boot(offer('qa'));
        app.elsewhere('stable');
        if (away === 'on another page') {
            await app.go('chat');   // the version row reads as Main is shown
            await app.answer(app.asked.shift(), current('stable'));
            assert.equal(app.asked.length, 0, 'nothing is read for a page out of view');
            await app.go('dashboard');
            assert.deepEqual([app.marked(), app.summary(), app.asked.length], ['stable', UNREAD[0], 1], 'nothing of the channel left, and one read out');
        } else {
            app.close();
            const row = await app.askRow();
            await app.answer(row, current('stable'));
            assert.deepEqual([app.asked.length, app.row()], [0, STABLE[1]], 'the closed row says the version row\'s facts, with no read of its own');
            await app.open();
            assert.equal(app.asked.length, 1);
        }
        await app.answer(app.asked.shift(), current('stable'));
        assert.deepEqual([[app.summary(), app.row()], app.asked.length, requests(app)], [STABLE, 0, 0]);
    });
}

test('coming back to the Dashboard on Updates is one visit: a wide window reads the status once and keeps what it showed until the answer, a door to the page reads once, and one column\'s list reads nothing until its row opens the page', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    await app.go('settings');
    let before = app.calls.length;
    await app.go('dashboard');
    assert.deepEqual([app.asked.length, app.calls.slice(before).sort()], [1, ['/api/settings', '/api/update/status']]);
    assert.deepEqual([app.summary(), app.action()], [OFFERED[0], 'update'], 'what the page showed stays while that read is out');
    await app.answer(app.asked.shift(), offer('qa'));
    assert.deepEqual([app.marked(), [app.summary(), app.row()], app.asked.length], ['qa', OFFERED, 0], 'the same channel leaves nothing');
    // A door (a Settings row, a link) shows the Dashboard and names the page in one step: one read.
    await app.go('settings');
    before = app.calls.filter((url) => url === '/api/update/status').length;
    await app.go('dashboard', 'updates');
    assert.equal(app.asked.length, 1);
    await app.answer(app.asked.shift(), offer('qa'));
    assert.deepEqual([app.calls.filter((url) => url === '/api/update/status').length - before, app.asked.length], [1, 0]);
    // One column: the Dashboard comes back as its list, the page has no box and reads nothing for its closed row.
    app.narrow();
    await app.go('settings');
    app.elsewhere('stable');
    await app.go('dashboard');
    assert.deepEqual([app.marked(), app.asked.length], ['stable', 0], 'the list reads no status');
    await app.openRow();
    assert.equal(app.asked.length, 1, 'the opened page reads');
    await app.answer(app.asked.shift(), current('stable'));
    assert.deepEqual([[app.summary(), app.row()], app.asked.length, requests(app)], [STABLE, 0, 0]);
});

test('a wide window comes back to the Dashboard while the page waits for its restart: the page goes on waiting whatever that visit reads, and the server coming back ends the wait', async (t) => {
    const app = start(t);
    const held = offer('qa', { update_tx: { active: true, phase: 'pending_boot_smoke', task_id: '', restart_required: true, attempt_id: 'tx-9', pre_restart_smoke: 'passed' } });
    await app.boot(held);
    assert.equal(app.action(), 'restart');
    app.routes.set('/api/command', response({ status: 'ok' }));
    await app.press();
    const waiting = ['Restarting the server…', 'restart (held)'];
    const seen = { pressed: [app.summary(), app.action()] };
    await app.go('settings');
    await app.go('dashboard');
    seen.returned = [app.summary(), app.action()];
    while (app.asked.length) await app.answer(app.asked.shift(), held);   // the old generation still answers
    seen.read = [app.summary(), app.action()];
    await app.go('settings');
    await app.go('dashboard');
    while (app.asked.length) await app.answer(app.asked.shift(), { error: 'restarting' }, 503);   // the server is down
    seen.unread = [app.summary(), app.action()];
    assert.deepEqual(seen, { pressed: waiting, returned: waiting, read: waiting, unread: waiting });
    // The socket reopens on the next generation: the restart's own read ends the wait.
    app.ws.emit('open', { previouslyConnected: true });
    await settle();
    while (app.asked.length) await app.answer(app.asked.shift(), current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:45:00Z' }));
    assert.deepEqual([app.summary(), app.action().startsWith('restart')], ['Up to date · 7.14.0', false]);
});

test('the channel chosen on the page itself is read once, and a settings document older than the page\'s own read moves nothing', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    const before = app.calls.length;
    await app.choose('stable');
    assert.deepEqual([app.marked(), app.asked.length, QA_WORDS.test(app.shown())], ['stable', 2, false], 'the page and the version row each read the new selection once');
    await app.answer(app.asked.shift(), current('stable'));
    await app.answer(app.asked.shift(), current('stable'));
    await settle();
    assert.deepEqual([[app.summary(), app.row()], app.asked.length, app.calls.slice(before).filter((url) => url === '/api/update/status').length], [STABLE, 0, 2]);
    // Another window chooses QA; a status notice reaches this one, and no settings read does: the mark is the older.
    app.elsewhere('qa');
    const asks = await app.cue();
    await app.answer(asks.page, offer('qa'));
    await app.answer(asks.row, offer('qa'));
    assert.deepEqual([app.marked(), [app.summary(), app.row()], app.asked.length], ['stable', OFFERED, 0]);
    // The card repaints from the document it holds (another setting saved on its own page): nothing is named again.
    app.window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings-row', page: 'behavior', row: 'OTHER', keys: ['OTHER'] } }));
    await settle();
    assert.deepEqual([app.marked(), [app.summary(), app.row()], app.asked.length, requests(app)], ['stable', OFFERED, 0, 0], 'the page keeps what its own read holds');
});

// ---- (8) One reading shared by the three readers (update_status.js shareStatusRead) ---------------------------------

// What a reader of the open page meets, as plain words and flags: the hint's age is the clock's, so it is named.
const hintSaid = (app) => { const hint = app.panel.querySelector('#updates-hint'); return hint.hidden ? '' : hint.textContent.replace(/confirmed [^:]*:/, 'confirmed <age>:'); };
const guards = (app) => [app.action(), app.panel.querySelector('#btn-update-replace').disabled, app.panel.querySelector('#updates-attempt-restore').hidden];
const sentNothing = (app) => app.posts('/api/update/check') + app.posts('/api/update/apply') + app.posts('/api/command');

for (const order of ['the page read arrives', 'the page read fails', 'the page read fails before the version row answers']) {
    test(`a Check that got no answer, then one progress notice whose version-row read finds a newer check: ${order}; the menu, the open page and its row say one reading, the closed row keeps the last known fact, and nothing is sent`, async (t) => {
        const app = start(t);
        await app.boot(unchecked('qa'));
        app.routes.set('/api/update/description', gateway());
        await app.press();
        await app.answer(app.asked.shift(), unchecked('qa'));
        const seen = { failed: [app.summary(), app.row(), failureSaid(app)] };
        const asks = await app.cue();
        const failure = () => app.answer(asks.page, { error: 'starting' }, 503);
        if (order === 'the page read arrives') { await app.answer(asks.row, FOUND); await app.answer(asks.page, FOUND); }
        else if (order === 'the page read fails') { await app.answer(asks.row, FOUND); await failure(); }
        else { await failure(); await app.answer(asks.row, FOUND); }
        seen.open = [app.pill(), app.summary(), app.row(), hintSaid(app), failureSaid(app), ...guards(app)];
        app.close();
        seen.closed = app.row();
        seen.sent = [app.posts('/api/update/description'), sentNothing(app), app.asked.length];
        const offered = ['Update', ...OFFERED, '', false, 'update', false, true];
        assert.deepEqual(seen, { failed: [...FAILED], closed: OFFERED[1], sent: [1, 0, 0],
            // The page's own read failed last: it says so and offers Check again; the newer check it heard of is what was
            // seen then, beside it; Replace stays off and Restore hidden. Asked after that failure, the row's read replaces it.
            open: order === 'the page read fails'
                ? ['Update', ...UNREFRESHED, 'Last confirmed <age>: 7.13.3 → 7.14.0', false, 'check', true, true] : offered });
    });
}

test('a reviewed resolution, then its restart check passed: an answer still reading the resolution, asked later, says nothing over it; a requeue of the resolution, a new attempt and the end still speak', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    app.close();
    const attempt = (id, at) => ({ operation_id: `op-${id}`, active: false, result: 'assisted_started', stage: 'applying', outcome: '',
        started_at: `2026-12-06T12:${at}:00Z`, stage_started_at: `2026-12-06T12:${at}:30Z`, tx_attempt_id: `tx-${id}`, current_generation: true });
    const read = (id, at, tx) => offer('qa', { update_progress: attempt(id, at),
        update_tx: { active: true, attempt_id: `tx-${id}`, task_id: 'resolve-1', restart_required: false, ...tx } });
    const committing = read(7, 11, { phase: 'committing_assisted' }), requeued = read(7, 11, { phase: 'assisted_resolution' });
    const ready = read(7, 11, { phase: 'pending_boot_smoke', pre_restart_smoke: 'passed' });
    const RESOLVING = 'A conflicting update is being resolved under review';
    const seen = {};
    let asks = await app.cue();
    await app.answer(asks.page, committing);
    await app.answer(asks.row, requeued);
    seen.requeued = app.row();      // one step: the reading asked later speaks
    asks = await app.cue();
    await app.answer(asks.page, committing);
    await app.answer(asks.row, ready);
    seen.ready = [app.row(), app.pill()];
    asks = await app.cue();
    await app.answer(asks.page, ready);
    await app.answer(asks.row, committing);
    seen.lateResolution = [app.row(), app.pill()];
    asks = await app.cue();
    await app.answer(asks.row, read(8, 31, { phase: 'committing_assisted' }));
    await app.answer(asks.page, ready);
    seen.newAttempt = app.row();
    asks = await app.cue();
    const done = current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:40:00Z', update_progress:
        { ...attempt(8, 31), outcome: 'applied', outcome_at: '2026-12-06T12:39:00Z' } });
    await app.answer(asks.page, done);
    await app.answer(asks.row, done);
    seen.done = app.row();
    // The menu and the closed row alike: the restart the passed check waits for stays said.
    assert.deepEqual(seen, { requeued: RESOLVING, ready: [WAITING, 'Restart'], lateResolution: [WAITING, 'Restart'], newAttempt: RESOLVING,
        done: 'Up to date · 7.14.0' });
    assert.equal(sentNothing(app), 0);
});

test('the page waits for its restart: a door to the page, an answer of the old generation and a read that fails leave the wait standing; the server coming back ends it', async (t) => {
    const app = start(t);
    const held = offer('qa', { update_tx: { active: true, phase: 'pending_boot_smoke', task_id: '', restart_required: true, attempt_id: 'tx-9', pre_restart_smoke: 'passed' } });
    await app.boot(held);
    app.routes.set('/api/command', response({ status: 'ok' }));
    await app.press();
    const waiting = ['Restarting the server…', 'restart (held)'];
    const now = () => [app.summary(), app.action()];
    const seen = { pressed: now() };
    await app.go('settings');
    await app.go('dashboard', 'updates');      // a door names the page: its tab event reads
    seen.door = now();
    while (app.asked.length) await app.answer(app.asked.shift(), held);
    seen.oldGeneration = now();
    await app.go('settings');
    await app.go('dashboard', 'updates');
    while (app.asked.length) await app.answer(app.asked.shift(), { error: 'restarting' }, 503);
    seen.unread = now();
    assert.deepEqual(seen, { pressed: waiting, door: waiting, oldGeneration: waiting, unread: waiting });
    assert.equal(app.posts('/api/command'), 1, 'one restart asked, none again');
    app.ws.emit('open', { previouslyConnected: true });
    await settle();
    while (app.asked.length) await app.answer(app.asked.shift(), current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:45:00Z' }));
    assert.deepEqual([app.summary(), app.action().startsWith('restart')], ['Up to date · 7.14.0', false]);
});

test('a read only the page made is the menu\'s and the closed row\'s too, with no read of their own; a read that failed is no one else\'s', async (t) => {
    const app = start(t);
    await app.boot(unchecked('qa'));
    app.close();
    const seen = { before: [app.pill(), app.row()] };
    await app.open();
    await app.answer(app.asked.shift(), { error: 'starting' }, 503);
    seen.failed = [app.pill(), app.asked.length];
    app.close();
    seen.failedClosed = app.row();
    await app.open();
    await app.answer(app.asked.shift(), FOUND);
    seen.found = [app.pill(), app.summary(), app.asked.length];
    app.close();
    seen.closed = app.row();
    assert.deepEqual(seen, { before: ['', 'Not checked'], failed: ['', 0], failedClosed: 'Not checked',
        found: ['Update', OFFERED[0], 0], closed: OFFERED[1] });
});

// ---- (9) A reader's own answers follow the one order too, and a status that could not be read is no reading -----------

const facing = (app) => [app.summary(), app.action(), app.pill(), app.row()];
const reading = (app) => [app.pill(), app.summary(), app.row(), hintSaid(app), ...guards(app)];
// The capsule's word is the same on every channel; its detail names the versions.
const menu = (app) => { const pill = app.mount.querySelector('#update-pill'); return pill && !pill.hidden ? pill.title : ''; };
const resolution = (tx, id = 7, at = 11) => offer('qa', { update_tx: { active: true, attempt_id: `tx-${id}`, task_id: 'resolve-1', restart_required: false, ...tx },
    update_progress: { operation_id: `op-${id}`, active: false, result: 'assisted_started', stage: 'applying', outcome: '', tx_attempt_id: `tx-${id}`,
        started_at: `2026-12-06T12:${at}:00Z`, stage_started_at: `2026-12-06T12:${at}:30Z`, current_generation: true } });
const AT_WORK = resolution({ phase: 'committing_assisted' }), PASSED = resolution({ phase: 'pending_boot_smoke', pre_restart_smoke: 'passed' });
const RESTART_READY = [`${WAITING}.`, 'restart', 'Restart', WAITING];

for (const first of ['the version row', 'the page']) {
    test(`the open page, a reviewed resolution whose restart check passed, read first by ${first}: the other reader's answer that still read the resolution takes nothing back, nor do reads asked later; a new attempt and its end still speak`, async (t) => {
        const app = start(t);
        await app.boot(offer('qa'));
        const seen = {};
        let asks = await app.cue();
        await app.answer(first === 'the page' ? asks.page : asks.row, PASSED);
        seen.read = facing(app);                      // one reader's whole answer is every reader's, its own read out or not
        await app.answer(first === 'the page' ? asks.row : asks.page, AT_WORK);
        seen.otherAnswer = facing(app);
        asks = await app.cue();                       // asked later, and still reading the resolution
        await app.answer(asks.page, AT_WORK);
        await app.answer(asks.row, AT_WORK);
        seen.askedLater = facing(app);
        app.close();
        seen.closed = app.row();
        await app.open();
        await app.answer(app.asked.shift(), AT_WORK);
        seen.reopened = facing(app);
        assert.deepEqual(seen, { read: RESTART_READY, otherAnswer: RESTART_READY, askedLater: RESTART_READY, closed: WAITING, reopened: RESTART_READY });
        // The next attempt is a reading of its own, whichever answer comes last, and its end ends it.
        asks = await app.cue();
        await app.answer(asks.row, resolution({ phase: 'committing_assisted' }, 8, 31));
        await app.answer(asks.page, PASSED);
        const RESOLVING = 'A conflicting update is being resolved under review';
        const next = [app.summary(), app.pill(), menu(app), app.row()];
        asks = await app.cue();
        const done = current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:40:00Z',
            update_progress: { ...resolution({}, 8, 31).update_progress, outcome: 'applied', outcome_at: '2026-12-06T12:39:00Z' } });
        await app.answer(asks.page, done);
        await app.answer(asks.row, done);
        assert.deepEqual([next, [app.summary(), app.pill(), app.row()], sentNothing(app)],
            [[`${RESOLVING}.`, 'Updating…', 'A reviewed resolution owns this update.', RESOLVING], ['Up to date · 7.14.0', '', 'Up to date · 7.14.0'], 0]);
    });
}

for (const how of ['a page read already out fails', 'the reads asked after it fail', 'a plain read queued before the press starts while the apply is out, then fails',
    'a plain read queued before the press starts after the answer, then fails', 'the server could not read the status asked after it (HTTP 200 naming the attempt)']) {
    test(`Apply answered "restart required": ${how}; Restart now stays on the open page and on its closed row, the capsule says that restart with no read or request of its own, and a read asked after says what the server holds`, async (t) => {
        const app = start(t);
        await app.boot(offer('qa', { check_ok: true }));
        app.routes.set('/api/update/preflight', response({ merge_plan: { available: true, kind: 'clean', base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40), local_dirty_count: 0 } }));
        let applied;
        app.routes.set('/api/update/apply', () => new Promise((resolve) => { applied = resolve; }));
        const queued = how.startsWith('a plain read queued');
        let first;
        if (queued) {
            // A return to the Dashboard has one read out, and the tab's own event queues a plain one behind it.
            await app.go('settings');
            await app.go('dashboard');
            first = app.asked.shift();
            app.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
            await settle();
        }
        const pressed = app.press();
        await settle();
        await app.confirm();
        const answered = async () => { applied(response({ status: 'restart_required' })); await pressed; await settle(); };
        const ended = { operation_id: 'op-9', active: false, stage: 'applying', current_generation: true, tx_attempt_id: 'tx-9', result: 'restart_required',
            restart_required: true, started_at: '2026-12-06T12:30:00Z', stage_started_at: '2026-12-06T12:30:10Z' };
        const holds = { update_progress: ended, update_tx: { active: true, phase: 'pending_boot_smoke', task_id: '', restart_required: true, attempt_id: 'tx-9', pre_restart_smoke: 'passed' } };
        let out;
        if (how === 'a page read already out fails') {
            const asks = await app.cue();
            out = [asks.page, asks.row];
            await answered();
        } else if (how.includes('while the apply is out')) {
            await app.answer(first, offer('qa', { check_ok: true }));
            out = [app.asked.shift()];
            await answered();
        } else if (queued) {
            await answered();
            await app.answer(first, offer('qa', { check_ok: true }));
            out = [app.asked.shift()];
        } else {
            await answered();
            const asks = await app.cue();
            out = [asks.page, asks.row];
        }
        const whole = how.includes('HTTP 200');
        // The answer is this window's own: the capsule says it at once, whatever reads are out, in the page's words.
        const seen = { told: [app.action(), app.summary(), app.pill(), menu(app)] };
        for (const read of out) await app.answer(read, ...(whole ? [gitFailed('qa', holds)] : [{ error: 'starting' }, 503]));
        seen.unread = [app.action(), app.summary(), app.pill()];
        app.close();
        seen.closed = [app.row(), app.pill()];
        await app.open();
        assert.equal(app.asked.length, 1, 'the page opened again asks the server once');
        while (app.asked.length) await app.answer(app.asked.shift(), offer('qa', holds));
        seen.durable = [app.action(), app.summary(), app.pill()];
        const asks = await app.cue();
        const done = current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:45:00Z', update_progress:
            { ...ended, outcome: 'applied', outcome_at: '2026-12-06T12:44:00Z', current_generation: false } });
        await app.answer(asks.page, done);
        await app.answer(asks.row, done);
        seen.done = [app.summary(), app.action().startsWith('restart'), app.row(), app.pill()];
        const restart = ['restart', `${RESTART}.`, 'Restart'];
        assert.deepEqual(seen, { told: [...restart, `${RESTART}. Restart Ouroboros to finish.`], unread: restart, closed: [RESTART, 'Restart'],
            durable: restart, done: ['Up to date · 7.14.0', false, 'Up to date · 7.14.0', ''] });
        assert.deepEqual([app.posts('/api/update/apply'), app.posts('/api/command')], [1, 0], 'one apply, and no restart asked by anything but its button');
    });
}

// The answer is this window's own, and the restart may be made from elsewhere (another window, the terminal, the app
// reopened) with no cue reaching this page: a page shown again asks the server, whose answer is asked after the restart was owed.
for (const server of ['still owes the restart', 'was restarted from elsewhere']) {
    for (const showing of ['returned to beside its list', 'opened again by its row']) {
        test(`Apply answered "restart required", then the page is ${showing} and the server ${server}: that showing asks the server once, and ${server === 'still owes the restart' ? 'Restart now stays' : 'the page says what the server holds now'}`, async (t) => {
            const app = start(t);
            await app.boot(offer('qa', { check_ok: true }));
            app.routes.set('/api/update/preflight', response({ merge_plan: { available: true, kind: 'clean', base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40), local_dirty_count: 0 } }));
            app.routes.set('/api/update/apply', response({ status: 'restart_required' }));
            const pressed = app.press();
            await settle();
            await app.confirm();
            await pressed;
            await settle();
            const restart = ['restart', `${RESTART}.`, 'Restart'];
            assert.deepEqual([[app.action(), app.summary(), app.pill()], app.asked.length], [restart, 0], 'told at once, with no read out');
            if (showing === 'opened again by its row') { app.close(); await app.open(); } else { await app.go('settings'); await app.go('dashboard'); }
            assert.equal(app.asked.length, 1, 'the page shown again asks the server once');
            // gateway/update_progress.py: the record ends `restart_required` for the generation that serves, until a boot concludes it.
            const ended = { operation_id: 'op-9', active: false, stage: 'applying', current_generation: true, tx_attempt_id: 'tx-9', result: 'restart_required',
                restart_required: true, started_at: '2026-12-06T12:30:00Z', stage_started_at: '2026-12-06T12:30:10Z' };
            if (server === 'still owes the restart') {
                await app.answer(app.asked.shift(), offer('qa', { update_progress: ended,
                    update_tx: { active: true, phase: 'pending_boot_smoke', task_id: '', restart_required: true, attempt_id: 'tx-9', pre_restart_smoke: 'passed' } }));
                assert.deepEqual([[app.action(), app.summary(), app.pill()], app.row()], [restart, RESTART]);
            } else {
                await app.answer(app.asked.shift(), current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:45:00Z', update_progress:
                    { ...ended, restart_required: false, outcome: 'applied', outcome_at: '2026-12-06T12:44:00Z', concluded_by: 'boot', current_generation: false } }));
                assert.deepEqual([app.summary(), app.action().startsWith('restart'), app.row(), app.pill()], ['Up to date · 7.14.0', false, 'Up to date · 7.14.0', '']);
            }
            assert.deepEqual([app.asked.length, app.posts('/api/update/apply'), app.posts('/api/command')], [0, 1, 0], 'one apply, no restart asked by anything but its button, and no further read');
        });
    }
}

// An attempt concluded before the offer: its card offers Restore while the status is read.
const CONCLUDED = { operation_id: 'op-5', active: false, result: 'ok', stage: 'restart_requested', outcome: 'applied', concluded_by: 'boot', current_generation: false,
    started_at: '2026-12-05T10:00:00Z', outcome_at: '2026-12-05T10:05:00Z', base_sha: 'b'.repeat(40), target_sha: 'c'.repeat(40) };
// The failure beside the last confirmed reading: Check again, Replace off and no Restore; the menu and the closed row keep the offer.
const UNREFRESHED_READ = ['Update', ...UNREFRESHED, 'Last confirmed <age>: 7.13.3 → 7.14.0', 'check', true, true];

for (const unread of ['the page', 'the version row', 'both readers']) {
    test(`a confirmed offer, then one notice whose status the server could not read (HTTP 200, its git status failed) for ${unread}: the page that got it says that failure beside the last confirmed version, with Check again and neither Replace nor Restore; the menu and the closed row keep the offer, and a whole answer asked after it speaks`, async (t) => {
        const app = start(t);
        const known = offer('qa', { update_progress: CONCLUDED }), failed = gitFailed('qa', { update_progress: CONCLUDED });
        await app.boot(known);
        const offered = reading(app);
        const seen = { offer: [offered.slice(0, 3), offered.slice(4)] };
        const asks = await app.cue();
        await app.answer(asks.page, unread === 'the version row' ? known : failed);
        seen.pageAnswered = reading(app);
        await app.answer(asks.row, unread === 'the page' ? known : failed);
        seen.rowAnswered = reading(app);
        app.close();
        seen.closed = app.row();
        seen.sent = [sentNothing(app), requests(app), app.asked.length];
        assert.deepEqual(seen, { offer: [['Update', ...OFFERED], ['update', false, false]], pageAnswered: unread === 'the version row' ? offered : UNREFRESHED_READ,
            rowAnswered: unread === 'both readers' ? UNREFRESHED_READ : offered, closed: OFFERED[1], sent: [0, 0, 0] });
    });
}

test('a status the server could not read still read the attempt: a running one is shown by every reader', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    const asks = await app.cue();
    const running = { operation_id: 'op-2', active: true, stage: 'applying', current_generation: true, tx_attempt_id: 'tx-2',
        started_at: '2026-12-06T12:20:00Z', stage_started_at: '2026-12-06T12:21:00Z' };
    await app.answer(asks.page, gitFailed('qa', { update_progress: running }));
    await app.answer(asks.row, gitFailed('qa', { update_progress: running }));
    assert.deepEqual([...facing(app), menu(app)], ['Applying the update…', 'update (held)', 'Updating…', 'Applying the update…', 'Applying the update…']);
});

test('a status the server could not read that names another channel keeps nothing of the channel left', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    app.elsewhere('stable');
    const asks = await app.cue();
    await app.answer(asks.page, gitFailed('stable'));
    await app.answer(asks.row, gitFailed('stable'));
    while (app.asked.length) await app.answer(app.asked.shift(), gitFailed('stable'));
    assert.deepEqual([[app.summary(), app.row()], app.pill(), /Last confirmed/.test(hintSaid(app)), QA_WORDS.test(app.shown()), ...guards(app)],
        [UNREAD, '', false, false, 'describe', true, true]);
});

test('an explicit Check refused with the same git failure (check_ok false) is that check\'s failure, not an unread status: the menu and the closed row keep the offer, and the page reads it back under that failure', async (t) => {
    const app = start(t);
    const writing = { letter: { state: 'none', text: '', request: { task_id: 'writer-1', mode: 'latest', key: {}, status: 'running', saved: false } } };
    await app.boot(offer('qa', writing));
    app.routes.set('/api/update/check', response(gitFailed('qa', { ...writing, check_ok: false })));
    await app.press(app.panel.querySelector('#btn-update-check'));
    const seen = { open: reading(app).map((said) => String(said).replace(/good check was [^.]+/, 'good check was <age>')) };
    await app.answer(app.asked.shift(), offer('qa', writing)); // the one read the failed Check asks by itself
    seen.back = [app.pill(), app.summary(), /The last check did not finish\. Showing the last successful check\./.test(hintSaid(app)),
        app.panel.querySelector('#btn-update-check').hidden, app.posts('/api/update/check'), app.asked.length];
    app.close();
    seen.closed = app.row();
    assert.deepEqual(seen, { open: ['Update', ...FAILED.slice(0, 2), 'The last check did not finish. The last good check was <age>.', 'check (held)', 'true', 'true'],
        back: ['Update', OFFERED[0], true, false, 1, 0], closed: OFFERED[1] });
});

// Another window chose Stable, whose first offer is another version than QA's.
const STABLE_FIRST = offer('stable', { latest_version: '7.13.5', checked_at: '2026-12-06T12:30:00Z', behind: 1 });
const NEW_OFFER = ['Update available: 7.13.3 → 7.13.5', '7.13.3 → 7.13.5', 'Update 7.13.3 → 7.13.5'];   // the page, its row, the menu's detail

for (const out of ['an older version-row read of QA is out and answers after it', 'no other read is out']) {
    test(`another window chose Stable and the page reads its first offer before the version row does (${out}): the menu, the page and the row say the new channel's version at once, and a late answer of the channel left moves nothing and asks nothing`, async (t) => {
        const app = start(t);
        await app.boot(offer('qa'));
        let old = null;
        if (out.startsWith('an older')) {
            old = await app.askRow();         // asked before the change
            app.elsewhere('stable');
            app.close();
            await app.open();                 // the page reads as it is shown
        } else {
            await app.go('settings');
            app.elsewhere('stable');
            await app.go('dashboard');
        }
        await app.answer(app.asked.shift(), STABLE_FIRST);
        const reads = app.posts('/api/update/status');
        const says = () => [app.summary(), app.row(), menu(app), app.asked.length, app.posts('/api/update/status') - reads, QA_WORDS.test(app.shown())];
        const seen = { read: says() };
        if (old) await app.answer(old, offer('qa'));
        seen.late = says();
        app.close();
        seen.closed = app.row();
        assert.deepEqual(seen, { read: [...NEW_OFFER, 0, 0, false], late: [...NEW_OFFER, 0, 0, false], closed: NEW_OFFER[1] });
        assert.equal(requests(app) + sentNothing(app), 0);
    });
}

test('another window chose QA and the version row reads its first offer; the page\'s one read of the new channel fails: the page says that failure beside the offer the version row confirmed, with Check again and neither Replace nor Restore', async (t) => {
    const app = start(t, { channel: 'stable' });
    await app.boot(current('stable'));
    app.elsewhere('qa');
    const row = await app.askRow();
    await app.answer(row, offer('qa'));
    const seen = { named: [app.asked.length, app.summary(), app.pill()] };
    await app.answer(app.asked.shift(), { error: 'starting' }, 503);
    seen.failed = reading(app);
    app.close();
    seen.closed = app.row();
    assert.deepEqual(seen, { named: [1, 'Loading update status…', 'Update'], failed: UNREFRESHED_READ, closed: OFFERED[1] });
});

test('Check and describe answered with the update its check found, and the status read after it fails: the page says that failure beside the version the press confirmed and keeps the press\'s receipt; the menu and the closed row say the offer', async (t) => {
    const app = start(t);
    await app.boot(unchecked('qa'));
    app.routes.set('/api/update/description', response({ status: 'queued', task_id: 'press-1', update: offer('qa', { check_ok: true, checked_at: '2026-12-06T12:50:00Z' }) }));
    await app.press();
    await app.answer(app.asked.shift(), { error: 'starting' }, 503);
    const seen = { open: [...reading(app), /Description requested \(task press-1\)/.test(app.said())] };
    app.close();
    seen.closed = app.row();
    assert.deepEqual(seen, { open: [...UNREFRESHED_READ, true], closed: OFFERED[1] });
});

// A check that failed is what the readers hold of the channel until a reading says more, and an unread status says none.
const WRITING = { letter: { state: 'none', text: '', request: { task_id: 'writer-1', mode: 'latest', key: {}, status: 'running', saved: false } } };

test('the page\'s Check failed over a known offer, then one notice whose status the server could not read: the version row and the closed row keep the failed check, and the page says the unread status beside the last confirmed version; a whole answer asked after it brings the offer back', async (t) => {
    const app = start(t);
    await app.boot(offer('qa', WRITING));
    app.routes.set('/api/update/check', response({ ...status('qa', WRITING), check_ok: false, warnings: ['fetch_error:could not resolve host'] }));
    await app.press(app.panel.querySelector('#btn-update-check'));
    const seen = { failed: facing(app) };
    await app.answer(app.asked.shift(), gitFailed('qa', WRITING)); // the Check's own reading back of the offer
    const asks = await app.cue();
    await app.answer(asks.page, gitFailed('qa', WRITING));
    await app.answer(asks.row, gitFailed('qa', WRITING));
    seen.unread = reading(app);
    app.close();
    seen.closed = app.row();
    await app.answer(await app.askRow(), offer('qa', WRITING));
    seen.whole = [app.pill(), app.row()];
    // A failed check ends no standing offer (update_status.js readProvesOffer/mergeRead): the page and the closed row
    // say the failure itself, while the version row's capsule keeps pointing at the verified offer that still stands —
    // the unread passive read cannot erase it either (the facts of a check stay together).
    assert.deepEqual(seen, { failed: [FAILED[0], 'check (held)', 'Update', FAILED[1]],
        unread: ['Update', ...UNREFRESHED, 'Last confirmed <age>: 7.13.3 → 7.14.0 · The last check did not finish.', 'check', true, true],
        closed: FAILED[1], whole: ['Update', OFFERED[1]] });
});

test('a Check the server answered as unmanaged (its official remote could not be set) over a known offer, then a read that fails: the page says that failure beside the last confirmed version, with Check again', async (t) => {
    const app = start(t);
    await app.boot(offer('qa', WRITING));
    app.routes.set('/api/update/check', response({ ...status('qa', WRITING), managed: false, check_ok: false, warnings: ['remote_config_error:could not set the official remote'] }));
    await app.press(app.panel.querySelector('#btn-update-check'));
    const seen = { refused: facing(app) };
    await app.answer(app.asked.shift(), { error: 'starting' }, 503); // the Check's own reading back of the offer
    const asks = await app.cue();
    await app.answer(asks.page, { error: 'starting' }, 503);
    await app.answer(asks.row, { error: 'starting' }, 503);
    seen.failed = reading(app);
    assert.deepEqual(seen, { refused: ['Managed updates are unavailable for this checkout.', '', '', 'Managed updates unavailable'],
        failed: ['', ...UNREFRESHED, 'Last confirmed <age>: 7.13.3 → 7.14.0 · The last check could not run: the update source is not set up in this checkout.', 'check', true, true] });
});

// ---- (10) The attempt's own record orders the installation and a check's stamp only its channel; the page's own restart is the capsule's too ----

const REVIEW = 'A conflicting update is being resolved under review';
const AT_REVIEW = [`${REVIEW}.`, '', 'Updating…', REVIEW];
const UP_TO_DATE = ['Up to date · 7.14.0', 'describe', '', 'Up to date · 7.14.0'];
// The server begins an attempt only while no transaction is active (control.py answers 409 "a managed update is already
// in progress"), and a transaction whose check passed is ended by the next boot. So of two reads out together the one
// asked later can have read the older record in two orders: the attempt as the booting server holds it until it
// concludes it (the earlier generation's record, its transaction still awaiting the restart) against its end, and an
// ended attempt against the next one, begun since.
const BOOTING = { ...PASSED, update_progress: { ...PASSED.update_progress, current_generation: false } };
const ENDED = current('qa', { current_version: '7.14.0', update_progress: { ...PASSED.update_progress, outcome: 'applied',
    outcome_at: '2026-12-06T12:40:00Z', current_generation: false } });
const BEGUN = { ...resolution({ phase: 'committing_assisted' }, 8, 45), current_version: '7.14.0', latest_version: '7.14.1' };
const PLAN = { available: true, kind: 'clean', base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40), local_dirty_count: 0 };
// The attempt an Apply answered "restart required" for, as the server then holds it.
const OWED = { update_progress: { operation_id: 'op-9', active: false, stage: 'applying', current_generation: true, tx_attempt_id: 'tx-9', result: 'restart_required',
    restart_required: true, started_at: '2026-12-06T12:30:00Z', stage_started_at: '2026-12-06T12:30:10Z' },
    update_tx: { active: true, phase: 'pending_boot_smoke', task_id: '', restart_required: true, attempt_id: 'tx-9', pre_restart_smoke: 'passed' } };
// Two reads, the second asked after the first: a notice makes the page ask and then the version row; for the page to ask
// last the row asks alone and a return to the Dashboard makes the page in view read once, under what it shows.
const asksInOrder = async (app, late) => {
    if (late === 'the version row') { const asks = await app.cue(); return [asks.page, asks.row]; }
    const row = await app.askRow();
    await app.go('settings');
    await app.go('dashboard');
    return [row, app.asked.shift()];
};
// Apply pressed, confirmed and answered "restart required" by this window's own request.
const applyAnsweredRestart = async (app) => {
    app.routes.set('/api/update/preflight', response({ merge_plan: PLAN }));
    app.routes.set('/api/update/apply', response({ status: 'restart_required' }));
    const pressed = app.press();
    await settle();
    await app.confirm();
    await pressed;
    await settle();
};

for (const [ahead, before, newer, said] of [['its end', BOOTING, ENDED, UP_TO_DATE], ['the next attempt, begun after its end', ENDED, BEGUN, AT_REVIEW]]) {
    for (const late of ['the version row', 'the page']) {
        test(`an attempt, then ${ahead}, read first: the answer ${late} asked after it, which read the record as it was before, takes nothing back on the page, the capsule or the closed row, under a newer check stamp too`, async (t) => {
            const app = start(t);
            await app.boot(before);
            const [first, last] = await asksInOrder(app, late);
            await app.answer(first, newer);
            const seen = { read: facing(app) };
            await app.answer(last, { ...before, checked_at: '2026-12-06T12:50:00Z' });
            seen.late = facing(app);
            app.close();
            seen.closed = app.row();
            assert.deepEqual(seen, { read: said, late: said, closed: said[3] });
            assert.deepEqual([sentNothing(app), app.asked.length], [0, 0]);
        });
    }
}

test('an attempt begun but never saved is no proof against a reading asked after it that names it no longer (its server lost it with the process): the attempt before it speaks again', async (t) => {
    const app = start(t);
    await app.boot(ENDED);
    const both = async (read) => { const asks = await app.cue(); await app.answer(asks.page, read); await app.answer(asks.row, read); return facing(app); };
    const seen = { unsaved: await both({ ...BEGUN, update_progress: { ...BEGUN.update_progress, retention_unconfirmed: true } }), after: await both(ENDED) };
    assert.deepEqual(seen, { unsaved: AT_REVIEW, after: UP_TO_DATE });
});

test('a check the server could not cache leaves every later read the older stamp: such a read that says the same of the attempt changes nothing, and a new attempt, then its restart check passed, speak under it on the page, the capsule and the row', async (t) => {
    const app = start(t);
    await app.boot(offer('qa', { checked_at: '2026-12-06T12:45:00Z', latest_version: '7.14.1', check_ok: true }));
    // Each reading is the cache's older check (12:00, 7.14.0); the page asks first, and each step says the page's answer, then the row's.
    const both = async (cached) => {
        const asks = await app.cue();
        await app.answer(asks.page, cached);
        const first = facing(app);
        await app.answer(asks.row, cached);
        return [first, facing(app)];
    };
    const seen = { sameAttempt: await both(offer('qa')), newAttempt: await both(resolution({ phase: 'committing_assisted' }, 8, 31)),
        passed: await both(resolution({ phase: 'pending_boot_smoke', pre_restart_smoke: 'passed' }, 8, 31)) };
    app.close();
    seen.closed = app.row();
    const newer = ['Update available: 7.13.3 → 7.14.1', 'update', 'Update', '7.13.3 → 7.14.1'];
    assert.deepEqual(seen, { sameAttempt: [newer, newer], newAttempt: [AT_REVIEW, AT_REVIEW], passed: [RESTART_READY, RESTART_READY], closed: WAITING });
    assert.equal(sentNothing(app), 0);
});

for (const row of ['read nothing of it', 'read the server\'s record of it']) {
    test(`Apply answered "restart required" and the version row ${row}: Restart now is asked once, the capsule says a restart and never the update while the page waits, and the server coming back ends it everywhere`, async (t) => {
        const app = start(t);
        await app.boot(offer('qa', { check_ok: true }));
        await applyAnsweredRestart(app);
        if (row !== 'read nothing of it') { const asks = await app.cue(); await app.answer(asks.page, offer('qa', OWED)); await app.answer(asks.row, offer('qa', OWED)); }
        const seen = { told: facing(app) };
        app.routes.set('/api/command', response({ status: 'ok' }));
        await app.press();
        seen.waiting = [...facing(app), menu(app)];
        app.ws.emit('open', { previouslyConnected: true });
        await settle();
        while (app.asked.length) await app.answer(app.asked.shift(), current('qa', { current_version: '7.14.0', checked_at: '2026-12-06T12:45:00Z',
            update_progress: { ...OWED.update_progress, outcome: 'applied', outcome_at: '2026-12-06T12:44:00Z', current_generation: false } }));
        seen.back = facing(app);
        // While the page waits on the restart it just requested, the capsule says that wait even if the row read the pre-restart `restart_required` record.
        assert.deepEqual(seen, { told: [`${RESTART}.`, 'restart', 'Restart', RESTART],
            waiting: ['Restarting the server…', 'restart (held)', 'Updating…', 'Restarting the server…', 'Restarting the server…'],
            back: UP_TO_DATE });
        assert.deepEqual([app.posts('/api/update/apply'), app.posts('/api/command')], [1, 1]);
    });
}

// The one control of what Restart now rests on (CLIENT_CONTRACT §15): the page, its action, the capsule, the row, what
// the hint says was last reported, Replace held (it is free only under a status read whole with no transaction) and
// Restore hidden.
test('what Restart now rests on: this window\'s own answer stays through reads that fail and the capsule offers nothing else; the restart the server reported is only Last reported, with Check again, once a read fails, and offered again by a whole read; the attempt\'s end, then the next attempt, speak, and the record before each does not return under a newer check stamp', async (t) => {
    const app = start(t);
    await app.boot(offer('qa', { check_ok: true }));
    const said = () => [...facing(app), hintSaid(app).split('Last reported · ')[1] || '', ...guards(app).slice(1)];
    const notice = async (page, row = page) => {
        const asks = await app.cue();
        for (const [ask, reply] of [[asks.page, page], [asks.row, row]]) await app.answer(ask, ...(reply ? [reply] : [{ error: 'starting' }, 503]));
        return said();
    };
    const seen = { read: said() };
    await applyAnsweredRestart(app);
    // After the restart its boot concludes the attempt, and the next one begins only then: each time the read asked later
    // still read the record before, and carries the newer check stamp.
    const concluded = { current_version: '7.14.0', update_progress: { ...OWED.update_progress, outcome: 'applied', outcome_at: '2026-12-06T12:44:00Z', current_generation: false } };
    Object.assign(seen, { ownAnswerThenUnread: await notice(null), wholeRead: await notice(offer('qa', OWED)), thenUnread: await notice(null),
        wholeReadAgain: await notice(offer('qa', OWED)),
        ended: await notice(current('qa', concluded), offer('qa', { ...OWED, update_progress: { ...OWED.update_progress, current_generation: false }, checked_at: '2026-12-06T12:55:00Z' })),
        next: await notice({ ...resolution({ phase: 'committing_assisted' }, 10, 50), current_version: '7.14.0', latest_version: '7.14.1' }, current('qa', { ...concluded, checked_at: '2026-12-06T12:58:00Z' })) });
    const restart = [`${RESTART}.`, 'restart', 'Restart', RESTART, '', true, true];
    assert.deepEqual(seen, { read: ['Update available: 7.13.3 → 7.14.0', 'update', 'Update', '7.13.3 → 7.14.0', '', false, true], ownAnswerThenUnread: restart, wholeRead: restart,
        thenUnread: ['Could not refresh update status.', 'check', 'Restart', 'Could not refresh update status', `${RESTART}. Restart Ouroboros to finish.`, true, true],
        wholeReadAgain: restart, ended: [...UP_TO_DATE, '', false, true], next: [...AT_REVIEW, '', true, true] });
    assert.deepEqual([app.posts('/api/update/apply'), app.posts('/api/command'), app.posts('/api/update/check')], [1, 0, 0]);
});

// ---- (11) A check's stamp orders only the checks of one installed revision: the checkout HEAD's SHA where both reads
// name one (a version string can be the same on two development commits), else its version ----

const HEAD_A = 'a'.repeat(40), HEAD_B = 'b'.repeat(40);
// The server's passive read after the installed revision changed (supervisor/git_ops_updates.py): availability is
// recomputed for the new HEAD from the cached tip, whose stamp is the cache's; an explicit check whose cache write
// failed left the window an offer of the HEAD before under a newer stamp.
const installs = [
    ['an update applied and concluded (its attempt record says so)', offer('qa', { current_sha: HEAD_A, checked_at: '2026-12-06T12:45:00Z', latest_version: '7.14.1', check_ok: true }),
        offer('qa', { current_sha: HEAD_A }),
        current('qa', { current_sha: HEAD_B, current_version: '7.14.1', checked_target_sha: HEAD_B, behind: 0, ahead: 0,
            update_progress: { ...PASSED.update_progress, outcome: 'applied', outcome_at: '2026-12-06T12:40:00Z', current_generation: false } }),
        'Up to date · 7.14.1'],
    ['a new development commit under the same version string, with no attempt record', offer('qa', { current_version: '7.14.0', current_sha: HEAD_A, checked_at: '2026-12-06T12:45:00Z', check_ok: true }),
        offer('qa', { current_version: '7.14.0', current_sha: HEAD_A }),
        current('qa', { current_version: '7.14.0', current_sha: HEAD_B, checked_target_sha: HEAD_B, behind: 0, ahead: 0 }),
        'Up to date · 7.14.0'],
];
for (const [what, held, sameHeadOlder, installed, upToDate] of installs) {
    test(`${what}: the read of the new HEAD speaks on the page, the capsule and the closed row though the offer of the HEAD before carries a newer check stamp, and a read that then fails says its last confirmed words, not the old offer; on the same HEAD the older stamp still changes nothing`, async (t) => {
        const app = start(t);
        await app.boot(held);
        const both = async (page, row = page) => {
            const asks = await app.cue();
            for (const [ask, read] of [[asks.page, page], [asks.row, row]]) await app.answer(ask, ...(read ? [read] : [{ error: 'starting' }, 503]));
            return facing(app);
        };
        const offered = facing(app);
        const seen = { sameHead: await both(sameHeadOlder), installed: await both(installed) };
        seen.failed = [...(await both(null)), hintSaid(app)];
        app.close();
        seen.closed = app.row();
        assert.deepEqual(seen.sameHead, offered, 'the same HEAD: the newer check stands (control)');
        assert.deepEqual(seen, { sameHead: offered, installed: [upToDate, 'describe', '', upToDate], closed: upToDate,
            failed: [UNREFRESHED[0], 'check', '', UNREFRESHED[1], `Last confirmed <age>: ${upToDate}`] });
        assert.equal(sentNothing(app), 0);
    });
}

// The new HEAD's own passive read when it holds no check of its own: an empty cache (official_status_requires_check, no
// stamp) or a git status that failed (HTTP 200 status_error, git_ops_updates.py reads HEAD before it). Neither confirms
// anything of it, and neither makes the HEAD before's offer its words; nor does a read that fails after.
for (const [what, read, said, closed] of [
    ['with no check of its own yet', unchecked, ['Official update status has not been checked yet.', 'describe', '', 'Not checked'], 'Not checked'],
    ['whose git status failed (HTTP 200)', gitFailed, ['Update status is unknown.', 'describe', '', 'Update status is unknown'], 'Update status is unknown'],
]) {
    test(`the new HEAD read ${what}: the offer of the HEAD before is no longer said, by the page, the capsule, a read that then fails or the closed row`, async (t) => {
        const app = start(t);
        await app.boot(offer('qa', { current_sha: HEAD_A, current_version: '7.14.0', checked_at: '2026-12-06T12:45:00Z', latest_version: '7.14.1', check_ok: true }));
        const both = async (answer) => {
            const asks = await app.cue();
            for (const ask of [asks.page, asks.row]) await app.answer(ask, ...(answer ? [answer] : [{ error: 'starting' }, 503]));
            return facing(app);
        };
        const seen = { read: await both(read('qa', { current_sha: HEAD_B, current_version: '7.14.0' })) };
        seen.failed = [...(await both(null)), hintSaid(app)];
        app.close();
        seen.closed = app.row();
        assert.doesNotMatch(JSON.stringify(seen), /7\.14\.1|Up to date/);
        assert.deepEqual(seen, { read: said, closed,
            failed: ['Update status is unknown.', 'describe', '', 'Update status is unknown', 'Run a check to get the official status.'] });
        assert.equal(sentNothing(app), 0);
    });
}

// The SAME HEAD's passive read whose cache could not establish availability (git_ops_updates.py:
// official_status_requires_check, no stamp of its own): its `available: false` and empty tip are the producer's
// defaults, not findings, so the standing verified check keeps its facts together everywhere — the row keeps the
// offer and broadcasts a reading no surface can read as "Up to date" while the offer's own arrival toast still
// stands (Neon 1, run-8bb7d3e43305 §1).
test('the same HEAD\u2019s unchecked passive read keeps the standing offer said by every surface, never a false "Up to date"', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    const asks = await app.cue();
    await app.answer(asks.page, unchecked('qa'));
    await app.answer(asks.row, unchecked('qa'));
    assert.deepEqual([app.summary(), app.row(), app.pill()], [OFFERED[0], OFFERED[1], 'Update'],
        'the row\u2019s merged reading keeps the check\u2019s facts together on the page, the closed row and the capsule');
    assert.equal(app.posts('/api/update/check'), 0, 'nothing here pressed a check');
});

test('a checkout refusal withdraws the open page and nearby offer until a newer reading, not a late GET', async (t) => {
    const app = start(t);
    const checked = offer('qa', { current_sha: HEAD_A, check_ok: true });
    const refused = status('qa', { current_sha: '', check_ok: false, warnings: ['git_checkout_unverified:proof unavailable'] });
    const green = [OFFERED[0], 'update', 'Update', OFFERED[1]];
    const held = ['Updates are waiting for Git.', 'check', '', 'Updates are waiting for Git'];
    await app.boot(checked);
    assert.deepEqual(facing(app), green);

    let asks = await app.cue();
    await app.answer(asks.row, refused);
    assert.deepEqual(facing(app), held);
    await app.answer(asks.page, checked);
    assert.deepEqual(facing(app), held, 'the older positive GET does not revive the offer');

    asks = await app.cue();
    await app.answer(asks.row, checked);
    await app.answer(asks.page, refused);
    assert.deepEqual(facing(app), green, 'the later positive read wins even with the original check stamp');
    app.close();
    assert.equal(app.row(), OFFERED[1]);
});

test('an older Check refusal cannot hide a newer status delivered while the panel was checking', async (t) => {
    const app = start(t);
    const checked = offer('qa', { current_sha: HEAD_A, check_ok: true });
    // An already admitted description writer leaves plain Check as the primary action. Its own local phase is
    // displayed while the newer header read arrives; it must not hide that read when the older request finishes.
    await app.boot(current('qa', { current_sha: HEAD_A, letter: { request: { task_id: 'describe-1', status: 'requested' } } }));
    assert.equal(app.action(), 'check');
    let finishCheck;
    app.routes.set('/api/update/check', () => new Promise((resolve) => { finishCheck = resolve; }));
    const press = app.press();
    await settle();
    assert.equal(app.posts('/api/update/check'), 1);
    assert.equal(app.action(), 'check (held)');
    const newer = await app.askRow();
    await app.answer(newer, { ...checked, checked_at: '2026-12-06T12:10:00Z', latest_version: '7.14.1' });
    await app.answer(finishCheck, status('qa', { current_sha: '', check_ok: false, warnings: ['git_checkout_unverified:an older result'] }));
    await press;
    assert.deepEqual(facing(app), ['Update available: 7.13.3 → 7.14.1', 'update', 'Update', '7.13.3 → 7.14.1']);
});

// The version row asked first and its read of the HEAD before answers after the page's own later read of the new HEAD,
// whose git status failed (HTTP 200, shared with no one): the row takes and shares it, and the page's next read fails
// (503). Whether or not an offer was held, that late offer is not the page's last confirmed reading; of the same HEAD it is.
for (const [what, held, head, last] of [
    ['an offer of the HEAD before held', true, HEAD_B, ''],
    ['nothing confirmed held', false, HEAD_B, ''],
    ['an offer held, the same HEAD (control)', true, HEAD_A, 'Last confirmed <age>: 7.13.3 → 7.14.1'],
]) {
    test(`the version row's offer of the HEAD before answers after the page's later read of the new HEAD failed its git status, ${what}: a read that then fails says the page's revision only`, async (t) => {
        const app = start(t);
        const old = (at) => offer('qa', { current_sha: HEAD_A, checked_at: at, latest_version: '7.14.1', check_ok: true });
        await app.boot(held ? old('2026-12-06T12:45:00Z') : unchecked('qa', { current_sha: HEAD_A }));
        const gets = app.calls.length;
        const late = await app.askRow();
        app.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
        await settle();
        await app.answer(app.asked.shift(), gitFailed('qa', head === HEAD_A ? { current_sha: HEAD_A } : { current_sha: head, current_version: '7.14.1' }));
        await app.answer(late, old('2026-12-06T12:50:00Z'));
        app.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
        await settle();
        await app.answer(app.asked.shift(), { error: 'starting' }, 503);
        const failed = [app.summary(), app.action(), hintSaid(app)];
        assert.deepEqual(failed, last ? [UNREFRESHED[0], 'check', last] : ['Update status is unknown.', 'describe', 'Run a check to get the official status.']);
        assert.deepEqual([app.calls.filter((each) => each === '/api/update/status').length, app.asked.length, sentNothing(app)],
            [app.calls.slice(0, gets).filter((each) => each === '/api/update/status').length + 3, 0, 0], 'no read beyond the three asked');
    });
}

// An attempt that concluded `applied` changed the installation even where both readings name one HEAD (the checkout had
// moved before the earlier one was read): the check held from before it is not carried into the read that says so. Later
// checks of that installation order by their stamps as ever, the server keeping the same `applied` record in each.
test('an update read as concluded (applied) under the HEAD a newer offer was read at: that offer is no longer said; a later check under the same record speaks, and an older one after it changes nothing', async (t) => {
    const app = start(t);
    const running = { ...CONCLUDED, active: true, result: undefined, outcome: undefined, outcome_at: undefined, concluded_by: undefined };
    await app.boot(offer('qa', { current_sha: HEAD_B, checked_at: '2026-12-06T12:45:00Z', latest_version: '7.14.1', check_ok: true, update_progress: running }));
    const both = async (answer) => {
        const asks = await app.cue();
        for (const ask of [asks.page, asks.row]) await app.answer(ask, answer);
        return [app.pill(), ...facing(app)];
    };
    const applied = (facts) => ({ current_sha: HEAD_B, current_version: '7.14.1', update_progress: CONCLUDED, ...facts });
    const seen = { applied: await both(current('qa', applied({ checked_target_sha: HEAD_B, behind: 0, ahead: 0 }))) };
    seen.newerCheck = await both(offer('qa', applied({ checked_at: '2026-12-06T13:00:00Z', latest_version: '7.14.2', check_ok: true })));
    seen.olderAfter = await both(current('qa', applied({ checked_target_sha: HEAD_B, behind: 0, ahead: 0 })));
    assert.doesNotMatch(JSON.stringify(seen.applied), /7\.14\.1 → |new changes|Update available|"Update"/);
    assert.match(JSON.stringify(seen.newerCheck), /7\.14\.2/);
    assert.deepEqual(seen.olderAfter, seen.newerCheck, 'an older stamp under the same applied record changes nothing (control)');
    assert.equal(sentNothing(app), 0);
});

test('a channel saved while both readers\' reads of the selection left are out, then the version row\'s own read of the new one fails (503): the reads asked before the save say nothing anywhere, and the page\'s whole read asked after it is the capsule\'s too', async (t) => {
    const app = start(t);
    await app.boot(offer('qa'));
    const before = await app.cue();                // out when the save lands
    const elsewhere = updateReadTicket();          // a read asked before the save too, said to the version row alone
    await app.choose('stable');
    await app.answer(before.page, offer('qa', { latest_version: '7.14.1' }));
    await app.answer(before.row, offer('qa', { latest_version: '7.14.1' }));
    const said = () => [app.pill(), menu(app), app.summary(), app.row()];
    const seen = { olderReads: [...said(), app.asked.length] };
    const [page, row] = app.asked.splice(0);
    await app.answer(row, { error: 'starting' }, 503);
    app.window.dispatchEvent(new CustomEvent('ouro:update-status-read', { detail: { status: offer('qa', { latest_version: '7.14.1' }), ticket: elsewhere, source: 'page' } }));
    await settle();
    seen.olderShared = said();
    await app.answer(page, offer('stable', { latest_version: '7.14.2' }));
    seen.newSelection = said();
    assert.equal(/7\.14\.1/.test(JSON.stringify(seen)), false, 'no read of the selection left speaks');
    assert.match(seen.newSelection[1], /7\.14\.2/);
    assert.deepEqual(seen, { olderReads: ['', '', 'Loading update status…', 'Loading update status…', 2],
        olderShared: ['', '', 'Loading update status…', 'Loading update status…'], newSelection: ['Update', seen.newSelection[1], 'Update available: 7.13.3 → 7.14.2', '7.13.3 → 7.14.2'] });
    assert.deepEqual([app.asked.length, sentNothing(app)], [0, 0], 'no read beyond one per reader after the save');
});

// A restart's own reconciliation that reads the new HEAD whole is that HEAD's reading on every surface: the version row's
// read failing (503) and then the page's next read failing say nothing of the offer of the HEAD before. A direct Restart of
// the same HEAD still on offer keeps its offer as the last confirmed reading.
const HELD_A = offer('qa', { current_sha: HEAD_A, checked_at: '2026-12-06T12:45:00Z', check_ok: true,
    update_tx: { active: true, phase: 'pending_boot_smoke', task_id: '', restart_required: true, attempt_id: 'tx-9', pre_restart_smoke: 'passed' } });
for (const first of ['sidebar', 'panel']) {
    test(`restart checkout refusal (${first} answers first) settles the wait and Check again restores the offer`, async (t) => {
        const app = start(t);
        await app.boot(HELD_A);
        assert.equal(app.action(), 'restart');
        app.routes.set('/api/command', response({ status: 'ok' }));
        await app.press();
        assert.equal(app.summary(), 'Restarting the server…');
        app.ws.emit('open', { previouslyConnected: true });
        await settle();
        const [panel, sidebar] = app.asked.splice(0);
        const refused = status('qa', { remote: '', remote_branch: '', target_ref: '', current_sha: '', check_ok: false,
            warnings: ['git_checkout_unverified:proof unavailable'] });
        if (first === 'panel') {
            await app.answer(panel, HELD_A);  // a reconnect alone has not finished the boot-owned transaction
            assert.equal(app.summary(), 'Restarting the server…');
        }
        await app.answer(sidebar, refused);
        assert.deepEqual([app.summary(), app.action(), app.primary.textContent,
            app.panel.querySelector('#btn-update-replace').disabled], ['Updates are waiting for Git.', 'check', 'Check again', true]);
        const checked = offer('qa', { check_ok: true, current_sha: HEAD_B, checked_at: '2026-12-06T12:50:00Z' });
        app.routes.set('/api/update/check', response(checked));
        await app.press();
        if (first === 'sidebar') await app.answer(panel, HELD_A);  // cannot undo a newer post-reconnect reading or Check
        assert.deepEqual(facing(app), [OFFERED[0], 'update', 'Update', OFFERED[1]]);
        assert.equal(app.panel.querySelector('#btn-update-replace').disabled, false);
        assert.deepEqual([app.asked.length, app.posts('/api/command'), app.posts('/api/update/check')], [0, 1, 1]);
    });
}

test('a post-reconnect offer settles Restart and an earlier checkout refusal cannot withdraw it', async (t) => {
    const app = start(t);
    await app.boot(HELD_A);
    app.routes.set('/api/command', response({ status: 'ok' }));
    await app.press();
    app.ws.emit('open', { previouslyConnected: true });
    await settle();
    const [panel, sidebar] = app.asked.splice(0);
    await app.answer(sidebar, offer('qa', { check_ok: true, current_sha: HEAD_B, checked_at: '2026-12-06T12:50:00Z' }));
    await app.answer(panel, status('qa', { current_sha: '', check_ok: false, warnings: ['git_checkout_unverified:older failure'] }));
    assert.deepEqual(facing(app), [OFFERED[0], 'update', 'Update', OFFERED[1]]);
    assert.deepEqual([app.asked.length, app.posts('/api/command'), app.posts('/api/update/check')], [0, 1, 0]);
});

const restartRefusal = (channel = 'qa') => status(channel, { current_sha: '', check_ok: false,
    warnings: ['git_checkout_unverified:the checkout was not verified'] });
const reopen = (app) => { app.ws.emit('open', { previouslyConnected: true }); return settle(); };
const askPanel = async (app) => {
    app.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    await settle();
    return app.asked.shift();
};
const startRestart = async (app) => {
    await app.boot(HELD_A);
    app.routes.set('/api/command', response({ status: 'ok' }));
    await app.press();
    assert.equal(app.summary(), 'Restarting the server…');
};

for (const reader of ['ordinary panel', 'sidebar']) {
    test(`Restart ignores a checkout refusal requested before reconnect (${reader})`, async (t) => {
        const app = start(t);
        await startRestart(app);
        const before = [...facing(app), app.marked(), hintSaid(app)];
        const old = await (reader === 'sidebar' ? app.askRow() : askPanel(app));
        let currentReads;
        if (reader === 'ordinary panel') {
            await reopen(app);
            currentReads = app.asked.splice(0);  // the old core's request answers after the new socket opens
        }
        await app.answer(old, restartRefusal('stable'));
        assert.deepEqual([...facing(app), app.marked(), hintSaid(app)], before);
        assert.equal(app.headerRead().status.update_channel, 'qa');
        assert.equal(app.asked.length, 0, 'a refused stale read does not initiate a selection refresh');
        if (!currentReads) { await reopen(app); currentReads = app.asked.splice(0); }
        const [panel, sidebar] = currentReads;
        await app.answer(panel, HELD_A);
        await app.answer(sidebar, HELD_A);
        assert.equal(app.summary(), 'Restarting the server…', 'reconnect alone does not clear pending boot smoke');
        assert.equal(app.posts('/api/command'), 1);
    });
}

test('Restart ignores a shared checkout refusal issued before a newer boot cue', async (t) => {
    const app = start(t);
    await startRestart(app);
    await reopen(app);
    const [oldPanel, oldSidebar] = app.asked.splice(0);
    const oldHomeTicket = updateReadTicket();
    app.ws.emit('update_status_ready');
    const before = [...facing(app), app.marked(), hintSaid(app)];
    app.window.dispatchEvent(new CustomEvent('ouro:update-status-read', {
        detail: { status: restartRefusal('stable'), ticket: oldHomeTicket, source: 'home' },
    }));
    await settle();
    assert.deepEqual([...facing(app), app.marked(), hintSaid(app)], before);
    assert.equal(app.headerRead().status.update_channel, 'qa');
    await app.answer(oldPanel, HELD_A);
    await app.answer(oldSidebar, HELD_A);
    for (const reply of app.asked.splice(0)) await app.answer(reply, HELD_A);
    assert.equal(app.action(), 'restart', 'only status read after readiness reveals the durable Restart action');
    assert.equal(app.posts('/api/command'), 1);
});

for (const reader of ['dedicated panel', 'ordinary panel', 'sidebar']) {
    test(`Restart accepts a post-reconnect checkout refusal after socket close (${reader})`, async (t) => {
        if (reader === 'dedicated panel') t.mock.timers.enable({ apis: ['setTimeout'] });
        const app = start(t);
        await startRestart(app);
        await reopen(app);
        const [panel, sidebar] = app.asked.splice(0);
        let reply, older;
        if (reader === 'dedicated panel') {
            // The first dedicated GET is issued before the sidebar's, so its normal retry must be the refusal.
            // A socket cue would supersede the outstanding sidebar request and stop testing its late answer.
            await app.answer(panel, { error: 'starting' }, 503);
            assert.equal(app.summary(), 'Restarting the server…');
            t.mock.timers.tick(2000);
            await settle();
            assert.equal(app.asked.length, 1, 'only the dedicated status read retried');
            reply = app.asked.shift();
            older = [sidebar];
        } else if (reader === 'ordinary panel') {
            reply = await askPanel(app);
            older = [panel, sidebar];
        } else {
            reply = sidebar;
            older = [panel];
        }
        app.ws.emit('close');
        await app.answer(reply, restartRefusal());
        assert.deepEqual(facing(app), ['Updates are waiting for Git.', 'check', '', 'Updates are waiting for Git']);
        for (const other of older) await app.answer(other, HELD_A);
        assert.deepEqual(facing(app), ['Updates are waiting for Git.', 'check', '', 'Updates are waiting for Git']);
        app.routes.set('/api/update/check', response(offer('qa', { check_ok: true, current_sha: HEAD_B })));
        await app.press();
        assert.deepEqual(facing(app), [OFFERED[0], 'update', 'Update', OFFERED[1]], 'a fresh Check does not unmask a hidden Restarting phase');
        assert.deepEqual([app.asked.length, app.posts('/api/command'), app.posts('/api/update/check')], [0, 1, 1]);
    });
}

test('a newer sidebar read replaces a post-reconnect checkout refusal with the durable Restart action', async (t) => {
    const app = start(t);
    await startRestart(app);
    await reopen(app);
    const [panel, sidebar] = app.asked.splice(0);  // dedicated asked first, sidebar asked later
    app.ws.emit('close');
    await app.answer(panel, restartRefusal());
    assert.deepEqual(facing(app), ['Updates are waiting for Git.', 'check', '', 'Updates are waiting for Git']);

    await app.answer(sidebar, HELD_A);
    assert.deepEqual([app.summary(), app.action(), app.primary.textContent, app.row(), app.headerRead().status.current_sha],
        [`${WAITING}.`, 'restart', 'Restart now', WAITING, HEAD_A], 'fresh checkout proof exposes the transaction, not a local Restarting wait');
    assert.equal(app.posts('/api/command'), 1, 'a status result does not send a new Restart');
    await app.press();
    assert.equal(app.summary(), 'Restarting the server…');
    await reopen(app);
    const recovered = offer('qa', { check_ok: true, current_sha: HEAD_B });
    const reads = app.asked.splice(0);
    assert.equal(reads.length, 2);
    for (const read of reads) await app.answer(read, recovered);
    assert.deepEqual(facing(app), [OFFERED[0], 'update', 'Update', OFFERED[1]]);
    assert.deepEqual([app.asked.length, app.posts('/api/command'), app.posts('/api/update/check')], [0, 2, 0]);
});

for (const [kind, body, code] of [['unread status', gitFailed('qa'), 200], ['HTTP failure', { error: 'starting' }, 503]]) {
    test(`Restart can settle after an ordinary panel read returns ${kind}`, async (t) => {
        const app = start(t);
        await startRestart(app);
        await reopen(app);
        const [panel, sidebar] = app.asked.splice(0);
        await app.answer(sidebar, { error: 'starting' }, 503);
        await app.answer(await askPanel(app), body, code);
        assert.equal(app.summary(), 'Restarting the server…');
        await app.answer(panel, offer('qa', { check_ok: true, current_sha: HEAD_B }));
        assert.deepEqual(facing(app), [OFFERED[0], 'update', 'Update', OFFERED[1]]);
        assert.deepEqual([app.asked.length, app.posts('/api/command')], [0, 1]);
    });
}

test('Restart uses the same socket boot cue when the newer sidebar read wins', async (t) => {
    const app = start(t);
    await startRestart(app);
    await reopen(app);
    const [oldPanel, oldSidebar] = app.asked.splice(0);
    app.ws.emit('update_status_ready');
    await app.answer(oldPanel, HELD_A);
    await app.answer(oldSidebar, HELD_A);
    const [panel, sidebar] = app.asked.splice(0);  // panel asked first, the sidebar answers first
    await app.answer(sidebar, HELD_A);
    assert.equal(app.action(), 'restart', 'the current boot cue makes the durable action visible even before the panel response');
    await app.answer(panel, HELD_A);
    assert.equal(app.action(), 'restart');
    assert.deepEqual([app.asked.length, app.posts('/api/command')], [0, 1]);
});

test('Restart does not use a previous socket boot cue when the newer sidebar read wins', async (t) => {
    const app = start(t);
    await startRestart(app);
    await reopen(app);
    const [firstPanel, firstSidebar] = app.asked.splice(0);
    app.ws.emit('update_status_ready');
    await app.answer(firstPanel, HELD_A);
    await app.answer(firstSidebar, HELD_A);
    const [oldPanel, oldSidebar] = app.asked.splice(0);
    app.ws.emit('close');
    await reopen(app);
    await app.answer(oldPanel, HELD_A);
    await app.answer(oldSidebar, HELD_A);
    const [newPanel, newSidebar] = app.asked.splice(0);
    await app.answer(newSidebar, HELD_A);
    await app.answer(newPanel, HELD_A);
    assert.equal(app.summary(), 'Restarting the server…', 'this connection has no completed boot cue');
    app.ws.emit('update_status_ready');
    await settle();
    const [readyPanel, readySidebar] = app.asked.splice(0);
    await app.answer(readyPanel, HELD_A);
    await app.answer(readySidebar, HELD_A);
    assert.equal(app.action(), 'restart');
    assert.deepEqual([app.asked.length, app.posts('/api/command')], [0, 1]);
});

for (const [what, settled, stale] of [
    ['the new HEAD read up to date (applied)', current('qa', { current_sha: HEAD_B, current_version: '7.14.0', checked_at: '2026-12-06T12:50:00Z', checked_target_sha: HEAD_B, behind: 0, ahead: 0,
        update_progress: { ...PASSED.update_progress, outcome: 'applied', outcome_at: '2026-12-06T12:48:00Z', current_generation: true } }), true],
    ['the new HEAD read unchecked', unchecked('qa', { current_sha: HEAD_B, current_version: '7.14.0' }), true],
    ['the same HEAD still on offer (control)', offer('qa', { current_sha: HEAD_A, checked_at: '2026-12-06T12:45:00Z', check_ok: true }), false],
]) {
    test(`a restart's own read of ${what}, then the version row's read fails and the page's next read fails: the capsule and the page say that reading's revision only`, async (t) => {
        const app = start(t);
        await app.boot(offer('qa', { current_sha: HEAD_A, checked_at: '2026-12-06T12:45:00Z', check_ok: true }));
        const applied = await app.cue();
        await app.answer(applied.page, HELD_A); await app.answer(applied.row, HELD_A);
        app.routes.set('/api/command', response({ status: 'ok' }));
        await app.press();
        const gets = () => app.calls.filter((each) => each === '/api/update/status').length;
        const before = gets();
        app.ws.emit('open', { previouslyConnected: true });
        await settle();
        const [pageAsk, rowAsk] = [app.asked.shift(), app.asked.shift()];
        await app.answer(pageAsk, settled);
        await app.answer(rowAsk, { error: 'starting' }, 503);
        const reconciled = [...facing(app), hintSaid(app)];
        app.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
        await settle();
        await app.answer(app.asked.shift(), { error: 'starting' }, 503);
        const failed = [...facing(app), hintSaid(app)];
        if (stale) assert.doesNotMatch(JSON.stringify([reconciled, failed]), /Update"|7\.13\.3 → 7\.14\.0/, 'nothing of the offer of the HEAD before');
        else assert.deepEqual([reconciled[2], failed[2], failed[4]], ['Update', 'Update', 'Last confirmed <age>: 7.13.3 → 7.14.0'], 'the same revision keeps its offer');
        assert.deepEqual([gets() - before, app.asked.length, app.posts('/api/command')], [3, 0, 1], 'one read per reader and the page\'s next, one Restart');
    });
}

// A check of the version is the version row's reading of the revision it names, failed or not: a read of another revision
// asked before it (the Settings home's, settings_home.js) says nothing over it, and a check asked before the row's own
// read of another revision says nothing over that read. Of the same revision both still speak.
const OFFER_A = offer('qa', { current_sha: HEAD_A, checked_at: '2026-12-06T12:45:00Z', latest_version: '7.14.1', check_ok: true });
for (const [what, head, stale] of [['the new HEAD', HEAD_B, true], ['the same HEAD (control)', HEAD_A, false]]) {
    test(`a check that could not reach the remote names ${what}, then the Settings home's earlier-asked read of the offer of the HEAD before: the capsule and the closed row ${stale ? 'keep the check' : 'say the offer'}`, async (t) => {
        const app = start(t);
        await app.boot(unchecked('qa', { current_sha: HEAD_A }));
        let checked;
        app.routes.set('/api/update/check', () => new Promise((resolve) => { checked = resolve; }));
        const homeTicket = updateReadTicket();
        const gets = () => app.calls.filter((each) => each === '/api/update/status').length;
        const before = gets();
        await app.checkVersion();
        checked(response({ ...status('qa', { current_sha: head, current_version: head === HEAD_B ? '7.14.1' : '7.13.3' }),
            check_ok: false, warnings: ['fetch_error:could not resolve host'] }));
        await settle();
        app.window.dispatchEvent(new CustomEvent('ouro:update-status-read', { detail: { status: OFFER_A, ticket: homeTicket, source: 'home' } }));
        await settle();
        const pill = app.pill();
        app.close();
        assert.deepEqual([pill, app.row()], stale ? ['', 'Could not check'] : ['Update', '7.13.3 → 7.14.1']);
        assert.deepEqual([gets() - before, app.posts('/api/update/check')], [0, 1], 'no read of its own, one check');
    });
}
for (const [what, rowRead, stale] of [
    ['the new HEAD unchecked', unchecked('qa', { current_sha: HEAD_B, current_version: '7.14.1' }), true],
    ['the new HEAD up to date under an older check stamp', current('qa', { current_sha: HEAD_B, current_version: '7.14.1', checked_at: '2026-12-06T12:40:00Z' }), true],
    ['the same HEAD unchecked (control)', unchecked('qa', { current_sha: HEAD_A }), false],
]) {
    test(`a check asked first answers the offer of the HEAD before after the version row's later read of ${what}: ${stale ? 'that read stands' : 'the offer speaks'}`, async (t) => {
        const app = start(t);
        await app.boot(unchecked('qa', { current_sha: HEAD_A }));
        let checked;
        app.routes.set('/api/update/check', () => new Promise((resolve) => { checked = resolve; }));
        const gets = () => app.calls.filter((each) => each === '/api/update/status').length;
        const before = gets();
        await app.checkVersion();
        await app.answer(await app.askRow(), rowRead);
        const afterRow = [app.pill(), app.row(), app.summary()];
        checked(response({ ...OFFER_A, checked_at: '2026-12-06T12:50:00Z' }));
        await settle();
        const afterCheck = [app.pill(), app.row(), app.summary()];
        if (stale) assert.deepEqual(afterCheck, afterRow, 'the earlier-asked check of the HEAD before says nothing');
        else assert.equal(afterCheck[0], 'Update', 'the same revision\'s check speaks');
        assert.deepEqual([gets() - before, app.asked.length, app.posts('/api/update/check')], [1, 0, 1]);
    });
}

// ---- (13) A manual Check whose answer never came, and one whose answer could not be read ----------------------------

// Neither a lost answer nor an unreadable one proves that the check ran, that it did not, or that it finished. Each
// press says only that gap, the last successful check stays on the page with its retry, and the raw reason is the
// card's Details. `page` is the browser's own failed request (no answer at all); `unreadable` is an OK answer whose
// body was cut before it said anything (api_client's requireBody).
for (const [what, answer, cause, raw] of [
    ['no answer at all', new TypeError('Failed to fetch'),
        'got no answer from Ouroboros; whether it ran is unknown', "Couldn't reach Ouroboros."],
    ['an answer that could not be read',
        { ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected end of JSON input'); } },
        'got an answer that could not be read; whether it ran is unknown',
        'the response to the update check could not be read'],
]) {
    test(`a manual Check with ${what} says only that and keeps the last successful check`, async (t) => {
        const app = start(t);
        const known = offer('qa', { checked_at: '2026-12-06T12:00:00Z' });
        await app.boot(known);
        app.routes.set('/api/update/check', answer);
        await app.press(app.panel.querySelector('#btn-update-check'));
        await app.answer(app.asked.shift(), known); // the offer the failed Check reads back by itself
        const hint = hintSaid(app);
        assert.equal(hint.endsWith(`The last check ${cause}. Showing the last successful check.`), true, hint);
        assert.doesNotMatch(hint, /could not start|did not finish|could not run/, 'neither a start, an absence of one nor a completion');
        assert.deepEqual([app.action(), app.summary(), app.asked.length],
            ['update', 'Update available: 7.13.3 → 7.14.0', 0], 'the offer of the last good check stands, with its check beside it');
        assert.equal(app.panel.querySelector('#btn-update-check').disabled, false, 'the retry is right there');
        assert.deepEqual(app.toasts(), [`The update check ${cause}.`]);
        // The raw reason is the card's Details' (the stub keeps the escaped apostrophe a real DOM decodes).
        const facts = app.panel.querySelector('#updates-facts').textContent.replace(/&#39;/g, "'");
        assert.equal(facts.includes('Last check failed') && facts.includes(raw), true, facts);
    });
}

// ---- A check Git answered and nothing saved: the one who pressed hears it, whatever is read around the press ----------

const C_SHA = { a: 'a'.repeat(40), b: 'b'.repeat(40), c: 'c'.repeat(40) };
const savedB = () => offer('qa', { latest_sha: C_SHA.b, latest_short_sha: 'bbbbbbbb' });
const foundC = (facts = {}) => offer('qa', { latest_version: '7.15.0', latest_sha: C_SHA.c, latest_short_sha: 'cccccccc', check_ok: true,
    checked_at: '2026-12-11T09:00:00Z', ...facts });
const unsaved = (facts = {}) => ({ check_saved: false, warnings: ['This update check could not be saved. Other windows may show an older result.'], ...facts });
const FOUND_C = 'This check found update 7.15.0 (cccccccc) but could not save it. The last saved check stays shown.';
const range = (target) => ({ base_sha: C_SHA.a, target_sha: target });
/** Press, hold the answer, and run one progress notice (the readers get the older saved B) before or after it. */
async function aroundPress(t, { url, press, notice, body, code = 200, seen = current('qa') }) {
    const app = start(t);
    await app.boot(seen);
    let reply;
    app.routes.set(url, () => new Promise((resolve) => { reply = resolve; }));
    const pressed = press(app);
    await settle();
    const drain = async () => { while (app.asked.length) await app.answer(app.asked.shift(), savedB()); };
    const notify = async () => { app.ws.emit('update_progress_changed'); await settle(); await drain(); };
    if (notice === 'before') await notify();
    await app.answer(reply, body, code);
    await drain();
    await pressed;
    await settle();
    if (notice === 'after') await notify();
    return app;
}

// The page offers Check again beside a known update; the version row is a check only where it holds none.
const CHECKS = [['the page\'s Check', (app) => app.press(app.panel.querySelector('#btn-update-check')), savedB()],
    ['the version row', (app) => app.checkVersion(), current('qa')]];
// The arrival toast announces whatever offer a reading brings; the cases below are about the press's own words.
const pressWords = (app) => app.toasts().filter((words) => !words.startsWith('An update to Ouroboros is available'));
for (const [who, press, seen] of CHECKS) {
    for (const notice of ['before', 'after']) {
        for (const [what, body, words] of [
            ['found an update and could not save it', foundC(unsaved()), [FOUND_C]],
            ['found nothing newer and could not save that', current('qa', unsaved({ check_ok: true, checked_at: '2026-12-11T09:00:00Z' })),
                ['This check found no newer update but could not save it. The last saved check stays shown.']],
            ['found an update and saved it', foundC(), []],
        ]) {
            test(`${who} ${what}, a notice ${notice} the answer: ${words.length ? 'one notice from its own answer' : 'no notice'}`, async (t) => {
                const app = await aroundPress(t, { url: '/api/update/check', press, seen, notice, body });
                assert.deepEqual([pressWords(app), app.posts('/api/update/check'), app.posts('/api/update/description')], [words, 1, 0]);
            });
        }
    }
}

const REFUSAL = 'The description record is missing or changed; nothing was requested. Check and describe again.';
const described = (reply, check = unsaved()) => ({ ...reply, checked_key: range(C_SHA.c), update: foundC(check) });
for (const notice of ['before', 'after']) {
    for (const [what, body, code, words] of [
        ['requested a writer', described({ status: 'queued', task_id: 'writer-c', key: range(C_SHA.c) }), 200,
            [`${FOUND_C} A description of aaaaaaaa → cccccccc was requested (task writer-c).`]],
        ['met an earlier update\'s writer', described({ status: 'writing', task_id: 'writer-b', key: range(C_SHA.b) }), 200,
            [`${FOUND_C} Task writer-b was already asked to describe aaaaaaaa → bbbbbbbb; no new task was requested.`]],
        ['reused a saved description', described({ status: 'current', key: range(C_SHA.c) }), 200,
            [`${FOUND_C} A saved description already covers aaaaaaaa → cccccccc; no task was requested.`]],
        ['was refused with no record to hold the request', { error: REFUSAL, reason: 'request_not_recorded', check_saved: false,
            available: true, latest_version: '7.15.0', latest_short_sha: 'cccccccc' }, 503,
        [`${FOUND_C} Could not request a description: ${REFUSAL}`]],
        ['received no admission answer after the check', { error: 'Admission did not answer', check_saved: false,
            available: true, latest_version: '7.15.0', latest_short_sha: 'cccccccc' }, 500,
        [`${FOUND_C} This press received no confirmation (Admission did not answer); whether it requested a description is unknown.`]],
        ['requested a writer after a saved check', described({ status: 'queued', task_id: 'writer-c', key: range(C_SHA.c) }, {}), 200, []],
    ]) {
        test(`Check and describe ${what}, a notice ${notice} the answer`, async (t) => {
            const app = await aroundPress(t, { url: '/api/update/description', press: (each) => each.press(), notice, body, code });
            assert.deepEqual([pressWords(app), app.posts('/api/update/description'), app.posts('/api/update/check')], [words, 1, 0]);
        });
    }
}


// An unsaved check is its press's result, never the readers' status: the saved one (here B, 7.14.0) stays the offer, and
// the writer its record names stays followed. Before, the unsaved C outranked every later read of B by its newer stamp.
const BASE = { current_sha: C_SHA.a, running_sha: C_SHA.a };
const heldB = (facts = {}) => ({ ...savedB(), ...BASE, ...facts });
const WRITER_C = { letter: { state: 'none', text: '', request: { task_id: 'writer-c', mode: 'latest', key: range(C_SHA.c), status: 'running', saved: false } } };
const drainWith = async (app, body) => { while (app.asked.length) await app.answer(app.asked.shift(), body); };
for (const order of ['the page\'s Check before it', 'the version row\'s Check during it', 'a notice after it']) {
    test(`Check and describe queues writer-c over saved B with an unsaved check of C (${order}): B stays offered and writer-c followed`, async (t) => {
        const app = start(t);
        await app.boot(current('qa', BASE));
        const checkC = () => app.routes.set('/api/update/check', response({ ...foundC(unsaved()), ...BASE }));
        if (order.startsWith('the page')) {
            checkC();
            await app.press(app.panel.querySelector('#btn-update-check'));
            await drainWith(app, heldB());
        }
        let reply;
        app.routes.set('/api/update/description', () => new Promise((resolve) => { reply = resolve; }));
        const pressed = app.press();
        await settle();
        if (order.startsWith('the version row')) { checkC(); await app.checkVersion(); await drainWith(app, heldB()); }
        const queued = described({ status: 'queued', task_id: 'writer-c', key: range(C_SHA.c) });
        await app.answer(reply, { ...queued, update: { ...queued.update, ...BASE } });
        await drainWith(app, heldB(WRITER_C));
        await pressed;
        await settle();
        if (order.startsWith('a notice')) { app.ws.emit('update_progress_changed'); await settle(); await drainWith(app, heldB(WRITER_C)); }
        const shown = app.shown();
        app.ws.emit('log', { data: { type: 'task_done', task_id: 'writer-c' } });
        await settle();
        const followed = app.asked.length > 0;
        await drainWith(app, heldB());
        assert.deepEqual([/writing the description of aaaaaaaa → cccccccc \(task writer-c\)/.test(shown), followed,
            /7\.14\.0/.test(app.summary()), /7\.15\.0/.test(shown + app.pill() + app.row()), app.posts('/api/update/description')],
        [true, true, true, false, 1]);
    });
}

// Before any check was saved, a version-row press whose answer Git found C but nothing could save, with the passive "not
// checked yet" read answered first (another Dashboard tab open): the press's toast is its own, the row and the page keep
// saying "not checked" — neither the unsaved check_ok nor its warnings (which replace "requires a check") speak for the channel.
for (const notice of ['before', 'after']) {
    test(`the version row's unsaved check of C over an unchecked channel, a notice ${notice} the answer: still "Not checked", one toast`, async (t) => {
        const app = start(t);
        await app.boot(unchecked('qa'));
        app.close();
        let reply;
        app.routes.set('/api/update/check', () => new Promise((resolve) => { reply = resolve; }));
        const pressed = app.checkVersion();
        await settle();
        const notify = async () => { app.ws.emit('update_progress_changed'); await settle(); await drainWith(app, unchecked('qa')); };
        if (notice === 'before') await notify();
        await app.answer(reply, foundC(unsaved()));
        // Nothing re-reads after a version-row press: the row must be right at once, not only after a later read.
        const atOnce = app.row();
        await pressed;
        await settle();
        if (notice === 'after') await notify();
        assert.deepEqual([pressWords(app), app.posts('/api/update/check'), atOnce, app.row(), app.summary()],
            [[FOUND_C], 1, 'Not checked', 'Not checked', 'Official update status has not been checked yet.']);
    });
}

// Check again answers for the channel another window chose meanwhile, whether or not the page has already learned it.
test('the page\'s Check again answered unsaved for another window\'s channel: no toast of that channel, one POST, the chosen channel\'s saved offer', async (t) => {
    const app = start(t);
    await app.boot(savedB());
    let reply;
    app.routes.set('/api/update/check', () => new Promise((resolve) => { reply = resolve; }));
    const pressed = app.press(app.panel.querySelector('#btn-update-check'));
    await settle();
    app.elsewhere('stable');
    await app.answer(reply, foundC(unsaved({ update_channel: 'stable' })));
    await drainWith(app, STABLE_FIRST);
    await pressed;
    await settle();
    assert.deepEqual([pressWords(app), app.posts('/api/update/check'), app.summary(), /7\.15\.0/.test(app.shown() + app.row())],
        [[], 1, NEW_OFFER[0], false]);
});

for (const [kind, body] of [
    ['unsaved', foundC(unsaved({ update_channel: 'stable' }))],
    ['failed', gitFailed('stable', { check_ok: false, warnings: ['status_error:FOREIGN_CHECK_FAILURE'] })],
]) {
    test(`the page's Check again answered ${kind} for Stable after the version row learned Stable: keep its saved offer, no result of the QA press`, async (t) => {
        const app = start(t);
        await app.boot(savedB());
        let reply;
        app.routes.set('/api/update/check', () => new Promise((resolve) => { reply = resolve; }));
        const pressed = app.press(app.panel.querySelector('#btn-update-check'));
        await settle();
        app.elsewhere('stable');
        app.ws.emit('update_progress_changed');
        await settle();
        assert.equal(app.asked.length, 1, 'only the version row can read while Check again is still pending');
        await app.answer(app.asked.shift(), STABLE_FIRST);
        assert.deepEqual([app.pill(), menu(app)], ['Update', NEW_OFFER[2]], 'the row already took the new channel');
        await app.answer(reply, body);
        assert.deepEqual([pressWords(app), app.asked.length], [[], 1], 'the stale check says nothing; the page reads once');
        await app.answer(app.asked.shift(), STABLE_FIRST);
        await pressed;
        assert.deepEqual([pressWords(app), app.posts('/api/update/check'), app.summary(), /7\.15\.0|FOREIGN_CHECK_FAILURE/.test(app.shown() + app.row())],
            [[], 1, NEW_OFFER[0], false]);
    });
}

for (const [order, code] of [['passive read succeeds', 200], ['passive read fails', 500],
    ['a later request answered first', 500], ['the passive read reports an earlier stage', 200]]) {
    test(`an unsaved check of another HEAD during a socket gap preserves the attempt (${order})`, async (t) => {
        const app = start(t);
        const saved = current('qa', BASE);
        await app.boot(saved);
        app.close();
        const newHead = { current_sha: C_SHA.b, current_version: '7.14.0', running_sha: C_SHA.a,
            update_progress: { operation_id: 'op-new', active: true, stage: 'applying', current_generation: true, tx_attempt_id: 'tx-new',
                started_at: '2026-12-11T08:40:00Z', stage_started_at: '2026-12-11T08:41:00Z' },
            update_tx: { active: true, phase: 'applying', attempt_id: 'tx-new' } };
        let reply;
        app.routes.set('/api/update/check', () => new Promise((resolve) => { reply = resolve; }));
        await app.checkVersion();
        const later = order === 'a later request answered first';
        if (later) await app.answer(await app.askRow(), saved);
        const ticket = app.headerRead().ticket;
        await app.answer(reply, foundC(unsaved(newHead)));
        const { status, ticket: appliedTicket } = app.headerRead();
        if (later) assert.equal(appliedTicket, ticket, 'a later-issued whole read stays the ticket floor');
        assert.deepEqual(status, { ...saved, update_progress: newHead.update_progress, update_tx: newHead.update_tx },
            'only the attempt and its transaction escape the unsaved check');
        assert.deepEqual([pressWords(app), app.asked.length, app.pill(), app.row()],
            [[FOUND_C], 1, 'Updating…', 'Applying the update…']);

        const earlier = { ...newHead, update_progress: { ...newHead.update_progress, stage: 'preparing', stage_started_at: newHead.update_progress.started_at } };
        await app.answer(app.asked.shift(), code === 500 ? { error: 'Status unavailable' }
            : current('qa', order.startsWith('the passive') ? earlier : newHead), code);
        assert.deepEqual([pressWords(app), app.posts('/api/update/check'), app.posts('/api/update/description'), app.pill(), app.row(), app.asked.length],
            [[FOUND_C], 1, 0, 'Updating…', 'Applying the update…', 0]);
        assert.equal(app.headerRead().status.current_sha, order === 'passive read succeeds' ? C_SHA.b : C_SHA.a);
    });
}

// A press whose unsaved answer arrives after a newer saved reading (another window's check of D, or an update that
// changed the installed revision): the readers keep that reading; the toast still says what this press found.
const savedD = () => offer('qa', { latest_version: '7.16.0', latest_sha: 'd'.repeat(40), latest_short_sha: 'dddddddd', checked_at: '2026-12-11T08:00:00Z' });
const installedC = () => current('qa', { current_version: '7.15.0', current_sha: C_SHA.c, checked_at: '2026-12-11T08:00:00Z' });
for (const [who, press, seen] of CHECKS) {
    for (const [newer, read, words] of [['a newer saved check', savedD(), /7\.16\.0/], ['another installed revision', installedC(), /7\.15\.0/]]) {
        test(`${who} answers unsaved C after ${newer} was read: the readers keep it, the toast names this check's finding`, async (t) => {
            const app = start(t);
            await app.boot(seen);
            let reply;
            app.routes.set('/api/update/check', () => new Promise((resolve) => { reply = resolve; }));
            const pressed = press(app);
            await settle();
            app.ws.emit('update_progress_changed');
            await settle();
            await drainWith(app, read);
            await app.answer(reply, foundC(unsaved()));
            await drainWith(app, read);
            await pressed;
            await settle();
            const offered = /7\.15\.0 \(|→ 7\.15\.0|Update to 7\.15\.0/.test(app.summary() + app.pill() + app.row());
            assert.deepEqual([pressWords(app), words.test(app.summary()), offered], [[FOUND_C], true, false]);
        });
    }
}

// A refusal after an unsaved check names the channel that check read: of a channel this page no longer holds (another
// window chose it) it says nothing here, like a 200 naming another channel; of the page's own channel it is said.
for (const [channel, words] of [['stable', []], ['qa', [`${FOUND_C} Could not request a description: ${REFUSAL}`]]]) {
    test(`Check and describe refused after an unsaved check of the ${channel} channel, the page holding qa`, async (t) => {
        const app = await aroundPress(t, { url: '/api/update/description', press: (each) => each.press(), notice: 'after', code: 503,
            body: { error: REFUSAL, reason: 'request_not_recorded', check_saved: false, update_channel: channel,
                available: true, latest_version: '7.15.0', latest_short_sha: 'cccccccc' } });
        assert.deepEqual([pressWords(app), app.posts('/api/update/description')], [words, 1]);
    });
}

// ---- The version row's arrival toast and the page that shows its build (#5441) ---------------------------------------
// The toast stands until it is dismissed, and its one action opens Updates. The page on screen under either list ends it
// and lets none mount; the build whose Update was seen there is announced, any other is still due once the page is left.

// The arrival is the one notice here with an action; its words are the translation overlay's to change.
const arrivals = (app) => app.document.body.querySelectorAll('.toast-action').length;
const build = (sha, facts = {}) => offer('qa', { ...BASE, latest_sha: sha, checked_target_sha: sha, ...facts });
const answerAll = async (app, seen) => { while (app.asked.length) await app.answer(app.asked.shift(), seen); };
const toMain = async (app, seen) => { await app.go('chat'); await answerAll(app, seen); };
// settings.js: the place is shown, then it says its level, opened now or returned to.
const toSettings = async (app, how) => {
    hostLivePage('updates', app.mount.appendChild(new NodeStub()));
    Object.assign(app.state, { activePage: 'settings', settingsPath: 'updates' });
    app.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'settings' } }));
    settingsShows('updates', how);
    await settle();
};

for (const [entry, enter] of [
    ['a door to the Dashboard\'s page', (app) => app.go('dashboard', 'updates')],
    ['the Dashboard returned to with that page open', (app) => app.go('dashboard')],
    ['its row in Settings', (app) => toSettings(app, 'opened')],
]) {
    test(`Updates entered by ${entry} ends the arrival toast at once and nothing else: another notice, the capsule, the menu's mark and Update stay`, async (t) => {
        const app = start(t);
        const html = app.document.documentElement;
        await toMain(app, build(C_SHA.b));
        const other = showToast('Saved.', 'ok', { ttl: 0, haptic: false });
        assert.deepEqual([arrivals(app), app.pill(), html.dataset.updateMark], [1, 'Update', 'ok']);
        await enter(app);
        assert.deepEqual([arrivals(app), app.asked.length], [0, 1], 'before the page has read anything');
        await answerAll(app, build(C_SHA.b));
        assert.deepEqual([app.toasts(), app.pill(), html.dataset.updateMark, app.action()], [[other.textContent], 'Update', 'ok', 'update']);
        await toMain(app, build(C_SHA.b));
        assert.equal(arrivals(app), 0, 'nor does it come back over Main');
        await app.answer(await app.askRow(), build(C_SHA.c));
        assert.equal(arrivals(app), 1, 'a newer build has its own');
    });
}

test('one column: the Dashboard\'s list shows no page, so the arrival toast stands over it until its row opens Updates', async (t) => {
    const app = start(t);
    app.narrow();
    await toMain(app, build(C_SHA.b));
    await app.go('dashboard');
    assert.equal(arrivals(app), 1);
    await app.openRow();
    assert.equal(arrivals(app), 0);
});

test('a door past Updates to another page of the Dashboard leaves the arrival toast', async (t) => {
    const app = start(t);
    await toMain(app, build(C_SHA.b));
    await app.go('dashboard', 'costs');
    assert.equal(arrivals(app), 1, 'Updates, the page left open there, was never on screen');
});

const FAILED_BEFORE = { update_progress: { operation_id: 'op-old', active: false, result: 'failed', outcome: 'failed', target_sha: 'e'.repeat(40),
    current_generation: true, outcome_at: '2026-12-06T11:00:00Z' } };
const seeAgain = async (app) => { app.document.hidden = false; app.document.dispatchEvent({ type: 'visibilitychange' }); await settle(); };
for (const [what, happens, due] of [
    ['showed with its Update', (app) => answerAll(app, build(C_SHA.b)), 0],
    ['showed with its Update beside an older failed attempt', (app) => answerAll(app, build(C_SHA.b, FAILED_BEFORE)), 0],
    ['painted in a hidden tab and showed once the tab was seen', async (app) => {
        app.document.hidden = true;
        await answerAll(app, build(C_SHA.b));
        await seeAgain(app);
    }, 0],
    ['painted only while its tab was hidden', async (app) => { app.document.hidden = true; await answerAll(app, build(C_SHA.b)); }, 1],
    ['had not read yet', async (app) => {
        app.asked.shift();
        await app.answer(await app.askRow(), build(C_SHA.b));
    }, 1],
    ['could not read, under one list and then the other', async (app) => {
        const page = app.asked.shift();
        await app.answer(await app.askRow(), build(C_SHA.b));
        await app.answer(page, { error: 'starting' }, 503);
        assert.equal(app.summary(), 'Could not refresh update status.');
        await toSettings(app, 'returned');
    }, 1],
]) {
    test(`a build the open page ${what} is ${due ? 'announced once the page is left' : 'not announced again in Main'}; none stands over the page`, async (t) => {
        const app = start(t);
        await toMain(app, current('qa', BASE));
        await app.go('dashboard', 'updates');
        await happens(app);
        assert.equal(arrivals(app), 0);
        await app.go('chat');
        await seeAgain(app);
        assert.equal(arrivals(app), due, 'before anything is read again');
        await answerAll(app, build(C_SHA.b));
        assert.equal(arrivals(app), due);
    });
}

// A build counts from the first frame that draws its Update. Updates left and returned to while Check again is out queues a
// read behind it: the check's answer and that read's Loading… are painted in one turn, so no one has seen the build yet.
for (const [when, happens, due] of [
    ['while the queued read is out', async () => {}, 1],
    ['before a frame draws the queued read\'s answer', (app) => answerAll(app, build(C_SHA.c)), 1],
    ['after a frame drew the queued read\'s answer', async (app, draw) => { await answerAll(app, build(C_SHA.c)); await draw(); }, 0],
]) {
    test(`a build that Check again found while its page was left and returned to, the page left again ${when}, is ${due ? 'announced then' : 'not announced again in Main'}`, async (t) => {
        const app = start(t), frames = [];
        const draw = async () => { for (const fn of frames.splice(0)) fn(); await settle(); };
        let reply;
        app.routes.set('/api/update/check', () => new Promise((resolve) => { reply = resolve; }));
        await toMain(app, build(C_SHA.b));
        assert.equal(arrivals(app), 1);
        globalThis.requestAnimationFrame = (fn) => { frames.push(fn); };  // drawn when asked; the fixture puts its own back
        await app.go('dashboard', 'updates');
        assert.equal(arrivals(app), 0, 'the toast of the build before ends as the page opens, before any frame');
        await answerAll(app, build(C_SHA.b));
        const pressed = app.press(app.panel.querySelector('#btn-update-check'));
        await settle();
        app.close();
        await app.open();
        await draw();
        assert.deepEqual([app.action(), app.asked.length], ['update', 0], 'the read of the return waits for the check');
        await app.answer(reply, build(C_SHA.c, { check_ok: true }));
        await draw();
        assert.deepEqual([app.summary(), app.action(), app.asked.length], ['Loading update status…', '', 1]);
        await happens(app, draw);
        await app.go('chat');
        assert.equal(arrivals(app), due, 'before anything is read again');
        await answerAll(app, build(C_SHA.c));
        await draw();
        await pressed;
        assert.equal(arrivals(app), due);
    });
}

// A question over the page (a confirmation, any modal). An engine tells toast.js's own watch what left <body> in a
// microtask of that change.
function ask(t, app) {
    const { body } = app.document, watches = new Set();
    app.document.documentElement ??= new NodeStub('html');
    app.document.querySelectorAll = (selector) => body.querySelectorAll(selector);
    globalThis.MutationObserver = class {
        constructor(fn) { this.fn = fn; }
        observe() { watches.add(this); }
        disconnect() { watches.delete(this); }
    };
    t.after(() => { delete globalThis.MutationObserver; });
    const question = body.appendChild(new NodeStub());
    question.setAttribute('aria-modal', 'true');
    return () => {
        question.remove();
        queueMicrotask(() => [...watches].forEach((watch) => watch.fn([{ type: 'childList', addedNodes: [], removedNodes: [question] }])));
    };
}

test('a new build announces after the last notice was disposed under a question, with nothing waiting for its end', async (t) => {
    const app = start(t);
    await toMain(app, current('qa', BASE));
    const end = ask(t, app);
    const notice = showToast('Saved.', 'ok', { ttl: 0, haptic: false });
    const column = notice.parentElement;
    notice.dispose();
    assert.equal(column.children.length, 0);
    assert.equal(column.hasAttribute('data-held'), true);
    assert.equal(showToast('Still covered.', 'info', { onlyIfVisible: true }), null);
    end();
    await settle();
    assert.equal(column.hasAttribute('data-held'), true, 'with no notice or waiter, the watch does not clear the old marker');
    await app.answer(await app.askRow(), build(C_SHA.b));
    assert.equal(arrivals(app), 1);
});

for (const [when, happens, due] of [
    ['while the page still offers it', async (app, end) => { end(); await settle(); }, 0],
    ['once the page is left', async (app, end) => { await app.go('chat'); end(); await settle(); }, 1],
    ['as the page is left, in one turn', (app, end) => { end(); return app.go('chat'); }, 1],
    ['in a hidden tab', async (app, end) => { app.document.hidden = true; end(); await settle(); }, 1],
    ['once the page can no longer read it', async (app, end) => {
        const { page, row } = await app.cue();
        await app.answer(row, build(C_SHA.c));
        await app.answer(page, { error: 'starting' }, 503);
        assert.equal(app.summary(), 'Could not refresh update status.');
        end();
        await settle();
    }, 1],
]) {
    test(`a build painted under a question over the open page, which ends ${when}, is ${due ? 'announced once the page is left' : 'not announced again in Main'}`, async (t) => {
        const app = start(t);
        await toMain(app, build(C_SHA.b));
        assert.equal(arrivals(app), 1);
        const end = ask(t, app);
        await app.go('dashboard', 'updates');
        assert.equal(arrivals(app), 0, 'the toast of the build before ends as the page opens, covered or not');
        let hits = 0;
        app.document.elementFromPoint = () => { hits += 1; return app.primary; };
        await answerAll(app, build(C_SHA.c));
        assert.equal(app.action(), 'update');
        assert.equal(hits, 0, 'a known modal blocks Update without sampling hit points');
        delete app.document.elementFromPoint;  // The page's button does not cover a toast in Main.
        await happens(app, end);
        await app.go('chat');
        await seeAgain(app);
        assert.equal(arrivals(app), due);
    });
}

// Where Update stands on a phone 390 px wide: its box follows the page's scroll, and an open menu that pushed the page
// aside, at once. An engine tells its observer after a frame of its own, here when asked, and only that half of it came
// into the window or left it.
function updateWindow(t, width = 390) {
    let observer, told;
    globalThis.IntersectionObserver = class {
        constructor(fn) { this.fn = fn; observer = this; }
        observe(target) { this.target = target; }
        disconnect() { this.target = null; told = undefined; }
    };
    t.after(() => { delete globalThis.IntersectionObserver; });
    return (app) => {
        const target = app.primary, page = target.closest('#page-updates');
        app.document.documentElement.clientWidth = width;
        const drawn = () => !target.hidden && page.parentElement.getClientRects().length > 0;
        const shift = () => page.pushedAside || 0;
        page.getBoundingClientRect = () => ({ top: 0, bottom: 600, left: shift() + (page.clipLeft || 0), right: shift() + width });
        target.getBoundingClientRect = () => {
            const top = 100 - page.scrollTop, left = 30 + shift(), size = drawn() ? 1 : 0;
            return { top, bottom: top + size * 40, height: size * 40, left, right: left + size * 150, width: size * 150 };
        };
        return {
            watching: () => observer?.target === target,
            async report() {
                if (observer?.target === target) {
                    const box = target.getBoundingClientRect(), view = page.getBoundingClientRect();
                    const visibleWidth = Math.max(0, Math.min(box.right, view.right, width) - Math.max(box.left, view.left));
                    const visibleHeight = Math.max(0, Math.min(box.bottom, view.bottom) - Math.max(box.top, view.top));
                    const intersectionRatio = drawn() ? visibleWidth * visibleHeight / (box.width * box.height) : 0;
                    if (told !== (intersectionRatio >= 0.5)) observer.fn([{ target, intersectionRatio }]);
                    told = intersectionRatio >= 0.5;
                }
                await settle();
            },
        };
    };
}

for (const [what, happens, due] of [
    ['stays above the window', async () => {}, 1],
    ['comes into the window', (app, toTop) => toTop(), 0],
    ['is a newer build\'s by the time it comes into the window', async (app, toTop) => {
        await app.answer(await app.askRow(), build(C_SHA.c));
        await toTop();
    }, 0],
]) {
    test(`returned to where it was read, the page paints a build whose Update ${what}: ${due ? 'announced once the page is left' : 'not announced again in Main'}`, async (t) => {
        const windowFor = updateWindow(t), app = start(t), { report } = windowFor(app);
        const page = app.panel.querySelector('#page-updates');
        await toMain(app, current('qa', BASE));
        await app.go('dashboard', 'updates');
        await answerAll(app, current('qa', BASE));
        page.scrollTop = 900;
        page.dispatchEvent(new Event('scroll'));
        await report();
        await app.go('chat');
        page.scrollTop = 0;  // an engine forgets the scroll of a box put away; live_pages.js puts it back
        await app.go('dashboard');
        await answerAll(app, build(C_SHA.b));
        await report();
        assert.deepEqual([page.scrollTop, app.action(), arrivals(app)], [900, 'update', 0]);
        await happens(app, async () => { page.scrollTop = 0; await report(); });
        await app.go('chat');
        assert.equal(arrivals(app), due);
    });
}

// The observer's last word is as old as its frame: what counts is where Update stands as the build is painted, or as a
// question over the page ends.
for (const [what, paint] of [
    ['a newer build painted', async (app, move) => { move(); await app.answer(await app.askRow(), build(C_SHA.c)); }],
    ['a newer build painted under a question which ends', async (app, move, t) => {
        const end = ask(t, app);
        await app.answer(await app.askRow(), build(C_SHA.c));
        move();
        end();
        await settle();
    }],
]) {
    for (const [moved, to, due] of [
        ['a scroll leaves most of Update in the window', { scrollTop: 115 }, 0],
        ['a scroll leaves less than half of Update there', { scrollTop: 130 }, 1],
        ['the view clips most of Update sideways within the viewport', { clipLeft: 110 }, 1],
        ['a phone\'s menu pushes most of Update out sideways', { pushedAside: 290 }, 1],
    ]) {
        test(`${what} just after ${moved}, before its observer is told, is ${due ? 'announced once the page is left' : 'not announced again in Main'}`, async (t) => {
            const windowFor = updateWindow(t), app = start(t), { report } = windowFor(app);
            const page = app.panel.querySelector('#page-updates');
            await toMain(app, build(C_SHA.b));
            await app.go('dashboard', 'updates');
            await answerAll(app, build(C_SHA.b));
            await report();
            await paint(app, () => { Object.assign(page, to); }, t);
            await report();
            assert.deepEqual([app.action(), arrivals(app)], ['update', 0]);
            await app.go('chat');
            assert.equal(arrivals(app), due);
        });
    }
}

// Which elements are watched for a change of their own. An engine tells such a change to that element's watches alone.
function mutationWatches(t) {
    const watches = new Map();
    globalThis.MutationObserver = class {
        constructor(fn) { this.fn = fn; }
        observe(target) { watches.set(this, (watches.get(this) || new Set()).add(target)); }
        disconnect() { watches.delete(this); }
    };
    t.after(() => { delete globalThis.MutationObserver; });
    return {
        on: (target) => [...watches.values()].filter((targets) => targets.has(target)).length,
        async tell(target, change) {
            for (const [watch, targets] of [...watches]) if (targets.has(target)) watch.fn([{ target, addedNodes: [], removedNodes: [], ...change }]);
            await settle();
        },
    };
}

test('only an unshown Update in a visible tab watches its geometry, once per movement frame', async (t) => {
    const visualViewport = Object.assign(new NodeStub(), { width: 390, height: 600 });
    const windowFor = updateWindow(t), watches = mutationWatches(t), app = start(t, { visualViewport });
    const { report, watching } = windowFor(app), page = app.primary.closest('#page-updates');
    const cover = app.document.body.appendChild(new NodeStub());
    let covered = true, hits = 0;
    app.document.elementFromPoint = () => { hits += 1; return covered ? cover : app.primary; };
    const listeners = () => ['scroll', 'resize'].map((type) => visualViewport.events.get(type)?.length || 0);
    const baselineScroll = page.events.get('scroll').length;
    await toMain(app, current('qa', BASE));
    await app.go('dashboard', 'updates');
    assert.deepEqual([watching(), listeners(), hits], [false, [0, 0], 0]);
    app.document.hidden = true;
    await answerAll(app, build(C_SHA.b));
    await report();
    assert.deepEqual([watching(), listeners(), watches.on(cover), hits], [false, [0, 0], 0, 0]);
    await seeAgain(app);
    await report();
    assert.deepEqual([watching(), listeners(), watches.on(cover), hits], [true, [1, 1], 1, 15]);

    const { requestAnimationFrame, cancelAnimationFrame } = globalThis;
    const pending = new Map();
    let id = 0;
    globalThis.requestAnimationFrame = (fn) => { pending.set(++id, fn); return id; };
    globalThis.cancelAnimationFrame = (handle) => pending.delete(handle);
    const move = () => {
        page.dispatchEvent(new Event('scroll'));
        visualViewport.dispatchEvent(new Event('scroll'));
        visualViewport.dispatchEvent(new Event('resize'));
    };
    const flush = () => { for (const [key, fn] of [...pending]) if (pending.delete(key)) fn(); };
    try {
        move();
        move();
        assert.equal(pending.size, 1);
        flush();
        assert.equal(hits, 30, 'one batch of hit points, despite six movement events');
        const oldScroll = visualViewport.events.get('scroll')[0];
        move();
        const [lateFrame] = pending.values();
        app.document.hidden = true;
        app.document.dispatchEvent({ type: 'visibilitychange' });
        assert.deepEqual([pending.size, watching(), listeners(), watches.on(cover)], [0, false, [0, 0], 0]);
        await seeAgain(app);
        assert.equal(hits, 45);
        lateFrame();
        oldScroll();
        assert.deepEqual([pending.size, hits], [0, 45], 'callbacks from the old watch cannot sample the reopened page');
        covered = false;
        await watches.tell(cover, { type: 'attributes', attributeName: 'class' });
        flush();
        assert.deepEqual([hits, watching(), listeners(), watches.on(cover)], [60, false, [0, 0], 0]);
        assert.equal(page.events.get('scroll').length, baselineScroll);
    } finally {
        Object.assign(globalThis, { requestAnimationFrame, cancelAnimationFrame });
    }
    await app.answer(await app.askRow(), build(C_SHA.b));
    await app.go('chat');
    assert.deepEqual([hits, arrivals(app), watching(), listeners()], [60, 0, false, [0, 0]]);
});

// The shell hides the drawer's scrim once its closing motion settles, and ends the page's `inert` only when a Project on its
// way out has settled too (app.js). Update stands inside the window all the while, so no crossing says that it is bared.
for (const [left, due] of [['before the drawer settles', 1], ['while a Project is still leaving', 1], ['once both have settled', 0]]) {
    test(`at 600px a build painted under the phone's drawer, its page left ${left}, is ${due ? 'announced then' : 'not announced again in Main'}`, async (t) => {
        const windowFor = updateWindow(t, 600), watches = mutationWatches(t), app = start(t), { report, watching } = windowFor(app);
        const page = app.primary.closest('#page-updates'), content = app.document.getElementById('content'), { drawerScrim } = app;
        await toMain(app, current('qa', BASE));
        await app.go('dashboard', 'updates');
        // The drawer shifts the page 360px. An ordinary status reply delivers the offer while the page is covered.
        page.pushedAside = 360;
        drawerScrim.hidden = false;
        content.setAttribute('inert', '');
        await answerAll(app, build(C_SHA.b));
        await report();
        assert.ok(app.primary.getBoundingClientRect().right < 600);
        assert.deepEqual([app.action(), arrivals(app), watching()], ['update', 0, true]);
        let reads = app.asked.length;
        const reached = async (moment) => { if (moment === left) { await app.go('chat'); reads = app.asked.length; } };
        await reached('before the drawer settles');  // the navigation commits before the shell settles (app.js)
        page.pushedAside = 0;
        await report();
        drawerScrim.hidden = true;
        await watches.tell(drawerScrim, { type: 'attributes', attributeName: 'hidden' });
        await reached('while a Project is still leaving');
        content.removeAttribute('inert');
        await watches.tell(content, { type: 'attributes', attributeName: 'inert' });
        assert.deepEqual([app.asked.length, watching(), watches.on(drawerScrim), watches.on(content)], [reads, false, 0, 0],
            'no server read, and nothing is watched once the build is counted or the page is left');
        await reached('once both have settled');
        assert.equal(arrivals(app), due);
    });
}

// A phone 390 px wide, of which a pinch shows `part`. The stub lays nothing out: the arrival toast's words and its Update stand
// where style.css puts them there, or `lower()` px under that where the column gives it another place, and a pinch does not
// move them.
function pinch(t, part, lower = () => 0) {
    const visualViewport = Object.assign(new NodeStub(), part);
    const boxes = { ':scope > .toast-words': [110, 84, 316, 132], ':scope > .toast-action': [110, 148, 180, 176] };
    const { querySelector } = NodeStub.prototype;
    NodeStub.prototype.querySelector = function laidOut(selector) {
        if (!boxes[selector]) return querySelector.call(this, selector);
        const [left, top, right, bottom] = boxes[selector], node = querySelector.call(this, selector.slice(':scope > '.length));
        return node && Object.assign(node, { getBoundingClientRect: () => ({ left, top: top + lower(), right, bottom: bottom + lower(),
            width: right - left, height: bottom - top }) });
    };
    t.after(() => { NodeStub.prototype.querySelector = querySelector; });
    return {
        visualViewport,
        async move(to, type = 'scroll') { Object.assign(visualViewport, to); visualViewport.dispatchEvent(new Event(type)); await settle(); },
        // Who hears it scroll and resize. An engine keeps one listener however often it is given; the stub keeps each.
        heard: () => ['scroll', 'resize'].map((type) => new Set(visualViewport.events.get(type)).size),
    };
}

// A pinched phone shows a part of its window, which keeps its size, and Update its place in it: the observer measures against
// the whole window and says that Update is inside. The arrival toast keeps its place as well: it is shown, and its build
// counted, only once the pinch shows its words and its Update whole.
for (const [what, type, to, due] of [
    ['never shows Update', '', {}, 1],
    ['moves over less than half of Update', 'scroll', { offsetLeft: 110, offsetTop: 60 }, 1],
    ['moves over Update', 'scroll', { offsetLeft: 0, offsetTop: 60 }, 0],
    ['ends with Update in the window', 'resize', { offsetLeft: 0, offsetTop: 0, width: 390, height: 600 }, 0],
]) {
    test(`a build painted outside a pinch that ${what} is ${due ? 'announced after the page is left, once the pinch shows its whole toast' : 'not announced again in Main'}`, async (t) => {
        const { visualViewport, move, heard } = pinch(t, { offsetLeft: 195, offsetTop: 300, width: 195, height: 300 });
        const windowFor = updateWindow(t), app = start(t, { visualViewport }), { report, watching } = windowFor(app);
        await toMain(app, current('qa', BASE));
        await app.go('dashboard', 'updates');
        await answerAll(app, build(C_SHA.b));
        await report();
        assert.deepEqual([app.action(), arrivals(app), watching()], ['update', 0, true]);
        let reads = app.asked.length, offers = 0;
        if (type) await move(to, type);
        assert.deepEqual([watching(), app.asked.length], [Boolean(due), reads], 'counted as it is shown, by no server read');
        await app.go('chat');
        assert.deepEqual([arrivals(app), watching(), heard()], [0, false, [due, due]]);
        if (!due) return;
        reads = app.asked.length;
        app.window.addEventListener('ouro:toast-held', () => { offers += 1; });
        for (const [cut, part] of [
            ['its Update below', { offsetLeft: 100, offsetTop: 60, width: 260, height: 100 }],
            ['its words above', { offsetTop: 100, height: 400 }],
            ['both at the side', { offsetLeft: 120, offsetTop: 60 }],
        ]) {
            await move(part);
            assert.deepEqual([arrivals(app), offers, heard()], [0, 0, [1, 1]], `the pinch cuts ${cut}`);
        }
        await move({ offsetLeft: 100 });
        assert.deepEqual([arrivals(app), offers, heard(), app.asked.length], [1, 1, [0, 0], reads], 'whole: offered once, by no server read');
    });
}

// Where an arrival would stand hangs on its column: on the notice above it and on where the column itself stands. Another
// place is measured once, by no server read; a column reported again as it was (its scroll, its resize) asks for no try.
for (const [what, low, part, shown] of [
    ['the notice above it leaves', 0, { offsetTop: 60, height: 130 }, 1],
    ['the notice above it leaves, its new place out of sight as well', 0, { offsetTop: 100, height: 130 }, 0],
    ['the search that held the column lower closes', 58, { offsetTop: 100, height: 140 }, 1],
]) {
    test(`an arrival that a pinch does not show is measured once more as ${what}: ${shown ? 'shown there' : 'it waits for that place'}`, async (t) => {
        let notice = null, lowered = low, tries = 0;
        const { visualViewport, move, heard } = pinch(t, { offsetLeft: 100, width: 260, ...part }, () => lowered + (notice?.parentElement ? 58 : 0));
        const app = start(t, { visualViewport });
        await toMain(app, current('qa', BASE));
        notice = Object.assign(showToast('Saved.', 'ok', { ttl: 0, haptic: false }), { offsetTop: 0, offsetHeight: 48 });
        const column = Object.assign(notice.parentElement, { clientHeight: 500, getBoundingClientRect: () => ({ top: 76 + lowered }) });
        const { appendChild } = column, reported = async () => { column.dispatchEvent(new Event('scroll')); await settle(); };
        column.appendChild = (node) => { tries += 1; return appendChild.call(column, node); };
        await app.answer(await app.askRow(), build(C_SHA.b));
        await reported();
        assert.deepEqual([arrivals(app), tries, heard()], [0, 1, [1, 1]], 'tried once, and its own try is no change of the column');
        const reads = app.asked.length;
        if (low) lowered = 0; else notice.dispose();
        await reported();
        await reported();
        assert.deepEqual([arrivals(app), tries, heard(), app.asked.length], [shown, 2, [1 - shown, 1 - shown], reads]);
        if (shown) return;
        await move({ offsetTop: 60 });
        assert.deepEqual([arrivals(app), tries, heard()], [1, 3, [0, 0]], 'the place it was last measured in comes into sight');
    });
}

test('a newer build waits while a pinch shows another part of the window: the older toast keeps its place and focus', async (t) => {
    const whole = { offsetLeft: 0, offsetTop: 0, width: 390, height: 600 }, elsewhere = { offsetLeft: 195, offsetTop: 300, width: 195, height: 300 };
    const { visualViewport, move, heard } = pinch(t, whole), app = start(t, { visualViewport }), { document } = app;
    const action = () => document.body.querySelector('.toast-action');
    await toMain(app, build(C_SHA.b));
    const older = action();
    older.focus();
    await move(elsewhere);
    const saved = showToast('Saved.', 'ok', { ttl: 0, haptic: false });
    assert.ok(saved, 'any other notice stands as it did');
    saved.offsetHeight = 48;
    await app.answer(await app.askRow(), build(C_SHA.c));
    assert.deepEqual([arrivals(app), action() === older, document.activeElement === older, heard()], [1, true, true, [1, 1]]);
    let offers = 0;
    app.window.addEventListener('ouro:toast-held', () => { offers += 1; });
    saved.dispose();
    await settle();
    assert.deepEqual([offers, arrivals(app), action() === older, document.activeElement === older, heard()], [1, 1, true, true, [1, 1]],
        'the notice under it left: measured once more, still out of sight');
    await move(whole, 'resize');
    assert.deepEqual([arrivals(app), action() === older, document.activeElement === action(), heard()], [1, false, true, [0, 0]]);
    await move(elsewhere);
    await app.answer(await app.askRow(), build('d'.repeat(40)));
    assert.deepEqual([arrivals(app), heard()], [1, [1, 1]]);
    await app.answer(await app.askRow(), current('qa', BASE));
    assert.deepEqual([arrivals(app), heard()], [0, [0, 0]], 'a build no longer offered ends its wait');
    await move(whole, 'resize');
    assert.equal(arrivals(app), 0);
});

// A notice that waits for its close stands over what the page has under it: here over Update, x 30-180 and y 100-140, which
// is inside the window all the while.
for (const [what, { scrolled = 0, ...edges }, uncover, due] of [
    ['over Update', {}, null, 1],
    ['over most of Update', { left: 90 }, null, 1],
    ['over less than half of Update', { left: 120 }, null, 0],
    ['over Update until it is dismissed', {}, async ({ notice, column, watches }) => {
        notice.dispose();
        await watches.tell(column, { type: 'childList', removedNodes: [notice] });
    }, 0],
    ['over Update until the page is scrolled', { bottom: 90, scrolled: 60 }, async ({ page }) => {
        page.scrollTop = 0;
        page.dispatchEvent(new Event('scroll'));
        await settle();
    }, 0],
]) {
    test(`at 1044px a build painted under a notice that stays ${what} is ${due ? 'announced once the page is left' : 'not announced again in Main'}`, async (t) => {
        const windowFor = updateWindow(t, 1044), watches = mutationWatches(t), app = start(t), { report, watching } = windowFor(app);
        const { document, primary } = app, page = primary.closest('#page-updates');
        await toMain(app, current('qa', BASE));
        const notice = showToast('Could not save.', 'error', { ttl: 0, haptic: false }), column = notice.parentElement;
        const place = { left: 0, right: 420, top: 20, bottom: 200, ...edges };
        const holds = (box, x, y) => x > box.left && x < box.right && y > box.top && y < box.bottom;
        document.elementFromPoint = (x, y) => (notice.parentElement && holds(place, x, y) ? notice.firstElementChild
            : holds(primary.getBoundingClientRect(), x, y) ? primary : page);
        await app.go('dashboard', 'updates');
        page.scrollTop = scrolled;
        await answerAll(app, build(C_SHA.b));
        await report();
        const covered = Boolean(due || uncover), reads = app.asked.length;
        assert.deepEqual([app.action(), arrivals(app), watching(), watches.on(column)], ['update', 0, covered, Number(covered)]);
        await uncover?.({ notice, column, page, watches });
        assert.deepEqual([watching(), watches.on(column), app.asked.length], [Boolean(due), due, reads], 'counted as it is bared, by no server read');
        await app.go('chat');
        assert.deepEqual([arrivals(app), watching(), watches.on(column)], [due, false, 0]);
    });
}
