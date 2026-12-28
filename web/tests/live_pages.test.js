// The pages two lists show (live_pages.js): Consciousness, Evolution, Costs, Updates and Storage are each one mounted
// body that the Dashboard or Settings holds while it shows the page. The seam is driven here as the app drives it: the
// app's state, the announcements the Dashboard and the shell already make, and what Settings says of its levels.
import assert from 'node:assert/strict';
import test from 'node:test';

import { hostLivePage, isLivePage, landLivePages, liveAnswer, liveDoor, livePageShown, mountLivePage, sayLivePage, settingsShows,
    watchLivePage } from '../modules/live_pages.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';

const settle = async () => { for (let i = 0; i < 4; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

/** Two sections, each with its band's page column, and one live page mounted in its Dashboard panel. */
function world(t, name = 'costs', { settle: settleFn = null, control = false } = {}) {
    const { window, document } = setup(t);
    const state = { activePage: 'chat', dashboardActiveSubtab: 'activity', settingsPath: '' };
    const section = (id) => {
        const place = new NodeStub();
        place.id = `page-${id}`;
        place.className = 'section-place';
        place.innerHTML = '<div class="app-page-header"><span class="section-lead-page"></span></div><div class="host"></div>';
        document.body.appendChild(place);
        return { place, header: place.querySelector('.app-page-header'), lead: place.querySelector('.section-lead-page'), host: place.querySelector('.host') };
    };
    const dashboard = section('dashboard');
    const settings = section('settings');
    const body = new NodeStub();
    body.className = 'dashboard-body';
    dashboard.host.appendChild(body);
    const refresh = control ? new NodeStub('button') : null;
    if (refresh) {
        refresh.setAttribute('data-dashboard-controls', name);  // the hook dashboard.js setControls writes (the stub reads attributes)
        dashboard.lead.appendChild(refresh);
    }
    const told = [];
    const stands = () => (body.parentElement === settings.host ? 'settings' : 'dashboard');
    const unmount = mountLivePage(name, { state, body, control: refresh, settle: settleFn });
    const off = watchLivePage(name, state, {
        shown: (how) => told.push(`${how} under ${livePageShown(name)}, in ${stands()}`),
        hidden: () => told.push(`hidden in ${stands()}`),
    });
    hostLivePage(name, settings.host);
    t.after(() => { off(); unmount(); });
    const place = (page) => { state.activePage = page; window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } })); };
    const tab = (value) => { state.dashboardActiveSubtab = value; window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: value } })); };
    // Settings as settings.js says it: the path of its top level while it is the place on screen, opened now or returned to.
    const level = (path, how = 'opened') => { state.settingsPath = path; settingsShows(state.activePage === 'settings' ? path : '', how); };
    const said = () => told.splice(0);
    return { window, document, state, dashboard, settings, body, refresh, place, tab, level, said, name };
}

test('one body is shown under the list that shows it: it is left, then moves, then is shown', async (t) => {
    const w = world(t);
    assert.equal(livePageShown('costs'), '', 'another place is on screen');
    w.place('dashboard');
    assert.deepEqual([w.said(), livePageShown('costs')], [[], ''], 'the Dashboard shows another of its pages');
    w.tab('costs');
    assert.deepEqual(w.said(), ['opened under dashboard, in dashboard']);
    // Settings opens the same page: the Dashboard's showing ends, the one body stands in Settings' level, and it is shown there.
    w.place('settings');
    assert.deepEqual([w.said(), w.body.parentElement], [['hidden in dashboard'], w.dashboard.host], 'Settings is on screen with no level of the page: only left');
    w.level('costs');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['opened under settings, in settings'], w.settings.host, 'settings']);
    // Another level of Settings, then that level closed again: the page is left, nothing takes its body away, and it is
    // returned to.
    w.level('models');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['hidden in settings'], w.settings.host, '']);
    w.level('costs', 'returned');
    assert.deepEqual(w.said(), ['returned under settings, in settings']);
    // The Dashboard shows it again: it takes the body back, after Settings' showing has ended.
    w.place('dashboard');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['hidden in settings', 'returned under dashboard, in dashboard'], w.dashboard.host, 'dashboard']);
    // What Settings says of its levels while the Dashboard is the app's page (a level opened, closed or put away behind
    // it) neither hides nor moves a body the Dashboard holds.
    for (const path of ['costs', 'models', '']) w.level(path);
    assert.deepEqual([w.said(), w.body.parentElement], [[], w.dashboard.host]);
    w.state.settingsPath = '';
    // Neither list shows it: it is left once, and stays where it stood.
    w.place('chat');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['hidden in dashboard'], w.dashboard.host, '']);
    w.place('files');
    assert.deepEqual(w.said(), [], 'left once');
    assert.equal(w.document.body.querySelectorAll('.dashboard-body').length, 1, 'one body, never a second');
});

test('a list\'s word is passed on as it was said: a named page is opened, a list that came back with it is returned to, and each is told', async (t) => {
    const w = world(t, 'updates');
    w.state.dashboardActiveSubtab = 'updates';
    // The Dashboard returned to beside its list: a visit no tab event announces.
    w.place('dashboard');
    assert.deepEqual(w.said(), ['returned under dashboard, in dashboard']);
    // A door shows the Dashboard and names the page in one transition: both words reach the page, in that order, and what
    // the second means is the page's own (costs.js, updates.js).
    w.place('chat');
    w.said();
    w.place('dashboard');
    w.tab('updates');
    assert.deepEqual(w.said(), ['returned under dashboard, in dashboard', 'opened under dashboard, in dashboard']);
    // The open page named again (its row pressed, a door, a box regained) is told again, as its tab event always was.
    w.tab('updates');
    assert.deepEqual(w.said(), ['opened under dashboard, in dashboard']);
    // Another page of the Dashboard, then this one again.
    w.tab('logs');
    assert.deepEqual([w.said(), livePageShown('updates')], [['hidden in dashboard'], '']);
    w.tab('logs');
    assert.deepEqual(w.said(), [], 'hidden once');
    w.tab('updates');
    assert.deepEqual(w.said(), ['opened under dashboard, in dashboard']);
    // The page lost its box while the Dashboard stays (one column's Back): another page's box is not this page's.
    w.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-hidden', { detail: { tab: 'logs' } }));
    assert.deepEqual(w.said(), []);
    w.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-hidden', { detail: { tab: 'updates' } }));
    assert.deepEqual([w.said(), livePageShown('updates')], [['hidden in dashboard'], '']);
    // One column's Dashboard returned to comes back as its list and still names the page it holds undrawn: the page is
    // told, as its own listener was, and a read that waits for a box asks its own (updates.js `readInView`).
    w.place('chat');
    w.place('dashboard');
    assert.deepEqual(w.said(), ['returned under dashboard, in dashboard']);
    // A tab event while the Dashboard is not the app's page names nothing on screen.
    w.place('chat');
    w.said();
    w.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    assert.deepEqual([w.said(), livePageShown('updates')], [[], '']);
    // Settings: opened once, a repeat of "returned" (its repaints say it again and again) tells nothing, an opening again does.
    w.place('settings');
    w.level('updates');
    w.level('updates', 'returned');
    w.level('updates', 'returned');
    assert.deepEqual(w.said(), ['opened under settings, in settings']);
    w.level('updates', 'opened');
    assert.deepEqual(w.said(), ['opened under settings, in settings'], 'its row found by search and opened again');
    // Settings' list alone (one column's Back) names no page: the page is left, and a return to that list starts nothing.
    w.level('');
    assert.deepEqual(w.said(), ['hidden in settings']);
    w.place('chat');
    w.place('settings');
    w.level('', 'returned');
    assert.deepEqual(w.said(), [], 'returning to the list alone tells the page nothing');
});

test('the answer follows the app\'s state at once: a place or a page already left is not shown, before any announcement', async (t) => {
    const w = world(t, 'storage');
    w.state.dashboardActiveSubtab = 'storage';
    w.place('dashboard');
    assert.equal(livePageShown('storage'), 'dashboard');
    w.state.dashboardActiveSubtab = 'logs';  // the Dashboard chose another page: its announcement comes after its paint
    assert.equal(livePageShown('storage'), '');
    w.state.dashboardActiveSubtab = 'storage';
    w.state.activePage = 'chat';  // the app left the Dashboard: listeners that run first ask already
    assert.equal(livePageShown('storage'), '');
    w.place('settings');
    w.level('storage');
    assert.equal(livePageShown('storage'), 'settings');
    w.state.settingsPath = 'models';  // Settings' paint names its new top level before it says so
    assert.equal(livePageShown('storage'), '');
    assert.equal(livePageShown('nope'), '');
});

test('the Dashboard\'s announcements are heard after the Dashboard\'s own listeners: a watcher mounted before it binds nothing', async (t) => {
    const { window } = setup(t);
    const state = { activePage: 'chat', dashboardActiveSubtab: 'evolution', settingsPath: '' };
    const order = [];
    // Settings' home is mounted first (app.js) and watches every page for its rows, without the app's state.
    const offHome = watchLivePage('evolution', null, { shown: () => order.push('the home hears the page shown') });
    // Then the Dashboard binds its own listener, which chooses list or page.
    window.addEventListener('ouro:page-shown', () => order.push('the Dashboard chose'));
    // Then the page's module mounts its body and watches.
    const panel = new NodeStub();
    const body = new NodeStub();
    panel.appendChild(body);
    const unmount = mountLivePage('evolution', { state, body });
    const off = watchLivePage('evolution', state, { shown: () => order.push('the page is told') });
    t.after(() => { offHome(); off(); unmount(); });
    state.activePage = 'dashboard';
    window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    assert.deepEqual(order, ['the Dashboard chose', 'the home hears the page shown', 'the page is told']);
});

test('each watcher hears on its own: one that throws is reported, and the next still hears', async (t) => {
    const w = world(t, 'storage');
    const reported = [];
    const kept = { report: globalThis.reportError, error: console.error };
    globalThis.reportError = undefined;
    console.error = (error) => reported.push(error.message);
    t.after(() => { globalThis.reportError = kept.report; console.error = kept.error; });
    const heard = [];
    const offBroken = watchLivePage('storage', w.state, { shown: () => { throw new Error('this row could not be painted'); } });
    const offNext = watchLivePage('storage', w.state, { shown: (how) => heard.push(how) });
    t.after(() => { offBroken(); offNext(); });
    w.place('dashboard');
    w.tab('storage');
    assert.deepEqual([heard, reported, w.said()], [['opened'], ['this row could not be painted'], ['opened under dashboard, in dashboard']],
        'the watchers before and after it heard; its failure is said, not swallowed');
    w.tab('logs');
    assert.deepEqual([heard, reported.length], [['opened'], 1], 'a watcher that does not throw reports nothing');
});

test('a page whose body is not mounted is told all the same: its tab\'s settings stand without it', async (t) => {
    const { window } = setup(t);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'storage', settingsPath: '' };
    const told = [];
    const off = watchLivePage('storage', state, { shown: (how) => told.push(how), hidden: () => told.push('hidden') });
    t.after(off);
    assert.equal(livePageShown('storage'), 'dashboard', 'where the state already puts it, with nothing told');
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'storage' } }));
    state.dashboardActiveSubtab = 'logs';
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'logs' } }));
    assert.deepEqual(told, ['opened', 'hidden']);
});

test('a body waits for what must end before it moves, and a move the lists no longer ask for is not made', async (t) => {
    let stop = null;
    const stopping = () => (stop ? stop.promise : null);
    const hold = () => { let release; const promise = new Promise((resolve) => { release = resolve; }); stop = { promise, release: () => { stop = null; release(); } }; };
    const w = world(t, 'costs', { settle: stopping });
    w.place('dashboard');
    w.tab('costs');
    w.said();
    // A frame still stops when Settings takes the page: the page is left at once, its body stays until the frame has gone.
    hold();
    w.place('settings');
    w.level('costs', 'returned');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['hidden in dashboard'], w.dashboard.host, '']);
    // Its row pressed again while it is on its way: one arrival, told as the stronger word.
    w.level('costs', 'opened');
    assert.deepEqual(w.said(), []);
    stop.release();
    await settle();
    assert.deepEqual([w.said(), w.body.parentElement], [['opened under settings, in settings'], w.settings.host], 'moved once the frame had gone, then shown once');
    // Left for another place before the frame has gone: the body is not moved under a list that no longer shows it.
    hold();
    w.place('dashboard');
    assert.deepEqual([w.said(), w.body.parentElement], [['hidden in settings'], w.settings.host]);
    w.place('chat');
    stop.release();
    await settle();
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [[], w.settings.host, '']);
    // The first list takes it back before the frame has gone: it is shown where it stood, and the late move is not made.
    w.place('dashboard');
    await settle();
    w.said();
    hold();
    w.place('settings');
    w.level('costs');
    assert.deepEqual(w.said(), ['hidden in dashboard']);
    w.place('dashboard');
    assert.deepEqual([w.said(), w.body.parentElement], [['returned under dashboard, in dashboard'], w.dashboard.host]);
    stop.release();
    await settle();
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [[], w.dashboard.host, 'dashboard']);
});

test('what a door asked of a page still on its way is done when the page has arrived, once, and never after the lists showed something else', async (t) => {
    let stop = null;
    const stopping = () => (stop ? stop.promise : null);
    const hold = () => { let release; const promise = new Promise((resolve) => { release = resolve; }); stop = { promise, release: () => { stop = null; release(); } }; };
    const w = world(t, 'costs', { settle: stopping });
    const done = [];
    const land = (label) => (body) => done.push(`${label} at ${body.scrollTop}, ${livePageShown('costs') || 'not shown'}, in ${body.parentElement === w.settings.host ? 'settings' : 'dashboard'}`);
    w.place('dashboard');
    w.tab('costs');
    w.body.scrollTop = 120;
    w.body.dispatchEvent(new Event('scroll'));
    // The body stands where the door landed: nothing is kept, the caller's own landing is done.
    assert.equal(landLivePages(w.dashboard.place, land('now')), false);
    // A frame still stops: the Settings door's landing rides with the move and runs after the page is shown at its place there.
    hold();
    w.place('settings');
    w.level('costs');
    assert.equal(landLivePages(w.dashboard.place, land('the other list')), false, 'a door to another root keeps nothing');
    assert.equal(landLivePages(w.settings.place, land('first')), true);
    assert.equal(landLivePages(w.settings.place, land('second')), true, 'a later door replaces it');
    assert.deepEqual(done, []);
    stop.release();
    await settle();
    assert.deepEqual(done, ['second at 0, settings, in settings'], 'once, after the page arrived and was shown');
    // A door that names no row withdraws what an earlier door asked.
    hold();
    w.place('dashboard');
    assert.equal(landLivePages(w.dashboard.place, land('a row')), true);
    assert.equal(landLivePages(w.dashboard.place, null), false);
    stop.release();
    await settle();
    assert.deepEqual([done.length, w.body.scrollTop], [1, 120], 'nothing landed: the page stands where it was left under this list');
    // The lists show something else before the arrival: the landing is dropped with the move.
    hold();
    w.place('settings');
    w.level('costs');
    assert.equal(landLivePages(w.settings.place, land('late')), true);
    w.place('chat');
    stop.release();
    await settle();
    w.place('settings');
    w.level('costs');
    await settle();
    assert.equal(done.length, 1, 'never late, and not on a later showing either');
});

test('the control a page keeps in its band goes with it to the band of the list that shows it, and shows only while the page does', async (t) => {
    const w = world(t, 'costs', { control: true });
    const bands = () => [w.dashboard.header, w.settings.header].map((header) => header.hasAttribute('data-controls'));
    assert.deepEqual([w.refresh.parentElement, w.refresh.hidden, bands()], [w.dashboard.lead, true, [false, false]], 'in its Dashboard band, hidden while no list shows the page');
    w.place('dashboard');
    w.tab('costs');
    assert.deepEqual([w.refresh.parentElement, w.refresh.hidden, bands()], [w.dashboard.lead, false, [true, false]]);
    w.place('settings');
    assert.deepEqual([w.refresh.hidden, bands()], [true, [false, false]], 'left behind hidden: no band keeps a control whose page left');
    w.level('costs');
    assert.deepEqual([w.refresh.parentElement, w.refresh.hidden, bands()], [w.settings.lead, false, [false, true]], 'it moved with its body');
    w.level('models');
    assert.deepEqual([w.refresh.parentElement, w.refresh.hidden, bands()], [w.settings.lead, true, [false, false]]);
    w.place('dashboard');
    assert.deepEqual([w.refresh.parentElement, w.refresh.hidden, bands()], [w.dashboard.lead, false, [true, false]], 'and back');
});

test('a list that closes with its window folds away as it stood, its control in its band, and the next place shows only its own', async (t) => {
    const w = world(t, 'costs', { control: true });
    const bands = () => [w.dashboard.header, w.settings.header].map((header) => header.hasAttribute('data-controls'));
    w.place('settings');
    w.level('costs');
    w.said();
    w.place('chat');
    assert.deepEqual([w.said(), w.refresh.hidden, bands()], [['hidden in settings'], false, [false, true]], 'its reads end, and the band keeps its height under the page still drawn');
    w.place('files');
    assert.deepEqual([w.refresh.hidden, bands()], [true, [false, false]], 'another place opens: no band keeps it');
    w.place('chat');
    w.place('settings');
    w.level('models', 'returned');
    assert.deepEqual([w.refresh.hidden, bands()], [true, [false, false]], 'nor does Settings on another of its pages');
    w.level('costs');
    w.place('chat');
    w.place('dashboard');
    w.tab('costs');
    assert.deepEqual([w.refresh.parentElement, w.refresh.hidden, bands()], [w.dashboard.lead, false, [true, false]]);
});

test('the page stands where it was left under each list, and a moved body says its place', async (t) => {
    const w = world(t, 'evolution');
    const heard = [];
    w.body.addEventListener('scroll', () => heard.push(w.body.scrollTop));
    const scrollTo = (top) => { w.body.scrollTop = top; w.body.dispatchEvent(new Event('scroll')); heard.length = 0; };
    w.place('dashboard');
    w.tab('evolution');
    scrollTo(150);
    w.place('settings');
    w.level('evolution');
    assert.deepEqual([w.body.scrollTop, heard], [0, [0]], 'a first showing under Settings starts at the top, and says so');
    scrollTo(400);
    w.place('dashboard');
    assert.deepEqual([w.body.scrollTop, heard.splice(0)], [150, [150]], 'the Dashboard\'s place, said to whoever follows the box');
    w.tab('evolution');
    assert.deepEqual([w.body.scrollTop, heard], [150, []], 'named again where it stands: nothing is written');
    w.place('settings');
    w.level('evolution', 'returned');
    assert.equal(w.body.scrollTop, 400, 'Settings\' own place');
    // A body without a box says no place: an engine may say its scroll after its list hid it, and it reads 0 then.
    w.body.getClientRects = () => [];
    scrollTo(0);
    delete w.body.getClientRects;
    w.place('dashboard');
    w.place('settings');
    w.level('evolution', 'returned');
    assert.equal(w.body.scrollTop, 400, 'what the hidden body said is not where Settings left it');
});

test('a field that holds focus is left before its page moves', async (t) => {
    const w = world(t, 'consciousness');
    const field = new NodeStub('input');
    const outside = new NodeStub('input');
    w.body.appendChild(field);
    w.document.body.appendChild(outside);
    const order = [];
    field.blur = () => order.push(`left in ${w.body.parentElement === w.settings.host ? 'settings' : 'dashboard'}`);
    outside.blur = () => order.push('a field of another place left');
    w.place('dashboard');
    w.tab('consciousness');
    w.document.activeElement = field;
    w.place('settings');
    w.level('consciousness');
    assert.deepEqual([order, w.body.parentElement], [['left in dashboard'], w.settings.host], 'its row commits where it was typed, before the move');
    w.document.activeElement = outside;
    w.place('dashboard');
    assert.deepEqual(order, ['left in dashboard'], 'a field elsewhere keeps its focus');
});

test('the row of the list that shows a page says the page\'s own answer, and its own answer otherwise', async (t) => {
    const w = world(t, 'costs');
    const heard = [];
    const off = watchLivePage('costs', null, { said: () => heard.push(liveAnswer('costs', { text: 'the list\'s own' })?.text) });
    t.after(off);
    const fallback = { text: 'the list\'s own', owner: true };
    assert.equal(liveAnswer('costs', fallback), fallback, 'nothing said yet');
    sayLivePage('costs', { text: '$3 of $10' });
    assert.deepEqual([liveAnswer('costs', fallback), heard.splice(0)], [fallback, ['the list\'s own']], 'said, and not on screen: the list\'s own answer stands');
    w.place('settings');
    w.level('costs');
    assert.deepEqual(liveAnswer('costs', fallback), { text: '$3 of $10', owner: true }, 'on screen: the page\'s words, whose move it is from the list\'s fact');
    sayLivePage('costs', { text: '$4 of $10', owner: false });
    assert.deepEqual([liveAnswer('costs', fallback), heard.splice(0)], [{ text: '$4 of $10', owner: false }, ['$4 of $10']], 'a page that says whose move it is keeps its word');
    w.level('models');
    assert.equal(liveAnswer('costs', fallback), fallback, 'left: the list\'s own again');
    assert.equal(liveAnswer('models', fallback), fallback, 'a page of Settings\' own has no such answer');
    sayLivePage('logs', { text: 'never kept' });
    assert.equal(liveAnswer('logs', null), null);
});

test('a door from one of these pages to another opens it under the list the person is in', () => {
    const state = { activePage: 'settings' };
    const opened = [];
    const door = liveDoor({ state, openSettings: (...args) => opened.push(['settings', ...args]), openDashboardTab: (...args) => opened.push(['dashboard', ...args]) });
    door('costs', { row: 'TOTAL_BUDGET' });
    state.activePage = 'dashboard';
    door('costs', { row: 'TOTAL_BUDGET' });
    state.activePage = 'chat';
    door('evolution');
    state.activePage = 'settings';
    door('logs');  // a page of the Dashboard alone is opened there
    assert.deepEqual(opened, [['settings', 'costs', { row: 'TOTAL_BUDGET' }], ['dashboard', 'costs', { row: 'TOTAL_BUDGET' }],
        ['dashboard', 'evolution', undefined], ['dashboard', 'logs', undefined]]);
    assert.deepEqual(['costs', 'updates', 'logs', 'activity', ''].map(isLivePage), [true, true, false, false, false]);
});
