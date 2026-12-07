// The pages two lists show (live_pages.js): Consciousness, Evolution, Costs, Updates and Storage are each one mounted
// body that the Dashboard or Settings holds while it shows the page. The seam is driven here as the app drives it: the
// app's state, the announcements the Dashboard and the shell already make, and what Settings says of its levels. The
// sheets decide whether a body has a box; this fixture answers that from the page the state shows and from `box`.
import assert from 'node:assert/strict';
import test from 'node:test';

import { hostLivePage, isLivePage, landLivePages, liveDoor, livePageShown, mountLivePage, settingsShows, watchLivePage } from '../modules/live_pages.js';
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
    const boxes = { dashboard: true, settings: true };  // false: that list stands alone and holds its page undrawn
    body.getClientRects = () => {
        const place = body.closest('.section-place');
        const at = place === dashboard.place ? 'dashboard' : 'settings';
        return state.activePage === at && boxes[at] ? [{ width: 1 }] : [];
    };
    dashboard.host.appendChild(body);
    const refresh = control ? new NodeStub('button') : null;
    if (refresh) body.appendChild(refresh);
    const told = [];
    const stands = () => (body.parentElement === settings.host ? 'settings' : 'dashboard');
    const unmount = mountLivePage(name, { state, body, control: refresh, settle: settleFn });
    const off = watchLivePage(name, state, {
        shown: () => told.push(`shown under ${livePageShown(name)}, in ${stands()}`),
        hidden: () => told.push(`hidden in ${stands()}`),
    });
    hostLivePage(name, settings.host);
    t.after(() => { off(); unmount(); });
    const place = (page) => { state.activePage = page; window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } })); };
    const tab = (value) => { state.dashboardActiveSubtab = value; window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: value } })); };
    const level = (path) => { state.settingsPath = path; settingsShows(state.activePage === 'settings' ? path : ''); };
    const said = () => told.splice(0);
    return { window, document, state, dashboard, settings, body, refresh, boxes, place, tab, level, said, name };
}

test('one body is shown under the list that shows it: it is left, then moves, then is shown, and neither list shows it twice', async (t) => {
    const w = world(t);
    assert.equal(livePageShown('costs'), '', 'another place is on screen');
    w.place('dashboard');
    assert.deepEqual([w.said(), livePageShown('costs')], [[], ''], 'the Dashboard shows another of its pages');
    w.tab('costs');
    assert.deepEqual(w.said(), ['shown under dashboard, in dashboard']);
    // Settings opens the same page: the Dashboard's showing ends, the one body stands in Settings' level, and it is shown there.
    w.place('settings');
    assert.deepEqual([w.said(), w.body.parentElement], [['hidden in dashboard'], w.dashboard.host], 'Settings is on screen with no level of the page: only left');
    w.level('costs');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['shown under settings, in settings'], w.settings.host, 'settings']);
    // Another level of Settings, then the list again: the page is left, and nothing takes its body away.
    w.level('models');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['hidden in settings'], w.settings.host, '']);
    w.level('costs');
    assert.deepEqual(w.said(), ['shown under settings, in settings']);
    // The Dashboard shows it again: it takes the body back, after Settings' showing has ended.
    w.place('dashboard');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['hidden in settings', 'shown under dashboard, in dashboard'], w.dashboard.host, 'dashboard']);
    // What Settings says of its levels while the Dashboard is the app's page (a level opened, closed or put away behind
    // it) neither hides nor moves a body the Dashboard holds.
    for (const path of ['costs', 'models', '']) settingsShows(path);
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [[], w.dashboard.host, 'dashboard']);
    // Neither list shows it: it is left once, and stays where it stood.
    w.place('chat');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['hidden in dashboard'], w.dashboard.host, '']);
    assert.equal(w.document.body.querySelectorAll('.dashboard-body').length, 1, 'one body, never a second');
});

test('a page that is not drawn is not on screen: a list that stands alone starts nothing, and opening the page shows it', async (t) => {
    const w = world(t, 'storage');
    w.state.dashboardActiveSubtab = 'storage';
    // One column: the Dashboard returns as its list, its open page undrawn; the arrow keys choose a row and draw nothing.
    w.boxes.dashboard = false;
    w.place('dashboard');
    w.tab('storage');
    assert.deepEqual([w.said(), livePageShown('storage')], [[], ''], 'selected under the list, not shown');
    // The press that opens the page gives it its box, and the Dashboard announces it.
    w.boxes.dashboard = true;
    w.tab('storage');
    assert.deepEqual(w.said(), ['shown under dashboard, in dashboard']);
    // Back to the list: the Dashboard says its page lost its box; another page's box is not this page's.
    w.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-hidden', { detail: { tab: 'logs' } }));
    assert.deepEqual(w.said(), []);
    w.window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-hidden', { detail: { tab: 'storage' } }));
    assert.deepEqual([w.said(), livePageShown('storage')], [['hidden in dashboard'], '']);
    // The same under Settings: its list alone (the level closed) shows nothing, and its level shows the page.
    w.place('settings');
    w.level('');
    assert.deepEqual(w.said(), []);
    w.level('storage');
    assert.deepEqual(w.said(), ['shown under settings, in settings']);
    w.level('');
    assert.deepEqual(w.said(), ['hidden in settings'], 'returning to the list alone leaves the page and starts nothing');
    // The Dashboard is pressed while Settings shows the page, and the Dashboard's own open page is the same one. Settings
    // hears the place change first and says its level is gone: that ends its showing and asks nothing of the Dashboard,
    // which has not chosen list or page yet (its pane still has the box of the page it showed last).
    w.level('storage');
    w.said();
    w.state.activePage = 'dashboard';
    w.boxes.dashboard = true;
    settingsShows('');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('storage')], [['hidden in settings'], w.settings.host, ''], 'left, not yet taken');
    w.boxes.dashboard = false;  // the Dashboard returns as its list
    w.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('storage')], [[], w.dashboard.host, ''], 'under its list, the page starts nothing');
});

test('a showing told twice in one transition is one showing; the Dashboard showing its open page again later is told again', async (t) => {
    const w = world(t);
    w.state.dashboardActiveSubtab = 'costs';
    // A return to the Dashboard: the shell says its page, then the Dashboard says the tab its return restores.
    w.place('dashboard');
    w.tab('costs');
    assert.deepEqual(w.said(), ['shown under dashboard, in dashboard'], 'one showing');
    await settle();
    w.tab('costs');
    assert.deepEqual(w.said(), ['shown under dashboard, in dashboard'], 'a door to the page that is open shows it again');
    // Hidden window: still held by its list, not on screen.
    w.document.hidden = true;
    assert.equal(livePageShown('costs'), '');
    w.document.hidden = false;
    assert.equal(livePageShown('costs'), 'dashboard');
    // The app's state has left the list before the shell announces it: the answer follows the state at once.
    w.state.activePage = 'chat';
    assert.equal(livePageShown('costs'), '');
});

test('a body waits for what must end before it moves: a frame told to stop is never moved while it stops', async (t) => {
    let stopping = null;
    const w = world(t, 'costs', { settle: () => stopping });
    w.place('dashboard');
    w.tab('costs');
    w.said();
    // Settings takes the page while its frames still stop (their dispose handshake is out).
    let stopped;
    stopping = new Promise((resolve) => { stopped = resolve; });
    w.place('settings');
    w.level('costs');
    assert.deepEqual([w.said(), w.body.parentElement, livePageShown('costs')], [['hidden in dashboard'], w.dashboard.host, ''],
        'left at once, and the body stays where its frames stand');
    stopping = null;
    stopped();
    await settle();
    assert.deepEqual([w.said(), w.body.parentElement], [['shown under settings, in settings'], w.settings.host], 'moved once they have stopped, then shown');
    // Nothing must end: the same change of hands is immediate.
    w.place('dashboard');
    assert.deepEqual([w.said(), w.body.parentElement], [['hidden in settings', 'shown under dashboard, in dashboard'], w.dashboard.host]);
    // The first list takes the page back while it still waits: the body never moved, and is shown where it stands.
    stopping = new Promise((resolve) => { stopped = resolve; });
    w.place('settings');
    assert.deepEqual([w.said(), w.body.parentElement], [['hidden in dashboard'], w.dashboard.host]);
    w.place('dashboard');
    assert.deepEqual([w.said(), w.body.parentElement], [['shown under dashboard, in dashboard'], w.dashboard.host]);
    stopping = null;
    stopped();
    await settle();
    assert.deepEqual([w.said(), w.body.parentElement], [[], w.dashboard.host], 'the wait that ended finds nothing to move');
});

test('what a door asked of a page still on its way is done when the page has arrived, once, and never after the lists showed something else', async (t) => {
    let stopping = null;
    let stopped = () => {};
    const w = world(t, 'costs', { settle: () => stopping });
    const frames = () => { stopping = new Promise((resolve) => { stopped = () => { stopping = null; resolve(); }; }); };
    const underSettings = () => { w.place('settings'); w.level('costs'); w.said(); };
    const door = () => { w.place('dashboard'); w.tab('costs'); };
    // A landing says where it found the page: the list that holds the body, the place the body stands at, what was told.
    const landed = [];
    const land = (label) => (body) => landed.push([label, body.parentElement === w.dashboard.host ? 'dashboard' : 'settings', body.scrollTop, ...w.said()]);
    // The Dashboard left the page at 500; Settings shows it now.
    door();
    w.body.scrollTop = 500;
    w.body.dispatchEvent(new Event('scroll'));
    underSettings();
    // Nothing must end: the body stands in the Dashboard as soon as the door has opened it. The door's own landing found
    // it there, so nothing is kept, and a later showing lands nothing.
    door();
    assert.deepEqual([landLivePages(w.dashboard.place, land('at once')), w.body.parentElement], [false, w.dashboard.host]);
    underSettings();
    w.place('dashboard');
    assert.deepEqual(landed, [], 'nothing waited, nothing lands later');
    // A frame still stops when the door opens the Dashboard: the page is on its way, and the landing waits for it.
    underSettings();
    frames();
    door();
    assert.equal(landLivePages(w.settings.place, land('other list')), false, 'no page is on its way to the list that was left');
    assert.deepEqual([landLivePages(w.dashboard.place, land('row')), landed, w.body.parentElement], [true, [], w.settings.host]);
    stopped();
    await settle();
    assert.deepEqual(landed, [['row', 'dashboard', 500, 'hidden in settings', 'shown under dashboard, in dashboard']],
        'once the body moved: after its place under this list was put back and the page was shown');
    w.place('chat');
    w.place('dashboard');
    assert.equal(landed.length, 1, 'a landing is done once');
    // The person goes elsewhere before the page arrives: the landing is dropped, and the Dashboard shown again later
    // has the page where the Dashboard left it, with nothing landing late.
    underSettings();
    frames();
    door();
    assert.equal(landLivePages(w.dashboard.place, land('late')), true);
    w.place('chat');
    stopped();
    await settle();
    w.place('dashboard');
    assert.deepEqual([landed.length, w.body.parentElement, w.body.scrollTop, livePageShown('costs')], [1, w.dashboard.host, 500, 'dashboard']);
    // The list that was left takes its page back before it moved: the same.
    underSettings();
    frames();
    door();
    assert.equal(landLivePages(w.dashboard.place, land('taken back')), true);
    underSettings();
    stopped();
    await settle();
    assert.deepEqual([landed.length, w.body.parentElement], [1, w.settings.host]);
    // A second door before the arrival is the one that lands.
    frames();
    door();
    landLivePages(w.dashboard.place, land('first'));
    landLivePages(w.dashboard.place, land('second'));
    stopped();
    await settle();
    assert.deepEqual(landed.map(([label]) => label), ['row', 'second']);
    // A second door to the same place that asks nothing drops what the first asked: nothing lands when the page arrives,
    // and a landing asked after it (the forward jump's top) is the one that is done.
    underSettings();
    frames();
    door();
    landLivePages(w.dashboard.place, land('dropped'));
    assert.equal(landLivePages(w.dashboard.place, null), false, 'nothing is asked, so nothing waits');
    stopped();
    await settle();
    assert.deepEqual([landed.map(([label]) => label), w.body.parentElement], [['row', 'second'], w.dashboard.host]);
    underSettings();
    frames();
    door();
    landLivePages(w.dashboard.place, land('dropped'));
    landLivePages(w.dashboard.place, null);
    landLivePages(w.dashboard.place, land('top'));
    stopped();
    await settle();
    assert.deepEqual(landed.map(([label]) => label), ['row', 'second', 'top']);
});

test('the control a page keeps in its band stands in the band of the list that shows it, and in none while no list does', async (t) => {
    const w = world(t, 'costs', { control: true });
    const band = () => [w.refresh.parentElement === w.dashboard.lead ? 'dashboard' : w.refresh.parentElement === w.settings.lead ? 'settings' : 'body',
        w.refresh.hidden, w.dashboard.header.hasAttribute('data-controls'), w.settings.header.hasAttribute('data-controls')];
    assert.deepEqual(band(), ['dashboard', true, false, false], 'mounted: out of the body, in its list\'s band, not shown');
    assert.equal(w.refresh.getAttribute('data-dashboard-controls'), 'costs');
    w.place('dashboard');
    w.tab('costs');
    assert.deepEqual(band(), ['dashboard', false, true, false]);
    w.place('settings');
    w.level('costs');
    assert.deepEqual(band(), ['settings', false, false, true], 'it moved with its body, and the band it left holds none');
    w.level('models');
    assert.deepEqual(band(), ['settings', true, false, false], 'another page of Settings: no Refresh of Costs in its band');
    w.level('costs');
    assert.deepEqual(band(), ['settings', false, false, true]);
    w.place('chat');
    assert.deepEqual(band(), ['settings', true, false, false]);
});

test('the page stands where it was scrolled under each list, and what follows a box hears its place when it is put there', async (t) => {
    const w = world(t);
    const heard = [];
    w.body.addEventListener('scroll', () => heard.push(w.body.scrollTop));
    const scrollTo = (top) => { w.body.scrollTop = top; w.body.dispatchEvent(new Event('scroll')); heard.length = 0; };
    w.place('dashboard');
    w.tab('costs');
    scrollTo(500);
    w.place('settings');
    w.level('costs');
    assert.deepEqual([w.body.scrollTop, heard], [0, [0]], 'the first time under Settings it starts at its top, and says so');
    scrollTo(200);
    w.place('dashboard');
    assert.deepEqual([w.body.scrollTop, heard], [500, [500]], 'the Dashboard has it where the Dashboard left it');
    heard.length = 0;
    w.place('settings');
    assert.deepEqual([w.body.scrollTop, heard], [200, [200]], 'and Settings where Settings left it');
    // A level put away and opened again (an engine may drop a hidden box's place): the place is put back.
    w.level('models');
    w.body.scrollTop = 0;
    w.level('costs');
    assert.equal(w.body.scrollTop, 200);
});

test('a field that holds focus is left before its page moves, so its row commits; a field elsewhere keeps the focus', async (t) => {
    const w = world(t);
    const [field, other] = [new NodeStub('input'), new NodeStub('input')];
    const left = [];
    for (const [node, label] of [[field, 'field'], [other, 'other']]) node.blur = () => left.push(`${label}, body in ${w.body.parentElement === w.dashboard.host ? 'dashboard' : 'settings'}`);
    w.body.appendChild(field);
    w.settings.place.appendChild(other);
    w.place('dashboard');
    w.tab('costs');
    w.document.activeElement = other;
    w.place('settings');
    w.level('costs');
    assert.deepEqual(left, [], 'a field outside the page is not left');
    w.document.activeElement = field;
    w.place('dashboard');
    assert.deepEqual(left, ['field, body in settings'], 'left where it stood, before the move');
});

test('a door between these pages opens its sibling under the list the person is in; any other page is the Dashboard\'s', () => {
    const opened = [];
    const state = { activePage: 'dashboard' };
    const door = liveDoor({ state, openSettings: (...args) => opened.push(['settings', ...args]), openDashboardTab: (...args) => opened.push(['dashboard', ...args]) });
    door('costs', { row: 'TOTAL_BUDGET' });
    state.activePage = 'settings';
    door('costs', { row: 'TOTAL_BUDGET' });
    door('logs');
    assert.deepEqual(opened, [['dashboard', 'costs', { row: 'TOTAL_BUDGET' }], ['settings', 'costs', { row: 'TOTAL_BUDGET' }], ['dashboard', 'logs', undefined]]);
    assert.deepEqual(['consciousness', 'evolution', 'costs', 'updates', 'storage', 'logs', 'activity', 'costs/x', ''].map(isLivePage),
        [true, true, true, true, true, false, false, false, false]);
    assert.doesNotThrow(() => liveDoor({ state })('costs'), 'a page mounted without its openers opens nothing');
});
