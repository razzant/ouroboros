// Costs' two levels and the ways between them (cost_levels.js), under the real Dashboard, the real Settings and the real
// layer stack. The page here is a stand-in that keeps costs.js' word (`hasLevels`, `level`, `showLevel`, `ouro:costs-level`),
// so what is pinned is who opens which level, what Back closes and what the band says.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createCostLevels } from '../modules/cost_levels.js';
import { initDashboard } from '../modules/dashboard.js';
import { monthAnswer } from '../modules/limit_words.js';
import { LIVE_LEVEL, mountLivePage } from '../modules/live_pages.js';
import { initSettings } from '../modules/settings.js';
import { ROWS } from '../modules/settings_rows.js';
import { Stub, settle, world } from './helpers/settings_dom.js';

function costs(t, { month = true, read = true, twoPanes = false } = {}) {
    const w = world(t), { env, state, layers } = w;
    state.dashboardActiveSubtab = 'logs';
    const openDashboardTab = (tab, options = {}) => w.showPage('dashboard', { ...options, enter: () => dashboard.activateTab(tab, options) });
    const dashboard = initDashboard({ state, layers });
    const settings = initSettings({ state, layers, ws: { on() {} }, showPage: w.showPage, openDashboardTab, setBeforePageLeave() {} });
    const width = (px) => [dashboard, settings].forEach(({ page }) => { page.getBoundingClientRect = () => ({ width: px, top: 0, bottom: 800, left: 0, right: px }); });
    width(twoPanes ? 1000 : 390);
    const home = settings.page.querySelector('[data-settings-home]');  // the sheets hide it under an open page in one column
    home.getClientRects = () => (home.parentElement?.dataset.sectionView === 'page' && settings.page.getBoundingClientRect().width < 640 ? [] : [{ width: 300 }]);
    const body = new Stub('div');
    body.className = 'dashboard-body';
    body.id = 'page-costs';
    body.innerHTML = `<section data-costs-view="breakdown">${ROWS.filter((row) => row.page === 'costs').map((row) =>
        `<div data-setting-row="${row.id}"><input data-setting-control></div>`).join('')}</section>
        <section data-costs-view="month"><button data-full>Full breakdown</button></section>`;
    dashboard.page.querySelector('#dashboard-panel-costs').appendChild(body);
    const refresh = new Stub('button');
    dashboard.setControls('costs', refresh);
    const place = () => (state.activePage === 'settings' ? settings : dashboard).page;
    const page = { two: month, now: 'month', read,
        hasLevels: () => page.two, level: () => page.now,
        showLevel(name) { page.now = name; page.said(); },
        said: () => env.window.dispatchEvent(new CustomEvent('ouro:costs-level', { detail: { level: page.now } })),
        limit(on) { page.read = true; page.two = on; page.said(); } };
    const unmount = mountLivePage('costs', { state, body, control: refresh });
    const levels = createCostLevels({ costs: page, body, layers, known: () => page.read });
    t.after(() => {  // with the globals they were mounted with, which the fixture has given back by then
        const kept = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window: env.window, document: env.document });
        try { levels.dispose(); unmount(); dashboard.destroy(); } finally { Object.assign(globalThis, kept); }
    });
    const full = body.querySelector('[data-full]');
    return { ...w, width, dashboard, settings, body, refresh, page, levels, full, openDashboardTab,
        press: () => { full.focus(); levels.openBreakdown(full); },
        row: (tab) => { const list = dashboard.page.querySelector('.dashboard-tabs'); return list.fire('click', { target: list.querySelector(`[data-dashboard-tab="${tab}"]`) }); },
        homeRow: () => { const home = settings.page.querySelector('[data-settings-home]'); return home.fire('click', { target: home.querySelector('[data-settings-open="costs"]') }); },
        name: () => place().querySelector(state.activePage === 'settings' ? '[data-settings-lead-name]' : '[data-dashboard-lead-name]').textContent,
        backTo: () => place().querySelector('[data-shell-back]')?.getAttribute('aria-label') || '',
        focused: () => env.document.activeElement };
}

for (const twoPanes of [false, true]) {
    const wide = twoPanes ? 'two panes' : 'one column';
    test(`Full breakdown lies over the month in ${wide}, under either list: Back closes it alone, where the month was read`, async (t) => {
        const w = costs(t, { twoPanes });
        for (const open of [() => w.openDashboardTab('costs'), () => w.settings.open('costs')]) {
            await open(); await settle();
            assert.deepEqual([w.page.level(), w.name(), w.layers.has(LIVE_LEVEL), w.refresh.hidden], ['month', 'Costs', false, true]);
            w.body.scrollTop = 140;
            w.press();
            assert.deepEqual([w.page.level(), w.name(), w.backTo(), w.body.scrollTop, w.refresh.hidden], ['breakdown', 'Full breakdown', 'Back to Costs', 0, false]);
            assert.equal(w.focused(), w.body.querySelector('[data-costs-view="breakdown"]'), 'the keyboard reads on in it');
            w.body.scrollTop = 900;
            w.layers.back('escape');
            assert.deepEqual([w.page.level(), w.name(), w.body.scrollTop, w.state.activePage], ['month', 'Costs', 140, w.state.activePage]);
            assert.equal(w.focused(), w.full, 'the door that opened it has the focus again');
            assert.equal(w.layers.has(LIVE_LEVEL), false);
        }
    });
}

test('one column peels level by level: Full breakdown, the page, the list; a narrowed window keeps that order', async (t) => {
    const w = costs(t);
    w.state.activePage = 'dashboard';
    await w.row('costs'); await settle();
    w.press();
    assert.deepEqual(w.layers.ids(), ['dashboard-level', LIVE_LEVEL]);
    // Two panes hold no layer for the page itself; narrowed, it goes under the level already open.
    w.width(1000);
    w.env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    assert.deepEqual(w.layers.ids(), [LIVE_LEVEL]);
    w.width(390);
    w.env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } }));
    assert.deepEqual(w.layers.ids(), ['dashboard-level', LIVE_LEVEL]);
    w.layers.back();
    assert.deepEqual([w.page.level(), w.layers.ids()], ['month', ['dashboard-level']]);
    w.layers.back();
    assert.deepEqual([w.dashboard.page.dataset.sectionView, w.layers.ids()], ['auto', []]);
    // Settings puts its own level under it too.
    await w.settings.open('costs'); await settle();
    w.press();
    assert.deepEqual(w.layers.ids().map((id) => id.replace(/\d+/, 'N')), ['settings-level-N', LIVE_LEVEL]);
});

test('a door or a search row that names a row of Costs lands on it in Full breakdown; one that names Costs alone opens the month', async (t) => {
    const w = costs(t);
    for (const [where, open] of [['Dashboard', (row) => w.openDashboardTab('costs', { row })], ['Settings', (row) => w.settings.open('costs', { row })]]) {
        for (const { id } of ROWS.filter((row) => row.page === 'costs')) {
            await open(id); await settle();
            assert.equal(w.page.level(), 'breakdown', `${where}: ${id}`);
            assert.equal(w.focused()?.closest?.('[data-setting-row]')?.dataset.settingRow, id, `${where}: ${id}`);
            assert.equal(w.name(), 'Full breakdown');
        }
        await open(''); await settle();
        assert.deepEqual([w.page.level(), w.name()], ['month', 'Costs'], where);
    }
});

test('a press on Costs in the list that shows it returns to the month, as it does from a deeper page', async (t) => {
    const w = costs(t, { twoPanes: true });
    await w.openDashboardTab('costs', { row: 'TOTAL_BUDGET' }); await settle();
    await w.row('costs');
    assert.equal(w.page.level(), 'month');
    await w.settings.open('costs', { row: 'TOTAL_BUDGET' }); await settle();
    assert.equal(w.page.level(), 'breakdown');
    await w.homeRow(); await settle();
    assert.equal(w.page.level(), 'month');
});

test('what a jump opened goes back where the jump was made; what is opened there afterwards goes back to the month first', async (t) => {
    const w = costs(t, { twoPanes: true });
    w.state.activePage = 'dashboard';
    const jump = { id: 'page-return-1', page: true, modal: false, focus: false, opener: null, destination: 'dashboard:costs',
        returnTo: { key: 'dashboard:consciousness' }, back: { label: 'Consciousness' }, onClose() {} };
    w.layers.push(jump);
    w.dashboard.activateTab('costs', { row: 'TOTAL_BUDGET' });
    assert.deepEqual(w.layers.ids(), [LIVE_LEVEL, 'page-return-1']);
    w.dashboard.activateTab('costs');
    w.press();
    assert.deepEqual(w.layers.ids(), ['page-return-1', LIVE_LEVEL]);
});

test('without a monthly limit there is one level: no door and no search row lays one over it, and a limit set later opens the month', async (t) => {
    const w = costs(t, { month: false });
    await w.openDashboardTab('costs', { row: 'OUROBOROS_MAX_ROUNDS' }); await settle();
    assert.deepEqual([w.name(), w.refresh.hidden, w.layers.has(LIVE_LEVEL)], ['Costs', false, false]);
    assert.equal(w.focused()?.closest?.('[data-setting-row]')?.dataset.settingRow, 'OUROBOROS_MAX_ROUNDS', 'the row is on the page itself');
    w.levels.openBreakdown(w.full);
    assert.equal(w.layers.has(LIVE_LEVEL), false);
    w.body.scrollTop = 700;
    w.page.limit(true);
    assert.deepEqual([w.page.level(), w.name(), w.body.scrollTop, w.layers.has(LIVE_LEVEL)], ['month', 'Costs', 0, false]);
    // Removed on Full breakdown, the limit takes the level's Back with it; the words on screen stay where they were read.
    w.press();
    w.body.scrollTop = 300;
    w.page.limit(false);
    assert.deepEqual([w.name(), w.layers.has(LIVE_LEVEL), w.body.scrollTop], ['Costs', false, 300]);
    w.page.limit(true);
    assert.deepEqual([w.page.level(), w.name(), w.layers.has(LIVE_LEVEL), w.body.scrollTop], ['breakdown', 'Full breakdown', true, 300], 'Undo of the removal');
});

test('a row asked for before the limit was read keeps its level when the answer comes', async (t) => {
    const w = costs(t, { month: false, read: false });
    await w.openDashboardTab('costs', { row: 'TOTAL_BUDGET' }); await settle();
    w.body.scrollTop = 420;
    w.page.limit(true);
    assert.deepEqual([w.page.level(), w.name(), w.body.scrollTop, w.layers.has(LIVE_LEVEL)], ['breakdown', 'Full breakdown', 420, true]);
});

test('left and shown again, the page stands on the level it was left on; a return puts back the one the jump was made from', async (t) => {
    const w = costs(t, { twoPanes: true });
    await w.openDashboardTab('costs'); await settle();
    w.press();
    await w.showPage('chat');
    assert.equal(w.layers.has(LIVE_LEVEL), false, 'no Back of a page that is not on screen');
    await w.showPage('dashboard');
    assert.deepEqual([w.page.level(), w.layers.has(LIVE_LEVEL)], ['breakdown', true]);
    const { restore } = w.dashboard.capture();
    await w.settings.open('costs'); await settle();
    assert.equal(w.page.level(), 'month');
    await w.showPage('dashboard', { enter: restore });
    assert.deepEqual([w.page.level(), w.name(), w.layers.has(LIVE_LEVEL)], ['breakdown', 'Full breakdown', true]);
});

test('the Costs row says how long the month lasts, else what is left or by how much it is over', () => {
    const facts = { zone: 'Europe/Moscow', limit_usd: 40000, spent_usd: 27800, left_usd: 12200, starts_at: '2026-11-30T21:00:00Z',
        resets_at: '2026-12-31T21:00:00Z', lasts_until: '2026-12-30T22:30:00Z' };
    assert.equal(monthAnswer(facts), 'Lasts until about Dec\u00a031', 'the day of the zone the limit was set in');
    assert.equal(monthAnswer({ ...facts, lasts_until: facts.resets_at }), 'Enough for all of December');
    assert.equal(monthAnswer({ ...facts, lasts_until: null }), '$12,200 left of $40,000');
    assert.equal(monthAnswer({ ...facts, spent_usd: 40000, left_usd: 0, lasts_until: null }), '$0 left of $40,000');
    assert.equal(monthAnswer({ ...facts, spent_usd: 40001, left_usd: 0, lasts_until: null }), 'Over the limit by $1');
    for (const none of [null, undefined, { ...facts, limit_usd: null }, { ...facts, spent_usd: null }]) assert.equal(monthAnswer(none), '');
});
