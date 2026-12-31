// Dashboard › Costs beside a server that keeps one ledger: its state, its months, a pressed day and its settings are all said
// from the same money, as the real ones are (usage_days.py, gateway/cost_month.py), so a sum on the page adds up or is wrong.
import { initCosts } from '../../modules/costs.js';
import { forgetSettingRows } from '../../modules/settings_controls.js';
import { createStateSnapshotSequencer, readStateSnapshot } from '../../modules/state_snapshots.js';
import { NodeStub, setup } from '../dashboard_dom_fixture.js';
import { inZone } from './time_zone.js';

export const [MONTH, MIND, TOTAL] = ['OUROBOROS_MONTHLY_BUDGET_USD', 'OUROBOROS_CONSCIOUSNESS_DAILY_USD', 'TOTAL_BUDGET'];
export const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
export const settle = async (rounds = 12) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
export const plain = (text) => String(text).replace(/\u00a0/g, ' ');

// No layout here: the sheet of a pressed day measures its anchor and takes a place all the same.
NodeStub.prototype.getBoundingClientRect = () => ({ x: 0, y: 0, top: 0, right: 0, bottom: 0, left: 0, width: 0, height: 0 });
Object.defineProperty(NodeStub.prototype, 'style', { configurable: true, get() { return (this.styles ||= { setProperty() {}, removeProperty() {} }); } });

// Moscow keeps one offset all year: its midnights are three hours before the universal ones.
const OFFSET = 3 * 3600e3;
const midnight = (key, step = 0) => new Date(Date.UTC(Number(key.slice(0, 4)), Number(key.slice(5)) - 1 + step, 1) - OFFSET).toISOString();
const two = (n) => String(n).padStart(2, '0');
/** The accepted month up to 22 December: $27,800 in twenty-one days, one of them with nothing and one with calls without a price alone. */
const DECEMBER = [950, 0, 2090, null, 900, 370, 950, 3530, 2180, 630, 1030, 690, 400, 820, 1340, 3120, 1500, 1900, 1500, 2000, 1900];
export const december = () => Object.fromEntries(DECEMBER.map((usd, at) => [`2026-12-${two(at + 1)}`, usd === null ? { usd: 0, unpriced: 3 } : { usd }]));

/** Known dollars beside the calls without a price: null when only such calls are there (`cost_month._money`). */
const known = (rows) => {
    const usd = rows.reduce((sum, row) => sum + (row.usd || 0), 0), unpriced = rows.reduce((sum, row) => sum + (row.unpriced || 0), 0);
    return { spent_usd: usd || !unpriced ? Math.round(usd * 1e6) / 1e6 : null, unpriced };
};

/**
 * The server in `env.routes`. `days` is its ledger, `{ 'YYYY-MM-DD': { usd, unpriced, pending, unresolved, works } }`; `skew` how far its clock is
 * ahead of this device's, in ms; `limit` null for no monthly limit. Everything may be changed on the answered object: `days`, `limit`,
 * `daily`, `lasts`, `mind` (more of Consciousness's snapshot), `month` and `accounting` (more of the state's money) and `down` (paths that fail).
 * `other(values)` saves as another window does, `posts` is what this one sent.
 */
export function costsServer(env, { days = december(), limit = 40000, daily = 300, spent24 = 122.2, lasts = '2026-12-31T02:24:00+00:00', skew = 0, tokens = true, ...more } = {}) {
    const server = { days, limit, daily, spent24, lasts, skew, since: '2026-11', earlier: 66133, mind: {}, month: {}, settings: {}, posts: [], down: new Set(), hold: null, ...more };
    const today = () => new Date(Date.now() + server.skew + OFFSET).toISOString().slice(0, 10);
    const running = () => today().slice(0, 7);
    const rows = (key) => Object.entries(server.days).filter(([day]) => day.startsWith(key)).map(([, row]) => row);
    /** What calls without a final outcome may still add: held for running ones, unreconciled for ended ones (`cost_month._pending`). */
    const still = (rows) => ['pending', 'unresolved'].map((part) => rows.reduce((sum, row) => sum + (row[part] || 0), 0));
    const mayAdd = (row = {}) => still([row]).reduce((a, b) => a + b);
    server.facts = () => {
        const key = running(), money = known(rows(key)), spent = money.spent_usd ?? 0, rule = server.limit !== null, left = rule ? Math.max(0, server.limit - spent) : null;
        return { key, zone: 'Europe/Moscow', limit_usd: server.limit, counting: false, spent_usd: spent, left_usd: left, unpriced: money.unpriced,
            lasts_until: left && spent ? server.lasts : null, starts_at: midnight(key), resets_at: midnight(key, 1), since: server.since, waiting: 0, ...server.month };
    };
    server.consciousness = () => ({ enabled: true, status: server.spent24 >= server.daily ? 'allowance_exhausted' : 'sleeping', spent_24h_usd: server.spent24, daily_usd: server.daily,
        allowance_status: server.spent24 >= server.daily ? 'exhausted' : 'available', live_wake_held: false, live_wake_task_id: '', ...server.mind });
    server.view = (key) => {
        const last = today(), length = new Date(Date.UTC(Number(key.slice(0, 4)), Number(key.slice(5)), 0)).getUTCDate();
        const cells = Array.from({ length }, (_, at) => `${key}-${two(at + 1)}`).filter((day) => day <= last)
            .map((day) => ({ day, ...known([server.days[day] || {}]), pending_usd: mayAdd(server.days[day]) }));
        return { cost_month: { available: true, month: key, today: last, now: server.facts(), ...known(rows(key)), days: cells, no_days: null, earlier_usd: server.earlier } };
    };
    server.pressed = (day) => {
        const row = server.days[day] || {}, works = row.works || (row.usd || row.unpriced ? [{ task_id: 'w1', name: 'Compare the two engines', chat_id: 1, usd: row.usd, unpriced: row.unpriced }] : []);
        return { cost_day: { available: true, day, zone: 'Europe/Moscow', ...known([row]), pending_usd: mayAdd(row),
            works: works.map(({ usd, unpriced, ...work }) => ({ ...work, ...known([{ usd, unpriced }]) })), consciousness: null, outside: null, more: null } };
    };
    // What is saved, each value under a token that a newer one replaces, whoever saved it (owner_settings.setting_tokens).
    const stored = { TOTAL_BUDGET: 94800, OUROBOROS_PER_TASK_COST_USD: 50, OUROBOROS_MAX_ROUNDS: 'unlimited', ...server.settings };
    const revisions = {};
    const values = () => ({ ...stored, [MONTH]: server.limit ?? 'unlimited', [MIND]: server.daily });
    const token = (key) => `${key}@${revisions[key] || 0}`;
    const save = (body) => Object.fromEntries(Object.keys(body).filter((key) => key in values()).map((key) => {
        const old = values()[key];
        if (key === MONTH) server.limit = body[key] === 'unlimited' ? null : body[key];
        else if (key === MIND) server.daily = body[key];
        else stored[key] = body[key];
        revisions[key] = (revisions[key] || 0) + 1;
        return [key, { old, new: body[key], token: token(key) }];
    }));
    server.other = save;
    const answer = (path, body) => (url, init = {}) => {
        const say = () => (server.down.has(path) ? response({}, 503) : response(body(new URL(url, 'http://ouro.local'), init)));
        return server.hold && init.method !== 'POST' && server.hold.path === path ? new Promise((resolve) => server.hold.out.push(() => resolve(say()))) : say();
    };
    const month = (key) => env.routes.set(`/api/cost-breakdown?view=month${key ? `&month=${key}` : ''}`, answer('month', () => server.view(key || running())));
    month('');
    for (const year of [2025, 2026, 2027]) for (let n = 1; n <= 12; n += 1) {
        month(`${year}-${two(n)}`);
        for (let day = 1; day <= 31; day += 1) env.routes.set(`/api/cost-breakdown?view=day&day=${year}-${two(n)}-${two(day)}`, answer('day', () => server.pressed(`${year}-${two(n)}-${two(day)}`)));
    }
    env.routes.set('/api/cost-breakdown', response({}, 503));
    env.routes.set('/api/consciousness', answer('consciousness', server.consciousness));
    // The state's money is that of the limit in force: the month's while a month rules, else all of it (`usage_days.limit_money`).
    const held = () => { const [reserved_usd, unresolved_upper_bound_usd] = still(rows(server.limit === null ? '' : running())); return { reserved_usd, unresolved_upper_bound_usd }; };
    env.routes.set('/api/state', answer('state', () => ({ accounting: { available: true, ...held(), ...(server.older ? {} : { month: server.facts() }), ...server.accounting },
        bg_consciousness_enabled: server.consciousness().enabled, bg_consciousness_state: server.consciousness() })));
    env.routes.set('/api/settings', (url, init = {}) => {
        if (init.method !== 'POST') return answer('settings', () => ({ ...values(), _meta: { effects: { [MONTH]: 'now', [MIND]: 'now' }, ...(tokens ? { tokens: Object.fromEntries(Object.keys(values()).map((key) => [key, token(key)])) } : {}) } }))(url, init);
        const body = JSON.parse(init.body);
        server.posts.push(body);
        if (server.answer) return server.answer(body, save);
        if (Object.entries(body.if_unchanged || {}).some(([key, seen]) => seen !== token(key))) return response({ error: 'Changed elsewhere.', code: 'settings_changed_elsewhere', saved: false }, 409);
        return response({ status: 'saved', changes: save(body) });
    });
    return server;
}

/**
 * The page on Costs of the Dashboard, opened, with that server's state already read (`read: false`: not yet). `app` is what app.js gives
 * it; `now` this device's clock. `press`, `type` and `leaveField` do what an engine does, event by event.
 */
export async function costsPage(t, { now = '2026-12-22T09:00:00Z', device = 'Europe/Moscow', app = {}, read = true, ...options } = {}) {
    inZone(t, device);
    t.mock.timers.enable({ apis: ['Date'], now: Date.parse(now) });
    forgetSettingRows();
    const env = setup(t), snapshots = createStateSnapshotSequencer(() => {}), server = costsServer(env, options);
    const poll = async () => { await readStateSnapshot(snapshots, await snapshots.gate()); await settle(); };
    if (read) await poll();
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'costs' };
    const handle = initCosts({ mount: env.mount, state, stateSnapshots: snapshots, ws: env.ws, ...app });
    const [full, calendar] = env.mount.querySelectorAll('[data-costs-view]');
    const at = (selector) => calendar.querySelector(selector);
    const node = (key) => at(`[data-setting-row="${key}"]`);
    const say = (type, detail) => env.window.dispatchEvent(new CustomEvent(type, { detail }));
    const page = { ...env, state, snapshots, handle, server, poll, full, calendar, at, node, text: (selector) => plain(at(selector).textContent),
        asked: () => env.calls.filter((url) => url.startsWith('/api/cost-breakdown') || url.startsWith('/api/claudexor')),
        now: (key) => node(key).querySelector('[data-costs-number]'), field: (key) => node(key).querySelector('[data-setting-control]'),
        said: (key) => plain(node(key).querySelector('[data-setting-result]').textContent),
        turns: calendar.querySelectorAll('[data-costs-turn]'), day: (n) => at('[data-costs-days]').children[n - 1],
        words: (n) => page.day(n).querySelector('span').textContent,
        sheet: () => env.document.body.querySelector('.costs-day-sheet'),
        /** What a pressed day's sheet says: its sum, then everything under it. */
        pressed: () => ['.costs-day-head', '.costs-day-body'].map((part) => page.sheet().querySelector(part)).map((part, at) => plain((at ? part : part.querySelector('b')).textContent)),
        clock: (iso) => t.mock.timers.setTime(Date.parse(iso)),
        async press(target) { await calendar.fire('click', { target }); await settle(); },
        async key(target, key, more = {}) { let spent = false; await calendar.fire('keydown', { target, key, preventDefault() { spent = true; }, ...more }); await settle(); return spent; },
        async type(key, words) {
            await page.press(page.now(key));
            page.field(key).value = words;
            await calendar.fire('input', { target: page.field(key) });
        },
        // What an engine does as the field is left: its change, then its focus going (`to`: where it goes).
        async leaveField(key, to = null) {
            const target = page.field(key);
            page.document.activeElement = to;
            await calendar.fire('change', { target });
            await calendar.fire('focusout', { target, relatedTarget: to });
            await settle();
        },
        /** The window closed over the page, and opened again as it was left. */
        async close() { state.activePage = 'chat'; say('ouro:page-shown', { page: 'chat' }); await settle(); },
        async open() { state.activePage = 'dashboard'; say('ouro:page-shown', { page: 'dashboard' }); await settle(); },
        async show(tab = 'costs') { state.dashboardActiveSubtab = tab; say('ouro:dashboard-subtab-shown', { tab }); await settle(); } };
    await page.show();
    return page;
}
