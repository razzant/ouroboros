// The silence interval of a computer (silent_period.js): what a running session's two controls offer from that session's
// own facts, and the strip on a computer's page: four capsules applied on press with the three tokens of the read on
// screen, never retried, showing only what the next read confirms and never a choice nothing confirmed. A page opened
// again while its press is out holds still, reads the settings again once it is answered and says how it ended.
import assert from 'node:assert/strict';
import test from 'node:test';
import { adoptThisComputer } from '../modules/computers.js';
import { initSettings } from '../modules/settings.js';
import { forgetSettingRows, readSettings } from '../modules/settings_controls.js';
import { settingsPageFor } from '../modules/settings_pages.js';
import {
    SILENT_PERIODS, SILENT_PERIOD_DEFAULT_SEC, halfHourAfter, periodLabel, periodParts, policyView, pressNote,
    sessionPeriod, sessionPolicyPresentation, silentPriceWords,
} from '../modules/silent_period.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { Stub, world as settingsWorld } from './helpers/settings_dom.js';

adoptThisComputer('MacBook Pro');  // the host's name, as /api/state carries it

/* ---- What a running session offers ------------------------------------------------------------------------------- */

const BASE = 1_800_000_000;  // a whole half hour (1 000 000 × 1800 s): the offers below read as offsets from it
const NOW = BASE + 600;      // ten minutes after it

test('four intervals, the first the default, said by their own words', () => {
    assert.deepEqual([...SILENT_PERIODS], [900, 3600, 7200, 14400]);
    assert.equal(SILENT_PERIOD_DEFAULT_SEC, 900);
    assert.deepEqual(SILENT_PERIODS.map((sec) => periodLabel(sec)), ['15 min', '1 h', '2 h', '4 h']);
    assert.deepEqual(periodParts(5400), { n: 90, unit: 'min' }, 'only whole hours are said as hours');
    assert.deepEqual(periodParts(null), { n: 15, unit: 'min' }, 'an interval nobody named is the default');
    assert.equal(sessionPeriod({ period_sec: 14400 }), 14400);
    assert.equal(sessionPeriod({}), SILENT_PERIOD_DEFAULT_SEC, 'an older answer without one ran the default');
    assert.equal(sessionPeriod({ period_sec: 'soon' }), SILENT_PERIOD_DEFAULT_SEC);
    assert.equal(sessionPeriod(undefined), SILENT_PERIOD_DEFAULT_SEC);
});

test('"Finish on its own" is offered from the next half hour at least two hours, or an hour more than the interval, away', () => {
    assert.equal(halfHourAfter(BASE), BASE, 'a whole half hour stays');
    assert.equal(halfHourAfter(BASE + 1), BASE + 1800);
    const offers = Object.fromEntries(SILENT_PERIODS.map((period_sec) => [period_sec, policyView({ period_sec }, NOW).offer - BASE]));
    assert.deepEqual(offers, { 900: 9000, 3600: 9000, 7200: 12_600, 14_400: 19_800 });
    const capped = policyView({ period_sec: 900, bound_at: BASE + 8000.7 }, NOW);
    assert.deepEqual([capped.offer, capped.capped, capped.shared], [BASE + 8000, true, false],
        'the task\'s own bound caps the offer, in whole seconds, after the offer was rounded up');
    const far = policyView({ period_sec: 900, bound_at: BASE + 99_999 }, NOW);
    assert.deepEqual([far.offer, far.capped], [BASE + 9000, false]);
});

test('a bound within one more interval is shared by Stop and Finish; it is never "capped" by an offer that fits', () => {
    assert.equal(policyView({ period_sec: 900, bound_at: NOW + 900 }, NOW).shared, true);
    assert.equal(policyView({ period_sec: 900, bound_at: NOW + 901 }, NOW).shared, false);
    const near = policyView({ period_sec: 14_400, bound_at: NOW + 1800, confirmed: true, policy: 'stop' }, NOW);
    assert.deepEqual([near.shared, near.capped, near.chosen, near.offer], [true, true, 'stop', NOW + 1800]);
    assert.equal(policyView({ period_sec: 900 }, NOW).shared, false, 'no bound, nothing shared');
});

test('only a policy its engine confirmed is chosen; nothing else selects anything', () => {
    const chosen = (extra) => policyView({ period_sec: 900, ...extra }, NOW).chosen;
    assert.equal(chosen({ confirmed: true, policy: 'stop' }), 'stop');
    assert.equal(chosen({ confirmed: true, policy: 'finish_until' }), 'finish_until');
    assert.equal(chosen({ confirmed: false, policy: 'stop' }), null);
    assert.equal(chosen({ policy: 'stop' }), null, 'nothing said it was confirmed');
    assert.equal(chosen({ confirmed: true, policy: 'sleep' }), null, 'a policy this page does not know is not a choice');
    assert.equal(policyView({ deadline_origin: 'inherited' }, NOW).inherited, true);
    assert.equal(policyView({ deadline_origin: 'own' }, NOW).inherited, false);
    assert.equal(policyView(undefined, NOW).chosen, null);
    assert.equal(policyView({ period_sec: 7200 }, NOW).period, 7200);
});

test('a press conveys only what its answer confirms until the record can speak for itself', () => {
    const said = (answer) => pressNote({ answer }).text;
    assert.equal(said({ outcome: 'set', view: {} }), '', 'the confirmed choice shows itself');
    assert.equal(said({ outcome: 'unconfirmed', code: 'daemon_unreachable' }),
        'Not confirmed: whether it reached its computer is not known (daemon_unreachable); the next read says what holds there.');
    assert.equal(said({ outcome: 'moved', code: 'moved' }),
        'Sent, not confirmed: the deadline there moved on before this computer read it back (moved); whether it applied is not known.',
        'only an answer that proves it left says sent');
    assert.equal(said({ outcome: 'stopping' }), 'Not applied: its Stop was asked.');
    assert.equal(said({ outcome: 'pending' }),
        'Not applied yet: an earlier change there is still unconfirmed; the next read says what holds there.');
    assert.equal(said({ outcome: 'refused', code: 'run_deadline_frozen' }),
        'Not applied yet: its engine refused it (run_deadline_frozen); the next read says what holds there.',
        'its record may still hold the press for the next renewal');
    assert.equal(said({ outcome: 'unreachable', message: 'no tunnel' }),
        'Not applied yet: its computer did not answer (no tunnel); the next read says what holds there.');
    for (const outcome of ['unreachable', 'record_busy']) {
        assert.equal(said({ outcome, view: { change: { state: 'unconfirmed' } } }), '', 'a returned record speaks for itself');
    }
    assert.equal(said({ outcome: 'novel' }), '', 'an outcome this page does not know claims nothing');

    const refusal = Object.assign(new Error('its stop was asked'), { status: 409 });
    assert.deepEqual(pressNote({ error: refusal }), { text: 'Not applied: its stop was asked', tone: 'danger', alone: false });
    assert.equal(pressNote({ error: new TypeError('Failed to fetch') }).text,
        'Not confirmed: its answer did not come (Failed to fetch); the next read says what holds there.');
    assert.match(pressNote({ error: Object.assign(new Error('HTTP 502'), { status: 502 }) }).text, /^Not confirmed:/);
});

test('the recorded press names the same Stop bound as its controls and distinguishes a moved deadline from a refusal', () => {
    const at = (h, m) => new Date(2026, 10, 20, h, m, 0).getTime() / 1000;
    const result = (change, bounds = {}) => sessionPolicyPresentation({ period_sec: 14_400, change, ...bounds },
        { where: 'build-box', nowSec: at(18, 25) }).result;
    const stop = { policy: 'stop', state: 'unconfirmed', at: at(18, 24) };
    assert.equal(result(stop, { bound_at: at(18, 53) }).text,
        'Stop within 4 h, asked at 18:24: not confirmed there yet; it may still take effect.');
    assert.equal(result(stop).text, 'Stop after 4 h, asked at 18:24: not confirmed there yet; it may still take effect.');
    const finish = { policy: 'finish_until', finish_until: at(23, 30), at: at(18, 40) };
    assert.deepEqual(result({ ...finish, state: 'not_applied', code: 'conflict' }), {
        text: 'Finish on its own until 23:30, asked at 18:40: not applied there (conflict).', tone: 'danger',
    });
    assert.deepEqual(result({ ...finish, state: 'unknown', code: 'moved' }), {
        text: 'Finish on its own until 23:30, asked at 18:40: whether it applied there is not known; the deadline there has moved on since.', tone: 'warn',
    });
});

test('the price of a long interval is said before it is chosen, with its scope', () => {
    const words = silentPriceWords('build-box');
    assert.match(words, /^Work and charges on build-box can continue for this long from the last renewal, even after an unconfirmed Stop or Panic\./);
    assert.match(words, /Applies to new sessions and continuations\. Running sessions keep their own interval\.$/);
});

/* ---- The strip on a computer's page ------------------------------------------------------------------------------ */

// A field's value starts as its `value` attribute, as a browser's does.
Object.defineProperty(NodeStub.prototype, 'value', { configurable: true,
    get() { return this.typed ?? this.attrs.value ?? ''; }, set(text) { this.typed = String(text); } });
const settle = async (rounds = 16) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const KEY = 'OUROBOROS_ENGINE_CONNECTIONS';
const TRUST = 'OUROBOROS_ENGINE_TRUST';
const PERIODS = 'OUROBOROS_ENGINE_SILENT_PERIODS';
const WHO = 'SHA256:fixture-host-key/1000';  // the SSH principal a check's own session reached
const PAGE = 'engines/vps';
const SERVICE_REFUSAL = "The engine 'vps' is not trusted now, so its silent period was not saved. Reload Settings, check the engine and trust it first.";
const CHECKED = { name: 'vps', ok: true, engine_version: '6.3.0', deadline: true, store: 'f11dacf1-5052', harnesses: ['codex'], model_sources: ['codex'] };
const RENEWAL = 'If only this page loses its connection, MacBook Pro may still renew permission.';
const price = () => `${silentPriceWords('build-box')} ${RENEWAL}`;

/** The settings server with one computer and the endpoint of its silent interval. `revision` stands for every setting at
 *  once: a token is `<key>-<revision>`, and a write whose tokens are older is refused as another device's change.
 *  `state.silent` is how the endpoint answers: `ok`; `lost` (it saves, its answer never comes); `lost-unsaved` (nothing
 *  arrives); `timeout` (it saves, an intermediary replies 408); `save-timeout` (503 while the writer can still save via
 *  `state.land()`); `service` (a different 409); `busy` (a refused 503); `hold` (released via `state.release()` or lost).
 *  `holdRead` holds a settings read; `holdReads` assigns successive GETs to explicit handles for out-of-order replies.
 *  No host is contacted; every request is recorded. */
function server(t, { trusted = true, periods = { vps: 900 }, env = setup(t) } = {}) {
    forgetSettingRows();
    const state = { calls: [], revision: 1, periods: { ...periods }, trusted, silent: 'ok', unreadable: 0, holdCheck: false,
        label: 'build-box', sshHost: 'fixture@a.invalid', engineHome: '', store: CHECKED.store, principal: WHO, enabled: true, removed: false, tokens: {} };
    const documentNow = () => ({
        OUROBOROS_MODEL: 'claudexor@vps::codex=gpt-6', OUROBOROS_CONNECTIONS: [],
        [KEY]: state.removed ? [] : [{ name: 'vps', label: state.label, ssh_host: state.sshHost,
            engine_home: state.engineHome, trusted: state.trusted, enabled: state.enabled }],
        [TRUST]: state.trusted && !state.removed ? JSON.stringify({ vps: { store: state.store, principal: state.principal } }) : '{}',
        [PERIODS]: JSON.stringify(state.periods),
        _meta: { connections: [], effects: { [KEY]: 'next_call', [TRUST]: 'next_call' }, engine_silent_periods: { ...state.periods },
            tokens: { [KEY]: `engines-${state.revision}`, [TRUST]: `trust-${state.revision}`, [PERIODS]: `periods-${state.revision}`,
                OUROBOROS_CONNECTIONS: 'list-1', ...state.tokens },
            setup_contract: { modelSlots: [{ slot: 'main', settingKey: 'OUROBOROS_MODEL', label: 'Main Model' }] } },
    });
    const refuse = (status, code, error) => response({ error, saved: false, code }, status);
    function apply(body) {
        if (state.removed) return refuse(404, 'engine_connection_unknown', 'This computer is no longer saved.');
        const wanted = body?.if_unchanged || {};
        const stale = [[KEY, 'engines'], [TRUST, 'trust'], [PERIODS, 'periods']].some(([key, word]) => wanted[key] !== `${word}-${state.revision}`);
        if (stale) return refuse(409, 'settings_changed_elsewhere', 'Changed on another device. Reload the current value before saving.');
        state.periods = { ...state.periods, vps: body.period_sec };
        state.revision += 1;
        if (state.silent === 'lost') throw new TypeError('Failed to fetch');
        if (state.silent === 'timeout') return response({ error: 'Request timeout' }, 408);
        return response({ period_sec: body.period_sec });
    }
    function silentPeriod(body) {
        if (state.silent === 'lost-unsaved') throw new TypeError('Failed to fetch');
        if (state.silent === 'service') return refuse(409, 'settings_precondition_failed', SERVICE_REFUSAL);
        if (state.silent === 'busy') return refuse(503, 'settings_busy', 'Settings are busy; nothing was saved. Try again.');
        if (state.silent === 'save-timeout') {
            state.land = () => apply(body);
            return response({ error: 'The settings save is still running in the server.', code: 'settings_save_timeout', saved: null }, 503);
        }
        if (state.silent === 'hold') {
            return new Promise((resolve, reject) => {
                state.release = () => resolve(apply(body));
                state.drop = () => reject(new TypeError('Failed to fetch'));
            });
        }
        return apply(body);
    }
    const fixtureFetch = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        const path = String(url).split('?')[0];
        const method = init.method || 'GET';
        const body = init.body ? JSON.parse(init.body) : null;
        state.calls.push({ method, path, body });
        if (path === '/api/settings' && method === 'GET') {
            if (state.unreadable > 0) { state.unreadable -= 1; return response({ error: 'settings unreadable' }, 500); }
            const snapshot = documentNow();
            const held = state.holdReads?.shift();
            if (held) return new Promise((resolve) => { held.release = () => resolve(response(snapshot)); });
            if (state.holdRead) return new Promise((resolve) => { state.releaseRead = () => resolve(response(snapshot)); });
            return response(snapshot);
        }
        if (path === '/api/extensions') return response({ skills: [], live: { settings_sections: [] } });
        if (path === '/api/engine-connections/ssh-hosts') return response({ hosts: [] });
        if (path === '/api/engine-connections') {
            return response({ connections: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 0 } }], sessions: [], panic: [] });
        }
        if (path === '/api/engine-connections/vps/catalog') return response({ state: 'offline', name: 'vps' });
        if (path === '/api/engine-connections/vps/check') {
            return state.holdCheck ? new Promise((resolve) => { state.releaseCheck = () => resolve(response(CHECKED)); }) : response(CHECKED);
        }
        if (path === '/api/engine-connections/vps/silent-period' && method === 'POST') return silentPeriod(body);
        return fixtureFetch(url, init);  // the Settings shell fixture supplies its own passive routes
    };
    env.document.createElement = (tag) => new Stub(tag);
    const container = new Stub('div');
    env.document.body.appendChild(container);
    const ctx = { readSettings, openSettings: () => true, ask: async () => true };
    const find = (selector) => container.querySelector(selector);
    const radios = () => container.querySelectorAll('[data-silent-period]');
    const secOf = (button) => Number(button.dataset.silentPeriod);
    // The page is shown again (a return, a reconnect): the settings are read, and the strip follows that read.
    const shown = async () => { globalThis.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: PAGE } }); await settle(); };
    return {
        state, container, find, shown,
        mount: async () => {
            const handle = await settingsPageFor(PAGE).mount(container, { path: PAGE, row: '', ctx });
            await handle.ready;
            await shown();
            return handle;
        },
        reads: () => state.calls.filter((call) => call.method === 'GET' && call.path === '/api/settings').length,
        writes: () => state.calls.filter((call) => call.path === '/api/engine-connections/vps/silent-period').map((call) => call.body),
        // Settings writes: the page's no-save media previews (ouroboros/remote_recipients.py) write nothing.
        formPosts: () => state.calls.filter((call) => call.method === 'POST' && call.path === '/api/settings'
            && !call.body?.recipient_confirmation?.preview).length,
        radios, selected: () => radios().filter((button) => button.getAttribute('aria-checked') === 'true').map(secOf),
        enabled: () => radios().filter((button) => !button.disabled).map(secOf),
        press: async (sec) => { await container.fire('click', { target: find(`[data-silent-period="${sec}"]`) }); await settle(); },
        result: () => find('[data-silent-result]'), meta: () => find('[data-silent-meta]').textContent,
    };
}

async function editLabel(world) {
    const field = world.find('[data-engine-field="label"]');
    field.focus();
    field.value = 'My unsaved name';
    await world.container.fire('input', { target: field });
    return field;
}

test('a computer\'s page offers four intervals in a radio group; only the saved one is selected, and the price is said first', async (t) => {
    const world = server(t);
    const page = await world.mount();
    assert.deepEqual(world.radios().map((button) => button.textContent), ['15 min (default)', '1 h', '2 h', '4 h']);
    assert.deepEqual(world.radios().map((button) => button.getAttribute('role')), ['radio', 'radio', 'radio', 'radio']);
    const group = world.find('[data-silent-group]');
    const title = world.find('[data-silent-title]');
    assert.equal(group.getAttribute('role'), 'radiogroup');
    assert.equal(group.getAttribute('aria-labelledby'), title.getAttribute('id'));
    assert.equal(group.getAttribute('aria-describedby'), world.find('[data-silent-meta]').getAttribute('id'));
    assert.equal(title.textContent, 'If MacBook Pro goes silent');
    assert.ok(title.hasAttribute('data-i18n-fmt') && world.find('[data-silent-meta]').hasAttribute('data-i18n-fmt'),
        'composed with the computers\' names, so said by fmt and left to it');
    assert.deepEqual(world.selected(), [900]);
    assert.deepEqual(world.enabled(), [900, 3600, 7200, 14_400]);
    assert.equal(world.meta(), price(), 'what a long interval costs, and from when it counts, is said before anything is chosen');
    assert.equal(world.result().textContent, '');
    page.unmount();
});

test('before a computer is trusted nothing is offered or sent, and the page says why', async (t) => {
    const world = server(t, { trusted: false, periods: {} });
    const page = await world.mount();
    assert.deepEqual(world.selected(), [], 'no interval is saved for a computer that takes no session');
    assert.deepEqual(world.enabled(), []);
    assert.equal(world.meta(), 'Choose it once build-box is trusted. Until then no session starts there.');
    await world.press(3600);
    assert.deepEqual(world.writes(), [], 'a press that reached a resting capsule sends nothing');
    page.unmount();
});

test('a connection trusted only at launch offers no interval write; the strip explains the saved Settings prerequisite', async (t) => {
    // The effective row is trusted, but the server offers no entry in the saved-settings projection.
    const world = server(t, { periods: {} });
    const page = await world.mount();
    assert.deepEqual(world.enabled(), []);
    assert.deepEqual(world.selected(), []);
    assert.match(world.meta(), /requires trust saved in Settings/);
    await world.press(3600);
    assert.deepEqual(world.writes(), []);
    page.unmount();
});

test('a press writes once, at once and with the tokens of the read on screen; the strip then shows what the next read says', async (t) => {
    const world = server(t);
    const page = await world.mount();
    const baseline = world.reads();
    await world.press(7200);
    assert.deepEqual(world.writes(), [{ period_sec: 7200, if_unchanged: {
        OUROBOROS_ENGINE_CONNECTIONS: 'engines-1', OUROBOROS_ENGINE_TRUST: 'trust-1', OUROBOROS_ENGINE_SILENT_PERIODS: 'periods-1' } }]);
    assert.equal(world.reads() - baseline, 1, 'exactly one read follows it, and nothing is read twice');
    assert.equal(world.formPosts(), 0, 'it has its own endpoint: no Save, no form write');
    assert.deepEqual(world.selected(), [7200]);
    assert.deepEqual(world.enabled(), [900, 3600, 7200, 14_400]);
    assert.equal(world.result().textContent, '', 'the strip is its own confirmation: no success line');
    assert.equal(world.find('[data-silent-undo]'), null, 'and no Undo: the endpoint answers no receipt to undo against');
    await world.press(7200);
    assert.equal(world.writes().length, 1, 'the value already saved is not written again');
    await world.press(3600);
    assert.deepEqual(world.writes()[1], { period_sec: 3600, if_unchanged: {
        OUROBOROS_ENGINE_CONNECTIONS: 'engines-2', OUROBOROS_ENGINE_TRUST: 'trust-2', OUROBOROS_ENGINE_SILENT_PERIODS: 'periods-2' } },
    'the next press carries the tokens of the read that confirmed the last one');
    assert.deepEqual(world.selected(), [3600]);
    page.unmount();
});

test('Check, Save and a second press wait through the interval POST and reread, with focus and the draft intact', async (t) => {
    const world = server(t);
    const page = await world.mount();
    world.state.silent = 'hold';
    const radio = world.find('[data-silent-period="3600"]');
    const check = world.find('[data-engine-check]');
    const save = world.find('[data-editor-save]');
    const baseline = world.reads();
    radio.focus();
    await world.container.fire('click', { target: radio });
    await settle();
    assert.equal(world.result().textContent, 'Saving…');
    assert.equal(world.find('[data-silent-group]').getAttribute('aria-busy'), 'true');
    assert.equal(radio.getAttribute('aria-busy'), 'true');
    assert.equal(radio.getAttribute('aria-disabled'), 'true');
    assert.equal(radio.disabled, false, 'the pending radio stays focusable');
    assert.deepEqual(world.selected(), [900], 'the choice shown is the one saved, never the one pressed');
    const competingPresses = async (reads) => {
        assert.equal(check.disabled, true);
        assert.equal(save.disabled, true);
        // Explicit dispatch also exercises the event guard, not just the browser's disabled-control behavior.
        await world.container.fire('click', { target: check });
        await world.container.fire('click', { target: save });
        await world.press(7200);
        await world.shown();
        assert.equal(world.reads(), reads, 'no Save or page refresh reads begin');
        assert.equal(world.formPosts(), 0);
        assert.ok(!world.state.calls.some(({ path }) => path.endsWith('/check')));
        assert.equal(world.writes().length, 1);
    };
    await competingPresses(baseline);
    world.state.holdRead = true;
    world.state.release();
    await settle();
    await competingPresses(baseline + 1);
    assert.deepEqual(world.selected(), [900]);
    assert.equal(world.result().textContent, 'Saving…');
    assert.equal(globalThis.document.activeElement, radio);
    const field = world.find('[data-engine-field="label"]');
    assert.equal(field.disabled, false);
    field.focus();
    field.value = 'Unsaved name';
    await world.container.fire('input', { target: field });
    world.state.holdRead = false;
    world.state.releaseRead();
    await settle();
    assert.deepEqual(world.selected(), [3600]);
    assert.equal(world.result().textContent, '');
    assert.equal(world.find('[data-silent-group]').getAttribute('aria-busy'), null);
    assert.equal(world.find('[data-silent-period="3600"]'), radio);
    assert.equal(world.find('[data-engine-field="label"]'), field);
    assert.equal(globalThis.document.activeElement, field);
    assert.equal(field.value, 'Unsaved name');
    assert.equal(save.disabled, false);
    assert.equal(check.disabled, true, 'Check still requires saving the draft');
    assert.equal(page.unsaved(), true);
    page.unmount();
});

test('only a stale token is "another device"; a service that could not take the write says its own sentence', async (t) => {
    const world = server(t);
    const page = await world.mount();
    world.state.revision += 1;  // another device saved something since this page read the settings
    await world.press(3600);
    assert.equal(world.result().textContent, 'Changed on another device. This is the current value.');
    assert.equal(world.result().dataset.tone, 'warn');
    assert.deepEqual(world.selected(), [900], 'the strip shows the read, never the press');
    assert.deepEqual(world.enabled(), [900, 3600, 7200, 14_400]);
    await world.shown();  // a newer read says what holds: the line that spoke on the older one has nothing left to add
    assert.equal(world.result().textContent, '');

    world.state.silent = 'service';
    await world.press(3600);
    assert.equal(world.result().children[0].textContent, SERVICE_REFUSAL, 'the server\'s own sentence, as its answer wrote it');
    assert.equal(world.result().dataset.tone, 'danger');
    assert.doesNotMatch(world.result().textContent.replace('Details', ''), /another device/);
    assert.deepEqual(world.selected(), [900]);

    world.state.silent = 'busy';
    await world.press(3600);
    assert.equal(world.result().children[0].textContent, 'Settings are busy; nothing was saved. Try again.');
    assert.equal(world.result().dataset.tone, 'danger');
    assert.equal(world.writes().length, 3, 'each press was sent once and never retried');
    assert.equal(world.writes()[1].if_unchanged.OUROBOROS_ENGINE_SILENT_PERIODS, 'periods-2', 'the tokens come from the last read on screen');
    page.unmount();
});

test('an answer that never came: the next read says whether it landed; a read that fails leaves no choice standing', async (t) => {
    const world = server(t);
    const page = await world.mount();
    world.state.silent = 'lost';  // it saved, and the answer never came
    await world.press(3600);
    assert.deepEqual(world.selected(), [3600], 'the read confirms it');
    assert.equal(world.result().textContent, '', 'and nothing more needs saying');

    world.state.silent = 'lost-unsaved';
    await world.press(7200);
    assert.deepEqual(world.selected(), [3600], 'nothing landed: the strip shows what is saved');
    assert.equal(world.result().textContent, 'Not confirmed: no clear answer came. The strip shows what is saved.');
    assert.equal(world.result().dataset.tone, 'warn');

    world.state.silent = 'lost';
    world.state.unreadable = 1;  // the answer is lost and so is the read that would say what holds
    await world.press(14_400);
    assert.deepEqual(world.selected(), [], 'no choice is asserted that nothing confirmed');
    assert.deepEqual(world.enabled(), [], 'and nothing can be pressed before a read says what holds');
    assert.equal(world.meta(), 'Not offered: the saved interval could not be read. Reopen this page to try again.');
    assert.equal(world.result().textContent, 'Not confirmed: no clear answer came. Settings could not be read again; reopen this page.');
    assert.equal(world.result().dataset.tone, 'warn');
    assert.equal(world.writes().length, 3);
    await world.shown();  // reopened: a read that worked says what holds
    assert.deepEqual(world.selected(), [14_400]);
    assert.deepEqual(world.enabled(), [900, 3600, 7200, 14_400]);
    assert.equal(world.meta(), price());
    assert.equal(world.result().textContent, '');
    page.unmount();
});

test('HTTP 408 is an unknown interval write and only a successful reread confirms the choice', async (t) => {
    const world = server(t);
    const page = await world.mount();
    world.state.silent = 'timeout';
    world.state.unreadable = 1;
    await world.press(3600);
    assert.deepEqual(world.selected(), []);
    assert.deepEqual(world.enabled(), []);
    assert.equal(world.result().textContent, 'Not confirmed: no clear answer came. Settings could not be read again; reopen this page.');
    assert.equal(world.result().dataset.tone, 'warn');
    await world.shown();
    assert.deepEqual(world.selected(), [3600]);
    assert.equal(world.result().textContent, '');
    await world.press(7200);
    assert.deepEqual(world.selected(), [7200]);
    assert.equal(world.result().textContent, '', 'a successful reread settles the timeout without calling it a refusal');
    assert.deepEqual(world.writes().map((body) => body.period_sec), [3600, 7200], 'neither timed-out POST is retried');
    page.unmount();
});

test('a Settings save timeout can land after a successful reread of the old interval and warns without resending', async (t) => {
    const world = server(t);
    let page = await world.mount();
    const baseline = world.reads();
    world.state.silent = 'save-timeout';
    await world.press(14_400);
    assert.equal(world.reads(), baseline + 1);
    assert.deepEqual(world.selected(), [900], 'the reread is a snapshot, not proof the writer finished');
    assert.equal(world.result().dataset.tone, 'warn');
    const warning = world.result().textContent;
    assert.match(warning, /may still take effect after a read.*Reopen this page to check the interval before relying on it/);

    await world.shown();
    assert.equal(world.reads(), baseline + 2, 'one ordinary shown read');
    assert.deepEqual(world.selected(), [900]);
    assert.equal(world.result().textContent, warning, 'a second old-value read with the same tokens does not settle the save');
    page.unmount();
    page = await world.mount();
    assert.equal(world.reads(), baseline + 4, 'mount and its shown event read as usual, with no extra readback');
    assert.deepEqual(world.selected(), [900]);
    assert.equal(world.result().dataset.tone, 'warn');
    assert.equal(world.result().textContent, warning, 'returning to this subject still warns while the write can land');

    world.state.land();
    assert.deepEqual(world.selected(), [900], 'the later commit did not send a new reply');
    await world.shown();
    assert.deepEqual(world.selected(), [14_400]);
    assert.equal(world.result().textContent, '');
    assert.equal(world.reads(), baseline + 5);
    assert.deepEqual(world.writes().map(({ period_sec }) => period_sec), [14_400]);
    page.unmount();
});

test('later refused interval presses leave the timed-out save visible through old reads and Back until it lands', async (t) => {
    const world = server(t);
    let page = await world.mount();
    const baseline = world.reads();
    world.state.silent = 'save-timeout';
    await world.press(14_400);
    const warning = world.result().textContent;
    assert.match(warning, /timed out.*may still take effect/);
    assert.deepEqual(world.selected(), [900]);

    const later = [3600, 7200, 3600];
    world.state.silent = 'busy';
    for (const sec of later) {
        assert.deepEqual(world.enabled(), SILENT_PERIODS, 'an uncertain old save does not block a new explicit choice');
        await world.press(sec);
        assert.equal(world.result().children[0].textContent, 'Settings are busy; nothing was saved. Try again.');
        assert.match(world.result().textContent, /4 h save timed out and may still take effect/,
            'the refusal applies only to this press; the 4 h save is still unresolved');
        assert.deepEqual(world.selected(), [900]);
    }
    await world.shown();
    await world.shown();
    assert.equal(world.result().textContent, warning, 'same-token rereads clear the recent refusal, not the earlier warning');
    page.unmount();
    page = await world.mount();
    assert.equal(world.result().textContent, warning);
    assert.deepEqual(world.selected(), [900]);

    world.state.land();
    await world.shown();
    assert.deepEqual(world.selected(), [14_400]);
    assert.equal(world.result().textContent, '', 'the later confirmed value retires the warning');
    assert.equal(world.reads() - baseline, 6 + later.length, 'one read per press, two shown reads, the remount and one final read');
    assert.deepEqual(world.writes(), [14_400, ...later].map((sec) => ({ period_sec: sec, if_unchanged: {
        [KEY]: 'engines-1', [TRUST]: 'trust-1', [PERIODS]: 'periods-1',
    } })), 'each gesture sends its own POST just once, including all three tokens');
    assert.equal(world.formPosts(), 0);
    page.unmount();
});

test('a changed token or replacement ends the previous subject’s timed-out interval warning without a new save', async (t) => {
    for (const change of [{ revision: 2 }, { sshHost: 'fixture@b.invalid', store: 'new-store' }]) {
        await t.test(Object.keys(change).join(', '), async (t) => {
            const world = server(t);
            const page = await world.mount();
            world.state.silent = 'save-timeout';
            await world.press(14_400);
            assert.equal(world.result().dataset.tone, 'warn');

            const previous = Object.fromEntries(Object.keys(change).map((key) => [key, world.state[key]]));
            Object.assign(world.state, change);
            await world.shown();
            assert.deepEqual(world.selected(), [900], 'the new read still shows 15 min');
            assert.equal(world.result().textContent, '', 'the previous press no longer governs this view');

            Object.assign(world.state, previous);
            await world.shown();
            assert.equal(world.result().textContent, '', 'a returned value cannot bring back a retired warning');
            assert.deepEqual(world.writes().map(({ period_sec }) => period_sec), [14_400]);
            page.unmount();
        });
    }
});

test('every refusal whose read fails leaves the strip resting with no choice; only a 200 for the very value vouches for it', async (t) => {
    const world = server(t);
    const page = await world.mount();
    world.state.silent = 'service';
    world.state.unreadable = 1;
    await world.press(3600);
    assert.equal(world.result().children[0].textContent, SERVICE_REFUSAL);
    assert.deepEqual(world.selected(), [], 'a refusal says nothing about what the older read showed');
    assert.deepEqual(world.enabled(), []);
    await world.shown();
    assert.deepEqual(world.selected(), [900]);
    assert.equal(world.result().textContent, '');

    world.state.silent = 'ok';
    world.state.unreadable = 1;
    await world.press(7200);
    assert.deepEqual(world.selected(), [7200], 'its own 200 vouches for it');
    assert.deepEqual(world.enabled(), [], 'and the strip rests until a read says what holds');
    assert.equal(world.result().textContent, 'Saved, but Settings could not be read again. Reopen this page to change it.');
    assert.equal(world.result().dataset.tone, 'warn');
    await world.press(14_400);
    assert.equal(world.writes().length, 2, 'a resting capsule sends nothing');
    await world.shown();
    assert.deepEqual(world.selected(), [7200]);
    assert.deepEqual(world.enabled(), [900, 3600, 7200, 14_400]);
    assert.equal(world.result().textContent, '');
    page.unmount();
});

test('the strip rests while the page\'s own Check is out, and takes no press then', async (t) => {
    const world = server(t);
    const page = await world.mount();
    world.state.holdCheck = true;
    await world.container.fire('click', { target: world.find('[data-engine-check]') });
    await settle();
    assert.deepEqual(world.enabled(), [], 'a Check or Save of the page rests it');
    await world.press(3600);
    assert.deepEqual(world.writes(), []);
    world.state.releaseCheck();
    await settle();
    assert.deepEqual(world.enabled(), [900, 3600, 7200, 14_400]);
    assert.deepEqual(world.selected(), [900]);
    page.unmount();
});

test('a stale interval press with a draft never reuses the new tokens for another destination or trust', async (t) => {
    for (const change of [{ sshHost: 'fixture@b.invalid', store: 'new-store', principal: 'fixture-new-principal' },
        { engineHome: '/srv/other' }, { store: 'new-store' }, { principal: 'fixture-new-principal' }, { trusted: false, periods: {} }]) {
        await t.test(Object.keys(change).join(', '), async (t) => {
            const world = server(t);
            const page = await world.mount();
            const field = await editLabel(world);
            Object.assign(world.state, change, { revision: 2 });
            assert.match(world.find('[data-engine-lead-text]').textContent, /fixture@a\.invalid/);
            await world.press(3600);
            const lead = world.find('[data-engine-lead-text]').textContent;
            assert.match(lead, /saved connection or its trust changed/);
            assert.ok(lead.includes(change.sshHost || 'fixture@a.invalid'));
            assert.ok(lead.includes(change.engineHome || '~/.claudexor/v3'));
            assert.equal(world.find('[data-computer-use]').hidden, true);
            assert.deepEqual(world.enabled(), []);
            assert.deepEqual(world.selected(), []);
            assert.equal(world.find('[data-silent-group]').getAttribute('aria-busy'), null);
            assert.equal(world.find('[data-engine-field="label"]'), field);
            assert.equal(globalThis.document.activeElement, field);
            assert.equal(field.value, 'My unsaved name');
            assert.equal(page.unsaved(), true);
            assert.equal(world.find('[data-editor-save]').disabled, true);
            await world.press(7200);
            assert.equal(world.writes().length, 1);
            assert.equal(world.writes()[0].if_unchanged[KEY], 'engines-1');
            assert.equal(world.state.periods.vps, change.trusted === false ? undefined : 900);
            page.unmount();
        });
    }
});

test('a successful press stays attributed to the old connection if the reread shows a replacement with the same interval', async (t) => {
    const world = server(t);
    const page = await world.mount();
    const oldButton = world.find('[data-silent-period="7200"]');
    world.state.silent = 'hold';
    await world.press(3600);
    world.state.release();  // the old recipient saved 1 h
    Object.assign(world.state, { silent: 'ok', sshHost: 'fixture@b.invalid', store: 'new-store', revision: 3 });
    await settle();
    assert.equal(world.find('[data-engine-field="ssh_host"]').value, 'fixture@b.invalid');
    assert.match(world.find('[data-engine-lead-text]').textContent, /fixture@b\.invalid/);
    assert.deepEqual(world.selected(), [3600]);
    assert.match(world.result().textContent, /^Saved for the previous connection\./);
    await world.container.fire('click', { target: oldButton });
    await settle();
    assert.equal(world.writes().length, 1, 'the old gesture cannot use replacement tokens');
    await world.press(7200);
    assert.equal(world.writes().length, 2);
    assert.equal(world.writes()[1].if_unchanged[KEY], 'engines-3');
    page.unmount();
});

test('a passive reread and an interval reread both protect a draft, and disablement repaints the switch in place', async (t) => {
    const world = server(t);
    const page = await world.mount();
    const field = await editLabel(world);
    const accepts = world.find('[data-engine-accepts]');
    Object.assign(world.state, { enabled: false, revision: 2 });
    await world.press(3600);
    assert.equal(world.find('[data-engine-accepts]'), accepts);
    assert.equal(accepts.checked, false);
    assert.equal(accepts.getAttribute('aria-checked'), 'false');
    assert.deepEqual(world.enabled(), SILENT_PERIODS, 'Off does not revoke trust or prevent choosing the next-session default');
    assert.equal(field.value, 'My unsaved name');
    assert.equal(globalThis.document.activeElement, field);
    Object.assign(world.state, { sshHost: 'fixture@b.invalid', store: 'new-store', revision: 3 });
    await world.shown();
    assert.deepEqual(world.enabled(), []);
    assert.equal(world.find('[data-engine-field="label"]'), field);
    await world.press(7200);
    assert.equal(world.writes().length, 1);
    const discard = world.find('[data-editor-discard]');
    assert.equal(discard.hidden, false);
    world.state.unreadable = 1;
    await world.container.fire('click', { target: discard });
    await settle();
    assert.match(world.find('[data-editor-result]').textContent, /Could not read the saved connection/);
    assert.equal(world.find('[data-engine-field="label"]'), field);
    assert.equal(field.value, 'My unsaved name');
    assert.deepEqual(world.enabled(), []);
    await world.container.fire('click', { target: discard });
    await settle();
    assert.equal(page.unsaved(), false);
    assert.equal(world.find('[data-engine-field="ssh_host"]').value, 'fixture@b.invalid');
    assert.equal(globalThis.document.activeElement, world.find('[data-engine-lead]'));
    assert.equal(world.find('[data-editor-discard]').hidden, true);
    assert.deepEqual(world.enabled(), SILENT_PERIODS);
    assert.equal(world.writes().length, 1, 'Discard only reads Settings');
    page.unmount();
});

test('a failed read after removal releases Saving; a later read keeps a draft without leaving live actions', async (t) => {
    const world = server(t);
    const page = await world.mount();
    const field = await editLabel(world);
    Object.assign(world.state, { removed: true, trusted: false, periods: {}, revision: 2, unreadable: 1 });
    await world.press(3600);
    assert.doesNotMatch(world.result().textContent, /Saving/);
    assert.equal(world.find('[data-silent-group]').getAttribute('aria-busy'), null);
    assert.deepEqual(world.enabled(), []);
    await world.shown();
    assert.equal(world.find('[data-engine-lead-text]').textContent, 'This computer is no longer saved.');
    assert.equal(world.find('[data-computer-use]').hidden, true);
    assert.equal(world.find('[data-engine-field="label"]'), field);
    assert.equal(world.find('[data-editor-save]').disabled, true);
    assert.match(world.find('[data-editor-result]').textContent, /unsaved edits/);
    await world.press(7200);
    assert.equal(world.writes().length, 1);
    page.unmount();
});

test('a missing, empty or non-string token cannot arm the mounted strip, for any of its three keys', async (t) => {
    const world = server(t);
    const page = await world.mount();
    for (const key of [KEY, TRUST, PERIODS]) for (const value of [undefined, '', 42, false, {}]) {
        world.state.tokens = { [key]: value };
        await world.shown();
        assert.deepEqual(world.selected(), [900]);
        assert.deepEqual(world.enabled(), [], `${key}: ${JSON.stringify(value)}`);
        await world.press(3600);
    }
    assert.deepEqual(world.writes(), []);
    world.state.tokens = {};
    await world.shown();
    assert.deepEqual(world.enabled(), SILENT_PERIODS);
    page.unmount();
});

test('throws in the mounted paint, before POST or during the reread, release the writer', async (t) => {
    const world = server(t);
    const page = await world.mount();
    const group = world.find('[data-silent-group]');
    const findAll = group.querySelectorAll.bind(group);
    for (const duringRead of [false, true]) {
        let failed = false;
        group.querySelectorAll = (selector) => {
            if (!failed && selector === '[data-silent-period]' && (!duringRead || world.state.revision === 2)) {
                failed = true;
                throw new Error('synthetic paint interruption');
            }
            return findAll(selector);
        };
        await world.press(3600);
        assert.equal(failed, true);
        assert.equal(world.writes().length, duringRead ? 1 : 0);
        assert.notEqual(world.result().textContent, 'Saving…');
        assert.equal(group.getAttribute('aria-busy'), null);
        assert.deepEqual(world.enabled(), []);
        await world.shown();
        assert.deepEqual(world.enabled(), SILENT_PERIODS, 'a new read can proceed after the throw');
    }
    page.unmount();
});

/* ---- Back and open again while a press is out (the shared writer keeps it by the saved subject) ----------------- */

/** A press of `sec` held at the server, and the page that pressed it left (Back) before its answer. */
async function pressAndLeave(world, sec) {
    const first = await world.mount();
    world.state.silent = 'hold';
    await world.press(sec);
    assert.equal(world.result().textContent, 'Saving…');
    first.unmount();
}

test('a page opened again before the interval answer holds still, then shows what was saved and takes the next press', async (t) => {
    const world = server(t);
    await pressAndLeave(world, 14_400);
    const baseline = world.reads();
    const page = await world.mount();
    assert.equal(world.reads() - baseline, 1, 'it reads the settings once, then waits for the answer');
    assert.deepEqual(world.selected(), [900], 'that read came before the answer');
    assert.equal(world.find('[data-silent-period="14400"]').getAttribute('aria-busy'), 'true');
    assert.deepEqual(world.radios().map((button) => button.getAttribute('aria-disabled')), ['true', 'true', 'true', 'true']);
    assert.equal(world.find('[data-silent-group]').getAttribute('aria-busy'), 'true');
    assert.equal(world.result().textContent, 'Saving…');
    assert.equal(world.find('[data-engine-check]').disabled, true, 'the page rests its own actions meanwhile');
    await world.press(900);
    await world.shown();
    assert.equal(world.writes().length, 1, 'nothing is sent while the first press is out');
    world.state.silent = 'ok';
    world.state.release();
    await settle();
    assert.equal(world.reads() - baseline, 2, 'the answer brings one more read');
    assert.deepEqual(world.selected(), [14_400]);
    assert.deepEqual(world.enabled(), SILENT_PERIODS);
    assert.equal(world.result().textContent, '', 'the read confirms it: nothing more to say');
    assert.equal(world.find('[data-engine-check]').disabled, false);
    await world.press(900);
    assert.deepEqual(world.writes().map((body) => body.period_sec), [14_400, 900], 'a press back to 15 min is sent');
    assert.equal(world.writes()[1].if_unchanged[PERIODS], 'periods-2', 'with the tokens of the read that showed 4 h');
    assert.deepEqual(world.selected(), [900]);
    page.unmount();
});

test('a page whose first read left before the interval answer and landed after it reads again instead of keeping 15 min', async (t) => {
    const world = server(t);
    await pressAndLeave(world, 14_400);
    world.state.holdRead = true;
    const opening = world.mount();  // its read leaves before the answer…
    await settle();
    world.state.silent = 'ok';
    world.state.release();  // …the write lands and is answered…
    await settle();
    world.state.holdRead = false;
    world.state.releaseRead();  // …and the read that saw 15 min lands after it
    const page = await opening;
    await settle();
    assert.deepEqual(world.selected(), [14_400]);
    assert.deepEqual(world.enabled(), SILENT_PERIODS);
    assert.equal(world.result().textContent, '');
    await world.press(900);
    assert.deepEqual(world.writes().map((body) => body.period_sec), [14_400, 900]);
    assert.deepEqual(world.selected(), [900]);
    page.unmount();
});

test('Settings Back disposes an engine page drawn by the shown read while its initial read is still pending', async (t) => {
    const { env, state, layers, showPage } = settingsWorld(t);
    const world = server(t, { env });
    const shell = initSettings({ state, layers, showPage });
    shell.page.querySelector('[data-settings-home]').getClientRects = () => [];  // the rail is off screen in this test
    await shell.open('engines');
    await settle();
    // The DOM fixture does not reflect writes to dataset back into attributes, unlike a browser.
    const bodyOf = (path) => shell.page.querySelectorAll('.settings-page').find((level) => level.dataset.settingsPage === path)
        ?.querySelector('.settings-page-body');
    const enter = async () => {
        const list = bodyOf('engines');
        const door = list?.querySelector('[data-entry-open]');
        assert.ok(door, 'the Settings shell drew the saved engine in its list');
        await list.fire('click', { target: door });
        await settle();
    };
    const selected = () => bodyOf(PAGE)?.querySelector('[data-silent-period][aria-checked="true"]')?.dataset.silentPeriod;
    const outstanding = {};
    world.state.holdReads = [outstanding];
    const start = world.reads();
    await enter();
    assert.equal(world.reads() - start, 2, 'mount and the shell\'s shown event read separately');
    assert.equal(selected(), '900', 'the second read has drawn while the first is held');

    world.state.silent = 'hold';
    const first = bodyOf(PAGE);
    await first.fire('click', { target: first.querySelector('[data-silent-period="14400"]') });
    await settle();
    assert.equal(first.querySelector('[data-silent-result]').textContent, 'Saving…');
    await shell.page.querySelector('[data-shell-back]').fire('click');
    await settle();
    assert.equal(state.settingsPath, 'engines');
    assert.equal(bodyOf(PAGE), undefined);

    const opening = {}, shown = {};
    world.state.holdReads = [opening, shown];
    await enter();
    assert.notEqual(bodyOf(PAGE), first);
    assert.equal(selected(), undefined, 'both reads of the reopened page are still out');
    const beforeAnswer = world.reads();
    world.state.silent = 'ok';
    world.state.release();
    world.state.label = 'Updated engine';
    await settle();
    const detachedReads = world.reads() - beforeAnswer;
    shown.release();  // the reopened page gets the 15-minute snapshot taken before the answer
    await settle();
    assert.equal(selected(), '14400', 'the live page still owes its own read of the successful save');
    assert.equal(detachedReads, 0, 'the detached page cannot consume the write while its mount read is held');
    const heading = shell.page.querySelector('[data-settings-lead-name]');
    assert.equal(heading.textContent, 'Updated engine');
    assert.ok(heading.hasAttribute('data-i18n-authored'), 'the later read names the mounted level literally');

    opening.release();
    outstanding.release();
    await settle();
    assert.equal(selected(), '14400', 'neither late initial answer disturbs the settled page');
    assert.equal(world.reads() - beforeAnswer, 1, 'exactly one reconciliation read and no poll or retry');
    assert.deepEqual(world.writes().map(({ period_sec }) => period_sec), [14_400]);
});

test('an answer that did not come while the page was away is said by the page opened again, from its own read', async (t) => {
    const world = server(t);
    await pressAndLeave(world, 3600);
    let page = await world.mount();
    world.state.silent = 'timeout';  // it saved; an intermediary answered 408
    world.state.release();
    await settle();
    assert.deepEqual(world.selected(), [3600]);
    assert.equal(world.result().textContent, '', 'the read confirms it');
    world.state.silent = 'hold';
    await world.press(7200);
    page.unmount();
    page = await world.mount();
    world.state.drop();  // nothing landed, and no answer came
    await settle();
    assert.deepEqual(world.selected(), [3600]);
    assert.equal(world.result().textContent, 'Not confirmed: no clear answer came. The strip shows what is saved.');
    assert.equal(world.result().dataset.tone, 'warn');
    assert.deepEqual(world.writes().map((body) => body.period_sec), [3600, 7200], 'neither press was sent again');
    page.unmount();
});

test('a press another device overtook while the page was away is said once, by the page opened again', async (t) => {
    const world = server(t);
    await pressAndLeave(world, 3600);
    const page = await world.mount();
    world.state.revision += 1;  // another device saved first: the held press carries older tokens
    world.state.release();
    await settle();
    assert.equal(world.result().textContent, 'Changed on another device. This is the current value.');
    assert.equal(world.result().dataset.tone, 'warn');
    assert.deepEqual(world.selected(), [900]);
    assert.deepEqual(world.enabled(), SILENT_PERIODS);
    page.unmount();
    const third = await world.mount();
    assert.equal(world.result().textContent, '', 'a page opened after that says nothing again');
    assert.deepEqual(world.enabled(), SILENT_PERIODS);
    assert.equal(world.writes().length, 1, 'the refused press is never sent again');
    third.unmount();
});

test('a press for a connection replaced while the page was away is said as the previous connection\'s', async (t) => {
    const world = server(t);
    await pressAndLeave(world, 3600);
    const page = await world.mount();
    world.state.release();  // the old recipient saved 1 h, then the connection was replaced
    Object.assign(world.state, { silent: 'ok', sshHost: 'fixture@b.invalid', store: 'new-store', revision: 3 });
    await settle();
    assert.match(world.result().textContent, /^Saved for the previous connection\. The saved connection or its trust changed\./);
    assert.equal(world.find('[data-engine-field="ssh_host"]').value, 'fixture@b.invalid');
    await world.press(7200);
    assert.equal(world.writes().length, 2);
    assert.equal(world.writes()[1].if_unchanged[KEY], 'engines-3', 'the next press carries the replacement\'s own tokens');
    page.unmount();
});
