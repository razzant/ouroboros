// ChatGPT's two ways to sign in: its ordinary page, which comes back to the computer where Ouroboros runs, and a one-time
// code. Which one a sign-in starts by, the press to the other, and what one that signed nobody in says. The engine is
// invented and follows the pinned engine's wire: `loginFlow` device_auth | browser_callback in the create, the disclosed
// flow chatgptDeviceCode | chatgpt in the snapshot, no disclosure once the job has ended. Local fakes, as each login
// suite keeps its own.

import assert from 'node:assert/strict';
import test from 'node:test';

import { LOGIN_CARD_COMPACT, createLoginCardController } from '../modules/harness_login_cards.js';

const json = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body });
const flush = async () => { for (let i = 0; i < 60; i += 1) await Promise.resolve(); };

const PAGE = { flow: 'chatgpt', verificationUrl: 'https://auth.example/authorize', userCode: '' };
const CODE = { flow: 'chatgptDeviceCode', verificationUrl: 'https://auth.example/device', userCode: 'WDJB-MJHT' };
const DISCLOSED = { browser_callback: PAGE, device_auth: CODE };
const WAITS = { state: 'waiting_for_input', phase: 'awaiting_user' };
const ended = (state, reason, message = '') => ({ job: { state, phase: 'completed', outcome: { reason }, message } });
/** Each job's first poll shows its link or code, the next one says how it ended. */
const shownThen = (end) => { const seen = new Set(); return (job) => (seen.has(job.id) ? end : void seen.add(job.id)); };
/** The two ends of a sign-in nobody finished, each in the pinned engine's own words: its advice about codes comes with every failed
 *  command, the ordinary page's too, and never with a time-out. */
const UNFINISHED = [
    ['failed', 'command_failed', 'Nobody signed in with this code.', 'codex login command failed. Last output: codex reported the device-code login did not succeed If the sign-in page'
        + ' rejected your one-time code, enable ChatGPT → Settings → Security → "Allow device code login" and retry.'],
    ['timed_out', 'timed_out', 'The code ran out. Try again gives a new one.', 'codex login timed_out.'],
];
const behindDetails = (host) => (host.innerHTML.match(/<details[^>]*data-login-engine-said>[\s\S]*?<p[^>]*>([\s\S]*?)<\/p><\/details>/)?.[1] || '')
    .replaceAll('&quot;', '"');

const OTHER = '[data-login-other-way]';
const RETRY = '[data-login-retry]';

function interactiveHost() {
    const listeners = new Map();
    return {
        innerHTML: '',
        contains: () => false,
        querySelectorAll: () => [],
        querySelector(selector) {
            if (!this.innerHTML.includes(selector.slice(1, -1))) return null;
            return { open: false, addEventListener: (type, press) => listeners.set(`${selector}:${type}`, press) };
        },
        press(selector) {
            assert.ok(this.innerHTML.includes(selector.slice(1, -1)), `${selector} is on the card: ${this.innerHTML}`);
            return listeners.get(`${selector}:click`)({ preventDefault() {} });
        },
    };
}

/** One card in one window. `app`: the desktop app's bridge is there; `framed`: on the window around this one, as in setup.
 *  `snapshot(job)` answers a poll (the asked way's disclosure by default), `cancel(job)` a DELETE. `bridge`: what the app puts on `win`. */
function signIn(t, { app = false, framed = false, mode, snapshot, cancel, create } = {}) {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const bridge = { pywebview: { api: { open_external_url: async () => ({ ok: true }) } } };
    const win = { ...(app && !framed ? bridge : {}), parent: framed ? { ...(app ? bridge : {}) } : null };
    const host = interactiveHost();
    const calls = [], jobs = new Map();
    const ctl = createLoginCardController({
        host, store: null, doc: { defaultView: win }, ...(mode ? { mode } : {}),
        fetchImpl: async (url, init = {}) => {
            const id = url.split('/')[4] || '', method = init.method || 'GET';
            if (method === 'POST') {
                const body = JSON.parse(init.body);
                calls.push(body);
                const job = { id: `job-${jobs.size + 1}`, flow: body.login_flow };
                jobs.set(job.id, job);
                return create?.(job, body) || json(200, { job_id: job.id, job: { state: 'waiting_for_input', phase: 'launching' } });
            }
            if (method === 'DELETE') {
                calls.push(`cancel ${id}`);
                return cancel?.(jobs.get(id)) || json(200, ended('cancelled', 'cancelled_by_user'));
            }
            return json(200, snapshot?.(jobs.get(id)) || { job: WAITS, deviceCode: DISCLOSED[jobs.get(id).flow] });
        },
    });
    t.after(() => { ctl.detach(); t.mock.timers.reset(); });
    const poll = async () => { t.mock.timers.tick(3000); await flush(); };
    return { ctl, host, calls, poll, win, bridge };
}

test('in the desktop app ChatGPT opens on its ordinary page and shows no code; a browser shows the code', async (t) => {
    for (const framed of [false, true]) {
        await t.test(framed ? 'the app, setup in a frame of it' : 'the app', async (st) => {
            const { ctl, host, calls, poll } = signIn(st, { app: true, framed });
            await ctl.start('codex', '');
            assert.deepEqual(calls, [{ harness: 'codex', login_flow: 'browser_callback' }]);
            await poll();
            assert.match(host.innerHTML, /data-open-signin href="https:\/\/auth\.example\/authorize"/);
            assert.doesNotMatch(host.innerHTML, /data-device-code|one-time code|data-login-elsewhere/);
            assert.match(host.innerHTML, /data-login-other-way>Sign in with a code</);
        });
    }
    await t.test('the app, whose bridge arrives after setup has made the card', async (st) => {
        const { ctl, calls, win, bridge } = signIn(st);
        Object.assign(win, bridge);
        await ctl.start('codex', '');
        assert.deepEqual(calls, [{ harness: 'codex', login_flow: 'browser_callback' }]);
    });
    await t.test('a browser: nothing proves it stands on the computer the page comes back to', async (st) => {
        const { ctl, host, calls, poll } = signIn(st);
        await ctl.start('codex', '');
        assert.deepEqual(calls, [{ harness: 'codex', login_flow: 'device_auth' }]);
        await poll();
        assert.match(host.innerHTML, /data-device-code data-i18n-skip>WDJB-MJHT</);
        assert.match(host.innerHTML, /data-login-other-way>Sign in without a code</);
    });
    await t.test('another program has its one way, in the app too', async (st) => {
        const { ctl, host, calls, poll } = signIn(st, { app: true, snapshot: () => ({ job: WAITS,
            deviceCode: { flow: 'oauth_url', verificationUrl: 'https://signin.example/claude', userCode: '' } }) });
        await ctl.start('claude', '');
        await poll();
        assert.deepEqual(calls, [{ harness: 'claude', login_flow: 'device_auth' }]);
        assert.match(host.innerHTML, /data-open-signin/);
        assert.doesNotMatch(host.innerHTML, /data-login-other-way|data-login-elsewhere/);
    });
});

test('each way is one press from the other, for the same account; the running sign-in is cancelled before the new one opens', async (t) => {
    let release;
    const { ctl, host, calls, poll } = signIn(t, { cancel: () => new Promise((resolve) => {
        release = () => resolve(json(200, ended('cancelled', 'cancelled_by_user')));
    }) });
    await ctl.addAccount('codex', 'work');
    await poll();
    // The press cancels a code that works, so where the page works is said before it.
    assert.match(host.innerHTML, /data-login-other-way-where>Without a code, signing in works only in a browser on the computer where Ouroboros runs, not in Docker\.</);
    const switched = host.press(OTHER);
    await flush();
    // The press is answered while the cancel is out: no step of the sign-in being cancelled is left to follow, Close is, and
    // nothing new starts beside a sign-in that may still run.
    assert.match(host.innerHTML, /data-login-switching>Switching…<[\s\S]*data-login-dismiss>Close</);
    assert.doesNotMatch(host.innerHTML, /data-open-signin|data-device-code|data-login-state|data-login-other-way/);
    assert.deepEqual(calls.slice(1), ['cancel job-1']);
    release();
    await switched;
    await poll();
    assert.deepEqual(calls.slice(2), [{ harness: 'codex', login_flow: 'browser_callback', profile_id: 'work' }]);
    // Outside the app the page's own condition stands beside its link.
    assert.match(host.innerHTML, /data-login-elsewhere>Open the link on the computer where Ouroboros runs; in Docker this way does not work\.</);
    assert.doesNotMatch(host.innerHTML, /data-device-code|data-login-other-way-where/);
    const back = host.press(OTHER);
    await flush();
    release();
    await back;
    await poll();
    assert.deepEqual(calls.slice(3), ['cancel job-2', { harness: 'codex', login_flow: 'device_auth', profile_id: 'work' }]);
    assert.match(host.innerHTML, /data-device-code data-i18n-skip>WDJB-MJHT</);
});

test('another program\'s sign-in that a new one replaces leaves no step to follow either', async (t) => {
    let release;
    const { ctl, host, poll } = signIn(t, {
        snapshot: () => ({ job: WAITS, deviceCode: { flow: 'oauth_url_input', verificationUrl: 'https://signin.example/claude', userCode: '' } }),
        cancel: () => new Promise((resolve) => { release = () => resolve(json(200, ended('cancelled', 'cancelled_by_user'))); }) });
    await ctl.start('claude', '');
    await poll();
    assert.match(host.innerHTML, /data-open-signin[\s\S]*data-login-code-input/);
    const next = ctl.start('claude', '');
    await flush();
    assert.match(host.innerHTML, /data-login-switching/);
    assert.doesNotMatch(host.innerHTML, /data-open-signin|data-login-code-input/);
    release();
    await next;
});

test('a poll that sees the replaced sign-in cancelled is no failure of it', async (t) => {
    let release, cancelled = false;
    const { ctl, host, calls, poll } = signIn(t, { app: true,
        snapshot: (job) => (cancelled && job.id === 'job-1' ? ended('cancelled', 'cancelled_by_user') : null),
        cancel: () => new Promise((resolve) => { cancelled = true; release = () => resolve(json(200, ended('cancelled', 'cancelled_by_user'))); }) });
    await ctl.start('codex', '');
    await poll();
    const switched = host.press(OTHER);
    await flush();
    assert.equal(cancelled, true);
    await poll();
    assert.doesNotMatch(host.innerHTML, /data-login-verdict/);
    assert.match(host.innerHTML, /data-login-card/);
    release();
    await switched;
    await poll();
    assert.equal(calls.at(-1).login_flow, 'device_auth');
    assert.match(host.innerHTML, /WDJB-MJHT/);
});

test('a Close pressed while the ways are being switched closes the card, and no other sign-in opens', async (t) => {
    let release;
    const { ctl, host, calls, poll } = signIn(t, { app: true, cancel: () => new Promise((resolve) => {
        release = () => resolve(json(200, ended('cancelled', 'cancelled_by_user')));
    }) });
    await ctl.start('codex', '');
    await poll();
    const presses = [host.press(OTHER)];
    await flush();
    presses.push(host.press('[data-login-dismiss]'));
    assert.match(host.innerHTML, /data-login-dismiss disabled>Closing…</);
    release();
    await Promise.all(presses);
    assert.deepEqual([host.innerHTML, ctl.active, calls.slice(1)], ['', null, ['cancel job-1']]);
});

test('a cancel that finds the sign-in just finished leaves it standing: no second one replaces that account', async (t) => {
    const finished = () => json(200, ended('succeeded', 'completed'));
    await t.test('the other way pressed', async (st) => {
        const { ctl, host, calls, poll } = signIn(st, { app: true, cancel: finished });
        await ctl.start('codex', 'work');
        await poll();
        await host.press(OTHER);
        assert.match(host.innerHTML, /data-login-verdict>Signed in\.</);
        assert.deepEqual(calls.slice(1), ['cancel job-1']);
    });
    await t.test('the retry of a cancel nobody answered: the note that it may still be running goes', async (st) => {
        let away = true;
        const { ctl, host, calls, poll } = signIn(st, { app: true, cancel: () => (away ? json(503, { error: 'no answer' }) : finished()) });
        await ctl.start('codex', '');
        await poll();
        await host.press(OTHER);
        assert.match(host.innerHTML, /Could not cancel the active sign-in/);
        away = false;
        await host.press(RETRY);
        assert.match(host.innerHTML, /data-login-verdict>Signed in\.</);
        assert.doesNotMatch(host.innerHTML, /Could not cancel|data-login-retry/);
        assert.deepEqual(calls.slice(1), ['cancel job-1', 'cancel job-1']);
    });
    await t.test('another sign-in asked for goes on: a named account, or Add another, which names none as the first did not', async (st) => {
        for (const [harness, first, second] of [['codex', 'work', 'home'], ['codex', '', ''], ['claude', '', '']]) {
            const { ctl, calls, poll } = signIn(st, { cancel: finished });
            await ctl.start(harness, first);
            await poll();
            await ctl.start(harness, second);
            assert.deepEqual(calls.slice(1), ['cancel job-1', { harness, login_flow: 'device_auth', ...(second ? { profile_id: second } : {}) }]);
            st.mock.timers.reset();
        }
    });
});

test('a cancel that proves nothing leaves the sign-in standing, and its other way comes back with the next answer', async (t) => {
    const { ctl, host, calls, poll } = signIn(t, { app: true, cancel: () => json(503, { error: 'no answer' }) });
    await ctl.start('codex', '');
    await poll();
    await host.press(OTHER);
    assert.match(host.innerHTML, /Could not cancel the active sign-in/);
    assert.doesNotMatch(host.innerHTML, /data-login-other-way/, 'the way out of that is one: Try again');
    assert.deepEqual(calls.slice(1), ['cancel job-1'], 'no second job beside it');
    await poll();
    assert.match(host.innerHTML, /data-open-signin[\s\S]*data-login-other-way>Sign in with a code</);
});

test('a sign-in that ends right after a cancel nobody answered is judged by its own way, not by the one asked for', async (t) => {
    const { ctl, host, calls, poll } = signIn(t, { app: true, snapshot: shownThen(ended('timed_out', 'timed_out')), cancel: () => json(503, { error: 'no answer' }) });
    await ctl.start('codex', '');
    await poll();
    await host.press(OTHER);
    await poll();
    assert.match(host.innerHTML, /The sign-in through ChatGPT’s page was not finished\.[\s\S]*data-login-other-way>Sign in with a code</);
    await host.press(RETRY);
    assert.equal(calls.at(-1).login_flow, 'browser_callback');
});

test('Try again after a cancel nobody answered goes the way that was asked for', async (t) => {
    let away = true;
    const { ctl, host, calls, poll } = signIn(t, { app: true,
        cancel: () => (away ? json(503, { error: 'no answer' }) : json(200, ended('cancelled', 'cancelled_by_user'))) });
    await ctl.start('codex', '');
    await poll();
    await host.press(OTHER);
    await host.press(RETRY);
    assert.match(host.innerHTML, /Could not cancel the active sign-in/);
    away = false;
    await host.press(RETRY);
    assert.deepEqual(calls.slice(1), ['cancel job-1', 'cancel job-1', 'cancel job-1', { harness: 'codex', login_flow: 'device_auth' }]);
    await poll();
    assert.match(host.innerHTML, /WDJB-MJHT/);
});

test('a code nobody signed in with says so, or that it ran out, and where codes are turned on, with Try again, the other way and the engine\'s words behind Details', async (t) => {
    for (const [state, reason, end, said] of UNFINISHED) {
        await t.test(reason, async (st) => {
            const { ctl, host, calls, poll } = signIn(st, { snapshot: shownThen(ended(state, reason, said)) });
            await ctl.start('codex', 'work');
            await poll();
            assert.match(host.innerHTML, /WDJB-MJHT/);
            await poll();
            assert.ok(host.innerHTML.includes(`data-login-verdict data-i18n-fmt>${end} Some ChatGPT accounts do not allow codes until they are turned on under Security in ChatGPT’s settings.<`), host.innerHTML);
            assert.match(host.innerHTML, /data-login-retry>Try again<[\s\S]*data-login-other-way>Sign in without a code</);
            assert.equal(behindDetails(host), said);
            assert.doesNotMatch(host.innerHTML, /data-login-detail|Sign-in failed/);
            await host.press(RETRY);
            assert.deepEqual(calls.at(-1), { harness: 'codex', login_flow: 'device_auth', profile_id: 'work' }, 'the same way again');
            await poll();
            await poll();
            await host.press(OTHER);
            assert.deepEqual(calls.at(-1), { harness: 'codex', login_flow: 'browser_callback', profile_id: 'work' });
            assert.ok(!calls.some((call) => typeof call === 'string'), 'an ended job is not cancelled');
        });
    }
    await t.test('ChatGPT\'s page, cancelled there or left open, speaks of the page and not of a code', async (st) => {
        for (const [state, reason, , said] of UNFINISHED) {
            const { ctl, host, poll } = signIn(st, { app: true, snapshot: shownThen(ended(state, reason, said)) });
            await ctl.start('codex', '');
            await poll();
            await poll();
            assert.match(host.innerHTML, /data-login-verdict data-i18n-fmt>The sign-in through ChatGPT’s page was not finished\.</);
            assert.match(host.innerHTML, /data-login-retry>Try again<[\s\S]*data-login-other-way>Sign in with a code</);
            assert.equal(behindDetails(host), said);
            assert.doesNotMatch(host.innerHTML, /data-login-detail|Sign-in failed/);
            st.mock.timers.reset();
        }
    });
    await t.test('any other reason keeps its typed words and the engine\'s sentence in view, both ways beside it', async (st) => {
        const why = 'codex login could not start its helper.';
        const { ctl, host, poll } = signIn(st, { snapshot: shownThen(ended('failed', 'launch_failed', why)) });
        await ctl.start('codex', '');
        await poll();
        await poll();
        assert.match(host.innerHTML, /Sign-in failed — launch failed\.[\s\S]*data-login-retry[\s\S]*Sign in without a code</);
        assert.ok(host.innerHTML.includes(`data-login-detail data-i18n-skip>${why}<`), host.innerHTML);
        assert.doesNotMatch(host.innerHTML, /Nobody signed in|data-login-engine-said/);
    });
    await t.test('one that ended before its link or code came keeps the engine\'s own reason in view', async (st) => {
        const why = 'codex login command failed. Last output: codex app-server refused account/login/start: no route to host';
        for (const app of [true, false]) {
            const { ctl, host, poll } = signIn(st, { app, snapshot: () => ended('failed', 'command_failed', why) });
            await ctl.start('codex', '');
            await poll();
            assert.match(host.innerHTML, /Sign-in failed — command failed\.[\s\S]*data-login-retry[\s\S]*data-login-other-way/);
            assert.ok(host.innerHTML.includes(`data-login-detail data-i18n-skip>${why}<`), host.innerHTML);
            assert.doesNotMatch(host.innerHTML, /Nobody signed in|was not finished|data-login-engine-said/);
            st.mock.timers.reset();
        }
    });
    await t.test('the compact card has one Try again', async (st) => {
        const { ctl, host, poll } = signIn(st, { mode: LOGIN_CARD_COMPACT, snapshot: () => ended('failed', 'command_failed') });
        await ctl.start('codex', '');
        await poll();
        assert.equal(host.innerHTML.match(/data-login-retry/g).length, 1);
        assert.match(host.innerHTML, /data-login-other-way/);
    });
});

test('the way the engine disclosed wins over the one asked for, and outlives the disclosure', async (t) => {
    // The engine answers a create with the job already open for that account, whichever way it goes.
    let over = false;
    const { ctl, host, calls, poll } = signIn(t, { app: true,
        snapshot: () => (over ? ended('timed_out', 'timed_out') : { job: WAITS, deviceCode: CODE }) });
    await ctl.start('codex', '');
    assert.equal(calls[0].login_flow, 'browser_callback');
    // Until the first poll nothing says which way that job goes: the press offered would cancel the very code it asks for.
    assert.doesNotMatch(host.innerHTML, /data-login-other-way/);
    await poll();
    assert.match(host.innerHTML, /WDJB-MJHT[\s\S]*data-login-other-way>Sign in without a code</);
    over = true;
    await poll();
    assert.match(host.innerHTML, /The code ran out/);
    await host.press(RETRY);
    assert.equal(calls.at(-1).login_flow, 'device_auth');
});

test('no other way beside a sign-in the engine is checking, one only followed, or one in the owner\'s own terminal', async (t) => {
    await t.test('checking', async (st) => {
        const { ctl, host, poll } = signIn(st, { app: true, snapshot: () => ({ job: { state: 'running', phase: 'verifying' } }) });
        await ctl.start('codex', '');
        await poll();
        assert.match(host.innerHTML, /Checking the sign-in…/);
        assert.doesNotMatch(host.innerHTML, /data-login-other-way/);
    });
    await t.test('followed: the account asked for then starts the way it was asked', async (st) => {
        let open = true;
        const running = { jobId: 'job-1', harness: 'codex', action: 'login', transport: 'daemon', profileId: null };
        const { ctl, host, calls, poll } = signIn(st, { app: true,
            create: () => (open ? json(409, { code: 'internal_error', error: 'another login is active', context: { active_login: {
                job_id: 'job-1', profile_id: null, transport: 'daemon', state: 'waiting_for_input' } } }) : null),
            snapshot: (job) => ({ job: { ...running, ...WAITS }, deviceCode: job.id === 'job-2' ? PAGE : CODE }),
            cancel: () => json(200, { job: { ...running, state: 'cancelled', outcome: { reason: 'cancelled_by_user' } } }) });
        await ctl.start('codex', 'work');
        st.mock.timers.tick(0);
        await flush();
        assert.match(host.innerHTML, /data-login-observed[\s\S]*WDJB-MJHT/);
        assert.doesNotMatch(host.innerHTML, /data-login-other-way/);
        open = false;
        await host.press('[data-login-cancel]');
        await flush();
        await host.press(RETRY);
        assert.deepEqual(calls.at(-1), { harness: 'codex', login_flow: 'browser_callback', profile_id: 'work' });
        await poll();
        // Asked for by its code, and another account while that one waits behind the open sign-in: it starts as Connect starts.
        open = true;
        await host.press(OTHER);
        await ctl.start('codex', 'home');
        await flush();
        assert.match(host.innerHTML, /data-login-observed/);
        open = false;
        await host.press('[data-login-cancel]');
        await flush();
        await host.press(RETRY);
        assert.deepEqual(calls.at(-1), { harness: 'codex', login_flow: 'browser_callback', profile_id: 'home' });
    });
    await t.test('the owner\'s own terminal', async (st) => {
        const { ctl, host, poll } = signIn(st, { snapshot: () => ended('failed', 'command_failed', 'why') });
        await ctl.start('codex', '', 'client_pty');
        await poll();
        assert.match(host.innerHTML, /Sign-in failed — command failed\./);
        assert.doesNotMatch(host.innerHTML, /data-login-other-way|Nobody signed in/);
    });
});

test('a name the engine asks for on the other way keeps that way', async (t) => {
    const { ctl, host, calls, poll } = signIn(t, { create: (job) => (job.id === 'job-2' ? json(400, {
        code: 'credential_profile_required', required_actions: ['add_named_account'], error: 'name it' }) : null) });
    await ctl.start('codex', '');
    await poll();
    await host.press(OTHER);
    assert.match(host.innerHTML, /data-profile-name-entry/);
    ctl.active.profileNameValue = 'work';
    ctl.submitProfileName();
    await flush();
    assert.deepEqual(calls.at(-1), { harness: 'codex', login_flow: 'browser_callback', profile_id: 'work' });
});
