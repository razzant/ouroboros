// Another sign-in of the agent, found running when a create was refused (#5499): the card follows it, lets the owner
// finish it or cancel just it, and only then offers the account they asked for. Fixtures are synthetic and follow
// the pinned engine's wire: an untyped 409 whose gateway answer names `context.active_login`, then the ordinary
// job snapshot with its envelope-level device disclosure. Local fakes, as each login suite keeps its own.

import assert from 'node:assert/strict';
import test from 'node:test';

import { createClaudexorStatusStore } from '../modules/claudexor_status_store.js';
import { LOGIN_CARD_COMPACT, createLoginCardController } from '../modules/harness_login_cards.js';
import {
    observedAccount,
    observedAnswer,
    observedFits,
    observedHeadHtml,
    observedLeftOpen,
    observedLogin,
    observedStart,
} from '../modules/harness_login_observed.js';

const json = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body });
const flush = async () => { for (let i = 0; i < 60; i += 1) await Promise.resolve(); };
function deferred() {
    let answer;
    const promise = new Promise(resolve => { answer = resolve; });
    return { answer, promise };
}
const fakeDoc = { hidden: false, addEventListener() {}, removeEventListener() {} };

const JOB = 'setup-mf3k2a9z-1a2b3c4d';
const SAID = 'another codex login job is active';
const activeLogin = (fields = {}) => ({ job_id: JOB, profile_id: null, transport: 'daemon', state: 'waiting_for_input', ...fields });
const refusal = (fields) => ({ error: SAID, code: 'internal_error', context: { active_login: activeLogin(fields) } });
const snapshot = (state, extra = {}) => ({
    job: { jobId: JOB, harness: 'codex', action: 'login', transport: 'daemon', profileId: null, state,
        phase: state === 'waiting_for_input' ? 'awaiting_user' : '', ...extra },
    ...(state === 'waiting_for_input'
        ? { deviceCode: { flow: 'chatgpt', verificationUrl: 'https://auth.openai.com/codex/device', userCode: 'WXYZ-1234' } } : {}),
});
const ended = { job: { jobId: JOB, harness: 'codex', action: 'login', transport: 'daemon', profileId: null,
    state: 'cancelled', outcome: { reason: 'cancelled' } } };
// The same answer for another job: no proof about this one.
const endedOther = { job: { ...ended.job, jobId: 'setup-mf3k2a9z-99999999' } };

function statusPayload(loggedIn, reads = undefined) {
    return {
        ...(reads ? { reads } : {}),
        daemon: { state: 'running', engine_version: '6.6.3', runtime: {} },
        config_dir: '/home/agent',
        harnesses: [{ id: 'codex' }],
        profiles: {
            profiles: [{ profile: { harness_id: 'codex', profile_id: 'codex-default' },
                status: { verification: loggedIn ? 'passed' : 'not_run', verification_source: 'local_store' } }],
            harnessAccounts: [], accountPools: [],
        },
        quota: [],
    };
}

function interactiveHost() {
    const listeners = new Map();
    let markup = '';
    return {
        get innerHTML() { return markup; },
        set innerHTML(value) {
            markup = value;
            const nodes = new Map();
            this.firstElementChild = value ? { querySelector(selector) {
                const marker = selector.match(/\[([^\]]+)\]/)?.[1] || '';
                if (!marker || !value.includes(marker)) return null;
                if (!nodes.has(selector)) nodes.set(selector, { open: false,
                    addEventListener(type, callback) { listeners.set(`${selector}:${type}`, callback); } });
                return nodes.get(selector);
            } } : null;
        },
        contains: () => false,
        querySelector(selector) { return this.firstElementChild?.querySelector(selector) || null; },
        querySelectorAll: () => [],
        // The listener the last paint that showed `selector` wired: a stale one once a later paint dropped it.
        click(selector) { return listeners.get(`${selector}:click`)?.({ preventDefault() {} }); },
    };
}

// One card over a scripted gateway: `routes[method url]` answers (a function of the request), everything else 404.
function observedCard(routes, options = {}) {
    const host = interactiveHost();
    const calls = [];
    const notes = [];
    const shows = [];
    let settled = 0;
    const ctl = createLoginCardController({
        host,
        store: null,
        notify: (sentence) => notes.push(sentence),
        onSettled: () => { settled += 1; },
        reveal: () => { const command = shows.length + calls.length; return (node) => shows.push({ command, node }); },
        fetchImpl: async (url, init = {}) => {
            const key = `${init.method || 'GET'} ${url}`;
            calls.push({ key, body: init.body ? JSON.parse(init.body) : null });
            const route = routes[key];
            return route ? route(init) : json(404, {});
        },
        ...options,
    });
    const count = (key) => calls.filter((call) => call.key === key).length;
    return { ctl, host, calls, notes, shows, count, settled: () => settled };
}

const CREATE = 'POST /api/claudexor/login';
const POLL = `GET /api/claudexor/login/${JOB}`;
const CANCEL = `DELETE /api/claudexor/login/${JOB}`;
const RECONCILE = `POST /api/claudexor/login/${JOB}/reconcile`;
const heading = (host) => host.innerHTML.match(/<h4>([\s\S]*?)<\/h4>/)?.[1] || '';

test('observedLogin accepts only the one current login the gateway names, a bound profile verbatim', () => {
    const asked = { profile: 'codex-default', transport: '', named: false };
    const seen = observedLogin(refusal(), 'codex', asked);
    assert.equal(seen.jobId, JOB);
    assert.equal(seen.profile, '', 'the default store is no account of the roster: nothing is invented for it');
    assert.equal(seen.transport, '');
    assert.deepEqual(seen.observed.requested, asked);
    assert.equal(seen.observed.said, SAID);
    assert.deepEqual(seen.observed.job, { jobId: JOB, harness: 'codex', action: 'login', profileId: null, transport: 'daemon' });
    assert.equal(seen.envelope.job.state, 'waiting_for_input');
    assert.equal(seen.envelope.deviceCode, undefined, 'no link or code comes from the refusal');
    const named = observedLogin(refusal({ profile_id: 'Work.1', transport: 'client_pty', state: 'queued' }), 'codex', asked);
    assert.equal(named.profile, 'Work.1', 'a registry id is kept as written');
    assert.equal(named.transport, 'client_pty');
    for (const fields of [{ job_id: '../setup' }, { job_id: '..' }, { job_id: 'a\\b' }, { job_id: '' }, { job_id: 7 }, { state: 'succeeded' },
        { transport: 'ssh' }, { profile_id: '' }, { profile_id: 5 }, { profile_id: undefined }]) {
        assert.equal(observedLogin(refusal(fields), 'codex', asked), null, JSON.stringify(fields));
    }
    for (const problem of [null, { error: SAID }, { context: { active_login: [JOB] } }, { context: { active_login: 'x' } }]) {
        assert.equal(observedLogin(problem, 'codex', asked), null);
    }
});

test('the words name the other sign-in, the way to finish it and the account asked for, escaped', () => {
    const active = {
        harness: 'codex', familyLabel: 'Codex', transport: '', verdict: null, confirming: false, custodyStatus: '',
        observed: { requested: { profile: '<b>work</b>', transport: '', named: true }, said: 'job <x> active' },
    };
    const html = observedHeadHtml(active, true);
    const next = /cancel[^<]*connect Codex \(&lt;b&gt;work&lt;\/b&gt;\)/;
    assert.match(html, /Another Codex sign-in[^<]*Finish it below/);
    assert.match(html, next);
    assert.match(html, /<p data-i18n-skip>job &lt;x&gt; active<\/p>/);
    const external = observedHeadHtml({ ...active, transport: 'client_pty' });
    assert.match(external, /If a terminal is already connected[^<]*finish/);
    assert.match(external, next);
    assert.doesNotMatch(external, /data-attach-command/);
    const uncertain = observedHeadHtml({ ...active, custodyStatus: 'unknown' });
    assert.match(uncertain, /data-login-observed-unknown/);
    assert.doesNotMatch(uncertain, /is already open|Finish it below/);
    assert.equal(observedHeadHtml({ ...active, verdict: { kind: 'reconciled' } }), '', 'a settled card says its verdict instead');
    const retained = observedLeftOpen({ ...active, verdict: { kind: 'recovery' } });
    assert.match(retained, /could not confirm.*stopped/);
    assert.doesNotMatch(retained, /finish or cancel|still open/);
});

test('only an answer naming that very job speaks for it, and the heading names whose sign-in it is', () => {
    const asked = { profile: 'codex-default', transport: '', named: false };
    const active = { harness: 'codex', verdict: null, confirming: false, ...observedLogin(refusal(), 'codex', asked) };
    assert.equal(observedFits(active, snapshot('waiting_for_input')), true);
    const bare = { job: { jobId: JOB, harness: 'codex', action: 'login', state: 'running' } };
    assert.equal(observedFits(active, bare), true, 'an unbound daemon job may leave its defaults out');
    for (const other of [{ jobId: 'setup-mf3k2a9z-99999999' }, { harness: 'claude' }, { action: 'logout' },
        { profileId: 'codex-default' }, { transport: 'client_pty' }, { transport: false }]) {
        assert.equal(observedFits(active, snapshot('waiting_for_input', other)), false, JSON.stringify(other));
    }
    assert.equal(observedFits(active, { cursor: 1 }), false, 'no job, no answer');
    assert.equal(observedFits({ harness: 'codex' }, { job: { jobId: 'x' } }), true, 'an ordinary card is not judged here');
    const released = { status: 'released', envelope: endedOther, absent: false };
    assert.deepEqual(observedAnswer(active, released), { status: 'unknown', envelope: null, absent: false });
    assert.equal(observedAnswer(active, { status: 'released', envelope: ended }).status, 'released');
    assert.equal(observedAnswer(active, { status: 'released', envelope: null, absent: true }).status, 'released',
        'a 404 for its own id is its own answer');
    assert.equal(observedAccount(active), 'default store');
    assert.equal(observedAccount({ ...active, profile: 'Work.1' }), 'Work.1');
    assert.equal(observedAccount({ ...active, verdict: { kind: 'recovery' } }), 'default store', 'its end is unproven');
    assert.equal(observedAccount({ ...active, profile: 'codex-default', verdict: { kind: 'reconciled' } }), 'codex-default');
    assert.equal(observedAccount({ harness: 'codex', profile: '' }), '', 'an ordinary card keeps its own words');
});

test('observedStart keeps the card for its own agent, records the latest choice, and lets another agent go ahead', () => {
    const notes = [];
    const notify = (sentence) => notes.push(sentence);
    const first = { profile: 'codex-default', transport: '', named: false };
    const prev = { harness: 'codex', familyLabel: 'Codex', verdict: null, confirming: false, observed: { requested: first } };
    const work = { profile: 'work', transport: 'client_pty', named: true };
    assert.equal(observedStart(prev, 'codex', work, '', notify), true);
    assert.equal(prev.observed.requested, work);
    assert.equal(observedStart(prev, 'codex', first, 'Codex is still being installed.', notify), true);
    assert.equal(prev.observed.requested, work, 'a refused choice changes nothing');
    assert.equal(observedStart(prev, 'claude', first, '', notify), false);
    assert.equal(notes.length, 2);
    assert.match(notes[0], /still being installed/);
    assert.match(notes[1], /left the other Codex sign-in alone.*If .*still open.*Codex/);
    assert.doesNotMatch(notes[1], /select Connect/);
    assert.equal(observedStart({ ...prev, verdict: { kind: 'recovery' } }, 'codex', first, '', notify), true,
        'an end not proven yet still holds it');
    assert.equal(observedStart({ ...prev, verdict: { kind: 'reconciled' } }, 'codex', first, '', notify), false);
    assert.equal(observedStart({ harness: 'codex', verdict: null }, 'codex', first, '', notify), false);
});

test('a refused create follows the running sign-in at once and never claims it for the account asked for', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let state = 'waiting_for_input';
    let loggedIn = true;
    const store = createClaudexorStatusStore({ fetchImpl: async () => json(200, statusPayload(loggedIn && state === 'succeeded')),
        doc: fakeDoc, pollMs: 600000 });
    await store.refresh();
    const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => json(200, snapshot(state)) }, { store });
    await card.ctl.start('codex', 'codex-default');
    assert.match(card.host.innerHTML, /data-login-observed/);
    assert.ok(!card.host.innerHTML.includes('data-open-signin'), 'the steps come only from a snapshot');
    assert.match(heading(card.host), /\(default store\)/, 'the heading names whose sign-in this is');
    assert.ok(!heading(card.host).includes('codex-default'), `the default store is not the account asked for: ${heading(card.host)}`);
    t.mock.timers.tick(0);
    await flush();
    assert.equal(card.count(POLL), 1, 'the first snapshot is read at once');
    for (const marker of ['data-open-signin', 'WXYZ-1234', 'data-login-cancel', 'data-login-dismiss', 'data-login-engine-said']) {
        assert.ok(card.host.innerHTML.includes(marker), marker);
    }
    assert.match(card.host.innerHTML, /then connect Codex \(codex-default\)/);
    assert.equal(card.shows.length, 1, 'the first snapshot is revealed once');
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(card.shows.length, 1, 'later polls only repaint');
    state = 'succeeded';
    t.mock.timers.tick(3000);
    await flush();
    await flush();
    assert.match(card.host.innerHTML, /Signed in\./, 'a fresh roster confirmed the account asked for');
    assert.ok(!card.host.innerHTML.includes('data-login-retry'));
    assert.match(heading(card.host), /\(codex-default\)/);
    for (const secret of ['WXYZ-1234', 'data-open-signin', 'data-copy-device-code']) assert.ok(!card.host.innerHTML.includes(secret), secret);
    assert.equal(card.ctl.active.envelope.deviceCode, undefined, 'no step of the other sign-in outlives it');
    assert.doesNotThrow(() => card.host.click('[data-open-signin]'), 'a link painted before the end opens nothing');
    assert.equal(card.count(CANCEL), 0);
    assert.equal(card.count(CREATE), 1);
    assert.equal(card.settled(), 1);

    // The same end without that account's row offers the account's own sign-in instead of a success.
    loggedIn = false;
    state = 'waiting_for_input';
    const other = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => json(200, snapshot(state)) }, { store });
    await other.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    state = 'succeeded';
    t.mock.timers.tick(3000);
    await flush();
    await flush();
    assert.ok(!other.host.innerHTML.includes('Signed in.'));
    assert.match(other.host.innerHTML, /no longer blocking a new sign-in/);
    other.host.click('[data-login-retry]');
    await flush();
    assert.equal(other.count(CREATE), 2);
    assert.equal(other.calls.filter((call) => call.key === CREATE)[1].body.profile_id, 'codex-default');
    assert.equal(other.count(CANCEL), 0);
    card.ctl.detach();
    other.ctl.detach();
    store.dispose();
    t.mock.timers.reset();
});

test('Cancel sign-in ends just that one, then Connect again starts the account, transport and intent asked for', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({ fetchImpl: async () => json(200, statusPayload(false)), doc: fakeDoc, pollMs: 600000 });
    await store.refresh();   // a known roster that does not list the new name: only the named intent may start it
    let creates = 0;
    const card = observedCard({
        [CREATE]: () => (++creates === 1 ? json(409, refusal())
            : json(200, { job_id: 'setup-next-00000001', job: { state: 'running' }, attach_command: 'claudexor setup attach x', attach_shell: 'posix' })),
        [POLL]: () => json(200, snapshot('waiting_for_input')),
        [CANCEL]: () => json(200, ended),
    }, { store });
    await card.ctl.addAccount('codex', 'work', 'client_pty');
    assert.deepEqual(card.calls[0].body, { harness: 'codex', login_flow: 'device_auth', profile_id: 'work', transport: 'client_pty' });
    t.mock.timers.tick(0);
    await flush();
    const cancelling = card.host.click('[data-login-cancel]');
    assert.match(card.host.innerHTML, /data-login-cancel[^>]* disabled>/);
    await cancelling;
    await flush();
    assert.equal(card.count(CANCEL), 1);
    assert.match(card.host.innerHTML, /no longer blocking a new sign-in/);
    assert.match(heading(card.host), /\(work\)/, 'the card now speaks of the account asked for');
    assert.equal(card.shows.length, 2, 'the first snapshot and the cancel answer are each revealed once');
    card.host.click('[data-login-retry]');
    await flush();
    const retry = card.calls.filter((call) => call.key === CREATE)[1];
    assert.deepEqual(retry.body, { harness: 'codex', login_flow: 'device_auth', profile_id: 'work', transport: 'client_pty' });
    assert.equal(card.count(CANCEL), 1, 'nothing else cancelled anything');
    card.ctl.detach();
    store.dispose();
    t.mock.timers.reset();
});

test('Close, dispose and detach leave the followed sign-in running and say so', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const routes = { [CREATE]: () => json(409, refusal()), [POLL]: () => json(200, snapshot('waiting_for_input')) };
    const store = createClaudexorStatusStore({ fetchImpl: async () => json(200, statusPayload(false)), doc: fakeDoc, pollMs: 600000 });
    t.after(() => store.dispose());
    const closed = observedCard(routes, { store });
    await closed.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    assert.equal(await closed.host.click('[data-login-dismiss]'), 'retained');
    assert.equal(closed.host.innerHTML, '');
    assert.match(closed.notes[0], /left the other Codex sign-in alone/);
    assert.equal(store.subscriberCount, 1, 'Close leaves a reusable controller');
    assert.equal(closed.ctl.detach(), 'retained', 'a permanent exit remembers what the card left open');
    assert.equal(store.subscriberCount, 0);
    t.mock.timers.tick(30000);
    await flush();
    assert.equal(closed.count(POLL), 1, 'a closed card follows nothing');

    const disposed = observedCard(routes);
    await disposed.ctl.start('codex', 'codex-default');
    assert.equal(await disposed.ctl.dispose(), 'retained', 'before its first snapshot too');
    assert.equal(await disposed.ctl.dispose(), 'retained', 'repeated, from memory');
    assert.deepEqual(disposed.notes, []);

    const detached = observedCard(routes);
    await detached.ctl.start('codex', 'codex-default');
    assert.equal(detached.ctl.detach(), 'retained');
    for (const card of [closed, disposed, detached]) assert.equal(card.count(CANCEL), 0);
    t.mock.timers.reset();
});

test('a start beside it creates nothing for its own agent and goes ahead for another one', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let withheld = '';
    const card = observedCard({
        [CREATE]: (init) => (JSON.parse(init.body).harness === 'claude'
            ? json(200, { job_id: 'setup-claude-00000001', job: { state: 'running' } }) : json(409, refusal())),
        [POLL]: () => json(200, snapshot('waiting_for_input')),
    }, { signInWithheld: () => withheld });
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    await card.ctl.start('codex', 'work');
    t.mock.timers.tick(0);
    await flush();
    assert.equal(card.count(CREATE), 1);
    assert.equal(card.count(POLL), 1, 'a press beside a sign-in it still reaches reads nothing new');
    assert.match(card.host.innerHTML, /then connect Codex \(work\)/, 'the latest choice is the one offered later');
    assert.equal(card.shows.length, 2, 'a repeated press shows the card it answers');
    withheld = 'Codex is still being installed. Connect once that install finishes.';
    await card.ctl.start('codex', 'other');
    assert.deepEqual(card.notes, [withheld]);
    assert.match(card.host.innerHTML, /then connect Codex \(work\)/);
    withheld = '';
    await card.ctl.start('claude', '');
    assert.match(card.notes[1], /left the other Codex sign-in alone/);
    assert.equal(card.count(CREATE), 2);
    assert.equal(card.count(CANCEL), 0);
    assert.ok(!card.host.innerHTML.includes('data-login-observed'));
    card.ctl.detach();
    t.mock.timers.reset();
});

test('a Close or shutdown queued during the create is honoured without following, cancelling or claiming release', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const gated = () => {
        let answer = () => {};
        const gate = new Promise((resolve) => { answer = resolve; });
        return { answer, card: observedCard({ [CREATE]: async () => { await gate; return json(409, refusal()); } }) };
    };
    const closed = gated();
    const starting = closed.card.ctl.start('codex', 'codex-default');
    await flush();
    const closing = closed.card.host.click('[data-login-dismiss]');
    closed.answer();
    await starting;
    assert.equal(await closing, 'retained', 'the refusal named a live sign-in');
    assert.match(closed.card.notes[0], /left the other Codex sign-in alone/);

    const shut = gated();
    const opening = shut.card.ctl.start('codex', 'codex-default');
    await flush();
    const disposing = shut.card.ctl.dispose();
    shut.answer();
    await opening;
    assert.equal(await disposing, 'retained');
    assert.deepEqual(shut.card.notes, [], 'a shutdown says nothing');
    t.mock.timers.tick(30000);
    await flush();
    for (const { card } of [closed, shut]) {
        assert.equal(card.host.innerHTML, '');
        assert.equal(card.count(POLL), 0);
        assert.equal(card.count(CANCEL), 0);
    }
    t.mock.timers.reset();
});

test('an unanswered or refused cancel keeps the sign-in shown, and a proven end through Check again offers the account', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const answers = [() => { throw new Error('socket hang up'); }, () => json(200, snapshot('waiting_for_input'))];
    const card = observedCard({
        [CREATE]: () => json(409, refusal()),
        [POLL]: () => json(200, snapshot('waiting_for_input')),
        [CANCEL]: () => answers.shift()(),
        [`POST /api/claudexor/login/${JOB}/reconcile`]: () => json(200, ended),
    });
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    await card.host.click('[data-login-cancel]');
    assert.equal(card.ctl.active.custodyStatus, 'unknown');
    assert.match(card.host.innerHTML, /data-login-cancel(?![^>]* disabled)[^>]*>/, 'the owner may ask again');
    await card.host.click('[data-login-cancel]');
    assert.match(card.host.innerHTML, /could not prove the previous sign-in process stopped/);
    await card.ctl.start('codex', 'codex-default');
    assert.equal(card.count(CREATE), 1, 'an end not proven holds every new start of the agent');
    await card.host.click('[data-login-reconcile]');
    await flush();
    assert.match(card.host.innerHTML, /no longer blocking a new sign-in/);
    assert.ok(card.host.innerHTML.includes('data-login-retry'));
    assert.equal(card.count(CANCEL), 2, 'only the two presses cancelled');
    card.ctl.detach();
    t.mock.timers.reset();
});

test('a poll that sees it end while a cancel is in flight settles once; a vanished job offers the account', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let state = 'waiting_for_input';
    let release = () => {};
    const card = observedCard({
        [CREATE]: () => card.count(CREATE) === 1 ? json(409, refusal())
            : json(200, { job_id: 'setup-next-00000001', job: { state: 'running' } }),
        [POLL]: () => json(200, state === 'cancelled' ? ended : snapshot(state)),
        [CANCEL]: () => new Promise((resolve) => { release = () => resolve(json(200, snapshot('succeeded', { message: 'from the cancel' }))); }),
    });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'codex-default', 'client_pty');
    const followed = card.ctl.active;
    t.mock.timers.tick(0);
    await flush();
    const cancelling = card.host.click('[data-login-cancel]');
    await flush();
    let oldAnswered = false;
    const oldPress = card.ctl.start('codex', 'codex-default', 'client_pty', () => { oldAnswered = true; });
    state = 'cancelled';
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(card.settled(), 1);
    assert.match(card.host.innerHTML, /no longer blocking a new sign-in/, 'no roster confirmed the account asked for');
    const newPress = card.host.click('[data-login-retry]');
    assert.notEqual(newPress, oldPress, 'the released job cannot make a fresh press share the ineligible one');
    assert.equal(card.host.click('[data-login-retry]'), newPress, 'a real double-click still shares one operation');
    assert.equal(card.count(CREATE), 1, 'no extra create while the cancel request holds the queue');
    release();
    await Promise.all([cancelling, oldPress, newPress]);
    const creates = card.calls.filter(({ key }) => key === CREATE);
    assert.deepEqual(creates.map(({ body }) => body), [creates[0].body, creates[0].body]);
    assert.equal(oldAnswered, false, 'the pre-release press never opened a card');
    assert.equal(card.count(CANCEL), 1);
    assert.equal(card.settled(), 1);
    assert.equal(followed.envelope.job.message, undefined, 'the late cancel answer rewrote nothing');

    let reads = 0;
    const gone = observedCard({ [CREATE]: () => json(409, refusal()),
        [POLL]: () => ((reads += 1) === 1 ? json(200, snapshot('waiting_for_input')) : json(404, {})) });
    await gone.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    assert.ok(gone.host.innerHTML.includes('WXYZ-1234'));
    t.mock.timers.tick(3000);
    await flush();
    assert.match(gone.host.innerHTML, /This sign-in job is no longer available/);
    assert.doesNotMatch(gone.host.innerHTML, /Signed in\.|process has stopped/);
    assert.equal(gone.ctl.active.envelope.deviceCode, undefined, 'no step of the vanished sign-in outlives it');
    assert.ok(gone.host.innerHTML.includes('data-login-retry'));
    assert.equal(gone.count(CANCEL), 0);
    card.ctl.detach();
    gone.ctl.detach();
    t.mock.timers.reset();
});

// Ten unanswered reads (the job poll's give-up), one per backoff step.
async function loseContact(t, card) {
    for (let read = 0; read < 12; read += 1) {
        t.mock.timers.tick(read === 0 ? 0 : 30000);
        await flush();
    }
}

test('a snapshot of another job shows nothing; lost contact keeps the sign-in, its controls and the may-still-be-open', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    for (const other of [{ jobId: 'setup-mf3k2a9z-99999999' }, { harness: 'claude' }, { action: 'logout' },
        { profileId: 'work' }, { transport: 'client_pty' }]) {
        const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => json(200, snapshot('waiting_for_input', other)) });
        await card.ctl.start('codex', 'codex-default');
        t.mock.timers.tick(0);
        await flush();
        assert.ok(!card.host.innerHTML.includes('WXYZ-1234'), JSON.stringify(other));
        card.ctl.detach();
    }
    const withheld = 'Claude is still being installed.';
    const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => json(200, snapshot('waiting_for_input', { jobId: 'setup-x-00000002' })) }, {
        signInWithheld: harness => harness === 'claude' ? withheld : '',
    });
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    assert.equal(card.shows.length, 1, 'a first read that answers nothing still shows the card');
    for (const marker of ['data-login-observed', 'data-login-cancel', 'data-login-dismiss']) assert.ok(card.host.innerHTML.includes(marker), marker);
    await loseContact(t, card);
    assert.equal(card.count(POLL), 10);
    assert.equal(card.ctl.active.custodyStatus, 'unknown');
    assert.equal(card.ctl.active.observed.lost, true);
    for (const marker of ['data-login-follow', 'data-login-cancel', 'data-login-dismiss']) assert.ok(card.host.innerHTML.includes(marker), marker);
    assert.ok(!card.host.innerHTML.includes('Lost contact with the sign-in job'), 'no verdict claims an end');
    const lostCard = card.host.innerHTML;
    await card.ctl.start('claude', 'work');
    assert.deepEqual(card.notes, [withheld]);
    assert.equal(card.host.innerHTML, lostCard);
    assert.equal(card.ctl.active.observed.requested.profile, 'codex-default');
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    assert.equal(card.count(CREATE), 1, 'no new sign-in beside one that may still be open');
    assert.equal(card.count(POLL), 11, 'the press follows it again');
    assert.equal(await card.host.click('[data-login-dismiss]'), 'unknown');
    assert.match(card.notes.at(-1), /left the other Codex sign-in alone/);
    assert.equal(card.count(CANCEL), 0);
    t.mock.timers.reset();
});

test('Check again after lost contact shows the steps again once a read answers for it', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let reachable = false;
    const card = observedCard({
        [CREATE]: () => json(409, refusal()),
        [POLL]: () => (reachable ? json(200, snapshot('waiting_for_input')) : json(503, { error: 'daemon unavailable' })),
    });
    await card.ctl.start('codex', 'codex-default');
    await loseContact(t, card);
    assert.ok(card.host.innerHTML.includes('data-login-follow'));
    reachable = true;
    card.host.click('[data-login-follow]');
    assert.ok(!card.host.innerHTML.includes('data-login-follow'), 'one press follows it once');
    t.mock.timers.tick(0);
    await flush();
    assert.equal(card.count(POLL), 11);
    assert.ok(card.host.innerHTML.includes('WXYZ-1234'));
    assert.ok(!card.host.innerHTML.includes('Could not reach that sign-in'), 'a current read answers the doubt');
    assert.equal(card.shows.length, 1);
    card.ctl.detach();
    t.mock.timers.reset();
});

test('a card no longer on screen opens and copies nothing', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => json(200, snapshot('waiting_for_input')) });
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    const painted = card.ctl.active;
    assert.equal(painted.envelope.deviceCode.userCode, 'WXYZ-1234');
    assert.equal(await card.host.click('[data-login-dismiss]'), 'retained');
    assert.doesNotThrow(() => card.host.click('[data-open-signin]'));
    assert.equal(card.host.click('[data-copy-device-code]'), false);
    t.mock.timers.reset();
});

test('a code typed for it goes nowhere once it has ended', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let gone = false;
    const waiting = { job: { ...snapshot('waiting_for_input').job, harness: 'claude' },
        deviceCode: { flow: 'oauth_url_input', verificationUrl: 'https://claude.ai/oauth/authorize?code=true', userCode: '' } };
    const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => (gone ? json(404, {}) : json(200, waiting)) });
    await card.ctl.start('claude', '');
    t.mock.timers.tick(0);
    await flush();
    assert.ok(card.host.innerHTML.includes('data-login-code-submit'), 'its own paste-code step');
    card.ctl.active.inputValue = 'code-for-the-other-sign-in';
    gone = true;
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(!card.host.innerHTML.includes('data-login-code-submit'));
    await card.host.click('[data-login-code-submit]');
    assert.equal(card.calls.filter((call) => call.key.startsWith(`POST /api/claudexor/login/${JOB}/`)).length, 0);
    card.ctl.detach();
    t.mock.timers.reset();
});

test('one unproved read withdraws the other sign-in’s steps; a fresh matching read restores them', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const waiting = snapshot('waiting_for_input');
    waiting.deviceCode.flow = 'oauth_url_input';
    const badReads = [json(200, { job: {} }), json(200, snapshot('waiting_for_input', { profileId: 'work' })),
        json(200, { ...waiting, job: { ...waiting.job, state: ['waiting_for_input'] } })];
    const reads = [json(200, waiting), ...badReads.flatMap(read => [read, json(200, waiting)])];
    const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => reads.shift() });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    assert.match(card.host.innerHTML, /WXYZ-1234/);
    for (const _ of badReads) {
        t.mock.timers.tick(3000);
        await flush();
        assert.doesNotMatch(card.host.innerHTML, /WXYZ-1234|data-open-signin|data-login-code-submit|is already open|data-login-retry/);
        assert.match(card.host.innerHTML, /may still be open/);
        assert.match(card.host.innerHTML, /data-login-cancel(?![^>]* disabled)[^>]*>/);
        card.ctl.active.inputValue = 'synthetic-code';
        await card.host.click('[data-login-code-submit]');
        assert.equal(card.count(`POST /api/claudexor/login/${JOB}/input`), 0);
        t.mock.timers.tick(6000);
        await flush();
        assert.match(card.host.innerHTML, /WXYZ-1234/);
        assert.doesNotMatch(card.host.innerHTML, /may still be open/);
    }
    assert.equal(card.count(CREATE), 1);
});

test('an unconfirmed cancel cannot take steps from a GET started before it', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const waiting = snapshot('waiting_for_input');
    let answerOldRead;
    const oldRead = new Promise(resolve => { answerOldRead = resolve; });
    const reads = [json(200, waiting), oldRead, json(200, waiting)];
    const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => reads.shift(),
        [CANCEL]: () => json(503, { error: 'daemon unavailable' }) });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    assert.match(card.host.innerHTML, /WXYZ-1234/);
    t.mock.timers.tick(3000);
    await flush();
    const cancelling = card.host.click('[data-login-cancel]');
    assert.doesNotMatch(card.host.innerHTML, /WXYZ-1234|data-open-signin/);
    await cancelling;
    assert.match(card.host.innerHTML, /may still be open/);
    answerOldRead(json(200, waiting));
    await flush();
    assert.doesNotMatch(card.host.innerHTML, /WXYZ-1234|data-login-retry/);
    t.mock.timers.tick(3000);
    await flush();
    assert.match(card.host.innerHTML, /WXYZ-1234/);
    assert.equal(card.count(CANCEL), 1);
    assert.equal(card.count(CREATE), 1);
});

test('retired Retry and terminal buttons cannot act on a later sign-in', async (t) => {
    const newer = 'setup-new-00000001';
    const card = observedCard({ [CREATE]: init => (JSON.parse(init.body).harness === 'codex'
        ? json(409, { error: 'Try another transport', code: 'terminal_transport_failed', required_actions: ['use_external_terminal'] })
        : json(200, { job_id: newer, job: { state: 'running' } })) });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'codex-default');
    assert.match(card.host.innerHTML, /data-login-retry/);
    assert.match(card.host.innerHTML, /data-login-external-terminal/);
    await card.ctl.start('claude', 'work');
    await card.host.click('[data-login-retry]');
    await card.host.click('[data-login-external-terminal]');
    await flush();
    assert.equal(card.count(`DELETE /api/claudexor/login/${newer}`), 0);
    assert.equal(card.count(CREATE), 2);
    assert.equal(card.ctl.active.jobId, newer);
});

test('a Retry queued behind cancellation cannot replace a sign-in requested earlier in that queue', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const newer = 'setup-new-00000001';
    let answerCancel;
    const waitingForCancel = new Promise(resolve => { answerCancel = resolve; });
    let reads = 0;
    const card = observedCard({ [CREATE]: init => (JSON.parse(init.body).harness === 'codex'
        ? json(409, refusal()) : json(200, { job_id: newer, job: { state: 'running' } })),
        [POLL]: () => json(200, ++reads === 1 ? snapshot('waiting_for_input') : ended),
        [CANCEL]: () => waitingForCancel });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    const cancelling = card.host.click('[data-login-cancel]');
    await flush();
    const switching = card.ctl.start('claude', 'work');
    t.mock.timers.tick(3000);
    await flush();
    assert.match(card.host.innerHTML, /data-login-retry/);
    const retrying = card.host.click('[data-login-retry]');
    answerCancel(json(503, {}));
    await Promise.all([cancelling, switching, retrying]);
    assert.equal(card.count(CREATE), 2);
    assert.equal(card.count(`DELETE /api/claudexor/login/${newer}`), 0);
    assert.equal(card.ctl.active.jobId, newer);
});

const recovery = snapshot('interrupted_unknown', { outcome: { reason: 'termination_unconfirmed' } });

for (const [path, admission, readback, confirms] of [
    ['passive poll', POLL, json(410, {}), true],
    ['Cancel → 410', CANCEL, json(410, {}), true],
    ['Cancel → success', CANCEL, json(200, snapshot('succeeded')), false],
    ['Check again → release', RECONCILE, json(200, { job: { ...recovery.job,
        terminationReconciliation: { status: 'empty' } } }), true],
]) {
    test(`${path}: Connect while the followed job is held never posts after release`, async (t) => {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        const operation = deferred(), roster = deferred();
        const store = createClaudexorStatusStore({ doc: fakeDoc, pollMs: 600000,
            fetchImpl: async () => json(200, store.accountsKnown ? await roster.promise : statusPayload(false)) });
        await store.refresh();
        t.after(() => store.dispose());
        const card = observedCard({ [CREATE]: () => json(409, refusal()),
            [POLL]: () => json(200, admission === RECONCILE ? recovery : snapshot('waiting_for_input')),
            [admission]: () => operation.promise }, { store });
        t.after(() => card.ctl.detach());
        await card.ctl.addAccount('codex', 'codex-default', 'client_pty');
        t.mock.timers.tick(0);
        await flush();
        if (admission === RECONCILE) assert.equal(card.shows.length, 1, 'show the first real recovery face');
        const finishing = admission === POLL ? null : card.host.click(admission === CANCEL
            ? '[data-login-cancel]' : '[data-login-reconcile]');
        const duringOperation = card.ctl.start('codex', 'codex-default');
        operation.answer(readback);
        await flush();
        assert.match(card.host.innerHTML, /Confirming the sign-in/);
        const duringRoster = card.ctl.start('codex', 'codex-default');
        roster.answer(statusPayload(confirms));
        await Promise.all([finishing, duringOperation, duringRoster]);
        await flush();
        assert.equal(card.count(CREATE), 1);
        assert.equal(card.count(CANCEL), admission === CANCEL ? 1 : 0);
        if (confirms) {
            assert.match(card.host.innerHTML, /Signed in\./);
            assert.doesNotMatch(card.host.innerHTML, /data-login-retry/);
        } else {
            assert.match(card.host.innerHTML, /data-login-retry/);
            await card.host.click('[data-login-retry]');
            const creates = card.calls.filter(({ key }) => key === CREATE);
            assert.deepEqual(creates[1]?.body, creates[0].body, 'a new explicit gesture preserves named mode and transport');
        }
    });
}

for (const fresh of ['discarded', 'cached', 'answered']) test(`confirmation waits past a pre-settlement read: ${fresh}`, async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let state = 'waiting_for_input';
    const reads = { catalog: 'ok', accounts: 'ok', quota: 'ok' };
    const olderRequest = deferred();
    const urls = [];
    const store = createClaudexorStatusStore({
        fetchImpl: async url => {
            urls.push(url);
            if (urls.length === 1) return json(200, statusPayload(false, reads));
            if (urls.length === 2) return olderRequest.promise;
            const body = statusPayload(true, { ...reads, accounts: fresh === 'discarded' ? 'not_read' : 'ok' });
            if (fresh === 'cached') body.profiles.profiles[0].status.stale = true;
            return json(200, body);
        },
        doc: fakeDoc, pollMs: 600000,
    });
    t.after(() => store.dispose());
    await store.refresh();
    const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => json(200, snapshot(state)) }, { store });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    const inFlight = store.refresh();  // started before the followed job settled
    state = 'succeeded';
    t.mock.timers.tick(3000);
    await flush();
    assert.match(card.host.innerHTML, /Confirming the sign-in/);
    assert.equal(urls.length, 2, 'the earlier browser status is still outstanding');
    olderRequest.answer(json(200, statusPayload(true, reads)));
    await inFlight;
    await flush();
    assert.deepEqual(urls, Array(3).fill('/api/claudexor/status'));
    assert.equal(store.accountsKnown, true, 'the previous facet was retained');
    assert.equal(/Signed in\./.test(card.host.innerHTML), fresh === 'answered', fresh);
    assert.equal(/data-login-retry/.test(card.host.innerHTML), fresh !== 'answered', fresh);
});

test('a pre-verified requested row or successful job of another named account cannot confirm a new sign-in', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    for (const [profileId, alreadyPassed] of [[null, true], ['work', false]]) {
        let calls = 0;
        const store = createClaudexorStatusStore({ doc: fakeDoc,
            fetchImpl: async () => json(200, statusPayload(calls++ ? true : alreadyPassed)) });
        await store.refresh();
        const card = observedCard({ [CREATE]: () => json(409, refusal({ profile_id: profileId })),
            [POLL]: () => json(200, snapshot('succeeded', { profileId })) }, { store });
        await card.ctl.start('codex', 'codex-default');
        t.mock.timers.tick(0);
        await flush();
        assert.match(card.host.innerHTML, /data-login-retry/);
        assert.doesNotMatch(card.host.innerHTML, /Signed in\./);
        card.ctl.detach();
        store.dispose();
    }
});

test('a fresh typed location refusal answers only for the followed job’s own account', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const roster = (profileId, where) => ({ profile: { harness_id: 'agy', profile_id: profileId },
        status: { harness_id: 'agy', profile_id: profileId, availability: 'available',
            verification: where ? 'failed' : 'passed', verification_source: 'vendor', verification_reason: where } });
    for (const requested of ['abroad', 'local', '']) {
        const calls = [];
        const store = createClaudexorStatusStore({ doc: fakeDoc, fetchImpl: async (url) => {
            calls.push(url);
            const rows = [roster('abroad', calls.length > 1 ? 'unsupported_location' : ''), roster('local', '')];
            return json(200, { daemon: { state: 'running' }, harnesses: [{ id: 'agy' }], quota: [], profiles: { profiles: rows },
                reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } });
        } });
        await store.refresh();
        let state = 'waiting_for_input';
        const card = observedCard({
            [CREATE]: () => card.count(CREATE) === 1 ? json(409, refusal({ profile_id: 'abroad' }))
                : json(200, { job_id: 'setup-next-00000002', job: { state: 'running' } }),
            [POLL]: () => json(200, snapshot(state, { harness: 'agy', profileId: 'abroad', outcome: { reason: 'command_failed' } })),
        }, { store });
        try {
            await card.ctl.start('agy', requested || 'local');
            t.mock.timers.tick(0);
            await flush();
            if (!requested) {
                await card.ctl.start('agy', ''); // Setup's Add another is an unnamed request beside the followed job.
                await store.refresh(); // The row now says that only the other job's profile is unavailable here.
                const prior = card.host.firstElementChild;
                const before = [card.calls.length, calls.length];
                await card.ctl.addAccount('agy', 'abroad');
                assert.equal(card.host.firstElementChild, prior, 'the refused Add did not replace a live card');
                assert.match(card.host.innerHTML, /data-login-cancel/);
                assert.equal(card.notes.length, 1);
                assert.match(card.notes[0], /unavailable in this location/);
                assert.deepEqual([card.calls.length, calls.length], before, 'the local refusal needed no reads or writes');
            }
            state = 'failed';
            t.mock.timers.tick(3000);
            await flush();
            assert.equal(card.count(CREATE), 1);
            assert.equal(card.count(CANCEL), 0);
            if (requested === 'abroad') {
                assert.deepEqual(calls, Array(2).fill('/api/claudexor/status'));
                assert.match(card.host.innerHTML, /Signed in, but Google refused this account in this location/);
                assert.doesNotMatch(card.host.innerHTML, /data-login-retry/);
                const prior = card.host.firstElementChild;
                await card.ctl.start('agy', requested); // An old row's gesture can't restart a refused account either.
                assert.equal(card.count(CREATE), 1);
                assert.equal(card.host.firstElementChild, prior);
            } else {
                assert.doesNotMatch(card.host.innerHTML, /Google refused|unavailable in this location/);
                assert.match(card.host.innerHTML, /data-login-retry/);
                const prior = card.host.firstElementChild;
                const before = [card.calls.length, calls.length, card.notes.length];
                await card.ctl.addAccount('agy', 'abroad');
                assert.equal(card.host.firstElementChild, prior, 'the refused Add did not replace the retry');
                assert.deepEqual([card.calls.length, calls.length, card.notes.length], [before[0], before[1], before[2] + 1]);
                await card.host.click('[data-login-retry]');
                assert.deepEqual(card.calls.at(-1).body, { harness: 'agy', login_flow: 'device_auth',
                    ...(requested ? { profile_id: requested } : {}) });
            }
        } finally { card.ctl.detach(); store.dispose(); }
    }

    let reads = 0;
    const store = createClaudexorStatusStore({ doc: fakeDoc, fetchImpl: async () => json(200, {
        daemon: { state: 'running' }, harnesses: [{ id: 'agy' }], quota: [],
        profiles: { profiles: [roster('abroad', ++reads > 1 ? 'unsupported_location' : '')] },
        reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
    }) });
    await store.refresh();
    const ordinary = observedCard({ [CREATE]: () => json(200, { job_id: 'setup-default-00000001', job: {
        state: 'failed', profileId: 'abroad', outcome: { reason: 'command_failed' },
    } }) }, { store, mode: LOGIN_CARD_COMPACT });
    try {
        await ordinary.ctl.start('agy', '');
        await flush();
        assert.deepEqual(ordinary.calls[0].body, { harness: 'agy', login_flow: 'device_auth' });
        assert.equal(reads, 2);
        assert.match(ordinary.host.innerHTML, /data-login-refusal-reason/);
        assert.doesNotMatch(ordinary.host.innerHTML, /data-login-retry/,
            'an ordinary default create still uses the job’s own resolved profile');
    } finally { ordinary.ctl.detach(); store.dispose(); }
});

test('only the requested row’s retained refusal withholds advice while following and after release', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let rosterRead = 'initial';
    let state = 'waiting_for_input';
    const store = createClaudexorStatusStore({ doc: fakeDoc, fetchImpl: async () => {
        if (rosterRead === 'failed') return json(503, { error: 'temporary status error' });
        return json(200, { daemon: { state: 'running' }, harnesses: [{ id: 'agy' }], quota: [], profiles: {
            profiles: ['requested', 'followed'].map(profileId => ({ profile: { harness_id: 'agy', profile_id: profileId },
                status: { harness_id: 'agy', profile_id: profileId, availability: 'available', verification_source: 'vendor',
                    ...(profileId === rosterRead
                        ? { verification: 'failed', verification_reason: 'unsupported_location' } : { verification: 'passed' }) } })),
        }, reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } });
    } });
    const card = observedCard({
        [CREATE]: () => card.count(CREATE) === 1 ? json(409, refusal({ profile_id: 'followed' }))
            : json(200, { job_id: 'setup-next-00000002', job: { state: 'running' } }),
        [POLL]: () => json(200, snapshot(state, { harness: 'agy', profileId: 'followed', outcome: { reason: 'command_failed' } })),
    }, { store });
    t.after(() => { card.ctl.detach(); store.dispose(); });
    await store.refresh();
    await card.ctl.start('agy', 'requested');
    t.mock.timers.tick(0);
    await flush();
    const advice = /cancel[^<]*then connect [^<]*\(requested\)/;
    const refused = /Google refused sign-in for [^<]*\(requested\)/;
    assert.match(card.host.innerHTML, advice);
    rosterRead = 'followed';
    await store.refresh({ afterCurrent: true });
    assert.match(card.host.innerHTML, advice, 'the followed account’s refusal cannot speak for the requested account');
    rosterRead = 'requested';
    await store.refresh({ afterCurrent: true });
    assert.match(card.host.innerHTML, refused);
    assert.doesNotMatch(card.host.innerHTML, advice);
    assert.match(card.host.innerHTML, /data-login-cancel/); // the refusal of A does not remove B's controls
    assert.match(card.host.innerHTML, /data-open-signin/);
    rosterRead = 'failed';
    await store.refresh({ afterCurrent: true });
    assert.match(card.host.innerHTML, refused, 'a failed roster read keeps the last known refusal');
    rosterRead = 'recovered';
    await store.refresh({ afterCurrent: true });
    assert.match(card.host.innerHTML, advice);
    assert.doesNotMatch(card.host.innerHTML, refused);
    rosterRead = 'requested';
    await store.refresh({ afterCurrent: true });
    rosterRead = 'failed';
    state = 'failed';
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(card.ctl.active.verdict.kind, 'reconciled', 'B ending does not attribute a refusal to the job');
    assert.match(card.host.innerHTML, /data-login-refusal-reason/);
    assert.doesNotMatch(card.host.innerHTML, /data-login-retry|Signed in/);
    await card.ctl.start('agy', 'requested');
    assert.equal(card.count(CREATE), 1, 'the actual handler refuses the same retained fact');
    assert.equal(card.count(CANCEL), 0);
    rosterRead = 'recovered';
    await store.refresh({ afterCurrent: true });
    assert.doesNotMatch(card.host.innerHTML, /data-login-refusal-reason/);
    await card.host.click('[data-login-retry]');
    assert.deepEqual(card.calls.at(-1).body, { harness: 'agy', login_flow: 'device_auth', profile_id: 'requested' });
});

for (const initial of ['answered', 'remembered']) test(`a confirmed Remove with an initially ${initial} roster withholds Connect again before readback`, async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const readback = deferred();
    const patch = deferred();
    let failed = false;
    let rosterRead = initial === 'remembered' ? 'failed' : 'ok';
    let readbacks = 0;
    let patched = false;
    const profile = { harness_id: 'codex', profile_id: 'codex-default' };
    const other = { ...profile, profile_id: 'work', enabled: false };
    const store = createClaudexorStatusStore({ doc: fakeDoc, fetchImpl: async (url, init = {}) => {
        if (init.method === 'PATCH') {
            if (url.endsWith('/work')) return json(200, { ok: true, harness: 'codex', profile_id: 'work', enabled: true });
            patched = true; // the engine applied Enabled; only its reply is delayed
            return patch.promise;
        }
        if (init.method === 'DELETE') return json(200, { removed: true, profile });
        if (url.includes('view=quota')) { readbacks += 1; return readback.promise; }
        const body = statusPayload(false, { catalog: 'ok', accounts: rosterRead, quota: 'ok' });
        body.profiles.profiles.push({ profile: other });
        if (rosterRead === 'failed') body.daemon.state = 'unreachable';
        body.profiles.login_capable_harnesses = ['codex'];
        body.facets = { accounts: { stale: rosterRead !== 'ok', observed_at: '2026-12-16T04:00:00Z' } };
        return failed ? json(503, { error: 'status unreachable' }) : json(200, body);
    } });
    const card = observedCard({
        [CREATE]: () => card.count(CREATE) === 1 ? json(409, refusal())
            : json(200, { job_id: 'setup-next-00000003', job: { state: 'running' } }),
        [POLL]: () => json(200, snapshot('waiting_for_input')),
        [CANCEL]: () => json(200, ended),
    }, { store });
    t.after(() => { card.ctl.detach(); store.dispose(); });
    await store.refresh();
    assert.equal(store.hasAccountRoster, initial === 'answered');
    await card.ctl.start('codex', profile.profile_id);
    t.mock.timers.tick(0);
    await flush();
    const cancelFollowed = async () => { await card.host.click('[data-login-cancel]'); await flush(); };
    if (initial === 'answered') {
        await cancelFollowed();
        assert.match(card.host.innerHTML, /data-login-retry/);
    }
    failed = true;
    await store.refresh();
    assert.equal(store.accountsKnown, false);
    assert.equal(store.snapshot.profiles.profiles[0].profile.profile_id, profile.profile_id);
    const accountFacet = store.snapshot.facets.accounts;
    const pendingEnable = initial === 'remembered' ? store.setEnabled('codex', profile.profile_id, true) : null;
    if (pendingEnable) assert.equal(patched, true, 'PATCH applied before DELETE');
    await store.removeAccount('codex', profile.profile_id);
    assert.equal(store.accountsKnown, false, 'the Remove receipt is not an accounts read');
    assert.equal(store.hasAccountRoster, initial === 'answered', 'the receipt names the row, not the roster');
    assert.equal(store.snapshot.facets.accounts, accountFacet, 'the receipt does not date an account observation');
    assert.deepEqual(store.snapshot.profiles.profiles.map(row => row.profile), [other]);
    assert.equal(readbacks, 1, 'only the row write requested readback; it is still pending');
    if (initial === 'remembered') {
        assert.match(card.host.innerHTML, /data-open-signin/);
        assert.match(card.host.innerHTML, /data-login-cancel/);
        await card.ctl.start('codex', profile.profile_id);
        assert.equal(card.count(CREATE), 1);
        assert.equal(card.count(CANCEL), 0, 'the requested account’s removal leaves the followed job alone');
        assert.match(card.notes.at(-1) || '', /no longer saved here/);
        await cancelFollowed();
        assert.equal(card.count(CANCEL), 1);
    }
    assert.match(card.host.innerHTML, /no longer saved here/);
    assert.doesNotMatch(card.host.innerHTML, /data-login-retry/);
    if (pendingEnable) {
        patch.answer(json(200, { ok: true, harness: 'codex', profile_id: profile.profile_id, enabled: true }));
        assert.equal((await pendingEnable).ok, true);
        assert.equal(store.hasAccountRoster, false, 'the delayed PATCH was not a roster read either');
        assert.match(card.host.innerHTML, /no longer saved here/);
        assert.doesNotMatch(card.host.innerHTML, /data-login-retry/);
        await card.ctl.start('codex', profile.profile_id);
        assert.equal(card.count(CREATE), 1, 'an ordinary Connect cannot recreate the removed binding');
        assert.equal((await store.setEnabled('codex', other.profile_id, true)).ok, true);
        assert.deepEqual(store.snapshot.profiles.profiles.map(row => row.profile), [{ ...other, enabled: true }]);
    }
    await card.host.click('[data-login-retry]'); // stale control from before the removal
    assert.equal(card.count(CREATE), 1);
    if (initial === 'remembered') {
        // Another client re-added the row. Only a later successful read can supersede the receipt here.
        rosterRead = 'ok';
        failed = false;
        await store.refresh({ afterCurrent: true });
        assert.match(card.host.innerHTML, /data-login-retry/);
        await card.host.click('[data-login-retry]');
        assert.equal(card.count(CREATE), 2);
        assert.deepEqual(card.calls.at(-1).body, { harness: 'codex', login_flow: 'device_auth', profile_id: profile.profile_id });
        return;
    }
    await card.ctl.start('codex', profile.profile_id); // same guard for an actual saved-account press
    assert.equal(card.count(CREATE), 1);
    await card.ctl.addAccount('codex', profile.profile_id);
    assert.equal(card.count(CREATE), 2, 'only an explicit named Add can register the removed name');
    assert.deepEqual(card.calls.at(-1).body, { harness: 'codex', login_flow: 'device_auth', profile_id: profile.profile_id });
});

for (const [reason, detail] of [['removed', /no longer saved here/], ['disabled', /is switched off/],
    ['program', /cannot be installed here/]]) {
    test(`a ${reason} requested sign-in loses only its own advice and retry until eligible again`, async (t) => {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        let blocked = false;
        const store = createClaudexorStatusStore({ doc: fakeDoc, fetchImpl: async () => {
            const body = statusPayload(false);
            if (blocked && reason === 'removed') body.profiles.profiles = [];
            if (blocked && reason === 'disabled') body.profiles.profiles[0].profile.enabled = false;
            return json(200, body);
        } });
        const card = observedCard({
            [CREATE]: () => card.count(CREATE) === 1 ? json(409, refusal())
                : json(200, { job_id: 'setup-next-00000004', job: { state: 'running' } }),
            [POLL]: () => json(200, snapshot('waiting_for_input')),
            [CANCEL]: () => json(200, ended),
        }, { store, refuseDisabled: true,
            signInWithheld: () => blocked && reason === 'program' ? 'Codex cannot be installed here.' : '' });
        t.after(() => { card.ctl.detach(); store.dispose(); });
        await store.refresh();
        await card.ctl.start('codex', 'codex-default');
        t.mock.timers.tick(0);
        await flush();
        const advice = /cancel it and then connect/i;
        assert.match(card.host.innerHTML, advice);
        blocked = true;
        if (reason === 'program') card.ctl.render(); // the host repaints after a program observation
        else await store.refresh();
        assert.match(card.host.innerHTML, detail);
        assert.doesNotMatch(card.host.innerHTML, advice);
        assert.match(card.host.innerHTML, /data-open-signin/);
        assert.match(card.host.innerHTML, /data-login-cancel/);
        await card.host.click('[data-login-cancel]');
        assert.equal(card.count(CANCEL), 1);
        assert.equal(card.count(CREATE), 1);
        assert.match(card.host.innerHTML, detail);
        assert.doesNotMatch(card.host.innerHTML, /data-login-retry|no longer blocking/);
        blocked = false;
        if (reason === 'program') card.ctl.render();
        else await store.refresh({ afterCurrent: true });
        assert.doesNotMatch(card.host.innerHTML, detail);
        assert.match(card.host.innerHTML, /data-login-retry/);
        await card.host.click('[data-login-retry]');
        assert.equal(card.count(CREATE), 2);
        assert.deepEqual(card.calls.at(-1).body, { harness: 'codex', login_flow: 'device_auth', profile_id: 'codex-default' });
    });
}

test('Advanced follows its own job through a host replacement, not a new sign-in', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let host = interactiveHost();
    const ctl = createLoginCardController({ host: () => host, store: null, fetchImpl: async (_url, init) =>
        init.method === 'DELETE' ? json(200, ended) : json(200, {
            job_id: JOB, job: { state: 'running' }, attach_command: 'synthetic-command', disclosure_native: false,
        }) });
    t.after(() => ctl.detach());
    const advanced = '[data-login-advanced]';
    await ctl.start('codex', '');
    host.querySelector(advanced).open = true;
    host = interactiveHost();
    ctl.render();
    assert.equal(host.querySelector(advanced).open, true);
    host.querySelector(advanced).open = false;
    host = interactiveHost();
    ctl.render();
    assert.equal(host.querySelector(advanced).open, false);
    host.querySelector(advanced).open = true;
    await ctl.start('codex', '');
    assert.equal(host.querySelector(advanced).open, false, 'a newly started sign-in has its own disclosure');
});

test('the first snapshot cannot mint a new reveal after the create outlived the reader moving', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const create = deferred();
    let place = 0, shown = 0;
    const card = observedCard({ [CREATE]: () => create.promise, [POLL]: () => json(200, recovery) }, {
        reveal: () => { const atPress = place; return () => { if (place === atPress) shown += 1; }; },
    });
    t.after(() => card.ctl.detach());
    const opening = card.ctl.start('codex', 'codex-default');
    await flush();
    assert.equal(card.count(CREATE), 1);
    place += 1;
    create.answer(json(409, refusal()));
    await opening;
    t.mock.timers.tick(0);
    await flush();
    assert.match(card.host.innerHTML, /data-login-reconcile/);
    assert.equal(shown, 0);
});

for (const moveAgain of [false, true]) {
    test(`a duplicate Setup press during create renews only the scroll intent (moves again: ${moveAgain})`, async (t) => {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        const create = deferred();
        let place = 0;
        const captured = [], shown = [];
        const card = observedCard({ [CREATE]: () => create.promise, [POLL]: () => json(200, snapshot('waiting_for_input')) }, {
            reveal: () => {
                const atPress = place;
                captured.push(atPress);
                return (node) => { if (place === atPress) shown.push([atPress, node]); };
            },
        });
        t.after(() => card.ctl.detach());
        const first = card.ctl.start('codex', 'codex-default');
        await flush();
        assert.match(card.host.innerHTML, /data-login-state/);
        assert.equal(card.count(CREATE), 1);
        place = 1;
        assert.equal(card.ctl.start('codex', 'codex-default'), first, 'shares the same in-flight POST');
        assert.deepEqual(captured, [0, 1]);
        assert.deepEqual(shown, [], 'Setup waits for the answer to reveal it');
        if (moveAgain) place = 2;
        create.answer(json(409, refusal()));
        await first;
        t.mock.timers.tick(0);
        await flush();
        const expected = moveAgain ? [] : [[1, card.host]];
        assert.match(card.host.innerHTML, /data-open-signin/);
        assert.deepEqual(shown, expected);
        t.mock.timers.tick(3000);
        await flush();
        assert.deepEqual(shown, expected, 'passive repaint cannot reveal again');
        assert.equal(card.count(CREATE), 1);
        assert.equal(card.count(CANCEL), 0);
    });
}

test('a same-family press queued behind Cancel cannot reveal after the reader scrolls', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const cancel = deferred();
    let place = 0;
    let shown = 0;
    const reveal = () => { const atPress = place; return () => { if (place === atPress) shown += 1; }; };
    const card = observedCard({ [CREATE]: () => json(409, refusal()), [POLL]: () => json(200, snapshot('waiting_for_input')),
        [CANCEL]: () => cancel.promise }, { reveal });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    assert.equal(shown, 1);
    const cancelling = card.host.click('[data-login-cancel]');
    await flush();
    assert.equal(card.count(CANCEL), 1);
    const queuedPress = card.ctl.start('codex', 'work');
    place += 1;
    cancel.answer(json(503, { error: 'no cancel receipt' }));
    await Promise.all([cancelling, queuedPress]);
    assert.equal(shown, 1);
    assert.equal(card.ctl.active.observed.requested.profile, 'work');
    assert.equal(card.count(CREATE), 1);
    // An explicit current Settings press already answers with its own reveal, once.
    const show = reveal();
    await card.ctl.start('codex', 'work', '', show);
    assert.equal(shown, 2);
});

test('a queued Settings opening cannot overwrite the latest command, even when the last press coalesces', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const cancel = deferred();
    let latest = 0;
    const shown = [];
    const command = () => {
        const mine = ++latest;
        let pending = true;
        return (node) => { if (pending && mine === latest) { shown.push([mine, heading(node)]); pending = false; } };
    };
    const card = observedCard({
        [CREATE]: ({ body }) => json(200, { job_id: JSON.parse(body).profile_id, job: { state: 'running' } }),
        'DELETE /api/claudexor/login/old': () => cancel.promise,
        'DELETE /api/claudexor/login/A': () => json(404, {}),
    }, { reveal: command });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'old', '', command());
    const a = card.ctl.start('codex', 'A', '', command());
    await flush();
    assert.equal(card.count('DELETE /api/claudexor/login/old'), 1);
    const b = card.ctl.start('codex', 'B', '', command());
    assert.equal(card.ctl.start('codex', 'B', '', command()), b);
    cancel.answer(json(404, {}));
    await Promise.all([a, b]);
    assert.equal(latest, 4, 'only actual presses capture commands');
    assert.deepEqual(shown.map(([id]) => id), [1, 4]);
    assert.match(shown.at(-1)[1], /\(B\)/);
    assert.deepEqual(card.calls.filter(call => call.key === CREATE).map(call => call.body.profile_id), ['old', 'A', 'B']);
});

test('a Settings conflict after waiting does not bring back the card the reader scrolled away from', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const cancel = deferred();
    let view = 0, captures = 0, shown = 0;
    const command = () => {
        captures += 1;
        const atPress = view;
        let pending = true;
        return () => { if (pending && atPress === view) { shown += 1; pending = false; } };
    };
    const card = observedCard({
        [CREATE]: () => card.count(CREATE) === 1
            ? json(200, { job_id: 'old', job: { state: 'running' } }) : json(409, refusal()),
        'DELETE /api/claudexor/login/old': () => cancel.promise,
        [POLL]: () => json(200, snapshot('waiting_for_input')),
    }, { reveal: command });
    t.after(() => card.ctl.detach());
    await card.ctl.start('codex', 'old', '', command());
    const opening = card.ctl.start('codex', 'requested', '', command());
    await flush();
    view += 1;
    cancel.answer(json(404, {}));
    await opening;
    t.mock.timers.tick(0);
    await flush();
    assert.match(card.host.innerHTML, /data-open-signin/);
    assert.equal(card.count(POLL), 1);
    assert.equal(captures, 2, 'no late command when the POST or the GET answers');
    assert.equal(shown, 1, 'only the original opening was revealed');
});

test('a cancel or reconcile answer naming another job proves nothing', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const card = observedCard({
        [CREATE]: () => json(409, refusal()),
        [POLL]: () => json(200, snapshot('waiting_for_input')),
        [CANCEL]: () => json(200, endedOther),
    });
    await card.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    await card.host.click('[data-login-cancel]');
    assert.equal(card.ctl.active.custodyStatus, 'unknown');
    assert.ok(!card.host.innerHTML.includes('no longer blocking'));
    assert.equal(card.ctl.active.envelope.job.jobId, JOB);
    card.ctl.detach();

    const recovering = observedCard({
        [CREATE]: () => json(409, refusal()),
        [POLL]: () => json(200, snapshot('waiting_for_input')),
        [CANCEL]: () => json(200, snapshot('running')),
        [`POST /api/claudexor/login/${JOB}/reconcile`]: () => json(200, endedOther),
    });
    await recovering.ctl.start('codex', 'codex-default');
    t.mock.timers.tick(0);
    await flush();
    await recovering.host.click('[data-login-cancel]');
    assert.ok(recovering.host.innerHTML.includes('data-login-reconcile'), 'a cancel that left it running asks to check again');
    assert.match(heading(recovering.host), /\(default store\)/, 'still that sign-in');
    await recovering.host.click('[data-login-reconcile]');
    assert.ok(recovering.host.innerHTML.includes('data-login-reconcile'));
    assert.ok(!recovering.host.innerHTML.includes('no longer blocking'));
    const status = await recovering.host.click('[data-login-dismiss]');
    assert.notEqual(status, 'released');
    assert.match(recovering.notes[0], /could not confirm.*stopped/);
    assert.doesNotMatch(recovering.notes[0], /finish or cancel/);
    assert.equal(recovering.count(CANCEL), 1);
    t.mock.timers.reset();
});

test('an untyped 409 without a named login keeps its ordinary error face', async () => {
    const card = observedCard({ [CREATE]: () => json(409, { error: SAID, code: 'internal_error' }) });
    await card.ctl.start('codex', 'codex-default');
    assert.match(card.host.innerHTML, /data-tone="error" data-i18n-skip>another codex login job is active/);
    assert.ok(!card.host.innerHTML.includes('data-login-observed'));
    assert.equal(card.count(POLL), 0);
});
