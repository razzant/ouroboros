// The extracted login-card CONTROLLER (phase 2 seam). The view helpers keep
// their original assertions in harness_accounts.test.js — what is new here is
// the lifecycle the Settings section used to own privately: create → poll →
// verdict, the verify-race re-check against live account status, the store
// hold that keeps the account rows moving while a login runs, and the disposer
// that must leave nothing armed.

import assert from 'node:assert/strict';
import test from 'node:test';

import {
    LOCATION_REFUSAL_SENTENCE,
    accountLoginOutcome,
    createClaudexorStatusStore,
} from '../modules/claudexor_status_store.js';
import {
    normalizeProfileName,
    profileNameSubmission,
    preserveCardFocus,
    JOB_POLL_GIVE_UP_FAILURES,
    LOGIN_CARD_COMPACT,
    LOGIN_CARD_FULL,
    LOGIN_CUSTODY_RELEASED,
    LOGIN_CUSTODY_RETAINED,
    LOGIN_CUSTODY_UNKNOWN,
    LOCATION_UNAVAILABLE_SIGNIN_NOTE,
    UNCONFIRMED_ROW_TEXT,
    UNCONFIRMED_TEXT,
    cancelLoginJob,
    createLoginCardController,
    loginCardHtml,
    loginReleaseProven,
    reconcileLoginJob,
    resolvedJobProfileId,
} from '../modules/harness_login_cards.js';

const json = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body });

function fakeHost() {
    return {
        innerHTML: '',
        contains: () => false,
        querySelector: () => null,
        querySelectorAll: () => [],
    };
}

function interactiveHost() {
    const listeners = new Map();
    return {
        innerHTML: '',
        contains: () => false,
        querySelector(selector) {
            const marker = selector.match(/\[([^\]]+)\]/)?.[1] || '';
            if (!marker || !this.innerHTML.includes(marker)) return null;
            return {
                open: false,
                addEventListener(type, callback) {
                    listeners.set(`${selector}:${type}`, type === 'input' ? value => {
                        this.value = value;
                        callback({ target: this });
                    } : callback);
                },
            };
        },
        querySelectorAll: () => [],
        click(selector) { listeners.get(`${selector}:click`)?.({ preventDefault() {} }); },
        input(selector, value) { listeners.get(`${selector}:input`)?.(value); },
        key(selector, key) { listeners.get(`${selector}:keydown`)?.({ key, preventDefault() {} }); },
    };
}

function statusPayload(loggedIn) {
    // The producer's unconditional shape (daemon/harnesses/profiles/quota) —
    // the store refuses to derive facets from anything less.
    return {
        daemon: { state: 'running', engine_version: '3.3.13', runtime: {} },
        config_dir: '/home/agent',
        harnesses: [{ id: 'codex' }],
        // The engine's bootstrap registry row for an empty family's login.
        profiles: {
            profiles: [{ profile: { harness_id: 'codex', profile_id: 'codex-default' },
                status: { verification: loggedIn ? 'passed' : 'not_run', verification_source: 'local_store' } }],
            harnessAccounts: [], accountPools: [],
        },
        quota: [],
    };
}

const flush = async () => { for (let i = 0; i < 40; i += 1) await Promise.resolve(); };

test('the controller drives create → poll → Signed in, and holds the status poll while it runs', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let jobState = 'running';
    let statusReads = 0;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => { statusReads += 1; return json(200, statusPayload(jobState === 'succeeded')); },
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    // Off-surface subscriber: only the login hold can make this store poll.
    store.subscribe(() => {}, { visible: () => false });
    assert.equal(store.polling, false);

    const host = fakeHost();
    let settled = 0;
    const ctl = createLoginCardController({
        host,
        store,
        onSettled: () => { settled += 1; },
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-1', job: { state: 'running', phase: 'awaiting_user' }, attach_command: '' });
            }
            if (url.startsWith('/api/claudexor/login/')) return json(200, { job: { state: jobState } });
            return json(404, {});
        },
    });

    await ctl.start('codex', '');
    assert.ok(host.innerHTML.includes('data-harness-identity="codex"'), 'the card rendered');
    assert.ok(host.innerHTML.includes('>Codex</span>'), 'the readable product name rendered');
    assert.ok(host.innerHTML.includes('data-login-state'), 'a live job shows the progress line');
    assert.equal(store.polling, true, 'a live login holds the shared status poll open');

    // The 3s job poll lands a still-running snapshot, then a succeeded one.
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(!host.innerHTML.includes('data-login-verdict'), 'still pending, no verdict');
    jobState = 'succeeded';
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('Signed in.'), `verified state reached: ${host.innerHTML}`);
    assert.equal(settled, 1, 'the host was told to re-render its rows');
    assert.equal(store.polling, false, 'the settled login released the poll hold');
    assert.ok(statusReads >= 1, 'the verdict refreshed the shared status');

    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('poll replaces the whole canonical envelope, preserving envelope-level device disclosure', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-device', job: { state: 'running' },
                    attach_command: 'claudexor setup attach job-device', attach_shell: 'powershell',
                    setup_login_source: 'per_harness', disclosure_native: false });
            }
            if (init.method === 'DELETE') return json(200, { job: { state: 'cancelled' } });
            return json(200, {
                job: { state: 'waiting_for_input', phase: 'awaiting_user' },
                cursor: 'c1', sequence: 2,
                deviceCode: { flow: 'chatgptDeviceCode',
                    verificationUrl: 'https://auth.example/device', userCode: 'ABCD-1234' },
            });
        },
    });
    await ctl.start('codex', '');
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(ctl.active?.envelope?.sequence, 2);
    assert.equal(ctl.active?.attachCommand, 'claudexor setup attach job-device',
        'replaceable poll envelope must not erase create-only metadata');
    assert.equal(ctl.active?.attachShell, 'powershell');
    assert.equal(ctl.active?.setupLoginSource, 'per_harness');
    assert.match(host.innerHTML, /data-open-signin/);
    assert.match(host.innerHTML, /ABCD-1234/);
    await ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('a verify-race failure is re-checked against live account status before the card says failed', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    // codex clears its auth store when a login STARTS, so the job's own
    // verification read can say "not logged in" while the vendor login is
    // succeeding. The account rows decide, not that one stale read.
    let loggedIn = false;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(loggedIn)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            // The engine resolves the empty family's login onto its row and names it.
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-2', job: { state: 'running', profileId: 'codex-default' } });
            }
            if (url.startsWith('/api/claudexor/login/')) {
                return json(200, { job: { state: 'failed', profileId: 'codex-default',
                    outcome: { reason: 'auth_not_ready' } } });
            }
            return json(404, {});
        },
    });
    await ctl.start('codex', '');
    // The account really IS logged in by the time the re-check runs.
    loggedIn = true;
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('Signed in.'),
        `the verify-race must resolve to success, not "Sign-in failed": ${host.innerHTML}`);
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('an unconfirmed re-check says unknown, never a hard failure', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-3', job: { state: 'running' } });
            }
            if (url.startsWith('/api/claudexor/login/')) {
                return json(200, { job: { state: 'failed', outcome: { reason: 'auth_not_ready' },
                    message: 'native Codex session is not logged in' } });
            }
            return json(404, {});
        },
    });
    await ctl.start('codex', '');
    t.mock.timers.tick(3000);
    await flush();
    // The bounded re-check sleeps between its attempts; drive them all.
    assert.ok(host.innerHTML.includes('Confirming the sign-in…'), 'the in-between state is shown');
    for (let i = 0; i < 4; i += 1) { t.mock.timers.tick(2500); await flush(); }
    assert.ok(host.innerHTML.includes('Could not confirm the sign-in yet'), host.innerHTML);
    // The engine's own sentence rides beside the fixed verdict text.
    assert.ok(host.innerHTML.includes('native Codex session is not logged in'), host.innerHTML);
    assert.ok(!host.innerHTML.includes('Sign-in failed'), 'an unproven verdict is never a failure');
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

// Claudexor #793, synthetic: Antigravity accounts as the engine types them. Google refusing a signed-in account where
// the engine runs is `available + failed` from `vendor` with the typed reason the gateway asks for; the engine ends
// that account's sign-in as an unproven verification whose message quotes Google.
const AGY_REFUSED = { availability: 'available', verification: 'failed', verification_source: 'vendor',
    verification_reason: 'unsupported_location', detail: LOCATION_REFUSAL_SENTENCE, last_verified_at: null };
const AGY_PASSED = { availability: 'available', verification: 'passed', verification_source: 'vendor' };
const AGY_NOT_RUN = { availability: 'available', verification: 'not_run', verification_source: 'local_store' };
const READS_OK = { catalog: 'ok', accounts: 'ok', quota: 'ok' };

function agyPayload(statuses, reads = READS_OK) {
    return {
        daemon: { state: 'running', engine_version: '3.8.0', runtime: {} },
        harnesses: [{ id: 'agy' }], quota: [], reads,
        profiles: { profiles: Object.entries(statuses).map(([id, status]) => ({
            profile: { harness_id: 'agy', profile_id: id, display_name: id, enabled: true },
            status: { harness_id: 'agy', profile_id: id, ...status } })) },
    };
}

function agyLogin(id, message = `agy profile "${id}" signed in, but the vendor refused the account: ${LOCATION_REFUSAL_SENTENCE}`) {
    return async (url, init = {}) => {
        if (url === '/api/claudexor/login' && init.method === 'POST') {
            return json(200, { job_id: `job-${id}`, job: { state: 'running', profileId: id } });
        }
        if (url.startsWith('/api/claudexor/login/')) {
            return json(200, { job: { state: 'failed', profileId: id, outcome: { reason: 'auth_not_ready' }, message } });
        }
        return json(404, {});
    };
}

const quietDoc = { hidden: false, addEventListener() {}, removeEventListener() {} };

test('a sign-in whose account Google refuses where it runs says so as its own settled outcome (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({ fetchImpl: async () => json(200, agyPayload({ abroad: AGY_REFUSED })),
        doc: quietDoc });
    store.subscribe(() => {}, { visible: () => false });
    const host = fakeHost();
    let settled = 0;
    const ctl = createLoginCardController({ host, store, fetchImpl: agyLogin('abroad'), onSettled: () => { settled += 1; } });
    await ctl.start('agy', 'abroad');
    assert.equal(store.polling, true, 'the running sign-in holds the status poll');
    t.mock.timers.tick(3000);
    await flush();
    await flush();
    const html = host.innerHTML;
    assert.match(html, /data-tone="warn" data-login-verdict>Signed in, but Google refused this account in this location\./);
    assert.ok(!html.includes('Signed in.') && !html.includes('Sign-in failed') && !html.includes('Could not confirm'), html);
    assert.ok(!html.includes('data-login-retry'), 'nothing to retry: another sign-in changes nothing');
    assert.ok(!html.includes('data-login-detail'), 'Google\'s words are the account row\'s, not repeated here');
    assert.equal(ctl.active.verdict.kind, 'refused');
    assert.equal(settled, 1);
    assert.equal(store.polling, false, 'the login hold is released');
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('a sibling\'s refusal never answers another account\'s sign-in (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, agyPayload({ abroad: AGY_REFUSED, home: AGY_NOT_RUN })), doc: quietDoc });
    const host = fakeHost();
    const ctl = createLoginCardController({ host, store,
        fetchImpl: agyLogin('home', 'agy profile "home" could not be verified within 120s of the login command completing.') });
    await ctl.start('agy', 'home');
    t.mock.timers.tick(3000);
    await flush();
    for (let i = 0; i < 4; i += 1) { t.mock.timers.tick(2500); await flush(); }
    assert.ok(host.innerHTML.includes('Could not confirm the sign-in yet'), host.innerHTML);
    assert.ok(!host.innerHTML.includes('Google refused'), 'the refusal belongs to the account it names');
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('the re-check never answers from a held, failed or discarded roster, though it said signed in before (#793)', async (t) => {
    // The roster read before the sign-in says the account passed. Once the job settles, every read fails or the host
    // discards it (it crossed the settled job: its held roster comes back marked not read), in the loop and after it.
    for (const answers of [['failed', 'failed', 'failed', 'failed'], ['failed', 'discarded', 'discarded', 'discarded']]) {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        let answer = 'ok';
        const store = createClaudexorStatusStore({ doc: quietDoc, fetchImpl: async () => (answer === 'failed'
            ? json(503, { error: 'engine unreachable' })
            : json(200, agyPayload({ abroad: AGY_PASSED },
                answer === 'discarded' ? { ...READS_OK, accounts: 'not_read' } : READS_OK))) });
        await store.refresh();
        assert.equal(accountLoginOutcome(store.snapshot, 'agy', 'abroad'), 'passed', 'held from before the sign-in');
        const host = fakeHost();
        const ctl = createLoginCardController({ host, store, fetchImpl: agyLogin('abroad',
            'agy profile "abroad" could not be verified within 120s of the login command completing.') });
        await ctl.start('agy', 'abroad');
        answer = answers[0];
        t.mock.timers.tick(3000);
        await flush();
        for (const next of answers.slice(1)) {
            answer = next;
            t.mock.timers.tick(2500);
            await flush();
        }
        t.mock.timers.tick(2500);
        await flush();
        assert.equal(accountLoginOutcome(store.snapshot, 'agy', 'abroad'), 'passed', 'the held roster still says passed');
        assert.ok(host.innerHTML.includes('Could not confirm the sign-in yet'), `${answers}: ${host.innerHTML}`);
        assert.ok(!host.innerHTML.includes('Signed in.'), `${answers}: never from a roster older than the settled job`);
        ctl.dispose();
        store.dispose();
        t.mock.timers.reset();
    }
});

test('a roster accepted after discarded ones answers the re-check (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    // Not signed in before; the discarded answer lists the login but is the host's held memory, not a read.
    let answer = 'before';
    const store = createClaudexorStatusStore({ doc: quietDoc, fetchImpl: async () => json(200,
        agyPayload({ abroad: answer === 'before' ? AGY_NOT_RUN : AGY_PASSED },
            answer === 'discarded' ? { ...READS_OK, accounts: 'not_read' } : READS_OK)) });
    await store.refresh();
    const host = fakeHost();
    const ctl = createLoginCardController({ host, store, fetchImpl: agyLogin('abroad', 'not verified yet') });
    await ctl.start('agy', 'abroad');
    answer = 'discarded';
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('Confirming the sign-in…'), host.innerHTML);
    answer = 'ok';
    t.mock.timers.tick(2500);
    await flush();
    assert.ok(host.innerHTML.includes('Signed in.'), host.innerHTML);
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('Google\'s refusal is a settled fact in either card mode: no Try again, no repeated engine sentence (#793)', () => {
    const active = {
        harness: 'agy', profile: 'abroad', startedAtMs: 0, error: '', confirming: false,
        verdict: { kind: 'refused', reason: 'auth_not_ready' },
        envelope: { job: { state: 'failed', profileId: 'abroad', outcome: { reason: 'auth_not_ready' },
            message: `agy profile "abroad" signed in, but the vendor refused the account: ${LOCATION_REFUSAL_SENTENCE}` } },
    };
    for (const mode of [LOGIN_CARD_FULL, LOGIN_CARD_COMPACT]) {
        const html = loginCardHtml(active, 999999, { mode });
        assert.ok(html.includes('Signed in, but Google refused this account in this location.'), `${mode}: ${html}`);
        assert.ok(!html.includes('data-login-retry'), `${mode}: nothing to retry`);
        assert.ok(!html.includes('data-login-detail') && !html.includes('data-login-state'), `${mode}: one sentence`);
    }
    // The same job left unconfirmed keeps the compact retry and the engine's own sentence, as before.
    const unconfirmed = { ...active, verdict: { kind: 'unconfirmed', reason: 'auth_not_ready' } };
    assert.ok(loginCardHtml(unconfirmed, 999999, { mode: LOGIN_CARD_COMPACT }).includes('data-login-retry'));
    assert.ok(loginCardHtml(unconfirmed, 999999).includes('data-login-detail'));
});

test('a later read typing Google\'s refusal leaves a failed or unconfirmed card no Try again or Refresh, claiming nothing (#793)', () => {
    const settled = (verdict) => ({ harness: 'agy', profile: 'abroad', startedAtMs: 0, error: '', confirming: false, verdict,
        envelope: { job: { state: 'failed', profileId: 'abroad', outcome: { reason: verdict.reason },
            message: 'agy login exited with status 1' } } });
    const unconfirmed = settled({ kind: 'unconfirmed', reason: 'auth_not_ready' });
    const failed = settled({ kind: 'failure', reason: 'command_failed' });
    const unavailable = settled({ kind: 'unavailable', reason: 'job_absent' });
    for (const mode of [LOGIN_CARD_FULL, LOGIN_CARD_COMPACT]) {
        for (const active of [unconfirmed, failed, unavailable]) {
            const html = loginCardHtml(active, 999999, { mode, refused: true });
            assert.ok(!/Refresh|Try again|data-login-retry/.test(html), `${mode} ${active.verdict.kind}: ${html}`);
            assert.ok(!html.includes('Signed in') && !html.includes('Google refused'), `${mode} ${active.verdict.kind}: no new claim`);
        }
        assert.ok(loginCardHtml(unconfirmed, 999999, { mode, refused: true }).includes(UNCONFIRMED_ROW_TEXT), mode);
        assert.ok(loginCardHtml(failed, 999999, { mode, refused: true }).includes('Sign-in failed — command failed.'), mode);
    }
    assert.ok(loginCardHtml(failed, 999999, { refused: true }).includes('agy login exited with status 1'), 'its own words stay');
    // Without such a read the advice stands as before.
    assert.ok(loginCardHtml(unconfirmed, 999999).includes(UNCONFIRMED_TEXT));
    assert.ok(loginCardHtml(failed, 999999, { mode: LOGIN_CARD_COMPACT }).includes('data-login-retry'));
    assert.ok(loginCardHtml(unavailable, 999999).includes('Refresh the account status before trying again.'));
});

test('beside Google\'s refusal the engine\'s whole sentence stays the job\'s record under past-tense Details, never advice (#793)', () => {
    // Claudexor's own words for two endings of this sign-in (setup-login-completion.ts, setup-runner-outcome.ts): its
    // verification ran out and advises a recheck, or its terminal transport failed and advises the external terminal.
    const endings = [
        [{ kind: 'unconfirmed', reason: 'auth_not_ready' }, {}, 'recheck Harness Doctor before retrying',
            'agy profile "abroad" could not be verified within 120s of the login command completing. '
            + 'The sign-in itself may still have succeeded — recheck Harness Doctor before retrying.'],
        [{ kind: 'failure', reason: 'command_failed' }, { nativeCommand: { errorCode: 'terminal_transport_failed' } },
            'use the external-terminal flow', 'agy terminal transport failed after the vendor command started; use the external-terminal flow.'],
    ];
    for (const [verdict, more, advice, message] of endings) {
        const active = { harness: 'agy', profile: 'abroad', startedAtMs: 0, error: '', confirming: false, verdict,
            envelope: { job: { state: 'failed', profileId: 'abroad', outcome: { reason: verdict.reason }, ...more, message } } };
        const html = loginCardHtml(active, 999999, { refused: true });
        const record = html.match(/<details class="harness-advanced" data-login-engine-said><summary>Earlier sign-in details<\/summary><p data-i18n-skip>([^<]*)<\/p><\/details>/);
        assert.ok(record && record[1].includes(advice), `kept whole, collapsed: ${html}`);
        assert.ok(!html.replace(record[0], '').includes(advice) && !html.includes('data-login-detail'), html);
        assert.ok(!html.includes('data-login-external-terminal'), 'nor offered as an action');
        assert.ok(!loginCardHtml(active, 999999, { mode: LOGIN_CARD_COMPACT, refused: true }).includes(advice));
        // Without such a read the sentence is the card's visible detail, as before.
        const before = loginCardHtml(active, 999999);
        assert.ok(before.includes('data-login-detail') && before.includes(advice) && !before.includes('Earlier sign-in details'), before);
    }
    // The card's own sentence about losing contact with its job advises nothing: it stays in view.
    const lost = { harness: 'agy', profile: 'abroad', startedAtMs: 0, error: '', confirming: false,
        envelope: { job: { state: 'running', profileId: 'abroad' } }, verdict: { kind: 'unconfirmed',
            reason: 'job_poll_lost_contact' } };
    assert.match(loginCardHtml(lost, 999999, { refused: true }), /data-login-detail data-i18n-fmt>/);
});

test('beside Google\'s refusal a card no longer following its job offers none of its last instructions; Close stays (#793)', () => {
    // Antigravity's sign-in as the engine discloses it while the job waits: a link with an optional pasted code.
    const waiting = { job: { state: 'waiting_for_input', phase: 'awaiting_user', profileId: 'abroad' },
        deviceCode: { flow: 'oauth_url_input', verificationUrl: 'https://accounts.google.com/o/oauth2/auth', userCode: '' } };
    const base = { harness: 'agy', profile: 'abroad', startedAtMs: 1, error: '', confirming: false };
    // The card lost contact with its job while holding that link, or the job behind a terminal command is gone.
    const lost = { ...base, envelope: waiting, verdict: { kind: 'unconfirmed', reason: 'job_poll_lost_contact' } };
    const gone = { ...base, transport: 'client_pty', attachCommand: 'claudexor setup attach job-abroad', absent: true,
        envelope: { job: { state: 'running', profileId: 'abroad' } }, verdict: { kind: 'unavailable', reason: 'job_absent' } };
    const offers = ['data-open-signin', 'data-copy-signin-link', 'data-code-entry', 'data-login-external-command',
        'data-attach-command', 'data-copy-attach', 'data-login-advanced'];
    const shown = (html) => offers.filter((bit) => html.includes(bit));
    for (const mode of [LOGIN_CARD_FULL, LOGIN_CARD_COMPACT]) {
        for (const active of [lost, gone]) {
            assert.notDeepEqual(shown(loginCardHtml(active, 999999, { mode })), [], `${mode}: offered before the refusal`);
            const html = loginCardHtml(active, 999999, { mode, refused: true });
            assert.deepEqual(shown(html), [], `${mode} ${active.verdict.kind}: ${html}`);
            assert.ok(html.includes(LOCATION_UNAVAILABLE_SIGNIN_NOTE), `${mode} ${active.verdict.kind}: says why`);
            assert.ok(mode === LOGIN_CARD_COMPACT || html.includes('data-login-dismiss'), 'Close stays');
        }
        assert.ok(loginCardHtml(lost, 999999, { mode, refused: true }).includes(UNCONFIRMED_ROW_TEXT), mode);
    }
    // A Close the daemon never confirmed leaves no verdict: that job may still run, so its command stays.
    const unclosed = { ...gone, absent: false, verdict: null,
        error: 'Could not cancel this sign-in — it may still be running. Try dismissing again once the daemon is reachable.' };
    assert.ok(loginCardHtml(unclosed, 999999, { refused: true }).includes('data-attach-command'));
});

test('a failed sign-in learns Google\'s refusal only from a roster read after it, and loses it again on recovery (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let answer = { reads: READS_OK, status: { availability: 'unavailable', verification: 'failed', verification_source: 'vendor',
        detail: 'Session expired.' } };
    const store = createClaudexorStatusStore({ doc: quietDoc,
        fetchImpl: async () => json(200, agyPayload({ abroad: answer.status }, answer.reads)) });
    await store.refresh();
    const host = fakeHost();
    const ctl = createLoginCardController({ host, store, mode: LOGIN_CARD_COMPACT, fetchImpl: async (url, init = {}) => {
        if (url === '/api/claudexor/login' && init.method === 'POST') {
            return json(200, { job_id: 'job-cmd', job: { state: 'running', profileId: 'abroad' } });
        }
        if (url.startsWith('/api/claudexor/login/')) {
            return json(200, { job: { state: 'failed', profileId: 'abroad', outcome: { reason: 'command_failed' },
                message: 'agy login exited with status 1' } });
        }
        return json(404, {});
    } });
    await ctl.start('agy', 'abroad');
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('Sign-in failed — command failed.'), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-retry'), 'an ordinary failure keeps its retry');
    // A discarded answer listing the refusal is the host's held memory, not a read: nothing changes.
    answer = { reads: { ...READS_OK, accounts: 'not_read' }, status: AGY_REFUSED };
    await store.refresh();
    await flush();
    assert.ok(host.innerHTML.includes('data-login-retry'), host.innerHTML);
    answer = { reads: READS_OK, status: AGY_REFUSED };
    await store.refresh();
    await flush();
    assert.ok(!host.innerHTML.includes('data-login-retry'), `a typed refusal leaves nothing to retry: ${host.innerHTML}`);
    assert.ok(host.innerHTML.includes('Sign-in failed — command failed.') && !host.innerHTML.includes('Signed in'),
        'the command still failed; the card claims no success');
    answer = { reads: READS_OK, status: AGY_PASSED };
    await store.refresh();
    await flush();
    assert.ok(host.innerHTML.includes('data-login-retry'), 'a recovered account is no longer said to be refused');
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('an unconfirmed sign-in stops advising Refresh once a later accepted read types Google\'s refusal (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let answer = 'before';
    const store = createClaudexorStatusStore({ doc: quietDoc, fetchImpl: async () => (answer === 'failed'
        ? json(503, { error: 'engine unreachable' })
        : json(200, agyPayload({ abroad: answer === 'refused' ? AGY_REFUSED : AGY_NOT_RUN }))) });
    await store.refresh();
    const host = fakeHost();
    const ctl = createLoginCardController({ host, store, fetchImpl: agyLogin('abroad',
        'agy profile "abroad" could not be verified within 120s of the login command completing.') });
    await ctl.start('agy', 'abroad');
    answer = 'failed';
    t.mock.timers.tick(3000);
    await flush();
    for (let i = 0; i < 4; i += 1) { t.mock.timers.tick(2500); await flush(); }
    assert.ok(host.innerHTML.includes(UNCONFIRMED_TEXT), host.innerHTML);
    answer = 'refused';
    await store.refresh();
    await flush();
    assert.ok(host.innerHTML.includes(UNCONFIRMED_ROW_TEXT), host.innerHTML);
    assert.ok(!host.innerHTML.includes('Refresh') && !host.innerHTML.includes('Signed in'), host.innerHTML);
    assert.ok(host.innerHTML.includes('could not be verified within 120s'), 'the engine\'s own sentence stays');
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('a command_failed sign-in whose settle crosses an in-flight read queues a post-verdict read and drops retry on refusal (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const expired = { availability: 'unavailable', verification: 'failed', verification_source: 'vendor',
        detail: 'Session expired.' };
    let statusCalls = 0;
    let creates = 0;
    let releaseGate = () => {};
    const gate = new Promise((resolve) => { releaseGate = resolve; });
    const store = createClaudexorStatusStore({
        doc: quietDoc,
        fetchImpl: async () => {
            statusCalls += 1;
            if (statusCalls === 2) {
                await gate;
                return json(200, agyPayload({ abroad: expired }));
            }
            return json(200, agyPayload({ abroad: statusCalls >= 3 ? AGY_REFUSED : expired }));
        },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host,
        store,
        mode: LOGIN_CARD_COMPACT,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                creates += 1;
                return json(200, { job_id: 'job-cmd', job: { state: 'running', profileId: 'abroad' } });
            }
            if (url.startsWith('/api/claudexor/login/')) {
                return json(200, { job: { state: 'failed', profileId: 'abroad', outcome: { reason: 'command_failed' },
                    message: 'agy login exited with status 1' } });
            }
            return json(404, {});
        },
    });
    t.after(() => { ctl.detach(); store.dispose(); t.mock.timers.reset(); });
    await store.refresh();
    await ctl.start('agy', 'abroad');
    const inflight = store.refresh();
    await flush();
    assert.equal(statusCalls, 2, 'the pre-verdict status read is in flight');
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('Sign-in failed — command failed.'), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-retry'), 'retry stays until a post-verdict read confirms refusal');
    assert.equal(creates, 1);
    releaseGate();
    await inflight;
    await flush();
    assert.equal(statusCalls, 3, 'announceSettled queued a follow-up read after the in-flight one');
    assert.ok(!host.innerHTML.includes('data-login-retry') && !host.innerHTML.includes('Try again'),
        `retry advice disappears once the post-verdict read types Google's refusal: ${host.innerHTML}`);
    assert.ok(host.innerHTML.includes('Sign-in failed — command failed.') && !host.innerHTML.includes('Signed in'),
        'the failed command stays failed with no false success');
    assert.equal(creates, 1, 'no extra sign-in attempt was started');
    await ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('a 409 create failure drops Try again on a fresh targeted refusal via the store listener and restores it on recovery (#793)', async (t) => {
    const expired = { availability: 'unavailable', verification: 'failed', verification_source: 'vendor',
        detail: 'Session expired.' };
    const proseOnly = { availability: 'unavailable', verification: 'failed', verification_source: 'vendor',
        detail: LOCATION_REFUSAL_SENTENCE };
    const staleRefused = { ...AGY_REFUSED, stale: true };
    let statusMode = 'expired';
    let releasePreError = () => {};
    const preErrorGate = new Promise((resolve) => { releasePreError = resolve; });
    const store = createClaudexorStatusStore({
        doc: quietDoc,
        fetchImpl: async () => {
            if (statusMode === 'inflight_refused') {
                await preErrorGate;
                return json(200, agyPayload({ abroad: AGY_REFUSED, home: expired }));
            }
            if (statusMode === 'discarded') {
                return json(200, agyPayload({ abroad: AGY_REFUSED, home: expired }, { ...READS_OK, accounts: 'not_read' }));
            }
            const byMode = {
                expired: { abroad: expired, home: expired },
                prose_only: { abroad: proseOnly, home: expired },
                stale_refused: { abroad: staleRefused, home: expired },
                sibling_refused: { abroad: expired, home: AGY_REFUSED },
                refused: { abroad: AGY_REFUSED, home: expired },
                passed: { abroad: AGY_PASSED, home: expired },
            };
            return json(200, agyPayload(byMode[statusMode]));
        },
    });
    const host = interactiveHost();
    let creates = 0;
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                creates += 1;
                return json(409, { error: 'fixture error' });
            }
            return json(404, {});
        },
    });
    t.after(() => { ctl.detach(); store.dispose(); });

    await store.refresh();
    statusMode = 'inflight_refused';
    const inflight = store.refresh();
    await flush();
    await ctl.start('agy', 'abroad');
    assert.ok(host.innerHTML.includes('fixture error'), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-retry') && host.innerHTML.includes('Try again'), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-dismiss'), 'dismissal stays available');

    // A pre-error in-flight read completing afterwards with unsupported_location does not count as fresh.
    releasePreError();
    await inflight;
    await flush();
    assert.equal(accountLoginOutcome(store.snapshot, 'agy', 'abroad'), 'refused');
    assert.ok(host.innerHTML.includes('data-login-retry'), 'pre-error in-flight read must not suppress retry');

    // Discarded, prose-only, stale, and sibling-only reads keep Try again.
    for (const next of ['discarded', 'prose_only', 'stale_refused', 'sibling_refused']) {
        statusMode = next;
        await store.refresh({ afterCurrent: true });
        await flush();
        assert.ok(host.innerHTML.includes('data-login-retry'), `${next}: retry stays`);
        assert.ok(!host.innerHTML.includes('data-login-refusal-reason'), `${next}: no false refusal note`);
    }

    // A fresh targeted refusal suppresses Try again, explains why, and preserves the real error + Close.
    statusMode = 'refused';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.equal(accountLoginOutcome(store.snapshot, 'agy', 'abroad'), 'refused');
    assert.ok(host.innerHTML.includes('fixture error'), 'real 409 error stays');
    assert.ok(!host.innerHTML.includes('data-login-retry') && !host.innerHTML.includes('Try again'), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-refusal-reason')
        && host.innerHTML.includes(LOCATION_UNAVAILABLE_SIGNIN_NOTE), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-dismiss'), 'Close stays available');
    assert.equal(creates, 1);

    // Recovery via the store listener restores Try again and clears the refusal note.
    statusMode = 'passed';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(host.innerHTML.includes('data-login-retry') && host.innerHTML.includes('Try again'), host.innerHTML);
    assert.ok(!host.innerHTML.includes('data-login-refusal-reason'), host.innerHTML);
    assert.ok(host.innerHTML.includes('fixture error'));

    statusMode = 'refused';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(!host.innerHTML.includes('data-login-retry'));
    host.click('[data-login-dismiss]');
    await flush();
    assert.equal(host.innerHTML, '', 'Close still dismisses cleanly');
});

test('a reconciled termination_unconfirmed login keeps Check again in recovery, drops Connect again on fresh refusal, and restores it on recovery (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const expired = { availability: 'unavailable', verification: 'failed', verification_source: 'vendor',
        detail: 'Session expired.' };
    let answer = 'expired';
    let creates = 0;
    const store = createClaudexorStatusStore({
        doc: quietDoc,
        fetchImpl: async () => json(200, agyPayload({
            abroad: answer === 'refused' ? AGY_REFUSED : answer === 'passed' ? AGY_PASSED : expired,
            home: expired,
        })),
    });
    const host = interactiveHost();
    const makeCtl = () => createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                creates += 1;
                const profileId = JSON.parse(init.body).profile_id;
                return json(200, { job_id: `job-${creates}`, job: { state: 'running', profileId } });
            }
            if (url.endsWith('/reconcile')) {
                return json(200, {
                    job: {
                        state: 'interrupted_unknown',
                        outcome: { reason: 'termination_unconfirmed' },
                        terminationReconciliation: { status: 'empty' },
                    },
                });
            }
            return json(200, {
                job: { state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' } },
            });
        },
    });
    const ctl = makeCtl();
    t.after(() => { ctl.detach(); store.dispose(); t.mock.timers.reset(); });

    await store.refresh();
    await ctl.start('agy', 'abroad');
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('data-login-reconcile') && host.innerHTML.includes('Check again'));
    assert.ok(host.innerHTML.includes('data-login-dismiss'));

    const reconciled = await ctl.reconcile(ctl.active);
    assert.equal(reconciled.status, LOGIN_CUSTODY_RELEASED);
    assert.ok(host.innerHTML.includes('data-login-retry') && host.innerHTML.includes('Connect again'), host.innerHTML);
    assert.match(host.innerHTML, /no longer blocking/);

    answer = 'refused';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.equal(accountLoginOutcome(store.snapshot, 'agy', 'abroad'), 'refused');
    assert.ok(!host.innerHTML.includes('data-login-retry') && !host.innerHTML.includes('Connect again'), host.innerHTML);
    assert.ok(host.innerHTML.includes('The previous sign-in process has stopped.'), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-refusal-reason')
        && host.innerHTML.includes(LOCATION_UNAVAILABLE_SIGNIN_NOTE), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-dismiss'));
    assert.equal(creates, 1);

    answer = 'passed';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(host.innerHTML.includes('data-login-retry') && host.innerHTML.includes('Connect again'), host.innerHTML);
    assert.match(host.innerHTML, /no longer blocking/);
    assert.ok(!host.innerHTML.includes('data-login-refusal-reason'), host.innerHTML);
    host.click('[data-login-dismiss]');
    await flush();
    assert.equal(host.innerHTML, '');
    ctl.detach();

    // Fresh refusal observed while still in recovery keeps Check again, then suppresses Connect again once released;
    // another profile (home) on the same store retains its Connect again control.
    const ctl2 = makeCtl();
    t.after(() => ctl2.detach());
    answer = 'refused';
    await ctl2.start('agy', 'abroad');
    t.mock.timers.tick(3000);
    await flush();
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(host.innerHTML.includes('data-login-reconcile') && host.innerHTML.includes('Check again'),
        'unresolved custody keeps reconciliation control even when refused');
    assert.ok(host.innerHTML.includes('data-login-dismiss'));
    await ctl2.reconcile(ctl2.active);
    assert.ok(!host.innerHTML.includes('data-login-retry') && !host.innerHTML.includes('Connect again'));
    assert.ok(host.innerHTML.includes('data-login-refusal-reason'));
    host.click('[data-login-dismiss]');
    await flush();

    await ctl2.start('agy', 'home');
    t.mock.timers.tick(3000);
    await flush();
    await ctl2.reconcile(ctl2.active);
    assert.ok(host.innerHTML.includes('data-login-retry') && host.innerHTML.includes('Connect again'),
        'other profile retains Connect again');
    ctl2.detach();
});

test('external terminal continuation is suppressed on fresh typed refusal and restored on recovery (#793)', async () => {
    const expired = { availability: 'unavailable', verification: 'failed', verification_source: 'vendor',
        detail: 'Session expired.' };
    let answer = 'expired';
    const store = createClaudexorStatusStore({
        doc: quietDoc,
        fetchImpl: async () => json(200, agyPayload({
            abroad: answer === 'refused' ? AGY_REFUSED : answer === 'passed' ? AGY_PASSED : expired,
        })),
    });
    const host = interactiveHost();
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(409, {
                    error: 'terminal helper unavailable',
                    code: 'terminal_transport_unavailable',
                    required_actions: ['use_external_terminal'],
                });
            }
            return json(404, {});
        },
    });
    await store.refresh();
    await ctl.start('agy', 'abroad');
    assert.ok(host.innerHTML.includes('data-login-external-terminal'), host.innerHTML);
    assert.ok(host.innerHTML.includes('terminal helper unavailable'));

    answer = 'refused';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(!host.innerHTML.includes('data-login-external-terminal')
        && !host.innerHTML.includes('Continue in external terminal'), host.innerHTML);
    assert.ok(host.innerHTML.includes('terminal helper unavailable'));
    assert.ok(host.innerHTML.includes('data-login-refusal-reason'));
    assert.ok(host.innerHTML.includes('data-login-dismiss'));

    answer = 'passed';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(host.innerHTML.includes('data-login-external-terminal'), host.innerHTML);
    assert.ok(!host.innerHTML.includes('data-login-refusal-reason'));

    // Durable nativeCommand terminal receipt during recovery still keeps Check again while hiding external terminal.
    const recoveryHtml = loginCardHtml({
        harness: 'agy', profile: 'abroad', startedAtMs: 0, error: '', confirming: false,
        verdict: { kind: 'recovery', reason: 'termination_unconfirmed' },
        envelope: { job: { state: 'interrupted_unknown', profileId: 'abroad',
            outcome: { reason: 'termination_unconfirmed' },
            nativeCommand: { errorCode: 'terminal_transport_failed' } } },
    }, 999999, { refused: true });
    assert.ok(recoveryHtml.includes('data-login-reconcile'));
    assert.ok(recoveryHtml.includes('data-login-dismiss'));
    assert.ok(!recoveryHtml.includes('data-login-external-terminal'));
    assert.ok(recoveryHtml.includes('data-login-refusal-reason'));

    ctl.detach();
    store.dispose();
});

// A running agy sign-in whose Close the daemon never confirmed, then a roster read typing Google's refusal: that read
// is newer than the cancel-failure face it answers, and later roster reads hang until `releaseGate` (#793).
async function cancelFailedAgyCard(t, poll) {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let status = 'not_run';
    let releaseGate = () => {};
    const gate = new Promise((resolve) => { releaseGate = resolve; });
    const store = createClaudexorStatusStore({ doc: quietDoc, fetchImpl: async () => {
        if (status === 'gated') await gate;
        return json(200, agyPayload({ abroad: status === 'not_run' ? AGY_NOT_RUN : AGY_REFUSED }));
    } });
    const host = fakeHost();
    const seen = { settled: 0, deletes: 0, poll: 'running' };
    const ctl = createLoginCardController({ host, store, onSettled: () => { seen.settled += 1; },
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-abroad', job: { state: 'running', profileId: 'abroad' } });
            }
            if (init.method === 'DELETE') { seen.deletes += 1; return json(503, { error: 'daemon down' }); }
            if (seen.poll === 'running') return json(200, { job: { state: 'running', profileId: 'abroad' } });
            return json(seen.poll === 'gone' ? 404 : 503, { error: 'daemon down' });
        } });
    t.after(() => { ctl.detach(); store.dispose(); t.mock.timers.reset(); });
    await store.refresh();
    await ctl.start('agy', 'abroad');
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(await ctl.close(ctl.active), LOGIN_CUSTODY_UNKNOWN);
    assert.ok(host.innerHTML.includes('Could not cancel this sign-in'), host.innerHTML);
    status = 'refused';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(host.innerHTML.includes('data-login-refusal-reason'), `the read answers the cancel note: ${host.innerHTML}`);
    status = 'gated';
    seen.poll = poll;
    return { host, ctl, seen, releaseGate };
}

test('a 404 after an unproven Close dates the unavailable face afresh: a read between them proves nothing after it (#793)', async (t) => {
    const { host, ctl, seen, releaseGate } = await cancelFailedAgyCard(t, 'gone');
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('no longer available. Refresh the account status before trying again.'), host.innerHTML);
    assert.ok(!host.innerHTML.includes('Could not cancel') && !host.innerHTML.includes('data-login-refusal-reason'));
    assert.equal(ctl.active.custodyStatus, LOGIN_CUSTODY_RELEASED);
    assert.equal(seen.settled, 1);
    releaseGate();
    for (let i = 0; i < 3; i += 1) await flush();
    assert.ok(host.innerHTML.includes('no longer available.') && !host.innerHTML.includes('Refresh'),
        `a roster read begun after the outcome types the refusal: ${host.innerHTML}`);
    assert.equal(seen.deletes, 1);
});

test('lost contact after an unproven Close is the unconfirmed verdict, never the cancel note\'s Try again, dated afresh (#793)', async (t) => {
    const { host, ctl, seen, releaseGate } = await cancelFailedAgyCard(t, 'down');
    for (let i = 0; i < 12; i += 1) { t.mock.timers.tick(30000); await flush(); }
    assert.ok(host.innerHTML.includes(UNCONFIRMED_TEXT) && host.innerHTML.includes('Lost contact with the sign-in job'),
        host.innerHTML);
    assert.ok(!host.innerHTML.includes('Could not cancel') && !host.innerHTML.includes('data-login-retry'), host.innerHTML);
    assert.equal(ctl.active.custodyStatus, LOGIN_CUSTODY_UNKNOWN, 'the unproven cancel stays unknown custody');
    assert.equal(seen.settled, 1);
    releaseGate();
    for (let i = 0; i < 3; i += 1) await flush();
    assert.ok(host.innerHTML.includes(UNCONFIRMED_ROW_TEXT) && !host.innerHTML.includes('Refresh'), host.innerHTML);
    assert.equal(seen.deletes, 1);
    assert.equal(ctl.detach(), LOGIN_CUSTODY_UNKNOWN, 'a later Close or detach still knows nothing proved release');
});

test('a sign-in the card lost contact with keeps its link until a later read types Google\'s refusal; Close still cancels it (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let status = AGY_NOT_RUN;
    let accountsRead = 'ok';
    const store = createClaudexorStatusStore({ doc: quietDoc, fetchImpl: async () =>
        json(200, agyPayload({ abroad: status }, { ...READS_OK, accounts: accountsRead })) });
    const host = interactiveHost();
    const seen = { down: false, deletes: 0, inputs: 0 };
    const ctl = createLoginCardController({ host, store, fetchImpl: async (url, init = {}) => {
        if (url === '/api/claudexor/login' && init.method === 'POST') {
            return json(200, { job_id: 'job-abroad', job: { state: 'running', profileId: 'abroad' } });
        }
        if (url.endsWith('/input')) { seen.inputs += 1; return json(200, {}); }
        if (init.method === 'DELETE') { seen.deletes += 1; return json(200, { job: { state: 'cancelled', profileId: 'abroad' } }); }
        if (seen.down) return json(503, { error: 'daemon down' });
        return json(200, { job: { state: 'waiting_for_input', phase: 'awaiting_user', profileId: 'abroad' },
            deviceCode: { flow: 'oauth_url_input', verificationUrl: 'https://accounts.google.com/o/oauth2/auth', userCode: '' } });
    } });
    t.after(() => { ctl.detach(); store.dispose(); t.mock.timers.reset(); });
    await store.refresh();
    await ctl.start('agy', 'abroad');
    t.mock.timers.tick(3000);
    await flush();
    status = AGY_REFUSED;
    await store.refresh({ afterCurrent: true }); // Earlier roster fact cannot describe this job's later loss of contact.
    accountsRead = 'failed';
    seen.down = true;
    for (let i = 0; i < 12; i += 1) { t.mock.timers.tick(30000); await flush(); }
    assert.ok(host.innerHTML.includes('Lost contact with the sign-in job'), host.innerHTML);
    assert.equal(accountLoginOutcome(store.snapshot, 'agy', 'abroad'), 'refused', 'the roster still carries the earlier refusal');
    assert.ok(host.innerHTML.includes('data-open-signin') && host.innerHTML.includes('data-code-entry'), 'no refusal after give-up: usable steps stay');
    host.input('[data-login-code-input]', 'synthetic-code');
    accountsRead = 'ok';
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(!host.innerHTML.includes('data-open-signin') && !host.innerHTML.includes('data-code-entry'), host.innerHTML);
    assert.ok(host.innerHTML.includes(UNCONFIRMED_ROW_TEXT) && host.innerHTML.includes(LOCATION_UNAVAILABLE_SIGNIN_NOTE), host.innerHTML);
    host.click('[data-login-code-submit]'); // The fake keeps the old listener even after its control is gone.
    assert.equal(seen.inputs, 0);
    host.click('[data-login-dismiss]');
    await flush();
    await flush();
    assert.equal(seen.deletes, 1, 'Close still cancels the job the card no longer follows');
    assert.equal(host.innerHTML, '');
});

for (const code of ['', 'setup_input_already_submitted', 'setup_input_not_applicable']) {
    test(`manual OAuth input after lost contact follows the same ordinary job (${code || 'accepted'})`,
        t => checkOAuthInputAfterLostContact(t, code));
}

async function checkOAuthInputAfterLostContact(t, code) {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let state = 'down';
    let reply;
    let reads = 0;
    let creates = 0;
    const codePath = '/api/claudexor/login/job-oauth/input';
    const inputs = [];
    const host = interactiveHost();
    const ctl = createLoginCardController({ host, store: null, fetchImpl: async (url, init = {}) => {
        if (url === '/api/claudexor/login') {
            creates += 1;
            return json(200, { job_id: 'job-oauth', job: { state: 'waiting_for_input' },
                deviceCode: { flow: 'oauth_url_input', verificationUrl: 'https://example.test/sign-in' } });
        }
        if (url === codePath) {
            inputs.push([init.method, JSON.parse(init.body)]);
            return new Promise(resolve => { reply = resolve; });
        }
        assert.equal(url, '/api/claudexor/login/job-oauth');
        assert.equal(init.method, undefined);
        reads += 1;
        return state === 'down' ? json(503, {}) : json(200, { job: { state } });
    } });
    t.after(() => ctl.detach());
    await ctl.start('claude', '');
    const field = '[data-login-code-input]';
    const button = '[data-login-code-submit]';
    host.input(field, 'synthetic-code');
    host.click(button);
    for (let i = 0; i < 12; i += 1) { t.mock.timers.tick(30000); await flush(); }
    assert.equal(reads, JOB_POLL_GIVE_UP_FAILURES);
    assert.equal(ctl.active.verdict.reason, 'job_poll_lost_contact');
    assert.match(host.innerHTML, /data-login-code-submit disabled/);
    reply(json(503, { error: 'temporary input refusal' }));
    await flush();
    assert.match(host.innerHTML, /temporary input refusal/);
    assert.match(host.innerHTML, /data-login-code-submit>/, 'settling the in-flight input re-enables Submit');
    t.mock.timers.tick(30000);
    await flush();
    assert.equal(reads, JOB_POLL_GIVE_UP_FAILURES, 'a refusal does not restart polling');
    host.key(field, 'Enter');
    host.click(button);
    assert.deepEqual(inputs, Array(2).fill(['POST', { value: 'synthetic-code' }]), 'one request per intentional submission to the old job');
    state = 'succeeded';
    reply(code ? json(409, { code }) : json(200, {}));
    await flush();
    assert.match(host.innerHTML, /data-login-code-submit disabled/);
    assert.equal(ctl.active.inputBusy, false);
    assert.equal(ctl.active.inputSent, true);
    host.key(field, 'Enter');
    assert.equal(inputs.length, 2, 'no new POST after an irrevocable input reply');
    t.mock.timers.tick(0);
    await flush();
    assert.equal(creates, 1);
    assert.equal(reads, JOB_POLL_GIVE_UP_FAILURES + 1);
    assert.equal(ctl.active.verdict.kind, 'success');
    assert.doesNotMatch(host.innerHTML, /data-login-code-submit/);
}

test('a terminal command whose job is gone is withdrawn once a later read types Google\'s refusal; another account keeps its own (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let status = AGY_NOT_RUN;
    const store = createClaudexorStatusStore({ doc: quietDoc,
        fetchImpl: async () => json(200, agyPayload({ abroad: status, home: AGY_NOT_RUN })) });
    const host = interactiveHost();
    const ctl = createLoginCardController({ host, store, fetchImpl: async (url, init = {}) => {
        if (url === '/api/claudexor/login' && init.method === 'POST') {
            const id = JSON.parse(init.body).profile_id;
            return json(200, { job_id: `job-${id}`, job: { state: 'running', profileId: id },
                attach_command: `claudexor setup attach job-${id}`, attach_shell: 'posix' });
        }
        if (url === '/api/claudexor/login/job-abroad') return json(404, { error: 'unknown setup job' });
        return json(200, { job: { state: 'running', profileId: 'home' } });
    } });
    t.after(() => { ctl.detach(); store.dispose(); t.mock.timers.reset(); });
    await store.refresh();
    await ctl.start('agy', 'abroad', 'client_pty');
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('no longer available. Refresh') && host.innerHTML.includes('job-abroad'), host.innerHTML);
    status = AGY_REFUSED;
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.ok(!host.innerHTML.includes('data-attach-command') && !host.innerHTML.includes('Refresh'), host.innerHTML);
    assert.ok(host.innerHTML.includes('no longer available.') && host.innerHTML.includes(LOCATION_UNAVAILABLE_SIGNIN_NOTE), host.innerHTML);
    host.click('[data-login-dismiss]');
    await flush();
    assert.equal(host.innerHTML, '');
    await ctl.start('agy', 'home', 'client_pty');
    assert.ok(host.innerHTML.includes('claudexor setup attach job-home'), `another account keeps its command: ${host.innerHTML}`);
});

test('dispose CANCELS the live job before releasing custody, and clears the card', async (t) => {
    // It used to clear ctl.active, release the hold and return — with no DELETE
    // for a live job and the card still on screen. The wizard mounts this
    // controller on a step the owner can cancel mid-login, so an orphaned job
    // kept a sign-in running server-side for a card that no longer existed.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let jobPolls = 0;
    const calls = [];
    let custodyAtDelete = 'never issued';
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    store.subscribe(() => {}, { visible: () => false });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            calls.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-4', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') {
                custodyAtDelete = ctl.active?.jobId || '';
                return json(200, { job: { state: 'cancelled' } });
            }
            jobPolls += 1;
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('codex', '');
    assert.equal(store.polling, true);
    assert.ok(host.innerHTML.includes('data-harness-identity="codex"'),
        'the card is on screen before the disposer');

    const released = await ctl.dispose();
    assert.ok(calls.includes('DELETE /api/claudexor/login/job-4'),
        `the live job must be cancelled: ${calls.join(' | ')}`);
    assert.equal(custodyAtDelete, 'job-4', 'custody was still held WHEN the DELETE went out');
    assert.equal(released, LOGIN_CUSTODY_RELEASED, 'a proven cancel releases custody');
    assert.equal(ctl.active, null, '…and only then');
    assert.equal(store.polling, false, 'the login hold was released');
    assert.equal(host.innerHTML, '', 'the disposer cleared the rendered card');
    const before = jobPolls;
    t.mock.timers.tick(60000);
    await flush();
    assert.equal(jobPolls, before, 'no job-poll timer survived the disposer');
    ctl.render();
    assert.equal(host.innerHTML, '', 'a disposed controller renders no card');
    // Idempotent, and it does not re-DELETE.
    const deletes = calls.filter((c) => c.startsWith('DELETE')).length;
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RELEASED);
    assert.equal(calls.filter((c) => c.startsWith('DELETE')).length, deletes);
    store.dispose();
    t.mock.timers.reset();
});

test('a dispose whose cancel is UNPROVEN keeps the job id instead of forgetting it', async (t) => {
    // Same rule Close has always had (C7): a 5xx/network death means the daemon
    // may still be running the login, so custody is retained and the caller is
    // told so — the surface goes away, the honesty does not.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    store.subscribe(() => {}, { visible: () => false });
    const host = fakeHost();
    let jobPolls = 0;
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-5', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') return json(503, { error: 'daemon unreachable' });
            jobPolls += 1;
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('codex', '');

    const released = await ctl.dispose();
    assert.equal(released, LOGIN_CUSTODY_UNKNOWN, 'an unproven cancel is reported, not swallowed');
    assert.equal(ctl.active?.jobId, 'job-5', 'the job id is RETAINED — it may still be live');
    assert.equal(host.innerHTML, '', 'the host is cleared either way');
    assert.equal(store.polling, false, 'and nothing stays armed');
    const before = jobPolls;
    t.mock.timers.tick(60000);
    await flush();
    assert.equal(jobPolls, before);
    ctl.detach();
    store.dispose();
    t.mock.timers.reset();
});

test('a Close during the create POST cancels the job that POST installs', async (t) => {
    // The busy guard DROPPED a transition that arrived while another ran, so
    // Close answered false and vanished; the create then installed a live job
    // and no DELETE was ever issued. Transitions queue now: the close is
    // applied to the job it could not see yet.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const calls = [];
    let custodyAtDelete = 'never issued';
    let releaseCreate = null;
    const createGate = new Promise((resolve) => { releaseCreate = resolve; });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            calls.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                await createGate;
                return json(200, { job_id: 'job-after-close', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') {
                custodyAtDelete = ctl.active?.jobId || '';
                return json(200, { job: { state: 'cancelled' } });
            }
            return json(200, { job: { state: 'running' } });
        },
    });
    const starting = ctl.start('codex', '');
    const closing = ctl.close();          // pressed while the create is in flight
    releaseCreate();
    await starting;
    const closed = await closing;

    assert.equal(closed, LOGIN_CUSTODY_RELEASED, 'the close RAN — it is queued, never dropped');
    assert.ok(calls.includes('DELETE /api/claudexor/login/job-after-close'),
        `the job the create installed must be cancelled: ${calls.join(' | ')}`);
    assert.ok(calls.indexOf('DELETE /api/claudexor/login/job-after-close')
        > calls.indexOf('POST /api/claudexor/login'), 'the cancel follows the create');
    assert.equal(custodyAtDelete, 'job-after-close', 'custody was held WHEN the DELETE went out');
    assert.equal(ctl.active, null, 'and released only after it was proven gone');
    assert.equal(host.innerHTML, '', 'no card left behind');
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('dispose queued during create adopts a returned fence without repeating cancel', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let releaseCreate;
    const gate = new Promise((resolve) => { releaseCreate = resolve; });
    let createStarted = false;
    let deletes = 0;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                createStarted = true;
                await gate;
                return json(200, { job_id: 'job-create-fence', job: {
                    state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' },
                } });
            }
            if (init.method === 'DELETE') { deletes += 1; return json(503, {}); }
            throw new Error(`unexpected ${url}`);
        },
    });
    const starting = ctl.start('codex', '');
    await flush();
    assert.equal(createStarted, true);
    const disposing = ctl.dispose();
    releaseCreate();
    await starting;
    assert.equal(await disposing, LOGIN_CUSTODY_RETAINED);
    assert.equal(deletes, 0);
    assert.equal(ctl.active?.jobId, 'job-create-fence');
    assert.equal(host.innerHTML, '');
    ctl.detach();
    store.dispose();
    t.mock.timers.reset();
});

test('a 2xx create with no job id fails loudly instead of waiting forever', async (t) => {
    // A 200 carrying non-JSON left no job id, no error and a card polling
    // nothing: "Starting the sign-in…" with no verdict and no way out. A job
    // id is the minimum a created job must carry — without it there is nothing
    // to poll and nothing to cancel.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    store.subscribe(() => {}, { visible: () => false });
    const host = fakeHost();
    let polls = 0;
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return { ok: true, status: 200, json: async () => { throw new Error('not json'); } };
            }
            polls += 1;
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('codex', '');
    assert.ok(host.innerHTML.includes('data-login-retry'), `the error face offers a retry: ${host.innerHTML}`);
    assert.ok(host.innerHTML.includes('no job id'), host.innerHTML);
    assert.equal(ctl.active.jobId, '', 'no job id was invented');
    assert.equal(store.polling, false, 'a failed create releases the status hold');
    t.mock.timers.tick(60000);
    await flush();
    assert.equal(polls, 0, 'nothing is polled for a job that was never created');
    const closing = ctl.close(ctl.active);
    assert.equal(host.innerHTML, '', 'Close remains usable without inventing a server identity');
    assert.equal(await closing, LOGIN_CUSTODY_UNKNOWN);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_UNKNOWN);
    store.dispose();
    t.mock.timers.reset();
});

test('malformed 2xx polls count toward the SAME bounded give-up', async (t) => {
    // A 2xx carrying no `job` used to RESET the failure streak, so a stream of
    // them polled forever: twelve malformed answers still left a pending
    // verdict and another armed timer, and the documented ten-failure give-up
    // was unreachable.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    store.subscribe(() => {}, { visible: () => false });
    const host = fakeHost();
    let polls = 0;
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-6', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') return json(200, { job: { state: 'cancelled' } });
            polls += 1;
            return json(200, { ok: true });     // 2xx, no job — meaningless
        },
    });
    await ctl.start('codex', '');
    for (let i = 0; i < 12; i += 1) { t.mock.timers.tick(30000); await flush(); }

    assert.ok(polls >= JOB_POLL_GIVE_UP_FAILURES, `the chain really polled: ${polls}`);
    assert.ok(polls <= JOB_POLL_GIVE_UP_FAILURES, `and STOPPED at the documented bound: ${polls}`);
    assert.ok(host.innerHTML.includes('Could not confirm the sign-in yet'),
        `an honest unconfirmed verdict, not a forever-pending card: ${host.innerHTML}`);
    assert.equal(store.polling, false, 'the give-up released the status hold');
    await ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('a 2xx poll carrying an EMPTY job object is a failure, not a healthy pending read', async (t) => {
    // Reachable on the real wire, not hypothetical: the gateway normalizes a
    // non-object engine reply to `{}` (gateways/claudexor.py::setup_job_call),
    // so the proxy answers {job:{}} — an object, so the old guard called it a
    // success, reset the failure streak and armed another timer. Twelve of
    // them left the verdict null and the card pending for good.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    store.subscribe(() => {}, { visible: () => false });
    const host = fakeHost();
    let polls = 0;
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-7', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') return json(200, { job: { state: 'cancelled' } });
            polls += 1;
            return json(200, { job: {} });          // present, and says nothing
        },
    });
    await ctl.start('codex', '');
    for (let i = 0; i < 12; i += 1) { t.mock.timers.tick(30000); await flush(); }

    assert.equal(polls, JOB_POLL_GIVE_UP_FAILURES,
        `an empty job must count toward the bounded give-up: ${polls} polls`);
    assert.ok(host.innerHTML.includes('Could not confirm the sign-in yet'),
        `and the card settles honestly instead of polling forever: ${host.innerHTML}`);
    await ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('duplicate starts are COALESCED, so a double-click cannot create-cancel-create', async (t) => {
    // Serializing was not enough: the queue ran the second start AFTER the
    // first, whose C7 guard then cancelled the job the first had installed and
    // created another — so the device link the owner was reading was
    // invalidated as it appeared, and the daemon saw two creates.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const calls = [];
    let releaseCreate = null;
    const gate = new Promise((resolve) => { releaseCreate = resolve; });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    const host = fakeHost();
    let created = 0;
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            calls.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                created += 1;
                await gate;
                return json(200, { job_id: `job-${created}`, job: { state: 'running' } });
            }
            if (init.method === 'DELETE') return json(200, { job: { state: 'cancelled' } });
            return json(200, { job: { state: 'running' } });
        },
    });
    const first = ctl.start('codex', '');
    const second = ctl.start('codex', '');           // the second click
    assert.equal(first, second, 'the same pending start is shared, not queued behind itself');
    releaseCreate();
    await Promise.all([first, second]);

    assert.equal(created, 1, `exactly one job was created: ${calls.join(' | ')}`);
    assert.equal(calls.filter((c) => c.startsWith('DELETE')).length, 0,
        'and nothing was cancelled to make room for a duplicate');
    assert.equal(ctl.active.jobId, 'job-1');

    // A DIFFERENT account is not the same start, and once a start has settled
    // the next one is a real (guarded) restart — coalescing is not caching.
    await ctl.start('codex', 'work');
    assert.equal(created, 2);
    assert.ok(calls.includes('DELETE /api/claudexor/login/job-1'), 'the C7 guard still runs');
    await ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('a repeated start shares the operation, and the latest press answers its view', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let releaseCreate = null;
    let releaseCancel = null;
    const gate = new Promise((resolve) => { releaseCreate = resolve; });
    const cancelGate = new Promise((resolve) => { releaseCancel = resolve; });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    let created = 0;
    let cancels = 0;
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                created += 1;
                if (created === 1) await gate;
                return json(200, { job_id: `job-${created}`, job: { state: 'running' } });
            }
            if (init.method === 'DELETE') {
                cancels += 1;
                await cancelGate;
                return json(409, { error: 'release not proven' });
            }
            return json(200, { job: { state: 'running' } });
        },
    });
    const views = [];
    const show = (name, expected = /data-login-state\b/) => (node) => {
        assert.equal(node, host, 'show receives the card host');
        assert.match(node.innerHTML, expected, `${name} sees the already painted card`);
        views.push(name);
    };
    // The opening card already stands while the create is pending: a second press is answered at once.
    const first = ctl.start('codex', '', '', show('first'));
    await flush();
    assert.deepEqual(views, ['first']);
    assert.equal(ctl.start('codex', '', '', show('again')), first);
    assert.deepEqual(views, ['first', 'again']);
    releaseCreate();
    await first;
    assert.equal(created, 1);
    // A restart waits for the open sign-in to stop; the press repeated meanwhile answers its refusal.
    const restart = ctl.start('codex', '', '', show('restart'));
    await flush();
    const refusal = /Could not cancel the active sign-in/;
    assert.equal(ctl.start('codex', '', '', show('latest', refusal)), restart);
    assert.deepEqual(views, ['first', 'again'], 'nothing is shown while release is pending');
    releaseCancel();
    await restart;
    assert.deepEqual(views, ['first', 'again', 'latest'], 'one answer, for the latest press');
    assert.equal(cancels, 1);
    assert.equal(created, 1);
    assert.match(ctl.active.error, /Could not cancel the active sign-in/);
    await ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('the pending-start key includes transport and the external start uses the release guard', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let releaseCreate = null;
    const gate = new Promise((resolve) => { releaseCreate = resolve; });
    const bodies = [];
    let deletes = 0;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const ctl = createLoginCardController({
        host: fakeHost(), store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                bodies.push(JSON.parse(init.body));
                if (bodies.length === 1) await gate;
                return json(200, { job_id: `job-${bodies.length}`, job: { state: 'running' },
                    ...(bodies.at(-1).transport === 'client_pty'
                        ? { attach_command: 'claudexor setup attach job-2', attach_shell: 'posix' } : {}) });
            }
            if (init.method === 'DELETE') {
                deletes += 1;
                return json(200, { job: { state: 'cancelled' } });
            }
            return json(200, { job: { state: 'running' } });
        },
    });
    const ordinary = ctl.start('codex', 'work');
    const external = ctl.start('codex', 'work', 'client_pty');
    assert.notEqual(ordinary, external, 'different transports must not coalesce');
    releaseCreate();
    await Promise.all([ordinary, external]);
    assert.equal(bodies.length, 2);
    assert.equal(bodies[0].transport, undefined);
    assert.equal(bodies[1].transport, 'client_pty');
    assert.equal(deletes, 1, 'the external start passed through the existing custody release guard');
    assert.equal(ctl.active.jobId, 'job-2');
    await ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('an unknown dispose can retry cancellation against the same retained job id', async (t) => {
    // The verdict is only useful if the caller can act on it. A retained job
    // must stay cancellable — otherwise a host that refuses to remount while
    // custody is held is stuck forever.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let deleteStatus = 503;
    const deletes = [];
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host,
        store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-8', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') {
                deletes.push(url);
                return deleteStatus === 200
                    ? json(200, { job: { state: 'cancelled' } })
                    : json(deleteStatus, {});
            }
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('codex', '');

    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_UNKNOWN, 'the daemon refusal leaves custody unknown');
    assert.equal(ctl.active?.jobId, 'job-8');
    assert.equal(deletes.length, 1);

    // The retry re-runs the SAME proven-cancel path — it used to answer a
    // permanent `false` off the idempotence branch and never try again.
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_UNKNOWN, 'still refused, still honest');
    assert.equal(deletes.length, 2, 'and it really re-attempted the cancel');
    deleteStatus = 200;
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RELEASED, 'the daemon answers, custody is released');
    assert.equal(ctl.active, null);
    assert.equal(deletes.length, 3);
    // …and now it is idempotent again: nothing left to cancel.
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RELEASED);
    assert.equal(deletes.length, 3);
    store.dispose();
    t.mock.timers.reset();
});

test('first active Close retains terminal-unconfirmed custody; second recovery Close detaches synchronously', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const calls = [];
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            calls.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-recovery', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') return json(200, { job: {
                state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' },
            } });
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('codex', '');

    assert.equal(await ctl.close(), LOGIN_CUSTODY_RETAINED);
    assert.equal(calls.filter((call) => call.startsWith('DELETE ')).length, 1);
    assert.equal(ctl.active?.jobId, 'job-recovery');
    assert.match(host.innerHTML, /data-login-reconcile/);

    const before = calls.length;
    const second = ctl.close(ctl.active);
    assert.equal(host.innerHTML, '', 'the recovery-face Close hides synchronously');
    assert.equal(ctl.active, null);
    assert.equal(ctl.disposed, true);
    assert.equal(calls.length, before, 'local detach starts no lifecycle HTTP');
    assert.equal(await second, LOGIN_CUSTODY_RETAINED);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RETAINED,
        'idempotent cleanup must not relabel local detach as release proof');
    assert.equal(await ctl.close(), LOGIN_CUSTODY_RETAINED);
    await ctl.start('codex', '');
    assert.equal(calls.length, before);
    store.dispose();
    t.mock.timers.reset();
});

test('dispose on an already-visible recovery face returns retained without repeating cancel', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let deletes = 0;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-fence', job: {
                    state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' },
                } });
            }
            if (init.method === 'DELETE') { deletes += 1; return json(503, {}); }
            throw new Error(`unexpected ${url}`);
        },
    });
    await ctl.start('codex', '');
    assert.match(host.innerHTML, /data-login-reconcile/);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RETAINED);
    assert.equal(deletes, 0, 'repeating cancel cannot reconcile terminal-unconfirmed custody');
    assert.equal(ctl.active?.jobId, 'job-fence');
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RETAINED);
    assert.equal(deletes, 0);
    assert.equal(ctl.detach(), LOGIN_CUSTODY_RETAINED);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RETAINED);
    assert.equal(deletes, 0);
    store.dispose();
    t.mock.timers.reset();
});

test('explicit reconcile retains on 409, becomes safe on proof, and only a later retry creates', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const calls = [];
    let reconcileRound = 0;
    let creates = 0;
    const retainedJob = {
        state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' },
    };
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            calls.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                creates += 1;
                return json(200, { job_id: `job-${creates}`, job: creates === 1
                    ? retainedJob : { state: 'running' } });
            }
            if (url.endsWith('/reconcile')) {
                reconcileRound += 1;
                return reconcileRound === 1
                    ? json(409, { error: 'process group is still present',
                        code: 'setup_termination_unconfirmed',
                        required_actions: ['retry_setup_reconciliation'] })
                    : json(200, { job: { ...retainedJob,
                        terminationReconciliation: { status: 'empty' } } });
            }
            if (init.method === 'DELETE') return json(200, { job: { state: 'cancelled' } });
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('codex', '');
    assert.match(host.innerHTML, /data-login-reconcile/, 'a create fence lands directly in recovery');

    const first = await ctl.reconcile(ctl.active);
    assert.equal(first.status, LOGIN_CUSTODY_RETAINED);
    assert.equal(ctl.active?.jobId, 'job-1');
    assert.match(host.innerHTML, /process group is still present/);
    assert.match(host.innerHTML, /data-login-reconcile/);
    assert.equal(creates, 1, 'reconcile never creates');

    const second = await ctl.reconcile(ctl.active);
    assert.equal(second.status, LOGIN_CUSTODY_RELEASED);
    assert.match(host.innerHTML, /data-login-retry/);
    assert.match(host.innerHTML, /no longer blocking/);
    assert.equal(creates, 1, 'successful reconcile still creates nothing');

    await ctl.start('codex', '');
    assert.equal(creates, 2, 'only the later explicit retry creates exactly once');
    ctl.detach();
    store.dispose();
    t.mock.timers.reset();
});

test('an absent reconcile lands the unavailable face, whose next Close actually hides it', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const calls = [];
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            calls.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-gone', job: {
                    state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' },
                } });
            }
            if (url.endsWith('/reconcile')) return json(410, {});
            throw new Error(`unexpected ${url}`);
        },
    });
    await ctl.start('codex', '');
    const result = await ctl.reconcile(ctl.active);
    assert.equal(result.status, LOGIN_CUSTODY_RELEASED);
    assert.match(host.innerHTML, /no longer available/);
    const before = calls.length;
    assert.equal(await ctl.close(ctl.active), LOGIN_CUSTODY_RELEASED);
    assert.equal(host.innerHTML, '');
    assert.equal(calls.length, before, 'closing the informational face starts no request');
    ctl.detach();
    store.dispose();
    t.mock.timers.reset();
});

test('poll 404 settles immediately to unavailable instead of entering failure backoff', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let polls = 0;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-poll-gone', job: { state: 'running' } });
            }
            polls += 1;
            return json(404, {});
        },
    });
    await ctl.start('codex', '');
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(polls, 1);
    assert.match(host.innerHTML, /no longer available/);
    t.mock.timers.tick(60000);
    await flush();
    assert.equal(polls, 1, 'absent is terminal client evidence, not a retryable poll failure');
    assert.equal(await ctl.close(ctl.active), LOGIN_CUSTODY_RELEASED);
    assert.equal(host.innerHTML, '');
    ctl.detach();
    store.dispose();
    t.mock.timers.reset();
});

test('a stale in-flight GET cannot overwrite reconciled-safe state', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let releasePoll;
    const pollGate = new Promise((resolve) => { releasePoll = resolve; });
    let pollStarted = false;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const retainedJob = {
        state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' },
    };
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-stale', job: { state: 'running' } });
            }
            if (url.endsWith('/reconcile')) return json(200, { job: { ...retainedJob,
                terminationReconciliation: { status: 'empty' } } });
            if (init.method === 'DELETE') return json(200, { job: retainedJob });
            pollStarted = true;
            await pollGate;
            return json(200, { job: { state: 'running', phase: 'awaiting_user' } });
        },
    });
    await ctl.start('codex', '');
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(pollStarted, true);
    assert.equal(await ctl.close(), LOGIN_CUSTODY_RETAINED);
    assert.equal((await ctl.reconcile(ctl.active)).status, LOGIN_CUSTODY_RELEASED);
    assert.match(host.innerHTML, /no longer blocking/);
    releasePoll();
    await flush();
    assert.match(host.innerHTML, /no longer blocking/);
    assert.ok(!host.innerHTML.includes('Waiting for the sign-in link'));
    ctl.detach();
    store.dispose();
    t.mock.timers.reset();
});
test('a terminal GET overtaking an unconfirmed DELETE keeps the settled card visible', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let releaseDelete; const deleteGate = new Promise((resolve) => { releaseDelete = resolve; });
    const calls = { create: 0, delete: 0, get: 0 }; const store = createClaudexorStatusStore({ fetchImpl: async () => json(200, statusPayload(true)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} } });
    const host = fakeHost(); const ctl = createLoginCardController({ host, store, fetchImpl: async (url, init = {}) => {
        if (url === '/api/claudexor/login' && init.method === 'POST') {
            calls.create += 1; return json(200, { job_id: 'job-delete-race', job: { state: 'running' } });
        }
            if (init.method === 'DELETE') { calls.delete += 1; await deleteGate;
                return json(503, { error: 'daemon busy' }); }
        calls.get += 1; return json(200, { job: { state: 'succeeded' } });
    } });
    await ctl.start('codex', '');
    const closing = ctl.close(ctl.active); await flush();
    assert.equal(calls.delete, 1, 'the active-card Close owns one DELETE');
    t.mock.timers.tick(3000); await flush();
    assert.match(host.innerHTML, /Signed in\./);
    releaseDelete(); assert.equal(await closing, LOGIN_CUSTODY_RELEASED);
    assert.equal(ctl.active?.verdict?.kind, 'success'); assert.match(host.innerHTML, /Signed in\./,
        'the late DELETE must not erase the settled face');
    assert.deepEqual(calls, { create: 1, delete: 1, get: 1 });
    t.mock.timers.tick(60000); await flush();
    assert.equal(calls.get, 1, 'a settled face never rearms job polling');
    ctl.detach(); store.dispose(); t.mock.timers.reset();
});

test('unknown dispose remains retryable while an already-flying poll continuation stays inert', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let releasePoll;
    const pollGate = new Promise((resolve) => { releasePoll = resolve; });
    let polls = 0;
    let deletes = 0;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'job-dispose', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') { deletes += 1; return json(503, { error: 'down' }); }
            polls += 1;
            await pollGate;
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('codex', '');
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(polls, 1);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_UNKNOWN);
    assert.equal(ctl.disposed, true);
    assert.equal(ctl.active?.jobId, 'job-dispose');
    assert.equal(host.innerHTML, '');

    releasePoll();
    await flush();
    t.mock.timers.tick(60000);
    await flush();
    assert.equal(polls, 1, 'disposed state fences repaint and reschedule');
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_UNKNOWN);
    assert.equal(deletes, 2, 'disposed+active unknown cleanup retries the same DELETE');
    assert.equal(ctl.detach(), LOGIN_CUSTODY_UNKNOWN);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_UNKNOWN,
        'after local detach, unknown must not become false release proof');
    assert.equal(deletes, 2);
    store.dispose();
    t.mock.timers.reset();
});

test('typed reconcile transport classifies proof, retryable conflict, malformed success and absence', async () => {
    const retained = await reconcileLoginJob('j1', async () => json(409, {
        error: 'still present', code: 'setup_termination_unconfirmed',
        required_actions: ['retry_setup_reconciliation'],
    }));
    assert.equal(retained.status, LOGIN_CUSTODY_RETAINED);
    assert.deepEqual(retained.requiredActions, ['retry_setup_reconciliation']);
    const safe = await reconcileLoginJob('j1', async () => json(200, { job: {
        state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' },
        terminationReconciliation: { status: 'empty' },
    } }));
    assert.equal(safe.status, LOGIN_CUSTODY_RELEASED);
    assert.equal((await reconcileLoginJob('j1', async () => json(200, {}))).status,
        LOGIN_CUSTODY_UNKNOWN);
    const malformed = await reconcileLoginJob('j1', async () => json(200, { job: {} }));
    assert.equal(malformed.status, LOGIN_CUSTODY_UNKNOWN);
    assert.equal(malformed.envelope, null, 'malformed success cannot erase the latest valid envelope');
    assert.equal((await reconcileLoginJob('j1', async () => json(200, {
        job: { state: 'cancelling' },
    }))).status, LOGIN_CUSTODY_RETAINED);
    for (const status of [404, 410]) {
        const gone = await reconcileLoginJob('j1', async () => json(status, {}));
        assert.equal(gone.status, LOGIN_CUSTODY_RELEASED);
        assert.equal(gone.absent, true);
    }
});

test('the pre-job external action creates client_pty and immediately exposes a labelled command', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = interactiveHost();
    const bodies = [];
    let deletes = 0;
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                const body = JSON.parse(init.body);
                bodies.push(body);
                if (!body.transport) return json(409, {
                    error: 'terminal helper unavailable',
                    code: 'terminal_transport_unavailable',
                    required_actions: ['use_external_terminal'],
                });
                return json(200, {
                    job_id: 'external-job', job: { state: 'running' },
                    attach_command: 'CLAUDEXOR_CONFIG_DIR=/owned claudexor setup attach external-job',
                    attach_shell: 'posix', disclosure_native: false,
                    setup_login_source: 'per_harness',
                });
            }
            if (init.method === 'DELETE') {
                deletes += 1;
                return json(200, { job: { state: 'cancelled' } });
            }
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('one', 'work');
    assert.equal(ctl.active.absent, true);
    assert.equal(ctl.active.custodyStatus, LOGIN_CUSTODY_RELEASED);
    assert.ok(host.innerHTML.includes('data-login-external-terminal'));
    host.click('[data-login-external-terminal]');
    await flush();
    assert.equal(bodies.length, 2);
    assert.equal(bodies[1].transport, 'client_pty');
    assert.equal(deletes, 0, 'the proven pre-job absence needs no invented DELETE');
    assert.ok(host.innerHTML.includes('data-login-external-command'), host.innerHTML);
    assert.ok(host.innerHTML.includes('Command for POSIX shell'), host.innerHTML);
    assert.ok(host.innerHTML.includes('claudexor setup attach external-job'), host.innerHTML);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RELEASED);
    assert.equal(deletes, 1, 'dispose releases the newly created external job');
    store.dispose();
});

test('Retry preserves the exact active client_pty transport in the next create body', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = interactiveHost();
    const bodies = [];
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                bodies.push(JSON.parse(init.body));
                if (bodies.length === 1) return json(400, {
                    error: 'temporary refusal', code: 'profile_temporarily_unavailable',
                });
                return json(200, { job_id: 'retry-external', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') return json(200, { job: { state: 'cancelled' } });
            return json(200, { job: { state: 'running' } });
        },
    });

    await ctl.start('one', 'work', 'client_pty');
    assert.ok(host.innerHTML.includes('data-login-retry'), host.innerHTML);
    host.click('[data-login-retry]');
    await flush();
    assert.equal(bodies.length, 2);
    assert.equal(bodies[0].transport, 'client_pty');
    assert.equal(bodies[1].transport, 'client_pty');
    assert.equal(bodies[1].profile_id, 'work');
    await ctl.dispose();
    store.dispose();
});

test('a durable native-command terminal receipt exposes the external action after polling', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'durable-job', job: { state: 'running' } });
            }
            return json(200, { job: {
                state: 'failed',
                outcome: { reason: 'command_failed' },
                nativeCommand: { errorCode: 'terminal_transport_failed' },
            } });
        },
    });
    await ctl.start('one', 'work');
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(host.innerHTML.includes('data-login-external-terminal'), host.innerHTML);
    assert.ok(host.innerHTML.includes('Continue in external terminal'), host.innerHTML);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RELEASED);
    store.dispose();
    t.mock.timers.reset();
});

// ---------------------------------------------------------------------------
// The "name the account" face: an engine that returns the typed required-
// profile action for a DEFAULT login asks for a named account instead of
// leaving a dead error. The discriminator is the engine's exact typed code +
// required action — never a harness name, family emptiness or prose.
// ---------------------------------------------------------------------------

function nameFaceStatusPayload(rows) {
    return {
        daemon: { state: 'running', engine_version: '3.5.0', runtime: {} },
        config_dir: '/home/agent',
        harnesses: [{ id: 'zephyr' }],
        profiles: { harnessAccounts: rows, profiles: [] },
        quota: [],
    };
}

const ENGINE_SAID = 'harness "zephyr" has no default credential store: '
    + 'sign in from a named account (add one first, then start the login from it)';
const REQUIRED_PROFILE = {
    error: ENGINE_SAID,
    code: 'credential_profile_required',
    required_actions: ['add_named_account'],
};

test('create-400 on an EMPTY family becomes the name-the-account face, and its submit runs the standard NAMED flow', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, nameFaceStatusPayload([])),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const host = fakeHost();
    const posts = [];
    const answered = [];  // each create's answer, the named one too: it may have installed the family's program
    const ctl = createLoginCardController({
        host, store, onAnswer: (harness) => answered.push(harness),
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                const body = JSON.parse(init.body);
                posts.push(body);
                if (!body.profile_id) return json(400, REQUIRED_PROFILE);
                return json(200, { job_id: 'job-named', job: { state: 'running', phase: 'awaiting_user' } });
            }
            if (init.method === 'DELETE') return json(200, { job: { state: 'cancelled' } });
            return json(200, { job: { state: 'running' } });
        },
    });
    await ctl.start('zephyr', '');
    assert.deepEqual(answered, ['zephyr']);
    // The engine's own sentence, verbatim (quotes render HTML-escaped).
    assert.ok(host.innerHTML.includes('has no default credential store: '
        + 'sign in from a named account (add one first, then start the login from it)'),
        `the engine's own sentence is shown: ${host.innerHTML}`);
    assert.equal(ctl.active.needsProfile.message, ENGINE_SAID,
        'the card holds the engine sentence untouched');
    // That refusal is the family's ordinary first step: said calmly, the engine's own sentence kept under Details.
    assert.match(host.innerHTML, /data-login-name-lead[^>]*>[^<]+ keeps each account under its own name\./);
    assert.doesNotMatch(host.innerHTML, /data-tone="error"/, 'an ordinary first step is not an error');
    assert.match(host.innerHTML, /<details class="ui-disclosure" data-login-engine-said>.*<p data-i18n-skip>[^<]*has no default credential store/);
    assert.match(host.innerHTML, /data-profile-name-input/);
    assert.match(host.innerHTML, /data-profile-name-submit/);
    assert.ok(!host.innerHTML.includes('data-login-retry'),
        'not the dead-end error face — its Try again would repeat the refused default login');
    assert.ok(!host.innerHTML.includes('data-login-state'),
        'no live progress line: nothing is running');
    assert.equal(store.polling, false, 'a refused create holds no status poll');

    // Same validation as Add account: a name normalization would rewrite is
    // shown back editable, and does NOT start a login.
    ctl.active.profileNameValue = 'Work Laptop';
    ctl.submitProfileName();
    assert.equal(posts.length, 1, 'an unstable name must not be submitted');
    assert.ok(host.innerHTML.includes('will be saved as &quot;work-laptop&quot;')
        || host.innerHTML.includes('will be saved as "work-laptop"'), host.innerHTML);
    assert.equal(ctl.active.profileNameValue, 'work-laptop');

    // The stable name starts the NAMED login through the one standard flow.
    ctl.submitProfileName();
    await flush();
    assert.equal(posts.length, 2);
    assert.equal(posts[1].harness, 'zephyr');
    assert.equal(posts[1].profile_id, 'work-laptop');
    assert.deepEqual(answered, ['zephyr', 'zephyr'], 'the named create\'s answer is heard too');
    assert.ok(host.innerHTML.includes('(work-laptop)'), `the card now runs the named login: ${host.innerHTML}`);
    assert.ok(!host.innerHTML.includes('data-profile-name-input'), 'the name face was replaced');
    await ctl.dispose();
    store.dispose();
});

test('a name that names the roster\'s switched-off saved account is refused, not signed in idempotently', async () => {
    // The Carbon W5 seam: "Add another" with a name EQUAL to a saved disabled account. The engine
    // answers credential_profile_exists idempotently (it signs into that disabled account), so the
    // owner would read "Signed in" while Continue stays locked. The card refuses with the account
    // named; a NEW name, a re-enabled row and a removed last-good row all still open the sign-in.
    let roster = [{ profile: { harness_id: 'zephyr', profile_id: 'old-off', enabled: false },
        status: { verification: 'failed' } }];
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, { ...nameFaceStatusPayload([]),
            reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
            profiles: { profiles: roster, harnessAccounts: [], accountPools: [] } }),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const posts = [];
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                posts.push(JSON.parse(init.body));
                if (!init.body || !JSON.parse(init.body).profile_id) return json(400, REQUIRED_PROFILE);
                return json(200, { job_id: 'n', job: { state: 'running' } });
            }
            return json(200, { job: { state: 'running' } });
        },
    });
    try {
        await ctl.start('zephyr', '');
        assert.ok(ctl.active?.needsProfile, 'the name face opens');
        assert.equal(posts.length, 1, 'the opening create went out (refused: no name)');
        posts.length = 0;
        ctl.active.profileNameValue = 'old-off';
        ctl.submitProfileName();
        await flush();
        assert.equal(posts.length, 0, 'the disabled name was not submitted');
        assert.ok(ctl.active?.needsProfile, 'the face stays, the refusal beside it');
        assert.match(String(host.innerHTML), /switched off here/i);
        // The same name re-enabled on the roster opens the named sign-in.
        roster = [{ profile: { harness_id: 'zephyr', profile_id: 'old-off', enabled: true },
            status: { verification: 'failed' } }];
        await store.refresh();
        await flush();
        ctl.submitProfileName();
        await flush();
        assert.equal(posts.length, 1, 'a re-enabled row signs in');
        assert.equal(posts[0].profile_id, 'old-off');
    } finally {
        await ctl.dispose();
        store.dispose();
    }
});

test('the name-the-account continuation preserves an explicit client_pty transport', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, nameFaceStatusPayload([])),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const host = fakeHost();
    const posts = [];
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                const body = JSON.parse(init.body);
                posts.push(body);
                if (!body.profile_id) return json(400, REQUIRED_PROFILE);
                return json(200, { job_id: 'named-external', job: { state: 'running' } });
            }
            if (init.method === 'DELETE') return json(200, { job: { state: 'cancelled' } });
            return json(200, { job: { state: 'running' } });
        },
    });

    await ctl.start('zephyr', '', 'client_pty');
    ctl.active.profileNameValue = 'work';
    ctl.submitProfileName();
    await flush();
    assert.equal(posts.length, 2);
    assert.equal(posts[0].transport, 'client_pty');
    assert.equal(posts[1].transport, 'client_pty');
    assert.equal(posts[1].profile_id, 'work');
    await ctl.dispose();
    store.dispose();
});

test('an unrelated create-400 stays ordinary even when the family is empty', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, nameFaceStatusPayload([])),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(400, { error: 'loginFlow is not accepted for this harness' });
            }
            return json(404, {});
        },
    });
    await ctl.start('zephyr', '');
    assert.ok(host.innerHTML.includes('data-login-retry'), `ordinary error face: ${host.innerHTML}`);
    assert.ok(!host.innerHTML.includes('data-profile-name-input'),
        'empty-family heuristics must not turn an unrelated 400 into a name request');
    await ctl.dispose();
    store.dispose();
});

test('the typed required-profile action selects the name face independent of family rows', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, nameFaceStatusPayload([
            { harness_id: 'zephyr', native_login_detected: true },
        ])),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(400, REQUIRED_PROFILE);
            }
            return json(404, {});
        },
    });
    await ctl.start('zephyr', '');
    assert.match(host.innerHTML, /data-profile-name-input/);
    await ctl.dispose();
    store.dispose();
});

test('required-profile code without its action and unrelated 409 remain ordinary errors', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, nameFaceStatusPayload([])),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const host = fakeHost();
    let response = json(400, {
        error: ENGINE_SAID, code: 'credential_profile_required', required_actions: [],
    });
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => (
            url === '/api/claudexor/login' && init.method === 'POST'
                ? response : json(404, {})),
    });
    await ctl.start('zephyr', '');
    assert.ok(!host.innerHTML.includes('data-profile-name-input'));
    response = json(409, { error: 'different conflict', code: 'credential_profile_ambiguous',
        required_actions: ['disable_extra_profiles'] });
    await ctl.start('zephyr', '');
    assert.ok(!host.innerHTML.includes('data-profile-name-input'));
    assert.ok(!host.innerHTML.includes('disable_extra_profiles'));
    assert.equal(ctl.active.absent, true, 'a typed pre-job conflict proves no job exists');
    assert.equal(ctl.active.custodyStatus, LOGIN_CUSTODY_RELEASED);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RELEASED);
    store.dispose();
});

test('create 5xx / transport death stays the ordinary error face even for an empty family', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, nameFaceStatusPayload([])),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const host = fakeHost();
    let mode = '503';
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                if (mode === '503') return json(503, { error: 'daemon_unreachable: connect refused' });
                throw new Error('network down');
            }
            return json(404, {});
        },
    });
    await ctl.start('zephyr', '');
    assert.ok(host.innerHTML.includes('data-login-retry'), host.innerHTML);
    assert.ok(!host.innerHTML.includes('data-profile-name-input'),
        'a 503 is no verdict about the login shape');
    // Transport death: same rule.
    mode = 'throw';
    await ctl.start('zephyr', '');
    assert.ok(host.innerHTML.includes('data-login-retry'), host.innerHTML);
    assert.ok(!host.innerHTML.includes('data-profile-name-input'));
    assert.equal(ctl.active.absent, false,
        'untyped discovery/transport failure cannot prove whether create ran');
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_UNKNOWN);
    store.dispose();
});

test('a create-400 NAMED login never asks for a name again (only the default-login shape does)', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, nameFaceStatusPayload([])),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(400, { error: 'profile id is not acceptable' });
            }
            return json(404, {});
        },
    });
    await ctl.start('zephyr', 'work');
    assert.ok(host.innerHTML.includes('data-login-retry'), host.innerHTML);
    assert.ok(!host.innerHTML.includes('data-profile-name-input'));
    await ctl.dispose();
    store.dispose();
});

test('Close on the name-the-account face detaches as released — the refused create provably made no job', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, nameFaceStatusPayload([])),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await store.refresh();
    const host = fakeHost();
    const calls = [];
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            calls.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(400, REQUIRED_PROFILE);
            }
            return json(404, {});
        },
    });
    await ctl.start('zephyr', '');
    assert.match(host.innerHTML, /data-profile-name-input/);
    const closed = await ctl.close(ctl.active);
    assert.equal(closed, LOGIN_CUSTODY_RELEASED, 'no job was ever created, custody is trivially released');
    assert.equal(host.innerHTML, '', 'the card is gone');
    assert.ok(!calls.some((c) => c.startsWith('DELETE')), 'nothing to DELETE');
    store.dispose();
});

test('the verify-race adopts the job\'s OWN resolved profile id, and only a string one', () => {
    // Unified engines resolve a default login onto their bootstrap registry
    // row and the job record names it (plan §K.4) — the row the verify-race
    // must ask about, because no row with the empty id exists there. A legacy
    // engine's default job carries null, which reads as the empty-string
    // address, byte-identical to the old behavior.
    assert.equal(resolvedJobProfileId({ job: { profileId: 'codex-default' } }), 'codex-default');
    assert.equal(resolvedJobProfileId({ job: { profileId: null } }), '');
    assert.equal(resolvedJobProfileId({ job: {} }), '');
    assert.equal(resolvedJobProfileId({}), '');
    assert.equal(resolvedJobProfileId(null), '');
    // Fail-safe against a future non-string spelling: never a coerced name.
    assert.equal(resolvedJobProfileId({ job: { profileId: 42 } }), '');
});

test('preserveCardFocus keeps the caret in the name-the-account input across a re-render', () => {
    let focused = null;
    const nextInput = {
        disabled: false,
        focus() { focused = this; },
        setSelectionRange(a, b) { this.sel = [a, b]; },
    };
    const prior = {
        selectionStart: 2, selectionEnd: 4,
        getAttributeNames: () => ['id', 'data-profile-name-input'],
    };
    const host = {
        contains: (el) => el === prior,
        querySelector: (sel) => (sel === '[data-profile-name-input]' ? nextInput : null),
    };
    preserveCardFocus(host, () => {}, { activeElement: prior });
    assert.equal(focused, nextInput, 'focus lands on the replacement input');
    assert.deepEqual(nextInput.sel, [2, 4], 'the selection survives the swap');
});

test('an unchanged job answer leaves the card DOM alone; a changed one redraws it', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let writes = 0, markup = '', state = 'running';
    const card = {};
    const host = {
        contains: () => false, querySelector: () => null, querySelectorAll: () => [],
        get innerHTML() { return markup; },
        set innerHTML(value) { writes += 1; markup = value; },
        get firstElementChild() { return markup ? card : null; },
    };
    const ctl = createLoginCardController({ host, store: null, doc: null, fetchImpl: async (url, init = {}) => {
        if (init.method === 'POST') return json(200, { job_id: 'job-1', job: { state: 'running', phase: 'awaiting_user' } });
        return json(200, { job: { state, phase: 'awaiting_user' } });
    } });
    await ctl.start('codex', '');
    const settled = writes;
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(writes, settled, 'the same answer writes nothing');
    state = 'succeeded';
    t.mock.timers.tick(3000);
    await flush();
    assert.ok(writes > settled && markup.includes('data-login-verdict'), 'a changed answer redraws');
    ctl.detach();
    t.mock.timers.reset();
});

test('preserveCardFocus gives focus back to the same command, found by its own attribute', () => {
    const focused = [];
    const control = (names, disabled = false) => ({
        disabled, getAttributeNames: () => names, focus() { focused.push(names); },
    });
    const submit = control(['type', 'class', 'data-login-code-submit']);
    const close = control(['type', 'class', 'data-login-dismiss']);
    const asked = [];
    const host = {
        contains: (el) => el === submit,
        querySelector: (sel) => { asked.push(sel); return { '[data-login-code-submit]': submit, '[data-login-dismiss]': close }[sel]; },
    };
    preserveCardFocus(host, () => {}, { activeElement: submit });
    assert.deepEqual(asked, ['[data-login-code-submit]'], 'only that command is looked up');
    assert.deepEqual(focused, [['type', 'class', 'data-login-code-submit']]);
    // Without a document (another job's card) nothing is restored.
    preserveCardFocus(host, () => {}, null);
    assert.equal(focused.length, 1);
});

test('normalizeProfileName enforces the engine slug contract ^[a-z0-9][a-z0-9_-]{0,63}$', () => {
    // The engine's profile registration refuses anything else; a name the
    // normalization cannot make legal comes back '' so the dialog asks again
    // instead of submitting a doomed create.
    assert.equal(normalizeProfileName('Work Laptop'), 'work-laptop');
    assert.equal(normalizeProfileName('-lead'), 'lead', 'a slug may not start with a separator');
    assert.equal(normalizeProfileName('__x_'), 'x_');
    assert.equal(normalizeProfileName('Работа'), '', 'no ASCII alphanumeric at all cannot become a slug');
    assert.equal(normalizeProfileName('a'.repeat(80)).length, 64, 'capped at the engine 64');
    assert.equal(normalizeProfileName('9start'), '9start', 'a digit is a legal first character');
    const submitted = profileNameSubmission('Работа');
    assert.equal(submitted.profile, '', 'an unslugifiable name never starts a login');
    assert.ok(submitted.note.includes('starts with a lowercase letter or digit'));
});

for (const actions of [[], ['Read the program in Accounts']]) test(`Connect problems show ${actions.length} engine actions through the existing card reader`, async () => {
    const host = fakeHost();
    const ctl = createLoginCardController({host, store: {refresh: async () => null},
        fetchImpl: async () => json(403, {error: 'The receipt cannot be read.', code: 'refused',
            context: {operationId: 'accepted-operation'}, retryable: false, required_actions: actions})});
    await ctl.start('codex', '');
    assert.match(host.innerHTML, /The receipt cannot be read/);
    assert.equal(host.innerHTML.includes('Read the program in Accounts'), actions.length > 0);
    assert.doesNotMatch(host.innerHTML, /accepted-operation/);
    await ctl.dispose();
});

for (const maintenance of [false, true]) test(`extra actions belong only to maintenance problems: ${maintenance}`, async () => {
    const host = fakeHost();
    const ctl = createLoginCardController({host, store: {refresh: async () => null},
        fetchImpl: async () => json(503, {error: 'The engine is serving recovery only.', code: 'daemon_recovery_only',
            context: maintenance ? {operationId: 'accepted-operation'} : {}, required_actions: ['Retry after recovery', 'use_external_terminal']})});
    await ctl.start('cursor', 'work');
    assert.match(host.innerHTML, /The engine is serving recovery only/);
    assert.equal(host.innerHTML.includes('Retry after recovery'), maintenance);
    assert.equal(host.innerHTML.includes('use_external_terminal'), maintenance, 'maintenance actions are not a local token allowlist');
    await ctl.dispose();
});

test('slotMask hides only the volatile job words: a same-job re-word keeps the control skeleton, a settled job does not', () => {
    const pending = (userCode, phase) => ({
        harness: 'claude', profile: 'work',
        envelope: {
            job: phase ? { state: 'waiting_for_input', phase } : { state: 'waiting_for_input' },
            deviceCode: { flow: 'oauth_url_input', verificationUrl: 'https://example.test/login', userCode },
        },
    });
    const masked = { slotMask: true };
    // The volatile words differ in the real markup ...
    assert.notEqual(loginCardHtml(pending('CODE-ONE'), 0), loginCardHtml(pending('CODE-TWO'), 0));
    assert.notEqual(loginCardHtml(pending('C', 'verifying'), 0), loginCardHtml(pending('C'), 0));
    // ... but the masked skeleton is identical: a poll's new code or state line is a text-only change,
    // which paintCard writes into the standing leaves instead of detaching the held control.
    assert.equal(loginCardHtml(pending('CODE-ONE'), 0, masked), loginCardHtml(pending('CODE-TWO'), 0, masked));
    assert.equal(loginCardHtml(pending('C', 'verifying'), 0, masked), loginCardHtml(pending('C'), 0, masked));
    // A structural change is NOT masked: a settled job still repaints, so an obsolete press is never replayed.
    const settled = { harness: 'claude', profile: 'work', envelope: { job: { state: 'succeeded' } } };
    assert.notEqual(loginCardHtml(pending('C'), 0, masked), loginCardHtml(settled, 0, masked));
    // The mask never leaks into the real markup.
    assert.ok(!loginCardHtml(pending('CODE-ONE'), 0).includes('\u0001'));
    // What the browser owns is no structure either: an Advanced the owner opened draws the same card, so the
    // first poll after the toggle is an in-place write and not a rebuild under a held Submit.
    const advanced = (advancedOpen) => ({ ...pending('C'), attachCommand: 'fixture-attach', engineDegraded: true, advancedOpen });
    assert.match(loginCardHtml(advanced(true), 0), /<details class="harness-advanced" data-login-advanced>/);
    assert.equal(loginCardHtml(advanced(true), 0), loginCardHtml(advanced(false), 0));
});


// ---------------------------------------------------------------------------
// signInWithheld (W2): the decision the rows show is honoured inside the card
// too — at every start, submit and retry, an open name face included.
// ---------------------------------------------------------------------------

test('signInWithheld refuses a start with its sentence and sends no request', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    let requests = 0;
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async () => { requests += 1; return json(500, {}); },
        signInWithheld: (harness) => (harness === 'codex'
            ? 'Codex is not installed where Claudexor runs and cannot be installed here.' : ''),
    });
    await ctl.start('codex', '');
    assert.equal(requests, 0, 'no request left the card');
    assert.ok(host.innerHTML.includes('cannot be installed here'), `the refusal is said: ${host.innerHTML}`);
    assert.ok(host.innerHTML.includes('data-tone="error"'), 'the refusal renders the error face');
    assert.equal(ctl.active?.jobId, '', 'no job was created');
    assert.ok(ctl.active?.absent, 'no request means honestly absent custody');
    assert.equal(ctl.active?.custodyStatus, LOGIN_CUSTODY_RELEASED);
    assert.equal(store.polling, false, 'nothing holds the status poll for a refused start');
    ctl.dispose();
    store.dispose();
});

test('an open name face honours a withhold that arrives after it opened', async () => {
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const host = fakeHost();
    let withheld = false;
    let posts = 0;
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                posts += 1;
                return json(400, { error: 'credential_profile_required', code: 'credential_profile_required',
                    required_actions: ['add_named_account'] });
            }
            return json(404, {});
        },
        signInWithheld: () => (withheld ? 'The engine cannot install the program this sign-in needs.' : ''),
    });
    await ctl.start('codex', '');
    assert.ok(host.innerHTML.includes('data-profile-name-entry'), 'the name face opened while nothing was withheld');
    // The state flips (the program read landed): the submit the name face's button runs — a named
    // start — must honour the same decision instead of sending a second create.
    withheld = true;
    await ctl.start('codex', 'work');
    assert.equal(posts, 1, 'only the first create was ever sent');
    assert.ok(host.innerHTML.includes('The engine cannot install the program this sign-in needs.'),
        'the refusal replaced the name face');
    assert.ok(!host.innerHTML.includes('data-profile-name-entry'), 'the name face is gone');
    assert.equal(ctl.active?.jobId, '', 'the refused submit created no job');
    assert.ok(ctl.active?.absent, 'the refused submit owns no custody');
    ctl.dispose();
    store.dispose();
});

// ---------------------------------------------------------------------------
// Refusals decided before any request (LIFECYCLE CONTRACT): whatever job id the
// card held, a withhold or a saved account the newest roster read no longer
// lists sends no create and no DELETE; a sign-in still running keeps its card,
// and the ordinary paths — a default or typed-name start, the explicit external
// continuation, a repeated press — stay as they were.
// ---------------------------------------------------------------------------

const NOT_HERE = (name) => `${name} is not installed where Claudexor runs and cannot be installed here.`;

test('a withhold reaches a card that still holds its reconciled job id: Connect again creates and cancels nothing', async (t) => {
    // The card used to skip the withhold whenever it held a job id, so the reconciled face's Connect again sent a
    // create for a program the engine cannot install. A released job is no running sign-in to keep.
    const requests = [];
    let creates = 0;
    let withheld = false;
    const host = interactiveHost();
    const ctl = createLoginCardController({
        host, store: null,
        signInWithheld: () => (withheld ? NOT_HERE('Codex') : ''),
        fetchImpl: async (url, init = {}) => {
            requests.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                creates += 1;
                return json(200, { job_id: `job-${creates}`, job: creates === 1
                    ? { state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' } }
                    : { state: 'running', phase: 'awaiting_user' } });
            }
            if (url.endsWith('/reconcile')) {
                return json(200, { job: { state: 'interrupted_unknown', outcome: { reason: 'termination_unconfirmed' },
                    terminationReconciliation: { status: 'empty' } } });
            }
            return json(200, { job: { state: 'running', phase: 'awaiting_user' } });
        },
    });
    t.after(() => ctl.detach());
    await ctl.start('codex', '');
    await ctl.reconcile(ctl.active);
    assert.match(host.innerHTML, /data-login-retry>Connect again</);
    assert.equal(ctl.active.jobId, 'job-1', 'the reconciled card still holds its job id');
    withheld = true;
    const before = requests.length;
    host.click('[data-login-retry]');
    await flush();
    assert.deepEqual(requests.slice(before), [], 'no create and no DELETE left the card');
    assert.match(host.innerHTML, /cannot be installed here/);
    assert.equal(ctl.active.jobId, '', 'the refusal is a card of its own, owning no job');
    assert.equal(ctl.active.custodyStatus, LOGIN_CUSTODY_RELEASED);
    // The withhold lifts (the program installed by hand): the refusal's Try again is the ordinary create.
    withheld = false;
    host.click('[data-login-retry]');
    await flush();
    assert.deepEqual(requests.slice(before), ['POST /api/claudexor/login']);
    assert.equal(ctl.active.jobId, 'job-2');
    ctl.detach();
});

test('Continue in external terminal is refused like any start while withheld, and stays the explicit continuation once it lifts', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const bodies = [];
    let deletes = 0;
    let withheld = false;
    const host = interactiveHost();
    const ctl = createLoginCardController({
        host, store: null,
        signInWithheld: () => (withheld ? NOT_HERE('One') : ''),
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                bodies.push(JSON.parse(init.body));
                return json(200, { job_id: `job-${bodies.length}`, job: { state: 'running' },
                    ...(bodies.at(-1).transport === 'client_pty'
                        ? { attach_command: 'claudexor setup attach job-2', attach_shell: 'posix' } : {}) });
            }
            if (init.method === 'DELETE') {
                deletes += 1;
                return json(200, { job: { state: 'cancelled' } });
            }
            return json(200, { job: { state: 'failed', outcome: { reason: 'command_failed' },
                nativeCommand: { errorCode: 'terminal_transport_failed' } } });
        },
    });
    t.after(() => ctl.detach());
    await ctl.start('one', '');
    t.mock.timers.tick(3000);
    await flush();
    assert.match(host.innerHTML, /data-login-external-terminal/, 'the settled job offers the external continuation');
    withheld = true;
    host.click('[data-login-external-terminal]');
    await flush();
    assert.equal(bodies.length, 1, 'the withheld continuation sent no create');
    assert.equal(deletes, 0, 'and cancelled nothing');
    assert.match(host.innerHTML, /cannot be installed here/);
    // Lifted, the refusal's Try again repeats exactly what was chosen: the external terminal.
    withheld = false;
    host.click('[data-login-retry]');
    await flush();
    assert.equal(bodies.length, 2);
    assert.equal(bodies[1].transport, 'client_pty', 'the explicit external continuation is what the retry repeats');
    assert.match(host.innerHTML, /data-login-external-command/);
    assert.equal(await ctl.dispose(), LOGIN_CUSTODY_RELEASED);
    assert.equal(deletes, 1, 'only the dispose cancels, and only the job it created');
    t.mock.timers.reset();
});

test('a refused start never touches a sign-in still running: no DELETE, no create, its poll and verdict carry on', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const requests = [];
    const said = [];
    let jobState = 'running';
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store: null,
        signInWithheld: (harness) => (harness === 'agy' ? NOT_HERE('Antigravity') : ''),
        notify: (sentence) => said.push(sentence),
        fetchImpl: async (url, init = {}) => {
            requests.push(`${init.method || 'GET'} ${url}`);
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                return json(200, { job_id: 'codex-job', job: { state: 'running', phase: 'awaiting_user' } });
            }
            return json(200, { job: { state: jobState } });
        },
    });
    t.after(() => ctl.detach());
    await ctl.start('codex', '');
    const running = ctl.active;
    const before = requests.length;
    const refused = ctl.start('agy', '');
    assert.equal(ctl.start('agy', ''), refused, 'a repeated refused press rejoins the one operation');
    await refused;
    assert.deepEqual(requests.slice(before), [], 'nothing left the card: no DELETE of the running job, no create');
    assert.equal(ctl.active, running, 'the running sign-in keeps its card');
    assert.deepEqual(said, [NOT_HERE('Antigravity')], 'the refusal is said once, beside it');
    jobState = 'succeeded';
    t.mock.timers.tick(3000);
    await flush();
    assert.deepEqual(requests.slice(before), ['GET /api/claudexor/login/codex-job'], 'its poll was never disarmed');
    assert.match(host.innerHTML, /Signed in\./, 'and its own verdict landed');
    ctl.dispose();
    t.mock.timers.reset();
});

test('a refusal that replaces a settled card mid re-check releases the status poll that card held', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, statusPayload(false)),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        pollMs: 5000,
    });
    let withheld = false;
    let creates = 0;
    const host = fakeHost();
    const ctl = createLoginCardController({
        host, store,
        signInWithheld: () => (withheld ? NOT_HERE('Codex') : ''),
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                creates += 1;
                return json(200, { job_id: 'race-job', job: { state: 'running' } });
            }
            return json(200, { job: { state: 'failed', outcome: { reason: 'auth_not_ready' } } });
        },
    });
    t.after(() => { ctl.detach(); store.dispose(); });
    await ctl.start('codex', '');
    t.mock.timers.tick(3000);
    await flush();
    assert.equal(ctl.active.confirming, true, 'the verification race is being re-checked against live status');
    assert.equal(store.polling, true, 'the re-check holds the shared status poll');
    withheld = true;
    await ctl.start('codex', '');
    assert.equal(creates, 1, 'the refused start created nothing');
    assert.match(host.innerHTML, /cannot be installed here/);
    assert.equal(store.polling, false, 'the replaced card no longer holds the status poll');
    t.mock.timers.tick(10000);
    await flush();
    assert.match(host.innerHTML, /cannot be installed here/, 'the stale re-check repaints nothing over the refusal');
    ctl.dispose();
    store.dispose();
    t.mock.timers.reset();
});

test('Try again on a saved account the newest roster no longer lists creates nothing, and a failed read since keeps that proof', async (t) => {
    // The press chose a saved account; the engine creates a missing profile under the name it is given, so a retry
    // after the owner removed it would bring the account back. A failed read with no earlier proof proves nothing, but
    // it does not undo the card's own proof either: only an answered roster listing the account again, or a name the
    // owner types as new, lets a create go out.
    let roster = ['work'];
    let accountsRead = 'failed';
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, { ...statusPayload(false), reads: { catalog: 'ok', accounts: accountsRead, quota: 'ok' },
            profiles: { profiles: roster.map((id) => ({ profile: { harness_id: 'codex', profile_id: id },
                status: { verification: 'failed' } })), harnessAccounts: [], accountPools: [] } }),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const bodies = [];
    const host = interactiveHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                bodies.push(JSON.parse(init.body));
                return json(503, { error: 'engine busy' });
            }
            return json(404, {});
        },
    });
    t.after(() => { ctl.detach(); store.dispose(); });
    const read = async (state, ids) => { accountsRead = state; roster = ids; await store.refresh(); };
    const retry = async () => { host.click('[data-login-retry]'); await flush(); };
    await read('failed', []);
    await ctl.start('codex', 'work');
    assert.equal(bodies.length, 1, 'a failed read with no earlier proof proves no absence');
    await read('ok', []);
    await retry();
    assert.equal(bodies.length, 1, 'Try again created nothing: the create would bring the removed account back');
    assert.match(host.innerHTML, /no longer saved here/);
    assert.equal(ctl.active.custodyStatus, LOGIN_CUSTODY_UNKNOWN,
        'the refused retry sent nothing, and the earlier create died 503: its unknown outcome is not fabricated into release');
    await read('failed', []);
    await retry();
    assert.equal(bodies.length, 1, 'one failed read since does not let the retry restore it');
    assert.match(host.innerHTML, /no longer saved here/);
    // The standing card is still the EXISTING-account start, so its Try again meets the same proof.
    await read('ok', []);
    await ctl.start('codex', 'work');
    await read('failed', []);
    await retry();
    assert.equal(bodies.length, 1, 'proved removed again, the proof outlasts the failed read');
    await read('ok', ['work']);
    await retry();
    assert.equal(bodies.length, 2, 'an answered roster listing it lets it sign in');
    // The owner's own named add is the one press that may register the name again, whatever the roster proved.
    await ctl.addAccount('codex', 'work');
    assert.deepEqual(bodies.map((body) => body.profile_id), ['work', 'work', 'work'],
        'the same name typed as a new account is the owner\'s own add');
});

test('a failed create whose roster answered empty keeps the refusal through a dead read and back', async (t) => {
    // The Astra seam: the create died, the roster ANSWERED empty (the owner had removed the account), and only
    // then the status read died. The refusal card repaints through that failure; Try again must not re-register
    // the removed name from the older successful roster — the answered empty stays the membership proof until a
    // later ANSWERED roster lists the account again.
    let accountsRead = 'failed';
    let roster = ['work'];
    const store = createClaudexorStatusStore({
        fetchImpl: async () => json(200, { ...statusPayload(false),
            reads: { catalog: 'ok', accounts: accountsRead, quota: 'ok' },
            profiles: { profiles: roster.map((id) => ({ profile: { harness_id: 'codex', profile_id: id },
                status: { verification: 'failed' } })), harnessAccounts: [], accountPools: [] } }),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const bodies = [];
    const host = interactiveHost();
    const ctl = createLoginCardController({
        host, store,
        fetchImpl: async (url, init = {}) => {
            if (url === '/api/claudexor/login' && init.method === 'POST') {
                bodies.push(JSON.parse(init.body));
                return json(503, { error: 'engine busy' });
            }
            return json(404, {});
        },
    });
    t.after(() => { ctl.detach(); store.dispose(); });
    const read = async (state, ids) => { accountsRead = state; roster = ids; await store.refresh(); };
    const retry = async () => { host.click('[data-login-retry]'); await flush(); };
    // The create runs against an answered roster that still lists the account: it goes out and dies 503.
    await read('ok', ['work']);
    await ctl.start('codex', 'work');
    assert.equal(bodies.length, 1, 'the answered roster listed the account, so the create went out');
    // The roster answers EMPTY (the owner removed it on another client) and repaints the standing error card;
    // then the status read dies. Neither may unmake the answered empty.
    await read('ok', []);
    assert.equal(bodies.length, 1);
    ctl.render();
    await read('failed', []);
    await retry();
    assert.equal(bodies.length, 1, 'Retry created nothing: the answered empty outlived the dead read');
    assert.match(host.innerHTML, /no longer saved here/);
    // Only an ANSWERED roster listing the account again lets the name sign back in.
    await read('ok', ['work']);
    await retry();
    assert.equal(bodies.length, 2, 'an answered roster listing it again lets the retry sign in');
});

test('a decision that flips while the earlier sign-in is being cancelled withholds the create; the DELETE stands as answered', async (t) => {
    // Running C, then A: A is allowed, so C's DELETE goes out and waits. Meanwhile A becomes withheld, or its saved
    // account leaves the answered roster. The cancel C asked for stands as the engine answered it; A's create, on its
    // threshold, is withheld by the same local decision — no network read is added for it.
    for (const flip of ['withheld', 'removed']) {
        let withheld = false;
        let roster = ['work'];
        const store = createClaudexorStatusStore({
            fetchImpl: async () => json(200, { ...statusPayload(false), reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
                profiles: { profiles: roster.map((id) => ({ profile: { harness_id: 'agy', profile_id: id },
                    status: { verification: 'failed' } })), harnessAccounts: [], accountPools: [] } }),
            doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
        });
        await store.refresh();
        let releaseDelete = () => {};
        const deleteGate = new Promise((resolve) => { releaseDelete = resolve; });
        const requests = [];
        const host = fakeHost();
        const ctl = createLoginCardController({
            host, store,
            signInWithheld: (harness) => (withheld && harness === 'agy' ? NOT_HERE('Antigravity') : ''),
            fetchImpl: async (url, init = {}) => {
                requests.push(`${init.method || 'GET'} ${url}`);
                if (url === '/api/claudexor/login' && init.method === 'POST') {
                    return json(200, { job_id: 'c-job', job: { state: 'running', phase: 'awaiting_user' } });
                }
                if (init.method === 'DELETE') {
                    await deleteGate;
                    return json(200, { job: { state: 'cancelled' } });
                }
                return json(200, { job: { state: 'running', phase: 'awaiting_user' } });
            },
        });
        t.after(() => { ctl.detach(); store.dispose(); });
        await ctl.start('codex', '');
        const running = ctl.active;
        const started = ctl.start('agy', 'work');
        await flush();
        assert.deepEqual(requests.at(-1), 'DELETE /api/claudexor/login/c-job', `${flip}: A was allowed, so C's cancel went out`);
        if (flip === 'withheld') withheld = true;
        else { roster = []; await store.refresh(); }
        releaseDelete();
        await started;
        assert.equal(requests.filter((request) => request === 'POST /api/claudexor/login').length, 1, `${flip}: only C was created`);
        assert.equal(requests.filter((request) => request.startsWith('DELETE')).length, 1, `${flip}: the one DELETE sent`);
        assert.equal(running.envelope.job.state, 'cancelled', `${flip}: C's cancel stands as the engine answered it`);
        assert.equal(ctl.active.jobId, '', `${flip}: A's refusal is the card, owning no job`);
        assert.match(host.innerHTML, flip === 'withheld' ? /cannot be installed here/ : /no longer saved here/);
    }
});

test('a start blocked by an unproven cancel never advises Retry after a location refusal (#793)', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const expired = { availability: 'unavailable', verification: 'failed', verification_source: 'vendor', detail: 'Session expired.' };
    let status = expired;
    let creates = 0;
    const store = createClaudexorStatusStore({ doc: quietDoc,
        fetchImpl: async () => json(200, agyPayload({ abroad: status, home: expired })) });
    const host = interactiveHost();
    const ctl = createLoginCardController({ host, store, fetchImpl: async (url, init = {}) => {
        if (url === '/api/claudexor/login' && init.method === 'POST') {
            creates += 1;
            return json(200, { job_id: 'job-abroad', job: { state: 'running', profileId: 'abroad' } });
        }
        if (init.method === 'DELETE') return json(503, { error: 'daemon offline' });
        return json(200, { job: { state: 'running', profileId: 'abroad' } });
    } });
    t.after(() => { ctl.detach(); store.dispose(); t.mock.timers.reset(); });
    await store.refresh();
    await ctl.start('agy', 'abroad');
    await ctl.start('agy', 'home');
    assert.equal(creates, 1);
    assert.equal(ctl.active.custodyStatus, LOGIN_CUSTODY_UNKNOWN);
    assert.match(ctl.active.error, /Could not cancel the active sign-in/);
    assert.ok(host.innerHTML.includes('data-login-retry'), 'before refusal, retry still belongs to the card');
    status = AGY_REFUSED;
    await store.refresh({ afterCurrent: true });
    await flush();
    assert.doesNotMatch(host.innerHTML, /data-login-retry|Try again|Retry/);
    assert.ok(host.innerHTML.includes(LOCATION_UNAVAILABLE_SIGNIN_NOTE), host.innerHTML);
    assert.ok(host.innerHTML.includes('data-login-dismiss'));
});
