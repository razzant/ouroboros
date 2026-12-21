import assert from 'node:assert/strict';
import test from 'node:test';
import { accountCreditsMarkup, confirmAllowCredits, createAccountCreditsStore, creditAccountFor, creditAccounts,
    CLAUDE_USAGE_URL } from '../modules/account_credits.js';
import { accountResourcesMarkup } from '../modules/account_resources.js';

const codex = { harnessId: 'codex', profileId: 'work', mode: 'native_credits', payerId: 'payer-938472',
    payerLabel: 'Codex payer (…938472)', enabled: false, revision: 'rev-1', eligible: false, reason: 'consent_disabled' };
const on = { ...codex, enabled: true, revision: 'rev-2', eligible: true, reason: null };
const nextPayer = { ...codex, payerId: 'payer-520431', payerLabel: 'Codex payer (…520431)', revision: 'rev-3' };
const spare = { ...codex, profileId: 'spare', revision: 'rev-spare' };
const claude = { harnessId: 'claude', profileId: 'dev', mode: 'provider_managed', payerId: null, payerLabel: null,
    enabled: false, revision: null, eligible: false, reason: 'provider_managed' };
const envelope = (...accounts) => ({ client: 'ouroboros', accounts });
const row = { harness: 'codex', profile_id: 'work', kind: 'profile', enabled: true, identity: { display_name: 'Work' } };
const claudeRow = { ...row, harness: 'claude', profile_id: 'dev' };
const reply = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => structuredClone(body) });
const read = (...accounts) => reply(200, envelope(...accounts));
const defer = () => { let end; const promise = new Promise(resolve => { end = resolve; }); return { promise, end }; };

function gateway(...script) {
    const calls = [];
    const notices = [];
    const store = createAccountCreditsStore({ lifetimeMs: 100, onChanged: () => notices.push('read again'), fetchImpl: async (url, init = {}) => {
        calls.push({ url, method: init.method || 'GET', body: init.body ? JSON.parse(init.body) : null });
        const answer = script.shift();
        if (answer instanceof Error) throw answer;
        assert.ok(answer, 'unscripted request');
        return answer;
    } });
    return { store, notices, calls, methods: () => calls.map(call => call.method), here: () => creditAccountFor(store.state.accounts, row),
        html: (target = row) => accountCreditsMarkup(target, store.state) };
}
const buttons = html => ({ allow: /data-credit-allow/.test(html), revoke: /data-credit-revoke/.test(html) });

test('empty is known, malformed settings are not: no filtering, truthy booleans or duplicate targets', async () => {
    assert.deepEqual(creditAccounts(envelope()), []);
    assert.deepEqual(creditAccounts(envelope(codex, claude)), [codex, claude]);
    const malformed = [{ accounts: [] }, envelope(codex, { ...codex }), envelope({ ...codex, enabled: 'false' }),
        envelope({ ...on, revision: null }), envelope({ ...codex, eligible: 1 }), envelope({ ...claude, mode: 'future' }),
        envelope(null), envelope({ ...codex, reason: undefined }), envelope({ ...on, reason: 'payer_unconfirmed' }),
        envelope({ ...codex, eligible: true, reason: null })];
    for (const body of malformed) assert.equal(creditAccounts(body), null);
    const gw = gateway(reply(200, malformed[1]));
    await gw.store.read();
    assert.equal(gw.store.state.read, 'failed');
    assert.doesNotMatch(gw.html(), />Off<|>On<|data-credit-allow|data-credit-revoke/);
    assert.match(accountResourcesMarkup(row, null, { credits: gw.store.state }),
        /<dt>Credit settings<\/dt><dd>Last read failed: Unreadable list of credit settings\.<\/dd>/);
});

test('native payer has Off/On, while uncertain and old engines do not invent controls', () => {
    const html = (account, read = 'ok') => accountCreditsMarkup(row, { read, accounts: [account] }, { panelId: 'p' });
    assert.match(html(codex), />Off</);
    assert.match(html(codex), /aria-labelledby="p-credits"/);
    assert.deepEqual(buttons(html(codex)), { allow: true, revoke: false });
    assert.match(html(on), />On</);
    assert.deepEqual(buttons(html(on)), { allow: false, revoke: true });
    const unknown = { ...codex, payerId: null, payerLabel: null, revision: null, reason: 'payer_unconfirmed' };
    assert.match(html(unknown), />Off<.*billing account could not be confirmed/s);
    assert.deepEqual(buttons(html(unknown)), { allow: false, revoke: false });
    assert.equal(html(codex, 'unsupported'), '');
    assert.match(html({ ...on, eligible: false, reason: 'included_usage_remaining' }), /Included usage is still available/);
    assert.match(html({ ...on, eligible: false, reason: 'provider_spending_blocked' }), /provider has blocked extra spending/);
    for (const read of ['unread', 'unsupported', 'failed', 'ok']) {
        const info = accountCreditsMarkup(claudeRow, { read, accounts: [] });
        assert.match(info, /href="https:\/\/claude\.ai\/settings\/usage"/);
        assert.equal(CLAUDE_USAGE_URL, 'https://claude.ai/settings/usage');
        assert.deepEqual(buttons(info), { allow: false, revoke: false });
    }
});

test('the verified payer can opt in while Off; the saved permission need not establish current availability', async () => {
    const unavailable = { ...on, eligible: false, reason: 'credits_unavailable' };
    const gw = gateway(read(codex, spare), read(unavailable));
    await gw.store.read();
    assert.equal(await gw.store.set(gw.here(), true), 'saved');
    assert.deepEqual(gw.calls[1], { url: '/api/owner/claudexor/account-credits', method: 'PATCH', body: {
        harnessId: 'codex', profileId: 'work', payerId: codex.payerId, revision: 'rev-1', enabled: true } });
    assert.deepEqual(gw.store.state.accounts, [unavailable], 'the whole PATCH list replaces the old one');
    assert.match(gw.html(), />On<.*New requests cannot use credits right now\./s);
    assert.doesNotMatch(gw.html(), /data-resource-reading="credit-result"/);
    assert.deepEqual(gw.notices, ['read again'], 'a confirmed save tells other windows to read');
});

test('an unverified label or account policy never offers or sends an opt-in', async () => {
    for (const item of [{ ...codex, payerLabel: null }, ...['payer_changed', 'payer_unconfirmed', 'profile_disabled',
        'paid_fallback_disabled', 'owner_reserve'].map(reason => ({ ...codex, reason }))]) {
        const gw = gateway(read(item));
        await gw.store.read();
        assert.match(gw.html(), />Off</);
        assert.deepEqual(buttons(gw.html()), { allow: false, revoke: false });
        assert.equal(await gw.store.set(gw.here(), true), null);
        assert.deepEqual(gw.methods(), ['GET']);
    }
});

test('a disconnected, disabled or old payer can revoke in one action without granting the new payer', async () => {
    for (const reason of ['payer_changed', 'payer_unconfirmed', 'profile_disabled', null]) {
        const current = reason === null ? on : { ...on, eligible: false, reason,
            payerLabel: reason === 'profile_disabled' ? on.payerLabel : 'Previous payer (…938472)' };
        const gw = gateway(read(current), ...(reason === null ? [new Error('Disconnected')] : []), read(nextPayer));
        await gw.store.read();
        if (reason === null) await gw.store.read(); // last-known A while connection is down
        const disabled = { ...row, enabled: false };
        const html = gw.html(disabled);
        assert.match(html, reason === 'profile_disabled' ? /Account disabled.*Codex payer/s
            : /Previous permission.*(?:Previous|Codex) payer/s);
        assert.doesNotMatch(html, />On<|data-credit-allow/);
        assert.match(html, /data-credit-revoke[^>]*aria-disabled="false"/);
        assert.equal(await gw.store.set(gw.here(), false), 'saved');
        assert.deepEqual(gw.calls.at(-1).body, { harnessId: 'codex', profileId: 'work', payerId: on.payerId, revision: 'rev-2', enabled: false });
        assert.match(gw.html(), />Off<.*520431/s);
        assert.equal(gw.methods().filter(method => method === 'PATCH').length, 1);
    }
});

test('older GET success, refusal, or 501 cannot overwrite a newer PATCH or its readback', async () => {
    for (const status of [200, 503, 501]) {
        const slow = defer();
        const gw = gateway(read(on, spare), slow.promise, read(nextPayer));
        await gw.store.read();
        const old = gw.store.read();
        await gw.store.set(gw.here(), false);
        slow.end(status === 200 ? read(on, spare) : reply(status, {}));
        await old;
        assert.equal(gw.store.state.read, 'ok');
        assert.deepEqual(gw.store.state.accounts, [nextPayer]);
        assert.match(gw.html(), />Off<.*520431/s);
        assert.doesNotMatch(gw.html(), /data-resource-reading="credit-result"/);
    }
});

test('focus joins a passive read; a real quota change replaces it even after repeated focus', async () => {
    const first = defer(), second = defer();
    const gw = gateway(read(codex), first.promise, second.promise);
    await gw.store.read();
    gw.store.refreshOnReturn();
    await Promise.resolve();
    assert.deepEqual(gw.methods(), ['GET', 'GET']);
    const stale = gw.store.read();
    gw.store.refreshOnReturn();
    await Promise.resolve();
    gw.store.refreshOnReturn();
    await Promise.resolve();
    assert.deepEqual(gw.methods(), ['GET', 'GET']);
    assert.match(gw.html(), /Unknown.*Checking credit settings/s);
    gw.store.setResourceRefresh(false, true);
    await Promise.resolve();
    const fresh = gw.store.read();
    assert.deepEqual(gw.methods(), ['GET', 'GET', 'GET']);
    first.end(read(on));
    await stale;
    assert.match(gw.html(), /Unknown.*Checking credit settings/s);
    assert.doesNotMatch(gw.html(), />On<|data-credit-allow|data-credit-revoke/);
    second.end(read(nextPayer));
    await fresh;
    assert.match(gw.html(), />Off<.*520431/s);
});

test('provider refresh hides old effective consent and discards a read issued before it settled', async () => {
    const old = defer();
    const current = defer();
    const gw = gateway(read(on), old.promise, current.promise);
    await gw.store.read();
    const earlier = gw.store.read();
    gw.store.setResourceRefresh(true);
    await gw.store.read();
    assert.deepEqual(gw.methods(), ['GET', 'GET']);
    assert.match(gw.html(), /Previous permission.*Checking credit settings/s);
    assert.doesNotMatch(gw.html(), />On<|data-credit-allow/);
    gw.store.setResourceRefresh(false);
    await Promise.resolve();
    assert.deepEqual(gw.methods(), ['GET', 'GET', 'GET']);
    const refreshed = gw.store.read();
    current.end(read(nextPayer));
    await refreshed;
    old.end(read(on));
    await earlier;
    assert.match(gw.html(), />Off<.*520431/s);
    assert.doesNotMatch(gw.html(), /938472|>On</);
});

test('saving just before a resource refresh cannot present that write as current afterwards', async () => {
    const written = defer();
    const current = defer();
    const gw = gateway(read(codex), written.promise, current.promise);
    await gw.store.read();
    const saving = gw.store.set(gw.here(), true);
    gw.store.setResourceRefresh(true);
    gw.store.setResourceRefresh(false);
    await Promise.resolve();
    assert.deepEqual(gw.methods(), ['GET', 'PATCH']);
    written.end(read(on));
    assert.equal(await saving, 'saved');
    assert.match(gw.html(), /Previous permission/);
    assert.doesNotMatch(gw.html(), />On</);
    assert.deepEqual(gw.methods(), ['GET', 'PATCH', 'GET']);
    const refreshed = gw.store.read();
    current.end(read(nextPayer));
    await refreshed;
    assert.match(gw.html(), />Off<.*520431/s);
});

test('changed passive payer evidence fences a pending GET and coalesces a reread', async () => {
    const old = defer(), current = defer();
    const unknown = { ...on, payerLabel: 'Previous payer (…938472)', eligible: false, reason: 'payer_unconfirmed' };
    const gw = gateway(read(on), old.promise, current.promise, read(nextPayer));
    await gw.store.read();
    const before = gw.store.read();
    gw.store.setResourceRefresh(false, true);
    gw.store.setResourceRefresh(false, true);
    assert.match(gw.html(), /Previous permission/);
    assert.deepEqual(buttons(gw.html()), { allow: false, revoke: true });
    await Promise.resolve();
    const after = gw.store.read();
    assert.deepEqual(gw.methods(), ['GET', 'GET', 'GET']);
    old.end(read(on));
    await before;
    assert.doesNotMatch(gw.html(), />On<|data-credit-allow/);
    current.end(read(unknown));
    await after;
    assert.match(gw.html(), /Previous permission.*Previous payer/s);
    assert.equal(await gw.store.set(gw.here(), false), 'saved');
    assert.equal(gw.calls.at(-1).body.payerId, on.payerId);
    assert.match(gw.html(), />Off<.*520431/s);
});

test('writes on different rows cannot race whole-list responses or send a stale conflicting revision', async () => {
    const slow = defer();
    const gw = gateway(read(codex, spare), slow.promise);
    await gw.store.read();
    const before = gw.here();
    const first = gw.store.set(before, true);
    await gw.store.read(); // ordinary refresh does not start during the write
    assert.equal(await gw.store.set(before, true), null);
    assert.equal(await gw.store.set(spare, true), null);
    slow.end(read(on, spare));
    assert.equal(await first, 'saved');
    assert.equal(await gw.store.set(before, true), null);
    assert.deepEqual(gw.methods(), ['GET', 'PATCH']);
});

test('ambiguous 2xx, timeout, and 409 reconcile once by a fresh GET, never count as saved', async () => {
    // `committed`: whether the readback shows a setting other than the one this window showed before the write.
    for (const [answer, expected, committed] of [[{ ...reply(200, {}), json: async () => { throw new Error('no JSON'); } }, 'unconfirmed', true],
        [reply(200, envelope({ ...on, payerId: 'wrong' })), 'unconfirmed', true],
        [read(codex), 'unconfirmed', false], [read({ ...codex, revision: 'rev-x' }), 'unconfirmed', true],
        [new Promise(() => {}), 'unconfirmed', true], [reply(409, {}), 'changed', true]]) {
        const gw = gateway(read(codex), answer, committed ? read(on) : read(codex));
        await gw.store.read();
        assert.equal(await gw.store.set(gw.here(), true), expected);
        assert.deepEqual(gw.methods(), ['GET', 'PATCH', 'GET']);
        assert.match(gw.html(), committed ? />On</ : />Off</, 'the current engine fact, not a confirmation of our PATCH');
        assert.match(gw.html(), expected === 'changed' ? /This setting changed/ : /Change not confirmed/);
        // Only a read that establishes the changed setting tells other windows, whose Off or On is now stale.
        assert.deepEqual(gw.notices, committed ? ['read again'] : []);
    }
});

test('failed readback keeps its own reason and blocks resending until a successful check', async () => {
    const gw = gateway(read(codex), new Error('Network down'), new Error('Readback still down'), read(on));
    await gw.store.read();
    const original = gw.here();
    assert.equal(await gw.store.set(original, true), 'unconfirmed');
    assert.deepEqual(gw.notices, [], 'a failed read establishes nothing for other windows');
    assert.match(gw.html(), /The setting could not be checked again/);
    assert.doesNotMatch(gw.html(), /data-credit-allow/);
    assert.match(gw.html(), /Credit settings could not be read/);
    assert.match(accountResourcesMarkup(row, null, { credits: gw.store.state }),
        /<dt>Credit settings<\/dt><dd>Last read failed: <span data-i18n-authored>Readback still down<\/span><\/dd>/);
    assert.equal(await gw.store.set(original, true), null);
    await gw.store.read();
    assert.deepEqual(gw.notices, ['read again'], 'the later check that shows the change still tells other windows');
    assert.match(gw.html(), />On</);
    assert.match(gw.html(), /Change not confirmed/);
    assert.deepEqual(gw.methods(), ['GET', 'PATCH', 'GET', 'GET']);
});

test('a lost PATCH followed by a removed account invalidates peers once, even on a later read', async () => {
    for (const firstReadFails of [false, true]) {
        const gw = gateway(read(codex, spare), new Error('Network down'),
            ...(firstReadFails ? [new Error('Readback still down')] : []), read(spare), read(spare));
        await gw.store.read();
        assert.equal(await gw.store.set(gw.here(), true), 'unconfirmed');
        assert.deepEqual(gw.methods(), ['GET', 'PATCH', 'GET']);
        assert.deepEqual(gw.notices, firstReadFails ? [] : ['read again']);
        if (firstReadFails) await gw.store.read();
        assert.equal(gw.store.state.read, 'ok');
        assert.equal(gw.here(), null);
        assert.match(gw.html(), /Change not confirmed.*The account did not appear in the latest check/s);
        assert.deepEqual(buttons(gw.html()), { allow: false, revoke: false });
        await gw.store.read();
        assert.deepEqual(gw.notices, ['read again']);
        assert.deepEqual(gw.methods(), ['GET', 'PATCH', 'GET', 'GET', ...(firstReadFails ? ['GET'] : [])]);
    }
});

test('one confirmed save can resolve another row’s pending readback without a second notice', async () => {
    const spareOn = { ...on, profileId: spare.profileId, revision: 'rev-spare-on' };
    const saved = { ...spare, revision: 'rev-spare-off' };
    const gw = gateway(read(codex, spareOn), new Error('Network down'), new Error('Readback still down'),
        read(nextPayer, saved), read(nextPayer, saved));
    await gw.store.read();
    assert.equal(await gw.store.set(gw.here(), true), 'unconfirmed');
    assert.deepEqual(gw.notices, []);
    assert.equal(await gw.store.set(spareOn, false), 'saved');
    assert.equal(gw.calls[3].body.revision, spareOn.revision);
    assert.match(gw.html(), />Off<.*520431.*Change not confirmed/s);
    assert.deepEqual(gw.notices, ['read again'], 'one snapshot is enough to tell peers about both changes');
    await gw.store.read();
    assert.deepEqual(gw.notices, ['read again']);
    assert.deepEqual(gw.methods(), ['GET', 'PATCH', 'GET', 'PATCH', 'GET']);
});

test('a definite engine refusal is shown without raw code, and 501 removes write controls', async () => {
    for (const [status, label] of [[403, /administrator/], [401, /Access to this setting was denied/],
        [501, /This engine cannot change credit settings/]]) {
        const gw = gateway(read(codex), reply(status, { error: 'Opaque refusal from Profile-Example' }));
        await gw.store.read();
        await gw.store.set(gw.here(), true);
        assert.match(gw.html(), label);
        assert.doesNotMatch(gw.html(), /Profile-Example/);
        assert.equal(buttons(gw.html()).allow, status !== 501);
        assert.deepEqual(gw.methods(), ['GET', 'PATCH']);
    }
});

test('confirmation names the account and payer, states scope and limits, and Cancel sends nothing', async () => {
    const gw = gateway(read(codex), read(on));
    await gw.store.read();
    const account = gw.here();
    let asked;
    assert.equal(await confirmAllowCredits(row, account, { store: gw.store, dialogImpl: async value => { asked = value; return false; } }), false);
    assert.deepEqual(gw.methods(), ['GET']);
    assert.match(asked.body, /This installation.*purchased credits for Codex text requests.*subagents, reviews and background work.*until you turn it off/);
    const fact = label => asked.details.rows.find(item => item.label === label).value;
    assert.match(fact('Order'), /Included usage for the same model, then its credits, then any configured fallback/);
    assert.match(fact('Account'), /Auto.*other accounts.*pin.*selected account/);
    assert.equal(fact('Budget'), 'Limits count only known costs. More requests can use credits while charges are unknown.');
    assert.match(fact('Reset and refill'), /no reset and buys no credits.*provider may refill them automatically/);
    assert.equal(fact('Billed to'), codex.payerLabel);
    assert.equal(asked.focusCancel, true);
    assert.equal(await confirmAllowCredits(row, account, { store: gw.store, dialogImpl: async () => true }), 'saved');
    assert.deepEqual(gw.methods(), ['GET', 'PATCH']);
});

test('an open confirmation cannot authorize a different revision, payer, client or page', async () => {
    for (const snapshot of [envelope(nextPayer), envelope({ ...codex, revision: 'rev-11' }), envelope({ ...codex, payerLabel: null }),
        { ...envelope(codex), client: 'new-client' }, envelope({ ...codex, profileId: 'replacement' }), null]) {
        const gw = gateway(read(codex), reply(200, snapshot));
        await gw.store.read();
        assert.equal(await confirmAllowCredits(row, gw.here(), { store: gw.store, stillHere: () => !!snapshot,
            dialogImpl: async () => { if (snapshot) await gw.store.read(); return true; } }), false);
        assert.ok(gw.methods().every(method => method === 'GET'));
    }
});

test('a stale gesture does not open an opt-in confirmation after a replacement read', async () => {
    const latest = defer();
    const gw = gateway(read(codex), latest.promise);
    await gw.store.read();
    const account = gw.here();
    gw.store.refreshOnReturn();
    const pending = gw.store.read();
    assert.equal(await confirmAllowCredits(row, account, { store: gw.store, dialogImpl: () => assert.fail('stale gesture') }), false);
    latest.end(read(codex));
    await pending;
    assert.deepEqual(gw.methods(), ['GET', 'GET']);
    assert.equal(buttons(gw.html()).allow, true, 'a new gesture is available');
});

test('a page leaving while its write has no answer tells other windows once, then reads and sends nothing more', async () => {
    // The engine's answer never arrives, so neither a refusal nor a read has told peers what the write did.
    for (const late of [read(on), reply(403, {})]) {
        const answer = defer();
        const gw = gateway(read(codex), answer.promise);
        await gw.store.read();
        const saving = gw.store.set(gw.here(), true);
        gw.store.dispose();
        assert.deepEqual(gw.notices, ['read again'], 'the page that knew about the write asks the others to read');
        // A late answer, of either kind, reaches a page that is gone and changes nothing it told the others.
        answer.end(late);
        assert.equal(await saving, null);
        gw.store.dispose();
        assert.deepEqual(gw.notices, ['read again'], 'a second disposal adds no second signal');
        await gw.store.read();
        assert.deepEqual(gw.methods(), ['GET', 'PATCH'], 'nothing is read, and nothing is sent again, from a page that left');
        assert.equal(await gw.store.set(gw.here(), false), null);
        assert.deepEqual(gw.methods(), ['GET', 'PATCH']);
    }
});

test('a settled write adds no leaving signal: a save and a read already told peers, a refusal changed nothing', async () => {
    const lost = new Error('Disconnected');
    const LEAVING = Symbol('the page leaves while its readback is in flight, so that answer arrives too late to count');
    // [PATCH answer, readback, the outcome returned, notices once the write settled, notices after the page left]
    for (const [write, readback, outcome, settled, left] of [
        [read(on), null, 'saved', ['read again'], ['read again']],
        [reply(403, {}), null, 'refused', [], []],
        [lost, new Error('Readback down'), 'unconfirmed', [], ['read again']], // unread: only leaving can tell
        [lost, read(on), 'unconfirmed', ['read again'], ['read again']], // the read showed the change already
        [lost, read(codex), 'unconfirmed', [], []], // the read showed no change
        [lost, LEAVING, null, ['read again'], ['read again']],
    ]) {
        const holder = {};
        const shown = { ok: true, status: 200, json: async () => {
            holder.gw.store.dispose();
            return structuredClone(envelope(on));
        } };
        const gw = holder.gw = gateway(read(codex), write, ...(readback ? [readback === LEAVING ? shown : readback, new Error('later')] : []));
        await gw.store.read();
        assert.equal(await gw.store.set(gw.here(), true), outcome);
        assert.deepEqual(gw.notices, settled);
        gw.store.dispose();
        assert.deepEqual(gw.notices, left);
        assert.deepEqual(gw.methods(), readback ? ['GET', 'PATCH', 'GET'] : ['GET', 'PATCH'],
            'the leaving page reads nothing more and sends its write once');
    }
});

test('the leaving signal reaches a visible window with an older read in flight, which cannot undo the fresh answer', async () => {
    const older = defer(), fresh = defer();
    const gw = gateway(read(codex), older.promise, fresh.promise, read({ ...codex, revision: 'rev-3' }));
    await gw.store.read();
    const before = gw.store.read();
    gw.store.invalidate(); // what the shared change signal does in a window that is open
    const after = gw.store.read();
    assert.deepEqual(gw.methods(), ['GET', 'GET', 'GET']);
    older.end(read(codex));
    await before;
    assert.match(gw.html(), /Unknown.*Checking credit settings/s, 'the old answer is fenced, not adopted');
    assert.deepEqual(buttons(gw.html()), { allow: false, revoke: false });
    fresh.end(read(on));
    await after;
    assert.match(gw.html(), />On</);
    assert.deepEqual(buttons(gw.html()), { allow: false, revoke: true }, 'the permission can be turned off here');
    assert.equal(await gw.store.set(gw.here(), false), 'saved');
    assert.deepEqual(gw.calls.at(-1).body, { harnessId: 'codex', profileId: 'work', payerId: on.payerId, revision: 'rev-2', enabled: false });
});

test('credits and included usage are separate facts in the same Resources panel', () => {
    const payload = { quota: [{ subject: { harness: 'codex', subject_id: 'work' }, freshness: 'fresh', source: 's',
        constraints: [{ id: 'w', label: 'Weekly', used_ratio: 1 }] }], quota_absences: [], resources: [],
    resource_capabilities: { read: true, refresh: true, reset: true } };
    const html = accountResourcesMarkup(row, payload, { credits: { read: 'ok', accounts: [on] } });
    assert.match(html, /100% used/);
    assert.match(html, /data-credit-revoke/);
    assert.ok(html.indexOf('Reset options') < html.indexOf('Credits after included usage'));
    assert.ok(html.indexOf('Credits after included usage') < html.indexOf('Source details'));
    const blocked = accountResourcesMarkup(row, payload, { credits: { read: 'ok',
        accounts: [{ ...on, eligible: false, reason: 'provider_spending_blocked' }] } });
    assert.match(blocked, /<dt>Credit mode<\/dt><dd><span data-i18n-authored>native_credits · provider_spending_blocked<\/span><\/dd>/);
    assert.match(blocked, /<div class="resource-age">The provider has blocked extra spending\.<\/div>/);
});
