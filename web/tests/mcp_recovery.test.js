import assert from 'node:assert/strict';
import test from 'node:test';

import { fmt } from '../modules/i18n.js';
import { overlayPage } from './helpers/overlay_page.js';
import { hushLine, pressFor, readLine, receiptOf, takeLine } from '../modules/mcp_receipts.js';
import { LIST_CHANGED, MCP_ADD_ENTRY, MCP_ADD_PATH, STEP_STALE, TWINS_FIX, UNSAVED_SIGN_IN, finishedSignIn, fixHint, listChanged, listingOutcome,
    mcpMove, mcpServerOn, mcpServerPath, mcpServerPlace, refreshOutcome, returnAddressHtml, returnAddressOf, serverFacts, signInOutcome,
    signInRefusal, signInResultHtml, signInSaid, signInSlotHtml, signInView, signInWords, statusWords, stepStale, twinsHtml } from '../modules/mcp_recovery.js';

// Fictional servers: a remote one that signs in here, one whose headers carry a key, a local program, a skill's server.
const on = (row) => ({ id: 'notes', enabled: true, transport: 'streamable_http', tool_count: 2, last_error: null, ...row });

test('a room\'s MCP place names one canonical server ID, and Add\'s address is no server\'s page', () => {
    assert.equal(mcpServerPlace('mcp-server/notes'), 'notes');
    assert.equal(mcpServerPlace('mcp-server/local_files'), 'local_files');
    assert.equal(mcpServerPlace(`mcp-server/${'a'.repeat(24)}`), 'a'.repeat(24), 'at most 24 characters');
    for (const bad of [`mcp-server/${'a'.repeat(25)}`, 'mcp-server/Notes', 'mcp-server/local-files', 'mcp-server/local__files',
        'mcp-server/_notes', 'mcp-server/notes/extra', 'mcp-server/', 'skill-sign-in/notes/google', ['mcp-server/notes'], '', null, undefined]) {
        assert.equal(mcpServerPlace(bad), '', String(bad));
    }
    assert.equal(mcpServerPlace('mcp-server/new'), 'new', 'a server may be called new');
    assert.equal(mcpServerPath('new'), 'tools/new');
    assert.notEqual(MCP_ADD_PATH, mcpServerPath('new'));
    assert.equal(mcpServerPlace(`mcp-server/${MCP_ADD_ENTRY}`), '', 'no server ID can take the entry of Add\'s form');
});

test('only a finished, published and counted listing is a list; any other answer says which part did not happen', () => {
    assert.deepEqual(listingOutcome({ ok: true, complete: true, published: true, tool_count: 0 }),
        { kind: 'listed', code: 'listed', text: '0 tools discovered.', tone: 'ok', details: '', count: 0, again: false });
    assert.equal(listingOutcome({ ok: true, complete: true, published: true, tool_count: 1 }).text, '1 tool discovered.');
    const cases = [
        [{ ok: true, complete: true, published: true }, 'unconfirmed', null],  // no count is unknown, never zero
        [{ ok: true, complete: true, published: true, tool_count: '3' }, 'unconfirmed', null],
        [{ ok: true, tool_count: 3 }, 'unconfirmed', 3],  // an older host's answer without these facts
        [undefined, 'unconfirmed', null],
        [{ ok: false, complete: false, published: true, error: 'timed out' }, 'failed', null],  // `published` records the attempt
        [{ ok: false, retained_previous: true, tool_count: 4, error: 'HTTP 502' }, 'failed_kept', 4],
        [{ ok: true, complete: false, published: true, tool_count: 1 }, 'partial', 1],
        [{ ok: true, complete: true, published: true, partial: true, tool_count: 1 }, 'partial', 1],
        [{ ok: true, partial: true, retained_previous: true, tool_count: 5 }, 'partial_kept', 5],
        [{ ok: true, complete: true, published: false, tool_count: 1, publication_error: 'disk full' }, 'unpublished', 1],
        [{ ok: false, not_started: true, code: 'MCP_SKILL_UNAVAILABLE', error: 'its skill is disabled' }, 'not_started_skill', null],
        [{ ok: false, not_started: true }, 'not_started', null],
        [{ ok: false, not_started: true, code: 'MCP_DISABLED' }, 'not_started_off', null],
        [{ ok: false, code: 'MCP_REFRESH_STALE', error: 'settings changed' }, 'stale', null],
        [{ ok: false, code: 'MCP_REFRESH_STALE', not_started: true }, 'stale_before', null],
        // The server asked for a sign-in or a wider grant before it listed, however the exchange before it went.
        [{ ok: false, code: 'MCP_AUTH_REQUIRED', error: 'HTTP 401' }, 'auth', null],
        [{ ok: false, code: 'MCP_AUTH_REQUIRED', retained_previous: true, tool_count: 4, error: 'HTTP 403' }, 'auth', 4],
        // A sign-in that stands and needs more access, one the server refused, and a scope refusal not said to stand.
        [{ ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'insufficient_scope', signed_in: true, error: 'HTTP 403' }, 'auth_more_access', null],
        [{ ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'insufficient_scope', error: 'HTTP 403' }, 'auth', null],
        [{ ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'token_rejected', signed_in: false, error: 'HTTP 401' }, 'auth_rejected', null],
        [{ ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'refresh_rejected' }, 'auth_rejected', null],
        // A list that failed or arrived in part, and a catalog that was not published: both facts are said.
        [{ ok: false, retained_previous: true, tool_count: 4, error: 'HTTP 502', publication_error: 'disk full' }, 'failed_kept_unpublished', 4],
        [{ ok: true, complete: false, published: false, tool_count: 1, publication_error: 'disk full' }, 'partial_unpublished', 1],
        [{ ok: true, complete: true, published: true, tool_count: 2, retained_previous: true }, 'unconfirmed', 2],
    ];
    for (const [listing, code, count] of cases) {
        const outcome = listingOutcome(listing);
        assert.deepEqual([outcome.code, outcome.count], [code, count], JSON.stringify(listing));
        assert.notEqual(outcome.kind, 'listed');
        assert.equal(outcome.again, ['failed', 'partial', 'unpublished', 'unconfirmed'].includes(outcome.kind), code);
    }
    assert.equal(listingOutcome({ ok: false, retained_previous: true, error: 'HTTP 502' }).text, 'Listing failed. The previous tool list was kept.');
    assert.equal(listingOutcome({ ok: false, error: 'HTTP 502' }).tone, 'danger');
    assert.equal(listingOutcome({ ok: false, error: 'refused', publication_error: 'disk full' }).details, 'refused\ndisk full');
    assert.equal(listingOutcome({ ok: true, complete: false, published: false, publication_error: 'disk full' }).text,
        'Only part of its tool list arrived. The catalog was not published.');
    assert.equal(listingOutcome({ ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'insufficient_scope', signed_in: true }).text,
        'The server needs more access before it lists its tools.');
    assert.equal(listingOutcome({ ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'token_rejected' }).text,
        'The server did not accept the sign-in, so it listed no tools.');
    // Switched off: nothing lists it. Whether a sign-in begun before can still finish is its sign-in's to say (signInView `begun`):
    // a local program has none, and a return that carried this answer has finished already.
    assert.equal(listingOutcome({ ok: false, not_started: true, code: 'MCP_DISABLED' }).text, 'Listing did not start: this server or all MCP servers are off.');
});

test('a sign-in the status offers: its state, why it waits, and none where the server signs in elsewhere', () => {
    const signIn = (sign_in, row = {}) => on({ sign_in, sign_in_supported: true, ...row });
    assert.equal(signInView(on({})), null, 'no sign-in state');
    assert.equal(signInView(signIn({})), null, 'an empty object names no state');
    assert.equal(signInView(signIn({ state: 'future_state' })), null, 'an unknown state offers no OAuth control');
    assert.equal(signInView(signIn({ state: 'sign_in_required', reason: 'expired' }, { sign_in_supported: false })), null, 'its headers sign it in');
    for (const code of ['MCP_CONFIG_ERROR', 'MCP_ID_AMBIGUOUS']) assert.equal(signInView(signIn({ state: 'sign_in_required' }, { code })), null, code);
    assert.deepEqual(signInView(signIn({ state: 'signed_in' })), { state: 'signed_in', blocked: '', begun: false, scope: '', reason: '' });
    const more = signInView(signIn({ state: 'signed_in', reason: 'insufficient_scope', required_scope: 'notes.write' }));
    assert.deepEqual([more.state, more.scope], ['more_access', 'notes.write']);
    assert.equal(signInView(signIn({ state: 'sign_in_required', reason: 'signed_out' })).state, 'signed_out');
    const expired = signInView(signIn({ state: 'sign_in_required', reason: 'expired' }));
    assert.deepEqual([expired.state, expired.reason], ['needed', 'the sign-in expired']);
    assert.equal(signInView(signIn({ state: 'sign_in_required', reason: 'some_new_reason' })).reason, '');
    const needed = signIn({ state: 'sign_in_required', reason: 'expired' });
    assert.match(signInView(needed, { envelope: { sdk_available: false, enabled: true } }).blocked, /cannot run here/);
    assert.match(signInView(needed, { envelope: { sdk_available: true, enabled: false } }).blocked, /All MCP servers are off/);
    assert.match(signInView(needed, { envelope: { sdk_available: true, enabled: true }, enabled: false }).blocked, /This server is off/);
    assert.match(signInView({ ...needed, enabled: false }).blocked, /This server is off/, 'the row\'s own switch by default');
    assert.equal(signInView(needed, { envelope: { sdk_available: true, enabled: true }, enabled: true }).blocked, '');
    // A sign-in begun before and still pending can be finished by hand while switched off, never without the MCP client.
    const pending = signIn({ state: 'sign_in_required', reason: 'expired', pending: true }, { enabled: false });
    assert.deepEqual(['blocked', 'begun'].map((key) => signInView(pending, { envelope: { sdk_available: true, enabled: false } })[key]),
        ['All MCP servers are off. Switch them on in the MCP servers list to sign in.', true]);
    assert.equal(signInView(pending, { envelope: { sdk_available: false, enabled: true } }).begun, false);
    assert.equal(signInView(needed).begun, false, 'nothing begun');
});

// A listing that failed and a call that got no answer, as the status row gives them (ouroboros/mcp_catalog.py): `latest_attempt.ok`
// and `latest_call.ok` false; the library's own words are in `error` and `last_error`.
const DOWN = 'ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception) [ConnectError: All connection attempts failed]';
const unlisted = { listed_at: '2026-12-20T09:00:00Z', latest_attempt: { ok: false, at: '2026-12-20T14:00:00Z', error: DOWN, partial: false }, last_error: DOWN };
const silent = (code) => ({ latest_call: { ok: false, code, at: '2026-12-20T15:00:00Z', since: '2026-12-20T14:00:00Z' } });
const ended = (reason) => ({ sign_in_supported: true, sign_in: { state: 'sign_in_required', reason } });

test('a server that does not work is said in one fact, with its cause in plain words and the one act its cause allows', () => {
    const slack = (row) => mcpMove(on({ id: 'slack', name: 'Slack', ...row }));
    const cases = [
        // It did not answer, or its list failed: it is asked again. A call that got no answer says more than a list that failed.
        [unlisted, 'its tools could not be listed', 'reconnect', 'Reconnect'],
        [silent('MCP_TIMEOUT'), 'no answer in time', 'reconnect', 'Reconnect'],
        [silent('MCP_ERROR'), 'the server could not be reached or refused the call', 'reconnect', 'Reconnect'],
        [silent('MCP_SOMETHING_NEW'), 'no answer', 'reconnect', 'Reconnect'],
        [{ ...unlisted, ...silent('MCP_ERROR') }, 'the server could not be reached or refused the call', 'reconnect', 'Reconnect'],
        // Its sign-in ended: that is the act, whatever else fails with it.
        [{ ...ended('expired'), ...silent('MCP_AUTH_REQUIRED') }, 'the sign-in expired', 'sign_in', 'Sign in again'],
        [{ ...ended('refresh_rejected'), ...unlisted }, 'the provider no longer accepts the sign-in', 'sign_in', 'Sign in again'],
        // Something has to be corrected, and no press of a button does that.
        [{ code: 'MCP_CONFIG_ERROR', tool_count: 0, last_error: 'MCP_CONFIG_ERROR: unsupported transport' }, 'its saved settings could not be loaded', 'open', 'Open'],
        [{ code: 'MCP_ID_AMBIGUOUS', tool_count: 0, configured_count: 2 }, '2 saved servers use this ID, so none of them runs', 'open', 'Open'],
        [{ code: 'MCP_ID_AMBIGUOUS', tool_count: 0 }, 'more than one saved server uses this ID, so none of them runs', 'open', 'Open'],
        [{ transport: 'stdio', skill: 'slack_skill', skill_error: 'MCP_SKILL_UNAVAILABLE: disabled', ...unlisted }, 'its skill can’t run it now', 'open', 'Open'],
    ];
    for (const [row, why, act, button] of cases) {
        assert.deepEqual(slack(row), { said: 'Slack stopped', brief: 'Stopped: Slack', fact: 'Stopped', why, act, button, label: `${button}: Slack`, stopped: true }, JSON.stringify(row));
        const words = Object.values(slack(row)).join(' ');
        assert.doesNotMatch(words, /tools? off|\d+ tools?\b|since|ago/, 'a failed list keeps the last tools, and times stand among the facts of its page');
        assert.doesNotMatch(words, /MCP_|TaskGroup/, 'codes and library text stay behind Details');
    }
    assert.equal(mcpMove(on({ id: 'files', name: '', ...unlisted })).said, 'files stopped', 'a server without a name by its ID');
    assert.equal(mcpMove(on({ id: '', code: 'MCP_CONFIG_ERROR', tool_count: 0 })).said, 'An MCP server stopped', 'a rejected entry can have neither');
    // Waiting for a first sign-in or for more access, it has not stopped, and a first sign-in is no "again".
    const { why: _none, ...first } = slack(ended('not_signed_in'));
    assert.deepEqual(first, { said: 'MCP server Slack needs sign-in', fact: 'Sign-in needed: not signed in yet', act: 'sign_in', button: 'Sign in', label: 'Sign in: Slack' });
    assert.deepEqual([slack(ended('')).fact, slack(ended('some_new_reason')).button], ['Sign-in needed', 'Sign in']);
    const more = slack({ sign_in_supported: true, sign_in: { state: 'signed_in', reason: 'insufficient_scope' } });
    assert.deepEqual([more.said, more.fact, more.act, more.button, more.stopped], ['Slack needs more access', 'Signed in; a call needs more access', 'sign_in', 'Sign in again', undefined]);
});

test('a server that works, is off or was signed out on purpose waits for nothing; one whose list came with a note answers, and no press mends that', () => {
    const none = (row, options) => assert.equal(mcpMove(row, options), null, JSON.stringify([row, options]));
    none(null);
    none(on({}));
    none(on({ latest_call: { ok: true, code: '', at: '2026-12-20T15:00:00Z' } }));  // an answer that reports an error is an answer
    none(on({ latest_call: { at: '2026-12-20T15:00:00Z' } }));
    const down = on({ ...unlisted, ...silent('MCP_ERROR') });
    none({ ...down, enabled: false });
    none(down, { enabled: false });  // switched off since the status was read
    none(down, { envelope: { enabled: false, sdk_available: true } });
    none(down, { envelope: { enabled: true, sdk_available: false } });
    none({ ...down, code: 'MCP_CONFIG_ERROR', enabled: false });
    none(on({ ...ended('signed_out'), ...unlisted }));
    // The listing itself was answered. Its note, its limit of pages or a full disk would be there after every press.
    const answered = { listed_at: '2026-12-20T14:00:00Z', latest_attempt: { ok: true, at: '2026-12-20T14:00:00Z', error: '', partial: false } };
    const noted = [on({ ...answered, last_error: 'MCP_SCHEMA_OPTIONAL_DROPPED: search (format)' }),
        on({ latest_attempt: { ok: true, partial: true } }), on({ ...answered, publication_error: 'No space left on device' })];
    noted.forEach((row) => none(row));

    // The summaries: what stopped comes first, by name when it is one; what no press mends is a fact beside it.
    assert.deepEqual(serverFacts([on({}), ...noted]), { owner: false, stopped: '', rest: ['3 failing'] });
    assert.deepEqual(serverFacts([on({}), on({ name: 'Slack', ...unlisted }), noted[0]]), { owner: true, stopped: 'Slack stopped', rest: ['1 failing'] });
    assert.deepEqual(serverFacts([on(unlisted), on(silent('MCP_TIMEOUT')), on(ended('expired')), on(ended('not_signed_in')), on(ended('signed_out'))]),
        { owner: true, stopped: '3 servers stopped', rest: ['1 needs sign-in'] });
    assert.deepEqual(serverFacts([on(ended('not_signed_in')), on({ sign_in: { state: 'signed_in', reason: 'insufficient_scope' } })]),
        { owner: true, stopped: '', rest: ['2 need sign-in'] });
    assert.deepEqual(serverFacts([]), { owner: false, stopped: '', rest: [] });
    assert.equal(mcpServerOn(on({ code: 'MCP_ID_AMBIGUOUS' })), false, 'a configuration that could not be loaded is not on');
});

test('a finished sign-in is signed in only where the server did not ask again and its settings held, with the step each leaves', () => {
    const listed = { ok: true, complete: true, published: true, tool_count: 2 };
    const asked = { ok: false, code: 'MCP_AUTH_REQUIRED', error: 'HTTP 401' };
    const stale = { ok: false, code: 'MCP_REFRESH_STALE', not_started: true };
    const failed = { ok: false, retained_previous: true, tool_count: 4, error: 'HTTP 503' };
    assert.deepEqual(['signedIn', 'tone', 'next'].map((key) => signInOutcome(listed)[key]), [true, 'ok', '']);
    assert.deepEqual(['signedIn', 'tone', 'next'].map((key) => signInOutcome(failed)[key]), [true, 'warn', 'Press Refresh to list its tools again.']);
    assert.equal(signInOutcome(failed, { away: true }).next,
        'Return to Ouroboros and press Refresh on this server’s page in Extensions › MCP servers to list its tools again.');
    const again = signInOutcome(asked, { button: 'Sign in again' });
    assert.deepEqual([again.signedIn, again.text, again.next],
        [false, 'The server asked for a sign-in or more access before listing its tools.', 'Press Sign in again above.']);
    assert.equal(signInOutcome(asked).next, 'The sign-in line above says what it needs.', 'no button on the page now: no button named');
    assert.equal(signInOutcome(asked, { away: true }).next, 'Return to Ouroboros and sign in again on this server’s page in Extensions › MCP servers.');
    // A sign-in that stands but needs more access is signed in, and its step gives that access; a refused one is not signed in.
    const more = { ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'insufficient_scope', signed_in: true, error: 'HTTP 403' };
    assert.deepEqual(['signedIn', 'next'].map((key) => signInOutcome(more, { button: 'Sign in again' })[key]), [true, 'Press Sign in again above.']);
    assert.equal(signInOutcome(more, { away: true }).next,
        'Return to Ouroboros and sign in again on this server’s page in Extensions › MCP servers to give it that access.');
    assert.equal(signInOutcome({ ...more, reason: 'token_rejected', signed_in: false }).signedIn, false);
    const changed = signInOutcome(stale);
    assert.equal(changed.signedIn, false);
    assert.match(changed.next, /^The sign-in is not confirmed for its current settings: check them here, and sign in again if it asks\.$/);
    assert.match(signInOutcome(stale, { away: true }).next, /^Return to Ouroboros and check its current settings on this server’s page/);
    for (const listing of [asked, stale]) {
        for (const away of [false, true]) assert.doesNotMatch(signInOutcome(listing, { away }).next, /Refresh/, JSON.stringify(listing));
    }
    for (const listing of [{ ok: false, not_started: true }, { ok: false, not_started: true, code: 'MCP_DISABLED' }]) {
        assert.equal(signInOutcome(listing).next, '', 'on its page the status says the rest');
        assert.deepEqual(['signedIn', 'next'].map((key) => signInOutcome(listing, { away: true })[key]),
            [true, 'Check the current connection in Extensions › MCP servers.'], JSON.stringify(listing));
    }
});

test('a Refresh says what its answer confirms and names the step its page offers now', () => {
    assert.equal(refreshOutcome({ ok: true, complete: true, published: true, tool_count: 2 }).text, 'Listed again. 2 tools discovered. No tool was called.');
    assert.equal(refreshOutcome({ ok: false, error: 'HTTP 503' }).text, 'Listing failed.');
    assert.equal(refreshOutcome({ ok: true, complete: true, published: false, tool_count: 1 }).text, 'Listed, but the catalog was not published.');
    const stale = refreshOutcome({ ok: false, code: 'MCP_REFRESH_STALE' });
    assert.deepEqual([stale.text, stale.next], ['The connection or its access changed while it was listing, so that list was set aside.', 'Check the current settings.']);
    for (const listing of [{ ok: true, complete: true, published: true, tool_count: 2 }, { ok: false }]) {
        assert.equal(refreshOutcome(listing, { button: 'Sign in' }).next, '', JSON.stringify(listing));
    }
    const asked = { ok: false, code: 'MCP_AUTH_REQUIRED', error: 'HTTP 401' };
    assert.deepEqual(['text', 'next'].map((key) => refreshOutcome(asked, { button: 'Sign in' })[key]), [listingOutcome(asked).text, 'Press Sign in above.']);
    assert.equal(refreshOutcome(asked).next, 'The sign-in line above says what it needs.');
    assert.deepEqual([refreshOutcome(asked).tone, refreshOutcome(asked).details, refreshOutcome(asked).again], ['warn', 'HTTP 401', false]);
});

test('a sign-in slot keeps its Sign-in options in every state, so the paste and the owner\'s own app are always reachable; a step that waits is off', () => {
    const view = (state, extra = {}) => ({ state, blocked: '', scope: '', reason: '', ...extra });
    assert.deepEqual([null, view('needed', { blocked: 'This server is off. Switch it on to sign in.' }), view('signed_in'), view('more_access'),
        view('signed_out'), view('needed'), view('needed', { reason: 'not signed in yet' }), view('needed', { reason: 'the sign-in expired' })].map(signInWords),
    ['', '', 'Sign in again', 'Sign in again', 'Sign in', 'Sign in', 'Sign in', 'Sign in again'], '"again" only where there was a sign-in');
    for (const state of ['signed_in', 'more_access', 'signed_out', 'needed']) {
        for (const blocked of ['', 'All MCP servers are off. Switch them on in the MCP servers list to sign in.',
            'MCP servers cannot run here, so signing in waits. The MCP servers list says why.']) {
            const html = signInSlotHtml(view(state, { blocked }));
            assert.match(html, /<details class="ui-disclosure mcp-sign-in-details"><summary>Sign-in options<\/summary>/, state);
            for (const part of ['data-mcp-sign-in-action="complete"', 'data-mcp-sign-in-returned', 'data-mcp-sign-in-client-id',
                'data-mcp-sign-in-client-secret', 'data-mcp-sign-in-result="begin"', 'data-mcp-sign-in-result="complete"',
                'data-mcp-sign-in-register hidden']) assert.ok(html.includes(part), `${state}: ${part}`);
            // The one the server waits for is the button of the page's lead, beside the sentence that asks for it.
            const led = !blocked && ['more_access', 'needed'].includes(state);
            assert.deepEqual([html.includes('data-mcp-sign-in-action="begin"'), html.includes('data-mcp-sign-in-fact')], [!blocked && !led, !led],
                `${state}: Sign in only when nothing blocks it, and never twice on a page`);
            assert.equal(html.includes(signInResultHtml('begin', true)), led, `${state}: the line of a press made in the lead takes no room before it has words`);
            assert.equal(html.includes('data-mcp-sign-in-blocked'), Boolean(blocked));
            assert.equal(html.includes('data-mcp-sign-in-action="complete" disabled'), Boolean(blocked), `${state}: Finish sign-in waits with it`);
            const begun = signInSlotHtml(view(state, { blocked, begun: true }));  // unless a sign-in begun before is pending
            assert.deepEqual([begun.includes('action="complete" disabled'), begun.includes('action="begin"')], [false, !blocked && !led], state);
            // Signing out needs no new sign-in: it stays wherever there is one to end, the MCP client missing included.
            assert.equal(html.includes('data-mcp-sign-in-action="sign_out"'), ['signed_in', 'more_access'].includes(state));
        }
    }
    assert.match(signInSlotHtml(view('signed_in')), /data-mcp-sign-in-action="begin">Sign in again</);
    const signedIn = on({ sign_in: { state: 'signed_in' } });
    assert.deepEqual([signInView(signedIn, { envelope: { enabled: false } }).blocked, signInView({ ...signedIn, enabled: false }).blocked],
        ['All MCP servers are off.', 'This server is off.']);
    assert.match(signInSlotHtml(view('needed', { reason: 'the sign-in expired', blocked: 'This server is off. Switch it on to sign in.' })), /Sign-in needed: the sign-in expired/);
    assert.match(signInSlotHtml(view('more_access', { scope: 'notes.write <all>' })), /<code data-i18n-skip>notes\.write &lt;all&gt;<\/code>/);
    assert.ok(signInSlotHtml(view('needed')).includes(`data-mcp-sign-in-unsaved hidden>${UNSAVED_SIGN_IN}`), 'the unsaved line waits hidden');
    assert.ok(signInSlotHtml(view('needed'), { unsaved: true }).includes(`data-mcp-sign-in-unsaved>${UNSAVED_SIGN_IN}`));
    // Each step's result stands on the line of its control: Sign in's after it, Finish sign-in's beside it in Sign-in options,
    // where the return address a refusal names waits hidden before the owner's own app.
    const slot = signInSlotHtml(view('signed_out'));
    const order = ['action="begin"', 'result="begin"', '<summary>', 'action="complete"', 'result="complete"', 'register hidden', 'client-id']
        .map((part) => slot.indexOf(part));
    assert.deepEqual(order, [...order].sort((a, b) => a - b), 'in order');
    assert.ok(!order.includes(-1));
    // Where nothing is pressed in the slot its result line waits quiet, hidden until a step has words there.
    assert.equal(signInResultHtml('begin', true), '<span class="ui-result" data-mcp-sign-in-result="begin" role="status" aria-live="polite" data-mcp-quiet hidden></span>');
});

test('a server that signs in elsewhere is told how it is mended and checked, whether or not anything failed', () => {
    // A local program, a skill's server, two counted servers of one ID and a missing MCP client: their page says these words
    // (settings_tools_models.test.js). Here the cases it does not reach.
    assert.match(fixHint(on({ code: 'MCP_CONFIG_ERROR', last_error: 'bad' })), /^Correct its saved settings here, Save, then press Test\.$/);
    const twins = fixHint(on({ code: 'MCP_ID_AMBIGUOUS', last_error: 'two' }));
    assert.equal(twins, `More than one configured server uses this ID, so none of them runs. ${TWINS_FIX}`, 'uncounted');
    // A remote server without a sign-in here: where a key or token would go, never that one is saved (a header's name proves
    // nothing), whatever its headers are, empty or not; one that could still ask for a sign-in also says where Sign in appears.
    const where = 'If its tools report a sign-in or access problem, a key or token it needs goes in its address or in a header under More: '
        + 'add or replace it, Save, then press Test.';
    for (const row of [{ sign_in_supported: false, auth_configured: true, last_error: '401 Unauthorized' }, { sign_in_supported: false, header_names: ['X-Api-Key'] },
        { sign_in_supported: false, latest_call: { ok: false, code: 'MCP_AUTH_REQUIRED' } }]) {
        assert.equal(fixHint(on({ id: 'keyed_api', ...row })), where, JSON.stringify(row));
    }
    for (const row of [{}, { header_names: [] }, { header_names: ['X-Api-Key'] }, { sign_in_supported: true, last_error: 'reset' }]) {
        assert.equal(fixHint(on(row)), `${where} A server that asks for a sign-in shows Sign in here.`, JSON.stringify(row));
    }
    // Without the MCP client nothing can be checked, so a skill's or a remote server offers no step that cannot run either.
    const unable = (row) => fixHint(on(row), { envelope: { sdk_available: false, enabled: true } });
    for (const row of [{ transport: 'stdio', skill: 'files_skill' }, { auth_configured: true }]) assert.equal(unable(row), unable({ transport: 'stdio' }));
    const keyed = on({ id: 'keyed_api', auth_configured: true, last_error: '401 Unauthorized' });
    assert.equal(fixHint({ ...keyed, sign_in: { state: 'sign_in_required', reason: 'expired' }, sign_in_supported: true }), '', 'its sign-in row speaks');
    assert.equal(fixHint(null), '');
});

test('a finished step is said as the status read after it agrees; a refusal names the return address it gives and a changed list', () => {
    const view = (state) => ({ state, blocked: '', scope: '', reason: '' });
    const listed = { ok: true, complete: true, published: true, tool_count: 4 };
    assert.deepEqual(finishedSignIn({ listing: listed }, view('signed_in')), ['Signed in. 4 tools discovered.', 'ok', '']);
    // Never "Signed in." beside a fact that says signed out or expired, and no step named from a read that failed.
    assert.deepEqual(finishedSignIn({ listing: listed }, view('needed')),
        ['The sign-in finished, but this server is not signed in now. 4 tools discovered. Press Sign in above.', 'warn', '']);
    assert.deepEqual(finishedSignIn({ listing: { ok: false, error: 'HTTP 502' } }, undefined), ['The sign-in finished. Listing failed.', 'warn', 'HTTP 502']);
    const more = { ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'insufficient_scope', signed_in: true, error: 'HTTP 403' };
    assert.deepEqual(finishedSignIn({ listing: more }, view('more_access')),
        ['Signed in. The server needs more access before it lists its tools. Press Sign in again above.', 'warn', 'HTTP 403']);
    assert.deepEqual(finishedSignIn({ action: 'sign_out', revoked: true }, view('signed_out')), ['Signed out; the provider confirmed the revocation.', 'ok']);
    assert.deepEqual(finishedSignIn({ action: 'sign_out', revoked: false }, view('signed_in')),
        ['Signed out here; the provider did not confirm the revocation. This server is signed in again.', 'warn']);
    for (const revoked of [null, undefined]) {  // no revocation address, or nothing to revoke: the host does not say which
        assert.deepEqual(finishedSignIn({ action: 'sign_out', revoked }, view('signed_out')), ['Signed out here.', 'ok'], String(revoked));
    }
    // A list set aside as the connection changed: a server signed in now lists again with Refresh; one that is not, signs in.
    const aside = { ok: false, code: 'MCP_REFRESH_STALE' };
    assert.deepEqual(finishedSignIn({ listing: aside }, view('signed_in')),
        ['The connection or its access changed while it was listing, so that list was set aside. Press Refresh to list its tools again.', 'warn', '']);
    assert.match(finishedSignIn({ listing: aside }, view('needed'))[0], /set aside\. The sign-in is not confirmed for its current settings/);

    const address = 'https://ouroboros.example.test/onboarding/static/provider-return.html';
    assert.equal(returnAddressOf({ error: `check ${address}` }), '');
    assert.equal(returnAddressOf({ redirect_uri: 'http://127.0.0.1:8765/r', error: address }), 'http://127.0.0.1:8765/r', 'the host\'s own field first');
    assert.equal(returnAddressOf({ error: 'no address here' }), '');
    assert.match(returnAddressHtml('https://a.example.test/r?x=<1>'), /<code data-i18n-skip>https:\/\/a\.example\.test\/r\?x=&lt;1&gt;<\/code>$/);

    assert.equal(listChanged({ status: 409, body: { ok: false, code: 'MCP_SETTINGS_CHANGED' } }), true);
    assert.equal(listChanged({ status: 409, body: { error: { code: 'MCP_SETTINGS_CHANGED' } } }), true);
    assert.equal(listChanged({ status: 409, body: { code: 'MCP_ID_AMBIGUOUS' } }), false, 'another conflict');
    assert.equal(listChanged({ status: 200, body: { code: 'MCP_SETTINGS_CHANGED' } }), false);
    assert.equal(listChanged(null), false);
    assert.match(LIST_CHANGED, /^Nothing was done: the server list changed elsewhere\./);
    // The step itself refused as the connection or its access changed: an exchange may have happened, and no list is named.
    for (const body of [{ ok: false, code: 'MCP_REFRESH_STALE' }, { error: { code: 'MCP_REFRESH_STALE' } }]) {
        assert.deepEqual([stepStale({ status: 409, body }), listChanged({ status: 409, body })], [true, false], JSON.stringify(body));
    }
    assert.equal(stepStale({ status: 200, body: { code: 'MCP_REFRESH_STALE' } }), false, 'a listing set aside is an answer, not a refusal');
    assert.doesNotMatch(STEP_STALE, /Nothing was done|tool|list/i);
    // A step that signed nothing in or out, in the host's words; one that went through says nothing here.
    assert.equal(signInRefusal({ ok: true }), null);
    assert.deepEqual(signInRefusal({}), ['No sign-in result was confirmed. Check the server before trying again.', 'warn', '']);
    assert.deepEqual(signInRefusal({ ok: false, reason: 'not_sent', error: 'Sign-in stopped here.', detail: 'TLS' }), ['Sign-in stopped here.', 'warn', 'TLS']);
    assert.match(signInRefusal({ ok: false, reason: 'no_self_registration' }, { button: 'Sign in again', away: true })[0],
        /under Sign-in options on this server’s page and press Sign in again\.$/);
    assert.deepEqual(signInRefusal({ ok: false, reason: 'token_rejected' }), ['Sign-in refused.', 'danger', 'token_rejected']);
});

test('a begun sign-in says its provider page is open only when this press opened it, else where the link to it stands; without a status it advises nothing', () => {
    const view = { state: 'needed', blocked: '', begun: true, scope: '', reason: '' };
    const link = 'https://provider.example.test/authorize', step = { action: 'begin', result: { ok: true, url: link } };
    const began = ['The sign-in step began.', 'muted'];
    assert.deepEqual(signInSaid(step, { view, opened: true, link }),
        { fact: began, words: ['Finish signing in with the provider. This page updates when you come back here.', 'muted'] });
    assert.deepEqual(signInSaid(step, { view, link }).words, ['Finish signing in with the provider: press Open the sign-in page.', 'warn']);
    assert.deepEqual(signInSaid(step, { view, link, away: true }).words,
        ['Finish signing in with the provider: press Open the sign-in page on this server’s page.', 'warn']);
    // No link the page could offer; a status that was not read, offers no sign-in, holds none begun or keeps it waiting.
    for (const at of [{ view }, {}, { view: null, opened: true, link }, { view: { ...view, begun: false }, opened: true, link },
        { view: { ...view, blocked: UNSAVED_SIGN_IN }, opened: true, link }]) {
        assert.deepEqual(signInSaid(step, at), { words: began, fact: began }, JSON.stringify(at));
    }
    const redirect_uri = 'https://ouroboros.example.test/return', error = `Register at ${redirect_uri}`;
    const refusal = { action: 'begin', result: { ok: false, reason: 'no_self_registration', redirect_uri, error } };
    const refused = ['The provider did not register an app for this sign-in.', 'danger'];
    assert.deepEqual(signInSaid(refusal, { view }), { fact: refused, register: redirect_uri,
        words: ['Register an app with this provider, then enter its client ID under Sign-in options and press Sign in.', 'danger', error] });
    assert.deepEqual(signInSaid(refusal), { words: refused, fact: refused }, 'neither the advice nor the address');
    // What the host found changed is said first; its fact is true wherever it is read, the check is this page's advice.
    assert.deepEqual(signInSaid({ action: 'sign_out', changed: 'list' }, { view }),
        { words: [LIST_CHANGED, 'warn'], fact: ['Nothing was done: the server list changed elsewhere.', 'warn'] });
    assert.deepEqual(signInSaid({ action: 'begin', changed: 'step' }, { view }),
        { words: [STEP_STALE, 'warn'], fact: ['The connection or its access changed during this step.', 'warn'] });
});

test('a result line belongs to its newest press, and once what its words rest on is gone only their fact stays', () => {
    const lines = {}, asked = { id: 'notes' };
    const words = ['Listed. Press Sign in.', 'ok', 'raw'], fact = ['Listed.', 'ok', 'raw'];
    const rests = (same, stands) => () => ({ same, stands });
    const [first, second] = [pressFor(asked), pressFor(asked)];
    takeLine(lines, 'list', receiptOf(second, words, { fact }));
    takeLine(lines, 'list', receiptOf(first, ['Late.', 'warn'], { fact: ['Late.', 'warn'] }));
    assert.equal(readLine(lines, 'list', rests(true, true)).text, words[0], 'an older press never takes the line');
    hushLine(lines, 'list');
    takeLine(lines, 'list', receiptOf(first, ['Late.', 'warn']));
    assert.equal(readLine(lines, 'list', rests(true, true)), null, 'nor once a newer one left it empty');

    const said = receiptOf(second, words, { fact, basis: 'one read' });
    takeLine(lines, 'list', said);
    assert.equal(readLine(lines, 'list', rests(true, true)), said, 'the very same line while it stands, so nothing is written again');
    said.open = true;  // its Details, as the owner left them (paintReceipt)
    const bare = readLine(lines, 'list', rests(true, false));
    assert.deepEqual([bare.text, bare.tone, bare.details, bare.open], [...fact, true]);
    assert.equal(readLine(lines, 'list', rests(true, true)), bare, 'old advice never returns');
    const earlier = readLine(lines, 'list', rests(false, false));
    assert.deepEqual([earlier.text, earlier.tone, earlier.details, earlier.open], ['Earlier request: Listed.', 'warn', 'raw', true]);
    assert.equal(readLine(lines, 'list', rests(true, true)), earlier, 'nor does it become the new connection’s own');

    // A press on its way has no fact yet: its line empties with its connection, and its answer still comes.
    const third = pressFor(asked);
    takeLine(lines, 'list', receiptOf(third, ['Contacting the provider...', 'muted']));
    assert.equal(readLine(lines, 'list', rests(false, false)), null);
    takeLine(lines, 'list', receiptOf(third, words, { fact }));
    assert.equal(readLine(lines, 'list', rests(false, false)).text, 'Earlier request: Listed.');
    // Words that stand by themselves (a switch's, Added, Removed) rest on nothing.
    takeLine(lines, 'switch', receiptOf(pressFor(), ['Removed.', 'ok']));
    assert.equal(readLine(lines, 'switch', () => assert.fail('nothing is asked')).text, 'Removed.');
    assert.equal(readLine(lines, 'refresh', rests(true, true)), null, 'nothing was pressed there');
});

test('a status row says its state in one typed line with its tone, and its facts with the exact stamps and the engine\'s text', () => {
    const times = { age: (iso) => `@${iso}`, when: (iso) => `[${iso}]` };
    assert.deepEqual(statusWords(null, times), { label: 'Not listed yet', tone: 'muted', facts: [] }, 'none read for it');
    const failing = statusWords(on({ listed_at: 'T1', latest_attempt: { ok: false, at: 'T2', error: 'HTTP 502' },
        latest_call: { ok: false, code: 'MCP_TIMEOUT', since: 'T3' } }), times);
    assert.deepEqual([failing.label, failing.tone], ['2 tools · listed @T1 · listing failed @T2 · calls not answered since [T3]', 'danger']);
    assert.deepEqual(failing.facts, [['Listed', '[T1] · 2 tools'], ['Last attempt', '[T2] · failed'], ['Calls', 'not answered since [T3] · no answer in time'],
        ['Unanswered call', 'MCP_TIMEOUT', true], ['Error', 'HTTP 502', true]]);
    const refused = statusWords(on({ latest_call: { ok: false, code: 'MCP_ERROR', since: 'T3' } }), times).facts;
    assert.ok(refused.some(([, value]) => value === 'not answered since [T3] · the server could not be reached or refused the call'), 'both are met');
    assert.deepEqual(['label', 'tone'].map((key) => statusWords(on({ listed_at: 'T1' }), times)[key]), ['2 tools · listed @T1', 'ok']);
});

test('saved servers that share one ID are told apart by what differs, and pointed to where all of them are corrected', () => {
    const html = twinsHtml('notes', [
        { entry: { id: 'notes', name: 'Notes A', transport: 'streamable_http', url: 'https://a.example.test/mcp?key=synthetic', enabled: true },
            index: 0, on: true, hidden: true },
        { entry: { name: 'Notes <beta>', transport: 'stdio', command: 'notes-server', enabled: 'no' }, index: 2, on: false, hidden: false },
    ]);
    assert.match(html, /data-mcp-twins/);
    assert.match(html, /2 saved servers use the ID notes, so none of them runs\./);
    assert.deepEqual([...html.matchAll(/data-mcp-twin="(\d+)"/g)].map((match) => match[1]), ['0', '2']);
    for (const part of ['Notes A', 'Entry 1 of the saved list', 'id &quot;notes&quot;', 'HTTP', 'a.example.test/mcp', 'Entry 3 of the saved list',
        'name &quot;Notes &lt;beta&gt;&quot;', 'Local program', 'notes-server']) assert.ok(html.includes(part), part);
    assert.ok(!html.includes('key=synthetic'), 'an address shows its host and path, never its query');
    assert.deepEqual([html.split('a saved key is hidden here').length - 1, (html.match(/ · on</g) || []).length, (html.match(/ · off</g) || []).length],
        [1, 0, 1], 'the hidden-value mark and each switch belong to their own entry');
    assert.match(html, / · on · a saved key is hidden here</);
    assert.match(html, /give each of these entries its own &quot;id&quot; in MCP_SERVERS of settings\.json/);
    assert.ok(!/<button|<input/.test(html), 'nothing on this page changes, merges or reveals an entry');
});

test('a shared ID’s page and a skill’s hint name servers and skills as written, and ask only for the words around them', (t) => {
    const page = overlayPage(t);
    const root = page.draw(twinsHtml('quill_id', [{ entry: { id: 'quill_id', name: 'Settings', transport: 'streamable_http', url: 'https://quill.host/mcp' }, index: 0, on: true },
        { entry: { slug: 'quill_id', transport: 'stdio', command: 'quill-serve' }, index: 1, on: false }]) + `<p>${fixHint({ transport: 'stdio', skill: 'quill_skill' })}</p>`);
    assert.deepEqual(root.querySelectorAll('.ui-row-title').map((node) => node.textContent), ['Settings', 'quill_id'], 'a server may be called Settings');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    assert.ok(asked.includes('{n} saved servers use the ID {id}, so none of them runs.') && asked.includes(TWINS_FIX));
    assert.ok(asked.some((key) => key.startsWith('The skill {skill} runs this server')));
});

test('an earlier request says its fact as it was said: the translator is asked for the words around it, never for the server', (t) => {
    const page = overlayPage(t, { entries: { 'Listed.': { text: 'Перечислено.' }, 'Earlier request: {text}': { text: 'Прежний запрос: {text}' } } });
    const earlier = (fact) => {
        const lines = {};
        takeLine(lines, 'list', receiptOf(pressFor({ id: 'notes' }), [`${fact} Press Sign in.`, 'ok'], { fact: [fact, 'ok'] }));
        return readLine(lines, 'list', () => ({ same: false, stands: false })).text;
    };
    assert.equal(earlier('Listed.'), 'Прежний запрос: Перечислено.');
    const named = earlier(fmt('Removed {server}.', { server: 'Quill notes' }));
    assert.equal(named, 'Прежний запрос: Removed Quill notes.');
    page.draw(`<span>${named}</span>`);
    assert.deepEqual(page.asked().filter((said) => /quill|прежний/i.test(said)), []);
    assert.ok(page.asked().includes('Removed {server}.'));
});
