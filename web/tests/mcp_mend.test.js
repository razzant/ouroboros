// One MCP server asked for its tool list again (mcp_mend.js): what is sent, what an answer may claim, and what the server's
// line says meanwhile. The places that press it are tested where they live: Ouroboros's card (settings_home.test.js), the
// server's page and its line of the list (settings_tools_models.test.js). Fictional servers; nothing is contacted.
import assert from 'node:assert/strict';
import test from 'node:test';

import { askForTools, mendButtonHtml, mendLine, mendSaid, reconnect, refreshSaid, seenOf } from '../modules/mcp_mend.js';
import { LIST_CHANGED, LIST_CHANGED_FACT, mcpMove } from '../modules/mcp_recovery.js';

const DOWN = 'ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception) [ConnectError: All connection attempts failed]';
const LISTED = { ok: true, complete: true, published: true, tool_count: 11 };
const FAILED = { ok: false, complete: false, published: true, retained_previous: true, tool_count: 11, error: DOWN };
const STOPPED = mcpMove({ id: 'slack', name: 'Slack', enabled: true, tool_count: 11, latest_attempt: { ok: false, error: DOWN } });
const refusal = (status, body) => Object.assign(new Error(body.error || `HTTP ${status}`), { status, body });
const changedList = refusal(409, { ok: false, code: 'MCP_SETTINGS_CHANGED', error: 'MCP settings changed.' });

/** The host's answers, in turn; what was sent to it is kept. */
function host(t, ...answers) {
    const sent = [], kept = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
        sent.push([url, init.method, JSON.parse(init.body)]);
        const [status, body] = answers.shift();
        return { ok: status < 400, status, json: async () => body };
    };
    t.after(() => { globalThis.fetch = kept; });
    return sent;
}

test('one question for one server, with the revision of the list it was drawn from where there is one; the status is read after the answer', async (t) => {
    const sent = host(t, [200, LISTED], [200, FAILED], [200, { ok: false, code: 'MCP_REFRESH_STALE' }], [409, { ok: false, code: 'MCP_SETTINGS_CHANGED', error: 'changed' }]);
    const reads = [], read = (changed) => { reads.push([sent.length, changed]); };
    assert.deepEqual(await askForTools('slack', { read }), { answer: LISTED, failure: null, changed: false });
    assert.deepEqual((await askForTools('slack', { list: 'list@4', read })).answer, FAILED);
    assert.equal((await askForTools('slack', { read })).answer.code, 'MCP_REFRESH_STALE');
    const refused = await askForTools('slack', { read });
    assert.deepEqual([refused.answer, refused.failure.status, refused.changed], [undefined, 409, true], 'a refused question is no answer of the server');
    assert.deepEqual(sent.map(([url, method, body]) => [url, method, body]), [
        ['/api/mcp/refresh', 'POST', { server_id: 'slack' }],
        ['/api/mcp/refresh', 'POST', { server_id: 'slack', if_unchanged: { MCP_SERVERS: 'list@4' } }],
        ['/api/mcp/refresh', 'POST', { server_id: 'slack' }], ['/api/mcp/refresh', 'POST', { server_id: 'slack' }]]);
    assert.deepEqual(reads, [[1, false], [2, false], [3, true], [4, true]], 'after each answer, and told when the server asked is not the saved one any more');
});

test('a server answers again only when it gave its list, with the count that list returned; anything else says what did not happen', () => {
    assert.deepEqual(mendSaid({ answer: LISTED, failure: null }), { answers: true, text: '11 tools', tone: 'ok', details: '' });
    assert.equal(mendSaid({ answer: { ...LISTED, tool_count: 1 } }).text, '1 tool');
    // It answered, and part of what it said is missing here: both are said.
    assert.deepEqual([{ ...LISTED, complete: false }, { ...LISTED, published: false, publication_error: 'disk full' }].map((answer) => mendSaid({ answer }))
        .map(({ answers, text, tone, details }) => [answers, text, tone, details]), [
        [true, 'Only part of its tool list arrived.', 'warn', ''], [true, 'Listed, but the catalog was not published.', 'warn', 'disk full']]);
    // The count of a failed answer is the old list's, so it is never said as news.
    assert.deepEqual(mendSaid({ answer: FAILED }), { answers: false, text: 'its tools still could not be listed', tone: 'danger', details: DOWN });
    for (const [answer, text] of [[{ ok: false, not_started: true, error: 'MCP listing NOT STARTED: paused' }, 'Listing did not start.'],  // the owner paused
        [{ ok: false, not_started: true, code: 'MCP_DISABLED' }, 'Listing did not start: this server or all MCP servers are off.'],
        [{ ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'token_rejected' }, 'The server did not accept the sign-in, so it listed no tools.'],
        [{ ok: false, code: 'MCP_REFRESH_STALE' }, 'The connection or its access changed while it was listing, so that list was set aside.'],
        [{ ok: true, tool_count: 11 }, 'The tool list was not confirmed.'], [undefined, 'The tool list was not confirmed.']]) {
        assert.deepEqual([mendSaid({ answer }).answers, mendSaid({ answer }).text], [false, text], JSON.stringify(answer));
    }
    // A changed list is said as changed settings, and a request that never came through says nothing of the server.
    assert.deepEqual(mendSaid({ failure: changedList }), { answers: false, text: LIST_CHANGED, tone: 'warn' });
    const lost = mendSaid({ failure: new TypeError('Failed to fetch') });
    assert.deepEqual([lost.answers, lost.text, lost.details], [false, "Couldn't reach Ouroboros.", 'Failed to fetch']);
});

test('Refresh keeps its own words: what it listed, the step its page offers, and the part that stays true', () => {
    assert.deepEqual(refreshSaid({ answer: LISTED }).words, ['Listed again. 11 tools discovered. No tool was called.', 'ok', '']);
    assert.deepEqual(refreshSaid({ failure: changedList }), { words: [LIST_CHANGED, 'warn', undefined], fact: [LIST_CHANGED_FACT, 'warn', undefined] });
    assert.deepEqual(refreshSaid({ failure: new Error('HTTP 500') }).words, ['Refresh failed.', 'danger', 'HTTP 500']);
    const auth = { ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'token_rejected' };
    assert.match(refreshSaid({ answer: auth }, { button: 'Sign in again' }).words[0], /listed no tools\. Press Sign in again above\.$/);
    assert.match(refreshSaid({ answer: auth }).words[0], /listed no tools\.$/, 'no button, no step');
});

test('a server\'s line: asked, still stopped with the reason and the button, answering again; the status outranks what a press was told', () => {
    assert.equal(mendLine(null, undefined), null, 'its ordinary state');
    assert.equal(mendLine(STOPPED, undefined), STOPPED);
    const asking = mendLine(STOPPED, { asking: STOPPED });
    assert.deepEqual([asking.said, asking.fact, asking.why, asking.button, asking.asking], ['Slack stopped', 'Stopped', 'asking again...', 'Reconnect', true]);
    const told = (answer) => ({ ...mendSaid({ answer }), seen: ['list@4', 'row'] }), NOW = ['list@4', 'row'];
    const failed = mendLine(STOPPED, told(FAILED), NOW);
    assert.deepEqual([failed.fact, failed.why, failed.button, failed.details], ['Stopped', 'its tools still could not be listed', 'Reconnect', DOWN]);
    const healed = told(LISTED), again = mendLine(null, healed, NOW, { name: 'Slack' });
    assert.deepEqual([again.said, again.fact, again.why, again.tone, again.button, again.act], ['Slack answers again', 'Answers again', '11 tools', 'ok', undefined, undefined]);
    assert.equal(mendLine(STOPPED, healed, NOW), STOPPED, 'a call failed since: it is never said to answer beside that');
    const part = mendLine(STOPPED, told({ ...LISTED, complete: false, partial: true }), NOW);
    assert.deepEqual([part.fact, part.why, part.button], ['Stopped', 'Only part of its tool list arrived.', 'Reconnect'],
        'a part of the list ends no unanswered call: the press is answered all the same');
    assert.equal(mendLine(null, told(FAILED), NOW), null, 'it came back by itself: no old failure stands');
    const signIn = mcpMove({ id: 'slack', name: 'Slack', enabled: true, tool_count: 11, sign_in: { state: 'sign_in_required', reason: 'expired' } });
    assert.equal(mendLine(signIn, told(FAILED), NOW), signIn, 'the press found out what it is: the sign-in speaks');
    // Beside changes not saved yet the button would ask the saved server: a Save has it asked, and a press under way goes on.
    const unsaved = mendLine(STOPPED, told(FAILED), NOW, { unsaved: true });
    assert.deepEqual([unsaved.fact, unsaved.why, unsaved.act, unsaved.button],
        ['Stopped', 'its tools could not be listed · save your changes first, then it is asked again', undefined, undefined]);
    assert.equal(mendLine(STOPPED, { asking: STOPPED }, NOW, { unsaved: true }).asking, true);
    assert.equal(mendLine(signIn, undefined, NOW, { unsaved: true }), signIn);
    // The line of the list carries one button, by its cause, named with its server; a correction is no press there.
    assert.match(mendButtonHtml(STOPPED), /data-entry-mend aria-label="Reconnect: Slack">Reconnect</);
    assert.match(mendButtonHtml(asking), /data-entry-mend aria-label="Reconnect: Slack" aria-disabled="true">Reconnect</);
    assert.match(mendButtonHtml(signIn), /data-entry-sign-in aria-label="Sign in again: Slack">Sign in again</);
    for (const line of [null, again, mcpMove({ id: 'slack', enabled: true, tool_count: 0, code: 'MCP_CONFIG_ERROR' })]) assert.equal(mendButtonHtml(line), '');
});

test('the words of a press end with the first status that says something else of the server than the one read after it', () => {
    const envelope = { enabled: true, sdk_available: true };
    const row = { id: 'slack', name: 'Slack', enabled: true, tool_count: 11, listed_at: '2026-12-27T09:00:00Z', latest_attempt: { ok: true, at: '2026-12-27T09:00:00Z' },
        sign_in: { state: 'signed_in' } };
    const down = { ...row, latest_attempt: { ok: false, at: '2026-12-27T09:00:00Z', error: DOWN } };
    const says = (answer, before, after, { list = 'list@4', now = envelope, unsaved } = {}) => mendLine(mcpMove(after, { envelope: now }),
        { ...mendSaid({ answer }), seen: seenOf('list@4', before, envelope) }, seenOf(list, after, now, unsaved), { name: 'Slack' })?.why;
    assert.deepEqual([says(LISTED, row, { ...row, tool_count: 11 }), says(FAILED, down, { ...down })], ['11 tools', 'its tools still could not be listed'],
        'the same facts read again keep them');
    for (const [what, after, options] of [['a newer list', { ...row, listed_at: '2026-12-27T09:05:00Z', tool_count: 5 }], ['signed out', { ...row, sign_in: { state: 'sign_in_required', reason: 'signed_out' } }],
        ['off', { ...row, enabled: false }], ['all off', row, { now: { ...envelope, enabled: false } }], ['another server under the ID', row, { list: 'list@5' }],
        ['a call answered since', { ...row, latest_call: { ok: true, at: '2026-12-27T09:06:00Z' } }], ['the address edited', row, { unsaved: true }]]) {
        assert.equal(says(LISTED, row, after, options), undefined, what);
    }
    assert.equal(says(FAILED, down, { ...row, latest_call: { ok: false, code: 'MCP_TIMEOUT' } }), 'no answer in time', 'an old failure does not cover a new cause');
    assert.equal(says(FAILED, down, { ...down, latest_attempt: { ...down.latest_attempt, at: '2026-12-27T09:07:00Z' } }), 'its tools could not be listed');
});

test('a press asks once and is told once; of a list saved meanwhile its answer says nothing but that', async () => {
    const mends = new Map(), painted = [], gates = [];
    let list = 'list@4';
    const place = { mends, seen: () => [list, 'row'], paint: () => painted.push(JSON.stringify(mends.get('slack') || null)), ask: () => new Promise((resolve) => gates.push(resolve)) };
    const first = reconnect('slack', STOPPED, place);
    await reconnect('slack', STOPPED, place);
    assert.deepEqual([gates.length, painted.length, mends.get('slack').asking], [1, 1, STOPPED], 'a second press waits for the first');
    gates[0]({ answer: FAILED });
    await first;
    assert.deepEqual([painted.length, mends.get('slack').answers, mends.get('slack').seen], [2, false, ['list@4', 'row']]);
    const gone = reconnect('slack', STOPPED, place);
    list = 'list@5';
    gates[1]({ answer: LISTED });
    await gone;
    assert.equal(mends.has('slack'), false);
    const refused = reconnect('slack', STOPPED, place);
    list = 'list@6';
    gates[2]({ failure: changedList, changed: true });
    await refused;
    assert.deepEqual([mends.get('slack').text, mends.get('slack').seen[0]], [LIST_CHANGED, 'list@6']);
    const open = mcpMove({ id: 'slack', enabled: true, tool_count: 0, code: 'MCP_CONFIG_ERROR' });
    for (const move of [open, null]) await reconnect('slack', move, place);
    assert.equal(gates.length, 3, 'only a stopped server is asked');
});
