/** One MCP server's way back to working (docs/DESIGN.md "Settings"): the page a message in a room opens for it, what a
 *  listing's answer confirms and the step it leaves, what its status says of it, what it waits for from the owner
 *  (`mcpMove`) and the sign-in it offers, where a server that signs in elsewhere is mended, and how saved servers that
 *  share one ID are told apart. It keeps no state, so a room's link (chat_media.js), the summaries (settings_home.js,
 *  extensions.js), the server's page (mcp_settings.js) and the provider's return page (provider_return.js) read one
 *  answer each. */
import { fmt } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';

// A server's page is `tools/<id>`, its canonical id: lower-case letters and digits joined by single underscores, at most
// 24 characters (canonical_server_id, ouroboros/mcp_client.py). The Add form's address holds a character no id holds, so
// a server whose id is `new` keeps its own page.
const SERVER_ID = /^[a-z0-9]+(?:_[a-z0-9]+)*$/;
export const MCP_ADD_ENTRY = '+new';
export const MCP_ADD_PATH = `tools/${MCP_ADD_ENTRY}`;
export const mcpServerPath = (id) => `tools/${id}`;

/** The server id an `mcp-server/<id>` place of a links row names (ouroboros/link_actions.py), else ''. Its button opens
 *  that server's page, which reads its own status; nothing is sent or started by the press. */
export function mcpServerPlace(place) {
    const id = typeof place === 'string' && /^mcp-server\/([^/]{1,24})$/.exec(place)?.[1];
    return id && SERVER_ID.test(id) ? id : '';
}

export const toolCountLabel = (count) => `${count} tool${count === 1 ? '' : 's'}`;
export const VIA = { streamable_http: 'HTTP', sse: 'SSE', stdio: 'Local program' };

/** What one listing's answer confirms (a Refresh, or the listing a finished sign-in starts). Only an attempt that finished,
 *  published its catalog and counted its tools is `listed`; any other answer says which part did not happen, and an answer
 *  without these facts (an older host) is not taken for success. `published` alone records the attempt, not a new list, and
 *  an absent count is unknown, never zero; a catalog that could not be published (`publication_error`) is said beside a
 *  failed or partial list. `code` names its words (one English sentence each, apart from a count); `details` is the host's
 *  own text, for Details. */
export function listingOutcome(listing) {
    const said = listing && typeof listing === 'object' ? listing : {};
    const count = Number.isSafeInteger(said.tool_count) && said.tool_count >= 0 ? said.tool_count : null;
    const kept = said.retained_previous === true;
    const details = [said.error, said.publication_error].filter((text) => typeof text === 'string' && text.trim()).join('\n');
    const unpublished = typeof said.publication_error === 'string' && Boolean(said.publication_error.trim());
    const outcome = (kind, text, tone = 'warn', variant = '') => {
        const again = ['failed', 'partial', 'unpublished', 'unconfirmed'].includes(kind);
        const also = unpublished && again && kind !== 'unpublished';  // both facts, each its own sentence
        return { kind, code: [kind, variant, also ? 'unpublished' : ''].filter(Boolean).join('_'), tone, details, count, again,
            text: also ? `${text} The catalog was not published.` : text };
    };
    // The saved connection, its skill binding or the consent used for discovery changed.
    if (said.code === 'MCP_REFRESH_STALE') return said.not_started === true
        ? outcome('stale', 'The connection or its access changed before its tools could be listed.', 'warn', 'before')
        : outcome('stale', 'The connection or its access changed while it was listing, so that list was set aside.');
    // The server would not list before a sign-in or a wider grant (MCPAuthRequired), however the exchange before it went:
    // a sign-in that stands and needs more access, one the server refused, or (an older host) either.
    if (said.code === 'MCP_AUTH_REQUIRED') {
        return said.signed_in === true && said.reason === 'insufficient_scope'
            ? outcome('auth', 'The server needs more access before it lists its tools.', 'warn', 'more_access')
            : ['token_rejected', 'refresh_rejected'].includes(said.reason)
                ? outcome('auth', 'The server did not accept the sign-in, so it listed no tools.', 'warn', 'rejected')
                : outcome('auth', 'The server asked for a sign-in or more access before listing its tools.');
    }
    // Switched off (MCP_DISABLED): nothing lists it then. Whether a sign-in begun before can still finish is its sign-in's to
    // say (signInView `begun`): a local program has none, and a return that carried this answer has already finished.
    if (said.code === 'MCP_DISABLED') return outcome('not_started', 'Listing did not start: this server or all MCP servers are off.', 'warn', 'off');
    if (said.not_started === true) {
        return said.code === 'MCP_SKILL_UNAVAILABLE' ? outcome('not_started', 'Listing did not start: its skill can’t run it now.', 'warn', 'skill')
            : outcome('not_started', 'Listing did not start.');
    }
    if (said.ok === true && said.complete === true && said.published === true && count !== null && said.partial !== true && !kept) {
        return outcome('listed', `${toolCountLabel(count)} discovered.`, 'ok');
    }
    if (said.ok === false) {
        return kept ? outcome('failed', 'Listing failed. The previous tool list was kept.', 'danger', 'kept') : outcome('failed', 'Listing failed.', 'danger');
    }
    if (said.partial === true || (said.ok === true && said.complete === false)) {
        return kept ? outcome('partial', 'Only part of its tool list arrived. The previous list was kept.', 'warn', 'kept')
            : outcome('partial', 'Only part of its tool list arrived.');
    }
    if (said.ok === true && said.published === false) return outcome('unpublished', 'Listed, but the catalog was not published.');
    return outcome('unconfirmed', 'The tool list was not confirmed.');
}

const AWAY = ' on this server’s page in Extensions › MCP servers';
const askedAgain = (button) => (button ? `Press ${button} above.` : 'The sign-in line above says what it needs.');

/** What a finished sign-in confirms, on the server's page (`button`: the sign-in step that page offers now, '' when none)
 *  or, `away`, on the provider's return page: `signedIn` only where the server did not ask again (a sign-in that stands
 *  and needs more access is signed in) and its settings did not change meanwhile, and `next`, the owner's step ('' when
 *  there is none). */
export function signInOutcome(listing, { button = '', away = false } = {}) {
    const outcome = listingOutcome(listing);
    const more = outcome.code === 'auth_more_access';
    const step = (here, there) => (away ? `Return to Ouroboros and ${there}.` : here);
    const next = outcome.kind === 'auth' ? step(askedAgain(button), `sign in again${AWAY}${more ? ' to give it that access' : ''}`)
        : outcome.kind === 'stale' ? step('The sign-in is not confirmed for its current settings: check them here, and sign in again if it asks.',
            `check its current settings${AWAY}, and sign in again there if it asks`)
            : outcome.again ? step('Press Refresh to list its tools again.', `press Refresh${AWAY} to list its tools again`)
                : outcome.kind === 'listed' || !away ? '' : 'Check the current connection in Extensions › MCP servers.';
    return { ...outcome, tone: outcome.kind === 'listed' ? 'ok' : 'warn', signedIn: more || !['auth', 'stale'].includes(outcome.kind), next };
}

/** Finish sign-in's or Sign out's words on the server's page, checked against the sign-in offered by the status read after
 *  it (`view`: null where it offers none, undefined where that read failed): the exchange is said as finished and the
 *  server called signed in or out only where that read agrees, so a result never contradicts the fact beside it (a list
 *  set aside as the connection changed sends a server now signed in to Refresh); a step is named only from a read that
 *  answered. [text, tone, details]. */
export function finishedSignIn({ action = 'complete', listing, revoked } = {}, view) {
    const now = !view ? '' : ['signed_in', 'more_access'].includes(view.state) ? 'in' : 'out';
    if (action === 'sign_out') {
        const text = revoked === true ? 'Signed out; the provider confirmed the revocation.' : revoked === false
            ? 'Signed out here; the provider did not confirm the revocation.' : 'Signed out here.';
        return now === 'in' ? [`${text} This server is signed in again.`, 'warn'] : [text, 'ok'];
    }
    const outcome = signInOutcome(listing, { button: signInWords(view) });
    const lost = outcome.signedIn && now === 'out';  // signed in, and no longer by the read after it
    const lead = !outcome.signedIn ? '' : now === 'in' ? 'Signed in.' : lost ? 'The sign-in finished, but this server is not signed in now.'
        : 'The sign-in finished.';
    const next = view === undefined ? '' : lost ? askedAgain(signInWords(view))
        : outcome.kind === 'stale' && now === 'in' ? 'Press Refresh to list its tools again.' : outcome.next;
    return [[lead, outcome.text, next].filter(Boolean).join(' '), lost ? 'warn' : outcome.tone, outcome.details];
}

const refusedAs = (code) => (error) => error?.status === 409 && [error.body?.code, error.body?.error?.code].includes(code);
/** A step on a saved server the host refused because the saved list changed since the page read it (409
 *  MCP_SETTINGS_CHANGED, CLIENT_CONTRACT): nothing was done, and the owner checks the current settings before acting again. */
export const listChanged = refusedAs('MCP_SETTINGS_CHANGED');
export const LIST_CHANGED_FACT = 'Nothing was done: the server list changed elsewhere.';
export const LIST_CHANGED = `${LIST_CHANGED_FACT} Check the current settings, then try again.`;
/** A sign-in step the host refused as the connection or the access it used changed meanwhile (409 MCP_REFRESH_STALE): the
 *  step's own refusal, which says nothing of a tool list, nor that nothing was done (an exchange or a registration may
 *  already have happened). */
export const stepStale = refusedAs('MCP_REFRESH_STALE');
export const testStale = (error) => stepStale(error) || (error?.status === 200 && error.body?.ok === false && error.body.code === 'MCP_REFRESH_STALE');
export const STEP_STALE_FACT = 'The connection or its access changed during this step.';
export const STEP_STALE = `${STEP_STALE_FACT} Check the current settings before trying again.`;

/** Older hosts give the address in Details only. Never derive a registration address from diagnostic prose. */
export const returnAddressOf = (refusal) => typeof refusal?.redirect_uri === 'string' ? refusal.redirect_uri : '';

/** A Refresh's answer in words, and `next`, the step it leaves on the server's page (`button` as for a sign-in). */
export function refreshOutcome(listing, { button = '' } = {}) {
    const outcome = listingOutcome(listing);
    return { ...outcome, text: outcome.kind === 'listed' ? `Listed again. ${outcome.text} No tool was called.` : outcome.text,
        next: outcome.kind === 'auth' ? askedAgain(button) : outcome.kind === 'stale' ? 'Check the current settings.' : '' };
}

/** The Refresh all result uses the same definition of a confirmed list as a single Refresh. */
export function listingSummary(data) {
    const outcomes = data?.refreshed && typeof data.refreshed === 'object' && !Array.isArray(data.refreshed) ? Object.values(data.refreshed) : null;
    const short = outcomes?.filter((one) => listingOutcome(one).kind !== 'listed').length;
    if (data?.error) return ['Refresh failed.', 'danger', String(data.error)];
    else if (!outcomes) return ['The tool lists were not confirmed.', 'warn'];
    else if (short) return [short === 1 ? 'One server did not confirm a tool list. Check its settings.'
        : `${short} servers did not confirm a tool list. Check their settings.`, 'warn'];
    else if (!outcomes.length) return ['No MCP servers were listed.', 'muted'];
    else return ['Listed again. No tool was called.', 'ok'];
}

// The loader includes rejected configurations in its status, with tool_count: 0 just like an empty live catalog.
const rejectedConfig = (row) => row?.code === 'MCP_CONFIG_ERROR' || row?.code === 'MCP_ID_AMBIGUOUS';
export const mcpServerOn = (row) => row?.enabled === true && Object.hasOwn(row, 'tool_count') && !rejectedConfig(row);
export const configuredServerCount = (rows) => rows.reduce((n, row) => n + (row?.configured_count ?? 1), 0);

// Why a sign-in is needed (`sign_in.reason`, ouroboros/mcp_oauth.py), in words.
const SIGN_IN_REASONS = { not_signed_in: 'not signed in yet', expired: 'the sign-in expired', signed_out: 'signed out',
    refresh_rejected: 'the provider no longer accepts the sign-in', token_rejected: 'the provider no longer accepts the sign-in' };

/** The sign-in a status row offers, or null where this server does not sign in here (a local program, a remote one whose
 *  headers or address carry its credentials, a configuration that could not be loaded) or names no sign-in state.
 *  `state`: signed_in, more_access (signed in; a call needs a wider grant), signed_out or needed.
 *  `blocked` says why Sign in waits: the MCP client cannot run or is off, or the server's saved switch is off.
 *  `begun`: a sign-in begun before is still pending, so Finish sign-in completes it by hand as a browser return would,
 *  even while switched off (never without the MCP client). */
export function signInView(row, { envelope = null, enabled = row?.enabled === true } = {}) {
    const signIn = row?.sign_in;
    if (!['signed_in', 'sign_in_required'].includes(signIn?.state) || rejectedConfig(row)) return null;
    // Sign out can still retire a saved grant locally when the MCP client is missing.
    if (row.sign_in_supported === false && !(envelope?.sdk_available === false && signIn.state === 'signed_in')) return null;
    const state = signIn.state === 'signed_in' ? (signIn.reason === 'insufficient_scope' ? 'more_access' : 'signed_in')
        : signIn.reason === 'signed_out' ? 'signed_out' : 'needed';
    const blocked = envelope?.sdk_available === false ? 'MCP servers cannot run here, so signing in waits. The MCP servers list says why.'
        : envelope?.enabled === false ? `All MCP servers are off.${state === 'signed_in' ? '' : ' Switch them on in the MCP servers list to sign in.'}`
            : !enabled || row.enabled === false ? `This server is off.${state === 'signed_in' ? '' : ' Switch it on to sign in.'}` : '';
    return { state, blocked, begun: envelope?.sdk_available !== false && signIn.pending === true, scope: String(signIn.required_scope || ''),
        reason: Object.hasOwn(SIGN_IN_REASONS, signIn.reason) ? SIGN_IN_REASONS[signIn.reason] : '' };
}

// A sign-in the server waits for and nothing holds; and whether there was one before, which stands or has ended.
const waitsForSignIn = (view) => Boolean(view) && !view.blocked && ['needed', 'more_access'].includes(view.state);
const signedInBefore = (view) => ['signed_in', 'more_access'].includes(view.state)
    || (view.state === 'needed' && view.reason !== '' && view.reason !== SIGN_IN_REASONS.not_signed_in);
/** The words of a server's sign-in button for its view (every place that offers it and the words that send the owner to
 *  it say the same), '' where it offers none. */
export const signInWords = (view) => (!view || view.blocked ? '' : signedInBefore(view) ? 'Sign in again' : 'Sign in');
export const UNSAVED_SIGN_IN = 'Save or discard changes first. Account actions use the saved settings.';

/** What a sign-in step's answer says when it signed nothing in or out, [text, tone, details], or null for a step that went
 *  through. A no-send's fixed words carry its next step; what only this computer should see stays under Details. `button`:
 *  the sign-in the page offers (signInWords); `away`: said off the server's page (its head on the list). */
export function signInRefusal(data, { button = '', away = false, factOnly = false } = {}) {
    if (data?.ok !== true && data?.ok !== false) return [`No sign-in result was confirmed.${factOnly ? '' : ' Check the server before trying again.'}`, 'warn', ''];
    if (data.ok) return null;
    if (data.reason === 'not_sent') return [data.error, 'warn', data.detail || ''];
    if (data.reason === 'no_self_registration') {
        if (factOnly) return ['The provider did not register an app for this sign-in.', 'danger'];
        return [`Register an app with this provider, then enter its client ID under Sign-in options${away ? ' on this server’s page' : ''} and press ${button || 'Sign in'}.`,
            'danger', data.error || ''];
    }
    return ['Sign-in refused.', 'danger', data.error || data.reason || 'unknown reason'];
}

/** What a step of a sign-in says once it was answered and the status read again: its `words`, [text, tone, details]; `fact`,
 *  the part of them that is true wherever it is read later; and `register`, the return address its advice needs. The step:
 *  its `action`, the host's `result` or the request's `failure`, and `changed`, what the host found changed meanwhile ('list',
 *  so nothing was done, or 'step'). `view`: the sign-in that status offers for the connection it was pressed for (undefined
 *  where none could be read for it, and nothing is advised). `opened`: this press opened the provider's page; otherwise the
 *  server's page keeps the `link` to it, and opening it is the owner's step. `away`: said off the server's page. */
export function signInSaid({ action, result, failure, changed }, { view, opened = false, link = '', away = false } = {}) {
    const button = signInWords(view);
    if (changed === 'list') return { words: [LIST_CHANGED, 'warn'], fact: [LIST_CHANGED_FACT, 'warn'] };
    if (changed === 'step') return { words: [STEP_STALE, 'warn'], fact: [STEP_STALE_FACT, 'warn'] };
    if (failure) {
        const words = ['Sign-in failed.', 'danger', String(failure.message || failure)];
        return { words, fact: words };
    }
    if (result?.ok !== true) {
        const fact = signInRefusal(result, { factOnly: true }), register = result?.reason === 'no_self_registration';
        if (register && !button) return { words: fact, fact };
        return { words: signInRefusal(result, { button, away }), fact, register: register ? returnAddressOf(result) : '' };
    }
    if (action === 'begin') {
        const fact = ['The sign-in step began.', 'muted'];
        if (!button || !view.begun || !(opened || link)) return { words: fact, fact };
        return { fact, words: opened ? ['Finish signing in with the provider. This page updates when you come back here.', 'muted']
            : [`Finish signing in with the provider: press Open the sign-in page${away ? ' on this server’s page' : ''}.`, 'warn'] };
    }
    const finished = { ...result, action };
    return { words: finishedSignIn(finished, view), fact: finishedSignIn(finished) };
}

/** The line where a step pressed in a server's sign-in slot says its result: beside the sign-in ('begin', in every form of
 *  the slot; `quiet` where nothing there is pressed, hidden while it has no words) or beside Finish sign-in ('complete'). */
export const signInResultHtml = (at, quiet = false) => `<span class="ui-result" data-mcp-sign-in-result="${at}" role="status" aria-live="polite"${quiet ? ' data-mcp-quiet hidden' : ''}></span>`;

/** A server's sign-in slot: one fact; Sign in, or once signed in Sign in again beside Sign out (a call can be refused while
 *  the sign-in stands; a new one replaces it only when it completes), or why it waits (Sign out still works, and so does
 *  Finish sign-in for a sign-in already begun while the MCP client can run), then the result of the step pressed there; a
 *  line while the form holds unsaved changes; and, in every state, Sign-in options: the requested access, the paste of a
 *  return the browser did not bring back with Finish sign-in and its result, and the owner's own app registration (with the
 *  return address a refusal names), so a step another answer names is always there. While the server waits for its sign-in
 *  the page's lead says so and holds the button (`mcpMove`); the slot keeps the rest, and the result of that button once
 *  it has words. A result's raw words keep their own Details. `opener` is the sign-in page's link. */
export function signInSlotHtml(view, { opener = '', unsaved = false } = {}) {
    const signedIn = view.state === 'signed_in' || view.state === 'more_access', led = waitsForSignIn(view);
    const [tone, fact] = { signed_in: ['ok', 'Signed in'], more_access: ['warn', 'Signed in; a call needs more access'],
        signed_out: ['muted', 'Signed out'], needed: ['warn', view.reason ? `Sign-in needed: ${view.reason}` : 'Sign-in needed'] }[view.state];
    const step = (action, words, off = false) => `<button type="button" class="btn btn-default" data-mcp-sign-in-action="${action}"${off ? ' disabled' : ''}>${words}</button>`;
    const begin = view.blocked ? `<span class="ui-field-help" data-mcp-sign-in-blocked>${escapeHtml(view.blocked)}</span>` : step('begin', signInWords(view));
    return `${led ? '' : `<span class="mcp-server-status mcp-server-status-${tone}" data-mcp-sign-in-fact>${escapeHtml(fact)}</span>
        ${begin}`}${signedIn ? step('sign_out', 'Sign out') : ''}${opener}${signInResultHtml('begin', led)}
        <p class="ui-field-help" data-mcp-sign-in-unsaved${unsaved ? '' : ' hidden'}>${UNSAVED_SIGN_IN}</p>
        <details class="ui-disclosure mcp-sign-in-details"><summary>Sign-in options</summary>
            ${view.scope ? `<p class="ui-field-help">Requested access: <code data-i18n-skip>${escapeHtml(view.scope)}</code></p>` : ''}
            <label class="ui-field-help">If your browser did not come back here after signing in, paste the address it stopped on:
                <input type="text" class="ui-control" data-mcp-sign-in-returned autocomplete="off" spellcheck="false"></label>
            <div class="ui-action-row">${step('complete', 'Finish sign-in', Boolean(view.blocked) && !view.begun)}${signInResultHtml('complete')}</div>
            <p class="ui-field-help" data-mcp-sign-in-register hidden></p>
            <label class="ui-field-help">For a provider that registers no apps itself: your app's client ID and secret, used when you sign in
                <input type="text" class="ui-control" data-mcp-sign-in-client-id placeholder="Client ID" autocomplete="off" spellcheck="false">
                <input type="password" class="ui-control" data-mcp-sign-in-client-secret placeholder="Client secret (optional)" autocomplete="off"></label>
        </details>`;
}

// Its latest tool call got no answer (`latest_call.ok` false, ouroboros/mcp_catalog.py: a timeout, no connection, a refusal by an
// HTTP status or a refused sign-in; an answer that reports an error is an answer), and why (`latest_call.code`, failure_mark).
const callUnanswered = (row) => row?.latest_call?.ok === false;
const UNANSWERED = { MCP_TIMEOUT: 'no answer in time', MCP_ERROR: 'the server could not be reached or refused the call',
    MCP_AUTH_REQUIRED: 'the server asked for a sign-in' };

/** What a server that is on waits for from the owner, or null. One fact, its cause and one act, the same on Ouroboros's card
 *  (settings_home.js), on the server's page and on its line of the list (mcp_settings.js): `said` names the server; `fact` says
 *  it where the name already stands, `brief` in one narrow line, the state first; `why` is the cause ('' where the fact is the
 *  whole of it); `button` is the act's word, `label` the same with the server's name, for a list of such buttons, and
 *  `act` what a press does: 'reconnect' asks the server for its tool list again, 'sign_in' begins a sign-in, 'open' leads to
 *  what has to be corrected. `stopped`: it does not work now; without it, it waits for its first sign-in or for more access.
 *  Null where it works, is off, cannot run here or was signed out on purpose, and where it answers but its list came with a
 *  note, in part or could not be stored (`serverFacts` counts those): no press of the owner's mends that. */
export function mcpMove(row, { envelope = null, enabled = row?.enabled === true } = {}) {
    if (!row || !enabled || row.enabled === false || envelope?.enabled === false || envelope?.sdk_available === false) return null;
    const name = row.name || row.id || { own: 'An MCP server' };  // a rejected entry can have neither
    const pressed = (act, button) => ({ act, button, label: fmt('{action}: {server}', { action: { own: button }, server: name }) });
    const stopped = (why, act = 'open', button = 'Open') => ({ said: fmt('{name} stopped', { name }), brief: fmt('Stopped: {name}', { name }),
        fact: 'Stopped', why, ...pressed(act, button), stopped: true });
    if (row.code === 'MCP_ID_AMBIGUOUS') {
        return stopped(row.configured_count > 1 ? fmt('{n} saved servers use this ID, so none of them runs', { n: row.configured_count })
            : 'more than one saved server uses this ID, so none of them runs');
    }
    if (row.code === 'MCP_CONFIG_ERROR') return stopped('its saved settings could not be loaded');
    if (row.skill_error) return stopped('its skill can’t run it now');
    const signIn = signInView(row, { envelope, enabled });
    if (signIn?.state === 'signed_out') return null;
    if (waitsForSignIn(signIn)) {
        const step = { why: '', ...pressed('sign_in', signInWords(signIn)) };
        if (signIn.state === 'more_access') return { said: fmt('{name} needs more access', { name }), fact: 'Signed in; a call needs more access', ...step };
        return signedInBefore(signIn) ? stopped(signIn.reason, step.act, step.button)
            : { said: fmt('MCP server {name} needs sign-in', { name }), fact: signIn.reason ? `Sign-in needed: ${signIn.reason}` : 'Sign-in needed', ...step };
    }
    if (callUnanswered(row)) return stopped(UNANSWERED[row.latest_call.code] || 'no answer', 'reconnect', 'Reconnect');
    return row.latest_attempt?.ok === false ? stopped('its tools could not be listed', 'reconnect', 'Reconnect') : null;
}

/** What the summaries say of these servers beside how many are on, and whether one waits for the owner (`owner`). `stopped` is
 *  said first, since it is what the row is looked at for: the one server that does not work by its name, several by their
 *  number (`words`: mcpMove's `said`, or its `brief`). `rest`: how many wait for a first sign-in or for more access, and how
 *  many are on with something wrong in their list, which is a fact and no move of the owner's. */
export function serverFacts(rows, words = 'said') {
    const all = rows.map((row) => mcpMove(row)), moves = all.filter(Boolean);
    const stopped = moves.filter((move) => move.stopped), signIn = moves.length - stopped.length;
    const failing = rows.filter((row, at) => mcpServerOn(row) && !all[at]
        && (row.last_error || row.publication_error || row.latest_attempt?.partial || row.latest_attempt?.ok === false)).length;
    return { owner: moves.length > 0,
        stopped: stopped.length > 1 ? fmt('{n} servers stopped', { n: stopped.length }) : stopped[0]?.[words] || '',
        rest: [signIn ? fmt(signIn === 1 ? '{n} needs sign-in' : '{n} need sign-in', { n: signIn }) : '',
            failing ? fmt('{n} failing', { n: failing }) : ''].filter(Boolean) };
}

/** A saved server's status row in words, on its head and its page (`row` null: none read for it): `label`, its state as
 *  one typed line with its `tone` (`age` says a time relative to now), and `facts`, [name, value, raw]: the exact stamps
 *  (`when`) and the engine's own text (`raw`, kept behind Details and out of translation). */
export function statusWords(row, { age, when }) {
    const status = row || {};
    const toolCount = Number(status.tool_count || 0);
    const lastError = String(status.skill_error || status.last_error || '');
    const listedAt = String(status.listed_at || '');
    const attempt = status.latest_attempt;
    // Transport outcome only; `at` dates the change, not the latest call.
    const call = status.latest_call && typeof status.latest_call === 'object' ? status.latest_call : null;
    const unanswered = callUnanswered(status);
    const parts = [listedAt ? `${toolCountLabel(toolCount)} · listed ${age(listedAt)}` : ''];
    if (status.code === 'MCP_ID_AMBIGUOUS') parts.push('duplicate server ID');
    else if (status.code === 'MCP_CONFIG_ERROR') parts.push('invalid settings');
    else if (status.skill_error) parts.push('its skill can’t run it now');  // why in the Error fact; nothing starts
    else if (attempt?.ok === false) parts.push(`listing failed ${age(attempt.at)}`);
    else if (attempt?.partial) parts.push(`listing partial ${age(attempt.at)}`);
    else if (!listedAt) parts.push(attempt ? 'never listed' : 'not listed yet');
    else if (lastError) parts.push('failing');
    if (status.publication_error) parts.push('catalog not published');
    if (unanswered) parts.push(call.since ? `calls not answered since ${when(call.since)}` : 'calls not answered');
    const label = parts.filter(Boolean).join(' · ');
    const tone = lastError || status.publication_error || attempt?.ok === false || unanswered ? 'danger'
        : toolCount > 0 && !attempt?.partial ? 'ok' : listedAt ? 'warn' : 'muted';
    const facts = [
        ['Listed', listedAt ? `${when(listedAt)} · ${toolCountLabel(toolCount)}` : ''],
        ['Last attempt', attempt?.at ? `${when(attempt.at)}${attempt.ok === false ? ' · failed' : attempt.partial ? ' · partial' : ''}` : ''],
        ['Calls', unanswered ? `not answered${call.since ? ` since ${when(call.since)}` : ''} · ${UNANSWERED[call.code] || 'no answer'}`
            : call?.ok === true && call.at ? `answered since ${when(call.at)}` : ''],
        ['Unanswered call', unanswered ? call.code : '', true],
        ['Error', attempt?.ok === false ? String(attempt.error || '') : lastError, true],
        ['Catalog publication', status.publication_error ? String(status.publication_error) : '', true],
    ].filter(([, value]) => value);
    return { label: label.charAt(0).toUpperCase() + label.slice(1), tone, facts };
}

// Saved servers that share one ID: their hidden values never leave this computer through a page, so the source they
// were configured in corrects all of them together (gateway/secret_rows.py refuses a one-entry fix of masked values).
export const TWINS_FIX = 'This page can’t tell their saved values apart, so none of them is changed here. While Ouroboros is stopped, '
    + 'give each of these entries its own "id" in MCP_SERVERS of settings.json in its data folder (or in the MCP_SERVERS value it was '
    + 'started with), keeping each entry’s own address, headers and token. Then start Ouroboros.';

/** How a server without a sign-in here is mended and checked. The words hold whether or not anything failed: a tool that
 *  answers with an error is an answer (`latest_call.ok` true) and says nothing of why, so they stand beside a healthy
 *  status too, and they say where a credential would go, never that one is saved (a header's name proves nothing). A
 *  skill's server is set up on its skill, and what the program needs outside Ouroboros is given there; Refresh or the
 *  skill's card mends neither. '' for a server that signs in here (its sign-in row speaks), has no status yet or whose
 *  way is unknown. */
export function fixHint(row, { envelope = null } = {}) {
    if (!row || typeof row !== 'object') return '';
    if (row.code === 'MCP_CONFIG_ERROR') return 'Correct its saved settings here, Save, then press Test.';
    if (row.code === 'MCP_ID_AMBIGUOUS') {
        return row.configured_count > 1 ? fmt(`{n} configured servers use this ID, so none of them runs. ${TWINS_FIX}`, { n: row.configured_count })
            : `More than one configured server uses this ID, so none of them runs. ${TWINS_FIX}`;
    }
    if (envelope?.sdk_available === false) return 'MCP servers cannot run here, so this server can’t be checked now. The MCP servers list says why.';
    if (signInView(row)) return '';
    const problem = 'If its tools report a sign-in or access problem,';
    if (row.transport === 'stdio') {
        return row.skill ? fmt('The skill {skill} runs this server and is set up on its card in Extensions › Skills. If the program also needs '
            + 'its own sign-in or a permission of this computer, give it outside Ouroboros. Then retry what failed.', { skill: row.skill })
            : `${problem} check the program’s sign-in and command; arguments and environment are under More. Save, then press Test.`;
    }
    if (!['streamable_http', 'sse'].includes(row.transport)) return '';
    return `${problem} a key or token it needs goes in its address or in a header under More: add or replace it, Save, then press Test.`
        + (row.sign_in_supported === false ? '' : ' A server that asks for a sign-in shows Sign in here.');
}

/** The line beside the owner's own app's client ID once a provider asked for one: the return address to register. */
export const returnAddressHtml = (address) => `Register your app for this return address: <code data-i18n-skip>${escapeHtml(address)}</code>`;

// Where one saved entry leads: its address's host and path (never its query), its command or its skill.
function entryReach(entry) {
    if (entry.skill) return `skill ${entry.skill}`;
    if (entry.transport === 'stdio') return String(entry.command || '');
    try { const url = new URL(String(entry.url || '')); return `${url.host}${url.pathname === '/' ? '' : url.pathname}`; } catch { return ''; }
}

/** The page of an ID several saved entries claim (MCP_ID_AMBIGUOUS): none of them runs, so each entry is named by what
 *  tells it apart (its place in the saved list, the ID field as written, its transport, where it leads, its switch and
 *  whether it holds a hidden value), and the page says where all of them are corrected together. `entries`: {entry,
 *  index, on, hidden}, in the saved list's order (`on`: its switch as the loader reads it). */
export function twinsHtml(id, entries) {
    const raw = (text) => (text ? ` · <span data-i18n-skip>${escapeHtml(text)}</span>` : '');
    const rows = entries.map(({ entry, index, on, hidden }) => {
        const written = ['id', 'slug', 'name'].find((key) => String(entry[key] ?? '').trim());
        return `<div class="ui-row settings-row" data-mcp-twin="${index}"><p class="ui-row-title"${written ? ' data-i18n-authored' : ''}>${escapeHtml(String(entry.name || written && entry[written] || 'MCP server'))}</p>
            <p class="ui-row-meta"><span>${escapeHtml(fmt('Entry {n} of the saved list', { n: index + 1 }))}${raw(written ? `${written} "${entry[written]}"` : '')}`
            + ` · ${escapeHtml(VIA[entry.transport] || String(entry.transport || 'HTTP'))}${raw(entryReach(entry))} · ${on ? 'on' : 'off'}`
            + `${hidden ? ' · a saved key is hidden here' : ''}</span></p></div>`;
    }).join('');
    return `<section class="ui-card settings-card" data-mcp-twins>
        <p class="settings-card-lead"><span class="ui-status" data-tone="warn">${escapeHtml(fmt('{n} saved servers use the ID {id}, so none of them runs.', { n: entries.length, id }))}</span></p>
        <div class="settings-rows">${rows}</div>
        <p class="ui-field-help">${escapeHtml(TWINS_FIX)}</p>
    </section>`;
}
