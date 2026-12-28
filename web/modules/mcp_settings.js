/** Settings › Extensions › MCP servers (docs/DESIGN.md "Settings"). The list (`tools`): the tool client's switch, one head per tool
 *  server with its state (one that does not work says why, with the one button that mends it: mcp_recovery.js mcpMove)
 *  and its switch, Add, and the fold. A server's page (`tools/<id>`; Add's form is `tools/+new`): that state and button
 *  first, its form with Test, its own Save and Remove, and its sign-in. A head's switch and a form's Save each write one
 *  entry of MCP_SERVERS from a fresh read (settings_controls.js writeEntry); a list that changed meanwhile is refused and
 *  shown again. A saved credential stays masked and kept until the owner edits it. The status is read when a page is
 *  shown; only Test, Refresh, Reconnect and Sign in start anything. */
import { fetchJson, jsonPost } from './api_client.js';
import { fmt, tx } from './i18n.js';
import { absoluteTime, escapeHtmlAttr as escapeHtml, safeExternalUrl } from './utils.js';
import { formatRelativeAge, openExternalViaHostBridge, revealNewRow } from './ui_helpers.js';
import { resetSecretReveals } from './settings_secrets.js';
import {
    renderHeaderFields, bindHeaderFields, collectServer, credentialPayload, headerKeepsSavedValues, keepsHidden, keptHeaderNames,
    looksMasked, headerDraftRows, headerImportFacts, headerRevision, headerSubmission, replacesMaskedValue, resetHeaderRows,
    serverForTest, settleHeaderRows, serverIdentity, validateHeaderFields, canonicalServerId, HEADER_PLACEHOLDER, TRANSPORTS,
    flagScalar, refusedFieldsMessage, settingFlagOn, unsupportedFields,
} from './mcp_header_fields.js';
import { endpointChange, openMcpImportDialog } from './mcp_import_dialog.js';
import { clientIdDraft, followList, holdsLine, hushLine, paintCardReceipts, paintReceipt, pressFor, readLine, receiptOf, retainSignIns,
    editDoubts, editObservation, observeTestList, receiptBasis, takeLine, testPress,
    listShown, editorShown, routeOwns, editorOwns } from './mcp_receipts.js';
import { askForTools, detailsHtml, mendButtonHtml, mendLine, paintServerLead, reconnect, refreshSaid, seenOf, serverLeadHtml } from './mcp_mend.js';
import { MCP_ADD_ENTRY, MCP_ADD_PATH, VIA, configuredServerCount, fixHint, listChanged, LIST_CHANGED, LIST_CHANGED_FACT, listingSummary,
    mcpMove, signInResultHtml, signInSaid, signInSlotHtml, signInView, signInWords, statusWords,
    stepStale, STEP_STALE, STEP_STALE_FACT, testStale, toolCountLabel, twinsHtml, UNSAVED_SIGN_IN } from './mcp_recovery.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { EXTERNAL_LINK_MARK, controlIcon, doorNameHtml } from './page_icons.js';
import { CODECS, CONFIRMS, bindSettingRows, commitSetting, outcomeLine, setButtonBusy, settingsRow, writeEntry } from './settings_controls.js';
import { registerSettingsPage } from './settings_pages.js';
import { rowsOf } from './settings_rows.js';
import { setResult } from './ui_primitives.js';

const KEY = 'MCP_SERVERS';

let mcpServers = [];        // the saved servers in the document's order; each object is also the draft of its form
let draftServer = null;     // the server of Add's form, until its first Save
let loaded = false;
let reloadSerial = 0;
let savedGeneration = 0;
let [mcpStatusByServer, mcpStatusEnvelope] = [{}, undefined];
// The revision of the saved list this page shows (its last read), which a step on a saved server names: the host refuses the
// step (409 MCP_SETTINGS_CHANGED) when that list changed since. A read without one names none.
let listToken = '';
const shownList = () => (listToken ? { if_unchanged: { [KEY]: listToken } } : {});
// A status names the list it was read with (`server_list_token`; an older host names none), and a reused ID can name another
// server: a status of another list than the page's pairs with no server here (after one more read, refreshStatus) until they agree.
let statusList;
const unpaired = () => typeof statusList === 'string' && Boolean(listToken) && statusList !== listToken;
const STATUS_UNAVAILABLE = 'MCP status unavailable';
// A read that did not answer is read afresh on its Retry (a new request, never the one still waiting).
const retryHtml = (hidden = false) => `<button type="button" class="btn btn-default btn-sm" data-mcp-status-retry${hidden ? ' hidden' : ''}>Retry</button>`;
// Back leads to the server's service, or where a jump came from; this is the way to every server.
const TO_LIST = '<button type="button" class="btn btn-default" data-mcp-to-list>Show all MCP servers</button>', TO_LIST_HTML = `<div class="ui-action-row">${TO_LIST}</div>`;
let settingsUnread = false; // even a warm read can fail; keep the form, retire its sign-in controls
const UNREAD = 'The MCP server settings could not be read.';
const readIssue = () => settingsUnread ? UNREAD : mcpStatusEnvelope === null || unpaired() ? STATUS_UNAVAILABLE : '';
let listView = null;        // the list on screen: { el, ctx, heads, visit }
let editorView = null;      // the form on screen: { host, path, entry, server, ctx, visit }
// The stored identity used by writeEntry and kept secrets, the saved address and switch, and the entry as read.
const savedMcpSecrets = new WeakMap();
// The form's own words (Save, Discard, a refused field, a conflict) follow the form; a Test's belong to the visit (SAID).
const cardMessages = new WeakMap();
const [draftGenerations, pendingActions] = [new WeakMap(), new WeakMap()];
// The sign-in this window runs for a saved connection (targetOf): `busy`, a step on its way (a second press waits for it), and
// `url`, the provider's page of the one it began. It outlives the visit; a newer Begin, its end or its connection's leaves none.
const signIns = new Map();
const dirty = new WeakSet();      // typed into and not saved: a read keeps such a form
const saving = new WeakMap();     // one Save (writing/reading) or Discard (discarding) per form, across mounts
// Saved canonical id → a typed draft the read did not confirm: one whose Save landed but whose entry was not read back as
// sent, or one whose entry changed elsewhere. It stays the page's form, and Save refuses, until the owner discards it.
const heldDrafts = new Map();
// A stale or unanswered write keeps its draft until Discard. A new form never claims a stored entry's ID.
const staleDrafts = new WeakMap();
const DISCARD_FAILED = 'The current settings could not be read. Press Discard changes again to load them.';
const READBACK_CONFLICT = 'Earlier changes saved. The current server settings could not be confirmed. Your latest edits are unsaved. Discard changes to load the current settings.';
const CHANGED_CONFLICT = 'Not saved: the server list changed elsewhere. Your edits are kept here, unsaved; discard them to start again from the current list.';
const UNCONFIRMED_CONFLICT = 'Not confirmed: this Save may have been stored. Your edits are kept here; discard them to load what the server holds now.';
const DRAFT_CHANGED = 'Not tested: the server list changed. If you used a switch, wait for it to finish and press Test again. If the conflict persists, re-enter the hidden values or discard your edits to load the saved settings.';
const conflictWords = (server) => staleDrafts.get(server)
    || (savedMcpSecrets.get(server)?.submitted ? READBACK_CONFLICT : CHANGED_CONFLICT);
const HELD_STATE = 'Unsaved changes · not on the saved list';  // a held form's state, on its head or its page
const moreOpen = new WeakSet();   // the form's More fold, as the owner left it
const wanted = new WeakMap();     // a switch in flight -> the value pressed, shown until the answer comes
const GONE = new Error('changed elsewhere');
const CANCELLED = new Error('save cancelled');
const NAMES = new Map();          // page id -> name, for the page's title

const emptyServer = () => ({ id: '', name: '', enabled: false, transport: 'streamable_http', url: '', command: '', args: [],
    auth_header: 'Authorization', auth_token: '', allowed_tools: [] });

const isLive = (server) => savedMcpSecrets.has(server);
const serverName = (server) => String(server?.name || server?.id || server?.slug || 'MCP server');
/** The id of a server's page: its canonical identity (id, slug or name), as the status keys it. */
const pageId = (server) => canonicalServerId(isLive(server) ? savedMcpSecrets.get(server).identity : serverIdentity(server));
// The entry as a read gave it, without the switch (a head writes that at once, beside an open form).
const asRead = ({ auth_configured: _meta, enabled: _enabled, ...entry }) => JSON.stringify(entry, (_, value) =>
    isServer(value) ? Object.fromEntries(Object.keys(value).sort().map(key => [key, value[key]])) : value);
const savedEntry = (entry, token) => ({ identity: serverIdentity(entry), url: String(entry.url || ''), enabled: settingFlagOn(entry.enabled), read: asRead(entry), token });
const heldEditor = server => staleDrafts.has(server) || heldDrafts.get(pageId(server)) === server;
// The saved entries that claim one page's ID: more than one, and none runs (MCP_ID_AMBIGUOUS); its page then tells them apart.
const twinsOf = (id) => mcpServers.filter((server) => isServer(server) && pageId(server) === id);

const cardFor = (server) => (editorView && editorView.server === server ? editorView.host.querySelector('[data-mcp-card]') : null);
// A line painted in place: its words written only when they change (a selection in them stays), hidden while it has none.
const paintLine = (node, text, hide = true) => { if (node && node.textContent !== text) node.textContent = text; if (node && hide) node.hidden = !text; };

/** The form's own words, on the line beside Save that a Test shares with them: they take it, whatever a Test said there. */
function setCardMessage(server, text, tone = 'muted', kind = '') {
    if (text) cardMessages.set(server, { text, tone, kind }); else cardMessages.delete(server);
    if (editorView?.server !== server) return;
    hushLine(editorView.visit, 'test');
    paintSaid();
}

// SAID: what was pressed in a visit says its result on its own line for that visit (mcp_receipts.js), even if a read replaces
// the entire form; Sign in, a switch and the words of a server added or removed share the list's one line. A press is made for
// the entry as saved then: a read can bring that entry as a new object, and its own Save keeps the object but can move its address.
const targetOf = (server) => JSON.stringify(['identity', 'url'].map((key) => savedMcpSecrets.get(server)?.[key]));
const askedOf = (server) => ({ id: pageId(server), server, target: targetOf(server), read: savedMcpSecrets.get(server)?.read });
const stillAsked = ({ server, target, read }, now) => Boolean(now) && (now === server ? !target || target === targetOf(now)
    : Boolean(read) && read === savedMcpSecrets.get(now)?.read);
// The server its page holds now, where that is still what was asked for and its form is not held.
const liveOf = (asked) => { const now = serverOfPage(asked.id); return stillAsked(asked, now) && !heldEditor(now) ? now : null; };
function receiptOn(view, kind) {
    return readLine(view.visit, kind, ({ asked, basis }) => {
        const server = view.host ? view.server : serverOfPage(asked.id);
        const same = stillAsked(asked, server);
        return { same, stands: same && (basis === null
            || (!heldEditor(server) && (basis === undefined || (!readIssue() && basis === statusBasis(server))))) };
    });
}
function setSaid(view, kind, said) { takeLine(view.visit, kind, said); paintSaid(view); }
/** The lines of a view on screen, as they stand now; one covered or in a hidden tab is painted when it is shown again. */
function paintSaid(view = editorView) {
    if (view && view === listView && listShown(view.ctx, view.path)) {
        paintReceipt(view.el.querySelector('[data-entry-result]'), view.checking && view.visit.list?.basis ? null : receiptOn(view, 'list'));
    }
    if (!view || view !== editorView || !editorShown(view)) return;
    const card = cardFor(view.server) || view.host;
    const checked = kind => view.checking && view.visit[kind]?.basis ? null : receiptOn(view, kind);
    paintCardReceipts(card, { signIn: checked('sign-in'), refresh: checked('refresh'), toggle: receiptOn(view, 'switch'),
        test: cardMessages.get(view.server) || receiptOn(view, 'test') });
}
const statusBasis = server => receiptBasis(statusOf(server), mcpStatusEnvelope, dirty.has(server));

function holdDraft(server, reason) {
    dirty.add(server);
    staleDrafts.set(server, reason);
    if (isLive(server)) heldDrafts.set(pageId(server), server);
    setCardMessage(server, reason, 'warn', 'conflict');
    paintEditorActions(editorView);
}

/** One server's draft changed: a finished Test no longer describes it, and the form now holds unsaved text. */
function serverEdited(server) {
    draftGenerations.set(server, (draftGenerations.get(server) || 0) + 1);
    const kind = cardMessages.get(server)?.kind;
    if (heldEditor(server) && !['', 'conflict'].includes(kind)) setCardMessage(server, conflictWords(server), 'warn', 'conflict');
    else if (['save', 'discard'].includes(kind)) setCardMessage(server, '');
    else if (editorView?.server === server) hushLine(editorView.visit, 'test');
    paintEndpointNotice(server);
    dirty.add(server);
    paintSaid();
    if (cardFor(server)) paintSignIn(cardFor(server), server);  // its lead and its sign-in say what waits for a Save
    if (isLive(server)) cardFor(server)?.querySelector('[data-editor-discard]')?.removeAttribute('hidden');
}

function setPending(server, action, busy) {
    const actions = pendingActions.get(server) || new Set();
    if (busy) actions.add(action); else actions.delete(action);
    pendingActions.set(server, actions);
    setButtonBusy(cardFor(server)?.querySelector(`[data-mcp-${action}]`), busy);
    paintEditorActions(editorView);
}

/** A deliberate address change keeps saved values; say where they will go. */
function endpointNotice(server) {
    const saved = savedMcpSecrets.get(server);
    if (!saved || server.transport === 'stdio') return '';
    const change = endpointChange(saved.url, server.url);
    const names = keptHeaderNames(server);
    if (!change || !names.length) return '';
    return fmt(change.sameOrigin ? 'Address changes on {to}. Saved values of {names} stay with this server and go to the new address when you Test or Save.'
        : 'Address changes from {from} to {to}. Saved values of {names} stay with this server and go to the new address when you Test or Save.', { ...change, names: names.join(', ') });
}

const paintEndpointNotice = (server) => paintLine(cardFor(server)?.querySelector('[data-mcp-endpoint-notice]'), endpointNotice(server));

const tokensLabel = (count) => (Number(count || 0) < 1000 ? `≈${Number(count || 0)}` : `≈${(Number(count || 0) / 1000).toFixed(1)}k`);
const isPinned = (server) => settingFlagOn(server.schemas_at_start);  // the loader's reading, as the status counts it

/** The call lifetime a row runs with. A skill-bound row's is its skill's: each bind reads the reviewed manifest (the
 *  server's status reports it), and the copy Connect tools saved stands in until that status is read. */
function lifetimeOf(server) {
    const live = server.skill ? statusOf(server) : null;
    const source = live && live.skill === server.skill ? live : server;
    return { taskSession: settingFlagOn(source.task_session), browserPolicy: settingFlagOn(source.browser_policy) };
}

/** The stdio draft's lifetime and its browser policy, without changing either: Import sets the policy, a skill both. */
function lifetimeNote(server) {
    if (server.transport !== 'stdio') return '';
    const { taskSession, browserPolicy } = lifetimeOf(server);
    return fmt((taskSession
        ? 'One server process serves every call in a task. It ends with the task, a Settings change or a call timeout.'
        : 'Each tool call starts a new server process.')
        + ' Test and Refresh still start separate processes.'
        + (server.skill ? `${browserPolicy ? ' That process may ask Ouroboros’s browser rules about its requests.' : ''}`
            + ' The skill {skill} sets this lifetime; each start follows its reviewed files.'
            : browserPolicy ? ' browser_policy: that process may ask Ouroboros’s browser rules about its requests. '
                + 'It requires a task session; use Import to change that policy explicitly before switching this off.' : ''), { skill: server.skill });
}

/** The lifetime switch and its note as the row now runs (a bound row's status can arrive after the card). */
function paintLifetime(card, server) {
    const input = card.querySelector('[data-mcp-field="task_session"]');
    if (input) input.checked = lifetimeOf(server).taskSession;
    paintLine(card.querySelector('[data-mcp-lifetime]'), lifetimeNote(server), false);
}

/** The status endpoint estimates catalog size, not tokens sent or billed by a model call. */
function catalogWeightWords(mapTokens, schemaTokens, { atStart = false, othersOnDemand = false } = {}) {
    const values = { map: tokensLabel(mapTokens), schemas: tokensLabel(schemaTokens) };
    if (atStart && othersOnDemand) return fmt('Main Low/Max estimate (tokens): map {map}; schemas {schemas} at start, others on demand.', values);
    return atStart
        ? fmt('Main Low/Max estimate (tokens): map {map}; schemas {schemas} at start.', values)
        : fmt('Main Low/Max estimate (tokens): map {map}; schemas {schemas} on demand.', values);
}

const weightLabel = (server, status = statusOf(server)) => (status?.schema_tokens == null ? ''
    : catalogWeightWords(status.map_tokens, status.schema_tokens, { atStart: isPinned(server) }));

const age = (iso) => formatRelativeAge(Date.parse(String(iso || '')), 'just now');
const when = (iso) => absoluteTime(iso) || String(iso || '');

/** What a server's line says (`view`: the list or its page, which keeps this visit's Reconnects): why it cannot be read
 *  (`issue`), what it waits for from the owner or what came of a Reconnect (`line`, mcp_mend.js), else its state in the
 *  status's own words, with this page's times. A held form has no status of its own (statusOf). */
function stateOf(server, view, issue = '') {
    if (issue || heldEditor(server)) return { text: issue || HELD_STATE, tone: 'warn' };
    const unsaved = view === editorView && dirty.has(server);
    const line = mendLine(moveOf(server), view?.visit.mends?.get(pageId(server)), seenServer(server, unsaved), { unsaved });
    if (line) return { line, text: [line.fact, line.why].filter(Boolean).join(' · '), tone: line.tone || 'warn' };
    const { label: text, tone } = statusWords(statusOf(server), { age, when });
    return { text, tone };
}
const seenServer = (server, unsaved) => seenOf(listToken, statusOf(server), mcpStatusEnvelope, unsaved);
const moveOf = (server) => mcpMove(statusOf(server), { envelope: mcpStatusEnvelope, enabled: savedMcpSecrets.get(server)?.enabled === true });

/** A saved server's facts (mcp_recovery.js statusWords) and its discovered tools' list items. */
function statusParts(server) {
    const status = statusOf(server), { facts } = heldEditor(server) ? { facts: [] } : statusWords(status, { age, when });
    const tools = status && Array.isArray(status.tools) ? status.tools : [];
    // Keep the engine's raw diagnostic behind Details and out of translation, as in the action result.
    const factItems = facts.map(([name, value, raw]) => `<div><dt>${escapeHtml(name)}</dt><dd>${raw ? detailsHtml(value) : escapeHtml(value)}</dd></div>`).join('');
    const toolItems = tools.map((t) => `<li data-i18n-authored><strong>${escapeHtml(t.name || t.prefixed_name || '')}</strong>
                ${t.description ? `<span class="mcp-tool-desc">${escapeHtml(String(t.description).slice(0, 220))}</span>` : ''}</li>`).join('');
    return { factItems, toolItems };
}

/** The status row of a saved server, by its saved identity (the backend keys a row by the canonical id, slug or name): a form's
 *  typed ID, a new server, a status of another list or a held form (its ID may name another now) never takes another's row. */
function statusOf(server) {
    const saved = savedMcpSecrets.get(server);
    return saved && !unpaired() && !heldEditor(server) ? mcpStatusByServer[canonicalServerId(saved.identity)] || null : null;
}

/** What the sign-in slot holds, and its key: the slot is drawn again only when the key changes, and a drawing keeps
 *  what the owner typed into it and open Sign-in options. A server that signs in elsewhere is told where to mend it instead. */
function signInParts(server) {
    const status = statusOf(server);
    const view = signInView(status, { envelope: mcpStatusEnvelope, enabled: savedMcpSecrets.get(server)?.enabled === true });
    const hint = view ? '' : fixHint(status, { envelope: mcpStatusEnvelope });
    const target = targetOf(server);
    const step = signIns.get(target);
    const link = view && step?.url && status.sign_in.pending && step.id === status.sign_in.pending_id
        && step.read === savedMcpSecrets.get(server)?.read ? step.url : '';
    return { view, hint, link, key: view || hint ? JSON.stringify([view, hint, link, target]) : '' };
}
const signInKey = (server) => signInParts(server).key;

function signInRow(server, issue = '') {
    const { view, hint, link } = issue ? {} : signInParts(server);  // the line of a step's result is in every form of the slot
    if (!view) return `${hint ? `<p class="ui-field-help" data-mcp-fix>${escapeHtml(hint)}</p>` : ''}${signInResultHtml('begin', true)}`;
    const opener = link && !view.blocked ? `<a class="btn btn-default" href="${escapeHtml(link)}" target="_blank" rel="noopener noreferrer" data-mcp-sign-in-link>Open the sign-in page ${EXTERNAL_LINK_MARK}</a>` : '';
    return signInSlotHtml(view, { opener, unsaved: dirty.has(server) });
}

// What the status draws in the slot; while it cannot be read these hide, so no stale Sign in or fact is offered.
const STATUS_MADE = '[data-mcp-sign-in-fact], [data-mcp-sign-in-action], [data-mcp-sign-in-link], [data-mcp-sign-in-blocked], [data-mcp-fix]';
const TYPED = ['returned', 'client-id', 'client-secret'];
function paintSignIn(card, server) {
    paintLead(card, server);
    const el = card.querySelector('[data-mcp-sign-in]');
    if (!el) return;
    const unavailable = Boolean(readIssue() || editorView?.checking);
    const key = unavailable ? el.dataset.signInKey || '' : signInKey(server);
    if (el.dataset.signInKey !== key) { // drawn again: what was typed for the same saved server and address, and open Sign-in options, stay
        const same = el.dataset.signInTarget === targetOf(server);
        const typed = TYPED.map((name) => (same && el.querySelector(`[data-mcp-sign-in-${name}]`)?.value) || '');
        const was = el.querySelector('.mcp-sign-in-details');
        const open = Boolean(was?.open || was?.hasAttribute('open'));
        el.innerHTML = signInRow(server);
        Object.assign(el.dataset, { signInKey: key, signInTarget: targetOf(server) });
        TYPED.forEach((name, at) => { const input = typed[at] && el.querySelector(`[data-mcp-sign-in-${name}]`); if (input) input.value = typed[at]; });
        if (open) el.querySelector('.mcp-sign-in-details')?.setAttribute('open', '');
    }
    el.querySelectorAll(STATUS_MADE).forEach((part) => { part.hidden = unavailable; });
    const unsaved = el.querySelector('[data-mcp-sign-in-unsaved]');
    if (unsaved) unsaved.hidden = !dirty.has(server);
    // Unavailable, the slot stays only for what the owner holds in it: the caret, a typed value or open Sign-in options.
    const holds = () => el.contains(el.ownerDocument?.activeElement) || Boolean(el.querySelector('details[open]'))
        || [...el.querySelectorAll('input')].some((input) => input.value);
    el.hidden = !key || (unavailable && !holds());
    paintSaid();
}

// The provider's page, through the host while the press is live (desktop shell, Telegram); the way back reads the status.
const backFromProvider = () => { void refreshStatus(); };
function openProvider(url) {
    window.addEventListener('focus', backFromProvider, { once: true });
    void openExternalViaHostBridge(url).catch(() => {});
}
// The provider's page of a sign-in this window began: the one web address it is kept, drawn and opened by, '' for anything else.
const providerPage = (url) => { const link = safeExternalUrl(url); return /^https?:/.test(link) ? link : ''; };

/** One step of a server's sign-in. `card` is its form (the paste and the app registration live there); a head's Sign in
 *  begins without one and says its words on the list's line. What the host answered stays for this visit, beside the control
 *  pressed (SAID). The provider's page is the sign-in's own (signIns): it opens only while the visit it was pressed in is on
 *  screen, and waits as a link on the server's page whoever is there when the answer comes. Nothing is sent again. */
async function signInAction(card, server, action) {
    const asked = askedOf(server), { target } = asked;
    if (signIns.get(target)?.busy) return;
    const [viewOfPress, line, at] = [card ? editorView : listView, card ? 'sign-in' : 'list', action === 'complete' ? 'complete' : 'begin'];
    const current = ownsVisit(viewOfPress), press = pressFor(asked);
    const say = (words, extra) => { if (current()) setSaid(viewOfPress, line, receiptOf(press, words, { at, ...extra })); };
    const sid = savedMcpSecrets.get(server)?.identity || '';
    const refuse = (text) => say([text, 'warn'], { basis: statusBasis(server) });
    if (!sid) { refuse('Save the server before signing in.'); return; }
    const issue = readIssue();
    const { view } = signInParts(server);
    if (issue || !view || heldEditor(server) || (card && editorView?.checking)) { refuse(issue || 'Check the current server settings first.'); return; }
    // Only the saved form owns a sign-in. While off, it can still finish a pending sign-in or sign out.
    const blocked = dirty.has(server) ? UNSAVED_SIGN_IN : action === 'sign_out' || (action === 'complete' && view.begun) ? '' : view.blocked;
    if (blocked) { refuse(blocked); return; }
    const field = (name) => String(card?.querySelector(`[data-mcp-sign-in-${name}]`)?.value || '').trim();
    // The returned address carries the sign-in; its server rides beside it, so the backend can refuse a mismatch.
    const body = { action, server_id: sid, ...shownList(), ...(action === 'complete' ? { returned_url: field('returned') } : {}) };
    if (action === 'begin' && field('client-id')) Object.assign(body, { client_id: field('client-id'), client_secret: field('client-secret') });
    if (action === 'complete' && !body.returned_url) { refuse('Paste the address your browser stopped on first.'); return; }
    // A new Begin leaves the page of the one before at once: which of the two the provider's return would finish is not known.
    const step = { ...(action === 'begin' ? {} : signIns.get(target)), read: asked.read, busy: true };
    signIns.set(target, step);
    if (!step.url) card?.querySelector('[data-mcp-sign-in-link]')?.setAttribute('hidden', '');
    const buttons = [...(card?.querySelectorAll('[data-mcp-sign-in-action]') || [])].filter((button) => !button.disabled);  // a waiting step stays off
    buttons.forEach((button) => { button.disabled = true; });
    say([action === 'sign_out' ? 'Signing out...' : 'Contacting the provider...', 'muted']);
    // A field sent and not typed anew leaves the card of this connection as it is now (a redraw may have replaced it).
    const spend = (name, sent) => {
        const input = card && cardFor(liveOf(asked))?.querySelector(`[data-mcp-sign-in-${name}]`);
        if (input && input.value.trim() === sent) input.value = '';
    };
    let result, failure, changed = '';
    try {
        result = await jsonPost('/api/mcp/sign-in', body);
        if (result?.ok === true && action === 'begin') {
            // The host keeps the pair it was given for this sign-in and its renewals: each part sent leaves, one typed anew stays.
            if (body.client_id) { spend('client-id', body.client_id); spend('client-secret', body.client_secret); }
            Object.assign(step, { url: providerPage(result.url), id: result.pending_id });
            if (!step.url) result = null;  // no web address to open: this answer confirms no sign-in
        } else if (result?.ok === true) {
            step.url = '';
            if (action === 'complete') spend('returned', body.returned_url);  // only the spent address
            if (result.listing?.code === 'MCP_REFRESH_STALE') changed = 'listing';
        }
    } catch (err) {
        // The step itself refused: the list changed (nothing was done), or the connection or its access did (an exchange or
        // a registration may already have happened, so neither the address sent nor a begun sign-in's page is offered again).
        if (listChanged(err)) changed = 'list';
        else if (stepStale(err)) { changed = 'step'; step.url = ''; }
        else failure = err;
        if (changed === 'step' && action === 'complete') spend('returned', body.returned_url);
    }
    try {
        if (changed && current()) await reload(viewOfPress);
        await statusNow();
    } finally {
        step.busy = false;
        buttons.forEach((button) => { button.disabled = heldEditor(server); });
    }
    if (!current()) return;
    // The step's advice comes from a status read for this very connection; without one only its fact is said (receiptOn).
    const live = liveOf(asked), { view: now, link } = live && !readIssue() ? signInParts(live) : {};
    const offered = now && dirty.has(live) ? { ...now, blocked: UNSAVED_SIGN_IN } : now;
    const opened = Boolean(action === 'begin' && link && !offered?.blocked && signIns.get(target) === step
        && viewOfPress.visit[line]?.press === press.press && listShown(viewOfPress.ctx, viewOfPress.path));
    if (opened) openProvider(link);
    const { words, ...said } = signInSaid({ action, result, failure, changed }, { view: offered, opened, link, away: !card });
    say(words, { ...said, at: changed ? 'begin' : at, basis: statusBasis(live || server) });
}

const LOUD = ['danger', 'warn'];  // the tones a line wears with their dot

// The lead of a server's page. A sign-in is offered only from reads made for this visit.
function paintLead(card, server) {
    const lead = card.querySelector('[data-mcp-lead]'), issue = readIssue();
    if (lead) paintServerLead(lead, { ...stateOf(server, editorView, issue), issue, checking: Boolean(editorView?.checking) });
}

/** The one question behind Refresh and Reconnect, named by the list shown here; then what its words rest on is read. */
function askServer(view, server) {
    const current = ownsVisit(view);
    return askForTools(savedMcpSecrets.get(server).identity, { list: listToken, read: async (changed) => {
        if (changed && current()) await reload(view);
        await statusNow();
    } });
}
/** Reconnect, on a server's page or its line of the list. A read can bring the entry as a new object, so it is found by its ID. */
function mendServer(view, server) {
    const id = pageId(server);
    void reconnect(id, stateOf(server, view).line, { mends: view.visit.mends ||= new Map(), paint: paintStatus,
        ask: () => askServer(view, server), seen: () => seenServer(serverOfPage(id)) });
}

const toolsListHtml = (toolItems) => (toolItems
    ? `<details class="mcp-tools-disclosure ui-disclosure"><summary>Discovered tools</summary><ul class="mcp-tools-list">${toolItems}</ul></details>` : '');

/**
 * A status answer arrives whenever its read finishes, often while the owner is typing or reading: the list's heads
 * and lead are drawn again only when their words change, and a form's status is painted in place, never over an
 * editable field or a disclosure's summary. Unchanged tools keep a text selection; field focus, caret and Show stay.
 */
function paintStatus() {
    paintList();
    paintEditorStatus();
}

function paintEditorStatus() {
    const server = editorView?.server;
    const card = server && editorShown(editorView) && cardFor(server);
    if (!card) { paintSaid(); return; }
    const { factItems, toolItems } = statusParts(server);
    paintPhrases(card, server);
    const facts = card.querySelector('[data-mcp-facts]');
    if (facts && facts.innerHTML !== factItems) facts.innerHTML = factItems;
    paintUse();
    paintSignIn(card, server);
    paintEditorActions(editorView);
    const tools = card.querySelector('[data-mcp-tools]');
    const disclosure = tools?.querySelector('.mcp-tools-disclosure');
    if (!toolItems) disclosure?.remove();
    else if (!disclosure) tools?.insertAdjacentHTML('beforeend', toolsListHtml(toolItems));
    else {
        const list = disclosure.querySelector('.mcp-tools-list');
        const next = list.cloneNode(false);
        next.innerHTML = toolItems;
        if (!list.isEqualNode(next)) list.replaceChildren(...next.childNodes);
    }
}

// A form's phrases with a value or a skill's name in them: said again when a status arrives or the interface's language changes.
const paintPhrases = (card, server) => { paintLine(card.querySelector('[data-mcp-weight]'), weightLabel(server)); paintLifetime(card, server); paintEndpointNotice(server); };

const switchHtml = (attrs, on) => `<label class="ui-switch"><input type="checkbox" role="switch" aria-checked="${on}" ${attrs} ${on ? 'checked' : ''}>`
    + '<span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>';

/** One server's form (DESIGN "Settings", an entry's page): whether it is used, its connection with Save and Test and
 *  the rarer fields in a fold, then what it offers. A saved server's switch writes at once; a new one's is a field. */
function editorHtml(server) {
    const live = isLive(server);
    const index = live ? mcpServers.indexOf(server) : mcpServers.length;
    const transport = String(server.transport ?? 'streamable_http');
    const isStdio = transport === 'stdio';
    const skill = isStdio ? String(server.skill || '') : '';
    const unsupported = unsupportedFields(server);
    const json = (value) => (typeof value === 'string' ? value : JSON.stringify(value ?? {}, null, 2));
    const enabled = settingFlagOn(server.enabled);  // the switch the loader applies, as the list and Save read it
    const weight = weightLabel(server);
    const { factItems, toolItems } = statusParts(server);
    const pending = pendingActions.get(server) || new Set();
    const notice = endpointNotice(server);
    const flags = lifetimeOf(server);
    const issue = readIssue(); // no step drawn from an old read
    const signIn = issue ? '' : signInKey(server);
    // A skill-bound row is stdio by the loader's rule: its transport is shown, never offered as a choice.
    const transportOptions = TRANSPORTS.filter((opt) => !skill || opt.value === 'stdio').map((opt) =>
        `<option value="${escapeHtml(opt.value)}"${opt.value === transport ? ' selected' : ''}>${escapeHtml(opt.label)}</option>`).join('');
    const field = (name, label, control, help = '') => `<div class="form-field ui-field"><label for="mcp-${index}-${name}">${label}</label>${control}${help ? `<span class="ui-field-help">${help}</span>` : ''}</div>`;
    const input = (name, value, placeholder, id = name, attrs = '') => `<input type="text" class="ui-control" id="mcp-${index}-${id}" data-mcp-field="${name}" value="${escapeHtml(value)}" placeholder="${escapeHtml(placeholder)}" autocomplete="off" spellcheck="false"${attrs}>`;
    const area = (name, value, rows, placeholder, attrs = '') => `<textarea class="ui-control" id="mcp-${index}-${name}" data-mcp-field="${name}" rows="${rows}" placeholder="${escapeHtml(placeholder)}" autocomplete="off" spellcheck="false"${attrs}>${escapeHtml(value)}</textarea>`;
    const tick = (name, label, on, attrs = '') => `<label class="mcp-server-enabled"><input class="ui-checkbox" type="checkbox" data-mcp-field="${name}" ${on ? 'checked' : ''} ${attrs}><span>${label}</span></label>`;
    const use = live ? switchHtml(`data-entry-switch aria-label="Use this server"${wanted.has(server) ? ' disabled aria-busy="true"' : ''}`, wanted.has(server) ? wanted.get(server) : enabled)
        : switchHtml('data-mcp-field="enabled" aria-label="Use this server"', enabled);
    // Arguments are one per line, so the field never wraps a line into what reads as two (and its three-line example
    // stands in its three rows at any width and Interface size).
    const stdioFields = () => `
        ${field('args', 'Arguments, one per line', area('args', (Array.isArray(server.args) ? server.args.map(String) : []).join('\n'), 3, '-y\n@modelcontextprotocol/server-filesystem\n/path/to/folder', ' wrap="off"'),
            'Each line is passed as one argument. Ouroboros does not use a shell.')}
        ${field('cwd', 'Working folder', input('cwd', String(server.cwd ?? ''), '/path/to/project'), 'Used for both discovering and calling tools. Empty uses the default folder.')}
        ${field('env_from_settings', 'Environment from your saved keys (JSON)', area('env_from_settings', json(server.env_from_settings), 4, '{"API_TOKEN": "MY_MCP_KEY"}'),
            'Map environment names to saved setting keys. Keep a secret value as a custom key in Accounts and keys.')}
        ${field('env', 'Environment (JSON)', area('env', json(server.env), 3, '{"PORT": "8080", "DEBUG": "1"}'),
            'Ordinary values passed directly to the process. A saved key overrides the same name.')}`;
    return `
        <article class="settings-stack tools-editor" data-mcp-card data-mcp-index="${index}"${live ? ` data-entry-id="${escapeHtml(pageId(server))}"` : ''}>
            ${live ? serverLeadHtml(retryHtml(true)) : ''}
            <section class="ui-card settings-card">
                <div class="settings-rows"><div class="ui-row settings-row" data-kind="switch">
                    <p class="ui-row-title">Use this server</p>
                    <p class="ui-row-meta"><span>${live ? 'Off keeps it here; its tools leave new requests.' : 'A new server starts off. Test it, then switch it on.'}</span></p>
                    <div class="ui-row-actions">${use}</div><span class="ui-result settings-row-result" data-entry-result role="status" aria-live="polite"></span>
                </div></div>
                <div class="mcp-sign-in" data-mcp-sign-in data-sign-in-key="${escapeHtml(signIn)}" data-sign-in-target="${escapeHtml(targetOf(server))}" ${signIn ? '' : 'hidden'}>${signInRow(server, issue)}</div>
            </section>
            <section class="ui-card settings-card">
                <h3 class="settings-card-title">Connection</h3>
                <div class="mcp-server-form">
                    <div class="form-grid two">
                        ${field('name', 'Name', input('name', String(server.name ?? ''), 'GitHub'))}
                        ${field('id', 'Server ID', input('id', String(server.id ?? ''), 'github', 'id', skill ? ' readonly' : ''))}
                    </div>
                    <div class="form-grid two">
                        ${field('transport', 'Transport', `<select class="ui-control" id="mcp-${index}-transport" data-mcp-field="transport"${skill ? ` disabled aria-describedby="mcp-${index}-endpoint"` : ''}>${transportOptions}</select>`)}
                        ${skill ? `<div class="form-field ui-field"><span>Runs</span><span class="ui-field-help" id="mcp-${index}-endpoint">${escapeHtml(fmt('The server the skill {skill} declares. Its command, arguments and folder come from the installed skill each time it starts; while the skill can’t run, this server stays unavailable.', { skill }))}</span></div>`
                            : isStdio ? field('endpoint', 'Command', input('command', String(server.command ?? ''), 'npx', 'endpoint'))
                            : `<div class="form-field ui-field"><label for="mcp-${index}-endpoint">Address</label>${input('url', String(server.url ?? ''), 'https://example.com/mcp', 'endpoint')}
                                <span class="ui-field-help" data-mcp-endpoint-notice ${notice ? '' : 'hidden'}>${escapeHtml(notice)}</span></div>`}
                    </div>
                </div>
                ${unsupported.length ? `<div class="ui-action-row"><span class="ui-field-help" data-mcp-unsupported>${escapeHtml(fmt('Fields kept but not used: {fields}', { fields: unsupported.join(', ') }))}</span>
                    <button type="button" class="btn btn-default btn-sm" data-mcp-clear-unsupported>Remove unsupported fields</button></div>` : ''}
                <div class="ui-action-row">
                    <button type="button" class="btn btn-save" data-editor-save ${saving.has(server) ? 'disabled' : ''}>Save</button>
                    <button type="button" class="btn btn-default" data-mcp-test ${pending.has('test') ? 'disabled' : ''}>Test</button>
                    <button type="button" class="btn btn-default" data-editor-discard${live && dirty.has(server) ? '' : ' hidden'}>Discard changes</button>
                    <span class="ui-result" data-editor-result data-mcp-message role="status" aria-live="polite"></span>
                </div>
                <details class="ui-disclosure" data-mcp-more${moreOpen.has(server) ? ' open' : ''}>
                    <summary>${skill ? 'More: tools, schemas' : isStdio ? 'More: arguments, folder, environment, tools' : 'More: headers, tools, schemas'}</summary>
                    <div class="mcp-server-form">
                        ${skill ? '' : isStdio ? stdioFields() : renderHeaderFields(server, index)}
                        ${field('allowed_tools', 'Allowed tools, comma-separated', input('allowed_tools', Array.isArray(server.allowed_tools) ? server.allowed_tools.join(', ') : '', 'search, read_repo'), 'Empty allows every tool the server lists.')}
                        <div>${tick('schemas_at_start', 'Schemas from task start', isPinned(server))}
                            <span class="ui-field-help">Off: tools stay in the connections map; call schemas are requested on demand. On: request call schemas from task start in Low and Max. Task permissions and model limits still apply.</span></div>
                        ${isStdio ? `<div>${tick('task_session', 'Keep one server session per task', flags.taskSession, `aria-describedby="mcp-${index}-lifetime" ${skill || flags.browserPolicy ? 'disabled' : ''}`)}
                            <span class="ui-field-help" id="mcp-${index}-lifetime" data-mcp-lifetime>${escapeHtml(lifetimeNote(server))}</span></div>` : ''}
                    </div>
                </details>
            </section>
            ${live ? `<section class="ui-card settings-card" data-mcp-tools>
                <div class="settings-card-head"><h3 class="settings-card-title">Tools it offers</h3><span class="ui-result" data-mcp-refresh-result role="status" aria-live="polite"></span>
                    <div class="ui-section-actions"><button type="button" class="btn btn-default btn-sm" data-mcp-refresh ${pending.has('refresh') ? 'disabled' : ''}>Refresh</button></div></div>
                <p class="settings-card-lead" data-mcp-weight data-i18n-fmt="mcp.catalog.estimate" ${weight ? '' : 'hidden'}>${escapeHtml(weight)}</p>
                <dl class="mcp-server-facts" data-mcp-facts>${factItems}</dl>
                ${toolsListHtml(toolItems)}
            </section>
            <div class="ui-action-row settings-foot"><button type="button" class="btn btn-danger" data-mcp-remove data-editor-remove>Remove</button>${TO_LIST}</div>`
                : '<div class="ui-action-row settings-foot"><button type="button" class="btn btn-default" data-editor-remove>Discard</button></div>'}
        </article>`;
}

/** The form's own refusals, without painting: header rows, fields its transport does not use, environment JSON. */
function cardErrors(card, server) {
    const errors = [...validateHeaderFields(card, server, savedMcpSecrets.get(server)?.identity)];
    const refused = refusedFieldsMessage(server);
    if (refused) errors.push({ input: card.querySelector('[data-mcp-field="transport"]'), message: refused });
    card.querySelectorAll('[data-mcp-field="env"], [data-mcp-field="env_from_settings"]').forEach((input) => {
        let value, parsed = false;
        try { value = JSON.parse(input.value || '{}'); parsed = true; } catch {}
        if (!parsed || (value !== null && (typeof value !== 'object' || Array.isArray(value)
                || Object.entries(value).some(([name, item]) => !name || name.includes('=')
                    || name.includes('\u0000') || typeof item !== 'string' || item.includes('\u0000'))))) {
            errors.push({ input, message: 'Enter a JSON object with nonempty environment names and string values, for example {"PORT":"8080"}. Your input is retained.' });
        }
    });
    return errors;
}

/** The refusals of the form on screen, without painting: what its Save checks before it writes. */
export const validateMcpSettings = () => (editorView?.server && cardFor(editorView.server) ? cardErrors(cardFor(editorView.server), editorView.server) : []);

// A refusal is said beside Save and its field takes the caret; a field inside the closed fold opens the fold first.
function refuse(card, server, error) {
    setCardMessage(server, error.message, 'danger', 'save');
    if (error.input?.hidden) resetSecretReveals(card); // a shown value stands in for its input
    const fold = error.input?.closest?.('details');
    if (fold) fold.open = true;
    error.input?.focus?.();
}

/** One write of one entry: the fresh entry must still be the server this form or head was drawn from. */
async function entryWrite(server, change, fromEditor = false) {
    const saved = savedMcpSecrets.get(server);
    let basis;
    try {
        const outcome = await writeEntry(KEY, saved.identity, (before, token) => {
            if (editObservation(editorView?.visit.test?.asked, token)) paintSaid();
            if (!before || typeof before !== 'object' || canonicalServerId(serverIdentity(before)) !== canonicalServerId(saved.identity)) throw GONE;
            if (fromEditor && (heldEditor(server) || asRead(before) !== saved.read)) throw GONE;
            basis = token;
            return change(before, token);
        }, { name: serverName(server) });
        if (outcome.state === 'changed_elsewhere' && editObservation(editorView?.visit.test?.asked, basis, { conflict: true })) paintSaid();
        return outcome;
    } catch (error) {
        if (error !== GONE) throw error;
        return { state: 'changed_elsewhere', effect: 'now', withheld: '', message: '', code: '' };
    }
}

// What a write says: the helper's words (PINS section 5); `saved` is said for an editor's Save, a switch stays quiet.
const SWITCH = { id: KEY, keys: [KEY], control: { kind: 'switch' } };
function outcomeWords(outcome, saved = '') {
    const line = outcomeLine(SWITCH, outcome);
    if (line) return { text: line.note ? fmt('{line}. {message}', { line: { own: line.text }, message: line.note }) : line.text, tone: line.tone, details: line.details };
    return outcome.state === 'saved' && saved ? { text: saved, tone: 'ok' } : {};
}
const landed = (outcome) => outcome.state === 'saved' || outcome.state === 'saved_then_failed';
const sayOutcome = (server, outcome, saved = '') => { const words = outcomeWords(outcome, saved); setCardMessage(server, words.text, words.tone, 'save'); };
// A stopped edit skips the usual readback. Recheck only if its late snapshot put another page's Test in doubt.
const settleDoubt = () => { if (editDoubts(editorView?.visit.test)) void refreshStatus(); };

/** The switch of a saved server, on its head (`origin` 'list') or its page: one entry written at once, then what
 *  the server holds. While the write is in flight the switch shows the value pressed and takes no other press. */
async function setEnabled(server, on, origin) {
    if (origin === 'editor' && heldEditor(server)) return;
    const id = pageId(server), press = pressFor();
    const [view, line] = origin === 'list' ? [listView, 'list'] : [editorView, 'switch'];
    const root = origin === 'list' ? view.el : view.host;
    const current = () => origin === 'list' ? listView === view && routeOwns(view.ctx, view.path) : editorView === view && editorOwns(view);
    const input = () => root.querySelector(origin === 'list' ? `[data-entry-id="${id}"] [data-entry-switch]` : '[data-entry-switch]');
    const doc = input()?.ownerDocument;
    const focused = Boolean(doc) && doc.activeElement === input();
    setSaid(view, line, press);
    wanted.set(server, on);
    paintList(); paintUse();
    let from, tested;
    const outcome = await entryWrite(server, (before, token) => {
        from = token;
        tested = editorView?.visit.test?.asked;
        return { ...before, enabled: on };
    }, origin === 'editor');
    if (landed(outcome)) {
        ++savedGeneration;
        followList(editorView?.visit.test, from, outcome.token, mcpServers.filter(s => dirty.has(s) && !heldEditor(s)).map(s => savedMcpSecrets.get(s)), tested);
        paintSaid();
    }
    wanted.delete(server);
    await reload(view);
    paintList(); paintUse();
    if (current()) {
        if (focused && doc.activeElement === doc.body) input()?.focus?.({ preventScroll: true });
        setSaid(view, line, { ...press, ...outcomeWords(outcome) });
    }
    void refreshStatus();
}

// A saved server's switch on its page, painted in place: the form around it may hold unsaved text.
function paintUse() {
    const server = editorView?.server;
    const input = server && cardFor(server)?.querySelector('[data-entry-switch]');
    if (!input) return;
    const on = wanted.has(server) ? wanted.get(server) : Boolean(server.enabled);
    input.checked = on;
    input.setAttribute('aria-checked', String(on));
    setButtonBusy(input, wanted.has(server));
    if (heldEditor(server)) input.disabled = true;
}

function paintEditorActions(view) {
    const server = view?.server;
    if (!server) return;
    const card = view.host.querySelector('[data-mcp-card]');
    if (!card) return;
    const busy = saving.has(server);
    setButtonBusy(card.querySelector('[data-editor-save]'), busy);
    setButtonBusy(card.querySelector('[data-editor-discard]'), busy);
    card.querySelector('[data-mcp-test]').disabled = busy || Boolean(pendingActions.get(server)?.has('test'));
    const remove = card.querySelector('[data-editor-remove]');
    if (!remove.hasAttribute('aria-busy')) remove.disabled = busy || (isLive(server) && heldEditor(server));
    if (!heldEditor(server)) return;
    if (isLive(server)) card.querySelector('[data-editor-discard]')?.removeAttribute('hidden');
    resetSecretReveals(card);
    card.querySelectorAll('[data-entry-switch], [data-mcp-test], [data-mcp-refresh], [data-mcp-header-toggle], [data-mcp-sign-in-action]')
        .forEach(control => { control.disabled = true; });
    card.querySelector('[data-mcp-sign-in-link]')?.setAttribute('hidden', '');
}

async function saveServer(card, server) {
    if (saving.has(server)) return;
    const view = editorView;
    // Save and Discard own the line beside them from the press: a Test pressed before keeps off it, however late it answers.
    setSaid(view, 'test', pressFor());
    if (heldEditor(server)) {
        setCardMessage(server, conflictWords(server), 'warn', 'conflict');
        return;
    }
    const errors = cardErrors(card, server);
    if (errors.length) { refuse(card, server, errors[0]); return; }
    saving.set(server, 'writing');
    paintEditorActions(view);
    try {
        await writeServer(card, server, view);
    } finally {
        saving.delete(server);
        paintEditorActions(view);
        if (view !== editorView) paintEditorActions(editorView);
    }
}

async function writeServer(card, server, view) {
    const live = isLive(server);
    const collected = collectServer(server);
    // A server is found by its ID: a new one named only by its name takes the ID the loader derives from that name.
    if (!live && !collected.id) collected.id = canonicalServerId(serverIdentity(collected));
    const identity = canonicalServerId(serverIdentity(collected));
    if (!identity) { refuse(card, server, { input: card.querySelector('[data-mcp-field="name"]'), message: 'Give the server a name or an ID.' }); return; }
    const refuseId = (message) => refuse(card, server, { input: card.querySelector('[data-mcp-field="id"]'), message: fmt(message, { id: identity }) });
    if (mcpServers.some((other) => other !== server && isServer(other) && pageId(other) === identity)) return refuseId('Another server already uses the ID {id}.');
    // A form held under this ID (its entry may be gone) is never replaced by another form's Save.
    if (heldDrafts.has(identity) && heldDrafts.get(identity) !== server) return refuseId('Unsaved changes are kept for the ID {id}. Open them from the list and discard them first.');
    const generation = draftGenerations.get(server);
    const saved = savedMcpSecrets.get(server);
    const oldId = saved && canonicalServerId(saved.identity);
    const editedSwitch = saved && collected.enabled !== saved.enabled;
    const submitted = { inputId: server.id, inputUrl: server.url, headers: headerSubmission(server) };
    const newer = () => dirty.has(server) && draftGenerations.get(server) !== generation;
    setCardMessage(server, '');
    let outcome, observed, observedToken;
    try {
        outcome = live ? await entryWrite(server, async (before, token) => {
            observed = before;
            observedToken = token;
            if ((!saved.token || saved.token !== token) && replacesMaskedValue(before, collected)) {
                const why = !token ? 'The current list version is unavailable. Other edits made before this save finishes could be overwritten.'
                    : !saved.token ? 'The original list version is unavailable.' : 'The server list changed since you opened this draft.';
                const ask = view.ctx.ask || openConfirmDialog;
                if (!await ask({ title: 'Save changes to masked values?', confirmLabel: 'Save changes',
                    body: `${why} A masked value you edited or removed may have changed elsewhere. Apply your edits?` })) throw CANCELLED;
            }
            // The new form's switch can also have been edited during Add. Otherwise the saved head owns it, as the loader
            // reads it; a value that is no flag stays as saved (the loader reads it as off), only the switch replaces it.
            const kept = flagScalar(before.enabled) ? settingFlagOn(before.enabled) : before.enabled;
            return { ...collected, enabled: editedSwitch ? collected.enabled : kept };
        }, true) : await writeEntry(KEY, collected.id, (before) => { if (before) throw GONE; return collected; }, { name: serverName(collected) });
    } catch (error) {
        if (error === CANCELLED) { setCardMessage(server, 'Save cancelled. Your edits are kept here.', 'muted', 'save'); return settleDoubt(); }
        if (error !== GONE) throw error;
        outcome = { state: 'refused', effect: 'now', withheld: '', message: fmt('Another server already uses the ID {id}.', { id: collected.id }), code: 'taken' };
    }
    // The same form can have a new mount by the time its write answers.
    if (editorView?.server === server && editorShown(editorView)) view = editorView;
    saving.set(server, 'reading');
    const unchanged = outcome.state === 'unchanged' && outcome.code === 'no_changes';
    const confirmed = landed(outcome) || unchanged;
    const inDoubt = outcome.state === 'unknown';
    if (!confirmed && outcome.state !== 'changed_elsewhere' && !inDoubt) { sayOutcome(server, outcome); return settleDoubt(); }
    if (confirmed && !newer()) dirty.delete(server);
    if (confirmed) {
        // A fresh GET can canonicalize the id and mask fields. Its receipt token identifies the
        // exact list we wrote. Keep edits based on that version, even across a return to this page.
        ++savedGeneration;
        let index = mcpServers.indexOf(server);
        if (index < 0) index = mcpServers.findIndex(other => isServer(other) && [oldId, identity].includes(pageId(other)));
        const projected = { ...collected, id: canonicalServerId(collected.id) };
        if (isServer(collected.headers)) {
            projected.headers = Object.fromEntries(Object.entries(collected.headers).map(([key, value]) =>
                [key, value === '' ? '' : HEADER_PLACEHOLDER]));
        }
        const maskedHeaders = Boolean(collected.auth_token) || projected.headers === HEADER_PLACEHOLDER
            || (isServer(projected.headers) && Object.values(projected.headers).includes(HEADER_PLACEHOLDER));
        const token = outcome.token || (unchanged ? observedToken : undefined);
        savedMcpSecrets.set(server, { ...savedEntry(unchanged && observed ? observed : projected, token),
            submitted: { ...submitted, maskedHeaders, unchanged } });
        heldDrafts.set(identity, server);
        if (index < 0) mcpServers.push(server);
        else mcpServers[index] = server;
        if (draftServer === server) draftServer = null;
        if (view.server === server && view.entry !== identity) view.savedAs = identity;
    } else if (dirty.has(server) || inDoubt) {
        holdDraft(server, inDoubt ? UNCONFIRMED_CONFLICT : CHANGED_CONFLICT);
    }
    if (inDoubt) return settleDoubt();
    const read = await reload(view);
    void refreshStatus();
    if (confirmed && read === false && !newer()) {
        setCardMessage(server, 'Saved. The current settings could not be read. Press Discard changes to load them.', 'warn', 'save');
        cardFor(server)?.querySelector('[data-editor-discard]')?.removeAttribute('hidden');
        return;
    }
    if (newer() && confirmed) {
        if (heldDrafts.get(identity) === server) setCardMessage(server, READBACK_CONFLICT, 'warn', 'conflict');
        else sayNewerEdits(server, outcome);
    }
    if (editorView !== view || !editorShown(view) || (!live && view.server !== server)) return;
    if (view.savedAs && confirmed) {
        if (live || newer()) openSavedEditor(view);
        else {
            view.savedAs = '';
            showList(view, outcomeWords(outcome, fmt(collected.enabled ? 'Added {server}.' : 'Added {server}. It is off until you switch it on.', { server: serverName(collected) })), identity);
        }
    } else if (view.server && !dirty.has(view.server) && !newer()) {
        if (unchanged) setCardMessage(view.server, 'Already saved.', 'ok', 'save');
        else sayOutcome(view.server, outcome, 'Saved');
    }
}

function sayNewerEdits(server, outcome) {
    const note = outcome.code === 'no_changes' ? 'The submitted settings were already saved. Your latest edits are unsaved.'
        : 'Earlier changes saved. Your latest edits are unsaved.';
    setCardMessage(server, outcome.message ? fmt('{note} {message}', { note: { own: note }, message: outcome.message }) : note, 'warn', 'save');
}

function openSavedEditor(view) {
    const id = view.savedAs;
    const server = view.server;
    const focus = editorFocus(view.host);
    view.savedAs = '';
    view.server = null;  // the saved page now owns its draft; a retained Add form can start again
    view.ctx.openSettings?.(`tools/${id}`, { instead: true });
    if (editorView?.server === server && editorView.entry === id) focus?.(editorView.host);
}

// A form opened from the list goes back to it. Any other lies over the sheet of services: that says `words` there, and a server
// just added shows its own page (extensions_sheet.js, service_page.js).
function leaveForm({ ctx }, words = '', added = '') {
    if (!ctx.pageHandle || ctx.pageHandle('tools')) { ctx.openSettings?.('tools'); return; }
    ctx.openSettings(added ? `extensions/server/${added}` : 'extensions', { instead: Boolean(added) });
    globalThis.window?.dispatchEvent(new CustomEvent('ouro:connection-told', { detail: { words } }));
}

// The list says what was done in its result line; an added server's head is shown and takes the caret (DESIGN "List editors").
function showList(view, result, added = '', removedAt = -1) {
    leaveForm(view, result.text, added);
    if (!listView || !listShown(listView.ctx, 'tools')) return;
    setSaid(listView, 'list', { ...pressFor(), ...result });
    if (added) {
        const head = listView.el.querySelector(`[data-entry-id="${added}"]`);
        if (head) revealNewRow(head, head.querySelector('[data-entry-open]'));
    } else {
        const next = mcpServers[Math.min(removedAt, mcpServers.length - 1)];
        listView.el.querySelector(next ? `[data-entry-id="${pageId(next)}"] [data-entry-open]` : '[data-tools-add]')?.focus?.();
    }
}

function bindCardEvents(card, rowServer) {
    const boundView = editorView;
    const saved = savedMcpSecrets.get(rowServer);
    bindHeaderFields(card, { server: rowServer, savedIdentity: saved?.identity, onChange: () => serverEdited(rowServer), render: drawEditor });
    card.querySelector('[data-mcp-sign-in]')?.addEventListener('click', (event) => {
        if (heldEditor(rowServer)) { event.preventDefault(); return; }
        const link = event.target.closest('a[data-mcp-sign-in-link]');
        if (link) {
            event.preventDefault(); // through the host while the press is live (desktop shell, Telegram)
            const current = signInParts(rowServer).link;
            if (current && current === link.getAttribute('href') && !readIssue() && !dirty.has(rowServer) && !link.hidden) openProvider(current);
            return;
        }
        const button = event.target.closest('[data-mcp-sign-in-action]');
        if (button) void signInAction(card, rowServer, button.dataset.mcpSignInAction);
    });
    card.querySelector('[data-mcp-more]')?.addEventListener('toggle', (event) => {
        if (event.target.open) moreOpen.add(rowServer); else moreOpen.delete(rowServer);
    });
    card.querySelector('[data-entry-switch]')?.addEventListener('change', (event) => {
        void setEnabled(rowServer, event.target.checked, 'editor');
    });
    const changeTaskSession = (input) => {
        // A lifetime edit never silently removes the imported browser policy; a skill-bound row's is its skill's.
        if (rowServer.skill || settingFlagOn(rowServer.browser_policy)) {
            input.checked = lifetimeOf(rowServer).taskSession;
            return;
        }
        rowServer.task_session = Boolean(input.checked);
        paintLifetime(card, rowServer);
        serverEdited(rowServer);
    };
    const TICKS = ['enabled', 'schemas_at_start'];
    card.querySelectorAll('[data-mcp-field]').forEach((input) => {
        input.addEventListener('input', () => {
            const field = input.dataset.mcpField;
            const server = rowServer;
            if (field === 'task_session') { changeTaskSession(input); return; }
            if (TICKS.includes(field)) server[field] = Boolean(input.checked);
            else if (field === 'allowed_tools') server.allowed_tools = String(input.value || '').split(',').map((s) => s.trim()).filter(Boolean);
            else if (field === 'args') server.args = String(input.value || '').split(/\r?\n/).filter((value) => value.length > 0);
            else if (field === 'env_from_settings' || field === 'env') {
                try {
                    server[field] = JSON.parse(input.value || '{}');
                    setCardMessage(server, '');
                } catch {
                    server[field] = input.value;
                    setCardMessage(server, 'Environment values and references must be JSON objects. Your input is retained.', 'danger');
                }
            } else server[field] = input.value;
            if (field === 'transport') drawEditor();
            serverEdited(server);
        });
        input.addEventListener('change', () => {
            const field = input.dataset.mcpField;
            if (field === 'task_session') { changeTaskSession(input); return; }
            if (!TICKS.includes(field)) return;
            rowServer[field] = Boolean(input.checked);
            if (field === 'enabled') input.setAttribute('aria-checked', String(input.checked));
            if (field === 'schemas_at_start') paintStatus();
            serverEdited(rowServer);
        });
    });
    card.querySelector('[data-mcp-clear-unsupported]')?.addEventListener('click', () => {
        const fields = unsupportedFields(rowServer);
        const credentials = fields.includes('headers') || fields.includes('auth_token');
        // The list was judged on what the header rows would save; keep that before
        // rebuilding the rows, or an edited saved legacy token comes back.
        if (credentials) Object.assign(rowServer, credentialPayload(rowServer));
        for (const key of fields) delete rowServer[key];
        if (credentials) resetHeaderRows(rowServer);
        drawEditor();
        serverEdited(rowServer);
    });
    card.querySelector('[data-editor-save]')?.addEventListener('click', () => void saveServer(card, rowServer));
    card.querySelector('[data-editor-discard]')?.addEventListener('click', async () => {
        if (saving.has(rowServer)) return;
        setSaid(boundView, 'test', pressFor());
        const generation = draftGenerations.get(rowServer);
        saving.set(rowServer, 'discarding');
        paintEditorActions(boundView);
        setCardMessage(rowServer, 'Loading the current settings...', 'muted', 'discard');
        try {
            const read = await reload(boundView, () => {
                if (draftGenerations.get(rowServer) !== generation) return false;
                dirty.delete(rowServer);
                return true;
            });
            if (read && editorView && editorShown(editorView)) {
                if (editorView.server === rowServer && editorView.savedAs) openSavedEditor(editorView);
                else if (editorView.entry === pageId(rowServer) && editorView.server && !dirty.has(editorView.server)) {
                    setCardMessage(editorView.server, 'Current settings loaded.', 'ok', 'discard');
                }
            } else if (!read && draftGenerations.get(rowServer) === generation) {
                setCardMessage(rowServer, DISCARD_FAILED, 'warn', 'discard');
            }
        } finally {
            saving.delete(rowServer);
            paintEditorActions(boundView);
            if (boundView !== editorView) paintEditorActions(editorView);
        }
    });
    card.querySelector('[data-editor-remove]')?.addEventListener('click', async (event) => {
        const view = boundView;
        if (saving.has(rowServer) || (isLive(rowServer) && heldEditor(rowServer))) return;
        if (!isLive(rowServer)) {
            dirty.delete(rowServer);
            staleDrafts.delete(rowServer);
            draftServer = null;
            leaveForm(view);
            return;
        }
        const name = serverName(rowServer), index = mcpServers.indexOf(rowServer);
        if (!(await CONFIRMS.removeEntry({ name }, null, null, view.ctx.ask))) return;
        if (editorView?.server !== rowServer || saving.has(rowServer) || heldEditor(rowServer)) return;
        setButtonBusy(event.target, true);
        const outcome = await entryWrite(rowServer, () => null, true);
        setButtonBusy(event.target, false);
        const conflict = outcome.state === 'changed_elsewhere';
        if (!landed(outcome) && !conflict) { sayOutcome(rowServer, outcome); return settleDoubt(); }
        const held = conflict && dirty.has(rowServer);
        if (held) holdDraft(rowServer, CHANGED_CONFLICT); else dirty.delete(rowServer);
        await reload(view);
        void refreshStatus();
        if (!held && editorView === view && editorShown(view)) showList(view, outcomeWords(outcome, fmt('Removed {server}.', { server: name })), '', index);
    });
    card.querySelector('[data-mcp-test]')?.addEventListener('click', async () => {
        const server = rowServer, here = ownsVisit(boundView);
        if (heldEditor(server) || saving.has(server)) return;
        const errors = validateHeaderFields(card, server, saved?.identity);
        if (errors.length) { refuse(card, server, errors[0]); return; }
        const generation = draftGenerations.get(server) || 0;
        // Judged on the form the page shows now: a read can have drawn it anew, and that one counts its own edits.
        const stale = () => (draftGenerations.get(boundView.server) || 0) !== (boundView.server === server ? generation : 0);
        // A saved entry as shown is tested as that entry of the list its form came from (`server_id` alone); a draft holding its
        // hidden values as its candidate, filled from that entry (its identity decides whose they are); others as typed.
        const [candidate, shown] = [collectServer(server), savedMcpSecrets.get(server)];
        const hidden = looksMasked(candidate.auth_token) || String(server.url || '').includes('://***@') || headerKeepsSavedValues(server);
        const asSaved = Boolean(shown?.identity) && (hidden || !dirty.has(server));
        const body = !asSaved ? { server: serverForTest(candidate) } : { server_id: shown.identity, ...(dirty.has(server) ? { server: candidate } : {}),
            ...(shown.token ? { if_unchanged: { [KEY]: shown.token } } : {}) };
        const press = testPress(askedOf(server), dirty.has(server), hidden && shown?.token);
        const current = () => here() && holdsLine(boundView.visit, 'test', press);
        const say = (words, fact, tested = false) => {
            if (!current()) return;
            // The form's refusal, warning or conflict stays before a Test's answer; a plain acknowledgement gives way to it.
            if (!LOUD.includes(cardMessages.get(boundView.server)?.tone)) cardMessages.delete(boundView.server);
            setSaid(boundView, 'test', receiptOf(press, words, { fact, basis: fact && null, attests: tested && asSaved && hidden }));
        };
        setPending(server, 'test', true);
        setCardMessage(server, '');
        say(['Testing the connection...', 'muted']);
        let words, fact, tested = true;
        try {
            const data = await jsonPost('/api/mcp/test', body, { rejectOkFalse: true });
            const warnings = (data.configuration_warnings || []).join(' ');
            fact = stale() ? ['This server changed while it was tested.', 'warn']
                : [`The connection works. ${toolCountLabel(Number(data.tool_count || 0))} discovered. No tool was called.`, 'ok'];
            const more = stale() ? { own: 'Test again to check what the form holds now.' } : warnings;
            words = more ? [fmt('{fact} {more}', { fact: { own: fact[0] }, more }), 'warn'] : fact;
        } catch (err) {
            words = fact = [`Test failed${stale() ? ' for an earlier draft' : ''}.`, 'danger', String(err && err.message ? err.message : err)];
            if (current() && (listChanged(err) || testStale(err))) {
                tested = false; // A refusal to test describes the conflict itself. Keep its advice, without retrying.
                await reload(boundView);
                fact = [listChanged(err) ? LIST_CHANGED_FACT : STEP_STALE_FACT, 'warn'];
                words = [!listChanged(err) ? STEP_STALE : asSaved && dirty.has(server) ? DRAFT_CHANGED : LIST_CHANGED, 'warn'];
            }
        }
        say(words, fact, tested);
        setPending(server, 'test', false);
        await refreshStatus(); // a draft that asked for sign-in shows its Sign in
    });
    card.querySelector('[data-mcp-lead-act]')?.addEventListener('click', ({ target }) => {
        if (target.hasAttribute('data-mcp-mend')) mendServer(boundView, rowServer);
        else if (target.hasAttribute('data-mcp-sign-in-action')) void signInAction(card, rowServer, 'begin');
    });
    card.querySelector('[data-mcp-refresh]')?.addEventListener('click', async () => {
        if (heldEditor(rowServer)) return;
        const current = ownsVisit(boundView), press = pressFor(askedOf(rowServer));
        setPending(rowServer, 'refresh', true);
        setSaid(boundView, 'refresh', receiptOf(press, ['Listing its tools again...', 'muted']));
        const asked = await askServer(boundView, rowServer);
        setPending(rowServer, 'refresh', false);
        if (!current()) return;
        const live = liveOf(press.asked) || rowServer;
        const { words, fact } = refreshSaid(asked, { button: dirty.has(live) ? '' : signInWords(signInParts(live).view) });
        setSaid(boundView, 'refresh', receiptOf(press, words, { fact, basis: statusBasis(live) }));
    });
}

// Remember only the control's location and selection. Header names identify their rows even when a read
// reorders the map. A revealed value belongs to its old node and is put away before the next form is bound.
function editorFocus(host) {
    const at = host.ownerDocument?.activeElement;
    if (!at || !host.contains?.(at)) return null;
    const row = at.closest('[data-mcp-header-row]');
    const headerName = node => node.querySelector('[data-mcp-header-field="name"]').value;
    const name = row && headerName(row);
    const button = ['data-mcp-header-remove', 'data-entry-switch', 'data-editor-save', 'data-editor-remove', 'data-mcp-test', 'data-mcp-refresh', 'data-mcp-header-add', 'data-mcp-lead-act']
        .find(key => at.hasAttribute(key));
    const selector = at.dataset.mcpField ? `[data-mcp-field="${at.dataset.mcpField}"]`
        : at.dataset.mcpHeaderField ? `[data-mcp-header-field="${at.dataset.mcpHeaderField}"]`
        : button && `[${button}]`;
    if (!selector) return null;
    const rowIndex = row?.dataset.mcpHeaderRow;
    const range = typeof at.selectionStart === 'number' ? [at.selectionStart, at.selectionEnd, at.selectionDirection] : null;
    return target => {
        let scope = target;
        if (rowIndex !== undefined) {
            const matches = [...target.querySelectorAll('[data-mcp-header-row]')].filter(node => headerName(node) === name);
            scope = matches.length === 1 ? matches[0] : matches.find(node => node.dataset.mcpHeaderRow === rowIndex);
        }
        const field = scope?.querySelector(selector);
        field?.focus?.({ preventScroll: true });
        if (range && typeof field?.selectionStart === 'number') field.setSelectionRange(...range);
    };
}

function drawEditor({ keepFocus = true, restoreClientId } = {}) {
    const view = editorView;
    if (!view) return;
    const more = view.host.querySelector('[data-mcp-more]');
    const focus = keepFocus && editorFocus(view.host);
    resetSecretReveals(view.host);
    if (!view.server) {  // a page without one server of its own: the settings unread, its ID shared, or no saved server with it
        const twins = twinsOf(view.entry);
        const fallback = settingsUnread ? `<p class="settings-page-lead"><span class="ui-status" data-tone="warn">${UNREAD}</span> ${retryHtml()}</p>`
            : twins.length > 1 ? twinsHtml(view.entry, twins.map((entry) => ({ entry, index: mcpServers.indexOf(entry),
                on: settingFlagOn(entry.enabled), hidden: keepsHidden(entry) }))) + TO_LIST_HTML
                : loaded ? `<p class="settings-page-lead">This server is no longer on the list.</p>${TO_LIST_HTML}` : '';
        const quiet = (line) => `<span class="ui-result" ${line} role="status" data-mcp-quiet hidden></span>`;  // what was pressed before is still answered
        if (view.fallback !== fallback) view.host.innerHTML = (view.fallback = fallback)
            + signInResultHtml('begin', true) + quiet('data-mcp-refresh-result') + quiet('data-mcp-message') + quiet('data-entry-result');
        paintSaid(view);
        return;
    }
    view.fallback = undefined;
    if (more) moreOpen[more.open ? 'add' : 'delete'](view.server);
    view.host.innerHTML = editorHtml(view.server);
    paintSaid(view);
    view.boundEntry = savedMcpSecrets.get(view.server);
    const card = cardFor(view.server);
    bindCardEvents(card, view.server);
    restoreClientId?.();  // hide stale steps after restoring the public field, without hiding its open Sign-in options
    if (view.checking) paintSignIn(card, view.server); else paintLead(card, view.server);
    paintEditorActions(view);
    if (focus) focus(view.host);
}

/** A server's head on the list: its name and the sign of where its press leads, its state (stateOf), how it is reached and
 *  its ID (the name a message elsewhere, such as Telegram's, gives its page); the button that mends it, where one press can;
 *  its switch alone ends it. Pressing the head opens its page. Entries that share an ID have no switch and no button: none
 *  of them runs, and their page says how to tell them apart. */
function headHtml(server, twin) {
    const id = pageId(server);
    const state = stateOf(server, listView, readIssue() || (twin ? 'Duplicate server ID · not used' : '')), { line } = state;
    const mend = mendButtonHtml(line), busy = wanted.has(server);
    return `<div class="ui-row settings-head" data-entry-id="${escapeHtml(id)}"${mend ? ' data-actions' : ''}>
        <span class="settings-head-glyph" aria-hidden="true">${controlIcon('plug', 16)}</span>
        <button type="button" class="settings-head-open ui-hit-area" data-entry-open>
            <span class="ui-row-title"><span>${doorNameHtml(serverName(server))}</span></span>
            <span class="ui-row-meta"><span${line || LOUD.includes(state.tone) ? ` class="ui-status" data-tone="${state.tone}"` : ''} data-mcp-state>${escapeHtml(state.text)}</span><span> · ${VIA[server.transport] || escapeHtml(String(server.transport))} · ID </span><span data-i18n-skip data-entry-server-id>${escapeHtml(id)}</span></span>
        </button>
        <div class="ui-row-actions">${mend}
            ${twin ? '' : switchHtml(`data-entry-switch aria-label="${escapeHtml(fmt('Use {server}', { server: serverName(server) }))}"${busy ? ' disabled aria-busy="true"' : ''}`, busy ? wanted.get(server) : Boolean(server.enabled))}</div>
    </div>`;
}

// The card's lead: what is listed and the catalog estimate from the same status read.
function envelopeWords() {
    const envelope = mcpStatusEnvelope;
    const issue = readIssue();
    if (issue) return { text: issue, tone: 'warn' };
    if (!envelope) return { text: '', tone: '' };
    if (!envelope.sdk_available) return { text: fmt('MCP servers cannot run: {error}', { error: envelope.sdk_error || { own: 'install `mcp>=1.10` to use them.' } }), tone: 'warn' };
    if (!envelope.enabled) return { text: 'All MCP servers are off. Their settings are kept.', tone: '' };
    const servers = Array.isArray(envelope.servers) ? envelope.servers : [];
    const tools = servers.reduce((sum, s) => sum + Number(s.tool_count || 0), 0);
    const weights = envelope.weights;
    // A server the estimate counts (its row carries schema_tokens) and has not pinned loads its schemas on demand.
    const othersOnDemand = servers.some((s) => s.schema_tokens != null && !isPinned(s));
    const estimate = weights ? catalogWeightWords(weights.map_tokens, weights.schema_tokens_from_task_start,
        { atStart: true, othersOnDemand }) : '';
    const configured = configuredServerCount(servers);
    return { text: `${configured} server${configured === 1 ? '' : 's'} configured, ${toolCountLabel(tools)} discovered.`, estimate, tone: '' };
}


function paintList() {
    const view = listView;
    if (!view) return;
    const lead = view.el.querySelector('[data-mcp-global]');
    const words = envelopeWords();
    if (lead) {
        paintLine(lead.querySelector('[data-mcp-global-status]'), words.text, false);
        paintLine(lead.querySelector('[data-mcp-global-estimate]'), words.estimate ? ` ${words.estimate}` : '', false);
        lead.classList.toggle('ui-status', Boolean(words.tone));
        if (words.tone) lead.dataset.tone = words.tone; else delete lead.dataset.tone;
        lead.hidden = !words.text;
    }
    const retry = view.el.querySelector('[data-mcp-status-retry]');
    if (retry) retry.hidden = !readIssue();
    const claims = new Map();  // page id -> how many saved entries claim it, counted once for every head
    for (const server of mcpServers) if (isServer(server)) claims.set(pageId(server), (claims.get(pageId(server)) || 0) + 1);
    // A held form whose entry is gone has no head of its own: one opener leads to it, so its Discard stays reachable.
    const absent = [...heldDrafts].filter(([id]) => !claims.has(id));
    const keptHeads = absent.map(([id, server]) => `<div class="ui-row settings-head" data-entry-id="${escapeHtml(id)}">
        <span class="settings-head-glyph" aria-hidden="true">${controlIcon('plug', 16)}</span>
        <button type="button" class="settings-head-open ui-hit-area" data-entry-open>
            <span class="ui-row-title" data-i18n-authored>${escapeHtml(serverName(server))}</span>
            <span class="ui-row-meta"><span class="ui-status" data-tone="warn">${HELD_STATE}</span></span>
        </button></div>`).join('');
    const heads = !loaded ? ''
        : !mcpServers.length ? (keptHeads || '<p class="settings-card-lead">No MCP server yet. Add one, or import an mcp.json from Claude Code, Cursor or Codex.</p>')
        : keptHeads + mcpServers.map((server, index) => (isServer(server) && pageId(server) ? headHtml(server, claims.get(pageId(server)) > 1)
            : `<div class="ui-row settings-row" data-mcp-invalid="${index}"><p class="ui-row-title">Entry ${index + 1} cannot be read</p>
                <p class="ui-row-meta"><span>It is kept as it is until you remove it.</span></p>
                <div class="ui-row-actions"><button type="button" class="btn btn-danger btn-sm" data-mcp-invalid-remove>Remove</button></div></div>`)).join('');
    paintSaid(view);
    if (view.heads === heads) return;
    const list = view.el.querySelector('[data-tools-list]');
    const doc = list.ownerDocument;
    const at = list.contains(doc.activeElement) ? doc.activeElement : null;  // a head drawn again keeps the caret on its control
    const held = at && [at.closest('[data-entry-id]')?.dataset.entryId, ['data-entry-switch', 'data-entry-mend', 'data-entry-sign-in', 'data-entry-open'].find((name) => at.hasAttribute(name))];
    list.innerHTML = heads;
    view.heads = heads;
    if (held?.[0] && held[1]) list.querySelector(`[data-entry-id="${held[0]}"] [${held[1]}]`)?.focus?.({ preventScroll: true });
}

let [statusRead, settingsLanding] = [null, null];  // the status read on its way; the settings read on its way (reload)
let lastReconnect;
/** Both sections hear the same socket event. Retire the pre-reconnect GET once, before either section reads. */
export function retireMcpStatusRead(event) {
    if (!event?.previouslyConnected || event === lastReconnect) return;
    lastReconnect = event;
    const previous = statusRead;
    statusRead = null;
    previous?.controller.abort();
}

/** The last completed read, including failure, for a summary returning to the screen. */
export const mcpStatusSeen = () => mcpStatusEnvelope;

/** Read the status. `join` shares the read on its way; 'now' only one begun in this same turn, so none older than the call. */
export function refreshStatus({ join = false } = {}) {
    if (statusRead && (join === 'now' ? statusRead.now : join)) return statusRead.done;
    const controller = new AbortController();
    const read = { controller, now: true };
    queueMicrotask(() => { read.now = false; });
    const fetchStatus = (asked = editorView?.visit.test?.asked, edit = asked?.edit) => fetchJson('/api/mcp/status', { cache: 'no-store', signal: controller.signal })
        .then(result => {
            if (statusRead !== read || !Array.isArray(result?.servers)) return null;
            observeTestList(asked, result.server_list_token, edit);
            return result;
        }, () => null);
    // Wait for pending Settings, then retry the pair once if the revisions still differ (statusOf ignores mismatches).
    const named = (status) => typeof status?.server_list_token === 'string' && status.server_list_token !== listToken
        && statusRead === read && Boolean(listView || editorView);
    read.done = fetchStatus().then(async (status) => {
        while (named(status) && settingsLanding) await settingsLanding;
        if (named(status) && listToken) { await reload(editorOwns(editorView) ? editorView : listView); if (named(status)) status = await fetchStatus(); }
        if (statusRead !== read) return;
        mcpStatusEnvelope = status;
        if (status) [statusList, mcpStatusByServer] = [status.server_list_token, Object.fromEntries(status.servers.filter((entry) => entry?.id).map((entry) => [entry.id, entry]))];
        if (status && !unpaired()) retainSignIns(signIns, mcpServers, targetOf, savedMcpSecrets, statusOf);
        // A failed read is said with its Retry on the list, the open page and the summaries; the page keeps its last
        // facts and tools and what the owner typed, but offers no step the status made (a stale Sign in).
        globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:mcp-status-updated', { detail: status }));
        paintStatus();
    }).finally(() => { if (statusRead === read) statusRead = null; });
    statusRead = read;
    return read.done;
}

/** The same for what goes on from the answer: a newer read can replace this one on its way, and then only that one's stands. */
export async function statusNow(options) {
    await refreshStatus(options);
    while (statusRead) await statusRead.done;
}

/** Connect tools settled. Read the list when mounted and publish its passive status to both sections. */
export function readConnectedServers() {
    if (listView) void reload(listView);
    void refreshStatus();
}

// The settings are read again and both views show what the server holds (a typed form keeps its text).
async function reload(origin, releaseDraft) {
    const otherPage = () => origin && editorView && editorView !== origin && editorShown(editorView)
        && (!origin.server || editorView.server !== origin.server);
    if (!releaseDraft && (otherPage() || saving.get(origin?.server) === 'discarding')) return;
    const read = ++reloadSerial, before = savedGeneration, edit = editorView?.visit.test?.asked?.edit;
    // A failed read keeps the last actual document; a status naming another list waits for this one (refreshStatus).
    const landing = settingsLanding = (async () => (editorView?.ctx || listView?.ctx).readSettings())().catch(() => undefined);
    const settings = await landing;
    if (settingsLanding === landing) settingsLanding = null;
    // Another form has its own read. Rebuilding it for a previous page's operation would drop its caret.
    if (read !== reloadSerial || (!releaseDraft && otherPage())) return;
    if (before !== savedGeneration) return reload(origin, releaseDraft);  // another editor saved while this read was on its way
    const wasUnread = settingsUnread;
    settingsUnread = !Array.isArray(settings?.[KEY]);
    if (settingsUnread && !wasUnread) {
        if (editorView && !editorView.server && editorShown(editorView)) drawEditor();
        paintStatus();
    }
    if (settingsUnread) return false;
    if (releaseDraft && !releaseDraft()) { if (wasUnread) paintStatus(); return false; }
    const apart = unpaired();
    applyMcpSettings(settings, edit);
    if (wasUnread || apart !== unpaired()) paintEditorStatus();  // its status pairs, or no longer pairs, with the list shown
    return true;
}

// The list as one value: text, so an answer that never came is not mistaken for the list having landed.
CODECS.toolServers = { read: (settings) => (settings ? JSON.stringify(settings[KEY] ?? []) : undefined), body: (value) => ({ [KEY]: JSON.parse(value) }) };
const IMPORT = { id: `${KEY}:import`, keys: [KEY], writer: 'generic', codec: 'toolServers', control: { kind: 'custom' } };

/** Import a file of servers: the chosen entries are written in one write of the list, from a fresh read. */
async function importServers(ctx, result) {
    const applied = await openMcpImportDialog({
        draftServers: () => mcpServers.map((server) => isServer(server) ? {
            ...(server.id ? { id: String(server.id) } : {}), ...(server.slug ? { slug: String(server.slug) } : {}),
            ...(server.name ? { name: String(server.name) } : {}), ...(server.skill ? { skill: String(server.skill) } : {}),
            transport: String(server.transport || 'streamable_http'), ...headerImportFacts(server),
        } : null),
        draftFreshness,
        draftUrl: (index) => isServer(mcpServers[index]) ? String(mcpServers[index].url || '') : '',
        onApply: async (entries) => {
            let fresh;
            try { fresh = await ctx.readSettings(); } catch { return { state: 'refused', message: tx('The servers could not be read.') }; }
            const list = Array.isArray(fresh[KEY]) ? [...fresh[KEY]] : [];
            for (const entry of entries) {
                if (entry.action === 'add') { list.push({ ...entry.patch }); continue; }
                const target = isServer(mcpServers[entry.index]) ? pageId(mcpServers[entry.index]) : '';
                const at = list.findIndex((item) => isServer(item) && canonicalServerId(serverIdentity(item)) === target);
                if (!target || at < 0) return { state: 'changed_elsewhere' };
                list[at] = { ...list[at], ...entry.patch };
            }
            return commitSetting(IMPORT, JSON.stringify(list), { ifUnchanged: fresh._meta?.tokens?.[KEY] || '' });
        },
    });
    if (!applied) return;
    await reload();
    setResult(result, outcomeWords(applied, 'Imported. A new server is off until you switch it on.'));
    void refreshStatus();
}

/** The list: the client's switch, the servers, the fold, and where else outside abilities live. */
function mountList(container, { path, ctx }) {
    const custom = (row) => `<button type="button" class="btn btn-default btn-sm" data-tools-action="${escapeHtml(row.id)}">${escapeHtml(row.control.label)}</button>`;
    const rows = (fold) => rowsOf('tools', { fold }).filter((row) => !row.id.startsWith('tools:door:')).map((row) => settingsRow(row, { custom })).join('');
    container.innerHTML = `<section class="ui-card settings-card"><p class="settings-card-lead">Outside services Ouroboros can call.</p>
            <div class="settings-rows">${rows(false)}</div></section>
        <section class="ui-card settings-card" data-setting-row="${KEY}">
            <div class="settings-card-head"><h3 class="settings-card-title">Servers</h3>
                <span class="ui-result" data-entry-result role="status" aria-live="polite"></span>
                <div class="ui-section-actions">${retryHtml(true)}<button type="button" class="btn btn-default btn-sm" data-tools-add>Add server</button></div></div>
            <p class="settings-card-lead" data-mcp-global hidden><span data-mcp-global-status></span><span data-mcp-global-estimate data-i18n-fmt="mcp.catalog.estimate"></span></p>
            <div class="settings-rows" data-tools-list></div>
        </section>
        <section class="ui-card settings-card"><h3 class="settings-card-title">Elsewhere</h3>
            <div class="settings-rows">${rowsOf('tools').filter((row) => row.id.startsWith('tools:door:')).map((row) => settingsRow(row)).join('')}</div></section>
        <section class="ui-card settings-card"><details class="ui-disclosure" data-settings-fold>
            <summary>More: timeout, import, refresh</summary>
            <div class="settings-rows">${rows(true)}</div></details></section>`;
    const view = { el: container, path, ctx, heads: null, visit: {} };
    listView = view;
    const bound = bindSettingRows(container, { ask: ctx.ask, custom, openDoor: (row, opener) => ctx.openSettings?.(row.control.to, { opener }) });
    const serverOf = (node) => { const id = node?.closest('[data-entry-id]')?.dataset.entryId;
        return mcpServers.find((server) => isServer(server) && pageId(server) === id) || heldDrafts.get(id); };
    const actionResult = (button) => button.closest('[data-setting-row]')?.querySelector('[data-setting-result]');
    const onClick = async (event) => {
        const hit = (selector) => event.target.closest?.(selector);
        const add = hit('[data-tools-add]');
        if (add) { ctx.openSettings(MCP_ADD_PATH, { opener: add }); return; }
        if (hit('[data-mcp-status-retry]')) { void refreshStatus(); void read(); return; }
        const action = hit('[data-tools-action]');
        if (action?.dataset.toolsAction === 'tools:import') { void importServers(ctx, actionResult(action)); return; }
        if (action) {  // every saved server lists its tools again
            const say = (text, tone, details = '') => setResult(actionResult(action), { text, tone, details });
            setButtonBusy(action, true);
            say('Listing every server again...', 'muted');
            await jsonPost('/api/mcp/refresh', {}, { rejectOkFalse: true }).then((data) => say(...listingSummary(data)),
                (err) => say('Refresh failed.', 'danger', String(err?.message || err)));
            setButtonBusy(action, false);
            await refreshStatus();
            return;
        }
        if (hit('[data-mcp-invalid-remove]')) {
            // An entry with no identity: the list's own write finds the first such entry.
            const press = pressFor();
            const outcome = await writeEntry(KEY, '', null, { name: 'this entry', ask: ctx.ask });
            await reload(view);
            if (listView === view && routeOwns(ctx, path)) setSaid(view, 'list', { ...press, ...outcomeWords(outcome, 'Removed.') });
            return;
        }
        const server = serverOf(event.target);
        if (!server) return;
        if (hit('[data-entry-mend]')) { mendServer(view, server); return; }
        if (hit('[data-entry-sign-in]')) { void signInAction(null, server, 'begin'); return; }
        if (!hit('.ui-switch')) ctx.openSettings(`tools/${pageId(server)}`, { opener: hit('[data-entry-open]') });
    };
    const onChange = (event) => {
        const server = event.target.matches?.('[data-entry-switch]') && serverOf(event.target);
        if (server) void setEnabled(server, event.target.checked, 'list');
    };
    container.addEventListener('click', onClick);
    container.addEventListener('change', onChange);
    // Its rows are painted by a read only while the list is the page on screen (a server's page over it, or another
    // place, waits for the shell's "shown" signal); its heads are drawn either way, so a Save or Remove lands on them.
    const read = () => {
        const check = view.checking = Promise.all([statusNow({ join: true }), reload(view)]);
        paintSaid(view);
        return check.then(() => {
            if (view.checking !== check) return;
            view.checking = null;
            if (listView === view && listShown(ctx, path)) { bound.paint(); paintSaid(view); }
        });
    };
    const onShown = (event) => {
        if (event.detail?.path !== path || !routeOwns(ctx, path)) return;
        if (!event.detail.passive) view.visit = {};
        void read();
    };
    // The client's own switch changes what the status says about every server.
    const onSaved = (event) => { if (event.detail?.source === 'settings-row' && event.detail.page === 'tools') void refreshStatus(); };
    const onLanguage = () => paintList();  // its heads and its lead name servers and errors in phrases of the interface's language
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    globalThis.window?.addEventListener('ouro:settings-updated', onSaved);
    globalThis.window?.addEventListener('ouro:language-changed', onLanguage);
    paintList();
    void read();
    return { unmount() {
        if (listView === view) listView = null;
        bound.dispose();
        container.removeEventListener('click', onClick);
        container.removeEventListener('change', onChange);
        globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
        globalThis.window?.removeEventListener('ouro:settings-updated', onSaved);
        globalThis.window?.removeEventListener('ouro:language-changed', onLanguage);
    } };
}

/** A server's page: drawn at once from what the last read holds, then read again (a typed form keeps its text). */
function mountEditor(container, { path, ctx }, entry) {
    const adding = entry === MCP_ADD_ENTRY;  // Add's form; a server whose ID is `new` has its own page
    if (adding) draftServer ||= emptyServer();
    const view = { host: container, path, entry, ctx, server: adding ? draftServer : serverOfPage(entry), visit: {} };
    editorView = view;
    drawEditor();
    nameEditor(view.server);
    // Keep a warm form, but wait for both new reads before sign-in. While this window holds a provider's page for the connection,
    // a status asked for before this entry may still name a sign-in another window has replaced since, so it is not shared.
    const read = () => {
        const settings = reload(view), card = cardFor(view.server);
        const join = signIns.get(targetOf(view.server))?.url ? 'now' : true;
        const check = view.checking = Promise.all([statusNow({ join }), settings]);
        if (card && editorShown(view)) paintSignIn(card, view.server);
        void check.then(() => {
            if (view.checking !== check) return;
            view.checking = null;
            if (editorView === view) paintEditorStatus();
        });
        return settings;
    };
    const onClick = (event) => {
        if (event.target?.closest?.('[data-mcp-status-retry]')) { void refreshStatus(); void read(); }
        const toList = event.target?.closest?.('[data-mcp-to-list]');
        if (toList) ctx.openSettings('tools', { opener: toList });
    };
    container.addEventListener('click', onClick);
    const onShown = (event) => {
        if (event.detail?.path !== path || !editorOwns(view)) return;
        editorView = view;
        if (!event.detail.passive) view.visit = {};  // the shell can reuse this mounted page after Back
        if (!editorShown(view)) { void read(); return; }
        if (view.savedAs && (!adding || dirty.has(view.server))) { openSavedEditor(view); return; }
        view.savedAs = '';
        if (adding && (!draftServer || view.server !== draftServer)) {
            view.server = draftServer ||= emptyServer();
            drawEditor({ keepFocus: false });
        } else if (!adding && (view.server !== serverOfPage(entry) || view.boundEntry !== savedMcpSecrets.get(view.server))) {
            view.server = serverOfPage(entry);
            drawEditor();
        } else paintEditorStatus();
        void read();
    };
    const onLanguage = () => { const card = editorView === view && view.server && cardFor(view.server); if (card) paintPhrases(card, view.server); };
    globalThis.window?.addEventListener('ouro:settings-page-shown', onShown);
    globalThis.window?.addEventListener('ouro:language-changed', onLanguage);
    const handle = { unsaved: () => Boolean(view.server && dirty.has(view.server)), unmount() {
        if (editorView === view) editorView = null;
        resetSecretReveals(container);
        container.removeEventListener('click', onClick);
        globalThis.window?.removeEventListener('ouro:settings-page-shown', onShown);
        globalThis.window?.removeEventListener('ouro:language-changed', onLanguage);
    } };
    return read().then(() => handle);  // the shell titles the page once the read names the server
}

// A server's page is titled by its name as written, a held draft's too, and one ID several entries share by that ID; Add's by its own words (`title` below).
function nameEditor(server) {
    const { ctx, entry, path } = editorView, name = server ? (isLive(server) || heldDrafts.get(entry) === server) && serverName(server) : twinsOf(entry).length > 1 && entry;
    if (name) ctx.setLiteralTitle?.(name); else ctx.refreshTitle?.(path);
}
function serverOfPage(id) {
    const own = twinsOf(id);
    return own.length > 1 ? null : heldDrafts.get(id) || own[0] || null;
}
function ownsVisit(view) {
    const visit = view.visit;
    return () => view.visit === visit && (view.host ? view === editorView && editorOwns(view) : view === listView && routeOwns(view.ctx, view.path));
}
const entryOf = (path) => { try { return decodeURIComponent(String(path).split('/')[1] || ''); } catch { return ''; } };

registerSettingsPage('tools', {
    title: (path) => { const id = entryOf(path), draft = heldDrafts.get(id);
        return !id ? 'MCP servers' : id === MCP_ADD_ENTRY ? 'New server' : draft && serverOfPage(id) === draft ? serverName(draft) : NAMES.get(id) || 'MCP server'; },
    mount: (container, page) => (entryOf(page.path) ? mountEditor(container, page, entryOf(page.path)) : mountList(container, page)),
});

// This is a match for the public client-ID field only, not proof of an immutable row or credential revision.
function sameClientEntry(view, next) {
    const { server, boundEntry: before } = view;
    const after = savedMcpSecrets.get(next);
    if (!server?.id || server.id !== next?.id || !before?.token || !after?.token || before !== savedMcpSecrets.get(server)
        || before.submitted || after.submitted || before.read !== after.read || before.enabled !== after.enabled
        || dirty.has(server) || heldEditor(server) || heldEditor(next) || saving.has(server) || signIns.get(targetOf(server))?.busy
        || !['streamable_http', 'sse'].includes(server.transport) || server.auth_token || headerKeepsSavedValues(server)) return false;
    try {
        const url = new URL(before.url);
        return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password;
    } catch { return false; } // no readable address
}

/** Take a read of the settings: the servers become the drafts of their forms. A form that holds unsaved text keeps
 *  it while its saved entry is the one it was read from; when that entry changed or went elsewhere, the form is held
 *  by its saved identity until the owner discards it. The views on screen are drawn from the result. */
export function applyMcpSettings(settings, afterEdit) {
    const incoming = Array.isArray(settings?.MCP_SERVERS) ? settings.MCP_SERVERS : [];
    const token = settings?._meta?.tokens?.[KEY];
    observeTestList(editorView?.visit.test?.asked, token, afterEdit); // this read becomes the form, even if it began before Test
    listToken = typeof token === 'string' ? token : '';
    const previousServers = mcpServers;
    const uniqueIncoming = id => incoming.filter(row => isServer(row) && canonicalServerId(serverIdentity(row)) === id).length === 1;
    const uniquePrevious = id => previousServers.filter(row => isServer(row) && pageId(row) === id).length === 1;
    for (const [id, server] of heldDrafts) if (!dirty.has(server)) heldDrafts.delete(id);
    // A held form is never adopted again by a read that merely looks like its old entry.
    const held = new Set(heldDrafts.values());
    const drafts = mcpServers.filter(server => isServer(server) && (dirty.has(server) || saving.get(server) === 'writing') && !held.has(server)
        && !savedMcpSecrets.get(server)?.submitted);
    const typed = new Map(drafts.map(server => [savedMcpSecrets.get(server).read, server]));
    NAMES.clear();
    // auth_configured is Settings response metadata, not user config; the legacy pair's masked token becomes a header row.
    mcpServers = incoming.map((entry, index) => {
        if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return entry;
        const { auth_configured: _authConfigured, ...s } = entry;
        const id = canonicalServerId(serverIdentity(s));
        const read = asRead(entry);
        const previous = previousServers[index];
        const savedPrevious = savedMcpSecrets.get(previous);
        const unchanged = savedPrevious && savedPrevious.read === read
            && savedPrevious.enabled === settingFlagOn(s.enabled) && !savedPrevious.submitted
            && !dirty.has(previous) && !held.has(previous) && !saving.has(previous);
        let kept = typed.has(read) && uniqueIncoming(id) ? typed.get(read) : null;
        if (!kept && unchanged) {
            if (savedPrevious.token === token) kept = previous;
            else if (editorView?.server === previous && editorOwns(editorView) && id && savedPrevious.url !== HEADER_PLACEHOLDER
                && uniqueIncoming(id) && uniquePrevious(id)) {
                // Same mounted form and slot, not necessarily the same list revision. Refresh the clean write
                // baseline and put any revealed values away as a redraw would, without replacing form fields.
                resetSecretReveals(editorView.host);
                savedPrevious.token = token;
                kept = previous;
            }
        }
        const draft = heldDrafts.get(id);
        if (draft && savedMcpSecrets.get(draft).submitted && uniqueIncoming(id)) {
            const saved = savedMcpSecrets.get(draft);
            const sent = saved.submitted;
            const receipt = saved.token && saved.token === token;
            // A neighbour can change the list token. The public row can still match, but
            // masked values cannot settle overlapping edits to the headers themselves.
            const headersConfirmed = sent.unchanged || !sent.maskedHeaders || headerRevision(draft) === sent.headers.revision;
            if (receipt || (headersConfirmed && saved.read === read)) {
                kept = draft;
                heldDrafts.delete(id);
                if (cardMessages.get(draft)?.kind === 'conflict') sayNewerEdits(draft, {});
            }
        }
        const baseline = kept && savedMcpSecrets.get(kept);
        const submitted = baseline?.submitted;
        if (kept && submitted) {
            if (kept.id === submitted.inputId) kept.id = String(s.id || '');
            if (kept.url === submitted.inputUrl) kept.url = String(s.url || '');
            if (headerRevision(kept) === submitted.headers.revision) {
                kept.auth_token = String(s.auth_token || '');
                kept.auth_header = String(s.auth_header || 'Authorization');
                if ('headers' in s) kept.headers = s.headers; else delete kept.headers;
                resetHeaderRows(kept);
            } else settleHeaderRows(kept, submitted.headers, s);
        }
        if (kept && kept.enabled === baseline.enabled) kept.enabled = settingFlagOn(s.enabled);
        const server = kept || {
            ...s, id: String(s.id ?? ''), name: String(s.name ?? ''), enabled: settingFlagOn(s.enabled),
            transport: String(s.transport ?? 'streamable_http'), url: String(s.url ?? ''), command: String(s.command ?? ''),
            args: s.args ?? [], auth_header: String(s.auth_header ?? 'Authorization'), auth_token: String(s.auth_token ?? ''),
            allowed_tools: Array.isArray(s.allowed_tools) ? s.allowed_tools.map(String) : [], schemas_at_start: isPinned(s),
        };
        if (!kept || submitted) savedMcpSecrets.set(server, savedEntry(s, submitted ? baseline.token : token));
        else baseline.enabled = settingFlagOn(s.enabled);
        if (id) NAMES.set(id, NAMES.has(id) ? id : serverName(s));
        return server;
    });
    loaded = true;
    retainSignIns(signIns, mcpServers, targetOf, savedMcpSecrets);
    for (const draft of drafts) if (!mcpServers.includes(draft)) heldDrafts.set(pageId(draft), draft);
    for (const draft of heldDrafts.values()) {
        setCardMessage(draft, conflictWords(draft), 'warn', 'conflict');
        if (editorView?.server === draft) paintEditorActions(editorView);
    }
    // A server's form is drawn again only while its page is the one on screen (section_levels.js onScreen): a read that
    // lands after the owner left or covered it leaves the form as it stands, and the shell's "shown" signal reads and
    // draws it when it comes back. The list is drawn either way: a Save or Remove lands on the list it returns to.
    if (editorView && editorView.entry !== MCP_ADD_ENTRY && !editorView.savedAs && saving.get(editorView.server) !== 'writing' && editorShown(editorView)) {
        const [was, next] = [editorView.server, serverOfPage(editorView.entry)];
        nameEditor(next);
        if (next !== was || !next || editorView.boundEntry !== savedMcpSecrets.get(next)) {
            const before = previousServers.indexOf(was), after = mcpServers.indexOf(next);
            const id = editorView.entry;
            const restoreClientId = before >= 0 && after >= 0 && before !== after && uniquePrevious(id) && uniqueIncoming(id)
                && sameClientEntry(editorView, next) ? clientIdDraft(editorView.host) : null;
            editorView.server = next;
            drawEditor({ restoreClientId });
        } else { paintUse(); paintSaid(); }
    }
    paintList();
}

const isServer = (server) => Boolean(server) && typeof server === 'object' && !Array.isArray(server);

/** Every field an import Apply could overwrite or match on, raw header rows and order included. */
function draftFreshness() {
    return JSON.stringify(mcpServers.map((server) => {
        if (!isServer(server)) return server;
        const { enabled: _enabled, allowed_tools: _allowedTools, schemas_at_start: _pin, ...fields } = server;
        return [fields, headerDraftRows(server)];
    }));
}

/** The list as every form would save it now: a form's Save sends its one entry of this. */
export const collectMcpSettings = () => ({ MCP_SERVERS: mcpServers.map((s) => isServer(s) ? collectServer(s) : s) });
