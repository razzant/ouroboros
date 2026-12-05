/** Settings › Claudexor engines (docs/DESIGN.md "Claudexor engines", §7 "Settings"): MacBook Pro, where
 * Ouroboros runs, and the rows of OUROBOROS_ENGINE_CONNECTIONS (ouroboros/remote_engines.py), each a computer whose
 * Claudexor engine already runs and which this Mac's OpenSSH reaches. `enabled` is its "Accepts new sessions";
 * `trusted` the owner's consent after reading what a session there receives: without it nothing starts there.
 *
 * - The list (settings_computers.js, the `engines` page): MacBook Pro, a head per saved computer with what
 *   this Mac last observed of it and who is signed in there, the strip "New sessions start on"
 *   (OUROBOROS_NEW_SESSIONS_COMPUTER) under the order sentence, and Add computer. A removed computer still owed a stop
 *   gets the card's own line.
 * - `engines/new` (`mountEnginePage`): Add computer. A host (suggested from ~/.ssh/config), saved untrusted and
 *   checked at once: reachability, the engine's version and whether it can keep a deadline (else `claudexor update`
 *   there), the accounts there, then what a session there receives and "I trust <name> with this"; Connect saves it
 *   trusted and accepting new sessions. Nothing is installed.
 * - `engines/<name>`: one computer: Accepts new sessions (at once), its reachability and Check, Accounts there,
 *   the consent while it is not trusted, its connection fields with their own Save, Disconnect, and Remove, which asks
 *   first and says what it closes.
 * - Models read what the trusted computers serve themselves (`readRemoteEngines`): a connected engine's catalog.
 *
 * Ordinary writes use `writeEntry`; trusting saves the row and its checked store together, guarded by both settings
 * read tokens. Install is a separate explicit press for the preflight shown, and never starts the engine. */
import { apiClient } from './api_client.js';
import { DEFAULT_ENGINE_HOME, ENGINE_SESSION_POLICIES_KEY, ENGINE_TRUST_KEY, FINISH_DURATION_DEFAULT_SEC, FINISH_DURATION_MAX_SEC,
    FINISH_DURATION_MIN_SEC, FINISH_DURATION_PRESETS_SEC, MAC_NAME, THIS_COMPUTER, adoptListing, durationWords,
    enginePolicySubject, engineSessionPoliciesMap, engineTrustMap, readRemoteEngines, savedEngineSessionPolicy,
    savedEngineStore, savedEngineTrust } from './computers.js';
import { runTestSession, testSessionHtml, testSessionWords, testable } from './computer_test_session.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { installHtml } from './engine_install_card.js';
import { harnessPresentation } from './harness_presentation.js';
import { fmt } from './i18n.js';
import { bindModelChoosers, modelChooserHtml, updateModelChooser } from './model_chooser.js';
import { controlIcon } from './page_icons.js';
import { CONFIRMATION_FIELD, confirmRecipients, recipientsOf } from './recipient_disclosure.js';
import { connectionNameFor } from './settings_connections.js';
import { commitSetting, landed, outcomeLine, readSettings, setButtonBusy, writeConsent, writeEntry } from './settings_controls.js';
import { HAND_WRITTEN } from './settings_rows.js';
import { errorWords, setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

export const ENGINE_CONNECTIONS_KEY = 'OUROBOROS_ENGINE_CONNECTIONS';
export { readRemoteEngines };

/** What the card says behind its More (DESIGN "Settings": a paragraph waits behind More). */
export const engineDetails = () => 'Ouroboros attaches to the Claudexor engine already running there over SSH; it never '
    + 'starts, updates or stops it, and installs Claudexor there only when you press Install on an empty server. A session there works on a copy of the task\'s folder on that computer; '
    + `its changes come back to ${MAC_NAME} as files when it ends, and the copy stays there until that session's `
    + `retention ends. Models paid by key are always called from ${MAC_NAME}. A model of that engine you choose for `
    + 'Main or a role only answers there, under that computer\'s accounts, while the tools it calls run on '
    + `${MAC_NAME}. A choice that names a computer is never moved to another one, ${MAC_NAME} included: `
    + 'switched off, removed or unreachable, it is refused, and a session keeps the computer it began on. Emergency Stop '
    + `closes this computer's tunnel at once, so its stop may not reach that computer: a session there stops by itself at the `
    + 'time its card names, or when the stop is delivered, and is shown unconfirmed until then. The access token opens '
    + 'the whole engine; Ouroboros acts only on its own runs and never shows it.';

/** What a session on another computer receives (the consent, said exactly before "I trust <name> with this"). */
export const SESSION_RECEIVES = Object.freeze([
    'A copy of the task\'s folder, including files Git does not ignore that are outside Git (for example .env)',
    'The task\'s instructions',
    'The memory the task carries, which can include other rooms\' memory',
    'Skill folders',
    'BIBLE and DESIGN',
]);
/** What trust does not cover: each of these is confirmed with what it sends when it is chosen (remote_recipients). */
export const MAIN_RECEIVES = 'Main, a room\'s or a work\'s own model and the roles that follow Main send there only what '
    + 'you confirm when you choose them; this trust covers agents\' sessions.';
/** What an engine that cannot keep a deadline needs, run on that computer. */
export const UPDATE_COMMAND = 'claudexor update';

/** The saved rows: the setting's JSON list, or that list's text. */
export function engineConnectionRows(value) {
    let rows = value;
    if (typeof rows === 'string') {
        try { rows = JSON.parse(rows.trim() || '[]'); } catch { rows = []; }
    }
    return Array.isArray(rows) ? rows.filter((row) => row && typeof row === 'object' && !Array.isArray(row)) : [];
}

const owedCount = (owed) => Number(owed?.runs || 0) + Number(owed?.starts || 0);

/** The sentence for the stops Emergency Stop still owes on one computer ('' when none; `null` owed = unread). */
export function owedStopsLine(owed) {
    if (owed === null) return 'Whether Emergency Stop still owes stops here could not be read';
    const count = owedCount(owed);
    if (!count) return '';
    return `Emergency Stop: ${count} ${count === 1 ? 'run is' : 'runs are'} not yet confirmed stopped on this computer; `
        + 'the stop is delivered when it answers this computer, and the work may continue there until then';
}

/** The stops Emergency Stop still owes on computers no longer saved ('' when none): no tunnel reaches them, so
 *  each stop waits until a computer of that name with the same SSH destination and engine home is saved again. */
export function removedOwedLine(connections) {
    return (connections || []).filter((row) => row?.removed).map((row) => {
        const count = owedCount(row.owed_stops);
        return count ? `Emergency Stop: ${count} ${count === 1 ? 'run is' : 'runs are'} not yet confirmed stopped on `
            + `${row.name}, which is no longer saved; the stop is delivered only after a computer named ${row.name} `
            + 'with the same SSH destination and engine home is saved again, and the work may continue there until then.'
            : '';
    }).filter(Boolean).join(' ');
}

/** A computer's status word, tone, meta line and owed-stop line from this Mac's observation (docs/DESIGN.md §6). A
 *  form with unsaved edits is labelled as such: what was checked is the saved computer, said in the meta. */
export function engineRowFacts({ draft = false, dirty = false, enabled = true, observation = {}, check = null,
    owed } = {}) {
    if (draft) return { tone: 'neutral', label: 'Not saved', meta: 'Check saves it first', owed: '' };
    const seen = check || observation || {};
    const state = check ? (check.ok ? 'connected' : (check.code === 'remote_ssh_needs_interaction' ? 'needs_interaction' : 'failed'))
        : String(seen.state || 'unknown');
    const owedLine = owedStopsLine(owed);
    const join = (...parts) => parts.filter(Boolean).join(' · ');
    const off = enabled ? '' : 'Off: takes no new sessions';
    let facts;
    if (state === 'connected') {
        // Ready only when it would take a session: the tunnel answering is not enough. A login as another user than
        // the engine's (Check's verdict, else the observation's two uids) and an engine without a deadline refuse.
        const mismatch = check ? Boolean(check.user_mismatch)
            : Number.isInteger(seen.transport_uid) && Number.isInteger(seen.engine_owner_uid) && seen.transport_uid !== seen.engine_owner_uid;
        const version = seen.engine_version ? `engine ${seen.engine_version}` : '';
        const store = seen.store ? `store …${String(seen.store).slice(-6)}` : '';
        // Without a Check the observation's own verdict decides (`sessions`: the last Check of this engine's store);
        // a tunnel nobody checked is only Connected, and an engine switched off is Off, never Ready.
        const unfit = check ? !takesSessions(check) : seen.sessions === 'refused';
        const checked = check ? true : seen.sessions === 'fit' || seen.sessions === 'refused';
        facts = unfit
            ? { tone: 'error', label: 'Takes no sessions', meta: join(off, version, check ? deadlineWords(check, '', '').status
                : 'its last Check found it cannot take sessions; Check says why') }
            : mismatch ? { tone: 'warn', label: 'Takes no sessions', meta: join(off, version, store,
                'SSH logs in as another user than the engine: sessions there refuse') }
                : !enabled ? { tone: 'neutral', label: 'Off', meta: join('Takes no new sessions', version, store) }
                    : !checked ? { tone: 'neutral', label: 'Connected', meta: join(version, store, 'Check reads whether it takes sessions') }
                        : { tone: 'ok', label: 'Ready', meta: join(version, store) };
    } else if (state === 'needs_interaction') {
        facts = { tone: 'warn', label: 'Needs sign-in', meta: join(off, seen.message || 'OpenSSH needs a prompt answered; Ouroboros never answers one') };
    } else if (state === 'failed') {
        facts = { tone: 'error', label: 'Unreachable', meta: join(off, seen.message || seen.code || 'The last check failed') };
    } else if (state === 'offline') {
        facts = { tone: 'neutral', label: 'Not connected', meta: join(off, 'Check opens the tunnel; nothing is started there') };
    } else if (state === 'stop_unconfirmed') {
        facts = { tone: 'warn', label: 'Stop unconfirmed', meta: join(off, seen.message
            || 'This computer could not confirm its tunnel stopped; it keeps the process in its custody') };
    } else if (state === 'unread') {
        facts = { tone: 'warn', label: 'Status unknown', meta: join(off, seen.message || 'This computer could not read its status') };
    } else {
        facts = { tone: 'neutral', label: 'Not checked', meta: join(off, 'Check reads the running engine over SSH') };
    }
    if (dirty) {
        facts = { tone: 'neutral', label: 'Unsaved changes', meta: join(`Saved computer: ${facts.label.toLowerCase()}`,
            'Save, then Check reads the new fields') };
    }
    if (owedLine && facts.tone !== 'error') facts.tone = 'warn';
    return { ...facts, owed: owedLine };
}

/* ---- Who is signed in there -------------------------------------------------------------------------------------- */

const listWords = (words) => (words.length < 2 ? words.join('') : `${words.slice(0, -1).join(', ')} and ${words.at(-1)}`);
const harnessLabel = (id) => harnessPresentation(id).label || id;

/** An empty, successfully read roster is not an installation check. Codex is one example. */
const accountsNoneHelp = (name) => `On ${name || 'the server'}, open the Claudexor bin directory (wizard install: ~/.claudexor/remote/current/bin). `
    + 'For Codex, run `./claudexor harness inspect codex`. If the program is missing, run `./claudexor harness install codex --yes`. '
    + 'Sign in with `./claudexor auth login codex`, open its link in a private browser window, then press Check here.';

/** A connected engine's accounts by agent: `{ state, rows: [{ harness, label, accounts, enabled }] }`. `enabled`
 * counts configured profiles eligible for a probe, not confirmed logins. `state` is
 *  `ok`, `unread` (its catalog or accounts could not be read) or `unknown` (not connected: nothing was asked). */
export function accountsThere(catalog) {
    if (!catalog) return { state: 'unknown', rows: [] };
    if (catalog.state === 'unread' || (catalog.state === 'connected' && (catalog.accounts_state !== 'ok'
        || !Array.isArray(catalog.accounts) || !Array.isArray(catalog.harnesses)))) {
        return { state: 'unread', rows: [], code: catalog.accounts_code || catalog.message || 'engine' };
    }
    if (catalog.state !== 'connected') return { state: 'unknown', rows: [] };
    const accounts = Array.isArray(catalog.accounts) ? catalog.accounts : [];
    const harnesses = [...new Set([...(catalog.harnesses || []), ...accounts.map((account) => account.harness_id)].filter(Boolean))];
    return { state: 'ok', rows: harnesses.map((harness) => {
        const own = accounts.filter((account) => account.harness_id === harness);
        return { harness, label: harnessLabel(harness), enabled: own.some((account) => account.enabled !== false),
            accounts: own.map((account) => [account.label || account.profile_id,
                account.enabled === false ? 'disabled' : '', account.verification !== 'passed' ? 'login not verified' : '']
                .filter(Boolean).join(', ')) };
    }) };
}

/** What the remote roster lists, not a live test of those logins. */
export function engineAccountsWords(catalog) {
    const there = accountsThere(catalog);
    if (there.state === 'unread') return 'accounts there could not be read';
    if (there.state !== 'ok') return '';
    const enabled = there.rows.filter((row) => row.enabled).map((row) => row.label);
    return enabled.length ? `accounts for ${listWords(enabled)}` : 'no enabled account there';
}

/** Whether a checked engine takes remote sessions: reachable, keeping a deadline, and no reason against it
 *  (`deadline_code`, the same verdict the backend refuses a start with, e.g. a stop that reaches marked processes only). */
export const takesSessions = (check) => Boolean(check?.ok && check.deadline !== false && !check.deadline_code);

/** Why an engine takes no remote session (Check's `deadline_code`), as a step's status and meta: an engine before the
 *  capability (update it), a server that is not Linux (updating does not help), or one that declares the capability
 *  outside its contract (update it, else report it). */
export function deadlineWords(check, version, name) {
    const silent = `cannot stop a session by itself if ${MAC_NAME} goes silent, so no session starts on ${name}`;
    if (check?.deadline_code === 'remote_engine_platform_unsupported') {
        return { status: 'Not a Linux server', tone: 'error', next: 'Remote sessions need a Linux server in this version.',
            meta: `${version} ${silent}: this version keeps a session's deadline on Linux servers only, so updating does not help.` };
    }
    if (check?.deadline_code === 'remote_engine_boundary_weak') {
        return { status: 'Stops marked processes only', tone: 'error',
            next: `Check the engine's service on ${name}; do not start a second copy.`,
            meta: `${version} stops at a deadline only the processes marked as a session's, so no session starts on ${name}: `
                + 'sessions need its cgroup boundary. Only if this is your own dedicated, idle engine: turn on Delegate=yes in its '
                + 'own service, restart that service and press Check. If it was started from a shell, stop it yourself, wait for '
                + 'it to exit, and run its same foreground executable with the same engine home in such a service. Leave an '
                + 'engine you do not manage as it is.' };
    }
    if (check?.deadline_code === 'remote_engine_deadline_contract_mismatch') {
        return { status: 'Answers outside its contract', tone: 'error',
            next: `Run \`${UPDATE_COMMAND}\` on ${name}; if it is already current, report it to Claudexor.`,
            meta: `${version} declares a deadline with a stop grace outside 1–30 s, so it ${silent.replace('cannot', 'may not')}. `
                + `Run \`${UPDATE_COMMAND}\` on ${name}; if it is already current, report it to Claudexor.` };
    }
    return { status: 'Cannot keep a deadline', tone: 'error', next: `Run \`${UPDATE_COMMAND}\` on ${name}, then Check again.`,
        meta: `${version} ${silent}. Run \`${UPDATE_COMMAND}\` on ${name}, then Check again.` };
}

/** What the server stops at a session's deadline (Check's `deadline_boundary`): every process of it, or the processes
 *  carrying its mark, when work it started through another service may go on (read as `marker` when unsaid). */
export function boundaryWords(boundary) {
    return boundary === 'cgroup' ? 'At its deadline the server stops the processes in the session\'s own group (cgroup); work it hands to other services is not covered.'
        : 'At its deadline the server stops the processes marked as the session\'s; work it started through other services '
            + '(docker, a tmux server already running, systemd-run) may go on.';
}

/** The three facts Check reads, each `{ key, title, status, tone, meta }`: the connection, the engine and whether it can
 *  keep a deadline (`deadline: false` refuses sessions there, naming `claudexor update`), and the accounts there. */
export function checkSteps(check, catalog, { name = '', host = '' } = {}) {
    if (!check) return [];
    const steps = [];
    const reach = engineRowFacts({ check });
    steps.push({ key: 'connection', title: 'Connection', status: reach.label, tone: reach.tone,
        meta: check.ok ? `Over SSH${host ? ` as ${host}` : ''}` : reach.meta });
    if (!check.ok) return steps;
    const version = check.engine_version ? `Claudexor ${check.engine_version}` : 'Claudexor';
    steps.push(!takesSessions(check)
        ? { key: 'engine', title: 'Claudexor engine', ...deadlineWords(check, version, name) }
        : { key: 'engine', title: 'Claudexor engine', status: 'Can keep a deadline', tone: 'ok',
            meta: `${version} · a session there stops by itself if ${MAC_NAME} goes silent${check.user_mismatch
                ? ' · SSH logs in as another user than the engine: sessions there refuse' : ''}. ${boundaryWords(check.deadline_boundary)}` });
    const there = accountsThere(catalog);
    const enabled = there.rows.some((row) => row.enabled);
    steps.push({ key: 'accounts', title: 'Accounts there', status: there.state === 'ok' ? (enabled ? 'Accounts listed' : 'None enabled')
        : there.state === 'unread' ? 'Not read' : 'Not checked', tone: 'neutral',
    meta: there.state === 'unread' ? `They could not be read (${there.code})`
        : there.state !== 'ok' ? 'Read once it is reachable'
            : (there.rows.map((row) => `${row.label} · ${row.accounts.join(', ') || 'no account listed'}`).join('. ') || 'No agent there')
                + (enabled ? '' : `. ${there.rows.some((row) => row.accounts.length) ? 'Enable an account on the server, then press Check.' : accountsNoneHelp(name)}`) });
    return steps;
}

/** Whether Connect may save it: reachable, able to keep a deadline, and trusted by the owner. */
export const mayConnect = (check, trusted, answered = true) => Boolean(takesSessions(check) && !check?.user_mismatch && trusted && answered);

/* ---- The list and the paths -------------------------------------------------------------------------------------- */

/** The page of a saved computer (`engines/<name>`), or Add computer (`engines/new`); settings.js forwards the
 *  `accounts/engine/…` addresses they had before. */
export const enginePath = (name = '') => `engines/${name ? encodeURIComponent(name) : 'new'}`;

/** `engines/<name>` as `{ name, fresh: false }`, `engines/new` as `{ name: '', fresh: true }`; null for neither. A new
 *  computer is never named `new` (`engineNameFor`). */
export function parseEnginePath(path) {
    const [family, name = '', ...rest] = String(path || '').split('/');
    if (family !== 'engines' || !name || rest.length) return null;
    if (name === 'new') return { name: '', fresh: true };
    try { return { name: decodeURIComponent(name), fresh: false }; } catch { return { name, fresh: false }; }
}

/** A new computer's stored name, minted once from its host like an added key's; never `default`, `local` or `new`. */
export const engineNameFor = (label, taken = []) => connectionNameFor(label, [...taken, 'local', 'new']);

const NAMES = new Map();  // name -> label, for a page's title before and after its read
/** A page's title: the engine's label, or "New engine". */
export function engineTitle(path) {
    const page = parseEnginePath(path);
    return !page ? 'Computer' : page.fresh ? 'New engine' : NAMES.get(page.name) || page.name;
}

/**
 * The heads of the Computers card: each saved computer in order with what this Mac last observed (`connections`:
 * GET /api/engine-connections, null while unread) and who is signed in there (`catalogs`: name -> catalog), and as a
 * chip what needs the owner: a stop Emergency Stop still owes there, a sign-in, an unconfirmed stop, a failed check.
 */
export function computerHeads(settings = {}, connections = null, catalogs = new Map()) {
    const observed = new Map((connections || []).map((row) => [row?.name, row]));
    return engineConnectionRows(settings?.[ENGINE_CONNECTIONS_KEY]).filter((row) => row.name).map((row) => {
        const status = observed.get(row.name);
        const enabled = row.enabled !== false;
        const bound = savedEngineStore(settings, row);
        const seen = status?.observation?.state === 'connected' ? status.observation.store : '';
        const trusted = Boolean(bound && (!seen || seen === bound));
        NAMES.set(row.name, row.label || row.name);
        const facts = connections ? engineRowFacts({ enabled, observation: status?.observation || {},
            owed: status ? status.owed_stops : undefined }) : null;
        const owed = owedCount(status?.owed_stops);
        const chip = owed ? { text: `${owed} ${owed === 1 ? 'stop' : 'stops'} owed`, tone: 'warn' }
            : facts && facts.tone === 'error' ? { text: facts.label, tone: 'danger' }
                : facts && facts.tone === 'warn' ? { text: facts.label, tone: 'warn' } : null;
        const ready = facts?.label === 'Ready';  // the one word for an engine that would take a session now
        const meta = !trusted ? 'Needs your trust: open it to check it and trust it'
            : !enabled ? 'Off: takes no new sessions'
                : !facts ? '' : ready ? ['Ready', engineAccountsWords(catalogs.get(row.name))].filter(Boolean).join(' · ')
                    : chip ? '' : facts.label;
        return { name: row.name, title: row.label || row.name, path: enginePath(row.name), enabled, trusted, chip, meta };
    });
}

/* ---- What Models offer: computers.js `readRemoteEngines` (the composer's Model sheet reads it too) ---------------- */

/** What the Computers card shows: each computer's observation and, for a connected one, its catalog (who is signed in
 *  there). `{ connections, catalogs }`; `connections` is null when the status could not be read. */
export async function readComputerFacts({ api = apiClient } = {}) {
    let connections;
    try { connections = adoptListing(await api.engineConnections())?.connections || []; } catch { return { connections: null, catalogs: new Map() }; }
    const catalogs = new Map(await Promise.all(connections.filter((row) => row?.observation?.state === 'connected' && !row.removed)
        .map(async (row) => [row.name, await api.engineConnectionCatalog(row.name)
            .catch((error) => ({ state: 'unread', message: String(error?.message || error) }))])));
    return { connections, catalogs };
}

/* ---- One computer's writes --------------------------------------------------------------------------------------- */

const GONE = new Error('The computer changed since this page read it.');
const TAKEN = new Error('Another computer already has this name.');
const CHANGED = { state: 'changed_elsewhere', effect: 'now', withheld: '', message: '', code: '' };

/** One write of one computer entry (`change(before)` answers the entry to store, null removes it): a fresh read with
 *  that key's token. An entry gone or changed since its page read it answers `changed_elsewhere`, never written over. */
async function engineWrite(name, change, label = '') {
    try {
        return await writeEntry(ENGINE_CONNECTIONS_KEY, name, change, { name: label || name, confirmed: true });
    } catch (error) {
        if (error === GONE) return CHANGED;
        if (error === TAKEN) return { state: 'refused', effect: 'now', withheld: '', code: 'taken',
            message: `Another computer is already named ${name}. Give this one another name.` };
        throw error;
    }
}

/** Accepts new sessions, at once (its running sessions finish either way). */
export function setEngineEnabled(name, on, label = '') {
    return engineWrite(name, (before) => {
        if (!before) throw GONE;
        const next = { ...before };
        if (on) delete next.enabled; else next.enabled = false;
        return next;
    }, label);
}

export { ENGINE_SESSION_POLICIES_KEY, ENGINE_TRUST_KEY };

const SESSION_POLICY_ROW = HAND_WRITTEN.find((row) => row.id === ENGINE_SESSION_POLICIES_KEY)
    || { id: ENGINE_SESSION_POLICIES_KEY, keys: [ENGINE_SESSION_POLICIES_KEY], page: 'engines', name: 'If this computer goes silent' };

function canonicalJson(value) {
    if (value === undefined) return 'undefined';
    if (value === null || typeof value !== 'object') return JSON.stringify(value);
    if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
    return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${canonicalJson(value[key])}`).join(',')}}`;
}

/** Displayed recipient identity for an engine row: address, engine home, and proven trust pair. */
export function engineRecipientIdentity(settings, row) {
    if (!row?.name) return null;
    const trust = savedEngineTrust(settings, row);
    return {
        name: String(row.name),
        ssh_host: String(row.ssh_host || ''),
        engine_home: String(row.engine_home || DEFAULT_ENGINE_HOME),
        trusted: Boolean(trust),
        store: trust?.store || '',
        principal: trust?.principal || '',
    };
}

/** Exact saved policy basis for one engine when editing begins (null when the policies map itself is unreadable). */
export function enginePolicyBasis(settings, name) {
    if (!name) return null;
    const map = engineSessionPoliciesMap(settings);
    if (!map) return null;
    const has = Object.hasOwn(map, name);
    const entry = has ? map[name] : undefined;
    const explicitStop = has && entry && typeof entry === 'object' && !Array.isArray(entry)
        && Object.keys(entry).every((key) => key === 'policy' || key === 'duration_sec' || key === 'subject')
        && entry.policy === 'stop' && entry.duration_sec == null && entry.subject == null;
    return {
        name: String(name),
        present: has && !explicitStop,
        raw: has && !explicitStop ? canonicalJson(entry) : '',
    };
}

/** Save one engine's startup preference for new ordinary remote agent sessions after explicit Save, guarded by
 *  the edit-start recipient identity and saved policy for this engine, then CAS with current tokens for connections,
 *  trust and session policies while preserving unrelated edits. */
export async function setEngineSessionPolicy(name, choice, label = '', { read = readSettings, expectedIdentity = null,
    expectedPolicy = null, stillShown = () => true } = {}) {
    const policy = choice?.policy === 'finish_until' ? 'finish_until' : 'stop';
    const duration = Number(choice?.duration_sec);
    if (policy === 'finish_until' && (!Number.isInteger(duration) || duration < FINISH_DURATION_MIN_SEC || duration > FINISH_DURATION_MAX_SEC)) {
        return trustRefusal('engine_session_policies_invalid', 'Choose a finish limit between 30 min and 24 hours.');
    }
    if (!expectedIdentity || typeof expectedIdentity !== 'object' || expectedIdentity.name !== name) {
        return trustRefusal('engine_identity_unproven', 'The saved engine could not be confirmed before saving.');
    }
    if (!expectedPolicy || typeof expectedPolicy !== 'object' || expectedPolicy.name !== name
        || typeof expectedPolicy.present !== 'boolean' || typeof expectedPolicy.raw !== 'string') {
        return trustRefusal('engine_policy_unproven', 'The saved engine preference could not be confirmed before saving.');
    }
    if (policy === 'finish_until' && !expectedIdentity.trusted) {
        return trustRefusal('engine_session_policies_untrusted', 'Trust this engine before allowing new sessions there to finish on their own.');
    }
    let fresh;
    let rawRows;
    try {
        fresh = await read();
        rawRows = fresh?.[ENGINE_CONNECTIONS_KEY];
        if (typeof rawRows === 'string') rawRows = JSON.parse(rawRows);
    } catch (error) { return trustRefusal('settings_unread', errorWords(error).text); }
    if (!stillShown()) return CHANGED;
    const tokens = fresh?._meta?.tokens;
    const keys = [ENGINE_CONNECTIONS_KEY, ENGINE_TRUST_KEY, ENGINE_SESSION_POLICIES_KEY];
    const trust = engineTrustMap(fresh);
    const map = engineSessionPoliciesMap(fresh);
    if (!Array.isArray(rawRows) || !trust || !map || !tokens || keys.some((key) => typeof tokens[key] !== 'string' || !tokens[key])) {
        return trustRefusal('settings_unread', 'The saved engine settings and tokens could not be read together. Try again.');
    }
    const row = rawRows.find((each) => each && typeof each === 'object' && !Array.isArray(each) && each.name === name);
    if (!row) return CHANGED;
    const freshIdentity = engineRecipientIdentity(fresh, row);
    const freshPolicy = enginePolicyBasis(fresh, name);
    if (JSON.stringify(freshIdentity) !== JSON.stringify(expectedIdentity)
        || JSON.stringify(freshPolicy) !== JSON.stringify(expectedPolicy)) return CHANGED;
    if (policy === 'finish_until' && !freshIdentity.trusted) {
        return trustRefusal('engine_session_policies_untrusted', 'Trust this engine before allowing new sessions there to finish on their own.');
    }
    const next = { ...map };
    if (policy === 'stop') delete next[name];
    else {
        const subject = enginePolicySubject(fresh, row);
        if (!subject) {
            return trustRefusal('engine_session_policies_untrusted', 'Trust this engine before allowing new sessions there to finish on their own.');
        }
        next[name] = { policy: 'finish_until', duration_sec: duration, subject };
    }
    return commitSetting({ ...SESSION_POLICY_ROW, name: label || name }, JSON.stringify(next), {
        confirmed: true,
        ifUnchanged: {
            [ENGINE_CONNECTIONS_KEY]: tokens[ENGINE_CONNECTIONS_KEY],
            [ENGINE_TRUST_KEY]: tokens[ENGINE_TRUST_KEY],
            [ENGINE_SESSION_POLICIES_KEY]: tokens[ENGINE_SESSION_POLICIES_KEY],
        },
    });
}

export function silentPolicyMeta(choice, { draft = null, untrusted = false } = {}) {
    if (draft) {
        if (draft.policy === 'finish_until' && draft.duration_sec) {
            return `Unsaved change: new ordinary sessions will request up to ${durationWords(draft.duration_sec)} from launch, `
                + 'clamped to shorter task time limits (remote engines enforce time, not dollar spend). Press Save to apply to future sessions.';
        }
        return 'Unsaved change: new ordinary sessions will stop after 15 min without renewal. Press Save to apply to future sessions.';
    }
    if (untrusted && choice?.policy !== 'finish_until') {
        return 'Trust this engine before allowing new sessions there to finish on their own. New ordinary sessions stop after 15 min without renewal.';
    }
    if (choice?.unbound) {
        return 'Saved preference is not bound to this engine identity and is not used. New ordinary sessions stop after 15 min without renewal until you save a choice.';
    }
    if (choice?.mismatched) {
        return 'Saved preference belongs to another engine identity and is not used. New ordinary sessions stop after 15 min without renewal until you save a choice.';
    }
    if (choice?.unreadable) {
        return 'Saved preference could not be read. New ordinary sessions stop after 15 min without renewal until you save a choice.';
    }
    if (choice?.policy === 'finish_until' && choice.duration_sec) {
        return `Preference saved for future ordinary sessions: request up to ${durationWords(choice.duration_sec)} from launch, `
            + 'clamped to shorter task time limits (each new session still needs engine confirmation; remote engines enforce time, not dollar spend). '
            + 'Running sessions keep their own choice; Stop still applies.';
    }
    return 'New ordinary sessions stop after 15 min without renewal. Running sessions keep their own choice; Stop and shorter task limits still apply.';
}

function silentDurationOptionsHtml(selectedSec) {
    const values = [...new Set([...FINISH_DURATION_PRESETS_SEC, ...(Number.isInteger(selectedSec) ? [selectedSec] : [])])].sort((a, b) => a - b);
    return values.map((sec) => `<option value="${sec}"${sec === selectedSec ? ' selected' : ''}>Up to ${escapeHtml(durationWords(sec))} from launch</option>`).join('');
}

const trustRefusal = (code, message) => ({ state: 'refused', effect: 'now', withheld: '', code, message });

/** One write for the checked row and what its check proved (`proven`: the store and SSH principal). `bind_saved_trust`
 *  still checks both against what this installation proves. */
export async function setEngineTrusted(name, label, proven, { read = readSettings, expected, enable = false,
    stillShown = () => true } = {}) {
    if (!proven?.store || !proven?.principal || !expected) return trustRefusal('engine_trust_unproven', 'Check it first: trust is given to the engine a check proved.');
    let fresh;
    let rows;
    try {
        fresh = await read();
        rows = fresh?.[ENGINE_CONNECTIONS_KEY];
        if (typeof rows === 'string') rows = JSON.parse(rows);
    } catch (error) { return trustRefusal('settings_unread', errorWords(error).text); }
    const trust = engineTrustMap(fresh);
    const tokens = fresh?._meta?.tokens;
    const keys = [ENGINE_CONNECTIONS_KEY, ENGINE_TRUST_KEY];
    if (!stillShown()) return CHANGED;
    if (!Array.isArray(rows) || !trust || keys.some((key) => !tokens?.[key])) {
        return trustRefusal('settings_unread', 'The saved connection and its trust could not be read together. Check again.');
    }
    const before = rows.find((row) => row?.name === name);
    if (!before || JSON.stringify(before) !== expected) return CHANGED;
    const next = { ...before, trusted: true };
    if (enable) delete next.enabled;
    return commitSetting({ id: 'engine-consent', page: 'engines', keys, name: label },
        [rows.map((row) => row === before ? next : row), JSON.stringify({ ...trust, [name]: { store: proven.store, principal: proven.principal } })],
        { confirmed: true, ifUnchanged: Object.fromEntries(keys.map((key) => [key, tokens[key]])) });
}

/** What Main and the roles that follow it route to the engine `name` with no consent there yet, as the server judges
 *  it (a room's own model is confirmed in its own sheet): shown, and confirmed by the owner's answer on a settings
 *  write that changes nothing else. Answers the page's result words `{ text, tone }`. */
export async function reviewEngineSends(name, label, { ask = openConfirmDialog, doc = globalThis.document,
    save = writeConsent } = {}) {
    let preview = null;
    try {
        await save({ [CONFIRMATION_FIELD]: { preview: true, engine: name } });
    } catch (error) {
        preview = recipientsOf(error);
        if (!preview) return { text: errorWords(error).text, tone: 'danger' };
    }
    if (!preview?.fingerprint) return { text: 'Nothing routes there now that you have not confirmed.', tone: 'muted' };
    const answer = await confirmRecipients({ preview, dialog: ask, doc, title: `What goes to ${label}`, confirmLabel: 'Confirm' });
    if (!answer) return { text: 'Nothing was changed.', tone: 'muted' };
    try {
        await save({ [CONFIRMATION_FIELD]: { ...answer, engine: name } });
        return { text: 'Confirmed: it is sent there from now on.', tone: 'ok' };
    } catch (error) {
        return { text: recipientsOf(error) ? 'What goes there changed meanwhile: review it again.' : errorWords(error).text,
            tone: 'danger' };
    }
}

/** What a write says, in the row helper's one wording: when it applies, the server's warnings, a refusal. */
export function engineSaveWords(outcome, saved = 'Saved') {
    if (!outcome) return {};
    if (outcome.state === 'unchanged') return { text: 'Nothing to save.', tone: 'muted' };
    const line = outcomeLine({ id: ENGINE_CONNECTIONS_KEY, keys: [ENGINE_CONNECTIONS_KEY], control: { kind: 'custom' } },
        { ...outcome, old: undefined, withheld: outcome.withheld || 'structure' });
    if (!line) return landed(outcome) ? { text: saved, tone: 'ok' } : {};
    const text = landed(outcome) && saved !== 'Saved' ? line.text.replace(/^Saved/, saved) : line.text;
    return { text: line.note ? `${text}. ${line.note}` : text, tone: line.tone, details: line.details };
}

/* ---- Pieces both pages and the card draw ------------------------------------------------------------------------- */

const switchHtml = (attrs, on) => `<label class="ui-switch"><input type="checkbox" role="switch" aria-checked="${on}" ${attrs}${on ? ' checked' : ''}>`
    + '<span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>';
const statusHtml = (text, tone) => `<span class="ui-status" data-tone="${escapeHtml(tone === 'error' ? 'danger' : tone)}">${escapeHtml(text)}</span>`;

/** A row per step Check read (`checkSteps`). */
export const stepsHtml = (steps) => steps.map((step) => `<div class="ui-row settings-row" data-kind="custom" data-computer-step="${step.key}">
        <p class="ui-row-title">${escapeHtml(step.title)}</p><div class="ui-row-meta">${escapeHtml(step.meta)}</div>
        <div class="ui-row-actions">${statusHtml(step.status, step.tone)}</div></div>`).join('');

/** Who receives it, as Check proved it: the SSH login and host this Mac's OpenSSH uses, and the engine's store. */
export function recipientWords(check, label) {
    const target = check?.target || {};
    const who = [target.user, target.hostname].filter(Boolean).join('@');
    const store = check?.store ? ` · engine store …${String(check.store).slice(-6)}` : '';
    return `${label}${who ? ` (${who})` : ''}${store}. Your trust is bound to this engine: if another engine answers there, nothing new is sent until you trust it again.`;
}

/** What a session there receives, who receives it, and the owner's trust; Add engine opens once Check found it fit. */
function consentHtml(label, check, adding) {
    const action = adding ? 'Add engine' : 'Trust engine';
    return `<h3 class="settings-card-title">What a session there receives</h3>
        <p class="settings-card-lead" data-computer-recipient>${escapeHtml(recipientWords(check, label))}</p>
        <ul class="settings-card-lead computer-receives">${SESSION_RECEIVES.map((line) => `<li>${escapeHtml(line)}</li>`).join('')}</ul>
        <p class="settings-card-note">${escapeHtml(MAIN_RECEIVES)} Results come back to ${escapeHtml(MAC_NAME)} as files.</p>
        <label class="ui-field ui-field-inline"><input class="ui-checkbox" type="checkbox" data-computer-trust> I trust ${escapeHtml(label)} with this</label>
        <div data-computer-test-slot></div>
        <div class="ui-action-row"><button type="button" class="btn btn-save" data-computer-connect disabled>${action}</button>
            <span class="ui-result" data-consent-result role="status" aria-live="polite"></span></div>
        <p class="settings-card-note" data-consent-note></p>`;
}

/* ---- One computer's page, and Add computer ---------------------------------------------------------------------- */

let pageSerial = 0;
const FIELDS = [
    ['label', 'Name', 'e.g. Build box', ''],
    ['ssh_host', 'SSH destination', 'alias from ~/.ssh/config, or user@host',
        'Log in as the engine\'s own user; keys, agent and known hosts stay OpenSSH\'s.'],
    ['engine_home', 'Engine home there', DEFAULT_ENGINE_HOME, 'Where the running engine keeps daemon/control-api.json.'],
    ['remote_root', 'Folder for session copies', '/home/you/ouroboros-runs',
        'Absolute; empty: ouroboros-runs in the SSH user\'s home. Each session from this computer gets a copy of its folder here; it stays there until that session\'s retention ends.'],
];
const HOST_HELP = 'This computer must already connect to it over SSH: a host from ~/.ssh/config or user@host.';

/**
 * A computer's page (`engines/<name>`) or Add computer (`engines/new`). `ctx` is the shell's
 * (`readSettings`, `ask`); `left(note, added, warning)` is called after a computer was connected or removed, with the
 * sentence for the list. Answers `{ ready, unsaved, unmount }`: `ready` settles once the first read drew the page.
 */
export function mountEnginePage(container, { path, ctx = {}, left = () => {}, api = apiClient } = {}) {
    const page = parseEnginePath(path) || { name: '', fresh: true };
    const uid = `engine-${pageSerial += 1}`;
    const read = ctx.readSettings || readSettings;
    const ask = ctx.ask || openConfirmDialog;
    const adding = page.fresh;
    let tested = null;  // Add computer's test session, once run (computer_test_session.js)
    let preflight = null;  // Claudexor's own read of an install there, after Check found no engine (installHtml)
    let lastInstall = null; // an install answer that did not finish: shown until the owner presses Check again
    let name = page.name;   // Add computer names its computer at its first Check
    let settings = null;
    let asRead = '';        // the stored entry this form was drawn from: a Save over a newer one is refused
    let status = null;      // this Mac's last observation: `{ observation, owed_stops }` of the status read
    let check = null;
    let checkedRow = '';    // the exact saved row Check answered for
    let catalog = null;     // a connected engine's catalog: who is signed in there
    let hosts = [];         // ~/.ssh/config's hosts, Add computer's suggestions
    let dirty = false;
    let busy = false;
    let gone = false;
    let said = null;
    let silentDraft = null;
    let silentSaid = null;
    let generation = 0;     // a read, a Check or a Disconnect answers only the page state it was asked for
    let unbindChoosers = () => {};
    const find = (selector) => container.querySelector(selector);
    const stored = (source = settings) => (!name ? null
        : engineConnectionRows(source?.[ENGINE_CONNECTIONS_KEY]).find((row) => row.name === name) || null);
    const clearCheck = () => { check = catalog = tested = null; checkedRow = ''; };
    const say = (line) => { said = line; setResult(find('[data-editor-result]'), line || {}); };
    const typed = (key) => String(find(`[data-engine-field="${key}"]`)?.value || '').trim();
    const labelOf = (row = stored()) => row?.label || name;
    const observedStore = (row) => check?.ok && checkedRow === JSON.stringify(row) ? check.store
        : status?.observation?.state === 'connected' ? status.observation.store : '';
    const trustChanged = (row) => {  // 'store' or 'principal': what this engine proves now unlike the pair trusted
        const bound = savedEngineTrust(settings, row);
        const seen = observedStore(row);
        const reached = check?.ok && checkedRow === JSON.stringify(row) ? check.target?.principal : '';
        return !bound ? '' : seen && seen !== bound.store ? 'store' : reached && reached !== bound.principal ? 'principal' : '';
    };
    const needsTrust = (row) => Boolean(adding || !savedEngineStore(settings, row) || trustChanged(row));
    const proof = (row = stored()) => !dirty && row && (!adding || typed('ssh_host') === row.ssh_host)
        && checkedRow === JSON.stringify(row) && check?.ok === true && check.name === name && check.store
        && check.target?.user && check.target?.hostname && check.target?.principal
        ? JSON.stringify([checkedRow, check.store, check.target.principal, check.target.user, check.target.hostname]) : '';
    const probes = () => {
        const there = accountsThere(catalog);
        const harnesses = check?.harnesses;
        if (catalog?.name !== name || there.state !== 'ok' || !Array.isArray(harnesses)
            || JSON.stringify([...harnesses].sort()) !== JSON.stringify([...catalog.harnesses].sort())) return null;
        return testable(there.rows).filter((row) => harnesses.includes(row.harness));
    };
    const selectedHarness = () => find('[data-computer-test-harness]')?.value || find('[data-computer-test-run]')?.dataset.harness || '';
    const approved = () => Boolean(proof() && !find('[data-computer-consent]')?.hidden && find('[data-computer-trust]')?.checked);
    const installHere = () => !dirty && preflight?.ok === true && preflight.state === 'empty' && !lastInstall && !check?.ok
        && (!preflight.after_unknown || preflight.read_back === 'absent') && preflight.name === name
        && preflight.destination === stored()?.ssh_host && (!adding || typed('ssh_host') === preflight.destination);

    const fieldHtml = ([key, label, placeholder, help]) => `<div class="form-field ui-field">
            <label for="${uid}-${key}">${label}</label>
            <input id="${uid}-${key}" class="ui-control" type="text" data-engine-field="${key}" placeholder="${escapeHtml(placeholder)}" autocomplete="off" spellcheck="false">
            ${help ? `<div class="ui-field-help">${help}</div>` : ''}</div>`;
    const hostItems = () => hosts.map((host) => ({ value: host, label: host, meta: '~/.ssh/config' }));

    function drawAdd() {
        container.innerHTML = `<p class="settings-page-lead">Ouroboros connects over SSH to the Claudexor engine running there and uses the accounts signed in on that server. Nothing is installed unless you press Install.</p>
            <section class="ui-card settings-card accounts-key" data-engine-form data-setting-row="${ENGINE_CONNECTIONS_KEY}">
                <p class="settings-card-lead">${escapeHtml(HOST_HELP)}</p>
                <div class="form-field ui-field"><label for="${uid}-ssh_host">Host</label>
                    ${modelChooserHtml(`id="${uid}-ssh_host" data-engine-field="ssh_host" autocomplete="off" spellcheck="false"`, '', `${uid}-hosts`, hostItems(),
        { placeholder: 'A host name, or user@address', labelUnlisted: false })}</div>
                <div class="ui-action-row"><button type="button" class="btn btn-save" data-engine-add>Check</button>
                    <span class="ui-status" data-engine-status hidden></span>
                    <span class="ui-result" data-editor-result role="status" aria-live="polite"></span></div>
            </section>
            <section class="ui-card settings-card" data-computer-steps-card hidden><div class="settings-rows" data-computer-steps></div></section>
            <section class="ui-card settings-card" data-engine-install-card hidden></section>
            <section class="ui-card settings-card" data-computer-consent hidden></section>`;
        unbindChoosers = bindModelChoosers(container);
    }

    function draw() {
        if (adding) { if (!find('[data-engine-add]')) drawAdd(); paint(); return; }
        const row = stored();
        asRead = JSON.stringify(row);
        if (!row) {
            container.innerHTML = '<p class="settings-page-lead">This computer is no longer saved.</p>';
            return;
        }
        NAMES.set(row.name, labelOf(row));
        const on = row.enabled !== false;
        const label = escapeHtml(labelOf(row));
        container.innerHTML = `<p class="settings-page-lead" data-engine-lead><span class="computer-mark-glyph" aria-hidden="true">${controlIcon('server', 14)}</span>
                <span data-engine-lead-text></span></p>
            <p class="settings-card-note" data-engine-owed data-tone="warn" hidden></p>
            <section class="ui-card settings-card" data-computer-use>
                <h3 class="settings-card-title">In use</h3>
                <div class="settings-rows"><div class="ui-row settings-row" data-kind="switch">
                    <p class="ui-row-title" id="${uid}-accepts">Accepts new sessions</p>
                    <div class="ui-row-meta"><span id="${uid}-accepts-meta">Off: nothing new starts on ${label}, even where it is chosen. Running sessions finish.</span></div>
                    <div class="ui-row-actions">${switchHtml(`data-engine-accepts aria-labelledby="${uid}-accepts" aria-describedby="${uid}-accepts-meta"`, on)}</div></div>
                    <div class="ui-row settings-row" data-setting-row="${ENGINE_SESSION_POLICIES_KEY}" data-kind="strip" data-wide data-engine-silent-row>
                        <p class="ui-row-title" id="${uid}-silent" data-engine-silent-title data-i18n-skip></p>
                        <div class="ui-row-meta"><span id="${uid}-silent-meta" data-engine-silent-meta></span></div>
                        <div class="ui-row-actions">
                            <div class="ui-segment-group" role="radiogroup" aria-labelledby="${uid}-silent" aria-describedby="${uid}-silent-meta">
                                <button type="button" class="ui-segment" role="radio" aria-checked="true" data-engine-silent-policy="stop">Stop after 15 min</button>
                                <button type="button" class="ui-segment" role="radio" aria-checked="false" data-engine-silent-policy="finish_until">Finish on its own</button>
                            </div>
                            <select class="ui-control" data-engine-silent-duration aria-label="Finish on its own limit (from launch)" hidden></select>
                            <span class="ui-action-row" data-engine-silent-actions hidden>
                                <button type="button" class="btn btn-save btn-sm" data-engine-silent-save>Save</button>
                                <button type="button" class="btn btn-default btn-sm" data-engine-silent-cancel>Cancel</button>
                            </span>
                        </div>
                        <span class="ui-result settings-row-result" data-engine-silent-result role="status" aria-live="polite"></span>
                    </div></div>
                <p class="settings-card-note computer-reach"><span class="ui-status" data-engine-status></span> <span data-engine-meta></span>
                    <button type="button" class="btn btn-ghost btn-sm" data-engine-check>Check</button>
                    <span class="ui-result" data-check-result role="status" aria-live="polite"></span></p>
                <div class="settings-rows" data-computer-steps></div>
            </section>
            <section class="ui-card settings-card" data-engine-install-card hidden></section>
            <section class="ui-card settings-card" data-computer-accounts-card>
                <h3 class="settings-card-title">Accounts there</h3>
                <p class="settings-card-lead">Accounts belong to ${label}; nothing is copied from ${escapeHtml(MAC_NAME)}.</p>
                <div class="settings-rows" data-computer-accounts></div>
            </section>
            <section class="ui-card settings-card" data-computer-sends${row.trusted === true ? '' : ' hidden'}>
                <h3 class="settings-card-title">What goes there</h3>
                <p class="settings-card-lead">${escapeHtml(MAIN_RECEIVES)}</p>
                <div class="ui-action-row"><button type="button" class="btn btn-default" data-computer-sends-review>Review what goes there</button>
                    <span class="ui-result" data-computer-sends-result role="status" aria-live="polite"></span></div>
            </section>
            <section class="ui-card settings-card" data-computer-consent hidden></section>
            <section class="ui-card settings-card accounts-key" data-engine-form data-setting-row="${ENGINE_CONNECTIONS_KEY}">
                <h3 class="settings-card-title">Connection</h3>
                <div class="accounts-key-form">${FIELDS.map(fieldHtml).join('')}</div>
                <div class="ui-action-row">
                    <button type="button" class="btn btn-save" data-editor-save>Save</button>
                    <button type="button" class="btn btn-default" data-engine-disconnect>Disconnect</button>
                    <span class="ui-result" data-editor-result role="status" aria-live="polite"></span>
                </div>
                <p class="settings-card-note">Check reads the running engine over SSH; Disconnect closes this computer's tunnel to it. Neither starts or stops anything there.</p>
            </section>
            <div class="ui-action-row settings-foot"><button type="button" class="btn btn-danger" data-editor-remove>Remove</button></div>`;
        for (const [key] of FIELDS) find(`[data-engine-field="${key}"]`).value = String(row[key] || '');
        paint();
        if (said) setResult(find('[data-editor-result]'), said);
        if (silentSaid) setResult(find('[data-engine-silent-result]'), silentSaid);
    }

    // The state line, the owed stops, what Check read and who is signed in there, and what the controls may do now.
    // With unsaved edits the line still says what the last Check found of the SAVED computer.
    function paint() {
        const row = stored();
        const mark = find('[data-engine-status]');
        if (!mark || (!adding && !row)) return;
        const facts = engineRowFacts({ draft: adding && !row, dirty, enabled: row?.enabled !== false,
            observation: status?.observation || {}, check, owed: status ? status.owed_stops : undefined });
        const renewal = trustChanged(row);
        if (!dirty && renewal && facts.tone !== 'error') {
            Object.assign(facts, { label: 'Trust needs renewal', tone: 'warn',
                meta: `${renewal === 'store' ? 'Engine store' : 'SSH computer or login'} changed. Nothing new is sent until you trust it again.` });
        }
        mark.textContent = facts.label;
        mark.dataset.tone = facts.tone === 'error' ? 'danger' : facts.tone;
        const lead = find('[data-engine-lead-text]');
        if (lead) lead.textContent = renewal === 'store'
            ? `${labelOf(row)} now answers with a different engine store. Check it and confirm your trust for that store.`
            : renewal ? `${labelOf(row)} now answers from another computer or SSH login. Check it and confirm your trust again.`
                : needsTrust(row) ? `${labelOf(row)} is saved but needs your trust: Check it, then review what it receives.`
                    : `${labelOf(row)} is an engine on a server over SSH. Its logins live there; ${MAC_NAME} sends it work and reads the results.`;
        const sends = find('[data-computer-sends]');
        if (sends) sends.hidden = needsTrust(row);
        if (adding) mark.hidden = !check;
        const meta = find('[data-engine-meta]');
        if (meta) meta.textContent = facts.meta ? `· ${facts.meta}` : '';  // "Reachable · engine 6.3.0 · …"
        const owed = find('[data-engine-owed]');
        if (owed) Object.assign(owed, { textContent: facts.owed, hidden: !facts.owed });
        const steps = dirty ? [] : checkSteps(check, catalog, { name: labelOf(row), host: row?.ssh_host || typed('ssh_host') });
        const stepsHtmlNow = stepsHtml(adding ? steps : steps.filter((step) => step.key === 'engine'));
        const stepsEl = find('[data-computer-steps]');
        if (stepsEl && stepsEl.innerHTML !== stepsHtmlNow) stepsEl.innerHTML = stepsHtmlNow;
        const stepsCard = find('[data-computer-steps-card]');
        if (stepsCard) stepsCard.hidden = !steps.length;
        const accountsEl = find('[data-computer-accounts]');
        if (accountsEl) {
            const there = accountsThere(catalog);
            const html = there.state === 'ok' ? (there.rows.map((each) => `<div class="ui-row settings-row" data-kind="custom" data-computer-harness="${escapeHtml(each.harness)}">
                    <p class="ui-row-title">${escapeHtml(each.label)}</p><div class="ui-row-meta">${escapeHtml(each.accounts.join(' · ')
                || `Sign in on ${labelOf(row)} to use it there`)}</div>
                    <div class="ui-row-actions">${statusHtml(each.enabled ? 'Account listed' : each.accounts.length ? 'Disabled' : 'No account', 'neutral')}</div></div>`).join('')
                || '<p class="settings-card-note">No agent there.</p>')
                + (there.rows.some((each) => each.enabled) ? ''
                    : `<p class="settings-card-note">${escapeHtml(there.rows.some((each) => each.accounts.length)
                        ? 'Enable an account on the server, then press Check.' : accountsNoneHelp(labelOf(row)))}</p>`)
                : `<p class="settings-card-note">${escapeHtml(there.state === 'unread' ? `The accounts there could not be read (${there.code}).`
                    : 'Not read yet: Check reads them through the open connection.')}</p>`;
            if (accountsEl.innerHTML !== html) accountsEl.innerHTML = html;
        }
        const consent = find('[data-computer-consent]');
        if (consent) {
            const key = needsTrust(row) ? proof(row) : '';
            if ((consent.dataset.proof || '') !== key) {
                consent.dataset.proof = key;
                consent.innerHTML = key ? consentHtml(labelOf(row), check, adding) : '';
                tested = null;
            }
            consent.hidden = !key;
        }
        const install = find('[data-engine-install-card]');
        if (install) {
            // Shown while there is a read or an install answer to say (an ordinary Check clears both before its own
            // read): a later reload or a changed Check state never hides a known or unknown install outcome.
            const html = preflight || lastInstall ? installHtml(preflight, labelOf(row), lastInstall, row?.engine_home) : '';
            install.hidden = !html;
            if (install.dataset.drawn !== html) { install.innerHTML = html; install.dataset.drawn = html; }
            const button = install.querySelector('[data-engine-install]');
            if (button) button.disabled = busy || !installHere();
            const again = install.querySelector('[data-engine-preflight], [data-engine-recheck]');
            if (again) again.disabled = busy || dirty;
        }
        const slot = find('[data-computer-test-slot]');
        const options = slot ? probes() : null;
        if (slot) {
            const key = JSON.stringify(options?.map(({ harness, label }) => [harness, label]) || []);
            if (slot.dataset.options !== key) {
                slot.dataset.options = key;
                slot.innerHTML = testSessionHtml(options || [], selectedHarness(), adding ? 'Add engine' : 'Trust engine');
                tested = null;
            }
            const note = find('[data-consent-note]');
            if (note) note.textContent = !mayConnect(check, true) ? 'This engine cannot take a test session. See Check above.'
                : options === null ? 'The catalog could not be confirmed. No test session was verified; Check again.'
                    : !check.harnesses.length ? 'Check found no session agents. No test session was run; model choices have their own confirmation.'
                        : !options.length ? 'No enabled account for a session agent. Set one up or enable it on the server, then Check again.'
                            : row?.enabled === false ? 'Turn on Accepts new sessions if you want to run the test.' : '';
            setResult(find('[data-computer-test-result]'), testSessionWords(tested?.outcome));
        }
        const runTest = find('[data-computer-test-run]');
        if (runTest) runTest.disabled = busy || row?.enabled === false || !mayConnect(check, approved());
        const connect = find('[data-computer-connect]');
        if (connect) connect.disabled = busy || !mayConnect(check, approved(), answered());
        const checkButton = find('[data-engine-check]');
        if (checkButton) checkButton.disabled = busy || dirty;
        const disconnect = find('[data-engine-disconnect]');
        if (disconnect) disconnect.disabled = busy;
        const silentRow = find('[data-engine-silent-row]');
        if (silentRow) {
            const saved = savedEngineSessionPolicy(settings, name, row);
            const untrusted = needsTrust(row);
            if (untrusted && silentDraft?.policy === 'finish_until') silentDraft = null;
            const shown = silentDraft || saved;
            const title = find('[data-engine-silent-title]');
            if (title) title.textContent = fmt('If {computer} goes silent', { computer: MAC_NAME });
            const silentMeta = find('[data-engine-silent-meta]');
            if (silentMeta) silentMeta.textContent = silentPolicyMeta(saved, { draft: silentDraft, untrusted });
            for (const btn of silentRow.querySelectorAll('[data-engine-silent-policy]')) {
                const active = btn.dataset.engineSilentPolicy === shown.policy;
                btn.classList.toggle('active', active);
                btn.setAttribute('aria-checked', String(active));
            }
            const durationEl = find('[data-engine-silent-duration]');
            if (durationEl) {
                const show = shown.policy === 'finish_until';
                durationEl.hidden = !show;
                if (show) {
                    const selected = shown.duration_sec || FINISH_DURATION_DEFAULT_SEC;
                    const optionsHtml = silentDurationOptionsHtml(selected);
                    if (durationEl.dataset.options !== optionsHtml) {
                        durationEl.innerHTML = optionsHtml;
                        durationEl.dataset.options = optionsHtml;
                    }
                    durationEl.value = String(selected);
                }
            }
            const actions = find('[data-engine-silent-actions]');
            if (actions) actions.hidden = !silentDraft;
        }
        const add = find('[data-engine-add]');
        if (add) add.disabled = busy;
        for (const control of container.querySelectorAll('[data-engine-field], [data-editor-save], [data-editor-remove], [data-engine-accepts], [data-engine-silent-policy], [data-engine-silent-duration], [data-engine-silent-save], [data-engine-silent-cancel], [data-computer-sends-review]')) {
            control.disabled = busy;
        }
        if (row && needsTrust(row)) {
            const finishBtn = find('[data-engine-silent-policy="finish_until"]');
            if (finishBtn) finishBtn.disabled = true;
            const durationEl = find('[data-engine-silent-duration]');
            if (durationEl) durationEl.disabled = true;
            const saveBtn = find('[data-engine-silent-save]');
            if (saveBtn && silentDraft?.policy === 'finish_until') saveBtn.disabled = true;
        }
    }

    // The computer's status (no host contact) and, while it is connected, its catalog through the open tunnel.
    async function readStatus(asked) {
        if (!name) return;
        try {
            const answer = adoptListing(await api.engineConnections());
            if (gone || asked !== generation) return;
            status = (answer?.connections || []).find((row) => row?.name === name) || { observation: { state: 'unknown' } };
        } catch (error) {
            if (gone || asked !== generation) return;
            status = { observation: { state: 'unread', message: String(error?.message || error) }, owed_stops: null };
        }
        // A saved name can now refer elsewhere. Keep local stop counts, but do not add its engine or accounts to an install receipt.
        if (!check?.ok && preflight?.state === 'installed') status = { ...status, observation: {} };
        const observation = status.observation;
        if (check?.ok && observation?.state === 'connected' && observation.store && observation.store !== check.store) clearCheck();
        if (!check?.ok) {
            const next = observation?.state === 'connected' ? await readCatalog() : null;
            if (gone || asked !== generation) return;
            catalog = next;
        }
        if (!gone && asked === generation) paint();
    }

    async function readCatalog() {
        try { return await api.engineConnectionCatalog(name); } catch (error) {
            return { state: 'unread', message: String(error?.message || error) };
        }
    }

    async function reload({ keep = false } = {}) {
        const asked = generation += 1;
        let next;
        try { next = await read(); } catch { return; }  // the form keeps what it shows
        if (gone || asked !== generation) return;
        const changed = JSON.stringify(stored()) !== JSON.stringify(stored(next));
        settings = next;
        if (changed) { status = null; preflight = lastInstall = null; if (!keep) silentDraft = null; }
        if (!keep || changed) clearCheck();
        if (keep && stored(next) && (dirty || silentDraft)) paint();
        else { if (!stored(next)) silentDraft = null; draw(); }
        await readStatus(asked);
    }

    async function readHosts() {
        try { hosts = ((await api.engineSshHosts())?.hosts || []).filter((host) => typeof host === 'string' && host); } catch { hosts = []; }
        const input = find('[data-engine-field="ssh_host"]');
        if (!gone && input && adding) updateModelChooser(input, hostItems());
    }

    // What the Connection form would store: the saved entry under the fields as shown; an empty optional field is left out.
    function entryValue(before) {
        const value = { ...before, ssh_host: typed('ssh_host') };
        for (const key of ['label', 'engine_home', 'remote_root']) {
            if (typed(key)) value[key] = typed(key); else delete value[key];
        }
        // A new address/home is saved as an untrusted connection, never carrying the old store's consent.
        if (before.trusted === true && (before.ssh_host !== value.ssh_host
            || (before.engine_home || DEFAULT_ENGINE_HOME) !== (value.engine_home || DEFAULT_ENGINE_HOME))) {
            value.trusted = false;
        }
        return value;
    }

    async function save(button) {
        if (!typed('ssh_host')) {
            const input = find('[data-engine-field="ssh_host"]');
            input?.setAttribute('aria-invalid', 'true');
            input?.focus?.();
            say({ text: 'Not saved. Enter its SSH destination.', tone: 'danger' });
            return;
        }
        busy = true;
        paint();
        setButtonBusy(button, true);
        const label = typed('label') || name;
        const expected = asRead;
        const value = entryValue(stored());
        try {
            const outcome = await engineWrite(name, (before) => {
                if (!before || JSON.stringify(before) !== expected) throw GONE;
                return value;
            }, label);
            if (gone) return;
            if (landed(outcome) || outcome.state === 'changed_elsewhere') { dirty = false; await reload(); }
            say(engineSaveWords(outcome));
        } finally {
            busy = false;
            if (!gone) { setButtonBusy(find('[data-editor-save]'), false); paint(); }
        }
    }

    // Add computer's Check: the host saved first (untrusted, so nothing starts there), then checked.
    async function addAndCheck(button) {
        const host = typed('ssh_host');
        const input = find('[data-engine-field="ssh_host"]');
        if (!host) {
            input?.setAttribute('aria-invalid', 'true');
            input?.focus?.();
            say({ text: `Not checked. ${HOST_HELP}`, tone: 'danger' });
            return;
        }
        busy = true;
        paint();
        setButtonBusy(button, true);
        try {
            settings = await read();
            if (gone || typed('ssh_host') !== host) return;
            const row = stored();
            let outcome = null;
            if (!row) {
                const label = host.replace(/^[^@]*@/, '');
                const taken = engineConnectionRows(settings?.[ENGINE_CONNECTIONS_KEY]).map((each) => each.name);
                const minted = engineNameFor(label, taken);
                outcome = await engineWrite(minted, (before) => {
                    if (before) throw TAKEN;
                    return { name: minted, label, ssh_host: host, trusted: false };
                }, host);
                if (landed(outcome)) name = minted;
            } else if (row.ssh_host !== host) {
                outcome = await engineWrite(name, (before) => {
                    if (!before || JSON.stringify(before) !== JSON.stringify(row)) throw GONE;
                    return { ...before, ssh_host: host, trusted: false };
                }, labelOf(row));
            }
            if (gone) return;
            if (outcome && !landed(outcome)) { say(engineSaveWords(outcome)); return; }
            if (outcome) settings = await read();
            if (gone) return;
            if (stored()?.ssh_host !== host || typed('ssh_host') !== host) {
                say({ text: 'The saved destination changed. Check it again.', tone: 'warn' });
                return;
            }
            NAMES.set(name, labelOf());
        } catch (error) {
            if (!gone) say({ text: `Not checked: ${errorWords(error).text}`, tone: 'danger' });
            return;
        } finally {
            busy = false;
            if (!gone) { setButtonBusy(find('[data-engine-add]'), false); paint(); }
        }
        if (!gone) await runCheck(find('[data-engine-add]'));
    }

    async function runCheck(button) {
        if (dirty || busy || !stored()) return;
        const asked = ++generation;
        const basis = JSON.stringify(stored());
        busy = true;
        tested = null;
        paint();
        setButtonBusy(button, true);
        const sayCheck = (line) => (adding ? say(line) : setResult(find('[data-check-result]'), line));
        sayCheck({ text: `Checking ${labelOf()}…`, tone: 'muted' });
        try {
            const result = await api.engineConnectionCheck(name);
            if (gone || asked !== generation) return;
            const accounts = result.ok ? await readCatalog() : null;
            const disk = !result.ok && result.code === 'remote_engine_not_running' ? await readPreflight() : null;
            if (gone || asked !== generation) return;
            const fresh = await read();
            if (gone || asked !== generation) return;
            if (JSON.stringify(stored(fresh)) !== basis) {
                await reload();
                if (!gone) sayCheck({ text: 'The saved engine changed. Check it again.', tone: 'warn' });
                return;
            }
            settings = fresh;
            check = result;
            checkedRow = basis;
            catalog = accounts;
            if (result.ok) preflight = null;
            else if (disk) keepInstallRead(disk, true);
            else if (preflight?.state === 'empty') preflight = null;
            sayCheck(!result.ok ? { text: String(result.message || result.code || 'Check failed'), tone: 'danger' }
                : !takesSessions(result) ? { text: deadlineWords(result, '', labelOf()).next, tone: 'danger' }
                    : { text: '', tone: 'muted' });
        } catch (error) {
            if (!gone && asked === generation) {
                clearCheck();
                if (preflight?.state === 'empty') preflight = null;
                sayCheck({ text: `Not confirmed: ${error?.message || error}`, tone: 'danger' });
            }
        } finally {
            busy = false;
            if (!gone) { setButtonBusy(button, false); paint(); }
        }
    }

    // An unread catalog is not an empty one. Only Check's explicit empty harness list can waive the session probe.
    const answered = () => {
        const options = probes();
        return options !== null && (!check.harnesses.length || (tested?.proof === proof()
            && tested.harness === selectedHarness() && tested.outcome?.ok === true
            && tested.outcome.state === 'succeeded' && Boolean(tested.outcome.answer?.trim())));
    };
    async function testSession(button) {
        const harness = selectedHarness();
        if (busy || stored()?.enabled === false || !mayConnect(check, approved())
            || !probes()?.some((option) => option.harness === harness)) return;
        const asked = { proof: proof(), harness, outcome: null };
        const basis = checkedRow;
        const proven = { store: check.store, principal: check.target?.principal };
        const current = () => !gone && tested === asked && approved() && proof() === asked.proof && selectedHarness() === harness;
        tested = asked;
        busy = true;
        paint();
        setButtonBusy(button, true);
        try {
            const fresh = await read();
            if (!current()) return;
            if (JSON.stringify(stored(fresh)) !== basis) {
                await reload();
                if (!gone) say({ text: 'The saved engine changed. Check it again before running a test session.', tone: 'warn' });
                return;
            }
            const answer = await runTestSession(name, harness, { ...proven, api });
            if (!current()) return;
            asked.outcome = answer?.name === name && answer.harness === harness
                && (answer.ok !== true || (answer.state === 'succeeded' && typeof answer.answer === 'string' && answer.answer.trim()))
                ? answer : { ok: false, message: 'No confirmed answer for this engine and the selected agent. Run a test session again.' };
        } catch (error) {
            if (current()) asked.outcome = { ok: false, message: `Not confirmed: ${errorWords(error).text}` };
        } finally {
            busy = false;
            if (!gone) { setButtonBusy(button, false); paint(); }
        }
    }

    async function connect(button) {
        if (busy || !mayConnect(check, approved(), answered())) return;
        const key = proof();
        const label = labelOf();
        busy = true;
        paint();
        setButtonBusy(button, true);
        try {
            const proven = { store: check.store, principal: check.target?.principal };
            const outcome = await setEngineTrusted(name, label, proven, { read, expected: checkedRow, enable: adding,
                stillShown: () => !gone && proof() === key && mayConnect(check, approved(), answered()) });
            if (gone) return;
            if (landed(outcome) && adding) { left(`Added ${label}.`, name, outcome.message || ''); return; }
            if (landed(outcome) || ['unknown', 'changed_elsewhere'].includes(outcome.state)) {
                await reload();
                if (!gone) say(engineSaveWords(outcome, 'Trust saved'));
            } else setResult(find('[data-consent-result]'), engineSaveWords(outcome));
        } finally {
            busy = false;
            if (!gone) { setButtonBusy(button, false); paint(); }
        }
    }

    async function disconnect(button) {
        if (busy) return;
        const asked = generation;
        busy = true;
        paint();
        setButtonBusy(button, true);
        try {
            const result = await api.engineConnectionDisconnect(name);
            if (gone || asked !== generation) return;
            clearCheck();
            preflight = null;
            const unconfirmed = result?.closed === null || result?.closed === undefined;  // never read as closed
            status = { ...(status || {}), observation: { state: unconfirmed ? 'stop_unconfirmed' : 'offline' } };
            const tunnel = unconfirmed ? 'Could not confirm that the local tunnel closed. Try Disconnect again.'
                : result.closed ? 'Local tunnel closed.' : 'No local tunnel was open.';
            say({ text: `${tunnel} Disconnect sends no stop request to the remote engine or its sessions. `
                + 'Check the work card for the last known session status.', tone: unconfirmed ? 'danger' : 'muted' });
        } catch (error) {
            if (!gone && asked === generation) say({ text: `Not confirmed: ${error?.message || error}`, tone: 'danger' });
        } finally {
            busy = false;
            if (!gone) { setButtonBusy(find('[data-engine-disconnect]'), false); paint(); }
        }
    }

    // Accepts new sessions acts at once; unsaved fields are kept as typed, and the form's base moves with this page's
    // own write when only the switch changed, so a later Save of the draft is not refused as changed elsewhere.
    async function accept(input) {
        if (busy) return;
        const before = stored();
        const on = Boolean(input.checked);
        busy = true;
        paint();
        let outcome;
        try {
            outcome = await setEngineEnabled(name, on, labelOf(before));
            if (!gone) await reload({ keep: true });
        } finally {
            busy = false;
            if (!gone) paint();
        }
        if (gone) return;
        const after = stored();
        const rest = (row) => JSON.stringify({ ...row, enabled: undefined });
        if (dirty && after && landed(outcome) && rest(after) === rest(before)) asRead = JSON.stringify(after);
        const current = find('[data-engine-accepts]');
        if (current) {
            current.disabled = false;
            current.checked = after?.enabled !== false;
            current.setAttribute('aria-checked', String(after?.enabled !== false));
        }
        say(engineSaveWords(outcome, on ? 'Accepts new sessions' : 'Takes no new sessions'));
    }

    const sameSilentChoice = (a, b) => !b?.unreadable && !b?.mismatched && !b?.unbound && a.policy === b.policy
        && (a.policy !== 'finish_until' || a.duration_sec === b.duration_sec);

    function stageSilentDraft(nextChoice) {
        const row = stored();
        const saved = savedEngineSessionPolicy(settings, name, row);
        const currentIdentity = engineRecipientIdentity(settings, row);
        const currentPolicy = enginePolicyBasis(settings, name);
        const expectedIdentity = silentDraft?.expectedIdentity || currentIdentity;
        const expectedPolicy = silentDraft ? silentDraft.expectedPolicy : currentPolicy;
        const basisUnchanged = !silentDraft
            || (JSON.stringify(currentIdentity) === JSON.stringify(expectedIdentity)
                && JSON.stringify(currentPolicy) === JSON.stringify(expectedPolicy));
        silentDraft = basisUnchanged && sameSilentChoice(nextChoice, saved) ? null : {
            policy: nextChoice.policy,
            duration_sec: nextChoice.policy === 'finish_until' ? nextChoice.duration_sec : null,
            expectedIdentity,
            expectedPolicy,
        };
        silentSaid = null;
        setResult(find('[data-engine-silent-result]'), {});
        paint();
    }

    async function saveSilentPolicy(button) {
        if (busy || !silentDraft) return;
        const before = stored();
        if (!before) return;
        const draft = { ...silentDraft };
        const asked = generation;
        busy = true;
        paint();
        setButtonBusy(button, true);
        let outcome;
        try {
            outcome = await setEngineSessionPolicy(name, draft, labelOf(before), {
                read,
                expectedIdentity: draft.expectedIdentity,
                expectedPolicy: draft.expectedPolicy,
                stillShown: () => !gone && asked === generation,
            });
            if (!gone) {
                if (landed(outcome) || outcome.state === 'changed_elsewhere') silentDraft = null;
                await reload({ keep: true });
            }
        } finally {
            busy = false;
            if (!gone) { setButtonBusy(find('[data-engine-silent-save]'), false); paint(); }
        }
        if (gone) return;
        silentSaid = landed(outcome)
            ? { text: outcome.message
                ? `Preference saved for future sessions (each run still needs engine confirmation). ${outcome.message}`
                : 'Preference saved for future sessions (each run still needs engine confirmation).',
            tone: outcome.message ? 'warn' : 'ok' }
            : engineSaveWords(outcome);
        setResult(find('[data-engine-silent-result]'), silentSaid || {});
    }

    async function remove(button) {
        const label = labelOf();
        const owed = owedStopsLine(status ? status.owed_stops : undefined);
        const yes = await ask({ title: `Remove ${label}?`, confirmLabel: 'Remove', danger: true,
            body: 'This computer\'s tunnel to it closes. Sessions already running there continue, and a room, an agent or a '
                + 'model that names it is refused until you choose again.'
                + (owed ? ` ${owed}; removing it leaves those stops undelivered until it is saved again.` : '') });
        if (!yes || gone) return;
        setButtonBusy(button, true);
        const outcome = await engineWrite(name, (before) => {
            if (!before || JSON.stringify(before) !== asRead) throw GONE;
            return null;
        }, label);
        if (gone) return;
        if (landed(outcome)) { left(`Removed ${label}.`, '', outcome.message || ''); return; }
        setButtonBusy(find('[data-editor-remove]'), false);
        if (outcome.state === 'changed_elsewhere') await reload();
        say(engineSaveWords(outcome));
    }

    // Install Claudexor on an empty server: the owner's one explicit press for the preflight shown (its digest);
    // Claudexor installs it, then it is checked again, attach-only. A refusal shows only what is known (Claudexor's
    // code and context) and offers the read-only Check again; nothing is read or installed again on its own.
    async function readPreflight() {
        try { return await api.engineConnectionPreflight(name); } catch (error) {
            return { ok: false, code: 'request_failed', message: `Not confirmed: ${error?.message || error}` };
        }
    }
    function keepInstallRead(next, notRunning = false) {
        if (next?.ok !== true && (lastInstall || preflight?.after_unknown || preflight?.state === 'installed')) return false;
        if (lastInstall?.code === 'install_outcome_unknown' && next?.state === 'empty' && !next.after_unknown) {
            next = { ...next, after_unknown: true, read_back: 'absent' };
        }
        preflight = next?.state === 'installed' ? { ...next, engine: notRunning ? 'not_running' : 'unknown' } : next;
        lastInstall = null;
        return true;
    }
    async function install(button) {
        if (busy || !installHere() || !preflight.digest) return;
        const { digest } = preflight;
        const asked = generation;
        const basis = JSON.stringify(stored());
        busy = true;
        paint();
        setButtonBusy(button, true);
        setResult(find('[data-install-result]'), { text: `Installing Claudexor on ${labelOf()}…`, tone: 'muted' });
        let answer;
        try { answer = await api.engineConnectionInstall(name, digest); } catch (error) {
            // The request's own answer was lost: whether it installed is unknown, never a known failure.
            answer = { ok: false, code: 'install_outcome_unknown', message: `This computer lost the answer: ${error?.message || error}` };
        }
        if (gone) return;
        if (asked !== generation) { busy = false; setButtonBusy(button, false); paint(); return; }
        const version = answer?.runtime?.version || '';
        if (answer?.ok) {
            const fresh = await read().catch(() => null);
            if (gone) return;
            if (asked !== generation) { busy = false; setButtonBusy(button, false); paint(); return; }
            // Only the Check in the install receipt is bound to its recipient. A catalog read by name is not.
            clearCheck();
            check = fresh && JSON.stringify(stored(fresh)) === basis ? answer.check || null : null;
            checkedRow = check ? basis : '';
            if (!check?.ok && status) status = { ...status, observation: {} };
            // Installed is known; "not running" only when the Check that followed found no engine, else unknown.
            preflight = check?.ok ? null : { ok: true, state: 'installed', destination: answer.destination,
                server: answer.server, runtime: answer.runtime,
                engine: check?.code === 'remote_engine_not_running' ? 'not_running' : 'unknown',
                why: String(check?.message || check?.code || '') };
        } else {
            // Only what is known, an install already running there included: the read-only Check again is offered, nothing
            // is read or sent on its own, and the spent digest offers no Install until a new read and a new press.
            lastInstall = answer;
        }
        busy = false;
        if (gone) return;
        setButtonBusy(find('[data-engine-install]'), false);
        paint();
        const done = `Installed${version ? ` Claudexor ${version}` : ''}`;
        if (answer?.ok) {
            setResult(find('[data-install-result]') || find('[data-editor-result]'), check?.ok
                ? { text: `${done}; its engine answered.`, tone: 'ok' }
                : preflight?.engine === 'not_running' ? { text: `${done}. Its engine is not running there yet.`, tone: 'warn' }
                    : { text: `${done}. Whether its engine runs is not known yet.`, tone: 'warn' });
        }
    }
    // Check again after an install that did not finish: Claudexor's read-only preflight, then the owner chooses again.
    // A read that did not complete confirms nothing and says nothing of the engine: what was shown, the install's
    // known or unknown outcome included, stays, with a line saying the read did not complete.
    async function checkInstallAgain(button) {
        if (busy || dirty || !stored()) return;
        const asked = generation;
        busy = true;
        paint();
        setButtonBusy(button, true);
        const next = await readPreflight();
        busy = false;
        if (gone) return;
        setButtonBusy(button, false);
        if (asked !== generation) { paint(); return; }
        const shown = keepInstallRead(next);
        paint();
        if (!shown) setResult(find('[data-install-result]') || find('[data-editor-result]'), {
            text: `This read did not complete (${String(next?.message || next?.code || 'no answer')}); what was known of the last install stays as shown.`, tone: 'warn',
        });
    }

    const onClick = (event) => {
        if (gone || busy) return;
        const hit = (selector) => event.target?.closest?.(selector);
        if (hit('[data-engine-install]')) { void install(hit('[data-engine-install]')); return; }
        if (hit('[data-engine-preflight]')) { void checkInstallAgain(hit('[data-engine-preflight]')); return; }
        if (hit('[data-engine-recheck]')) { void runCheck(hit('[data-engine-recheck]')); return; }
        if (hit('[data-editor-save]')) void save(hit('[data-editor-save]'));
        else if (hit('[data-engine-add]')) void addAndCheck(hit('[data-engine-add]'));
        else if (hit('[data-engine-check]')) void runCheck(hit('[data-engine-check]'));
        else if (hit('[data-computer-connect]')) void connect(hit('[data-computer-connect]'));
        else if (hit('[data-computer-test-run]')) void testSession(hit('[data-computer-test-run]'));
        else if (hit('[data-engine-disconnect]')) void disconnect(hit('[data-engine-disconnect]'));
        else if (hit('[data-editor-remove]')) void remove(hit('[data-editor-remove]'));
        else if (hit('[data-engine-silent-policy]')) {
            const button = hit('[data-engine-silent-policy]');
            if (button.disabled) return;
            const policy = button.dataset.engineSilentPolicy;
            const saved = savedEngineSessionPolicy(settings, name, stored());
            const shown = silentDraft || saved;
            if (policy === shown.policy && !saved.unreadable && !saved.mismatched && !saved.unbound) return;
            stageSilentDraft(policy === 'finish_until'
                ? { policy: 'finish_until', duration_sec: shown.duration_sec || FINISH_DURATION_DEFAULT_SEC }
                : { policy: 'stop', duration_sec: null });
        }
        else if (hit('[data-engine-silent-save]')) void saveSilentPolicy(hit('[data-engine-silent-save]'));
        else if (hit('[data-engine-silent-cancel]')) {
            silentDraft = null;
            silentSaid = null;
            setResult(find('[data-engine-silent-result]'), {});
            paint();
        }
        else if (hit('[data-computer-sends-review]')) {
            const button = hit('[data-computer-sends-review]');
            setButtonBusy(button, true);
            void reviewEngineSends(name, labelOf(stored() || { name })).then((said) => {
                setButtonBusy(button, false);
                setResult(find('[data-computer-sends-result]'), said);
            });
        }
    };
    const onChange = (event) => {
        if (event.target?.matches?.('[data-engine-accepts]')) void accept(event.target);
        else if (event.target?.matches?.('[data-engine-silent-duration]')) {
            stageSilentDraft({ policy: 'finish_until', duration_sec: Number(event.target.value) });
        }
        else if (event.target?.matches?.('[data-computer-trust]')) { tested = null; paint(); }
        else if (event.target?.matches?.('[data-computer-test-harness]')) {
            const run = find('[data-computer-test-run]');
            const option = event.target.selectedOptions?.[0];
            if (run && option) { run.dataset.harness = option.value; run.textContent = `Run a test session · ${option.textContent}`; }
            tested = null;
            paint();
        }
    };
    // An edit ends what the last Check said: it spoke for the saved computer, not the fields as typed. Add computer's
    // host is checked as typed, so its edit only clears the refusal.
    const onInput = (event) => {
        if (!event.target?.matches?.('[data-engine-field]')) return;
        event.target.removeAttribute('aria-invalid');
        generation += 1;
        tested = null;
        if (adding) { clearCheck(); preflight = lastInstall = null; }
        else dirty = true;
        say(null);
        paint();
    };
    // Shown again (a return, a reconnect): the read follows, and typed fields stay as typed.
    const onShown = (event) => { if (!busy && event.detail?.path === path) void reload({ keep: true }); };
    container.addEventListener('click', onClick);
    container.addEventListener('change', onChange);
    container.addEventListener('input', onInput);
    globalThis.window?.addEventListener?.('ouro:settings-page-shown', onShown);
    container.innerHTML = `<p class="settings-page-lead">${adding ? 'Reading…' : 'Reading the computer…'}</p>`;
    // Add computer offers ~/.ssh/config's hosts from its first paint; a failed read offers none, and typing still works.
    const ready = adding ? readHosts().then(() => reload()) : reload();
    return { ready, unsaved: () => dirty || Boolean(silentDraft), unmount() {
        gone = true;
        unbindChoosers();
        container.removeEventListener('click', onClick);
        container.removeEventListener('change', onChange);
        container.removeEventListener('input', onInput);
        globalThis.window?.removeEventListener?.('ouro:settings-page-shown', onShown);
    } };
}
