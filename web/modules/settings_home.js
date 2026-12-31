/** The home of Settings (docs/DESIGN.md "Settings"): Ouroboros's card, search, then six groups of rows, each a
 * question with its current answer; a row opens its page (one of Settings' own, or one both lists show:
 * live_pages.js), or leaves Settings by its door (↗). The shell (settings.js) shows it alone, or beside the page opened
 * from it in the wide layout, where the row of that page is marked current and, for a page both lists show, says what
 * that page says while it is on screen.
 *
 * Every answer comes from a read that is already made or passive: the settings document, the app's own `/api/state`
 * snapshot, the shared accounts store as it stands, and the status reads of tool servers, skills, places, updates,
 * storage and start at sign-in, none of which starts anything. Showing the home starts no daemon, no provider call,
 * no catalogue read and no disk walk; a fact that was not read says so. Ouroboros's card lists what waits for the
 * owner here (`needRows`), in its voice, a page module that stopped or is held in this page among it (the page's own
 * runtime, host_modules.js, followed as it changes); search matches the words on screen and the words they replaced
 * (`searchSettings`), and its last line hands the words to Ouroboros as an unsent draft in Main. */

import { apiClient, fetchJson, withinRequestLifetime } from './api_client.js';
import { confirmAndSendRestart, headerBudgetPresentation } from './chat_activity.js';
import { routeSource, shortName } from './chat_model_routes.js';
import { accountName, accountRows, claudexorStatus, facetReadState, familyLabel, READ_OK, STATUS_READ_LIFETIME_MS } from './claudexor_status_store.js';
import { computersFromSettings } from './computers.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { PLACES_CHANGED_EVENT, normalizeConsciousness, parseRoster } from './consciousness_api.js';
import { consciousnessAnswer } from './consciousness_dashboard.js';
import { getContributions } from './contributions.js';
import { evolutionOn } from './evolution.js';
import { needsSignIn, refreshActionKind } from './harness_accounts.js';
import { sourcePresentation } from './harness_presentation.js';
import { getHostModules, pageModuleCases } from './host_modules.js';
import { LIVE_PAGES, liveAnswer, watchLivePage } from './live_pages.js';
import { START_FAILED_LEAD, bootPhase, createHostStart, heldWords, startHeld, startingStatus, supervisorReady } from './host_starting_status.js';
import { fmt, tr, translateString, tx } from './i18n.js';
import { patchMarkupRows } from './kept_rows.js';
import { monthAnswer } from './limit_words.js';
import { modelKeyCounts } from './route_editor_primitives.js';
import { askForTools, detailsHtml, mendLine, reconnect, seenOf } from './mcp_mend.js';
import { mcpStatusSeen, refreshStatus, statusNow } from './mcp_settings.js';
import { configuredServerCount, mcpMove, mcpServerOn, serverFacts } from './mcp_recovery.js';
import { modelCatalog, watchModelCatalog } from './model_catalog_store.js';
import { ownSourceMark } from './model_source_mark.js';
import { readNotifyPrefs } from './notifications.js';
import { PAGE_ICONS, SHELL_ICONS, controlIcon, fluentIcon } from './page_icons.js';
import { openSkillsFor } from './place_sheet.js';
import { onAutostartRead, readAutostart } from './settings_autostart.js';
import { modelNeedsRead, onSettingsRead, settingsReadMessage, settingsReadSnapshot, settingsSnapshot } from './settings_controls.js';
import { known, onExtensions } from './service_facts.js';
import { onSkillsRead, readSkills, skillForms } from './settings_extension_forms.js';
import { isDoorId, leadsToRoom, settingsDoorName, settingsPageFor, settingsParent, settingsRoot } from './settings_pages.js';
import { installedPackage, policyValueLabel } from './settings_policy.js';
import { HAND_WRITTEN, HOME_ROWS, ROWS, SEARCH_DOORS } from './settings_rows.js';
import { getSpeech } from './speech_providers.js';
import { routeKeyProblem } from './route_editor_primitives.js';
import { writeTextInPlace } from './selection_lifecycle.js';
import { readStateSnapshot } from './state_snapshots.js';
import { paintStatusMark, statusMarkHtml } from './status_mark.js';
import { formatBytes } from './storage_format.js';
import { availableSubagentsLoadValue } from './subagents_settings.js';
import { afterChannelSave, channelRowSaved, heldStatusOutranks, overUnreadStatus, shareStatusRead, updateReadTicket } from './update_status.js';
import { updateRowAnswer, updateVerdict } from './updates.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

export { isDoorId };

/** A page's title for `path`: its module's words, else the home row that opens it, else the path. */
export function settingsTitle(path) {
    const page = settingsPageFor(path);
    const named = typeof page?.title === 'function' ? page.title(path) : page?.title;
    return String(named || HOME_ROWS.find((row) => row.to === path)?.name || path);
}

// Fixed answers in the install's language; composed ones go through `fmt` with their numbers and names. A row of the
// settings document says its failed read in the words of the document's own rows (settings_controls.settingsReadMessage).
const NOT_CHECKED = 'Not checked';
const UNREAD_DOCUMENT = 'Could not be read';
const truthy = (value) => value === true || /^(true|1|yes|on)$/i.test(String(value ?? '').trim());
const count = (n, one, many) => fmt(n === 1 ? one : many, { n });

const serverName = (server) => String(server?.name || server?.label || server?.id || server?.slug || '');
const capital = (words) => words.charAt(0).toUpperCase() + words.slice(1);

/** One tool server's row, or null: what it waits for (mcp_recovery.js mcpMove), its cause and the one button. Reconnect is
 *  pressed here (`mend`, what of it is under way or was answered in this visit); a sign-in and a correction are done on the
 *  server's page, or on the list for an entry without an ID. One that answers again keeps its row, with no button and nothing
 *  for the owner, until its status says something newer or the list is left. */
function serverRow(server, tools, mend) {
    const name = serverName(server), id = String(server.id ?? name), line = mendLine(mcpMove(server), mend, seenOf(tools.server_list_token, server, tools), { name });
    return line && { kind: 'mcp-server', id, owner: !line.tone, text: line.said, note: capital(tx(line.why)), details: line.details, action: line.button, label: line.label,
        asking: line.asking, ...(line.act === 'reconnect' ? { mend: line } : line.act ? { open: id ? `tools/${encodeURIComponent(id)}` : 'tools' } : {}) };
}

/**
 * What waits for the owner here, one row each: `{ kind, id, text, note, details, owner, action, open | run | skill | start | mend }`.
 * `facts` holds what was read (`undefined`: not read yet, nothing is said; `null`: the read failed): `accounts`
 * `{ read, rows, kind }` from the shared accounts store, `tools` the tool servers' status, `settings` the settings
 * document, `pageModules` this page's page-module facts (one row per case: Start it in place, or Open its skill), `mends`
 * this visit's Reconnects by the server's id. An account row stands only over an accounts facet that was really read. The
 * list never says that nothing waits, and never what was not read: that is the answer of the row it concerns.
 */
export function needRows(facts = {}) {
    const rows = [];
    const { accounts, tools, settings, state } = facts;
    // A failed start is the card's first line, its cause beside it (the room's list says the same, with Restart).
    const start = supervisorReady(state) === false ? startingStatus(bootPhase(state)) : null;
    if (start?.kind === 'failed') {
        rows.push({ kind: 'start', id: 'start', owner: true, action: 'Restart', run: 'restart',
            text: tr('room_work.failed.lead', START_FAILED_LEAD),
            note: startHeld(bootPhase(state)) ? heldWords(start.detail).words : start.detail });
    }
    // Only what needs the owner stands here: a fact that was not read, or whose read failed, is said by the row it
    // concerns (its answer on the home or its page), never as a line of the card with a Check.
    if (accounts?.read === READ_OK) {
        const byHarness = new Map();
        for (const row of accounts.rows.filter((row) => needsSignIn(row))) byHarness.set(row.harness, [...(byHarness.get(row.harness) || []), row]);
        for (const [harness, list] of byHarness) {
            const label = familyLabel(harness, accounts.snapshot);
            rows.push({ kind: 'sign-in', id: harness, owner: true, action: 'Sign in', open: `accounts/${harness}`,
                text: list.length === 1 ? fmt('{label} account {name} needs sign-in again', { label, name: accountName(list[0]) })
                    : fmt('{n} {label} accounts need sign-in again', { n: list.length, label }) });
        }
    }
    const servers = tools?.enabled === false || tools?.sdk_available === false ? [] : tools?.servers || [];
    const asked = servers.map((server) => serverRow(server, tools, facts.mends?.get(String(server.id)))).filter(Boolean);
    rows.push(...asked.filter((row, at) => row.id || at === asked.findIndex((each) => !each.id)));  // entries without an ID share one row
    for (const item of pageModuleCases(facts.pageModules || {})) {
        rows.push({ kind: 'page-module', id: item.id, owner: true, action: item.label, text: item.text, note: item.note,
            ...(item.action === 'start' ? { start: item } : { skill: item.skill }) });
    }
    const restart = settings?._meta?.restart_state;
    if (restart?.restart_required || restart?.restart_source_unknown_keys?.length) {
        const named = (restart.restart_keys || []).map((key) => ROWS.find((row) => row.keys.includes(key))?.name).filter(Boolean);
        const waiting = (restart.restart_keys || []).length;
        rows.push({ kind: 'restart', id: 'restart', owner: true, action: 'Restart', run: 'restart',
            text: !waiting ? fmt('The saved server address may need a restart')
                : named.length === waiting ? fmt('Restart to apply: {names}', { names: [...new Set(named)].map((name) => tx(name)).join(', ') })
                    : count(waiting, 'Restart to apply {n} saved setting', 'Restart to apply {n} saved settings') });
    }
    if (restart?.local_model?.pending_keys?.length) {
        rows.push({ kind: 'local-model', id: 'local-model', owner: true, action: 'Open', open: 'models/local',
            text: fmt('Local model: saved changes wait for its own Stop, then Start') });
    }
    return rows;
}

/** Ouroboros's state for its card: `{ text, tone }`, from the socket and what the page's state bodies stated, as the
 * header's own reducer keeps it (`createHostStart`, host_starting_status.js): `ready`, and the boot phases. */
export function beingState({ connected = true, ready = false, boot = null } = {}) {
    if (!connected) return { text: fmt('Reconnecting…'), tone: 'muted' };
    // Only a body that said ready ends Starting…: none read yet, or one forgotten at a disconnect, is no Online.
    if (ready !== true) {  // the card has the room the bar lacks: the word with its step
        const starting = startingStatus(boot);
        return starting.kind === 'failed' ? { text: starting.text, tone: 'danger' }
            : { text: [starting.text, starting.step].filter(Boolean).join(' · '), tone: 'muted' };
    }
    return { text: fmt('Online'), tone: 'ok' };
}

function accessWords(settings) {
    const access = settings?._meta?.policy_state?.access;
    if (!access) return fmt('Not reported');
    const now = { own: policyValueLabel(access.current_process || access.effective) };
    return access.restart_required ? fmt('{now} now, {later} after restart', { now, later: { own: policyValueLabel(access.configured) } })
        : fmt('Access: {now}', { now });
}

function agentsWords(settings) {
    const roster = parseRoster(availableSubagentsLoadValue(settings));
    if (!roster) return fmt(NOT_CHECKED);
    if (roster.enabled === false) return fmt('Delegation off');
    return fmt('{n} of {total} on', { n: roster.items.filter((item) => item?.enabled !== false).length, total: roster.items.length });
}

function accountsWords(accounts, settings) {
    // A document that does not list the connections says nothing about keys: no count is printed for it.
    const keys = modelKeyCounts(settings);
    const apiWords = keys && (keys.api || !keys.membership) ? count(keys.api, '{n} API key', '{n} API keys') : '';
    const membershipWords = keys?.membership ? count(keys.membership, '{n} membership key', '{n} membership keys') : '';
    // A count of accounts comes only from a roster that was really read and holds accounts; a store that was not
    // read (or a daemon that merely runs) prints no count, and the row says its API keys alone.
    const read = accounts?.read === READ_OK && accounts.rows.length > 0;
    const known = read ? count(accounts.rows.length, '{n} account', '{n} accounts') : '';
    // An account that needs sign-in again is the owner's move, as its line of the card says.
    const owner = read && accounts.rows.some((row) => needsSignIn(row));
    // Two independent reads: a document that failed says so of its keys, beside the accounts that were read.
    if (settings === null) return { text: [known, fmt('API keys could not be read')].filter(Boolean).join(' · '), owner };
    if (!read && keys === null) return undefined;
    return { text: [known, apiWords, membershipWords].filter(Boolean).join(', '), owner };
}

// What the sheet of Extensions knows, for the words this list and the card say of the same things: the installed skills
// without one that waits to be removed, and each server under the name its row there gives it.
function asOnTheSheet(facts) {
    const { skills, rows } = known(), names = new Map(rows.flatMap((row) => row.parts.filter((part) => part.kind === 'server').map((part) => [part.id, part.label])));
    return { ...facts, ...(skills && facts.skills !== null && { skills: { skills } }),
        ...(facts.tools?.servers && { tools: { ...facts.tools, servers: facts.tools.servers.map((server) => ({ ...server, name: names.get(String(server.id)) || server.name })) } }) };
}

function toolsWords(tools) {
    if (tools.enabled === false) return { text: fmt('MCP servers off') };
    if (tools.sdk_available === false) return { text: fmt('MCP client unavailable') };
    const servers = Array.isArray(tools.servers) ? tools.servers : [];
    if (!servers.length) return { text: fmt('No MCP servers') };
    const n = configuredServerCount(servers), { owner, stopped, rest } = serverFacts(servers);
    const words = fmt(n === 1 ? '{on} of {n} MCP server on' : '{on} of {n} MCP servers on', { on: servers.filter(mcpServerOn).length, n });
    return { stopped, text: [words, ...rest].join(' · '), owner };
}

/** Extensions' row: the server that stopped (first: the row has two lines), its skills and its MCP servers, with
 *  independent read outcomes, then how many page-module cases wait in this page. What a server waits for and a case are
 *  the owner's move. */
function extensionsWords(skills, tools, pageModules) {
    const servers = tools ? toolsWords(tools) : { text: tools === null ? fmt('MCP status unavailable') : '' };
    const waiting = pageModuleCases(pageModules || {}).length;
    const parts = [servers.stopped, skills === undefined ? '' : Array.isArray(skills?.skills) ? count(skills.skills.length, '{n} skill', '{n} skills') : fmt(NOT_CHECKED),
        servers.text, waiting ? count(waiting, '{n} needs you', '{n} need you') : ''].filter(Boolean);
    return parts.length ? { text: parts.join(' · '), owner: Boolean(servers.owner) || waiting > 0 } : undefined;
}

function updateWords(update) {
    return updateRowAnswer(updateVerdict(update));
}

const START_WORDS = { on: 'Starts at sign-in', off: 'Starts by hand', other_copy: 'Another copy starts at sign-in', disabled_by_os: 'Start at sign-in is off in the system' };
/** Host computer: how it starts where the host says so (the desktop app); on a host that does not (a browser, a
 *  server), who can open it, as the settings read reports what listens now. */
function computerWords(autostart, settings) {
    if (START_WORDS[autostart?.state]) return fmt(START_WORDS[autostart.state]);
    const reach = settings?._meta?.reachability;
    if (reach) return fmt(reach === 'loopback_only' ? 'Open only here' : 'Open to your network');
    if (settings === null) return fmt(UNREAD_DOCUMENT);
    return autostart === null ? fmt(NOT_CHECKED) : undefined;
}

/**
 * The current answer of every home row, keyed by what the row opens: `{ text, owner }`, `owner` when the next move
 * is the owner's (a stop by the spending limit, a held consciousness, an update that waits, a sign-in). A row whose fact is not
 * read yet has no entry and keeps what it shows; one whose read failed says so: "Could not be read" where the settings
 * document speaks, as its page does, "Not checked" elsewhere. The Accounts row counts only what was read: over an
 * accounts roster that was not read, or whose read failed, it says its API keys alone, that they could not be read
 * included, and it has no entry when the settings document does not list them.
 */
// Main's answer on the home: its model, or what keeps it from sending (a key choice it waits for, a key that cannot
// send), in the owner's colour.
function modelsAnswer(s) {
    const profiles = s._meta?.setup_contract?.providerProfiles || {};
    if (Array.isArray(s._meta?.main_connection_choice) && s._meta.main_connection_choice.length > 1) return { text: fmt('Choose its key'), owner: true };
    const problem = truthy(s.USE_LOCAL_MAIN) ? '' : routeKeyProblem(s.OUROBOROS_MODEL, s, profiles);
    if (problem) return { text: fmt({ off: 'Its key is off', removed: 'Its key was removed', 'no key': 'No key for it' }[problem]), owner: true };
    return shortName({ model: String(s.OUROBOROS_MODEL || ''), use_local: truthy(s.USE_LOCAL_MAIN) }) || fmt('Not chosen');
}

export function homeAnswers(facts = {}) {
    const { settings, state, accounts, tools, skills, places, update, storage, autostart, pageModules, device = {} } = facts;
    const out = {};
    const say = (to, fact, words, failed = NOT_CHECKED) => {
        if (fact === undefined) return;
        const answer = fact === null ? fmt(failed) : words(fact);
        if (answer !== undefined) out[to] = typeof answer === 'string' ? { text: answer, owner: false } : answer;
    };
    say('models', facts.modelSettings ?? settings, modelsAnswer, UNREAD_DOCUMENT);
    say('agents', settings, agentsWords, UNREAD_DOCUMENT);
    say('consciousness', state, (s) => consciousnessAnswer(normalizeConsciousness(s.bg_consciousness_state || {}, { enabled: s.bg_consciousness_enabled })));
    say('evolution', state, (s) => fmt({ true: 'On', false: 'Off' }[evolutionOn(s)] ?? 'State unknown'));
    say('page:circles', places, (p) => (Array.isArray(p.places) ? count(p.places.length, '{n} place', '{n} places') : fmt(NOT_CHECKED)));
    say('rules', settings, (s) => fmt(String(s.OUROBOROS_SAFETY_OWNER_RULES ?? '').trim() ? 'Written' : 'Empty'), UNREAD_DOCUMENT);
    say('permissions', settings, accessWords, UNREAD_DOCUMENT);
    say('costs', state, (s) => {
        const budget = headerBudgetPresentation(s);
        // While a monthly limit rules the row says how long it lasts; else the header's own spend of the limit.
        return { text: (budget.state === 'available' && monthAnswer(s.accounting?.month)) || budget.label, owner: budget.attention === true };
    });
    const accountsAnswer = accountsWords(accounts, settings);
    if (accountsAnswer !== undefined) out.accounts = accountsAnswer;
    // This Mac's built-in engine and the server engines saved beside it; their state is the page's own read.
    say('engines', settings, (s) => {
        const n = computersFromSettings(s)?.engines.length || 0;
        return n ? count(n, 'This computer and {n} server engine', 'This computer and {n} server engines') : fmt('This computer');
    }, UNREAD_DOCUMENT);
    const extensions = extensionsWords(skills, tools, pageModules);
    if (extensions !== undefined) out.extensions = extensions;
    say('appearance', device.theme, (theme) => (['system', 'light', 'dark'].includes(theme) ? fmt({ system: 'System', light: 'Light', dark: 'Dark' }[theme]) : undefined));
    say('notifications', device.notify, (prefs) => fmt(!prefs.enabled ? 'Off on this device' : prefs.sound ? 'On, with sound' : 'On, silent'));
    // The chosen engine as its page says it (settings_ui.js voiceFacts): one that is gone has no name, and its saved key
    // is no name either. Its name is a word of the page, said in the interface's language.
    say('voice', device.dictation, (engine) => (!engine.key ? fmt('Dictation not chosen')
        : !engine.label ? fmt('Dictation: chosen engine is not here')
            : fmt(engine.available ? 'Dictation: {engine}' : 'Dictation: {engine} · not ready here', { engine: { own: engine.label } })));
    // Until the update status answers, the row says the version that runs, which the state snapshot already holds.
    if (update === undefined && state?.version) out.updates = { text: fmt('Version {version}', { version: String(state.version) }), owner: false };
    else say('updates', update, updateWords);
    say('storage', storage, (s) => (s.count ? formatBytes(s.count.bytes) : fmt('Not measured')));
    const computer = autostart === undefined ? undefined : computerWords(autostart, settings);
    if (computer !== undefined) out.computer = { text: computer, owner: false };
    return out;
}

const fold = (text) => String(text ?? '').normalize('NFKC').toLocaleLowerCase().trim();

/** Everything search can find, each with the words it answers to: the home's rows and the doors to pages no home row
 *  opens, every settings row (its name, meta, aliases, keys and its page's title, a title the page had included) and
 *  the forms skills registered. What an installed package's pages leave out is not found there either. */
export function searchEntries({ rows = installedPackage(settingsSnapshot()) ? ROWS.filter((row) => !['managedDeployment', 'installedPackage'].includes(row.hiddenWhen)) : ROWS,
    handWritten = HAND_WRITTEN, home = HOME_ROWS, doors = SEARCH_DOORS, forms = skillForms(), title = settingsTitle } = {}) {
    const entries = [...home, ...doors].map((row) => ({ id: row.id, name: row.name, where: row.where || '', to: row.to, row: '', glyph: row.glyph,
        words: [row.name, ...(row.was || []), ...(row.aliases || [])] }));
    // A row of a page deep in Extensions (MCP servers, Skill sources) says the way to it.
    const wayTo = (page) => (settingsParent(page) && settingsRoot(page) === 'extensions' ? `${wayTo(settingsParent(page))} › ${title(page)}` : title(page));
    for (const row of [...rows, ...handWritten]) {
        const where = wayTo(row.page);
        entries.push({ id: row.id, name: row.name || row.id, where, to: row.page, row: row.id,
            glyph: row.page === 'tools' ? 'plug' : home.find((door) => door.to === settingsRoot(row.page))?.glyph || 'settings',
            words: [row.name, row.meta, ...(row.aliases || []), ...(row.keys || []), row.id, where, ...(home.find((door) => door.to === row.page)?.was || [])] });
    }
    for (const form of forms) {
        for (const section of form.sections) {
            entries.push({ id: `skill:${form.skill}:${section.section_id || section.key || ''}`, name: String(section.title || form.name), authored: !section.title,
                where: fmt('Extensions › {skill}', { skill: form.name }), to: `skill/${encodeURIComponent(form.skill)}`, row: '', glyph: 'skills',
                words: [section.title, form.name, form.skill] });
        }
    }
    return entries;
}

/** The entries whose words hold `query`, literally and case-folded, in English or as the install's translation
 *  shows them. No intents, no synonyms: an old name finds a row because the row lists it. */
export function searchSettings(query, entries = searchEntries(), translate = translateString) {
    const needle = fold(query);
    if (!needle) return [];
    return entries.filter((entry) => entry.words.some((word) => word
        && (fold(word).includes(needle) || fold(translate(String(word))).includes(needle))));
}

/** The words as an unsent draft in Main: Main is shown, and a draft that is already there stays as it is. The caret goes
 *  into it once the closing window has uncovered Main (`uncovered`, place_window.js), unless a place opened again. */
export async function askOuroboros(words, { showPage, uncovered = () => null, doc = globalThis.document } = {}) {
    if (await showPage?.('chat') === false) return false;
    const input = doc?.querySelector?.('#page-chat #chat-input');
    if (!input) return false;
    if (!String(input.value || '').trim()) {
        input.value = String(words);
        input.dispatchEvent(new Event('input', { bubbles: true }));
    }
    if (await (uncovered() || true)) input.focus?.({ preventScroll: true });
    return true;
}

/* ---- Drawing ----------------------------------------------------------------------------------------------- */

const OUT_ICON = fluentIcon('arrow-up-right', 14, 'regular');
const IN_ICON = fluentIcon('chevron-right', 14, 'regular');
// Glyphs the product's set (page_icons.js) does not carry: Fluent Filled (a row names a place or a thing).
// Models' cube is the door's own neutral: a source with a mark of its own wears that instead (liveGlyphs, never a
// sparkle); Costs and Permissions wear a plain mark, the row's words say the value.
// Agents wears the network of one and its helpers (the owner's choice of 27.10 for subagents), Updates the arrow up.
const GLYPHS = Object.fromEntries(Object.entries({
    key: 'key',
    rules: 'text-bullet-list-square',
    growth: 'branch-fork',
    sun: 'dark-theme',
    moon: 'dark-theme',
    bell: 'alert',
    refresh: 'arrow-circle-up',
    agents: 'organization',
    activity: 'timeline',
    drive: 'hard-drive',
    monitor: 'desktop',
    cube: 'cube',
    wallet: 'wallet',
    shield: 'shield-checkmark',
}).map(([name, fluent]) => [name, fluentIcon(fluent, 18)]));
const glyphHtml = (name) => GLYPHS[name] || PAGE_ICONS[name] || controlIcon(name, 18);
// The chosen dictation engine, from the page's speech hub as it stands (`{ key: '' }` when none is chosen).
function chosenDictation() {
    try { return getSpeech().selected('stt'); } catch { return undefined; }
}

const markHtml = ({ viewBox, body }) => `<svg width="18" height="18" viewBox="${viewBox}" fill="currentColor" aria-hidden="true">${body}</svg>`;

/** The mark of the source Main's route goes through — the one answer every surface draws of a source: a
 *  subscription's program (harness_presentation.sourcePresentation over the catalogue already held, else the
 *  source's own exact mark entry), an API key's provider (ownSourceMark). '' when the source has no mark of its own
 *  (an empty or local route, an unknown id, a record that names no program): the door's neutral cube then stands.
 *  The opaque source id is never itself evidence of a harness, and nothing is read here. */
function mainSourceMark({ value, local, modelSources }) {
    if (local || !String(value || '').trim()) return '';
    const source = routeSource({ model: value, use_local: false });
    const own = source.startsWith('subscription:')
        ? ownSourceMark({ lane: 'subscription', harness: sourcePresentation(source.slice('subscription:'.length), modelSources).harnessId })
        : ownSourceMark({ kind: source.split('@')[0] });
    return own ? markHtml(own) : '';
}

/** The glyphs that say a fact: Main's source (its own mark — program or provider — else the cube) and the theme. */
function liveGlyphs({ settings, device = {}, modelSources = [] } = {}) {
    const mark = settings && mainSourceMark({ value: String(settings.OUROBOROS_MODEL || ''), local: truthy(settings.USE_LOCAL_MAIN), modelSources });
    const out = { models: mark || glyphHtml('cube') };
    if (device.theme) out.appearance = glyphHtml(device.theme === 'light' ? 'sun' : 'moon');
    return out;
}

function doorHtml({ to, name, glyph, answer = '', result = '', authored = false }) {
    const outside = isDoorId(to), label = outside ? settingsDoorName(name, to) : '';
    return `<button type="button" class="settings-door section-row" data-settings-open="${escapeHtml(to)}"${outside ? ' data-section-out' : ''}${label ? ` aria-label="${escapeHtml(label)}"` : ''}${result ? ` data-settings-result="${escapeHtml(result)}"` : ''}>`
        + `<span class="settings-door-glyph section-row-glyph" aria-hidden="true" data-settings-glyph>${glyphHtml(glyph)}</span>`
        + `<span class="settings-door-words section-row-words"><span class="settings-door-title section-row-title"${authored ? ' data-i18n-authored' : ''}>${escapeHtml(name)}</span> `
        + `<span class="settings-door-answer section-row-answer" data-settings-answer${result ? '' : ' data-i18n-fmt="settings.answer"'}>${escapeHtml(answer)}</span></span>`
        + `<span class="settings-door-end section-row-end" aria-hidden="true">${result ? '' : statusMarkHtml('settings-door-mark')}${leadsToRoom(to) ? OUT_ICON : IN_ICON}</span></button>`;
}

const groupHtml = (title, body) => `<section class="settings-group section-group">${title ? `<h3 class="settings-group-title section-group-title">${escapeHtml(title)}</h3>` : ''}`
    + `<div class="ui-card settings-door-list section-rows">${body}</div></section>`;

export function homeGroupsHtml(rows = HOME_ROWS) {
    return [...new Set(rows.map((row) => row.group))]
        .map((group) => groupHtml(group, rows.filter((row) => row.group === group).map(doorHtml).join(''))).join('');
}

const askWords = (query) => fmt('Ask Ouroboros: “{words}”', { words: query.trim() });
/** Search results as rows, then the line that asks Ouroboros with the words. */
export function resultsHtml(query, found) {
    const hits = found.map((entry) => doorHtml({ to: entry.to, name: entry.name, glyph: entry.glyph, answer: entry.where, result: entry.id, authored: entry.authored })).join('');
    const ask = `<button type="button" class="settings-door section-row" data-settings-ask data-section-out><span class="settings-door-glyph section-row-glyph" aria-hidden="true">${glyphHtml('chat')}</span>`
        + `<span class="settings-door-words section-row-words"><span class="settings-door-title section-row-title" data-i18n-fmt="settings.ask">${escapeHtml(askWords(query))}</span>`
        + `<span class="settings-door-answer section-row-answer">The words wait in Main as a draft you send.</span></span><span class="settings-door-end section-row-end" aria-hidden="true">${OUT_ICON}</span></button>`;
    return `${hits ? groupHtml('Settings', hits) : '<p class="settings-search-empty">No setting has these words.</p>'}${groupHtml('', ask)}`;
}

// Its parts are named (`data-row-key`, kept_rows.js): a note that comes or goes leaves the button beside it.
function needRowHtml(row) {
    const words = `settings-need-${row.kind}-${row.id}`.replace(/[^\w-]/g, '-');
    return `<div class="ui-row settings-need" data-needs="${escapeHtml(row.kind)}" data-need-id="${escapeHtml(row.id)}"${row.owner ? ' data-waits' : ''}>`
        + `<span class="settings-need-lead" data-row-key="lead">${statusMarkHtml('', { shape: 'dot', hue: row.owner ? 'owner' : 'ok' })}</span>`
        + `<p class="ui-row-title" data-row-key="words" id="${words}" data-i18n-fmt="settings.need">${escapeHtml(row.text)}</p>`
        + `${row.note ? `<p class="ui-row-meta" data-row-key="note" data-i18n-fmt="settings.need">${escapeHtml(row.note)}</p>` : ''}`
        + `${row.details ? `<div class="settings-need-raw" data-row-key="raw">${detailsHtml(row.details)}</div>` : ''}`
        + `${row.action ? `<div class="ui-row-actions" data-row-key="actions"><button type="button" class="btn btn-default btn-sm" data-need-action${row.label ? ` aria-label="${escapeHtml(row.label)}"` : ''} aria-describedby="${words}">${escapeHtml(row.action)}</button></div>` : ''}</div>`;
}

// The facts the mounted home last read (its updates and storage reads among them), so another list of the same pages
// (the Dashboard's, dashboard.js) can say the same answers without a read of its own.
let seenFacts = null;
/** What the Settings home has read so far (`{}` before it is mounted); never starts a read. */
export const homeFactsSeen = () => seenFacts || {};

/**
 * Draw the home into `root` and take its presses. `open(path, { row, opener })` opens a row's page or door; `ctx`
 * is the shell's (`ws`, `showPage`, `readSettings`, `stateSnapshots`). Answers `{ mark(path), search(words), refresh(),
 * hide(), stateApplied(data), dispose() }`: `mark` names the row whose page is shown beside the home; `search` puts words
 * into the search field and shows their results, until the first press on them (words the owner typed stay);
 * `refresh(names)` says the home is on screen, reads those sources (all of them when it comes on screen) and repaints;
 * `hide` says it is not; `stateApplied` takes each snapshot the page's sequencer applied. `modules` is the page's
 * page-module runtime (host_modules.js), whose facts the card and the Extensions row follow as they change.
 */
export function mountSettingsHome(root, { open, ctx = {}, store = claudexorStatus, ask = openConfirmDialog, modules = getHostModules() } = {}) {
    root.innerHTML = `<div class="settings-column settings-home-column">
        <section class="ui-card settings-being settings-voice" data-settings-card aria-label="Ouroboros">
            <span class="settings-being-avatar" aria-hidden="true"></span>
            <div class="settings-being-words"><span class="settings-being-name" data-i18n-skip>Ouroboros</span>
                <span class="settings-being-state"><span class="ui-status" data-being-state></span><span class="settings-being-sep" aria-hidden="true" hidden>·</span>
                    <button type="button" class="settings-being-count" data-being-count aria-expanded="false" hidden></button></span></div>
            <div class="settings-needs" data-being-needs hidden></div>
        </section>
        <div class="ui-card settings-door-list section-rows settings-overview" data-settings-overview hidden>
            <button type="button" class="settings-door section-row" data-settings-open="" data-settings-overview-row>
                <span class="settings-door-glyph section-row-glyph settings-overview-glyph" aria-hidden="true"></span>
                <span class="settings-door-words section-row-words"><span class="settings-door-title section-row-title" data-i18n-skip>Ouroboros</span>
                    <span class="settings-door-answer section-row-answer" data-overview-answer></span></span>
                <span class="settings-door-end section-row-end" aria-hidden="true"></span></button>
        </div>
        <label class="settings-search ui-search">${SHELL_ICONS.search}<input type="search" id="settings-search" placeholder="Search settings" autocomplete="off" spellcheck="false" aria-label="Search settings"></label>
        <div class="settings-home-list section-list" data-settings-list>${homeGroupsHtml()}</div>
    </div>`;
    const find = (selector) => root.querySelector(selector);
    // The card and the search field keep their own references: the shell may move them (the field into the header,
    // the card into the Ouroboros pane that two panes show), and they work wherever they stand.
    const cardEl = find('[data-settings-card]');
    const [needsEl, listEl, searchEl, countEl] = [find('[data-being-needs]'), find('[data-settings-list]'), find('#settings-search'), find('[data-being-count]')];
    const [stateEl, sepEl, overviewAnswer] = [find('[data-being-state]'), find('.settings-being-sep'), find('[data-overview-answer]')];
    // The catalogue a model sheet already holds (no read of the home's own): its descriptors brand the source they
    // name, and a descriptor that arrives later refreshes that one glyph.
    const heldModelSources = () => {
        const sources = modelCatalog.catalog()?.model_sources;
        return Array.isArray(sources) ? sources : [];
    };
    const facts = { device: {}, pageModules: modules?.pageModuleFacts?.() };
    facts.modelSources = heldModelSources();
    seenFacts = facts;
    let current = '';
    let beside = '';  // the page on top beside the list
    let needs = [];
    let shownQuery = '';
    let shownPackage = false;  // the same query can lead to different rows after a read or a restart
    let handed = '';  // the words `search` put into the field, until the owner types there
    let busy = '';
    let mends = new Map();  // this visit's Reconnects (mcp_mend.js): what one visit was told never stands on the next
    let needsHtml = '';
    let hidden = true;          // off screen until the shell shows it (`refresh`); off screen it starts no read
    let updateTicket = 0;       // the issue order of the update status `facts.update` holds (updateReadTicket)
    const flights = new Map();  // a source -> its read in flight: `{ controller, again }`

    // The card's readiness, by the header's own reducer: a body that states nothing (or a failed read) keeps what the
    // last one said. The socket's close forgets it, and so does a reconnect, as the header's does (chat.js): a poll
    // read while the socket was down may be the server's from before a restart, so only a body read after the
    // reconnect proves readiness again; the socket's first open keeps what the page's boot read stated. Bodies are the
    // page's sequencer's newest, which a reconnect retires; the home's own copy (`facts.state`) answers rows, never
    // readiness, where there is a sequencer. Every applied body repaints (`watch`), so a text is written only when it
    // changes.
    const hostStart = createHostStart();
    const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
    // `read: false` paints without taking a body: the close and a reconnect, which forget, take none, so whichever
    // handler runs first (app.js's retires the sequencer), a body from before the reconnect is never read back.
    function paintCard({ read = true } = {}) {
        const body = !read ? null : ctx.stateSnapshots ? ctx.stateSnapshots.latest?.() : facts.state;
        if (body) hostStart.read(body);
        const being = beingState({ connected: ctx.ws?.isConnected?.() !== false, ready: hostStart.ready(),
            boot: hostStart.status().bootPhase });
        put(stateEl, being.text);
        if (stateEl.dataset.tone !== being.tone) stateEl.dataset.tone = being.tone;
        // The start's row reads the readiness the word reads, never the home's copy, so the two never disagree: a
        // failure forgotten at a close drops its Restart with the word, and a body that states nothing keeps both.
        needs = needRows({ ...asOnTheSheet(facts), mends, state: { supervisor_ready: hostStart.ready(), boot: hostStart.status().bootPhase } });
        const waiting = needs.filter((row) => row.owner).length;
        put(countEl, waiting ? count(waiting, 'One thing needs you', '{n} things need you') : '');
        // The list's own Ouroboros row (two panes from the first showing, settings.js): its state, and how many
        // things need the owner when any do.
        if (overviewAnswer) put(overviewAnswer, waiting ? `${being.text} · ${countEl.textContent}` : being.text);
        countEl.hidden = !waiting;
        sepEl.hidden = !waiting;
        const htmls = needs.map(needRowHtml);
        if (waiting > 2) htmls.push(`<button type="button" class="btn btn-ghost btn-sm settings-needs-more" data-needs-more>${escapeHtml(fmt('Show all {n}', { n: needs.length }))}</button>`);
        // A row keeps its nodes, and the button the keyboard is on, while its need stands.
        if (needsHtml !== htmls.join('')) patchMarkupRows(needsEl, htmls, [...needs.map((row) => `${row.kind}:${row.id}`), 'more']);
        needsHtml = htmls.join('');
        needsEl.hidden = !needs.length;
        needsEl.dataset.count = String(waiting);
        needsEl.querySelectorAll('[data-need-action]').forEach((button) => {
            const { needs: kind, needId: id } = button.closest('[data-needs]').dataset;
            const running = busy === `${kind}:${id}`;
            button.disabled = running;
            if (running) button.setAttribute('aria-busy', 'true'); else button.removeAttribute('aria-busy');
            // Held while its server is asked, without losing the focus: the answer can take as long as a call may.
            const asking = needs.some((need) => need.asking && need.kind === kind && need.id === id);
            if (asking) button.setAttribute('aria-disabled', 'true'); else button.removeAttribute('aria-disabled');
        });
    }

    const paintRowMark = (row, glyphs) => {
        const mark = glyphs[row.dataset.settingsOpen];
        const glyph = mark && row.querySelector('[data-settings-glyph]');
        if (!glyph || glyph.dataset.glyph === mark) return;
        glyph.dataset.glyph = mark;
        glyph.innerHTML = mark;
    };
    function modelView() {
        if (modelNeedsRead('models/role/main')) return { modelSettings: null, mainWaiting: settingsReadMessage(true) };
        // A usable write receipt can update Main before a full read refreshes Access and Restart.
        return { modelSettings: settingsSnapshot() ?? facts.settings, mainWaiting: '' };
    }
    // Only the rows' glyph slots, for a fact that changed without any row's answer: a descriptor adopted late.
    function paintMarks() {
        if (shownQuery) return;
        const glyphs = liveGlyphs({ ...facts, settings: modelView().modelSettings });
        listEl.querySelectorAll('[data-settings-open]').forEach((row) => paintRowMark(row, glyphs));
    }
    function paintRows() {
        if (shownQuery) return;
        const { modelSettings, mainWaiting } = modelView();
        const answers = homeAnswers({ ...asOnTheSheet(facts), modelSettings });
        const glyphs = liveGlyphs({ ...facts, settings: modelSettings });
        listEl.querySelectorAll('[data-settings-open]').forEach((row) => {
            const to = row.dataset.settingsOpen;
            // A row whose fact is not read yet keeps what it shows. Extensions alone says nothing then: its last
            // page-module case can go before its own reads settle, and its count must go with it. The row of a page on
            // screen beside it says what that page says, as its Dashboard row does (live_pages.js).
            const waiting = !facts.settings && to === 'models' ? settingsReadMessage() : '';
            const answer = to === 'models' && mainWaiting ? { text: fmt(mainWaiting), owner: false }
                : liveAnswer(to, answers[to]) || (waiting || to === 'extensions' ? { text: fmt(waiting), owner: false } : null);
            const words = answer && row.querySelector('[data-settings-answer]');
            const said = words && (answer.say ? answer.say(words) : answer.text);
            if (words) writeTextInPlace(words, said ?? '');  // in place: a selection keeps the words it held (dashboard.js paintAnswers)
            if (answer) paintStatusMark(row.querySelector('.settings-door-mark'), answer.owner ? { shape: 'dot', hue: 'owner' } : {});
            paintRowMark(row, glyphs);
            if (to === current) row.setAttribute('aria-current', 'page'); else row.removeAttribute('aria-current');
        });
    }

    function paintList() {
        const query = String(searchEl.value || '').trim();
        const packaged = installedPackage(settingsSnapshot());
        if (query !== shownQuery || (query && packaged !== shownPackage)) {
            shownQuery = query;
            shownPackage = packaged;
            const active = root.ownerDocument?.activeElement;
            const held = listEl.contains?.(active) ? active : null;
            listEl.innerHTML = query ? resultsHtml(query, searchSettings(query)) : homeGroupsHtml();
            if (query) listEl.dataset.searching = '1'; else delete listEl.dataset.searching;
            // The same result, or the line that asks, keeps the focus the redraw took from it.
            const result = held?.dataset.settingsResult;
            const again = result ? [...listEl.querySelectorAll('[data-settings-result]')].find((row) => row.dataset.settingsResult === result)
                : held?.hasAttribute('data-settings-ask') && listEl.querySelector('[data-settings-ask]');
            again?.focus?.({ preventScroll: true });
        }
        paintRows();
    }
    const paint = () => { paintCard(); paintList(); };

    // The accounts store as it stands: this subscriber is never a visible surface, so it arms no poll and asks it nothing.
    // Until a page has read the accounts there, the home's own passive roster says them (`roster`), so the Accounts row
    // and the card say the same beside every page. The store's read retires that roster and any answer still on its way
    // (`rosterEra`): a later failed store read leaves the store's own memory, never an older roster's sign-in line.
    let rosterEra = 0;
    const storeRead = () => store.reads?.accounts === READ_OK;
    const readAccounts = (view = { reads: store.reads, snapshot: store.snapshot, everSettled: store.everSettled }) => {
        if (view.reads?.accounts === READ_OK) { facts.roster = null; rosterEra += 1; }
        const own = view.reads?.accounts !== READ_OK && facts.roster;
        facts.accounts = own ? { read: facetReadState(facts.roster, 'accounts'), snapshot: facts.roster, rows: accountRows(facts.roster), kind: 'refresh' }
            : { read: view.reads?.accounts, snapshot: view.snapshot, rows: accountRows(view.snapshot),
                kind: view.everSettled ? refreshActionKind(view.snapshot) : 'refresh' };
    };
    const READS = {
        settings: async () => ctx.readSettings?.({ join: true, acceptedOnly: true }),
        tools: () => refreshStatus({ join: true }),
        skills: (signal) => readSkills({ signal }),
        places: (signal) => fetchJson('/api/places', { cache: 'no-store', signal }),
        // The update status is the version row's and the Updates page's too (update_status.js shareStatusRead): the home's
        // own answer is ordered like theirs (heldStatusOutranks; a save of the channel counts as a reading), and one the
        // server could not read leaves the check the home knew (overUnreadStatus), except a checkout refusal. A failed transport is no
        // reading: it leaves what the home holds and outranks no answer asked before it ("Not checked" where none stood).
        update: async (signal) => {
            const ticket = updateReadTicket();
            const status = await apiClient.updateStatus({ signal }).catch(() => null);
            if (!status || signal?.aborted || heldStatusOutranks(facts.update, updateTicket, status, ticket)) return facts.update;
            updateTicket = ticket;
            shareStatusRead(status, ticket, 'home');
            return overUnreadStatus(facts.update, status);
        },
        storage: (signal) => fetchJson('/api/storage', { cache: 'no-store', signal }),
        autostart: (signal) => readAutostart({ signal }),
        // The roster and the windows the engine last observed, as Costs reads them: it starts and refreshes nothing.
        // It ends within the status reads' lifetime, so a request that never answers frees the next roster read.
        roster: async (signal) => {
            if (storeRead()) return null;
            const era = rosterEra;
            const answer = await withinRequestLifetime((transport) => fetchJson('/api/claudexor/status?view=quota',
                { cache: 'no-store', signal: transport }), { signal, lifetimeMs: STATUS_READ_LIFETIME_MS });
            return era === rosterEra ? answer : null;
        },
        // The app's state snapshot, through the page's one sequencer: a read in flight is waited for, not doubled, and
        // its order keeps an older body from replacing a newer one.
        state: async () => {
            const snapshots = ctx.stateSnapshots;
            const request = await snapshots?.gate?.(false);
            if (request) await readStateSnapshot(snapshots, request);
            return snapshots?.latest?.();
        },
    };
    // Answers that land together paint once: a source's read and the shared tool status ask for the next frame's paint,
    // one for all that land before it. What the owner does, the socket, the page's state body and a page module paint
    // at once, and `refresh()` paints what its reads left as they settle, so whoever waits for it sees them; put away,
    // the list paints nothing it was asked for before.
    let frame = null;  // the paint asked for the next frame, while one is
    const paintSoon = () => {
        if (frame) return;
        const mine = frame = {};
        const run = () => { if (frame === mine) { frame = null; paint(); } };
        if (globalThis.requestAnimationFrame) requestAnimationFrame(run); else queueMicrotask(run);
    };
    const flushPaint = () => { if (frame) { frame = null; paint(); } };
    // A failed refresh retires Access and Restart, but not the model held by the shared reader.
    const adoptSettings = (data) => {
        facts.settings = data;
        if (!hidden) paintSoon();
    };
    const offSettings = onSettingsRead(adoptSettings, () => adoptSettings(null));
    // One read of a source at a time: asked again while it runs, it runs once more after it. Its answer is painted
    // unless its own request was dropped (the list left the screen, or is gone).
    function read(name) {
        // The shared MCP reader publishes the current answer, including failure, in request order to both sections.
        if (name === 'tools') return READS.tools();
        // The shared reader publishes both the accepted answer and the latest failure, whoever requested it.
        if (name === 'settings') return READS.settings().catch(() => {});
        // Skills, Browse, Sources and the page with their rows read the installed skills themselves: beside them the list
        // hears that one answer (onSkillsRead below).
        if (name === 'skills' && beside.split('/')[0] === 'extensions') return null;
        const flight = flights.get(name);
        if (flight) { flight.again = true; return flight.done; }
        const mine = { controller: new AbortController(), again: false };
        flights.set(name, mine);
        mine.done = (async () => {
            let fact;
            try { fact = (await READS[name](mine.controller.signal)) ?? null; } catch { fact = null; }
            if (flights.get(name) === mine) flights.delete(name);
            if (mine.controller.signal.aborted) return;
            // The startup entry was taken as the host answered (onAutostartRead below): by now a newer answer may stand.
            if (name !== 'autostart') facts[name] = fact;
            if (name === 'roster') readAccounts();
            paintSoon();
            if (mine.again) await read(name);
        })();
        return mine.done;
    }
    const readDevice = () => {
        facts.device = { theme: globalThis.window?.ouroTheme?.choice, notify: readNotifyPrefs(globalThis.localStorage), dictation: chosenDictation() };
    };
    // The list on screen reads `names` (every source when it comes on screen, a visit of its own) and repaints what the
    // window knows.
    function refresh(names) {
        if (!names) mends = new Map();
        hidden = false;
        readDevice();
        facts.state = ctx.stateSnapshots?.latest?.() || facts.state;
        facts.tools = mcpStatusSeen();  // the shared read may have settled while this list was put away
        facts.modelSources = heldModelSources();
        if (facts.settings === undefined && settingsReadSnapshot()) facts.settings = settingsReadSnapshot();
        readAccounts();
        paint();
        return Promise.all((names || Object.keys(READS)).map(read)).finally(flushPaint);
    }
    // Off screen: home-owned reads release their connections; the shared MCP read can still serve the other section.
    function hide() {
        hidden = true;
        mends = new Map();
        frame = null;
        flights.forEach((flight) => flight.controller.abort());
        flights.clear();
    }
    // A page left, a save, a change the shell announces: while the list is on screen, the sources they concern.
    const renew = (names) => { if (!hidden && root.getClientRects?.().length) void refresh([...new Set(names)]); };
    const rowAt = (where) => HOME_ROWS.find((row) => row.to === settingsRoot(where));

    async function runNeed(row) {
        if (row.mend) {
            const visit = mends;  // an answer that comes after the list was left is no news of its next visit
            const seen = () => { const now = mcpStatusSeen(); return seenOf(now?.server_list_token, now?.servers?.find((server) => String(server.id) === row.id), now); };
            await reconnect(row.id, row.mend, { mends: visit, seen, paint: () => { if (mends === visit) paint(); },
                ask: () => askForTools(row.id, { list: facts.tools?.server_list_token, read: () => statusNow() }) });
            return;
        }
        busy = `${row.kind}:${row.id}`;
        paintCard();
        try {
            if (row.run === 'restart') await confirmAndSendRestart({ openConfirmDialog: ask, ws: ctx.ws });
            else if (row.start) modules?.startHeldModule?.(row.start.key, row.start.revision);  // its facts repaint the home
            else if (row.run) await read(row.run);
        } finally {
            busy = '';
            paint();
        }
    }

    const onClick = (event) => {
        // The card takes its own presses (it may stand outside the home); the home's handler leaves them to it.
        if (event.currentTarget === root && cardEl?.contains?.(event.target)) return;
        const hit = (selector) => event.target.closest?.(selector);
        if (hit('[data-being-count], [data-needs-more]')) {
            const all = needsEl.dataset.all !== '1';
            if (all) needsEl.dataset.all = '1'; else delete needsEl.dataset.all;
            countEl.setAttribute('aria-expanded', String(all));
            return;
        }
        const need = hit('[data-need-action]')?.closest('[data-needs]');
        if (need) {
            const row = needs.find((each) => each.kind === need.dataset.needs && each.id === need.dataset.needId);
            if (row?.open) open(row.open, { opener: hit('[data-need-action]') });
            else if (row?.skill) openSkillsFor({ skill: row.skill });
            else if (row) void runNeed(row);
            return;
        }
        // Words the shell searched for an address no page has (`search`) served their purpose with the first press on
        // their results: the field is emptied, so a later return shows the home. Words the owner typed stay.
        const spend = () => {
            if (!handed || searchEl.value !== handed) return;
            const held = listEl.contains(root.ownerDocument?.activeElement);  // beside the page it opened, the pressed row keeps the focus
            searchEl.value = handed = '';
            paintList();
            if (held) listEl.querySelector('[aria-current="page"]')?.focus?.({ preventScroll: true });
        };
        if (hit('[data-settings-ask]')) { void askOuroboros(shownQuery, { showPage: ctx.showPage, uncovered: ctx.uncovered }); spend(); return; }
        const row = hit('[data-settings-open]');
        if (!row || !root.contains(row)) return;
        // By its id: a result outlives the language whose words found it.
        const found = row.dataset.settingsResult ? searchEntries().find((entry) => entry.id === row.dataset.settingsResult) : null;
        open(row.dataset.settingsOpen, { row: found?.row || '', opener: row });
        spend();
    };
    const onType = () => { handed = ''; paintList(); };
    // A setting saved while the home is on screen may start or end a wait for a restart: the document is read again,
    // with the other sources of its page's row (an entry's write names its row, not its page).
    const onSaved = (event) => {
        const { page, row } = event.detail || {};
        // A new update channel: nothing the left one said stands here either (afterChannelSave), and no read asked before it.
        if (channelRowSaved(event.detail)) { facts.update &&= afterChannelSave(facts.update); updateTicket = updateReadTicket(); }
        renew(['settings', ...(rowAt(page ?? [...ROWS, ...HAND_WRITTEN].find((each) => each.id === row)?.page)?.reads || [])]);
    };
    // A model comparison can invalidate the displayed choice without a saved-event or a fresh document.
    const onModelDraft = () => { if (!hidden) paintSoon(); };
    // Where the owner is in Settings. A door leaves Settings before its destination is shown, so its source is not
    // read from here; the destination owns its own read.
    let at = '';
    const onWhere = (event) => {
        const where = settingsRoot(event.detail?.path);
        const left = where === at ? null : rowAt(at);
        at = where;
        if (left) renew(left.reads);
    };
    const onPlaces = () => renew(['places']);
    // Another surface's whole read of the update status speaks here as the home's own would (heldStatusOutranks).
    const onUpdateRead = ({ detail = {} }) => {
        if (detail.source === 'home' || heldStatusOutranks(facts.update, updateTicket, detail.status, detail.ticket)) return;
        facts.update = detail.status;
        updateTicket = detail.ticket;
        if (!hidden) paint();
    };
    const onTools = (event) => {
        if (hidden || !root.getClientRects?.().length) return;
        facts.tools = event.detail;
        paintSoon();
    };
    // A choice of this device made on a page beside the list (the theme's strip, a notification switch) is the list's
    // answer at once. Their own modules store it from the document's handlers (theme.js, notifications.js); the window
    // hears the same press after the document, so the choice is stored by then.
    const DEVICE_CONTROLS = '[data-theme-control], [data-notify-pref]';
    const onDevice = (event) => {
        if (!event.target?.closest?.(DEVICE_CONTROLS)) return;
        readDevice();
        paintRows();
    };
    const offStore = store.subscribe((view) => { readAccounts(view); paintCard(); paintRows(); }, { visible: () => false });
    // A page module that stops, is held or is started again, while the home or the card is on screen or not.
    const offModules = modules?.onFactsChange?.(() => { facts.pageModules = modules.pageModuleFacts(); paint(); });
    // A page both lists show came on screen here, left, or said something new for its row.
    const offLive = LIVE_PAGES.map((name) => watchLivePage(name, null, { shown: paintRows, hidden: paintRows, said: paintRows }));
    const offCatalog = watchModelCatalog((catalog) => {
        facts.modelSources = Array.isArray(catalog?.model_sources) ? catalog.model_sources : [];
        if (!hidden) paintMarks();
    });
    // A skill's lifecycle and an update's status, as the shell hears them. The socket's state is the card's first word:
    // its open and close repaint the card, reading nothing (a reconnect's read is settings.js's); the close and a
    // reconnect (on the page's own socket, which never hears a room's `resumed` return) forget the readiness the bodies
    // stated; each change of the page's newest state body, whoever read it, repaints it again.
    const forget = () => { hostStart.forget(); paintCard({ read: false }); };
    // The host's answers about its startup entry (settings_autostart.js) and the page's speech engines are followed as
    // they change, whoever asked: the row beside a page says what that page has just learned.
    const offs = [getContributions().onLifecycle(() => renew(['skills'])),
        onSkillsRead((data) => { facts.skills = data; if (!hidden) paintSoon(); }), onExtensions(() => { if (!hidden) paintSoon(); }),
        onAutostartRead((snapshot) => { facts.autostart = snapshot; if (!hidden) paintSoon(); }),
        getSpeech().onChange(() => { if (!hidden) { readDevice(); paintSoon(); } }),
        ...['update_status_ready', 'update_progress_changed'].map((type) => ctx.ws?.on?.(type, () => renew(['update']))),
        ctx.ws?.on?.('open', (event) => (event?.previouslyConnected ? forget() : paintCard())),
        ctx.ws?.on?.('close', forget),
        ctx.stateSnapshots?.watch?.(() => paintCard())];
    root.addEventListener('click', onClick);
    cardEl?.addEventListener('click', onClick);
    searchEl.addEventListener('input', onType);
    globalThis.window?.addEventListener?.('ouro:settings-updated', onSaved);
    globalThis.window?.addEventListener?.('ouro:model-draft-changed', onModelDraft);
    globalThis.window?.addEventListener?.(PLACES_CHANGED_EVENT, onPlaces);
    globalThis.window?.addEventListener?.('ouro:update-status-read', onUpdateRead);
    globalThis.window?.addEventListener?.('ouro:mcp-status-updated', onTools);
    globalThis.window?.addEventListener?.('ouro:settings-page-shown', onWhere);
    const DEVICE_EVENTS = ['click', 'keydown', 'change'];
    DEVICE_EVENTS.forEach((type) => globalThis.window?.addEventListener?.(type, onDevice));
    // Another dictionary says again what the home composed (the card, each row, over an open search the line that holds its
    // words) from the facts and the pages' answers it has: no read is made for it, and what was typed stays.
    const onLanguage = () => {
        paintCard({ read: false });
        paintRows();
        const line = listEl.querySelector('[data-i18n-fmt="settings.ask"]');
        if (line) writeTextInPlace(line, askWords(shownQuery));
    };
    globalThis.window?.addEventListener?.('ouro:language-changed', onLanguage);
    paint();
    return {
        // The row of the page that is open: of the open levels (top first), the first whose page the list has a row for.
        mark(paths) {
            const heads = [paths].flat().map(settingsRoot);
            beside = String([paths].flat()[0] || '');
            current = heads.find((head) => HOME_ROWS.some((row) => row.to === head)) ?? heads[0] ?? '';
            paintRows();
        },
        search(words) {
            searchEl.value = handed = String(words || '');
            paintList();
            searchEl.parentElement?.scrollIntoView?.({ block: 'start' });
        },
        refresh,
        hide,
        // The page's newest state snapshot (app.js applies every one; the sequencer's `latest()` then holds it): the
        // card's readiness reads it at once, and on screen the card's start says what runs now and the rows of the
        // state (Consciousness, Evolution, Costs) what it says, with no read of their own.
        stateApplied(data) {
            facts.state = data;
            if (data) hostStart.read(data);
            if (hidden) return;
            paintCard({ read: false });
            paintRows();
        },
        dispose() {
            hide();
            offStore();
            offSettings();
            offModules?.();
            offLive.forEach((off) => off());
            offCatalog();
            offs.forEach((off) => off?.());
            root.removeEventListener('click', onClick);
            cardEl?.removeEventListener('click', onClick);
            searchEl.removeEventListener('input', onType);
            globalThis.window?.removeEventListener?.('ouro:settings-updated', onSaved);
            globalThis.window?.removeEventListener?.('ouro:model-draft-changed', onModelDraft);
            globalThis.window?.removeEventListener?.(PLACES_CHANGED_EVENT, onPlaces);
            globalThis.window?.removeEventListener?.('ouro:update-status-read', onUpdateRead);
            globalThis.window?.removeEventListener?.('ouro:mcp-status-updated', onTools);
            globalThis.window?.removeEventListener?.('ouro:settings-page-shown', onWhere);
            DEVICE_EVENTS.forEach((type) => globalThis.window?.removeEventListener?.(type, onDevice));
            globalThis.window?.removeEventListener?.('ouro:language-changed', onLanguage);
        },
    };
}
