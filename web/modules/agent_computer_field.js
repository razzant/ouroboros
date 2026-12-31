/** An agent's own Engine in Settings › Agents (docs/DESIGN.md "Claudexor engines"), under Source for a row an engine
 * moves (an agent session or a subscription model; a model paid by key has none): its select while an engine is saved
 * or the agent still names one, so a vanished one can be taken away, with the one order sentence under it (`computers`: computers.computersFromSettings of the document Settings adopted;
 * Setup reads none, so it offers none). The choice is drafted beside the agent's row (`_uiComputer`, never in the row).
 * Its Save writes the roster and, when edited, OUROBOROS_SUBAGENT_COMPUTERS in one owner settings transaction. A
 * PR-era row's `route.engine`/`route.workspace` are read and never written back: the server moves that computer
 * beside the roster. */
import { APP_SETTINGS_ORIGIN } from './api_client.js';
import { AGENT_COMPUTERS_KEY, LOCAL, ORDER_SENTENCE, THIS_COMPUTER, agentComputerOptions, computerLabel, computersFromSettings, isLocal, readRemoteEngines, withAgentComputer } from './computers.js';
import { saveCheckerSettings } from './consciousness_api.js';
import { sourcePresentation } from './harness_presentation.js';
import { fmt, tx } from './i18n.js';
import {
    FAST_RESET_NOTE, ROUTE_KIND_AGENT_SESSION, apiProviderLabel, engineModelSources, processingDetailsHtml,
    remoteCatalogItems, routeModelFields, routeSupportsAccount,
    sameEngineAs, selectHtml, serializeRouteSpec, sourceCeiling, subagentEngineKey,
} from './route_editor_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

/** The field's `computers` from the settings document Settings adopted (Setup passes none). */
export const fieldComputers = (settings) => computersFromSettings(settings);

// A PR-era row's own `route.engine` still places it while the key names nothing (remote_placement.place_delegated).
const saved = (row, computers) => String(computers?.agents?.[row.subagent_id] || row.route?.engine || '');
const drafted = (row, computers) => row._uiComputer ?? saved(row, computers);

// A review seat stops at the agent's own choice (remote_placement.seat_route). Explicit local always wins.
function selectedEngine(row, computers, review = false) {
    const name = drafted(row, computers) || (review ? '' : computers?.new_sessions) || '';
    return isLocal(name) ? '' : name;
}

// A carried PR-era session pin belongs to its original engine; the current editor's pin belongs to This Computer.
function accountOn(row, engine) {
    const pinEngine = row.route?.kind === ROUTE_KIND_AGENT_SESSION ? String(row.route.engine || '') : '';
    return pinEngine === engine ? String(row.route?.credential_profile_id || '').trim() : '';
}

/** The row as one role places it, for comparing and showing only: the Engine and account a new assignment of that role asks
 *  for. It names that Engine outright, so whatever reads where the row goes (`awayEngine`) finds this role's place. */
export function comparisonRow(row, computers, { review = false } = {}) {
    if (!row?.route) return row;
    const fields = routeModelFields(row.route);
    if (!routeSupportsAccount(row.route, fields)) return { ...row, route: serializeRouteSpec(row.route) };
    if (fields.remote) return row;
    const engine = selectedEngine(row, computers, review);
    return { ...row, _uiComputer: engine || LOCAL, route: { ...row.route, engine, workspace: '', credential_profile_id: accountOn(row, engine) } };
}

export const agentEngineKey = (row, inherited, computers, options) =>
    subagentEngineKey(comparisonRow(row, computers, options), inherited);

export function sameAgentEngineAs(rows, index, inherited, computers, { review = false, accept } = {}) {
    return sameEngineAs(rows.map((row) => comparisonRow(row, computers, { review })), index, inherited, accept);
}

/** An agent's Engine and Account are offered on exactly the routes that can save a pin. */
export const agentShowsEngine = routeSupportsAccount;

/** Where a review seat runs: `{ engine, pin }` ('' is this computer or Auto), null for a key or the local model. */
export function reviewSeat(row, computers) {
    const fields = routeModelFields(row?.route || {});
    if (!agentShowsEngine(row?.route, fields)) return null;
    const { engine, credential_profile_id: pin } = comparisonRow(row, computers, { review: true }).route;
    return { engine: fields.remote ? fields.engine : String(engine || ''), pin: String(pin || '') };
}

/** The field, wrapped by the card's own `field(label, control)`; '' while no engine is saved and the agent names none. */
export function computerFieldHtml(row, computers, ordinal, field) {
    if (!computers || !(computers.engines?.length || saved(row, computers))) return '';
    return field('Engine', selectHtml(`data-subagent-field="computer" aria-label="Engine for Subagent ${ordinal}"`,
        [{ label: '', options: agentComputerOptions(computers, drafted(row, computers)) }], drafted(row, computers)))
        + `<span class="ui-field-help" data-subagent-computer-note>${escapeHtml(ORDER_SENTENCE)}</span>`;
}

/** A PR-era row's own `route.engine`, kept on the row Settings reads (`canonical`: a save drops it again and the
 *  server moves it beside the roster), so its Engine and Account say where it runs. */
export function keepLegacyEngine(raw, canonical) {
    const engine = typeof raw?.route?.engine === 'string' ? raw.route.engine.trim() : '';
    if (engine) canonical.route.engine = engine;
    return canonical;
}

/** A copy of `row`: a PR-era pin is the account of the engine the row named; the copy names none, so it takes none. */
export function withoutLegacyPin(row, copy) {
    if (row.route?.engine) delete copy.route.credential_profile_id;
    return copy;
}

/** A change drafts the choice on the row and hands it on (`changed`: the form marks itself dirty and draws Model and
 *  Account again for that engine). */
export function bindComputerField(rowElement, row, changed, computers) {
    rowElement.querySelector('[data-subagent-field="computer"]')?.addEventListener('change', (event) => {
        const choice = String(event.target.value || '');
        if (choice === saved(row, computers)) delete row._uiComputer;
        else row._uiComputer = choice;
        // A PR-era pin is the account of the engine its row named (`route.engine`): it never follows the agent to
        // another engine, This Mac's included, so there the Account starts automatic (remote_placement.carry_legacy_computers).
        if (row.route?.engine && choice !== row.route.engine) delete row.route.credential_profile_id;
        changed();
    });
}

/** The engine other than This Mac a start of this row with no request takes, '' for This Mac or where nothing is read
 *  (Setup): the drafted Engine, else Settings' default (remote_placement.runs_on). Its models and accounts are that
 *  engine's, so the form offers none of This Mac's. */
export function awayEngine(row, computers) {
    return computers ? selectedEngine(row, computers) : '';
}

/** The role of the row that runs on This Mac, null for none: its work (no `awayEngine`) with the row's account, else,
 *  marked Reviewer, its review seat with that seat's account (`reviewSeat`: it stops at the agent's own choice, so a
 *  helper sent to Settings' default engine says nothing of it); `split` then says its other work runs elsewhere. */
export function localSeat(row, computers) {
    if (!awayEngine(row, computers)) return { pin: String(row?.route?.credential_profile_id || ''), split: false };
    const seat = row?.review_eligible === true ? reviewSeat(row, computers) : null;
    return seat && !seat.engine ? { pin: seat.pin, split: true } : null;
}

/** Account on that engine, as a start there asks it (remote_placement.onto_engine): its automatic account, or the pin a
 *  PR-era row saved beside that same engine (`pin_engine`, remote_placement.with_computers), which rides there until the
 *  roster is saved again. Any other pin is an account of This Mac's engine: it stays saved for This Mac, said so. */
export function awayAccountHtml(row, computers, ordinal, field) {
    const engine = awayEngine(row, computers), where = computerLabel(engine, computers);
    const pin = String(row.route?.credential_profile_id || '');
    const rides = Boolean(accountOn(row, engine));
    const say = (template) => fmt(template, { account: pin, engine: where });  // names are values: never asked of the translator
    const note = !pin ? '' : rides ? say('{account} is the account {engine} was given with this agent before; a session there asks it until Agents are saved again, then its automatic account.')
        : say(`{account} stays chosen for ${THIS_COMPUTER}; on {engine} a session takes its automatic account.`);
    return field('Account', selectHtml(`data-subagent-account-away aria-label="Account for Subagent ${ordinal}" disabled`,
        [{ label: '', options: [{ value: '', label: say(rides ? '{account} on {engine}' : 'automatic on {engine}') }] }], ''))
        + (note ? `<span class="ui-field-help" data-subagent-account-note>${escapeHtml(note)}</span>` : '');
}

/** What the saved engines serve, read for an agent's page as Settings › Models reads it (`computers.readRemoteEngines`),
 *  once per Settings read with an engine saved; only the newest answer lands (`state.remoteEngines`, then `adopted`: a
 *  discovery paint, which patches offered models and the note, never a draft). With no engine saved nothing is asked. */
export function readFieldEngines(state, settings, adopted, read = readRemoteEngines) {
    const mine = state.engineReads = (state.engineReads || 0) + 1;
    if (!state.computers?.engines?.length) { state.remoteEngines = []; return; }
    void read({ settings }).then((list) => { if (mine === state.engineReads) { state.remoteEngines = list; adopted(); } });
}

/** The Model field of a row away from This Mac, from what its engine published (`remoteEngines`, undefined until read):
 *  a subscription row is offered that engine's models of its own source, valued in the row's own spelling
 *  (`claudexor::<source>=<model>`, which a start places there, remote_placement.on_engine); a session row none, since an
 *  engine's catalog names its programs (`harnesses`) and lists no session models. `noteHtml` says what is known, so a
 *  named model stays the owner's choice whatever the read. */
export function awayModels(row, computers, remoteEngines, { session = false, source = '', harness = '', label = '' } = {}) {
    const engine = awayEngine(row, computers), where = computerLabel(engine, computers);
    const entry = (remoteEngines || []).find((item) => item?.name === engine);
    const sources = engineModelSources(entry), descriptor = session ? null : sources?.find((item) => item?.id === source);
    if (descriptor) label = descriptor.label || source;
    const items = descriptor ? remoteCatalogItems([entry], { source })
        .map((item) => ({ ...item, value: `claudexor::${source}=${item.id}` })) : [];
    const named = 'the named model is sent there as written';
    const template = !remoteEngines ? `What {engine} serves is not read yet; ${named}.`
        : !entry ? '{engine} lists nothing: it is not trusted, switched off or no longer saved.'
        : entry.state !== 'connected' ? `{engine} could not be read ({state}); ${named}.`
        : session ? ((entry.harnesses || []).includes(harness) ? `{engine} runs {program} and lists no models for its sessions; ${named}.`
            : '{engine} does not list {program} among its programs.')
        : !sources ? `{engine}'s model sources have not been checked; ${named}.`
        : !descriptor ? '{engine} does not serve {program}.' : items.length ? '' : `{engine} lists no {program} models; ${named}.`;
    const note = template && fmt(template, { engine: where, program: label, state: entry?.state });
    return { items, sources, descriptor, noteHtml: `<span class="ui-field-help" data-subagent-model-note${note ? '' : ' hidden'}>${escapeHtml(note)}</span>` };
}

/** A late engine read patches the Model field's note where the form already stands (its fields and caret stay). */
export function patchModelNote(current, desired) {
    for (const selector of ['[data-subagent-model-note]', '[data-processing-summary]', '[data-agent-processing-note]']) {
        const [now, next] = [current, desired].map((node) => node?.querySelector?.(selector));
        if (!now || !next) continue;
        if (now.textContent !== next.textContent) now.textContent = next.textContent;
        now.hidden = next.hasAttribute('hidden');
    }
    // A fresh Settings read can change just the Fast status on an otherwise identical roster.
    const field = '[data-subagent-field="processing_preference"]';
    const select = current?.querySelector?.(field), next = desired?.querySelector?.(field);
    if (select && next && select.value !== next.value) select.value = next.value;
}

// An agent chooses Fast on its own seat (remote_placement.agent_payment_route). A task's request or
// Settings' default for new sessions can send it elsewhere. Neither moves that choice.
function payer(row, computers) {
    const fields = routeModelFields(row.route);
    if (fields.local) return { source: 'local' };
    const seat = reviewSeat(row, computers);
    if (!seat) return { source: `api:${fields.provider}`, api: fields.provider };
    const program = fields.source || fields.harness;
    return { source: `subscription:${seat.engine}:${program}`, program, engine: seat.engine };
}

/** Only the read that drew the form can vouch for a pick. A fresh read can disprove it, never renew it. */
export function agentFastRead({ _meta: meta } = {}) {
    const revisions = new Map((Array.isArray(meta?.connections) ? meta.connections : [])
        .filter((item) => typeof item?.revision === 'string' && item.revision).map(({ id, revision }) => [id, revision]));
    return {
        roster: meta?.tokens?.OUROBOROS_SUBAGENTS, computers: meta?.tokens?.[AGENT_COMPUTERS_KEY],
        statuses: meta?.available_subagents?.fast || {}, revision: (api) => revisions.get(api),
        versions: meta?.available_subagents?.processing_revisions, bindings: meta?.fast_bind_ids?.agents,
    };
}

export function pickAgentProcessing(row, value, state) {
    // A change back to the saved value is still a selection. Only the form's own Save consumes it.
    const id = row.subagent_id, { roster, computers, revision, versions } = state.fastRead;
    const pick = { id, roster, version: versions ? versions[id] : null };
    if (value === 'fast') {
        const { source, api } = payer(row, state.computers);
        row._uiFastPick = { ...pick, source, api, computers, revision: api && revision(api),
            previous: row._uiFastPick ? row._uiFastPick.previous : row.processing_preference };
    } else {
        row._uiOrdinaryPick = pick;
        delete row._uiFastPick;
    }
    if (value) row.processing_preference = value;
    else delete row.processing_preference;
}

/** Leaving an unsaved pick puts the earlier choice back. A saved Fast stays in the logical row even
 *  while inactive, so returning to its original connection can reactivate it after a save too. */
export function moveAgentProcessing(row, state) {
    const pick = row._uiFastPick;
    if (!pick) return;
    const away = pick.source !== payer(row, state.computers).source;
    const live = away && !row._uiOrdinaryPick && state.loadedItems.find(item => item.subagent_id === row.subagent_id);
    const previous = live ? live.processing_preference : pick.previous;
    row._uiFastPick = { ...pick, away };
    if (away && !previous) delete row.processing_preference;
    else row.processing_preference = away ? previous : 'fast';
}

function agentFastPick(row) {
    const pick = row._uiFastPick;
    return pick && !pick.away ? pick : null;
}

export function agentTierEdit(row) {
    const fast = agentFastPick(row), ordinary = row._uiOrdinaryPick;
    return { fast, ordinary: !fast && Boolean(ordinary), settle(held) {
        if (fast && held?._uiFastPick === fast) delete held._uiFastPick;
        if (ordinary && held?._uiOrdinaryPick === ordinary) delete held._uiOrdinaryPick;
    } };
}

// Keep a drafted Engine for a return to the subscription, but never write it from a key's form.
const computerEdit = (row) => agentShowsEngine(row.route) ? row._uiComputer : undefined;

function matches(pick, read, row, computers) {
    if (pick.id !== row.subagent_id) return false;
    // Only Fast names a payer. For an ordinary choice other rows may change. An untouched
    // legacy row has no revision yet, while an older server has no revision map at all.
    if (!pick.source) return read.versions ? pick.version === read.versions[pick.id]
        : pick.version === null && pick.roster && pick.roster === read.roster;
    return !pick.stale && !pick.lost && pick.source === payer(row, computers).source
        && pick.roster && pick.roster === read.roster
        && (computerEdit(row) === undefined || (pick.computers && pick.computers === read.computers))
        && (!pick.api || (pick.revision && pick.revision === read.revision(pick.api)));
}

// A different roster token alone could be another agent's edit. Confirm the current
// selection, never authorship of a lost POST, and only once the temporary binding is gone.
export function agentFastObserved(pick, savedRow, { fastRead: read, computers }) {
    const { id, api, lost } = pick, version = read.versions?.[id], bindings = read.bindings;
    return read.roster && read.roster !== pick.roster && pick.version !== null
        && typeof version === 'string' && version && version !== pick.version
        && read.statuses[id] === 'active' && bindings && typeof bindings === 'object' && !Array.isArray(bindings)
        && !Object.hasOwn(bindings, id) && payer(savedRow, computers).source === pick.source
        && (lost.computer === undefined || saved(savedRow, computers) === lost.computer)
        && (!api || read.revision(api) === pick.revision);
}

export function agentFastStatus(row, state) {
    if (row?.processing_preference !== 'fast' || !state.fastRead) return '';
    const pick = agentFastPick(row);
    if (pick?.lost) return 'unconfirmed';
    if (pick) return matches(pick, state.fastRead, row, state.computers) ? 'pending' : 'stale';
    const status = state.fastRead.statuses[row.subagent_id];
    if (status !== 'active' && status !== 'held') return 'unbound';
    const original = state.loadedItems.find(entry => entry.subagent_id === row.subagent_id);
    if (!original || payer(original, state.computers).source === payer(row, state.computers).source) return status;
    // The server discloses no earlier source for a held choice. It may be returning there.
    return status === 'active' ? 'held' : 'saved';
}

/** Only a known inactive choice falls back. For a possible return ('saved') or a stale
 *  draft, the ordinary catalog rate could also be wrong. Suppress it until the next read. */
export function agentRateRow(row, state) {
    return ['held', 'unbound'].includes(agentFastStatus(row, state)) ? { ...row, processing_preference: '' } : row;
}

function agentFastLabel(status) {
    if (status === 'unconfirmed') return 'Fast · not confirmed';
    if (status === 'pending') return 'Fast · on save';
    if (status === 'saved') return 'Fast · saved';
    return status && status !== 'active' ? 'Fast · inactive' : '';
}

function processingNote(row, state, source, status) {
    const { api, program, engine } = payer(row, state.computers);
    const target = api ? apiProviderLabel(api, state.providerProfiles, state.connections)
        : program ? fmt('{program} on {computer}', { program: sourcePresentation(program, source ? [source] : []).label,
            computer: computerLabel(engine, state.computers) }) : tx('the local model');
    const note = (template) => fmt(template, { target });
    if (status === 'unconfirmed') return note('Could not confirm Fast on {target}. Save checks again. To replace this choice, select another tier first.');
    if (sourceCeiling(source)?.length === 0) return note('{target} offers Standard only.');
    if (status === 'stale') {
        if (!state.fastRead.roster) return tx('Reload the page before choosing Fast.');
        if (api && !state.fastRead.revision(api)) return note('Reload Settings to check {target} before choosing Fast.');
        return note('Settings changed. Check {target} and choose Fast again.');
    }
    if (status === 'pending') return note('Save to request Fast only on {target}.');
    if (status === 'saved') return note('Fast stays on its original connection. Choose Fast again to use it on {target}.');
    if (status === 'unbound') return note('Fast has no confirmed connection. Choose Fast again to use it on {target}.');
    if (status === 'held') return note('Fast was saved for a different connection. Choose Fast again to use it on {target}.');
    return !status && row._uiFastPick ? fmt('{reset} Choose Fast to use it on {target}.', { reset: { own: FAST_RESET_NOTE }, target })
        : note('Fast applies only to {target}.');
}

/** Only Settings reads the payer and offers Processing. */
export function agentProcessingHtml(row, state, ordinal, source) {
    if (!state.fastRead) return '';
    const id = 'actor-' + (row._uiKey || row.subagent_id);
    const attrs = `data-subagent-field="processing_preference" aria-label="Processing for Subagent ${ordinal}"`;
    const status = agentFastStatus(row, state);
    const display = {
        summary: agentFastLabel(status), note: processingNote(row, state, source, status),
        withheld: status === 'saved' ? 'saved' : ['held', 'unbound', 'stale'].includes(status),
    };
    const help = ` aria-describedby="${escapeHtml(id)}-meta ${escapeHtml(id)}-processing"`;
    return processingDetailsHtml(attrs + help, row.processing_preference, state.processingPreference,
        { helper: true, source, noteId: id + '-processing', ...display });
}

export const FAST_CHANGED = new Error('The agent or its connection has changed.');

/** Snapshot the Engine and the pick at Save. Check them before writeEntry uses the fresh tokens. */
export function draftedComputerSettings(row, fast = null) {
    const { subagent_id: id, route } = row, choice = computerEdit(row), pick = fast || row._uiOrdinaryPick;
    if (choice === undefined && !pick) return null;
    const shown = { subagent_id: id, _uiComputer: choice, route: { ...route } };
    return (fresh) => {
        const computers = fieldComputers(fresh);
        if (pick && !matches(pick, agentFastRead(fresh), shown, computers)) throw FAST_CHANGED;
        return choice === undefined ? {} : { [AGENT_COMPUTERS_KEY]: withAgentComputer(computers.agents, id, choice) };
    };
}

/** The roster editor's adapter to the owner's checker transaction, including both of the shared questions. An edit can
 *  depend on values it does not write: `dependencies` names them, and that same fresh read's tokens guard them. */
export function saveAgentSettings({ body, answer, fresh, id, fast, ordinary }, dependencies = []) {
    const { if_unchanged: ifUnchanged, allow_empty_review_pool: allowEmpty, ...settings } = body;
    const tokens = fresh?._meta?.tokens || {};
    const guards = Object.fromEntries(dependencies.filter((name) => tokens[name]).map((name) => [name, tokens[name]]));
    if (fast?.revision) guards.connection = fast.revision;
    return saveCheckerSettings(settings, { allowEmptyReviewPool: allowEmpty === true, agentFast: fast ? id : '',
        agentProcessing: ordinary ? id : '',
        ifUnchanged: Object.keys(guards).length ? { ...ifUnchanged, ...guards } : ifUnchanged,
        headers: APP_SETTINGS_ORIGIN, recipientConfirmation: answer });
}
