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
import { apiRouteParts } from './harness_presentation.js';
import { fmt } from './i18n.js';
import { ROUTE_KIND_AGENT_SESSION, engineModelSources, remoteCatalogItems, routeModelFields, routeSupportsAccount, sameEngineAs, selectHtml, serializeRouteSpec, subagentEngineKey } from './route_editor_primitives.js';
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

// The saved-roster migration recognizes a named engine only on a non-local API target (remote_placement._split_target).
function legacyTargetNamesEngine(route) {
    const { remote, local } = routeModelFields(route);
    return remote && !local;
}

/** Per stored id, the pin a PR-era row of a saved roster read (a preview's `available_subagents`) was saved with: beside its
 *  `route.engine`, or on a target that names its computer. Copied values, never the editor's rows. */
export function legacyPins(roster) {
    return new Map(roster.items.filter(({ route }) => route.credential_profile_id && (route.engine || legacyTargetNamesEngine(route)))
        .map((row) => [row.subagent_id, row.route.credential_profile_id]));
}

/** The seat as Start saves it (remote_placement.carry_legacy_computers). The preview's computer map already reflects
 *  migration, so a target that names its own computer needs no recomposition of its opaque model id. The old pin
 *  (`saved`, legacyPins) leaves with its computer even when picked again; a pin picked anew stays. */
export function startSeat(row, computers, saved) {
    if (legacyTargetNamesEngine(row.route)) {
        // Start moves the engine out of the head; keep the complete source=model remainder as written.
        const { model } = apiRouteParts(row.route.target_id);
        return { engine: selectedEngine(row, computers, true), pin: '', target: `claudexor::${model}` };
    }
    const route = { ...row.route };
    if (route.credential_profile_id === saved) delete route.credential_profile_id;
    return reviewSeat({ ...row, route }, computers);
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
export function bindComputerField(rowElement, row, changed) {
    rowElement.querySelector('[data-subagent-field="computer"]')?.addEventListener('change', (event) => {
        row._uiComputer = String(event.target.value || '');
        // A PR-era pin is the account of the engine its row named (`route.engine`): it never follows the agent to
        // another engine, This Mac's included, so there the Account starts automatic (remote_placement.carry_legacy_computers).
        if (row.route?.engine && row._uiComputer !== row.route.engine) delete row.route.credential_profile_id;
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
    const [now, next] = [current, desired].map((node) => node?.querySelector?.('[data-subagent-model-note]'));
    if (now && next) { now.textContent = next.textContent; now.hidden = next.hasAttribute('hidden'); }
}

/** Snapshot the Engine field at Save, then put just that choice into the same fresh document read as the roster. */
export function draftedComputerSettings({ subagent_id: id, _uiComputer: choice }) {
    if (choice === undefined) return null;
    return (fresh) => ({ [AGENT_COMPUTERS_KEY]: withAgentComputer(fieldComputers(fresh).agents, id, choice) });
}

/** The roster editor's adapter to the owner's checker transaction, including both of the shared questions. An edit can
 *  depend on values it does not write: `dependencies` names them, and that same fresh read's tokens guard them. */
export function saveAgentSettings({ body, answer, fresh }, dependencies = []) {
    const { if_unchanged: ifUnchanged, allow_empty_review_pool: allowEmpty, ...settings } = body;
    const tokens = fresh?._meta?.tokens || {};
    const guards = Object.fromEntries(dependencies.filter((name) => tokens[name]).map((name) => [name, tokens[name]]));
    return saveCheckerSettings(settings, { allowEmptyReviewPool: allowEmpty === true,
        ifUnchanged: Object.keys(guards).length ? { ...ifUnchanged, ...guards } : ifUnchanged,
        headers: APP_SETTINGS_ORIGIN, recipientConfirmation: answer });
}
