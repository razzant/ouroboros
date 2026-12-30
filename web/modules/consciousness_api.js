// The one browser client for consciousness, places and the owner's safety choices (impl_plan
// API_CONTRACT_v1 §1-§4). Every read and owner write of these surfaces goes through here, and every
// JSON shape is read in one place: a field the server renames is one fix in this file. Readers are
// tolerant (unknown extra keys are fine; a missing field stays absent, never a guessed zero); writers
// send exactly the contract's request keys.
import { extensionRoutePath, extensionRoutePrefix, fetchJson, jsonPost, readStateJson, withinRequestLifetime } from './api_client.js';
import { AGENT_COMPUTERS_KEY, LOCAL, isLocal } from './computers.js';
import { apiRouteParts, routeEngine } from './harness_presentation.js';
import { isEnglish, tr } from './i18n.js';
import { errorWords } from './ui_primitives.js';
import { peerPlaceFacts } from './peer_links_api.js';

/** A read or write that never reached Ouroboros in owner words (errorWords); a server's answer keeps its own words. */
export const failureText = (error) => (error instanceof TypeError && error.response === undefined
    ? errorWords(error).text : error?.message || String(error));

/** Raised on window after a place or circle write the server confirmed: `{place}`, `{placeId, removed: true}`,
 *  `{circle}` or `{circleId, removed: true, detached}`. */
export const PLACES_CHANGED_EVENT = 'ouro:places-changed';

const text = (value) => (value === null || value === undefined ? '' : String(value));
// Where a place's model comes from (`PlaceModelRoute.layer`).
const MODEL_LAYERS = ['place', 'circle', 'consciousness'];
const list = (value) => (Array.isArray(value) ? value : []);
const object = (value) => (value && typeof value === 'object' && !Array.isArray(value) ? value : null);
// A day in the host's sentence is a word of the page, as the date on the card beside it is; its other values are shown as they are.
const phraseNotice = (value) => typeof value?.template === 'string' && value.template && object(value.values)
    ? { ...value, values: { ...value.values, ...(value.values.day ? { day: { own: value.values.day } } : {}) } } : null;
const count = (value) => (Number.isInteger(Number(value)) && value !== null && value !== '' ? Number(value) : null);
const amount = (value) => {
    if (value === null || value === undefined || value === '') return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
};
// `live_wake_hold.resume_additional_usd` (the allowance's room a Resume would add) and `resume_available_usd` (what the
// total budget leaves of it now): absent stays undefined (never a guessed zero), an unreadable or negative amount is
// unknown (null).
const holdAmount = (hold, key) => {
    if (!hold || !Object.hasOwn(hold, key)) return undefined;
    const value = amount(hold[key]);
    return value !== null && value >= 0 ? value : null;
};
const placeReadiness = (value) => object(value) && text(value.text)
    ? { text: text(value.text), tone: text(value.tone) || 'muted' } : null;
const placeLabels = (value) => object(value) && Object.values(value).every((label) => typeof label === 'string')
    ? { ...value } : null;

/** Status identities are credential facts; a malformed member invalidates the whole declaration. */
function statusIdentity(value) {
    const account = (entry) => object(entry) && Object.keys(entry).every((key) => ['id', 'label', 'kind'].includes(key))
        && ['id', 'label'].every((key) => typeof entry[key] === 'string' && entry[key].trim() && entry[key].length <= 200)
        && ['user', 'bot'].includes(entry.kind);
    if (!object(value) || Object.keys(value).some((key) => !['sends_as', 'reads_as'].includes(key))
        || (Object.hasOwn(value, 'sends_as') && !account(value.sends_as))
        || (Object.hasOwn(value, 'reads_as') && (!Array.isArray(value.reads_as) || !value.reads_as.every(account)))) return null;
    return value;
}

/** The connector's status payload, independent of the host's PlaceSummary. */
export function normalizePlaceStatus(raw) {
    const data = object(raw) || {};
    return { readiness: typeof data.text === 'string' ? placeReadiness(data) : null,
        identity: statusIdentity(data.identity), labels: placeLabels(data.labels) };
}

/** Preserve the host's sanitized icon spec, including the SVG discriminant. */
export function normalizeIcon(raw) {
    const icon = object(raw);
    return icon ? { ...icon } : null;
}

/** Stable key distinguishing multiple place contributions of one connector skill (`telegram-bot:owner_bot` vs `telegram-bot:place`). */
export const connectorKey = (item) => {
    const name = text(item?.connector);
    const contrib = text(item?.contributionId ?? item?.contribution_id);
    return name && contrib ? `${name}:${contrib}` : name;
};

/** The owner's own Telegram bot, the one exact pair a contribution id names: another connector may reuse the word. */
export const isOwnerBotPair = (row) => row?.connector === 'telegram-bot' && text(row.contributionId ?? row.contribution_id) === 'owner_bot';

/** Match a connector projection row to a saved PlaceSummary without collapsing legacy B (`""`/`"place"`) into A (`"owner_bot"`). */
export function connectorMatchesPlace(connector, place) {
    if (!connector || !place || connector.connector !== place.connector) return false;
    const cId = text(connector.contributionId ?? connector.contribution_id);
    const pId = text(place.contributionId ?? place.contribution_id);
    if (cId && pId) return cId === pId;
    return !isOwnerBotPair(connector) && !isOwnerBotPair(place);
}

/** One PlaceSummary (contract §2) in the browser's names. */
export function normalizePlace(raw) {
    const place = object(raw) || {};
    const connector = text(place.connector);
    return {
        id: text(place.place_id),
        connector,
        contributionId: text(place.contribution_id),
        rooms: list(place.rooms).map((room) => ({ chatId: count(room?.room_chat_id) })),
        provider: text(place.provider),
        accountId: text(place.account_id),
        conversationId: text(place.conversation_id),
        scope: text(place.scope),
        label: text(place.label),
        revision: count(place.revision),
        state: text(place.state),
        // Why it is quiet now, by its one cause, in the host's words (consciousness_view.place_quiet); null: it is not.
        quiet: object(place.quiet) && text(place.quiet.word) ? { cause: text(place.quiet.cause), word: text(place.quiet.word),
            note: text(place.quiet.note), door: text(place.quiet.door) } : null,
        destination: text(place.destination),
        icon: normalizeIcon(place.icon),
        wakes: list(place.wakes).map((item) => ({ fact: text(item?.fact), author: text(item?.author) }))
            .filter((item) => item.fact),
        wakeSuggestions: [...new Set(list(place.wake_suggestions).map(text).filter(Boolean))],
        wakeReview: ['pending', 'ambiguous'].includes(place.wake_review) ? place.wake_review : null,
        // Declared signals a save refuses until the connector is on: listed, never offered to check.
        unpublishedSignals: [...new Set(list(place.unpublished_signals).map(text).filter(Boolean))],
        notes: list(place.notes).map((note) => ({
            id: text(note?.note_id), text: text(note?.text), author: text(note?.author), at: text(note?.at),
        })).filter((note) => note.text),
        ownerAccounts: list(place.owner_accounts).map((account) => ({
            actorId: text(account?.platform_actor_id), label: text(account?.label), confirmedAt: text(account?.confirmed_at),
            accountId: text(account?.account_id),
        })).filter((account) => account.actorId),
        // Confirmed in another place of the same bot or app: they count here too, removed where they were confirmed.
        sharedOwnerAccounts: list(place.shared_owner_accounts).map((account) => ({
            actorId: text(account?.platform_actor_id), label: text(account?.label), confirmedAt: text(account?.confirmed_at),
            accountId: text(account?.account_id), placeLabel: text(account?.place_label),
        })).filter((account) => account.actorId),
        // People the place has seen, offered for «This is me» when the server lists them (not in contract v1).
        accountCandidates: list(place.account_candidates).map((account) => ({
            actorId: text(account?.platform_actor_id), label: text(account?.label || account?.display_name),
        })).filter((account) => account.actorId),
        workingFolder: text(place.working_folder),
        // Its own model (empty inherits), and what it thinks with now with the scope that chose it (`place`, `circle`
        // or `consciousness`) and whether that route is the local runtime; null from a server that does not say.
        model: text(place.model),
        modelRoute: object(place.model_route) && MODEL_LAYERS.includes(place.model_route.layer)
            ? { value: text(place.model_route.value), layer: place.model_route.layer, local: place.model_route.local === true } : null,
        readiness: placeReadiness(place.readiness),
        safetyMode: text(place.safety_mode),
        labels: placeLabels(place.labels),
        facts: Array.isArray(place.facts) ? place.facts : null,
        source: object(place.source),
        settings: text(place.settings),
        unanswered: count(place.unanswered),
        lastActivityAt: text(place.last_activity_at),
        spent24hUsd: amount(place.spent_24h_usd),
        // Its circle and who placed it there (the words are the circle's, in the list's `circles`), and its short
        // purpose line with who wrote it; absent stays null.
        circle: object(place.circle) && text(place.circle.circle_id) ? { id: text(place.circle.circle_id),
            placedBy: text(place.circle.placed_by), placedAt: text(place.circle.placed_at) } : null,
        description: object(place.description) && text(place.description.text) ? { text: text(place.description.text),
            author: text(place.description.author), at: text(place.description.at) } : null,
        // Another Ouroboros of the owner's: its two stored facts, what is in effect now and its link
        // (peer_links_api.js); none elsewhere.
        ...peerPlaceFacts(place),
    };
}

/** One CircleSummary: its name, its whole words and who wrote them, its model (empty inherits), its revision. */
export function normalizeCircle(raw) {
    const circle = object(raw) || {};
    return { id: text(circle.circle_id), name: text(circle.name), text: text(circle.text),
        textAuthor: text(circle.text_author), textAt: text(circle.text_at), model: text(circle.model),
        revision: count(circle.revision) };
}

/** An installed connector with a valid place declaration (`GET /api/places` `connectors`). */
export function normalizeConnector(raw) {
    const connector = object(raw) || {};
    const name = text(connector.connector);
    return {
        connector: name,
        contributionId: text(connector.contribution_id),
        label: text(connector.label) || name,
        icon: normalizeIcon(connector.icon),
        destination: text(connector.destination),
        connectMode: connector.connect_mode === 'exact' ? 'exact' : connector.connect_mode === 'any' ? 'any' : '',
        scope: text(connector.scope),
        wakes: [...new Set(list(connector.wakes).map((item) => text(object(item) ? item.fact : item)).filter(Boolean))],
        connected: connector.connected === true,
        readiness: placeReadiness(connector.readiness),
        labels: placeLabels(connector.labels),
        facts: Array.isArray(connector.facts) ? connector.facts : null,
        source: object(connector.source),
        settings: text(connector.settings),
    };
}

export function normalizePlacesResponse(raw) {
    const data = object(raw) || {};
    const connectors = list(data.connectors).map(normalizeConnector).filter((connector) => connector.connector);
    return {
        places: list(data.places).map(normalizePlace).filter((place) => place.id).map((place) => ({ ...place,
            serviceLabel: connectors.find((connector) => connectorMatchesPlace(connector, place))?.label || place.provider })),
        connectors,
        // Where a new place lands, true for the switch as it stands (consciousness_view.connect_note); '' when unsaid.
        connectNote: text(data.connect_note),
        // Each circle once, in the owner's order; null from a server without circles (not "no circle").
        circles: Array.isArray(data.circles) ? data.circles.map(normalizeCircle).filter((circle) => circle.id) : null,
        // Old connections the places migration could not move (absent on a server without the migration).
        migrationProblems: list(data.migration_problems).map((problem) => ({
            bindingId: text(problem?.binding_id), code: text(problem?.code), detail: text(problem?.detail),
        })).filter((problem) => problem.bindingId || problem.code || problem.detail),
    };
}

const WAKE_COST_KEYS = ['accounted_upper_bound_usd', 'accounted_upper_bound_usd_with_children',
    'cost_presentation', 'cost_accounting_status', 'cost_accounting_error', 'cost_final',
    'cost_with_children_partial', 'unknown_unmetered', 'non_final_rows', 'reserved_usd',
    'unresolved_upper_bound_usd', 'ledger_integrity_degraded', 'cost_custody'];

/** Frozen RecentWake: phases and terminality are server facts, never timestamp guesses. */
export function normalizeWake(raw) {
    const wake = object(raw) || {};
    return {
        taskId: text(wake.task_id), chatId: count(wake.chat_id), cause: text(wake.cause),
        placeLabel: text(wake.place_label), placeId: text(wake.place_id), conversation: text(wake.conversation),
        as: object(wake.as),
        startedAt: text(wake.started_at), endedAt: text(wake.ended_at), firstReplyAt: text(wake.first_reply_at),
        live: wake.live === true, phase: text(wake.phase), quiet: wake.quiet === true,
        saidOwner: typeof wake.said_owner === 'boolean' ? wake.said_owner : null,
        spokeElsewhere: wake.spoke_elsewhere === true || Boolean(text(wake.first_reply_at)),
        toolCalls: count(wake.tool_calls), rounds: count(wake.rounds),
        checks: list(wake.checks).map((check) => ({ chip: text(check?.chip), tool: text(check?.tool) }))
            .filter((check) => check.chip),
        summary: text(wake.summary), note: text(wake.note),
        cost: Object.fromEntries(WAKE_COST_KEYS.filter((key) => key in wake).map((key) => [key, wake[key]])),
    };
}

/**
 * The effective snapshot from `/api/state` or `GET /api/consciousness` (also places and recent wakes).
 * An older state answer may only have the separate bit. A clock's explicit unknown outranks that bit.
 */
export function normalizeConsciousness(raw, { enabled } = {}) {
    const top = object(raw) || {};
    const nested = object(top.bg_consciousness_state);
    const bg = nested ? { ...nested, ...top } : top;
    const position = Object.hasOwn(bg, 'enabled') ? bg.enabled : enabled;
    const legacySavedOn = position === true && ['starting', 'stopped'].includes(bg.status);
    const savedOn = position !== false && (bg.saved_enabled === true || legacySavedOn);
    const known = savedOn ? null : typeof position === 'boolean' ? position : null;
    const savedPosition = savedOn ? 'Saved switch: On' : '';
    return {
        enabled: known,
        savedOn,
        panicChoiceAvailable: known === true && bg.panic_choice_available === true,
        status: text(bg.status),
        detail: text(bg.detail),
        detailNotice: phraseNotice(bg.detail_notice),
        // The switch's position by meaning and its gloss, in the host's words (consciousness_view.position_words).
        position: legacySavedOn ? savedPosition : text(bg.position) || savedPosition,
        // The same position in a one-line row's words (a linked Ouroboros makes the whole longer); absent: the whole.
        positionShort: legacySavedOn ? savedPosition : text(bg.position_short) || (savedOn ? text(bg.position) || savedPosition : ''),
        gloss: text(bg.gloss),
        // What follows from that state, said beneath it (a held wake's allowance: what Resume does, what ends it).
        detailNote: text(bg.detail_note),
        coverage: bg.recent_wakes === undefined ? '' : text(bg.recent_wakes_coverage),
        coverageNotice: bg.recent_wakes === undefined ? null : phraseNotice(bg.recent_wakes_coverage_notice),
        level: text(bg.level),
        nextWakeAt: text(bg.next_wake_at),
        appointmentAt: text(bg.appointment_at),
        lastWakeAt: text(bg.last_wake_at),
        lastWakeOutcome: text(bg.last_wake_outcome),
        liveWakeTaskId: text(bg.live_wake_task_id),
        liveWakeHeld: bg.live_wake_held === true,
        // What holds that wake, as far as its records prove it (consciousness_hold.hold_cause; '' proves nothing), and
        // its own start as its pause record keeps it (ISO; '' when none is recorded): its block names it in this clock.
        holdCause: text(object(bg.live_wake_hold)?.cause),
        liveWakeStartedAt: text(object(bg.live_wake_hold)?.started_at),
        // When a wake the month's money stopped goes on by itself ('' while it waits for a person).
        holdReturnsOn: text(object(bg.live_wake_hold)?.returns_on),
        holdCeilingUsd: amount(object(bg.live_wake_hold)?.ceiling_usd),
        // What an explicit Resume of a wake held at its daily share may add now (an estimate until the press): a number,
        // null when the host cannot tell, undefined when it does not say. The
        // total budget is its own limit beside the allowance: what it leaves of that room now is `holdAvailableUsd`.
        holdAdditionalUsd: holdAmount(object(bg.live_wake_hold), 'resume_additional_usd'),
        holdAvailableUsd: holdAmount(object(bg.live_wake_hold), 'resume_available_usd'),
        spentUsd: amount(bg.spent_24h_usd),
        dailyUsd: amount(bg.daily_usd),
        unknownUnmetered: count(bg.unknown_unmetered) || 0,
        integrityDegraded: bg.integrity_degraded === true,
        // The 24 h window as last read: its verdict, its rows that can still settle, and when room returns if nothing more
        // is charged (a display forecast; '' when withheld).
        allowanceStatus: text(bg.allowance_status),
        allowanceOpenRows: count(bg.allowance_open_rows),
        allowanceRoomAfter: text(bg.allowance_room_after),
        // The model its next wake thinks with, read from the settings (consciousness.model_route): its own slot's or
        // Main's (`layer`), with the route's local flag; null when unknown.
        modelRoute: object(bg.model_route) && text(bg.model_route.value) && ['consciousness', 'main'].includes(bg.model_route.layer)
            ? { value: text(bg.model_route.value), layer: bg.model_route.layer, local: bg.model_route.local === true } : null,
        tasksRunning: count(bg.tasks_running),
        maxTasks: count(bg.max_tasks),
        spendByCause: list(bg.spend_by_cause).map((row) => ({
            cause: text(row?.cause), label: text(row?.label), usd: amount(row?.usd), unmeteredCalls: count(row?.unmetered_calls) || 0,
        })).filter((row) => row.cause),
        countedRoots: list(bg.counted_roots).map((row) => ({
            taskId: text(row?.task_id), title: text(row?.title), cause: text(row?.cause), causeLabel: text(row?.cause_label),
        })).filter((row) => row.taskId),
        placesBrief: list(bg.places_brief).map((row) => ({
            id: text(row?.place_id), label: text(row?.label), state: text(row?.state),
        })).filter((row) => row.id),
        recentWakes: Array.isArray(bg.recent_wakes) ? bg.recent_wakes.map(normalizeWake).slice(0, 50) : null,
    };
}

function announce(detail) {
    globalThis.window?.dispatchEvent?.(new CustomEvent(PLACES_CHANGED_EVENT, { detail }));
}

// ---- reads ---------------------------------------------------------------------------------------
export async function readConsciousness(init = {}) {
    return normalizeConsciousness(await fetchJson('/api/consciousness', { cache: 'no-store', ...init }));
}

/** How long the switch waits for its preview (request and body): a transport bound, so a stalled read never holds the
 *  switch; past it the dialog says what it would change could not be read and still offers the turn. */
export const SWITCH_PREVIEW_LIFETIME_MS = 15_000;

/** What turning the switch `to` ('on' | 'off') would change, read at the press (`GET /api/consciousness?switch=`):
 *  `{lines, places: [{id, label, state, people, atLeast}]}` in the host's words, which name places and so are said by the
 *  host in the interface's own language (`localized`); a failed, stalled or unreadable answer throws, so the switch asks
 *  without it (never as «no place»). */
export async function readSwitchPreview(to, { lifetimeMs = SWITCH_PREVIEW_LIFETIME_MS, ...init } = {}) {
    const data = await withinRequestLifetime((transport) => fetchJson(`/api/consciousness?switch=${encodeURIComponent(to)}${isEnglish() ? '' : '&localized=1'}`,
        { cache: 'no-store', ...init, signal: transport }), { signal: init.signal, lifetimeMs });
    if (!object(data) || !Array.isArray(data.lines) || !(data.places === null || Array.isArray(data.places))) {
        throw new Error('The switch preview could not be read.');
    }
    // `places: null` is the host's «could not be read»: the switch still asks, with the host's lines.
    const places = data.places === null ? null : data.places.map((row) => ({ id: text(row?.place_id), label: text(row?.label),
        state: text(row?.state), people: count(row?.people), atLeast: row?.people_capped === true })).filter((row) => row.id.trim() || row.label.trim());
    if (places && places.length < data.places.length) throw new Error('The switch preview named a place it could not read.');
    // `after_panic`: after Panic the host's lines say what turning consciousness on (or handing over remaining
    // Panic-stopped tasks in this run when consciousness is already on) means; only the desktop shell's native
    // confirmation can submit it.
    let afterPanic = null;
    if (data.after_panic !== undefined && data.after_panic !== null) {
        if (!object(data.after_panic) || !['panic', 'unknown', 'held'].includes(data.after_panic.why)
            || typeof data.after_panic.choice !== 'boolean'
            || !(data.after_panic.held === null || (Number.isSafeInteger(data.after_panic.held) && data.after_panic.held >= 0))) {
            throw new Error('The switch preview could not be read.');
        }
        const basis = typeof data.after_panic.basis === 'string' && /^[0-9a-f]{32}$/.test(data.after_panic.basis) ? data.after_panic.basis : '';
        afterPanic = { why: data.after_panic.why, choice: data.after_panic.choice, held: data.after_panic.held, basis };
    }
    return { lines: data.lines.map(text).filter(Boolean), places, afterPanic };
}

/** The status the Dashboard falls back to when the full snapshot cannot be read: `/api/state`. */
export async function readConsciousnessFromState(init = {}) {
    const data = await readStateJson(init);
    if (!object(data?.bg_consciousness_state) && typeof data?.bg_consciousness_enabled !== 'boolean') {
        throw new Error('Consciousness state unavailable');
    }
    return normalizeConsciousness(data?.bg_consciousness_state || {}, { enabled: data?.bg_consciousness_enabled });
}

/** Only the clock view confirms a turn. An older core's top-level bit could just be the saved choice. */
export function waitForConsciousnessPosition(enabled, { signal } = {}) {
    return withinRequestLifetime(async (transport) => {
        while (!transport.aborted) {
            const state = await readStateJson({ signal: transport });
            if (normalizeConsciousness(state?.bg_consciousness_state).enabled === enabled) return state;
            await new Promise((resolve) => setTimeout(resolve, 250));
        }
        throw transport.reason;
    }, { signal, lifetimeMs: 5_000 });
}

export async function readPlaces(init = {}) {
    const data = await fetchJson('/api/places', { cache: 'no-store', ...init }, { rejectOkFalse: true });
    if (!Array.isArray(data?.places) || !Array.isArray(data?.connectors)) throw new Error(tr('places.unavailable', 'Places could not be read.'));
    return normalizePlacesResponse(data);
}

/** Only the declared status route, within this connector's extension namespace; never a probe. */
export async function readPlaceConnector(connector, init = {}) {
    const prefix = extensionRoutePrefix(connector.connector);
    const url = text(connector.source?.url);
    const route = url.startsWith(prefix) ? url.slice(prefix.length) : '';
    const path = route && extensionRoutePath(connector.connector, route);
    if (!path || path !== url) throw new Error(tr('places.status.route_unavailable', 'The connector status route could not be read.'));
    const account = text(connector.accountId);
    const statusPath = account ? extensionRoutePath(connector.connector, route, new URLSearchParams({ account_id: account })) : path;
    const data = await fetchJson(statusPath, { ...init, cache: 'no-store' }, { rejectOkFalse: true });
    if (!object(data) || data.error) throw new Error(tr('places.status.unavailable', 'The connector status could not be read.'));
    if (account && Object.hasOwn(data, 'account_id') && data.account_id !== account) {
        // Only `telegram-bot` + `owner_bot` reports a typed reason when its paired bot changed or is unconfirmed; pass that
        // through so the sheet shows "Paired Telegram bot changed" instead of a generic read failure. Every other
        // connector, whatever it names its contribution, keeps the strict mismatch refusal.
        const ownerFeedOff = data.reason === 'feed_off' && data.enabled === false && data.account_id === '';
        if (!isOwnerBotPair(connector) || (data.reason !== 'account_mismatch' && data.reason !== 'identity_unconfirmed' && !ownerFeedOff)) {
            throw new Error(tr('places.status.account_mismatch', 'The connector returned a different account.'));
        }
    }
    return data;
}

/** Lazy captured-room index; missing fields are a failed read, never an empty room list. */
export async function readPlaceRooms(placeId, init = {}) {
    const value = await fetchJson(`/api/places/${encodeURIComponent(placeId)}/rooms`, { cache: 'no-store', ...init });
    if (value?.place_id !== placeId || !Array.isArray(value.rooms)
        || value.rooms.some((room) => !Number.isSafeInteger(room?.room_chat_id) || room.room_chat_id <= 0
            || typeof room.address !== 'string' || !(room.unanswered_count === null
                || (Number.isSafeInteger(room.unanswered_count) && room.unanswered_count >= 0)))) {
        throw new Error('Captured conversations could not be read.');
    }
    if (value.coverage?.discovery !== 'arrivals' || typeof value.coverage.importing !== 'boolean'
        || typeof value.coverage.gaps !== 'boolean' || value.rooms.some((room) => !(room.label === null || typeof room.label === 'string')
            || typeof room.last_at !== 'string' || typeof room.conversation_id !== 'string' || typeof room.thread_id !== 'string')) {
        throw new Error('Captured conversations could not be read.');
    }
    return { rooms: value.rooms, coverage: value.coverage };
}

// ---- place writes (owner-authored on the server) ----------------------------------------------------
function placeAnswer(data) {
    if (!data || data.ok !== true || !object(data.place)) {
        throw Object.assign(new Error(text(data?.error) || 'The place was not saved.'), { body: data });
    }
    const place = normalizePlace(data.place);
    announce({ place });
    return place;
}

/** Connect a place from an installed connector's declaration; no id is typed. An Add's `note`, `description` and
 *  `circleId` land with a new place in the same write; a place connected already answers 409 `place_exists`.
 *  An explicit `contributionId` is always sent (it names one of several declarations); callers omit it when the connector
 *  has a single declaration, so older cores still accept ordinary writes. */
export async function connectPlace({ connector, contributionId = '', accountId = '', conversationId = '', label = '',
    note = '', description = '', circleId = '' }, { signal } = {}) {
    const body = { connector };
    if (contributionId) body.contribution_id = contributionId;
    if (accountId) body.account_id = accountId;
    if (conversationId) body.conversation_id = conversationId;
    if (label) body.label = label;
    if (note) body.note = note;
    if (description) body.description = description;
    if (circleId) body.circle_id = circleId;
    return placeAnswer(await fetchJson('/api/places', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body), signal }, { requireBody: true }));
}

/**
 * One owner change to a place. `change` uses the contract's keys: `state`, `wakes` (the whole fact list),
 * `add_note`, `remove_note`, `working_folder`, `model`, `confirm_owner_account`, `revoke_owner_account`.
 */
export async function updatePlace(placeId, change) {
    return placeAnswer(await jsonPost(`/api/places/${encodeURIComponent(placeId)}`, change));
}

// ---- circle writes (owner-authored on the server; the places view re-reads after each) ----------------------------
function circleAnswer(data, what) {
    if (!data || data.ok !== true || !object(data.circle)) {
        throw Object.assign(new Error(text(data?.error) || `${what} was not saved.`), { body: data });
    }
    return normalizeCircle(data.circle);
}

/** A new circle, last in the order: `{name, text}`, and `model` when it has one of its own. */
export async function createCircle({ name, text: words = '', model = '' }) {
    const circle = circleAnswer(await jsonPost('/api/circles', { name, text: words, ...(model ? { model } : {}) }), 'The circle');
    announce({ circle });
    return circle;
}

/** Rename or reword one circle, or change its model: `change` holds `name`, `text` and/or `model` (empty clears it);
 *  the revision guards a concurrent edit. */
export async function updateCircle(circleId, change, expectedRevision) {
    const body = { ...change, ...(expectedRevision === null || expectedRevision === undefined ? {} : { expected_revision: expectedRevision }) };
    const circle = circleAnswer(await jsonPost(`/api/circles/${encodeURIComponent(circleId)}`, body), 'The circle');
    announce({ circle });
    return circle;
}

/** Delete one circle; its places stay connected. The answer holds the removed circle (its words) and the places it
 *  detached: there is nothing to restore it from. */
export async function deleteCircle(circleId, expectedRevision) {
    const data = await fetchJson(`/api/circles/${encodeURIComponent(circleId)}`, {
        method: 'DELETE', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_revision: expectedRevision }),
    });
    const circle = circleAnswer(data, 'The circle');
    const detached = list(data.detached).map((row) => ({ placeId: text(row?.place_id), label: text(row?.label) }));
    announce({ circleId, removed: true, detached });
    return { circle, detached };
}

export async function disconnectPlace(placeId, expectedRevision) {
    const data = await fetchJson(`/api/places/${encodeURIComponent(placeId)}`, {
        method: 'DELETE', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_revision: expectedRevision }),
    });
    if (data?.ok !== true) throw Object.assign(new Error(text(data?.error) || 'The place was not disconnected.'), { body: data });
    announce({ placeId, removed: true });
    return true;
}

// ---- owner safety writes ------------------------------------------------------------------------------
function ownerAnswer(data, what) {
    if (!data || data.ok !== true) {
        throw Object.assign(new Error(text(data?.error) || `${what} was not saved.`), { body: data });
    }
    return data;
}

/** A safety level for one kind (`your_work`, the frozen request without `kind`, or `consciousness`). Each owner
 *  safety write takes the caller's declared origin as `headers` (`api_client.APP_SETTINGS_ORIGIN` from Settings). */
export async function saveSafetyLevel(level, kind = 'your_work', { headers } = {}) {
    const body = kind === 'consciousness' ? { mode: level, kind } : { mode: level };
    return ownerAnswer(await jsonPost('/api/owner/safety-mode', body, { headers }), 'The safety level');
}

export async function saveSafetyRules(rules, { headers } = {}) {
    return ownerAnswer(await jsonPost('/api/owner/safety-rules', { rules: String(rules ?? '') }, { headers }), 'Your rules');
}

/**
 * Keys that may need the owner transaction (`gateway/safety_settings.py`): Safety, the roles it follows,
 * their Local flags, role maps, and Agents. Fallback-only map changes go with the chain in generic Settings,
 * which refuses changes to the resolved checker outside Cyber Pro.
 */
export const SAFETY_MODEL_KEYS = Object.freeze([
    'OUROBOROS_MODEL_SAFETY', 'OUROBOROS_MODEL_SAFETY_RECHECK',
    'OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT', 'OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING',
    'OUROBOROS_MODEL_LIGHT', 'OUROBOROS_MODEL', 'USE_LOCAL_LIGHT', 'USE_LOCAL_MAIN',
    'OUROBOROS_MODEL_ACCOUNTS', 'OUROBOROS_MODEL_CONTEXT_WINDOWS', 'OUROBOROS_MODEL_PROCESSING_PREFERENCES',
    'OUROBOROS_SUBAGENTS',
]);

/** One owner transaction, including a Vision or Consciousness route paired with map changes. A roster that
 *  leaves no reviewer saves only with the owner's confirmation, sent beside the settings as the generic save does;
 *  `ifUnchanged` (`{ KEY: token }`) makes the write refuse when one of those keys changed since it was read. */
export async function saveCheckerSettings(settings, { allowEmptyReviewPool = false, ifUnchanged = null, headers,
    recipientConfirmation = null, roleOptions = '', roleFast = '', agentFast = '', agentProcessing = '' } = {}) {
    const body = { settings, ...(allowEmptyReviewPool ? { allow_empty_review_pool: true } : {}), ...(ifUnchanged ? { if_unchanged: ifUnchanged } : {}),
        ...(roleOptions ? { role_options: roleOptions } : {}),
        ...(agentFast ? { agent_fast: agentFast } : {}),
        ...(agentProcessing ? { agent_processing: agentProcessing } : {}),
        ...(roleFast ? { role_fast: roleFast } : {}),
        // the owner's answer about what Main or a role following it sends to a server engine (recipient_disclosure.js)
        ...(recipientConfirmation ? { recipient_confirmation: recipientConfirmation } : {}) };
    return ownerAnswer(await jsonPost('/api/owner/safety-model', body, { headers }), 'The change');
}

/** The Agents roster as saved (`OUROBOROS_SUBAGENTS`, a JSON string or object), or null when unreadable. */
export function parseRoster(raw) {
    try {
        const value = typeof raw === 'string' ? JSON.parse(raw || '{}') : raw;
        return object(value) && Array.isArray(value.items) ? value : null;
    } catch { return null; }
}

/** The roster with one row (or none, with '') marked as the row that re-checks flagged actions. A row is found by its id
 *  as the server reads it, spaces around it trimmed, and keeps it as written. */
export function markRecheckRow(roster, rowId) {
    const id = text(rowId).trim();
    return { ...roster, items: roster.items.map((item) => ({ ...item, rechecks_flags: Boolean(id) && text(item?.subagent_id).trim() === id })) };
}

// A computer's name is an engine's, read by the one route grammar; `local` is this computer, `this_computer` a name.
const computerName = (name) => name === LOCAL || (typeof name === 'string' && routeEngine(`claudexor@${name}::m`) === name);

/** The agents' own Engine choices as remote_placement.normalize_subagent_computers reads them: an empty Map when
 *  unset, null when unreadable (there, too, one bad entry, `default` included, spoils the whole map). */
function agentComputers(raw) {
    if (raw === undefined || raw === null || raw === '') return new Map();
    let value = raw;
    if (typeof value === 'string') { try { value = JSON.parse(value); } catch { return null; } }
    if (!object(value) || Object.keys(value).some((agent) => !agent.trim())) return null;
    const set = Object.entries(value).filter(([, name]) => ![undefined, null, ''].includes(name));
    return set.every(([, name]) => computerName(name)) ? new Map(set.map(([agent, name]) => [agent.trim(), name])) : null;
}

/** Why a marked row's check would read on another computer, as remote_placement.second_check_refusal decides: an
 *  engine its target names (`@default` is this computer's own, as in `claudexor::`), else the agent's own Engine, which
 *  only a subscription model of this computer's engine reads. A key, a ` (local)` lane and the Settings default never
 *  move a second check. */
function secondCheckPlacement(row, settings) {
    const target = text(row.route?.target_id).trim(), parts = apiRouteParts(target);
    const owned = parts.kind === 'claudexor' && parts.valid && !target.endsWith(' (local)');
    if ((owned && parts.named && parts.connection !== 'default') || text(row.route?.engine)) return 'remote_engine';
    if (!owned) return '';
    const computers = agentComputers(settings[AGENT_COMPUTERS_KEY]);
    return !computers ? 'placement_unreadable' : isLocal(computers.get(text(row.subagent_id).trim())) ? '' : 'remote_engine';
}

/** The second-check facts read from the saved roster: the marked row and why it does not run (`row_disabled`,
 *  `delegation_off`, `remote_engine`, `placement_unreadable`), the rows that may be marked (an enabled API model row
 *  with Packet delivery) and whether a replay measured it (never, yet). */
export function recheckFromSettings(settings = {}) {
    const roster = parseRoster(settings.OUROBOROS_SUBAGENTS);
    if (!roster) return { known: false, rowId: '', offReason: '', eligibleRows: [], measured: false };
    const items = roster.items.filter(object);
    const eligible = items.filter((item) => text(item.route?.kind).toLowerCase() === 'api_model'
        && text(item.delivery || 'native').toLowerCase() === 'packet' && item.enabled !== false);
    const marked = items.find((item) => item.rechecks_flags === true);
    return {
        known: true,
        rowId: marked ? text(marked.subagent_id) : '',
        // The host consults only an enabled marked row on this computer's engine or an API key, while Delegation is on.
        offReason: !marked ? '' : marked.enabled === false ? 'row_disabled'
            : roster.enabled === false ? 'delegation_off' : secondCheckPlacement(marked, settings),
        eligibleRows: [...new Set(eligible.map((item) => text(item.subagent_id)).filter(Boolean))],
        measured: false,
    };
}
