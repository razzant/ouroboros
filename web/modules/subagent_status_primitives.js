// Status and meta projection of one Available-subagents card: pure functions
// of the row, the editor's state and the shared Claudexor snapshot, with no
// DOM, so the editor's markup and its in-place painter read one source and
// node tests pin the words without a browser. Dispatch remains authoritative;
// this module only decides which positive/negative facts a card may honestly
// claim.

import { accountRows, applicableQuotaMeasurement, datedQuotaBlock, familyLabel, humanizeResetAt, INCLUDED_USAGE_DENIED, nextUpAccount,
    quotaConstraintFact, quotaWindowIsGeneral, undatedFullTextWindow, undatedTextQuotaBlock } from './claudexor_status_store.js';
import { sourcePresentation } from './harness_presentation.js';
import { fmt, translateString, tx } from './i18n.js';
import { agentEngineKey, agentShowsEngine, awayEngine, sameAgentEngineAs } from './agent_computer_field.js';
import {
    ROUTE_KIND_AGENT_SESSION,
    catalogEntryIdentity,
    describeExecutionEvidence,
    harnessModelsKnown,
    modelsGapNote,
    routeModelFields,
    sourceIdentityLabel,
    sourceIdentityParts,
    splitSessionTarget,
    accountScopedModelCatalog,
    sessionModelMatches,
    sessionModelFamilies,
    familyLevelsText,
    isModelFamilySelector,
    isModelContextSelector,
    FAMILY_NOT_OFFERED,
    CLAUDE_BASE_QUALIFIER,
    PRICE_UNKNOWN,
    modelPriceWords,
    parseModelSource,
    priceWords,
    routeSupportsAccount,
    tierPriced,
} from './route_editor_primitives.js';

/**
 * The card's source chip (owner decision 4A): the provider behind an API row,
 * the model source behind a subscription, the agent behind a session. A
 * retained daemon product name is evidence only while the catalog read is
 * known — during a gap `familyLabel` falls back to the presentation catalog.
 */
export function rowIdentity(row, state = {}) {
    const session = row?.route?.kind === ROUTE_KIND_AGENT_SESSION;
    // A session's mark is its own harness, a subscription source's the program
    // that presents it (sourcePresentation: its record, else its own exact
    // mark entry); a direct API route has neither and shows the channel mark.
    // Never split the stored target here: the id's spelling names no harness.
    const fields = routeModelFields(row?.route, state.modelSources, {
        providerProfiles: state.providerProfiles, connections: state.connections,
    });
    const engine = fields.subscription ? fields.engine || awayEngine(row, state.computers) : '';
    const connected = state.remoteEngines?.find((entry) => entry.name === engine && entry.state === 'connected');
    const options = {
        modelSources: engine ? connected?.sources || [] : state.sourceDescriptors ?? state.modelSources,
        remoteEngines: state.remoteEngines,
        providerProfiles: state.providerProfiles, connections: state.connections,
        harnesses: [{
            id: fields.harness,
            display_name: familyLabel(fields.harness, state.snapshot, { catalogKnown: state.catalogKnown }),
        }],
    };
    const parts = sourceIdentityParts(row?.route, options);
    const label = sourceIdentityLabel(row?.route, options);
    // A local row runs the local runtime: it has no seat and no brand, so its mark is the neutral channel one even
    // when its model text was written with a subscription's head.
    if (fields.local) return { harnessId: 'api', label, parts, channel: 'api' };
    if (session) return { harnessId: fields.harness, label, parts, channel: '' };
    if (fields.subscription) {
        // The one visual answer of the source's mark; a generic presentation names no program, so the identity
        // stays '' (an unbound record, an id no mark entry reads) and the mark beside it is the neutral one.
        const presented = sourcePresentation(fields.source, options.modelSources);
        return { harnessId: presented.generic ? '' : presented.harnessId, label, parts, channel: '' };
    }
    return { harnessId: 'api', label, parts, channel: 'api' };
}

export function harnessMap(snapshot) {
    return Object.fromEntries((snapshot?.harnesses || [])
        .filter((harness) => harness?.id)
        .map((harness) => [String(harness.id), harness]));
}

// Simultaneous rows of ONE subject are constraints, never alternatives: a dated,
// still-live engine block wins, then a fresh undated block. An ambiguous full
// window from a legacy engine cannot certify availability beside a lower one.
function subjectQuotaVerdict(rows, absent, scope, nowMs) {
    const dated = datedQuotaBlock(rows, nowMs);
    if (dated) return dated;
    const undated = rows.map(row => undatedTextQuotaBlock(row, scope, nowMs)).filter(Boolean);
    if (undated.length) return { state: 'exhausted', resets_at: null, denied: undated.some(block => block.denied) };
    if (!rows.length || absent || !rows.every(row => row.freshness === 'fresh' && row.availability?.state === 'available')) {
        return { state: 'unknown', resets_at: null };
    }
    const measured = rows.flatMap(row => Array.isArray(row.constraints) ? row.constraints : [])
        .filter(window => applicableQuotaMeasurement(window, scope.requestKind));
    if (scope.requestKind === 'text' && rows.some(row => row.subject.harness === 'codex'
        && row.subject.credential_route === 'vendor_native' && row.subject.subject_id)
        && measured.some(window => undatedFullTextWindow(window, nowMs))) return { state: 'unknown', resets_at: null };
    if (measured.length && !measured.some(window => quotaConstraintFact(window, nowMs).unknown)) {
        return { state: 'available', resets_at: null };
    }
    return { state: 'unknown', resets_at: null };
}

/** Engine verdict for an honored exact scope, as in claudexor_observations.
 * Catalog/account facts remain useful when quota scope is unknown; neither a
 * model-name substring nor a raw ratio certifies this actor's availability,
 * and a pin answers only to its exact subject (a null one belongs to no pin).
 * Each full subject (harness, credential route, id) is judged alone; observed
 * subjects are alternatives, and an unknown one prevents an all-blocked claim.
 */
export function routeQuotaFact(snapshot, harness, model, profileId = '', nowMs = Date.now(), requestKind = 'text') {
    const scope = snapshot?.availability_scope;
    const unknown = { known: false, exhausted: false, state: 'unknown', resets_at: null };
    if (!scope || !Object.hasOwn(scope, 'model') || scope.model !== (model || null)
        || scope.requestKind !== requestKind || scope.basis !== 'quota_block') return unknown;
    const pin = String(profileId || '');
    const subjectRows = (rows) => (Array.isArray(rows) ? rows : []).filter((row) => row?.subject
        && typeof row.subject === 'object' && row.subject.harness === harness && (!pin || row.subject.subject_id === pin));
    const key = (row) => JSON.stringify([row.subject.harness, row.subject.credential_route ?? null, row.subject.subject_id ?? null]);
    const rows = subjectRows(snapshot?.quota);
    const absent = new Set(subjectRows(snapshot?.quota_absences).map(key));
    const verdicts = [...new Set([...rows.map(key), ...absent])]
        .map((subject) => subjectQuotaVerdict(rows.filter((row) => key(row) === subject), absent.has(subject), scope, nowMs));
    if (verdicts.some((verdict) => verdict.state === 'available')) return { known: true, exhausted: false, state: 'available', resets_at: null };
    if (!verdicts.length || verdicts.some((verdict) => verdict.state === 'unknown')) return unknown;
    const undated = verdicts.filter(verdict => verdict.resets_at === null);
    if (undated.length) return { known: true, exhausted: true, state: 'exhausted', resets_at: null,
        ...(undated.every(verdict => !verdict.denied) ? { undated_window: true } : {}) };
    const earliest = verdicts.reduce((first, verdict) => (Date.parse(verdict.resets_at) < Date.parse(first.resets_at) ? verdict : first));
    return { known: true, exhausted: true, resets_at: earliest.resets_at,
        state: verdicts.some((verdict) => verdict.state === 'exhausted') ? 'exhausted' : 'cooldown' };
}

// One verdict per branch: the short `label` (what a card head has room for),
// the status `tone`, the full `text` (the sentence a tooltip carries) and the
// `reason` a branch names beyond its label (a pin, a model). The four are
// decided together so a reader never re-derives tone or specificity from prose.
const AVAILABLE = ['Available', 'ok'];
const NOT_CHECKED = ['Not checked', 'neutral'];
const UNAVAILABLE = ['Unavailable', 'warn'];
const NO_ACCOUNT = ['No account', 'warn'];
const LIMIT = ['Limit reached', 'warn'];

// A family's Not checked names what ends it: opening the page reads every catalog again (agent_model_catalog refresh).
const REREAD = 'reopen this page to read again';
const SOME_UNREAD = `some accounts' lists are not read yet · ${REREAD}`;

// `quoted`: the engine's own words behind it, which the card's Details show as written.
function verdict([label, tone], text, { specific = false, quoted = '' } = {}) {
    return { label, tone, text, reason: specific ? text : '', ...(quoted && { quoted }) };
}

// Actors store the pin as `credential_profile_id`, reviewer rows as
// `profile_id`; the verdict reads both, or a pinned reviewer row would be
// judged as an unpinned one.
function routePin(route) {
    return String(route?.credential_profile_id || route?.profile_id || '');
}

/** The limit that every one of these accounts stands at, or null while the engine names no live block on one of them: when
 * the first account resets (its last window counts; unknown where one has no date), which is not yet a promise that it
 * serves (a reserve may still hold it), and whether the limit is for every model. The page's quota read names no model, so
 * of a window that some models have to themselves (Antigravity's) it cannot say whether a card's model is one of them. */
function limitOnAll(snapshot, harness, accounts, nowMs) {
    const blocks = accounts.map((account) => (snapshot.quota || []).filter((row) => row?.subject?.harness === harness
        && row.subject.credential_route === 'vendor_native' && row.subject.subject_id === account.profile_id
        && (datedQuotaBlock([row], nowMs) || undatedTextQuotaBlock(row, snapshot.availability_scope, nowMs)))
        .flatMap((row) => (row.constraints || []).filter((window) => row.availability.blocking_constraints?.includes(window.id))));
    if (!blocks.every((windows) => windows.length)) return null;
    const resets = blocks.map((windows) => Math.max(...windows.map((window) => Date.parse(quotaConstraintFact(window, nowMs).resetsAt))));
    return { resets_at: new Date(Math.min(...resets)), every_model: blocks.every((windows) => windows.some(quotaWindowIsGeneral)) };
}

// Auto's rotation: the harness's accounts the owner left enabled and the engine verified.
function usableAccounts(snapshot, harness) {
    return accountRows(snapshot).filter((account) => account.harness === harness && account.enabled !== false
        && String(account?.status?.verification || '') === 'passed');
}

function sessionRouteAvailability(row, state, nowMs) {
    const { harness, model } = splitSessionTarget(row?.route?.target_id);
    // A sentence that names an account or a model: the names are values, never asked of the translator.
    const named = (template) => fmt(`{agent} · ${template}`, { agent: harness, model, account: pin });
    if (!state?.catalogKnown || !state?.accountsKnown) {
        return verdict(NOT_CHECKED, 'Agent session · live availability not checked');
    }
    const pin = routePin(row?.route);
    const harnessEntry = accountScopedModelCatalog(state.sessionCatalog ? state.sessionCatalog(row) : harnessMap(state.snapshot)[harness], pin);
    if (!harnessEntry) return verdict(UNAVAILABLE, `${harness} · currently unavailable`);
    const rows = accountRows(state.snapshot).filter((account) => account.harness === harness);
    if (pin) {
        const account = rows.find((candidate) => String(candidate.profile_id || '') === pin);
        if (!account || account.enabled === false || String(account?.status?.verification || '') !== 'passed') {
            return verdict(UNAVAILABLE, named('pinned account {account} currently unavailable'), { specific: true });
        }
    }
    // A family is judged by the accounts in scope (the pin, Auto's usable ones) below: another account's unread
    // list, or a failed read of an engine that declares no families, never stands in for that evidence.
    if (!isModelFamilySelector(model) && !harnessModelsKnown(harnessEntry, state.catalogKnown)) {
        return verdict(NOT_CHECKED, `${harness} · model availability not checked`);
    }
    const matches = sessionModelMatches(harnessEntry, model, { pin });
    if (model && !matches.length && isModelFamilySelector(model)) {
        // A family the engine does not offer here is refused before any session starts: say where it falls short.
        // Unread catalogs say nothing about it, and an account that answered without families leaves it open:
        // not checked, never "absent everywhere". Auto answers for the usable accounts it would rotate through,
        // each by its own row, as below; with none usable the whole catalog speaks, as before.
        const scope = pin ? [] : usableAccounts(state.snapshot, harness).map((account) => String(account.profile_id || ''));
        const { state: offer, complete } = sessionModelFamilies(harnessEntry, pin, scope.length ? { profiles: scope } : {});
        if (offer === 'unread') return verdict(NOT_CHECKED, named(`{model}: model list not read · ${REREAD}`));
        if (offer === 'offered' && !complete) return verdict(NOT_CHECKED, named(`{model}: ${SOME_UNREAD}`));
        return verdict(UNAVAILABLE, named(offer === 'unsupported' ? `{model}: ${FAMILY_NOT_OFFERED}`
            : `{model} is not listed by ${pin ? 'pinned account {account}'
                : scope.length ? 'any usable account' : 'any account'} now`), { specific: true });
    }
    // A context window is listed only to its row's own read (agent_model_catalog.js), never in this model list: its
    // absence here says nothing, nor does a ready account say it runs. The engine checks the window when a run starts.
    const windowNote = isModelContextSelector(harness, model) ? 'the context window is checked when a run starts' : '';
    if (model && !matches.length && !windowNote) {
        return verdict(UNAVAILABLE, named('selected model {model} currently unavailable'), { specific: true });
    }

    if (pin) {
        if (!state.quotaKnown) return verdict(NOT_CHECKED, `${harness} · pinned account ready; quota not checked`);
        const quota = routeQuotaFact(state.snapshot, harness, model, pin, nowMs);
        if (quota.exhausted) return quota.resets_at || quota.undated_window
            ? verdict(LIMIT, named('pinned account {account} limit reached'), { specific: true })
            : verdict(UNAVAILABLE, named(`pinned account {account}: ${INCLUDED_USAGE_DENIED}`), { specific: true });
        if (!quota.known) return verdict(NOT_CHECKED, `${harness} · pinned account ready; quota availability not proven`);
        return windowNote ? verdict(NOT_CHECKED, `${harness} · pinned account ready; ${windowNote}`) : verdict(AVAILABLE, `${harness} · available now`);
    }

    // The owner's switch refuses, exactly as dispatch reads it; the aggregate doctor
    // `status` describes only the default credential store and dispatch ignores it
    // (`subagent_route_health.route_health`), so it never paints a card Unavailable.
    if (harnessEntry.enabled === false) return verdict(UNAVAILABLE, `${harness} · currently unavailable`);
    const usable = usableAccounts(state.snapshot, harness);
    if (!usable.length) return verdict(NO_ACCOUNT, `${harness} · no usable account currently`);
    // "Some account carries this model" and "some account is usable" are two
    // questions, and `gpt-5.4` — listed only by an unverified account — used to
    // pass both while no single account could answer yes to BOTH. An
    // account-view catalog stamps each entry with the account that carries it,
    // so the two sets are intersected here; a legacy catalog carries no such
    // provenance (empty `carriers`) and keeps the older, weaker rule.
    const applicable = sessionModelMatches(harnessEntry, model, { snapshot: state.snapshot });
    if (matches.length && !applicable.length) {
        // A family listed only off the usable accounts is absent from them only where each usable one answered.
        if (isModelFamilySelector(model) && !sessionModelFamilies(harnessEntry, '',
            { profiles: usable.map((account) => String(account.profile_id || '')) }).complete) {
            return verdict(NOT_CHECKED, named(`{model}: ${SOME_UNREAD}`));
        }
        return verdict(NO_ACCOUNT, named('no usable account currently carries {model}'), { specific: true });
    }
    if (!state.quotaKnown) return verdict(NOT_CHECKED, `${harness} · account ready; quota not checked`);
    const pool = nextUpAccount(state.snapshot, harness);
    if (pool?.kind === 'none' || pool?.kind === 'api_key_route') {
        // The engine offers no account and names the cause only in prose, which is quoted and never read. A session asks
        // for a subscription, so an API key alone is no account; a limit is what the accounts' own blocks prove; any
        // other cause (the owner's saved reserve, a sign-in that is not ready) leaves them signed in and unusable.
        const seats = usable.filter((account) => account.credential_kind !== 'api_key');
        if (!seats.length) return verdict(NO_ACCOUNT, `${harness} · no usable subscription account currently`);
        const said = { specific: true, quoted: String(pool.reason || '') };
        const limit = limitOnAll(state.snapshot, harness, seats, nowMs);
        if (!limit) return verdict(UNAVAILABLE, named(`accounts are signed in, but none is offered now${said.quoted && ' · see Details & history'}`), said);
        const when = humanizeResetAt(limit.resets_at, nowMs);
        return verdict(LIMIT, fmt(`{agent} · all usable subscription accounts reached a limit${model && !limit.every_model ? ' for some models' : ''}${
            when && ' · first one resets {when}'}`, { agent: harness, when: { own: when } }), said);
    }
    const carriers = new Set(applicable.map((match) => match.profile));
    const attributed = carriers.size && !carriers.has('');
    // Absences are subjects too: a non-carrier's gap must not hide the carriers' block.
    const carried = (rows) => (rows || []).filter((row) => carriers.has(String(row?.subject?.subject_id || '')));
    const quotaSnapshot = attributed ? { ...state.snapshot, quota: carried(state.snapshot.quota),
        quota_absences: carried(state.snapshot.quota_absences) } : state.snapshot;
    const quota = routeQuotaFact(quotaSnapshot, harness, model, '', nowMs);
    if (quota.exhausted) return quota.resets_at || quota.undated_window
        ? verdict(LIMIT, `${harness} · all known accounts reached a limit`, { specific: true })
        : verdict(UNAVAILABLE, `${harness} · no known account has included usage`, { specific: true });
    if (quota.known) return windowNote ? verdict(NOT_CHECKED, `${harness} · account ready; ${windowNote}`) : verdict(AVAILABLE, `${harness} · available now`);
    return verdict(NOT_CHECKED, `${harness} · live availability not checked`);
}

// A managed local Cursor row uses the work engine even before anyone has opened its editor.
// An owned status, including a matching profile ID, cannot judge it.
function cursorWithoutOwnedEvidence(row, state) {
    return Boolean(state?.cursorCatalog?.(row)) || (state?.nativeSessionAccountScope === 'work'
        && splitSessionTarget(row?.route?.target_id).harness === 'cursor');
}

// Catalog evidence is independent of whether quota scope was checked. Reuse
// the account-scoped matcher; an unusable sibling cannot supply the qualifier.
function sessionCatalogQualifier(row, state) {
    if (!state?.catalogKnown || !state?.accountsKnown || cursorWithoutOwnedEvidence(row, state)) return '';
    const { harness, model } = splitSessionTarget(row?.route?.target_id);
    const pin = routePin(row?.route);
    const catalog = accountScopedModelCatalog(state.sessionCatalog ? state.sessionCatalog(row) : harnessMap(state.snapshot)[harness], pin);
    if (!catalog) return '';
    if (isModelFamilySelector(model)) {
        const profiles = pin ? null : usableAccounts(state.snapshot, harness).map((account) => String(account.profile_id || ''));
        const family = sessionModelFamilies(catalog, pin, { profiles }).families.find((entry) => entry.selector === model);
        return family ? familyLevelsText(family) : '';
    }
    if (!harnessModelsKnown(catalog, state.catalogKnown)) return '';
    const matches = sessionModelMatches(catalog, model, { snapshot: state.snapshot, pin });
    return matches.length && matches.every((match) => match.basis === 'claude_1m_base') ? CLAUDE_BASE_QUALIFIER : '';
}

export function sessionRouteVerdict(row, state, nowMs = Date.now()) {
    if (cursorWithoutOwnedEvidence(row, state)) return verdict(NOT_CHECKED, 'Agent session · live availability not checked');
    const live = sessionRouteAvailability(row, state, nowMs);
    const qualifier = sessionCatalogQualifier(row, state);
    return qualifier ? { ...live, text: `${live.text} · ${qualifier}`, qualifier, availability: live.text } : live;
}

// The card head carries the AVAILABILITY axis alone: one short word and its
// tone, with the full sentence (plus any model-list gap note) as its title.
// Saved/draft intent is one editor fact, never repeated per card
// (`subagents_settings.js` toolbar). An API model's availability is only ever
// known when a child starts, so its word says exactly that.
export function rowStatus(row, state) {
    // Its own Computer, else Settings' default, names another computer (a request in chat may still move it): this
    // computer's accounts and quotas say nothing about that engine's, which its session uses there.
    // Where a start goes, as the chooser reads it: the drafted Computer, its saved one (a PR-era row's own engine too),
    // else Settings' default; '' is this Mac.
    const placed = awayEngine(row, state.computers);
    const session = row.route.kind === ROUTE_KIND_AGENT_SESSION;
    // The sentence names the lane or source the owner picked, not a bare API channel (owner decision 4A).
    const fields = routeModelFields(row.route, state.modelSources, {
        providerProfiles: state.providerProfiles, connections: state.connections,
    });
    if (placed && agentShowsEngine(row.route, fields)) {
        const where = (state.computers?.engines || []).find((entry) => entry.name === placed)?.label || placed;
        return { label: 'Checked at start', tone: 'neutral', reason: '', text: fmt('Starts on {computer} · '
            + 'its accounts there are checked when a session starts; a request in chat may place it elsewhere', { computer: where }) };
    }
    if (!session) {
        return {
            label: 'Checked at start', tone: 'neutral', reason: '',
            text: fmt(`${fields.local ? 'Local model' : fields.subscription ? 'Subscription model' : '{provider} API model'} · availability is checked when a child starts`, { provider: fields.providerLabel }),
        };
    }
    const live = sessionRouteVerdict(row, state);
    const { harness } = splitSessionTarget(row.route.target_id);
    const gap = !cursorWithoutOwnedEvidence(row, state) && modelsGapNote(accountScopedModelCatalog(harnessMap(state.snapshot)[harness], routePin(row.route)), state.catalogKnown);
    // `pageText`: an agent's page shows the catalog qualifier beside its effort (`rowMeta`), so its status says
    // availability alone; the collapsed card's title keeps the whole sentence.
    return { ...live, text: [live.text, gap].filter(Boolean).join(' · '),
        pageText: [live.availability ?? live.text, gap].filter(Boolean).join(' · ') };
}

// A row that will not run says WHY in a visible line under its head when the
// reason names more than the head word already does (a pin, a model, a
// limit): the title is the desktop's tooltip, and a phone, the Telegram mini
// app or a touch screen has no hover. A bare "currently unavailable" repeats
// the head and stays in the title.
export function rowStatusReason(status) {
    return status?.tone === 'warn' || status?.tone === 'error' ? String(status.reason || '') : '';
}

const ROUTE_HINT = 'Choose how this subagent runs: an API model or an agent session.';

/** The rows that review: marked Reviewer and switched on, in catalog order. */
export function reviewPoolRows(setting) {
    return (setting?.items || []).filter((row) => row?.review_eligible === true && row?.enabled !== false);
}

/** Repeated review assignments; only copies equivalent also as ordinary assistants may be removed in bulk. */
export function reviewPoolCopies(setting, inherited = '', computers, { removable = false } = {}) {
    const items = setting?.items || [];
    const firstByKey = new Map(), groups = new Map();
    for (const row of reviewPoolRows(setting)) {
        const reviewKey = agentEngineKey(row, inherited, computers, { review: true });
        const key = removable ? JSON.stringify([reviewKey, agentEngineKey(row, inherited, computers)]) : reviewKey;
        const first = firstByKey.get(key);
        if (first) groups.set(first, [...(groups.get(first) || []), row]);
        else firstByKey.set(key, row);
    }
    return [...groups].map(([kept, copies]) => ({ keep: items.indexOf(kept), copies: copies.map((row) => items.indexOf(row)) }));
}

const subagentList = (indices) => `Subagents ${indices.slice(0, -1).map((index) => index + 1).join(', ')} and ${indices.at(-1) + 1}`;

/** The offer under a pool of copies: what they cost when a review asks every copy, and how many independent seats the pool has. How many seats a review asks follows the strictness, never this line. */
export function reviewCopiesText(groups, poolSize) {
    if (!groups.length) return '';
    const independent = poolSize - groups.reduce((sum, group) => sum + group.copies.length, 0);
    const named = groups.map((group) => subagentList([group.keep, ...group.copies])).join('; ');
    const cost = groups.length === 1
        ? `are copies of one model: a review that asks all of them pays for ${groups[0].copies.length + 1} runs of it`
        : 'are copies of one model per group: a review that asks every copy pays for each one';
    return `${named} ${cost} and gets no second opinion. The pool has ${independent} independent seat${independent === 1 ? '' : 's'}, with or without the copies.`;
}

// Match configured_subagents.validate_unique_engines: both Reviewer marks or
// either runtime birth marker allow twins, including two migrated rows.
export function reviewTwinAllowed(first, second) {
    return (first?.review_eligible === true && second?.review_eligible === true)
        || Boolean(first?.minted_from || second?.minted_from);
}

function executionFor(snapshot, subagentId) {
    const history = snapshot?.subagent_last_delegation;
    const receipt = history?.latest_by_subagent?.[subagentId] || history;
    if (!receipt || typeof receipt !== 'object') return null;
    return String(receipt.selected_subagent_id || '') === String(subagentId || '')
        ? receipt : null;
}

// ONE meta line under the controls, for the CURRENT row only, in priority:
// the row's own error once the owner tried to save THIS row (`_uiAttempted`,
// stamped by the save attempt on the rows that existed then — an entry added
// afterwards is fresh again); the neutral hint while its route is still
// unchosen (a fresh entry is an invitation, not an error); a twin; the
// catalog qualifier of a session model (Claude `[1m]` listed only by its base,
// even when quota availability is Not checked); nothing.
// History and the stored spelling live in the card's Details (`rowTaskRun`).
export function rowMeta(row, state, errors) {
    if (row._uiAttempted && errors.length) return { text: errors[0], tone: 'error' };
    const session = row.route?.kind === ROUTE_KIND_AGENT_SESSION;
    // An empty draft (`openai::` with no model yet) is still an invitation.
    if (!String(row.route?.target_id || '').trim()
        || (!session && !routeModelFields(row.route).model.trim())) return { text: ROUTE_HINT, tone: '' };
    // A twin is SAID even while it blocks nothing: the editor judges twins only
    // once the roster is edited, so one saved earlier never blocks an unrelated Save.
    const items = state.setting?.items || [];
    const twin = sameAgentEngineAs(items, items.indexOf(row), state.processingPreference, state.computers);
    if (twin >= 0 && !reviewTwinAllowed(items[twin], row)) return { text: `Runs the same engine as Subagent ${twin + 1} — change one of them to tell them apart.`, tone: '' };
    // The independent catalog qualifier stays readable where no hover exists.
    // This Mac's catalog says nothing about a session that starts on another computer (saved, drafted or default).
    const away = session && agentShowsEngine(row.route, routeModelFields(row.route, state.modelSources))
        && awayEngine(row, state.computers);
    const qualifier = session && !away ? sessionCatalogQualifier(row, state) : '';
    return qualifier ? { text: qualifier, tone: '', qualifier: true } : { text: '', tone: '' };
}

/**
 * The row's last delegated task run (`subagent_last_delegation`), or ''. It is
 * judged against the row's CURRENT settings: a receipt from other settings
 * says so instead of passing for the present route (docs/DESIGN.md §7), and a
 * failed run stays history, never a status. The fact is shown as written, so
 * its own words are said here.
 */
export function rowTaskRun(row, state) {
    const receipt = executionFor(state.snapshot, row.subagent_id);
    const evidence = describeExecutionEvidence(receipt);
    if (!evidence) return '';
    const session = row.route?.kind === ROUTE_KIND_AGENT_SESSION;
    const identity = receipt?.identity;
    const sameRoute = identity && identity.kind === row.route.kind
        && identity.target_id === row.route.target_id
        && identity.credential_profile_id === String(routePin(row.route) || '')
        && (!session || identity.access === String(row.access || 'full'))
        && identity.effort === String(row.effort || '')
        && identity.processing_preference === String(row.processing_preference || state.processingPreference || '');
    const identityComplete = identity && ['kind', 'target_id', 'credential_profile_id', 'effort',
        'processing_preference', ...(session ? ['access'] : [])].every((key) => typeof identity[key] === 'string');
    const qualifier = identityComplete ? (sameRoute ? '' : 'Earlier settings')
        : identity ? 'Settings not fully reported' : 'Settings not reported';
    return [tx(qualifier), evidence].filter(Boolean).join(' · ');
}

// An entry is the row's own route only when its source AND its model agree: `openrouter::openai::foo` is an
// OpenRouter model whose id contains `::`, never the OpenAI key's `openai::foo` — one shared spelling would join
// them and lend one the other's price. The built-in key's bare/`openrouter::`/`@default` forms parse to one source.
// A modern catalog entry carries explicit `provider_id` and opaque `id` (which may itself contain `::`); those
// fields are authoritative over reparsing `value`, which for a built-in OpenRouter row is bare — and a head that
// names no known kind is one opaque OpenRouter id, never a connection of its own.
function sameSourceModel(entry, right) {
    const own = parseModelSource(right);
    if (!own.model) return false;
    const identity = catalogEntryIdentity(entry);
    return Boolean(identity.model && identity.source === own.source && identity.model === own.model);
}

/** The published tariff of an API row's model, in a role line's words (USD per 1M tokens: a rate, never an estimate
 * of one review; or the condition its entry prices it under, `modelPriceWords`): `Price unknown` where its source
 * listed the model, or the whole catalog was read, and no price is stated; '' for a session or subscription row, a
 * local model, a Fast or Economy row (its calls pay another rate) and for a model no read listed while the catalog
 * is not read whole (the section says that once); a row of a kind its replies price says so on any tier. The words are
 * composed through the translation seam. `catalog` is the editor's merged catalog; an entry is the row's by its own
 * source and model (`sameSourceModel`). `rate` asks for the published figures alone (a list head): a condition or an
 * unknown price says nothing there. */
export function modelTariffText(row, catalog = {}, processingPreference = '', { rate = false } = {}) {
    const target = String(row?.route?.target_id || '').trim();
    const item = target ? (Array.isArray(catalog.items) ? catalog.items : []).find((entry) => sameSourceModel(entry, target)) : undefined;
    if (!target || routeSupportsAccount(row.route) || item?.use_local || / \(local\)$/.test(target)) return '';
    // A route whose replies price its calls says so on any tier, listed or not and whatever the read: a fact of its
    // kind (`pricing.price_source` `reported`), never a rate, so a list head's figures stay without it.
    const own = parseModelSource(target);
    const reported = rate || !own.model ? '' : modelPriceWords(null, { kind: own.source.split('@')[0] });
    if (tierPriced(row.processing_preference || processingPreference)) return reported;
    if (rate) return priceWords(item?.price, { unit: true });
    // A row its own source listed is known even when another source of the read failed (a partial catalog, or a failed
    // read that kept the earlier rows); a model no read listed is unknown only once the catalog is read whole.
    return modelPriceWords(item, { unit: true }) || reported
        || (item || catalog.read_state === 'ok' ? translateString(PRICE_UNKNOWN) : '');
}

/** The one money line beside a marked API row's delivery: what one review cost once reviews were measured (or its
 * non-money equivalent); until then the model's published tariff; with neither, that its cost is unknown, and
 * for a row not saved yet that its price is. */
export function reviewMoneyLine(row, cost, tariff) {
    const measured = reviewCostText(row, cost);
    if (cost && (cost.basis !== 'unknown' || cost.skill_review)) return measured;
    return tariff && tariff !== translateString(PRICE_UNKNOWN) ? tariff : measured || tariff;
}

/** What one review by this row actually cost — the median of its measured reviews with their count
 * and range (the words `## Review` prints) — or its non-money equivalent; unknown is never zero, and a row
 * whose cost was not read (a draft not saved yet) says nothing. */
export function reviewCostText(row, cost = null) {
    if (agentShowsEngine(row?.route)) return 'uses a session seat and time';
    if (!cost) return '';
    if (cost.basis === 'local_route') return 'no API cost per review';
    if (cost.skill_review) {
        return measuredReviewCost(cost, 'commit review') + ' · ' + measuredReviewCost(cost.skill_review, 'skill review');
    }
    return measuredReviewCost(cost, 'review');
}

function measuredReviewCost(cost, unit) {
    const usd = cost.usd_per_review;
    if (cost.basis !== 'observed_reviews' || typeof usd !== 'number' || !Number.isFinite(usd)) {
        return unit === 'review' ? 'cost unknown' : `${unit} cost unknown`;
    }
    const high = Number(cost.high);
    if (usd === 0 && !(high > 0)) return `no API cost per ${unit}`;
    // A charge below the printed precision is never a proven zero.
    const money = (value) => (value > 0 && value < 0.00005 ? '<$0.0001' : `$${value < 0.01 ? value.toFixed(4) : value.toFixed(2)}`);
    const about = usd > 0 && usd < 0.00005 ? '' : '≈';
    const reviews = Number(cost.reviews) || 0;
    return reviews < 2 ? `${about}${money(usd)} per ${unit} (1 measured)`
        : `${about}${money(usd)} per ${unit} (median of ${reviews} measured, ${money(Number(cost.low))}–${money(high)})`;
}

/** What actually ran the last time this row reviewed, with its review record (the card's "Last review"). */
export function lastReviewRunText(entry) {
    const text = describeExecutionEvidence(entry?.effective || !entry?.observed_model ? entry
        : { ...entry, effective: { model: entry.observed_model } });
    if (!text) return '';
    const record = String(entry?.review_record_id || entry?.record_id || '');
    return `${text}${record ? ` · ${fmt('record {id}', { id: record })}` : ''}`;
}
