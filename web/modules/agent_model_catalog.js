// A model on an agent can name an API connection, a subscription transport, or an agent session.
// The native program's session model catalog is independent of a raw transport with a similar name.
import { agentRateRow, awayEngine, localSeat } from './agent_computer_field.js';
import { fetchJson } from './api_client.js';
import { READ_OK } from './claudexor_status_store.js';
import { modelCatalog } from './model_catalog_store.js';
import {
    DEFAULT_API_PROVIDER, ROUTE_KIND_AGENT_SESSION, accountScopedModelCatalog, connectionParts, contextSelectorModel,
    harnessModelsKnown, routeModelFields, sessionModelContexts, sessionModelFamilies, splitSessionTarget, tierPriced, usableProfilesOf,
} from './route_editor_primitives.js';
import { accountCatalogRefreshKey, catalogReadRetryable, createScopedModelCatalog, mergeHarnessModelCatalog, modelSlotCatalogQuery } from './settings_catalog.js';

function catalogQuery(row) {
    if (!row?.route) return '';
    const { subscription, source, provider, harness } = routeModelFields(row.route);
    const pin = row.route.credential_profile_id || row.route.profile_id || '';
    if (row.route.kind !== ROUTE_KIND_AGENT_SESSION) return modelSlotCatalogQuery(subscription ? `subscription:${source}` : provider, pin);
    if (!harness) return '';
    const query = new URLSearchParams({ harness_id: harness });
    if (pin) query.set('credential_profile_id', pin);
    return query.toString();
}

// Cursor's context windows (`modelContexts`): the engine asks each account's program, a slow read, made only for the
// row being edited (its page, an explicit retry, or its source/account changed), never by the automatic pass (`refresh`)
// and only for a role of the agent This Mac runs (`localSeat`: its work, or a marked reviewer's review seat), with
// that role's account: another computer's accounts are not this engine's.
const CURSOR_CONTEXTS = 'harness_id=cursor&contexts=1';
const isContextRead = (query) => query.endsWith('&contexts=1');
const workContext = (session) => session?.context_account_scope === 'work';
const nativeHarness = (row) => row?.route?.kind === ROUTE_KIND_AGENT_SESSION ? routeModelFields(row.route).harness : '';
function contextQuery(row, computers) {
    const seat = nativeHarness(row) === 'cursor' ? localSeat(row, computers) : null;
    if (!seat) return '';
    return seat.pin ? `${new URLSearchParams({ harness_id: 'cursor', credential_profile_id: seat.pin })}&contexts=1` : CURSOR_CONTEXTS;
}

const contextPin = (query) => new URLSearchParams(query).get('credential_profile_id') || '';

/** Managed work has its own accounts. Only an owned read can use the Accounts snapshot's rotation to narrow offers. */
export function agentContextRead(session, pin, state, model) {
    const work = workContext(session);
    const usable = !pin && !work ? usableProfilesOf(state.accountsKnown ? state.snapshot : null, { id: 'cursor' }) : null;
    const read = sessionModelContexts(session, pin, { model, profiles: usable });
    const roster = work && !pin ? session.model_catalog : null;
    const complete = read.complete && !(work && !pin && roster?.partial);
    const noWorkAccounts = !pin && work && !session.models_error && roster?.partial === false
        && Array.isArray(roster.accounts) && roster.accounts.length === 0;
    return { ...read, work, complete, ready: complete && Boolean(work || pin || usable?.length),
        noAccounts: noWorkAccounts || usable?.length === 0, canPin: Boolean(usable?.length) };
}

function withoutOffers(envelope, keys = ['modelFamilies', 'modelContexts']) {
    return { ...envelope, accounts: (envelope.accounts || []).map((account) => {
        // A nested catalog that is not an object carries no offers; it stays as it came.
        if (!account?.catalog || typeof account.catalog !== 'object'
            || !keys.some((key) => Object.hasOwn(account.catalog, key))) return account;
        const catalog = { ...account.catalog };
        keys.forEach((key) => delete catalog[key]);
        return { ...account, catalog };
    }) };
}

export const legacySessionAnswered = (harness, route, known) => Boolean(harness && harnessModelsKnown(
    accountScopedModelCatalog(harness, route.credential_profile_id || route.profile_id), known));

export function createAgentModelCatalog({ state, saved, rows, readApiCatalog, apiCatalogAllowed, supportsScopes, readLegacySessions, legacyAnswered = () => false, changed, adoptSources, editCursor = false }) {
    const requested = new Set();
    const sessions = new Map();
    const reading = new Map();  // context reads in flight → still current IF answered by the owned engine
    let lastAccounts = null, accountsCurrent = false;
    let entryQuery = '';
    // The setup contract names the configured engine. Older cores need their scoped answer to distinguish it.
    let observedScope = '';
    const contextScope = () => state.nativeSessionAccountScope || observedScope;
    const expectsWork = () => contextScope() === 'work';
    // A service read cannot answer for managed Cursor: even a split row's local review seat belongs to work.
    // This is provenance, independent of whether this surface shows the local Context control.
    const workHarness = (harness) => expectsWork() && harness === 'cursor';
    const usesWorkCursor = (row) => workHarness(nativeHarness(row));
    const ordinaryQuery = (row) => usesWorkCursor(row) ? '' : catalogQuery(row);
    function acceptContextReply(session, ownedCurrent) {
        if (session.id !== 'cursor') return false;
        const source = workContext(session) ? 'work' : 'owned';
        const expected = state.nativeSessionAccountScope || (expectsWork() ? 'work' : '');
        if (expected && source !== expected) return false;
        // The engine identity is still evidence when Accounts overtook its particular owned offers.
        observedScope = source;
        return source === 'work' || ownedCurrent !== false;
    }
    function contextSession(query) {
        const session = sessions.get(query);
        return session && (!contextScope() || workContext(session) === expectsWork()) ? session : undefined;
    }
    const workSession = (query) => {
        const session = sessions.get(query);
        return workContext(session) && !session.models_error ? session : null;
    };
    function cursorEditor(row) {
        const query = contextQuery(row, state.computers);
        const waitingForScope = editCursor && !contextScope() && supportsScopes();
        if (!query || (!expectsWork() && !waitingForScope) || awayEngine(row, state.computers)) return null;
        // The remote form of a split row still belongs to its remote engine. Setup lacks a window read and
        // therefore offers only the saved pin and manual Model until there is applicable evidence.
        const session = workSession(query), auto = workSession(CURSOR_CONTEXTS)?.model_catalog;
        const accounts = auto?.accounts ?? session?.model_catalog?.accounts;
        let profiles = Array.isArray(accounts) ? accounts.map(account => account?.credentialProfileId).filter(Boolean) : [];
        // A complete Auto is the work engine's subscription rotation: the host scopes its unpinned read
        // (`route=local_session`); the pinned read is unfiltered. A pin the rotation does not carry stays a
        // confirmed choice when the work engine answered for the pin itself — the pin's own availability alone,
        // never the unfiltered answer's other accounts; a pin no work answer names keeps its undiscovered state.
        const pin = contextPin(query);
        if (auto?.partial === false && pin && session && !profiles.includes(pin)
            && Array.isArray(session.model_catalog?.accounts)
            && session.model_catalog.accounts.some(account => account?.credentialProfileId === pin)) {
            profiles = [...profiles, pin];
        }
        return { session, profiles, accountsKnown: auto?.partial === false,
            canDiscoverAccounts: expectsWork() && Boolean(pin) && auto?.partial !== false };
    }
    const scoped = createScopedModelCatalog({ supportsScopes, legacyCatalog: () => saved ? modelCatalog.catalog() : state.modelCatalog,
        // An owned-engine gap tells us nothing about the separate work engine already named by this form.
        ownsSessionScope: (query) => !(expectsWork() && query.startsWith('harness_id=cursor&') && isContextRead(query)),
        fetchCatalog: (url, init) => (readApiCatalog && new URLSearchParams(url.split('?')[1]).has('provider_id') ? readApiCatalog : fetchJson)(url, init),
        onUpdate: (query, data) => {
            const before = contextScope();
            if (query.startsWith('harness_id=')) {
                const ownedCurrent = reading.get(query);
                reading.delete(query);
                const context = isContextRead(query), prior = sessions.get(query);
                // Only this read's own row is evidence: the merged snapshot also carries an earlier read's row
                // (`current` is the read's answer, null for a transport gap).
                const next = data.current?.session_catalog;
                // Ordinary last-known answers keep models and families, but never offer an earlier window.
                const told = data.read_state === 'stale' && next?.model_catalog
                    ? { ...next, model_catalog: withoutOffers(next.model_catalog, ['modelContexts']),
                        ...(workContext(next) ? { models_error: 'Session model catalog is last known.' } : {}) } : next;
                if (context && next && !acceptContextReply(next, ownedCurrent)) {
                    scoped.invalidate(query);
                    sessions.delete(query);
                } else if (next && !['failed', 'transport'].includes(data.read_state)) {
                    // Work Model and Account use only the answer of their own scope, not stale choices from a merge.
                    sessions.set(query, workContext(told) ? told : mergeHarnessModelCatalog(workContext(prior) ? null : prior, told));
                } else sessions.set(query, { ...prior, models: prior?.models || [],
                    // Last-known native models stay suggestions; an earlier read's families and windows offer nothing now.
                    ...(prior?.model_catalog ? { model_catalog: withoutOffers(prior.model_catalog) } : {}),
                    // The engine's family declaration is its operation catalog's fact: a failed model read that
                    // answered says it; a gap says nothing (and shadows the passive status row's older word).
                    model_families: next?.model_families || 'unread',
                    ...(context ? { model_contexts: next?.model_contexts || 'unread',
                        context_account_scope: next?.context_account_scope || prior?.context_account_scope } : {}),
                    models_error: next?.models_error || data.errors?.[0]?.error || 'Session model catalog unavailable.' });
            }
            if (query === 'view=sources') adoptSources(data);
            else if (rows().some(row => {
                const active = contextQuery(row, state.computers);
                return ordinaryQuery(row) === query || active === query
                    || (active && (before !== contextScope() || (query === CURSOR_CONTEXTS && cursorEditor(row))));
            })) changed();
        } });
    function read(row, force = false) {
        const query = ordinaryQuery(row);
        if (!query || (!saved && !readApiCatalog)) return;
        const { provider } = routeModelFields(row.route);
        // Automatic list suppression before dedup lives in `refresh` (fields.local); an explicit `open()` for a
        // configured selected connection is allowed to load provider alternatives.
        if (provider && (!apiCatalogAllowed() || !state.providers.some(entry => entry.id === provider))) return;
        const had = requested.has(query);
        requested.add(query);
        if (query.startsWith('harness_id=') && !supportsScopes()) {
            // A general retry ('unanswered') reads the one legacy session list again only while this session's discovery has not answered.
            if (force === 'unanswered' ? !legacyAnswered(row) : force || !had) return readLegacySessions();
            return;
        }
        return scoped.read(query, { force });
    }
    const unanswered = (query) => ['failed', 'transport'].includes(scoped.get(query)?.read_state);
    // The chooser needs a read again when its own answer left no model suggestions and is incomplete. A complete
    // empty list is an answer; models from accounts that did answer a partial read are still real choices.
    function modelListUnread(query, scopedEditor = false) {
        const read = scoped.get(query);
        if (!read) return scopedEditor;
        if (scopedEditor && !workSession(query)) return true;
        const current = read.current?.session_catalog;
        if (!Array.isArray(current?.models) || current.models_error || (workContext(current) && read.read_state === 'stale')) return true;
        const pin = contextPin(query), session = accountScopedModelCatalog(current, pin);
        return (!harnessModelsKnown(session) || catalogReadRetryable(read))
            && !session.models.length && !sessionModelFamilies(session, pin).families.length;
    }
    // Explicit openings renew work evidence (Accounts cannot date it). Owned openings retry an incomplete scope;
    // an empty but complete list is an answer, and so is a confirmed Auto with no accounts.
    function contextsMissing(row) {
        const query = contextQuery(row, state.computers);
        const answer = query ? contextSession(query) : null;
        if (!query || answer?.model_contexts === 'undeclared') return false;
        const model = contextSelectorModel('cursor', splitSessionTarget(row.route.target_id).model).trim();
        const read = agentContextRead(answer, contextPin(query), state, model);
        // Only an explicit opening can renew work-engine evidence: the owned Accounts reader cannot date it.
        return Boolean(cursorEditor(row)) || read.work || (!read.complete && !(answer && read.noAccounts));
    }
    // Retire only the windows the changed scope made stale; an overtaken answer cannot put them back.
    function retireContexts(affected) {
        const retired = [...new Set([...sessions.keys(), ...reading.keys()])]
            .filter((query) => isContextRead(query) && (!affected || affected(query)));
        for (const query of retired) {
            scoped.invalidate(query);
            sessions.delete(query);
            reading.delete(query);
        }
        return retired.length > 0;
    }
    function observeContextAccounts(view) {
        const before = lastAccounts, wasCurrent = accountsCurrent;
        accountsCurrent = view?.reads?.accounts === READ_OK;
        if (accountsCurrent) lastAccounts = { reads: view.reads, snapshot: view.snapshot };
        // A gap retires existing evidence once. A fresh request can answer during the gap; a changed account on
        // recovery retires that request too. The previous confirmation dates it but never supplies live offers.
        if (!accountsCurrent && !wasCurrent) return false;
        if (!before || expectsWork()) return false;
        const affected = (query) => {
            const scope = { harness: 'cursor', profile: contextPin(query), includeNext: false };
            return accountCatalogRefreshKey(before, scope) !== accountCatalogRefreshKey(accountsCurrent ? lastAccounts : null, scope);
        };
        if (contextScope() === 'owned') return retireContexts(affected);
        // Until its own answer identifies the engine, keep the request but fence an obsolete owned reply.
        for (const query of reading.keys()) if (affected(query)) reading.set(query, false);
        return false;
    }
    function readContexts(row, force = false) {
        const query = contextQuery(row, state.computers);
        if (!query || !saved || !supportsScopes() || reading.has(query) || (scoped.get(query) && !force)) return;
        reading.set(query, true);
        void scoped.read(query, { force });
        changed();  // the row says it is reading at once: an earlier answer offers nothing meanwhile
    }
    function openContexts(row, reopen = true, force = false) {
        const query = supportsScopes() ? contextQuery(row, state.computers) : '';
        if (!reopen && entryQuery === query) return;
        entryQuery = query;
        readContexts(row, force || contextsMissing(row));
    }
    return {
        // An explicit read of a row (its source or account changed) reads its context windows too, again if missing.
        read(row, force = false) { openContexts(row, true, force); return read(row, force); },
        open(row) {
            const query = ordinaryQuery(row);
            return read(row, !supportsScopes() && query.startsWith('harness_id=') ? 'unanswered' : unanswered(query));
        },
        readContexts, observeContextAccounts,
        retryContexts(row) {
            readContexts(row, true);
            // The owned form's Model chooser has its own read. Recover it too if its unanswered list is what the blank field needs.
            const query = ordinaryQuery(row);
            if (query && !awayEngine(row, state.computers) && !splitSessionTarget(row.route.target_id).model.trim()
                && modelListUnread(query)) void scoped.read(query, { force: true, joinPending: true });
        },
        retireContexts() { if (retireContexts()) changed(); },
        /** `reopen=false`: another Settings read in this opening only reads a changed scope. */
        openContexts,
        get(row) { return cursorEditor(row) ? null : scoped.get(ordinaryQuery(row)); },
        session(row) { return sessions.get(ordinaryQuery(row)); },
        sessionSources(snapshot) {
            const listed = snapshot?.harnesses || [];
            // The setup scope permits selecting Cursor, but only the addressed work read can describe it.
            return expectsWork() ? [...listed.filter((entry) => !workHarness(entry?.id)), { id: 'cursor', unchecked: true }] : listed;
        },
        cursorEditor, usesWorkCursor, workHarness,
        /** The row's context read: its session row once answered, and whether a read is out; null for no Cursor row here. */
        contexts(row) {
            const query = contextQuery(row, state.computers);
            if (!query) return null;
            if (!supportsScopes()) return { unsupported: true };
            const seen = contextSession(query);
            const session = expectsWork() && !workContext(seen)
                ? { context_account_scope: 'work', model_contexts: 'unread', models_error: seen?.models_error } : seen;
            const scopedEditor = Boolean(cursorEditor(row));
            const modelsUnread = !splitSessionTarget(row.route.target_id).model.trim() && !awayEngine(row, state.computers)
                && modelListUnread(scopedEditor ? query : catalogQuery(row), scopedEditor);
            return { session, reading: reading.has(query), ...(modelsUnread ? { modelsUnread: true } : {}) };
        },
        // `list`: only what a list head draws — a session's verdict, an OpenRouter key's published rate, and the
        // program behind a subscription source (its descriptors, read with the roster, not on a sign-in; never that
        // source's model list).
        refresh({ descriptors = false, accounts = false, list = false, harness = '', force = true } = {}) {
            if (harness === 'cursor' && retireContexts()) changed();
            const roster = rows().filter(Boolean);
            const marks = list && !harness && !accounts && roster.some((row) => {
                const fields = routeModelFields(row.route);
                return fields.subscription && !fields.local;
            });
            if ((descriptors || marks) && saved) void scoped.read('view=sources', { force });
            // The screen comes BEFORE the roster's dedup: one query can serve a row that shows a rate and a row that
            // shows none (a Fast or Economy twin pays another rate), and only the row that shows one needs the read.
            const asked = new Set();
            for (const row of roster) {
                const fields = routeModelFields(row.route, state.modelSources);
                // A local row runs the local runtime: it has no provider or session catalog to price or mark, so
                // the automatic pass never reads one for it. An explicit chooser opening still reads its own
                // source and offers its models as the alternatives.
                if (fields.local) continue;
                if ((list && row.route.kind !== ROUTE_KIND_AGENT_SESSION
                        && (tierPriced(agentRateRow(row, state).processing_preference || state.processingPreference)
                            || connectionParts(fields.provider).kind !== DEFAULT_API_PROVIDER))
                    || (accounts && fields.provider) || (harness && fields.harness !== harness)) continue;
                const query = ordinaryQuery(row);
                if (!query || asked.has(query)) continue;
                asked.add(query);
                if (saved || requested.has(query)) void read(row, force);
            }
        },
        reset() { requested.clear(); sessions.clear(); reading.clear(); lastAccounts = null; accountsCurrent = false; observedScope = entryQuery = ''; scoped.reset(); },
    };
}
