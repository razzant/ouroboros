// The first-run wizard's Summary step: what the one Start saves, read before it is saved. The choices that shape the
// first hour lead, one row each in the rail's order: the connections, the Main model, Access, Consciousness where it is
// offered, Skills (the starter list paints its own row and Change into the node left for it) and the limits. Every
// assignment Start saves stands behind one disclosure, each model role whole as the model and agent editors name it
// (what it inherits, its account or rotation, processing, a window the owner set), local routing, the agents and the
// reviewers. Late reads (sources, catalog, preview) repaint the rows and notes in place. The disclosure
// opens by itself only when a note under the card starts asking to check the assignments, else it stays as the
// owner left it. The step reads the wizard's draft and writes nothing of it.
import { escapeHtmlAttr as escapeHtml, formatUsd2 } from './utils.js';
import { resolveModelRoleAssignments } from './model_role_values.js';
import { familyLabels, programRowsHtml } from './onboarding_agents_step.js';
import { saidMetaParts, sourcePresentation } from './harness_presentation.js';
import { fmt } from './i18n.js';
import { languageBlockHtml } from './settings_language.js';
import { apiConnections, apiProviderLabel, compoundSessionEffort, isLocalFilesystemSource, isSubscriptionSource, processingIntentLabel } from './route_editor_primitives.js';
import { kimiPayment, kimiCodeSource, kimiPinLabel } from './kimi_code_preset.js';
import { isHopscotchGlm, isHopscotchRow } from './hopscotch_preset.js';
import { apiRowKey, kimiRowEffort } from './agent_reasoning_facets.js';
import { computerLabel } from './computers.js';
import { effortLabel } from './effort_levels.js';
import { PACKET_ONLY_POOL_WARNING, packetOnlyReviewPool, reviewPoolRows } from './subagents_settings.js';

const trim = (value) => String(value || '').trim();
const lower = (text) => text.charAt(0).toLowerCase() + text.slice(1);
// A value that is a name, an address or a path alone comes as `{ raw }` and is shown as written, never translated; one that
// holds a name among the page's words is a finished phrase (`saidMetaParts`).
const rowsHtml = (rows) => rows.map(([label, value]) => `<div class="summary-kv"><strong>${escapeHtml(label)}</strong><span${value?.raw ? ' data-i18n-authored' : ''}>${escapeHtml(value?.raw ?? value)}</span></div>`).join('');
const INCLUDED_QUOTA = 'In Auto, Ouroboros tries accounts with subscription quota for the same model first.';
const CODEX_CREDITS = 'Where supported, it can then use available Codex credits for that model with your permission.';

export function subscriptionQuotaNote({ codex, fallback }) {
    const wait = fallback ? 'tries the Fallback models before waiting for the reset' : 'waits for the reset';
    return `${INCLUDED_QUOTA} ${codex ? `${CODEX_CREDITS} ` : ''}If no account can run the model, it ${wait}.`;
}
// The keys a draft can hold, in Accounts' words; a value beside the label replaces «configured», and so does what the
// provider said of a key it did not take (`keySaid`).
const KEY_ROWS = [['anthropicKey', 'Anthropic'], ['zaiKey', 'Z.ai (GLM)'], ['deepseekKey', 'DeepSeek'], ['minimaxKey', 'MiniMax'],
    ['aimlapiKey', 'AI/ML API'], ['cloudruKey', 'Cloud.ru'], ['openaiKey', 'OpenAI'], ['openrouterKey', 'OpenRouter']];
// A kind whose key's own note (the setup contract's field) says who routes its requests. Its field may stand folded in
// More options or stay empty beside a key added under Accounts: Summary says it once before Start while a key can send.
const ROUTING_NOTES = { aimlapi: 'AIMLAPI_API_KEY' };

function localArtifact(draft) {
    // The direct file wins even if the draft still holds a filename from a Hub repository.
    const source = trim(draft.LOCAL_MODEL_SOURCE);
    const filename = source && !isLocalFilesystemSource(source) ? trim(draft.LOCAL_MODEL_FILENAME) : '';
    return { source: filename ? `${source} / ${filename}` : source,
        name: (filename || source).split(/[\\/]/).filter(Boolean).at(-1) || '' };
}

const noteHtml = (attr, text) => `<div class="wizard-inline-note" ${attr}${text ? '' : ' hidden'}>${escapeHtml(text)}</div>`;

/**
 * The Summary step over the wizard's draft. `contract`: the setup contract (its model slots, provider profiles, local
 * routing choices and the step's words); `state`: the draft, read only; `consciousness`: that step (its row, and
 * Summary's lead where a first state is still to come); `localSlot(slot)`: the local runtime serves the role;
 * `accessLabel(mode)`: an Access level in words; `keyWords(key)`: a built-in key's choices in words; `keySaid(key)`:
 * what its provider answered instead of taking it, '' for a key that works or was saved; `reads()`: what the
 * wizard has read of this draft, `{ api, subscription, local, profile, connected, sources, draft, catalog, agents:
 * { snapshot, accountsKnown, catalogKnown, seats, loaded, previewError }, tiers }`; `accountsKnown` false: nobody read
 * which accounts are connected, so none shown is no "none"; `seats` maps an agent's id to its review seat (`reviewSeat`);
 * `loaded` false: the list is a placeholder its first preview has not answered (`previewError`: refused);
 * `tiers`: the kept old tier and the roles picked since (`{ tier, chosen }`), which Start fills as it shows (setupTiers).
 */
export function createSummaryStep({ contract = {}, state, consciousness, localSlot, accessLabel, keyWords, keySaid, reads }) {
    const slots = contract.modelSlots || [];
    const profiles = contract.providerProfiles || {};
    const meta = (contract.steps || []).find((step) => step.id === 'summary') || {};
    let open = false;   // the assignments, as the owner left them
    let shownNotes = {};

    // One model role as Start saves it. The route's effective lane decides: the local runtime, else the subscription
    // the full descriptor read names (whether or not it serves this setup), else the API source, always in words; a
    // profiled key by its own label (a Kimi key's says what pays), as Settings › Models says it.
    // `compact` keeps the source, the model and a pinned account: Main's row among the choices.
    function assignment(role, read, localName, compact = false) {
        const { slot, local, source, model, account, inherits, context, contextFrom, processing, inheritedProcessing } = role;
        const remote = source.startsWith('remote:'), subscription = !local && isSubscriptionSource(source);
        const [, engine, ...name] = remote ? source.split(':') : [];
        const connections = subscription ? [] : apiConnections(read.draft, profiles);
        const provider = subscription ? sourcePresentation(remote ? name.join(':') : source.slice(13), read.sources).label
            : kimiPayment(source, connections) ? apiProviderLabel(source, profiles, connections)
                : connections.find((entry) => entry.id === source)?.choiceLabel || apiProviderLabel(source, profiles);
        const facets = local ? (localName ? ['Local', { raw: localName }] : ['Local model'])
            : [remote && { raw: computerLabel(engine) }, source.includes('@') ? { raw: provider } : provider, { raw: model }];  // an added key is named by its owner
        if (subscription && (account || !compact)) facets.push(account ? fmt('Account: {name}', { name: account }) : 'Auto rotation');
        if (compact) return saidMetaParts(facets);
        facets.push(`Processing: ${processingIntentLabel(processing, inheritedProcessing, { helper: slot === 'fallback' })}`);
        if (context > 0) facets.push(`${context.toLocaleString('en-US')} tokens, ${contextFrom && subscription
            ? `window setting from ${contextFrom === 'main' ? 'Main' : 'Light'}` : 'set by you'}`);
        const from = slots.find((entry) => entry.slot === inherits)?.label.replace(/ Model$/, '') || 'Main';
        return saidMetaParts([inherits && `Uses ${from}`, ...facets]);
    }

    // A placeholder before the first successful preview carries no count or reviewer assignment.
    const unread = ({ agents }) => agents.loaded === false ? (agents.previewError ? 'Could not be prepared' : 'Being prepared') : '';

    function agentsValue(read) {
        const names = (harnesses) => familyLabels(harnesses, read.agents.snapshot, { catalogKnown: read.agents.catalogKnown }).join(', ');
        const count = (read.catalog?.items || []).length;
        const actors = unread(read) || `${count} Available subagent${count === 1 ? '' : 's'}`;
        const access = state.agentsConnected.length ? `${names(state.agentsConnected)} connected`
            : read.agents.accountsKnown === false ? 'accounts not checked' : 'API/local access only';
        const left = state.leftOut || [], without = state.skipSubscriptionPresets ? ' · agent defaults skipped' : left.length ? ` · no agents added for ${names(left)}` : '';
        return `${actors} · ${access}${without}`;
    }

    // Its seat's computer and account are what the Agents editor reads for the row (`read.agents.seats`): the pin shown
    // is the one the seat asks there, never the saved profile of another computer. A key or the local model names none.
    // A reviewer on a profiled key is named as a role on it is (Kimi's label says what pays), and its effort as the Agents editor
    // says it: Kimi names what it sends; Hopscotch GLM keeps the request distinct from the actual wire level.
    function reviewer(row, seat, connections) {
        const key = apiRowKey(row), kimi = kimiRowEffort(row, { connections });
        const connection = key && connections.find((entry) => entry.id === key.source);
        const requested = isHopscotchGlm(connection, key?.model);
        const label = key && (kimiPayment(key.source, connections) ? apiProviderLabel(key.source, profiles, connections)
            : isHopscotchRow(connection) && connection.choiceLabel);
        const name = label ? `${label} · ${key.model}`
            : seat?.target || row.route?.target_id || row.subagent_id;
        const effort = requested ? effortLabel(row.effort) || 'Auto'
            : !kimi ? effortLabel(compoundSessionEffort(row.route?.target_id)) || row.effort || 'Auto'
            : row.effort ? kimiPinLabel(kimi, row.effort) : kimi.fixed ? 'Fixed by the model' : 'Auto';
        const computer = seat?.engine ? fmt('Computer: {name}', { name: computerLabel(seat.engine) }) : `Computer: ${computerLabel('')}`;
        return saidMetaParts([{ raw: name }, ...(seat ? [computer, seat.pin ? fmt('Account: {name}', { name: seat.pin }) : 'Auto rotation'] : []),
            `${requested ? 'Requested effort' : 'Effort'}: ${effort}`, `Processing: ${processingIntentLabel(row.processing_preference, '')}`]);
    }

    function parts(read) {
        const connected = read.subscription && !read.api
            ? `${read.connected.filter((source) => state.agentsConnected.includes(source.credentialHarness))
                .map((source) => sourcePresentation(source.id, read.connected).label).join(', ')} subscription · no API key`
            : read.local && !read.api ? (profiles.local?.label || 'Local-first')
                : !read.api && read.agents.accountsKnown === false ? 'Not checked'
                    : profiles[read.profile]?.label || profiles.openrouter?.label || 'OpenRouter';
        const local = localArtifact(read.draft);
        // OPENAI_BASE_URL belongs to the built-in OpenAI key independently of which pair the compatible route selects.
        const legacyAddress = trim(read.draft.OPENAI_BASE_URL);
        const special = { openaiKey: legacyAddress ? fmt('configured for the legacy address {address}', { address: legacyAddress }) : '' };
        const plan = { zaiKey: trim(state.zaiPlan) === 'coding' ? 'coding plan' : '' };
        // GigaChat signs in with its authorization key, or without one with the user and password.
        const gigachat = trim(state.gigachatCredentials) ? 'gigachatCredentials' : trim(state.gigachatUser) && 'gigachatPassword';
        const keys = [...KEY_ROWS, [gigachat, 'GigaChat']].filter(([key]) => trim(state[key]))
            .map(([key, label]) => [label, saidMetaParts([special[key] || keySaid(key) || 'configured', plan[key], ...keyWords(key)])]);
        const roles = resolveModelRoleAssignments(read.draft, slots, localSlot, read.tiers).filter((role) => role.local || role.model);
        const main = roles.find((role) => role.slot === 'main');
        const usesSubscription = roles.some(({ local, source }) => !local && isSubscriptionSource(source));
        const connections = apiConnections(read.draft, profiles);
        const usesMembership = roles.some(({ local, source }) => !local && !isSubscriptionSource(source) && kimiCodeSource(source, connections));
        const fallback = roles.some((role) => role.slot === 'fallback');
        // Both wait for the reset, but a subscription's own pool is watched and continues by itself; a Kimi Code key is not
        // watched: the work waits for the owner's Try again (after the Fallback, where one is chosen).
        // Only the built-in Codex text route can use these credits. The wizard neither reads nor grants permission.
        const usesCodex = roles.some(({ local, source }) => !local && source === 'subscription:codex');
        const subscriptionWait = usesCodex ? subscriptionQuotaNote({ codex: true, fallback })
            : fallback ? 'Tries the Fallback, then waits for the reset' : 'Waits for the reset, then continues';
        const membershipWait = fallback ? 'Tries the Fallback, then waits for you to try again after the reset' : 'Waits for you to try again after the reset';
        const quotaWait = usesSubscription && usesMembership
            ? `Subscriptions: ${lower(subscriptionWait)}${usesCodex ? '' : '.'} Kimi Code key: ${lower(membershipWait)}`
            : usesMembership ? membershipWait : subscriptionWait;
        const routing = (contract.localRoutingModes || []).find((mode) => mode.value === state.localRoutingMode)?.label || 'Cloud models only';
        return {
            choices: [['Connected access', connected],
                ...(read.local ? [['Local source', { raw: local.source }]] : []),
                ...keys,
                ['Main model', main ? assignment(main, read, local.name, true) : 'None'],
                ['Access level', accessLabel(state.runtimeMode)],
                ...(trim(state.skillsRepoPath) ? [['Skills repo', { raw: trim(state.skillsRepoPath) }]] : []),
                ...consciousness.summaryRows()],
            limits: [...(!read.quota && (read.api || !read.subscription) ? [['Total API budget', formatUsd2(state.totalBudget)],
                ['Per-task API cap', formatUsd2(state.perTaskCostUsd)]] : []),
                ...(usesSubscription || usesMembership ? [['When quota runs out', quotaWait]] : [])],
            assignments: [...(read.local ? [['Local routing', routing]] : []),
                ...slots.map((slot) => [slot.slot === 'consciousness' ? 'Consciousness model' : slot.label.replace(/ Model$/, ''),
                    saidMetaParts(roles.filter((role) => role.slot === slot.slot).map((role) => assignment(role, read, local.name)), ' → ') || 'None']),
                ['Agents', agentsValue(read)],
                ['Reviewers', unread(read) || saidMetaParts(reviewPoolRows(read.catalog).map((row) => reviewer(row, read.agents.seats?.get(row.subagent_id), connections)), '; ')
                    || 'None — the main model reviews alone']],
        };
    }

    function assignmentNotes(read) {
        const recovery = !unread(read) && (state.skipSubscriptionPresets || state.leftOut?.length)
            ? 'Check the agents and reviewers above. Start saves them as shown.' : '';
        return { 'data-review-pool-warning': packetOnlyReviewPool(read.catalog) ? PACKET_ONLY_POOL_WARNING : '', 'data-recovery-note': recovery };
    }

    // The routing words of every kind an enabled, configured key of this draft serves, each once.
    const routingNotice = (read) => [...new Set(apiConnections(read.draft, profiles)
        .filter((entry) => entry.enabled && entry.configured && ROUTING_NOTES[entry.kind])
        .map((entry) => trim((contract.providerFields || []).find((field) => field.settingKey === ROUTING_NOTES[entry.kind])?.note)))]
        .filter(Boolean).join(' ');

    function rememberNotes(notes) {
        const startsAsking = Object.entries(notes).some(([attr, text]) => text && !shownNotes[attr]);
        shownNotes = notes;
        if (startsAsking) open = true;
        return startsAsking;
    }

    return {
        /** The step: its header, the card (the choices, the Skills node, the limits, the assignments' disclosure),
         * the notes that ask to check the assignments, and the staged Language control. */
        html() {
            const read = reads();
            const { choices, limits, assignments } = parts(read);
            const notes = assignmentNotes(read);
            rememberNotes(notes);
            return `
            <div class="step-header">
                <div>
                    <h2 class="step-title">${escapeHtml(meta.title || 'Review before launch')}</h2>
                    <p class="step-copy">${escapeHtml(consciousness.summaryLead() || meta.copy || '')}</p>
                </div>
            </div>${programRowsHtml()}
            <div class="summary-card">
                <div class="summary-card-rows" data-summary-part="choices">${rowsHtml(choices)}</div>
                <div data-starter-skills="row"></div>
                <div class="summary-card-rows" data-summary-part="limits">${rowsHtml(limits)}</div>
                <details class="ui-disclosure summary-assignments" data-summary-assignments${open ? ' open' : ''}>
                    <summary>Models, agents and reviewers</summary>
                    <div class="summary-card-rows" data-summary-part="assignments">${rowsHtml(assignments)}</div>
                </details>
            </div>
            ${noteHtml('data-tone="warn" data-review-pool-warning', notes['data-review-pool-warning'])}
            ${noteHtml('data-recovery-note', notes['data-recovery-note'])}
            ${noteHtml('data-routing-notice', routingNotice(read))}
            ${languageBlockHtml({ onboarding: true })}`;
        },
        /** The owner's open or close of the assignments is kept across renders. */
        bind(root) {
            const details = root.querySelector('[data-summary-assignments]');
            details?.addEventListener('toggle', () => { if (details.isConnected) open = details.open; });
        },
        /** Patch only the mounted Summary. The Language control and the disclosure retain their nodes. */
        refresh(root) {
            const details = root.querySelector('[data-summary-assignments]');
            if (!details) return;
            const read = reads();
            for (const [part, rows] of Object.entries(parts(read))) {
                const host = root.querySelector(`[data-summary-part="${part}"]`);
                if (host) host.innerHTML = rowsHtml(rows);
            }
            const notes = assignmentNotes(read);
            for (const [attr, text] of Object.entries(notes)) {
                const host = root.querySelector(`[${attr}]`);
                if (host && text !== shownNotes[attr]) Object.assign(host, { textContent: text, hidden: !text });
            }
            if (rememberNotes(notes)) details.open = true;
            const routing = root.querySelector('[data-routing-notice]'), said = routingNotice(read);
            if (routing && routing.textContent !== said) Object.assign(routing, { textContent: said, hidden: !said });
        },
    };
}
