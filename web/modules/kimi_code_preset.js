import { EFFORT_SCALE, effortLabel } from './effort_levels.js';
import { KIMI_PAYG, isKimiPaygRow } from './kimi_payg_preset.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

// Kimi (#5769): one entry offers two plans, each an OpenAI Compatible key of its own profile, address and key type. The
// plan is chosen while a key is new; a saved key keeps its profile, and nothing moves work from one plan to the other.
// Membership endpoint: Kimi Code's Hermes guide (read 2026-12-09). What each plan includes changes, so the note links it.
export const KIMI_CODE = {
    kind: 'openai-compatible', profile: 'kimi-code', title: 'Kimi Code', label: 'Kimi Code', plan: 'Membership', pay: 'membership key',
    baseUrl: 'https://api.kimi.ai/coding/v1', path: 'accounts/key/new/kimi-code',
    note: 'Uses your Kimi Code membership and its usage limits.',
};
export const KIMI_PLANS = [KIMI_CODE, KIMI_PAYG];
/** The one Kimi entry of Add key, More providers, setup and search. A new key starts on Membership, which charges nothing per token. */
export const KIMI = { title: 'Kimi', hint: 'Membership or pay as you go', choice: 'kimi', profile: KIMI_CODE.profile, path: KIMI_CODE.path };
export const kimiPlan = (profile) => KIMI_PLANS.find((plan) => plan.profile === profile) || null;

export const KIMI_CODE_PAY = KIMI_CODE.pay;
export const isKimiCodeRow = (row) => String(row?.kind ?? '').trim() === KIMI_CODE.kind
    && String(row?.profile ?? '').trim().toLowerCase() === KIMI_CODE.profile;
/** The plan of a saved row or a connection (`apiConnections`), or null for any other key. */
export const kimiRowPlan = (row) => (isKimiCodeRow(row) ? KIMI_CODE : isKimiPaygRow(row) ? KIMI_PAYG : null);
export const kimiCodeSource = (id, connections = []) => (connections || []).some((row) => row?.id === id && isKimiCodeRow(row));
export const kimiPayment = (source, connections) => kimiRowPlan((connections || []).find((key) => key?.id === source))?.pay || '';

/** A Kimi profile's effort rules as the server publishes them (setup contract `providerProfiles['openai-compatible']
 *  .kimiEffort`, from kimi_code.py and kimi_payg.py): `tiers` maps the common scale to Kimi's levels; `adjustable` and
 *  `fixed` list model IDs, `default` covers the rest ('generic': the common scale). Null without them. */
export function kimiEffortRules(providerProfiles, profile) {
    const rules = providerProfiles?.['openai-compatible']?.kimiEffort;
    const own = rules?.profiles?.[profile];
    return own && rules.tiers && typeof rules.tiers === 'object' ? { ...own, tiers: rules.tiers } : null;
}

/** What a Kimi key (`connection.effort`) does with `model`'s effort, by the server's rules: null where the common scale
 *  applies; else `fixed`, or the `levels` it sends, each with the stored tier that sends it, and `level(tier)`. The
 *  model is matched as the request names it, exactly; a model name never makes a key Kimi's. The levels stand in the
 *  common scale's order (effort_levels.js `EFFORT_SCALE`), whatever order the table's keys arrive in: each is stored as
 *  the tier of its own name, else as the lowest tier that sends it. */
export function kimiEffort(connection, model) {
    const rules = connection?.effort, id = String(model ?? '').trim();
    if (!rules || !id) return null;
    const own = (list) => Array.isArray(list) && list.includes(id);
    const kind = own(rules.fixed) ? 'fixed' : own(rules.adjustable) ? 'adjustable' : rules.default;
    if (kind === 'fixed') return { fixed: true, levels: [], level: () => '' };
    if (kind !== 'adjustable') return null;
    const sent = new Map(Object.entries(rules.tiers).map(([tier, level]) => [tier, String(level)]));
    const scale = EFFORT_SCALE.filter((tier) => sent.has(tier));
    const levels = [...new Set(scale.map((tier) => sent.get(tier)))].map((value) => ({ value,
        tier: scale.find((tier) => tier === value && sent.get(tier) === value) || scale.find((tier) => sent.get(tier) === value) }));
    return { fixed: false, levels, level: (tier) => sent.get(tier) || '' };
}

/** A saved effort `pin` on a Kimi row (`kimiEffort`) as Agents and Setup's Summary say it: the level it sends where it
 *  is one of the levels offered, else the pin kept in view with what its call does (`Medium (saved; sends High)`). */
export function kimiPinLabel(effort, pin) {
    if (effort.levels.some((item) => item.tier === pin)) return effortLabel(effort.level(pin));
    const sent = effort.level(pin);
    return `${effortLabel(pin)} (saved; ${effort.fixed ? 'fixed by model' : sent ? `sends ${effortLabel(sent)}` : 'not offered'})`;
}

const link = (href, text) => `<a href="${href}" target="_blank" rel="noopener noreferrer">${text}</a>`;
// One neutral fact on the key's card: where the key comes from and what Kimi's terms say of its use. Price and quota stay unknown.
const NOTES = {
    [KIMI_CODE.profile]: `Create a membership key in ${link('https://www.kimi.com/code/console', 'Kimi Code Console')}. Models and context windows depend on your plan: `
        + `${link('https://www.kimi.com/code/docs/en/kimi-code/models.html', 'Kimi’s model guide')} lists them; set the exact Window in Models if needed. `
        + `Kimi’s ${link('https://www.kimi.com/code/docs/en/kimi-code/community-guidelines.html', 'official terms')} cover personal interactive use only and exclude non-interactive automation. `
        + 'The key draws on your membership: price and remaining quota are unknown. If its usage limit is reached, work waits (a Fallback you chose goes first) and you try again after the reset. Low effort still reasons.',
    [KIMI_PAYG.profile]: `Create a key in ${link('https://platform.kimi.ai/console/api-keys', 'Kimi Open Platform')}. Usage is billed per token. Kimi Code membership keys do not work here. Low effort still reasons.`,
};
const FIELDS = {
    [KIMI_CODE.profile]: { key: { label: 'Membership key', placeholder: 'sk-kimi-...' }, help: 'This is the fixed address for Kimi Code membership keys.',
        lead: 'Connect your Kimi Code membership key.', missing: 'Enter your Kimi Code membership key.', example: 'k3.1-pro', what: 'membership key', cost: 'on your membership' },
    [KIMI_PAYG.profile]: { key: { label: 'Open Platform API key', placeholder: 'sk-...' }, help: 'This is the fixed address for pay-as-you-go keys.',
        lead: 'Connect your Kimi Open Platform API key.', missing: 'Enter your Kimi Open Platform API key.', example: 'kimi-k3.1-pro', what: 'key', cost: 'billed per token' },
};

export const CHOSEN_MODEL_TEST_PRIORITY = 'the Main chat’s composer, the roles in Settings › Models with the Fallback models, switched-on saved '
    + 'API agents (only those marked Reviewer while Delegation is off), then Second check.';
export const CHOSEN_MODEL_TEST_SETUP_HINT = 'Choose its model on the Models step. Test it after Start, in Settings → Accounts and keys.';

/** What a profiled key's form says of its Test. Before the save there is no Test: the key page says what comes next
 *  (`unsavedTestNote`), setup's row where to test it (`unsavedTestHint`). `testNote` stands beside a saved key's Test,
 *  which sends the first model on this key in the server's order (llm_probe.profile_test_model, CLIENT_CONTRACT §4):
 *  Main's composer, the Models roles with the Fallback chains, switched-on saved API agents (only marked Reviewers
 *  while Delegation is off), then Second check. */
const chosenModelTest = (own) => ({
    testNote: `Test makes one request ${own.cost} with the first model chosen on this ${own.what}, for example <code>${own.example}</code>, `
        + `looking in this order: ${CHOSEN_MODEL_TEST_PRIORITY} The result names the model tested.`,
    unsavedTestNote: `After Save, choose a model in Settings › Models. Test makes one request ${own.cost} with the first model chosen on this ${own.what}.`,
    unsavedTestHint: CHOSEN_MODEL_TEST_SETUP_HINT,
});

/** A Kimi key's form in setup's card and on its own key page: its card under the plan's words, profile and notes. */
export function kimiFormCard(card, plan) {
    const own = FIELDS[plan.profile];
    return { ...card, title: plan.title, profile: plan.profile, plan, lead: own.lead, note: NOTES[plan.profile],
        ...chosenModelTest(own),
        fields: card.fields.map((field) => ({ ...field, ...(field.rowField === 'api_key' ? own.key : {}), ...(field.rowField === 'base_url' ? { help: own.help } : {}) })) };
}

/** The Plan of a Kimi key, one strip (docs/DESIGN.md §3) at the head of its form: a new key's choice, a saved key's held. */
export function kimiPlanHtml(plan, { id, held = false } = {}) {
    const options = KIMI_PLANS.map((each) => `<button type="button" class="ui-segment${each === plan ? ' active' : ''}" data-kimi-plan-value="${each.profile}"`
        + ` aria-pressed="${each === plan}"${held ? ' disabled' : ''}>${each.plan}</button>`).join('');
    return `<div class="form-field ui-field" data-kimi-plan>
        <label>Plan</label>
        <div class="ui-segment-group" role="group" aria-label="${escapeHtml(`${KIMI.title} plan`)}" aria-describedby="${id}-note">${options}</div>
        <div class="ui-field-help" id="${id}-note">${held ? 'A saved key keeps its plan. For the other, add another Kimi key.' : plan.note}</div></div>`;
}

/** What a Kimi draft lacks before a Test or a save sends anything (`qwenCloudDraftProblem`'s shape), or null. */
export function kimiDraftProblem(plan, baseUrl, apiKey) {
    if (String(baseUrl ?? '').trim() !== plan.baseUrl) return { field: 'base_url', message: `Use the ${plan.title} Base URL: ${plan.baseUrl}.` };
    return String(apiKey ?? '').trim() ? null : { field: 'api_key', message: FIELDS[plan.profile].missing };
}
