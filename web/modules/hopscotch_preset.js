import { CHOSEN_MODEL_TEST_PRIORITY, CHOSEN_MODEL_TEST_SETUP_HINT } from './kimi_code_preset.js';

// Hopscotch (#5878): one key for models of several providers, saved as an OpenAI Compatible key of this profile at its
// fixed address. What its requests need beyond that is the server's (ouroboros/hopscotch.py); this is its form.
export const HOPSCOTCH = {
    kind: 'openai-compatible', profile: 'hopscotch', choice: 'hopscotch', title: 'Hopscotch', label: 'Hopscotch',
    hint: 'One key for models of several providers', baseUrl: 'https://api.hopscotchlabs.ai/v1', path: 'accounts/key/new/hopscotch',
};

export const isHopscotchRow = (row) => String(row?.kind ?? '').trim() === HOPSCOTCH.kind
    && String(row?.profile ?? '').trim().toLowerCase() === HOPSCOTCH.profile;
const ZAI_MODELS = ['z-ai/glm-5.3', 'z-ai/glm-5.3-flash'];  // ouroboros/hopscotch.py
export const isHopscotchGlm = (row, model) => isHopscotchRow(row) && ZAI_MODELS.includes(model);

const FIELDS = {
    api_key: { label: 'API key', placeholder: '...' },
    base_url: { help: 'This is the fixed address for Hopscotch keys.' },
};
const TEST_RULE = 'Test makes one request with the first model chosen on this key. Provider charges may apply.';
const MORE = `<details class="ui-disclosure" data-hopscotch-more><summary>More: effort, cache and Test order</summary>
    <p class="settings-card-note">For GLM-5.3 and GLM-5.3-Flash we omit cache markers and send Low for None or Minimal, High for Medium, and Max for X-High or Ultra. For other models we shorten one-hour markers to five minutes, even with your own provider key.</p>
    <p class="settings-card-note">Test looks in this order: ${CHOSEN_MODEL_TEST_PRIORITY} The result names the model tested, for example <code>${ZAI_MODELS[0]}</code>.</p>
</details>`;

/** A Hopscotch key's form on its own key page, and in setup's card once saved. */
export const hopscotchFormCard = (card) => ({
    ...card, title: HOPSCOTCH.title, profile: HOPSCOTCH.profile, lead: HOPSCOTCH.hint,
    note: 'Create a key at <a href="https://platform.hopscotchlabs.ai/keys" target="_blank" rel="noopener noreferrer">platform.hopscotchlabs.ai</a>.',
    testNote: TEST_RULE, unsavedTestHint: CHOSEN_MODEL_TEST_SETUP_HINT,
    unsavedTestNote: `After Save, choose a model in Settings › Models. ${TEST_RULE}`,
    more: MORE,
    fields: card.fields.map((field) => ({ ...field, ...FIELDS[field.rowField] })),
});

/** What a Hopscotch draft lacks before a Test or a save sends anything (`kimiDraftProblem`'s shape), or null. */
export function hopscotchDraftProblem(baseUrl, apiKey) {
    if (String(baseUrl ?? '').trim() !== HOPSCOTCH.baseUrl) return { field: 'base_url', message: `Use the Hopscotch Base URL: ${HOPSCOTCH.baseUrl}.` };
    return String(apiKey ?? '').trim() ? null : { field: 'api_key', message: 'Enter your Hopscotch API key.' };
}
