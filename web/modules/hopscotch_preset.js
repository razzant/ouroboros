import { CHOSEN_MODEL_TEST_PRIORITY } from './kimi_code_preset.js';

const MORE = `<details class="ui-disclosure" data-hopscotch-more><summary>More: effort, cache and Test order</summary>
    <p class="settings-card-note">For GLM-5.3 and GLM-5.3-Flash we omit cache markers and send Low for None or Minimal, High for Medium, and Max for X-High or Ultra. For other models we shorten one-hour markers to five minutes, even with your own provider key.</p>
    <p class="settings-card-note">Test looks in this order: ${CHOSEN_MODEL_TEST_PRIORITY} The result names the model tested, for example <code>z-ai/glm-5.3</code>.</p>
</details>`;

// Hopscotch (#5878): one key for models of several providers, saved as an OpenAI Compatible key of this profile at its
// fixed address. What its requests need beyond that is the server's (ouroboros/hopscotch.py); this is its form.
export const HOPSCOTCH = {
    kind: 'openai-compatible', profile: 'hopscotch', choice: 'hopscotch', title: 'Hopscotch', label: 'Hopscotch',
    hint: 'One key for models of several providers', baseUrl: 'https://api.hopscotchlabs.ai/v1', path: 'accounts/key/new/hopscotch',
    note: 'Create a key at <a href="https://platform.hopscotchlabs.ai/keys" target="_blank" rel="noopener noreferrer">platform.hopscotchlabs.ai</a>.',
    more: MORE,
};
