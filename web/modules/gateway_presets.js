// Named Chat Completions gateways share the compatible key editor and its fixed-address checks.
import { HOPSCOTCH } from './hopscotch_preset.js';

const XINDU = {
    kind: 'openai-compatible', profile: 'xindu', choice: 'xindu', title: 'Xindu', label: 'Xindu',
    hint: 'Use the models available to your API key', baseUrl: 'https://xindu.xyz/v1', path: 'accounts/key/new/xindu',
    note: 'Create a key at <a href="https://xindu.xyz" target="_blank" rel="noopener noreferrer">xindu.xyz</a>.',
};
export const GATEWAYS = [HOPSCOTCH, XINDU];

export function gatewayPreset(row) {
    if (String(row?.kind ?? '').trim() !== 'openai-compatible') return null;
    const profile = String(row.profile ?? '').trim().toLowerCase();
    return GATEWAYS.find((gateway) => gateway.profile === profile) || null;
}

const TEST_RULE = 'Test makes one request with the first model chosen on this key. Provider charges may apply.';

export function gatewayFormCard(card, preset) {
    const fields = {
        api_key: { label: 'API key', placeholder: '...' },
        base_url: { help: `This is the fixed address for ${preset.title} keys.` },
    };
    return {
        ...card, title: preset.title, profile: preset.profile, lead: preset.hint,
        note: preset.note, more: preset.more,
        testNote: TEST_RULE,
        unsavedTestNote: `After Save, choose a model in Settings › Models. ${TEST_RULE}`,
        fields: card.fields.map((field) => ({ ...field, ...fields[field.rowField] })),
    };
}

export function gatewayDraftProblem(preset, baseUrl, apiKey) {
    if (String(baseUrl ?? '').trim() !== preset.baseUrl) return { field: 'base_url', message: `Use the ${preset.title} Base URL: ${preset.baseUrl}.` };
    return String(apiKey ?? '').trim() ? null : { field: 'api_key', message: `Enter your ${preset.title} API key.` };
}
