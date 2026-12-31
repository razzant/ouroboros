// Kimi Open Platform, the pay-per-token plan of the one Kimi entry (kimi_code_preset.js holds the entry, both forms and notes).
export const KIMI_PAYG = {
    kind: 'openai-compatible', profile: 'kimi-payg', title: 'Kimi Open Platform', label: 'Kimi Open Platform', plan: 'Pay as you go', pay: 'pay as you go',
    baseUrl: 'https://api.moonshot.ai/v1', path: 'accounts/key/new/kimi-payg', note: 'Billed per token on Kimi Open Platform.',
};

export const isKimiPaygRow = (row) => String(row?.kind ?? '').trim() === KIMI_PAYG.kind
    && String(row?.profile ?? '').trim().toLowerCase() === KIMI_PAYG.profile;
export const kimiPaygUrl = (value) => String(value ?? '').trim() === KIMI_PAYG.baseUrl;
