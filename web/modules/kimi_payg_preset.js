export const KIMI_PAYG = {
    kind: 'openai-compatible', profile: 'kimi-payg', title: 'Kimi Open Platform', label: 'Kimi Open Platform · PAYG',
    baseUrl: 'https://api.moonshot.ai/v1', path: 'accounts/key/new/kimi-payg', hint: 'Use your Kimi Open Platform API key',
};

export const isKimiPaygRow = (row) => String(row?.kind ?? '').trim() === KIMI_PAYG.kind
    && String(row?.profile ?? '').trim().toLowerCase() === KIMI_PAYG.profile;
export const kimiPaygUrl = (value) => String(value ?? '').trim() === KIMI_PAYG.baseUrl;

export const kimiPaygFormCard = (card) => ({
    ...card, title: KIMI_PAYG.title, profile: KIMI_PAYG.profile,
    note: 'Create a key in <a href="https://platform.kimi.ai/console/api-keys" target="_blank" rel="noopener noreferrer">Kimi Open Platform</a>. Usage is billed per token. Kimi Code membership keys do not work here. For K3, the request uses Low, High or Max; Low still reasons.',
    unsavedTestHint: 'Choose its model on the Models step. Test it after Start, in Settings → Accounts and keys.',
    testNote: 'Choose a model on this key in Settings › Models, for example <code>kimi-k3.1-pro</code>. Test sends one short request. Provider charges may apply.',
    fields: card.fields.map((field) => ({ ...field,
        ...(field.rowField === 'api_key' ? { label: 'Open Platform API key' } : {}),
        ...(field.rowField === 'base_url' ? { help: 'This address is for pay-as-you-go keys.' } : {}),
    })),
});

export function kimiPaygDraftProblem(baseUrl, apiKey) {
    if (!kimiPaygUrl(baseUrl)) return { field: 'base_url', message: `Use the Kimi Open Platform Base URL: ${KIMI_PAYG.baseUrl}.` };
    return String(apiKey ?? '').trim() ? null : { field: 'api_key', message: 'Enter your Kimi Open Platform API key.' };
}
