// Membership endpoint: Kimi Code's Hermes guide (read 2026-12-09). What each plan includes changes, so the note links it.
export const KIMI_CODE = {
    kind: 'openai-compatible', profile: 'kimi-code', title: 'Kimi Code', label: 'Kimi Code',
    baseUrl: 'https://api.kimi.ai/coding/v1', path: 'accounts/key/new/kimi-code', hint: 'Use your Kimi Code membership key',
};
const KIMI_CODE_TEST_NOTE = 'Save this membership key, then save a model on it for a role in Settings › Models, for example <code>k3.1-pro</code>. '
    + 'Test makes one request on your membership, with the model chosen on this key in the composer, otherwise a model saved for a role on it.';
// One neutral fact on the key's card: where the key comes from and what Kimi's terms say of its use. Price and quota stay unknown.
const link = (href, text) => `<a href="${href}" target="_blank" rel="noopener noreferrer">${text}</a>`;
const KIMI_CODE_NOTE = `Create a membership key in ${link('https://www.kimi.com/code/console', 'Kimi Code Console')}. Models and context windows depend on your plan: `
    + `${link('https://www.kimi.com/code/docs/en/third-party-tools/hermes.html', 'Kimi’s plan guide')} lists them; set the exact Window in Models if needed. `
    + `Kimi’s ${link('https://www.kimi.com/code/docs/en/kimi-code/community-guidelines.html', 'official terms')} cover personal interactive use only and exclude non-interactive automation. `
    + 'The key draws on your membership: price and remaining quota are unknown. If its usage limit is reached, work waits (a Fallback you chose goes first) and you try again after the reset.';
export const KIMI_CODE_PAY = 'membership key';
export const isKimiCodeRow = (row) => String(row?.kind ?? '').trim() === KIMI_CODE.kind
    && String(row?.profile ?? '').trim().toLowerCase() === KIMI_CODE.profile;
export const kimiCodeSource = (id, connections = []) => (connections || []).some((row) => row?.id === id && isKimiCodeRow(row));

// Shown by setup's rows in place of Test while a key is not saved: its Test takes a model saved for a role on that key.
const KIMI_CODE_SETUP_TEST_HINT = 'Choose its model on the Models step. Test it after Start, in Settings → Accounts and keys.';
// A Kimi Code key's form in setup's card and on its own key page: its card under Kimi's words, profile and notes.
export const kimiCodeFormCard = (card) => ({ ...card, title: KIMI_CODE.title, profile: KIMI_CODE.profile, note: KIMI_CODE_NOTE,
    testNote: KIMI_CODE_TEST_NOTE, unsavedTestHint: KIMI_CODE_SETUP_TEST_HINT, fields: card.fields.map((field) => ({ ...field,
    ...(field.rowField === 'api_key' ? { label: 'Membership key', placeholder: 'sk-kimi-...' } : {}),  // Kimi's documented prefix
    ...(field.rowField === 'base_url' ? { help: 'This is the fixed address for Kimi Code membership keys.' } : {}),
})) });
// What a Kimi Code draft lacks before a Test or a save sends anything, on its key page and in setup's card (`qwenCloudDraftProblem`'s shape).
export const kimiCodeDraftProblem = (apiKey) => (String(apiKey ?? '').trim() ? null : { field: 'api_key', message: 'Enter your Kimi Code membership key.' });
