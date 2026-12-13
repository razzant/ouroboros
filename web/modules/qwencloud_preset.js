// QwenCloud as an OpenAI Compatible key (issue #5018, idea by the issue's author). Add key offers it as one choice of
// Provider: the choice fills an unsaved key's name and the Singapore pay-as-you-go Base URL, both editable, adds the
// checks a Save or Test of that draft makes before anything is sent, and saves the key as an `openai-compatible` row
// with `profile: 'qwencloud'`. That word alone makes a key QwenCloud's, here and on the server (`ouroboros/qwencloud.py`):
// an address typed into any other compatible key keeps that key generic.
// Facts below are QwenCloud's own pages, read 2026-12-08: regions and keys
// https://docs.qwencloud.com/developer-guides/getting-started/regions, the Chat API
// https://docs.qwencloud.com/api-reference/chat/openai-chat and the model page of qwen3.8-flash.

const HOST = 'maas.qwencloudapi.com';
const REGIONS_DOC = 'https://docs.qwencloud.com/developer-guides/getting-started/regions';
const code = (text) => `<code>${text}</code>`;

/** The pay-as-you-go regions QwenCloud lists; a key works only in the region it was created in. The bare host is Singapore. */
export const QWENCLOUD_REGIONS = ['ap-southeast-1', 'cn-beijing', 'eu-central-1', 'cn-hongkong', 'ap-northeast-1', 'us-east-1'];

/** The choice on Add key: its Provider option and what it fills in a new key. */
export const QWENCLOUD = { choice: 'qwencloud', profile: 'qwencloud', title: 'QwenCloud', kind: 'openai-compatible', label: 'QwenCloud',
    baseUrl: `https://${QWENCLOUD_REGIONS[0]}.${HOST}/compatible-mode/v1` };

/** The words a key page shows under its form while it is QwenCloud's (they replace the generic compatible note). */
export const QWENCLOUD_NOTE = `QwenCloud pay-as-you-go. Create the API key in the same region as the Base URL: a key from another region is answered as an invalid key. For another region put its id in place of ${
    code(QWENCLOUD_REGIONS[0])}: ${QWENCLOUD_REGIONS.slice(1).map(code).join(', ')} (<a href="${REGIONS_DOC}" target="_blank" rel="noopener noreferrer">QwenCloud regions</a>). Token Plan keys use their own endpoint.`;

/** What Test needs for such a key, said in place of the common sentence: QwenCloud publishes no model list. */
export const QWENCLOUD_TEST_NOTE = `Before Test, save this key and enter its model ID, such as ${code('qwen3.8-flash')}, for a role in Settings › Models: `
    + 'QwenCloud publishes no model list. Provider charges may apply.';

/** Add key's Provider choices as `[value, title]`: QwenCloud right after OpenAI Compatible, the kind its key is saved as. */
export const withQwenCloudChoice = (cards) => cards.flatMap((card) => [[card.kind, card.title], ...(card.kind === QWENCLOUD.kind ? [[QWENCLOUD.choice, QWENCLOUD.title]] : [])]);

const PATHS = ['/compatible-mode/v1', '/compatible-mode/v1/'];

/** The listed region a Base URL names, or ''. One exact spelling set, the same as `ouroboros/qwencloud.py`'s
 * `is_qwencloud_payg`: `https` and a listed host in any letter case, nothing else in the authority (no port, empty
 * port, userinfo or trailing dot), the exact path with at most one final `/`, no `?` or `#`. No URL() normalizing. */
function paygHost(url) {
    const text = String(url ?? '').trim();
    const parts = /^([^:/?#]+):\/\/([^/?#]*)([^?#]*)$/.exec(text);
    if (!parts || /[^\x21-\x7e]/.test(text) || parts[1].toLowerCase() !== 'https' || !PATHS.includes(parts[3])) return '';
    const host = parts[2].toLowerCase();
    const region = host.endsWith(`.${HOST}`) ? host.slice(0, -HOST.length - 1) : '';
    return host === HOST || QWENCLOUD_REGIONS.includes(region) ? host : '';
}

/** Whether a Base URL is a listed pay-as-you-go region's (Token Plan's host is not): the server's own test of the
 * address a QwenCloud key may be saved at. */
export function isQwenCloudUrl(url) {
    return Boolean(paygHost(url));
}

/** Which pay-as-you-go endpoint a Base URL names, `https://<host>/compatible-mode/v1` with the host in lower case, or
 * '' (the server's `qwencloud_address`): one endpoint's spellings differ only by surrounding blanks, a final `/` and that
 * letter case. A QwenCloud key is saved at this form, the address its key is bound to and its requests go to. */
export function qwenCloudAddress(url) {
    const host = paygHost(url);
    return host ? `https://${host}/compatible-mode/v1` : '';
}

/**
 * Why a draft chosen as QwenCloud may not be saved or tested yet, as `{ field, message }` naming the field to fix, or
 * null. The address must be a listed pay-as-you-go region's `https://<region>.maas.qwencloudapi.com/compatible-mode/v1`
 * (the region's key is sent nowhere else), and the key must be there: QwenCloud has no keyless use.
 */
export function qwenCloudRefusal({ baseUrl = '', apiKey = '' } = {}) {
    if (!isQwenCloudUrl(baseUrl)) {
        return { field: 'base_url', message: `QwenCloud: enter a pay-as-you-go Base URL, https://<region>.${HOST}/compatible-mode/v1, where the region is ${
            QWENCLOUD_REGIONS.join(', ')}.` };
    }
    if (!String(apiKey).trim()) return { field: 'api_key', message: 'QwenCloud: enter the API key, created in the same region as the Base URL.' };
    return null;
}

/** Whether a saved row is a QwenCloud key: its `profile` word, as the server's `profile_of` reads it. */
export function isQwenCloudRow(row) {
    return String(row?.kind ?? '').trim() === QWENCLOUD.kind && String(row.profile ?? '').trim().toLowerCase() === QWENCLOUD.profile;
}

/**
 * What a QwenCloud key's draft (`profile`: chosen on Add key or saved so) lacks before it may be saved or tested, as
 * `{ field, message }`, or null; any other key has none of these checks. A saved key (`kept`: its stored key, not
 * retyped) whose endpoint changes travels only re-entered, since a key works in one region; the server refuses the
 * same Save (`QWENCLOUD_KEY_ADDRESS_CHANGED`).
 */
export function qwenCloudDraftProblem({ profile = false, kept = false, before = '', after = '', apiKey = '' } = {}) {
    if (!profile) return null;
    const said = qwenCloudRefusal({ baseUrl: after, apiKey });
    if (said) return said;
    return kept && qwenCloudAddress(after) !== qwenCloudAddress(before)  // the server's `key_move_profile`
        ? { field: 'api_key', message: 'QwenCloud: a key works only in the region it was created in. Enter the key for the new Base URL.' } : null;
}

/**
 * A sentence a failed Test of a QwenCloud key adds to its result (its server's `error` word), or ''. Without a chosen
 * model the server's own words already say what to choose; 'Invalid key' is a model request's answer.
 */
export function qwenCloudTestHint(result) {
    if (result?.ok !== false) return '';
    if (result.error === 'Invalid key') return 'A QwenCloud key works only in the region it was created in: check that the Base URL names that region.';
    if (result.error === 'Model unavailable') return 'Choose a model QwenCloud serves for this key in Models, then Test again.';
    return '';
}
