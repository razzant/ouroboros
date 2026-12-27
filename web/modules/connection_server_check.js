// What a private compatible key says of the server at its address, when it offers the consent box and what it asks only
// of Ollama: one place for both hosts of a key's form (Settings' key page, the first-run wizard's rows). The words are
// composed from typed facts: the saved ones (`_meta.connections[].unidentified`, ouroboros/llm_ollama_guard.py
// `connection_facts`) and a Test's own answer (`code`). Nothing here compares versions: the backend says which Ollama is
// too old (`update_to`).
// docs/DESIGN.md §7 Accounts; docs/CLIENT_CONTRACT.md §4.
import { fmt } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const RISK = 'A server that does not show which program it runs may shorten a long conversation without saying so.';
const HOLD = "Ouroboros rechecks the server before sending a message. If it can't identify the server software, it won't send the message there. If that happens, allow access to GET /api/version or use another connection.";
const NEEDS = 'A request goes to one only with your consent.';
const PRIOR = 'This key may send to one: its server is on record answering a request before this check existed.';
const DRAFT = "Server details for the saved address don't apply here.";
const UNREADABLE = 'What earlier checks stored about this address could not be read; its stored facts are unknown until it can be.';
/** The stored word for a consent explicitly withdrawn where a launch environment holds one; every reader
 *  takes it for no consent (pairs `ouroboros/llm_ollama_guard.py` `CONSENT_REVOKED`). */
export const CONSENT_REVOKED = 'revoked';

/** The Test answers (`ProviderTestResponse.code`) that name why the check sent nothing, with the chip the key's head wears. */
const WITHHELD = {
    ollama_guard_consent: 'Needs your consent',
    ollama_guard_held: 'Ollama was seen at this address',
    ollama_guard_unavailable: 'Ollama needs an update',
};
export const CONSENT_CODE = 'ollama_guard_consent';
export const guardCode = (result) => (Object.hasOwn(WITHHELD, result?.code) ? result.code : '');
export const guardChip = (code) => WITHHELD[code] || '';

const day = (iso) => {
    const when = new Date(iso || '');
    return Number.isFinite(when.getTime()) ? ` on ${when.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}` : '';
};
const named = (fact) => Boolean(fact?.checked?.type) && fact.checked.type !== 'unknown';

/**
 * A private key's note: Ollama read at its address (any key's, so it never says whose server it is), what this key's own
 * last check identified, then what follows. `state` names the server as known: `unchecked`, `unconfirmed` (no program
 * named), `identified`, `update` (this check named an Ollama the backend says is too old), `held` (Ollama was seen at the
 * address; a fresh check that finds no program withholds that request regardless of consent), `draft`
 * (`moved`: the address typed is not the one the facts speak of). '' for a key the check does not concern.
 */
export function serverNote(entry, { moved = false } = {}) {
    const fact = entry?.unidentified;
    if (!fact) return { state: '', text: '', admission: '' };
    if (moved) return { state: 'draft', text: DRAFT, admission: '' };
    if (fact.evidence === 'unreadable') {  // the stored facts defer; what the settings themselves prove still shows
        const standing = fact.admission || '';
        return { state: 'unchecked', admission: standing,
            text: `${UNREADABLE} ${standing === 'consent' ? RISK : `${RISK} ${NEEDS}`}` };
    }
    const { checked, ollama } = fact;
    const last = checked?.type;
    const own = last === 'ollama';
    const shown = (row) => (row?.version ? ` ${row.version}` : '');
    const admission = fact.admission || '';
    const at = `at the last recorded check${day(checked?.observed_at)}`;
    if (own && checked.update_to) {
        return { state: 'update', admission, text: `Identified as Ollama${shown(checked)} ${at}. That version can silently truncate history. If a fresh check still finds an unsupported Ollama version, Ouroboros won't send your message there. If that happens, update Ollama to ${checked.update_to} or later, or use another connection.` };
    }
    const seen = ollama && !own ? `Ollama${shown(ollama)} was seen at this address${day(ollama.observed_at)}.${ollama.update_to
        ? ` That version can silently truncate history; if it is still running here, update Ollama to ${ollama.update_to} or later.` : ''}` : '';
    const type = named(fact) ? `Identified as ${own ? 'Ollama' : last}${shown(checked)} ${at}.`
        : last ? `Server type not confirmed ${at}.` : '';
    const next = named(fact) ? '' : ollama ? HOLD
        : admission === 'consent' ? RISK : admission === 'prior' ? `${RISK} ${PRIOR}` : `${RISK} ${NEEDS}`;
    const state = named(fact) ? 'identified' : ollama ? 'held' : last ? 'unconfirmed' : 'unchecked';
    return { state, admission, text: [seen, type, next].filter(Boolean).join(' ') };
}

/** Whether a consent can matter to the facts' server: private, naming no program, and no Ollama seen at its address. */
export const consentMatters = (fact) => Boolean(fact) && !named(fact) && !fact.ollama;
/** Whether the key is asked what only Ollama hears: its last check found Ollama, or named no program at an address where
 *  Ollama was seen. A request that does not go to Ollama's own API carries none of it. */
const onOllama = (fact) => (named(fact) ? fact.checked.type === 'ollama' : Boolean(fact?.ollama));

/**
 * The key's consent box, its note and the field asked only of Ollama, painted from what is known now: `entry` the
 * saved facts of the key, `moved` that the address typed differs from the one they speak of, `outcome` what a Test of
 * this draft was withheld for (`guardCode`; it stays until the address changes). The box is offered by that Test when it
 * asked for the consent, else by the facts, and while it is ticked, to be withdrawn; a Test that found a hold or an old
 * Ollama takes the offer back, since no consent lifts either.
 */
export function paintServerCheck(scope, { entry = null, moved = false, outcome = '' } = {}) {
    const label = scope.querySelector('.accounts-key-consent');
    const box = scope.querySelector('[data-connection-consent]');
    // While an applied consent is being withdrawn on the unmoved address the box stays visible: a pending
    // withdrawal must be seen, and reversible, until Save lands it (the reload flips `applied` to '0').
    const withdrawing = !outcome && !moved && box?.dataset.applied === '1';
    const reason = outcome === CONSENT_CODE ? 'test' : !outcome && !moved && consentMatters(entry?.unidentified) ? 'facts'
        : box?.checked || withdrawing ? 'ticked' : '';
    if (label) {
        label.hidden = !reason;
        if (reason) label.dataset.consentOffer = reason; else delete label.dataset.consentOffer;
    }
    const ollama = scope.querySelector('[data-connection-ollama]');
    if (ollama) ollama.hidden = moved || !onOllama(entry?.unidentified);
    const note = scope.querySelector('[data-connection-unidentified]');
    if (!note) return;
    const { state, text, admission } = serverNote(entry, { moved });
    Object.assign(note, { textContent: text, hidden: !text });
    for (const [name, value] of [['serverState', state], ['admission', admission]]) {
        if (text && value) note.dataset[name] = value; else delete note.dataset[name];
    }
}

/** A key's consent box as read: ticked while the stored consent covers the address it was read with. It keeps that reading
 *  twice: `applied`, what is stored (a host that shows a draft re-bases it onto what it saved), and `mounted`, the draft as it
 *  was read, which the draft's own edits are read against. */
export function restoreConsent(box, { stands, url }) {
    box.checked = Boolean(stands);
    const word = stands ? '1' : '0';
    Object.assign(box.dataset, { applied: word, appliedUrl: url, mounted: word, mountedUrl: url });
}

/** A new address was typed: the box stands for the address shown, so it is ticked only while that is the stored one. */
export function retargetConsent(box, url) {
    box.checked = box.dataset.applied === '1' && url === box.dataset.appliedUrl;
}

/** The box as an edit, `null` while it stands as read. Ticked, it names the address shown (`url`, as it is saved); cleared,
 *  a consent that stood is withdrawn (`''`). `against` is the reading it is an edit of: what is stored (`applied`, the
 *  default: what a Test adds to it) or the draft as it was read (`mounted`: what the draft says next). */
export function consentEdit(box, url, against = 'applied') {
    if (!box) return null;
    const stood = box.dataset[against] === '1';
    if (box.checked) return stood && url === box.dataset[`${against}Url`] ? null : url;
    return stood ? '' : null;
}

/** A test's outcome, then the `caution` of a request that reached `/v1` on a server which named no program, whatever the
 *  outcome. The server's reasons are closed sentences, translated as such; one that names an address, a file or a model (a
 *  private server, the trust bundle, `… returned a different model: x`) is shown as it came. */
function testOutcomeText(result = {}) {
    const caution = String(result?.caution || '').trim();
    if (result?.ok === true) return caution ? `Works. ${caution}` : 'Works';
    const reason = String(result?.error || '').trim(), quoted = /[\\/]|: \S+$/.test(reason);
    const failed = reason ? `Not ready — ${quoted ? '{reason}' : reason}` : 'Not ready';
    const said = caution ? `${failed}${/[.!?]$/.test(reason) ? '' : '.'} ${caution}` : failed;
    return quoted ? fmt(said, { reason }) : said;
}

/** A test's line: its outcome, then the model named by the server for a dispatched Kimi or Hopscotch Test (`ProviderTestResponse.model`). */
export function providerTestStatusText(result = {}) {
    const model = typeof result?.model === 'string' ? result.model.trim() : '';
    return model ? `${testOutcomeText(result)} · ${fmt('model tested: {model}', { model })}` : testOutcomeText(result);
}

/** Its tone: a passed test that reached a server which named no program is a warning, not a plain success; a request the
 *  check withheld (`code`) is a decision for its owner, not a provider failure. */
export const providerTestTone = (result) => (result?.ok === true ? (result.caution ? 'warn' : 'ok') : guardCode(result) ? 'warn' : 'danger');

/** A failed request reads "Not ready"; only the server's typed refusal adds its own controlled reason. */
export function providerTestNetworkErrorStatus(error) {
    if (error?.status === 409 && ['launch_rows_changed', 'settings_unreadable'].includes(error.body?.code)) {
        return `Not tested. ${error.body.error}`;
    }
    const body = error?.status === 400 && error?.body;
    return ['masked_key_endpoint_changed', 'duplicate_connection_name'].includes(body?.code)
        ? providerTestStatusText(body) : 'Not ready';
}

/** A Test's result line as a host keeps it: words, tone and the typed code the check withheld for (''). */
export const testVerdict = (data) => ({ text: testOutcomeText(data), tone: providerTestTone(data), code: guardCode(data) });

/** What a draft's Test says of its box next: the code it was withheld for, none when it passed on a server that named its
 *  program, and what stood before when it failed otherwise or passed on a caution (the consent still matters). */
export const nextOutcome = (answered, before = '') => guardCode(answered) || (answered?.ok === true && !answered.caution ? '' : before);

/** The code on the result node: the stable hook of what the check withheld for. */
export function markTestCode(node, code) {
    if (!node) return;
    if (code) node.dataset.testCode = code; else delete node.dataset.testCode;
}

/** Head chip for `Settings → Accounts and keys` list rows (whole-row doors; no disclosure inside). */
export function keyHeadChip({ fixed = false, test = null, configured = false, refused = null } = {}) {
    if (refused && typeof refused === 'object') {
        if (fixed) return { text: 'Set by your organization · Refusing', tone: 'warn' };
        if (test) return { text: test.text, tone: test.tone === 'ok' ? 'ok' : 'warn' };
        const code = Number.isInteger(refused.status_code) ? ` · HTTP ${refused.status_code}` : '';
        return { text: `Refusing${code}`, tone: 'warn' };
    }
    if (fixed) return { text: 'Set by your organization', tone: 'neutral' };
    if (test && test.tone !== 'ok') return { text: test.text, tone: 'warn' };
    if (!configured) return { text: 'No key', tone: 'neutral' };
    return test ? { text: test.text, tone: 'ok' } : null;
}

/** Individual key page refusal banner (the provider's words, the route and its key are values: verbatim, never translated;
 *  no edit guidance for fixed org keys). */
export function keyRefusalBannerHtml(refused, fixed = false) {
    if (!refused || typeof refused !== 'object') return '';
    const status = Number.isInteger(refused.status_code) ? ' (HTTP {n})' : '';
    const words = String(refused.words || '').trim();
    const wordsSentence = words ? (/[.!?]$/.test(words) ? ' {words}' : ' {words}.') : '';
    const orgNote = fixed ? ' Managed by your organization — contact your administrator.' : '';
    const clearNote = fixed
        ? ' Clears automatically once requests succeed again.'
        : ' Clears automatically on the next accepted request or key update.';
    const details = [
        refused.failing_since ? fmt('Failing since: {time}', { time: refused.failing_since }) : '',
        Number.isInteger(refused.count) && refused.count > 0 ? `Refusals in this episode: ${refused.count}` : '',
        refused.model ? fmt('Route: {model}', { model: refused.model }) : '',
        Array.isArray(refused.upstream) && refused.upstream.length ? fmt('Upstream attempts: {attempts}',
            { attempts: refused.upstream.map((pair) => Array.isArray(pair) ? `${pair[0]} (${pair[1]})` : String(pair)).join(', ') }) : '',
    ].filter(Boolean);
    const fold = details.length
        ? `<details class="ui-disclosure" data-connection-refusal-details><summary>Details</summary><p class="settings-card-note settings-key-refusal">${escapeHtml(details.join(' · '))}</p></details>`
        : '';
    const said = fmt(`Last requests refused${status}.${wordsSentence}${orgNote}${clearNote}`, { n: refused.status_code, words });
    return `<div class="settings-card-note" data-connection-refusal><p class="ui-status settings-key-refusal" data-tone="warn">${escapeHtml(said)}</p>${fold}</div>`;
}
