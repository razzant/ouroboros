// The provider keys of setup's Accounts step: each field as it is drawn, and what the provider said of a key typed there.
// A typed key is asked about once its value is finished (pasted, its field left, a field or an option that travels with
// it changed, Continue pressed), never letter by letter: one short, paid request that saves nothing
// (`POST /api/providers/test`), once for each draft of the key. A key the install already holds is never asked about.
// Only the provider's own word that the key is wrong holds Continue. No network, no answer, a limit, no credits or a
// provider that is down holds nobody: the line under the field says which, and the person goes on (docs/DESIGN.md §7).
import { apiClient, withinRequestLifetime } from './api_client.js';
import { providerTestStatusText } from './connection_server_check.js';
import { fmt } from './i18n.js';
import { configuredApiProviders } from './route_editor_primitives.js';
import { isKeyMask } from './settings_controls.js';
import { PROVIDER_CARDS } from './settings_provider_cards.js';
import { errorWords, setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

// The probe answers with a closed list of reasons (ouroboros/llm_probe.py `controlled_probe_error`). This one alone says
// that the provider refused the key itself.
const WRONG = 'Invalid key';
// Where a provider has regions a key works only in its own: a good one is refused in the other as a wrong one is
// (MiniMax: "The API host and key vary by region and must match", github.com/MiniMax-AI/MiniMax-MCP).
const refused = ({ provider, regional }) => fmt(regional ? '{provider} rejected this key. Check the region, copy it again or clear it.'
    : '{provider} rejected this key. Copy it again or clear it.', { provider });
// The other reasons a newcomer meets, each in one sentence; one not listed here reads as a key's Test says it.
const SENTENCES = {
    'Could not reach provider': ({ provider }) => fmt('Could not reach {provider}', { provider }),
    'Timed out': ({ provider }) => fmt('{provider} did not answer', { provider }),
    'Rate limited': ({ provider }) => fmt('{provider} is limiting requests', { provider }),
    // Z.ai answers a key of its other plan as one without credits (ouroboros/llm_probe.py `BILLING_CREDIT_CODES`).
    'No credits': ({ planned }) => (planned ? 'This key has no credits on this plan' : 'This key has no credits'),
    'Provider unavailable': ({ provider }) => fmt('{provider} is down right now', { provider }),
    'Access denied': ({ provider }) => fmt('{provider} denied access', { provider }),
};

const text = (value) => String(value ?? '').trim();

function verdict(answer, row) {
    const reason = text(answer?.error);
    if (answer?.ok === true) return { state: 'works', tone: 'ok', text: providerTestStatusText(answer) };
    if (reason.startsWith(WRONG)) return { state: 'wrong', tone: 'danger', text: refused(row) };
    return { state: 'unknown', tone: 'warn', text: Object.hasOwn(SENTENCES, reason) ? SENTENCES[reason](row) : providerTestStatusText(answer) };
}

/** One provider field of the setup contract. A key's own carries the line of its answer. `fixed`: why the organization
 *  holds it read-only; `choices`: the strip that stands under a key (settings_provider_cards.js `createFlatKeyChoices`). */
export function providerFieldHtml({ id, label, placeholder, note, inputType }, { value = '', fixed = '', choices = '' } = {}) {
    const at = escapeHtml(id), type = inputType || 'password', key = type === 'password' && !fixed;
    return `
        <div class="field ui-field">
            <div class="field-label-row">
                <label for="${at}">${escapeHtml(label)}</label>
                ${fixed ? '' : `<button class="field-clear" data-clear="${at}" type="button" aria-label="Clear ${escapeHtml(label)}">Clear</button>`}
            </div>
            <input id="${at}" class="ui-control" type="${escapeHtml(type)}"${fixed || note ? ` aria-describedby="${at}-help"` : ''} placeholder="${escapeHtml(placeholder)}" value="${escapeHtml(value)}" autocomplete="off" spellcheck="false"${fixed ? ' readonly' : ''}>
            ${key ? `<div class="key-check" data-key-check="${at}" hidden><span class="ui-status" id="${at}-check" role="status"></span> <button class="key-check-again ui-hit-area" type="button" data-key-check-again hidden>Try again</button></div>` : ''}
            ${fixed || note ? `<div id="${at}-help" class="${fixed ? 'wizard-inline-note' : 'field-note ui-field-help'}" data-checker-field="${fixed ? '1' : ''}">${escapeHtml(fixed || note)}</div>` : ''}
            ${choices}
        </div>`;
}

/**
 * The answers about the keys typed in setup. `root` holds the fields for the page's life, however often they are drawn
 * again; `providerFields` is the setup contract's list; `saved` is what the install held when setup opened and `draft()`
 * what the form holds now, both by settings key; `elsewhere`: the kinds whose key this install sends to an address of its
 * own (`initialState.ownAddressKinds`), which the page does not show: an explicit Test alone sends such a key there;
 * `changed()` runs when a question goes out and when its answer is in; `settled()` when an edit of the form is finished
 * and every typed key is answered about, unless a press waits for that: it goes on by itself.
 */
export function createKeyChecks({ root, providerFields, saved, draft, elsewhere = [], changed = () => {}, settled = () => {},
    test = (body) => withinRequestLifetime((signal) => apiClient.providerTest(body, { signal })) }) {
    const rows = PROVIDER_CARDS.filter(({ kind }) => kind !== 'openai-compatible').map((card) => ({
        kind: card.kind, provider: card.title,
        regional: card.fields.some(({ rowField }) => rowField === 'region'), planned: card.fields.some(({ rowField }) => rowField === 'plan'),
        fields: card.fields.flatMap(({ settingKey, secret = false, credential = false }) => providerFields
            .filter((field) => field.settingKey === settingKey).map((field) => ({ ...field, secret, credential }))),
    }));
    const answers = new Map();  // kind → the last question about its key and what came of it: { asked, state, tone, text, done }
    const shown = new WeakMap();  // a drawn line → the answer it shows
    let waiting = null;  // the press of Continue or Review & start that goes on once the answers are in

    // What the provider would be asked now: the first way of signing in the form fills (GigaChat has two), the emptied
    // one before it, so that a key saved meanwhile does not answer for it, and the provider's options. Null without a key
    // typed here (the mask of a saved one is not) that makes this provider ready and switched on.
    function question(row, settings = draft()) {
        const at = row.fields.findIndex(({ secret, settingKey }) => secret && text(settings[settingKey])), key = row.fields[at];
        const typed = text(settings[key?.settingKey]);
        if (!key || typed === text(saved[key.settingKey]) || isKeyMask(key.settingKey, typed) || elsewhere.includes(row.kind)
            || !configuredApiProviders(settings).some(({ id }) => id === row.kind)) return null;
        const overrides = Object.fromEntries(row.fields.filter(({ secret, credential }, index) => index <= at || !(secret || credential))
            .map(({ settingKey }) => [settingKey, text(settings[settingKey])]));
        return { key, overrides, asked: JSON.stringify(overrides) };
    }

    // The answer about exactly the draft in the form; an edit back to a key already asked about finds it again.
    function answerTo(row, now = question(row)) {
        const held = answers.get(row.kind);
        return now && held?.asked === now.asked ? held : null;
    }

    function ask(row, { again = false } = {}) {
        const now = question(row), held = answerTo(row, now);
        if (!now || (held && (!again || held.state === 'asking'))) return held?.done;
        const mine = { asked: now.asked, state: 'asking', tone: 'muted', text: 'Checking…', again };
        answers.set(row.kind, mine);
        mine.done = test({ provider_id: row.kind, overrides: now.overrides }).then((answer) => verdict(answer, row),
            (error) => ({ ...errorWords(error, { authored: 'server' }), state: 'unknown', tone: 'warn',
                ...(error?.name === 'StateReadEnded' && { text: "Couldn't reach Ouroboros." }) })).then((said) => {
            if (answers.get(row.kind) !== mine) return;  // about a key replaced or cleared since
            answers.set(row.kind, { ...mine, ...said });
            changed();
            settle();
        });
        changed();
        return mine.done;
    }

    // What was said of connection `id`: the state of the answer about a key typed here, '' while there is none; every
    // other (saved, or a server or a named key with a Test of its own) counts as entered.
    const standing = (id) => {
        const row = rows.find(({ kind }) => kind === id), now = row && question(row);
        return now ? answerTo(row, now)?.state || '' : 'works';
    };
    const unanswered = () => rows.filter((row) => { const now = question(row); return now && (answerTo(row, now)?.state ?? 'asking') === 'asking'; });
    const settle = () => { if (!waiting && !unanswered().length) settled(); };
    const rowOf = (match) => rows.find(({ fields }) => fields.some(match));
    const finished = (row) => { if (row) void ask(row); };
    const typedInto = ({ target }) => rowOf(({ id }) => id === target?.id);
    root.addEventListener('input', (event) => { if (/^insertFrom(Paste|Drop)$/.test(event.inputType)) finished(typedInto(event)); });
    root.addEventListener('change', (event) => { finished(typedInto(event)); settle(); });
    root.addEventListener('click', ({ target }) => {
        const line = target?.closest?.('[data-key-check-again]')?.closest('[data-key-check]');
        const strip = target?.closest?.('[data-flat-key-choice]'), cleared = target?.closest?.('[data-clear]')?.dataset.clear;
        if (cleared) answers.delete(rowOf(({ id }) => id === cleared)?.kind);  // the same key typed again is asked about anew
        if (line) void ask(rowOf(({ id }) => id === line.dataset.keyCheck), { again: true });
        else if (strip) finished(rowOf(({ settingKey }) => settingKey === strip.dataset.flatKeyChoice));
    });

    return {
        /** Why Continue is held: the first key its provider refused, '' for none. */
        refusal() {
            const settings = draft();
            return rows.map((row) => answerTo(row, question(row, settings))).find((held) => held?.state === 'wrong')?.text || '';
        },
        /** Whether a press has to wait for a key typed here and not answered about yet. It asks what was not asked, and
         *  `press` runs when the answers are in, unless an edit or another press took its place meanwhile. Refused, the
         *  person goes on from that key: the pressed button is held and let the focus go. */
        holds(press) {
            const open = unanswered();
            waiting = open.length ? press : null;
            if (waiting) void Promise.all(open.map((row) => ask(row))).then(() => {
                if (waiting !== press) return;
                waiting = null;
                press();
                const wrong = rows.find((row) => answerTo(row)?.state === 'wrong'), at = document.activeElement;
                if (wrong && (!at || at === document.body || at.disabled)) root.querySelector(`[id="${question(wrong).key.id}"]`)?.focus();
            });
            return Boolean(waiting);
        },
        get waiting() { return Boolean(waiting); },
        /** The form was edited or drawn again: a press that waits was about another draft. */
        release() { waiting = null; },
        /** Whether "Configured" may stand for a ready API connection: a key typed here only once its provider answered it. */
        stands: (id) => standing(id) === 'works',
        /** Whether setup can run on one of the form's ready API connections, null without any: on a key typed here once its
         *  provider was asked and did not refuse it, as Continue goes on with it. */
        carries() {
            const ready = configuredApiProviders(draft());
            return ready.length ? ready.some(({ id }) => ['works', 'unknown'].includes(standing(id))) : null;
        },
        /** What Summary says of the key in `stateKey` in place of "configured"; '' for one that works or was saved. */
        said(stateKey) {
            const row = rowOf((field) => field.secret && field.stateKey === stateKey), now = row && question(row);
            const held = now && answerTo(row, now);
            return !now || held?.state === 'works' ? '' : held?.text || 'not checked';
        },
        /** Shows each answer under its key. The line stands from the key's first letter: nothing moves under the press that
         *  leaves the field. */
        paint() {
            const settings = draft();
            for (const row of rows) {
                const now = question(row, settings), held = answerTo(row, now);
                for (const { id } of row.fields.filter(({ secret }) => secret)) {
                    const line = root.querySelector(`[data-key-check="${id}"]`);
                    if (!line) continue;
                    const said = now?.key.id === id ? held : null;
                    line.hidden = now?.key.id !== id;
                    if (shown.get(line) === said) continue;
                    shown.set(line, said);
                    const input = root.querySelector(`[id="${id}"]`), again = line.querySelector('[data-key-check-again]');
                    const offered = ['wrong', 'unknown'].includes(said?.state) || Boolean(said?.again && said.state === 'asking');
                    if (!offered && document.activeElement === again) input.focus({ preventScroll: true });
                    again.hidden = !offered;
                    again.setAttribute('aria-busy', String(said?.state === 'asking'));
                    setResult(line.querySelector('.ui-status'), { text: said?.text, tone: said?.tone, authored: said?.authored });
                    const described = [said && `${id}-check`, root.querySelector(`[id="${id}-help"]`) && `${id}-help`].filter(Boolean).join(' ');
                    for (const [name, value] of [['aria-describedby', described], ['aria-invalid', said?.state === 'wrong' ? 'true' : '']]) {
                        if (value) input.setAttribute(name, value); else input.removeAttribute(name);
                    }
                }
            }
        },
    };
}
