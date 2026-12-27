// The provider keys of setup's sign-in step: each field as it is drawn, and what the provider said of a key typed there.
// A typed key is asked about once its value is finished (pasted, its field left, a field or an option that travels with
// it changed, Continue pressed), never letter by letter: one short, paid request that saves nothing
// (`POST /api/providers/test`), once for each draft of the key. A key the install already holds is never asked about.
// Only the provider's own word that the key is wrong holds Continue. No network, no answer, a limit, no credits or a
// provider that is down holds nobody: the line under the field says which, and the person goes on (docs/DESIGN.md §7).
// A key that begins as another provider's example does is asked about nowhere until the person says where it goes: the
// question itself would hand it to the wrong company. The page never moves it by itself.
import { apiClient, withinRequestLifetime } from './api_client.js';
import { providerTestStatusText } from './connection_server_check.js';
import { fmt } from './i18n.js';
import { apiConnections } from './route_editor_primitives.js';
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
// How a provider's keys begin, as the setup contract's own example shows it (`sk-or-v1-...`); '' where it shows nothing.
const beginning = ({ placeholder }) => /^(\S{3,}?)\.{3}$/.exec(text(placeholder))?.[1] || '';

/** Whether a Test's answer is the provider's refusal of the key itself. */
export const wrongKey = (answer) => text(answer?.error).startsWith(WRONG);

/** The line under a key: what its provider said, Try again, and the choice for a key that looks like another provider's. */
export const keyCheckHtml = (at) => `<div class="key-check" data-key-check="${at}" hidden><span class="ui-status" id="${at}-check" role="status"></span> `
    + '<button class="key-check-again ui-hit-area" type="button" data-key-check-again hidden>Try again</button>'
    + '<span class="key-check-whose" data-key-whose hidden><button type="button" class="btn btn-default" data-key-use></button><button type="button" class="btn btn-ghost" data-key-keep></button></span></div>';

function verdict(answer, row) {
    const reason = text(answer?.error);
    if (answer?.ok === true) return { state: 'works', tone: 'ok', text: providerTestStatusText(answer) };
    if (wrongKey(answer)) return { state: 'wrong', tone: 'danger', text: refused(row) };
    return { state: 'unknown', tone: 'warn', silent: ['Could not reach provider', 'Timed out'].includes(reason), text: Object.hasOwn(SENTENCES, reason) ? SENTENCES[reason](row) : providerTestStatusText(answer) };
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
            ${key ? keyCheckHtml(at) : ''}
            ${fixed || note ? `<div id="${at}-help" class="${fixed ? 'wizard-inline-note' : 'field-note ui-field-help'}" data-checker-field="${fixed ? '1' : ''}">${escapeHtml(fixed || note)}</div>` : ''}
            ${choices}
        </div>`;
}

/**
 * The answers about the keys typed in setup. `root` holds the fields for the page's life, however often they are drawn
 * again; `providerFields` is the setup contract's list; `saved` is what the install held when setup opened and `draft()`
 * what the form holds now, both by settings key; `elsewhere`: the kinds whose key this install sends to an address of its
 * own (`initialState.ownAddressKinds`), which the page does not show: an explicit Test alone sends such a key there;
 * `changed()` runs when a question goes out and when its answer is in; `moved(from, to, key)` when the person sends a key
 * to the provider it looks like: `from` and `to` are the two kinds. `forms`: keys whose form asks for itself (Kimi's), each
 * `{ kind, provider, id, placeholder, typed(), ask() }`: only whose key it looks like is judged here, before that form asks.
 */
export function createKeyChecks({ root, providerFields, saved, draft, elsewhere = [], forms = [], changed = () => {}, moved = () => {},
    test = (body) => withinRequestLifetime((signal) => apiClient.providerTest(body, { signal })) }) {
    const rows = PROVIDER_CARDS.filter(({ kind }) => kind !== 'openai-compatible').map((card) => ({
        kind: card.kind, provider: card.title,
        regional: card.fields.some(({ rowField }) => rowField === 'region'), planned: card.fields.some(({ rowField }) => rowField === 'plan'),
        fields: card.fields.flatMap(({ settingKey, secret = false, credential = false }) => providerFields
            .filter((field) => field.settingKey === settingKey).map((field) => ({ ...field, secret, credential }))),
    })).concat(forms.map((form) => ({ ...form, form, fields: [{ id: form.id, settingKey: form.id, placeholder: form.placeholder, secret: true }] })));
    const answers = new Map();  // kind → the last question about its key and what came of it: { asked, state, tone, text, done }
    const shown = new WeakMap();  // a drawn line → the answer it shows
    const kept = new Set();  // the keys the person keeps where they were typed, though they look like another provider's
    let waiting = null;  // the press of Continue or Review & start that goes on once the answers are in

    // What the provider would be asked now: the first way of signing in the form fills (GigaChat has two), the emptied
    // one before it, so that a key saved meanwhile does not answer for it, and the provider's options. Null without a key
    // typed here (the mask of a saved one is not) that makes this provider ready and switched on.
    function question(row, settings = draft()) {
        if (row.form) {
            const [key] = row.fields, value = text(row.form.typed());
            return value ? { key, overrides: { [key.settingKey]: value }, asked: value } : null;
        }
        const at = row.fields.findIndex(({ secret, settingKey }) => secret && text(settings[settingKey])), key = row.fields[at];
        const typed = text(settings[key?.settingKey]);
        if (!key || typed === text(saved[key.settingKey]) || isKeyMask(key.settingKey, typed) || elsewhere.includes(row.kind)
            || !apiConnections(settings).some(({ id, enabled, configured }) => id === row.kind && enabled && configured)) return null;
        const overrides = Object.fromEntries(row.fields.filter(({ secret, credential }, index) => index <= at || !(secret || credential))
            .map(({ settingKey }) => [settingKey, text(settings[settingKey])]));
        return { key, overrides, asked: JSON.stringify(overrides) };
    }

    // The one other provider whose example this key follows further than its own provider's, or null: with two alike
    // (`sk-` begins more than one provider's keys) nothing is guessed.
    function foreign(row, now = question(row)) {
        const typed = now && !now.key.credential && text(now.overrides[now.key.settingKey]);
        if (!typed || kept.has(`${row.kind} ${typed}`)) return null;
        const follows = ({ fields }) => { const start = beginning(fields.find(({ secret }) => secret) || {}); return typed.startsWith(start) ? start.length : 0; };
        const own = follows(row), others = rows.filter((other) => other !== row).map((other) => [follows(other), other]).sort(([a], [b]) => b - a);
        return others[0]?.[0] > own && others[0][0] > (others[1]?.[0] || 0) ? others[0][1] : null;
    }

    // The answer about exactly the draft in the form; an edit back to a key already asked about finds it again.
    function answerTo(row, now = question(row)) {
        const held = answers.get(row.kind);
        return now && held?.asked === now.asked ? held : null;
    }

    function ask(row, { again = false } = {}) {
        const now = question(row), held = answerTo(row, now);
        if (!now || (held && (!again || held.state === 'asking'))) return held?.done;
        if (foreign(row, now)) return changed();  // to nobody before the person has said whose it is
        if (row.form) return row.form.ask();
        const mine = { asked: now.asked, state: 'asking', tone: 'muted', text: 'Checking…', again };
        answers.set(row.kind, mine);
        mine.done = test({ provider_id: row.kind, overrides: now.overrides }).then((answer) => verdict(answer, row),
            (error) => ({ ...errorWords(error, { authored: 'server' }), state: 'unknown', tone: 'warn', silent: true,
                ...(error?.name === 'StateReadEnded' && { text: "Couldn't reach Ouroboros." }) })).then((said) => {
            if (answers.get(row.kind) !== mine) return;  // about a key replaced or cleared since
            answers.set(row.kind, { ...mine, ...said });
            changed();
        });
        changed();
        return mine.done;
    }

    const rowOf = (match) => rows.find(({ fields }) => fields.some(match));
    const finished = (row) => { if (row) void ask(row); };
    const typedInto = ({ target }) => rowOf(({ id }) => id === target?.id);
    root.addEventListener('input', (event) => { if (/^insertFrom(Paste|Drop)$/.test(event.inputType)) finished(typedInto(event)); });
    root.addEventListener('change', (event) => finished(typedInto(event)));
    root.addEventListener('click', ({ target }) => {
        const line = target?.closest?.('[data-key-check-again]')?.closest('[data-key-check]');
        const strip = target?.closest?.('[data-flat-key-choice]'), cleared = target?.closest?.('[data-clear]')?.dataset.clear;
        if (cleared) answers.delete(rowOf(({ id }) => id === cleared)?.kind);  // the same key typed again is asked about anew
        if (line) void ask(rowOf(({ id }) => id === line.dataset.keyCheck), { again: true });
        else if (strip) finished(rowOf(({ settingKey }) => settingKey === strip.dataset.flatKeyChoice));
        const whose = target?.closest?.('[data-key-use], [data-key-keep]'), at = whose?.closest('[data-key-check]')?.dataset.keyCheck;
        if (!whose) return;
        const from = rowOf(({ id }) => id === at), now = question(from), to = foreign(from, now);
        if (!to) return;
        const typed = text(now.overrides[now.key.settingKey]);
        if (whose.hasAttribute('data-key-use')) moved(from.kind, to.kind, typed);
        else { kept.add(`${from.kind} ${typed}`); void ask(from); }
    });

    return {
        /** Why Continue is held: the first key its provider refused, '' for none. */
        refusal() {
            const settings = draft();
            for (const row of rows) {
                const now = question(row, settings), held = answerTo(row, now);
                if (held?.state === 'wrong') return held.text;
                if (now && foreign(row, now)) return fmt('Say whose key this is first.');
            }
            return '';
        },
        /** Ask about the key of `kind` as the form holds it now. */
        ask(kind) { finished(rows.find((row) => row.kind === kind)); },
        /** Whether a press has to wait for a key typed here and not answered about yet. It asks what was not asked, and
         *  `press` runs when the answers are in, unless an edit or another press took its place meanwhile. Refused, the
         *  person goes on from that key: the pressed button is held and let the focus go. */
        holds(press) {
            const open = rows.filter((row) => { const now = question(row); return now && !row.form && !foreign(row, now) && (answerTo(row, now)?.state ?? 'asking') === 'asking'; });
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
        /** Whether a provider is being asked about a key of this draft. */
        get asking() { const settings = draft(); return rows.some((row) => answerTo(row, question(row, settings))?.state === 'asking'); },
        /** What is known of the key typed for `kind`: null for one that is saved, else `{ state, text, silent }`, `silent`
         *  where nobody answered; an empty one where nobody was asked. */
        about(kind) {
            const row = rows.find((each) => each.kind === kind), settings = draft();
            const typed = row?.fields.some(({ secret, settingKey: at }) => secret && text(settings[at]) && text(settings[at]) !== text(saved[at]) && !isKeyMask(at, text(settings[at])));
            return typed ? answerTo(row) || { state: '', text: '', silent: true } : null;
        },
        /** The form was edited or drawn again: a press that waits was about another draft. */
        release() { waiting = null; },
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
                    const other = now?.key.id === id && !said ? foreign(row, now) : null;
                    if (shown.get(line) === (said || other)) continue;
                    shown.set(line, said || other);
                    const whose = line.querySelector('[data-key-whose]');
                    if (whose) {
                        whose.hidden = !other;
                        if (other) {
                            whose.querySelector('[data-key-use]').textContent = fmt('Use {provider}', { provider: other.provider });
                            whose.querySelector('[data-key-keep]').textContent = fmt('Keep {provider}', { provider: row.provider });
                        }
                    }
                    const input = root.querySelector(`[id="${id}"]`), again = line.querySelector('[data-key-check-again]');
                    const offered = ['wrong', 'unknown'].includes(said?.state) || Boolean(said?.again && said.state === 'asking');
                    if (!offered && document.activeElement === again) input.focus({ preventScroll: true });
                    again.hidden = !offered;
                    again.setAttribute('aria-busy', String(said?.state === 'asking'));
                    setResult(line.querySelector('.ui-status'), { text: other ? fmt(/^[AEIOU]/.test(other.provider) ? 'This looks like an {provider} key' : 'This looks like a {provider} key', { provider: other.provider }) : said?.text,
                        tone: other ? 'warn' : said?.tone, authored: said?.authored });
                    const described = [(said || other) && `${id}-check`, root.querySelector(`[id="${id}-help"]`) && `${id}-help`].filter(Boolean).join(' ');
                    for (const [name, value] of [['aria-describedby', described], ['aria-invalid', said?.state === 'wrong' ? 'true' : '']]) {
                        if (value) input.setAttribute(name, value); else input.removeAttribute(name);
                    }
                }
            }
        },
    };
}
