// Dashboard › Costs, "By period": what the model calls started in a period cost, by token class, and what each
// cache write followed (`GET /api/cost-breakdown?period=…`, ouroboros/gateway/cost_period.py). The parts are each
// call's RECORDED cost shared out by the model's price list, never invoice lines; what could not be shared is named
// beside them. Four fixed hues name the four classes (ui.css `--chart-series-*`), a fainter neutral what is outside
// them (by tokens the input in no class, by money the cost not split): none of them is a verdict, and the card raises no signal. The page's totals and tables above stay all-time; the period governs this card alone.
import { formatUsd, number } from './storage_format.js';
import { apiFetch } from './api_client.js';
import { fmt, translateNow } from './i18n.js';
import { patchRows, rowFrom, writeHtml, writeText } from './kept_rows.js';

export const COST_PERIODS = [['24h', '24 hours'], ['7d', '7 days'], ['30d', '30 days']];
const CLASS_WORDS = [['cache_write', 'Cache writes'], ['cache_read', 'Cache reads'], ['output', 'Output'], ['uncached_input', 'Uncached input']];
// What a cache write followed, in the words of the attempt's recorded fact (transcript_prefix.prefix_class).
const WRITE_WORDS = Object.freeze({
    first_request: 'First request of a task',
    entered_model: 'A running task switched to this model',
    moved_upstream: 'Another provider served it',
    tools_changed: 'The tool list changed',
    system_changed: 'A part of the request start changed',
    history_rewritten: 'Earlier history was rewritten',
    paused: 'Paused longer than the cache lifetime',
    returned_to_model: 'A task came back to this model',
    append: 'Next request of the task, only extended',
    not_recorded: 'Not recorded',
});
// The fact's own detail beside the words: the model a task came from and the providers it moved between are names, which
// only fill a template; the block that changed and the seams that rewrote are the host's own words.
const NAMED_WRITES = Object.freeze({
    entered_model: 'A running task switched to this model after {name}',
    returned_to_model: 'A task came back to this model after {name}',
    moved_upstream: 'Another provider served it ({name})',
});
function writeLabel({ class: name, detail }) {
    const words = WRITE_WORDS[name] || name;
    if (!detail) return words;
    const said = name === 'entered_model' || name === 'returned_to_model' ? detail : String(detail).replaceAll('_', ' ');
    return NAMED_WRITES[name] ? fmt(NAMED_WRITES[name], { name: said }) : `${words} (${said})`;
}

/** Tokens at the precision a glance needs: 1.2B, 345M, 12.4M, 630k, 812. */
export function compactTokens(value) {
    const n = Number(value) || 0;
    const scaled = (unit, word) => `${(n / unit).toFixed(n / unit >= 100 ? 0 : 1).replace(/\.0$/, '')}${word}`;
    if (n >= 1e9) return scaled(1e9, 'B');
    if (n >= 1e6) return scaled(1e6, 'M');
    return n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(Math.round(n));
}

const percent = (share) => {
    const rounded = Math.round(share * 100);
    if (rounded === 0 && share > 0) return '<1%';
    if (rounded === 100 && share < 1) return '>99%';
    return `${rounded}%`;
};

function creditRows(rows) {
    const payersByProfile = new Map();
    const profileKey = ({ harness, profile }) => JSON.stringify([harness, profile]);
    for (const row of rows) {
        const key = profileKey(row);
        if (!payersByProfile.has(key)) payersByProfile.set(key, new Set());
        payersByProfile.get(key).add(row.payer);
    }
    return rows.map(({ harness, profile, payer, admissions }) => {
        const others = [...payersByProfile.get(profileKey({ harness, profile }))];
        let length = 6;
        while (length < payer.length && others.some((other) => other !== payer && other.slice(-length) === payer.slice(-length))) {
            length += 1;
        }
        const label = payer.length > length ? `…${payer.slice(-length)}` : payer;
        return { key: JSON.stringify([harness, profile, payer]), account: `${harness} · ${profile} · ${label}`,
            admissions: number(admissions) };
    });
}

/** The card's words for one period view: models by cost, each with its parts, and the cache writes by what they followed. */
export function costPeriodPresentation(view) {
    if (!view || view.available !== true) {
        return { state: 'unavailable', models: [], writes: [], uncached: [], note: 'This period could not be read.' };
    }
    const models = (view.models || []).filter((row) => row.calls || row.cost || row.open_rows).map((row) => {
        const split = row.by_class ? CLASS_WORDS.map(([key, label]) => ({ key, label, usd: Number(row.by_class[key]) || 0 })) : null;
        const shared = split ? split.reduce((sum, part) => sum + part.usd, 0) : 0;
        const notes = [];  // one line under the parts: what the amounts leave out, then the price ratio
        // None of the model's calls could be shared: the missing price list (or its missing price for an hourly write) is said
        // here, once, and the ratio below says nothing more of it.
        const noneShared = !split && Number(row.cost) > 0;
        if (noneShared) notes.push('Not split by class: these calls have no price list, token counts or named cache lifetime at hand.');
        else if (Number(row.unshared_cost) > 0) notes.push('Not split: no price list, token counts or named cache lifetime for those calls.');
        if (row.uncounted_calls) notes.push(`${number(row.uncounted_calls)} ${row.uncounted_calls === 1 ? 'call' : 'calls'} reported no complete cache counts: `
            + `${compactTokens(row.uncounted_input_tokens)} input tokens are in no class.`);
        if (row.open_rows) notes.push(`${number(row.open_rows)} ${row.open_rows === 1 ? 'call is' : 'calls are'} still open.`);
        if (row.unpriced_rows) notes.push(`${number(row.unpriced_rows)} ended without a price.`);
        // A ratio is said only where one is known (a zero and a small price as they are), never promised for an unknown one.
        const ratio = row.write_price_in_reads;
        const lifetime = { '5m': ' for 5 minutes', '1h': ' for 1 hour' }[row.write_price_lifetime] || '';
        if (Number.isFinite(ratio)) {
            const reads = ratio > 0 && ratio < 0.1 ? 'less than 0.1' : number(ratio);
            notes.push(`One token written${lifetime} costs ${reads} read tokens at this model\u2019s base price.`);
        } else if (lifetime && !noneShared) {
            notes.push(`The base price of a write${lifetime} cannot be expressed in read tokens.`);
        }
        // Where no cost can be shared (a subscription model, a call without a price list) the bar is by tokens, and says so.
        const counts = CLASS_WORDS.map(([key]) => Math.max(0, Number(row.tokens?.[key]) || 0));
        // Input of calls that reported no complete cache counts is in no class: by tokens it is a part of its own.
        const unclassified = Math.max(0, Number(row.uncounted_input_tokens) || 0);
        const counted = counts.reduce((sum, count) => sum + count, 0) + unclassified;
        const byMoney = Boolean(split && shared > 0);
        if (!byMoney && counted > 0) {
            notes.push(row.cost === null || row.cost === undefined ? 'The bar is by tokens: there is no recorded cost.'
                : Number(row.cost) > 0 ? 'The bar is by tokens: the recorded cost could not be split.'
                    : `The bar is by tokens: the recorded cost is ${formatUsd(0)}.`);
        }
        // By money, a part's dollars, percent and tokens are of one population: the percent is of the sum in the head
        // and the tokens are the shared calls' own (the calls whose cost could not be shared are the "Not split" part).
        const unsplit = byMoney ? Math.max(0, Number(row.unshared_cost) || 0) : 0;
        const total = shared + unsplit;
        const sharedTokens = CLASS_WORDS.map(([key]) => Math.max(0, Number(row.tokens_shared?.[key]) || 0));
        const parts = CLASS_WORDS.map(([key, label], index) => {
            const share = byMoney ? split[index].usd / total : counted > 0 ? counts[index] / counted : 0;
            const tokens = `${compactTokens(byMoney ? sharedTokens[index] : counts[index])} tokens`;
            return { key, label, share, text: byMoney ? `${formatUsd(split[index].usd)} · ${percent(share)} · ${tokens}` : `${tokens} · ${percent(share)}` };
        });
        if (unsplit > 0) {
            const share = unsplit / total;
            const calls = Number(row.unshared_calls) || 0;
            parts.push({ key: 'unsplit', label: 'Not split', share,
                text: `${formatUsd(unsplit)} · ${percent(share)}${calls ? ` · ${number(calls)} ${calls === 1 ? 'call' : 'calls'}` : ''}` });
        }
        if (!byMoney && unclassified > 0) {
            const share = unclassified / counted;
            parts.push({ key: 'unclassified', label: 'Unclassified input', share, text: `${compactTokens(unclassified)} tokens · ${percent(share)}` });
        }
        const upstreams = Array.isArray(row.by_upstream) && row.by_upstream.length > 1
            ? row.by_upstream.map((item) => ({
                provider: String(item.provider || 'unknown'),
                named: Boolean(item.provider),
                calls: number(item.calls),
                cost: item.cost === null || item.cost === undefined ? '—' : formatUsd(item.cost),
                perM: Number.isFinite(item.effective_usd_per_m) ? `${formatUsd(item.effective_usd_per_m)}/M` : '—',
                cacheHit: Number.isFinite(item.cache_hit_rate) ? `${Math.round(item.cache_hit_rate * 100)}%` : '—',
            }))
            : [];
        return {
            name: row.model,
            // No call with a recorded price: the amount is unknown (a subscription, a route without a price list), never $0.
            sum: `${row.cost === null || row.cost === undefined ? 'no recorded cost' : formatUsd(row.cost)} · ${number(row.calls)} ${row.calls === 1 ? 'call' : 'calls'}`,
            parts,
            split: byMoney,
            bar: byMoney || counted > 0,
            notes,
            upstreams,
        };
    });
    const writes = (view.cache_writes || []).map((row) => ({
        label: writeLabel(row),
        calls: number(row.calls),
        tokens: compactTokens(row.write_tokens),
        // A row only partly split says how many of its calls the amount leaves out.
        // Its dollars are of the split calls' writes; when some calls are not split, the cell names those tokens.
        cost: row.unshared_calls >= row.calls ? '—'
            : `${formatUsd(row.write_cost)}${row.unshared_calls > 0
                ? ` for ${compactTokens(row.shared_write_tokens)} tokens · ${number(row.unshared_calls)} not split` : ''}`,
    }));
    const uncached = (view.uncached_input || []).map((row) => ({
        label: writeLabel(row),
        calls: number(row.calls),
        tokens: compactTokens(row.uncached_tokens),
    }));
    const observed = String(view.tariff_observed_at || '').slice(0, 10);
    const credits = creditRows(view.account_credits || []);
    return {
        state: models.length || credits.length ? 'available' : 'empty',
        models,
        writes,
        uncached,
        credits,
        note: models.length
            ? `Each call’s recorded cost is shared among the four classes by the model’s price list${observed ? ` (as recorded on ${observed})` : ''}: `
                + 'a share of the recorded cost, not the provider’s invoice lines. A period holds the model calls started in it; '
                + 'delegated subscription sessions are not included in the model breakdown.'
            : credits.length ? 'No entries in the model breakdown for this period.' : 'No model calls started in this period.',
    };
}

const MODEL_HTML = `<article class="costs-period-model">
        <div class="costs-period-head"><span class="costs-period-name" data-i18n-authored></span><span class="costs-period-sum"></span></div>
        <div class="costs-period-bar" role="img"></div>
        <dl class="costs-period-parts"></dl>
        <details class="ui-disclosure costs-period-upstreams"><summary></summary>
            <table class="cost-table costs-period-upstream-table"><thead><tr><th>Provider</th><th class="cost-cell-right">Calls</th><th class="cost-cell-right">Cost</th><th class="cost-cell-right">All-in</th><th class="cost-cell-right">Cache</th></tr></thead><tbody></tbody></table>
        </details>
        <p class="costs-copy"></p>
    </article>`;
const WRITES_HTML = `<h4 class="costs-period-subtitle">Cache writes by what they followed</h4>
        <table class="cost-table costs-period-writes"><thead><tr><th>Before the write</th><th class="cost-cell-right">Calls</th><th class="cost-cell-right">Written</th><th class="cost-cell-right">Share of cost</th></tr></thead><tbody></tbody></table>`;

const UNCACHED_HTML = `<h4 class="costs-period-subtitle">Uncached input by what preceded it</h4>
        <table class="cost-table costs-period-writes costs-period-uncached"><thead><tr><th>Before the uncached input</th><th class="cost-cell-right">Calls</th><th class="cost-cell-right">Uncached</th></tr></thead><tbody></tbody></table>`;

const CREDITS_HTML = `<h4 class="costs-period-subtitle">Account credits</h4>
        <p class="costs-copy">Claudexor selected credits on these requests. The count does not show whether a charge occurred or how much it was. Delegated sessions appear after collection.</p>
        <table class="cost-table costs-period-credits"><thead><tr><th scope="col">Account</th><th scope="col" class="cost-cell-right">Selections</th></tr></thead><tbody></tbody></table>`;

const partRow = {
    key: (part) => part.key,
    make: (part) => rowFrom(`<div><dt><i data-cost-class="${part.key}"></i>${part.label}</dt><dd></dd></div>`),
    write: (row, part) => writeText(row.querySelector('dd'), part.text),
};
// A table's row kept by its first field: its cells say `fields` of the item, the first at the left and the rest at the
// right. A first cell that holds a name (`named`), never words of the page, keeps it as written.
const cellRow = (fields, named = () => false) => ({
    key: (row) => row[fields[0]],
    make(row) {
        const tr = document.createElement('tr');
        fields.forEach((_, at) => { tr.appendChild(document.createElement('td')).className = at ? 'cost-cell-right' : ''; });
        if (named(row)) tr.children[0].setAttribute('data-i18n-authored', '');
        return tr;
    },
    write: (tr, row) => fields.map((field, at) => writeText(tr.children[at], row[field])).some(Boolean),
});
const writeRow = cellRow(['label', 'calls', 'tokens', 'cost']);
const uncachedRow = cellRow(['label', 'calls', 'tokens']);
const creditRow = { ...cellRow(['account', 'admissions'], () => true), key: (row) => row.key };
const upstreamRow = cellRow(['provider', 'calls', 'cost', 'perM', 'cacheHit'], (row) => row.named);
const MORE_MODELS = Symbol('more models');

// A model's article keeps its nodes by its name. Its fold of providers opens as the owner last left it (`openUpstreams`)
// when the article is made; while the article stays, the fold's own state is the owner's. The list's More is a row of it.
const modelRows = (openUpstreams) => ({
    key: (item) => (item.more ? MORE_MODELS : item.name),
    make(item) {
        if (item.more) return rowFrom('<button type="button" class="btn btn-ghost btn-sm ui-list-more costs-period-more" data-cost-period-more="1"></button>');
        const article = rowFrom(MODEL_HTML);
        const fold = article.querySelector('.costs-period-upstreams');
        fold.setAttribute('data-cost-upstreams', item.name);
        fold.open = openUpstreams.has(item.name);
        return article;
    },
    write(article, model) {
        if (model.more) return writeText(article, model.more);
        const [name, sum, bar, parts, fold, notes] = ['.costs-period-name', '.costs-period-sum', '.costs-period-bar', '.costs-period-parts',
            '.costs-period-upstreams', '.costs-copy'].map((selector) => article.querySelector(selector));
        const providers = model.upstreams?.length > 1 ? model.upstreams : [];
        bar.hidden = !model.bar;
        bar.setAttribute('aria-label', model.parts.map((part) => `${part.label} ${percent(part.share)}`).join(', '));
        patchRows(parts, model.parts, partRow);
        fold.hidden = !providers.length;
        patchRows(fold.querySelector('tbody'), providers, upstreamRow);
        notes.hidden = !model.notes.length;
        return [writeText(name, model.name), writeText(sum, model.sum), writeText(notes, model.notes.join(' ')),
            writeText(fold.querySelector('summary'), providers.length ? `By provider (${number(providers.length)})` : ''),
            writeHtml(bar, model.parts.filter((part) => part.share > 0)
                .map((part) => `<i data-cost-class="${part.key}" style="--share:${part.share * 100}"></i>`).join(''))].some(Boolean);
    },
});
// The writes host's captioned tables, each there while it has rows: a section keeps its heading, table and rows.
const WRITE_SECTIONS = [['credits', CREDITS_HTML, creditRow], ['writes', WRITES_HTML, writeRow], ['uncached', UNCACHED_HTML, uncachedRow]];
function paintWrites(host, writes, uncached = [], credits = []) {
    const rows = { writes, uncached, credits };
    patchRows(host, WRITE_SECTIONS.filter(([name]) => rows[name].length), {
        key: ([name]) => name,
        make: ([, html]) => rowFrom(`<div>${html}</div>`),
        write(section, [name, , spec]) { patchRows(section.querySelector('tbody'), rows[name], spec); return false; },
    });
}

async function fetchPeriod(period, signal) {
    const response = await apiFetch(`/api/cost-breakdown?period=${encodeURIComponent(period)}`, { signal });
    return (await response.json()).period;
}

// Both breakdown cards keep one translated label in flow. Moving it into and out of the
// live region preserves its English source and the enclosing paragraph's translation scope.
export function mountCostCounting(slot) {
    slot.innerHTML = '<span aria-hidden="true"><span>Counting…</span></span><span role="status" aria-live="polite"></span>';
    const [reserve, status] = slot.children;
    const label = reserve.firstElementChild;
    translateNow(label);
    return (counting) => {
        const target = counting ? status : reserve;
        if (label.parentElement !== target) target.append(label);
    };
}

/** Mount the card into `host`; returns `{ reload, leave }`. Nothing is read until the page calls `reload` (the tab shown,
 *  Refresh) or the owner picks a period; `reload({ ifIdle: true })` leaves a read already out alone. A later choice
 *  supersedes an earlier read. `leave()` is the page's: a read still out ends and its answer is dropped; true if one was. */
export function mountCostPeriod(host, { load = fetchPeriod, period = '24h' } = {}) {
    host.innerHTML = `<section class="ui-card costs-period" aria-labelledby="costs-period-title">
        <div class="costs-card-head"><h3 class="dashboard-card-title" id="costs-period-title">By period</h3>
            <p class="ui-status costs-period-status"></p></div>
        <p class="costs-table-note">Where the money of a period’s model calls went: cache writes, cache reads, output and uncached input, per model.</p>
        <div class="costs-period-choice" role="group" aria-label="Period">${COST_PERIODS.map(([key, label]) =>
        `<button type="button" class="ui-segment" data-cost-period="${key}" aria-pressed="false">${label}</button>`).join('')}</div>
        <div class="costs-period-models"></div>
        <div class="costs-period-writes-host"></div>
        <p class="costs-copy costs-period-note"></p>
    </section>`;
    const setCounting = mountCostCounting(host.querySelector('.costs-period-status'));
    const modelsEl = host.querySelector('.costs-period-models');
    const writesEl = host.querySelector('.costs-period-writes-host');
    const noteEl = host.querySelector('.costs-period-note');
    const MODEL_PAGE_CAP = 20;
    let chosen = period;
    let read = 0;
    let pending = null;  // the read out; a later choice or the page's leaving gives its connection back at once
    let showAllModels = false;
    let lastModels = [];
    const openUpstreams = new Set();  // survives Refresh and period re-renders (DESIGN §10)
    const captureOpenUpstreams = () => {
        modelsEl.querySelectorAll?.('details[data-cost-upstreams]').forEach((el) => {
            const name = el.dataset?.costUpstreams || el.getAttribute?.('data-cost-upstreams') || '';
            if (!name) return;
            if (el.open) openUpstreams.add(name); else openUpstreams.delete(name);
        });
    };
    const modelRow = modelRows(openUpstreams);
    const paintModels = () => {
        const visible = showAllModels || lastModels.length <= MODEL_PAGE_CAP ? lastModels : lastModels.slice(0, MODEL_PAGE_CAP);
        const hiddenCount = lastModels.length - visible.length;
        const more = lastModels.length > MODEL_PAGE_CAP ? [{ more: showAllModels ? 'Show fewer' : `Show all (${number(hiddenCount)} more)` }] : [];
        patchRows(modelsEl, [...visible, ...more], modelRow);
    };
    async function reload({ ifIdle = false } = {}) {
        if (ifIdle && pending) return;
        const mine = ++read;
        host.querySelectorAll('[data-cost-period]').forEach((button) => {
            const active = button.dataset.costPeriod === chosen;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', String(active));
        });
        setCounting(true);
        pending?.abort();
        const control = typeof AbortController === 'function' ? new AbortController() : null;
        pending = control;
        let view = null;
        try { view = await load(chosen, control?.signal); } catch { view = null; }
        if (mine !== read) return;  // a later choice owns the card, or the page was left
        pending = null;
        captureOpenUpstreams();
        const shown = costPeriodPresentation(view);
        setCounting(false);
        lastModels = shown.models;
        paintModels();
        paintWrites(writesEl, shown.writes, shown.uncached, shown.credits);
        writeText(noteEl, shown.note);
    }
    host.addEventListener('toggle', (event) => {
        const el = event.target;
        const name = el?.dataset?.costUpstreams || el?.getAttribute?.('data-cost-upstreams') || '';
        if (!name) return;
        if (el.open) openUpstreams.add(name); else openUpstreams.delete(name);
    }, true);
    host.addEventListener('click', (event) => {
        if (event.target.closest?.('[data-cost-period-more]')) {
            captureOpenUpstreams();
            showAllModels = !showAllModels;
            paintModels();
            return;
        }
        const button = event.target.closest('[data-cost-period]');
        if (!button || button.dataset.costPeriod === chosen) return;
        chosen = button.dataset.costPeriod;
        showAllModels = false;
        reload();
    });
    function leave() {
        const cut = pending !== null;
        read += 1;
        pending?.abort();
        pending = null;
        setCounting(false);
        return cut;
    }
    return { reload, leave };
}
