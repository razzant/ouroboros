import assert from 'node:assert/strict';
import test from 'node:test';

import { COST_PERIODS, compactTokens, costPeriodPresentation, mountCostPeriod } from '../modules/cost_period.js';
import { routePreferencesPresentation } from '../modules/costs.js';
import { SCOPE_SEPARATOR } from '../modules/i18n.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { overlayPage } from './helpers/overlay_page.js';

// The period view as `GET /api/cost-breakdown?period=7d` answers it (ouroboros/gateway/cost_period.py).
const VIEW = {
    available: true, period: '7d', since: '2026-11-05T07:04:00+00:00', until: '2026-11-12T07:04:00+00:00',
    tariff_observed_at: '2026-11-12T11:00:58+00:00',
    models: [
        { model: 'anthropic/claude-opus-5.5', calls: 10741, cost: 6055.13, open_rows: 14, unpriced_rows: 165, unshared_cost: 0,
            tokens: { cache_write: 538_000_000, cache_read: 5_500_000_000, output: 26_400_000, uncached_input: 29_800_000 },
            tokens_shared: { cache_write: 538_000_000, cache_read: 5_500_000_000, output: 26_400_000, uncached_input: 29_800_000 },
            by_class: { cache_write: 4306.97, cache_read: 1101.77, output: 527.36, uncached_input: 119.03 }, write_price_in_reads: 40,
            write_price_lifetime: '1h' },
        // A subscription reports no write count: its unread input is counted apart, as `period_models` answers it.
        { model: 'claudexor::codex=gpt-6-astra', calls: 56724, cost: null, open_rows: 0, unpriced_rows: 56724, unshared_cost: 0,
            tokens: { cache_write: 0, cache_read: 34_500_000_000, output: 210_000_000, uncached_input: 0 },
            by_class: null, write_price_in_reads: null, uncounted_calls: 56724, uncounted_input_tokens: 2_900_000_000 },
        { model: 'vendor/unlisted', calls: 3, cost: 0.4, open_rows: 0, unpriced_rows: 0, unshared_cost: 0.4,
            tokens: { cache_write: 50, cache_read: 100, output: 7, uncached_input: 350 }, by_class: null, write_price_in_reads: null,
            uncounted_calls: 1, uncounted_input_tokens: 2_400 },
        { model: 'vendor/cheap', calls: 2, cost: 0.008, open_rows: 0, unpriced_rows: 0, unshared_cost: 0.004, unshared_calls: 1,
            tokens: { cache_write: 0, cache_read: 0, output: 10, uncached_input: 90 }, tokens_shared: { cache_write: 0, cache_read: 0, output: 4, uncached_input: 40 },
            by_class: { cache_write: 0, cache_read: 0, output: 0.002, uncached_input: 0.002 } },
        { model: 'vendor/never-called', calls: 0, cost: 0, open_rows: 0, unpriced_rows: 0, unshared_cost: 0, tokens: {}, by_class: null },
    ],
    cache_writes: [
        { class: 'entered_model', detail: 'gpt-6-astra', calls: 204, write_tokens: 149_000_000, write_cost: 1250.93, unshared_calls: 0 },
        { class: 'history_rewritten', detail: 'compaction, low_retry', calls: 444, write_tokens: 146_000_000, write_cost: 1189.29, unshared_calls: 0 },
        { class: 'system_changed', detail: 'my story and identity', calls: 9, write_tokens: 1_200_000, write_cost: 9.6, unshared_calls: 2,
            shared_write_tokens: 900_000 },
        { class: 'not_recorded', detail: '', calls: 5, write_tokens: 700, write_cost: 0, unshared_calls: 5 },
    ],
};

test('a period shows each model\'s recorded cost by class, and tokens alone where no cost can be shared', () => {
    const shown = costPeriodPresentation(VIEW);
    assert.equal(shown.state, 'available');
    assert.deepEqual(shown.models.map((model) => model.name),
        ['anthropic/claude-opus-5.5', 'claudexor::codex=gpt-6-astra', 'vendor/unlisted', 'vendor/cheap']);
    const [opus, codex, unlisted, cheap] = shown.models;
    assert.equal(opus.sum, '$6,055.13 · 10,741 calls');
    assert.equal(opus.split, true);
    assert.deepEqual(opus.parts.map((part) => part.text), [
        '$4,306.97 · 71% · 538M tokens', '$1,101.77 · 18% · 5.5B tokens', '$527.36 · 9% · 26.4M tokens', '$119.03 · 2% · 29.8M tokens']);
    assert.ok(Math.abs(opus.parts.reduce((sum, part) => sum + part.share, 0) - 1) < 1e-9);  // the bar is the whole shared cost
    assert.deepEqual(opus.notes, ['14 calls are still open.', '165 ended without a price.',
        'One token written for 1 hour costs 40 read tokens at this model’s base price.']);
    // A subscription model has no cost to share: its tokens by class are the fact shown, and its bar is by tokens and says so.
    assert.equal(codex.sum, 'no recorded cost · 56,724 calls');  // unknown, never $0.00
    assert.deepEqual([codex.split, codex.bar], [false, true]);
    assert.deepEqual(codex.parts.map((part) => part.text),
        ['0 tokens · 0%', '34.5B tokens · 92%', '210M tokens · 1%', '0 tokens · 0%', '2.9B tokens · 8%']);
    assert.equal(codex.parts.at(-1).label, 'Unclassified input');  // never shown as 99% reads and no uncached input
    assert.deepEqual(codex.notes, ['56,724 calls reported no complete cache counts: 2.9B input tokens are in no class.',
        '56,724 ended without a price.', 'The bar is by tokens: there is no recorded cost.']);
    assert.ok(Math.abs(codex.parts.reduce((sum, part) => sum + part.share, 0) - 1) < 1e-9);
    // A priced call with no price list at hand: the amount stands, the split is said to be absent, never invented.
    assert.deepEqual([unlisted.split, unlisted.bar], [false, true]);
    assert.deepEqual(unlisted.notes, ['Not split by class: these calls have no price list, token counts or named cache lifetime at hand.',
        '1 call reported no complete cache counts: 2k input tokens are in no class.', 'The bar is by tokens: the recorded cost could not be split.']);
    // Every positive amount left out is said, however small: the parts and it add up to the sum shown.
    assert.deepEqual(cheap.notes, ['Not split: no price list, token counts or named cache lifetime for those calls.']);
    // By money every figure of a part is of the same calls, and what was not split is a part of the head's sum.
    assert.deepEqual(cheap.parts.map((part) => part.text), ['$0.00 · 0% · 0 tokens', '$0.00 · 0% · 0 tokens',
        '$0.0020 · 25% · 4 tokens', '$0.0020 · 25% · 40 tokens', '$0.0040 · 50% · 1 call']);
    assert.ok(Math.abs(cheap.parts.reduce((sum, part) => sum + part.share, 0) - 1) < 1e-9);
    assert.match(shown.note, /share of the recorded cost, not the provider’s invoice lines/);
    assert.match(shown.note, /as recorded on 2026-11-12/);
    assert.match(shown.note, /delegated subscription sessions are not included in the model breakdown/);
});

test('cache writes read by what they followed, in the fact\'s own words', () => {
    const { writes } = costPeriodPresentation(VIEW);
    assert.deepEqual(writes.map((row) => row.label), [
        'A running task switched to this model after gpt-6-astra',
        'Earlier history was rewritten (compaction, low retry)',
        'A part of the request start changed (my story and identity)',
        'Not recorded',
    ]);
    assert.deepEqual(writes.map((row) => [row.calls, row.tokens, row.cost]), [
        ['204', '149M', '$1,250.93'], ['444', '146M', '$1,189.29'], ['9', '1.2M', '$9.60 for 900k tokens · 2 not split'], ['5', '700', '—']]);
});

test('the hourly write note distinguishes zero, a small price, and an unavailable comparison', () => {
    for (const [ratio, reads] of [[0, '0'], [0.002, 'less than 0.1'], [null, null]]) {
        const row = { ...VIEW.models[0], write_price_in_reads: ratio };
        const [model] = costPeriodPresentation({ available: true, models: [row] }).models;
        const notes = model.notes.filter((note) => note.startsWith('One token written'));
        assert.deepEqual(notes, reads === null ? [] : [`One token written for 1 hour costs ${reads} read tokens at this model’s base price.`]);
        assert.equal(model.notes.includes('The base price of a write for 1 hour cannot be expressed in read tokens.'), reads === null);
    }
});

test('a write’s price in read tokens is promised only where one is known, and a missing price list is said once', () => {
    const notes = (row) => costPeriodPresentation({ available: true, models: [{ model: 'vendor/m', calls: 4, cost: 0.125, open_rows: 0,
        unpriced_rows: 0, tokens: { cache_write: 900, cache_read: 100, output: 0, uncached_input: 0 }, write_price_lifetime: '1h', ...row }] }).models[0].notes;
    const ratioWords = (list) => list.filter((note) => /read tokens/.test(note));
    // None of the model's calls could be shared (the catalogue holds no price list, or no price for the hourly write): that is
    // the one fact, said where the split is said, and no ratio and no second sentence about one follows.
    const none = notes({ by_class: null, unshared_cost: 0.125, unshared_calls: 4, write_price_in_reads: null });
    assert.deepEqual(none.filter((note) => /price list/.test(note)), ['Not split by class: these calls have no price list, token counts or named cache lifetime at hand.']);
    assert.deepEqual(ratioWords(none), []);
    // Shared by a price list but a write cannot be set against a read (a read priced at nothing, routes that disagree): that
    // is a fact of its own, still said, and still no ratio.
    const shared = notes({ by_class: { cache_write: 0.1, cache_read: 0, output: 0, uncached_input: 0.025 }, unshared_cost: 0, unshared_calls: 0,
        tokens_shared: { cache_write: 900, cache_read: 100, output: 0, uncached_input: 0 }, write_price_in_reads: null });
    assert.deepEqual(ratioWords(shared), ['The base price of a write for 1 hour cannot be expressed in read tokens.']);
    assert.deepEqual(shared.filter((note) => /price list/.test(note)), []);
    // Part of the cost shared and part not: each fact is its own sentence.
    const part = notes({ by_class: { cache_write: 0.05, cache_read: 0, output: 0, uncached_input: 0.025 }, unshared_cost: 0.05, unshared_calls: 2,
        tokens_shared: { cache_write: 400, cache_read: 100, output: 0, uncached_input: 0 }, write_price_in_reads: null });
    assert.deepEqual([part.filter((note) => /price list/.test(note)).length, ratioWords(part).length], [1, 1]);
    // A known ratio is said with its lifetime, zero and a small price as they are, never as an unknown.
    for (const [ratio, reads] of [[40, '40'], [0, '0'], [0.002, 'less than 0.1']]) {
        assert.deepEqual(ratioWords(notes({ by_class: { cache_write: 0.1, cache_read: 0.025 }, unshared_cost: 0, write_price_in_reads: ratio })),
            [`One token written for 1 hour costs ${reads} read tokens at this model’s base price.`]);
    }
});

test('a standard and a priority payment show only the standard tokens beside the shared dollars', async (t) => {
    const tiny = 0.00000025;
    const view = { available: true, models: [{
        model: 'vendor/mixed', calls: 2, cost: 1 + tiny, tokens: { cache_write: 100 }, tokens_shared: { cache_write: 10 },
        by_class: { cache_write: tiny }, unshared_calls: 1, unshared_cost: 1, write_price_lifetime: '1h', write_price_in_reads: null,
    }], cache_writes: [{ class: 'not_recorded', calls: 2, write_tokens: 100, shared_write_tokens: 10, write_cost: tiny, unshared_calls: 1 }] };
    const { models: [model], writes: [write] } = costPeriodPresentation(view);
    assert.equal(model.sum, '$1.00 · 2 calls');
    assert.equal(model.parts[0].text, '<$0.0001 · <1% · 10 tokens');
    assert.deepEqual([model.parts.at(-1).label, model.parts.at(-1).text], ['Not split', '$1.00 · >99% · 1 call']);
    assert.equal(write.cost, '<$0.0001 for 10 tokens · 1 not split');
    assert.equal(write.tokens, '100');

    setup(t);
    const host = new NodeStub();
    await mountCostPeriod(host, { load: async () => view }).reload();
    assert.ok(host.querySelector('.costs-period-models').textContent.includes('<$0.0001 · <1% · 10 tokens'));
    assert.ok(host.querySelector('.costs-period-writes-host').textContent.includes('<$0.0001 for 10 tokens · 1 not split'));
    const width = host.querySelector('.costs-period-bar').querySelector('[data-cost-class="cache_write"]').getAttribute('style').match(/^--share:(.+)$/);
    assert.ok(width && Number(width[1]) > 0 && Number(width[1]) < 0.005);
});

test('one hourly write distinguishes a tiny payment, measured zero and missing money', () => {
    for (const [cost, sum, writeCost] of [[0.00000025, '<$0.0001', '<$0.0001'], [0, '$0.00', '$0.00'], [null, 'no recorded cost', '—']]) {
        const view = { available: true, models: [{ model: 'vendor/model', calls: 1, cost, tokens: { cache_write: 2 },
            tokens_shared: { cache_write: 2 }, by_class: cost ? { cache_write: cost } : null }],
            cache_writes: [{ class: 'not_recorded', calls: 1, write_tokens: 2, write_cost: cost, unshared_calls: cost === null ? 1 : 0 }] };
        const { models: [model], writes: [write] } = costPeriodPresentation(view);
        assert.equal(model.sum, `${sum} · 1 call`);
        assert.equal(write.cost, writeCost);
        if (cost) assert.equal(model.parts[0].text, '<$0.0001 · 100% · 2 tokens');
    }
});

test('an unavailable or empty period says so and invents nothing', () => {
    for (const view of [null, undefined, { available: false, period: '7d', error_code: 'ledger_unavailable' }]) {
        const shown = costPeriodPresentation(view);
        assert.equal(shown.state, 'unavailable');
        assert.deepEqual([shown.models, shown.writes], [[], []]);
        assert.match(shown.note, /could not be read/);
    }
    const empty = costPeriodPresentation({ available: true, period: '24h', models: [], cache_writes: [] });
    assert.equal(empty.state, 'empty');
    assert.equal(empty.note, 'No model calls started in this period.');
});

test('token counts keep a glance\'s precision, and the periods are the three the endpoint reads', () => {
    assert.deepEqual([812, 630_400, 12_400_000, 345_000_000, 1_200_000_000, 0, undefined].map(compactTokens),
        ['812', '630k', '12.4M', '345M', '1.2B', '0', '0']);
    assert.deepEqual(COST_PERIODS.map(([key]) => key), ['24h', '7d', '30d']);
});

test('the live period status holds one translated label and clears on leaving or receiving an answer', async (t) => {
    const words = 'Подсчитываем расходы за выбранный период…';
    const page = overlayPage(t, { entries: {
        'Counting…': { text: 'Считаем…' },
        ['Counting…' + SCOPE_SEPARATOR + '.costs-period-status']: { text: words },
        [words]: { text: 'Translated twice' },
    } });
    const reads = [];
    const host = page.doc.createElement('div');
    const said = (part) => host.querySelector(`.costs-period-${part}`).textContent;
    const card = mountCostPeriod(host, { load: (period, signal) => new Promise((resolve) => reads.push({ period, signal, resolve })) });
    assert.equal(card.leave(), false, 'nothing is out before the first read');
    const slot = host.querySelector('.costs-period-status');
    const status = slot.querySelector('[role="status"]');
    const reserve = slot.querySelector('[aria-hidden="true"]');
    assert.equal(slot.closest('[role="status"], [aria-live]'), null);
    assert.equal(status.getAttribute('aria-live'), 'polite');
    assert.equal(status.closest('[aria-hidden="true"]'), null);
    page.read(slot);
    assert.deepEqual([status.textContent, reserve.textContent], ['', words]);
    const first = card.reload();
    card.reload({ ifIdle: true });
    assert.equal(reads.length, 1, 'a read out is kept when the caller asks for one only if none is');
    assert.equal(status.textContent, words, 'already translated before the next overlay pass');
    page.read(slot);
    assert.deepEqual([status.textContent, slot.textContent], [words, words]);
    assert.equal(card.leave(), true, 'the page leaves with a read out');
    assert.equal(reads[0].signal.aborted, true, 'its transport is released at once');
    page.read(slot);
    assert.deepEqual([status.textContent, reserve.textContent], ['', words]);
    reads[0].resolve({ available: true, models: [{ model: 'late/model', calls: 1, cost: 1 }], cache_writes: [] });
    await first;
    assert.equal(said('models').trim(), '', 'an answer that comes after leaving paints nothing');
    assert.equal(card.leave(), false, 'nothing is out now');
    const second = card.reload({ ifIdle: true });
    assert.equal(reads.length, 2, 'an idle card reads when asked');
    assert.equal(status.textContent, words);
    reads[1].resolve({ available: true, models: [{ model: 'now/model', calls: 1, cost: 1 }], cache_writes: [] });
    await second;
    page.read(slot);
    assert.deepEqual([status.textContent, reserve.textContent], ['', words]);
    assert.match(said('models'), /now\/model/);
    assert.equal(card.leave(), false, 'an answered read is not cut short by leaving');
    assert.match(said('models'), /now\/model/, 'and its answer stays');
});

test('a later period choice abandons the read it replaces and owns the status until it settles', async (t) => {
    setup(t);
    const reads = [];
    const host = new NodeStub();
    const card = mountCostPeriod(host, { load: (_, signal) => new Promise((resolve) => reads.push({ signal, resolve })) });
    const status = host.querySelector('.costs-period-status').querySelector('[role="status"]');
    const first = card.reload();
    const second = card.reload();
    assert.equal(reads.length, 2);
    assert.equal(reads[0].signal.aborted, true);
    assert.equal(reads[1].signal.aborted, false);
    reads[0].resolve(null);
    await first;
    assert.equal(status.textContent, 'Counting…', 'the old answer cannot clear the new read');
    reads[1].resolve(null);
    await second;
    assert.equal(status.textContent, '', 'a failed read ends the count too');
});

test('a recorded cost of nothing is said, never called unsplit', () => {
    const view = { available: true, models: [{ model: 'local-model', calls: 4, cost: 0, open_rows: 0, unpriced_rows: 0, unshared_cost: 0,
        tokens: { cache_write: 0, cache_read: 0, output: 9, uncached_input: 0 }, by_class: null, uncounted_calls: 4, uncounted_input_tokens: 30 }] };
    const [local] = costPeriodPresentation(view).models;
    assert.match(local.notes.at(-1), /^The bar is by tokens: the recorded cost is \$0\.00\.$/);
    assert.deepEqual(local.parts.filter((part) => part.share > 0).map((part) => [part.key, Math.round(part.share * 100)]),
        [['output', 23], ['unclassified', 77]]);  // 30 input tokens in no class beside 9 output, not 100% output
});

test('multi-upstream rows render collapsed disclosure preserving open state across Refresh, plus uncached_input with moved_upstream', async (t) => {
    const multiView = {
        available: true,
        models: [
            {
                model: 'z-ai/glm-5.3', calls: 10, cost: 4.5, open_rows: 0, unpriced_rows: 0, unshared_cost: 0,
                tokens: { cache_write: 0, cache_read: 4_000_000, output: 50_000, uncached_input: 2_000_000 },
                by_class: null,
                by_upstream: [
                    { provider: 'Baidu', calls: 4, cost: 3.6, prompt_tokens: 2_000_000, cached_tokens: 0, completion_tokens: 20_000, effective_usd_per_m: 1.8, cache_hit_rate: 0 },
                    { provider: 'Wafer', calls: 6, cost: 0.9, prompt_tokens: 4_000_000, cached_tokens: 3_400_000, completion_tokens: 30_000, effective_usd_per_m: 0.22, cache_hit_rate: 0.85 },
                ],
            },
            {
                model: 'openai/gpt-5', calls: 3, cost: 1.0, open_rows: 0, unpriced_rows: 0, unshared_cost: 0,
                tokens: { cache_write: 0, cache_read: 0, output: 100, uncached_input: 1000 },
                by_class: null,
                by_upstream: [{ provider: 'OpenAI', calls: 3, cost: 1.0, prompt_tokens: 1000, cached_tokens: 0, completion_tokens: 100, effective_usd_per_m: 0.9, cache_hit_rate: 0 }],
            },
        ],
        cache_writes: [],
        uncached_input: [
            { class: 'moved_upstream', detail: 'Wafer -> Baidu', calls: 4, uncached_tokens: 1_800_000 },
            { class: 'tools_changed', detail: '', calls: 2, uncached_tokens: 200_000 },
        ],
    };
    const shown = costPeriodPresentation(multiView);
    assert.equal(shown.models[0].upstreams.length, 2);
    assert.equal(shown.models[0].upstreams[0].perM, '$1.80/M');
    assert.equal(shown.models[0].upstreams[0].cacheHit, '0%');
    assert.equal(shown.models[0].upstreams[1].perM, '$0.22/M');
    assert.equal(shown.models[0].upstreams[1].cacheHit, '85%');
    assert.equal(shown.models[1].upstreams.length, 0);  // single-upstream stays omitted
    assert.deepEqual(shown.uncached.map((r) => [r.label, r.calls, r.tokens]), [
        ['Another provider served it (Wafer -> Baidu)', '4', '1.8M'],
        ['The tool list changed', '2', '200k'],
    ]);

    setup(t);
    const host = new NodeStub();
    let view = multiView;
    const card = mountCostPeriod(host, { load: async () => view });
    await card.reload();
    const fold = (name) => host.querySelector(`details[data-cost-upstreams="${name}"]`);
    const glm = fold('z-ai/glm-5.3');
    assert.deepEqual([glm.hidden, Boolean(glm.open), glm.querySelector('summary').textContent], [false, false, 'By provider (2)']);
    assert.deepEqual(glm.querySelector('tbody').children.map((tr) => tr.children.map((td) => td.textContent)),
        shown.models[0].upstreams.map((row) => [row.provider, row.calls, row.cost, row.perM, row.cacheHit]));
    assert.equal(fold('openai/gpt-5').hidden, true, 'a single provider is no fold');
    assert.ok(!host.querySelector('.costs-period-models').textContent.includes('By provider (1)'));
    const below = host.querySelector('.costs-period-writes-host').textContent;
    assert.ok(below.includes('Uncached input by what preceded it'));
    assert.ok(below.includes('Another provider served it (Wafer -> Baidu)'));

    // The owner opens the fold (DESIGN §10): Refresh keeps that very node open; a period without the model drops its row,
    // and the row drawn when the model comes back opens as the owner left it.
    glm.open = true;
    host.dispatchEvent({ type: 'toggle', target: glm });
    await card.reload();
    assert.deepEqual([fold('z-ai/glm-5.3') === glm, glm.open], [true, true]);
    view = { available: true, models: [], cache_writes: [] };
    await card.reload();
    assert.equal(fold('z-ai/glm-5.3'), null);
    view = multiView;
    await card.reload();
    assert.deepEqual([fold('z-ai/glm-5.3') === glm, fold('z-ai/glm-5.3').open], [false, true]);
});

test('routePreferencesPresentation stays empty when no preferences exist and formats saved entries cleanly', () => {
    assert.deepEqual(routePreferencesPresentation([]), []);
    assert.deepEqual(routePreferencesPresentation(null), []);
    // One row this version cannot use holds its own model: it is shown, and its Clear clears it alone.
    const [held] = routePreferencesPresentation([{ route: 'openrouter::demo/Z', unusable: true }]);
    assert.equal(held.route, 'openrouter::demo/Z');
    assert.match(held.summary, /can’t use what is saved here/);
    assert.equal(held.clear, undefined);
    const rows = routePreferencesPresentation([
        { route: 'openrouter::z-ai/glm-5.3', options: { ignore: ['baidu'], allow_fallbacks: true }, by: 'mind', why: 'Avoid 0% cache', updated_at: '2026-12-05T20:00:00Z' },
        { route: 'openrouter::qwen/qwen3', options: { only: ['wafer/us'] }, by: 'owner_words', updated_at: '2026-12-05T21:00:00Z' },
        { route: 'openrouter::demo/by-hand', options: { zdr: true } },
    ]);
    assert.equal(rows.length, 3);
    assert.equal(rows[2].meta, '', 'nobody says who saved it');
    assert.equal(rows[0].route, 'openrouter::z-ai/glm-5.3');
    assert.equal(rows[0].summary, 'ignore: baidu · allow_fallbacks: true');
    assert.equal(rows[0].meta, 'Saved by Ouroboros · Avoid 0% cache · 2026-12-05');
    assert.equal(rows[1].meta, 'From your instruction · 2026-12-05');
});

test('an equal period answer keeps every node; a changed one writes only its own cells and a row that moved is the same row', async (t) => {
    setup(t);
    const host = new NodeStub();
    let view = structuredClone(VIEW);
    const card = mountCostPeriod(host, { load: async () => view });
    await card.reload();
    const writes = () => host.querySelector('.costs-period-writes').querySelector('tbody').children;
    const models = () => host.querySelector('.costs-period-models').children;
    const [table, drawnWrites, drawnModels] = [host.querySelector('.costs-period-writes'), [...writes()], [...models()]];
    assert.ok(drawnWrites.length >= 2 && drawnModels.length >= 2);
    const steps = [];
    for (const cell of [...drawnWrites, ...drawnModels].flatMap((row) => row.children)) {
        const own = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(cell), 'textContent');
        Object.defineProperty(cell, 'textContent', { configurable: true, get: () => own.get.call(cell),
            set: (value) => { steps.push(value); own.set.call(cell, value); } });
    }
    view = structuredClone(VIEW);
    await card.reload();
    assert.deepEqual([host.querySelector('.costs-period-writes') === table, [...writes()], [...models()], steps],
        [true, drawnWrites, drawnModels, []]);
    view = structuredClone(VIEW);
    view.cache_writes[1].calls += 1;
    view.cache_writes.reverse();
    await card.reload();
    assert.deepEqual([...writes()].reverse(), drawnWrites, 'each write keeps its own row under its new order');
    assert.equal(steps.length, 1, 'and only the count that changed is written');
    view = { ...structuredClone(VIEW), cache_writes: [] };
    await card.reload();
    assert.equal(host.querySelector('.costs-period-writes-host').children.length, 0, 'no write leaves no heading');
});

test('credit selections keep separate rows after a payer change and say nothing was confirmed charged', async (t) => {
    setup(t);
    const host = new NodeStub();
    const rows = ['a', 'b'].map((letter) => ({ harness: 'codex', profile: 'work', payer: `${letter.repeat(58)}a12123`, admissions: 1 }));
    let view = { available: true, models: [], account_credits: rows };
    const card = mountCostPeriod(host, { load: async () => view });
    await card.reload();
    const table = () => host.querySelector('.costs-period-credits');
    const body = () => [...table().querySelector('tbody').children];
    const [first, second] = body();
    assert.deepEqual(body().map((row) => row.children[0].textContent), ['codex · work · …aa12123', 'codex · work · …ba12123']);
    assert.deepEqual(body().map((row) => row.children.map(cell => cell.hasAttribute('data-i18n-authored'))),
        [[true, false], [true, false]], 'only the account identity bypasses the translation overlay');
    assert.deepEqual(table().querySelectorAll('th').map(cell => [cell.textContent, cell.closest('[data-i18n-authored]')]),
        [['Account', null], ['Selections', null]]);
    assert.ok(host.textContent.includes('whether a charge occurred'));
    assert.equal(host.querySelector('.costs-period-note').textContent, 'No entries in the model breakdown for this period.');
    assert.equal(costPeriodPresentation(view).state, 'available');
    assert.ok(!table().textContent.includes('Charge recorded'));
    rows[1].admissions = 2;
    rows.reverse();
    await card.reload();
    assert.equal(body()[0], second);
    assert.equal(body()[1], first);
    assert.equal(second.children[1].textContent, '2');
    view = { available: false };
    await card.reload();
    assert.equal(table(), null);
    assert.ok(host.textContent.includes('This period could not be read.'));
});

test('a distinct account uses six payer characters; a short payer identifier needs no abbreviation', () => {
    const { credits } = costPeriodPresentation({ available: true, models: [], account_credits: [
        { harness: 'codex', profile: 'a', payer: `${'d'.repeat(58)}a12123`, admissions: 1 },
        { harness: 'codex', profile: 'b', payer: `${'e'.repeat(58)}a12123`, admissions: 1 },
        { harness: 'codex', profile: 'a', payer: 'p-a', admissions: 1 },
    ] });
    assert.deepEqual(credits.map(({ account }) => account), ['codex · a · …a12123', 'codex · b · …a12123', 'codex · a · p-a']);
});

test('past twenty models one kept button shows the rest and fewer again', async (t) => {
    setup(t);
    const host = new NodeStub();
    const models = Array.from({ length: 21 }, (_, at) => ({ model: `m/${at}`, calls: 1, cost: 21 - at }));
    const card = mountCostPeriod(host, { load: async () => ({ available: true, models, cache_writes: [] }) });
    await card.reload();
    const list = host.querySelector('.costs-period-models');
    const more = host.querySelector('[data-cost-period-more]');
    assert.deepEqual([list.querySelectorAll('.costs-period-model').length, more.textContent], [20, 'Show all (1 more)']);
    await host.fire('click', { target: more });
    assert.deepEqual([list.querySelectorAll('.costs-period-model').length, host.querySelector('[data-cost-period-more]') === more, more.textContent],
        [21, true, 'Show fewer']);
});

test('a model\'s and a provider\'s names stay as written and are never asked for; the words around them are', async (t) => {
    const page = overlayPage(t);
    const upstream = (provider) => ({ provider, calls: 1, cost: 1 });
    const host = page.doc.createElement('div');
    await mountCostPeriod(host, { load: async () => ({ available: true, models: [
        { model: 'Settings', calls: 2, cost: 2, tokens: { output: 9 }, by_upstream: [upstream('Settings'), upstream('quill-host'), upstream('')] }],
    cache_writes: [{ class: 'entered_model', detail: 'quill/private-1', calls: 1, write_tokens: 10, write_cost: 1, unshared_calls: 0 },
        { class: 'system_changed', detail: 'my_story', calls: 1, write_tokens: 10, write_cost: 1, unshared_calls: 0 }],
    uncached_input: [{ class: 'moved_upstream', detail: 'quill-host -> Settings', calls: 1, uncached_tokens: 5 }] }) }).reload();
    page.read(host);
    assert.equal(host.querySelector('.costs-period-name').textContent, 'Settings', 'a model may be called Settings');
    assert.equal(host.querySelector('.costs-period-upstream-table').querySelector('tbody').children[0].children[0].textContent, 'Settings');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const words of ['A running task switched to this model after {name}', 'Another provider served it ({name})',
        'A part of the request start changed (my story)', 'By provider ({n})', 'unknown', 'By period']) assert.ok(asked.includes(words), words);
});
