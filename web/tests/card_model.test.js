// A work's model on its card (card_model.js; DESIGN "A work's model on its card"): the first fact of the card's meta
// line in a node of its own, said from the server's published fact (CLIENT_CONTRACT §5), pressable only where the server
// offers the work's `model` control, amber while the work runs on a fallback, with the work's processing tier beside it
// when that is not Standard, and one POST per act (CLIENT_CONTRACT §5). The control opens the Model sheet the composer
// opens (model_sheet.js), this work's own words and acts above its field and its tier at its foot. Fixtures are in the
// contract's shapes; geometry and the real page are covered by the browser tests.
import assert from 'node:assert/strict';
import test from 'node:test';
import { APPLIED_WORDS, basisWords, causeWords, closeCardModel, disposeCardModel, followCardCatalogue, leadView, openCardModel, paintCardModel, refusalWords, resayCardModel, workTier } from '../modules/card_model.js';
import { applyPayload, currentPayload, withPassiveLookups } from '../modules/i18n.js';
import { cardFaceSourcePrefix, describeRoute, buildModelIndex } from '../modules/chat_model_routes.js';
import { renderLiveCardMeta } from '../modules/chat_activity.js';
import { GENERIC_HARNESS_MARK, HARNESS_MARKS } from '../modules/harness_presentation.js';
import { createModelCatalogStore } from '../modules/model_catalog_store.js';
import { applyCardWorkViews, emptyWorkState, reconcileWorkState, workModelControl } from '../modules/work_status.js';
import { confirmRecipients } from '../modules/recipient_disclosure.js';
import { clockTime } from '../modules/utils.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';
import { modelSheetOutline, modelSheetRows, stubDocument } from './composer_controls_fixture.js';

const ASTRA = 'claudexor::codex=gpt-6-astra';
const OPUS = 'anthropic::claude-opus-5.5';
const GLM = 'z-ai/glm-5.3';
const CITED_WORDS = 'Ouroboros chose it, citing your words';
const CITED_OPTION = 'Ouroboros chose it, citing the option you selected';
const route = (model, local = false) => ({ model, use_local: local });
const lead = (model, basis, extra = {}) => ({ ...route(model), basis, ...extra });
const todayAt0214 = () => new Date().setHours(2, 14, 0, 0);
const STANDARD = { main: '', default: 'standard' };
const CATALOG = {
    model_sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }],
    items: [{ provider_id: 'claudexor', provider: 'Codex', source_id: 'codex', id: 'gpt-6-astra', name: 'gpt-6-astra',
        value: ASTRA, credential_profile_id: 'home', availability: 'available' },
    { provider_id: 'openrouter', provider: 'OpenRouter', id: GLM, name: GLM, value: GLM },
    { provider_id: 'openrouter', provider: 'OpenRouter', id: 'moonshotai/kimi-k3', name: 'moonshotai/kimi-k3', value: 'moonshotai/kimi-k3' }],
};
const flush = async () => { for (let i = 0; i < 4; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

/* One card's meta line as chat_activity.js leaves it, with everything the fact's acts reach injected. `answer` is the
   endpoint's reply (a function: per act); `confirm` answers the shared recipients dialog in place of the page's. */
function card({ recents = [route(GLM)], pins = [], answer = null, catalog = CATALOG, settings = {}, processing = null, follow = true,
    confirm = null } = {}) {
    const doc = stubDocument();
    doc.body = doc.createElement('body');
    const model = doc.createElement('div');
    model.className = 'chat-live-model';
    model.hidden = true;
    model.isConnected = true;
    const meta = doc.createElement('div');
    meta.className = 'chat-live-meta';
    meta.isConnected = true;  // on the page: what is put into it is too
    const tools = doc.createElement('span');
    tools.className = 'chat-live-meta-part';
    tools.textContent = '3 tool calls';
    meta.append(tools);
    const record = { groupId: 't1', modelEl: model, metaEl: meta };
    // The room's own live record map (chat.js): a repaint on a store notify is the room's, over the cards it holds.
    const records = new Map([['t1', record]]);
    const calls = [];
    const ids = [];  // each act's request id, in order
    const toasts = [];
    const rerenders = [];
    const reply = { value: answer };
    const pinned = { routes: pins, writes: [] };
    // `reads`: the settings documents read, the catalog reads, and the key models whose own endpoints were asked
    // for (`processing` answers them by routed value; without it that read fails, as offline).
    const reads = { catalog: 0, settings: 0, processing: [] };
    const store = createModelCatalogStore({ readCatalog: async () => { reads.catalog += 1; return catalog; },
        readPreferences: async () => ({ model_recents: recents, model_pins: pinned.routes }),
        readSettings: async () => {
            reads.settings += 1;
            if (settings instanceof Error) throw settings;
            return { OUROBOROS_MODEL: ASTRA, USE_LOCAL_MAIN: 'false',
                _meta: { connections: [{ id: 'openrouter', enabled: true, configured: true }] }, ...settings };
        },
        readProcessing: async (value) => { reads.processing.push(value); if (!processing) throw new Error('not read'); return processing(value); },
        savePreferences: async (body) => {
            pinned.writes.push(body);
            const { pin = [], unpin = [] } = body.model_pins;
            pinned.routes = [...pinned.routes.filter((seen) => !unpin.some((gone) => gone.model === seen.model)), ...pin];
            return { model_pins: pinned.routes };
        } });
    const unfollow = follow ? followCardCatalogue({ store, records, viewport: (write) => write() }) : () => {};
    const deps = {
        store, coarse: () => false, place: () => ({ reposition() {}, destroy() {} }), ...(confirm ? { confirm } : {}),
        toast: (message, tone) => toasts.push([message, tone]),
        rerender: (seen) => rerenders.push(seen),
        act: async (taskId, requestId, act) => {
            calls.push([taskId, act]);
            ids.push(requestId);
            assert.ok(requestId, 'every act carries a request id');
            const said = await (typeof reply.value === 'function' ? reply.value(act) : reply.value);
            if (said instanceof Error) throw said;
            if (said) return said;
            // The endpoint's own answers: a tier act's is the work's tier, every other act's its new fact.
            return act.action === 'processing' ? { ok: true, task_id: taskId, applied: 'next_step', processing: { choice: act.processing, source: 'owner' } }
                : { ok: true, task_id: taskId, applied: 'next_step', lead: lead(act.model || ASTRA, act.action === 'follow' ? 'main' : 'owner') };
        },
    };
    const paint = (view) => paintCardModel(record, view && { target: 't1', main: route(ASTRA), queued: false, ...view }, deps);
    const part = () => model.children.find((node) => node.classList.contains('card-model')) || null;
    const fact = () => part()?.querySelector('.card-model-fact') || null;
    // A part's words as a reader gets them; the name is its visible spans, joined by their own (no-break) separators.
    const said = (name) => {
        if (name === 'pillTier') {
            const node = part().querySelector('.card-model-pill-tier');
            return node.hidden ? '' : node.textContent.replaceAll('\u00a0', ' ').trim();
        }
        const node = part().querySelector(`.card-model-${name}`);
        if (node.hidden) return '';
        return (name === 'name'
            ? node.children.filter((child) => !child.hidden).map((child) => child.textContent).join('')
            : node.querySelector('.card-model-words').textContent).replaceAll('\u00a0', ' ');
    };
    const popup = () => doc.body.children.find((node) => node.classList.contains('model-sheet')) || null;
    const fire = (node, type, event) => Promise.all((node.listeners.get(type) || []).map((fn) => fn(event)));
    const acts = () => popup().querySelector('.card-model-acts').children
        .map((node) => [node.dataset.act, node.children[0].textContent, node.children[1].textContent]);
    const pressAct = (name) => {
        const box = popup().querySelector('.card-model-acts');
        return fire(box, 'click', { target: { closest: () => box.children.find((node) => node.dataset.act === name) } });
    };
    const list = () => popup().querySelector('.model-sheet-list');
    const rows = () => modelSheetRows(list().innerHTML);
    const rowNode = (key) => list().querySelectorAll('.chat-model-row').find((node) => node.dataset.row === key);
    // A press on a row's first cell, and one on its Pin (the list asks the press's target what it is in).
    const take = (key) => fire(list(), 'click', { target: { closest: (selector) => (selector === '.chat-model-row' ? rowNode(key) : null) } });
    const pin = (key) => fire(list(), 'click', { stopPropagation() {}, target: { closest: (selector) => (selector === '.chat-model-row' ? rowNode(key)
        : selector === '.chat-model-pin' ? list().querySelectorAll('.chat-model-pin').find((node) => node.dataset.pin === key) : null) } });
    // The tier strip at the sheet's foot: a press on a tier ('' is Default), and the strip as it is painted.
    const strip = () => popup().querySelector('.model-tier');
    const segs = () => strip().querySelectorAll('.model-tier-seg');
    const chooseTier = (tier) => fire(strip(), 'click', { target: { closest: (selector) => (selector !== '[data-tier]' ? null
        : tier === '' ? strip().querySelector('.model-tier-default') : segs().find((seg) => seg.dataset.tier === tier)) } });
    const tierView = () => ({
        checked: segs().filter((seg) => seg.getAttribute('aria-checked') === 'true').map((seg) => seg.dataset.tier),
        ring: segs().filter((seg) => seg.dataset.resolved === 'true').map((seg) => seg.dataset.tier),
        busy: segs().every((seg) => seg.getAttribute('aria-disabled') === 'true'),
        reset: !strip().querySelector('.model-tier-default').hidden,
        scope: strip().querySelector('.model-tier-scope').textContent,
        means: strip().querySelector('.model-tier-means').textContent,
    });
    return { doc, model, meta, record, records, unfollow, tools, calls, ids, toasts, rerenders, reply, store, pinned, reads, paint, part, fact, said, popup, acts, pressAct, list,
        rows, outline: () => modelSheetOutline(list().innerHTML), take, pin, chooseTier, tierView, fire };
}

test('the words of a fact follow its basis; a follower says nothing beside its model', () => {
    const words = (basis, extra) => leadView(lead(GLM, basis, extra)).why;
    assert.equal(words('main'), '');
    assert.equal(words('room'), 'this room\'s model when the work started');
    // A room's model its owner did not choose there (the one the room started with) is told apart from their choice.
    assert.equal(words('room', { copied: true }), 'this room\'s initial model');
    assert.equal(words('owner', { copied: true }), words('owner'), 'only a room\'s model is an initial one');
    assert.equal(words('owner'), 'you chose it');
    assert.equal(words('owner_words'), CITED_WORDS);
    assert.equal(words('owner_press'), CITED_OPTION);
    assert.equal(words('mind'), 'Ouroboros switched to it');
    // Its own model for the work, by its decision in Cyber Pro, is no passing switch; the card's face says it too.
    assert.equal(words('mind', { own: true }), 'Ouroboros chose it in Cyber Pro');
    assert.equal(leadView(lead(GLM, 'mind', { own: true })).faceWhy, 'Ouroboros chose it in Cyber Pro');
    assert.equal(words('light'), 'follows Light', 'any other basis is the role the work follows');
    assert.equal(words('circle'), 'its circle\'s model');
    assert.equal(basisWords('main'), 'follows Main', 'the popover and the sheet say it in words');
    assert.equal(leadView(lead(GLM, 'owner')).name, 'glm-5.3');
    assert.equal(leadView({ basis: 'main' }), null, 'a fact without a model is no fact');
});

test('the card’s actionable Main row names the plan of Main’s key, independent of the work’s own route', async (t) => {
    t.after(closeCardModel);
    const kind = 'openai-compatible', name = 'main-key', id = `${kind}@${name}`;
    for (const [profile, model, pay] of [['kimi-code', 'k3.1-pro', 'membership key'], ['kimi-payg', 'kimi-k3', 'pay as you go']]) {
        const c = card({ settings: { OUROBOROS_MODEL: `${id}::${model}`, OUROBOROS_CONNECTIONS: [{ kind, name, profile }],
            _meta: { connections: [{ id, kind, name, configured: true, display: 'Custom Main key' }] } } });
        c.paint({ main: route(`${id}::${model}`), lead: lead(GLM, 'owner'), tiers: STANDARD });
        c.fact().click();
        assert.equal(c.rows()[0].facts, 'this work will follow Main · payment plan unknown');
        await flush();
        assert.deepEqual([c.rows()[0].key, c.rows()[0].facts, c.rows()[0].selected, c.reads.settings],
            ['main', `this work will follow Main · ${pay}`, false, 1]);
        assert.equal(c.record.lead.model, GLM, 'the available action is about a different route than the acting model');
        await c.take('main'); await flush();
        assert.deepEqual(c.calls, [['t1', { action: 'follow' }]], 'the plan is display only; the action still follows Main');
        c.unfollow();
    }
});

test('a fallback names where it came from, since when and what it left', () => {
    const fell = lead(OPUS, 'fallback', { role: 'fallback:1', primary: lead(ASTRA, 'owner'), since: '2026-11-11T02:14:00Z', cause: 'subscription_window_exhausted' });
    const said = leadView(fell, { since: '02:14' });
    assert.equal(said.name, 'fallback from Settings · claude-opus-5.5 · since 02:14');
    assert.equal(said.why, 'left gpt-6-astra');
    assert.equal(said.fallback, true);
    assert.equal(said.cause, 'Waiting for quota', 'the wait card\'s own words for that condition');
    assert.equal(leadView({ ...fell, primary: lead(ASTRA, 'main') }, { since: '02:14' }).why, 'left Main (gpt-6-astra)');
    assert.equal(leadView(fell).name, 'fallback from Settings · claude-opus-5.5', 'no time is said when the fact gives none');
    assert.doesNotMatch(said.name + said.why, /\$|\d+\.\d\d/, 'no money on the amber line');
});

// The sheet's head line by line: its words and the quotation standing on that line.
const headOf = (c) => {
    const quoted = c.popup().querySelectorAll('.card-model-pop-line').map((line) =>
        [line.querySelector('.card-model-pop-words'), line.querySelector('.card-model-cited').textContent]);
    return c.popup().querySelectorAll('.card-model-pop-words').map((words) =>
        [words.textContent, quoted.find(([own]) => own === words)?.[1] ?? null]);
};

test('cited words keep their exact text and published clipping fact, including away from the primary', () => {
    const cited = { text: '  Use GPT-6-astra\nfor <THIS> work 🙂  ', clipped: false };
    assert.equal(leadView(lead(ASTRA, 'owner_words')).cited, null);
    assert.deepEqual(leadView(lead(ASTRA, 'owner_words', { cited })).cited, cited);
    assert.deepEqual(leadView(lead(ASTRA, 'owner_words', { cited: { ...cited, clipped: true } })).cited,
        { ...cited, clipped: true });
    assert.deepEqual(leadView(lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'owner_words', { cited }) })).cited, cited);
});

test('a cited choice names the chooser even with an old dictionary, and translates without touching the citation', () => {
    const previous = currentPayload(), c = card();
    const cited = { text: 'Compare both drafts', clipped: false };
    const old = {
        'code:model.basis.owner_words': { text: 'по твоей просьбе', provenance: 'imported' },
        'code:model.basis.owner_press': { text: 'ты выбрал этот вариант', provenance: 'generated' },
    };
    try {
        applyPayload({ language: 'ru', entries: old });
        for (const [basis, why] of [['owner_words', CITED_WORDS], ['owner_press', CITED_OPTION]]) {
            withPassiveLookups(() => c.paint({ lead: lead(GLM, basis, { cited }) }));
            assert.equal(c.said('why'), 'Ouroboros chose it');
            assert.equal(c.record.leadModelDetail, `OpenRouter · ${GLM} · ${why}`);
            assert.ok(c.fact().getAttribute('aria-label').includes(why));
        }
        applyPayload({ language: 'ru', entries: { ...old,
            'code:model.basis.cited_choice': { text: 'Выбрал Ouroboros' },
            'code:model.basis.cited_option': { text: 'Ouroboros сослался на выбранный тобой вариант' },
        } });
        withPassiveLookups(() => resayCardModel(c.record));
        assert.equal(c.said('why'), 'Выбрал Ouroboros');
        assert.match(c.record.leadModelDetail, /Ouroboros сослался на выбранный тобой вариант$/);
        assert.equal(c.record.cardModel.view.said.cited.text, cited.text);
    } finally { c.unfollow(); applyPayload(previous); }
});

test('a wait-card move names its unchanged primary in ordinary ink, with no inferred pending route', async () => {
    const moved = lead(OPUS, 'owner', { primary: lead(ASTRA, 'main'), cause: 'wait_card', since: '2026-11-11T02:14:00Z' });
    const said = leadView(moved);
    assert.equal(said.fallback, false);
    assert.equal(said.name, 'claude-opus-5.5');
    assert.equal(said.why, 'your temporary choice · left Main (gpt-6-astra)');
    assert.equal(said.pending, '');
    assert.equal(leadView({ ...moved, primary: lead(GLM, 'room') }).why, 'your temporary choice · left glm-5.3');
    const c = card();
    c.paint({ lead: moved });
    assert.equal(c.part().dataset.basis, 'own');
    assert.equal(c.fact().classList.contains('model-fallback'), false);
    assert.equal(c.said('pending'), '');
    c.fact().click();
    await flush();
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent,
        'Model for this work · your temporary choice · left Main (gpt-6-astra)');
    assert.deepEqual(c.acts(), []);
    assert.deepEqual([c.rows()[0].key, c.rows()[0].name, c.rows()[0].facts], ['main', 'Main', 'this work will follow Main']);
    c.paint({ lead: { ...moved, pending: route(GLM) } });
    assert.equal(c.said('pending'), '→ glm-5.3 at the next step', 'a published pending route is still shown');
    assert.equal(c.said('why'), 'your temporary choice · left Main (gpt-6-astra)', 'a different pending route does not hide the primary left');
    // The same route picked for the work changes the choice's scope, though the same person makes it.
    c.paint({ lead: { ...moved, pending: lead(OPUS, 'owner') } });
    assert.equal(c.said('pending'), 'Next step: your choice for this work');
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent,
        'Model for this work · your temporary choice · left Main (gpt-6-astra) · Next step: your choice for this work');
    c.paint({ lead: lead(OPUS, 'owner', { pending: lead(OPUS, 'owner') }) });
    assert.equal(c.said('pending'), '', 'an unchanged chooser and scope say nothing');
    closeCardModel();
});

test('an accepted cited primary awaiting its first call is named as pending, not as a past departure', async () => {
    const c = card();
    const cited = { text: 'Use glm-5.3 next.', clipped: false };
    const primary = lead(GLM, 'owner_words', { cited });
    const moving = lead(ASTRA, 'main', { primary, pending: lead(GLM, 'owner_words', { cited }) });
    assert.equal(leadView(moving).why, '');
    c.paint({ lead: moving });
    c.fact().click();
    await flush();
    assert.deepEqual(headOf(c), [[`Model for this work · follows Main · → glm-5.3 at the next step · ${CITED_WORDS}`, cited.text]],
        'the waiting choice brings its own quotation, said once');
    // Without `pending.cited` the quotation stays on the primary it was published on; nothing was left.
    c.paint({ lead: { ...moving, pending: route(GLM) } });
    assert.equal(c.said('why'), '');
    assert.deepEqual(headOf(c), [[`Model for this work · follows Main · Primary: glm-5.3 · ${CITED_WORDS}`, cited.text],
        ['→ glm-5.3 at the next step', null]]);
    c.paint({ lead: lead(GLM, 'main', { primary, pending: lead(GLM, 'owner_words') }) });
    assert.equal(c.said('pending'), "Next step: Ouroboros's choice");
    assert.deepEqual(headOf(c), [[`Model for this work · follows Main · Primary: glm-5.3 · ${CITED_WORDS}`, cited.text],
        [`Next step: ${CITED_WORDS}`, null]]);
    c.paint({ lead: { ...primary, pending: lead(GLM, 'owner_words') } });
    assert.equal(c.said('pending'), '');
    assert.deepEqual(headOf(c), [[`Model for this work · ${CITED_WORDS}`, cited.text]]);
    closeCardModel();
});

test('the popover quotes authored words intact, reuses Show all, and labels a published excerpt', async () => {
    const c = card();
    const cited = { text: '  Use GPT-6-astra\nfor <THIS> work 🙂  ', clipped: true };
    const view = { lead: lead(ASTRA, 'owner_words', { cited }) };
    c.paint(view);
    c.fact().click();
    await flush();
    const quote = c.popup().querySelector('.card-model-cited');
    const line = c.popup().querySelector('.card-model-pop-line');
    const toggle = c.popup().querySelector('.chat-clamp-toggle');
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, `Model for this work · ${CITED_WORDS}`);
    assert.equal(line.children[1].textContent, ' “');
    assert.equal(line.children.at(-1).textContent, '”');
    assert.equal(quote.dataset.i18nAuthored, '');
    assert.equal(quote.textContent, cited.text);
    assert.equal(quote.children.length, 0, 'the owner\'s angle brackets never become markup');
    assert.equal(c.popup().querySelector('.card-model-cited-note').textContent, 'Excerpt; the original quotation is longer.');
    line.scrollHeight = 500;
    line.clientHeight = 80;
    toggle.click();
    assert.equal(line.dataset.expanded, '1');
    assert.equal(toggle.textContent, 'Show less');
    c.paint(view);
    assert.equal(c.popup().querySelector('.card-model-cited'), quote, 'an unchanged read preserves the authored node and expansion');
    assert.equal(line.dataset.expanded, '1');
    line.scrollTop = 300;
    toggle.click();
    assert.equal(line.dataset.expanded, undefined);
    assert.equal(line.scrollTop, 0, 'Show less returns to the start of the quotation');
    assert.equal(toggle.textContent, 'Show all');
    assert.equal(toggle.hidden, false);
    assert.equal(quote.textContent, cited.text, 'neither expansion nor collapse rewrites a byte');

    c.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'owner_words', { cited: { ...cited, clipped: false } }) }) });
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, `Left gpt-6-astra · ${CITED_WORDS}`);
    // Its own choice for the work stays named as its own while a fallback answers; an inherited primary needs no name.
    c.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'mind', { own: true }) }) });
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, 'Left gpt-6-astra · Ouroboros chose it in Cyber Pro');
    c.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'room') }) });
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, 'Left gpt-6-astra');
    c.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'owner_words', { cited: { ...cited, clipped: false } }) }) });
    assert.equal(c.popup().querySelector('.card-model-cited').textContent, cited.text);
    assert.equal(c.popup().querySelector('.card-model-cited-note'), null, 'a whole published span has no excerpt label');
    assert.equal(c.acts().length, 3);
    c.paint({ lead: lead(GLM, 'owner') });
    assert.equal(c.popup().querySelector('.card-model-cited'), null);
    assert.equal(c.popup().querySelector('.chat-clamp-toggle'), null, 'no empty quotation or toggle without a cite');
    closeCardModel();
});

test('a pending route shows both models and when the change lands; the same binding shows none', () => {
    const moving = lead(ASTRA, 'main', { pending: route(GLM) });
    assert.equal(leadView(moving).pending, '→ glm-5.3 at the next step');
    assert.equal(leadView(moving, { queued: true }).pending, '→ glm-5.3 when it starts');
    assert.equal(leadView(lead(ASTRA, 'main', { pending: route(ASTRA) })).pending, '');
    assert.equal(leadView(lead(ASTRA, 'main')).pending, '');
});

test('the fact owns its dedicated model slot and a repaint of the meta line never touches it', () => {
    const c = card();
    assert.equal(c.paint({ lead: lead(ASTRA, 'main') }), true);
    assert.equal(c.model.hidden, false, 'model slot shown once a lead is painted');
    assert.ok(c.model.children[0] === c.part(), 'mounted in its dedicated model slot');
    assert.ok(c.record.metaEl === c.meta, 'metaEl stays untouched (no wrapper hijack)');
    assert.ok(c.meta.children.length === 1 && c.meta.children[0] === c.tools, 'meta line kept its own children');
    assert.equal(c.rerenders.length, 1, 'the line is written once more: it no longer names the model itself');
    assert.equal(c.said('name'), 'gpt-6-astra');
    assert.equal(c.said('why'), '');
    assert.equal(c.record.leadModelDetail, 'Codex · gpt-6-astra · follows Main');
    const node = c.fact();
    c.record.metaEl.innerHTML = '<span class="chat-live-meta-part">4 tool calls</span>';  // chat_activity.js repaints
    c.paint({ lead: lead(ASTRA, 'main') });
    assert.ok(c.fact() === node, 'the same node: an open popover keeps its anchor');
    assert.equal(c.rerenders.length, 1, 'an unchanged fact asks for nothing');
    const [run] = c.part().children;
    assert.deepEqual([...run.children], [node], 'no separator to strand when the next fact wraps');
});

test('a queued rules choice names no route until the lead arrives; the open model sheet stays anchored', async () => {
    const c = card();
    assert.equal(c.paint({ lead: lead('', 'rules'), queued: true, processing: { choice: 'economy' } }), true);
    const anchor = c.fact();
    assert.equal(c.said('name'), 'By my rules');
    assert.equal(c.said('pillTier'), '');
    assert.equal(c.record.leadModelDetail, 'By my rules');
    assert.match(anchor.getAttribute('aria-label'), /^By my rules,/);
    assert.equal(c.reads.catalog, 0, 'the undecided fact requests no provider descriptor');
    anchor.click();
    await flush();
    const popup = c.popup();
    assert.equal(popup.querySelector('.card-model-pop-words').textContent, 'Model for this work · By my rules');
    assert.ok(c.rows().every((row) => !row.selected), 'neither Main nor a named route has been assigned');
    assert.deepEqual(c.reads.processing, [], 'there is no route to price');

    c.paint({ lead: lead(GLM, 'rules'), queued: false });
    assert.equal(c.fact(), anchor);
    assert.equal(c.popup(), popup);
    assert.equal(c.said('name'), 'glm-5.3');
    assert.equal(c.said('why'), 'by your rules');
    assert.equal(c.rows().find((row) => row.key === `route|${GLM}`)?.selected, true, 'the open list marks the lead once it arrives');
    closeCardModel();
});

test('an owner can replace the queued rules choice with Main or a named model', async () => {
    for (const [key, body, model, basis] of [
        ['main', { action: 'follow' }, ASTRA, 'main'],
        [`route|${GLM}`, { action: 'set', model: GLM, use_local: false }, GLM, 'owner'],
    ]) {
        const c = card({ answer: { ok: true, task_id: 't1', applied: 'at_start', lead: lead(model, basis) } });
        c.paint({ lead: lead('', 'rules'), queued: true });
        c.fact().click();
        await flush();
        await c.take(key);
        // DOM dispatch does not await the model POST. Wait for its receipt, without publishing a newer state body.
        await flush();
        assert.deepEqual(c.calls, [['t1', body]]);
        assert.deepEqual(c.toasts, [[APPLIED_WORDS.at_start, 'ok']]);
        assert.equal(c.record.lead.model, model);
        assert.equal(c.record.lead.basis, basis);
        assert.notEqual(c.said('name'), 'By my rules');
        assert.equal(c.popup(), null);
    }
});

test('a choice and a pending switch are separate facts whose text can wrap without a trailing dot', () => {
    const c = card();
    c.paint({ lead: lead(GLM, 'owner') });
    const why = c.part().querySelector('.card-model-why');
    const pending = c.part().querySelector('.card-model-pending');
    assert.equal(c.said('why'), 'you chose it');
    assert.equal(pending.hidden, true);
    c.paint({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }) });
    assert.equal(pending.querySelector('.card-model-words').textContent, '→ gpt-6-astra at the next step');
    assert.equal(pending.hidden, false);
    c.paint({ lead: lead(GLM, 'room') });
    assert.equal(why.hidden, true, 'an inherited model says no basis on the face');
    assert.equal(pending.hidden, true);
});

test('a subscription source wears a program mark before any catalog read, and a late descriptor repaints the mounted card', async () => {
    const c = card();
    const mark = () => c.part().querySelector('.card-model-mark').innerHTML;
    c.paint({ lead: lead(ASTRA, 'main') });
    // Cold start: the source's id is Codex's own key, so the program's glyph stands before any read answers.
    assert.equal(c.reads.catalog, 1, 'the fact asks for the store\'s one first read');
    assert.ok(mark().includes(HARNESS_MARKS.codex.path), 'Codex wears its own glyph, never a letter');
    assert.equal(c.said('name'), 'gpt-6-astra', 'unique brand mark omits redundant provider label on face');
    await flush();  // the read the paint asked for settles before its descriptor is replaced
    // A late descriptor whose harness binding is explicitly empty repaints to the neutral mark and shows source words.
    c.store.adopt({ ...CATALOG, model_sources: [{ id: 'codex', label: 'Codex Work', credentialHarness: '' }] });
    await flush();
    assert.ok(mark().includes(GENERIC_HARNESS_MARK.path), 'the record wins: the generic mark, never an invented logo');
    assert.equal(c.said('name'), 'Codex Work · gpt-6-astra');
    assert.equal(c.reads.catalog, 1, 'a repaint starts no second read');
    // The descriptor naming the program again repaints back to brand mark + short model name.
    c.store.adopt(CATALOG);
    await flush();
    assert.ok(mark().includes(HARNESS_MARKS.codex.path), 'the descriptor names the program again');
    assert.equal(c.said('name'), 'gpt-6-astra');
    assert.equal(c.reads.catalog, 1);
});

test('a truly unknown subscription source wears the generic mark beside its own name, and a descriptor overrides it', async () => {
    const c = card();
    const mark = () => c.part().querySelector('.card-model-mark').innerHTML;
    c.paint({ lead: lead('claudexor::claude-code=claude-opus-5.5', 'main') });
    // claude-code is no HARNESS_MARKS key: the neutral mark beside its own name, never a letter or a guess.
    assert.ok(mark().includes(GENERIC_HARNESS_MARK.path), 'a source no key names keeps the neutral mark');
    assert.equal(c.said('name'), 'claude-code · claude-opus-5.5');
    await flush();  // the read the paint asked for settles before its descriptor is replaced
    c.store.adopt({ ...CATALOG, model_sources: [{ id: 'claude-code', label: 'Claude Code', credentialHarness: 'claude' }] });
    await flush();
    assert.ok(mark().includes(HARNESS_MARKS.claude.path), 'the descriptor\'s program takes over the mark');
    assert.equal(c.said('name'), 'claude-opus-5.5', 'recognized brand mark drops redundant prefix on face');
    assert.equal(c.record.leadModelDetail, 'Claude Code · claude-opus-5.5 · follows Main');
});

test('the room\'s catalogue follow repaints its mounted subscription cards through the viewport seam, and teardown releases it', async () => {
    // Only the instrumented room listener below subscribes to `store`, so teardown cannot be masked by a second one.
    const c = card({ follow: false });
    const record2 = { groupId: 't2', metaEl: c.doc.createElement('div') };
    c.records.set('t2', record2);
    let subscribes = 0;
    let unsubscribes = 0;
    const origSubscribe = c.store.subscribe.bind(c.store);
    c.store.subscribe = (fn) => {
        subscribes += 1;
        const off = origSubscribe(fn);
        return () => { unsubscribes += 1; off(); };
    };
    // The room's one follow over its own record map; each pass into the viewport seam counts here.
    const seams = [];
    // A name's real words are its own three spans, joined. A parent's stub textContent is empty whatever the card
    // says, so it could never show a repaint or its absence.
    const nameOf = (node) => node.children.filter((span) => !span.hidden).map((span) => span.textContent).join('').replaceAll('\u00a0', ' ');
    const unfollow = followCardCatalogue({ store: c.store, records: c.records, viewport: (write) => { seams.push(1); return write(); } });
    assert.equal(subscribes, 1, 'one subscription for the room, whatever it holds');
    c.paint({ lead: lead(ASTRA, 'main') });
    paintCardModel(record2, { target: 't2', main: route(ASTRA), lead: lead('claudexor::claude-code=claude-opus-5.5', 'main') },
        { store: c.store, coarse: () => false, place: () => ({ reposition() {}, destroy() {} }), toast() {}, rerender() {}, act: async () => ({}) });
    await flush();
    // The follow repaints only subscription cards; a plain API card is not its pass.
    seams.length = 0;
    c.store.adopt({ ...CATALOG, model_sources: [{ id: 'claude-code', label: 'Claude Code', credentialHarness: 'claude' }] });
    await flush();
    assert.ok(seams.length >= 1, 'a new catalogue repaints through the room\'s seam');
    assert.ok(c.part().querySelector('.card-model-mark').innerHTML.includes(HARNESS_MARKS.codex.path));
    assert.ok(record2.cardModel.part.querySelector('.card-model-mark').innerHTML.includes(HARNESS_MARKS.claude.path));
    // An announce that brings no new catalogue is no reason to touch the room: a tier press or a pin enters the
    // seam no time, and one new catalogue enters it once.
    seams.length = 0;
    c.store.adoptTiers({ main: 'fast', default: 'standard' });
    await c.store.setPinned(route(GLM), true);
    await flush();
    assert.equal(seams.length, 0, 'a tier or pin announce repaints no card: the seam is not entered');
    c.store.adopt({ ...CATALOG, model_sources: [{ id: 'codex', label: 'Codex II', credentialHarness: '' },
        { id: 'claude-code', label: 'Claude Code', credentialHarness: '' }] });
    await flush();
    assert.equal(seams.length, 1, 'one new catalogue, one pass through the room\'s seam');
    // A card the room let go is not repainted; its disposal needs no rerender of the dying card. The words of both
    // cards are read from their own spans: the catalogue now names the released card's source by another label,
    // which the held card took and the released one never saw.
    const rerendersBefore = c.rerenders.length;
    const goneName = c.record.cardModel.name;
    const goneSaid = nameOf(goneName);
    assert.equal(disposeCardModel(c.record), true);
    assert.equal(c.rerenders.length, rerendersBefore, 'teardown does not rerender the dying card');
    c.records.delete('t1');
    c.store.adopt({ ...CATALOG, model_sources: [{ id: 'codex', label: 'Codex Later', credentialHarness: '' },
        { id: 'claude-code', label: 'CC Later', credentialHarness: '' }] });
    await flush();
    assert.equal(nameOf(record2.cardModel.name), 'CC Later · claude-opus-5.5', 'the card the room holds follows the rename');
    assert.equal(goneSaid, 'Codex II · gpt-6-astra', 'before it went, the released card carried the words it was given');
    assert.equal(nameOf(goneName), goneSaid, 'a disposed card is not the room\'s anymore: the rename left its words alone');
    // The disposer ends the room's subscription: a store change repaints nothing after it,
    // and any card still held keeps the label and mark it already drew.
    seams.length = 0;
    unfollow();
    assert.equal(unsubscribes, 1, 'the room\'s teardown unsubscribes its one follow');
    c.store.adopt({ ...CATALOG, model_sources: [{ id: 'claude-code', label: 'CC After Teardown', credentialHarness: 'claude' }] });
    await flush();
    assert.equal(seams.length, 0, 'no repaint pass after the room\'s disposer');
    assert.equal(nameOf(record2.cardModel.name), 'CC Later · claude-opus-5.5', 'a held card keeps its label after room teardown');
    assert.ok(record2.cardModel.part.querySelector('.card-model-mark').innerHTML.includes(GENERIC_HARNESS_MARK.path),
        'a held card keeps its mark after room teardown');
});

test('a detached card stays the room\'s: a remount or a reveal repaints, and no catalogue read is asked again', async () => {
    const c = card();
    c.paint({ lead: lead(ASTRA, 'main') });
    await flush();
    assert.equal(c.reads.catalog, 1);
    const node = c.fact();
    // A reveal detaches the DOM only: the record stays on the room\'s map and repaints when the catalogue changes.
    c.record.root = { isConnected: false };
    c.store.adopt({ ...CATALOG, model_sources: [{ id: 'codex', label: 'Codex Detached', credentialHarness: '' }] });
    await flush();
    assert.ok(c.part().querySelector('.card-model-mark').innerHTML.includes(GENERIC_HARNESS_MARK.path),
        'a detached card is repainted like any other: the room decides what is live, not isConnected');
    assert.equal(c.said('name'), 'Codex Detached · gpt-6-astra');
    assert.equal(c.fact(), node, 'the same nodes: the repaint never re-created the fact');
    assert.equal(c.reads.catalog, 1, 'a repaint asks for no read');
});

test('a catalogue repaint brings no tiers back: a Main tier press stands after the store announces it', async () => {
    const c = card();
    c.paint({ lead: lead(ASTRA, 'main'), tiers: { main: '', default: 'standard' } });
    await flush();
    c.store.adoptTiers({ main: 'fast', default: 'standard' });  // the owner's Main tier press (composer_model.js)
    await flush();
    assert.deepEqual(c.store.tiers(), { main: 'fast', default: 'standard' }, 'the pressed tier stays after the store announces it');
});

test('two mounted cards that remember different tiers and one catalog change: the adoptions stop', async () => {
    const d = card();
    let adopts = 0;
    const adopt = d.store.adoptTiers;
    d.store.adoptTiers = (tiers) => { adopts += 1; if (adopts <= 50) adopt(tiers); };
    d.paint({ lead: lead(ASTRA, 'main'), tiers: { main: '', default: 'standard' } });
    await flush();
    paintCardModel(card().record, { lead: lead(ASTRA, 'main'), target: 't2', main: route(ASTRA), tiers: { main: 'fast', default: 'standard' } },
        { store: d.store, coarse: () => false, place: () => ({ reposition() {}, destroy() {} }), toast() {}, rerender() {}, act: async () => ({}) });
    await flush();
    assert.equal(adopts, 2, 'each body that arrives adopts its tiers once; repaints adopt none, so the chain ends');
});

test('a new view from the server adopts its tiers, also on a card that already holds one', () => {
    const c = card();
    c.paint({ lead: lead(ASTRA, 'main'), tiers: { main: '', default: 'standard' } });
    assert.deepEqual(c.store.tiers(), { main: '', default: 'standard' });
    c.paint({ lead: lead(ASTRA, 'main'), tiers: { main: 'fast', default: 'standard' } });
    assert.deepEqual(c.store.tiers(), { main: 'fast', default: 'standard' }, 'a body naming new tiers is adopted');
});

test('unchanged why and pending word nodes stay mounted across repaints', () => {
    const c = card();
    c.paint({ lead: lead(ASTRA, 'main') });
    assert.equal(c.part().querySelector('.card-model-why').hidden, true);
    c.paint({ lead: lead(GLM, 'owner') });
    assert.equal(c.part().querySelector('.card-model-why').hidden, false);
    c.paint({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }) });
    const words = c.part().querySelector('.card-model-pending').children[0];
    c.paint({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }) });
    assert.equal(c.part().querySelector('.card-model-pending').children[0], words, 'unchanged words stay mounted');
});

test('a late dictionary updates the model face without a next-step act or sheet replacement', async () => {
    const previous = currentPayload(), c = card();
    try {
        c.paint({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }) });
        const button = c.fact();
        const words = c.part().querySelector('.card-model-pending').children[0];
        assert.equal(c.said('why'), 'you chose it');
        const handle = openCardModel(c.record);
        await flush();
        const popup = handle.popup;
        const before = structuredClone(c.reads);
        applyPayload({ language: 'ru', entries: { 'code:model.basis.owner': { text: 'ты выбрал' },
            'code:model.card.aria_role': { text: 'модель этой работы' },
            '→ {model} at the next step': { text: 'Следом {model}' } } });
        withPassiveLookups(() => resayCardModel(c.record));
        assert.equal(c.fact(), button);
        assert.equal(c.said('name'), 'glm-5.3');
        assert.equal(c.said('why'), 'ты выбрал');
        assert.match(c.record.leadModelDetail, /z-ai\/glm-5.3 · ты выбрал$/);
        assert.match(button.getAttribute('aria-label'), /ты выбрал, модель этой работы$/);
        assert.match(words.textContent, /^Следом .*gpt-6-astra/);
        assert.equal(words, c.part().querySelector('.card-model-pending').children[0]);
        assert.equal(handle.popup, popup);
        assert.deepEqual(c.reads, before);
        assert.deepEqual(c.calls, []);
    } finally { closeCardModel(); applyPayload(previous); }
});

test('the fact is a button where the server offers the model control and plain text where it does not', () => {
    const c = card();
    c.paint({ lead: lead(GLM, 'owner') });
    assert.equal(c.fact().tagName, 'BUTTON');
    // The shared quiet control: no body and no shadow at rest, never a raised capsule on the facts row.
    assert.ok(c.fact().classList.contains('btn') && c.fact().classList.contains('btn-sm') && c.fact().classList.contains('btn-ghost'));
    assert.equal(c.fact().classList.contains('btn-default'), false);
    assert.equal(c.fact().getAttribute('aria-haspopup'), 'dialog');
    assert.equal(c.fact().getAttribute('aria-label'), 'glm-5.3, z-ai/glm-5.3, OpenRouter, you chose it, this work\'s model');
    assert.equal(c.said('why'), 'you chose it', 'a choice changes what the reader expects: the face says it');
    assert.equal(c.part().dataset.basis, 'own');
    // A room's model nobody chose there is its initial one: inherited, so the face says nothing of it, while the
    // fact's accessible name and the sheet's head keep that basis whole.
    c.paint({ lead: lead(GLM, 'room', { copied: true }) });
    assert.equal(c.fact().getAttribute('aria-label'), 'glm-5.3, z-ai/glm-5.3, OpenRouter, this room\'s initial model, this work\'s model');
    assert.equal(c.said('why'), '');
    assert.equal(c.record.leadModelDetail, 'OpenRouter · z-ai/glm-5.3 · this room\'s initial model', 'Details keep the basis');
    openCardModel(c.record);
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, 'Model for this work · this room\'s initial model');
    closeCardModel();
    c.paint({ lead: lead(GLM, 'owner') });
    c.paint({ lead: lead(GLM, 'owner'), target: '' });
    assert.equal(c.fact().tagName, 'SPAN', 'without the control it is text');
    assert.equal(c.fact().classList.contains('btn'), false, 'plain text carries no button classes');
    assert.equal(c.fact().listeners.size, 0, 'and nothing to press');
    assert.equal(openCardModel(c.record), null, 'no popover without the control');
    assert.equal(c.popup(), null);
    assert.equal(c.said('name'), 'glm-5.3', 'the words stay');
});

test('a fallback is amber and a follower is not; amber ends when the server\'s fact says so', () => {
    const c = card();
    c.paint({ lead: lead(ASTRA, 'main') });
    assert.equal(c.fact().classList.contains('model-fallback'), false);
    assert.equal(c.fact().classList.contains('btn-ghost'), true);
    assert.equal(c.fact().classList.contains('btn-warn'), false);
    assert.equal(c.part().dataset.basis, 'main');
    c.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'main'), since: 5 }), sinceMs: todayAt0214() });
    assert.equal(c.fact().classList.contains('model-fallback'), true);
    assert.equal(c.fact().classList.contains('btn-warn'), true, 'pressable fallback switches to btn-warn');
    assert.equal(c.fact().classList.contains('btn-ghost'), false);
    assert.equal(c.part().dataset.basis, 'fallback');
    assert.equal(c.said('name'), 'fallback from Settings claude-opus-5.5 since 02:14');
    assert.equal(c.said('why'), 'left Main (gpt-6-astra)');
    c.paint({ lead: lead(ASTRA, 'main') });
    assert.equal(c.fact().classList.contains('model-fallback'), false, 'the next fact is not a fallback: no amber');
    assert.equal(c.fact().classList.contains('btn-warn'), false);
    assert.equal(c.fact().classList.contains('btn-ghost'), true);
    assert.equal(c.said('why'), '');
});

test('a work whose fact is gone hides the model slot and gets back the line it had', () => {
    const c = card();
    c.paint({ lead: lead(GLM, 'room') });
    assert.equal(c.record.lead.model, GLM);
    assert.equal(c.model.hidden, false);
    assert.equal(c.paint(null), false);
    assert.equal(c.model.hidden, true, 'empty model slot hides cleanly');
    assert.ok(c.meta.children.length === 1 && c.meta.children[0] === c.tools, 'the line as it was');
    assert.ok(c.record.metaEl === c.meta);
    assert.equal(c.record.lead, null);
    assert.equal(c.record.leadModelDetail, '');
    assert.equal(c.rerenders.length, 2, 'written again: the line names the model itself');
    assert.equal(c.paint(null), false, 'a card that never had a fact is left alone');
    assert.equal(c.rerenders.length, 2);
});

test('the sheet is the composer\'s Model sheet; its Main row is the one way to follow Main and says so', async () => {
    const c = card();
    c.paint({ lead: lead(GLM, 'owner') });
    c.fact().click();
    await flush();
    assert.equal(c.fact().getAttribute('aria-expanded'), 'true');
    assert.deepEqual([c.popup().getAttribute('role'), c.popup().getAttribute('aria-label'), c.popup().parentNode === c.doc.body],
        ['dialog', 'Model for this work', true]);
    // This work's own words and acts above the field and its help, its tier at the foot: in order, each by its classes.
    const parts = [['card-model-head'], ['chat-model-search', 'ui-search'], ['ui-field-help'], ['model-sheet-list'], ['model-tier']];
    assert.equal(c.popup().children.length, parts.length);
    parts.forEach((names, at) => names.forEach((name) => assert.ok(c.popup().children[at].classList.contains(name), `${at}: ${name}`)));
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, 'Model for this work · you chose it');
    assert.deepEqual(c.acts(), [], 'no separate action: the list\'s Main row is the way');
    assert.equal(c.popup().querySelector('.card-model-acts').hidden, true);
    assert.deepEqual(c.outline(), ['main', '§ Recent', `route|${GLM} * -pin`, 'sources'], 'the work\'s own model is the chosen row');
    assert.deepEqual([c.rows()[0].name, c.rows()[0].facts, c.rows()[0].pin], ['Main', 'this work will follow Main', null]);
    assert.equal(c.rows()[1].facts, 'OpenRouter · paid by key', 'any other row keeps its route\'s facts');
    assert.equal(c.tierView().scope, 'Default · for this work from its next call and its new subagents without a tier of their own; the running call and started subagents keep theirs');
    assert.ok(c.doc.activeElement === c.popup().querySelector('.chat-model-query'), 'a keyboard types at once');
    c.fact().click();
    assert.equal(c.popup(), null, 'a second press closes it');
    assert.equal(c.fact().getAttribute('aria-expanded'), 'false');

    c.paint({ lead: lead(ASTRA, 'main'), queued: true });
    c.fact().click();
    await flush();
    assert.deepEqual(c.acts(), []);
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, 'Model for this work · follows Main');
    assert.deepEqual([c.rows()[0].selected, c.rows()[0].facts], [true, 'this work follows Main'], 'Main\'s row is its own');
    assert.equal(c.tierView().scope, 'Default · for this work when it starts, and its new subagents without a tier of their own', 'a queued work says when a change lands');
    // A follower whose next step is another route has not arrived yet: the row still says what a press does.
    c.paint({ lead: lead(GLM, 'main', { pending: route(ASTRA) }) });
    assert.deepEqual([c.rows()[0].selected, c.rows()[0].facts], [false, 'this work will follow Main']);
    closeCardModel();
    assert.equal(c.popup(), null);
});

test('a pick sets this work\'s model, Main\'s row follows Main, and the answer says when it applies', async () => {
    const c = card({ recents: [route(GLM), route(ASTRA)] });
    c.paint({ lead: lead(ASTRA, 'main') });
    c.fact().click();
    await flush();
    await c.take(`route|${GLM}`);
    await flush();
    assert.deepEqual(c.calls, [['t1', { action: 'set', model: GLM, use_local: false }]]);
    assert.deepEqual(c.toasts, [[APPLIED_WORDS.next_step, 'ok']]);
    assert.equal(c.popup(), null, 'the act closes its sheet');
    assert.equal(c.said('name'), 'glm-5.3', 'the answer\'s own fact stands on the card');
    assert.equal(c.said('why'), 'you chose it');

    c.reply.value = { ok: true, task_id: 't1', applied: 'at_start', lead: lead(GLM, 'owner', { pending: route(ASTRA) }) };
    c.fact().click();
    await flush();
    await c.take('main');
    await flush();
    assert.deepEqual(c.calls[1], ['t1', { action: 'follow' }], 'Main\'s row: the work follows Main');
    assert.deepEqual(c.toasts[1], [APPLIED_WORDS.at_start, 'ok']);
    assert.equal(c.said('pending'), '→ gpt-6-astra at the next step');
    assert.equal(c.calls.length, 2, 'one write per press');

    // Main's model as a row is that model: it becomes this work's own, never a follow of Main.
    c.reply.value = null;
    c.paint({ lead: lead(ASTRA, 'main') });
    c.fact().click();
    await flush();
    await c.take(`route|${ASTRA}`);
    await flush();
    assert.deepEqual(c.calls[2], ['t1', { action: 'set', model: ASTRA, use_local: false }]);
    assert.equal(c.said('why'), 'you chose it');

    // A work that already follows Main: its Main row is no act; a work's own model again is none either.
    c.paint({ lead: lead(ASTRA, 'main') });
    c.fact().click();
    await flush();
    await c.take('main');
    await flush();
    assert.deepEqual([c.calls.length, c.popup()], [3, null], 'nothing is sent; the sheet closes');
    c.paint({ lead: lead(GLM, 'owner') });
    c.fact().click();
    await flush();
    await c.take(`route|${GLM}`);
    await flush();
    assert.deepEqual([c.calls.length, c.popup()], [3, null]);
});

test('the route a work is on, on a server engine, chosen again is sent: the server asks this work\'s own answer, which rides the same act', async () => {
    // A work in a room keeps the room's model, never the room's answer, and a wait for that answer names this card. The
    // route it is on, pressed again, is a set: the server's preview is answered in the shared dialog and the answer is
    // sent once with the same act, which makes the route this work's own choice, as any set does. Cancel sends nothing
    // more. The same local or key route again is no act.
    const VPS = 'claudexor@vps::codex=gpt-6-astra';
    const FINGERPRINT = 'f'.repeat(32);
    const asked = [];
    const press = { value: true };
    const shown = stubDocument();
    const c = card({ recents: [route(VPS), route(GLM)], confirm: (preview) => confirmRecipients({ preview, doc: shown,
        confirmLabel: 'Confirm and switch', dialog: async (options) => {
            const content = shown.createElement('section');
            options.content.mount(content);
            asked.push([options.confirmLabel, content.querySelector('.recipient-send-name')?.textContent]);
            return press.value;
        } }) });
    const unconfirmed = Object.assign(new Error('Not confirmed for this work. Nothing changed.'), { status: 409,
        body: { ok: false, reason_code: 'remote_recipient_unconfirmed', recipients: { needed: true, fingerprint: FINGERPRINT,
            recipients: [{ engine: 'vps', label: 'vps', source: 'codex', store: 'store-vps',
                sends: [{ scope: 'work', role: 'lead', model: VPS, carries: 'This work\'s conversation' }] }] } } });
    c.reply.value = (act) => (act.recipient_confirmation && !act.recipient_confirmation.preview
        ? { ok: true, task_id: 't1', applied: 'next_step', lead: lead(VPS, 'owner') } : unconfirmed);
    c.paint({ lead: lead(VPS, 'room', { copied: true }) });
    c.fact().click();
    await flush();
    await c.take(`route|${VPS}`);
    await flush();
    const set = { action: 'set', model: VPS, use_local: false };
    const preview = { ...set, recipient_confirmation: { preview: true, media_scope: 'work' } };
    const saved = { ...set, recipient_confirmation: { fingerprint: FINGERPRINT } };
    assert.deepEqual(c.calls, [['t1', preview], ['t1', set], ['t1', saved]]);
    assert.deepEqual(asked, [['Confirm and switch', 'This work · This work']], 'the shared dialog, for this work alone');
    assert.deepEqual([c.toasts, c.popup(), c.said('why')], [[[APPLIED_WORDS.next_step, 'ok']], null, 'you chose it']);
    // Cancelled: one refused set, nothing more; the card says what it said before and closes nothing itself (on the
    // page the dialog takes the focus, which closes the floating sheet as any press outside it does).
    press.value = false;
    c.paint({ lead: lead(VPS, 'room', { copied: true }) });
    c.fact().click();
    await flush();
    await c.take(`route|${VPS}`);
    await flush();
    // Still the room's initial model, not this work's choice: the face says no inherited basis, its sheet and the
    // fact's accessible name say which one.
    assert.deepEqual([c.calls.slice(3), c.toasts.length, c.said('why')], [[['t1', preview], ['t1', set]], 1, '']);
    assert.ok(c.popup(), 'a decline closes nothing by itself');
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, 'Model for this work · this room\'s initial model');
    assert.ok(c.fact().getAttribute('aria-label').includes('this room\'s initial model'));
    c.fact().click();  // closed by its control
    // An already confirmed route, chosen again: one set the server accepts as it is.
    c.reply.value = null;
    c.paint({ lead: lead(VPS, 'room') });
    c.fact().click();
    await flush();
    await c.take(`route|${VPS}`);
    await flush();
    assert.deepEqual([c.calls.slice(5), c.said('why')], [[['t1', preview], ['t1', set]], 'you chose it']);
    // A key route and the local lane, chosen again: no act, the sheet closes.
    for (const own of [route(GLM), route('qwen3-8b-q4_k_m.gguf', true)]) {
        const plain = card({ recents: [own] });
        plain.paint({ lead: lead(own.model, 'owner', { use_local: own.use_local }) });
        plain.fact().click();
        await flush();
        await plain.take(`${own.use_local ? 'local' : 'route'}|${own.model}`);
        await flush();
        assert.deepEqual([plain.calls, plain.popup()], [[], null], own.model);
    }
});

test('a pending switch is this work\'s choice in its sheet, and the route still serving cancels it before the next step', async () => {
    const c = card({ recents: [route(GLM), route(OPUS)] });
    const title = () => c.popup().querySelector('.card-model-pop-words').textContent;
    // Model A (GLM) serves the sent call; the owner chose B (Astra), which lands at the next step.
    c.paint({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }) });
    c.fact().click();
    await flush();
    assert.equal(title(), 'Model for this work · you chose it · → gpt-6-astra at the next step');
    assert.deepEqual(c.outline().slice(0, 4), ['main', '§ Recent', `route|${GLM} -pin`, `route|${OPUS} -pin`], 'A is no longer the chosen row');
    assert.equal(c.rows()[0].facts, 'this work will follow Main');
    c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: lead(GLM, 'owner') };
    await c.take(`route|${GLM}`);
    await flush();
    assert.deepEqual(c.calls, [['t1', { action: 'set', model: GLM, use_local: false }]], 'A again is an act: it cancels B');
    assert.equal(c.said('pending'), '', 'the card stays on A');
    // A work that follows Main with a chosen B pending: Main's row is the cancel, B the chosen row.
    c.paint({ lead: lead(GLM, 'main', { pending: route(OPUS) }) });
    c.fact().click();
    await flush();
    assert.deepEqual([c.rows()[0].selected, c.outline().includes(`route|${OPUS} * -pin`)], [false, true]);
    c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: lead(GLM, 'main') };
    await c.take('main');
    await flush();
    assert.deepEqual(c.calls[1], ['t1', { action: 'follow' }]);
    // A work on its own A asked to follow Main (Main is Astra): A cancels that too.
    c.paint({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }) });
    c.fact().click();
    await flush();
    let answer;
    c.reply.value = new Promise((resolve) => { answer = resolve; });
    const press = c.take(`route|${GLM}`);
    await flush();
    // A stale answer: the switch landed in a newer body while the press was on its way; the card keeps that body.
    c.paint({ lead: lead(ASTRA, 'owner') });
    answer({ ok: true, task_id: 't1', applied: 'next_step', lead: lead(GLM, 'owner') });
    await press;
    await flush();
    assert.deepEqual(c.calls[2], ['t1', { action: 'set', model: GLM, use_local: false }]);
    assert.equal(c.said('name'), 'gpt-6-astra', 'the newer body stands, not the stale answer');
    // A withdrawn control takes the open sheet with it; nothing is sent from it.
    c.paint({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }) });
    c.fact().click();
    await flush();
    assert.ok(c.popup());
    c.paint({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }), target: null });
    assert.equal(c.popup(), null, 'the control went: so did its sheet');
    assert.equal(c.calls.length, 3);
});

test('a Pin in a work\'s sheet acts on no work: it pins the model for every sheet and leaves this one open', async () => {
    const c = card();
    c.paint({ lead: lead(ASTRA, 'main') });
    c.fact().click();
    await flush();
    await c.pin(`route|${GLM}`);
    await flush();
    assert.deepEqual([c.pinned.writes, c.calls, c.toasts], [[{ model_pins: { pin: [route(GLM)] } }], [], []]);
    assert.ok(c.popup(), 'still open');
    assert.deepEqual(c.outline(), ['main *', '§ Pinned', `route|${GLM} +pin`, 'sources']);
    closeCardModel();
});

test('a refusal is said in the sheet in the owner\'s words; the fact and the sheet stay as they were', async () => {
    const refused = (code, status, message = code.replaceAll('_', ' ')) => Object.assign(new Error(message), { status, body: { error: message, reason_code: code, task_id: 't1' } });
    const c = card({ answer: refused('task_not_live', 404) });
    const status = () => c.popup().querySelector('.card-model-refusal');
    const words = () => (status().hidden ? '' : status().children[0].textContent);
    c.paint({ lead: lead(GLM, 'owner') });
    c.fact().click();
    await flush();
    assert.equal(status().hidden, true, 'nothing is said before an act is refused');
    await c.take('main');
    await flush();
    assert.deepEqual([words(), status().children[1].hidden], ['This work has already ended.', true], 'a decided refusal offers no retry');
    assert.deepEqual(c.toasts, [], 'said on the card, not beside it');
    assert.ok(c.popup(), 'still open: another model can be picked');
    assert.equal(c.said('name'), 'glm-5.3');

    // Delivery failed after saving. Retry sends the same request id again.
    c.reply.value = refused('model_wake_failed', 503);
    await c.take('main');
    await flush();
    assert.deepEqual([words(), status().children[1].hidden, status().children[1].textContent],
        ['Your choice is saved. Delivery to the work is not confirmed.', false, 'Retry']);
    c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: lead(GLM, 'main', { pending: route(ASTRA) }) };
    await c.fire(status().children[1], 'click', {});
    await flush();
    assert.deepEqual(c.calls.slice(-2), [['t1', { action: 'follow' }], ['t1', { action: 'follow' }]]);
    assert.equal(c.ids.length, 3);
    assert.ok(c.ids[1] === c.ids[2] && c.ids[0] !== c.ids[1], 'the retry carries the refused request\'s id; another press has its own');
    assert.equal(c.popup(), null, 'accepted: the sheet closes');
    assert.deepEqual(c.toasts.at(-1), [APPLIED_WORDS.next_step, 'ok']);
});

test('every refusal the endpoint names has words of its own; an unknown one keeps the server\'s', () => {
    const refused = (code, status, message) => Object.assign(new Error(message || code), { status, body: { reason_code: code } });
    const decided = ['task_model_invalid', 'request_id_required', 'task_not_live', 'presence_model_unsupported',
        'live_call_model_unsupported', 'wait_model_unsupported', 'not_a_root_task', 'model_control_unavailable',
        'model_request_conflict', 'model_choice_changed', 'cancel_pending', 'model_action_state'];
    const saved = ['model_recents_pending', 'model_queue_publish_failed', 'model_wake_failed'];
    const retryable = [...saved, 'model_control_busy', 'model_control_unavailable', 'cancel_intent_projection_corrupt'];
    const seen = new Set();
    for (const [status, codes] of [[409, decided], [503, retryable]]) {
        for (const code of codes) {
            const { words, retry, authored } = refusalWords(refused(code, status));
            assert.ok(words && !words.includes('_') && words !== code.replaceAll('_', ' '), `${code} is said in words: ${words}`);
            assert.equal(authored, false, code);
            assert.equal(retry, status === 503, code);
            assert.ok(!seen.has(words), `${status} ${code} has its own explanation`);
            seen.add(words);
        }
    }
    const previous = currentPayload();
    try {
        applyPayload({ language: 'ru', entries: {
            'code:model.refused.model_control_unavailable': { text: 'Unavailable' },
            'code:model.choice.unconfirmed': { text: 'Unconfirmed' },
            'code:model.refused.cancel_intent_projection_corrupt': { text: 'Stop record' },
            'code:model.refused.model_recents_pending': { text: 'Saved' },
            'code:model.refused.model_queue_publish_failed': { text: 'Saved' },
            'code:model.wake.unconfirmed': { text: 'Saved' },
        } });
        for (const code of retryable) {
            const { words } = refusalWords(refused(code, 503));
            assert.equal(words === 'Saved', saved.includes(code), code);
        }
        assert.equal(refusalWords(refused('model_control_unavailable', 409)).words, 'Unavailable');
        assert.equal(refusalWords(refused('model_control_unavailable', 503)).words, 'Unconfirmed');
        assert.equal(refusalWords(refused('cancel_intent_projection_corrupt', 503)).words, 'Stop record');
    } finally { applyPayload(previous); }
    assert.deepEqual(refusalWords(refused('migrating', 503, 'the task store is importing; retry shortly')),
        { words: 'the task store is importing; retry shortly', authored: true, retry: true });
    assert.deepEqual(refusalWords(new Error('Network unreachable')), refusalWords(refused('model_control_unavailable', 503)));
});

test('a busy or unconfirmed change keeps one request through Retry, translation and reopening until a conflict', async () => {
    const previous = currentPayload();
    const error = (status, reason_code) => Object.assign(new Error(reason_code), { status, body: { reason_code } });
    const c = card({ answer: error(503, 'model_control_busy') });
    const words = () => c.popup().querySelector('.card-model-refusal-words').textContent;
    const retry = () => c.popup().querySelector('.card-model-retry');
    try {
        applyPayload({ language: 'ru', entries: { 'code:model.refused.model_control_busy': { text: 'Занято' },
            'code:model.choice.unconfirmed': { text: 'Исход неизвестен' } } });
        c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD });
        c.fact().click();
        await flush();
        await c.chooseTier('economy');
        await flush();
        assert.equal(words(), 'Занято');
        for (const response of [error(503, 'model_control_unavailable'), new TypeError('Failed to fetch'), { error: 'non-json response (HTTP 200)' }]) {
            assert.equal(retry().hidden, false);
            c.reply.value = response;
            await c.fire(retry(), 'click', {});
            await flush();
            assert.equal(words(), 'Исход неизвестен');
            assert.deepEqual(c.tierView().checked, []);
        }
        closeCardModel();
        c.fact().click();
        await flush();
        const button = retry();
        applyPayload({ language: 'ru', entries: { 'code:model.choice.unconfirmed': { text: 'Нет подтверждения' },
            'code:model.refused.model_request_conflict': { text: 'Конфликт' },
            Retry: { text: 'Повторить' } } });
        withPassiveLookups(() => resayCardModel(c.record));
        assert.deepEqual([words(), button.textContent, button.hidden], ['Нет подтверждения', 'Повторить', false]);
        assert.equal(retry(), button);
        c.reply.value = error(409, 'model_request_conflict');
        await c.fire(button, 'click', {});
        await flush();
        assert.equal(words(), 'Конфликт');
        assert.equal(retry().hidden, true);
        await c.fire(button, 'click', {});
        await flush();
        assert.deepEqual(c.calls, Array(5).fill(['t1', { action: 'processing', processing: 'economy' }]));
        assert.deepEqual(c.ids, Array(5).fill(c.ids[0]));
        assert.deepEqual([c.toasts, c.said('name'), c.tierView().checked], [[], 'glm-5.3', []]);
    } finally { closeCardModel(); applyPayload(previous); }
});

test('a cause is said in the wait card\'s words where it has them, as its code where it has none, and not twice', () => {
    assert.equal(causeWords('subscription_window_exhausted'), 'Waiting for quota');
    assert.equal(causeWords('quota_exhausted'), 'Waiting for quota');
    assert.equal(causeWords('auth_error'), 'Sign-in required');
    assert.equal(causeWords('connection_unavailable'), 'Key unavailable');
    // A refusal its own attempt proved of an API key keeps the key card's title; the generic classes above stay theirs.
    assert.equal(causeWords('api_key_auth'), 'API key rejected');
    assert.equal(causeWords('api_key_billing'), 'Provider declined billing');
    // No card waits for a server engine this computer may not send to yet: that cause has words of its own.
    assert.equal(causeWords('remote_scope_unconfirmed'), 'Sending to the server engine is not confirmed here');
    // The refusal is said as a model's own decision: not a raw code, not a wait, not an outage of the provider.
    const denial = causeWords('codex_content_policy_denied');
    assert.ok(denial && !denial.includes('_') && !/quota|waiting|unavailable|outage|server/i.test(denial));
    assert.match(denial, /declined/i);
    assert.match(denial, /policy/i);
    assert.equal(causeWords('provider_transient'), 'provider_transient', 'a code this page has no words for is shown as it is');
    assert.equal(causeWords('configured fallback'), '', 'the amber line already says "fallback from Settings"');
    assert.equal(causeWords('switch_model'), '', 'the card already says "Ouroboros switched to it"');
    assert.equal(causeWords(undefined), '');
});

test('a fallback\'s popover offers Return, Wait and Keep, each its own act', async () => {
    const c = card();
    const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(GLM, 'owner'), since: '2026-11-11T02:14:00Z', cause: 'auth_error' });
    for (const [action, toast] of [['return', 'Will try glm-5.3 at the next step; the running call finishes.'],
        ['wait', 'Waits for glm-5.3 through quota limits and temporary failures.'],
        ['keep', 'Stays on claude-opus-5.5: your choice from now on.']]) {
        c.paint({ lead: fell, sinceMs: todayAt0214() });
        c.fact().click();
        await flush();
        c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: action === 'keep' ? lead(OPUS, 'owner') : fell };
        assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, 'Sign-in required · Left glm-5.3 at 02:14');
        assert.deepEqual(c.acts(), [['return', 'Return to glm-5.3', 'at the next step'],
            ['wait', 'Wait for glm-5.3', 'through quota and temporary failures'], ['keep', 'Keep on claude-opus-5.5', 'your choice from now on']]);
        await c.pressAct(action);
        await flush();
        assert.deepEqual(c.calls.at(-1), ['t1', { action, if_fallback: { ...route(OPUS), role: 'fallback:0',
            ...(action === 'keep' ? {} : { primary: lead(GLM, 'owner') }) } }]);
        assert.deepEqual(c.toasts.at(-1), [toast, 'ok']);
    }
    c.paint({ lead: { ...fell, primary: lead(ASTRA, 'main') }, sinceMs: todayAt0214() });
    c.fact().click();
    await flush();
    assert.deepEqual(c.acts()[0], ['return', 'Return to Main', 'gpt-6-astra · at the next step'], 'a work that followed Main returns to Main');
    // A target without a basis stays named, on the button and in the receipt, though the primary followed Main.
    c.paint({ lead: { ...fell, primary: lead(ASTRA, 'main'), retry_target: route(GLM) } });
    assert.deepEqual(c.acts()[0], ['return', 'Return to glm-5.3', 'at the next step']);
    c.reply.value = { ok: true, task_id: 't1', applied: 'at_start', lead: { ...fell, primary: lead(ASTRA, 'main'), retry_target: route(GLM) } };
    await c.pressAct('return');
    await flush();
    assert.deepEqual(c.calls.at(-1)[1].if_fallback.primary, route(GLM));
    assert.deepEqual(c.toasts.at(-1), ['Will try glm-5.3 when it starts.', 'ok']);
    closeCardModel();
});

test('Keep binds the first press and Retry to the displayed executor until a fresh press', async (t) => {
    t.after(closeCardModel);
    const failed = (status, reason_code) => Object.assign(new Error(reason_code), { status, body: { reason_code } });
    const initial = { ...route(OPUS), role: 'fallback:0' };
    const changed = { ...initial, model: 'openrouter::anthropic/claude-opus-5.5' };  // same short name and chain row
    const show = (c, value) => c.paint({ lead: { ...value, basis: 'fallback', primary: lead(GLM, 'owner') } });
    for (const lost of [failed(503, 'model_control_busy'), new TypeError('Failed to fetch')]) {
        const c = card({ answer: lost });
        show(c, initial);
        c.fact().click();
        await flush();
        await c.pressAct('keep');
        await flush();
        const first = ['t1', { action: 'keep', if_fallback: initial }];
        assert.deepEqual(c.calls, [first]);
        closeCardModel();
        show(c, changed);
        c.fact().click();
        await flush();
        const retry = c.popup().querySelector('.card-model-retry');
        assert.equal(retry.hidden, false);
        c.reply.value = failed(409, 'model_action_state');
        retry.click();
        await flush();
        assert.deepEqual(c.calls, [first, first]);
        assert.equal(c.ids[0], c.ids[1]);
        assert.equal(retry.hidden, true);
        assert.match(c.popup().querySelector('.card-model-refusal-words').textContent, /fallback changed/);
        assert.deepEqual(c.toasts, []);
        assert.equal(c.record.lead.model, changed.model);
        c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: lead(changed.model, 'owner') };
        await c.pressAct('keep');
        await flush();
        assert.deepEqual(c.calls[2], ['t1', { action: 'keep', if_fallback: changed }]);
        assert.notEqual(c.ids[2], c.ids[0]);
        assert.equal(c.popup(), null);
    }
});

test('Wait and Return retry the original fallback and the primary shown for Main', async (t) => {
    t.after(closeCardModel);
    for (const action of ['wait', 'return']) {
        const c = card({ answer: new TypeError('Failed to fetch') });
        const acting = { ...route('local.gguf', true), role: 'fallback:1' };
        const fell = { ...acting, basis: 'fallback', primary: lead(GLM, 'main') };
        c.paint({ lead: fell, main: route(ASTRA) });
        c.fact().click();
        await flush();
        await c.pressAct(action);
        await flush();
        c.paint({ lead: { ...fell, model: OPUS, use_local: false }, main: route(GLM) });
        c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: fell };
        c.popup().querySelector('.card-model-retry').click();
        await flush();
        const request = ['t1', { action, if_fallback: { ...acting, primary: lead(ASTRA, 'main') } }];
        assert.deepEqual(c.calls, [request, request]);
        assert.equal(c.ids[0], c.ids[1]);
        assert.equal(c.record.lead.model, OPUS);
        assert.match(c.toasts.at(-1)[0], /Main was saved/);
    }
});

test('Retry keeps the Main basis when the same model becomes a work choice', async (t) => {
    t.after(closeCardModel);
    for (const action of ['wait', 'return']) {
        const c = card({ answer: new TypeError('Failed to fetch') });
        const acting = { ...route(OPUS), role: 'fallback:0' };
        const primary = lead(ASTRA, 'main');
        const fell = { ...acting, basis: 'fallback', primary };
        c.paint({ lead: fell });
        c.fact().click();
        await flush();
        await c.pressAct(action);
        await flush();
        const choice = lead(ASTRA, 'owner');
        c.paint({ lead: { ...fell, retry_target: choice, pending: choice } });
        assert.equal(c.acts()[0][1], 'Return to gpt-6-astra');
        c.reply.value = Object.assign(new Error('Stale'), { status: 409, body: { reason_code: 'model_action_state' } });
        c.popup().querySelector('.card-model-retry').click();
        await flush();
        const original = ['t1', { action, if_fallback: { ...acting, primary } }];
        assert.deepEqual(c.calls, [original, original]);
        assert.equal(c.ids[0], c.ids[1]);
        assert.equal(c.popup().querySelector('.card-model-retry').hidden, true);
        c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: { ...fell, retry_target: choice } };
        await c.pressAct(action);
        await flush();
        assert.deepEqual(c.calls[2][1].if_fallback.primary, choice);
        assert.notEqual(c.ids[2], c.ids[1]);
        closeCardModel();
        c.unfollow();
    }
});

test('the citation stays with the primary and both exits name the wait-card replacement', async (t) => {
    t.after(closeCardModel);
    const c = card();
    const primary = lead(ASTRA, 'owner_press', { cited: { text: 'Use the large model', clipped: false } });
    const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary, cause: 'auth_error', retry_target: route(GLM) });
    c.paint({ lead: fell });
    c.fact().click();
    await flush();
    const heading = () => c.popup().querySelector('.card-model-pop-words').textContent;
    assert.equal(heading(), `Sign-in required · Left gpt-6-astra · ${CITED_OPTION}`);
    assert.equal(c.popup().querySelector('.card-model-cited').textContent, primary.cited.text);
    assert.equal(c.said('pending'), '', 'an offered retry is not a pending switch');
    assert.deepEqual(c.acts().map((row) => row[1]), ['Return to glm-5.3', 'Wait for glm-5.3', 'Keep on claude-opus-5.5']);
    c.paint({ lead: { ...fell, retry_target: route('gpt-6-astra', true) } });
    assert.equal(c.acts()[1][1], 'Wait for Local · gpt-6-astra');
    c.paint({ lead: fell });
    c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: fell };
    await c.pressAct('wait');
    await flush();
    assert.deepEqual(c.calls, [['t1', { action: 'wait', if_fallback: {
        ...route(OPUS), role: 'fallback:0', primary: route(GLM) } }]]);
    assert.deepEqual(c.toasts, [['Waits for glm-5.3 through quota limits and temporary failures.', 'ok']]);
});

test('the retry target\'s basis, not the history, says whether Return and Wait follow Main', async (t) => {
    t.after(closeCardModel);
    for (const [left, will, main, name, sub] of [
        ['main', 'owner', GLM, 'gpt-6-astra', 'at the next step'],  // Set for the work: Main moving does not move it
        ['owner', 'main', ASTRA, 'Main', 'gpt-6-astra · at the next step'],  // the same model, now followed
        ['owner', 'main', GLM, 'Main', 'glm-5.3 · at the next step'],
    ]) {
        const c = card();
        const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, left), cause: 'auth_error',
            retry_target: lead(ASTRA, will) });
        for (const [action, toast] of [['return', `Will try ${name} at the next step; the running call finishes.`],
            ['wait', `Waits for ${name} through quota limits and temporary failures.`]]) {
            c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', lead: fell };
            c.paint({ main: route(main), lead: fell });
            c.fact().click();
            await flush();
            assert.deepEqual(c.acts().slice(0, 2), [['return', `Return to ${name}`, sub],
                ['wait', `Wait for ${name}`, 'through quota and temporary failures']]);
            await c.pressAct(action);
            await flush();
            assert.deepEqual(c.calls.at(-1), ['t1', { action, if_fallback: {
                ...route(OPUS), role: 'fallback:0', primary: lead(will === 'main' ? main : ASTRA, will) } }]);
            assert.deepEqual(c.toasts.at(-1), [toast, 'ok']);
        }
        closeCardModel();
        c.unfollow();
    }
});

test('Return and Wait say what the accepted receipt will try, or name nothing', async (t) => {
    t.after(closeCardModel);
    const c = card();
    const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'owner'), cause: 'auth_error' });
    const moved = { ...fell, retry_target: lead(GLM, 'owner') };  // another window chose GLM after this view was painted
    for (const [action, applied, receipt, toast] of [
        ['return', 'next_step', moved, 'Will try glm-5.3 at the next step; the running call finishes.'],
        ['wait', 'next_step', moved, 'Waits for glm-5.3 through quota limits and temporary failures.'],
        ['return', 'next_step', undefined, 'Will try again at the next step; the running call finishes.'],
        ['return', 'at_start', lead(GLM, 'owner'), 'Will try again when it starts.'],
        ['wait', 'next_step', { ...fell, primary: undefined }, 'Waits through quota limits and temporary failures.'],
    ]) {
        c.paint({ lead: fell });
        c.fact().click();
        await flush();
        c.reply.value = { ok: true, task_id: 't1', applied, lead: receipt };
        await c.pressAct(action);
        await flush();
        assert.deepEqual(c.toasts.at(-1), [toast, 'ok']);
    }
    // A receipt that lands after newer published state is still said, and still never painted over that state.
    let answer;
    c.reply.value = () => new Promise((resolve) => { answer = resolve; });
    c.paint({ lead: fell });
    c.fact().click();
    await flush();
    const pressed = c.pressAct('return');
    c.paint({ lead: lead(GLM, 'owner') });
    answer({ ok: true, task_id: 't1', applied: 'next_step', lead: fell });
    await pressed;
    await flush();
    assert.deepEqual(c.toasts.at(-1), ['Your request to return to gpt-6-astra was saved.', 'ok']);
    assert.equal(c.record.lead.model, GLM, 'the older receipt did not replace the newer fact');
});

test('an older server cannot turn a guarded exit into an unguarded one', async (t) => {
    t.after(closeCardModel);
    const error = Object.assign(new Error('Unexpected fields'), { status: 400, body: { reason_code: 'task_model_invalid' } });
    const c = card({ answer: error });
    const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'main'),
        retry_target: lead(GLM, 'wait_card') });
    c.paint({ lead: fell, main: route(ASTRA) });
    c.fact().click();
    await flush();
    await c.pressAct('return');
    await flush();
    assert.deepEqual(c.calls, [['t1', { action: 'return', if_fallback: {
        ...route(OPUS), role: 'fallback:0', primary: lead(GLM, 'wait_card') } }]]);
    assert.equal(c.popup().querySelector('.card-model-retry').hidden, true);
    assert.deepEqual(c.record.lead, fell);
    assert.deepEqual(c.toasts, []);
});

test('a later Main survives a receipt for the unchanged fallback', async (t) => {
    t.after(closeCardModel);
    let finish;
    const c = card({ answer: () => new Promise((resolve) => { finish = resolve; }) });
    const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'main') });
    c.paint({ lead: fell, main: route(ASTRA) });
    c.fact().click();
    await flush();
    const pressed = c.pressAct('return');
    c.paint({ lead: fell, main: route(GLM) });
    finish({ ok: true, task_id: 't1', applied: 'next_step', lead: { ...fell, pending: route(ASTRA) } });
    await pressed;
    await flush();
    assert.deepEqual(c.record.lead, fell);
    assert.deepEqual(c.calls[0][1].if_fallback.primary, lead(ASTRA, 'main'));
    assert.equal(c.toasts.at(-1)[0], 'Your request to return to Main was saved.');
});

test('a new choice of the same model never borrows the older citation', async (t) => {
    t.after(closeCardModel);
    const c = card();
    const older = { text: 'Older words', clipped: false }, newer = { text: 'Newer words', clipped: false };
    const primary = lead(ASTRA, 'owner_words', { cited: older });
    const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary, cause: 'auth_error',
        pending: lead(ASTRA, 'owner_words', { cited: newer }) });
    const left = [`Sign-in required · Left gpt-6-astra · ${CITED_WORDS}`, 'Older words'];
    c.paint({ lead: fell });
    c.fact().click();
    await flush();
    assert.deepEqual(headOf(c), [left, [`→ gpt-6-astra at the next step · ${CITED_WORDS}`, 'Newer words']]);
    assert.equal(c.said('why'), '', 'the face names the model once, in the pending words');
    // A receipt without `pending.cited` proves nothing about the new choice; an ordinary retry has no basis at all.
    for (const pending of [lead(ASTRA, 'owner_words'), route(ASTRA)]) {
        c.paint({ lead: { ...fell, pending } });
        assert.deepEqual(headOf(c), [left, ['→ gpt-6-astra at the next step', null]]);
    }
    // On the primary, with the same route and basis, other words are a new choice too.
    c.paint({ lead: { ...primary, pending: lead(ASTRA, 'owner_words', { cited: newer }) } });
    assert.equal(c.said('pending'), "Next step: Ouroboros's choice");
    assert.deepEqual(headOf(c), [[`Model for this work · ${CITED_WORDS}`, 'Older words'],
        [`Next step: ${CITED_WORDS}`, 'Newer words']]);
    c.paint({ lead: { ...primary, pending: lead(ASTRA, 'owner_words', { cited: older }) } });
    assert.equal(c.said('pending'), '', 'the same words again change nothing');
    assert.deepEqual(headOf(c), [[`Model for this work · ${CITED_WORDS}`, 'Older words']]);
});

test('a fact without cause, time or basis keeps each quotation on its own record and invents no departure', async (t) => {
    t.after(closeCardModel);
    const c = card();
    const cited = { text: 'Older words', clipped: false };
    const bare = { ...route(GLM), cited };  // a legacy primary: no basis
    const legacy = lead(ASTRA, 'main', { primary: bare, pending: route(GLM) });
    assert.deepEqual([leadView(legacy).why, leadView(legacy).nextCited], ['', null]);
    assert.deepEqual(leadView(legacy).cited, cited);
    c.paint({ lead: legacy });
    c.fact().click();
    await flush();
    assert.deepEqual(headOf(c), [['Model for this work · follows Main · Primary: glm-5.3', 'Older words'],
        ['→ glm-5.3 at the next step', null]]);
    // A fallback is a departure by its basis alone: the quotation stands beside what was left.
    c.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: bare, pending: route(GLM) }) });
    assert.deepEqual(headOf(c), [['Left glm-5.3', 'Older words'], ['→ glm-5.3 at the next step', null]]);
});

test('a retry target without a basis is a fixed model: its tier never follows Main', () => {
    const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(ASTRA, 'main'), retry_target: route(GLM) });
    assert.equal(leadView(fell).retryFollows, false);
    const view = { lead: fell, said: leadView(fell), processing: { choice: '' }, tiers: { main: 'economy', default: 'standard' } };
    assert.equal(workTier(view), 'standard');
    assert.equal(workTier({ ...view, processing: { choice: '', resolved: '' } }), '');
    const followed = { ...fell, retry_target: undefined };
    assert.equal(workTier({ ...view, lead: followed, said: leadView(followed) }), 'economy');
});

test('an open sheet follows its work\'s fact and closes with the control, with Escape or with a press outside', async () => {
    const c = card();
    c.paint({ lead: lead(GLM, 'owner') });
    c.fact().click();
    await flush();
    c.paint({ lead: lead(ASTRA, 'main') });
    assert.deepEqual(c.acts(), [], 'the work follows Main now: nothing to return to');
    c.paint({ lead: lead(ASTRA, 'main'), target: '' });
    assert.equal(c.popup(), null, 'the control is gone: so is its sheet');

    c.paint({ lead: lead(GLM, 'owner') });
    c.fact().click();
    await flush();
    const event = { key: 'Escape', defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, stopPropagation() {} };
    await c.fire(c.popup().querySelector('.chat-model-query'), 'keydown', event);
    assert.equal(c.popup(), null);
    assert.ok(c.doc.activeElement === c.fact(), 'focus returns to the fact');

    c.fact().click();
    await flush();
    c.doc.fire('pointerdown', { target: c.meta });
    assert.equal(c.popup(), null, 'a press outside closes it');
    assert.deepEqual([c.doc.count('pointerdown'), c.doc.count('keydown')], [0, 0], 'and takes its listeners with it');

    // Under a finger nothing in the sheet holds focus: Escape closes it from the page too.
    c.fact().click();
    await flush();
    c.doc.fire('keydown', { key: 'Escape', target: c.meta, defaultPrevented: false, preventDefault() {}, stopPropagation() {} });
    assert.equal(c.popup(), null);
});

/* --- the work's processing tier: beside its model on the card, and at the foot of its sheet --- */

test('non-fallback cards show the compact tier inside the pill and never a receipt; a fallback\'s tier stands outside', () => {
    const c = card();
    const tierFact = (view) => { c.paint(view); return [c.said('pillTier'), c.said('tier')]; };
    assert.deepEqual(tierFact({ lead: lead(ASTRA, 'main'), tiers: { main: 'fast', default: 'standard' } }), ['· Fast', ''], 'a follower takes Main\'s tier inside the pill');
    assert.equal(c.fact().getAttribute('aria-label'), 'gpt-6-astra · Fast, Codex, follows Main, this work\'s model', 'WCAG 2.5.3 Label in Name includes visible pill tier');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), tiers: { main: 'fast', default: 'standard' } }), ['', ''], 'its own model runs as a lead on the default tier');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), tiers: { main: '', default: 'economy' } }), ['· Flex', '']);
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), processing: { choice: 'fast', source: 'owner' }, tiers: STANDARD }), ['· Fast', ''], 'its own tier first');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), processing: { choice: 'ultrafast', source: 'owner' }, tiers: STANDARD }), ['· Ultrafast', '']);
    assert.deepEqual(tierFact({ lead: lead(ASTRA, 'main'), processing: { choice: 'standard', source: 'room' }, tiers: { main: 'fast', default: 'fast' } }), ['', ''],
        'an explicit Standard is not named');
    // A call sent or served otherwise than asked is the newest call's receipt: the sheet's line and Details', never the
    // face's (the face keeps the tier somebody chose and says only a proven repeat, as a mark of its own).
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), processing: { choice: 'fast', last: { requested: 'fast', submitted: 'fast', observed: 'standard' } }, tiers: STANDARD }),
        ['· Fast', ''], 'compact tier inside the pill; a served-otherwise receipt is not on the face');
    assert.equal(c.record.processingDetail, 'Fast · last call: asked Fast · sent Fast · served Standard', 'Details say it whole');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), processing: { choice: '', last: { requested: 'fast', submitted: null, observed: 'unknown',
        reason: 'processing_not_submitted' } }, tiers: STANDARD }), ['', ''], 'a call sent with no tier has nothing on the face either');
    assert.equal(c.record.processingDetail, 'Default · Standard · last call: asked Fast · sent with no tier · served as not reported', 'not sent is never called Standard, in Details');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), processing: { choice: 'ultrafast', source: 'owner', last: { requested: 'ultrafast', submitted: 'ultrafast',
        submittedNative: 'ultrafast', observed: 'fast', observedNative: ['priority'], reason: 'provider_mode_changed', source: 'provider_response' } }, tiers: STANDARD }),
    ['· Ultrafast', ''], 'the provider\'s own change is Details\'');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), processing: { choice: 'ultrafast', source: 'owner', last: { requested: 'ultrafast', submitted: 'ultrafast',
        observed: 'unknown', observedNative: [], source: 'host_request' } }, tiers: STANDARD }), ['· Ultrafast', ''], 'nothing echoed it: Details say so, the face does not');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), processing: { choice: 'fast', last: { requested: 'fast', submitted: 'fast', observed: 'fast' } }, tiers: STANDARD }),
        ['· Fast', ''], 'served as asked: nothing more');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner'), processing: { choice: '', last: { requested: 'standard', submitted: 'standard', observed: 'standard' } }, tiers: STANDARD }),
        ['', ''], 'a routine Standard call sent and served as Standard: the face stays quiet');
    assert.deepEqual(tierFact({ lead: lead(GLM, 'owner') }), ['', ''], 'no tier fact and no tiers: nothing');
    // On a fallback a work still asks the tier of what it left (model_slots.task_processing_preference): Main's, when
    // it followed Main, kept outside the amber fallback pill.
    const fell = (primary) => lead('moonshotai/kimi-k3', 'fallback', { role: 'fallback:1', primary });
    assert.deepEqual(tierFact({ lead: fell(lead(ASTRA, 'main')), tiers: { main: 'fast', default: 'standard' } }), ['', 'Fast']);
    assert.equal(c.part().children[2], c.part().querySelector('.card-model-tier'), 'after what the fallback left');
    assert.equal(c.record.processingDetail, '', 'no receipt yet: Details say nothing of a last call');
    assert.deepEqual(tierFact({ lead: fell(lead(ASTRA, 'owner')), tiers: { main: 'fast', default: 'standard' } }), ['', ''],
        'a work that left its own model takes the default');
});

test('a tier press is this work\'s own act from its next call: the sheet stays open and the answer says when it applies', async () => {
    const c = card();
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD });
    c.fact().click();
    await flush();
    assert.deepEqual(c.tierView(), { checked: [], ring: ['standard'], busy: false, reset: false,
        scope: 'Default · Standard · for this work from its next call and its new subagents without a tier of their own; the running call and started subagents keep theirs',
        means: 'Request Standard processing. Price unknown.' });
    let answer;
    c.reply.value = new Promise((resolve) => { answer = resolve; });
    await c.chooseTier('fast');
    assert.deepEqual(c.calls, [['t1', { action: 'processing', processing: 'fast' }]], 'a tier moves nothing else');
    assert.equal(c.ids.length, 1);
    assert.deepEqual([c.tierView().busy, c.popup().getAttribute('aria-busy')], [true, 'true'], 'the strip waits for the answer');
    answer({ ok: true, task_id: 't1', applied: 'next_step', processing: { choice: 'fast', source: 'owner' } });
    await flush();
    assert.ok(c.popup(), 'a tier is no pick: the sheet stays open');
    assert.deepEqual(c.toasts, [['Fast for this work. Switches at the next step; the running call finishes.', 'ok']]);
    assert.deepEqual([c.tierView().checked, c.tierView().ring, c.tierView().busy, c.tierView().reset, c.tierView().scope],
        [['fast'], [], false, true, 'Fast · for this work from its next call and its new subagents without their own tier, only on this connection']);
    assert.equal(c.popup().hasAttribute('aria-busy'), false);
    assert.deepEqual([c.said('pillTier'), c.said('tier'), c.said('name')], ['· Fast', '', 'glm-5.3'], 'the answer\'s own tier stands inside the pill; its model is untouched');
    c.reply.value = { ok: true, task_id: 't1', applied: 'at_start', processing: { choice: '', source: 'owner' } };
    await c.chooseTier('');
    await flush();
    assert.deepEqual(c.calls.at(-1), ['t1', { action: 'processing', processing: '' }], 'Default is a tier act too');
    assert.deepEqual(c.toasts.at(-1), ['Default tier for this work. Applies when it starts.', 'ok']);
    assert.deepEqual([c.tierView().checked, c.tierView().ring, c.said('pillTier'), c.said('tier'), Boolean(c.popup())], [[], ['standard'], '', '', true]);
    closeCardModel();
});

test('the strip says before a press what a tier means for this work\'s route; the sheet\'s head says the newest call\'s whole receipt, the face none', async () => {
    const c = card();
    c.paint({ lead: lead(GLM, 'owner'), queued: true, tiers: STANDARD,
        processing: { choice: 'economy', source: 'room', last: { requested: 'economy', submitted: 'economy', observed: 'standard', observedNative: ['default'] } } });
    c.fact().click();
    await flush();
    const served = () => { const node = c.popup().querySelector('.card-model-served'); return node.hidden ? '' : node.textContent; };
    // Above the field, so a receipt arriving while the sheet is open never moves the strip at its foot.
    assert.deepEqual([c.tierView().checked, c.tierView().scope, served()],
        [['economy'], 'Flex · for this work when it starts, and its new subagents without a tier of their own', 'asked Flex · sent Flex · served Standard']);
    c.paint({ lead: lead(GLM, 'owner'), queued: true, tiers: STANDARD,
        processing: { choice: 'economy', source: 'room', last: { requested: 'economy', submitted: 'economy', observed: 'economy' } } });
    assert.deepEqual([c.tierView().scope.endsWith('of their own'), served()], [true, 'asked Flex · sent Flex · served Flex'],
        'served as asked: the head says that too, as Details do');
    c.paint({ lead: lead(GLM, 'owner'), queued: true, tiers: STANDARD,
        processing: { choice: 'economy', source: 'room', last: { requested: 'economy', submitted: 'economy', observed: 'standard', observedNative: ['default'] } } });
    assert.equal(c.tierView().means, 'Requests slower processing at a discount when capacity is available. Not confirmed for glm-5.3 here: a provider may serve it as Standard. Price unknown.',
        'the catalog does not say this route serves Flex, nor what Flex is listed at on it');
    assert.deepEqual(c.popup().querySelector('.model-tier').querySelectorAll('.model-tier-seg').map((seg) => seg.dataset.support), ['unknown', 'listed', 'unknown', 'unknown']);
    assert.deepEqual([c.said('pillTier'), c.said('tier')], ['· Flex', ''],
        'the face names the tier somebody chose; the exception is the sheet\'s line and Details\', never the face\'s');
    // The whole receipt (asked, sent, served) stands in the sheet's head and the card's Details, never in the meta line.
    assert.equal(c.record.processingDetail, 'Flex · last call: asked Flex · sent Flex · served Standard');
    closeCardModel();
});

test('a work holds its receipt line in an open sheet on any tier, so the receipt\'s arrival moves nothing', async () => {
    const c = card();
    const node = () => c.popup().querySelector('.card-model-served');
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: 'fast', source: 'owner' } });
    c.fact().click();
    await flush();
    const held = node();
    assert.deepEqual([held.hidden, held.textContent], [false, ''], 'held empty: its box keeps the longest receipt\'s height');
    const sizer = c.popup().querySelector('.card-model-served-sizer');
    assert.deepEqual([sizer.parentElement === held.parentElement, sizer.getAttribute('aria-hidden'), sizer.textContent],
        [true, 'true', 'asked Ultrafast · sent with no tier · served as the provider reported (auto)'],
        'a hidden copy of the longest ordinary receipt shares the box\'s one cell');
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD,
        processing: { choice: 'fast', source: 'owner', last: { requested: 'fast', submitted: null, reason: 'processing_not_submitted' } } });
    assert.deepEqual([node() === held, held.hidden, held.textContent], [true, false, 'asked Fast · sent with no tier · served as not reported']);
    assert.ok(!held.getAttribute('tabindex'), 'only the scroll binding adds a keyboard stop');
    closeCardModel();
    // A Standard work holds its line too: its first receipt may arrive with the sheet open, so the line is held
    // empty until it does and nothing below it moves when it lands.
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: '', source: '' } });
    c.fact().click();
    await flush();
    assert.deepEqual([node().hidden, node().textContent], [false, ''], 'held empty on Default as well: its box keeps its height');
    closeCardModel();
});

test('the strip offers Ultrafast where the work\'s source and model list it, or where it is already the work\'s tier', async () => {
    const listed = { ...CATALOG, model_sources: [{ ...CATALOG.model_sources[0], processingPreferences: ['standard', 'fast', 'economy', 'ultrafast'] }],
        items: CATALOG.items.map((item) => (item.value === ASTRA ? { ...item, processing: { modes: ['standard', 'fast', 'ultrafast'] } } : item)) };
    const offered = async (view) => {
        const c = card({ catalog: listed });
        c.paint({ tiers: STANDARD, ...view });
        c.fact().click();
        await flush();
        const shown = c.popup().querySelector('.model-tier').querySelectorAll('.model-tier-seg').filter((seg) => !seg.hidden).map((seg) => seg.dataset.tier);
        closeCardModel();
        return shown;
    };
    assert.deepEqual(await offered({ lead: lead(ASTRA, 'owner') }), ['economy', 'standard', 'fast', 'ultrafast']);
    assert.deepEqual(await offered({ lead: lead(GLM, 'owner') }), ['economy', 'standard', 'fast'], 'nothing lists it: not offered');
    assert.deepEqual(await offered({ lead: lead(GLM, 'owner'), processing: { choice: 'ultrafast', source: 'owner' } }),
        ['economy', 'standard', 'fast', 'ultrafast'], 'the work\'s own Ultrafast can be seen and left');
});

test('a tier sent as Standard (a native setting, or the host\'s continuation of a refused Fast or Flex) is the receipt of the sheet and Details, not of the face', async () => {
    // The receipt of a call sent as Standard: the host retried it after the engine refused its tier before any
    // generation (owner 13.11: continue on Standard and say so), or the route's own native setting stood over it. The
    // sheet's head and Details keep what the work asked beside what was sent and served, and never read it as the
    // provider's own change; the face names only the tier somebody chose (a proven repeat has its own mark, in the
    // card's facts row: standard_retry_mark.test.js).
    for (const [tier, word] of [['fast', 'Fast'], ['economy', 'Flex'], ['ultrafast', 'Ultrafast']]) {
        const c = card();
        const last = { requested: tier, submitted: 'standard', submittedNative: 'default', observed: 'standard', observedNative: ['default'],
            reason: 'submitted_mode_differs' };
        c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: tier, source: 'owner', last } });
        assert.deepEqual([c.said('pillTier'), c.said('tier')], [`· ${word}`, '']);
        assert.equal(c.record.processingDetail, `${word} · last call: asked ${word} · sent Standard · served Standard`);
        c.fact().click();
        await flush();
        assert.equal(c.popup().querySelector('.card-model-served').textContent, `asked ${word} · sent Standard · served Standard`, 'and the sheet\'s head');
        closeCardModel();
    }
});

test('a call sent as Standard says nothing on the face: its receipt is the sheet\'s and Details\', and no field of it ever reads as a retry', async () => {
    // A receipt says what the call was asked, sent and served as; a field it may carry beyond those (one unknown key
    // stands for any) never makes the control claim a retry, a charge or a generation took place. Only the server's
    // own proof of a repeat (`standard_retry === true`) is said, and as a mark in the card's facts row.
    const retried = { requested: 'economy', submitted: 'standard', observed: 'standard', retriedAsStandard: true };
    const c = card();
    const face = (view) => { c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, ...view }); return c.said('tier'); };
    assert.equal(face({ processing: { choice: 'economy', source: 'owner', last: retried } }), '');
    assert.equal(c.said('pillTier'), '· Flex', 'the tier the work runs on is still named');
    assert.doesNotMatch(c.part().textContent, /retr|resen|charg|bill/i, 'no claim beyond the tier somebody chose');
    // A fallback keeps its tier outside its amber line, after what it left; the receipt is not beside it.
    assert.equal(face({ lead: lead('moonshotai/kimi-k3', 'fallback', { role: 'fallback:1', primary: lead(ASTRA, 'main') }),
        tiers: { main: 'economy', default: 'standard' }, processing: { choice: '', source: '', last: retried } }), 'Flex');
    // A tier act's answer: the same tier, now the work's own choice; the receipt stays whole for the sheet and Details.
    c.paint({ lead: lead(GLM, 'owner'), tiers: { main: '', default: 'economy' }, processing: { choice: '', source: '', last: retried } });
    assert.equal(c.said('tier'), '', 'Default runs Flex here, named inside the pill');
    c.fact().click();
    await flush();
    await c.chooseTier('economy');
    await flush();
    assert.deepEqual(c.calls.at(-1), ['t1', { action: 'processing', processing: 'economy' }]);
    assert.deepEqual([c.said('pillTier'), c.said('tier')], ['· Flex', '']);
    assert.equal(c.popup().querySelector('.card-model-served').textContent, 'asked Flex · sent Standard · served Standard');
    assert.equal(c.record.processingDetail, 'Flex · last call: asked Flex · sent Standard · served Standard');
    closeCardModel();
    // A model act's answer: a new model, the same tier; the newest call's receipt stays until the server drops it.
    const m = card();
    m.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD, processing: { choice: 'economy', source: 'owner', last: retried } });
    m.fact().click();
    await flush();
    await m.take(`route|${GLM}`);
    await flush();
    assert.deepEqual(m.calls.at(-1), ['t1', { action: 'set', model: GLM, use_local: false }]);
    assert.deepEqual([m.said('name'), m.said('pillTier'), m.said('tier')], ['glm-5.3', '· Flex', '']);
    assert.equal(m.record.processingDetail, 'Flex · last call: asked Flex · sent Standard · served Standard', 'the receipt itself stays');
    // Done: the card has no fact, so nothing of it is said after the work.
    c.paint(null);
    assert.deepEqual([c.model.hidden, c.part(), c.record.processingDetail], [true, null, '']);
});

test('a switch pending to another model stays on the face, a choice and no telemetry; the newest call\'s receipt stays in the sheet and Details', async () => {
    const retried = { requested: 'economy', submitted: 'standard', observed: 'standard' };
    const c = card();
    const at = (view) => c.paint({ tiers: STANDARD, processing: { choice: 'economy', source: 'owner', last: retried }, ...view });
    at({ lead: lead(GLM, 'owner') });
    assert.deepEqual([c.said('name'), c.said('pillTier'), c.said('tier')], ['glm-5.3', '· Flex', '']);
    // Another model is chosen and lands at the next step, or when a queued work starts: until then the newest call is
    // still the old model's, and its receipt stays a separate fact from the switch.
    for (const [queued, when] of [[false, 'at the next step'], [true, 'when it starts']]) {
        at({ lead: lead(GLM, 'owner', { pending: route(ASTRA) }), queued });
        assert.deepEqual([c.said('name'), c.said('pillTier'), c.said('tier'), c.said('pending')],
            ['glm-5.3', '· Flex', '', `→ gpt-6-astra ${when}`], when);
        assert.equal(c.record.processingDetail, 'Flex · last call: asked Flex · sent Standard · served Standard', 'Details keep the receipt');
    }
    c.fact().click();
    await flush();
    assert.equal(c.popup().querySelector('.card-model-served').textContent, 'asked Flex · sent Standard · served Standard', 'and so does the sheet\'s line');
    closeCardModel();
    // The switch lands: the server publishes the new lead and drops the old call's receipt with the handover.
    at({ lead: lead(ASTRA, 'owner'), processing: { choice: 'economy', source: 'owner' } });
    assert.deepEqual([c.said('name'), c.said('tier'), c.said('pending'), c.record.processingDetail], ['gpt-6-astra', '', '', '']);
});

test('a receipt arriving or changing with the sheet open keeps its anchor, the sheet and its words in place', async () => {
    const receipt = { requested: 'fast', submitted: 'standard', observed: 'standard' };
    const c = card();
    const paint = (processing) => c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing });
    paint({ choice: '', source: '' });
    assert.equal(c.said('tier'), '');
    const anchor = c.fact();
    anchor.click();
    await flush();
    const sheet = c.popup();
    for (const [processing, words, how] of [
        [{ choice: '', source: '' }, '', 'no receipt yet: the line is held for it'],
        [{ choice: '', source: '', last: { requested: 'standard', submitted: 'standard', observed: 'standard' } },
            'asked Standard · sent Standard · served Standard', 'a routine Standard receipt'],
        [{ choice: '', source: '', last: receipt }, 'asked Fast · sent Standard · served Standard', 'sent otherwise'],
        [{ choice: '', source: '', last: { ...receipt, observed: 'fast' } }, 'asked Fast · sent Standard · served Fast', 'a newer receipt']]) {
        paint(processing);
        await flush();
        assert.equal(c.said('tier'), '', `${how}: the face says no receipt`);
        assert.ok(c.fact() === anchor && c.popup() === sheet, `${how}: the same anchor, the sheet still open`);
        assert.equal(anchor.getAttribute('aria-expanded'), 'true', how);
        assert.equal(sheet.querySelector('.card-model-served').textContent, words, `${how}: the sheet keeps the receipt`);
        assert.equal(c.record.processingDetail, words ? `Default · Standard · last call: ${words}` : '', `${how}: and Details`);
    }
    closeCardModel();
});

/* --- the strip follows the next route as it is bound --- */

// Codex with two accounts as one read gives them: `home` lists Ultrafast for gpt-6-astra, `work` does not.
const account = (id, modes) => ({ credentialProfileId: id, availability: 'available', problem: null,
    catalog: { source: 'codex', credentialProfileId: id, provenance: 'live', models: [{ id: 'gpt-6-astra', processing: { modes } }] } });
const TWO_ACCOUNTS = { ...CATALOG, model_sources: [{ ...CATALOG.model_sources[0], processingPreferences: ['standard', 'fast', 'ultrafast'] }],
    account_catalogs: [{ source: 'codex', partial: false, accounts: [account('home', ['standard', 'fast', 'ultrafast']), account('work', ['standard', 'fast'])] }] };
const stripOf = (c) => {
    const el = c.popup().querySelector('.model-tier');
    const segs = el.querySelectorAll('.model-tier-seg');
    return { hidden: el.querySelector('.model-tier-row').hidden, offered: segs.filter((seg) => !seg.hidden).map((seg) => seg.dataset.tier),
        support: Object.fromEntries(segs.map((seg) => [seg.dataset.tier, seg.dataset.support])) };
};

test('an accepted handover moves the chosen row, endpoint read and strip together, not the last call', async (t) => {
    t.after(closeCardModel);
    const c = card({ catalog: TWO_ACCOUNTS, recents: [route(GLM), route(ASTRA)],
        settings: { OUROBOROS_MODEL_ACCOUNTS: { main: 'home' } },
        processing: (value) => ({ value, processing: { complete: true, modes: ['standard', 'economy'], endpoints: [] } }) });
    const last = { requested: 'fast', submitted: 'fast', observed: 'standard' };
    const tiers = { main: 'ultrafast', default: 'standard' };
    const paint = (acting, basis, pending) => c.paint({ lead: lead(acting, basis, { pending }), tiers, processing: { choice: '', last } });
    paint(ASTRA, 'main', lead(GLM, 'owner'));
    c.fact().click();
    await flush();
    assert.ok(c.rows().find((row) => row.key === `route|${GLM}`).selected);
    assert.deepEqual([c.reads.processing, c.reads.settings, stripOf(c).offered], [[GLM], 0, ['economy', 'standard']]);
    assert.match(c.tierView().scope, /^Default · Standard/);
    assert.equal(c.said('name'), 'gpt-6-astra');
    assert.match(c.record.processingDetail, /last call: asked Fast · sent Fast · served Standard/);

    paint(GLM, 'owner', lead(ASTRA, 'main'));
    await flush();
    assert.ok(c.rows()[0].selected);
    assert.equal(c.said('name'), 'glm-5.3');
    assert.deepEqual([c.reads.processing, c.reads.settings, stripOf(c).offered, stripOf(c).support.ultrafast],
        [[GLM], 1, ['standard', 'fast', 'ultrafast'], 'listed']);
    assert.match(c.tierView().scope, /^Default · Ultrafast/);
    assert.match(c.tierView().means, /^Pinned account home · /);
    assert.match(c.record.processingDetail, /last call: asked Fast · sent Fast · served Standard/);

    paint(ASTRA, 'main', lead(ASTRA, 'owner'));
    assert.deepEqual([c.rows()[0].selected, stripOf(c).support.ultrafast], [false, 'some'], 'the same model as its own choice uses Auto');
    assert.equal(c.said('pending'), 'Next step: your choice');
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent,
        'Model for this work · follows Main · Next step: you chose it');
    paint(ASTRA, 'owner', lead(ASTRA, 'owner'));
    assert.equal(c.said('pending'), '');
    assert.equal(c.popup().querySelector('.card-model-pop-words').textContent, 'Model for this work · you chose it');
    c.paint({ lead: lead(GLM, 'fallback', { primary: lead(ASTRA, 'main'), role: 'fallback:0', pending: route(ASTRA) }), tiers });
    assert.deepEqual([c.rows()[0].selected, stripOf(c).support.ultrafast], [false, 'unknown'], 'retry or legacy pending does not prove a pin');
    assert.equal(c.fact().classList.contains('model-fallback'), true, 'no accepted primary reply yet');
});

test('an earlier settings read cannot lend its pin to a different next Main route, and repaint is not a retry', async (t) => {
    t.after(closeCardModel);
    const c = card({ catalog: TWO_ACCOUNTS, settings: { OUROBOROS_MODEL: 'claudexor::codex=other',
        OUROBOROS_MODEL_ACCOUNTS: { main: 'home' } } });
    await c.store.readConnections();
    const view = { lead: lead(GLM, 'owner', { pending: lead(ASTRA, 'main') }), tiers: STANDARD };
    c.paint(view);
    c.fact().click();
    await flush();
    assert.deepEqual([c.reads.settings, stripOf(c).support.ultrafast], [2, 'unknown']);
    c.paint(view);
    await flush();
    assert.equal(c.reads.settings, 2);
});

test('a follower of Main reads Main\'s own account, its pin or Auto; a work on a model of its own reads Auto, never Main\'s pin', async () => {
    const strip = async (view, settings) => {
        const c = card({ catalog: TWO_ACCOUNTS, settings });
        c.paint({ tiers: STANDARD, ...view });
        c.fact().click();
        await flush();
        await flush();
        const said = [stripOf(c).offered, stripOf(c).support.ultrafast, c.reads.settings];
        closeCardModel();
        return said;
    };
    assert.deepEqual(await strip({ lead: lead(ASTRA, 'main') }, { OUROBOROS_MODEL_ACCOUNTS: { main: 'work' } }), [['standard', 'fast', 'ultrafast'], 'unknown', 1],
        'Main is pinned to the account that does not list Ultrafast: never confirmed on the other account\'s word (the transport carries it, so it can be tried); Flex is beyond the transport');
    assert.deepEqual(await strip({ lead: lead(ASTRA, 'main') }, { OUROBOROS_MODEL_ACCOUNTS: { main: 'removed' } }), [['standard', 'fast', 'ultrafast'], 'unknown', 1],
        'a pin to an account that is gone confirms nothing');
    assert.deepEqual(await strip({ lead: lead(ASTRA, 'main') }, new Error('offline')), [['standard', 'fast', 'ultrafast'], 'unknown', 1],
        'the pin could not be read: it is unknown, never Auto');
    assert.deepEqual(await strip({ lead: lead(ASTRA, 'main') }, { OUROBOROS_MODEL_ACCOUNTS: { main: 'home' } }), [['standard', 'fast', 'ultrafast'], 'listed', 1]);
    assert.deepEqual(await strip({ lead: lead(ASTRA, 'main') }, {}), [['standard', 'fast', 'ultrafast'], 'some', 1], 'Main on Auto: some of its accounts');
    for (const source of ['owner', 'owner_words', 'owner_press']) {
        assert.deepEqual(await strip({ lead: lead(ASTRA, source) }, { OUROBOROS_MODEL_ACCOUNTS: { main: 'work' } }),
            [['standard', 'fast', 'ultrafast'], 'some', 0], `${source}: this work uses Auto, not Main’s pin`);
    }
    assert.deepEqual(await strip({ lead: lead(ASTRA, 'fallback', { role: 'fallback:0' }) }, {}),
        [['standard', 'fast', 'ultrafast'], 'unknown', 0], 'the acting fallback did not publish its pin');
    assert.deepEqual(await strip({ lead: lead(GLM, 'owner') }, {}), [['economy', 'standard', 'fast'], 'unknown', 0], 'another route, its own word');
});

test('a work whose route is proven to have only its ordinary service has no strip; its own tier stays in view and can be left', async () => {
    const c = card({ catalog: { ...CATALOG, model_sources: [{ ...CATALOG.model_sources[0], processingPreferences: ['standard'] }] } });
    c.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD });
    c.fact().click();
    await flush();
    assert.deepEqual([stripOf(c).hidden, stripOf(c).offered], [true, []]);
    // The work is given Fast (a room's tier at admission, an older choice): said, with what this route makes of it.
    c.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD, processing: { choice: 'fast', source: 'room' } });
    assert.deepEqual([stripOf(c).hidden, stripOf(c).offered, c.tierView().checked, c.tierView().reset, stripOf(c).support.fast],
        [false, ['standard', 'fast'], ['fast'], true, 'unlisted']);
    assert.equal(c.tierView().means, 'Account: Auto · Requests faster processing. It may cost more. Codex does not list Fast for gpt-6-astra: its calls may go as Standard.');
    assert.equal(c.said('pillTier'), '· Fast', 'and the card still names the wish');
    // Main's Fast inherited by a follower is the same: Default is not Standard.
    c.paint({ lead: lead(ASTRA, 'main'), tiers: { main: 'fast', default: 'standard' } });
    assert.deepEqual([stripOf(c).offered, c.tierView().checked, c.tierView().ring], [['standard', 'fast'], [], ['fast']]);
    closeCardModel();
});

test('a key model\'s own endpoints are read for the route the work acts on, when its sheet opens or that route changes', async () => {
    const standard = { tag: 'a', service_tier: null, mode: 'standard', price: { input: 1, output: 4 } };
    const listed = { [GLM]: [standard, { tag: 'a:fast', service_tier: 'priority', mode: 'fast', price: { input: 2, output: 8 } },
        { tag: 'b:fast', service_tier: 'priority', mode: 'fast', price: { input: 3, output: 9 } }],
    'moonshotai/kimi-k3': [standard, { tag: 'a:flex', service_tier: 'flex', mode: 'economy' }] };
    const processing = (value) => ({ value, processing: { modes: [...new Set(listed[value].map((endpoint) => endpoint.mode))], complete: true, endpoints: listed[value] } });
    const c = card({ processing, recents: [route(GLM), route('moonshotai/kimi-k3')] });
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: 'fast', source: 'owner' } });
    assert.deepEqual(c.reads.processing, [], 'a card that is only shown asks nothing');
    c.fact().click();
    await flush();
    assert.deepEqual([c.reads.processing, stripOf(c).offered, stripOf(c).support], [[GLM], ['standard', 'fast'],
        { economy: 'unlisted', standard: 'listed', fast: 'listed', ultrafast: 'unlisted' }], 'its route, once; no row of the list');
    assert.equal(c.tierView().means, 'Requests faster processing. It may cost more. Listed at $2–3 in / $8–9 out per 1M tokens, depending on the provider.',
        'two providers, two prices: their range, neither quoted as the price');
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: 'fast', source: 'owner' } });
    await flush();
    assert.deepEqual(c.reads.processing, [GLM], 'a repaint asks nothing again');
    // The work moves to another model under the open sheet: that route is asked, and the first answer is not its.
    c.paint({ lead: lead('moonshotai/kimi-k3', 'owner'), tiers: STANDARD, processing: { choice: 'economy', source: 'owner' } });
    await flush();
    assert.deepEqual([c.reads.processing, stripOf(c).offered], [[GLM, 'moonshotai/kimi-k3'], ['economy', 'standard']]);
    assert.equal(c.tierView().means, 'Requests slower processing at a discount when capacity is available. Price unknown.', 'a tier listed without a price');
    closeCardModel();
    const codex = card({ processing });
    codex.paint({ lead: lead(ASTRA, 'main'), tiers: STANDARD });
    codex.fact().click();
    await flush();
    assert.deepEqual(codex.reads.processing, [], 'a subscription route has no such read');
    closeCardModel();
});

test('a card can request Standard over a workspace default without adding a tier label to the card', async (t) => {
    t.after(closeCardModel);
    const c = card({ catalog: { ...CATALOG, api_sources: [{ id: 'openrouter', processing_transport: ['standard', 'economy', 'fast', 'ultrafast'] }] },
        processing: (value) => ({ value, processing: { complete: true, modes: ['standard'], endpoints: [] } }) });
    c.paint({ lead: lead(GLM, 'owner'), tiers: { main: '', default: '' } });
    c.fact().click();
    await flush();
    assert.deepEqual([stripOf(c).offered, c.tierView().reset, c.said('tier')], [['standard'], false, '']);
    assert.match(c.tierView().means, /No tier requested.*OpenRouter may apply a workspace default/);
    await c.chooseTier('standard');
    await flush();
    assert.deepEqual([c.tierView().checked, c.tierView().reset, c.said('tier')], [['standard'], true, '']);
    await c.chooseTier('');
    await flush();
    assert.deepEqual([stripOf(c).offered, c.tierView().checked, c.tierView().reset], [['standard'], [], false]);
    assert.deepEqual(c.calls, ['standard', ''].map((processing) => ['t1', { action: 'processing', processing }]));
});

test('a refused tier is said in the sheet; one the server saved offers Retry with the same request', async () => {
    const c = card({ answer: Object.assign(new Error('model wake failed'), { status: 503, body: { reason_code: 'model_wake_failed' } }) });
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD });
    c.fact().click();
    await flush();
    await c.chooseTier('economy');
    await flush();
    const status = c.popup().querySelector('.card-model-refusal');
    assert.deepEqual([status.hidden, status.children[0].textContent, status.children[1].hidden],
        [false, 'Your choice is saved. Delivery to the work is not confirmed.', false]);
    assert.deepEqual([c.toasts, c.tierView().checked, c.tierView().busy, c.said('tier')], [[], [], false, '']);
    c.reply.value = null;
    await c.fire(status.children[1], 'click', {});
    await flush();
    assert.deepEqual(c.calls, [['t1', { action: 'processing', processing: 'economy' }], ['t1', { action: 'processing', processing: 'economy' }]]);
    assert.equal(c.ids[0], c.ids[1], 'the retry carries the refused request\'s id');
    assert.deepEqual([status.hidden, Boolean(c.popup()), c.said('pillTier'), c.said('tier'), c.tierView().checked], [true, true, '· Flex', '', ['economy']]);
    assert.deepEqual(c.toasts.at(-1), ['Flex for this work. Switches at the next step; the running call finishes.', 'ok']);
    closeCardModel();
});

test('a reopened sheet waits for the card’s tier write before accepting Standard', async (t) => {
    t.after(closeCardModel);
    let finish;
    const c = card({ answer: new Promise((resolve) => { finish = resolve; }) });
    c.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD, processing: { choice: '', processing_target: 'shown' } });
    c.fact().click();
    await flush();
    await c.chooseTier('fast');
    closeCardModel();
    c.fact().click();
    await flush();
    assert.deepEqual([c.tierView().busy, c.popup().getAttribute('aria-busy')], [true, 'true']);
    await c.chooseTier('standard');
    assert.deepEqual(c.calls, [['t1', { action: 'processing', processing: 'fast', if_target: 'shown' }]]);
    finish({ ok: true, task_id: 't1', applied: 'next_step', processing: { choice: 'fast', source: 'owner' } });
    await flush();
    assert.deepEqual([c.tierView().busy, c.popup().hasAttribute('aria-busy'), c.tierView().checked], [false, false, ['fast']]);
    c.reply.value = null;
    await c.chooseTier('standard');
    await flush();
    assert.deepEqual(c.calls[1], ['t1', { action: 'processing', processing: 'standard' }]);
    assert.deepEqual(c.tierView().checked, ['standard']);
});

test('Retry after another window restored Flex reads the card again instead of publishing historical Fast', async (t) => {
    t.after(closeCardModel);
    const c = card({ answer: new TypeError('Failed to fetch') });
    const flex = () => c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD,
        processing: { choice: 'economy', source: 'owner', resolved: 'economy', processing_target: 'same' } });
    const reads = [];
    c.record.refreshState = () => reads.push(c.said('pillTier'));
    flex();
    c.fact().click();
    await flush();
    await c.chooseTier('fast');
    await flush();
    flex();  // another window restored the very same projection
    c.reply.value = { ok: true, task_id: 't1', applied: 'next_step', processing: { choice: 'fast', source: 'owner', resolved: 'fast' } };
    c.popup().querySelector('.card-model-retry').click();
    await flush();
    assert.deepEqual(c.calls, Array(2).fill(['t1', { action: 'processing', processing: 'fast', if_target: 'same' }]));
    assert.equal(c.ids[0], c.ids[1]);
    assert.deepEqual([reads, c.said('pillTier'), c.tierView().checked], [['· Flex', '· Flex'], '· Flex', ['economy']]);
    assert.deepEqual(c.toasts, [['Choice saved. Check the current tier for this work.', 'info']]);
});

test('a 409 retires the card’s target but keeps portable choices and Default', async (t) => {
    t.after(closeCardModel);
    for (const choice of ['economy', 'standard', 'ultrafast']) {
        const c = card({ answer: Object.assign(new Error(), { status: 409, body: { reason_code: 'model_choice_changed' } }) });
        c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice, source: 'room', processing_target: 'old' } });
        c.fact().click();
        await flush();
        await c.chooseTier('fast');
        await flush();
        assert.deepEqual([c.tierView().checked, c.tierView().reset], [choice === 'ultrafast' ? [] : [choice], true]);
        c.reply.value = null;
        await c.chooseTier('fast');
        await c.chooseTier('');
        await flush();
        assert.deepEqual(c.calls.map(([, body]) => body), [{ action: 'processing', processing: 'fast', if_target: 'old' },
            { action: 'processing', processing: '' }]);
        assert.equal(c.tierView().reset, false);
    }
});

test('a model receipt cannot move Fast to its new connection or substitute for the refreshed target', async (t) => {
    t.after(closeCardModel);
    const c = card();
    let reads = 0;
    c.record.refreshState = () => { reads++; };
    const last = { requested: 'fast', submitted: 'fast', observed: 'standard' };
    c.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD,
        processing: { choice: 'fast', processing_target: 'first', last } });
    c.fact().click();
    await flush();
    await c.take(`route|${GLM}`);
    await flush();
    assert.deepEqual([reads, c.said('name'), c.said('pillTier')], [1, 'glm-5.3', '']);
    c.fact().click();
    await flush();
    await c.chooseTier('fast');
    assert.equal(c.calls.length, 1, 'no new target in a model receipt');
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD,
        processing: { choice: '', withheld: 'fast', resolved: 'economy', processing_target: 'second', last } });
    assert.deepEqual([c.said('pillTier'), c.tierView().checked, c.tierView().ring, c.tierView().reset],
        ['· Flex', [], ['economy'], true]);
    assert.match(c.tierView().scope, /Saved Fast is unconfirmed.*Choose Fast here.*Default to clear it/);
    assert.equal(c.popup().querySelector('.card-model-served').textContent, 'asked Fast · sent Fast · served Standard');
    await c.chooseTier('fast');
    await flush();
    assert.deepEqual(c.calls.at(-1), ['t1', { action: 'processing', processing: 'fast', if_target: 'second' }]);
    assert.deepEqual([reads, c.said('pillTier'), c.tierView().checked], [2, '· Fast', ['fast']]);
    assert.equal(c.record.processingDetail, 'Fast · last call: asked Fast · sent Fast · served Standard');
});

test('an old tier receipt cannot replace the new attempt on the same model and connection', async (t) => {
    t.after(closeCardModel);
    const c = card();
    const show = (task_attempt) => c.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD,
        processing: { choice: '', processing_target: 'same', task_attempt } });
    show(0);
    c.fact().click();
    await flush();
    let answer;
    c.reply.value = new Promise((resolve) => { answer = resolve; });
    await c.chooseTier('fast');
    show(1);
    answer({ ok: true, task_id: 't1', applied: 'next_step', processing: { choice: 'fast' } });
    await flush();
    assert.deepEqual([c.record.cardModel.view.processing.task_attempt, c.tierView().checked], [1, []]);
});

test('a saved acceleration without a confirmed target can be cleared directly on the card', async (t) => {
    t.after(closeCardModel);
    const c = card();
    c.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD,
        processing: { choice: '', withheld: 'fast', processing_target: '' } });
    c.fact().click();
    await flush();
    await c.chooseTier('fast');
    assert.deepEqual(c.calls, []);
    assert.match(c.tierView().scope, /Saved Fast cannot be confirmed here/);
    await c.chooseTier('');
    await flush();
    assert.deepEqual(c.calls, [['t1', { action: 'processing', processing: '' }]]);
    assert.equal(c.tierView().reset, false);
});

test('a conflicting tier press refreshes the open card without replaying against a new target', async (t) => {
    t.after(closeCardModel);
    const c = card({ answer: Object.assign(new Error(), { status: 409, body: { reason_code: 'model_choice_changed' } }) });
    let reads = 0;
    c.record.refreshState = () => { reads++; };
    const show = (target) => c.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD,
        processing: { choice: '', withheld: 'fast', processing_target: target } });
    show('first');
    c.fact().click();
    await flush();
    const sheet = c.popup();
    await c.chooseTier('fast');
    await flush();
    assert.equal(c.popup(), sheet);
    assert.equal(sheet.querySelector('.card-model-retry').hidden, true);
    assert.deepEqual([reads, c.tierView().reset], [1, true]);
    await c.chooseTier('fast');
    show('second');
    await flush();
    assert.deepEqual(c.calls.map(([, act]) => act.if_target), ['first']);
    c.reply.value = null;
    await c.chooseTier('fast');
    await flush();
    assert.deepEqual(c.calls.map(([, act]) => act.if_target), ['first', 'second']);
});

test('a retry keeps the original token and a newer pending model keeps its own tier and receipt', async (t) => {
    t.after(closeCardModel);
    const c = card({ answer: Object.assign(new Error(), { status: 503, body: { reason_code: 'model_control_unavailable' } }) });
    c.paint({ lead: lead(ASTRA, 'owner'), tiers: STANDARD, processing: { choice: '', processing_target: 'original' } });
    c.fact().click();
    await flush();
    await c.chooseTier('fast');
    await flush();
    c.paint({ lead: lead(ASTRA, 'owner', { pending: lead(GLM, 'owner') }), tiers: STANDARD,
        processing: { choice: '', withheld: 'fast', processing_target: 'pending', resolved: 'economy',
            last: { requested: 'standard', submitted: 'standard', observed: 'fast' } } });
    const status = c.popup().querySelector('.card-model-refusal');
    c.reply.value = null;
    await c.fire(status.children[1], 'click', {});
    await flush();
    assert.deepEqual(c.calls.map(([, act]) => act.if_target), ['original', 'original']);
    assert.equal(c.ids[0], c.ids[1]);
    assert.deepEqual([c.said('pillTier'), c.said('pending'), c.tierView().checked],
        ['', '→ glm-5.3 at the next step · Flex', []]);
    assert.equal(c.record.processingDetail, 'Default · Flex · last call: asked Standard · sent Standard · served Fast');
    await c.chooseTier('fast');
    await flush();
    assert.equal(c.calls.at(-1)[1].if_target, 'pending');
    assert.equal(c.said('pending'), '→ glm-5.3 at the next step · Fast');
});

test('a tier act\'s answer lands on the card as it stands now: a newer body\'s model, receipt, tier and control stay', async () => {
    const KIMI = 'moonshotai/kimi-k3';
    const older = { requested: 'economy', submitted: 'economy', observed: 'standard' };
    const newer = { requested: 'standard', submitted: 'standard', observed: 'fast' };
    const pending = (c) => { let answer; c.reply.value = new Promise((resolve) => { answer = resolve; }); return (tier) => answer({ ok: true,
        task_id: 't1', applied: 'next_step', processing: { choice: tier, source: 'owner' } }); };

    // A body with another model and a newer receipt supersedes the press.
    let c = card();
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: '', last: older } });
    c.fact().click();
    await flush();
    let answer = pending(c);
    await c.chooseTier('fast');
    c.paint({ lead: lead(KIMI, 'owner'), tiers: STANDARD, processing: { choice: '', last: newer } });
    answer('fast');
    await flush();
    // The newer receipt stays the card's: the whole of it in Details, none of it on the face.
    assert.deepEqual([c.said('name'), c.said('pillTier'), c.said('tier'), c.record.processingDetail],
        ['kimi-k3', '', '', 'Default · Standard · last call: asked Standard · sent Standard · served Fast']);
    assert.deepEqual([Boolean(c.popup()), c.tierView().checked], [true, []]);
    closeCardModel();

    // The control is withdrawn meanwhile: the answer brings back neither it nor the view the press was made in.
    c = card();
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: '', last: older } });
    c.fact().click();
    await flush();
    answer = pending(c);
    await c.chooseTier('fast');
    c.paint({ lead: lead(KIMI, 'owner'), tiers: STANDARD, target: '', processing: { choice: '', last: newer } });
    assert.equal(c.popup(), null, 'the sheet goes with its control');
    answer('fast');
    await flush();
    assert.deepEqual([c.fact().tagName, c.fact().hasAttribute('aria-expanded'), c.said('name'), c.said('tier'), c.record.processingDetail],
        ['SPAN', false, 'kimi-k3', '', 'Default · Standard · last call: asked Standard · sent Standard · served Fast']);
    assert.deepEqual(c.toasts, [['Choice saved. Check the current tier for this work.', 'info']]);

    // Another window set this work's tier meanwhile: the newer body's tier stands until the next body.
    c = card();
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: '' } });
    c.fact().click();
    await flush();
    answer = pending(c);
    await c.chooseTier('fast');
    c.paint({ lead: lead(GLM, 'owner'), tiers: STANDARD, processing: { choice: 'economy', source: 'owner' } });
    answer('fast');
    await flush();
    assert.deepEqual([c.said('pillTier'), c.tierView().checked], ['· Flex', ['economy']]);
    closeCardModel();
});

test('a model act\'s answer lands on the card as it stands now: its model only where no newer body named one', async () => {
    const KIMI = 'moonshotai/kimi-k3';
    const newer = { requested: 'fast', submitted: 'fast', observed: 'standard' };
    const pending = (c) => { let answer; c.reply.value = new Promise((resolve) => { answer = resolve; }); return () => answer({ ok: true,
        task_id: 't1', applied: 'next_step', lead: lead(GLM, 'owner') }); };
    // A body with a newer receipt and the same model: the answer's model lands; the receipt stays Details'.
    let c = card();
    c.paint({ lead: lead(ASTRA, 'main'), tiers: STANDARD, processing: { choice: 'fast', source: 'owner' } });
    c.fact().click();
    await flush();
    let answer = pending(c);
    await c.take(`route|${GLM}`);
    c.paint({ lead: lead(ASTRA, 'main'), tiers: STANDARD, processing: { choice: 'fast', source: 'owner', last: newer } });
    answer();
    await flush();
    assert.deepEqual([c.said('name'), c.said('why'), c.said('pillTier'), c.said('tier'), c.record.processingDetail],
        ['glm-5.3', 'you chose it', '', '', 'Default · Standard · last call: asked Fast · sent Fast · served Standard']);
    assert.equal(c.popup(), null);

    // A body that already names another model (the mind switched meanwhile): the answer's older model is not put back.
    c = card();
    c.paint({ lead: lead(ASTRA, 'main'), tiers: STANDARD });
    c.fact().click();
    await flush();
    answer = pending(c);
    await c.take(`route|${GLM}`);
    c.paint({ lead: lead(KIMI, 'mind'), tiers: STANDARD });
    answer();
    await flush();
    assert.deepEqual([c.said('name'), c.said('why')], ['kimi-k3', 'Ouroboros switched to it']);

    // The control is withdrawn meanwhile: the card stays plain text.
    c = card();
    c.paint({ lead: lead(ASTRA, 'main'), tiers: STANDARD });
    c.fact().click();
    await flush();
    answer = pending(c);
    await c.take(`route|${GLM}`);
    c.paint({ lead: lead(ASTRA, 'main'), tiers: STANDARD, target: '' });
    answer();
    await flush();
    assert.deepEqual([c.fact().tagName, c.said('name')], ['SPAN', 'gpt-6-astra']);
});

/* --- from one state body to the card (work_status.js applyCardWorkViews) --- */

const work = (extra = {}) => ({ work_id: 'w1', room: 42, name: 'Fix the parser', kind: 'task', project_id: 'p42',
    episode: { task_id: 't1', live: true }, activity: 'working', transition: 'none', call: '', because: [], tails: [], live: true,
    turn: [], release: 'none', members: { ids: ['t1'] }, controls: [], since: 1, confirmed: true, mark: 'moving', ...extra });
const body = (extra = {}) => ({ supervisor_ready: true, works_complete: true, works: [], rooms: {}, main_route: route(ASTRA), ...extra });
function liveCard(t, doc = stubDocument()) {
    doc.body ||= doc.createElement('body');
    // The line's own writer (chat_activity.js) escapes through the page's document.
    if (globalThis.document !== doc) {
        const prior = globalThis.document;
        globalThis.document = doc;
        t.after(() => { globalThis.document = prior; });
    }
    const model = doc.createElement('div');
    model.className = 'chat-live-model';
    model.hidden = true;
    const meta = doc.createElement('div');
    meta.className = 'chat-live-meta';
    const record = { groupId: 't1', modelEl: model, metaEl: meta, root: { dataset: {} }, agentModel: 'z-ai/glm-5.3', toolCalls: 3 };
    const read = (data, prior = emptyWorkState()) => { const state = reconcileWorkState(prior, data, 42); applyCardWorkViews(new Map([['t1', record]]), state); return state; };
    const part = () => model.children.find((node) => node.classList.contains('card-model')) || null;
    const name = () => part().querySelector('.card-model-name').children.filter((child) => !child.hidden).map((child) => child.textContent).join('').replaceAll('\u00a0', ' ');
    return { record, model, meta, read, part, name };
}

test('a card shows its work\'s published fact, pressable only with the offered control; without a fact it shows what it shows today', (t) => {
    const c = liveCard(t);
    c.read(body({ works: [work()] }));
    assert.equal(c.part(), null, 'a work that publishes no fact');
    assert.ok(c.record.metaEl === c.meta);

    c.read(body({ works: [work({ lead: lead(GLM, 'room') })] }));
    assert.equal(c.name(), 'glm-5.3');
    assert.equal(c.part().querySelector('.card-model-fact').tagName, 'SPAN', 'the server offered no control');
    assert.doesNotMatch(c.record.metaEl.innerHTML, /glm-5\.3/, 'the line no longer names the model itself');
    assert.match(c.record.metaEl.innerHTML, /3 tool calls/);

    const state = c.read(body({ works: [work({ lead: lead(GLM, 'room'), controls: [{ action: 'model', target: 't1' }] })] }));
    assert.equal(c.part().querySelector('.card-model-fact').tagName, 'BUTTON');
    assert.deepEqual(state.main, route(ASTRA));

    // An incomplete body that omits the work keeps it unconfirmed: its fact stays, its control does not.
    c.read({ supervisor_ready: true, works_complete: false, works: [], rooms: {} }, state);
    assert.equal(c.part().querySelector('.card-model-fact').tagName, 'SPAN');

    c.read(body({ works: [work()] }));
    assert.equal(c.part(), null);
    assert.equal(c.model.hidden, true);
    assert.match(c.meta.innerHTML, /glm-5\.3/, 'the line names the model again, as today');
});

test('a mounted fallback date and accessible name follow the language before another work poll', (t) => {
    const previous = currentPayload(), { prior } = installDom(), c = liveCard(t, document);
    const since = new Date(2020, 10, 11, 2, 14).getTime();
    const payload = body({ works: [work({ controls: [{ action: 'model', target: 't1' }],
        lead: lead(OPUS, 'fallback', { since: since / 1000, role: 'fallback:0', primary: lead(ASTRA, 'main') }) })] });
    try {
        const en = clockTime(since);
        c.read(payload);
        const button = c.part().querySelector('.card-model-fact');
        assert.ok(c.name().endsWith(`claude-opus-5.5 since ${en}`));
        applyPayload({ language: 'ru', entries: { 'since {time}': { text: 'с {time}' } } });
        const ru = clockTime(since);
        assert.notEqual(ru, en, 'the month in the retained instant must change, not just the since-template');
        withPassiveLookups(() => resayCardModel(c.record));
        assert.ok(c.name().endsWith(`claude-opus-5.5 с ${ru}`));
        assert.equal(c.part().querySelector('.card-model-fact'), button);
        assert.ok(button.getAttribute('aria-label').includes(`claude-opus-5.5 с ${ru}`));
    } finally { applyPayload(previous); restoreDom(prior); }
});

test('a direct turn\'s card takes its fact from its activity row; a Main portal shows none', (t) => {
    const c = liveCard(t);
    const direct = body({ active_chat_activities: [{ activity_id: 't1', chat_id: 42, lead: lead(ASTRA, 'main') }] });
    const state = c.read(direct);
    assert.equal(state.leads.get('t1').model, ASTRA);
    assert.equal(c.name(), 'gpt-6-astra');
    assert.equal(c.part().querySelector('.card-model-fact').tagName, 'SPAN', 'no work, no control');
    c.record.root.dataset.portal = '1';
    c.read(direct);
    assert.equal(c.part(), null);
    assert.deepEqual(reconcileWorkState(state, { ...direct, main_route: undefined }, 42).main, route(ASTRA), 'a body that does not say Main keeps the last one said');
});

test('a work\'s tier reaches its card\'s face, and its newest call\'s receipt the card\'s Details, from the state body', (t) => {
    const c = liveCard(t);
    const pillTier = () => { const node = c.part().querySelector('.card-model-pill-tier'); return node.hidden ? '' : node.textContent.replaceAll('\u00a0', ' ').trim(); };
    const tier = () => { const node = c.part().querySelector('.card-model-tier'); return node.hidden ? '' : node.querySelector('.card-model-words').textContent; };
    const state = c.read(body({ works: [work({ lead: lead(ASTRA, 'main') })], processing_tiers: { main: 'economy', default: 'standard' } }));
    assert.deepEqual([pillTier(), tier()], ['· Flex', ''], 'a follower of Main takes Main\'s tier inside the pill');
    assert.deepEqual(state.tiers, { main: 'economy', default: 'standard' });
    c.read(body({ works: [work({ lead: lead(GLM, 'room'), processing: { choice: 'fast', source: 'room',
        last: { requested: 'fast', submitted: 'fast', observed: 'standard' } } })] }), state);
    assert.deepEqual([pillTier(), tier(), c.record.processingDetail], ['· Fast', '', 'Fast · last call: asked Fast · sent Fast · served Standard'],
        'compact tier inside the pill; the served-otherwise receipt is Details\' alone');
    c.read(body({ works: [work({ lead: lead(GLM, 'room') })] }), state);
    assert.deepEqual([pillTier(), tier()], ['', ''], 'a lead on the default tier says nothing more');
});

test('the server-resolved fallback tier drives both the card and its open footer, separately from the receipt', async () => {
    const c = card();
    const fallback = { ...lead(GLM, 'fallback'), role: 'fallback:0', primary: lead(ASTRA, 'main') };
    c.paint({ lead: fallback, tiers: { main: 'fast', default: 'standard' },
        processing: { choice: '', resolved: 'economy', last: { requested: 'fast', submitted: null,
            observed: 'unknown', reason: 'processing_not_submitted' } } });
    assert.equal(c.said('tier'), 'Flex', 'a fallback names the tier its calls take; the receipt is Details\' and the sheet\'s');
    c.fact().click();
    await flush();
    assert.match(c.tierView().scope, /^Default · Flex/);
    assert.equal(c.record.processingDetail, 'Default · Flex · last call: asked Fast · sent with no tier · served as not reported');
    c.paint({ lead: fallback, tiers: { main: 'fast', default: 'standard' },
        processing: { choice: 'standard', resolved: 'standard', source: 'owner' } });
    assert.equal(c.said('tier'), '');
    assert.match(c.tierView().scope, /^Standard ·/);
    closeCardModel();
});

test('a tier confirmed for another model or account than the work is on reads Default, and the strip says why', async () => {
    const c = card();
    // The work carries the Main chat's Ultrafast, confirmed for Main's model and profile; its calls now go to a
    // fallback, so the server withholds it there (`processing.withheld`) and resolves what those calls take. The
    // same fact stands for an Auto or keyed route whose confirmation the chat no longer holds.
    const fallback = { ...lead(GLM, 'fallback'), role: 'fallback:0', primary: lead(ASTRA, 'main') };
    c.paint({ lead: fallback, tiers: { main: 'fast', default: 'standard' }, processing: { choice: '', withheld: 'ultrafast', resolved: 'fast' } });
    assert.equal(c.said('tier'), 'Fast', 'the card names the tier these calls take, never the one withheld');
    c.fact().click();
    await flush();
    assert.deepEqual([c.tierView().checked, c.tierView().ring], [[], ['fast']], 'no tier of its own stands here');
    assert.match(c.tierView().scope, /^Default · Fast\. Saved Ultrafast .*Default to clear it/);
    assert.equal(c.tierView().reset, true);
    // Back on the confirmed model and account it is the work's tier again, for those calls alone (`bound`): its
    // subagents and its calls elsewhere take Default, and the strip says that instead of the ordinary words.
    c.paint({ lead: lead(ASTRA, 'main'), tiers: { main: 'fast', default: 'standard' }, processing: { choice: 'ultrafast', source: 'room', bound: true, resolved: 'ultrafast' } });
    assert.equal(c.said('pillTier'), '· Ultrafast');
    assert.equal(c.tierView().scope, 'Ultrafast · from the Main chat, for this work’s own calls where it was confirmed (that model, profile or connection); its subagents and calls elsewhere take Default, and a tier chosen here is this work’s own');
    // An explicit press on the card applies on its own connection.
    c.paint({ lead: lead(ASTRA, 'main'), tiers: { main: 'fast', default: 'standard' }, processing: { choice: 'ultrafast', source: 'owner', resolved: 'ultrafast' } });
    assert.match(c.tierView().scope, /^Ultrafast · for this work from its next call and its new subagents/);
    closeCardModel();
});

test('a model act drops only the previous route resolution; Default awaits a newer body if its route raced', async () => {
    let c = card();
    const fallback = { ...lead(GLM, 'fallback'), role: 'fallback:0', primary: lead(ASTRA, 'main') };
    c.paint({ lead: fallback, tiers: { main: 'fast', default: 'standard' }, processing: { choice: '', resolved: 'economy' } });
    c.fact().click();
    await flush();
    c.reply.value = { ok: true, applied: 'next_step', lead: lead(ASTRA, 'main') };
    await c.take('main');
    await flush();
    assert.equal(c.said('pillTier'), '· Fast');
    closeCardModel();
    c = card();
    c.paint({ lead: fallback, tiers: STANDARD, processing: { choice: 'fast', resolved: 'fast', source: 'owner' } });
    c.fact().click();
    await flush();
    let resolve;
    c.reply.value = new Promise((done) => { resolve = done; });
    await c.chooseTier('');
    c.paint({ lead: lead(ASTRA, 'main'), tiers: STANDARD, processing: { choice: 'fast', resolved: 'fast', source: 'owner' } });
    resolve({ ok: true, applied: 'next_step', processing: { choice: '', resolved: 'economy' } });
    await flush();
    assert.equal(c.said('pillTier'), '· Fast', 'a stale Default resolution cannot repaint the newer route');
    closeCardModel();
});

test('collapsed card face source prefix follows the single brand-mark disambiguation rule across all install classes', () => {
    const connections = [
        { id: 'openrouter', kind: 'openrouter', enabled: true, configured: true },
        { id: 'openrouter@personal', kind: 'openrouter', name: 'personal', label: 'Personal', enabled: true, configured: true },
        { id: 'openrouter@work', kind: 'openrouter', name: 'work', label: 'Work', enabled: true, configured: true },
        { id: 'openrouter@broken', kind: 'openrouter', name: 'broken', label: 'Broken', enabled: true, configured: false },
        { id: 'openai-compatible@gw', kind: 'openai-compatible', name: 'gw', label: 'My Gateway', enabled: true, configured: true },
        { id: 'deepseek', kind: 'deepseek', enabled: true, configured: true },
        { id: 'anthropic', kind: 'anthropic', enabled: true, configured: true },
    ];
    const indexNoCollision = buildModelIndex({ catalog: CATALOG, connections });
    // Unique brand mark (OpenRouter, Anthropic, Codex without OpenAI API key): no source prefix on face.
    assert.equal(cardFaceSourcePrefix(describeRoute(indexNoCollision, route(GLM)), indexNoCollision), '');
    assert.equal(cardFaceSourcePrefix(describeRoute(indexNoCollision, route(OPUS)), indexNoCollision), '');
    assert.equal(cardFaceSourcePrefix(describeRoute(indexNoCollision, route(ASTRA)), indexNoCollision), '');
    // Local, openai-compatible gateway, icon-less built-in provider, and cannotSend always name their source on face.
    assert.equal(cardFaceSourcePrefix(describeRoute(indexNoCollision, route('qwen3-8b', true)), indexNoCollision), 'Local');
    assert.equal(cardFaceSourcePrefix(describeRoute(indexNoCollision, route('openai-compatible@gw::llama-3')), indexNoCollision), 'My Gateway');
    assert.equal(cardFaceSourcePrefix(describeRoute(indexNoCollision, route('deepseek::deepseek-r1')), indexNoCollision), 'DeepSeek');
    assert.equal(cardFaceSourcePrefix(describeRoute(indexNoCollision, route('openrouter@broken::z-ai/glm-5.3')), indexNoCollision), 'Broken (no key)');
    // Cross-lane collision (OpenAI API key + Codex subscription share the OpenAI knot): both name their lane.
    const indexWithOpenAI = buildModelIndex({ catalog: CATALOG, connections: [...connections, { id: 'openai', kind: 'openai', enabled: true, configured: true }] });
    assert.equal(cardFaceSourcePrefix(describeRoute(indexWithOpenAI, route('openai::gpt-6')), indexWithOpenAI), 'OpenAI');
    assert.equal(cardFaceSourcePrefix(describeRoute(indexWithOpenAI, route(ASTRA)), indexWithOpenAI), 'Codex');
    // Same short model name on pending switch or fallback qualifies both routes with concise source names.
    const sameShortPending = leadView(lead('openrouter@personal::google/gemini-4-neon', 'owner',
        { pending: route('openrouter@work::google/gemini-4-neon') }), { index: indexNoCollision });
    assert.equal(sameShortPending.name, 'Personal · gemini-4-neon');
    assert.equal(sameShortPending.pending, '→ Work · gemini-4-neon at the next step');
    const sameShortFallback = leadView(lead('openrouter::anthropic/claude-opus-5.5', 'fallback',
        { role: 'fallback:0', primary: lead(OPUS, 'owner') }), { index: indexNoCollision });
    assert.equal(sameShortFallback.name, 'fallback from Settings · OpenRouter · claude-opus-5.5');
    assert.equal(sameShortFallback.why, 'left Anthropic · claude-opus-5.5');
});

test('remote server engine cards render the computer glyph, expose full Details provenance, and confirm Keep', async () => {
    const VPS = 'claudexor@vps::codex=gpt-6-astra';
    const FINGERPRINT = 'e'.repeat(32);
    const asked = [];
    const shown = stubDocument();
    const c = card({
        confirm: (preview) => confirmRecipients({ preview, doc: shown, confirmLabel: 'Confirm and keep', dialog: async (options) => {
            options.content.mount(shown.createElement('section'));
            asked.push(options.confirmLabel);
            return true;
        } }),
    });
    c.paint({ lead: lead(VPS, 'room') });
    const comp = c.part().querySelector('.card-model-computer');
    assert.equal(comp.hidden, false);
    assert.match(comp.innerHTML, /data-computer="vps"/);
    assert.equal(c.record.leadModelDetail, 'Codex · gpt-6-astra · on vps · this room\'s model when the work started');
    // Without the remote engine's catalog descriptor, ownSourceMark is null (generic mark), so source text stays on face.
    assert.equal(c.fact().getAttribute('aria-label'), 'Codex · gpt-6-astra · vps, this room\'s model when the work started, this work\'s model');
    // With the connected remote engine descriptor supplying the Codex mark, the redundant source prefix drops cleanly.
    const remoteIndex = buildModelIndex({
        catalog: CATALOG,
        remoteEngines: [{ name: 'vps', label: 'VPS', state: 'connected', sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }] }],
    });
    assert.equal(cardFaceSourcePrefix(describeRoute(remoteIndex, route(VPS)), remoteIndex), '');
    // Keep on a remote fallback route triggers the shared recipient confirmation flow.
    const unconfirmed = Object.assign(new Error('Not confirmed for this work.'), { status: 409,
        body: { ok: false, reason_code: 'remote_recipient_unconfirmed', recipients: { needed: true, fingerprint: FINGERPRINT,
            recipients: [{ engine: 'vps', label: 'vps', source: 'codex', store: 'store-vps',
                sends: [{ scope: 'work', role: 'lead', model: VPS, carries: 'This work\'s conversation' }] }] } } });
    c.reply.value = (act) => (act.recipient_confirmation && !act.recipient_confirmation.preview
        ? { ok: true, task_id: 't1', applied: 'next_step', lead: lead(VPS, 'owner') } : unconfirmed);
    c.paint({ lead: lead(VPS, 'fallback', { role: 'fallback:0', primary: lead(GLM, 'owner') }) });
    c.fact().click();
    await flush();
    await c.pressAct('keep');
    await flush();
    const keep = { action: 'keep', if_fallback: { ...route(VPS), role: 'fallback:0' } };
    assert.deepEqual(c.calls, [['t1', keep], ['t1', { ...keep, recipient_confirmation: { fingerprint: FINGERPRINT } }],
        ['t1', { action: 'set', model: VPS, use_local: false, recipient_confirmation: { preview: true, media_scope: 'work' } }]]);
    assert.equal(c.ids[1], c.ids[0]);
    assert.deepEqual(asked, ['Confirm and keep']);
    closeCardModel();
});

test('Media sharing on a work with no basis to send there says the server\'s reason in the work\'s own sheet', async () => {
    const VPS = 'claudexor@vps::codex=gpt-6-astra';
    const c = card();
    const reason = 'This work may no longer send this model anything on that server engine, '
        + 'and Media sharing only adds files to that permission. Choose the model again and confirm what goes there first. Nothing was saved.';
    c.reply.value = Object.assign(new Error(reason), { status: 409, body: { ok: false, error: reason,
        reason_code: 'remote_recipient_unconfirmed', recipients: { needed: false, recipients: [], fingerprint: '' } } });
    c.paint({ lead: lead(VPS, 'owner') });
    c.fact().click();
    await flush();
    const refusal = () => c.popup().querySelector('.card-model-refusal');
    assert.equal(refusal().hidden, true, 'reading the status refuses nothing');
    assert.deepEqual(c.acts().map(([action]) => action), ['media']);
    await c.pressAct('media');
    await flush();
    assert.deepEqual([refusal().hidden, c.popup().querySelector('.card-model-refusal-words').textContent,
        refusal().querySelector('button').hidden], [false, reason, true]);
    assert.deepEqual(c.toasts, []);
    closeCardModel();
});

test('can_wait: false omits Wait from fallback exits while keeping Return and Keep', async (t) => {
    const c = card();
    const fell = lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(GLM, 'owner'), cause: 'auth_error' });
    c.paint({ lead: fell, canWait: false });
    c.fact().click();
    await flush();
    assert.deepEqual(c.acts().map(([action]) => action), ['return', 'keep']);
    closeCardModel();
    assert.deepEqual(workModelControl(work({ controls: [{ action: 'model', target: 't1', can_wait: false }] })),
        { target: 't1', canWait: false });
    assert.deepEqual(workModelControl(work({ controls: [{ action: 'model', target: 't1' }] })),
        { target: 't1', canWait: true });
    // Legacy metaEl-only caller (without modelEl) still mounts cleanly without mutating record.metaEl.
    const live = liveCard(t);
    const metaOnly = { groupId: 'm1', metaEl: live.meta };
    assert.equal(paintCardModel(metaOnly, { target: 'm1', main: route(ASTRA), lead: lead(GLM, 'owner') },
        { store: c.store, rerender() {}, toast() {}, coarse: () => false, place: () => ({ reposition() {}, destroy() {} }), act: async () => ({}) }), true);
    assert.ok(metaOnly.metaEl === live.meta, 'metaEl-only caller is never wrapped or reassigned');
    assert.equal(paintCardModel(metaOnly, null), false);
});

test('fallback keeps required source prefix, same-source short collision uses full id, and finished cards drop model row', async (t) => {
    const connections = [
        { id: 'openrouter', kind: 'openrouter', enabled: true, configured: true },
        { id: 'anthropic', kind: 'anthropic', enabled: true, configured: true },
    ];
    const index = buildModelIndex({ catalog: CATALOG, connections });
    // Local fallback preserves 'Local' source prefix beside fallback origin.
    const localFb = leadView(lead('qwen3-8b', 'fallback', { use_local: true, role: 'fallback:0', primary: lead(OPUS, 'owner') }), { index });
    assert.equal(localFb.name, 'fallback from Settings · Local · qwen3-8b');
    // Two distinct slugs sharing a short name on the same connection distinguish using full model ids.
    const sameSrc = leadView(lead('openrouter::a/shared-model', 'owner',
        { pending: route('openrouter::b/shared-model') }), { index });
    assert.equal(sameSrc.name, 'OpenRouter · a/shared-model');
    assert.equal(sameSrc.pending, '→ OpenRouter · b/shared-model at the next step');
    // Non-Place Light captured turn displays distinct basis without claiming live follow.
    assert.equal(leadView(lead(GLM, 'presence'), { index }).why, 'started on Light');
    // followCardCatalogue repaints when remoteEngines or connections update even if catalog reference is unchanged.
    const listeners = new Set();
    let remote = [];
    let conns = connections;
    const store = {
        catalog: () => CATALOG,
        remoteEngines: () => remote,
        connections: () => conns,
        index: () => buildModelIndex({ catalog: CATALOG, connections: conns, remoteEngines: remote }),
        status: () => ({ read: true, reading: false, failed: false }),
        subscribe: (fn) => { listeners.add(fn); return () => listeners.delete(fn); },
        adoptTiers: () => {},
        read: () => Promise.resolve(),
        readRecents: () => Promise.resolve(),
    };
    const live = liveCard(t);
    const rec = live.record;
    const noopDeps = { store, rerender() {}, toast() {}, coarse: () => false,
        place: () => ({ reposition() {}, destroy() {} }), act: async () => ({}) };
    paintCardModel(rec, { lead: lead('claudexor@vps::codex=gpt-6-astra', 'room'), target: 't1', main: route(ASTRA) }, noopDeps);
    assert.equal(rec.cardModel.view.said.name, 'Codex · gpt-6-astra');
    const records = new Map([['t1', rec]]);
    const stop = followCardCatalogue({ store, records });
    remote = [{ name: 'vps', label: 'VPS', state: 'connected', sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }] }];
    listeners.forEach((fn) => fn());
    assert.equal(rec.cardModel.view.said.name, 'gpt-6-astra', 'remote engine descriptor arrival repaints mounted card');
    conns = [...connections, { id: 'openai', kind: 'openai', enabled: true, configured: true }];
    listeners.forEach((fn) => fn());
    assert.equal(rec.cardModel.view.said.name, 'Codex · gpt-6-astra', 'connection adoption collision repaints mounted card');
    stop();
    // Finished root withdraws model row under applyCardWorkViews even on incomplete census.
    rec.finished = true;
    applyCardWorkViews(new Map([['t1', rec]]), { complete: false, episodes: new Map(), leads: new Map() });
    assert.equal(rec.cardModel, null);
    assert.equal(rec.modelEl.hidden, true);
    // Non-portal renderLiveCardMeta escapes HTML in reviewGateLine and projectHoldDetail and wraps in .chat-live-meta-text.
    rec.finished = false;
    rec.reviewGateLine = 'advisory override: <img src=x onerror=alert(1)>';
    rec.projectHoldDetail = '<b>hold</b>';
    renderLiveCardMeta(rec);
    assert.ok(!live.meta.innerHTML.includes('<img'), 'reviewGateLine is escaped');
    assert.ok(!live.meta.innerHTML.includes('<b>hold</b>'), 'projectHoldDetail is escaped');
    assert.ok(live.meta.innerHTML.includes('&lt;img src=x onerror=alert(1)&gt;'));
    assert.ok(live.meta.innerHTML.includes('<span class="chat-live-meta-text">&lt;b&gt;hold&lt;/b&gt;'));
    // A confirmed act that hits repeated 503s survives sheet dismissals with its original requestId,
    // and a historical Retry receipt never overwrites newer published server state.
    const FP = 'f'.repeat(32);
    let attempt = 0;
    const retryCard = card({
        confirm: async (preview) => { closeCardModel(); return { fingerprint: preview.fingerprint }; },  // modal dialog taking focus closes floating sheet
        answer: (act) => {
            attempt += 1;
            if (attempt === 1) {
                assert.equal(act.action, 'keep');
                assert.equal(act.recipient_confirmation, undefined);
                throw Object.assign(new Error('Not confirmed'), { status: 409,
                    body: { ok: false, reason_code: 'remote_recipient_unconfirmed', recipients: { needed: true, fingerprint: FP, recipients: [] } } });
            }
            if (attempt === 2 || attempt === 3) {
                if (attempt === 2) assert.deepEqual(act.recipient_confirmation, { fingerprint: FP });
                throw Object.assign(new Error('Wake failed'), { status: 503, body: { reason_code: 'model_wake_failed' } });
            }
            // Server replay returns the historical Keep receipt (still showing fallback OPUS with pending owner binding).
            return { ok: true, task_id: 't1', applied: 'next_step',
                lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(GLM, 'owner'), pending: route(OPUS) }) };
        },
    });
    retryCard.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(GLM, 'owner') }) });
    retryCard.fact().click();
    await flush();
    await retryCard.pressAct('keep');
    await flush();
    assert.equal(retryCard.popup(), null, 'sheet closed when confirmation modal took focus');
    // Reopen sheet: first Retry hits a second 503 while sheet is open; closing & reopening still preserves same-ID Retry.
    retryCard.fact().click();
    await flush();
    const retryBtn1 = retryCard.popup().querySelector('.card-model-retry');
    assert.equal(retryBtn1.hidden, false, 'Retry survives sheet dismissal after remote confirmation 503');
    retryBtn1.click();
    await flush();
    closeCardModel();
    // Meanwhile a newer authoritative census moves the card to GLM B before the second Retry runs.
    retryCard.paint({ lead: lead(GLM, 'owner') });
    assert.equal(retryCard.said('name'), 'glm-5.3');
    retryCard.fact().click();
    await flush();
    const retryBtn2 = retryCard.popup().querySelector('.card-model-retry');
    assert.equal(retryBtn2.hidden, false, 'Retry survives a second 503 followed by sheet dismissal and reopen');
    retryBtn2.click();
    await flush();
    assert.equal(retryCard.ids.length, 4);
    assert.equal(retryCard.ids[1], retryCard.ids[0], 'confirmation retry reuses original requestId');
    assert.equal(retryCard.ids[2], retryCard.ids[0], 'first Retry reuses exact original requestId');
    assert.equal(retryCard.ids[3], retryCard.ids[0], 'second Retry after dismiss/reopen still reuses exact original requestId');
    assert.equal(retryCard.said('name'), 'glm-5.3', 'historical Retry receipt never overwrites newer published server state');
    for (const [, body] of retryCard.calls) assert.deepEqual(body.if_fallback, { ...route(OPUS), role: 'fallback:0' });
    assert.equal(retryCard.toasts.at(-1)[0], 'Your choice to keep claude-opus-5.5 was saved.', 'receipt names the earlier choice');
    closeCardModel();
    // Out-of-order late 409 from an earlier act cannot clear a newer act's saved 503 or toast,
    // and clicking the still-shown Retry replays the newer act's requestId (pins state.actSeq on catch).
    let rejectFirst;
    let calls = 0;
    const raceCard = card({
        confirm: async () => { closeCardModel(); return { fingerprint: FP }; },
        answer: () => {
            calls += 1;
            if (calls === 1) return new Promise((_res, rej) => { rejectFirst = rej; });
            if (calls === 2) throw Object.assign(new Error('Wake failed'), { status: 503, body: { reason_code: 'model_wake_failed' } });
            return { ok: true, task_id: 't1', applied: 'next_step', lead: lead(ASTRA, 'main') };
        },
    });
    raceCard.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(GLM, 'owner') }) });
    raceCard.fact().click();
    await flush();
    const firstAct = raceCard.pressAct('keep');
    await flush();
    closeCardModel();
    raceCard.fact().click();
    await flush();
    await raceCard.pressAct('return');
    await flush();
    const quiet409 = raceCard.toasts.length;
    rejectFirst(Object.assign(new Error('Stale'), { status: 409, body: { reason_code: 'model_action_state' } }));
    await firstAct;
    await flush();
    assert.equal(raceCard.toasts.length, quiet409, 'superseded late 409 says nothing');
    const raceRetry = raceCard.popup().querySelector('.card-model-retry');
    assert.equal(raceRetry.hidden, false, 'late 409 does not clear newer saved 503');
    raceRetry.click();
    await flush();
    assert.deepEqual([raceCard.ids.length, raceCard.ids[2]], [3, raceCard.ids[1]], 'shown Retry stays live and replays the newer act id');
    closeCardModel();
    // A 503 landing while a reopened sheet for the same card is open and idle renders Retry live there without a toast.
    let rejectReopen;
    let reopenCalls = 0;
    const reopenCard = card({
        answer: () => {
            reopenCalls += 1;
            if (reopenCalls === 1) return new Promise((_res, rej) => { rejectReopen = rej; });
            return { ok: true, task_id: 't1', applied: 'next_step', lead: lead(GLM, 'owner') };
        },
    });
    reopenCard.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(GLM, 'owner') }) });
    reopenCard.fact().click();
    await flush();
    const pendingAct = reopenCard.pressAct('return');
    await flush();
    closeCardModel();
    reopenCard.fact().click();
    await flush();
    assert.equal(reopenCard.popup().querySelector('.card-model-retry').hidden, true);
    const quiet503 = reopenCard.toasts.length;
    rejectReopen(Object.assign(new Error('Wake failed'), { status: 503, body: { reason_code: 'model_wake_failed' } }));
    await pendingAct;
    await flush();
    const liveRetry = reopenCard.popup().querySelector('.card-model-retry');
    assert.equal(liveRetry.hidden, false, '503 landing during reopened idle sheet shows Retry immediately');
    assert.equal(reopenCard.toasts.length, quiet503, 'open sheet absorbs the 503 without duplicating a toast');
    liveRetry.click();
    await flush();
    assert.deepEqual([reopenCard.ids.length, reopenCard.ids[1]], [2, reopenCard.ids[0]], 'reopened-sheet Retry replays original id');
    closeCardModel();
    // A superseded success from an older act neither toasts nor overwrites the card over a newer act's saved 503.
    let resolveStale;
    let staleCalls = 0;
    const staleSuccessCard = card({
        answer: () => {
            staleCalls += 1;
            if (staleCalls === 1) return new Promise((res) => { resolveStale = res; });
            throw Object.assign(new Error('Wake failed'), { status: 503, body: { reason_code: 'model_wake_failed' } });
        },
    });
    staleSuccessCard.paint({ lead: lead(OPUS, 'fallback', { role: 'fallback:0', primary: lead(GLM, 'owner') }) });
    staleSuccessCard.fact().click();
    await flush();
    const staleAct = staleSuccessCard.pressAct('return');
    await flush();
    closeCardModel();
    staleSuccessCard.fact().click();
    await flush();
    await staleSuccessCard.pressAct('wait');
    await flush();
    const quietSuccess = staleSuccessCard.toasts.length;
    resolveStale({ ok: true, task_id: 't1', applied: 'next_step', lead: lead(GLM, 'owner') });
    await staleAct;
    await flush();
    assert.equal(staleSuccessCard.toasts.length, quietSuccess, 'superseded success says nothing');
    assert.equal(staleSuccessCard.said('name'), 'fallback from Settings claude-opus-5.5', 'superseded success does not repaint card');
    assert.equal(staleSuccessCard.popup().querySelector('.card-model-retry').hidden, false, 'newer Retry remains shown');
    closeCardModel();
});
