// The one list of models (model_list.js; DESIGN "Composer owner controls"), the body of the Model sheet in a composer
// and on a work's card. Without a query: Main's row (the way to follow Main, or Main itself in the Main chat), the
// pinned models, the recent ones, then the sources (one: its models at once; more: folded under `All sources`). It is a
// grid the field drives: arrows move among rows and between a row's cells, Enter presses the active cell, a pointer
// presses either; a Pin chooses nothing. The sheet around it, its tier strip and the saves are composer_model.test.js
// and card_model.test.js; the markup is built into nodes here (dom_double.js `parseHtml`) so a row has real cells.
import assert from 'node:assert/strict';
import test from 'node:test';
import { buildModelIndex, describeRoute, sameRoute } from '../modules/chat_model_routes.js';
import { GENERIC_HARNESS_MARK } from '../modules/harness_presentation.js';
import { applyPayload } from '../modules/i18n.js';
import { createModelList, modelSearchField, routeFacts } from '../modules/model_list.js';
import { SHELL_ICONS } from '../modules/page_icons.js';
import { apiConnections } from '../modules/route_editor_primitives.js';
import { modelSheetOutline, modelSheetRows } from './composer_controls_fixture.js';
import { domDouble } from './dom_double.js';
import { overlaid } from './helpers/overlay_page.js';

const route = (model, local = false) => ({ model, use_local: local });
const item = (id, provider = 'openai', extra = {}) => ({ id, name: id, provider_id: provider,
    value: provider === 'openrouter' ? id : `${provider}::${id}`, ...extra });
const codex = (id, extra = {}) => ({ provider_id: 'claudexor', provider: 'Codex', source_id: 'codex', id, name: id,
    value: `claudexor::codex=${id}`, credential_profile_id: 'home', availability: 'available', ...extra });

// One source: its models stand at once under its name.
const MAIN = route('openai::model-main');
const RECENT = route('openai::model-recent');
const PINNED = route('openai::model-pinned');
const OTHER = route('openai::model-other');
const GONE = route('openai::model-gone');  // pinned once; the catalog no longer lists it
const ONE_SOURCE = { items: [item('model-main'), item('model-recent'), item('model-pinned'), item('model-other')] };
// Four sources: a subscription, two keys and the local model.
const ASTRA = route('claudexor::codex=gpt-6-astra');
const KIMI = route('moonshotai/kimi-k3');
const SOURCES = { model_sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }],
    items: [codex('gpt-6-astra'), codex('gpt-5-old', { availability: 'unavailable' }), item('z-ai/glm-5.3', 'openrouter'),
        item('moonshotai/kimi-k3', 'openrouter'), item('gpt-6'),
        { provider_id: 'local', provider: 'Local', id: 'qwen3.gguf', name: 'qwen3.gguf', value: 'local::qwen3.gguf', use_local: true, context_window: 32768 }] };

/* The window's catalog store as the list reads it: the index (with the settings' API connections, when given), the read
   status and the owner's pins. */
function storeOf({ catalog = ONE_SOURCE, connections = null, pins = [], status = { read: true } } = {}) {
    const index = buildModelIndex({ catalog, connections });
    const store = { pinned: [...pins], index: () => index, status: () => status, pins: () => store.pinned,
        isPinned: (seen) => store.pinned.some((pinned) => sameRoute(pinned, seen)) };
    return store;
}

/* The field and the grid on a page, the list driving them, and every press it hands back. */
function mountList({ store = storeOf(), main = MAIN, current = main, recents = [], follows = true, ...options } = {}) {
    const { doc } = domDouble({ parseHtml: true });
    const input = doc.createElement('input');
    const grid = doc.createElement('div');
    doc.body.append(input, grid);
    const said = { routes: [], pins: [], leaves: [], settings: 0, paints: 0 };
    const state = { main, current, recents, follows };
    const list = createModelList({ el: grid, input, id: 'models', store,
        main: () => state.main, current: () => state.current, recents: () => state.recents, follows: () => state.follows,
        onRoute: (picked) => said.routes.push(picked), onPin: (pinned, on) => said.pins.push([pinned, on]),
        onSettings: () => { said.settings += 1; }, onLeave: (how) => said.leaves.push(how), onPaint: () => { said.paints += 1; },
        ...options });
    list.paint();
    const row = (key) => grid.querySelectorAll('.chat-model-row').find((node) => node.dataset.row === key) || null;
    return {
        doc, grid, input, list, store, state, said, row,
        outline: () => modelSheetOutline(grid.innerHTML),
        rows: () => modelSheetRows(grid.innerHTML),
        entry: (key) => modelSheetRows(grid.innerHTML).find((entry) => entry.key === key),
        key: (name, extra = {}) => input.emit('keydown', { key: name, ...extra }),
        type: (text) => { input.value = text; input.emit('input'); },
        press: (key) => row(key).querySelector('.chat-model-cell').click(),
        pin: (key) => row(key).querySelector('.chat-model-pin').click(),
        // The active row and its active cell, and the cell the field names as active.
        active: () => {
            const at = grid.querySelectorAll('.chat-model-row').find((node) => node.dataset.active === 'true');
            return at ? [at.dataset.row, at.dataset.activeCell] : null;
        },
        named: () => input.getAttribute('aria-activedescendant'),
    };
}
const key = (seen) => `route|${seen.model}`;

test('the field is a combobox over the grid; the grid names itself and every cell of a row', () => {
    const { doc } = domDouble({ parseHtml: true });
    const { label, input } = modelSearchField(doc, 'models-list');
    assert.ok(label.classList.contains('chat-model-search') && label.contains(input));
    // The one search capsule (ui.css .ui-search) with the shared magnifier before the field (owner decision 27.11.2026):
    // the glyph drawn is the search glyph itself, not merely one of the same set.
    assert.ok(label.classList.contains('ui-search'));
    const [glyph, field] = label.children;
    assert.deepEqual([label.children.length, field === input], [2, true]);
    assert.equal(glyph.querySelector('path')?.getAttribute('d'), / d="([^"]+)"/.exec(SHELL_ICONS.search)[1], 'the shared magnifier');
    assert.ok(input.classList.contains('chat-model-query'));
    assert.deepEqual(['role', 'aria-haspopup', 'aria-controls', 'aria-expanded', 'aria-autocomplete', 'aria-label', 'autocomplete', 'spellcheck']
        .map((name) => input.getAttribute(name)), ['combobox', 'grid', 'models-list', 'true', 'list', 'Search models', 'off', 'false']);
    assert.equal(input.dataset.i18nSkip, '', 'its placeholder may name a source: the overlay leaves it to the list');
    const l = mountList();
    assert.deepEqual([l.grid.getAttribute('role'), l.grid.getAttribute('aria-label'), l.grid.id], ['grid', 'Models', 'models-list']);
    // The field drives the rows; their scroller is never a Tab stop (DESIGN: Tab leaves for the tier), however long.
    assert.equal(l.grid.querySelector('.chat-model-rows').getAttribute('tabindex'), '-1');
    assert.equal(l.input.placeholder, 'Model or source');
    const rowNode = l.row(key(OTHER));
    assert.equal(rowNode.getAttribute('role'), 'row');
    assert.deepEqual(rowNode.querySelectorAll('.chat-model-gridcell').map((cell) => [cell.getAttribute('role'), cell.className]),
        [['gridcell', 'chat-model-gridcell chat-model-cell'], ['gridcell', 'chat-model-gridcell chat-model-pin-cell']]);
    const at = l.rows().findIndex((entry) => entry.key === key(OTHER));
    assert.deepEqual(rowNode.querySelectorAll('.chat-model-gridcell').map((cell) => cell.id), [`models-r${at}c0`, `models-r${at}c1`]);
    const pin = rowNode.querySelector('.chat-model-pin');
    assert.deepEqual([pin.getAttribute('aria-pressed'), pin.getAttribute('aria-label'), pin.getAttribute('title'), pin.tabIndex],
        ['false', 'Pin model-other', 'Pin', -1], 'a Pin is a toggle the field reaches, never a tab stop of its own');
    // A grid that has an id keeps it.
    const own = domDouble({ parseHtml: true }).doc.createElement('div');
    own.id = 'kept';
    createModelList({ el: own, input: own.ownerDocument.createElement('input'), id: 'x', store: storeOf(), main: () => MAIN,
        current: () => MAIN, recents: () => [], onRoute() {} });
    assert.equal(own.id, 'kept');
});

test('without a query a room\'s list is Main to follow, the pinned models, the recent ones, then its one source\'s models', () => {
    const l = mountList({ store: storeOf({ pins: [PINNED, GONE] }), recents: [RECENT, PINNED] });
    assert.deepEqual(l.outline(), [
        'main *',
        '§ Pinned', `${key(PINNED)} +pin`, `${key(GONE)} +pin`,
        '§ Recent', `${key(RECENT)} -pin`,
        '§ OpenAI', `${key(MAIN)} -pin`, `${key(OTHER)} -pin`,
    ], 'a model is listed once; Main\'s own model is a model row of its source too');
    assert.deepEqual(l.entry('main'), { key: 'main', kind: 'main', selected: true, name: 'Main', tags: [],
        facts: 'Follows Main · model-main', pin: null }, 'Main\'s row follows Main: it has no Pin of its own');
    assert.deepEqual([l.entry(key(GONE)).name, l.entry(key(GONE)).facts], ['model-gone', 'OpenAI · paid by key'],
        'a pinned model the catalog does not list stays in view, said from its route');
    assert.match(l.grid.innerHTML, /<p class="chat-model-section" role="presentation">Pinned<\/p>/);
    assert.match(l.grid.innerHTML, /<p class="chat-model-section" role="presentation">Recent<\/p>/);
    assert.match(l.grid.innerHTML, /<p class="chat-model-section" role="presentation" data-i18n-skip>OpenAI<\/p>/,
        'a source\'s name is not translated; the headings are');
    // The caller's facts for Main's row say what a press does there (a work's card).
    const card = mountList({ mainFacts: () => 'this work will follow Main', follows: false });
    assert.deepEqual([card.entry('main').facts, card.entry('main').selected], ['this work will follow Main', false]);
    // A room on its own model: that row is the chosen one, Main's is not.
    const own = mountList({ follows: false, current: OTHER });
    assert.deepEqual(own.rows().filter((entry) => entry.selected).map((entry) => entry.key), [key(OTHER)]);
    // Without pins and recents there is no heading for them.
    assert.deepEqual(mountList().outline(), ['main *', '§ OpenAI', `${key(MAIN)} -pin`, `${key(OTHER)} -pin`,
        `${key(PINNED)} -pin`, `${key(RECENT)} -pin`]);
});

test('Main shows an unavailable source only when the latest source list proves its omission, and remains selectable', () => {
    const main = { model: 'claudexor::claude=fixture', use_local: false };
    for (const complete of [true, false]) {
        const catalog = { items: [], model_sources: [], model_sources_complete: complete };
        const list = mountList({ main, follows: false, store: storeOf({ catalog }) });
        assert.deepEqual(list.entry('main').tags, complete ? ['Unavailable'] : []);
        list.press('main');
        assert.deepEqual(list.said.routes, [null]);
    }
});

test('a room\'s composer says its one line between Main\'s row and the models; while it follows Main only that row is marked', () => {
    const facts = () => 'Follows Settings › Models · model-main';
    const l = mountList({ lead: () => 'A pick is this room\'s own.', mainFacts: facts, recents: [MAIN, RECENT] });
    assert.deepEqual(l.outline().slice(0, 5), ['main *', 'lead: A pick is this room\'s own.', '§ Recent', `${key(MAIN)} -pin`, `${key(RECENT)} -pin`]);
    assert.equal(l.entry('main').facts, facts());
    l.press(key(MAIN));
    l.press('main');
    assert.deepEqual(l.said.routes, [MAIN, null], 'Main\'s model is that route; only Main\'s row follows Main');
    l.type('other');
    assert.deepEqual([l.entry('main'), l.outline().some((entry) => entry.startsWith('lead: '))], [undefined, false], 'a search shows neither');
});

test('a list without Main\'s row (the Main chat\'s): the model in force is a row like any other, marked, under its one lead line', () => {
    const l = mountList({ mainRow: false, follows: false, lead: () => 'Follows Main. A pick leaves it.',
        store: storeOf({ pins: [PINNED] }), recents: [MAIN, RECENT] });
    assert.deepEqual(l.outline(), ['lead: Follows Main. A pick leaves it.', '§ Pinned', `${key(PINNED)} +pin`,
        '§ Recent', `${key(MAIN)} * -pin`, `${key(RECENT)} -pin`, '§ OpenAI', `${key(OTHER)} -pin`]);
    assert.equal(l.entry('main'), undefined);
    l.pin(key(MAIN));
    assert.deepEqual(l.said.pins, [[MAIN, true]], 'the model in force can be pinned from its row');
    l.press(key(MAIN));
    assert.deepEqual(l.said.routes, [MAIN], 'a press is that route, even on the row in force: its caller decides what it changes');
    // The line stands over the rows only: a search shows none, and an empty one is no line.
    l.type('other');
    assert.equal(l.outline().some((entry) => entry.startsWith('lead: ')), false);
    const bare = mountList({ mainRow: false, lead: () => '' });
    assert.deepEqual(bare.outline(), ['§ OpenAI', `${key(MAIN)} -pin`, `${key(OTHER)} -pin`, `${key(PINNED)} -pin`, `${key(RECENT)} -pin`]);
});

test('a heading stands only over rows: a recent model already under Pinned leaves no empty Recent', () => {
    const l = mountList({ mainRow: false, follows: false, store: storeOf({ pins: [MAIN] }), recents: [MAIN] });
    assert.deepEqual(l.outline(), ['§ Pinned', `${key(MAIN)} * +pin`, '§ OpenAI', `${key(OTHER)} -pin`, `${key(PINNED)} -pin`, `${key(RECENT)} -pin`]);
});

test('several sources fold under All sources; opened, each is a step into its own models, and Escape comes back', () => {
    const l = mountList({ store: storeOf({ catalog: SOURCES }), main: ASTRA });
    assert.deepEqual(l.outline(), ['main *', 'sources']);
    assert.deepEqual(l.entry('sources'), { key: 'sources', kind: 'sources', selected: false, name: 'All sources', tags: [],
        facts: 'Codex, OpenRouter + 2', pin: null, expanded: false }, 'two sources named, the rest counted');
    l.press('sources');
    assert.equal(l.entry('sources').expanded, true);
    assert.deepEqual(l.rows().slice(2).map((entry) => [entry.key, entry.kind, entry.name, entry.facts, entry.pin]), [
        ['source:subscription:codex', 'source', 'Codex', '2 models · subscription', null],
        ['source:openrouter', 'source', 'OpenRouter', '2 models · paid by key', null],
        ['source:openai', 'source', 'OpenAI', '1 model · paid by key', null],
        ['source:local', 'source', 'Local', '1 model · on this computer', null],
    ]);
    l.press('source:openrouter');
    assert.deepEqual(l.outline(), ['source:', `${key(KIMI)} -pin`, 'route|z-ai/glm-5.3 -pin'], 'its models, newer first, and the way back');
    assert.deepEqual([l.entry('source:').name, l.entry('source:').facts, l.input.placeholder],
        ['All sources', 'OpenRouter', 'OpenRouter: type a model']);
    assert.equal(l.key('Escape').defaultPrevented, true);
    assert.deepEqual([l.outline().slice(0, 2), l.said.leaves, l.input.placeholder], [['main *', 'sources'], [], 'Model or source'],
        'Escape leaves the source first; the fold stays open');
    assert.equal(l.entry('sources').expanded, true);
    l.press('source:subscription:codex');
    assert.deepEqual(l.rows().slice(1).map((entry) => [entry.key, entry.tags]), [[key(ASTRA), []], ['route|claudexor::codex=gpt-5-old', ['Unavailable']]]);
    l.press('source:');
    l.press('sources');
    assert.deepEqual(l.outline(), ['main *', 'sources'], 'pressed again, the fold closes');
    assert.equal(l.key('Escape').defaultPrevented, true);
    assert.deepEqual(l.said.leaves, [{ focus: true }], 'with nothing typed or chosen Escape leaves the list to its home');
    // Three sources are all named; a source whose list was not read says so.
    const three = mountList({ main: ASTRA, store: storeOf({ catalog: { ...SOURCES, items: SOURCES.items.slice(0, 5),
        errors: [{ provider_id: 'claudexor', source_id: 'codex', error: 'sign in again' }] } }) });
    assert.equal(three.entry('sources').facts, 'Codex, OpenRouter, OpenAI');
    three.press('sources');
    assert.equal(three.entry('source:subscription:codex').facts, '2 models · subscription · list not read');
});

test('the field drives the grid: Up and Down move among rows, Right and Left between a row\'s cells, Enter presses the active cell', () => {
    const l = mountList({ store: storeOf({ pins: [PINNED, GONE] }), recents: [RECENT] });
    const rows = l.rows().map((entry) => entry.key);
    assert.deepEqual(rows, ['main', key(PINNED), key(GONE), key(RECENT), key(MAIN), key(OTHER)]);
    assert.deepEqual([l.active(), l.input.hasAttribute('aria-activedescendant')], [null, false], 'nothing is active before a key');
    assert.equal(l.key('ArrowRight').defaultPrevented, undefined, 'with no active row the arrows move the caret');
    assert.equal(l.key('ArrowDown').defaultPrevented, true);
    assert.deepEqual([l.active(), l.named()], [['main', '0'], 'models-r0c0']);
    l.key('ArrowRight');
    assert.deepEqual(l.active(), ['main', '0'], 'Main\'s row has one cell');
    l.key('ArrowDown');
    l.key('ArrowRight');
    assert.deepEqual([l.active(), l.named()], [[key(PINNED), '1'], 'models-r1c1']);
    assert.ok(l.doc.getElementById(l.named()).classList.contains('chat-model-pin-cell'), 'the field names the Pin\'s cell');
    l.key('ArrowRight');
    assert.deepEqual(l.active(), [key(PINNED), '1'], 'the last cell is the last');
    const enter = l.key('Enter');
    assert.deepEqual([l.said.pins, l.said.routes, enter.defaultPrevented], [[[PINNED, false]], [], true], 'Enter on a Pin pins, it picks nothing');
    l.key('ArrowDown');
    assert.deepEqual(l.active(), [key(GONE), '1'], 'Down keeps the column');
    l.key('ArrowUp');
    l.key('ArrowUp');
    assert.deepEqual(l.active(), ['main', '0'], 'a row without that cell takes its first');
    l.key('ArrowDown');
    assert.deepEqual(l.active(), [key(PINNED), '0']);
    l.key('ArrowLeft');
    assert.deepEqual(l.active(), [key(PINNED), '0']);
    l.key('Enter');
    assert.deepEqual(l.said.routes, [PINNED]);
    l.key('ArrowUp');
    l.key('ArrowUp');
    assert.deepEqual(l.active(), [key(OTHER), '0'], 'Up from the first row wraps to the last');
    l.key('ArrowDown');
    assert.deepEqual(l.active(), ['main', '0'], 'and Down from the last to the first');
    l.key('Enter');
    assert.deepEqual(l.said.routes, [PINNED, null], 'Enter on Main\'s row follows Main');
    const composing = l.key('ArrowDown', { isComposing: true });
    assert.deepEqual([l.active(), composing.defaultPrevented], [['main', '0'], undefined], 'a composition owns its keys');
    assert.equal(l.key('Tab').defaultPrevented, undefined, 'Tab is the page\'s');
    assert.equal(l.key('Escape').defaultPrevented, true);
    assert.deepEqual(l.said.leaves, [{ focus: true }]);
});

test('a pointer presses a row to pick its model and a Pin to pin it; a Pin\'s press goes no further', () => {
    const l = mountList({ store: storeOf({ pins: [PINNED] }), recents: [RECENT] });
    const reached = [];
    l.doc.addEventListener('click', (event) => reached.push(event.target));
    l.pin(key(RECENT));
    l.row(key(PINNED)).querySelector('.chat-model-pin path').click();
    assert.deepEqual([l.said.pins, l.said.routes, reached], [[[RECENT, true], [PINNED, false]], [], []],
        'its glyph is the Pin too; the row is not picked and the press stops there');
    l.press(key(RECENT));
    assert.deepEqual(l.said.routes, [RECENT]);
    l.press(key(MAIN));
    l.press('main');
    assert.deepEqual(l.said.routes, [RECENT, MAIN, null], 'Main\'s model as a row is that model; only Main\'s row follows Main');
    assert.equal(reached.length, 3, 'a row\'s press is the page\'s too');
    // A press on the list keeps the caret in the field.
    const down = l.row(key(RECENT)).querySelector('.chat-model-row-id').emit('mousedown');
    assert.equal(down.defaultPrevented, true);
    assert.equal(l.grid.querySelector('.chat-model-section').emit('mousedown').defaultPrevented, undefined, 'a heading is no row');
    // A Pin's state rides its row.
    assert.deepEqual([l.row(key(PINNED)).dataset.pinned, l.row(key(RECENT)).dataset.pinned], ['true', undefined]);
    assert.equal(l.row(key(PINNED)).querySelector('.chat-model-pin').getAttribute('title'), 'Unpin');
});

test('a saved route follows its published flag even with a local suffix, including after a language change', () => {
    const saved = route('claudexor::codex=gpt-test (local)');
    const store = storeOf({ catalog: {}, status: { read: true, failed: true }, pins: [saved] });
    const l = mountList({ store, follows: false, current: saved });
    const row = key(saved);
    const seen = l.entry(row);
    assert.deepEqual([seen.selected, seen.pin, seen.facts], [true, true, 'Codex · subscription']);
    assert.notEqual(l.row(row).querySelector('.model-source-mark path').getAttribute('d'), GENERIC_HARNESS_MARK.path);
    const local = describeRoute(store.index(), { ...saved, use_local: true });
    assert.equal(routeFacts(local), 'Local · on this computer');
    applyPayload({ language: 'ru', english: false, entries: {
        'code:model.pay.local': { text: 'на этом компьютере' },
        'code:model.pay.subscription': { text: 'по подписке' },
    } });
    try {
        l.list.paint();
        assert.equal(l.entry(row).facts, 'Codex · по подписке');
        assert.equal(routeFacts(local), 'Local · на этом компьютере');
        l.pin(row);
        l.press(row);
        assert.deepEqual([l.said.pins, l.said.routes], [[[saved, false]], [saved]]);
    } finally {
        applyPayload({ language: 'en', english: true, entries: {} });
    }
});

// A Kimi key's label ends with what pays (apiConnections) and the facts of a route say it too, from the plan: the words
// stand once on a row, in the route's line, on its source and on the row that uses an unlisted model as typed, whoever
// names the source (the connection or the server's catalog), whether the catalog lists the model, and whatever the key
// is called. Two keys are called after the other plan's words: the plan says what pays, never a word of a name.
test('a Kimi key\'s payment is said once, whoever names its source and whatever the key is called', () => {
    const KEYS = [['kimi-code', 'kimi-code', 'Kimi Code', 'membership key'], ['kimi-payg', 'kimi-payg', 'Kimi Open Platform', 'pay as you go'],
        ['work', 'kimi-code', 'pay as you go', 'membership key'], ['team', 'kimi-payg', 'membership key', 'pay as you go']];
    const address = { 'kimi-code': 'https://api.kimi.ai/coding/v1', 'kimi-payg': 'https://api.moonshot.ai/v1' };
    const rows = KEYS.map(([name, profile, label]) => ({ kind: 'openai-compatible', name, label, profile, base_url: address[profile], api_key: 'k' }));
    const source = (name) => `openai-compatible@${name}`;
    const named = (label) => `OpenAI-compatible endpoint · ${label}`;
    const items = KEYS.map(([name]) => item('k3.1-pro', source(name)));
    const routes = KEYS.map(([name]) => route(`${source(name)}::k3.1-pro`));
    // The settings as the server lists the keys and as a first-run draft holds them: both name a key through apiConnections.
    const documents = { listed: { OUROBOROS_CONNECTIONS: rows, _meta: { connections: rows.map(({ name, label }) => ({
        id: source(name), kind: 'openai-compatible', name, configured: true, display: named(label) })) } }, draft: { OUROBOROS_CONNECTIONS: rows } };
    const catalogs = { 'no catalog': {}, 'named by the connection': { items },
        'named by the server': { api_sources: KEYS.map(([name, , label]) => ({ id: source(name), label: named(label) })), items } };
    const facts = KEYS.map(([, , label, pay]) => `${named(label)} · ${pay}`);
    for (const [shape, settings] of Object.entries(documents)) {
        for (const [provenance, catalog] of Object.entries(catalogs)) {
            const at = `${shape}, ${provenance}`;
            const store = storeOf({ catalog, connections: apiConnections(settings) });
            const l = mountList({ store, main: routes[0], mainRow: false, follows: false, recents: routes });
            assert.deepEqual(routes.map((seen) => l.entry(key(seen)).facts), facts, `${at}: a row`);
            assert.deepEqual(routes.map((seen) => routeFacts(describeRoute(store.index(), seen))), facts, `${at}: a route's line`);
            assert.deepEqual(routes.map((seen) => describeRoute(store.index(), seen).facts), facts, `${at}: route summary`);
            const off = buildModelIndex({ catalog, connections: apiConnections(settings).map((entry) => ({ ...entry, enabled: false })) });
            assert.deepEqual(routes.map((seen) => routeFacts(describeRoute(off, seen))),
                KEYS.map(([, , label, pay]) => `${named(label)} (off) · ${pay}`), `${at}: plan and availability`);
            // The closed capsule and Details read `sourceLabel` alone (composer_model.js, card_model.js): it carries
            // what pays by itself, unlike the facts line above, which says it beside a bare name of its own.
            assert.deepEqual(routes.map((seen) => describeRoute(store.index(), seen).sourceLabel), facts,
                `${at}: sourceLabel alone, for the closed capsule and Details`);
            if (!catalog.items) continue;  // a catalog that lists nothing leads no source
            l.press('sources');
            assert.deepEqual(KEYS.map(([name]) => [l.entry(`source:${source(name)}`).name, l.entry(`source:${source(name)}`).facts]),
                KEYS.map(([, , label, pay]) => [named(label), `1 model · ${pay}`]), `${at}: a source`);
            // A model the catalog does not list, typed in a key's source: its row names the source, then what pays, and is a pick.
            for (const [name, , label, pay] of KEYS) {
                const typing = mountList({ store, main: routes[0], mainRow: false, follows: false });
                typing.press('sources');
                typing.press(`source:${source(name)}`);
                typing.type('unlisted-model');
                const typed = route(`${source(name)}::unlisted-model`);
                assert.equal(typing.entry(`typed:${key(typed)}`).facts, `${named(label)} · ${pay}`, `${at}: typed in ${name}`);
                typing.press(`typed:${key(typed)}`);
                assert.deepEqual(typing.said.routes, [typed], `${at}: a pick of it`);
            }
        }
    }
});

test('a catalog price is said only where the row\'s context pays the catalog\'s Standard price', () => {
    const OPUS = item('anthropic/claude-opus-5.5', 'openrouter', { price: { input: 4, output: 20 } });
    const GPT = item('openai/gpt-6', 'openrouter', { price: { input: 1.25, output: 10 } });
    const store = storeOf({ catalog: { items: [OPUS, GPT, item('z-ai/glm-5.3', 'openrouter')] } });
    const opus = route(OPUS.value);
    const facts = (tierOf) => {
        const asked = [];
        const l = mountList({ store, main: opus, mainRow: false, follows: false,
            tierOf: (seen, options) => { asked.push([seen.model, options]); return tierOf(seen, options); } });
        return { facts: Object.fromEntries(l.rows().map((entry) => [entry.key, entry.facts])), asked };
    };
    const standard = facts(() => 'standard');
    assert.deepEqual(standard.facts, { [`route|${OPUS.value}`]: 'OpenRouter · $4 in / $20 out', 'route|openai/gpt-6': 'OpenRouter · $1.25 in / $10 out',
        'route|z-ai/glm-5.3': 'OpenRouter · paid by key' });
    // A row asks for the tier a pick of it would run on; the row current now, for the tier its scope's work runs on.
    assert.deepEqual(standard.asked.find(([model]) => model === GPT.value), [GPT.value, { current: false }]);
    assert.deepEqual(standard.asked.find(([model]) => model === OPUS.value), [OPUS.value, { current: true }]);
    for (const tier of ['fast', 'economy', 'ultrafast']) {
        assert.deepEqual(Object.values(facts(() => tier).facts), Array(3).fill('OpenRouter · paid by key'), `${tier} names no catalog price`);
    }
    assert.equal(facts(() => '').facts[`route|${OPUS.value}`], 'OpenRouter · Catalog rate · $4 in / $20 out');
    // A work's list keeps Main's row, which asks the tier of what follows Main and says that it follows.
    const followed = [];
    const work = mountList({ store, main: opus, mainRow: 'follow', tierOf: (seen, options) => { followed.push([seen.model, options]); return 'standard'; } });
    assert.deepEqual([work.entry('main').facts, followed[0]], ['Follows Main · claude-opus-5.5', [OPUS.value, { main: true }]]);
    assert.deepEqual(followed.find(([model, options]) => model === OPUS.value && !options.main), [OPUS.value, { current: false }],
        'while the scope follows Main, the row of its model is a pick of that model, not the choice current now');
    assert.equal(routeFacts(describeRoute(store.index(), opus)), 'OpenRouter · $4 in / $20 out');
});

test('typed words search every source; what was typed can be used as it is, through the one source or the chosen one', () => {
    const l = mountList({ store: storeOf({ catalog: SOURCES }), main: ASTRA });
    l.type('kimi');
    assert.deepEqual(l.outline(), [`${key(KIMI)} -pin`, 'typed:route|kimi'], 'Main, the pins and the sources wait for an empty field');
    assert.deepEqual(l.entry('typed:route|kimi'), { key: 'typed:route|kimi', kind: 'typed', selected: false,
        name: 'Use “kimi” as typed', tags: [], facts: 'OpenRouter', pin: null }, 'a bare id is OpenRouter\'s');
    assert.deepEqual([l.active(), l.named()], [[key(KIMI), '0'], 'models-r0c0'], 'typing marks the first match');
    l.key('Enter');
    assert.deepEqual(l.said.routes, [KIMI]);
    l.type('vendor/brand-new');
    assert.deepEqual(l.outline(), ['typed:route|vendor/brand-new']);
    l.key('Enter');
    assert.deepEqual(l.said.routes.at(-1), route('vendor/brand-new'));
    // Escape clears what was typed first, then leaves.
    l.key('Escape');
    assert.deepEqual([l.input.value, l.outline(), l.said.leaves], ['', ['main *', 'sources'], []]);
    // Through a chosen source the typed id is that source's.
    l.press('sources');
    l.press('source:subscription:codex');
    l.type('gpt-9');
    assert.deepEqual(l.outline(), ['source:', 'typed:route|claudexor::codex=gpt-9']);
    assert.equal(l.entry('typed:route|claudexor::codex=gpt-9').facts, 'Codex');
    // One source needs no source step; without OpenRouter a bare id names no source, and the list says how to go on.
    const one = mountList({ store: storeOf({ catalog: { model_sources: SOURCES.model_sources, items: SOURCES.items.slice(0, 2) } }), main: ASTRA });
    one.type('gpt-9');
    assert.deepEqual(one.outline(), ['typed:route|claudexor::codex=gpt-9']);
    const keyless = mountList({ store: storeOf({ catalog: { model_sources: SOURCES.model_sources, items: [codex('gpt-6-astra'), item('gpt-6')] } }), main: ASTRA });
    keyless.type('nothing-like-it');
    assert.deepEqual(keyless.outline(), ['note: No model matches. Choose a source to use a model as typed.']);
    keyless.key('Enter');
    assert.deepEqual(keyless.said.routes, [], 'Enter with nothing to take takes nothing');
});

test('typed in a chosen source, Enter takes its first model, never the way back to all sources', () => {
    const l = mountList({ store: storeOf({ catalog: SOURCES }), main: ASTRA });
    l.press('sources');
    l.press('source:subscription:codex');
    l.type('gpt');
    l.key('Enter');
    assert.deepEqual([l.said.routes, l.input.value], [[ASTRA], 'gpt']);
});

test('nothing but Main to lead says so and offers the way to Settings; a read in flight and a failed one say so too', () => {
    const empty = { model_sources: SOURCES.model_sources, items: [] };
    const l = mountList({ store: storeOf({ catalog: empty }), main: ASTRA });
    assert.deepEqual(l.outline(), ['main *', 'note: Only Main\'s model can lead work here.', 'accounts']);
    assert.deepEqual(l.entry('accounts'), { key: 'accounts', kind: 'door', selected: false,
        name: 'Add a subscription or a key in Settings › Accounts and keys', tags: [], facts: '', pin: null });
    l.press('accounts');
    assert.deepEqual([l.said.settings, l.said.routes], [1, []]);
    assert.deepEqual(mountList({ store: storeOf({ catalog: {}, status: { read: false, reading: true } }), main: ASTRA }).outline(),
        ['main *', 'note: Reading models…']);
    assert.deepEqual(mountList({ store: storeOf({ catalog: {}, status: { read: true, failed: true } }), main: ASTRA }).outline(),
        ['main *', 'note: The model catalog could not be read.', 'accounts']);
    // Searching keeps what was listed and says what could not be read.
    const failed = mountList({ store: storeOf({ catalog: SOURCES, status: { read: true, failed: true } }), main: ASTRA });
    failed.type('kimi');
    assert.equal(failed.outline().at(-1), 'note: The model catalog could not be read; earlier suggestions are kept.');
    const gap = mountList({ store: storeOf({ catalog: { ...SOURCES, errors: [{ provider_id: 'anthropic', error: 'HTTP 401' }] } }), main: ASTRA });
    gap.type('kimi');
    assert.equal(gap.outline().at(-1), 'note: Could not read every list: Anthropic.');
    const engine = mountList({ store: storeOf({ catalog: { ...SOURCES,
        errors: [{ provider_id: 'claudexor', error: 'Subscription catalogs did not answer in time.' }] } }), main: ASTRA });
    assert.equal(engine.outline().at(-1), 'note: Subscription catalogs did not answer in time.');
    engine.type('kimi');
    assert.equal(engine.outline().at(-1), 'note: Subscription catalogs did not answer in time.');
});

test('every count agrees with its noun: one model, several models, and how many more', () => {
    const many = Array.from({ length: 70 }, (_, i) => item(`vendor/model-${String(i).padStart(2, '0')}`, 'openrouter'));
    const l = mountList({ store: storeOf({ catalog: { model_sources: SOURCES.model_sources, items: [codex('gpt-6-astra'), ...many, item('gpt-6')] } }), main: ASTRA });
    l.press('sources');
    assert.deepEqual(l.rows().slice(2).map((entry) => entry.facts), ['1 model · subscription', '70 models · paid by key', '1 model · paid by key']);
    l.press('source:openrouter');
    assert.equal(l.rows().length, 61, 'the way back and sixty models');
    assert.equal(l.outline().at(-1), '§ 10 more · keep typing', 'the rest is a number with no noun to disagree with');
});

test('a repaint that changes nothing writes nothing; one that does keeps the rows\' scroll and names a cell that is there', () => {
    const l = mountList({ recents: [RECENT] });
    l.key('ArrowDown');
    l.key('ArrowDown');
    const node = l.row(key(RECENT));
    const paints = l.said.paints;
    l.list.paint();
    assert.ok(l.row(key(RECENT)) === node, 'the same row nodes');
    assert.deepEqual([l.active(), l.said.paints], [[key(RECENT), '0'], paints + 1], 'every repaint is said to the sheet');
    const group = l.grid.querySelector('.chat-model-rows');
    group.scrollTop = 120;
    l.store.pinned.push(OTHER);  // a pin made in another window arrives
    l.list.paint();
    assert.ok(l.grid.querySelector('.chat-model-rows') !== group, 'written again');
    assert.equal(l.grid.querySelector('.chat-model-rows').scrollTop, 120, 'where it was scrolled');
    assert.equal(l.entry(key(OTHER)).pin, true);
    const named = l.doc.getElementById(l.named());
    assert.ok(named && l.grid.querySelector('.chat-model-rows').contains(named), 'the field never names a cell that was written over');
    assert.equal(named.closest('.chat-model-row').dataset.active, 'true');
});

test('the active row is its model\'s: another window\'s pin keeps Enter on it, and a model that left the list leaves none', () => {
    const l = mountList({ recents: [RECENT] });
    l.key('ArrowDown');
    l.key('ArrowDown');
    assert.deepEqual(l.active(), [key(RECENT), '0']);
    l.store.pinned.push(OTHER);  // another window pins a model: a Pinned section now stands above the recent row
    l.list.paint();
    assert.deepEqual(l.active(), [key(RECENT), '0'], 'the same model, though its place moved down');
    assert.ok(l.doc.getElementById(l.named()).closest('.chat-model-row') === l.row(key(RECENT)));
    l.key('Enter');
    assert.deepEqual(l.said.routes, [RECENT], 'Enter takes the model the keys chose, never what took its place');
    // The active model leaves the list (unpinned in another window, listed by no source): nothing stays active.
    const p = mountList({ store: storeOf({ pins: [PINNED, GONE] }) });
    for (let i = 0; i < 3; i += 1) p.key('ArrowDown');
    assert.deepEqual(p.active(), [key(GONE), '0']);
    p.store.pinned.splice(1, 1);
    p.list.paint();
    assert.deepEqual([p.active(), p.input.hasAttribute('aria-activedescendant')], [null, false]);
    p.key('Enter');
    assert.deepEqual(p.said.routes, [], 'Enter takes nothing rather than the next row');
    p.key('ArrowDown');
    assert.deepEqual(p.active(), ['main', '0'], 'the keys start again from the top');
});

test('typed words leave the arrows to the caret until Up or Down chooses a row; a repaint never scrolls the list back', () => {
    const l = mountList({ store: storeOf({ catalog: SOURCES }), main: ASTRA });
    l.type('kimi');
    assert.deepEqual(l.active(), [key(KIMI), '0'], 'typing marks the first match');
    const moves = [l.key('ArrowRight'), l.key('ArrowLeft'), l.key('ArrowRight')].map((event) => event.defaultPrevented);
    assert.deepEqual([moves, l.active()], [[undefined, undefined, undefined], [key(KIMI), '0']], 'the caret moves to mend the id');
    l.key('Enter');
    assert.deepEqual([l.said.routes, l.said.pins], [[KIMI], []], 'Enter after the arrows picks the model, never its Pin');
    // Down and Up choose the row: now Right reaches its Pin.
    l.key('ArrowDown');
    l.key('ArrowUp');
    assert.equal(l.key('ArrowRight').defaultPrevented, true);
    assert.deepEqual(l.active(), [key(KIMI), '1']);
    l.type('kimi-k');  // typing again gives the arrows back to the caret
    assert.equal(l.key('ArrowRight').defaultPrevented, undefined);
    // Only a change of row or cell scrolls: a state read's repaint leaves a scrolled list where it is.
    const scrolled = [];
    for (const node of l.grid.querySelectorAll('.chat-model-row')) node.scrollIntoView = () => scrolled.push(node.dataset.row);
    l.list.paint();
    l.list.paint();
    assert.deepEqual(scrolled, [], 'the same row and cell: no scroll');
    l.key('ArrowDown');
    assert.equal(scrolled.length, 1, 'a key that moves the row scrolls it into view');
});

test('destroy takes the list\'s listeners off the field and the grid', () => {
    const l = mountList();
    assert.deepEqual([l.input.listenerCount(), l.grid.listenerCount()], [2, 2]);
    l.list.destroy();
    assert.deepEqual([l.input.listenerCount(), l.grid.listenerCount()], [0, 0]);
    l.type('model');
    assert.deepEqual(l.outline().slice(0, 1), ['main *'], 'a destroyed list answers nothing');
});

test('a connected computer\'s source leads a work in the sheet: its models, its brand and the server glyph, and no other row wears it', async () => {
    const { createModelCatalogStore } = await import('../modules/model_catalog_store.js');
    const remote = [{ name: 'vps', label: 'build-box', state: 'connected', sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex',
        models: [{ id: 'gpt-6-remote', label: 'gpt-6-remote', value: 'claudexor@vps::codex=gpt-6-remote' }] }] },
        { name: 'lab', label: 'Lab box', state: 'offline' }];
    let remoteReads = 0;
    const catalogStore = createModelCatalogStore({ readCatalog: async () => SOURCES, readPreferences: async () => ({}),
        readRemote: async () => { remoteReads += 1; return remote; } });
    await catalogStore.read();
    await catalogStore.read();  // fresh: neither read again
    assert.equal(remoteReads, 1, 'one read of the computers per sheet opening while fresh');
    const index = catalogStore.index();
    const source = index.source('remote:vps:codex');
    assert.deepEqual([source?.label, source?.computer, source?.computerLabel, source?.count], ['Codex', 'vps', 'build-box', 1]);
    assert.ok(!index.sources.some((entry) => entry.id.startsWith('remote:lab:')), 'a computer not connected lists nothing');
    const store = { index: () => index, status: () => ({ read: true }), pins: () => [], isPinned: () => false };
    const l = mountList({ store, main: ASTRA, current: ASTRA });
    // One row's markup as the grid drew it (the double's nodes keep no innerHTML of their own).
    const rowHtml = (rowKey) => {
        const html = l.grid.innerHTML;
        const at = html.indexOf(`data-row="${rowKey}"`);
        if (at < 0) return '';
        const next = html.indexOf('role="row"', at);
        return html.slice(at, next < 0 ? html.length : next);
    };
    l.press('sources');
    assert.ok(l.entry('source:remote:vps:codex'), 'the computer\'s source is one of the sources');
    assert.match(rowHtml('source:remote:vps:codex'), /data-computer="vps"[\s\S]*build-box/);
    // The server glyph is a computer's only: no key or subscription source of this computer wears it.
    for (const id of ['subscription:codex', 'openrouter', 'openai']) {
        assert.ok(rowHtml(`source:${id}`), id);
        assert.doesNotMatch(rowHtml(`source:${id}`), /data-computer=/, id);
    }
    l.press('source:remote:vps:codex');
    const remoteRow = rowHtml(key(route('claudexor@vps::codex=gpt-6-remote')));
    assert.ok(remoteRow, 'its model is listed under it');
    assert.match(remoteRow, /data-computer="vps"/);
    assert.match(remoteRow, /<svg class="model-source-mark"/, 'with Codex\'s mark from that computer\'s descriptor');
    l.list.destroy();
    // Main on that computer: its row tells where Main is set and names the computer, as every row of its route does.
    const followed = mountList({ store, main: route('claudexor@vps::codex=gpt-6-remote'), current: ASTRA,
        mainFacts: () => 'Follows Settings › Models · gpt-6-remote' });
    const html = followed.grid.innerHTML;
    const main = html.slice(html.indexOf('data-row="main"'), html.indexOf('role="row"', html.indexOf('data-row="main"')));
    assert.match(main, /Follows Settings › Models · gpt-6-remote · <span class="computer-mark" data-computer="vps">[\s\S]*build-box/);
});

test('a catalog read\'s own error stands in the list as written; the list\'s own notes are asked for', () => {
    const view = mountList({ store: storeOf({ catalog: { ...ONE_SOURCE, errors: [{ provider_id: 'extra_ca_bundle', error: 'Cannot read /Users/quill/ca.pem' }] } }) });
    const { page, asked } = overlaid(() => view.grid.innerHTML);
    assert.deepEqual(page.querySelectorAll('.chat-model-note').map((note) => note.textContent), ['Cannot read /Users/quill/ca.pem']);
    view.type('nothing like it');
    const typed = overlaid(() => mountList({ store: storeOf({ catalog: SOURCES }), main: ASTRA }).grid.innerHTML);
    assert.deepEqual([...asked, ...typed.asked].filter((key) => /quill/i.test(key)), []);
});
