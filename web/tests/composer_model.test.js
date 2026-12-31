// The Model capsule (composer_model.js; DESIGN "Composer owner controls"): the first capsule of the row. A room's
// capsule, the Main chat's included, holds the model its next work starts on; while it follows Main it says so; closed
// it shows the room's choice, never a running work's model, and its processing tier when that is not Standard. A
// press, never hover, opens the Model sheet (model_sheet.js) over the page: Main's row in a room (never in the Main
// chat), the pinned and recent models, all sources, and the tier strip at its foot. A pick saves at once for its room
// and never writes Main; one that leaves the room on another model arms this window's next message as new work; a
// tier saves at once, leaves the sheet open and arms nothing; a Pin chooses nothing. The list's own grammar is
// model_list.test.js; engines, geometry and the sheet's place are the browser lane's.
import assert from 'node:assert/strict';
import test from 'node:test';
import { GENERIC_HARNESS_MARK, HARNESS_MARKS } from '../modules/harness_presentation.js';
import { CHAT_NOT_READ, ROOM_SERVER_NOTE, ROOM_SERVER_OWN_NOTE, SERVER_OLDER, sameChoice } from '../modules/composer_model.js';
import { applyPayload, pendingMisses, setMissTransport, tx } from '../modules/i18n.js';
import { createModelCatalogStore } from '../modules/model_catalog_store.js';
import { routingOf, takeAsked } from '../modules/model_routing.js';
import { closeModelSheet, openModelSheet } from '../modules/model_sheet.js';
import { CHAT_ULTRAFAST_FOLLOWS, CHAT_ULTRAFAST_PROFILE_SCOPE, CHAT_ULTRAFAST_SCOPE, confirmChatUltrafast } from '../modules/processing_choice.js';
import { ElementStub } from './chat_dom_fixture.js';
import { modelSheetOutline, modelSheetRows, mountPair, sleep, stubDocument } from './composer_controls_fixture.js';
import { shellStack } from './helpers/shell_stack.js';

const ASTRA = 'claudexor::codex=gpt-6-astra';
const SOL = 'claudexor::codex=gpt-6.1-sol';
const GLM = 'z-ai/glm-5.3';
const KIMI = 'moonshotai/kimi-k3';
const route = (model, local = false) => ({ model, use_local: local });
const codex = (model, extra = {}) => ({ provider_id: 'claudexor', provider: 'Codex', source_id: 'codex', id: model, name: model,
    value: `claudexor::codex=${model}`, credential_profile_id: 'home', availability: 'available', ...extra });
const openrouter = (id) => ({ provider_id: 'openrouter', provider: 'OpenRouter', id, name: id, value: id });
const CATALOG = {
    model_sources: [{ id: 'codex', label: 'Codex', credentialHarness: 'codex' }],
    items: [codex('gpt-6-astra', { max_context_window: 872000 }), codex('gpt-6.1-sol'),
        codex('gpt-5-old', { availability: 'unavailable' }), openrouter(GLM), openrouter(KIMI), openrouter('x-ai/grok-4.7')],
};
const STANDARD = { main: '', default: 'standard' };
// An API connection's opaque revision (`_meta.connections[].revision`, its picker id first).
const OR_SOURCE = 'openrouter#r1';
// The token the fixture's writer answers a saved choice with (composer_controls_fixture.js), as the host's own does.
const tokenOf = (projectId, model) => `token:${projectId}:${model}`;
// What a sheet says above the rows a pick is made from (the fixture's outline form): a room's always, under Main's row;
// the Main chat's while it follows Main, after where that model is set.
const OWN_ROUTE = 'New tasks here take the model you pick, on Auto across its source’s accounts and with its own context window; running tasks keep theirs.';
const LEAD = 'lead: A room’s own model runs new tasks on Auto across its source’s accounts and with its own context window, which can be smaller than Main’s; running tasks keep theirs.';
const FOLLOWS = `lead: This model is set in Settings › Models. ${OWN_ROUTE}`;
// The window's catalog store with its reads counted; its pins are written as the server keeps them (`savePins` answers
// instead when given).
const storeOf = ({ catalog = CATALOG, recents = [], pins = [], connections = [{ id: 'openrouter', configured: true, revision: OR_SOURCE }], main = ASTRA, settings = {}, savePins = null, processing = null } = {}) => {
    // `processing`: a key model's own endpoints by its routed value (none read: the read fails, as offline).
    const reads = { catalog: 0, recents: 0, settings: 0, processing: [] };
    const answer = { recents, pins };
    const pinWrites = [];
    const store = createModelCatalogStore({
        readCatalog: async () => { reads.catalog += 1; if (catalog instanceof Error) throw catalog; return typeof catalog === 'function' ? catalog() : catalog; },
        readPreferences: async () => { reads.recents += 1; return answer.recents === undefined ? {} : { model_recents: answer.recents, model_pins: answer.pins }; },
        readSettings: async () => {
            reads.settings += 1;
            if (settings instanceof Error) throw settings;
            const doc = { OUROBOROS_MODEL: main, USE_LOCAL_MAIN: false, OUROBOROS_MODEL_ACCOUNTS: {}, OUROBOROS_MODEL_PROCESSING_PREFERENCES: {},
                _meta: { connections, tokens: { OUROBOROS_MODEL_LIGHT: 'unrelated' } } };
            return typeof settings === 'function' ? settings(doc) : { ...doc, ...settings };
        },
        readProcessing: async (value) => { reads.processing.push(value); if (!processing) throw new Error('not read'); return processing(value); },
        savePreferences: async (body) => {
            pinWrites.push(body);
            if (savePins) return savePins(body);
            const { pin = [], unpin = [] } = body.model_pins;
            answer.pins = [...answer.pins.filter((seen) => !unpin.some((gone) => gone.model === seen.model)), ...pin];
            return { model_pins: answer.pins };
        },
    });
    return { store, reads, settings, answer, pinWrites };
};
const flush = async () => { for (let i = 0; i < 4; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const COGNITION = { context_mode: 'max', subagents_mode: 'auto', effort_range: { min: 'low', recommended: 'high', max: 'max' } };
const MAIN_CHAT = { scope: 'main_chat' };  // how a save names the Main chat (a room is named by its project_id)

/* A room's composer row (or the Main chat's, `projectId: ''`) with its Model capsule, fed one state body: Main's route,
   the tiers (`processing_tiers`), and the room's own model (`choice`) and tier (`tier`): a Project's on its row, the
   Main chat's as `main_chat`. `asked` holds the Ultrafast questions put (`confirmed.value` answers them), `armings`
   counts the capsule's words that what the next message is sent as may have changed. */
function room({ projectId = 'p7', chatId = 7, choice = { kind: 'main' }, tier = '', main = ASTRA, tiers = STANDARD, model = {},
    storeOptions, ...rest } = {}) {
    const kept = storeOf({ main, settings: { OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: tiers?.main || '' },
        OUROBOROS_PROCESSING_PREFERENCE: tiers?.default || '' }, ...storeOptions });
    const asked = [];
    const confirmed = { value: true };
    const armings = { count: 0 };
    const m = mountPair({ projectId, chatId, subagents: true, ...rest, model: { store: kept.store,
        askTier: async (request) => { asked.push(request); return confirmed.value; },
        onNewWork: () => { armings.count += 1; }, ...model } });
    const state = (extra = {}) => ({ ...(projectId ? {} : COGNITION), main_route: route(main), ...(tiers ? { processing_tiers: tiers } : {}),
        ...(projectId ? {} : { main_chat: { model_choice: choice, processing_choice: tier } }),
        projects: projectId ? [{ id: projectId, chat_id: chatId, cognition: COGNITION, model_choice: choice, processing_choice: tier }] : [], ...extra });
    m.controls.syncState(state());
    const el = m.modelEl;
    const part = (name) => el.querySelector(`.chat-capsule-${name}`);
    const sheet = () => m.doc.body.children.find((node) => node.classList.contains('model-sheet')) || null;
    const list = () => sheet()?.querySelector('.model-sheet-list') || null;
    const input = () => sheet()?.querySelector('.chat-model-query') || null;
    const rowNode = (key) => list().querySelectorAll('.chat-model-row').find((node) => node.dataset.row === key);
    const pinNode = (key) => list().querySelectorAll('.chat-model-pin').find((node) => node.dataset.pin === key);
    // A press on a row's first cell, and one on its Pin (the list asks the press's target what it is in).
    const take = (key) => m.fire(list(), 'click', { target: { closest: (selector) => (selector === '.chat-model-row' ? rowNode(key) : null) } });
    const pin = (key) => m.fire(list(), 'click', { stopPropagation() {}, target: { closest: (selector) => (selector === '.chat-model-row' ? rowNode(key)
        : selector === '.chat-model-pin' ? pinNode(key) : null) } });
    const strip = () => sheet()?.querySelector('.model-tier') || null;
    const segs = () => strip().querySelectorAll('.model-tier-seg');
    const tierNode = (which) => (which === '' ? strip().querySelector('.model-tier-default') : segs().find((seg) => seg.dataset.tier === which));
    const chooseTier = (which) => m.fire(strip(), 'click', { target: { closest: (selector) => (selector === '[data-tier]' ? tierNode(which) : null) } });
    // The strip as it is painted: the chosen tier, the one the scope takes without a choice (its ring), whether a save
    // holds it, whether Default stands beside it, and what it applies to.
    const tierView = () => ({
        checked: segs().filter((seg) => seg.getAttribute('aria-checked') === 'true').map((seg) => seg.dataset.tier),
        ring: segs().filter((seg) => seg.dataset.resolved === 'true').map((seg) => seg.dataset.tier),
        busy: segs().every((seg) => seg.getAttribute('aria-disabled') === 'true'),
        reset: !strip().querySelector('.model-tier-default').hidden,
        scope: strip().querySelector('.model-tier-scope').textContent,
    });
    const type = (text) => { input().value = text; return m.fire(input(), 'input', {}); };
    const key = (name) => {
        const event = { key: name, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, stopPropagation() {} };
        return m.fire(input(), 'keydown', event).then(() => event);
    };
    const posted = (url) => () => m.posts.filter(([to]) => to === url).map(([, body]) => body);
    return { ...m, ...kept, el, state, asked, confirmed, armings, sheet, list, input, take, pin, strip, chooseTier, tierView, type, key,
        newWork: m.controls.model.newWork,
        modelPosts: posted('/api/owner/chat-model'), tierPosts: posted('/api/owner/chat-processing'),
        name: () => part('name').textContent, value: () => part('value').textContent,
        tierWord: () => (part('tier').hidden ? '' : part('tier').textContent),
        rows: () => modelSheetRows(list().innerHTML), outline: () => modelSheetOutline(list().innerHTML),
        open: async () => { if (!sheet()) await m.press(m.modelHead); await flush(); } };
}

test('a room that follows Main says so: the name word is Main, the value Main\'s model; its own model names its source', () => {
    const r = room();
    assert.deepEqual([r.name(), r.value(), r.el.dataset.known, r.el.dataset.own], ['Main', 'gpt-6-astra', 'true', 'false']);
    assert.match(r.modelHead.getAttribute('aria-label'), /^Model for new work here: gpt-6-astra, Codex\. Set in Settings › Models\.$/);
    // Main moves: a follower reads it live.
    r.controls.syncState(r.state({ main_route: route(GLM) }));
    assert.deepEqual([r.name(), r.value()], ['Main', 'glm-5.3']);
    // The room's own model: its source names it, and only the mark is lit.
    r.controls.syncState({ main_route: route(ASTRA), projects: [{ id: 'p7', cognition: COGNITION, model_choice: { kind: 'model', model: GLM, use_local: false } }] });
    assert.deepEqual([r.name(), r.value(), r.el.dataset.own], ['OpenRouter', 'glm-5.3', 'true']);
    assert.match(r.modelHead.getAttribute('aria-label'), /^Model for new work here: glm-5\.3, OpenRouter\.$/);
    r.controls.destroy();
});

test('a source wears its program\'s mark before the catalog, and the capsule repaints it when the record names none', async () => {
    const unbound = { ...CATALOG, model_sources: [{ id: 'codex', label: 'Codex', credentialHarness: '' }] };
    const r = room({ storeOptions: { catalog: unbound } });
    const glyph = () => r.el.querySelector('.chat-capsule-glyph').innerHTML;
    // Not read yet (or timed out): the engine's own declaration names Codex, so its mark stands at once, never a letter.
    assert.ok(glyph().includes(HARNESS_MARKS.codex.path), 'Codex before any read');
    await r.store.read();  // a record that binds the source to no program
    await flush();
    // The same words (Codex) now stand beside the generic mark: the mark is what changed.
    assert.ok(glyph().includes(GENERIC_HARNESS_MARK.path), 'the record wins: the generic mark');
    r.controls.destroy();
});

test('it is the first capsule of the row and one of its family: a press opens it, hover never does, and one is open at a time', async () => {
    const r = room({ hover: true });
    assert.equal(r.row.children[0], r.el);
    const capsule = r.controls.model.capsule;
    assert.ok(r.el.classList.contains('chat-capsule') && capsule.kind === 'model' && capsule.hoverCapable === false);
    assert.deepEqual(capsule.peers.map((peer) => peer.kind), ['subagents', 'context', 'effort']);
    await r.fire(r.el, 'pointerenter', { pointerType: 'mouse' });
    await r.fire(r.modelHead, 'pointerenter', { pointerType: 'mouse' });
    await sleep(220);
    assert.deepEqual([r.sheet(), capsule.isOpen()], [null, false], 'a mouse resting on it opens nothing');
    await r.open();
    assert.ok(r.sheet() && capsule.isOpen());
    await r.press(r.contextHead);
    assert.deepEqual([r.contextEl.dataset.open, r.sheet(), r.modelHead.getAttribute('aria-expanded'), r.el.dataset.sheetOpen],
        ['true', null, 'false', undefined], 'another capsule opening closes the sheet at once');
    await r.open();
    assert.deepEqual([r.contextEl.dataset.open, Boolean(r.sheet())], ['false', true], 'and the sheet opening closes the others');
    capsule.snapClosed();
    assert.equal(r.sheet(), null, 'the row closes it like any of its capsules');
    capsule.setOpen(true);
    assert.ok(r.sheet());
    capsule.setOpen(false);
    assert.equal(r.sheet(), null);
    r.controls.destroy();
});

test('before Main\'s model is read nothing is named, and a room never borrows another room\'s choice', async () => {
    const kept = storeOf();
    const m = mountPair({ projectId: 'p7', chatId: 7, model: { store: kept.store } });
    const value = () => m.modelEl.querySelector('.chat-capsule-value').textContent;
    assert.deepEqual([value(), m.modelEl.dataset.known], ['—', 'false']);
    assert.equal(m.modelHead.getAttribute('aria-label'), 'Model for new work: not read yet');
    m.controls.syncState({ main_route: route(ASTRA), projects: [{ id: 'other', model_choice: { kind: 'model', model: GLM, use_local: false } }] });
    assert.equal(value(), 'gpt-6-astra', 'another room\'s model is never this room\'s');
    // A body without the contract's fields (a server that does not publish them yet) keeps what was read.
    m.controls.syncState({ projects: [] });
    assert.equal(value(), 'gpt-6-astra');
    m.controls.syncState({ main_route: route(ASTRA), main_chat: { model_choice: { kind: 'main' }, processing_target: 'main' }, projects: [] });
    assert.equal(await m.controls.model.chooseTier('fast'), false, 'the unlisted Project has no confirmed target yet');
    assert.deepEqual(m.posts, []);
    m.controls.destroy();
});

test('the recipient named for an original is the shown choice\'s own, by the host\'s word for it, never the one Main has under that name', async () => {
    // Main runs the same model name for another recipient: the word typed `main` and the name's bare one are Main's.
    const own = { kind: 'model', ...route(ASTRA) };
    const words = { [`${ASTRA}|0|main`]: 'w-main', [`${ASTRA}|0`]: 'w-main' };
    const r = room({ choice: own });
    const shown = () => r.controls.model.shownRoute();
    const read = (projects, more) => r.controls.syncState(r.state({ projects, media_recipients: { ...words, ...more } }));
    const row = { id: 'p7', chat_id: 7, cognition: COGNITION, model_choice: own };
    read([]);  // the sidebar's rooms, this one not among them
    assert.deepEqual(shown(), { ...route(ASTRA), witness: '' }, 'no word of its own yet: none is borrowed');
    r.controls.syncState({ projects: [row], media_recipients: { [`${ASTRA}|0|model`]: 'w-read' } });  // the room's own read
    read([]);
    assert.equal(shown().witness, 'w-read', 'it stands while the state body does not list the room');
    read([row], { [`${ASTRA}|0|model`]: 'w-listed' });
    assert.equal(shown().witness, 'w-listed', 'a state body that lists the room answers for it');
    r.modelAnswer.value = { ok: true, project_id: 'p7', model_choice: { kind: 'model', ...route(GLM) }, choice_token: tokenOf('p7', GLM),
        media_recipients: { [`${GLM}|0|model`]: 'w-saved' } };
    r.controls.model.pick(route(GLM));
    await r.controls.pendingSave();
    assert.deepEqual(shown(), { ...route(GLM), witness: 'w-saved' }, 'a save names the recipient of the model it saved, before any read');
    r.modelAnswer.value = null;
    r.controls.model.pick(null);
    await r.controls.pendingSave();
    assert.deepEqual(shown(), { ...route(ASTRA), witness: 'w-main' }, 'following Main, Main\'s own');
    // An older host types no word: its one word is the name's.
    const older = room({ choice: own });
    older.controls.syncState(older.state({ media_recipients: { [`${ASTRA}|0`]: 'w-bare' } }));
    assert.equal(older.controls.model.shownRoute().witness, 'w-bare');
    for (const made of [r, older]) made.controls.destroy();
});

test('closed it always shows the room\'s choice, never a running work\'s model', () => {
    const works = [
        { work_id: 'w1', room: 7, live: true, lead: { model: GLM, use_local: false, basis: 'owner' } },
        { work_id: 'w2', room: 7, live: true, lead: { model: ASTRA, use_local: false, basis: 'main' } },
        { work_id: 'w3', room: 7, live: false, lead: { model: KIMI, use_local: false, basis: 'room' } },
        { work_id: 'w4', room: 9, live: true, lead: { model: SOL, use_local: false, basis: 'room' } },
        { work_id: 'w5', room: 7, live: true, lead: { model: GLM, use_local: false, basis: 'fallback' } },
    ];
    const r = room();
    r.controls.syncState(r.state({ works }));
    assert.deepEqual([r.name(), r.value()], ['Main', 'gpt-6-astra'], 'the closed capsule does not change with the works');
    assert.equal(r.el.querySelector('.chat-model-differs'), null, 'and wears no mark for them');
    r.controls.destroy();
});

test('closed, the capsule names the tier its new work takes beside the model, only when that is not Standard', () => {
    const closed = (options) => {
        const r = room(options);
        const said = [r.tierWord(), r.el.dataset.tier];
        r.controls.destroy();
        return said;
    };
    assert.deepEqual(closed({ tiers: { main: 'fast', default: 'standard' } }), ['Fast', 'fast'], 'a follower takes Main\'s own tier');
    assert.deepEqual(closed({ tiers: { main: '', default: 'economy' } }), ['Flex', 'economy'], 'Main without one takes the default');
    assert.deepEqual(closed({ tiers: { main: 'ultrafast', default: 'standard' } }), ['Ultrafast', 'ultrafast']);
    assert.deepEqual(closed({ tiers: { main: 'fast', default: 'standard' }, choice: { kind: 'model', model: GLM, use_local: false } }),
        ['', 'standard'], 'a room on its own model takes the default tier, not Main\'s');
    assert.deepEqual(closed({ tiers: { main: 'fast', default: 'standard' }, tier: 'economy' }), ['Flex', 'economy'], 'the room\'s own tier first');
    assert.deepEqual(closed({ tiers: { main: 'fast', default: 'economy' }, tier: 'standard' }), ['', 'standard'],
        'an explicit Standard is a choice of its own, and is not named');
    assert.deepEqual(closed({ tiers: null }), ['', 'default'], 'no tiers read: nothing named');
    assert.deepEqual(closed({ projectId: '', chatId: 1, tiers: { main: '', default: 'fast' } }), ['Fast', 'fast'], 'the Main chat follows Main like a room');
    assert.deepEqual(closed({ projectId: '', chatId: 1, tiers: { main: 'standard', default: 'fast' } }), ['', 'standard']);
    assert.deepEqual(closed({ projectId: '', chatId: 1, tiers: { main: 'fast', default: 'standard' }, tier: 'economy' }), ['Flex', 'economy'],
        'and its own tier comes first, as a room\'s does');
    assert.deepEqual(closed({ projectId: '', chatId: 1, tiers: { main: 'fast', default: 'standard' }, choice: { kind: 'model', model: GLM, use_local: false } }),
        ['', 'standard'], 'on a model of its own it takes the default tier, not Main\'s');
    // Read live, and said to a screen reader with the model.
    const r = room({ tiers: { main: 'fast', default: 'standard' } });
    const sep = r.el.querySelector('.chat-capsule-tier-sep');
    assert.match(r.el.innerHTML, /class="chat-capsule-sep chat-capsule-tier-sep"[^>]*><\/span>/, 'no fixed inventory label');
    assert.deepEqual([sep.textContent, sep.hidden], ['·', false]);
    assert.equal(r.modelHead.getAttribute('aria-label'), 'Model for new work here: gpt-6-astra, Fast, Codex. Set in Settings › Models.');
    r.controls.syncState(r.state({ processing_tiers: STANDARD }));
    assert.deepEqual([r.tierWord(), r.el.querySelector('.chat-capsule-tier').hidden], ['', true]);
    assert.deepEqual([sep.textContent, sep.hidden], ['', true]);
    r.controls.syncState(r.state({ projects: [{ id: 'p7', cognition: COGNITION, model_choice: { kind: 'main' }, processing_choice: 'fast' }] }));
    assert.equal(r.tierWord(), 'Fast', 'the room\'s own tier from its project row');
    assert.deepEqual([sep.textContent, sep.hidden], ['·', false]);
    r.controls.destroy();
    const main = room({ projectId: '', chatId: 1, tiers: { main: 'economy', default: 'standard' } });
    assert.equal(main.modelHead.getAttribute('aria-label'), 'Model for new work here and in new rooms: gpt-6-astra, Flex, Codex. Set in Settings › Models.');
    main.controls.syncState(main.state({ main_chat: { model_choice: { kind: 'model', model: GLM, use_local: false }, processing_choice: '' } }));
    assert.equal(main.modelHead.getAttribute('aria-label'), 'Model for new work here and in new rooms: glm-5.3, OpenRouter.');
    assert.deepEqual([main.name(), main.value(), main.el.dataset.own], ['OpenRouter', 'glm-5.3', 'true']);
    main.controls.destroy();
});

test('a press opens the Model sheet over the page, by the composer row; a second press closes it', async () => {
    const r = room({ storeOptions: { recents: [route(GLM)] } });
    assert.equal(r.sheet(), null);
    await r.press(r.modelHead);
    await flush();
    const sheet = r.sheet();
    assert.deepEqual([sheet.className, sheet.getAttribute('role'), sheet.getAttribute('aria-label'), sheet.parentNode === r.doc.body],
        ['ui-popup model-sheet', 'dialog', 'Model for new work here', true], 'not in the composer\'s flow');
    // In order, each by the classes it must have: the field (the one search capsule) and its help, the list, and the
    // tier strip at its foot.
    const [recipient, ...fields] = sheet.children;
    const parts = [['chat-model-search', 'ui-search'], ['ui-field-help'], ['model-sheet-list'], ['model-tier']];
    assert.equal(recipient.hidden, true, 'the remote controls are hidden without a server engine here');
    assert.equal(fields.length, parts.length);
    parts.forEach((names, at) => names.forEach((name) => assert.ok(fields[at].classList.contains(name), `${at}: ${name}`)));
    assert.equal(r.input().getAttribute('aria-controls'), r.list().id);
    // The help invites, never refuses (owner decision 27.11.2026): the chooser's one sentence, under the field by a
    // stable id of the sheet's own that the field describes itself with.
    const help = fields[1];
    assert.equal(help.textContent, 'You can enter a model ID your source supports.');
    // The overlay's words (web/modules/i18n.js): nothing from the help up is marked for the overlay to leave alone, so
    // they follow the interface language while the sheet is open.
    const held = [];
    for (let node = help; node; node = node.parentElement) {
        for (const mark of ['i18nSkip', 'i18nAuthored', 'i18nFmt']) if (node.dataset && Object.hasOwn(node.dataset, mark)) held.push(mark);
    }
    assert.deepEqual(held, [], 'the help is the overlay\'s words');
    assert.match(help.id, /^model-sheet-\d+-help$/);
    assert.equal(r.input().getAttribute('aria-describedby'), help.id);
    assert.match(r.el.innerHTML, /^<button type="button" class="chat-capsule-head ui-hit-area chat-model-head" aria-expanded="false" aria-haspopup="dialog">/,
        'the head says it opens a dialog');
    assert.deepEqual([r.modelHead.getAttribute('aria-expanded'), r.el.dataset.sheetOpen, r.row.dataset.ownerSheet],
        ['true', 'true', 'true'], 'the row knows a capsule is worked (composer_fold.js)');
    assert.deepEqual(r.places.map(([placed, anchor]) => [placed === sheet, anchor === r.row]), [[true, true]], 'it stands by the row');
    assert.deepEqual([r.reads.catalog, r.reads.recents], [1, 1], 'opening reads the catalog and the recents once');
    assert.equal(r.el.querySelector('.chat-model-strip'), null, 'nothing opens inside the row');
    await r.press(r.modelHead);
    assert.deepEqual([r.sheet(), r.modelHead.getAttribute('aria-expanded'), r.el.dataset.sheetOpen, r.row.dataset.ownerSheet],
        [null, 'false', undefined, undefined]);
    await r.open();
    r.controls.destroy();
    assert.equal(r.sheet(), null, 'the sheet goes with its capsule');
});

test('a refused save keeps the saved value and says why; an answer for another room or without the choice is no save', async () => {
    const r = room({ storeOptions: { recents: [route(GLM)] } });
    // The answer is made as the press is: a refusal waits for no one. Send asks while the save is out.
    const pick = async (answer) => {
        await r.open();
        r.modelAnswer.value = answer();
        const pressed = r.take(`route|${GLM}`);
        const send = r.controls.model.pendingSave();
        await pressed;
        return send;
    };
    assert.equal(await pick(() => Promise.reject(new Error('Not a model route'))), false);
    assert.deepEqual([r.name(), r.value(), r.toasts.at(-1)], ['Main', 'gpt-6-astra', ['Not a model route', 'error']]);
    await pick(() => ({ ok: true, project_id: 'other', model_choice: { kind: 'model', model: GLM, use_local: false } }));
    assert.deepEqual([r.name(), r.toasts.at(-1)[0]], ['Main', 'The answer belongs to another room.']);
    await pick(() => ({ ok: true, project_id: 'p7' }));
    assert.deepEqual([r.name(), r.toasts.at(-1)[0]], ['Main', 'The server did not confirm the model.']);
    r.controls.destroy();
});

test('a Pin chooses nothing: it writes the pins alone, keeps the sheet open, and the pinned model stands under Pinned', async () => {
    const r = room({ storeOptions: { recents: [route(GLM)] } });
    await r.open();
    const recentReads = r.reads.recents;
    await r.pin(`route|${GLM}`);
    await flush();
    assert.deepEqual(r.pinWrites, [{ model_pins: { pin: [route(GLM)] } }], 'one addressed write of the pins');
    assert.deepEqual([r.modelPosts(), r.tierPosts(), r.reads.recents, r.store.recents()], [[], [], recentReads, [route(GLM)]],
        'no model is chosen, so no recent is written or read');
    assert.ok(r.sheet(), 'the sheet stays open');
    assert.deepEqual([r.name(), r.el.dataset.own], ['Main', 'false']);
    assert.deepEqual(r.outline(), ['main *', LEAD, '§ Pinned', `route|${GLM} +pin`, '§ Recent', `route|${ASTRA} -pin`, 'sources'],
        'a model listed once: under Pinned');
    await r.pin(`route|${GLM}`);
    await flush();
    assert.deepEqual(r.pinWrites.at(-1), { model_pins: { unpin: [route(GLM)] } });
    assert.deepEqual(r.outline(), ['main *', LEAD, '§ Recent', `route|${ASTRA} -pin`, `route|${GLM} -pin`, 'sources']);
    r.controls.destroy();
    // A refused pin is said; the list is read again as the server has it.
    const refused = room({ storeOptions: { recents: [route(GLM)], savePins: async () => { throw new Error('Preferences are read-only.'); } } });
    await refused.open();
    await refused.pin(`route|${GLM}`);
    await flush();
    assert.deepEqual([refused.toasts.at(-1), refused.store.pins(), Boolean(refused.sheet())], [['Preferences are read-only.', 'error'], [], true]);
    assert.equal(refused.outline()[2], '§ Recent');
    refused.controls.destroy();
});

test('a touch inside the floating Model list keeps its sheet and chooses nothing', async () => {
    const r = room();
    await r.open();
    const sheet = r.sheet();
    assert.equal(sheet.parentNode, r.doc.body, 'the sheet is outside the composer flow');
    r.doc.fire('pointerdown', { target: r.list(), pointerType: 'touch' });
    assert.equal(r.sheet(), sheet);
    assert.equal(r.el.dataset.sheetOpen, 'true');
    assert.deepEqual([r.modelPosts(), r.tierPosts()], [[], []]);
    r.controls.destroy();
});

test('a tier press saves the room\'s own tier at once and keeps the sheet open; Send waits for it', async () => {
    const r = room({ tiers: { main: 'fast', default: 'standard' } });
    await r.open();
    assert.deepEqual(r.tierView(), { checked: [], ring: ['fast'], busy: false, reset: false,
        scope: 'Default · Fast as Main · for new work here and its new subagents without their own tier, only on this connection. Running work keeps its tier.' }, 'a follower takes Main\'s tier: it wears the ring');
    let answer;
    r.tierAnswer.value = new Promise((resolve) => { answer = resolve; });
    await r.chooseTier('economy');
    assert.deepEqual(r.tierPosts(), [{ processing: 'economy', project_id: 'p7' }]);
    assert.deepEqual([r.controls.hasPendingSave(), r.modelPosts(), r.asked, r.newWork.armed()], [true, [], [], null],
        'a tier moves nothing else and arms no new work');
    answer({ ok: true, project_id: 'p7', processing_choice: 'economy', previous_processing_choice: '' });
    assert.equal(await r.controls.pendingSave(), true);
    assert.ok(r.sheet(), 'a tier is no pick: the sheet stays open');
    assert.deepEqual(r.tierView(), { checked: ['economy'], ring: [], busy: false, reset: true,
        scope: 'Flex · for new work here and its new subagents without a tier of their own; running work keeps its own' });
    assert.deepEqual([r.tierWord(), r.refreshes.at(-1), r.controls.hasPendingSave()], ['Flex', true, false]);
    // The chosen tier again is no act; the answer's own tier is the one shown.
    await r.chooseTier('economy');
    assert.equal(r.tierPosts().length, 1);
    r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: 'standard' };
    await r.chooseTier('fast');
    await r.controls.pendingSave();
    assert.deepEqual([r.tierPosts().at(-1), r.tierView().checked, r.tierWord()], [{ processing: 'fast', project_id: 'p7' }, ['standard'], '']);
    r.controls.destroy();
});

test('while a tier saves, the strip says so: its tiers wait for the answer', async () => {
    const r = room();
    await r.open();
    let answer;
    r.tierAnswer.value = new Promise((resolve) => { answer = resolve; });
    await r.chooseTier('fast');
    assert.equal(r.tierView().busy, true);
    answer({ ok: true, project_id: 'p7', processing_choice: 'fast' });
    await r.controls.pendingSave();
    assert.equal(r.tierView().busy, false);
    r.controls.destroy();
});

test('Default returns the room to the tier it would take without one; a refused tier keeps the one it had', async () => {
    const r = room({ tier: 'fast', tiers: { main: 'economy', default: 'standard' } });
    assert.equal(r.tierWord(), 'Fast');
    await r.open();
    assert.deepEqual([r.tierView().checked, r.tierView().reset], [['fast'], true], 'Default stands beside a choice');
    await r.chooseTier('');
    await r.controls.pendingSave();
    assert.deepEqual(r.tierPosts(), [{ processing: '', project_id: 'p7' }]);
    assert.deepEqual(r.tierView(), { checked: [], ring: ['economy'], busy: false, reset: false,
        scope: 'Default · Flex as Main · for new work here and its new subagents without a tier of their own; running work keeps its own' });
    assert.equal(r.tierWord(), 'Flex');
    r.tierAnswer.value = { ok: true, project_id: 'other', processing_choice: 'fast' };
    await r.chooseTier('fast');
    await r.controls.pendingSave();
    assert.deepEqual([r.toasts.at(-1), r.tierView().checked, r.tierWord()], [['The server did not confirm the tier.', 'error'], [], 'Flex']);
    r.tierAnswer.value = Promise.reject(new Error('Settings are being written.'));
    const pressed = r.chooseTier('fast');
    assert.equal(await r.controls.pendingSave(), false, 'the Send waiting on a refused tier keeps its draft');
    await pressed;
    assert.equal(await r.controls.pendingSave(), true, 'a later explicit Send is independent');
    assert.deepEqual([r.toasts.at(-1), r.tierView().checked, Boolean(r.sheet())], [['Settings are being written.', 'error'], [], true]);
    r.controls.destroy();
});

test('a room can clear a held tier without a target or choose it again for the new model', async (t) => {
    const r = room();
    t.after(() => r.controls.destroy());
    r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'main' },
        processing_choice: '', processing_withheld: 'fast', processing_target: '' }] }));
    await r.open();
    assert.deepEqual([r.tierWord(), r.tierView().checked, r.tierView().reset], ['', [], true]);
    assert.match(r.tierView().scope, /Saved Fast cannot be confirmed here.*Default to clear it/);
    await r.chooseTier('fast');
    assert.deepEqual(r.tierPosts(), []);
    r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: '', processing_target: '' };
    await r.chooseTier('');
    await r.controls.pendingSave();
    assert.deepEqual(r.tierPosts(), [{ project_id: 'p7', processing: '' }]);
    assert.equal(r.tierView().reset, false);

    r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'main' },
        processing_choice: 'fast', processing_target: 'first' }] }));
    assert.equal(r.tierWord(), 'Fast');
    r.modelAnswer.value = { ok: true, project_id: 'p7', model_choice: { kind: 'model', ...route(GLM) },
        processing_choice: '', processing_withheld: 'fast', processing_target: 'second', choice_token: 'pick' };
    await r.controls.model.pick(route(GLM));
    await r.open();
    assert.deepEqual([r.value(), r.tierWord(), r.tierView().checked], ['glm-5.3', '', []]);
    assert.match(r.tierView().scope, /Saved Fast is unconfirmed.*Choose Fast here.*Default to clear it/);
    r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: 'fast', processing_target: 'second' };
    await r.chooseTier('fast');
    await r.controls.pendingSave();
    assert.deepEqual(r.tierPosts().at(-1), { project_id: 'p7', processing: 'fast', if_target: 'second' });
    assert.deepEqual([r.tierWord(), r.tierView().checked], ['Fast', ['fast']]);
    assert.doesNotMatch(r.tierView().scope, /Saved Fast|second/);
});

test('Follow Main cannot confirm a new target against the previous Main route, even after a partial read', async (t) => {
    for (const projectId of ['p7', '']) {
        const own = { kind: 'model', ...route(SOL) };
        const r = room({ projectId, chatId: projectId ? 7 : 1, choice: own, storeOptions: { catalog: TWO_ACCOUNTS } });
        t.after(() => r.controls.destroy());
        const row = (fields) => projectId ? { projects: [{ id: projectId, ...fields }] } : { main_chat: fields };
        const following = { model_choice: { kind: 'main' }, processing_choice: '', processing_target: 'new' };
        r.controls.syncState(r.state(row({ model_choice: own, processing_choice: '', processing_target: 'own' })));
        r.modelAnswer.value = { ok: true, project_id: projectId, ...following, choice_token: 'follow' };
        await r.open();
        await r.take('main');
        await r.controls.pendingSave();
        await r.open();
        assert.equal(r.value(), 'gpt-6-astra');
        assert.equal(await r.controls.model.chooseTier('fast'), false);
        assert.equal(await r.controls.model.chooseTier('ultrafast'), false);
        r.controls.syncState(row({ ...following, processing_choice: 'fast' }));
        await r.chooseTier('fast');
        assert.deepEqual([r.asked, r.tierPosts(), r.tierWord(), r.tierView().reset], [[], [], '', true]);
        if (projectId) {
            r.controls.syncState(r.state({ projects: [], main_route: route(GLM) }));
            assert.equal(r.tierView().reset, true);
            assert.equal(await r.controls.model.chooseTier('fast'), false, 'Main alone cannot pair an earlier Project read');
        }
        r.controls.syncState(r.state({ ...row(following), main_route: route(GLM) }));
        assert.equal(r.value(), 'glm-5.3');
        r.tierAnswer.value = { ok: true, project_id: projectId, processing_choice: 'fast', processing_target: 'new' };
        await r.chooseTier('fast');
        await r.controls.pendingSave();
        assert.deepEqual(r.tierPosts(), [{ processing: 'fast', if_target: 'new', ...(projectId ? { project_id: projectId } : MAIN_CHAT) }]);
        assert.equal(r.tierWord(), 'Fast');
    }
});

test('an unlisted follower accepts its addressed target only on the displayed Main model and lane', async (t) => {
    const r = room();
    t.after(() => r.controls.destroy());
    r.controls.syncState(r.state({ projects: [], main_chat: { processing_target: 'other' },
        media_recipients: { [`${ASTRA}|0|main`]: 'main-files' } }));
    const addressed = (main) => r.controls.syncState({ projects: [
        { id: 'p7', model_choice: { kind: 'main' }, processing_choice: '', processing_target: 'here', processing_main_route: main }] });
    await r.open();
    for (const stale of [route(GLM), route(ASTRA, true)]) {
        addressed(stale);
        assert.equal(offered(r).includes('fast'), false);
        assert.deepEqual(r.controls.model.shownRoute(), { ...route(ASTRA), witness: 'main-files' });
    }
    addressed(route(ASTRA));
    r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: 'fast', processing_target: 'here' };
    assert.equal(await r.controls.model.chooseTier('fast'), true);
    assert.deepEqual(r.tierPosts(), [{ processing: 'fast', if_target: 'here', project_id: 'p7' }]);
    assert.equal(r.tierWord(), 'Fast');
});

test('a 409 preserves the room’s portable tier and allows Default without accepting a replacement target', async (t) => {
    for (const choice of ['economy', 'standard', 'ultrafast']) {
        const r = room();
        t.after(() => r.controls.destroy());
        r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'main' },
            processing_choice: choice, processing_target: 'old' }] }));
        await r.open();
        r.tierAnswer.value = refusal('The connection changed.', 'settings_changed_elsewhere');
        assert.equal(await r.controls.model.chooseTier('fast'), false);
        assert.deepEqual([r.tierView().checked, r.tierView().reset], [choice === 'ultrafast' ? [] : [choice], true]);
        r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: '', processing_target: 'new' };
        await r.chooseTier('');
        await r.controls.pendingSave();
        assert.equal(r.tierView().reset, false);
        await r.chooseTier('fast');
        assert.deepEqual(r.tierPosts(), [{ processing: 'fast', if_target: 'old', project_id: 'p7' },
            { processing: '', project_id: 'p7' }]);
    }
});

test('a guarded Fast save may publish a new token for its unchanged displayed target', async (t) => {
    const r = room();
    t.after(() => r.controls.destroy());
    r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'main' },
        processing_choice: '', processing_target: 'launch-witness' }] }));
    await r.open();
    r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: 'fast', processing_target: 'published-revision' };
    assert.equal(await r.controls.model.chooseTier('fast'), true);
    assert.equal(r.tierWord(), 'Fast');
    assert.equal(await r.controls.model.chooseTier('fast'), true);
    assert.deepEqual(r.tierPosts().map((post) => post.if_target), ['launch-witness', 'published-revision']);
});

test('a Default receipt leaves a matching route and tier already read together in place', async (t) => {
    const r = room();
    t.after(() => r.controls.destroy());
    const show = (fields) => r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'main' },
        processing_choice: '', ...fields }] }));
    show({ processing_target: '', processing_withheld: 'fast' });
    await r.open();
    let finish;
    r.tierAnswer.value = new Promise((resolve) => { finish = resolve; });
    await r.chooseTier('');
    const saved = r.controls.pendingSave();
    show({ processing_target: 'current' });
    finish({ ok: true, project_id: 'p7', processing_choice: '', processing_target: 'current' });
    assert.equal(await saved, true);
    assert.ok(offered(r).includes('fast'));
});

test('a partial receipt never turns a modern room into a legacy writer', async (t) => {
    const r = room();
    t.after(() => r.controls.destroy());
    r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'main' },
        processing_choice: 'fast', processing_target: 'first' }] }));
    r.modelAnswer.value = { ok: true, project_id: 'p7', model_choice: { kind: 'model', ...route(GLM) }, choice_token: 'pick' };
    await r.controls.model.pick(route(GLM));
    await r.open();
    assert.deepEqual([r.value(), r.tierWord(), r.refreshes.at(-1)], ['glm-5.3', '', true]);
    await r.chooseTier('fast');
    assert.deepEqual(r.tierPosts(), []);
    r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'model', ...route(GLM) },
        processing_choice: '', processing_withheld: 'fast', processing_target: 'second' }] }));
    let answer;
    r.tierAnswer.value = new Promise((resolve) => { answer = resolve; });
    await r.chooseTier('fast');
    const send = r.controls.pendingSave();
    answer({ ok: true, project_id: 'p7', processing_choice: 'fast' });
    assert.equal(await send, false);
    await r.chooseTier('fast');
    assert.deepEqual(r.tierPosts().map((post) => post.if_target), ['second']);
    assert.equal(r.tierWord(), '');
});

test('closing the sheet leaves a tier save attached to its original connection and Send', async (t) => {
    const r = room();
    t.after(() => r.controls.destroy());
    const show = (target) => r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'main' },
        processing_choice: '', processing_withheld: 'fast', processing_target: target }] }));
    show('first');
    await r.open();
    let answer;
    r.tierAnswer.value = new Promise((done) => { answer = done; });
    await r.chooseTier('fast');
    await r.press(r.modelHead);
    assert.equal(r.sheet(), null);
    const send = r.controls.pendingSave();
    show('second');
    answer({ ok: true, project_id: 'p7', processing_choice: 'fast', processing_target: 'first' });
    assert.equal(await send, false);
    await r.open();
    assert.deepEqual([r.tierPosts()[0].if_target, r.tierWord(), r.tierView().reset], ['first', '', true]);
    assert.match(r.tierView().scope, /Saved Fast/);
});

test('under a finger opening raises no keyboard; a mouse or a keyboard starts in the field', async () => {
    const fine = room();
    await fine.open();
    assert.equal(fine.doc.activeElement, fine.input());
    fine.controls.destroy();
    const finger = room({ model: { isCoarse: () => true } });
    await finger.open();
    assert.ok(finger.input() && finger.list(), 'the field and the list are there');
    assert.notEqual(finger.doc.activeElement, finger.input(), 'the field takes focus on its own press');
    finger.controls.destroy();
});

test('one Model sheet in the window: another one opening closes this one, and closeModelSheet closes any', async () => {
    const first = room();
    const second = room({ projectId: 'p8', chatId: 8 });
    await first.open();
    await second.open();
    assert.deepEqual([first.sheet(), Boolean(second.sheet()), first.modelHead.getAttribute('aria-expanded'), first.row.dataset.ownerSheet],
        [null, true, 'false', undefined], 'the first capsule hears its sheet go');
    closeModelSheet();
    assert.deepEqual([second.sheet(), second.controls.model.capsule.isOpen()], [null, false]);
    first.controls.destroy();
    second.controls.destroy();
});

test('in the stack layout the sheet rises from the bottom over a scrim, modal; the scrim\'s own click closes it, and so does Back', async (t) => {
    const layers = shellStack(t);
    const r = room({ model: { isStack: () => true } });
    await r.open();
    const sheet = r.sheet();
    const scrim = r.doc.body.children.find((node) => node.classList.contains('model-sheet-scrim'));
    assert.equal(sheet.dataset.sheet, 'bottom');
    assert.equal(sheet.getAttribute('aria-modal'), 'true');
    assert.deepEqual([layers.size(), layers.get(layers.top())?.el === sheet], [1, true], 'one layer over the page (layers.js bindDialogLayer)');
    assert.ok(scrim && r.doc.body.children.indexOf(scrim) < r.doc.body.children.indexOf(sheet), 'under the sheet');
    assert.equal(scrim.getAttribute('aria-hidden'), 'true');
    assert.ok(sheet.children[0].classList.contains('model-sheet-grab'));
    assert.equal(r.places.length, 0, 'a bottom sheet is not placed by its anchor');
    r.docDown(scrim);
    assert.ok(r.sheet() && r.doc.body.children.includes(scrim), 'a finger down on the scrim leaves it there, so its click lands on it');
    let prevented = false;
    await r.fire(scrim, 'click', { preventDefault() { prevented = true; } });
    assert.deepEqual([r.sheet(), r.doc.body.children.includes(scrim), prevented], [null, false, true],
        'the dismissing click closes it and goes no further');
    await r.open();
    assert.equal(layers.size(), 1, 'opened again: one layer again, the first one gone with its sheet');
    layers.back('host-back');
    assert.deepEqual([r.sheet(), layers.size()], [null, 0], 'Back closes the sheet and only it');
    r.controls.destroy();
    const desk = room();
    await desk.open();
    assert.deepEqual([desk.sheet().getAttribute('aria-modal'), layers.size()], ['', 0], 'the desk\'s popover is no modal and no layer');
    desk.controls.destroy();
});

test('a room leaving the screen takes its own sheet with it, never another room\'s', async () => {
    const r = room();
    await r.open();
    closeModelSheet({ within: new ElementStub('div', r.doc) });
    assert.ok(r.sheet(), 'another room left: this sheet stays');
    const page = new ElementStub('div', r.doc);
    page.appendChild(r.row);
    closeModelSheet({ within: page });
    assert.deepEqual([r.sheet(), r.modelHead.getAttribute('aria-expanded')], [null, 'false'], 'its own room took it');
    r.controls.destroy();
});

test('Send waits for a tier save in flight, and an earlier refused model save does not stop it', async () => {
    const r = room({ storeOptions: { recents: [route(GLM)] } });
    await r.open();
    r.modelAnswer.value = Promise.reject(new Error('Not a model route'));
    const pressed = r.take(`route|${GLM}`);
    const refusedSend = r.controls.model.pendingSave();
    await pressed;
    assert.equal(await refusedSend, false, 'that refusal answers the Send that waited for it');
    r.modelAnswer.value = null;
    await r.open();
    let answer;
    r.tierAnswer.value = new Promise((resolve) => { answer = resolve; });
    await r.chooseTier('fast');
    const waiting = r.controls.model.pendingSave();
    answer({ ok: true, project_id: 'p7', processing_choice: 'fast', previous_processing_choice: '' });
    assert.equal(await waiting, true, 'the tier saved: Send goes on');
    r.controls.destroy();
});

test('a press elsewhere, Escape and focus leaving for the page close the sheet; a press in it or on the row does not', async () => {
    const r = room();
    r.modelHead.isConnected = true;  // on the page: the focus can come back to it
    const listening = () => [r.doc.count('pointerdown'), r.doc.count('keydown')];
    const before = listening();
    await r.open();
    r.docDown(r.input());
    r.docDown(r.modelHead);
    assert.ok(r.sheet(), 'a press in the sheet is its own, the row\'s are the capsules\'');
    r.docDown(new ElementStub('div', r.doc));
    assert.deepEqual([r.sheet(), r.modelHead.getAttribute('aria-expanded')], [null, 'false']);
    assert.notEqual(r.doc.activeElement, r.modelHead, 'a pointer elsewhere keeps its own focus');
    await r.open();
    await r.type('gl');
    assert.equal((await r.key('Escape')).defaultPrevented, true);
    assert.deepEqual([r.input().value, Boolean(r.sheet())], ['', true], 'Escape first clears what was typed');
    await r.key('Escape');
    assert.deepEqual([r.sheet(), r.doc.activeElement], [null, r.modelHead], 'then closes, the focus back on the capsule');
    await r.open();
    const escape = { key: 'Escape', defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, stopPropagation() {} };
    r.doc.fire('keydown', escape);
    assert.deepEqual([r.sheet(), escape.defaultPrevented], [null, true], 'Escape from anywhere on the page');
    await r.open();
    await r.fire(r.sheet(), 'focusout', { relatedTarget: r.input() });
    await r.fire(r.sheet(), 'focusout', { relatedTarget: null });
    assert.ok(r.sheet(), 'focus moving within, or to nothing, keeps it');
    await r.fire(r.sheet(), 'focusout', { relatedTarget: new ElementStub('button', r.doc) });
    assert.equal(r.sheet(), null, 'focus leaving for the page closes it');
    assert.deepEqual(listening(), before, 'each close takes the sheet\'s listeners with it');
    r.controls.destroy();
});

test('typing searches every source; a pick saves and closes the sheet; any id can still be used as typed', async () => {
    const r = room();
    await r.open();
    await r.type('k');
    assert.deepEqual(r.rows().map((entry) => [entry.key, entry.facts]), [[`route|${KIMI}`, 'OpenRouter · paid by key'],
        ['route|x-ai/grok-4.7', 'OpenRouter · paid by key'], ['typed:route|k', 'OpenRouter']]);
    await r.type('kimi');
    assert.equal((await r.key('Enter')).defaultPrevented, true, 'Enter takes the first match');
    await flush();
    assert.deepEqual(r.modelPosts(), [{ kind: 'model', model: KIMI, use_local: false, project_id: 'p7' }]);
    assert.deepEqual([r.sheet(), r.row.dataset.ownerSheet, r.name(), r.value()], [null, undefined, 'OpenRouter', 'kimi-k3'],
        'the closed capsule says what was set');
    await r.open();
    await r.type('vendor/brand-new');
    assert.deepEqual(r.outline(), ['typed:route|vendor/brand-new']);
    await r.key('Enter');
    await flush();
    assert.deepEqual(r.modelPosts().at(-1), { kind: 'model', model: 'vendor/brand-new', use_local: false, project_id: 'p7' });
    r.controls.destroy();
});

test('the tiers come with the state body: a price is said where the scope\'s new work pays the catalog\'s, without a settings read', async () => {
    const priced = { ...CATALOG, items: CATALOG.items.map((item) => (item.value === KIMI ? { ...item, price: { input: 0.6, output: 2.5 } } : item)) };
    const kimi = async (tiers, options = {}) => {
        const r = room({ tiers, main: GLM, storeOptions: { catalog: priced, recents: [route(KIMI)] }, ...options });
        await r.open();
        const said = [r.rows().find((entry) => entry.key === `route|${KIMI}`).facts, r.reads.settings];
        r.controls.destroy();
        return said;
    };
    assert.deepEqual(await kimi(STANDARD), ['OpenRouter · $0.60 in / $2.50 out', 0]);
    assert.deepEqual(await kimi({ main: '', default: 'fast' }), ['OpenRouter · paid by key', 0], 'a Fast call is priced by its endpoint');
    assert.deepEqual(await kimi({ main: 'fast', default: 'standard' }), ['OpenRouter · $0.60 in / $2.50 out', 0],
        'a model row is the room\'s own model: it runs on the default tier, whatever Main\'s');
    assert.deepEqual(await kimi(STANDARD, { tier: 'economy' }), ['OpenRouter · paid by key', 0], 'the room\'s own tier first');
    assert.deepEqual(await kimi({ main: 'economy', default: 'standard' }, { projectId: '', chatId: 1 }), ['OpenRouter · $0.60 in / $2.50 out', 0],
        'a model picked in the Main chat is its own too: the default tier, never Main\'s');
    assert.deepEqual(await kimi(STANDARD, { projectId: '', chatId: 1, tier: 'fast' }), ['OpenRouter · paid by key', 0], 'the chat\'s own tier first');
    // With Main's row present in the Main chat as in Project rooms, picking a model row detaches it onto that model
    // with the room's own tier (or default), while Main's row follows Main's tier.
    const mainPriced = { ...CATALOG, items: CATALOG.items.map((item) => (item.value === GLM ? { ...item, price: { input: 0.6, output: 2.5 } } : item)) };
    const MAIN_ROOM = { projectId: '', chatId: 1 };
    const current = async (tiers, options = {}) => {
        const r = room({ tiers, main: GLM, storeOptions: { catalog: mainPriced }, ...options });
        await r.open();
        const said = r.rows().find((entry) => entry.key === `route|${GLM}`).facts;
        r.controls.destroy();
        return said;
    };
    assert.equal(await current({ main: 'fast', default: 'standard' }, MAIN_ROOM), 'OpenRouter · $0.60 in / $2.50 out', 'picking GLM detaches onto default tier');
    assert.equal(await current({ main: 'standard', default: 'fast' }, MAIN_ROOM), 'OpenRouter · paid by key');
    assert.equal(await current({ main: 'fast', default: 'standard' }, { ...MAIN_ROOM, tier: 'standard' }), 'OpenRouter · $0.60 in / $2.50 out', 'the chat\'s own tier first');
    // In a room that follows Main the same row is a pick of that model as the room's own: the default tier, never Main's.
    assert.equal(await current({ main: 'fast', default: 'standard' }), 'OpenRouter · $0.60 in / $2.50 out');
    assert.equal(await current({ main: 'standard', default: 'fast' }), 'OpenRouter · paid by key');
    assert.equal(await current({ main: 'fast', default: 'standard' }, { tier: 'fast' }), 'OpenRouter · paid by key', 'the room\'s own tier first');
});

test('nothing but Main to lead offers the way to Settings › Accounts and keys; a failed catalog read says so', async () => {
    const alone = room({ storeOptions: { catalog: { model_sources: CATALOG.model_sources, items: [] } } });
    await alone.open();
    assert.deepEqual(alone.outline(), ['main *', LEAD, '§ Recent', `route|${ASTRA} -pin`, 'note: Only Main\'s model can lead work here.', 'accounts']);
    await alone.take('accounts');
    assert.deepEqual([alone.settingsOpened, alone.sheet()], [['accounts'], null]);
    alone.controls.destroy();
    const failed = room({ storeOptions: { catalog: new Error('offline') } });
    await failed.open();
    assert.deepEqual(failed.outline(), ['main *', LEAD, '§ Recent', `route|${ASTRA} -pin`, 'note: The model catalog could not be read.', 'accounts']);
    failed.controls.destroy();
});

test('a saved choice whose key cannot send keeps Settings\' words; the settings document is read only then', async () => {
    const connections = [{ id: 'openrouter', enabled: true, configured: true }, { id: 'deepseek', enabled: false, configured: true }];
    const r = room({ choice: { kind: 'model', model: 'deepseek::deepseek-v4', use_local: false }, storeOptions: { connections } });
    assert.deepEqual([r.name(), r.reads.settings], ['DeepSeek', 0], 'nothing is read for a closed capsule');
    await r.open();
    await flush();
    assert.equal(r.reads.settings, 1);
    assert.deepEqual([r.name(), r.value()], ['DeepSeek (off)', 'deepseek-v4']);
    assert.deepEqual(r.rows().find((entry) => entry.key === 'route|deepseek::deepseek-v4'),
        { key: 'route|deepseek::deepseek-v4', kind: '', selected: true, name: 'deepseek-v4', tags: [], facts: 'DeepSeek (off) · paid by key', pin: false },
        'the room\'s own model leads the recents, in Settings\' words');
    r.controls.destroy();
    const fine = room({ choice: { kind: 'model', model: GLM, use_local: false } });
    await fine.open();
    await flush();
    assert.equal(fine.reads.settings, 1, 'a listed source needs no settings read for its own words; the one read is Main\'s row pin, asked once per opening');
    fine.controls.destroy();
});

/* --- a server engine's model: this room's or this chat's own, confirmed on the write that saves it --- */

// The connected computers of a state body (computers.js `computersOf`), models on one of them, and a chat-model writer
// that refuses such a model with the server's preview (CLIENT_CONTRACT §13 Remote engines) until the owner's answer
// rides the same write: a room's scope is `room`, the Main chat's `main_chat`. Main the role, its answer and its
// fallbacks are Settings › Models' (model_roles.test.js).
const VPS = 'claudexor@vps::codex=gpt-6-astra';
const VPS_SOL = 'claudexor@vps::codex=gpt-6.1-sol';
const ENGINES = { engines: [{ name: 'vps', label: 'vps', enabled: true, trusted: true }] };
const FINGERPRINT = 'f'.repeat(32);
const STUB = { createElement: (tag) => new ElementStub(tag, STUB), byId: new Map() };
const remotePreview = (body) => ({ needed: true, fingerprint: FINGERPRINT, recipients: [{ engine: 'vps', label: 'vps',
    ssh_host: 'owner@vps.invalid', engine_home: '~/.claudexor', store: 'store-vps', source: 'codex',
    sends: [body.project_id
        ? { scope: 'room', role: 'lead', model: body.model, room: body.project_id, room_name: body.project_id, carries: 'This room\'s new work' }
        : { scope: 'main_chat', role: 'lead', model: body.model, carries: 'New work in the Main chat' }] }] });
const remoteWriter = (sent) => async (body) => {
    sent.push(body);
    if (body.recipient_confirmation?.preview === true) {
        const recipients = remotePreview(body);
        recipients.recipients[0].sends[0].media = true;  // adding sharing is available: this scope's current state is Off
        throw Object.assign(new Error('Preview only.'), { status: 409,
            body: { ok: false, saved: false, code: 'remote_recipient_preview', recipients } });
    }
    if (!body.recipient_confirmation) {
        throw Object.assign(new Error('Not confirmed there. Nothing was saved.'), { status: 409,
            body: { ok: false, code: 'remote_recipient_unconfirmed', recipients: remotePreview(body) } });
    }
    return { ok: true, project_id: body.project_id || '', model_choice: { kind: 'model', model: body.model, use_local: false },
        choice_token: tokenOf(body.project_id || '', body.model) };
};
// The shared dialog as the owner answers it: what it named (its title, the scope it confirms), then the press.
const answering = (asked, press = () => true) => async (options) => {
    const shown = STUB.createElement('section');
    options.content.mount(shown);
    asked.push([options.title, shown.querySelector('.recipient-send-name')?.textContent]);
    return press();
};
const SCOPES = [['p7', 7, { project_id: 'p7' }, 'p7'], ['', 1, MAIN_CHAT, 'Main chat']];
const sharingPreviewFor = (body) => ({ ...body, recipient_confirmation: {
    preview: true, media_scope: body.project_id ? 'room' : 'main_chat',
} });

test('a sheet with a connected server engine says what a model there carries, in a room and in the Main chat alike', async () => {
    for (const [projectId, chatId] of SCOPES) {
        const plain = room({ projectId, chatId });
        await plain.open();
        assert.equal(plain.sheet().querySelector('.model-sheet-note').parentElement.hidden, true,
            'no connected server engine: nothing is said');
        plain.controls.destroy();
        const r = room({ projectId, chatId });
        r.controls.syncState(r.state({ computers: ENGINES }));
        await r.open();
        const note = r.sheet().querySelector('.model-sheet-note');
        assert.equal(note.parentElement.hidden, false);
        assert.equal(note.textContent, ROOM_SERVER_NOTE);
        r.controls.destroy();
    }
});

test('a pick of a server engine\'s model asks what goes there and saves it with the answer, for this room or this chat alone', async () => {
    for (const [projectId, chatId, scope, scopeName] of SCOPES) {
        const sent = [];
        const asked = [];
        const press = { value: true };
        const r = room({ projectId, chatId, storeOptions: { recents: [route(VPS), route(VPS_SOL)] },
            model: { save: remoteWriter(sent), askRecipients: answering(asked, () => press.value) } });
        const body = { kind: 'model', model: VPS, use_local: false, ...scope };
        await r.open();
        await r.take(`route|${VPS}`);  // its row in the sheet, pressed
        assert.deepEqual([r.sheet(), await r.controls.model.pendingSave()], [null, true]);
        assert.deepEqual(sent, [body, { ...body, recipient_confirmation: { fingerprint: FINGERPRINT } }], 'one change, its answer on the same write');
        assert.deepEqual(asked, [['What goes to a server engine', scopeName]], 'the scope it confirms is named: this room, or the Main chat');
        assert.deepEqual([r.value(), r.newWork.armed()?.token], ['gpt-6-astra', tokenOf(projectId, VPS)], 'the next message is new work on it');
        assert.equal(r.el.querySelector('.chat-capsule-computer').hidden, false, 'closed, the capsule names the computer that answers');
        assert.match(r.modelHead.getAttribute('aria-label'), /: gpt-6-astra, on vps, /);
        // Cancel saves nothing: the choice made before stands, and so does what the next message is sent as.
        press.value = false;
        sent.length = 0;
        await r.open();
        await r.take(`route|${VPS_SOL}`);
        assert.equal(await r.controls.model.pendingSave(), false);
        assert.deepEqual([sent, r.toasts.at(-1), r.value(), r.newWork.armed()?.token],
            [[sharingPreviewFor(body), { ...body, model: VPS_SOL }], ['Nothing was changed.', 'info'],
                'gpt-6-astra', tokenOf(projectId, VPS)]);
        r.controls.destroy();
    }
});

test('a server engine\'s model held without this room\'s own answer is confirmed by choosing it again; nothing is armed', async () => {
    for (const [projectId, chatId, scope, scopeName] of SCOPES) {
        const sent = [];
        const asked = [];
        // A new room copies the model, never the answer (CLIENT_CONTRACT §13): the server asks for this one's own.
        const r = room({ projectId, chatId, choice: { kind: 'model', model: VPS, use_local: false },
            model: { save: remoteWriter(sent), askRecipients: answering(asked) } });
        r.controls.syncState(r.state({ computers: ENGINES }));
        await r.open();
        assert.equal(r.sheet().querySelector('.model-sheet-note').textContent, ROOM_SERVER_OWN_NOTE, 'the sheet says how');
        const body = { kind: 'model', model: VPS, use_local: false, ...scope };
        await r.take(`route|${VPS}`);  // the row it stands on, pressed again
        assert.equal(await r.controls.model.pendingSave(), true, 'the model it has now, chosen again, is saved again');
        assert.deepEqual(sent, [sharingPreviewFor(body), body, { ...body, recipient_confirmation: { fingerprint: FINGERPRINT } }]);
        assert.deepEqual(asked, [['What goes to a server engine', scopeName]]);
        assert.deepEqual([r.value(), r.newWork.armed()], ['gpt-6-astra', null], 'the same choice arms no new task');
        r.controls.destroy();
    }
    // Following Main, whose model is on a server engine: pressing Main's row writes nothing (keeps following Settings');
    // an ordinary model a room has now, chosen again, changes nothing either.
    const sent = [];
    const follower = room({ projectId: '', chatId: 1, main: VPS, model: { save: remoteWriter(sent), askRecipients: answering([]) } });
    follower.controls.syncState(follower.state({ computers: ENGINES }));
    await follower.open();
    assert.equal(follower.sheet().querySelector('.model-sheet-note').textContent, ROOM_SERVER_NOTE);
    await follower.take('main');
    assert.equal(follower.controls.model.hasPendingSave(), false, 'Main\'s row, pressed while following, writes nothing');
    const own = room({ choice: { kind: 'model', model: GLM, use_local: false }, model: { save: remoteWriter(sent) } });
    await own.open();
    await own.take(`route|${GLM}`);
    assert.equal(own.controls.model.hasPendingSave(), false, 'an ordinary model it has now, pressed, changes nothing');
    assert.deepEqual([sent, follower.name(), follower.newWork.armed(), own.newWork.armed()], [[], 'Main', null, null]);
    follower.controls.destroy();
    own.controls.destroy();
});

test('a room that follows a Main on a server engine pins that model only with its own answer, and follows again without one', async () => {
    const sent = [];
    const asked = [];
    const press = { value: false };
    const r = room({ main: VPS, model: { save: async (body) => (body.kind === 'main'
        ? (sent.push(body), { ok: true, project_id: 'p7', model_choice: { kind: 'main' }, choice_token: tokenOf('p7', 'main') })
        : remoteWriter(sent)(body)), askRecipients: answering(asked, () => press.value) } });
    r.controls.syncState(r.state({ computers: ENGINES }));
    const body = { kind: 'model', model: VPS, use_local: false, project_id: 'p7' };
    await r.open();
    await r.take(`route|${VPS}`);  // Main's own model: in a room a row is always that route
    assert.equal(await r.controls.model.pendingSave(), false);
    assert.deepEqual([sent, asked, r.name(), r.el.dataset.own], [[body], [['What goes to a server engine', 'p7']], 'Main', 'false'],
        'declined: nothing is saved and the room still follows Main');
    press.value = true;
    await r.open();
    await r.take(`route|${VPS}`);
    assert.equal(await r.controls.model.pendingSave(), true);
    assert.deepEqual(sent.at(-1), { ...body, recipient_confirmation: { fingerprint: FINGERPRINT } });
    assert.deepEqual([r.el.dataset.own, r.newWork.armed()], ['true', null]);
    await r.open();
    await r.take('main');
    assert.equal(await r.controls.model.pendingSave(), true);
    assert.deepEqual([sent.at(-1), asked.length, r.name()], [{ kind: 'main', project_id: 'p7' }, 2, 'Main'], 'following Main asks nothing here');
    r.controls.destroy();
});

test('changing media sharing alone picks no model: what the next message is sent as and the recent models stand', async () => {
    for (const [projectId, chatId, scope] of SCOPES) {
        const sent = [];
        const r = room({ projectId, chatId, storeOptions: { recents: [route(VPS)] },
            model: { save: remoteWriter(sent), askRecipients: answering([]) } });
        await r.open();
        await r.take(`route|${VPS}`);
        await r.controls.pendingSave();
        // Another window moved this chat since: Send still owes this window the word that its pick no longer stands.
        const moved = { model_choice: { kind: 'model', ...route(VPS_SOL) }, processing_choice: '' };
        r.controls.syncState(r.state(projectId ? { projects: [{ id: projectId, ...moved }] } : { main_chat: moved }));
        const armed = { token: tokenOf(projectId, VPS), model: 'gpt-6-astra', changed: true };
        assert.deepEqual(r.newWork.armed(), armed);
        await r.open();
        const recents = r.reads.recents;
        sent.length = 0;
        await r.fire(r.sheet().querySelector('.model-sheet-note').parentElement.children[1], 'click', {});
        assert.equal(await r.controls.model.pendingSave(), true);
        await flush();
        const body = { kind: 'model', ...route(VPS_SOL), ...scope };
        const preview = sharingPreviewFor(body);
        assert.deepEqual(sent, [preview, { ...body, recipient_confirmation: { fingerprint: FINGERPRINT,
            media_scope: preview.recipient_confirmation.media_scope } }], 'the model it has, with the answer about sharing');
        assert.deepEqual([r.newWork.armed(), r.value(), r.reads.recents], [armed, 'gpt-6.1-sol', recents]);
        r.controls.destroy();
    }
});

test('the closed capsule and its name say a server engine\'s computer by its saved name, a rename included, never by its id', () => {
    const named = (label) => ({ engines: [{ name: 'vps', label, enabled: true, trusted: true }] });
    const r = room({ choice: { kind: 'model', model: VPS, use_local: false } });
    const computer = () => r.el.querySelector('.chat-capsule-computer');
    r.controls.syncState(r.state({ computers: named('Build box') }));
    assert.equal(computer().hidden, false);
    assert.match(computer().innerHTML, /data-computer="vps"[\s\S]*>Build box<\/span>/, 'the list\'s mark: the server glyph and the saved name');
    assert.match(r.modelHead.getAttribute('aria-label'), /: gpt-6-astra, on Build box, /);
    r.controls.syncState(r.state({ computers: named('Lab rack') }));
    assert.match(computer().innerHTML, />Lab rack<\/span>/, 'the same computer renamed is said by its new name');
    assert.match(r.modelHead.getAttribute('aria-label'), /: gpt-6-astra, on Lab rack, /);
    assert.doesNotMatch(r.modelHead.getAttribute('aria-label'), /on vps/);
    r.controls.destroy();
});

test('the Main chat\'s Ultrafast on a server engine\'s model is asked for that computer\'s profile by name and names no API connection', async () => {
    const r = room({ projectId: '', chatId: 1, main: VPS, storeOptions: { settings: { OUROBOROS_MODEL_ACCOUNTS: { main: 'home' } } } });
    r.controls.syncState(r.state({ computers: { engines: [{ name: 'vps', label: 'Build box', enabled: true, trusted: true }] } }));
    assert.equal(await r.controls.model.chooseTier('ultrafast'), true);
    assert.deepEqual(r.asked.map(({ follows, account }) => [follows, account]), [['profile', 'home']]);
    assert.match(r.asked[0].source, /(^| · )Build box · Pinned account home$/, 'the question names the computer whose account pays, by its saved name');
    assert.deepEqual(r.tierPosts(), [{ processing: 'ultrafast', confirmed: { model: VPS, use_local: false, account: 'home' }, scope: 'main_chat' }]);
    r.controls.destroy();
});

/* --- the strip follows the scope's own route as it is bound: its transport, its model, its account --- */

// Codex with two accounts as one read gives them: `home` lists Ultrafast for gpt-6-astra, `work` does not; the
// transport carries no Flex.
const envelope = (id, models) => ({ credentialProfileId: id, availability: 'available', problem: null,
    catalog: { source: 'codex', credentialProfileId: id, accountFingerprint: 'fp-' + id, provenance: 'live', models: Object.entries(models).map(([model, modes]) => ({ id: model, processing: { modes } })) } });
const TWO_ACCOUNTS = { ...CATALOG, store_id: 'store-a', model_sources: [{ ...CATALOG.model_sources[0], processingPreferences: ['standard', 'fast', 'ultrafast'] }],
    account_catalogs: [{ source: 'codex', partial: false, accounts: [
        envelope('home', { 'gpt-6-astra': ['standard', 'fast', 'ultrafast'] }), envelope('work', { 'gpt-6-astra': ['standard', 'fast'] })] }] };
const tierSegs = (r) => r.strip().querySelectorAll('.model-tier-seg');
const offered = (r) => tierSegs(r).filter((seg) => !seg.hidden).map((seg) => seg.dataset.tier);
const supports = (r) => Object.fromEntries(tierSegs(r).map((seg) => [seg.dataset.tier, seg.dataset.support]));
const means = (r) => r.strip().querySelector('.model-tier-means').textContent;
const opened = async (r) => { await r.open(); await flush(); await flush(); return r; };

test('what follows Main reads Main\'s own account, its pin or Auto; a room\'s own model reads Auto, whatever Main\'s pin', async () => {
    const pinned = (main) => ({ catalog: TWO_ACCOUNTS, settings: main === undefined ? {} : { OUROBOROS_MODEL_ACCOUNTS: { main } } });
    // Auto: Fast on every account, Ultrafast on some of them; Flex is beyond the transport and is not shown.
    const auto = await opened(room({ storeOptions: pinned() }));
    assert.deepEqual([offered(auto), supports(auto), auto.reads.settings],
        [['standard', 'fast', 'ultrafast'], { economy: 'unlisted', standard: 'listed', fast: 'listed', ultrafast: 'some' }, 1],
        'several accounts may list different tiers: the settings say which one Main is pinned to, once');
    auto.controls.destroy();
    // Main pinned to the account that does not list Ultrafast: nothing confirms it there, least of all the other
    // account's word; the transport carries it, so it can still be tried, said as unconfirmed.
    const work = await opened(room({ storeOptions: pinned('work') }));
    assert.deepEqual([offered(work), supports(work).fast, supports(work).ultrafast], [['standard', 'fast', 'ultrafast'], 'listed', 'unknown']);
    work.controls.destroy();
    const home = await opened(room({ storeOptions: pinned('home'), projectId: '', chatId: 1 }));
    assert.deepEqual([offered(home), supports(home).ultrafast], [['standard', 'fast', 'ultrafast'], 'listed'],
        'the Main chat that follows Main runs on Main\'s account like any follower');
    home.controls.destroy();
    // The room's own model, the same one: it runs on Auto whatever Main's pin. The sheet still reads that pin once,
    // for the account Main's row names, and the room's tiers do not take it.
    const own = await opened(room({ choice: { kind: 'model', model: ASTRA, use_local: false }, storeOptions: pinned('work') }));
    assert.deepEqual([offered(own), supports(own).ultrafast, own.reads.settings], [['standard', 'fast', 'ultrafast'], 'some', 1]);
    own.controls.destroy();
    // Even without model evidence the sheet reads the pin. An unknown transport offers no new Ultra.
    const single = await opened(room());
    assert.deepEqual([offered(single), single.reads.settings], [['economy', 'standard', 'fast'], 1], 'unconfirmed tiers stand; Ultrafast nothing lists does not');
    single.controls.destroy();
});

test('a pin that is not read, could not be read, or names an account that is gone is never taken for Auto, even with one listing account', async () => {
    // One account in the whole pool, and it lists every tier the transport carries.
    const one = { ...TWO_ACCOUNTS, account_catalogs: [{ source: 'codex', partial: false, accounts: [TWO_ACCOUNTS.account_catalogs[0].accounts[0]] }] };
    const said = async (settings) => {
        const r = await opened(room({ storeOptions: { catalog: one, settings } }));
        const seen = [supports(r).fast, supports(r).ultrafast, offered(r), r.reads.settings];
        r.controls.destroy();
        return seen;
    };
    assert.deepEqual(await said({}), ['listed', 'listed', ['standard', 'fast', 'ultrafast'], 1], 'Main on Auto, as the settings say: the one account is the pool');
    assert.deepEqual(await said({ OUROBOROS_MODEL_ACCOUNTS: { main: 'home' } }), ['listed', 'listed', ['standard', 'fast', 'ultrafast'], 1]);
    assert.deepEqual(await said({ OUROBOROS_MODEL_ACCOUNTS: { main: 'removed' } }), ['unknown', 'unknown', ['standard', 'fast', 'ultrafast'], 1],
        'a saved pin to an account this read does not hold: the one that is left confirms nothing');
    assert.deepEqual(await said(new Error('offline')), ['unknown', 'unknown', ['standard', 'fast', 'ultrafast'], 1],
        'the settings could not be read: the pin is unknown, asked for once, and nothing is confirmed');
});

test('an open follower never borrows the previous Main pin, and a route handover does not poll Settings', async (t) => {
    const replies = [];
    const settings = (doc) => new Promise((resolve) => replies.push((model, main) => resolve({ ...doc,
        OUROBOROS_MODEL: model, OUROBOROS_MODEL_ACCOUNTS: { main } })));
    const r = room({ storeOptions: { catalog: TWO_ACCOUNTS, settings } });
    t.after(() => r.controls.destroy());
    await opened(r);
    replies.shift()(ASTRA, 'home');
    await flush();
    assert.deepEqual([r.reads.settings, supports(r).ultrafast], [1, 'listed']);
    assert.match(means(r), /^Pinned account home · /);

    r.controls.syncState(r.state({ main_route: route(SOL) }));
    assert.match(means(r), /^Account not known · /);
    await flush();
    assert.equal(r.reads.settings, 2, 'a fresh read for the new route even with a cached settings document');
    const next = 'claudexor::codex=gpt-5-old';
    r.controls.syncState(r.state({ main_route: route(next) }));
    await flush();
    assert.equal(r.reads.settings, 2, 'a single read is in flight');
    replies.shift()(SOL, 'work');
    await flush();
    assert.deepEqual([r.reads.settings, supports(r).ultrafast], [3, 'unknown'], 'the latest route gets its read after the older one');
    assert.match(means(r), /^Account not known · /);
    replies.shift()(SOL, 'work'); // Settings still reports the previous route.
    await flush();
    r.controls.syncState(r.state({ main_route: route(next) }));
    await flush();
    assert.equal(r.reads.settings, 3, 'a mismatched read and repaint do not re-request the same binding');
    assert.match(means(r), /^Account not known · /);

    await r.press(r.modelHead);
    await opened(r);
    replies.shift()(next, '');
    await flush();
    assert.deepEqual([r.reads.settings, r.store.mainAccount(route(next))], [4, '']);
    assert.match(means(r), /^Account: Auto · /);
});

test('an open follower asks for Main\'s pin again when Main returns to a route it left, never from a repaint', async () => {
    // Another window moves Main away and back while this sheet stays open; the server drops a pin with its source.
    // What was read before Main left is not the returned Main's: with a key's model between (it has no pin to read),
    // or with another subscription model, whose own read came between.
    for (const between of [GLM, SOL]) {
        const replies = [];
        const settings = (doc) => new Promise((resolve) => replies.push((model, main) => resolve({ ...doc,
            OUROBOROS_MODEL: model, OUROBOROS_MODEL_ACCOUNTS: { main } })));
        const r = room({ storeOptions: { catalog: TWO_ACCOUNTS, settings } });
        await opened(r);
        replies.shift()(ASTRA, 'home');
        await flush();
        assert.deepEqual([r.reads.settings, supports(r).ultrafast], [1, 'listed']);
        assert.match(means(r), /^Pinned account home · /);

        r.controls.syncState(r.state({ main_route: route(between) }));
        await flush();
        const asked = between === SOL ? 2 : 1;
        assert.equal(r.reads.settings, asked, between);
        if (between === SOL) { replies.shift()(SOL, 'home'); await flush(); }

        r.controls.syncState(r.state({ main_route: route(ASTRA) }));
        assert.match(means(r), /^Account not known · /, `${between}: the pin read before Main left is not the returned Main's`);
        await flush();
        assert.equal(r.reads.settings, asked + 1, `${between}: one read for the route Main returned to`);
        replies.shift()(ASTRA, '');
        await flush();
        assert.match(means(r), /^Account: Auto · /);
        assert.equal(supports(r).ultrafast, 'some');

        r.controls.syncState(r.state({ main_route: route(ASTRA) }));
        await flush();
        assert.equal(r.reads.settings, asked + 1, `${between}: a repaint on the same route asks nothing`);
        r.controls.destroy();
    }
});

test('reopening a follower refreshes Main’s pin on the same model, even behind an older GET', async (t) => {
    const replies = [];
    const settings = (doc) => new Promise((resolve, reject) => replies.push({
        pin: (main) => resolve({ ...doc, OUROBOROS_MODEL_ACCOUNTS: { main } }), reject,
    }));
    const r = room({ storeOptions: { catalog: TWO_ACCOUNTS, settings } });
    t.after(() => r.controls.destroy());
    await opened(r);
    replies.shift().pin('home');
    await flush();
    assert.deepEqual([r.reads.settings, supports(r).ultrafast], [1, 'listed']);
    assert.match(means(r), /^Pinned account home · /);

    // An earlier read (for example, a binding retry) has already sampled home. The other window moves only the pin.
    await r.press(r.modelHead);
    const old = r.store.readConnections({ fresh: true });
    await flush();
    const stale = replies.shift();
    await opened(r);
    const sheet = r.sheet();
    const field = r.input();
    await r.type('astra');
    assert.deepEqual([r.reads.settings, supports(r).ultrafast, r.doc.activeElement], [2, 'unknown', field]);
    assert.match(means(r), /^Account not known · /);
    stale.pin('home');
    await flush();
    assert.deepEqual([r.reads.settings, supports(r).ultrafast], [3, 'unknown'], 'the older GET does not repaint home');
    replies.shift().pin('work');
    await old;
    assert.match(means(r), /^Pinned account work · /);
    assert.deepEqual([supports(r).fast, supports(r).ultrafast], ['listed', 'unknown']);
    assert.equal(r.value(), 'gpt-6-astra');
    assert.equal(r.sheet(), sheet);
    assert.equal(r.doc.activeElement, field);
    assert.equal(field.value, 'astra');
    r.controls.syncState(r.state());
    await flush();
    assert.equal(r.reads.settings, 3, 'typing and state paints do not refresh the pin');

    await r.press(r.modelHead);
    await opened(r);
    assert.match(means(r), /^Account not known · /, 'even a cached pin stays unconfirmed during the opening read');
    replies.shift().reject(new Error('offline'));
    await flush();
    assert.match(means(r), /^Account not known · /);
    assert.deepEqual([r.reads.settings, supports(r).fast, supports(r).ultrafast], [4, 'unknown', 'unknown'], 'a failed read does not restore work or retry');
});

test('a route proven to have only its ordinary service has no strip; an inherited or chosen tier stays in view and can be left', async () => {
    const onlyStandard = { ...CATALOG, model_sources: [{ ...CATALOG.model_sources[0], processingPreferences: ['standard'] }] };
    const plain = await opened(room({ tiers: { main: 'standard', default: '' }, storeOptions: { catalog: onlyStandard } }));
    assert.deepEqual([plain.strip().querySelector('.model-tier-row').hidden, offered(plain), plain.tierWord()], [true, [], ''], 'nothing to choose: no strip');
    plain.controls.destroy();
    // Main is on Fast: the follower inherits a wish its route does not serve. It is said, ringed, and can be overridden.
    const inherited = await opened(room({ tiers: { main: 'fast', default: 'standard' }, storeOptions: { catalog: onlyStandard } }));
    assert.deepEqual([inherited.strip().hidden, offered(inherited), inherited.tierView().ring, inherited.tierView().checked, inherited.tierWord()],
        [false, ['standard', 'fast'], ['fast'], [], 'Fast'], 'Default is not Standard');
    assert.equal(means(inherited), 'Account: Auto · Requests faster processing. It may cost more. Codex does not list Fast for gpt-6-astra: its calls may go as Standard.');
    await inherited.chooseTier('standard');
    await inherited.controls.pendingSave();
    assert.deepEqual([inherited.tierPosts(), offered(inherited), inherited.tierView().checked, inherited.tierView().reset],
        [[{ processing: 'standard', project_id: 'p7' }], ['standard'], ['standard'], true],
        'an explicit Standard is a choice, with Default beside it; the tier this route does not serve leaves with the wish for it');
    inherited.controls.destroy();
    // The room's own stored Flex on such a route is not wiped or hidden.
    const kept = await opened(room({ tier: 'economy', storeOptions: { catalog: onlyStandard } }));
    assert.deepEqual([offered(kept), kept.tierView().checked, supports(kept).economy, kept.tierWord()], [['economy', 'standard'], ['economy'], 'unlisted', 'Flex']);
    kept.controls.destroy();
});

test('Main and a room can request Standard over a workspace default even when their key lists only Standard', async () => {
    const options = { main: GLM, tiers: { main: '', default: '' }, storeOptions: {
        catalog: { ...CATALOG, api_sources: [{ id: 'openrouter', processing_transport: ['standard', 'economy', 'fast', 'ultrafast'] }] },
        processing: (value) => ({ value, processing: { modes: ['standard'], complete: true, endpoints: [] } }),
    } };
    for (const projectId of ['', 'p7']) {
        const r = await opened(room({ ...options, projectId }));
        try {
            assert.deepEqual([offered(r), r.tierView().checked, r.tierView().reset], [['standard'], [], false]);
            assert.match(means(r), /No tier requested.*OpenRouter may apply a workspace default/);
            await r.chooseTier('standard');
            await r.controls.pendingSave();
            assert.deepEqual([offered(r), r.tierView().checked, r.tierView().reset, r.tierWord()], [['standard'], ['standard'], true, '']);
            await r.chooseTier('');
            await r.controls.pendingSave();
            assert.deepEqual([offered(r), r.tierView().checked, r.tierView().reset], [['standard'], [], false]);
            assert.deepEqual(r.tierPosts(), ['standard', ''].map((processing) => ({ processing, ...(projectId ? { project_id: projectId } : MAIN_CHAT) })));
        } finally { r.controls.destroy(); }
    }
});

test('a key model\'s own endpoints are read for the route the sheet is on, when it opens or that route changes, never for the list\'s rows', async () => {
    const tiersOf = { [GLM]: ['standard', 'fast'], [KIMI]: ['standard', 'economy', 'fast'] };
    const processing = (value) => ({ value, processing: { modes: tiersOf[value], complete: true, endpoints: [
        { tag: 'a', mode: 'standard', price: { input: 1, output: 4 } }, { tag: 'a:fast', service_tier: 'priority', mode: 'fast', price: { input: 2, output: 8 } },
        { tag: 'b:fast', service_tier: 'priority', mode: 'fast', price: { input: 2, output: 8 } }] } });
    const r = room({ choice: { kind: 'model', model: GLM, use_local: false }, storeOptions: { recents: [route(KIMI), route('x-ai/grok-4.7')], processing } });
    assert.deepEqual(r.reads.processing, [], 'a closed capsule asks nothing');
    await opened(r);
    assert.deepEqual(r.reads.processing, [GLM, GLM], 'the open sheet\'s own route alone: asked, then asked again once Main\'s row pin read adopted the settings document and dropped the earlier answer (model_catalog_store detailEpoch); no recent, pinned or listed row');
    assert.deepEqual([offered(r), supports(r)], [['standard', 'fast'], { economy: 'unlisted', standard: 'listed', fast: 'listed', ultrafast: 'unlisted' }],
        'the whole endpoint list leaves Flex and Ultrafast out');
    await r.fire(r.strip(), 'focusin', { type: 'focusin', target: { closest: () => tierSegs(r).find((seg) => seg.dataset.tier === 'fast') } });
    assert.equal(means(r), 'Requests faster processing. It may cost more. Listed at $2 in / $8 out per 1M tokens.', 'what the tier is listed at, the same at every provider');
    r.controls.syncState(r.state());
    await flush();
    assert.deepEqual(r.reads.processing, [GLM, GLM], 'a state body and a repaint ask nothing again');
    // Another model is picked: the sheet closes with the pick; opened again it asks for the new route alone.
    await r.take(`route|${KIMI}`);
    await r.controls.pendingSave();
    await opened(r);
    assert.deepEqual([r.reads.processing, offered(r)], [[GLM, GLM, KIMI], ['economy', 'standard', 'fast']],
        'a reopen after an unchanged generation asks only the new route');
    r.controls.destroy();
    // A subscription route has no such read, and a failed one leaves the tiers unconfirmed, never Standard only.
    const codex = await opened(room({ storeOptions: { processing } }));
    assert.deepEqual(codex.reads.processing, []);
    codex.controls.destroy();
    const offline = await opened(room({ choice: { kind: 'model', model: GLM, use_local: false } }));
    assert.deepEqual([offline.reads.processing, offered(offline), supports(offline).fast], [[GLM, GLM], ['economy', 'standard', 'fast'], 'unknown']);
    assert.equal(means(offline), 'No tier requested. OpenRouter may apply a workspace default or another tier. Price unknown.');
    offline.controls.destroy();
});

test('a local Main takes what the local adapter can send: Fast is no new choice there, and an inherited one says it is not sent', async () => {
    const local = { provider_id: 'local', provider: 'Local', id: 'qwen3', name: 'qwen3', value: 'qwen3', use_local: true, processing_transport: ['standard'] };
    const r = await opened(room({ projectId: '', chatId: 1, main: 'qwen3', tiers: { main: 'fast', default: 'standard' },
        storeOptions: { catalog: { ...CATALOG, items: [...CATALOG.items, local] } } }));
    r.controls.syncState(r.state({ main_route: route('qwen3', true) }));
    await flush();
    assert.deepEqual([offered(r), supports(r).fast, r.tierView().checked, r.tierView().ring], [['standard', 'fast'], 'unlisted', [], ['fast']],
        'the tier it takes from Main stays in view to be left; nothing else is offered');
    assert.match(means(r), /does not send Fast\./);
    r.controls.destroy();
});

/* --- the choice a room remembers, and the new work a pick arms --- */

test('every room sheet — Main chat included — starts with Main\'s row, marked while following, and every other row is that route', async () => {
    const r = room({ tiers: { main: 'fast', default: 'standard' }, storeOptions: { recents: [route(GLM), route(ASTRA)], pins: [route(KIMI)] } });
    await r.open();
    assert.deepEqual(r.outline(), ['main *', LEAD, '§ Pinned', `route|${KIMI} +pin`, '§ Recent', `route|${ASTRA} -pin`, `route|${GLM} -pin`, 'sources']);
    r.controls.destroy();
    const own = room({ choice: { kind: 'model', model: SOL, use_local: false }, storeOptions: { recents: [route(GLM), route(SOL)] } });
    await own.open();
    assert.deepEqual(own.outline(), ['main', LEAD, '§ Recent', `route|${SOL} * -pin`, `route|${GLM} -pin`, 'sources'],
        'its own model is the marked row; the line says what it runs on');
    own.controls.destroy();
    const main = room({ projectId: '', chatId: 1, storeOptions: { recents: [route(GLM)] } });
    await main.open();
    assert.equal(main.sheet().getAttribute('aria-label'), 'Model for new work here and in new rooms');
    assert.deepEqual(main.outline(), ['main *', FOLLOWS, '§ Recent', `route|${ASTRA} -pin`, `route|${GLM} -pin`, 'sources']);
    main.controls.destroy();
    const chosen = room({ projectId: '', chatId: 1, choice: { kind: 'model', model: SOL, use_local: false } });
    await chosen.open();
    assert.deepEqual(chosen.outline(), ['main', '§ Recent', `route|${SOL} * -pin`, 'sources'], 'a detached Main chat offers Main\'s row to reunite in one tap');
    await chosen.take('main');
    assert.equal(await chosen.controls.model.pendingSave(), true);
    assert.deepEqual(chosen.modelPosts(), [{ kind: 'main', ...MAIN_CHAT }]);
    assert.equal(chosen.name(), 'Main');
    chosen.controls.destroy();
});

test('the sheet names where Main\'s model is set and its pinned account in Main\'s row in both rooms and Main chat', async () => {
    const pinned = { settings: { OUROBOROS_MODEL_ACCOUNTS: { main: 'work' } } };
    const unread = { settings: new Error('offline') };  // an account not read is never said as pinned, nor as Auto
    const facts = async (storeOptions, extra = {}) => {
        const r = room({ storeOptions, ...extra });
        await r.open();
        await flush();
        const said = r.rows().find((entry) => entry.key === 'main');
        r.controls.destroy();
        return [said.name, said.facts];
    };
    assert.deepEqual(await facts(pinned), ['Main', 'Follows Settings › Models · gpt-6-astra · account work']);
    assert.deepEqual(await facts(unread), ['Main', 'Follows Settings › Models · gpt-6-astra']);
    assert.deepEqual(await facts({}, { choice: { kind: 'model', model: SOL, use_local: false } }), ['Main', 'Follows Settings › Models · gpt-6-astra'],
        'a room on its own model says what following Main would run on');
    assert.deepEqual(await facts(pinned, { choice: { kind: 'model', model: SOL, use_local: false } }),
        ['Main', 'Follows Settings › Models · gpt-6-astra · account work'], 'and on which of Main\'s accounts, read for this sheet');
    assert.deepEqual(await facts(pinned, { projectId: '', chatId: 1, choice: { kind: 'model', model: SOL, use_local: false } }),
        ['Main', 'Follows Settings › Models · gpt-6-astra · account work'], 'and in a detached Main chat too');
    const lead = async (storeOptions) => {
        const r = room({ projectId: '', chatId: 1, storeOptions });
        await r.open();
        await flush();
        const [, second] = r.outline();
        r.controls.destroy();
        return second;
    };
    assert.equal(await lead(pinned), `lead: This model is set in Settings › Models, on its pinned account work. ${OWN_ROUTE}`);
    assert.equal(await lead(unread), FOLLOWS);
});

test('the account the window names is the one its file\'s recipient was read with, whatever Settings said earlier', async () => {
    const r = room({ storeOptions: { settings: { OUROBOROS_MODEL_ACCOUNTS: { main: 'work' } } } });
    const read = (account, word) => r.controls.syncState(r.state({ main_account: account, media_recipients: { [`${ASTRA}|0|main`]: word } }));
    const named = () => r.rows().find((entry) => entry.key === 'main').facts;
    read('work', 'w-work');
    await r.open();
    await flush();
    assert.equal(named(), 'Follows Settings › Models · gpt-6-astra · account work');
    read('home', 'w-home');  // another window moved Main's pin alone: the open sheet says so with the word
    assert.deepEqual([named(), r.controls.model.shownRoute().witness], ['Follows Settings › Models · gpt-6-astra · account home', 'w-home']);
    read('', 'w-auto');
    assert.deepEqual([named(), r.controls.model.shownRoute().witness], ['Follows Settings › Models · gpt-6-astra', 'w-auto']);
    read(undefined, 'w-older');  // an older host names no account: the settings read for this sheet do
    assert.equal(named(), 'Follows Settings › Models · gpt-6-astra · account work');
    r.controls.destroy();
});

test('the choice current now changes nothing: both a room and the Main chat keep following Main by Main\'s row', async () => {
    for (const [projectId, row] of [['p7', 'main'], ['', 'main']]) {
        const r = room({ projectId, storeOptions: { recents: [route(GLM)] } });
        await r.open();
        await r.take(row);
        assert.deepEqual([r.modelPosts(), r.sheet(), r.name(), r.el.dataset.own, r.newWork.armed()], [[], null, 'Main', 'false', null]);
        r.controls.destroy();
    }
    // Only Main's row (null) follows Main: invalid non-null picks save nothing in both rooms and Main chat.
    for (const projectId of ['p7', '']) {
        const r = room({ projectId, choice: { kind: 'model', model: SOL, use_local: false } });
        for (const none of [undefined, '', {}, { model: ' ' }]) r.controls.model.pick(none);
        assert.deepEqual([r.controls.model.hasPendingSave(), r.modelPosts()], [false, []]);
        r.controls.destroy();
    }
});

test('a room that follows Main pins the model it runs on: the choice is its own when Main moves, and the next message stays ordinary', async () => {
    const r = room();
    await r.open();
    await r.take(`route|${ASTRA}`);
    assert.equal(await r.controls.model.pendingSave(), true);
    assert.deepEqual(r.modelPosts(), [{ kind: 'model', model: ASTRA, use_local: false, project_id: 'p7' }]);
    assert.deepEqual([r.name(), r.value(), r.el.dataset.own, r.newWork.armed()], ['Codex', 'gpt-6-astra', 'true', null],
        'the same model: no new task is made of the next message');
    const pinned = { projects: [{ id: 'p7', model_choice: { kind: 'model', model: ASTRA, use_local: false }, processing_choice: '' }] };
    r.controls.syncState(r.state({ main_route: route(GLM), ...pinned }));
    assert.deepEqual([r.name(), r.value()], ['Codex', 'gpt-6-astra'], 'Main moved: the room stays');
    await r.open();
    assert.deepEqual(r.outline().slice(0, 4), ['main', LEAD, '§ Recent', `route|${ASTRA} * -pin`]);
    assert.equal(r.rows()[0].facts, 'Follows Settings › Models · glm-5.3');
    await r.take(`route|${ASTRA}`);
    assert.equal(r.modelPosts().length, 1, 'the choice it has now, pressed again, saves nothing');
    r.controls.destroy();
});

test('Main\'s row returns a room to following Main, live; only a change of model makes the next message a new task, by Main\'s model', async () => {
    const r = room({ choice: { kind: 'model', model: SOL, use_local: false } });
    await r.open();
    await r.take('main');
    assert.equal(await r.controls.model.pendingSave(), true);
    assert.deepEqual(r.modelPosts(), [{ kind: 'main', project_id: 'p7' }], 'the room alone: the Main chat and the role are not written');
    assert.deepEqual([r.name(), r.value(), r.el.dataset.own], ['Main', 'gpt-6-astra', 'false']);
    assert.deepEqual(r.newWork.armed(), { token: tokenOf('p7', 'main'), model: 'gpt-6-astra', changed: false });
    const followed = { projects: [{ id: 'p7', model_choice: { kind: 'main' }, processing_choice: '' }] };
    r.controls.syncState(r.state({ main_route: route(GLM), ...followed }));
    assert.deepEqual([r.name(), r.value()], ['Main', 'glm-5.3'], 'Main moved: the room follows');
    assert.deepEqual(r.newWork.armed(), { token: tokenOf('p7', 'main'), model: 'glm-5.3', changed: false }, 'the choice named is still to follow Main');
    // Back on the model the room had, the next message is an ordinary one again.
    r.controls.model.pick(route(SOL));
    await r.controls.model.pendingSave();
    assert.equal(r.newWork.armed(), null);
    r.controls.destroy();
    // Following Main on the model the room already had moves no model either.
    const same = room({ choice: { kind: 'model', model: ASTRA, use_local: false } });
    await same.open();
    await same.take('main');
    await same.controls.model.pendingSave();
    assert.deepEqual([same.modelPosts(), same.name(), same.newWork.armed()], [[{ kind: 'main', project_id: 'p7' }], 'Main', null]);
    // Another window moved the room meanwhile: following Main from there is another model.
    same.controls.syncState(same.state({ projects: [{ id: 'p7', model_choice: { kind: 'model', model: GLM, use_local: false }, processing_choice: '' }] }));
    await same.open();
    await same.take('main');
    await same.controls.model.pendingSave();
    assert.deepEqual(same.newWork.armed(), { token: tokenOf('p7', 'main'), model: 'gpt-6-astra', changed: false });
    same.controls.destroy();
});

test('a pick saves at once for its room, the Main chat\'s included, asks nothing and never writes Main', async () => {
    for (const projectId of ['p7', '']) {
        const r = room({ projectId, storeOptions: { recents: [route(GLM)] } });
        r.modelHead.isConnected = true;  // on the page: the focus can come back to it
        await r.open();
        let answer;
        r.modelAnswer.value = new Promise((resolve) => { answer = resolve; });
        await r.take(`route|${GLM}`);
        // Each save names its one scope: a room by its id, the Main chat by `scope` (a body with neither is an older
        // page's write of Main the role, which the host refuses).
        assert.deepEqual(r.modelPosts(), [{ kind: 'model', model: GLM, use_local: false, ...(projectId ? { project_id: projectId } : MAIN_CHAT) }]);
        assert.deepEqual([r.controls.hasPendingSave(), r.el.dataset.disabled, r.name(), r.asked], [true, 'true', 'Main', []],
            'unsaved, it is not shown as saved; no question stands before a pick');
        assert.equal(r.doc.activeElement, r.modelHead, 'the sheet closed with the pick, the focus is back on the capsule');
        r.controls.syncState(r.state());
        answer({ ok: true, project_id: projectId, model_choice: { kind: 'model', model: GLM, use_local: false },
            previous_model_choice: { kind: 'main' }, choice_token: tokenOf(projectId, GLM) });
        assert.equal(await r.controls.pendingSave(), true);
        assert.deepEqual([r.name(), r.value(), r.el.dataset.disabled, r.refreshes.at(-1)], ['OpenRouter', 'glm-5.3', 'false', true]);
        assert.equal(r.reads.recents, 2, 'the server wrote the act into the recents: they are read again');
        r.modelAnswer.value = null;
        await r.open();
        await r.take(`route|${GLM}`);
        assert.deepEqual([r.modelPosts().length, r.sheet()], [1, null], 'the chosen model again saves nothing');
        // It stays when Main moves: the choice is the room's until its owner changes it.
        const chosen = { model_choice: { kind: 'model', model: GLM, use_local: false }, processing_choice: '' };
        r.controls.syncState(r.state({ main_route: route(KIMI), ...(projectId ? { projects: [{ id: projectId, ...chosen }] } : { main_chat: chosen }) }));
        assert.deepEqual([r.name(), r.value()], ['OpenRouter', 'glm-5.3']);
        r.controls.destroy();
    }
});

test('a pick of another model arms this window\'s next message as new work, on the saved choice\'s token', async () => {
    const r = room({ storeOptions: { recents: [route(GLM), route(KIMI)] } });
    assert.equal(r.newWork.armed(), null, 'nothing picked: an ordinary message');
    await r.open();
    const before = r.armings.count;
    await r.take(`route|${GLM}`);
    await r.controls.pendingSave();
    assert.deepEqual(r.newWork.armed(), { token: tokenOf('p7', GLM), model: 'glm-5.3', changed: false });
    assert.ok(r.armings.count > before, 'the composer hears it: Send says so before the press');
    // Another pick moves the choice it names; the room it started from is still what it was before the first.
    await r.open();
    await r.take(`route|${KIMI}`);
    await r.controls.pendingSave();
    assert.deepEqual(r.newWork.armed(), { token: tokenOf('p7', KIMI), model: 'kimi-k3', changed: false });
    // The message goes out naming it: no later message names it too, until the host says how it took that one.
    const kimi = { token: tokenOf('p7', KIMI), model: 'kimi-k3', changed: false };
    r.newWork.sent('msg-0', tokenOf('p7', GLM));
    assert.deepEqual(r.newWork.armed(), kimi, 'a message that named an earlier choice is not this one\'s');
    r.newWork.sent('msg-1', kimi.token);
    assert.equal(r.newWork.armed(), null);
    r.newWork.settled('another', true);
    r.newWork.settled('another', false);
    r.newWork.refused('another');
    r.newWork.released('another');
    assert.equal(r.newWork.armed(), null, 'only that message\'s own word settles it');
    r.newWork.settled('msg-1', false);  // a Reply the host gave to its work: the choice is not spent
    assert.deepEqual(r.newWork.armed(), kimi);
    r.newWork.sent('msg-2', kimi.token);
    r.newWork.settled('msg-2', true);  // taken as new work
    assert.equal(r.newWork.armed(), null);
    r.newWork.settled('msg-2', false);
    assert.equal(r.newWork.armed(), null, 'a spent choice does not come back');
    r.controls.destroy();
});

/* A room on Sol whose window picked `first` and sent `msg-a` naming it; the host has not said how it took it. */
async function inFlight(first = GLM) {
    const r = room({ choice: { kind: 'model', model: SOL, use_local: false }, storeOptions: { recents: [route(GLM), route(KIMI), route(SOL)] } });
    const pick = async (model) => { await r.open(); await r.take(`route|${model}`); await r.controls.pendingSave(); };
    const armed = (model) => ({ token: tokenOf('p7', model), model: model.split(/[/=]/).pop(), changed: false });
    await pick(first);
    r.newWork.sent('msg-a', tokenOf('p7', first));
    assert.equal(r.newWork.armed(), null);
    return { r, pick, armed };
}

test('a pick made while an earlier message waits for the host\'s word is its own choice: that word never takes it', async () => {
    // Taken as new work, the room stands on the first choice: the later pick still starts its own, and a return to
    // the first is an ordinary message of the room as it is now.
    const spent = await inFlight();
    await spent.pick(KIMI);
    assert.deepEqual(spent.r.newWork.armed(), spent.armed(KIMI));
    spent.r.newWork.settled('msg-a', true);
    assert.deepEqual(spent.r.newWork.armed(), spent.armed(KIMI), 'the first message\'s success spends its own choice alone');
    await spent.pick(GLM);
    assert.equal(spent.r.newWork.armed(), null, 'back on the model the new work took');
    spent.r.controls.destroy();
    // Given to a work as its Reply, nothing started on the first choice: the room is where it was before both picks.
    const kept = await inFlight();
    await kept.pick(KIMI);
    kept.r.newWork.settled('msg-a', false);
    assert.deepEqual(kept.r.newWork.armed(), kept.armed(KIMI));
    await kept.pick(GLM);
    assert.deepEqual(kept.r.newWork.armed(), kept.armed(GLM), 'the first choice was never used: a pick of it is a new task again');
    await kept.pick(SOL);
    assert.equal(kept.r.newWork.armed(), null, 'and the model the room had is an ordinary message');
    kept.r.controls.destroy();
    // The later pick returned to what the room had: once the first message proves unspent, nothing is armed.
    const back = await inFlight();
    await back.pick(SOL);
    assert.deepEqual(back.r.newWork.armed(), back.armed(SOL), 'while the first is read as taken, Sol is another model');
    back.r.newWork.settled('msg-a', false);
    assert.equal(back.r.newWork.armed(), null);
    back.r.controls.destroy();
    // Refused because the choice changed: nothing started on it and it does not wait; the later pick stands.
    const refused = await inFlight();
    await refused.pick(KIMI);
    refused.r.newWork.refused('msg-a');
    assert.deepEqual(refused.r.newWork.armed(), refused.armed(KIMI));
    await refused.pick(SOL);
    assert.equal(refused.r.newWork.armed(), null, 'the room never left Sol');
    refused.r.controls.destroy();
    const alone = await inFlight();
    alone.r.newWork.refused('msg-a');
    assert.equal(alone.r.newWork.armed(), null, 'a refused choice does not come back');
    alone.r.newWork.settled('msg-a', false);
    assert.equal(alone.r.newWork.armed(), null);
    alone.r.controls.destroy();
});

test('a copy the owner gave up frees its choice for the next message; a row that proves it taken still settles it', async () => {
    const given = await inFlight();
    given.r.newWork.released('msg-a');  // Discard, or its words went back to the composer
    assert.deepEqual(given.r.newWork.armed(), given.armed(GLM), 'the choice waits for a message again');
    given.r.newWork.released('msg-a');
    given.r.newWork.settled('msg-a', false);  // the row says a work took it as its Reply: it already waits
    assert.deepEqual(given.r.newWork.armed(), given.armed(GLM));
    given.r.controls.destroy();
    // History later shows the given-up message was taken as new work after all: its choice is spent.
    const taken = await inFlight();
    taken.r.newWork.released('msg-a');
    taken.r.newWork.settled('msg-a', true);
    assert.equal(taken.r.newWork.armed(), null);
    taken.r.newWork.settled('msg-a', false);
    assert.equal(taken.r.newWork.armed(), null, 'one word per message');
    taken.r.controls.destroy();
    // A pick made after the give-up is its own choice there too; the late word only moves what it started from.
    const later = await inFlight();
    later.r.newWork.released('msg-a');
    await later.pick(KIMI);
    later.r.newWork.settled('msg-a', true);
    assert.deepEqual(later.r.newWork.armed(), later.armed(KIMI));
    await later.pick(GLM);
    assert.equal(later.r.newWork.armed(), null, 'the room stands on the model the taken message started');
    later.r.controls.destroy();
    // The next message names the freed choice again: the first message's late word is not about it.
    const again = await inFlight();
    again.r.newWork.released('msg-a');
    again.r.newWork.sent('msg-b', tokenOf('p7', GLM));
    again.r.newWork.settled('msg-a', false);
    assert.equal(again.r.newWork.armed(), null, 'msg-b still waits for its own word');
    again.r.newWork.settled('msg-b', false);
    assert.deepEqual(again.r.newWork.armed(), again.armed(GLM));
    again.r.controls.destroy();
    // A pick made while the given-up message flew was read from its choice; given up, it is read from the room as it was.
    const during = await inFlight();
    await during.pick(SOL);
    during.r.newWork.released('msg-a');
    assert.equal(during.r.newWork.armed(), null, 'Sol is what the room had');
    during.r.controls.destroy();
});

test('a later pick that armed nothing is still the room\'s choice when the earlier message lands; that message never comes back over it', async () => {
    // A room on Sol follows Main (Astra) and sends a message naming that choice; while it flies, the room pins Astra,
    // the model it follows: the same model, so nothing is armed. Given to a work, or refused, the message leaves the
    // room off Sol on the later choice, which the next message starts on; taken as new work, Astra runs already.
    for (const [word, armed] of [['released', true], ['settled', true], ['refused', true], ['spent', false]]) {
        const r = room({ choice: { kind: 'model', model: SOL, use_local: false }, storeOptions: { recents: [route(ASTRA)] } });
        await r.open();
        await r.take('main');
        await r.controls.pendingSave();
        r.newWork.sent('msg-a', tokenOf('p7', 'main'));
        await r.open();
        await r.take(`route|${ASTRA}`);
        await r.controls.pendingSave();
        assert.equal(r.newWork.armed(), null, 'pinning the model it follows moves no model');
        if (word === 'spent') r.newWork.settled('msg-a', true);
        else if (word === 'settled') r.newWork.settled('msg-a', false);
        else r.newWork[word]('msg-a');
        assert.deepEqual(r.newWork.armed(), armed ? { token: tokenOf('p7', ASTRA), model: 'gpt-6-astra', changed: false } : null, word);
        r.controls.destroy();
    }
});

test('the earlier message\'s word that comes while the later pin still saves arms as it does after the pin\'s answer', async () => {
    // The same room and picks as above, the other order: the host's word on the message comes before the pin's answer,
    // which then arms from what the room stood on, never from the message's choice it read when the pin was pressed.
    for (const [word, armed] of [['released', true], ['settled', true], ['refused', true], ['spent', false]]) {
        const r = room({ choice: { kind: 'model', model: SOL, use_local: false }, storeOptions: { recents: [route(ASTRA)] } });
        await r.open();
        await r.take('main');
        await r.controls.pendingSave();
        r.newWork.sent('msg-a', tokenOf('p7', 'main'));
        let answer;
        r.modelAnswer.value = new Promise((resolve) => { answer = resolve; });
        await r.open();
        await r.take(`route|${ASTRA}`);
        assert.equal(r.controls.hasPendingSave(), true);
        if (word === 'spent') r.newWork.settled('msg-a', true);
        else if (word === 'settled') r.newWork.settled('msg-a', false);
        else r.newWork[word]('msg-a');
        answer({ ok: true, project_id: 'p7', model_choice: { kind: 'model', model: ASTRA, use_local: false }, choice_token: tokenOf('p7', ASTRA) });
        assert.equal(await r.controls.pendingSave(), true);
        assert.deepEqual(r.newWork.armed(), armed ? { token: tokenOf('p7', ASTRA), model: 'gpt-6-astra', changed: false } : null, word);
        r.controls.destroy();
    }
});

test('back on Sol through a pin of the model it followed, the room never left Sol unless the message started work', async () => {
    // Sol, Main's row (Astra), a message naming it, Astra pinned (the same model: nothing armed), then Sol again. Given
    // to a work, given up or refused, nothing started on Astra: Sol is an ordinary message. Taken as new work, it is not.
    for (const [word, armed] of [['released', false], ['settled', false], ['refused', false], ['spent', true]]) {
        const r = room({ choice: { kind: 'model', model: SOL, use_local: false }, storeOptions: { recents: [route(ASTRA), route(SOL)] } });
        await r.open();
        await r.take('main');
        await r.controls.pendingSave();
        r.newWork.sent('msg-a', tokenOf('p7', 'main'));
        for (const model of [ASTRA, SOL]) {
            await r.open();
            await r.take(`route|${model}`);
            await r.controls.pendingSave();
        }
        assert.deepEqual(r.newWork.armed(), { token: tokenOf('p7', SOL), model: 'gpt-6.1-sol', changed: false },
            'while the message is read as taken, Sol is another model than Astra');
        if (word === 'spent') r.newWork.settled('msg-a', true);
        else if (word === 'settled') r.newWork.settled('msg-a', false);
        else r.newWork[word]('msg-a');
        assert.deepEqual(r.newWork.armed(), armed ? { token: tokenOf('p7', SOL), model: 'gpt-6.1-sol', changed: false } : null, word);
        r.controls.destroy();
    }
});

test('work that followed Main runs on Main wherever it went: a later pick is judged against Main as it is now', async () => {
    // Work admitted while the room followed Main follows it live (route_choice: a recorded follow re-reads Main's route
    // on each call). After Main moved to Kimi that work runs on Kimi: Kimi as the room's own model moves nothing, and
    // Astra, the model the room ran on before its first pick, is another model than that work's.
    for (const [back, armed] of [[KIMI, null], [ASTRA, 'gpt-6-astra']]) {
        const r = room({ storeOptions: { recents: [route(GLM), route(KIMI), route(ASTRA)] } });
        await r.open();
        await r.take(`route|${GLM}`);
        await r.controls.pendingSave();
        r.controls.syncState(r.state({ main_route: route(KIMI),
            projects: [{ id: 'p7', model_choice: { kind: 'model', model: GLM, use_local: false }, processing_choice: '' }] }));
        await r.open();
        await r.take(`route|${back}`);
        await r.controls.pendingSave();
        assert.deepEqual(r.newWork.armed(), armed && { token: tokenOf('p7', back), model: armed, changed: false }, back);
        r.controls.destroy();
    }
});

test('Main moving while a room\'s pick still saves is read at once: the pick is judged against Main as it is by then', async () => {
    // A room following Main (Astra) picks GLM; before the answer comes, Main moves to Kimi. The body's room row still
    // names the follow, which the save answers for, but Main is read: work that followed Main runs on Kimi now, so
    // Kimi as the room's own model moves nothing.
    const r = room({ storeOptions: { recents: [route(GLM), route(KIMI), route(ASTRA)] } });
    let answer;
    r.modelAnswer.value = new Promise((resolve) => { answer = resolve; });
    await r.open();
    await r.take(`route|${GLM}`);
    r.controls.syncState(r.state({ main_route: route(KIMI) }));
    assert.deepEqual([r.controls.hasPendingSave(), r.name(), r.value()], [true, 'Main', 'kimi-k3'], 'Main read while the pick saves');
    answer();  // the writer's own echo of the pick
    assert.equal(await r.controls.pendingSave(), true);
    assert.deepEqual([r.value(), r.newWork.armed()], ['glm-5.3', { token: tokenOf('p7', GLM), model: 'glm-5.3', changed: false }]);
    await r.open();
    await r.take(`route|${KIMI}`);
    await r.controls.pendingSave();
    assert.equal(r.newWork.armed(), null, 'the model the room\'s work runs on now: an ordinary message');
    r.controls.destroy();
    // A room on its own Sol is judged by Sol whatever Main does meanwhile: Kimi is another model, Sol the one it had.
    const own = room({ choice: { kind: 'model', model: SOL, use_local: false }, storeOptions: { recents: [route(GLM), route(KIMI), route(SOL)] } });
    let reply;
    own.modelAnswer.value = new Promise((resolve) => { reply = resolve; });
    await own.open();
    await own.take(`route|${GLM}`);
    own.controls.syncState(own.state({ main_route: route(KIMI) }));
    reply();
    await own.controls.pendingSave();
    assert.equal(own.value(), 'glm-5.3', 'the body read during the save never put the room back on Sol');
    for (const [model, armed] of [[KIMI, { token: tokenOf('p7', KIMI), model: 'kimi-k3', changed: false }], [SOL, null]]) {
        await own.open();
        await own.take(`route|${model}`);
        await own.controls.pendingSave();
        assert.deepEqual(own.newWork.armed(), armed, model);
    }
    own.controls.destroy();
});

test('a Reply that lands after Main moved never changes what a later pick already said', async () => {
    // Sol, Main's row (Astra), a message naming it, Astra pinned (the model it follows: nothing armed), Main moves to
    // Kimi, then Sol again. Given to a work as its Reply, that message started nothing: told before the last pick, the
    // room never left Sol. Told while that pick saves or after it, Sol was picked over the room's saved Astra and stays a
    // new task. Taken as new work, Sol is another model in every order.
    const onSol = { token: tokenOf('p7', SOL), model: 'gpt-6.1-sol', changed: false };
    for (const spent of [false, true]) {
        for (const when of ['before', 'during', 'after']) {
            const r = room({ choice: { kind: 'model', model: SOL, use_local: false }, storeOptions: { recents: [route(ASTRA), route(SOL)] } });
            const word = (now) => { if (now === when) r.newWork.settled('msg-a', spent); };
            await r.open();
            await r.take('main');
            await r.controls.pendingSave();
            r.newWork.sent('msg-a', tokenOf('p7', 'main'));
            await r.open();
            await r.take(`route|${ASTRA}`);
            await r.controls.pendingSave();
            assert.equal(r.newWork.armed(), null, 'pinning the model it follows moves no model');
            r.controls.syncState(r.state({ main_route: route(KIMI),
                projects: [{ id: 'p7', model_choice: { kind: 'model', model: ASTRA, use_local: false }, processing_choice: '' }] }));
            word('before');
            let answer;
            r.modelAnswer.value = new Promise((resolve) => { answer = resolve; });
            await r.open();
            await r.take(`route|${SOL}`);
            word('during');
            answer();  // the writer's own echo of the pick
            await r.controls.pendingSave();
            word('after');
            assert.deepEqual(r.newWork.armed(), !spent && when === 'before' ? null : onSol,
                `${spent ? 'taken as new work' : 'given to a work'}, ${when} the pick`);
            r.controls.destroy();
        }
    }
});

test('Main\'s local model is one model by any spelling: following it from the room\'s own copy of it moves nothing', async () => {
    // A room registered while Main ran locally holds the local lane as the server stored it (`qwen3` for Main's
    // `qwen3 (local)`; the configured model's catalog name for a subscription's route with its Local box), while Main's
    // published route keeps its own spelling. Both run the configured local model.
    for (const [own, main] of [['qwen3', route('qwen3 (local)', true)], ['qwen3-8b-q4_k_m.gguf', route(SOL, true)]]) {
        const r = room({ choice: { kind: 'model', model: own, use_local: true } });
        r.controls.syncState(r.state({ main_route: main }));
        await r.open();
        await r.take('main');
        await r.controls.pendingSave();
        assert.deepEqual([r.modelPosts(), r.newWork.armed()], [[{ kind: 'main', project_id: 'p7' }], null], own);
        r.controls.destroy();
    }
    // Main's Local box cleared later: Main runs the subscription, so following it from the room's local model moves one.
    const r = room({ choice: { kind: 'model', model: 'qwen3-8b-q4_k_m.gguf', use_local: true } });
    r.controls.syncState(r.state({ main_route: route(SOL) }));
    await r.open();
    await r.take('main');
    await r.controls.pendingSave();
    assert.deepEqual(r.newWork.armed(), { token: tokenOf('p7', 'main'), model: 'gpt-6.1-sol', changed: false });
    r.controls.destroy();
});

test('a room following a Main on a subscription with its Local box pins the configured local model, the id a new room starts on', async () => {
    // Main's route keeps the subscription's id while the local lane runs the configured model; no choice can save
    // that pair, so the row the room stands on names the catalog's local model, as registration does.
    const GGUF = 'qwen3-8b-q4_k_m.gguf';
    const local = { provider_id: 'local', provider: 'Local', id: GGUF, name: GGUF, value: GGUF, use_local: true };
    const onLocal = (catalog, projectId = 'p7') => room({ projectId, chatId: projectId ? 7 : 1, main: SOL,
        storeOptions: { catalog, settings: { USE_LOCAL_MAIN: true } } });
    const r = onLocal({ ...CATALOG, items: [...CATALOG.items, local] });
    r.controls.syncState(r.state({ main_route: route(SOL, true) }));
    await r.open();
    const keys = () => r.rows().map((row) => row.key);
    assert.deepEqual([keys().includes(`local|${GGUF}`), keys().includes(`local|${SOL}`)], [true, false]);
    await r.take(`local|${GGUF}`);
    await r.controls.pendingSave();
    assert.deepEqual([r.modelPosts(), r.newWork.armed()], [[{ kind: 'model', model: GGUF, use_local: true, project_id: 'p7' }], null],
        'the lane it ran on: no new work');
    r.controls.destroy();
    // A catalog that lists no local model offers no row for the lane: nothing names the pair.
    const unlisted = onLocal(CATALOG);
    unlisted.controls.syncState(unlisted.state({ main_route: route(SOL, true) }));
    await unlisted.open();
    assert.equal(unlisted.rows().some((row) => row.key === `local|${SOL}`), false);
    unlisted.controls.destroy();
    // The Main chat stands on Main's row while following; pressing local|GGUF pins it as the chat's own model
    // without arming new work (same lane as Main), and its Pin saves that pair.
    const listed = { ...CATALOG, items: [...CATALOG.items, local] };
    const pinned = onLocal(listed, '');
    pinned.controls.syncState(pinned.state({ main_route: route(SOL, true) }));
    await pinned.open();
    assert.deepEqual(pinned.rows().filter((row) => row.key.startsWith('local|')).map((row) => [row.key, row.selected]),
        [[`local|${GGUF}`, false]]);
    await pinned.pin(`local|${GGUF}`);
    await flush();
    assert.deepEqual([pinned.pinWrites, pinned.modelPosts()], [[{ model_pins: { pin: [route(GGUF, true)] } }], []]);
    pinned.controls.destroy();
    const chat = onLocal(listed, '');
    chat.controls.syncState(chat.state({ main_route: route(SOL, true) }));
    await chat.open();
    await chat.take(`local|${GGUF}`);
    await chat.controls.pendingSave();
    assert.deepEqual([chat.modelPosts(), chat.newWork.armed(), chat.name()],
        [[{ kind: 'model', model: GGUF, use_local: true, ...MAIN_CHAT }], null, 'Local']);
    chat.controls.destroy();
});

// Main's published route states its lane (`main_route.use_local`, its Local box), and a network id may itself end in
// ` (local)`: under an unticked box such a headed id runs on the network, never on the configured local model.
const LABELLED_NETWORK = 'openai-compatible@work::my/model (local)';
const LOCAL_GGUF = 'qwen3-8b-q4_k_m.gguf';
const WITH_LOCAL = { ...CATALOG, items: [...CATALOG.items,
    { provider_id: 'local', provider: 'Local', id: LOCAL_GGUF, name: LOCAL_GGUF, value: LOCAL_GGUF, use_local: true }] };

test('a room following a Main on a network id that ends in ` (local)` stands on that route, and pinning it moves no model', async () => {
    const r = room({ main: LABELLED_NETWORK, storeOptions: { catalog: WITH_LOCAL } });
    await r.open();
    assert.equal(r.rows()[1].key, `route|${LABELLED_NETWORK}`, 'Recent names the model the room runs on now');
    await r.take(`route|${LABELLED_NETWORK}`);
    await r.controls.pendingSave();
    assert.deepEqual([r.modelPosts(), r.newWork.armed()],
        [[{ kind: 'model', model: LABELLED_NETWORK, use_local: false, project_id: 'p7' }], null], 'Main\'s pair, kept: no new work');
    r.controls.destroy();
});

test('from a Main on such a network id the configured local model is another model: picking it makes the next message a new task', async () => {
    const r = room({ main: LABELLED_NETWORK, storeOptions: { catalog: WITH_LOCAL, recents: [route(LOCAL_GGUF, true)] } });
    await r.open();
    await r.take(`local|${LOCAL_GGUF}`);
    await r.controls.pendingSave();
    assert.deepEqual([r.modelPosts(), r.newWork.armed()?.token],
        [[{ kind: 'model', model: LOCAL_GGUF, use_local: true, project_id: 'p7' }], tokenOf('p7', LOCAL_GGUF)]);
    r.controls.destroy();
});

test('the old unheaded spelling of a local Main keeps its label\'s lane under an unticked box: a follower stands on the local model', async () => {
    // `qwen3 (local)` saved before Main had its Local box, as the host still reads it for a room it registers
    // (`owner_effort._effective_main_route`); only a headed id ending so is a network id.
    const r = room({ main: 'qwen3 (local)', storeOptions: { catalog: WITH_LOCAL } });
    await r.open();
    assert.equal(r.rows()[1].key, `local|${LOCAL_GGUF}`);
    await r.take(`local|${LOCAL_GGUF}`);
    await r.controls.pendingSave();
    assert.deepEqual([r.modelPosts(), r.newWork.armed()],
        [[{ kind: 'model', model: LOCAL_GGUF, use_local: true, project_id: 'p7' }], null], 'the lane it ran on: no new work');
    r.controls.destroy();
});

test('back on the model the room had, the next message is an ordinary one again', async () => {
    const r = room({ choice: { kind: 'model', model: SOL, use_local: false }, storeOptions: { recents: [route(GLM), route(SOL)] } });
    await r.open();
    await r.take(`route|${GLM}`);
    await r.controls.pendingSave();
    assert.equal(r.newWork.armed().token, tokenOf('p7', GLM));
    await r.open();
    await r.take(`route|${SOL}`);
    await r.controls.pendingSave();
    assert.deepEqual([r.modelPosts().length, r.value(), r.newWork.armed()], [2, 'gpt-6.1-sol', null], 'the room is as it was');
    r.controls.destroy();
    // Both a Project room and the Main chat that followed Main come back either by Main's row (following again) or by
    // the model Main ran on (which becomes its own without arming new work).
    const MAIN_MODEL = `route|${ASTRA}`;
    for (const [projectId, row, said] of [['p7', 'main', ['Main', 'false', undefined]], ['p7', MAIN_MODEL, ['Codex', 'true', undefined]],
        ['', 'main', ['Main', 'false', undefined]], ['', MAIN_MODEL, ['Codex', 'true', undefined]]]) {
        const follower = room({ projectId, storeOptions: { recents: [route(GLM), route(ASTRA)] } });
        await follower.open();
        await follower.take(`route|${GLM}`);
        await follower.controls.pendingSave();
        assert.equal(follower.newWork.armed().token, tokenOf(projectId, GLM));
        await follower.open();
        await follower.take(row);
        await follower.controls.pendingSave();
        assert.deepEqual(follower.modelPosts().at(-1), { ...(row === 'main' ? { kind: 'main' } : { kind: 'model', model: ASTRA, use_local: false }),
            ...(projectId ? { project_id: projectId } : MAIN_CHAT) });
        assert.deepEqual([follower.name(), follower.el.dataset.own, follower.newWork.armed()?.token], said);
        follower.controls.destroy();
    }
});

test('a refused pick arms nothing, and an answer without a token is no word to send on', async () => {
    const r = room({ storeOptions: { recents: [route(GLM)] } });
    await r.open();
    r.modelAnswer.value = Promise.reject(new Error('Not a model route'));
    const pressed = r.take(`route|${GLM}`);
    const send = r.controls.model.pendingSave();  // Send asks while the save is out
    await pressed;
    assert.equal(await send, false);
    assert.deepEqual([r.newWork.armed(), r.name()], [null, 'Main']);
    r.modelAnswer.value = { ok: true, project_id: 'p7', model_choice: { kind: 'model', model: GLM, use_local: false } };
    await r.open();
    await r.take(`route|${GLM}`);
    await r.controls.pendingSave();
    assert.deepEqual([r.value(), r.newWork.armed()], ['glm-5.3', null], 'saved, and the next message is an ordinary one');
    r.controls.destroy();
});

test('another window\'s pick voids the one made here: it is said as changed, never sent on, and dropped once told', async () => {
    const r = room({ storeOptions: { recents: [route(GLM)] } });
    await r.open();
    await r.take(`route|${GLM}`);
    await r.controls.pendingSave();
    const before = r.armings.count;
    r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'model', model: KIMI, use_local: false }, processing_choice: '' }] }));
    assert.deepEqual([r.value(), r.newWork.armed()], ['kimi-k3', { token: tokenOf('p7', GLM), model: 'glm-5.3', changed: true }],
        'the capsule shows what is saved now; the pick made here still names its own choice');
    assert.ok(r.armings.count > before);
    r.newWork.drop();
    assert.equal(r.newWork.armed(), null);
    // A pick made while the overtaken one still stands unsaid starts from the room as the other window left it: back
    // on the model this window began from is a pick of another model there, never a return to an ordinary message.
    const again = room({ storeOptions: { recents: [route(GLM), route(ASTRA)] }, choice: { kind: 'model', model: ASTRA, use_local: false } });
    await again.open();
    await again.take(`route|${GLM}`);
    await again.controls.pendingSave();
    again.controls.syncState(again.state({ projects: [{ id: 'p7', model_choice: { kind: 'model', model: KIMI, use_local: false }, processing_choice: '' }] }));
    assert.equal(again.newWork.armed().changed, true);
    await again.open();
    await again.take(`route|${ASTRA}`);
    await again.controls.pendingSave();
    assert.deepEqual(again.newWork.armed(), { token: tokenOf('p7', ASTRA), model: 'gpt-6-astra', changed: false });
    again.controls.destroy();
    // Its own tier moving there is no change of the choice.
    const tiered = room({ storeOptions: { recents: [route(GLM)] } });
    await tiered.open();
    await tiered.take(`route|${GLM}`);
    await tiered.controls.pendingSave();
    tiered.controls.syncState(tiered.state({ projects: [{ id: 'p7', model_choice: { kind: 'model', model: GLM, use_local: false }, processing_choice: 'fast' }] }));
    assert.equal(tiered.newWork.armed().changed, false);
    for (const made of [r, tiered]) made.controls.destroy();
});

test('two saved choices are one when both follow Main or both name the same route', () => {
    const glm = { kind: 'model', model: GLM, use_local: false };
    assert.deepEqual([sameChoice({ kind: 'main' }, { kind: 'main' }), sameChoice(glm, { ...glm }), sameChoice(glm, { kind: 'main' }),
        sameChoice(glm, { ...glm, use_local: true }), sameChoice(glm, { kind: 'model', model: KIMI, use_local: false }), sameChoice(null, glm)],
    [true, true, false, false, false, false]);
});

test('the Main chat\'s tier is its own like a room\'s; Ultrafast asks first there, and a cancel writes nothing', async () => {
    const r = await opened(room({ projectId: '', chatId: 1, tiers: { main: 'fast', default: 'standard' }, storeOptions: { catalog: TWO_ACCOUNTS } }));
    assert.deepEqual([r.tierView().checked, r.tierView().ring], [[], ['fast']], 'no tier of its own: Main\'s, as a follower');
    // A new room copies the Main chat's visible ordinary tier once (including inherited Fast from Main; never Ultrafast).
    assert.equal(r.tierView().scope, 'Default · Fast as Main · for new work here and its new subagents without their own tier, only on this connection. A new room copies it. Running work keeps its tier.');
    await r.chooseTier('standard');
    await r.controls.pendingSave();
    assert.equal(r.tierView().scope, 'Standard · for new work here and its new subagents without a tier of their own; a new room copies it, running work keeps its own');
    assert.deepEqual([r.tierPosts(), r.asked, r.modelPosts(), r.newWork.armed()], [[{ processing: 'standard', ...MAIN_CHAT }], [], [], null],
        'its own setting, named as the Main chat\'s; no question, no model, no new work');
    assert.deepEqual([r.tierView().checked, r.store.tiers().main, Boolean(r.sheet())], [['standard'], 'fast', true],
        'Main the role\'s own tier is not this one');
    // Ultrafast: asked first, for the route and account the sheet shows.
    r.confirmed.value = false;
    await r.chooseTier('ultrafast');
    await r.controls.pendingSave();
    assert.deepEqual([r.asked.length, r.tierPosts().length, r.tierWord()], [1, 1, ''], 'a cancel writes nothing');
    assert.deepEqual([r.asked[0].model, r.asked[0].source, r.asked[0].follows, r.asked[0].account],
        ['gpt-6-astra', 'Codex · Account: Auto', 'auto', ''], 'Auto is said as Auto, its source\'s pool: no one account is named for it');
    r.confirmed.value = true;
    await r.open();
    await r.chooseTier('ultrafast');
    await r.controls.pendingSave();
    // The write names what was asked about, by name: the model, its locality and the profile ('' on Auto). The
    // host saves the tier for that route and answers on it alone.
    assert.deepEqual([r.asked.length, r.tierPosts().at(-1), r.tierWord()],
        [2, { processing: 'ultrafast', ...MAIN_CHAT, confirmed: { model: ASTRA, use_local: false, account: '' } }, 'Ultrafast']);
    await r.open();  // the question closed the sheet
    // New work carries the confirmation; the sheet describes its destination, not later picks in the room.
    assert.equal(r.tierView().scope, 'Ultrafast · for new work here, on calls to this model through the confirmed destination; no new room copies it, running work keeps its own');
    r.controls.destroy();
    // While the chat follows Main, the route asked about is Main's own, its pinned profile included: by its name
    // alone. The catalog's reading of who is signed in to it (TWO_ACCOUNTS names a store and fingerprints) is
    // neither asked about nor sent, and the profile that does not list Ultrafast may still be asked for.
    const pinned = await opened(room({ projectId: '', chatId: 1, storeOptions: { catalog: TWO_ACCOUNTS, settings: { OUROBOROS_MODEL_ACCOUNTS: { main: 'work' } } } }));
    await pinned.chooseTier('ultrafast');
    await pinned.controls.pendingSave();
    assert.deepEqual([pinned.asked.map((one) => [one.source, one.follows, one.account]), pinned.tierPosts()],
        [[['Codex · Pinned account work', 'profile', 'work']],
            [{ processing: 'ultrafast', ...MAIN_CHAT, confirmed: { model: ASTRA, use_local: false, account: 'work' } }]]);
    // A pinned profile alone carries the tier from the first call, whatever is chosen here later: its own words.
    await pinned.open();
    assert.equal(pinned.tierView().scope, 'Ultrafast · for new work here, on its own calls to this model and profile from the first one; no new room copies it, running work keeps its own');
    pinned.controls.destroy();
    // An account not read yet was not asked about: no question, no write.
    const unread = await opened(room({ projectId: '', chatId: 1, storeOptions: { catalog: TWO_ACCOUNTS, settings: new Error('offline') } }));
    await unread.chooseTier('ultrafast');
    await unread.controls.pendingSave();
    assert.deepEqual([unread.asked, unread.tierPosts()], [[], []]);
    assert.match(unread.toasts.at(-1)?.[0] || '', /account or this connection is not read yet/);
    unread.controls.destroy();
    // An API route names its connection's revision as the settings read it: the host compares it under its lock, so
    // the same model on a connection saved since then is not what was asked about.
    const OFFERS = { catalog: { ...CATALOG, api_sources: [{ id: 'openrouter', processing_transport: ['standard', 'economy', 'fast', 'ultrafast'] }] },
        processing: (value) => ({ value, processing: { modes: ['standard', 'ultrafast'], complete: true, endpoints: [] } }) };
    const keyed = await opened(room({ projectId: '', chatId: 1, main: GLM, storeOptions: { ...OFFERS,
        connections: [{ id: 'openrouter', configured: true, revision: 'openrouter#0123456789abcdef01234567' }] } }));
    await keyed.chooseTier('ultrafast');
    await keyed.controls.pendingSave();
    assert.deepEqual(keyed.tierPosts(), [{ processing: 'ultrafast', ...MAIN_CHAT, confirmed: { model: GLM, use_local: false, account: '',
        connection: 'openrouter#0123456789abcdef01234567' } }]);
    assert.deepEqual([keyed.asked[0].source, keyed.asked[0].follows], ['OpenRouter', 'api'], 'a key\'s connection has no name to follow');
    await keyed.open();
    assert.match(keyed.tierView().scope, /^Ultrafast · for new work here, on calls to this model through the confirmed destination; /);
    keyed.controls.destroy();
    // A connection the settings gave no revision for cannot be bound: nothing is asked, nothing written.
    const unbound = await opened(room({ projectId: '', chatId: 1, main: GLM, storeOptions: { ...OFFERS, connections: [{ id: 'openrouter', configured: true }] } }));
    await unbound.chooseTier('ultrafast');
    await unbound.controls.pendingSave();
    assert.deepEqual([unbound.asked, unbound.tierPosts()], [[], []]);
    assert.match(unbound.toasts.at(-1)?.[0] || '', /account or this connection is not read yet/);
    unbound.controls.destroy();
    // A room takes it without a question, as before.
    const own = await opened(room({ storeOptions: { catalog: TWO_ACCOUNTS } }));
    await own.chooseTier('ultrafast');
    await own.controls.pendingSave();
    assert.deepEqual([own.asked, own.tierPosts()], [[], [{ processing: 'ultrafast', project_id: 'p7' }]]);
    own.controls.destroy();
});

test('Ultrafast confirms the destination seen at the press even if another window keeps the model name', async (t) => {
    let confirm;
    const r = room({ projectId: '', chatId: 1, storeOptions: { catalog: TWO_ACCOUNTS },
        model: { askTier: () => new Promise((done) => { confirm = done; }) } });
    t.after(() => r.controls.destroy());
    const show = (target) => r.controls.syncState(r.state({ main_chat: { model_choice: { kind: 'main' },
        processing_choice: '', processing_target: target } }));
    show('before');
    await r.open();
    await r.chooseTier('ultrafast');
    await flush();
    const send = r.controls.pendingSave();
    show('after');
    confirm(true);
    assert.equal(await send, false);
    assert.deepEqual(r.tierPosts(), []);
    await r.open();
    r.tierAnswer.value = { ok: true, processing_choice: 'ultrafast', processing_target: 'after' };
    await r.chooseTier('ultrafast');
    await flush();
    confirm(true);
    assert.equal(await r.controls.pendingSave(), true);
    assert.deepEqual(r.tierPosts(), [{ ...MAIN_CHAT, processing: 'ultrafast', if_target: 'after',
        confirmed: { model: ASTRA, use_local: false, account: '' } }]);
    assert.equal(r.tierWord(), 'Ultrafast');
});

test('a saved Ultrafast that names another model or account reads Default in the Main chat, and the strip says why', async () => {
    const r = await opened(room({ projectId: '', chatId: 1, tiers: { main: 'fast', default: 'standard' }, storeOptions: { catalog: TWO_ACCOUNTS } }));
    // The host withholds it (new work now runs on another model or profile than it was saved for): Default.
    r.controls.syncState(r.state({ main_chat: { model_choice: { kind: 'main' }, processing_choice: '', processing_withheld: 'ultrafast' } }));
    assert.deepEqual([r.tierView().checked, r.tierView().ring], [[], ['fast']], 'Default, on Main\'s tier: never shown as Ultrafast');
    assert.notEqual(r.tierWord(), 'Ultrafast');
    assert.match(r.tierView().scope, /^Default · Fast as Main · Saved Ultrafast .*Default to clear it/);
    assert.equal(r.tierView().reset, true);
    // In force again (the route it names is the one new work runs on), it is Ultrafast with its own words.
    r.controls.syncState(r.state({ main_chat: { model_choice: { kind: 'main' }, processing_choice: 'ultrafast' } }));
    assert.equal(r.tierWord(), 'Ultrafast');
    assert.match(r.tierView().scope, /^Ultrafast · for new work here, on calls to this model through the confirmed destination; /);
    // A room reads only its own row.
    const own = await opened(room({ storeOptions: { catalog: TWO_ACCOUNTS } }));
    own.controls.syncState(own.state({ main_chat: { model_choice: { kind: 'main' }, processing_choice: '', processing_withheld: 'ultrafast' } }));
    assert.doesNotMatch(own.tierView().scope, /Saved Ultrafast/);
    for (const made of [r, own]) made.controls.destroy();
});

test('a window newer than its server sends the Main chat\'s choice nowhere: an older server would change Main the role', async () => {
    // An update not finished, or rolled back: the page is this version, the server an older one. Its state body
    // names Main's route but no `main_chat`, and it reads a write without a room as Main the role's own.
    const OLDER = { main_route: route(ASTRA), processing_tiers: STANDARD, projects: [] };
    const r = room({ projectId: '', chatId: 1, storeOptions: { recents: [route(GLM)], catalog: TWO_ACCOUNTS } });
    r.controls.syncState(OLDER);
    await r.open();
    await r.take(`route|${GLM}`);
    await r.controls.pendingSave();
    assert.deepEqual([r.modelPosts(), r.newWork.armed(), r.toasts.at(-1)?.[0]], [[], null, SERVER_OLDER],
        'nothing was sent, nothing is armed, and the owner is told what to do');
    await r.open();
    await r.chooseTier('fast');  // a press on the strip
    assert.equal(await r.controls.model.chooseTier('fast'), false, 'the tier path answers that nothing was saved');
    assert.deepEqual([r.tierPosts(), r.toasts.at(-1)?.[0]], [[], SERVER_OLDER]);
    // The server of this version answers: the same presses save, each naming the Main chat.
    r.controls.syncState(r.state());
    await r.take(`route|${GLM}`);
    await r.controls.pendingSave();
    assert.deepEqual(r.modelPosts(), [{ kind: 'model', model: GLM, use_local: false, ...MAIN_CHAT }]);
    assert.equal(r.newWork.armed().token, tokenOf('', GLM));
    // Rolled back under an armed pick: an older server takes no new task, so the next message is an ordinary one.
    r.controls.syncState(OLDER);
    assert.equal(r.newWork.armed(), null);
    r.controls.destroy();
    // Before any state body is read the server is not known: nothing is sent either, with its own words.
    const early = mountPair({ projectId: '', chatId: 1, subagents: true, model: { store: storeOf({ recents: [route(GLM)] }).store } });
    assert.equal(early.controls.model.pick(route(GLM)), undefined);
    assert.equal(await early.controls.model.chooseTier('fast'), false);
    assert.deepEqual([early.posts, early.toasts.map(([text]) => text)], [[], [CHAT_NOT_READ, CHAT_NOT_READ]]);
    early.controls.destroy();
    // A room's writes name their project, which every server version reads the same way: they are never held back.
    const own = room({ storeOptions: { recents: [route(GLM)] } });
    own.controls.syncState({ main_route: route(ASTRA), processing_tiers: STANDARD, projects: [{ id: 'p7', chat_id: 7, cognition: COGNITION, model_choice: { kind: 'main' } }] });
    await own.open();
    await own.take(`route|${GLM}`);
    await own.controls.pendingSave();
    assert.deepEqual(own.modelPosts(), [{ kind: 'model', model: GLM, use_local: false, project_id: 'p7' }]);
    own.controls.destroy();
});

test('the question before the Main chat\'s Ultrafast says what it follows, what it reaches and what the route says of it', async () => {
    const asked = [];
    const doc = { createElement: () => ({ dataset: {}, className: '', textContent: '' }) };
    const dialog = async (question) => {
        const lines = [];
        question.content.mount({ append: (...nodes) => lines.push(...nodes.map((node) => node.textContent)) });
        asked.push({ title: question.title, body: question.body, confirm: question.confirmLabel, lines });
        return true;
    };
    const about = { model: 'gpt-6-astra', explain: 'Requests the fastest processing.', dialog, doc };
    // A pinned profile: the tier follows its name, and the owner reads what a new sign-in there does before agreeing.
    assert.equal(await confirmChatUltrafast({ ...about, source: 'Codex · Pinned account work', follows: 'profile', account: 'work' }), true);
    const signIn = 'Ultrafast follows the profile work by its name, not the subscription signed in to it. After a new sign-in to that profile, later calls, in work already started too, can spend the new subscription’s quota or money.';
    assert.deepEqual(asked.pop(), { title: 'Ultrafast for new work', body: CHAT_ULTRAFAST_PROFILE_SCOPE, confirm: 'Use Ultrafast',
        lines: ['gpt-6-astra · Codex · Pinned account work', signIn, 'Requests the fastest processing.', 'What Ultrafast costs on this route is not known here.'] });
    // Its reach is said in profiles: this model on this profile alone, from the first call, never a fallback, another
    // model or profile given to the work, or its subagents; and a later choice here is new work's alone. "Another
    // account" is never said: a new sign-in to the same profile is another account, and it keeps the tier.
    assert.match(CHAT_ULTRAFAST_PROFILE_SCOPE, /requests Ultrafast from its first call, only on its own calls to this model on this profile\./);
    assert.match(CHAT_ULTRAFAST_PROFILE_SCOPE, /A call that goes anywhere else \(another model, another profile, a fallback\) and the work’s subagents take Default\./);
    assert.match(CHAT_ULTRAFAST_PROFILE_SCOPE, /Another model or tier chosen here later changes only work started after it: work already started keeps Ultrafast on this model and profile until you change its tier on its card\./);
    assert.match(CHAT_ULTRAFAST_PROFILE_SCOPE, /a new room does not copy Ultrafast/);
    assert.doesNotMatch(CHAT_ULTRAFAST_PROFILE_SCOPE, /account/);
    // Auto names no individual account: it is the source's pool.
    await confirmChatUltrafast({ ...about, source: 'Codex · Account: Auto', follows: 'auto' });
    assert.deepEqual(asked.pop(), { title: 'Ultrafast for new work', body: CHAT_ULTRAFAST_SCOPE, confirm: 'Use Ultrafast',
        lines: ['gpt-6-astra · Codex · Account: Auto', CHAT_ULTRAFAST_FOLLOWS.auto, 'Requests the fastest processing.', 'What Ultrafast costs on this route is not known here.'] });
    assert.match(CHAT_ULTRAFAST_FOLLOWS.auto, /^Auto is this source’s pool of accounts, not one account: /);
    assert.deepEqual(Object.keys(CHAT_ULTRAFAST_FOLLOWS), ['profile', 'auto', 'api']);
    // A key's connection, with the price its endpoints list said in the route's own words: no "not known" line, no
    // unknown price, but an explicit warning about changing the connection.
    await confirmChatUltrafast({ ...about, model: 'glm-5.3', source: 'OpenRouter', follows: 'api',
        explain: 'Requests the fastest processing. Listed at $4 in / $20 out per 1M tokens.', priceSaid: true });
    assert.deepEqual(asked.pop(), { title: 'Ultrafast for new work', body: CHAT_ULTRAFAST_SCOPE, confirm: 'Use Ultrafast',
        lines: ['glm-5.3 · OpenRouter', CHAT_ULTRAFAST_FOLLOWS.api, 'Requests the fastest processing. Listed at $4 in / $20 out per 1M tokens.'] });
    assert.match(CHAT_ULTRAFAST_SCOPE, /on its own calls to this destination\./);
    assert.match(CHAT_ULTRAFAST_SCOPE, /A call that goes elsewhere and the work’s subagents take Default\./);
    assert.match(CHAT_ULTRAFAST_SCOPE, /Later picks in this chat change only future work\./);
    assert.match(CHAT_ULTRAFAST_SCOPE, /a new room does not copy Ultrafast/);
    assert.equal(await confirmChatUltrafast({ dialog: async () => false, doc }), false);
});

test('a Project room with a copied tier can claim it on tap, prices other models without it, and adopts server tier on model switch', async () => {
    const r = room({
        main: KIMI,
        choice: { kind: 'model', model: KIMI, use_local: false },
        tier: 'economy',
        tiers: { main: 'economy', default: '' },
        storeOptions: {
            recents: [route(GLM), route(KIMI)],
            catalog: {
                items: [
                    { ...openrouter(KIMI), price: { input: 2, output: 8 }, processing_transport: ['standard', 'fast', 'economy'] },
                    { ...openrouter(GLM), price: { input: 1, output: 4 }, processing_transport: ['standard', 'fast', 'economy'] },
                ],
                api_sources: [{ id: 'openrouter', label: 'OpenRouter', processing_transport: ['standard', 'fast', 'economy'] }],
            },
        },
    });
    r.modelAnswer.value = { ok: true, project_id: 'p7', model_choice: { kind: 'model', model: GLM, use_local: false },
        previous_model_choice: { kind: 'model', model: KIMI, use_local: false },
        choice_token: tokenOf('p7', GLM), processing_choice: '', processing_choice_copied: false };
    r.controls.syncState(r.state({
        main_route: { model: KIMI, use_local: false },
        projects: [{ id: 'p7', chat_id: 7, cognition: COGNITION, model_choice: { kind: 'model', model: KIMI, use_local: false },
            processing_choice: 'economy', processing_choice_copied: true }],
    }));
    await r.open();
    await flush();
    // Other models in the sheet show their catalog price because picking them drops the copied tier on the server.
    const glmFacts = r.rows().find((entry) => entry.key === `route|${GLM}`)?.facts || '';
    assert.match(glmFacts, /\$1 in \/ \$4 out/, 'non-current model keeps catalog price while room tier is copied');
    // Pressing the already-shown copied Flex segment posts to claim it as the room's own tier!
    await r.chooseTier('economy');
    await r.controls.pendingSave();
    assert.equal(r.tierPosts().length, 1);
    assert.equal(r.tierPosts()[0].processing, 'economy');
    // Re-sync copied state and switch model: server reply clears capsule tier immediately (no stale flash).
    r.controls.syncState(r.state({
        main_route: { model: KIMI, use_local: false },
        projects: [{ id: 'p7', chat_id: 7, cognition: COGNITION, model_choice: { kind: 'model', model: KIMI, use_local: false },
            processing_choice: 'economy', processing_choice_copied: true }],
    }));
    await r.take(`route|${GLM}`);
    await r.controls.pendingSave();
    assert.equal(r.el.querySelector('.chat-capsule-tier').hidden, true, 'capsule clears dropped copied tier immediately from POST reply');
    r.controls.destroy();
});

/* --- By my rules (model_routing.js; DESIGN "Model rules") --- */
// The owner's model rules as the state body names them (`model_routing`): one router skill, two models that may lead,
// and the revision a choice of them names, so a later save elsewhere refuses it.
const RULES = (revision = 'r5', extra = {}) => ({
    revision, routers: [{ id: 'skill:router', title: 'Router', description: '', available: true }], tools: [], tool_models: {},
    policy: { router: 'skill:router', rules: 'Code goes to GLM.', evaluator: route(KIMI), default: 'glm', reads: ['conversation'],
        options: [{ id: 'glm', name: 'glm-5.3', ...route(GLM) }, { id: 'kimi', name: 'kimi-k3', ...route(KIMI) }] },
    policy_needs_confirmation: false, tool_needs_confirmation: [], needs_confirmation: false, ...extra,
});
// The endpoint's answer to a choice of the rules: the chat's ordinary choice stays beside them (`fallback`).
const RULED = (projectId, fallback = { kind: 'main' }) => ({ ok: true, project_id: projectId, model_choice: { kind: 'rules', fallback },
    previous_model_choice: { kind: 'main' }, choice_token: tokenOf(projectId, 'rules') });
const profile = (revision) => routingOf({ model_routing: RULES(revision) });
// A refusal the endpoint throws when it is read, never before (no rejection waits unheard).
const refusal = (message, code) => ({ then: (_, reject) => reject(Object.assign(new Error(message), { status: 409, body: { code } })) });
const STALE = 'Confirm the routing profile in Settings before choosing Rules here.';
// The sheet's one line above its rows.
const leadOf = (r) => r.outline().find((entry) => entry.startsWith('lead: ')) || '';

test('By my rules is chosen as the sheet showed the rules, for its room or the Main chat alone, and arms the next message', async () => {
    for (const projectId of ['p7', '']) {
        const r = room({ projectId });
        r.controls.syncState(r.state({ model_routing: RULES('r5') }));
        r.modelAnswer.value = RULED(projectId);
        await r.open();
        const offered = r.rows().find((row) => row.key === 'rules');
        assert.deepEqual([offered.kind, offered.name, offered.facts, offered.selected, offered.pin], ['rules', 'By my rules', '2 models, glm-5.3 by default', false, null]);
        await r.take('rules');
        await r.controls.pendingSave();
        // The revision the sheet showed rides with the choice: rules saved since in another window refuse it.
        assert.deepEqual(r.modelPosts(), [{ kind: 'rules', routing_revision: 'r5', ...(projectId ? { project_id: projectId } : MAIN_CHAT) }]);
        assert.deepEqual([r.name(), r.value(), r.el.dataset.attention], ['Model', 'By my rules', 'false']);
        assert.deepEqual(r.newWork.armed(), { token: tokenOf(projectId, 'rules'), model: '', rules: true, changed: false });
        assert.equal(r.controls.model.shownRoute(), null, 'no model stands for an original before the rules choose one');
        await r.open();
        await r.take('rules');
        assert.equal(r.modelPosts().length, 1, 'chosen already, the row changes nothing');
        r.controls.destroy();
    }
});

test('rules saved elsewhere since the sheet showed them refuse the choice: the room keeps its model and is told, nothing is resent', async () => {
    const r = room({ choice: { kind: 'model', ...route(GLM) } });
    r.controls.syncState(r.state({ model_routing: RULES('r5'), projects: [{ id: 'p7', chat_id: 7, cognition: COGNITION,
        model_choice: { kind: 'model', ...route(GLM) }, processing_choice: '' }] }));
    r.modelAnswer.value = refusal(STALE, 'settings_changed_elsewhere');
    await r.open();
    await r.take('rules');
    assert.equal(await r.controls.pendingSave(), false);
    assert.deepEqual(r.modelPosts(), [{ kind: 'rules', routing_revision: 'r5', project_id: 'p7' }]);
    assert.deepEqual([r.name(), r.value(), r.newWork.armed()], ['OpenRouter', 'glm-5.3', null]);
    assert.deepEqual(r.toasts.at(-1), [STALE, 'error']);
    assert.equal(r.refreshes.at(-1), true, 'the rules as they are now are read again');
    r.controls.destroy();
});

test('Rules can keep the same token when a named fallback becomes Main in another window', async (t) => {
    const r = room();
    t.after(() => r.controls.destroy());
    const projects = (fallback) => [{ id: 'p7', model_choice: RULED('p7', fallback).model_choice,
        processing_choice: '', processing_target: 'rules-glm' }];
    const follows = { projects: projects({ kind: 'main' }) };
    const addressed = { projects: [{ ...follows.projects[0], processing_main_route: route(GLM) }] };
    r.controls.syncState(r.state({ model_routing: RULES(), projects: projects({ kind: 'model', ...route(GLM) }) }));
    await r.open();
    assert.match(r.tierView().scope, /models on the fallback’s connection: OpenRouter/);
    // Main now names GLM on the server. This window still shows Codex for Main.
    r.controls.syncState(follows);
    assert.equal(await r.controls.model.chooseTier('fast'), false);
    r.controls.syncState(addressed);
    await r.chooseTier('fast');
    assert.deepEqual(r.tierPosts(), []);
    assert.doesNotMatch(r.tierView().scope, /Rules can use Fast/);
    r.controls.syncState(r.state({ model_routing: RULES(), main_route: route(GLM), projects: [] }));
    r.controls.syncState(addressed);
    r.controls.syncState(follows);  // same token and same displayed route still agree
    assert.match(r.tierView().scope, /models on the fallback’s connection: OpenRouter/);
    assert.deepEqual([r.value(), r.controls.model.shownRoute()], ['By my rules', null]);
    r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: 'fast', processing_target: 'rules-glm' };
    assert.equal(await r.controls.model.chooseTier('fast'), true);
    assert.deepEqual(r.tierPosts(), [{ processing: 'fast', if_target: 'rules-glm', project_id: 'p7' }]);
});

test('a Rules pick waits for the tier press and publishes a fresh target for its ordinary connection', async (t) => {
    const r = room();  // Main is Codex, both rule options are on OpenRouter
    t.after(() => r.controls.destroy());
    r.controls.syncState(r.state({ model_routing: RULES(), projects: [{ id: 'p7', model_choice: { kind: 'main' },
        processing_choice: '', processing_target: 'ordinary' }] }));
    await r.open();
    let answer;
    r.tierAnswer.value = new Promise((done) => { answer = done; });
    await r.chooseTier('fast');
    r.modelAnswer.value = { ...RULED('p7'), processing_choice: 'fast', processing_target: 'ruled' };
    const pick = r.controls.model.pickRules();
    const send = r.controls.pendingSave();
    assert.deepEqual(r.modelPosts(), []);
    answer({ ok: true, project_id: 'p7', processing_choice: 'fast', processing_target: 'ordinary' });
    assert.deepEqual([await pick, await send, r.tierPosts()[0].if_target], [true, true, 'ordinary']);
    assert.deepEqual([r.value(), r.tierWord()], ['By my rules', '']);
    await r.open();
    assert.equal(r.controls.model.shownRoute(), null);
    assert.doesNotMatch(r.tierView().scope, /Rules can use Fast/);
    assert.equal(await r.controls.model.chooseTier('fast'), false);
    const projects = [{ id: 'p7', model_choice: RULED('p7').model_choice, processing_choice: 'fast', processing_target: 'ruled' }];
    r.controls.syncState({ projects });
    assert.equal(await r.controls.model.chooseTier('fast'), false, 'the room alone still does not say which model Main names');
    r.controls.syncState(r.state({ model_routing: RULES(), projects }));
    assert.deepEqual([r.value(), r.tierWord(), r.controls.model.shownRoute()], ['By my rules', '', null]);
    assert.match(r.tierView().scope, /models on the fallback’s connection: Codex/);
    await r.chooseTier('ultrafast');
    assert.equal(r.tierPosts().length, 1);
    r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: '', processing_target: 'ruled' };
    await r.chooseTier('');
    await r.controls.pendingSave();
    r.tierAnswer.value = { ok: true, project_id: 'p7', processing_choice: 'fast', processing_target: 'ruled' };
    await r.chooseTier('fast');
    await r.controls.pendingSave();
    assert.deepEqual(r.tierPosts().slice(1), [{ processing: '', project_id: 'p7' },
        { processing: 'fast', project_id: 'p7', if_target: 'ruled' }]);
});

test('a successful model pick cannot hide a tier refusal from the same waiting Send', async (t) => {
    const r = room();
    t.after(() => r.controls.destroy());
    r.controls.syncState(r.state({ projects: [{ id: 'p7', model_choice: { kind: 'main' },
        processing_choice: '', processing_target: 'first' }] }));
    await r.open();
    let refuse;
    r.tierAnswer.value = new Promise((_, reject) => { refuse = reject; });
    await r.chooseTier('fast');
    r.modelAnswer.value = { ok: true, project_id: 'p7', model_choice: { kind: 'model', ...route(GLM) },
        choice_token: 'pick', processing_choice: '', processing_target: 'second' };
    const pick = r.controls.model.pick(route(GLM));
    const send = r.controls.pendingSave();
    refuse(Object.assign(new Error('The connection changed.'), { status: 409 }));
    assert.deepEqual([await pick, await send, r.value(), r.tierWord()], [true, false, 'glm-5.3', '']);
    assert.equal(await r.controls.pendingSave(), true);
});

test('a Rules receipt leaves no Ultrafast on the capsule or strip before another state body arrives', async () => {
    for (const projectId of ['', 'p7']) {
        const r = room({ projectId, tier: 'ultrafast' });
        r.controls.syncState(r.state({ model_routing: RULES() }));
        assert.equal(r.tierWord(), 'Ultrafast');
        // The previous Main server omitted its post-write tier. The current Project receipt gives Default explicitly.
        r.modelAnswer.value = { ...RULED(projectId), ...(projectId ? { processing_choice: '' } : {}) };
        await r.open();
        await r.take('rules');
        await r.controls.pendingSave();
        assert.deepEqual([r.value(), r.tierWord()], ['By my rules', '']);
        assert.notEqual(r.el.dataset.tier, 'ultrafast');
        await r.open();
        const offered = r.strip().querySelectorAll('.model-tier-seg').filter((node) => !node.hidden);
        assert.ok(offered.some((node) => node.dataset.tier === 'standard'), 'ordinary choices still work under Rules');
        assert.ok(offered.every((node) => node.dataset.tier !== 'ultrafast'), 'Ultrafast is not offered under Rules');
        assert.deepEqual([r.tierPosts(), r.asked], [[], []]);
        r.controls.destroy();
    }
});

test('Save and use hands the confirmed profile to its suspended composer and arms one message before any new state read', async () => {
    const r = room({ projectId: '' });
    r.controls.syncState(r.state({ model_routing: { ...RULES('r1'), policy: null } }));
    await r.open();
    assert.deepEqual(r.rows().find((row) => row.key === 'rules')?.facts, 'Not set up yet');
    await r.take('rules');
    assert.deepEqual([r.settingsOpened, r.modelPosts(), r.sheet()], [['models/rules'], [], null]);
    const asked = takeAsked();
    assert.deepEqual([asked.main, typeof asked.choose], [true, 'function']);
    // The page saved the rules and names the revision of its own answer, never an older one this composer read.
    r.modelAnswer.value = RULED('');
    assert.equal(await asked.choose(profile('r2')), true);
    assert.deepEqual(r.modelPosts(), [{ kind: 'rules', routing_revision: 'r2', scope: 'main_chat' }]);
    const token = tokenOf('', 'rules');
    const armed = { token, model: '', rules: true, changed: false };
    assert.deepEqual([r.value(), r.controls.model.shownRoute(), r.newWork.armed()], ['By my rules', null, armed]);
    const next = r.state({ model_routing: RULES('r2'), main_chat: { model_choice: RULED('').model_choice } });
    r.controls.syncState(next);
    assert.deepEqual(r.newWork.armed(), armed, 'readback keeps the pick; it does not mint it');
    const other = room({ projectId: '' });
    other.controls.syncState(next);
    assert.deepEqual([other.value(), other.newWork.armed()], ['By my rules', null], 'another window can read the choice, not the intent');
    r.newWork.sent('one', token);
    r.newWork.settled('one', true);
    r.controls.syncState(next);
    assert.equal(r.newWork.armed(), null, 'the following message is ordinary');
    assert.equal(takeAsked(), undefined, 'the request is given up once');
    other.controls.destroy();
    r.controls.destroy();
});

test('Save and use after Remove needs a room receipt: a lost answer or a passive read cannot arm the sticky Rules choice', async () => {
    const fallback = { kind: 'model', ...route(GLM) };
    const confirmed = RULED('', fallback);
    const r = room({ projectId: '', choice: confirmed.model_choice });
    const removed = r.state({ model_routing: RULES('r9', { policy: null }), media_recipients: { [`${GLM}|0`]: 'witness' } });
    r.controls.syncState(removed);
    assert.equal(r.controls.model.shownRoute(), null, 'the visible fallback is not a recipient for an original');
    await r.open();
    await r.take('rules');
    const asked = takeAsked();
    r.modelAnswer.value = { then: (_, reject) => reject(new TypeError('Failed to fetch')) };
    assert.equal(await asked.choose(profile('r10')), false, 'even the already persisted Rules kind proves no new pick');
    const wouldSend = { kind: 'rules', routing_revision: 'r10', scope: 'main_chat' };
    assert.deepEqual(r.modelPosts(), [wouldSend], 'no blind replay');
    assert.deepEqual([r.value(), r.newWork.armed()], ['glm-5.3', null]);
    r.controls.syncState(r.state({ model_routing: RULES('r10') }));
    assert.deepEqual([r.value(), r.newWork.armed()], ['By my rules', null], 'readback updates the chip without arming');
    r.modelAnswer.value = confirmed;
    assert.equal(await asked.choose(profile('r10')), true, 'an explicit second press receives its own acknowledgement');
    assert.deepEqual(r.modelPosts(), [wouldSend, wouldSend]);
    assert.deepEqual(r.newWork.armed(), { token: tokenOf('', 'rules'), model: '', rules: true, changed: false });
    r.controls.destroy();
});

test('saved rules have their Edit, which opens the page to change them and chooses nothing', async () => {
    const r = room();
    r.controls.syncState(r.state({ model_routing: RULES('r5') }));
    await r.open();
    const edit = r.list().querySelectorAll('.chat-model-edit')[0];
    const rulesRow = r.list().querySelectorAll('.chat-model-row').find((node) => node.dataset.row === 'rules');
    await r.fire(r.list(), 'click', { stopPropagation() {}, target: { closest: (selector) => (selector === '.chat-model-row' ? rulesRow
        : selector === '.chat-model-edit' ? edit : null) } });
    assert.deepEqual([r.settingsOpened, r.modelPosts(), takeAsked()], [['models/rules'], [], null]);
    r.controls.destroy();
});

test('a server without rules offers none; a chat on rules that were removed shows the model it starts on', async () => {
    const older = room();
    await older.open();
    assert.equal(older.rows().some((row) => row.key === 'rules'), false, 'a body without model_routing: no rules');
    older.controls.destroy();
    const r = room({ choice: { kind: 'rules', fallback: { kind: 'model', ...route(GLM) } } });
    r.controls.syncState(r.state({ model_routing: { ...RULES('r9'), policy: null } }));
    assert.deepEqual([r.name(), r.value(), r.el.dataset.attention], ['OpenRouter', 'glm-5.3', 'false']);
    await r.open();
    const row = r.rows().find((entry) => entry.key === 'rules');
    assert.deepEqual([row.selected, row.facts], [false, 'Not set up yet']);
    assert.match(leadOf(r), /No rules are saved, so new tasks here start on glm-5\.3\./);
    assert.match(leadOf(r), /pick a model by name in the chat/);
    r.controls.destroy();
});

test('rules that wait for the owner\'s answer say so on the closed capsule, in amber, and their row opens the page', async () => {
    const r = room({ choice: { kind: 'rules', fallback: { kind: 'main' } } });
    r.controls.syncState(r.state({ model_routing: RULES('r5', { policy_needs_confirmation: true, needs_confirmation: true }) }));
    assert.deepEqual([r.value(), r.el.dataset.attention], ['By my rules', 'true']);
    assert.equal(r.modelHead.getAttribute('aria-label'), 'Model for new work here: by your rules. Needs your confirmation.');
    // On another interface language its two sentences are asked for, never the line they make.
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'ru', english: false, revision: 1, entries: { 'code:model.head.rules': { text: 'Модель новой работы здесь: по вашим правилам.' } } });
    r.controls.syncState(r.state({ model_routing: RULES('r5', { policy_needs_confirmation: true, needs_confirmation: true }) }));
    assert.equal(tx(r.modelHead.getAttribute('aria-label')), 'Модель новой работы здесь: по вашим правилам. Needs your confirmation.');
    assert.deepEqual(pendingMisses().filter((key) => /правилам|confirmation/.test(key)), []);
    applyPayload({ language: '', english: true, entries: {} });
    await r.open();
    assert.match(leadOf(r), /wait for your confirmation of what they send\. Until then, new tasks here do not start\. Select “By my rules” to review\./);
    assert.doesNotMatch(leadOf(r), /choose which model leads/, 'no task is promised to start meanwhile');
    await r.take('rules');
    assert.deepEqual([r.settingsOpened, r.modelPosts(), takeAsked()], [['models/rules'], [], null]);
    r.controls.destroy();
});

test('rules that cannot be read stay the chat\'s choice, in amber: no task starts on them, and no other model is shown for one', async () => {
    const r = room({ projectId: '', choice: { kind: 'rules', fallback: { kind: 'model', ...route(GLM) } } });
    r.controls.syncState(r.state({ model_routing: { ...RULES('r5'), policy: null, policy_needs_confirmation: true, needs_confirmation: true } }));
    assert.deepEqual([r.name(), r.value(), r.el.dataset.attention], ['Model', 'By my rules', 'true']);
    assert.equal(r.modelHead.getAttribute('aria-label'), 'Model for new work here: by your rules. Cannot be read.');
    assert.equal(r.controls.model.shownRoute(), null, 'the chat\'s model from before is not what its next task starts on');
    await r.open();
    const row = r.rows().find((entry) => entry.key === 'rules');
    assert.deepEqual([row.selected, row.facts, r.list().querySelectorAll('.chat-model-edit').length], [true, 'Cannot be read', 0]);
    assert.match(leadOf(r), /the saved ones cannot be read, so new tasks here do not start\. Select “By my rules” to review\./);
    await r.take('rules');
    assert.deepEqual([r.settingsOpened, r.modelPosts(), takeAsked()], [['models/rules'], [], null]);
    r.controls.destroy();
});

// The setup contract's Kimi table (kimi_code.effort_contract), substituted: the hint says what the server's table sends.
const KIMI_TIERS = { none: 'low', minimal: 'low', low: 'low', medium: 'high', high: 'high', xhigh: 'max', max: 'max', ultra: 'max' };
const kimiContract = (tiers = KIMI_TIERS) => ({ 'openai-compatible': { kimiEffort: { tiers, profiles: {
    'kimi-code': { adjustable: ['k3.1-pro'], fixed: ['kimi-for-coding-highspeed'], default: 'adjustable' },
    'kimi-payg': { adjustable: ['kimi-k3'], fixed: ['kimi-k2.6'], default: 'generic' } } } } });
const kimiSettings = (name, profile, providerProfiles = kimiContract()) => (doc) => ({ ...doc,
    OUROBOROS_CONNECTIONS: [{ kind: 'openai-compatible', name, profile }], _meta: { ...doc._meta, setup_contract: { providerProfiles } } });

test('a room following Main explains the current Kimi level from the setup contract without changing the helper range', async () => {
    const kind = 'openai-compatible', name = 'research', id = `${kind}@${name}`;
    for (const [profile, model, expected, providerProfiles] of [['kimi-code', 'k3.1-pro', 'Kimi: High.'],
        ['kimi-payg', 'kimi-k3', 'Kimi: High.'], ['kimi-code', 'kimi-for-coding-highspeed', 'Kimi: fixed effort.'],
        ['kimi-payg', 'kimi-k2.6', 'Kimi: fixed effort.'], ['kimi-payg', 'future-model', ''], ['', 'kimi-k3', ''],
        // Main on the network names this model as written, suffix and all: the membership's default rule applies to it.
        ['kimi-code', 'k3.1-pro (local)', 'Kimi: High.'],
        ['kimi-code', 'k3.1-pro', '', {}],  // no table, no claim
        ['kimi-code', 'k3.1-pro', 'Kimi: Max.', kimiContract({ ...KIMI_TIERS, medium: 'max', high: 'max' })]]) {
        const r = room({ main: `${id}::${model}`, storeOptions: { connections: [{ id, kind, name, configured: true }],
            settings: kimiSettings(name, profile, providerProfiles) } });
        await r.press(r.effortHead);
        await flush();
        assert.equal(r.reads.settings, 1);
        assert.equal(r.controls.model.effortHint('medium'), expected, `${profile} ${model}`);
        const hint = r.effortHint.querySelector('.ui-hint-text').textContent;
        if (expected) assert.ok(hint.includes(expected));
        else assert.doesNotMatch(hint, /Kimi/);
        r.controls.destroy();
    }
});

test('opening Effort again recovers the Kimi hint after a failed first read', async () => {
    const kind = 'openai-compatible', name = 'metered', id = `${kind}@${name}`;
    let failed = false;
    const r = room({ main: `${id}::kimi-k3`, storeOptions: { connections: [{ id, kind, name, configured: true }],
        settings: (doc) => {
            if (!failed) { failed = true; throw new Error('offline'); }
            return kimiSettings(name, 'kimi-payg')(doc);
        } } });
    const hint = () => r.effortHint.querySelector('.ui-hint-text').textContent;
    await r.press(r.effortHead); await flush();
    assert.doesNotMatch(hint(), /Kimi/);
    await r.press(r.effortHead); await r.press(r.effortHead); await flush();
    assert.equal(r.reads.settings, 2);
    assert.match(hint(), /Kimi: High\./);
    r.controls.destroy();
});

// Another window may add, replace or remove a Kimi key and move Main onto it (#5769): each opening of Effort reads the
// settings again for a model on a named compatible key, and until that read stands the hint claims nothing.
test('each opening of Effort learns a Kimi key another window added or replaced, never claiming from the document held before', async () => {
    const kind = 'openai-compatible', name = 'research', id = `${kind}@${name}`;
    let doc = (base) => base, gate = null;  // no Kimi key yet; `gate` holds the next read's answer
    const r = room({ main: GLM, storeOptions: { connections: [{ id, kind, name, configured: true }],
        settings: (base) => (gate ? gate.then(() => doc(base)) : doc(base)) } });
    const hint = () => r.effortHint.querySelector('.ui-hint-text').textContent;
    await r.store.readConnections();  // this window held a settings document already
    doc = kimiSettings(name, 'kimi-code');
    r.controls.syncState(r.state({ main_route: route(`${id}::kimi-k2.6`) }));
    await r.press(r.effortHead); await flush();
    assert.equal(r.reads.settings, 2, 'the opening reads the document again, though one was held');
    assert.match(hint(), /Kimi: High\./, 'a membership key takes its default rule for this model');
    await r.press(r.effortHead);
    // The key is replaced by one on the other plan, whose table fixes this model's effort.
    doc = kimiSettings(name, 'kimi-payg');
    let release;
    gate = new Promise((resolve) => { release = resolve; });
    await r.press(r.effortHead); await flush();
    assert.equal(r.reads.settings, 3);
    assert.doesNotMatch(hint(), /Kimi/, 'the held document is of the earlier key');
    release(); await flush();
    assert.match(hint(), /Kimi: fixed effort\./);
    r.controls.destroy();
});

test('a model that comes under the open Effort capsule is read for once; the same model asks nothing, another drops the old words', async () => {
    const kind = 'openai-compatible', name = 'research', id = `${kind}@${name}`;
    const r = room({ main: GLM, storeOptions: { connections: [{ id, kind, name, configured: true }], settings: kimiSettings(name, 'kimi-code') } });
    const hint = () => r.effortHint.querySelector('.ui-hint-text').textContent;
    await r.press(r.effortHead); await flush();
    assert.deepEqual([r.reads.settings, /Kimi/.test(hint())], [0, false], 'a model on no named compatible key asks nothing');
    r.controls.syncState(r.state({ main_route: route(`${id}::k3.1-pro`) }));
    await flush();
    assert.deepEqual([r.effortEl.dataset.open, r.reads.settings], ['true', 1]);
    assert.match(hint(), /Kimi: High\./);
    r.controls.syncState(r.state({ main_route: route(`${id}::k3.1-pro`) }));
    r.controls.syncState(r.state({ main_route: route(`${id}::k3.1-pro`) }));
    await flush();
    assert.equal(r.reads.settings, 1, 'the same model again asks nothing');
    r.controls.syncState(r.state({ main_route: route(GLM) }));
    assert.doesNotMatch(hint(), /Kimi/, 'another model drops the old words at once');
    await flush();
    assert.equal(r.reads.settings, 1);
    r.controls.destroy();
});

test('a failed read for an opening leaves no Kimi claim from the document held before, and a repaint is not a retry', async () => {
    const kind = 'openai-compatible', name = 'research', id = `${kind}@${name}`;
    let offline = false;
    const r = room({ main: `${id}::k3.1-pro`, storeOptions: { connections: [{ id, kind, name, configured: true }],
        settings: (doc) => { if (offline) throw new Error('offline'); return kimiSettings(name, 'kimi-code')(doc); } } });
    const hint = () => r.effortHint.querySelector('.ui-hint-text').textContent;
    await r.press(r.effortHead); await flush();
    assert.match(hint(), /Kimi: High\./);
    await r.press(r.effortHead);
    offline = true;
    await r.press(r.effortHead); await flush();
    assert.equal(r.reads.settings, 2);
    assert.doesNotMatch(hint(), /Kimi/, 'the held document may be of a key since replaced');
    r.controls.syncState(r.state()); r.controls.syncState(r.state()); await flush();
    assert.equal(r.reads.settings, 2);
    r.controls.destroy();
});

test('an open Effort hint follows a newly adopted plan or removed key on the same route without reading again', async () => {
    const kind = 'openai-compatible', name = 'research', id = `${kind}@${name}`;
    const connections = [{ id, kind, name, configured: true }];
    const r = room({ main: `${id}::kimi-k2.6`, storeOptions: { connections, settings: kimiSettings(name, 'kimi-code') } });
    const hint = () => r.effortHint.querySelector('.ui-hint-text').textContent;
    await r.press(r.effortHead); await flush();
    assert.match(hint(), /Kimi: High\./);
    r.store.adoptSettings(kimiSettings(name, 'kimi-payg')({ _meta: { connections } }));
    assert.match(hint(), /Kimi: fixed effort\./);
    r.store.adoptSettings({ OUROBOROS_CONNECTIONS: [], _meta: { connections: [] } });
    assert.doesNotMatch(hint(), /Kimi/);
    await flush();
    assert.deepEqual([r.effortEl.dataset.open, r.reads.settings], ['true', 1]);
    r.controls.destroy();
});

test('a fresh read started elsewhere withdraws an open Effort hint until the shared settings are confirmed again', async (t) => {
    const kind = 'openai-compatible', name = 'research', id = `${kind}@${name}`;
    let profile = 'kimi-code', pending = null;
    const r = room({ main: `${id}::kimi-k2.6`, storeOptions: { connections: [{ id, kind, name, configured: true }],
        settings: (doc) => pending || kimiSettings(name, profile)(doc) } });
    t.after(() => r.controls.destroy());
    const hint = () => r.effortHint.querySelector('.ui-hint-text').textContent;
    await r.press(r.effortHead); await flush();
    assert.match(hint(), /Kimi: High\./);

    let fail;
    pending = new Promise((_resolve, reject) => { fail = reject; });
    const refresh = r.store.readConnections({ fresh: true });
    assert.equal(r.effortEl.dataset.open, 'true');
    assert.doesNotMatch(hint(), /Kimi/, 'a refresh outside the capsule withdraws the old wording immediately');
    await flush();
    fail(new Error('offline')); await refresh;
    r.controls.syncState(r.state()); await flush();
    assert.doesNotMatch(hint(), /Kimi/, 'failure does not restore the cached rules');
    assert.equal(r.reads.settings, 2, 'neither the hint repaint nor the unchanged state polls');

    pending = null;
    profile = 'kimi-payg';
    await r.store.readConnections({ fresh: true });
    assert.match(hint(), /Kimi: fixed effort\./, 'the same open hint follows the confirmed rules');
    assert.equal(r.reads.settings, 3);
});

test('the open sheet revalidates on compatible Main source changes, including a return to a still pinned key', async (t) => {
    const kind = 'openai-compatible';
    const key = (name, profile, model) => ({ row: { kind, name, profile }, model: `${kind}@${name}::${model}`,
        meta: { id: `${kind}@${name}`, kind, name, configured: true } });
    const token = key('metered', 'kimi-payg', 'kimi-k3'), member = key('new-member', 'kimi-code', 'k3.1-pro');
    const ordinary = key('office', '', 'office-model');
    const disabled = { ...ordinary, row: { ...ordinary.row, enabled: false } };
    const officeRow = `route|${ordinary.model}`;
    const replies = [];
    const r = room({ main: token.model, storeOptions: { pins: [route(token.model), route(ordinary.model)], settings: (doc) => new Promise((resolve, reject) => {
        replies.push({ send: (main, keys) => resolve({ ...doc, OUROBOROS_MODEL: main.model,
            OUROBOROS_CONNECTIONS: keys.map(({ row }) => row), _meta: { ...doc._meta, connections: keys.map(({ meta }) => meta) } }), reject });
    }) } });
    t.after(() => r.controls.destroy());
    const facts = (row) => r.rows().find(({ key }) => key === row).facts;
    const move = (model) => r.controls.syncState(r.state({ main_route: route(model) }));
    const unknown = (row) => {
        assert.match(facts(row), /payment plan unknown/);
        assert.doesNotMatch(facts(row), /\((?:removed|off|no key)\)|paid by key|membership key|pay as you go/);
    };
    await r.open();
    const sheet = r.sheet();
    unknown(officeRow);
    assert.doesNotMatch(facts(officeRow), /last seen off/);
    replies.shift().send(token, [token, disabled]); await flush();
    assert.equal(r.reads.settings, 1, 'the pinned key that joined while this read was out is named by it: no second GET, answer adopted');
    assert.equal(facts('main'), 'Follows Settings › Models · kimi-k3 · pay as you go');
    assert.match(facts(officeRow), /\(off\) · paid by key/);

    move(member.model);  // this window's previous settings did not name the key the other window added
    unknown('main'); unknown(`route|${member.model}`);
    assert.doesNotMatch(facts(`route|${member.model}`), /last seen off/);
    unknown(officeRow);
    assert.match(facts(officeRow), /\(last seen off\)/);
    await flush();
    assert.equal(r.reads.settings, 2);
    replies.shift().send(member, [token, member, disabled]); await flush();
    assert.equal(facts('main'), 'Follows Settings › Models · k3.1-pro · membership key');
    assert.match(facts(`route|${member.model}`), /membership key/);

    r.controls.syncState(r.state({ main_route: route(member.model),
        projects: [{ id: 'p7', cognition: COGNITION, model_choice: { kind: 'model', ...route(GLM) } }] }));
    assert.deepEqual([r.rows()[0].selected, facts('main')], [false, 'Follows Settings › Models · k3.1-pro · membership key'],
        'the plan stays on the choice that brings a detached room back to Main');
    move('openai-compatible@new-member::another-model');
    await flush();
    assert.equal(r.reads.settings, 2, 'payment follows the same connection across model IDs');
    move(token.model);  // return even though this key remained in Pinned and in both settings answers
    unknown('main');
    await flush();
    assert.equal(r.reads.settings, 3);
    move(member.model);
    await flush();
    assert.equal(r.reads.settings, 3, 'only the older GET is in flight');
    replies.shift().send(token, [token, { ...member, row: { ...member.row, enabled: false } }]); await flush();
    assert.equal(r.reads.settings, 4, 'one GET follows the superseded one');
    unknown('main'); unknown(`route|${member.model}`);
    assert.doesNotMatch(facts(`route|${member.model}`), /last seen off/, 'a superseded answer cannot supply an off observation');
    replies.shift().reject(new Error('offline')); await flush();
    move(member.model); await flush();
    unknown('main'); unknown(`route|${member.model}`);
    unknown(officeRow);
    assert.match(facts(officeRow), /\(last seen off\)/, 'a failed read keeps the last explicit off observation');
    assert.equal(r.reads.settings, 4, 'a failed read on the same source is not a poll');
    assert.equal(r.sheet(), sheet, 'the result did not require reopening the sheet');

    move(token.model); await flush();
    replies.shift().send(token, [member, ordinary]); await flush();
    assert.equal(r.reads.settings, 5);
    assert.doesNotMatch(facts(officeRow), /\(off\)|last seen off|payment plan unknown/);
    assert.match(facts(officeRow), /paid by key/, 'only the current answer supersedes the last off observation');
    const removed = r.rows().find(({ key }) => key === `route|${token.model}`);
    assert.match(removed.facts, /\(removed\)/, 'a successful current read can still confirm removal');
    assert.equal(removed.pin, true);
});

test('a new pin under an in-flight Model Settings read gets at most one follow-up for a successful omission', async (t) => {
    const kind = 'openai-compatible', main = `${kind}@member::k3.1-pro`, pin = `${kind}@studio::kimi-k3`;
    const member = { kind, name: 'member', profile: 'kimi-code' }, studio = { kind, name: 'studio', profile: 'kimi-payg' };
    for (const [name, first, second, expected] of [
        ['first names the pin', [member, studio], null, /· pay as you go/],
        ['first omits the pin', [member], [member, studio], /· pay as you go/],
        ['both omit the pin', [member], [member], /\(removed\)/],
        ['first read fails', null, null, /payment plan unknown/],
    ]) {
        await t.test(name, async (t) => {
            const replies = [];
            const r = room({ main, storeOptions: { settings: (doc) => new Promise((resolve, reject) => {
                replies.push((rows) => rows ? resolve({ ...doc, OUROBOROS_CONNECTIONS: rows,
                    _meta: { ...doc._meta, connections: rows.map(({ name }) => ({ id: `${kind}@${name}`, kind, name, configured: true })) } })
                    : reject(new Error('offline')));
            }) } });
            let preferencesChanged;
            const detach = r.store.attach({ ws: { on: (_type, handler) => { preferencesChanged = handler; } } });
            t.after(() => { detach(); r.controls.destroy(); });
            const pinned = () => r.rows().find(({ key }) => key === `route|${pin}`);
            const refreshPins = async () => { preferencesChanged({ keys: ['model_pins'] }); await flush(); };
            await r.open();
            const sheet = r.sheet();
            assert.equal(r.reads.settings, 1);
            assert.equal(pinned(), undefined);
            r.answer.pins = [route(pin)];  // another window saved the key and pinned it without moving Main or this room
            await refreshPins();
            assert.equal(pinned().pin, true);
            assert.match(pinned().facts, /payment plan unknown/);
            assert.equal(r.reads.settings, 1, 'wait for the first snapshot before asking again');

            replies.shift()(first); await flush();
            assert.equal(r.reads.settings, second ? 2 : 1);
            if (second) {
                assert.match(pinned().facts, /payment plan unknown/);
                replies.shift()(second); await flush();
            }
            assert.match(pinned().facts, expected);
            await refreshPins(); r.controls.syncState(r.state()); await flush();
            assert.equal(r.reads.settings, second ? 2 : 1, 'the same pin list and room state never poll');
            assert.match(pinned().facts, expected);
            assert.equal(r.sheet(), sheet);
        });
    }
});

// The catalog lists a named compatible key's models without its plan. Model reads Settings on opening, keeping the
// rest of a cached row when it cannot say what pays for the next call.
test('Model uses a fresh payment plan when read and keeps the rest of a listed row during a pending or failed read', async () => {
    const kind = 'openai-compatible', name = 'kimi', id = `${kind}@${name}`, kimi = `${id}::k3.1-pro`;
    const label = 'Named Kimi endpoint';
    const catalog = { ...CATALOG, items: [...CATALOG.items, { id: 'k3.1-pro', name: 'k3.1-pro', provider_id: id, value: kimi,
        provider_label: label, availability: 'unavailable', price: { input: 1, output: 4 } }] };
    let profile = 'kimi-code', pending = null;
    const r = room({ main: GLM, storeOptions: { catalog, recents: [route(kimi), route(KIMI)],
        connections: [{ id, kind, name, configured: true }], settings: (doc) => pending || kimiSettings(name, profile)(doc) } });
    const listed = () => r.rows().find((entry) => entry.key === `route|${kimi}`);
    const expectUnknownPayment = () => {
        const row = listed();
        assert.match(row.facts, /payment plan unknown/);
        assert.doesNotMatch(row.facts, /membership key|pay as you go|paid by key/);
        assert.ok(row.facts.includes(label));
        assert.match(row.facts, /\$1 in \/ \$4 out/);
        assert.deepEqual([row.name, row.tags, row.pin], ['k3.1-pro', ['Unavailable'], false]);
        assert.equal(r.rows().find((entry) => entry.key === `route|${KIMI}`).facts, 'OpenRouter (no key) · paid by key');
    };
    await r.open(); await flush();
    assert.equal(r.reads.settings, 1, 'its plan is the settings document\'s');
    assert.match(listed().facts, /· membership key/);
    r.controls.syncState(r.state()); r.controls.syncState(r.state()); await flush();
    assert.equal(r.reads.settings, 1, 'a repaint asks no more');
    await r.press(r.modelHead);
    let reject;
    pending = new Promise((_resolve, fail) => { reject = fail; });
    await r.open(); await flush();
    assert.equal(r.reads.settings, 2);
    expectUnknownPayment();
    reject(new Error('offline')); await flush();
    expectUnknownPayment();
    r.controls.syncState(r.state()); await flush();
    assert.equal(r.reads.settings, 2, 'a failed read does not poll on repaint');
    await r.press(r.modelHead);
    pending = null;
    profile = 'kimi-payg';  // another window replaced the key with one on the other plan
    await r.open(); await flush();
    assert.equal(r.reads.settings, 3);
    assert.match(listed().facts, /· pay as you go/);
    r.controls.destroy();
});

// Where the model rules meet a Kimi key's Effort words: under the rules no model stands yet, so no level is claimed.
test('under By my rules an open Effort names no Kimi level of Main or the chat\'s usual model; rules removed, the usual model\'s is read and told', async () => {
    const kind = 'openai-compatible', name = 'research', id = `${kind}@${name}`, kimi = route(`${id}::k3.1-pro`);
    const r = room({ main: kimi.model, storeOptions: { connections: [{ id, kind, name, configured: true }], settings: kimiSettings(name, 'kimi-code') } });
    const hint = () => r.effortHint.querySelector('.ui-hint-text').textContent;
    const onRules = (routing) => r.controls.syncState(r.state({ model_routing: routing, projects: [{ id: 'p7', chat_id: 7, cognition: COGNITION,
        model_choice: { kind: 'rules', fallback: { kind: 'model', ...kimi } }, processing_choice: '' }] }));
    await r.press(r.effortHead); await flush();
    assert.match(hint(), /Kimi: High\./);
    onRules(RULES());
    assert.doesNotMatch(hint(), /Kimi/, 'the model is chosen when the task starts');
    await flush();
    assert.deepEqual([r.effortEl.dataset.open, r.reads.settings, /Kimi/.test(hint())], ['true', 1, false], 'no model yet, nothing to read for');
    onRules({ ...RULES(), policy: null });
    await flush();
    assert.equal(r.reads.settings, 2);
    assert.match(hint(), /Kimi: High\./);
    r.controls.destroy();
});

// The router's model and a skill's own are picked in this sheet without a tier strip (settings_model_rules.js): nothing
// there runs on Main's pin, while a Kimi key's plan is still the settings' to name.
test('a sheet without a tier strip asks no pin of Main\'s, and reads the settings once for the plan of a key it shows', async () => {
    const kind = 'openai-compatible', name = 'research', id = `${kind}@${name}`, kimi = route(`${id}::k3.1-pro`);
    for (const [chosen, recent, asked] of [[null, route(GLM), 0], [kimi, kimi, 1]]) {
        const { store, reads } = storeOf({ recents: [recent], connections: [{ id, kind, name, configured: true }], settings: kimiSettings(name, 'kimi-code') });
        const doc = stubDocument();
        doc.body = doc.createElement('body');
        const sheet = openModelSheet({ doc, anchor: doc.createElement('button'), place: () => ({ reposition() {}, destroy() {} }),
            list: { store, main: () => route(ASTRA), current: () => chosen, recents: () => store.recents(), mainRow: false, onRoute() {} } });
        const off = store.subscribe(() => sheet.paint());
        void store.read(); void store.readRecents();
        await flush();
        const row = modelSheetRows(sheet.el.querySelector('.model-sheet-list').innerHTML).find(({ key }) => key === `route|${recent.model}`);
        assert.deepEqual([sheet.el.querySelector('.model-tier'), reads.settings, /membership key/.test(row.facts)], [null, asked, asked === 1]);
        off();
        sheet.close();
        assert.equal(doc.body.children.length, 0);
    }
});
