// Source proposal by readonly child 87500533; materialized and executed by parent.
import assert from 'node:assert/strict';
import test from 'node:test';
import { installCardDom, TextNode } from './helpers/card_dom.js';
import { applyPayload, createTranslator, setMissTransport } from '../modules/i18n.js';
import { normalizePlace, readPlaceRooms } from '../modules/consciousness_api.js';
import { wakeFactWord } from '../modules/consciousness_words.js';
import { overlayPage } from './helpers/overlay_page.js';
import { mountPlaceHistory, capturedWindowNote, historySpeaker, historyFactWords, placeHistoryState, placeRoomsHtml, shownTime } from '../modules/place_history.js';
import { openPlaceSheet } from '../modules/place_sheet.js';
import { mountConnectorPlaces } from '../modules/connector_places.js';
import { previewEntryKey, PREVIEW_KEY, PREVIEW_RECORD } from '../modules/chat_preview.js';
import { memoryStorage, PREVIEW_SCOPE } from './chat_dom_fixture.js';
import { doorIn, drawnDoor } from './helpers/door_sign.js';
const tick = () => new Promise((resolve) => setImmediate(resolve));
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };
const unsafeText = '<img src="x" onerror="bad()"> & "hello"';
const rawPlace = (id = 'one') => ({ place_id: id, connector: 'telegram-user-session', label: unsafeText, account_id: `account-${id}`, state: 'active' });
const place = normalizePlace(rawPlace());
const called = (fields = {}) => normalizePlace({ ...rawPlace(), wakes: [{ fact: 'mention', author: 'owner' }], ...fields });
const room = { room_chat_id: 5_000_000_123, address: unsafeText, unanswered_count: null, label: null, last_at: '', conversation_id: '', thread_id: '' };
const coverage = { discovery: 'arrivals', importing: false, gaps: false };
const index = (rooms = [room]) => ({ place_id: place.id, rooms, coverage });
const row = (id, text = unsafeText) => ({ history_id: id, role: 'user', text, sender_label: unsafeText, place_history: {kind: 'message'} });
const page = (messages, next = null) => ({ messages, next_cursor: next, has_more: next !== null, window: { complete: next === null, truncated_by: next ? ['quota'] : [] } });
function fixture(t) {
    const dom = installCardDom(); const { doc, win } = dom;
    // Missing fixture DOM mechanics, not a replacement for production behavior.
    doc.defaultView = win; win.getComputedStyle = () => ({ visibility: 'visible' });
    doc.getElementById = (id) => doc.body.querySelector(`[id="${id}"]`);
    doc.addEventListener = win.addEventListener; doc.removeEventListener = win.removeEventListener;
    const create = doc.createElement;
    doc.createElement = (tag) => {
        const node = create(tag);
        Object.defineProperties(node, { isConnected: { get: () => doc.body.contains(node) }, childElementCount: { get: () => node.children.length } });
        node.getClientRects = () => node.isConnected ? [{}] : [];
        node.scrollTop = 0; node.scrollHeight = 0;
        node.prepend = (...nodes) => { for (const child of [...nodes].reverse()) node.insertBefore(child, node.firstChild); };
        const matches = node.matches.bind(node);
        node.matches = (selector) => matches(selector.replace(/:disabled/g, '[disabled]'));
        return node;
    };
    doc.createDocumentFragment = () => doc.createElement('#fragment');
    doc.createTextNode = (text) => new TextNode(text, doc);
    doc.createTreeWalker = (root) => {
        const texts = []; const visit = (node) => { if (node.nodeType === 3) {
            Object.defineProperty(node, 'parentElement', { configurable: true, get: () => node.parentNode }); texts.push(node);
        } else (node.childNodes || []).forEach(visit); }; visit(root);
        let i = 0; return { nextNode: () => texts[i++] || null };
    };
    const requests = []; let answer = () => { throw new Error('Unexpected request: no network allowed'); };
    t.mock.method(globalThis, 'fetch', async (url, init = {}) => {
        const request = { url: String(url), ...init }; requests.push(request);
        assert.equal(init.method || 'GET', 'GET', 'navigation must not write');
        const value = await answer(request);
        return { ok: true, status: 200, json: async () => value };
    });
    t.after(() => { for (const button of doc.body.querySelectorAll('[data-history-close], [data-place-close]')) button.click(); dom.restore(); });
    return { doc, requests, reply(fn) { answer = fn; }, q(selector) { return doc.body.querySelector(selector); } };
}
function mount(f, options = {}, currentPlace = place) {
    const host = f.doc.createElement('div'); f.doc.body.append(host);
    const reader = mountPlaceHistory(host, currentPlace, room, { onBack: () => reader.close(), ...options });
    return reader;
}

test('the conversation\'s state card says why a place is quiet in the host\'s words; Paused keeps its words', () => {
    // Owner 06.11: Off left 28 places hearing while every card still said it «hears, wakes, speaks and acts here»;
    // owner 15.11 (5A): the same one cause the row and the sheet say.
    const note = 'Consciousness is off: it only hears here, and nothing here wakes it until you turn it on.';
    const quiet = { cause: 'off', word: 'Hears only · consciousness off', note, door: 'consciousness' };
    const off = (state, extra = { quiet }) => placeHistoryState(normalizePlace({ ...rawPlace(), state, ...extra }));
    assert.equal(off('active'), note);
    assert.equal(off('silent'), note);
    assert.equal(off('paused', {}), 'Paused now: it does not wake or act here; what the connector still reports is saved.');
    assert.equal(placeHistoryState(called()), 'Active now: it hears, wakes, speaks and acts here.');
    assert.equal(placeHistoryState(called({ state: 'silent' })),
        'Silent now: it still hears and wakes here; what it would say or change here is held.');
});

test('with no wake kind checked the state card says that setting; Paused and Off keep their own words', () => {
    // An empty list read «hears, wakes, speaks and acts here». The card now promises neither a wake nor silence: no
    // event starts a new conversation at once, and an ongoing one can still wake its author.
    const none = (fields = {}) => placeHistoryState(normalizePlace({ ...rawPlace(), wakes: [], ...fields }));
    assert.equal(none(), 'Active now, no wake kinds checked: it hears, speaks and acts here; an ongoing conversation can still wake it.');
    assert.equal(none({ state: 'silent' }),
        'Silent now, no wake kinds checked: it hears here, and an ongoing conversation can still wake it; what it would say or change here is held.');
    assert.equal(none({ state: 'paused' }), 'Paused now: it does not wake or act here; what the connector still reports is saved.');
    assert.equal(none({ quiet: { cause: 'off', word: 'Hears only · consciousness off', note: 'Consciousness is off: it only hears here, and nothing here wakes it until you turn it on.', door: 'consciousness' } }), 'Consciousness is off: it only hears here, and nothing here wakes it until you turn it on.');
    assert.equal(placeHistoryState(called({ wakes: [{ fact: 'from_bot', author: 'owner' }] })), 'Active now: it hears, wakes, speaks and acts here.',
        'a bot check alone is a checked kind');
});

test('role-first names and facts never infer delivery or exact wake', () => {
    assert.deepEqual(['user', 'assistant', 'system'].map((role) => historySpeaker({role, sender_label: 'Alice'})), ['Alice', 'Ouroboros', 'System']);
    assert.deepEqual(historyFactWords({role: 'assistant'}), []);
    assert.deepEqual(historyFactWords({place_history: {delivery_state: 'authored'}}), ['Delivery not confirmed']);
    assert.deepEqual(historyFactWords({place_history: {attention: {decision:'focus_started'}}}), ['Focus started']);
    assert.deepEqual(historyFactWords({place_history: {attention: {decision:'heard', reason:'current_author'}}}), ['Passed to the current author']);
    assert.deepEqual(historyFactWords({place_history: {attention: {decision:'heard', reason:'own_account'}}}), ['Heard; written by the account it sends as']);
    assert.deepEqual(historyFactWords({place_history: {attention: {decision:'heard', reason:'conversation_work', recipient:'work-7'}}}), ['Passed to work work-7']);
    assert.deepEqual(historyFactWords({place_history: {attention: {decision:'heard', reason:'conversation_work'}}}), ['Passed to work in this conversation']);
});

test('a recorded program keeps its name and shows a Program fact', async (t) => {
    const f = fixture(t);
    const program = { ...row('program', 'The weekly report is ready.'), sender_label: 'Calendar & Reports',
        place_history: { kind: 'message', actor_origin: 'machine', owner_confirmed: false } };
    const reader = mount(f, { readHistory: async () => page([program]) }); await tick();
    const message = f.q('.place-convo-row');
    assert.equal(message.className, 'place-convo-row is-participant');
    assert.equal(message.querySelector('.place-convo-who').textContent, 'Calendar & Reports');
    assert.equal(message.querySelector('.place-convo-fact').textContent, 'Program');
    assert.equal(message.querySelector('.place-convo-text').textContent, program.text);
    reader.close();
});

test('a retained row without new fields renders byte for byte as on e3bd98c20', async (t) => {
    const f = fixture(t);
    const legacy = { history_id: 'chat:legacy', role: 'user', text: 'Already saved <plain> & unchanged.', sender_label: 'Maya',
        place_history: { kind: 'message', owner_confirmed: true, attention: { decision: 'heard', reason: 'paused' } } };
    const reader = mount(f, { readHistory: async () => page([legacy]) }); await tick();
    assert.equal(f.q('[data-history-messages]').innerHTML,
        `<article class="place-convo-row is-owner"><div class="place-convo-meta"><span class="place-convo-who" data-i18n-authored>Maya</span><span>(you)</span>
        <time data-i18n-authored datetime title></time>
        <span class="place-convo-fact">Heard while Paused</span></div><div class="chat-markdown place-convo-text place-history-plain" data-i18n-authored>Already saved &lt;plain&gt; &amp; unchanged.</div></article>`);
    reader.close();
});

test('delivery rows stamp the recorded account, as you for its owner, and nothing for old rows', async (t) => {
    const f = fixture(t);
    const sender = { id: 'account-id', label: unsafeText, kind: 'user' };
    const rows = [false, true, null].map((owner, i) => ({ ...row(`out-${i}`, 'My whole reply'), role: 'assistant',
        place_history: { kind: 'delivery', delivery_state: 'delivered', ...(owner === null ? {} : { sends_as: sender, sends_as_owner: owner }) } }));
    const reader = mount(f, { readHistory: async () => page(rows) }); await tick();
    const metas = [...f.doc.body.querySelectorAll('.place-convo-meta')];
    assert.ok(metas[0].textContent.includes(`as ${unsafeText}`));
    assert.equal(metas[0].querySelector('span[data-i18n-authored]').textContent, unsafeText);
    assert.match(metas[1].textContent, /as you/);
    assert.ok(!metas[1].textContent.includes(unsafeText));
    assert.doesNotMatch(metas[2].textContent, /as you|as /);
    assert.ok(metas.every((meta) => meta.textContent.includes('Ouroboros') && meta.textContent.includes('Delivered')));
    assert.equal(f.q('img'), null);
    reader.close();
});

test('a reaction row reads as its fact, never as an empty or spoken message', async (t) => {
    const f = fixture(t);
    const heard = { kind: 'message', attention: { decision: 'heard', reason: 'reaction_context_only' } };
    const reader = mount(f, { readHistory: async () => page([
        { ...row('anonymous'), text: '', sender_label: 'Anonymous reactions', place_history: { ...heard, reaction: { summary: 'counts observed: 👍 3 on message 7' } } },
        { ...row('mine'), text: '', role: 'assistant', markdown: true, place_history: { kind: 'delivery', delivery_state: 'delivered', reaction: { summary: 'set reaction 👍, requested on message 7' } } },
        { ...row('plain'), text: '', place_history: { kind: 'message' } },
    ]) });
    await tick();
    const rows = [...f.doc.body.querySelectorAll('.place-convo-row')];
    const word = (node) => node.querySelector('.place-convo-reaction')?.textContent;
    assert.deepEqual(rows.map(word), ['Reaction: counts observed: 👍 3 on message 7', 'Reaction: set reaction 👍, requested on message 7', undefined]);
    assert.ok(rows[0].querySelector('.place-convo-who').textContent.includes('Anonymous reactions'));
    assert.ok(rows[0].querySelector('.place-convo-meta').textContent.includes('Heard as context'));
    assert.equal(rows[1].querySelector('.chat-markdown'), null, 'no markdown body is mounted for a receipt');
    reader.close();
});

test('a change or content without words reads as its fact beside the row, never as an empty or spoken message', async (t) => {
    const f = fixture(t);
    const change = (description) => ({ kind: 'state_change', description });
    const reader = mount(f, { readHistory: async () => page([
        { ...row('requested', ''), sender_label: 'Maya', place_history: { kind: 'message', non_text: [change('review requested from lantern-bot')] } },
        { ...row('unknown', ''), sender_label: '', place_history: { kind: 'message', attention: { decision: 'heard', reason: 'change_actor_unknown' },
            non_text: [change(unsafeText)] } },
        { ...row('edited', 'The revised words.'), sender_label: 'Maya', place_history: { kind: 'message', non_text: [change('edited by Maya')] } },
        { ...row('sticker', ''), sender_label: 'Maya', place_history: { kind: 'message',
            non_text: [{ kind: 'sticker', description: 'sticker from the set "Cats"' }, { kind: 'poll', description: ' poll "Lunch?": Pizza; Sushi ' }] } },
        { ...row('malformed', ''), sender_label: 'Maya', place_history: { kind: 'message',
            non_text: [{ kind: 'state_change' }, { description: 'no kind' }, 'words', null, change('   ')] } },
        { ...row('scalar', ''), sender_label: 'Maya', place_history: { kind: 'message', non_text: 'review requested' } },
    ]) });
    await tick();
    const rows = [...f.doc.body.querySelectorAll('.place-convo-row')];
    assert.deepEqual(rows.map((node) => [...node.querySelectorAll('.place-convo-nontext')].map((line) => line.textContent)), [
        ['Change: review requested from lantern-bot'], [`Change: ${unsafeText}`], ['Change: edited by Maya'],
        ['Without words: sticker from the set "Cats"', 'Without words: poll "Lunch?": Pizza; Sushi'], [], []]);
    // No body where the row has no words of its own; words beside a change stay speech; what is not this fact changes nothing.
    assert.deepEqual(rows.map((node) => node.querySelector('.place-convo-text')?.textContent), [undefined, undefined, 'The revised words.', undefined, '', '']);
    assert.equal(rows[1].querySelector('.place-convo-nontext').querySelector('[data-i18n-authored]').textContent, unsafeText, 'the description is text');
    assert.equal(f.q('img'), null);
    // The author nobody recorded is said as a gap in host words, never as a participant; a recorded one stays authored.
    assert.equal(rows[1].querySelector('.place-convo-who').textContent, 'Author not recorded');
    assert.equal(rows[1].querySelector('.place-convo-who').hasAttribute('data-i18n-authored'), false);
    assert.equal(rows[0].querySelector('.place-convo-who').hasAttribute('data-i18n-authored'), true);
    assert.ok(rows[1].querySelector('.place-convo-meta').textContent.includes('Heard as background; who made this change is unknown'));
    assert.equal(f.q('[data-history-status]').textContent, '', 'rows of facts alone are stored messages');
    reader.close();
});

test('only the prefix of a wordless fact translates; a row no one named says so in the reader\'s language', async (t) => {
    const f = fixture(t);
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'fr', english: false, entries: {
        'code:places.history.change': { text: 'Changement :' }, 'code:places.history.non_text': { text: 'Sans mots :' },
        'code:places.author_unknown': { text: 'Auteur non enregistré' }, Settings: { text: 'Réglages' },
    } });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    const reader = mount(f, { readHistory: async () => page([
        { ...row('change', ''), sender_label: '', sender_session_id: '', place_history: { kind: 'message', non_text: [{ kind: 'state_change', description: 'Settings' }] } },
        { ...row('poll', ''), sender_label: 'Settings', place_history: { kind: 'message', non_text: [{ kind: 'poll', description: 'Settings' }] } },
    ]) });
    await tick();
    createTranslator({ skipRoots: '[data-i18n-authored]', userContent: '', excludeSelector: '' }).applyTo(f.doc.body);
    const rows = [...f.doc.body.querySelectorAll('.place-convo-row')];
    assert.deepEqual(rows.map((node) => node.querySelector('.place-convo-nontext').textContent), ['Changement : Settings', 'Sans mots : Settings']);
    assert.equal(rows[0].querySelector('.place-convo-who').textContent, 'Auteur non enregistré');
    assert.equal(rows[1].querySelector('.place-convo-who').textContent, 'Settings', 'a recorded name is never translated');
    reader.close();
});

test('words a receipt carries beside its reaction stay its speech, and only the prefix translates', async (t) => {
    const f = fixture(t);
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'fr', english: false, entries: {
        'code:places.history.reaction': { text: 'Réaction :' }, Settings: { text: 'Réglages' },
    } });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    const reader = mount(f, { readHistory: async () => page([
        { ...row('mine', 'On it.'), role: 'assistant', markdown: true, place_history: { kind: 'delivery', delivery_state: 'delivered', reaction: { summary: 'Settings' } } },
        { ...row('failed', ''), role: 'system', place_history: { kind: 'delivery', delivery_state: 'failed', reaction: { summary: 'failed: Settings' } } },
    ]) });
    await tick();
    createTranslator({ skipRoots: '[data-i18n-authored]', userContent: '', excludeSelector: '' }).applyTo(f.doc.body);
    const rows = [...f.doc.body.querySelectorAll('.place-convo-row')];
    assert.equal(rows[0].querySelector('.chat-markdown').textContent.trim(), 'On it.', 'the words are mounted as speech');
    assert.equal(rows[0].querySelector('.place-convo-reaction').textContent, 'Réaction : Settings');
    assert.equal(rows[0].querySelector('.place-convo-reaction').querySelector('[data-i18n-authored]')?.textContent, 'Settings', 'the summary stays authored');
    assert.equal(rows[1].className, 'place-convo-row is-system', 'a failed receipt keeps its System row');
    assert.equal(rows[1].querySelector('.chat-markdown'), null);
    assert.equal(rows[1].querySelector('.place-convo-reaction').textContent, 'Réaction : failed: Settings');
    reader.close();
});

test('heard facts sit beside the reason with core words and authored signal labels', async (t) => {
    const f = fixture(t);
    const heard = { ...row('heard'), place_history: { kind: 'message', attention: { decision: 'heard', reason: 'no_wake_match' },
        facts: ['direct_message', 'from_bot', 'signal.words'] } };
    const reader = mount(f, { readHistory: async () => page([heard,
        { ...heard, history_id: 'old', place_history: { ...heard.place_history, facts: undefined } },
        { ...heard, history_id: 'empty', place_history: { ...heard.place_history, facts: [] } },
        { ...heard, history_id: 'focus', place_history: { ...heard.place_history, attention: { decision: 'focus_started' } } },
    ]) }, { ...place, facts: [{ id: 'signal.words', label: unsafeText }], labels: { direct_message: 'Mail addressed to you' } });
    await tick();
    const metas = [...f.doc.body.querySelectorAll('.place-convo-meta')];
    assert.deepEqual([...metas[0].querySelectorAll('.place-convo-fact')].map((node) => node.textContent),
        ['Heard; no wake matched', 'Mail addressed to you', 'from a bot', unsafeText]);
    assert.equal(metas[0].querySelectorAll('.place-convo-fact[data-i18n-authored]').length, 2);
    assert.ok(!metas[0].textContent.includes('direct messages'), 'declared core labels also name the reader fact');
    assert.deepEqual(metas.slice(1).map((meta) => meta.querySelectorAll('.place-convo-fact').length), [1, 1, 1]);
    assert.ok(metas.slice(1).every((meta) => meta.querySelectorAll('[data-heard-fact]').length === 0));
    assert.match(metas[3].textContent, /Focus started/);
    assert.equal(f.q('img'), null);
    reader.close();
});

for (const labels of [null, { any_message: 'Every saved arrival', direct_message: 'Mail addressed to you' }]) {
    test(`heard messages show only specific facts (${labels ? 'declared labels' : 'core words'})`, async (t) => {
        const f = fixture(t);
        const rows = [['any_message', 'from_bot', 'direct_message'], [], ['any_message']].map((facts, i) => ({
            ...row(`heard-${i}`), place_history: { kind: 'message', attention: { decision: 'heard', reason: 'no_wake_match' }, facts },
        }));
        const reader = mount(f, { readHistory: async () => page(rows) }, { ...place, labels }); await tick();
        const metas = [...f.doc.body.querySelectorAll('.place-convo-meta')];
        assert.deepEqual(metas.map((meta) => [...meta.querySelectorAll('[data-heard-fact]')].map((node) => node.textContent)),
            [['from a bot', labels?.direct_message || 'addressed to it'], [], []]);
        assert.deepEqual([...metas[0].querySelectorAll('.place-convo-fact')].map((node) => node.textContent),
            ['Heard; no wake matched', 'from a bot', labels?.direct_message || 'addressed to it']);
        assert.equal(f.q('[data-heard-fact="direct_message"]').hasAttribute('data-i18n-authored'), Boolean(labels));
        reader.close();
    });
}

test('heard core facts describe one message while wake sentences keep their policy words', async (t) => {
    const f = fixture(t);
    const facts = ['direct_message', 'group_dm', 'mention', 'reply_to_me', 'my_thread', 'new_issue',
        'new_pull_request', 'review_requested', 'assigned', 'any_message', 'from_bot', 'legacy_addressed'];
    const heard = { ...row('heard'), place_history: { kind: 'message', attention: { decision: 'heard' }, facts } };
    const reader = mount(f, { readHistory: async () => page([heard]) }); await tick();
    assert.deepEqual([...f.doc.body.querySelectorAll('[data-heard-fact]')].map((node) => node.textContent),
        ['addressed to it', 'group message', 'mentions it', 'reply to it', 'in its thread', 'new issue',
            'new pull request', 'review requested', 'assigned to it', 'from a bot', 'addressed to it']);
    assert.deepEqual(facts.map((fact) => wakeFactWord(fact)), ['direct messages', 'group messages', 'mentions', 'replies',
        'replies in its threads', 'new issues', 'new pull requests', 'review requests addressed to me', 'assignments addressed to me',
        'every message', 'also wakes on bot messages', 'messages addressed to it'], 'the wake choices keep their policy words');
    reader.close();
});

for (const late of [false, true]) test(`the sheet reader merges status labels (${late ? 'after' : 'before'} opening) and keeps authored nodes`, async (t) => {
    const f = fixture(t), status = deferred();
    const current = normalizePlace({ ...rawPlace(), source: { url: '/api/extensions/telegram-user-session/status' },
        facts: ['direct_message', 'from_bot', { id: 'signal.words', label: 'PR words' }], labels: { direct_message: 'Declared mail' } });
    const heard = { ...row('heard'), place_history: { kind: 'message', attention: { decision: 'heard' },
        facts: ['any_message', 'direct_message', 'from_bot', 'signal.words'] } };
    const statusUrl = `${current.source.url}?account_id=${encodeURIComponent(current.accountId)}`;
    f.reply(({ url }) => url === statusUrl ? status.promise : page([heard]));
    const sheet = openPlaceSheet(current, { readRooms: async () => index() });
    t.after(() => sheet.close());
    const payload = { text: 'Ready', tone: 'ok', labels: { any_message: 'Every arrival', direct_message: unsafeText } };
    if (!late) status.resolve(payload);
    await tick();
    f.q(`[data-place-room="${room.room_chat_id}"]`).click(); await tick();
    const words = () => [...f.doc.body.querySelectorAll('[data-heard-fact]')].map((node) => node.textContent);
    assert.deepEqual(words(), [late ? 'Declared mail' : unsafeText, 'from a bot', 'PR words']);
    const message = f.q('.place-convo-text'), article = f.q('.place-convo-row');
    if (late) { status.resolve(payload); await tick(); }
    assert.deepEqual(words(), [unsafeText, 'from a bot', 'PR words']);
    assert.equal(f.q('.place-convo-text'), message);
    assert.equal(f.q('.place-convo-row'), article);
    assert.ok(f.q('[data-heard-fact="direct_message"]').hasAttribute('data-i18n-authored'));
    assert.equal(f.q('img'), null);
    assert.deepEqual(sheet.place.labels, { direct_message: 'Declared mail' });
    assert.equal(f.requests.filter(({ url }) => url === statusUrl).length, 1);
});

test('reader labels return to core words when absent without replacing the retained message', async (t) => {
    const f = fixture(t);
    const heard = { ...row('heard'), place_history: { kind: 'message', attention: { decision: 'heard' }, facts: ['direct_message'] } };
    const reader = mount(f, { readHistory: async () => page([heard]) }, { ...place, labels: { direct_message: 'Mail addressed to you' } });
    await tick();
    const fact = f.q('[data-heard-fact]'), message = f.q('.place-convo-text');
    assert.equal(fact.textContent, 'Mail addressed to you');
    assert.ok(fact.hasAttribute('data-i18n-authored'));
    reader.updatePlace(place);
    assert.equal(fact.textContent, 'addressed to it');
    assert.equal(fact.hasAttribute('data-i18n-authored'), false);
    assert.equal(f.q('.place-convo-text'), message);
    reader.close();
});

test('a held unchecked reply keeps its whole authored text below the System line, never a checked claim', async (t) => {
    const f = fixture(t);
    const heldText = `My reply\n\n${unsafeText}\n${'More of my words. '.repeat(300)}`;
    const held = { ...row('held', 'Reply held: mailbox is Silent'), role: 'system',
        place_history: { kind: 'notice', held_text: heldText, held: true, checked: false } };
    const rows = [held, ...[{ held: false }, { checked: true }, { checked: undefined }, { held_text: undefined }]
        .map((fields, i) => ({ ...held, history_id: `other-${i}`, place_history: { ...held.place_history, ...fields } }))];
    const reader = mount(f, { readHistory: async () => page(rows) }); await tick();
    const articles = [...f.doc.body.querySelectorAll('.place-convo-row')];
    assert.equal(articles[0].querySelector('.place-convo-who').textContent, 'System');
    assert.deepEqual(articles[0].children.slice(1).map((node) => node.textContent), ['Reply held: mailbox is Silent', 'held, unchecked', heldText.replaceAll('\n', '')]);
    assert.equal(articles[0].children.at(-1).querySelectorAll('br').length, 3, 'Markdown preserves the line breaks');
    assert.ok(articles[0].children.at(-1).getAttribute('data-i18n-authored') !== null);
    assert.ok(articles.slice(1).every((article) => !article.textContent.includes('held, unchecked') && !article.textContent.includes(heldText)));
    assert.equal(f.q('img'), null);
    reader.close();
});

test('new reader words translate while the sending account, signal and held words remain authored', async (t) => {
    const f = fixture(t);
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'fr', english: false, entries: {
        'as {label}': { text: 'comme {label}' }, 'code:places.identity.as_you': { text: 'comme vous' },
        'code:places.history.held_unchecked': { text: 'retenu, non vérifié' },
        'code:places.wake.direct_message': { text: 'messages directs' },
        'code:places.heard.direct_message': { text: 'adressé à vous' },
        'code:places.heard.from_bot': { text: 'd’un bot' }, Settings: { text: 'Réglages' },
    } });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    const reader = mount(f, { readHistory: async () => page([
        { ...row('out', 'Settings'), role: 'assistant', place_history: { kind: 'delivery', sends_as: { id: 'id', label: 'Settings', kind: 'user' }, sends_as_owner: false } },
        { ...row('heard', 'Settings'), place_history: { kind: 'message', attention: { decision: 'heard' }, facts: ['any_message', 'direct_message', 'from_bot', 'signal.words'] } },
        { ...row('held', 'System line'), role: 'system', place_history: { kind: 'notice', held_text: 'Settings', held: true, checked: false } },
    ]) }, { ...place, facts: [{ id: 'signal.words', label: 'Settings' }] });
    await tick();
    createTranslator({ skipRoots: '[data-i18n-authored]', userContent: '', excludeSelector: '' }).applyTo(f.doc.body);
    const rows = [...f.doc.body.querySelectorAll('.place-convo-row')];
    assert.match(rows[0].textContent, /comme Settings/);
    assert.deepEqual([...rows[1].querySelectorAll('[data-heard-fact]')].map((node) => node.textContent), ['adressé à vous', 'd’un bot', 'Settings']);
    assert.equal(wakeFactWord('direct_message'), 'messages directs');
    assert.match(rows[2].textContent, /retenu, non vérifiéSettings/);
    assert.ok(rows.every((node) => !node.textContent.includes('Réglages')));
    reader.close();
});

test('a fact that names the work a message went to asks for its words, never the work; a kind only a connector knows stays as spelled', async (t) => {
    const read = overlayPage(t, { doc: fixture(t).doc });
    const f = { doc: read.doc, q: (selector) => read.doc.body.querySelector(selector) };
    const reader = mount(f, { readHistory: async () => page([{ ...row('heard', 'Settings'), sender_label: 'Settings', place_history: { kind: 'message',
        attention: { decision: 'heard', reason: 'conversation_work', recipient: 'quill-7f3a' }, facts: ['direct_message', 'signal.quill_mail'] } }]) });
    await tick();
    read.read(f.doc.body);
    assert.deepEqual(read.asked().filter((key) => /quill/i.test(key)), []);
    assert.deepEqual(['Passed to work {id}', 'code:places.heard.direct_message'].map((key) => read.asked().includes(key)), [true, true]);
    assert.equal(f.q('.place-convo-who').textContent, 'Settings');
    assert.match(f.q('.place-convo-meta').textContent, /Passed to work quill-7f3a/);
    reader.close();
});

test('page, pending import, range gaps and unknown coverage have distinct words', () => {
    assert.doesNotMatch(capturedWindowNote({has_more: false, window:{complete:false,truncated_by:['page']}}), /unavailable|incomplete/);
    assert.match(capturedWindowNote({has_more:true,window:{complete:false,truncated_by:['page']}}), /Earlier saved/);
    assert.match(capturedWindowNote({window:{complete:false,truncated_by:['chat_importing']}}), /still being imported/);
    assert.match(capturedWindowNote({window:{complete:false,truncated_by:['page']},coverage:{spans:{chat:{gaps:['malformed_jsonl']}}}}), /unavailable/);
    assert.match(capturedWindowNote({}), /not fully reported/);
    assert.match(placeRoomsHtml({rooms:[],coverage}), /No saved conversation found in this index/);
    assert.match(placeRoomsHtml({rooms:[],coverage:{...coverage,importing:true}}), /still being imported/);
});

test('a thread row says it is a thread in its one meta line; the raw thread id stays off its face', () => {
    const thread = { room_chat_id: 7, label: 'joi-eva_agentic-bots', last_at: '2026-11-02T10:14:00Z', unanswered_count: 0,
        thread_id: '1793546052.282509' };
    const html = placeRoomsHtml({ rooms: [thread], coverage: {} });
    const face = html.replace(/<[^>]+>/g, ' ');
    assert.doesNotMatch(face, /1793546052|Thread:/, 'no id on the row');
    assert.match(face, /thread ·/);
    assert.match(html, /title="Thread 1793546052\.282509"/, 'the id is still there for whoever looks for it');
    assert.doesNotMatch(placeRoomsHtml({ rooms: [{ ...thread, thread_id: '' }], coverage: {} }), /thread ·|title=/);
});

test('reader forwards large IDs, retries exact cursor and excludes progress/evidence', async (t) => {
    const f=fixture(t); const cursor='opaque /+?&cursor'; let attempt=0;
    f.reply(({url}) => {
        const query=new URL(url,'http://local').searchParams;
        assert.equal(query.get('chat_id'),String(room.room_chat_id));
        assert.equal(query.get('cursor'),attempt===0 ? null : cursor); attempt+=1;
        if (attempt===1) return page([row('new'),{...row('thought','hidden thought'),is_progress:true}, {history_id:'evidence',text:'hidden evidence',role:'system'}],cursor);
        if (attempt===2) throw new Error(unsafeText);
        if (attempt===3) return page([],cursor);
        return page([row('old','older'),row('new')]);
    });
    const reader=mount(f); await tick();
    assert.equal(f.q('img'),null);
    assert.equal(f.q('[data-history-messages]').childElementCount,1);
    f.q('[data-history-older]').click(); await tick();
    assert.equal(f.q('[data-history-status]').textContent,unsafeText);
    f.q('[data-history-retry]').click(); await tick();
    assert.match(f.q('[data-history-status]').textContent,/no page was skipped/);
    f.q('[data-history-retry]').click(); await tick();
    assert.equal(f.q('[data-history-messages]').childElementCount,2);
    assert.equal(f.q('[data-history-messages]').firstElementChild.querySelector('.chat-markdown').textContent,'older');
    assert.equal(f.q('[data-history-older]').hidden,true); assert.equal(attempt,4); reader.close();
});

test('partial ranges retry their own page token and keep gaps on other loaded ranges', async (t) => {
    const f=fixture(t); const requests=[]; let repaired=false;
    const reader=mount(f,{readHistory:async ({cursor})=>{
        requests.push(cursor);
        if (cursor==='same-page') { repaired=true; return {...page([row('new')],'older'),page_cursor:'same-page'}; }
        if (cursor==='older') return {...page([row('old')]),window:{complete:false,truncated_by:['page']}};
        return {...page([row('new')],'older'),page_cursor:'same-page',window:{complete:false,truncated_by:['chat_malformed_jsonl']}};
    }}); await tick();
    f.q('[data-history-older]').click(); await tick();
    assert.match(f.q('[data-history-coverage]').textContent,/unavailable/);
    f.q('[data-history-range]').click(); await tick();
    assert.equal(repaired,true); assert.deepEqual(requests,[null,'older','same-page']);
    assert.doesNotMatch(f.q('[data-history-coverage]').textContent,/unavailable/); reader.close();
});

// #5517 bounds an older read by stored rows and bytes, so one physical portion can hold only rows the Place
// sheet filters (progress, replay evidence, rows without place facts). The gesture that meets such a portion
// keeps reading inside itself, so a single Load older never looks dead.
test('one Load older gesture walks a portion of only hidden rows until a shown row lands', async (t) => {
    const f = fixture(t); const asked = []; const told = [];
    const reader = mount(f, { readHistory: async ({ cursor, tags }) => {
        asked.push(cursor); told.push(tags);
        if (cursor === null) return page([row('new', 'newest')], 'p1');
        if (cursor === 'p1') return page([{ ...row('step', 'hidden step'), is_progress: true },
            { history_id: 'evidence', text: 'hidden evidence', role: 'system' }], 'p2');
        return page([row('old', 'older')]);
    } });
    await tick();
    f.q('[data-history-older]').click(); await tick();
    assert.deepEqual(asked, [null, 'p1', 'p2'], 'one gesture read both bounded portions');
    assert.deepEqual(told.map((tags) => tags.mode), ['newest', 'older', 'older']);
    assert.deepEqual(shownTexts(f), ['older', 'newest']);
    assert.equal(f.q('[data-history-older]').hidden, true, 'the walk ended where saved history ends');
    assert.equal(f.q('[data-history-status]').textContent, '');
    reader.close();
});

test('a gesture whose every older portion is hidden lands the beginning, not a dead silence', async (t) => {
    const f = fixture(t); const asked = [];
    const reader = mount(f, { readHistory: async ({ cursor }) => {
        asked.push(cursor);
        if (cursor === null) return page([row('new', 'newest')], 'p1');
        if (cursor === 'p1') return page([{ ...row('h1'), is_progress: true }], 'p2');
        return page([{ ...row('h2'), is_progress: true }]);
    } });
    await tick();
    f.q('[data-history-older]').click(); await tick();
    assert.deepEqual(asked, [null, 'p1', 'p2']);
    assert.deepEqual(shownTexts(f), ['newest'], 'nothing new is shown because nothing shown was saved there');
    assert.match(f.q('[data-history-coverage]').textContent, /Start of the record saved when this was read\./);
    assert.equal(f.q('[data-history-older]').hidden, true);
    reader.close();
});

test('a walk that fails midway keeps what it landed and resumes from the unread portion', async (t) => {
    const f = fixture(t); const asked = [];
    const reader = mount(f, { readHistory: async ({ cursor }) => {
        asked.push(cursor);
        if (cursor === null) return page([row('new', 'newest')], 'p1');
        if (cursor === 'p1') return page([{ ...row('h1'), is_progress: true }], 'p2');
        if (asked.length === 3) throw new Error('Saved history is busy.');
        return page([row('old', 'older')]);
    } });
    await tick();
    f.q('[data-history-older]').click(); await tick();
    assert.equal(f.q('[data-history-status]').textContent, 'Saved history is busy.');
    assert.deepEqual(shownTexts(f), ['newest'], 'the landed hidden-only portion paints nothing new, honestly');
    assert.equal(f.q('[data-history-older]').hidden, false, 'the walk still has somewhere older to go');
    f.q('[data-history-retry]').click(); await tick();
    assert.deepEqual(asked, [null, 'p1', 'p2', 'p2'], 'retry resumes at the unread portion, never re-lands the first');
    assert.deepEqual(shownTexts(f), ['older', 'newest']);
    reader.close();
});

test('an invalid continuation refuses to pretend: nothing lands and the retry rereads that same portion', async (t) => {
    const f = fixture(t); const asked = [];
    const reader = mount(f, { readHistory: async ({ cursor }) => {
        asked.push(cursor);
        if (cursor === null) return page([row('new', 'newest')], 'p1');
        if (cursor === 'p1') return page([{ ...row('h1'), is_progress: true }], 'p2');
        return page([{ ...row('h2'), is_progress: true }], 'p2');  // a page that repeats its own cursor
    } });
    await tick();
    f.q('[data-history-older]').click(); await tick();
    assert.match(f.q('[data-history-status]').textContent, /no page was skipped/);
    assert.deepEqual(asked, [null, 'p1', 'p2']);
    assert.deepEqual(shownTexts(f), ['newest'], 'the refused portion landed nothing');
    f.q('[data-history-retry]').click(); await tick();
    assert.deepEqual(asked, [null, 'p1', 'p2', 'p2'], 'retry rereads the refused portion itself');
    reader.close();
});

test('closing during the walk aborts the pending portion and ignores its late answer', async (t) => {
    const f = fixture(t); const pending = deferred(); let signal; const asked = [];
    const reader = mount(f, { readHistory: (request) => {
        asked.push(request.cursor);
        if (request.cursor === null) return Promise.resolve(page([row('new', 'newest')], 'p1'));
        if (request.cursor === 'p1') return Promise.resolve(page([{ ...row('h1'), is_progress: true }], 'p2'));
        signal = request.signal; return pending.promise;
    } });
    await tick();
    f.q('[data-history-older]').click(); await tick();
    assert.deepEqual(asked, [null, 'p1', 'p2'], 'the walk had begun when the reader was closed');
    f.q('[data-history-back]').click(); reader.close();
    assert.equal(signal.aborted, true);
    pending.resolve(page([row('late', 'late older')])); await tick();
    assert.equal(f.q('.place-convo'), null);
});

test('a letter of the opened work ends the walk even on a progress row', async (t) => {
    const f = fixture(t); const asked = [];
    // The receiving side of a linked Ouroboros (`peer_letter_card` rides the work's own progress line).
    const letter = { history_id: 'chat:l', role: 'assistant', text: 'a letter step', task_id: 'letter-1', is_progress: true,
        ts: '2026-12-15T10:00:00Z', peer_letter_card: { letter_id: 'L1', to: 'Velm', to_seed: 'install-velm',
            text: 'Count the files.', state: 'accepted_running', phase: 'running', ceiling_usd: 1, spent_usd: null } };
    const host = f.doc.createElement('div'); f.doc.body.append(host);
    const work = { taskId: 'letter-1', title: 'Installer test', from: 'Mac', status: 'completed' };
    const reader = mountPlaceHistory(host, place, { ...room, work }, { onBack: () => reader.close(),
        readHistory: async ({ cursor }) => {
            asked.push(cursor);
            if (cursor === null) return page([row('new', 'newest')], 'p1');
            return page([letter], 'p2');  // a bounded portion whose one row is the letter on progress
        } });
    await tick();
    host.querySelector('[data-history-older]').click(); await tick();
    assert.deepEqual(asked, [null, 'p1'], 'the letter landed, so the walk stopped without reading p2');
    const card = host.querySelector('.peer-letter-card');
    assert.equal(card.dataset.letterId, 'L1');
    assert.equal(card.querySelector('.peer-letter-text').textContent, 'Count the files.');
    assert.equal(host.querySelector('[data-history-older]').hidden, false, 'saved history still has more');
    reader.close();
});

test('split Place ranges interleave letter and chat by time while preserving imported ties and exact range Retry', async t => {
    const f = fixture(t), asked = [];
    const at = minute => `2026-12-15T10:${minute}:00Z`;
    const chat = (seq, minute, text, legacyCall = false) => ({ ...row(`chat:${seq}`, text), ts: at('59'), reading_at: at(minute),
        history_position: { source: 'chat', offset: seq }, place_history: { kind: 'message', ...(!legacyCall && { sent_at: at(minute) }) } });
    const letter = (seq, minute, text) => ({ history_id: `progress:${seq}`, ts: at(minute), role: 'assistant',
        text, is_progress: true, task_id: 'letter-work', history_position: { source: 'progress', offset: seq },
        peer_letter_card: { letter_id: `L${seq}`, state: 'accepted_running', text, to: 'Velm' } });
    const chrono = { spans: { chat: { chain: 'dialog-chrono-500' } } };
    const caption = chat(1, '10', 'legacy call caption', true);
    const first = { ...page([chat(2, '00', 'first imported'), caption, letter(1, '10', '10:10 letter')], 'p2'),
        page_cursor: 'range-1', continues_page: true, coverage: chrono, window: { complete: false, truncated_by: ['progress_projection_failed'] } };
    const second = { ...page([chat(400, '00', 'older imported tie'), letter(9, '05', '10:05 letter')]), page_cursor: 'range-2', coverage: chrono };
    const host = f.doc.createElement('div'); f.doc.body.append(host);
    const reader = mountPlaceHistory(host, place, { ...room, work: { taskId: 'letter-work' } }, { onBack: () => reader.close(),
        readHistory: async ({ cursor }) => {
            asked.push(cursor);
            if (cursor === null) return { ...page([chat(100, '55', 'newest')], 'p1'), coverage: chrono };
            if (cursor === 'p1') return first;
            if (cursor === 'range-1') return { ...first, messages: [chat(2, '00', 'first imported'), { ...caption, text: 'repaired caption' }, letter(1, '10', '10:10 letter')],
                window: { complete: false, truncated_by: ['page'] } };
            return second;
        } });
    await tick();
    const texts = () => host.querySelector('[data-history-messages]').children.map(node =>
        (node.querySelector('.peer-letter-text') || node.querySelector('.place-convo-text')).textContent);
    host.querySelector('[data-history-older]').click(); await tick();
    assert.deepEqual(texts(), ['first imported', 'legacy call caption', '10:10 letter', 'newest']);
    host.querySelector('[data-history-older]').click(); await tick();
    assert.deepEqual(texts(), ['older imported tie', 'first imported', '10:05 letter', 'legacy call caption', '10:10 letter', 'newest']);
    assert.equal(host.querySelector('[data-history-messages]').children[3].querySelector('time').getAttribute('datetime'),
        caption.ts, 'the old call still shows its own time');
    host.querySelector('[data-history-range]').click(); await tick();
    assert.deepEqual(asked, [null, 'p1', 'p2', 'range-1']);
    assert.deepEqual(texts(), ['older imported tie', 'first imported', '10:05 letter', 'repaired caption', '10:10 letter', 'newest']);
    reader.close();
});

for (const minute of ['05', '15']) {
    test(`a ${minute}-minute Place letter keeps the row selected while waiting, in a scaled, partial viewport`, async t => {
        const f = fixture(t), pending = deferred(), box = f.doc.createElement('div'), host = f.doc.createElement('div');
        const scale = 1.5, rowHeight = 40, edge = 50, at = min => `2026-12-15T10:${min}:00+00:00`;
        box.dataset.placeBody = ''; box.append(host); f.doc.body.append(box);
        Object.assign(box, { clientTop: 2, clientHeight: 65, offsetHeight: 70,
            getBoundingClientRect: () => ({ top: edge, height: 70 * scale }), scrollTo: ({ top }) => { box.scrollTop = top; } });
        const feed = () => host.querySelector('[data-history-messages]');
        const offset = () => 100 + (host.querySelector('[data-history-status]').textContent ? 12 : 0);
        Object.defineProperty(box, 'scrollHeight', { get: () => offset() + rowHeight * feed().children.length });
        const make = f.doc.createElement;
        f.doc.createElement = tag => {
            const node = make(tag);
            if (tag === 'article') node.getBoundingClientRect = () => {
                const top = edge + scale * (box.clientTop + offset() + rowHeight * feed().children.indexOf(node) - box.scrollTop);
                return { top, bottom: top + scale * rowHeight, height: scale * rowHeight };
            };
            return node;
        };
        const chat = min => ({ ...row(`chat:${min}`, min), ts: at(min) });
        const progress = { history_id: 'progress:3', role: 'assistant', is_progress: true, task_id: 'letter-work', ts: at(minute),
            text: 'Letter', peer_letter_card: { letter_id: 'L', state: 'accepted_running', text: 'Letter', to: 'Velm' } };
        const reader = mountPlaceHistory(host, place, { ...room, work: { taskId: 'letter-work' } }, { onBack: () => reader.close(),
            readHistory: async ({ cursor }) => cursor === null ? page([chat('50')], 'part:0')
                : cursor === 'part:0' ? { ...page([chat('00'), chat('10'), chat('20')], 'part:1'), continues_page: true }
                : pending.promise });
        const older = host.querySelector('[data-history-older]');
        await tick(); older.click(); await tick();
        box.scrollTop = offset() + 3;
        older.click(); await tick();
        // A wheel/gesture while the network waits now shows the second row with its first 7 CSS pixels clipped.
        box.scrollTop = offset() + rowHeight + 7;
        const reading = () => feed().children.find(node => node.querySelector('.place-convo-text')?.textContent === '10');
        const before = reading().getBoundingClientRect().top;
        pending.resolve(page([progress])); await tick();
        assert.equal(reading().getBoundingClientRect().top, before,
            'only a change above the actual passage can move the scroll offset');
        reader.close();
    });
}

test('room API validates identity, safe integers, unknown count and coverage', async (t) => {
    const f=fixture(t); const controller=new AbortController(); f.reply(()=>index());
    assert.deepEqual(await readPlaceRooms(place.id,{signal:controller.signal}),{rooms:[room],coverage});
    assert.equal(f.requests[0].signal,controller.signal); assert.equal(f.requests[0].cache,'no-store');
    for(const invalid of [{...index(),place_id:'different'},{...index(),rooms:null},{...index(),coverage:null},index([{...room,room_chat_id:Number.MAX_SAFE_INTEGER+1}]),index([{...room,room_chat_id:0}]),index([{...room,room_chat_id:String(room.room_chat_id)}]),index([{...room,unanswered_count:-1}])]) {
        f.reply(()=>invalid); await assert.rejects(readPlaceRooms(place.id),/could not be read/);
    }
});

test('Back disposal aborts pending read and ignores its late answer', async (t) => {
    const f=fixture(t); const pending=deferred(); let signal;
    const reader=mount(f,{readHistory: (request)=>{signal=request.signal;return pending.promise}});
    f.q('[data-history-back]').click(); reader.close(); assert.equal(signal.aborted,true);
    pending.resolve(page([row('late')])); await tick(); assert.equal(f.q('.place-convo'),null);
});

test('connector section counts its own places without listing them, and aborts on disposal', async (t) => {
    const f=fixture(t);
    for(const [count, words] of [[0,'No place yet'],[1,'1 place'],[2,'2 places']]) {
        const host=f.doc.createElement('section'); f.doc.body.append(host);
        const supplied=Array.from({length:count},(_,i)=>normalizePlace(rawPlace(String(i))));
        let signal;
        const dispose=mountConnectorPlaces(host,'telegram-user-session',{read:async (request)=>{signal=request.signal;return {places:[...supplied,normalizePlace({...rawPlace('foreign'),connector:'elsewhere'})]}}});
        await tick();
        assert.match(host.textContent, new RegExp(`${words} · Circles$`), 'another connector\'s place is not counted');
        assert.deepEqual(doorIn(host.innerHTML, 'data-circles-open'), drawnDoor('Circles', false), 'Circles is another place: the chevron drawn after its word');
        assert.equal(host.querySelectorAll('[data-place-open]').length,0,'the places are listed once, on Circles');
        assert.equal(host.querySelector('[data-place-connect]'),null);
        dispose(); assert.equal(signal.aborted,true); host.remove();
    }
});

test('the connector section\'s one door leads to Circles, leaving the sheet first', async (t) => {
    const f=fixture(t); const host=f.doc.createElement('section'); f.doc.body.append(host); let left=0;
    // This window double has no dispatchEvent of its own: record what the door asks the shell for.
    const asked=[]; f.doc.defaultView.dispatchEvent=(event)=>{ if (event.type==='ouro:open-circles') asked.push(event.detail); };
    t.after(()=>{ delete f.doc.defaultView.dispatchEvent; });
    const dispose=mountConnectorPlaces(host,'telegram-user-session',{leave:()=>{left+=1;},read:async ()=>({places:[]})});
    await tick();
    host.querySelector('[data-circles-open]').click(); await tick();
    assert.equal(left,1,'the connector sheet leaves before Circles opens');
    assert.deepEqual(asked,[{}]);
    assert.deepEqual(f.requests.map((request)=>request.url),[],'nothing else is read or written');
    dispose();
});

test('translation preserves authored messages while chrome translates', async (t) => {
    const f=fixture(t); f.reply(()=>page([row('authored','Settings')])); const reader=mount(f); await tick();
    const chrome=f.doc.createElement('button'); chrome.textContent='Settings'; f.doc.body.append(chrome);
    setMissTransport(()=>Promise.resolve({ok:true}));
    applyPayload({language:'fr',english:false,revision:1,entries:{Settings:{text:'Translated chrome'}}});
    t.after(()=>{applyPayload({language:'',english:true,entries:{}});setMissTransport(null)});
    createTranslator({skipRoots:'[data-i18n-authored]',userContent:'',excludeSelector:''}).applyTo(f.doc.body);
    assert.equal(f.q('.chat-markdown').textContent,'Settings'); assert.equal(chrome.textContent,'Translated chrome'); reader.close();
});

const viewChanged = () => Object.assign(new Error('history_view_changed'), { status: 409, body: { reason_code: 'history_view_changed' } });
const shownTexts = (f) => [...f.q('[data-history-messages]').children].map((node) => node.querySelector('.chat-markdown').textContent);

test('a changed view midway through hidden portions replaces the chain at once', async (t) => {
    const f = fixture(t), asked = [];
    const reader = mount(f, { readHistory: async ({ cursor }) => {
        asked.push(cursor);
        if (asked.length === 1) return page([row('new', 'newest')], 'p1');
        if (cursor === 'p1') return page([{ ...row('h1'), is_progress: true }], 'p2');
        if (cursor === 'p2') throw viewChanged();
        return page([row('imported', 'new order')]);
    } });
    await tick(); f.q('[data-history-older]').click(); await tick();
    assert.deepEqual(asked, [null, 'p1', 'p2', null]);
    assert.deepEqual(shownTexts(f), ['new order']);
    reader.close();
});

test('a changed view rereads the newest page and replaces the shown ranges only once it arrives', async (t) => {
    const f = fixture(t); const requests = []; const fresh = deferred(); let busyOnce = true; const told = [];
    const reader = mount(f, { readHistory: async ({ cursor, tags }) => {
        requests.push(cursor); told.push(tags);
        if (requests.length === 1) return page([row('live', 'newest live')], 'stored-order');
        if (cursor === 'stored-order') throw viewChanged();  // the room's first import changed its view
        if (busyOnce) { busyOnce = false; throw new Error('Saved history is busy.'); }
        return fresh.promise;
    } });
    await tick();
    f.q('[data-history-older]').click(); await tick(); await tick();
    assert.deepEqual(requests, [null, 'stored-order', null], 'the refused cursor is never resent');
    assert.equal(f.q('[data-history-status]').textContent, 'Saved history is busy.');
    assert.deepEqual(shownTexts(f), ['newest live'], 'a failed fresh read keeps the shown ranges');
    f.q('[data-history-retry]').focus(); f.q('[data-history-retry]').click(); await tick();
    assert.deepEqual(requests, [null, 'stored-order', null, null], 'Try again rereads the newest page');
    assert.deepEqual(shownTexts(f), ['newest live'], 'the shown ranges stay while the fresh read runs');
    fresh.resolve(page([row('imported', 'earlier imported'), row('live', 'newest live')], 'time-order')); await tick();
    assert.deepEqual(shownTexts(f), ['earlier imported', 'newest live']);
    assert.equal(f.q('[data-history-status]').textContent, 'Saved history changed, so it was read again from the newest messages.');
    assert.equal(f.q('[data-history-retry]').hidden, true);
    assert.equal(f.doc.activeElement, f.q('[data-history-older]'), 'focus stays in the reader');
    f.q('[data-history-older]').click(); await tick();
    assert.equal(requests.at(-1), 'time-order');
    // Each read says why, which the server counts: the same vocabulary as a room's reads.
    assert.deepEqual(told, [{ reason: 'open', mode: 'newest' }, { reason: 'navigate', mode: 'older' },
        { reason: 'navigate', mode: 'newest', decision: 'view_changed' }, { reason: 'retry', mode: 'newest' },
        { reason: 'navigate', mode: 'older' }]);
    reader.close();
});

test('a changed view met by Retry this range replaces the chain too; closing ignores the late fresh page', async (t) => {
    const f = fixture(t); const requests = []; const fresh = deferred(); let signal; const told = [];
    const reader = mount(f, { readHistory: async ({ cursor, signal: aborted, tags }) => {
        requests.push(cursor); told.push(tags);
        if (requests.length === 1) return { ...page([row('live', 'newest live')], 'older'), page_cursor: 'same-page', window: { complete: false, truncated_by: ['chat_malformed_jsonl'] } };
        if (cursor === 'same-page') throw viewChanged();
        signal = aborted; return fresh.promise;
    } });
    await tick();
    f.q('[data-history-range]').click(); await tick(); await tick();
    assert.deepEqual(requests, [null, 'same-page', null]);
    assert.deepEqual(told.slice(1), [{ reason: 'retry', mode: 'page' }, { reason: 'retry', mode: 'newest', decision: 'view_changed' }]);
    reader.close(); assert.equal(signal.aborted, true);
    fresh.resolve(page([row('late', 'late answer')])); await tick();
    assert.equal(f.q('.place-convo'), null);
});

// An instant on the viewer's clock, worded as the device's locale words it (`Mar 1, 2024, 10:00 AM` in English).
const timeWords = (iso, year = {}) => new Date(iso).toLocaleString([],
    { ...year, month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
const withYear = { year: 'numeric' };

test('a time outside the current year names its year, in rows and in the room list', async (t) => {
    const year = new Date().getFullYear();
    const f = fixture(t);
    f.reply(() => page([{ ...row('then', 'two years ago'), ts: `${year - 2}-06-15T12:00:00Z` }, { ...row('now', 'this year'), ts: `${year}-06-15T12:00:00Z` }]));
    const reader = mount(f); await tick();
    const times = [...f.doc.body.querySelectorAll('time')].map((node) => node.textContent);
    assert.deepEqual(times, [timeWords(`${year - 2}-06-15T12:00:00Z`, withYear), timeWords(`${year}-06-15T12:00:00Z`)]);
    const lastAt = `${year - 1}-03-01T08:00:00Z`;
    assert.ok(placeRoomsHtml({ rooms: [{ ...room, last_at: lastAt }], coverage }).includes(`>${timeWords(lastAt, withYear)}</time>`));
    reader.close();
});

test('the start is the record saved when it was read; Refresh history reads the newest page again', async (t) => {
    const f = fixture(t); const requests = []; const told = [];
    const reader = mount(f, { readHistory: async ({ cursor, tags }) => {
        requests.push(cursor); told.push(tags);
        if (requests.length === 1) return page([row('b', 'newest')], 'older');
        if (cursor === 'older') return page([row('a', 'oldest as read')]);
        return page([row('z', 'imported since'), row('b', 'newest')], 'after-import');
    } });
    await tick();
    assert.equal(f.q('[data-history-refresh]').hidden, false);
    f.q('[data-history-older]').click(); await tick();
    assert.match(f.q('[data-history-coverage]').textContent.trim(), /^Start of the record saved when this was read\. Refresh history to include anything saved since\./);
    f.q('[data-history-refresh]').click();
    assert.equal(f.q('[data-history-refresh]').disabled, true, 'one read at a time');
    await tick();
    assert.deepEqual(requests, [null, 'older', null]);
    assert.deepEqual(told.at(-1), { reason: 'refresh', mode: 'newest' });
    assert.deepEqual(shownTexts(f), ['imported since', 'newest']);
    assert.match(f.q('[data-history-coverage]').textContent, /Earlier saved records are available\./);
    assert.equal(f.q('[data-history-refresh]').disabled, false); reader.close();
});

test('a row shows the send time its arrival recorded; the title keeps when it was actually saved', async (t) => {
    const imported = { ...row('i', 'imported'), ts: '2024-03-01T10:00:00+00:00', place_history: { kind: 'message',
        sent_at: '2024-03-01T10:00:00+00:00', historical_import: { authorship: 'participant', received_at: '2026-10-26T09:00:00+00:00' } } };
    const late = { ...row('l', 'late live'), ts: '2026-10-26T09:05:00+00:00', place_history: { kind: 'message', sent_at: '2026-10-26T08:00:00+00:00' } };
    const receipt = { ...row('r', 'receipt'), ts: '2026-10-26T09:06:00+00:00', place_history: { kind: 'delivery' } };
    assert.deepEqual(shownTime(imported), { at: imported.ts, title: 'Sent 2024-03-01T10:00:00+00:00 · saved 2026-10-26T09:00:00+00:00' });
    assert.deepEqual(shownTime(late), { at: '2026-10-26T08:00:00+00:00', title: 'Sent 2026-10-26T08:00:00+00:00 · saved 2026-10-26T09:05:00+00:00' });
    assert.deepEqual(shownTime(receipt), { at: receipt.ts, title: receipt.ts }, 'no send time is invented');
    // Read in 2026 whatever year the run is in, so the 2026 rows carry no year (a year shown is the test above).
    t.mock.timers.enable({ apis: ['Date'], now: Date.parse('2026-12-08T12:00:00Z') });
    const f = fixture(t); f.reply(() => page([imported, late, receipt])); const reader = mount(f); await tick();
    const times = [...f.doc.body.querySelectorAll('time')];
    assert.deepEqual(times.map((node) => node.getAttribute('datetime')), [imported.ts, '2026-10-26T08:00:00+00:00', receipt.ts]);
    // The late row says when it was sent (08:00 UTC), not when it was saved (09:05 UTC).
    assert.deepEqual(times.map((node) => node.textContent),
        [timeWords(imported.ts, withYear), timeWords('2026-10-26T08:00:00+00:00'), timeWords(receipt.ts)]); reader.close();
});

test('a current refused read takes the saved conversation text; a failed one, or one the closed sheet left, does not', async (t) => {
    // The Place sheet reads history outside any room (chat_preview.js previewsRefused): the session's refusal is the same.
    const f = fixture(t), prior = globalThis.localStorage, storage = memoryStorage(), { values } = storage;
    globalThis.localStorage = storage;
    t.after(() => { globalThis.localStorage = prior; });
    const room = previewEntryKey(PREVIEW_SCOPE, [1, '']);
    const seed = () => { values.set(PREVIEW_KEY, PREVIEW_RECORD); values.set(room, '{"read":1,"rows":[]}'); };
    const failing = (status) => async () => { throw Object.assign(new Error('Authentication required.'), { status }); };
    seed();
    let reader = mount(f, { readHistory: failing(500) }); await tick();
    assert.equal(values.has(room), true, 'a failed read is no statement about the session');
    reader.close();
    reader = mount(f, { readHistory: failing(401) }); await tick();
    assert.deepEqual([...values.keys()], [], 'a current refusal takes the record and every entry at once');
    reader.close();
    seed();
    const pending = deferred();
    reader = mount(f, { readHistory: () => pending.promise.then(failing(403)) });
    f.q('[data-history-back]').click(); reader.close();
    pending.resolve(); await tick(); await tick();
    assert.equal(values.has(room), true, 'a read the closed sheet abandoned decides nothing');
});

test('a room opened for a work a letter started reads that work\'s own rows; any other room stays its speech only', async (t) => {
    // The receiving side of a linked Ouroboros: the work's room holds its answer and summary, which carry no place facts
    // (they are the work's, not the place's speech). Opened from that work's record, they read under one line naming it.
    const f = fixture(t);
    const answer = { history_id: 'chat:a', role: 'assistant', text: 'It failed on a space in %TEMP%.', task_id: 'letter-1' };
    const summary = { history_id: 'chat:s', role: 'system', text: 'Done. Root task letter-1.', task_id: 'letter-1' };
    const other = { history_id: 'chat:o', role: 'assistant', text: 'Another work\'s answer.', task_id: 'letter-2' };
    const progress = { history_id: 'progress:p', role: 'assistant', text: 'still working', task_id: 'letter-1', is_progress: true };
    const host = f.doc.createElement('div'); f.doc.body.append(host);
    const work = { taskId: 'letter-1', title: 'Installer test', from: 'Mac', status: 'completed' };
    const reader = mountPlaceHistory(host, place, { ...room, work }, { onBack: () => reader.close(),
        readHistory: async () => page([answer, summary, other, progress]) });
    await tick();
    const rows = [...host.querySelectorAll('.place-convo-row')];
    assert.deepEqual(rows.map((node) => node.querySelector('.place-convo-text').textContent), [answer.text, summary.text]);
    assert.deepEqual(rows.map((node) => node.querySelector('.place-convo-who').textContent), ['Ouroboros', 'System']);
    const line = host.querySelector('[data-history-work]');
    assert.equal(line.hidden, false);
    assert.equal(line.textContent, 'Work from Mac: Installer test');
    reader.close();
    const plain = f.doc.createElement('div'); f.doc.body.append(plain);
    const ordinary = mountPlaceHistory(plain, place, room, { onBack: () => ordinary.close(),
        readHistory: async () => page([answer, summary, row('m', 'An ordinary message.')]) });
    await tick();
    assert.deepEqual([...plain.querySelectorAll('.place-convo-text')].map((node) => node.textContent), ['An ordinary message.'],
        'without a named work a room reads its speech only, as before');
    assert.equal(plain.querySelector('[data-history-work]').hidden, true);
    ordinary.close();
});

test('a work\'s door opens its room as its record names it, though the arrival index lists none; Back finds that index as it is', async (t) => {
    const f = fixture(t);
    const answer = { history_id: 'chat:a', role: 'assistant', text: 'It failed on a space in %TEMP%.', task_id: 'letter-1' };
    f.reply(() => page([answer]));
    const work = { taskId: 'letter-1', title: 'Installer test', from: 'Mac', status: 'completed' };
    const sheet = openPlaceSheet(place, { readRooms: async () => index([]), openRoom: { room_chat_id: 3381, work } });
    t.after(() => sheet.close());
    await tick(); await tick();
    assert.equal(f.q('[data-history-work]').textContent, 'Work from Mac: Installer test');
    assert.equal(f.q('.place-convo-text').textContent, answer.text);
    assert.ok(f.requests.some(({ url }) => url.includes('chat_id=3381')), 'the history of the room the record names');
    f.q('[data-history-back]').click(); await tick();
    assert.match(f.doc.body.textContent, /No saved conversation found in this index\./, 'the index still says only what it found');
    assert.equal(f.q('[data-place-room="3381"]'), null, 'no room is added to the index for it');
});
