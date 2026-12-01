// The tab a renewed macOS window takes back (window_handover.js; launcher_webview_renewal.py, #2791), through the real
// rooms: the composer, its saved draft, the staged reply with a passage, staged files and the unconfirmed sends, and through
// the launcher's own staging function and question. Supported here: each change those owners make is one record in the
// microtask after it, reading again only the room that changed; the successor's page takes a staged record once, for its
// own proven profile, and the owners restore it as after a reload, from the same port or another; a page at another port
// takes copies, and each port keeps every room's own words; a reload of the tab itself keeps its room; a record older than
// a Send, a clear or an edit resurrects nothing; nothing is sent; what cannot come is
// said; a room's words and quote come whole however large it and its neighbours are, and a passage this tab's storage
// refused goes from the page that holds it; the page's own reload after an Update (ws.js) takes along in the tab what that
// page alone held, as it stands then, opened by the next document in a new realm (a worker thread), and while the tab
// refuses any of it (words, passage, unsent copies) waits, through edits, until the tab takes it or it ends, then goes
// once; an editor's unsaved change is answered as held, never carried, until saved or refreshed without, and while the
// shell's generation answers at another port the page sends no write. Gaps it names: file bytes, an editor's words and a
// Panic line never come along, and only the port's existence is the shell here. Not proven here: a real WKWebView, its
// message port, its own sessionStorage and which document WebKit says a message came from
// (tests/test_launcher_webview_renewal.py and the native check).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { Worker } from 'node:worker_threads';
import { createChatInstance } from '../modules/chat.js';
import { createComposerAttachments } from '../modules/chat_attachments.js';
import { createSavedDraft } from '../modules/composer_draft.js';
import { apiFetch, jsonPost } from '../modules/api_client.js';
import { LEFT, readTabKeys, readUnsaved, serverAway, tabChanged, tabValue } from '../modules/tab_state.js';
import { ROOM_KEY, SESSION_KEY, STAGED, adoptWindowHandover, keepWindowHandover,
    reopenWindowHandover } from '../modules/window_handover.js';
import { WS } from '../modules/ws.js';
import { ElementStub, installDom, memoryStorage, PREVIEW_SCOPE, restoreDom, roomKey } from './chat_dom_fixture.js';

const TEXT = 'ouro_chat_text_v1', REPLY_KEY = 'ouro_chat_reply', SENDS = 'ouro_chat_unconfirmed', VERSION = 'ouro_chat_draft_version';
const REPLY = { address: 'row:1@source#0123456789ab', role: 'user', author_label: 'Mira',
    excerpt: { text: 'north gate', start_utf16: 12 } };
// The launcher's fixed staging function and question, as they ship (launcher_webview_renewal._STAGE, _UNSAVED).
const leaf = fs.readFileSync(new URL('../../ouroboros/launcher_webview_renewal.py', import.meta.url), 'utf8');
const shipped = (name) => [...leaf.match(new RegExp(`^${name} = \\(([\\s\\S]*?)\\)$`, 'm'))[1].matchAll(/"([^"]*)"/g)]
    .map((part) => part[1]).join('');
const STAGE = shipped('_STAGE'), QUESTION = shipped('_UNSAVED');
// Every fixed word it has for a loaded page (_ANNOUNCE, _AWAY).
const WORDS = [...leaf.matchAll(/^_[A-Z]+ = "(window\.dispatchEvent\(.*\))"$/gm)].map((found) => found[1]);
const stage = (store, { say = 'yes', whose = '', record = '', left = '' }) => new Function('sessionStorage', 'say', 'key', 'whose',
    'record', 'left', STAGE)(store, say, STAGED, whose, record, left);
const ROOM = roomKey(ROOM_KEY);  // the tab's one key of the room on screen, of this profile
// More than any allowance a record once had (200,000 characters, 256 Ki in the shell), well within what a tab's storage keeps.
const LARGE = 300_000;
const bulk = (mark, length = LARGE) => `${mark} `.repeat(Math.ceil(length / (mark.length + 1)));
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };
const until = async (check, why) => {
    for (let i = 0; i < 200 && !check(); i += 1) await new Promise((resolve) => setTimeout(resolve, 5));
    assert.ok(check(), why);
};

let coined = 0;  // a client message id is never minted twice, as in the socket

/** One page of the window with one real room: `local` is its origin's store, `session` this tab's own; `before` runs where
 * app.js takes a staged record, before any room reads the tab's keys. */
function room({ chatId = 1, local, session, before = () => {} }) {
    const env = installDom(async (url) => ({ ok: true, json: async () => (String(url).startsWith('/api/chat/history')
        ? { profile_scope: PREVIEW_SCOPE, messages: [], window: { complete: true } }
        : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }) }));
    env.prior.WebSocket = globalThis.WebSocket;
    globalThis.WebSocket = { OPEN: 1, CONNECTING: 0 };  // constants only; no native socket can open
    globalThis.localStorage = local;
    globalThis.sessionStorage = session;
    const taken = before();
    const handlers = new Map(), sent = [];
    let generation = 0;
    const instance = createChatInstance({
        ws: { ws: { readyState: 1 }, isConnected: () => true,
            on(type, fn) { if (!handlers.has(type)) handlers.set(type, new Set()); handlers.get(type).add(fn); return () => handlers.get(type).delete(fn); },
            send(frame) {
                const id = frame.client_message_id || `cm-${++coined}`;
                sent.push({ ...frame, client_message_id: id });
                return { status: 'sent', clientMessageId: id };
            } },
        state: { activePage: 'chat', projectChatIds: new Set([7]), unreadCount: 0 },
        updateUnreadBadge() {}, chatId, idPrefix: 'chat', mountEl: env.mount, asPanel: chatId !== 1,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {}, fail() {}, latest: () => null },
    });
    const input = document.byId.get('chat-input');
    const bubble = (id) => document.byId.get('chat-messages').children
        .find((node) => node.classList.contains('chat-bubble') && node.dataset.clientMessageId === id);
    return {
        taken, instance, sent, input, bubble,
        preview: () => document.byId.get('chat-attachment-preview'),
        actions: (id) => (bubble(id)?.querySelectorAll('.msg-pending') || [])
            .flatMap((note) => note.children.filter((child) => child.tagName === 'BUTTON')).map((button) => button.textContent),
        type(text) { input.value = text; for (const fn of input.listeners.get('input')) fn(); },
        stage(names) {
            const picker = document.byId.get('chat-file-input');
            picker.files = names.map((name) => ({ name, type: 'application/pdf' }));
            for (const fn of picker.listeners.get('change')) fn({ target: picker });
        },
        async send(text) {
            input.value = text;
            for (const fn of document.byId.get('chat-send').listeners.get('click')) fn();
            await settle();
        },
        /** The host's saved and dispatched row for this tab's message `id`, as its echo brings it (chat_send_receipts.js). */
        echo(id, content) {
            for (const fn of handlers.get('chat') || []) fn({ type: 'chat', role: 'user', chat_id: chatId, source: 'web', content,
                ts: '2026-11-30T10:00:00Z', sender_session_id: session.getItem(SESSION_KEY), client_message_id: id,
                ingress_accepted: true, ingress_dispatched: true });
        },
        close() {
            for (const toast of document.body.querySelectorAll('.toast')) toast.dispose?.();
            instance.destroy();
            restoreDom(env.prior);
        },
    };
}

/** The macOS shell as the page sees it: one port, and what it was told. */
function shell() {
    const said = [], listeners = new Map();
    return { said, listeners,
        win: { webkit: { messageHandlers: { ouroborosWindowTab: { postMessage: (message) => said.push(message) } } },
            addEventListener: (type, fn) => listeners.set(type, fn), removeEventListener: (type) => listeners.delete(type) },
        record: () => JSON.parse(said.at(-1).record),
        entries: () => Object.assign({}, ...JSON.parse(said.at(-1).record).rooms) };
}

/** A fresh tab with what the page last told the shell staged in it, as the shell leaves it before the next page starts. */
function stagedTab({ scope, record }, left = '') {
    const store = memoryStorage();
    assert.equal(stage(store, { whose: scope, record: typeof record === 'string' ? record : JSON.stringify(record), left }), true);
    return store;
}
/** A room's saved draft in one tab of one origin, as its composer keeps it; without `session`, a later cold page there. */
const draftOf = (chatId, local, session = memoryStorage()) => createSavedDraft({ durable: true,
    storeKey: (base) => roomKey(base, chatId), local: () => local, session: () => session });
const documentOf = (scope) => ({
    querySelector: (selector) => (scope && selector === 'meta[name="ouroboros-chat-preview-scope"]' ? { content: scope } : null),
});

test('the successor takes back the words, the reply with its passage and the unsaved sends of every room; nothing is sent', async () => {
    const local = memoryStorage(), old = memoryStorage(), mac = shell();
    old.setItem(SESSION_KEY, 'tab-1');
    const elsewhere = JSON.stringify([{ ts: '2026-11-30T10:00:00Z', frame: { type: 'chat', content: 'sent in a Project',
        client_message_id: 'cm-elsewhere', sender_session_id: 'tab-1', chat_id: 7 } }]);
    old.setItem(roomKey(SENDS, 7), elsewhere);  // a room this page has not opened: kept by the tab before this document
    old.setItem('ouro_chat_input_history', '["older words"]');
    old.setItem('card-frame:42', '{"state":1}');
    let f = room({ local, session: old });
    const stop = keepWindowHandover({ win: mac.win });
    let id;
    try {
        await f.send('sent before the restart');
        id = f.sent[0].client_message_id;
        assert.equal(f.instance.composer.prepareNewMessage('unfinished words', REPLY), true);
        await null;
        assert.deepEqual(Object.keys(mac.entries()).sort(), [roomKey(TEXT), roomKey(REPLY_KEY), roomKey(SENDS), roomKey(SENDS, 7)].sort(),
            'only the owners\' keys of this profile');
        assert.deepEqual([mac.said.at(-1).scope, mac.said.at(-1).unsent], [PREVIEW_SCOPE, true]);
    } finally { stop(); f.close(); }
    const next = stagedTab(mac.said.at(-1));
    f = room({ local, session: next, before: () => adoptWindowHandover() });
    try {
        assert.deepEqual(f.taken, { room: null, lost: false });
        assert.deepEqual([...next.values.keys()].filter((key) => key.startsWith(STAGED)), [], 'taken once');
        assert.equal(f.input.value, 'unfinished words');
        assert.equal(next.getItem(roomKey(SENDS, 7)), elsewhere, 'the other room keeps its unsaved send for when it opens');
        assert.equal(next.getItem('ouro_chat_input_history'), null);
        await until(() => f.actions(id).length === 2, 'the unsaved send is back, in doubt');
        assert.deepEqual(f.actions(id), ['Send again', 'Discard']);
        assert.deepEqual(f.sent, [], 'Send again is the owner\'s');
        await f.send('unfinished words');
        assert.deepEqual([f.sent.length, f.sent[0].content, f.sent[0].reply_to, f.sent[0].reply_excerpt, f.sent[0].sender_session_id],
            [1, 'unfinished words', REPLY.address, REPLY.excerpt, 'tab-1'], 'the next message is the one the old window held');
    } finally { f.close(); }
});

test('each change is one record at once: an edit, a clear, a reply, and a Send whose words leave as its copy comes', async () => {
    const local = memoryStorage(), session = memoryStorage(), mac = shell();
    const f = room({ local, session });
    const stop = keepWindowHandover({ win: mac.win });
    const keys = () => Object.keys(mac.entries()).sort();
    try {
        assert.deepEqual([mac.said.length, mac.said[0].unsent], [1, false], 'the first record: nothing a person wrote');
        f.type('draft');
        await null;
        f.type('draft, edited');
        await null;
        assert.deepEqual([mac.said.length, JSON.parse(mac.entries()[roomKey(TEXT)]).text, mac.said.at(-1).unsent],
            [3, 'draft, edited', true]);
        f.type('');
        await null;
        assert.deepEqual(keys(), [], 'a cleared draft leaves with its own change');
        f.instance.composer.prepareNewMessage('answer', REPLY);
        await null;
        assert.deepEqual(keys(), [roomKey(REPLY_KEY), roomKey(TEXT)].sort());
        const before = mac.said.length;
        await f.send('answer');
        assert.deepEqual(mac.said.slice(before).map((message) => JSON.parse(message.record).rooms.map((kept) => Object.keys(kept))),
            [[[roomKey(SENDS)]]], 'one record, never a state with neither the words nor the copy');
    } finally { stop(); f.close(); }
});

for (const end of ['sent', 'cleared', 'edited']) {
    test(`a record older than what the owner ${end} brings that composition back nowhere`, async () => {
        const local = memoryStorage(), mac = shell();
        let f = room({ local, session: memoryStorage() });
        const stop = keepWindowHandover({ win: mac.win });
        let stale;
        try {
            f.instance.composer.prepareNewMessage('answer', REPLY);
            await null;
            stale = mac.said.at(-1);
            if (end === 'sent') await f.send('answer');
            else f.type(end === 'cleared' ? '' : 'newer words');
        } finally { stop(); f.close(); }
        const next = stagedTab(stale);
        f = room({ local, session: next, before: () => adoptWindowHandover() });
        try {
            assert.equal(f.input.value, end === 'edited' ? 'newer words' : '', 'the origin\'s own saved draft decides');
            assert.equal(next.getItem(roomKey(REPLY_KEY)), null);
            assert.deepEqual(f.sent, []);
        } finally { f.close(); }
    });
}

test('files only the old page held come back in their own room as badges to attach again; their bytes never do', async () => {
    const local = memoryStorage(), session = memoryStorage(), mac = shell();
    let f = room({ chatId: 7, local, session });
    const stop = keepWindowHandover({ win: mac.win });
    try {
        f.type('see the plan');
        f.stage(['plan.pdf']);
        await null;
        assert.deepEqual(JSON.parse(mac.entries()[roomKey(VERSION, 7)]).missing, ['plan.pdf']);
        assert.equal(session.getItem(roomKey(VERSION, 7)), null, 'the tab\'s own storage keeps no such name');
    } finally { stop(); f.close(); }
    const next = stagedTab(mac.said.at(-1));
    f = room({ local, session: next, before: () => adoptWindowHandover() });
    try {
        assert.equal(f.preview().querySelector('.attach-badge'), null, 'no other room asks for it');
    } finally { f.close(); }
    f = room({ chatId: 7, local, session: next });
    try {
        assert.equal(f.input.value, 'see the plan');
        assert.match(f.preview().innerHTML, /Attach again: plan\.pdf/);
        await f.send('see the plan');
        assert.deepEqual(f.sent, [], 'a Send asks for the file instead of going without it');
        f.stage(['plan.pdf']);
        assert.doesNotMatch(f.preview().innerHTML, /Attach again/, 'attached again, its reminder has done its work');
        assert.equal(f.preview().querySelectorAll('.attach-badge').length, 1);
    } finally { f.close(); }
    f = room({ chatId: 7, local, session: next });  // an ordinary reload
    try {
        assert.equal(f.preview().querySelector('.attach-badge'), null, 'a reload is as before: it names no staged file');
    } finally { f.close(); }
});

test('a Send with a missing file uploads nothing; × takes the reminder away', async () => {
    const env = installDom();
    try {
        const parts = Object.fromEntries(['preview', 'attachBtn', 'fileInput', 'input'].map((key) => [key, new ElementStub('div', document)]));
        let changes = 0;
        const attachments = createComposerAttachments({ ...parts, onLayout() {}, showToast() {}, onChange() { changes += 1; } });
        attachments.restoreUploads([], ['photo.png']);
        assert.deepEqual([attachments.count, attachments.missing, attachments.unsaved, attachments.uploads], [1, ['photo.png'], ['photo.png'], []]);
        globalThis.fetch = () => assert.fail('nothing is uploaded or read');
        await assert.rejects(attachments.upload(() => true), /photo\.png.*Attach it again or remove it/);
        parts.preview.querySelectorAll('[data-attachment-remove]')[0].click();
        assert.deepEqual([attachments.count, attachments.missing, changes], [0, [], 1]);
    } finally { restoreDom(env.prior); }
});

test('a closed room asks for none of the files it dropped; a Panic line never goes, and that is said', async () => {
    const local = memoryStorage(), session = memoryStorage(), mac = shell();
    let f = room({ chatId: 7, local, session });
    let stop = keepWindowHandover({ win: mac.win, storage: () => session });
    try {
        f.stage(['plan.pdf']);
        await null;
        assert.deepEqual(JSON.parse(mac.entries()[roomKey(VERSION, 7)]).missing, ['plan.pdf']);
    } finally { f.close(); }
    await null;
    assert.deepEqual([mac.entries(), mac.said.at(-1).unsent], [{}, false], 'the room let them go');
    stop();
    f = room({ local, session });
    stop = keepWindowHandover({ win: mac.win });
    try {
        f.type('/panic now');
        await null;
        assert.deepEqual([mac.record().rooms, mac.record().lost, mac.said.at(-1).unsent], [[], true, true]);
        assert.doesNotMatch(mac.said.at(-1).record, /panic/i);
        f.type('');
        await null;
        assert.deepEqual([mac.record().lost, mac.said.at(-1).unsent], [undefined, false]);
    } finally { stop(); f.close(); }
});

test('only a new tab of the same proven profile takes a record, and only its owners\' keys; anything else is said, not taken', () => {
    const RECORD = { v: 1, scope: PREVIEW_SCOPE, session: 'tab-1', room: { id: 'p-7', name: 'Mac window' },
        rooms: [{ [roomKey(REPLY_KEY, 7)]: JSON.stringify(REPLY) }] };
    const told = (record = RECORD, scope = PREVIEW_SCOPE) => ({ scope, record });
    const take = (store, doc = documentOf(PREVIEW_SCOPE)) => adoptWindowHandover({ doc, storage: () => store, local: () => memoryStorage() });
    const store = stagedTab(told({ ...RECORD, rooms: [...RECORD.rooms, null, 'words', { ouro_theme: 'dark',
        [`${REPLY_KEY}:fedcba9876543210`]: '{}', [roomKey('ouro_chat_draft')]: '/panic', [roomKey(REPLY_KEY, 9)]: 7 }] }));
    assert.deepEqual(take(store), { room: { id: 'p-7', name: 'Mac window' }, lost: false });
    assert.deepEqual([...store.values.keys()].sort(), [SESSION_KEY, ROOM, roomKey(REPLY_KEY, 7)].sort());
    assert.deepEqual(take(store), { room: { id: 'p-7', name: 'Mac window' }, lost: false }, 'taken once: a reload only reopens its room');
    assert.equal(store.values.size, 3);
    const unanswered = stagedTab(told(), 'yes');  // the page before did not answer, or lost an unsaved change
    assert.deepEqual(take(unanswered), { room: { id: 'p-7', name: 'Mac window' }, lost: true });
    assert.deepEqual([...unanswered.values.keys()].sort(), [SESSION_KEY, ROOM, roomKey(REPLY_KEY, 7)].sort(), 'what came is all there');
    const behind = memoryStorage();
    stage(behind, {});
    for (const [why, refused, doc] of [
        ['another data profile', stagedTab(told()), documentOf('fedcba9876543210')],
        ['a document that proves none', stagedTab(told()), documentOf('')],
        ['a record that names another profile', stagedTab(told({ ...RECORD, scope: 'fedcba9876543210' })), undefined],
        ['a form this page does not read', stagedTab(told({ ...RECORD, v: 2 })), undefined],
        ['no record', stagedTab(told('{')), undefined],
        ['the shell\'s word that something may have stayed behind', behind, undefined],
    ]) {
        const read = [];
        assert.deepEqual(take({ ...refused, getItem: (key) => { read.push(key); return refused.getItem(key); } }, doc),
            { room: null, lost: true }, why);
        assert.equal(refused.values.size, 0, `${why}: nothing is written, the record is gone`);
        if (doc) assert.deepEqual(read, [STAGED, `${STAGED}:left`], `${why}: it never reads the record`);
    }
    const inUse = stagedTab(told());
    inUse.setItem(SESSION_KEY, 'a tab already here');
    assert.deepEqual(take(inUse), { room: null, lost: true });
    assert.deepEqual([...inUse.values.keys()], [SESSION_KEY]);
    const ordinary = memoryStorage();
    stage(ordinary, { say: '' });
    assert.equal(take(ordinary), null, 'an ordinary first open, or a tab with nothing to bring');
    assert.equal(ordinary.length, 0);
    assert.equal(adoptWindowHandover({ doc: documentOf(PREVIEW_SCOPE), storage: () => { throw new Error('blocked'); } }), null);
});

test('every room goes whole, whichever is on screen; a change reads again only its own room', async () => {
    const storage = memoryStorage(), mac = shell(), read = [], words = (mark) => JSON.stringify({ id: null, text: bulk(mark) });
    storage.setItem(roomKey(TEXT, 9), words('mill'));
    storage.setItem(roomKey(REPLY_KEY, 9), '{"address":"row:9"}');
    storage.setItem(roomKey(TEXT, 7), words('north'));
    storage.setItem(roomKey(REPLY_KEY, 7), '{"address":"row:7"}');
    const watched = { get length() { read.push('the list'); return storage.length; }, key: storage.key,
        getItem: (key) => { read.push(key); return storage.getItem(key); } };
    const stop = keepWindowHandover({ win: mac.win, doc: documentOf(PREVIEW_SCOPE), storage: () => watched,
        room: () => ({ id: 'p-7', name: 'Here' }) });
    try {
        assert.ok(read.includes('the list'), 'once, at its start');
        assert.deepEqual(Object.keys(mac.entries()).sort(), [7, 9].flatMap((id) => [roomKey(REPLY_KEY, id), roomKey(TEXT, id)]).sort(),
            'no room waits for another, and each keeps its quote beside its words');
        assert.deepEqual([mac.record().lost, mac.said.at(-1).unsent, mac.record().room], [undefined, true, { id: 'p-7', name: 'Here' }]);
        await null;
        read.length = 0;
        storage.setItem(roomKey(TEXT, 7), words('north gate'));
        tabChanged(roomKey(TEXT, 7));
        await null;
        assert.deepEqual(read.filter((key) => key !== SESSION_KEY && !key.endsWith(`${PREVIEW_SCOPE}:7`)), []);
        assert.deepEqual([JSON.parse(mac.entries()[roomKey(TEXT, 7)]).text, mac.entries()[roomKey(TEXT, 9)]],
            [bulk('north gate'), words('mill')], 'the newest of that room, whole, and the other as it stands');
        assert.ok(mac.said.at(-1).record.length > 2 * LARGE, 'nothing is cut to an allowance');
    } finally { stop(); }
    const next = stagedTab(mac.said.at(-1));
    assert.deepEqual(adoptWindowHandover({ doc: documentOf(PREVIEW_SCOPE), storage: () => next, local: () => memoryStorage() }),
        { room: { id: 'p-7', name: 'Here' }, lost: false });
});

// A whole sentence somebody selected in a long message: the passage the owner is about to answer.
const PASSAGE = { ...REPLY, excerpt: { text: bulk('a saved sentence,').trim(), start_utf16: 4096 } };
const uploadsOf = (count) => Array.from({ length: count }, (_, index) => ({ filename: `${'0'.repeat(32)}_file${index}.pdf`,
    display_name: `file${index}.pdf`, mime: 'application/pdf', view: null }));

for (const origin of ['http://127.0.0.1:8765', 'http://127.0.0.1:8771']) {
    test(`a room's own words and passage come back whole at ${origin === 'http://127.0.0.1:8765' ? 'the same' : 'another'} port, whatever is as large around them; no Send repeats`, async () => {
        const moved = origin !== 'http://127.0.0.1:8765', before = memoryStorage(), after = moved ? memoryStorage() : before;
        const old = memoryStorage(), mac = shell(), words = bulk('north gate notes,').trim();
        const elsewhere = JSON.stringify([{ ts: '2026-11-30T10:00:00Z', frame: { type: 'chat', content: bulk('sent in a Project'),
            client_message_id: 'cm-elsewhere', sender_session_id: 'tab-1', chat_id: 7 } }]);
        old.setItem(SESSION_KEY, 'tab-1');
        old.setItem(roomKey(SENDS, 7), elsewhere);  // a bulky unconfirmed Send of another room
        old.setItem(roomKey(VERSION, 8), JSON.stringify({ version: 'v8', uploads: uploadsOf(200), missing: [] }));  // and uploads
        draftOf(9, before, old).save(bulk('mill'));  // and another room's large draft
        let f = room({ local: before, session: old });
        const stop = keepWindowHandover({ win: mac.win, origin: 'http://127.0.0.1:8765' });
        try {
            assert.equal(f.instance.composer.prepareNewMessage(words, PASSAGE), true);
            await null;
            assert.ok(mac.said.at(-1).record.length > 4 * LARGE, 'far more than one allowance');
            assert.equal(mac.record().lost, undefined, 'and nothing of it is lost');
            assert.equal(JSON.parse(mac.entries()[roomKey(TEXT)]).text, words);
            assert.deepEqual(JSON.parse(mac.entries()[roomKey(REPLY_KEY)]).excerpt, PASSAGE.excerpt, 'the passage, never a part of it');
        } finally { stop(); f.close(); }
        assert.deepEqual(readTabKeys().filter((key) => key === roomKey(TEXT) || key === roomKey(REPLY_KEY)), [], 'a closed room is read no more');
        const next = stagedTab(mac.said.at(-1));
        f = room({ local: after, session: next, before: () => adoptWindowHandover({ origin }) });
        try {
            assert.deepEqual(f.taken, { room: null, lost: false });
            assert.equal(f.input.value, words, 'the words the passage was answered with');
            assert.equal(next.getItem(roomKey(SENDS, 7)), elsewhere, 'another room keeps its unconfirmed copy for when it opens');
            assert.equal(JSON.parse(next.getItem(roomKey(VERSION, 8))).uploads.length, 200);
            assert.deepEqual(f.sent, [], 'nothing is sent by itself');
            await f.send(words);
            assert.deepEqual(f.sent.map((frame) => [frame.content, frame.reply_to, frame.reply_excerpt]),
                [[words, PASSAGE.address, PASSAGE.excerpt]], 'one message, with the address and the whole passage it was written for');
        } finally { f.close(); }
        assert.equal(draftOf(9, after, next).restore(), bulk('mill'), 'and the neighbour\'s own words too');
    });
}

test('a passage and words this tab\'s own storage refused go from the page that holds them, and are no longer read once it closed', async () => {
    const local = memoryStorage(), old = memoryStorage(), mac = shell(), put = old.setItem, refused = [roomKey(TEXT), roomKey(REPLY_KEY)];
    old.setItem = (key, value) => { if (refused.includes(key)) throw new Error('no room'); put(key, value); };
    let f = room({ local, session: old });
    const stop = keepWindowHandover({ win: mac.win });
    try {
        assert.equal(f.instance.composer.prepareNewMessage('kept by this page alone', REPLY), true);
        await null;
        assert.deepEqual(refused.map((key) => old.getItem(key)), [null, null], 'its storage has neither');
        f.type('kept by this page alone, edited');
        await null;
        assert.equal(JSON.parse(mac.entries()[roomKey(TEXT)]).text, 'kept by this page alone, edited');
        assert.deepEqual(JSON.parse(mac.entries()[roomKey(REPLY_KEY)]).excerpt, REPLY.excerpt);
        refused.length = 0;  // the storage takes them again
        f.type('kept by this page alone, edited again');
        await null;
        assert.equal(JSON.parse(old.getItem(roomKey(TEXT))).text, 'kept by this page alone, edited again');
        refused.push(roomKey(TEXT), roomKey(REPLY_KEY));
        f.type('kept by this page alone, edited once more');
        await null;
        assert.equal(old.getItem(roomKey(TEXT)), null, 'no older words stand for these');
    } finally { stop(); f.close(); }
    assert.deepEqual(readTabKeys().filter((key) => refused.includes(key)), [], 'a closed page is read no more');
    const next = stagedTab(mac.said.at(-1));
    f = room({ local, session: next, before: () => adoptWindowHandover() });
    try {
        assert.equal(f.input.value, 'kept by this page alone, edited once more');
        await f.send('kept by this page alone, edited once more');
        assert.deepEqual([f.sent.length, f.sent[0].reply_to, f.sent[0].reply_excerpt], [1, REPLY.address, REPLY.excerpt]);
    } finally { f.close(); }
});

test('words a fresh tab cannot keep stay with its page for their room\'s field, beside their own quote and files', () => {
    const words = JSON.stringify({ id: null, text: 'its words' });
    const record = { v: 1, scope: PREVIEW_SCOPE, session: 'tab-1', rooms: [{ [roomKey(TEXT, 7)]: words,
        [roomKey(VERSION, 7)]: '{"version":"v7","uploads":[]}', [roomKey(REPLY_KEY, 7)]: JSON.stringify(REPLY), [roomKey(SENDS, 7)]: '[]' }] };
    const next = stagedTab({ scope: PREVIEW_SCOPE, record }), put = next.setItem;
    next.setItem = (key, value) => { if (key === roomKey(TEXT, 7)) throw new Error('no room'); put(key, value); };
    assert.deepEqual(adoptWindowHandover({ doc: documentOf(PREVIEW_SCOPE), storage: () => next, local: () => memoryStorage() }),
        { room: null, lost: false }, 'nothing stayed behind');
    assert.deepEqual([roomKey(TEXT, 7), roomKey(REPLY_KEY, 7), roomKey(VERSION, 7), roomKey(SENDS, 7)].map((key) => next.getItem(key)),
        [null, JSON.stringify(REPLY), '{"version":"v7","uploads":[]}', '[]']);
    assert.deepEqual([readTabKeys().includes(roomKey(TEXT, 7)), tabValue(roomKey(TEXT, 7), next)], [true, words],
        'this page holds the words, and the next renewal\'s record carries them');
    const draft = draftOf(7, memoryStorage(), next);
    assert.equal(draft.restore(), 'its words', 'the room\'s composer opens with them');
    assert.equal(JSON.parse(tabValue(roomKey(TEXT, 7), next)).text, 'its words', 'its own record of the tab from now on');
    draft.dispose();
    assert.equal(readTabKeys().includes(roomKey(TEXT, 7)), false, 'a closed room is read no more');
});

for (const origin of ['http://127.0.0.1:8765', 'http://127.0.0.1:8771']) {
    const moved = origin !== 'http://127.0.0.1:8765';
    test(`words and a passage the fresh tab's storage refuses open in their room's field all the same at ${moved ? 'another' : 'the same'} port, with the unsaved send under its own id; nothing is sent`, async () => {
        const before = memoryStorage(), after = moved ? memoryStorage() : before, old = memoryStorage(), mac = shell();
        old.setItem(SESSION_KEY, 'tab-1');
        let f = room({ local: before, session: old });
        const stop = keepWindowHandover({ win: mac.win, origin: 'http://127.0.0.1:8765' });
        let id, revision;
        try {
            await f.send('sent before the restart');
            id = f.sent[0].client_message_id;
            assert.equal(f.instance.composer.prepareNewMessage('unfinished words', PASSAGE), true);
            await null;
            revision = JSON.parse(mac.entries()[roomKey(TEXT)]).id;
        } finally { stop(); f.close(); }
        // The fresh tab took the staged record whole, then refuses each of these keys on its own.
        const next = stagedTab(mac.said.at(-1)), put = next.setItem, refused = [roomKey(TEXT), roomKey(REPLY_KEY), roomKey(SENDS)];
        next.setItem = (key, value) => { if (refused.includes(key)) throw new Error('this tab keeps no more'); put(key, value); };
        f = room({ local: after, session: next, before: () => adoptWindowHandover({ origin }) });
        try {
            assert.deepEqual(f.taken, { room: null, lost: false }, 'nothing stayed behind');
            assert.deepEqual(refused.map((key) => next.getItem(key)), [null, null, null], 'the tab\'s storage holds none of them');
            assert.equal(f.input.value, 'unfinished words', 'the room\'s own field shows them');
            const kept = JSON.parse(tabValue(roomKey(TEXT), next));
            assert.equal(moved ? kept.from : kept.id, revision, 'the very revision the old page proved unsent');
            assert.equal(after.getItem(`${roomKey(TEXT)}:live:${kept.id}`), '1', 'unsent in this origin');
            await until(() => f.actions(id).length === 2, 'the unsaved send is back, in doubt, under its own id');
            assert.deepEqual([f.actions(id), next.getItem(SESSION_KEY), f.sent], [['Send again', 'Discard'], 'tab-1', []],
                'nothing is sent by itself');
            await f.send('unfinished words');
            assert.deepEqual(f.sent.map((frame) => [frame.content, frame.reply_to, frame.reply_excerpt, frame.sender_session_id]),
                [['unfinished words', PASSAGE.address, PASSAGE.excerpt, 'tab-1']], 'the words with the address and the whole passage, at its offset');
            assert.equal(after.getItem(`${roomKey(TEXT)}:live:${kept.id}`), null, 'its Send ends that revision');
        } finally {
            f.close();
            refused.forEach((key) => tabChanged(key));
        }
    });
}

test('the staging function says when the fresh view\'s own storage refuses the record, and leaves nothing of it', () => {
    const full = memoryStorage(), put = full.setItem;
    full.setItem = (key, value) => { if (String(value).length > 64) throw new Error('no room'); put(key, value); };
    assert.equal(stage(full, { whose: PREVIEW_SCOPE, record: JSON.stringify({ v: 1, rooms: ['x'.repeat(100)] }) }), false,
        'so that the shell keeps the view of a page that answered');
    assert.equal(full.length, 0);
    assert.equal(stage(full, { whose: '', record: '', left: 'yes' }), true, 'where nobody is there the word alone still goes');
    assert.deepEqual([full.getItem(STAGED), full.getItem(`${STAGED}:left`)], ['', '1']);
    assert.equal(stage(memoryStorage(), { whose: PREVIEW_SCOPE, record: '{}' }), true);
});

test('a page whose shell has no port, or that proves no profile, tells nothing; a port that joins a loaded page is heard from its word on', async () => {
    const local = memoryStorage(), session = memoryStorage(), mac = shell(), port = mac.win.webkit.messageHandlers;
    mac.win.webkit.messageHandlers = {};
    const f = room({ local, session });
    const stop = keepWindowHandover({ win: mac.win });
    try {
        f.type('typed before the port');
        await null;
        mac.listeners.get('ouro:window-tab')();  // no port after all: nothing to tell it
        assert.deepEqual(mac.said, []);
        mac.win.webkit.messageHandlers = port;
        mac.listeners.get('ouro:window-tab')();
        assert.equal(JSON.parse(mac.entries()[roomKey(TEXT)]).text, 'typed before the port');
        mac.listeners.get('ouro:window-tab')();
        assert.equal(mac.said.length, 1, 'one listener, one first record');
        stop();
        f.type('after the end');
        await null;
        assert.equal(mac.said.length, 1);
    } finally { stop(); f.close(); }
    const unproven = shell(), notices = [];
    const told = keepWindowHandover({ win: unproven.win, doc: documentOf(''), storage: () => session, notify: (words) => notices.push(words) });
    unproven.listeners.get('ouro:window-tab')({ detail: { left: false } });
    assert.deepEqual(notices, []);
    unproven.listeners.get('ouro:window-tab')({ detail: { left: true } });  // this window replaced one through an exec
    assert.equal(notices.length, 1);
    told();
    assert.equal(unproven.listeners.size, 0);
    keepWindowHandover({ win: { addEventListener() {}, removeEventListener() {} }, doc: documentOf(PREVIEW_SCOPE), storage: () => session })();
    assert.deepEqual(unproven.said, []);
});

test('the room opens again, and what could not come is said once and kept until closed', async () => {
    const notices = [], opened = [];
    reopenWindowHandover({ room: { id: 'p-7', name: 'Mac window' }, lost: true },
        { openProject: (project, options) => opened.push([project, options]), notify: (...args) => notices.push(args) });
    await null;
    assert.deepEqual(opened, [[{ id: 'p-7', name: 'Mac window' }, { openOnly: true, map: true }]]);
    assert.deepEqual(notices, [['Some unsent words or unsaved changes may not have come into this window. Check what you were writing or editing before the restart.',
        'warn', { ttl: 0, haptic: false }]]);
    const none = { openProject: () => assert.fail('no room'), notify: () => assert.fail('no notice') };
    await reopenWindowHandover(null, none);
    await reopenWindowHandover({ room: null, lost: false }, none);
});

test('the room on screen is a key of the tab: its own reload (ws.js after an Update) opens it again; no shell, no key', async () => {
    const session = memoryStorage(), mac = shell();
    let on = { id: 'p-7', name: 'Plans', chatId: 7 };
    keepWindowHandover({ win: mac.win, doc: documentOf(PREVIEW_SCOPE), storage: () => session, room: () => on })();
    assert.deepEqual([session.getItem(ROOM), mac.record().room], [JSON.stringify({ id: 'p-7', name: 'Plans' }), { id: 'p-7', name: 'Plans' }]);
    const taken = adoptWindowHandover({ doc: documentOf(PREVIEW_SCOPE), storage: () => session });  // the same tab, reloaded
    assert.deepEqual(taken, { room: { id: 'p-7', name: 'Plans' }, lost: false }, 'its room, never the default Main');
    const opened = [];
    await reopenWindowHandover(taken, { openProject: (room) => opened.push(room.id), notify: () => assert.fail('nothing to say') });
    assert.deepEqual(opened, ['p-7']);
    assert.equal(adoptWindowHandover({ doc: documentOf('fedcba9876543210'), storage: () => session }), null, 'another profile\'s page');
    on = null;  // Main
    keepWindowHandover({ win: shell().win, doc: documentOf(PREVIEW_SCOPE), storage: () => session, room: () => on })();
    assert.equal(adoptWindowHandover({ doc: documentOf(PREVIEW_SCOPE), storage: () => session }), null);
    const browser = memoryStorage();  // no shell's port: nothing is kept
    keepWindowHandover({ win: { addEventListener() {}, removeEventListener() {} }, doc: documentOf(PREVIEW_SCOPE),
        storage: () => browser, room: () => ({ id: 'p-7', name: 'Plans' }) })();
    assert.equal(browser.length, 0);
});

test('from another port the words the old page proved unsent come back with their reply as an ordinary draft; sent there or unproven, never', async () => {
    const mac = shell(), before = memoryStorage(), after = memoryStorage();
    const f = room({ local: before, session: memoryStorage() });
    const stop = keepWindowHandover({ win: mac.win, origin: 'http://127.0.0.1:8765' });
    let proven, afterSend, id, unsent;
    try {
        assert.equal(f.instance.composer.prepareNewMessage('kept for that port', REPLY), true);
        await null;
        proven = mac.record();
        ({ id, unsent } = JSON.parse(mac.entries()[roomKey(TEXT)]));
        assert.equal(unsent, true, 'that origin\'s own proof, as it stood');
        assert.equal(draftOf(1, before).restore(), 'kept for that port');
        await f.send('kept for that port');
        afterSend = mac.record();
    } finally { stop(); f.close(); }
    assert.equal(draftOf(1, before).restore(), null, 'a Send taken there ended its draft there: what a port keeps is none of them');
    assert.equal(proven.origin, 'http://127.0.0.1:8765');
    const unproven = { ...proven, rooms: [{ [roomKey(TEXT, 7)]: JSON.stringify({ id: 'rev-7', text: 'never proven' }) }] };
    const adopt = (record, local = memoryStorage()) => {
        const tab = stagedTab({ scope: PREVIEW_SCOPE, record });
        return [tab, adoptWindowHandover({ doc: documentOf(PREVIEW_SCOPE), storage: () => tab, local: () => local,
            origin: 'http://127.0.0.1:8771' })];
    };
    const [next, taken] = adopt(proven, after);
    assert.deepEqual(taken, { room: null, lost: false });
    assert.deepEqual(JSON.parse(next.getItem(roomKey(TEXT))), { id: null, text: 'kept for that port', carried: true, from: id });
    assert.notEqual(next.getItem(roomKey(REPLY_KEY)), null, 'with its reply, which Send below names whole');
    const g = room({ local: after, session: next });
    try {
        assert.equal(g.input.value, 'kept for that port');
        const { id } = JSON.parse(next.getItem(roomKey(TEXT)));
        assert.equal(after.getItem(`${roomKey(TEXT)}:live:${id}`), '1', 'an ordinary draft at this port: it outlives Quit as any');
        assert.deepEqual(g.sent, [], 'nothing is sent by itself');
        await g.send('kept for that port');
        assert.deepEqual([g.sent[0].reply_to, g.sent[0].reply_excerpt], [REPLY.address, REPLY.excerpt]);
    } finally { g.close(); }
    for (const [record, why] of [[afterSend, 'sent there'], [unproven, 'never proven there']]) {
        const [tab, result] = adopt(record);
        assert.equal(result.lost, why !== 'sent there', why);
        assert.equal(tab.getItem(roomKey(TEXT)) ?? tab.getItem(roomKey(TEXT, 7)), null, `${why}: it never comes back here`);
        assert.deepEqual((JSON.parse(tab.getItem(roomKey(SENDS))) || []).map((kept) => kept.frame.content),
            why === 'sent there' ? ['kept for that port'] : [], `${why}: that Send comes as its unconfirmed copy`);
    }
});

test('a page at another port takes copies: the old one keeps each room\'s own newest words, taken, refused, left out or changed since', async () => {
    const before = memoryStorage(), old = memoryStorage(), after = memoryStorage(), mac = shell();
    const win = { ...mac.win, dispatchEvent: (event) => { mac.listeners.get(event.type)?.(event); return true; } };
    const shown = { doc: documentOf(PREVIEW_SCOPE), notify: () => null, room: () => ({ id: 'p-7', name: 'North gate', chatId: 7 }) };
    const rooms = [7, 8, 9, 10, 11], mill = bulk('mill');
    const north = draftOf(7, before, old);
    let stop = keepWindowHandover({ ...shown, win, storage: () => old, local: () => before, origin: 'http://127.0.0.1:8765' });
    const kept = () => rooms.map((id) => draftOf(id, before).restore());  // what a later page at the old port shows
    try {
        north.save('north gate, first version');
        draftOf(8, before, old).save('quay');
        draftOf(9, before, old).save('harbour');
        draftOf(10, before, old).save(mill);
        draftOf(11, before, old).save('lock');
        await null;
        assert.equal(mac.record().lost, undefined, 'the mill costs no other room its words');
        const next = stagedTab(mac.said.at(-1)), put = next.setItem;
        north.save('north gate, second version');  // after the record that went
        next.setItem = (key, value) => { if (key === roomKey(TEXT, 9)) throw new Error('this tab keeps no more'); put(key, value); };
        assert.deepEqual(adoptWindowHandover({ ...shown, storage: () => next, local: () => after, origin: 'http://127.0.0.1:8771' }),
            { room: { id: 'p-7', name: 'North gate' }, lost: false });
        const opened = rooms.map((id) => draftOf(id, after, next));
        assert.deepEqual(opened.map((draft) => draft.restore()), ['north gate, first version', 'quay', 'harbour', mill, 'lock'],
            'the one this tab refused, from this page');
        opened.forEach((draft) => draft.dispose());
        // The fresh page is on screen: whatever the shell can tell the replaced one, it lets go of nothing.
        assert.ok(WORDS.length >= 2);
        for (const word of WORDS) new Function('window', 'CustomEvent', word.replace('%s', 'true'))(win, CustomEvent);
        const own = ['north gate, second version', 'quay', 'harbour', mill, 'lock'];
        assert.deepEqual(kept(), own, 'the newer version, the one taken, the refused one and the large one');
        const lock = draftOf(11, after, next);
        assert.equal(lock.restore(), 'lock');
        lock.release(lock.revision());  // sent at the new port, as the composer ends a sent draft
        lock.clearTab();
        assert.equal(draftOf(11, after).restore(), null);
        assert.deepEqual(kept(), own, 'a Send there ends nothing here: these words may show again, in a field that sends nothing');
        for (const [id, text] of [[7, 'north gate, third version'], [8, 'quay, edited there']]) {
            const edited = draftOf(id, after, next);
            edited.restore();
            edited.save(text);
        }
        stop();
        const moved = shell();
        stop = keepWindowHandover({ ...shown, win: moved.win, storage: () => next, local: () => after, origin: 'http://127.0.0.1:8771' });
        const back = stagedTab(moved.said.at(-1));
        adoptWindowHandover({ ...shown, storage: () => back, local: () => before, origin: 'http://127.0.0.1:8765' });
        assert.deepEqual([7, 8].map((id) => draftOf(id, before, back).restore()), ['north gate, third version', 'quay, edited there'],
            'back at the old port the tab keeps its words');
        assert.deepEqual(kept(), [own[0], 'quay, edited there', ...own.slice(2)],
            'they follow the very revision they once were there, and opening a room erases nothing else');
    } finally { stop(); serverAway(false); }
});

test('while the shell confirms no generation at this address, the page sends no write; reads go, and its word can change', async () => {
    const mac = shell(), sent = [];
    const prior = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => { sent.push([String(init.method || 'GET'), url]); return { ok: true, json: async () => ({}) }; };
    const stop = keepWindowHandover({ win: mac.win, doc: documentOf(PREVIEW_SCOPE), storage: () => memoryStorage(), notify: () => null });
    const away = (held) => mac.listeners.get('ouro:window-tab')({ detail: { away: held } });
    try {
        away(true);  // an exit 42: until a generation answers at this document's address
        await assert.rejects(jsonPost('/api/files/write', { path: 'a.txt', content: 'words' }), (error) => {
            assert.equal(error.body?.saved, false, 'a refusal (settings_controls.settingsWriteFailure), never a write in doubt');
            return error.body?.code === 'server_moved';
        });
        await apiFetch('/api/files/read?path=a.txt');
        assert.deepEqual(sent, [['GET', '/api/files/read?path=a.txt']], 'nothing went to that address, nor anywhere else');
        mac.listeners.get('ouro:window-tab')({ detail: { left: false } });  // another word of the shell changes nothing
        await assert.rejects(jsonPost('/api/files/write', { path: 'a.txt', content: 'words' }));
        away(false);  // a generation answers at this document's own address again
        await jsonPost('/api/files/write', { path: 'a.txt', content: 'words' });
        assert.deepEqual(sent.at(-1), ['POST', '/api/files/write']);
    } finally { stop(); serverAway(false); globalThis.fetch = prior; }
});

test('the record as it stands when the shell asks goes before the answer, also one the port had dropped', async () => {
    const storage = memoryStorage(), mac = shell(), order = [], port = mac.win.webkit.messageHandlers.ouroborosWindowTab, real = port.postMessage;
    const win = { ...mac.win, dispatchEvent: (event) => { mac.listeners.get(event.type)?.(event); return true; } };
    const words = (text) => JSON.stringify({ id: null, text });
    let drops = false;
    port.postMessage = (message) => {
        if (drops) { drops = false; throw new Error('the port is gone for a moment'); }
        order.push('record');
        real(message);
    };
    storage.setItem(roomKey(TEXT, 7), words('first'));
    const stop = keepWindowHandover({ win, doc: documentOf(PREVIEW_SCOPE), storage: () => storage, notify: () => null });
    try {
        drops = true;
        storage.setItem(roomKey(TEXT, 7), words('second'));
        tabChanged(roomKey(TEXT, 7));
        await null;
        assert.equal(JSON.parse(mac.entries()[roomKey(TEXT, 7)]).text, 'first', 'the shell has not heard of it');
        order.length = 0;
        order.push(new Function('window', 'CustomEvent', `return ${QUESTION}`)(win, CustomEvent));
        assert.deepEqual(order, ['record', 'clear']);
        assert.equal(JSON.parse(mac.entries()[roomKey(TEXT, 7)]).text, 'second', 'no word typed before the answer stays behind');
        order.length = 0;
        order.push(new Function('window', 'CustomEvent', `return ${QUESTION}`)(win, CustomEvent));
        assert.deepEqual(order, ['clear'], 'said once: nothing changed since');
    } finally { stop(); }
});

test('the shell\'s question learns only whether an editor holds an unsaved change, of which kind, in the sheet\'s own words', () => {
    const mac = shell(), notices = [];
    const win = { ...mac.win, dispatchEvent: (event) => { mac.listeners.get(event.type)?.(event); return true; } };
    const ask = () => new Function('window', 'CustomEvent', `return ${QUESTION}`)(win, CustomEvent);
    let editing = false;
    const release = readUnsaved(() => editing, 'settings');  // an editor's own marker (settings.js)
    const stop = keepWindowHandover({ win, doc: documentOf(PREVIEW_SCOPE), storage: () => memoryStorage(),
        notify: (...args) => notices.push(args) });
    try {
        assert.equal(ask(), 'clear');
        editing = 'private value typed';  // only `true` is a held change: an editor's marker, never its words
        assert.equal(ask(), 'clear');
        editing = true;
        const [state, words] = ask().split('\n');
        assert.equal(state, 'unsaved');
        assert.deepEqual(Object.keys(JSON.parse(words)).sort(), ['fresh', 'later', 'stay', 'text', 'title']);
        assert.match(JSON.parse(words).text, /unsaved change in Settings/);
        assert.deepEqual(notices, [], 'the page asks nothing itself: the shell\'s one sheet does');
        editing = false;
        assert.equal(ask(), 'clear', 'saved: only a confirmed Save clears the editor\'s own marker');
        assert.doesNotMatch(JSON.stringify(mac.said.filter((said) => said.record)), /unsaved|editing|private/, 'nothing of it is in the record');
    } finally { stop(); release(); }
    assert.equal(ask(), '', 'a page that no longer listens answers nothing');
});

// The tab's next document as its own reload opens it, in a worker thread: a new realm and module graph, so nothing of the
// page before is in memory, only what the tab's sessionStorage (`tab`, as that reload left it) and the origin's
// localStorage (`local`) hold. It takes the tab as app.js does, opens the room it names, says what that room shows and what
// it sent by itself, then what the owner's Send of its field sends. It runs from its own source text: it closes over nothing.
async function reloadedPage({ urls, tab, local, chatId, unsent }) {
    const { parentPort } = await import('node:worker_threads');
    const fixture = await import(urls.fixture);
    const { createChatInstance: chatInstance } = await import(urls.chat);
    const { adoptWindowHandover: adopt, reopenWindowHandover: reopen } = await import(urls.handover);
    const env = fixture.installDom(async (url) => ({ ok: true, json: async () => (String(url).startsWith('/api/chat/history')
        ? { profile_scope: fixture.PREVIEW_SCOPE, messages: [], window: { complete: true } }
        : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }) }));
    globalThis.WebSocket = { OPEN: 1, CONNECTING: 0 };
    globalThis.localStorage = fixture.memoryStorage(new Map(local));
    globalThis.sessionStorage = fixture.memoryStorage(new Map(tab));
    const taken = adopt(), notices = [], opened = [], sent = [];
    await reopen(taken, { openProject: (room) => opened.push(room.id), notify: (words) => notices.push(words) });
    let coined = 0, generation = 0;
    chatInstance({
        ws: { ws: { readyState: 1 }, isConnected: () => true, on: () => () => {},
            send(frame) {
                const id = frame.client_message_id || `cm-reloaded-${++coined}`;
                sent.push({ ...frame, client_message_id: id });
                return { status: 'sent', clientMessageId: id };
            } },
        state: { activePage: 'chat', projectChatIds: new Set([7]), unreadCount: 0 },
        updateUnreadBadge() {}, chatId, idPrefix: 'chat', mountEl: env.mount, asPanel: chatId !== 1,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {}, fail() {}, latest: () => null },
    });
    // Each copy the feed shows, by its id, with what it offers; `unsent` names the one, or each, that should come.
    const copies = () => document.byId.get('chat-messages').children.filter((node) => node.classList.contains('chat-bubble')
        && node.dataset.clientMessageId).map((node) => [node.dataset.clientMessageId, node.querySelectorAll('.msg-pending')
        .flatMap((note) => note.children.filter((child) => child.tagName === 'BUTTON')).map((button) => button.textContent)]);
    const expected = [].concat(unsent), actions = (id) => copies().find(([shown]) => shown === id)?.[1] || [];
    for (let turn = 0; turn < 200 && expected.some((id) => actions(id).length < 2); turn += 1) {
        await new Promise((resolve) => setTimeout(resolve, 5));
    }
    const shown = { taken, notices, opened, field: document.byId.get('chat-input').value, actions: actions(expected[0]),
        copies: copies(), bySelf: sent.length };
    for (const fn of document.byId.get('chat-send').listeners.get('click')) fn();
    for (let turn = 0; turn < 8; turn += 1) await new Promise((resolve) => setTimeout(resolve, 0));
    parentPort.postMessage({ ...shown, sent: sent.map((frame) => [frame.content, frame.reply_to, frame.reply_excerpt, frame.client_message_id]) });
}
const PAGE_MODULES = { fixture: new URL('./chat_dom_fixture.js', import.meta.url).href,
    chat: new URL('../modules/chat.js', import.meta.url).href, handover: new URL('../modules/window_handover.js', import.meta.url).href };
/** `reloadedPage` of Project 7 over `tab` (a Map) and `local` (a store), in its own worker: what it says. */
function openReloaded(tab, local, unsent) {
    const source = `import { workerData } from 'node:worker_threads';\n(${reloadedPage})(workerData);`;
    const worker = new Worker(new URL(`data:text/javascript,${encodeURIComponent(source)}`),
        { workerData: { urls: PAGE_MODULES, tab: [...tab], local: [...local.values], chatId: 7, unsent } });
    return new Promise((resolve, reject) => {
        worker.once('message', (shown) => { resolve(shown); void worker.terminate(); });
        worker.once('error', reject);
        worker.once('exit', (code) => reject(new Error(`the reloaded page ended (${code}) before it said what it shows`)));
    });
}

const P7 = { id: 'p-7', name: 'North gate' };
const at7 = (base) => roomKey(base, 7);
const HELD = [at7(TEXT), at7(REPLY_KEY), at7(SENDS)];

/** A page about to be renewed, on Project 7: one message sent, its copy not yet confirmed, then words with a passage. */
async function heldInProject() {
    const local = memoryStorage(), old = memoryStorage(), mac = shell();
    old.setItem(SESSION_KEY, 'tab-1');
    const f = room({ chatId: 7, local, session: old });
    const stop = keepWindowHandover({ win: mac.win, room: () => P7 });
    try {
        await f.send('sent before the restart');
        assert.equal(f.instance.composer.prepareNewMessage('unfinished words', PASSAGE), true);
        await null;
        return { local, record: mac.said.at(-1), unsent: f.sent[0].client_message_id };
    } finally { stop(); f.close(); }
}

/** Esc in the field: the staged quote goes, the words stay (chat_reply.js). */
function cancelQuote(f) {
    const host = (f.input.closest('.chat-text-row') || f.input).parentElement || f.input;
    for (const fn of host.listeners.get('keydown') || []) fn({ key: 'Escape', isComposing: false, preventDefault() {} });
}

/** The renewed window's first page takes `record` into a fresh tab that refuses each key while `refusing` holds it, and
 * shows it all; `between` runs there, then the ordinary reconnect after an Update (ws.js: the first open remembers the
 * served code, the next one is told of other code, in the shell's window), then `after`. The reloads it asked for, and
 * the tab as it holds once the turn that asked for the reload is over. */
async function reloadAfterUpdate({ record, local, unsent, refusing, between = () => {}, after = () => {} }) {
    const tab = stagedTab(record), put = tab.setItem;
    tab.setItem = (key, value) => { if (refusing.has(key)) throw new Error('this tab keeps no more'); put(key, value); };
    const f = room({ chatId: 7, local, session: tab, before: () => adoptWindowHandover() });
    const replaced = [], served = ['abc'], fetched = globalThis.fetch, ws = new WS('ws://unused');
    window.webkit = shell().win.webkit;  // the shell's port, as WKWebView gives this page
    window.location.replace = (url) => replaced.push(String(url));
    globalThis.fetch = (url, init) => (String(url).startsWith('/api/state')
        ? Promise.resolve({ ok: true, status: 200, json: async () => ({ sha: served.at(-1) }) }) : fetched(url, init));
    try {
        assert.deepEqual(f.taken, { room: P7, lost: false }, 'what the tab refused is not said to be lost: this page shows it');
        assert.equal(f.input.value, 'unfinished words');
        await until(() => f.actions(unsent).length === 2, 'the unsent copy is back, in doubt');
        await between(f, tab);
        ws._refreshStateAfterOpen(false);
        await settle();
        served.push('def');  // an Update: the core now serves other code
        ws._refreshStateAfterOpen(true);
        await settle();
        await after(f, replaced);
        return { replaced: [...replaced], left: new Map(tab.values) };
    } finally {
        ws._clearPostOpenRetryTimer();
        refusing.clear();
        tabChanged();  // a reload a failed check left waiting goes here, once that change is done, not into the next test
        await null;
        HELD.forEach((key) => tabChanged(key));  // what the closed page held is no longer anybody's
        f.close();
    }
}

for (const [why, refused] of [['a tab that took everything', []], ['a tab that refused the words, the quote and the unsent copy', HELD]]) {
    test(`the page's own reload after an Update keeps what ${why} holds: the next document opens the room, the words, the whole passage and the unsent copy; nothing is sent again`, async () => {
        const { local, record, unsent } = await heldInProject();
        const refusing = new Set(refused);
        const { replaced, left } = await reloadAfterUpdate({ record, local, unsent, refusing, between: (f, tab) => {
            assert.deepEqual(refused.map((key) => tab.getItem(key)), refused.map(() => null), 'only this page holds them');
            refusing.clear();  // by the reload the tab takes them (another room's words were sent meanwhile, say)
        } });
        assert.equal(replaced.length, 1, 'the reload goes');
        assert.match(replaced[0], /_ouro_reason=sha-change/);
        assert.deepEqual([left.has(LEFT), HELD.map((key) => left.has(key))], [false, [true, true, true]]);
        const shown = await openReloaded(left, local, unsent);
        assert.deepEqual([shown.taken, shown.opened, shown.notices], [{ room: P7, lost: false }, ['p-7'], []], 'its room, nothing said lost');
        assert.deepEqual([shown.field, shown.actions, shown.bySelf], ['unfinished words', ['Send again', 'Discard'], 0],
            'the words, and the unsent copy in doubt: nothing is sent by itself');
        assert.deepEqual(shown.sent.map(([content, to, excerpt]) => [content, to, excerpt]),
            [['unfinished words', PASSAGE.address, PASSAGE.excerpt]], 'the owner\'s Send names the address and the whole passage at its offset');
        assert.notEqual(shown.sent[0][3], unsent, 'a new message: the unsent copy is not sent again');
        assert.deepEqual(readTabKeys().filter((key) => key.endsWith(`${PREVIEW_SCOPE}:7`)), [], 'the closed page holds nothing of room 7');
    });
}

for (const [why, change, field] of [['edited', (f) => f.type('newer words'), 'newer words'],
    ['cleared, its quote cancelled', (f) => { f.type(''); cancelQuote(f); }, '']]) {
    test(`what the first page ${why} since the renewal is what its reload takes along, never what came`, async () => {
        const { local, record, unsent } = await heldInProject();
        const refusing = new Set(HELD);
        const { replaced, left } = await reloadAfterUpdate({ record, local, unsent, refusing, between: (f) => {
            change(f);  // while the tab still refuses them: this page alone holds what stands now
            refusing.clear();
        } });
        assert.deepEqual([replaced.length, left.has(LEFT)], [1, false]);
        const shown = await openReloaded(left, local, unsent);
        assert.deepEqual([shown.taken, shown.notices, shown.field, shown.actions, shown.bySelf],
            [{ room: P7, lost: false }, [], field, ['Send again', 'Discard'], 0]);
        assert.deepEqual(shown.sent.map(([content, to, excerpt]) => [content, to, excerpt]),
            field ? [[field, PASSAGE.address, PASSAGE.excerpt]] : [], field ? 'the newer words with their passage' : 'nothing comes back to send');
        assert.deepEqual(readTabKeys().filter((key) => key.endsWith(`${PREVIEW_SCOPE}:7`)), [], 'the closed page holds nothing of room 7');
    });
}

// The tab refuses a room's key even when the reload comes, though its short word (`LEFT`) would still be written: the one
// document that holds the value stays, through an edit, until the tab takes it or the owner removes it; then the reload it
// deferred goes, once. The next document opens what stood last and says nothing was lost: nothing was.
const takes = (f, refusing) => { refusing.clear(); f.type('unfinished words, still here'); };  // the next change finds room
for (const [what, it, refused, until, end, field] of [
    ['passage', 'it', at7(REPLY_KEY), 'the tab takes it', takes, 'unfinished words, still here'],
    ['passage', 'it', at7(REPLY_KEY), 'the owner cancels it', cancelQuote, 'unfinished words, still here'],
    ['words', 'them', at7(TEXT), 'the tab takes them', takes, 'unfinished words, still here'],
    ['words', 'them', at7(TEXT), 'the owner clears them', (f) => f.type(''), ''],
]) {
    test(`while the tab refuses the ${what} even at the reload, the one page holding ${it} stays through an edit until ${until}; then the reload goes once`, async () => {
        const { local, record, unsent } = await heldInProject();
        const refusing = new Set([refused]);
        const { replaced, left } = await reloadAfterUpdate({ record, local, unsent, refusing, after: async (f, asked) => {
            assert.equal(asked.length, 0, 'the reload waits: no tab but this page holds it, and a word that it stayed would not bring it');
            f.type('unfinished words, still here');
            await settle();
            assert.deepEqual([asked.length, readTabKeys().includes(refused)], [0, true], 'an edit lets nothing go: this page alone still holds it');
            end(f, refusing);
            await settle();
            assert.equal(asked.length, 1, `${until}: nothing is held here alone, so the reload goes`);
            f.type(field);
            await settle();
            assert.equal(asked.length, 1, 'once: a later change finds no reload waiting');
        } });
        const quoted = refused === at7(TEXT) || end === takes;  // the passage stands unless it is the one cancelled
        assert.deepEqual([replaced.length, left.has(LEFT), left.has(refused)], [1, false, end === takes],
            'the tab holds it exactly when it took it');
        const shown = await openReloaded(left, local, unsent);
        assert.deepEqual([shown.taken, shown.notices, shown.field, shown.actions, shown.bySelf],
            [{ room: P7, lost: false }, [], field, ['Send again', 'Discard'], 0], 'nothing is said lost, as nothing was; nothing is sent by itself');
        assert.deepEqual(shown.sent.map(([content, to, excerpt]) => [content, to, excerpt]),
            field ? [[field, quoted ? PASSAGE.address : undefined, quoted ? PASSAGE.excerpt : undefined]] : [],
            quoted ? 'the newest words with the address and the whole passage at its offset' : 'what was cancelled or cleared stays so');
        assert.deepEqual(readTabKeys().filter((key) => key.endsWith(`${PREVIEW_SCOPE}:7`)), [], 'the closed page holds nothing of room 7');
    });
}

// The first message's copy came with the window, then a second Send while the tab refuses the room's list of copies: the
// list came into this page alone, or the tab kept it and refuses every list after it, so what it keeps is an older one.
// The reload waits until the tab takes the copies as they stand. The next document, in its own realm, offers each under
// its own id, sends none by itself, and never brings back the one the host confirmed meanwhile.
for (const confirmed of [false, true]) {
    test(`a second Send while the tab refuses the unsent copies${confirmed ? ', the first confirmed meanwhile' : ''}: the reload waits until the tab takes them as they stand; the next document offers ${confirmed ? 'the unconfirmed one under its own id' : 'both under their own ids'} and sends nothing`, async () => {
        const { local, record, unsent } = await heldInProject();
        const refusing = new Set(confirmed ? [] : [at7(SENDS)]);  // the fresh tab refuses the list as it came, or takes it
        let second;
        const { replaced, left } = await reloadAfterUpdate({ record, local, unsent, refusing, between: async (f, tab) => {
            refusing.add(at7(SENDS));
            await f.send('unfinished words');  // the words the old window held, with their passage
            second = f.sent.at(-1).client_message_id;
            if (confirmed) {
                f.echo(unsent, 'sent before the restart');  // the host's saved row for the first
                await settle();
            }
            assert.deepEqual(JSON.parse(tab.getItem(at7(SENDS)) ?? '[]').map((entry) => entry.frame.client_message_id),
                confirmed ? [unsent] : [], 'the tab keeps no list of the copies as they stand, at most an older one');
        }, after: async (f, asked) => {
            assert.equal(asked.length, 0, 'the reload waits: only this page holds the copies as they stand');
            refusing.clear();
            f.type('next words');  // the next change finds room
            await settle();
            assert.equal(asked.length, 1);
        } });
        const kept = confirmed ? [second] : [unsent, second];
        assert.deepEqual([replaced.length, left.has(LEFT), JSON.parse(left.get(at7(SENDS))).map((entry) => entry.frame.client_message_id)],
            [1, false, kept]);
        const shown = await openReloaded(left, local, kept);
        assert.deepEqual(new Map(shown.copies), new Map(kept.map((id) => [id, id === second
            ? ['Send again', 'Send as new', 'Discard'] : ['Send again', 'Discard']])), 'each unconfirmed copy, offered under its own id, and no other');
        assert.deepEqual([shown.taken, shown.notices, shown.field, shown.bySelf], [{ room: P7, lost: false }, [], 'next words', 0],
            'nothing is sent by itself');
        assert.deepEqual(shown.sent.map(([content, to, , id]) => [content, to, kept.includes(id)]), [['next words', undefined, false]],
            'the owner\'s Send is a new message');
        assert.deepEqual(readTabKeys().filter((key) => key.endsWith(`${PREVIEW_SCOPE}:7`)), [], 'the closed page holds nothing of room 7');
    });
}
