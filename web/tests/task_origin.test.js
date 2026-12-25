// Where a work card's work came from (task_origin.js; DESIGN §5 "Conversation activity block"): the host's
// `place_origin` rides the same carriers as `initiator`, and a root card says it in one meta line under its name
// (the place unless the name already is it, what called the work, who), with every fact whole in Details. Nothing
// is inferred: a card without the fact is the card it was, and a nested child's origin is its parent's. Every
// place, account and scenario here is invented.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { applyPayload, createTranslator, setMissTransport } from '../modules/i18n.js';
import { summarizeChatLiveEvent } from '../modules/log_events.js';
import { syncReviewGateItem } from '../modules/review_gate_card.js';
import { createQuietCards, noteOrigin, paintOrigin, placeOriginParts, resayOrigin } from '../modules/task_origin.js';
import { ElementStub, installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
import { installCardDom } from './helpers/card_dom.js';

// The flat fixture's querySelector does not descend; card internals need a real descendant lookup.
const originalQuery = ElementStub.prototype.querySelector;
ElementStub.prototype.querySelector = function (selector) {
    const direct = originalQuery.call(this, selector);
    if (direct) return direct;
    for (const child of this.children) { const found = child.querySelector(selector); if (found) return found; }
    return null;
};

const TS = '2026-11-16T12:00:00Z';
const TASK = 'focus-a';
const SEP = '\u00a0\u00b7 ';
const PLACE = 'GitHub · Lanternworks';
const ORIGIN = { place_id: 'github:example-org/lanternworks', place_label: PLACE, provider: 'github',
    actor: { id: '4242', label: 'tern-walker' }, wakes: ['my_thread'] };
const origin = (patch = {}) => ({ ...ORIGIN, ...patch });
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };

function fixture(history = []) {
    const env = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true } }
            : String(url).startsWith('/api/tasks/') ? { status: 'running' } : { active_direct_turns: [] } }));
    const handlers = new Map();
    let generation = 0;
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set([7]), unreadCount: 0 },
        updateUnreadBadge() {}, chatId: 1, idPrefix: 'chat', mountEl: env.mount,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    const messages = document.byId.get('chat-messages');
    const nodes = (node) => [node, ...(node?.children || []).flatMap(nodes)];
    const part = (id, name) => nodes(walkCard(messages, id)).filter((node) => node?.classList?.contains(name));
    return {
        instance, messages,
        card: (id = TASK) => walkCard(messages, id),
        // One span per part; a part's separator is its own tail, so the parts read as the line reads.
        line: (id = TASK) => { const [node] = part(id, 'chat-live-origin'); return node && !node.hidden ? node.children.map((span) => span.textContent).join('') : ''; },
        lineNodes: (id = TASK) => part(id, 'chat-live-origin'),
        title: (id = TASK) => part(id, 'chat-live-title')[0]?.textContent || '',
        facts: (id = TASK) => walkCard(messages, id)?.querySelector('[data-live-facts]')?.innerHTML || '',
        emit: (type, row) => handlers.get(type)({ chat_id: 1, ts: TS, ...row }),
        state: (data) => instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
            active_chat_activities: [], ...data }),
        async replay() { await instance.refreshHistory({ revision: 1 }); await new Promise((resolve) => setTimeout(resolve, 0)); },
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

const progress = (patch = {}) => ({ task_id: TASK, role: 'assistant', is_progress: true, narration: true, text: '💬 Reading the thread',
    content: '💬 Reading the thread', initiator: 'consciousness', place_origin: ORIGIN, ...patch });
const terminal = (patch = {}) => ({ role: 'system', system_type: 'task_summary', summary_kind: 'terminal_root_projection', task_id: TASK,
    chat_id: 1, ts: TS, text: 'Done', status: 'completed', outcome_phase: 'done', outcome_final: true,
    outcome_authority: 'canonical_task_result_after_finalization', initiator: 'consciousness', ...patch });

const placeOriginLine = (noted, title) => placeOriginParts(noted, title).map((part) => part.text).join(SEP);
const authored = (words) => `<span data-i18n-authored="">${words}</span>`;

// The record-level tests need a document too: Details rows are escaped as the DOM serializes them.
function withDocument(run) {
    const env = installDom();
    try { return run(); } finally { restoreDom(env.prior); }
}

test('the line names the place, what called the work in a heard message\'s words, and who', () => withDocument(() => {
    assert.equal(placeOriginLine(null), '');
    const noted = (patch) => { const record = { isSubagent: false }; noteOrigin(record, { place_origin: origin(patch) }); return record.placeOrigin; };
    const read = (patch, title = '') => placeOriginLine(noted(patch), title);
    assert.equal(read({}), [PLACE, 'in its thread', 'tern-walker'].join(SEP));
    assert.equal(read({ wakes: ['new_issue'] }), [PLACE, 'new issue', 'tern-walker'].join(SEP));
    assert.equal(read({ wakes: ['mention', 'my_thread'] }), [PLACE, 'mentions it and in its thread', 'tern-walker'].join(SEP));
    assert.equal(read({ wakes: ['review_requested'], actor: { id: '7', label: 'rowan', owner: true } }),
        [PLACE, 'review requested', 'you'].join(SEP), 'the owner\'s confirmed account is «you»');
    // A kind the vocabulary does not know keeps its spelling; «every message» names no kind.
    assert.equal(read({ wakes: ['new_discussion'] }), [PLACE, 'new discussion', 'tern-walker'].join(SEP));
    assert.equal(read({ wakes: ['any_message'] }), [PLACE, 'tern-walker'].join(SEP));
    // No kind matched: only a routed conversation is a reason; otherwise none is invented.
    assert.equal(read({ wakes: [], routed: true }), [PLACE, 'ongoing conversation', 'tern-walker'].join(SEP));
    assert.equal(read({ wakes: [] }), [PLACE, 'tern-walker'].join(SEP));
    assert.equal(read({ wakes: ['mention'], routed: true }), [PLACE, 'mentions it', 'tern-walker'].join(SEP));
    // An author the admission did not identify adds no word: never a person, never an id on the line.
    assert.equal(read({ actor: undefined }), [PLACE, 'in its thread'].join(SEP));
    assert.equal(read({ actor: { id: '4242' } }), [PLACE, 'in its thread'].join(SEP));
    assert.equal(read({ actor: { label: 'bot', owner: 'true', bot: 1 } }), [PLACE, 'in its thread', 'bot'].join(SEP), 'a flag counts only when true');
    // What someone outside wrote is marked as theirs; the host's own words (the reason, «you») are not.
    assert.deepEqual(placeOriginParts(noted({})).map((part) => part.authored), [true, false, true]);
    assert.deepEqual(placeOriginParts(noted({ actor: { id: '7', label: 'rowan', owner: true } })).map((part) => part.authored), [true, false, false]);
    // A kind its connector declared reads in those words, as written and marked theirs; words for a kind this work
    // did not match, or empty ones, say nothing.
    const discussion = { wakes: ['signal.new_discussion'], labels: { 'signal.new_discussion': 'New discussion', mention: 'Mentions you' } };
    assert.equal(read(discussion), [PLACE, 'New discussion', 'tern-walker'].join(SEP));
    assert.deepEqual(placeOriginParts(noted(discussion)).map((part) => part.authored), [true, true, true]);
    assert.deepEqual(noted(discussion).labels, { 'signal.new_discussion': 'New discussion' });
    assert.equal(read({ wakes: ['mention', 'signal.new_discussion'], labels: { 'signal.new_discussion': 'New discussion' } }),
        [PLACE, 'mentions it and New discussion', 'tern-walker'].join(SEP));
    assert.equal(read({ wakes: ['mention'], labels: { mention: '  ' } }), [PLACE, 'mentions it', 'tern-walker'].join(SEP));
}));

test('Details name a declared kind in its connector\'s words, as written, beside the host\'s own', () => withDocument(() => {
    const rows = (patch) => { const record = { isSubagent: false }; noteOrigin(record, { place_origin: origin(patch) }); return record.originRows; };
    const labels = { 'signal.new_discussion': 'new discussion thread' };
    assert.deepEqual(rows({ wakes: ['signal.new_discussion'], labels })[1], ['What called it', authored('new discussion thread')]);
    assert.deepEqual(rows({ wakes: ['mention', 'signal.new_discussion'], labels })[1], ['What called it', authored('Mentions and new discussion thread')]);
    assert.deepEqual(rows({ wakes: ['mention'] })[1], ['What called it', 'Mentions'], 'the host\'s words alone stay its own');
}));

test('the place is not repeated where the card\'s name already is it; a doubled stored label reads once', () => withDocument(() => {
    const record = { isSubagent: false };
    noteOrigin(record, { place_origin: origin({ place_label: 'GitHub · GitHub · both stands' }) });
    assert.equal(record.placeOrigin.label, 'GitHub · both stands');
    assert.equal(placeOriginLine(record.placeOrigin, 'Fix the export button'), ['GitHub · both stands', 'in its thread', 'tern-walker'].join(SEP));
    for (const title of ['GitHub · both stands', 'GitHub · GitHub · both stands', 'github ·  Both Stands']) {
        assert.equal(placeOriginLine(record.placeOrigin, title), ['in its thread', 'tern-walker'].join(SEP), title);
    }
    // A place the admission carried no label for names nothing on the line: its id is a Details fact.
    const bare = { isSubagent: false };
    noteOrigin(bare, { place_origin: origin({ place_label: undefined }) });
    assert.equal(placeOriginLine(bare.placeOrigin, 'Anything'), ['in its thread', 'tern-walker'].join(SEP));
    assert.equal(bare.originRows[0][1], `${authored('github:example-org/lanternworks')}`, 'the id alone, since it names its service');
}));

test('what is not the host\'s place fact is not an origin; a schedule\'s name keeps its own row', () => withDocument(() => {
    for (const raw of [undefined, null, 'GitHub', [], {}, { place_label: PLACE, wakes: ['mention'] }, { place_id: '  ' }]) {
        const record = { isSubagent: false };
        assert.equal(noteOrigin(record, { place_origin: raw }), false, JSON.stringify(raw));
        assert.equal(record.placeOrigin, undefined);
        assert.equal(record.originRows, undefined);
    }
    const record = { isSubagent: false };
    assert.equal(noteOrigin(record, { schedule_name: 'Daily check' }), true);
    assert.equal(record.scheduleName, 'Daily check');
    assert.equal(noteOrigin(record, { schedule_name: 'Daily check' }), false, 'an unchanged fact is no change');
    assert.equal(noteOrigin(record, null, ORIGIN), true);
    assert.equal(noteOrigin(record, null, { ...ORIGIN }), false);
    assert.equal(noteOrigin(null, { place_origin: ORIGIN }), false);
    assert.equal(paintOrigin({}), false, 'a record without a card paints nothing');
}));

test('every frame carries the fact, so whichever one mints the card names its origin', () => {
    assert.deepEqual(summarizeChatLiveEvent({ type: 'send_message', is_progress: true, task_id: 'w', content: '💬 hi', place_origin: ORIGIN }).placeOrigin, ORIGIN);
    assert.deepEqual(summarizeChatLiveEvent({ type: 'tool_call_started', tool: 'read_file', task_id: 'w', place_origin: ORIGIN }).placeOrigin, ORIGIN);
    assert.equal('placeOrigin' in summarizeChatLiveEvent({ type: 'send_message', is_progress: true, task_id: 't', content: '💬 hi' }), false);
});

test('live: the card says its origin under its name from the first frame; Details keep it whole', () => {
    const f = fixture();
    try {
        f.emit('chat', progress({ suggested_name: 'Answer the export-button question' }));
        assert.equal(f.title(), 'Answer the export-button question');
        assert.equal(f.line(), [PLACE, 'in its thread', 'tern-walker'].join(SEP));
        assert.equal(f.lineNodes().length, 1);
        // The line stands under the name, right before the episodes and the latest line (this stub keeps a card's parts flat).
        const parts = f.card().children.map((node) => ['chat-live-title', 'chat-live-origin', 'chat-live-episodes', 'chat-live-activity']
            .find((name) => node.classList.contains(name))).filter(Boolean);
        assert.deepEqual(parts, ['chat-live-title', 'chat-live-origin', 'chat-live-episodes', 'chat-live-activity']);
        // Its authored parts carry the boundary no translator crosses; the reason is the host's own word.
        assert.deepEqual(f.lineNodes()[0].children.map((span) => Object.hasOwn(span.dataset, 'i18nAuthored')), [true, false, true]);
        const facts = f.facts();
        assert.ok(facts.replace(/ data-live-fact-key="[^"]+"/g, '').includes(`<dt>Started by</dt><dd>Consciousness</dd></div><div class="chat-live-fact"><dt>Place</dt><dd>${authored(PLACE)}</dd>`),
            'the place rows follow who started it');
        assert.ok(facts.includes('<dt>What called it</dt><dd>Replies in its threads</dd>'));
        assert.ok(facts.includes(`<dt>From</dt><dd>${authored('tern-walker')} · ${authored('4242')}</dd>`));
        // Later frames repeat the fact and change nothing; a frame without it takes nothing away.
        const node = f.lineNodes()[0];
        const [first] = node.children;
        f.emit('chat', progress({ text: '💬 Checking the code', content: '💬 Checking the code' }));
        f.emit('chat', progress({ text: '💬 Writing the answer', content: '💬 Writing the answer', place_origin: undefined }));
        assert.equal(f.lineNodes()[0], node, 'the same node, never a second line');
        assert.equal(node.children[0], first, 'an unchanged line keeps its own spans');
        assert.equal(f.facts(), facts, 'and an unchanged origin keeps its Details markup byte for byte');
        assert.equal(f.line(), [PLACE, 'in its thread', 'tern-walker'].join(SEP));
    } finally { f.close(); }
});

test('live: a card named by its place says only why and who, and names the place once it is renamed', () => {
    const f = fixture();
    try {
        // The host's admission title is the place's label (task_finalization.wake_cause_title), published before the first frame.
        f.emit('task_named', { task_id: TASK, suggested_name: PLACE });
        f.emit('chat', progress());
        assert.equal(f.title(), PLACE);
        assert.equal(f.line(), ['in its thread', 'tern-walker'].join(SEP));
        f.emit('task_named', { task_id: TASK, suggested_name: 'Replied about the export button.' });
        assert.equal(f.title(), 'Replied about the export button.');
        assert.equal(f.line(), [PLACE, 'in its thread', 'tern-walker'].join(SEP));
    } finally { f.close(); }
});

test('live: every authored word is text; Details say an unidentified author and a matched kind in the sheet\'s words', () => {
    const unsafe = '<img src=x onerror=bad()> & "quoted"';
    const escaped = '&lt;img src=x onerror=bad()&gt; &amp; "quoted"';
    const f = fixture();
    try {
        f.emit('chat', progress({ suggested_name: 'Work', place_origin: origin({ place_label: unsafe, provider: 'chat',
            actor: { id: unsafe, label: unsafe, bot: true }, wakes: ['review_requested', 'assigned'] }) }));
        assert.equal(f.line(), [unsafe, 'review requested and assigned to it', unsafe].join(SEP));
        assert.deepEqual(f.lineNodes()[0].children.map((span) => [span.tagName, span.children.length]), [['SPAN', 0], ['SPAN', 0], ['SPAN', 0]],
            'one text span per part, no markup from a name');
        const facts = f.facts();
        assert.ok(!facts.includes('<img'));
        assert.ok(facts.includes(`<dt>Place</dt><dd>${authored(escaped)} · ${authored('chat')}</dd>`),
            'a label that does not name its service has the service\'s id beside it');
        assert.ok(facts.includes('<dt>What called it</dt><dd>Review requests addressed to me and assignments addressed to me</dd>'));
        assert.ok(facts.includes(`<dt>From</dt><dd>${authored(escaped)} · bot</dd>`), 'an id equal to the name is said once');
    } finally { f.close(); }
    const g = fixture();
    try {
        g.emit('chat', progress({ suggested_name: 'Work', place_origin: origin({ actor: undefined, wakes: [], routed: true }) }));
        assert.equal(g.line(), [PLACE, 'ongoing conversation'].join(SEP));
        assert.ok(g.facts().includes('<dt>What called it</dt><dd>An ongoing conversation of its work; no checked kind matched</dd>'));
        assert.ok(g.facts().includes('<dt>From</dt><dd>Author not recorded</dd>'));
        assert.ok(g.facts().includes(`<dt>Place</dt><dd>${authored(PLACE)}</dd>`), 'a label that names its service says it once');
    } finally { g.close(); }
});

// The translator's own DOM needs: a text walker and each text node's parent element (the card DOM helper has neither).
function translatorDom(t) {
    const dom = installCardDom();
    const { doc } = dom;
    doc.createTextNode = (words) => { const holder = doc.createElement('span'); holder.textContent = words; return holder.childNodes[0]; };
    doc.createTreeWalker = (root) => {
        const texts = [];
        const visit = (node) => {
            if (node.nodeType === 3) {
                Object.defineProperty(node, 'parentElement', { configurable: true, get: () => node.parentNode });
                texts.push(node);
            } else (node.childNodes || []).forEach(visit);
        };
        visit(root);
        let index = 0;
        return { nextNode: () => texts[index++] || null };
    };
    t.after(() => dom.restore());
    return doc;
}

test('a late dictionary updates mounted origin facts without replacing the place or account names', (t) => {
    const doc = translatorDom(t);
    t.after(() => applyPayload({ language: 'en', entries: {} }));
    const card = doc.createElement('div'), anchor = doc.createElement('div');
    card.className = 'chat-live-card';
    card.append(anchor);
    doc.body.append(card);
    const record = { episodesEl: anchor };
    noteOrigin(record, { place_origin: ORIGIN });
    const [place, why, actor] = record.originEl.children;
    const originalPlace = place.childNodes[0], originalActor = actor.childNodes[0];
    // The shared stub stores nodeValue; in DOM Text it aliases CharacterData.data.
    Object.defineProperty(why.firstChild, 'data', { get() { return this.nodeValue; }, set(value) { this.nodeValue = value; } });
    assert.equal(why.textContent, `in its thread${SEP}`);
    applyPayload({ language: 'fr', entries: { 'code:places.heard.my_thread': { text: 'dans son fil' },
        'code:places.wake.my_thread': { text: 'réponses dans ses fils' }, 'code:task.fact.place': { text: 'Lieu' },
        [PLACE]: { text: 'Do not translate' }, 'tern-walker': { text: 'Do not translate' } } });
    resayOrigin(record);
    assert.equal(record.originEl.children[1], why);
    assert.equal(why.textContent, `dans son fil${SEP}`);
    assert.equal(place.childNodes[0], originalPlace);
    assert.equal(actor.childNodes[0], originalActor);
    assert.equal(place.textContent, `${PLACE}${SEP}`);
    assert.equal(actor.textContent, 'tern-walker');
    assert.equal(record.originRows[0][0], 'Lieu');
    assert.equal(record.originRows[1][1], 'Réponses dans ses fils');
    assert.match(record.originRows[2][1], /tern-walker.*4242/);
});

test('under the real translator a place, an account and an id stay as written while the host\'s own words translate', (t) => {
    const doc = translatorDom(t);
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'fr', english: false, entries: {
        'code:places.heard.my_thread': { text: 'dans son fil' }, 'code:places.wake.my_thread': { text: 'réponses dans ses fils' },
        'code:task.fact.place': { text: 'Lieu' }, 'code:task.fact.called_by': { text: 'Ce qui l’a appelé' }, 'code:task.fact.from': { text: 'De' },
        'code:task.origin.bot': { text: 'robot' }, 'code:places.account.you': { text: 'vous' },
        // The same words as the names below: a translator that reached them would rewrite them.
        Settings: { text: 'Réglages' }, Files: { text: 'Fichiers' }, 'Settings-7': { text: 'Réglages-7' },
    } });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    const card = doc.createElement('div');
    const title = doc.createElement('span'), episodes = doc.createElement('div'), facts = doc.createElement('dl'), plain = doc.createElement('p');
    plain.textContent = 'Settings';  // the control: the same word outside an authored boundary
    card.append(title, episodes, facts, plain);
    doc.body.append(card);
    const paint = (place) => {
        const record = { isSubagent: false, titleEl: title, episodesEl: episodes };
        noteOrigin(record, { place_origin: place });
        // As the card's own painter does (chat_activity.js `paintLiveFacts`): a row with nothing to say is no row.
        facts.innerHTML = record.originRows.filter(([, value]) => value)
            .map(([label, value]) => `<div class="chat-live-fact"><dt>${label}</dt><dd>${value}</dd></div>`).join('');
        return record;
    };
    const record = paint({ place_id: 'p', place_label: 'Settings', provider: 'Files',
        actor: { id: 'Settings-7', label: 'Settings', bot: true }, wakes: ['my_thread'] });
    // The overlay as strict as it can be: it enters everything but an authored boundary, the card included.
    createTranslator({ skipRoots: '[data-i18n-authored]', userContent: '', excludeSelector: '' }).applyTo(doc.body);
    assert.equal(plain.textContent, 'Réglages', 'the translator is at work on this page');
    assert.deepEqual(record.originEl.children.map((span) => [span.textContent, span.hasAttribute('data-i18n-authored')]),
        [[`Settings${SEP}`, true], [`dans son fil${SEP}`, false], ['Settings', true]]);
    const rows = Object.fromEntries(facts.children.map((row) => [row.children[0].textContent, row.children[1]]));
    assert.deepEqual(Object.keys(rows), ['Lieu', 'Ce qui l’a appelé', 'De'], 'the labels are the host\'s and arrive translated');
    assert.deepEqual(rows.Lieu.children.map((span) => [span.textContent, span.hasAttribute('data-i18n-authored')]), [['Settings', true], ['Files', true]]);
    assert.equal(rows['Ce qui l’a appelé'].textContent, 'Réponses dans ses fils');
    assert.equal(rows.De.textContent, 'Settings · robot · Settings-7');
    assert.deepEqual(rows.De.children.map((span) => [span.textContent, span.hasAttribute('data-i18n-authored')]), [['Settings', true], ['Settings-7', true]]);
    // The owner's confirmed account is the host's word, translated; a gap is the host's word too.
    const mine = paint({ place_id: 'p', place_label: 'Settings', provider: 'settings', actor: { id: '9', label: 'Settings', owner: true }, wakes: [] });
    assert.deepEqual(mine.originEl.children.map((span) => [span.textContent, span.hasAttribute('data-i18n-authored')]),
        [[`Settings${SEP}`, true], ['vous', false]]);
    assert.deepEqual(facts.children.map((row) => row.children[0].textContent), ['Lieu', 'De'], 'no kind matched and none was routed: no reason row');
    assert.equal(facts.children[1].children[1].textContent, 'Settings · vous · 9');
});

test('a card without the fact is the card it was: no line node, no rows', () => {
    const f = fixture();
    try {
        f.emit('chat', progress({ suggested_name: 'Own time', place_origin: undefined }));
        assert.equal(f.lineNodes().length, 0);
        assert.doesNotMatch(f.facts(), /<dt>Place|What called it|<dt>From/);
        assert.match(f.facts(), /<dt>Started by<\/dt><dd>Consciousness<\/dd>/);
        f.emit('chat', { task_id: 'owner-work', role: 'assistant', is_progress: true, narration: true, text: '💬 Working', content: '💬 Working' });
        assert.equal(f.lineNodes('owner-work').length, 0);
    } finally { f.close(); }
});

test('replay: a progress row, a terminal row and an evidence row each name the origin; a later row adds it', async () => {
    const named = { suggested_name: 'Answer the export-button question' };
    const cases = {
        'progress row': [progress(named)],
        'terminal row': [progress({ ...named, place_origin: undefined }), terminal({ ...named, place_origin: ORIGIN })],
        'evidence row': [progress({ ...named, place_origin: undefined }), { role: 'system', system_type: 'task_summary',
            summary_kind: 'terminal_root_projection', task_id: TASK, chat_id: 1, ts: TS, text: '', is_progress: false, ...named, place_origin: ORIGIN,
            historical_terminal: { status: 'completed', phase: 'done', ts: TS } }],
        'a later progress row, after one without it': [progress({ ...named, place_origin: undefined }),
            progress({ ...named, text: '💬 Done reading', content: '💬 Done reading', task_terminal_status: 'completed', outcome_phase: 'done',
                outcome_final: true, outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } } })],
    };
    for (const [name, messages] of Object.entries(cases)) {
        const f = fixture(messages.map((row) => ({ chat_id: 1, ts: TS, ...row })));
        try {
            await f.replay();
            assert.equal(f.line(), [PLACE, 'in its thread', 'tern-walker'].join(SEP), name);
            assert.match(f.facts(), /<dt>What called it<\/dt><dd>Replies in its threads<\/dd>/, name);
            assert.equal(f.lineNodes().length, 1, name);
        } finally { f.close(); }
    }
    // A declared kind, replayed: its connector's words on the line and in Details, each marked theirs.
    const declared = origin({ wakes: ['signal.new_discussion'], labels: { 'signal.new_discussion': 'New discussion' } });
    const f = fixture([progress({ ...named, place_origin: declared })].map((row) => ({ chat_id: 1, ts: TS, ...row })));
    try {
        await f.replay();
        assert.equal(f.line(), [PLACE, 'New discussion', 'tern-walker'].join(SEP));
        assert.deepEqual(f.lineNodes()[0].children.map((span) => span.dataset.i18nAuthored), ['', '', '']);
        assert.match(f.facts(), /<dt>What called it<\/dt><dd><span data-i18n-authored="">New discussion<\/span><\/dd>/);
    } finally { f.close(); }
});

test('a Main portal reads the origin from its census row: no frame of the work reaches Main', async () => {
    const f = fixture();
    try {
        // The card is in Main without the fact; its work then lives in a Project room, and only the census speaks for it.
        f.emit('chat', progress({ suggested_name: 'Answer the export-button question', place_origin: undefined }));
        assert.equal(f.lineNodes().length, 0);
        const census = { activity_id: TASK, chat_id: 7, kind: 'managed_task', phase: 'working', started_at: Date.parse(TS) / 1000,
            last_line: 'Reading the upload code.', last_line_at: TS, tool_calls: 3 };
        f.state({ task_bindings: { [TASK]: { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Exports' }],
            active_chat_activities: [{ ...census, place_origin: ORIGIN }] });
        await settle();
        assert.equal(f.card().dataset.portal, '1');
        assert.equal(f.line(), [PLACE, 'in its thread', 'tern-walker'].join(SEP));
        // The next census repeats the fact, or omits it: the one line stays as it is.
        const node = f.lineNodes()[0];
        f.state({ task_bindings: { [TASK]: { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Exports' }],
            active_chat_activities: [{ ...census, tool_calls: 4, place_origin: ORIGIN }] });
        await settle();
        f.state({ task_bindings: { [TASK]: { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Exports' }],
            active_chat_activities: [{ ...census, tool_calls: 5 }] });
        await settle();
        assert.equal(f.lineNodes().length, 1);
        assert.equal(f.lineNodes()[0], node);
        assert.equal(f.line(), [PLACE, 'in its thread', 'tern-walker'].join(SEP));
    } finally { f.close(); }
});

const STARTED = { role: 'system', system_type: 'project_started', task_id: TASK, project_id: 'p-1', project_name: 'Exports',
    task_name: 'Answer the export-button question', text: 'Exports › Answer the export-button question · Started', history_id: 'h-1' };
const world = (patch = {}) => ({ task_bindings: { [TASK]: { project_id: 'p-1', chat_id: 7 } }, projects: [{ id: 'p-1', name: 'Exports' }],
    active_chat_activities: [{ activity_id: TASK, chat_id: 7, kind: 'managed_task', phase: 'working', project_id: 'p-1', project_name: 'Exports',
        started_at: Date.parse(TS) / 1000, last_line: 'Reading the upload code.', last_line_at: TS, tool_calls: 3, place_origin: ORIGIN, ...patch }] });

test('a portal born in its Project reads the origin from the census: a start row binds its card, and no frame of the work is in Main', async () => {
    const said = [PLACE, 'in its thread', 'tern-walker'].join(SEP);
    const orders = {
        'a replayed start row, then the census': async (f) => {
            await f.replay();
            assert.equal(f.card()?.dataset.portal, '1');
            assert.equal(f.line(), '', 'the start row names no origin, and none is guessed from its words');
            f.state(world());
            await settle();
        },
        'the census, then the replayed start row': async (f) => { f.state(world()); await settle(); await f.replay(); await settle(); },
        'the census, then the live start row': async (f) => { f.state(world()); await settle(); f.emit('chat', { ...STARTED, content: STARTED.text }); await settle(); },
    };
    for (const [name, run] of Object.entries(orders)) {
        const f = fixture(name.includes('replayed') ? [{ chat_id: 1, ts: TS, ...STARTED }] : []);
        try {
            await run(f);
            assert.equal(f.card()?.dataset.portal, '1', name);
            assert.equal(f.title(), 'Answer the export-button question', name);
            assert.equal(f.line(), said, name);
            assert.equal(f.lineNodes().length, 1, name);
            assert.doesNotMatch(f.facts(), /What called it|<dt>Place/, `${name}: a portal discloses nothing, its room's card keeps the Details`);
            // A census that no longer carries the fact takes nothing away.
            f.state(world({ place_origin: undefined, tool_calls: 4 }));
            await settle();
            assert.equal(f.line(), said, name);
        } finally { f.close(); }
    }
});

test('a finished portal keeps its origin from the frozen completion row, with no census row to say it', async () => {
    // After a reload the census no longer lists finished work: the completion row froze `place_origin` with its delivery.
    const done = { role: 'system', system_type: 'project_completion_summary', task_id: TASK, project_id: 'p-1', project_name: 'Exports',
        task_name: STARTED.task_name, text: `Exports › ${STARTED.task_name} · Done`, history_id: 'h-2', place_origin: ORIGIN,
        outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } } };
    const said = [PLACE, 'in its thread', 'tern-walker'].join(SEP);
    const rows = (...items) => items.map((row, index) => ({ chat_id: 1, ts: `2026-11-16T12:0${index}:00Z`, ...row }));
    const orders = {
        'replayed in order': rows(STARTED, done), 'replayed, the completion first': rows(done, STARTED), live: [],
    };
    for (const [name, history] of Object.entries(orders)) {
        const f = fixture(history);
        try {
            if (history.length) await f.replay();
            else for (const row of [STARTED, done]) f.emit('chat', { ...row, content: row.text });
            await settle();
            assert.equal(f.card()?.dataset.portal, '1', name);
            assert.equal(f.line(), said, name);
            f.state({ task_bindings: { [TASK]: { project_id: 'p-1', chat_id: 7 } }, active_chat_activities: [] });
            await settle();
            assert.equal(f.line(), said, `${name}: a census without the work takes nothing away`);
            assert.equal(f.lineNodes().length, 1, name);
        } finally { f.close(); }
    }
});

test('a name another writer gives a portal is met at the next census: the place is never said twice', async () => {
    const f = fixture();
    try {
        // A frame minted the card unnamed, with the fact; the census made it a portal; its start row then names it by
        // the place's own label, writing the title itself.
        f.emit('chat', progress());
        f.state(world());
        await settle();
        assert.equal(f.card().dataset.portal, '1');
        assert.equal(f.line(), [PLACE, 'in its thread', 'tern-walker'].join(SEP));
        f.emit('chat', { ...STARTED, task_name: PLACE, content: `Exports › ${PLACE} · Started` });
        await settle();
        assert.equal(f.title(), PLACE);
        f.state(world({ tool_calls: 4 }));
        await settle();
        assert.equal(f.line(), ['in its thread', 'tern-walker'].join(SEP));
        assert.equal(f.lineNodes().length, 1);
    } finally { f.close(); }
});

test('a nested child\'s origin is its parent\'s: it shows no line and no rows of its own', () => {
    const record = { isSubagent: true };
    assert.equal(noteOrigin(record, { place_origin: ORIGIN }), false);
    assert.equal(record.placeOrigin, undefined);
    assert.equal(record.originRows, undefined);
    const f = fixture();
    try {
        f.emit('chat', progress({ suggested_name: 'Root work' }));
        f.emit('chat', { task_id: 'child-1', parent_task_id: TASK, root_task_id: TASK, delegation_role: 'subagent', subagent_role: 'researcher',
            subagent_event: 'started', subagent_task_id: 'child-1', role: 'assistant', is_progress: true, text: 'started', content: 'started',
            initiator: 'consciousness', place_origin: ORIGIN });
        const child = f.card('child-1');
        assert.ok(child, 'the child card is drawn');
        assert.equal(f.lineNodes('child-1').length, 0);
        assert.doesNotMatch(child.querySelector('[data-live-facts]')?.innerHTML || '', /<dt>Place|What called it/);
        assert.equal(f.lineNodes().length, 1, 'the root keeps its own, and the child adds none inside it');
        assert.equal(f.line(), [PLACE, 'in its thread', 'tern-walker'].join(SEP));
    } finally { f.close(); }
});


test('isCardConvertible follows the server and, until the server has said, offers an ordinary Main card; leavesMain names only work no conversation started, that told nobody anything and ended clean', async () => {
    const { isCardConvertible, leavesMain, noteOrigin } = await import('../modules/task_origin.js');
    const { syncReviewGateItem } = await import('../modules/review_gate_card.js');
    const { syncHistoryRetentionItem } = await import('../modules/history_retention.js');
    const { cardMetaKeys, syncCandidateRemainderItem } = await import('../modules/chat_activity.js');
    const { historicalTerminalFacts, selectCardAttempt } = await import('../modules/settled_card.js');
    const { summarizeChatLiveEvent, taskTerminalSummary } = await import('../modules/log_events.js');

    const makeRec = (overrides = {}) => {
        const phase = { classes: new Set(['chat-live-phase', 'done']), contains(c) { return this.classes.has(c); } };
        return {
            groupId: 'task-bg-1',
            isSubagent: false,
            finished: true,
            items: [],
            phaseEl: { classList: phase },
            root: { dataset: { finished: '1' }, querySelector: () => null },
            ...overrides,
        };
    };

    // Pure predicate: no mutation inside isCardConvertible; the server's boolean decides as soon as there is one.
    const coinedCard = makeRec({ convertibleToProject: false });
    assert.equal(isCardConvertible(coinedCard, { convertible_to_project: true }), true);
    assert.equal(coinedCard.convertibleToProject, false, 'isCardConvertible is a pure predicate');
    noteOrigin(coinedCard, { convertible_to_project: true });
    assert.equal(coinedCard.convertibleToProject, true);
    assert.equal(isCardConvertible(coinedCard, null), true);
    // A non-terminal progress frame carrying stale false must NOT clobber promoted true.
    const realProgress = summarizeChatLiveEvent({
        type: 'send_message', is_progress: true, task_id: 'task-bg-1',
        content: '💬 working', convertible_to_project: false,
    });
    assert.equal(realProgress.phase, 'working');
    assert.equal(realProgress.terminal, false);
    noteOrigin(coinedCard, realProgress);
    assert.equal(coinedCard.convertibleToProject, true);
    // Authoritative terminal false clears promoted true (e.g. after conversion).
    noteOrigin(coinedCard, { convertible_to_project: false, outcome_final: true });
    assert.equal(coinedCard.convertibleToProject, false);
    // Server boolean wins when no work snapshot overrides it.
    assert.equal(isCardConvertible(makeRec({ convertibleToProject: true, placeOrigin: { placeId: 'p' } })), true);
    assert.equal(isCardConvertible(makeRec({ convertibleToProject: false })), false);
    // Pre-census fallback: ordinary live Main owner cards offer conversion from frame 1, while live
    // Presence/consciousness/schedule frames (carrying origin via _emit_live_log) and legacy quiet cards stay false.
    assert.equal(isCardConvertible(makeRec()), true);
    assert.equal(isCardConvertible(makeRec({ placeOrigin: { placeId: 'p' } })), false);
    assert.equal(isCardConvertible(makeRec({ initiator: 'consciousness' })), false);
    assert.equal(isCardConvertible(makeRec({ scheduleName: 'Daily' })), false);
    assert.equal(isCardConvertible(makeRec({ historicalTerminal: { quiet_effective: true } })), false);
    // Live tool_call_started frame carrying place_origin / initiator / schedule_name populates record immediately.
    const livePresenceTool = summarizeChatLiveEvent({
        type: 'tool_call_started', task_id: 'presence-1', tool: 'read_file',
        place_origin: { place_id: 'tg:grp', place_label: 'Group', provider: 'Telegram', wakes: ['reply'], actor: { label: 'Alice' } },
    });
    const { prior: domPrior } = installDom();
    try {
        const livePresenceRec = makeRec({ finished: false });
        noteOrigin(livePresenceRec, livePresenceTool, livePresenceTool.placeOrigin);
        assert.equal(isCardConvertible(livePresenceRec), false);
    } finally { restoreDom(domPrior); }

    // Wire preservation in CARD_META_KEYS and ENDING_WORDS (including initiator).
    const meta = cardMetaKeys({ convertible_to_project: false, main_message_sent: true, schedule_report_only: true, schedule_name: 'Nightly' });
    assert.equal(meta.convertible_to_project, false);
    assert.equal(meta.main_message_sent, true);
    assert.equal(meta.schedule_report_only, true);
    assert.equal(meta.schedule_name, 'Nightly');
    const histFacts = historicalTerminalFacts({
        task_attempt: 1,
        initiator: 'consciousness',
        convertible_to_project: false,
        main_message_sent: true,
        schedule_report_only: true,
        historical_terminal: { task_attempt: 1, phase: 'done', quiet_effective: true },
    });
    assert.equal(histFacts.initiator, 'consciousness');
    assert.equal(histFacts.convertible_to_project, false);
    assert.equal(histFacts.main_message_sent, true);
    assert.equal(histFacts.schedule_report_only, true);

    // Ouroboros's own wake, a turn a place called and a schedule's run that ended clean without telling anyone anything
    // keep no card in Main, a legacy row that states the silence only in its ending included.
    const quiet = { quietEffective: true };
    for (const gone of [
        makeRec({ ...quiet, placeOrigin: { placeId: 'tg:1' } }),
        makeRec({ ...quiet, initiator: 'consciousness' }),
        makeRec({ ...quiet, scheduleName: 'Morning check' }),
        makeRec({ ...quiet, scheduleReportOnly: true }),
        makeRec({ initiator: 'consciousness', historicalTerminal: { quiet_effective: true } }),
    ]) assert.equal(leavesMain(gone), true);
    // One of them that spoke stays, and so does silent work that names none of these starts (a program's letter), work
    // still running, any helper's card, a portal and an earlier attempt's shell.
    for (const kept of [
        makeRec({ quietEffective: false, placeOrigin: { placeId: 'tg:1' } }),
        makeRec({ quietEffective: false, initiator: 'consciousness', mainMessageSent: true }),
        makeRec({ scheduleName: 'Morning check' }),
        makeRec({ ...quiet }),
        makeRec({ ...quiet, convertibleToProject: false }),
        makeRec({ historicalTerminal: { quiet_effective: true } }),
        makeRec({ ...quiet, initiator: 'consciousness', finished: false, root: { dataset: { finished: '0' }, querySelector: () => null } }),
        makeRec({ ...quiet, initiator: 'consciousness', isSubagent: true }),
        makeRec({ ...quiet, initiator: 'consciousness', root: { dataset: { finished: '1', portal: '1' }, querySelector: () => null } }),
        makeRec({ ...quiet, initiator: 'consciousness', root: { hidden: true, dataset: { finished: '1' }, querySelector: () => null } }),
        null,
    ]) assert.equal(leavesMain(kept), false);

    // Silent work of these starts that was cut off reads Stopped, or lost the files beside its answer: the card stays in
    // Main with its cause, whatever the word's colour.
    for (const [code, axes, word] of [
        ['provider_unavailable', { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed', reason_code: 'provider_unavailable' } }, 'cancelled'],
        ['presence_attempt_lost', { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed', reason_code: 'presence_attempt_lost' } }, 'cancelled'],
        ['final_message', { lifecycle: { status: 'completed' }, execution: { status: 'ok' }, artifacts: { status: 'missing' } }, 'warn'],
    ]) {
        const sum = taskTerminalSummary({ task_id: 'own-wake', status: axes.lifecycle.status, reason_code: code, quiet_effective: true, outcome_axes: axes });
        assert.equal(sum.phase, word, code);
        assert.ok(sum.body, `${code}: its cause`);
        const classes = new Set(['chat-live-phase', sum.phase]);
        const cut = makeRec({ initiator: 'consciousness', phaseEl: { classList: { contains: (name) => classes.has(name) } } });
        noteOrigin(cut, sum);
        assert.equal(cut.quietEffective, true);
        assert.equal(leavesMain(cut), false, `${code} keeps its card`);
    }

    // A detail-only warning (receipt_absent, verification_red_unreconciled, children_undecided) and
    // previous_revision_accepted stay in Details: they take no card's line (owner 24.12, A) and hold no silent one.
    for (const warning of ['receipt_absent', 'verification_red_unreconciled', 'children_undecided']) {
        const sum = taskTerminalSummary({
            task_id: 'presence-detail', status: 'completed', outcome_phase: 'done', outcome_final: true,
            outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' }, objective: { status: 'solved', warnings: [warning] } },
        });
        assert.equal(sum.activityPreview, undefined, `${warning} leaves the line to the work's own words`);
        assert.ok(sum.body, `${warning} is said in Details`);
        assert.equal(sum.materialCause, false, `detail-only ${warning} holds no card`);
        const bg = makeRec({ ...quiet, placeOrigin: { placeId: 'tg:1' }, causeHeld: true });
        assert.equal(leavesMain(bg), false, 'a held cause of unknown weight keeps the card');
        noteOrigin(bg, sum);
        assert.equal(leavesMain(bg), true, `${warning} on a green Done`);
    }
    const prevRevSum = taskTerminalSummary({
        task_id: 'presence-prev-rev', status: 'completed', outcome_phase: 'done', outcome_final: true,
        outcome_axes: {
            lifecycle: { status: 'completed' }, execution: { status: 'ok' }, objective: { status: 'solved' },
            review: { acceptance_decision: { status: 'accepted', reason: 'previous_revision_accepted' } },
        },
    });
    assert.equal(prevRevSum.materialCause, false);
    assert.equal(prevRevSum.activityPreview, undefined);
    assert.match(prevRevSum.body, /approved an earlier version/);

    // Real material caveats (open_obligations, artifacts_unavailable, partial_result, plan_review_awaiting) keep it.
    for (const evt of [
        { outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' }, objective: { status: 'solved' }, review: { acceptance_decision: { status: 'accepted', open_obligations: ['fix test'] } } } },
        { outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' }, objective: { status: 'solved' }, artifacts: { status: 'missing' } } },
        { outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' }, objective: { status: 'best_effort' } } },
        { outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok', plan_review: 'awaiting' }, objective: { status: 'solved' } } },
    ]) {
        const sum = taskTerminalSummary({ task_id: 'presence-mat', status: 'completed', outcome_phase: 'done', outcome_final: true, ...evt });
        assert.equal(sum.materialCause, true);
        assert.equal(sum.activityPreview, sum.body, 'a real limitation takes the line');
        const held = makeRec({ ...quiet, placeOrigin: { placeId: 'tg:1' }, causeHeld: true });
        noteOrigin(held, sum);
        assert.equal(leavesMain(held), false);
    }

    // Attempt reset clears mainMessageSent & materialCauseHeld; explicit quietEffective=false overrides stale historicalTerminal.
    const retried = makeRec({ cardAttempt: 0, initiator: 'consciousness', mainMessageSent: true, materialCauseHeld: true,
        historicalTerminal: { quiet_effective: true } });
    selectCardAttempt(retried, 1);
    assert.equal(retried.mainMessageSent, false);
    assert.equal(retried.materialCauseHeld, undefined);
    assert.equal(retried.quietEffective, false);
    assert.equal(leavesMain(retried), false, 'explicit quietEffective=false beats stale historical quiet_effective');

    // The real writers of a late fact keep or bring back the card; the fact gone, it leaves again.
    const silent = { ...quiet, placeOrigin: { placeId: 'tg:1' } };
    const reviewWarn = makeRec(silent);
    assert.equal(leavesMain(reviewWarn), true);
    assert.equal(syncReviewGateItem(reviewWarn, {
        review_overrides: { count: 1, latest: { at: '2026-12-06T10:00:00Z', reason: 'fail', text: 'Missing test' } },
    }), true);
    assert.equal(leavesMain(reviewWarn), false);

    const storageWarn = makeRec(silent);
    assert.equal(syncHistoryRetentionItem(storageWarn, {
        history_retention: { status: 'problem', problem_reasons: [{ reason: 'disk full', count: 1 }] },
    }), true);
    assert.equal(leavesMain(storageWarn), false);

    const remainderWarn = makeRec(silent);
    assert.equal(syncCandidateRemainderItem(remainderWarn, {
        outcome_axes: { execution: { mutation_attribution: { uncommitted_remainder: { state: 'known', count: 2, paths: ['a.py', 'b.py'] } } } },
    }), true);
    assert.equal(leavesMain(remainderWarn), false);

    const phased = (...names) => ({ classList: { contains: (name) => names.includes(name) } });
    const asking = (part) => ({ dataset: { finished: '1' }, querySelector: (selector) => (selector.includes(part) ? {} : null) });
    for (const [why, fact] of Object.entries({
        'a helper still runs': { root: asking('.subagent[data-finished="0"]') },
        'a fallback model answered': { root: asking('.model-fallback') },
        'its receipt is not proven': { root: { dataset: { finished: '1', receipt: 'origin_unproven' }, querySelector: () => null } },
        'its outcome is unconfirmed': { historicalUnconfirmed: true },
        'its result cannot be read': { historicalUnavailable: true },
        'it ended with warnings': { phaseEl: phased('done', 'warn') },
        'it failed': { phaseEl: phased('error') },
        'it was stopped': { phaseEl: phased('cancelled') },
        'the owner can stop what it left running': { cancelRunBtn: {} },
        'the owner can resume it': { resumeRunBtn: {} },
        'the owner can close it': { closeRunBtn: {} },
        'the owner can turn it into a Project': { convertibleToProject: true },
        'it holds an earlier attempt': { episodeHistoryEl: { children: [{}] } },
        'a reviewer still works on it': { reviewController: { groups: new Map([['g', { activeCount: 1 }]]) } },
    })) assert.equal(leavesMain(makeRec({ ...silent, ...fact })), false, why);
    assert.equal(leavesMain(makeRec({ ...silent, episodeHistoryEl: { children: [] },
        reviewController: { groups: new Map([['g', { activeCount: 0 }]]) } })), true, 'no earlier attempt, a review that closed');

    // A legacy sparse replay with only completion_notice.review_gate (no structured review_overrides) keeps the card too.
    const legacyOverride = makeRec({ initiator: 'consciousness', quietEffective: true });
    assert.equal(syncReviewGateItem(legacyOverride, { completion_notice: { review_gate: 'Review: FAIL or no verdict 1× (latest: critical findings)' } }), true);
    assert.equal(legacyOverride.reviewGateLine, 'Review: FAIL or no verdict 1× (latest: critical findings)');
    assert.equal(leavesMain(legacyOverride), false);
});

/** Main's feed and its reading owner, just enough for the cards that leave it: a row is in the feed or not, in sight or
 *  not, and a rest or a frame comes when the test says so. */
function quietRoom(t, { isMain = true } = {}) {
    const doc = { activeElement: null, getSelection: () => doc.selection || null }, rows = new Set(), rests = new Set(), frames = [], kept = [];
    const prior = globalThis.requestAnimationFrame;
    globalThis.requestAnimationFrame = (run) => frames.push(run);
    t.after(() => { globalThis.requestAnimationFrame = prior; });
    const feed = { attributes: new Set(), hasAttribute: (name) => feed.attributes.has(name),
        setAttribute: (name) => feed.attributes.add(name), focus: () => { doc.activeElement = feed; } };
    const place = (record) => {
        cards.settle(record);
        if (cards.stands(record) || record.modelWaiting) rows.add(record.root); else rows.delete(record.root);
    };
    const reading = { whenResting: (task) => rests.add(task), unseen: (root) => !root.inSight,
        mutate: (write, { excludeAnchorNode }) => { kept.push(excludeAnchorNode); write(); } };
    const cards = createQuietCards({ isMain, feed, reading, place });
    return {
        doc, feed, kept, place, cards, stands: (record) => rows.has(record.root),
        paint() { for (const run of frames.splice(0)) run(); },
        rest() { for (const task of [...rests]) { rests.delete(task); if (task() === false) rests.add(task); } },
        get waits() { return rests.size; },
        card(facts = {}) {
            const phase = new Set(['working']);
            const root = { dataset: { finished: '0' }, ownerDocument: doc, inSight: true, querySelector: () => null,
                contains: (node) => node === root || node?.inside === root,
                get isConnected() { return rows.has(root); }, get parentNode() { return rows.has(root) ? feed : null; } };
            const record = { groupId: 'wake', items: [], root, phaseEl: { classList: phase }, initiator: 'consciousness', ...facts };
            phase.contains = (name) => phase.has(name);
            return Object.assign(record, { end() {
                Object.assign(record, { finished: true, quietEffective: true });
                phase.clear(); phase.add('done'); root.dataset.finished = '1';
                place(record);
                return record;
            } });
        },
    };
}

test('a silent card a reader saw end stands until it is out of sight at rest; a late fact brings it back by itself', (t) => {
    const room = quietRoom(t), wake = room.card();
    room.place(wake);
    room.paint();
    wake.end();
    assert.equal(room.stands(wake), true, 'nothing leaves before the reader\'s eyes');
    room.rest();
    assert.equal(room.stands(wake), true, 'nor at a rest while any of it shows');
    wake.root.inSight = false;
    assert.equal(room.stands(wake), true, 'nor while the feed moves');
    room.rest();
    assert.equal(room.stands(wake), false);
    assert.deepEqual(room.kept, [wake.root], 'the line read is kept, whatever row the card was');
    assert.equal(room.waits, 0, 'nothing waits for a rest any more');
    room.place(wake);
    room.paint();
    room.place(wake);
    assert.equal(room.stands(wake), false, 'the next read of the same page leaves it out');
    wake.historyRetentionProblem = 'disk full';
    room.place(wake);
    assert.equal(room.stands(wake), true, 'a warning that came later is seen');
    room.paint();
    room.rest();
    assert.equal(room.stands(wake), true);
});

test('a silent card nobody has seen never stands: a page of history, or a start and an end within one frame', (t) => {
    const room = quietRoom(t), wake = room.card();
    room.place(wake);
    wake.end();
    assert.equal(room.stands(wake), false);
    const shown = quietRoom(t, { isMain: false }), other = shown.card();
    shown.place(other);
    other.end();
    shown.rest();
    shown.cards.back();
    assert.equal(shown.stands(other), true, 'a Project or a place keeps every card');
});

test('a card that holds an earlier attempt waits for no rest: nothing takes it out and puts it back', (t) => {
    const room = quietRoom(t), next = room.card({ episodeHistoryEl: { children: [{}] } });
    room.place(next);
    room.paint();
    next.end();
    next.root.inSight = false;
    assert.equal(room.waits, 0);
    room.cards.back();
    assert.deepEqual([room.stands(next), room.kept], [true, []]);
});

test('a menu or a selection keeps a silent card, its focus too; a focus left on it or in it goes to the feed with it gone', (t) => {
    const room = quietRoom(t), wake = room.card(), inside = { inside: wake.root };
    room.place(wake);
    room.paint();
    wake.end();
    wake.root.inSight = false;
    for (const [hold, release] of [
        [() => { wake.root.dataset.rowMenuOpen = '1'; }, () => { delete wake.root.dataset.rowMenuOpen; }],
        [() => { room.doc.selection = { isCollapsed: false, rangeCount: 1, anchorNode: { inside: wake.root }, focusNode: { inside: wake.root },
            containsNode: (node) => node === wake.root, getRangeAt: () => ({ intersectsNode: (node) => node === wake.root }) }; },
        () => { room.doc.selection = null; }],
        [() => { wake.modelWaiting = true; }, () => { delete wake.modelWaiting; }],  // its room keeps it for a wait of its own
    ]) {
        room.cards.show(wake);
        room.doc.activeElement = inside;
        hold();
        room.rest();
        assert.deepEqual([room.stands(wake), room.doc.activeElement], [true, inside]);
        release();
    }
    for (const focused of [wake.root, inside]) {
        room.cards.show(wake);
        room.doc.activeElement = focused;
        room.rest();
        assert.equal(room.stands(wake), false);
        assert.equal(room.doc.activeElement, room.feed, 'the keyboard goes on from there, not from a page without focus');
    }
});

test('someone who comes to a silent card finds it, and it leaves again the same way', (t) => {
    const room = quietRoom(t), wake = room.card();
    wake.end();
    assert.equal(room.stands(wake), false);
    room.cards.show(wake);
    assert.equal(room.stands(wake), true);
    room.paint();
    room.rest();
    assert.equal(room.stands(wake), true, 'he reads it');
    wake.root.inSight = false;
    room.rest();
    assert.equal(room.stands(wake), false);
    const answered = room.card({ quietEffective: false });
    room.cards.show(answered);
    assert.equal(room.waits, 0, 'any other card is nobody\'s to stand up');
});

test('back in Main none of them waits, in sight or not, but the one he holds', (t) => {
    const room = quietRoom(t), read = room.card(), held = room.card(), running = room.card();
    for (const record of [read, held, running]) room.place(record);
    room.paint();
    for (const record of [read, held]) record.end();
    held.root.dataset.rowMenuOpen = '1';
    room.cards.back();
    assert.deepEqual([read, held, running].map(room.stands), [false, true, true]);
});
