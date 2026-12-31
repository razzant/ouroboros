import './fixtures/call_modules.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import { applyPayload } from '../modules/i18n.js';
const { createCallCards } = await import('../../skills/live_conversation/ui/call_card.js');
const { CallSession } = await import('../../skills/live_conversation/ui/call.js');
class FakeNode {
    constructor(tag, doc) {
        Object.assign(this, { tagName: tag.toUpperCase(), ownerDocument: doc, children: [], parentNode: null,
            dataset: {}, className: '', ownText: '', attributes: {}, listeners: {}, offsetTop: 0, offsetHeight: 0 });
    }
    get classList() {
        const names = () => this.className.split(/\s+/).filter(Boolean);
        return {
            contains: name => names().includes(name),
            add: name => { if (!names().includes(name)) this.className = [...names(), name].join(' '); },
            remove: name => { this.className = names().filter(other => other !== name).join(' '); },
        };
    }
    get textContent() { return this.ownText + this.children.map(child => child.textContent).join(''); }
    set textContent(value) { this.children = []; this.ownText = String(value); }
    get isConnected() { let node = this; while (node.parentNode) node = node.parentNode; return node === this.ownerDocument.feed; }
    get lastChild() { return this.children.at(-1) || null; }
    get previousElementSibling() { const kids = this.parentNode?.children || []; return kids[kids.indexOf(this) - 1] || null; }
    append(...nodes) { for (const node of nodes) { node.remove(); node.parentNode = this; this.children.push(node); } }
    replaceChildren(...nodes) { for (const child of [...this.children]) child.remove(); this.append(...nodes); }
    insertBefore(node, before) { node.remove(); node.parentNode = this; this.children.splice(this.children.indexOf(before), 0, node); }
    remove() { if (!this.parentNode) return; this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1); this.parentNode = null; }
    querySelector(selector) {
        const name = selector.replace(/^\./, '');
        for (const child of this.children) {
            if (selector.startsWith('.') ? child.classList.contains(name) : child.tagName === name.toUpperCase()) return child;
            const deeper = child.querySelector(selector);
            if (deeper) return deeper;
        }
        return null;
    }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    addEventListener(type, fn) { this.listeners[type] = fn; }
    click() { this.listeners.click?.(); }
}

function feedFixture({ live = () => 'c1' } = {}) {
    const doc = { createElement: tag => new FakeNode(tag, doc), defaultView: new EventTarget() };
    const feed = new FakeNode('div', doc);
    doc.feed = feed;
    Object.assign(feed, { scrollTop: 0, scrollHeight: 1000, clientHeight: 400 });
    const listeners = {};
    const ws = { on(type, fn) { (listeners[type] ||= new Set()).add(fn); return () => listeners[type].delete(fn); },
        emit(type, data) { for (const fn of listeners[type] || []) fn(data); }, listeners };
    let liveCall = live;
    const cards = createCallCards({ feed, ws, doc, live: () => liveCall() });
    const card = () => feed.children.find(node => node.className === 'call-card');
    const lines = () => card()?.querySelector('.call-card-lines').children.map(node => [node.className, node.textContent]) || [];
    // A room row as the chat mounts it: a bubble with its identity stamped.
    const row = (role, text, data = {}, ts = 0) => {
        const node = new FakeNode('div', doc);
        node.className = `chat-bubble ${role}`;
        const sender = new FakeNode('div', doc);
        sender.className = 'sender';
        sender.textContent = role === 'user' ? 'voice' : 'Ouroboros';
        const message = new FakeNode('div', doc);
        message.className = 'message';
        message.textContent = text;
        node.append(sender, message);
        Object.assign(node.dataset, data, ts ? { ts: String(ts) } : {});
        feed.append(node);
        return node;
    };
    return { doc, feed, ws, cards, card, lines, row, setLive: fn => { liveCall = fn; } };
}


test('R15: stopping capture preserves queued video accounting until the socket drains', () => {
    const session = new CallSession({ env: { clearInterval() {} } });
    session.state = 'live';
    session.socket = { readyState: 1, bufferedAmount: 300 * 1024, send() {} };
    session.vision.kind = 'screen';
    session.vision.pendingBytes = 300 * 1024;
    const failures = [];
    session.fail = code => failures.push(code);
    const frame = { type: 'capture', generation: session.captureGeneration, rate: 24000, pcm: new Int16Array(480) };
    session.onAudio(frame);
    assert.deepEqual(failures, [], 'an in-flight screenshot is not stalled audio');
    session.vision.stop();
    session.onAudio(frame);
    assert.deepEqual(failures, [], 'stopping capture does not remove bytes already queued in the same socket');
});

test('R15: meeting speech is a transcript, not a call nobody joined', () => {
    const { cards, card, row, doc } = feedFixture({ live: () => '' });
    row('system', 'The owner opened this call. Engine: Grok; no screen vision.',
        { clientMessageId: 'call:c1:open', taskId: 't1', systemType: 'call_open', rowAddress: 'row:1@t#1' });
    row('system', 'Heard in the call: The first participant speaks.', { taskId: 't1', systemType: 'call_heard' });
    row('system', 'Heard in the call: The second participant speaks.', { taskId: 't1', systemType: 'call_heard' });
    const ending = row('system', 'Call ended: no credits. Its transcript is in this room.', { taskId: 't1' });
    const quote = new FakeNode('div', doc);
    quote.className = 'chat-quote'; quote.dataset.address = 'row:1@t#1'; ending.append(quote);
    cards.scan();
    const title = card().querySelector('.call-card-title').textContent;
    assert.notEqual(card().dataset.callCard, 'silent', title);
    card().querySelector('.call-card-head').click();
    assert.equal(card().dataset.callOpen, '1');
    assert.match(card().querySelector('.call-card-lines').textContent, /second participant/);
    cards.destroy();
});

test('a mounted call says the repainted notice and keeps its line nodes across a language change', async (t) => {
    const { cards, card, row, doc } = feedFixture({ live: () => '' });
    t.after(() => { cards.destroy(); applyPayload({ language: 'en' }); });
    const notice = row('system', 'Call ended. Try again.', { taskId: 't1', noticePhrase: 'Call ended.' });
    row('system', 'Engine: Grok.', { clientMessageId: 'call:c1:open', taskId: 't1', systemType: 'call_open' });
    cards.scan();
    const line = card().querySelector('.call-line-text');
    const title = card().querySelector('.call-card-title');
    const step = card().querySelector('.call-card-step');
    assert.equal(title.textContent, 'Call ended.');
    assert.equal(step.textContent, 'Try again.');

    applyPayload({ language: 'ru', entries: { Call: { text: 'Звонок' } } });
    doc.defaultView.dispatchEvent(new Event('ouro:language-changed'));
    // A later listener on the same event has now updated the row's text. The phrase need not change.
    notice.querySelector('.message').textContent = 'Call ended. Повтори попытку.';
    await Promise.resolve();
    assert.equal(card().querySelector('.call-line-text'), line);
    assert.equal(line.textContent, 'Call ended. Повтори попытку.');
    assert.equal(title.textContent, 'Call ended.');
    assert.equal(step.textContent, 'Повтори попытку.');

    const owner = row('user', 'Call ended is part of my own words.', { taskId: 't1', clientMessageId: 'call:c1:i1' });
    cards.scan();
    assert.equal(title.textContent, 'Звонок');
    const spoken = card().querySelector('.owner').querySelector('.call-line-text');
    applyPayload({ language: 'en' });
    doc.defaultView.dispatchEvent(new Event('ouro:language-changed'));
    notice.querySelector('.message').textContent = 'Call ended. Try again.';
    await Promise.resolve();
    assert.equal(card().querySelector('.owner').querySelector('.call-line-text'), spoken);
    assert.equal(spoken.textContent, owner.querySelector('.message').textContent);
    assert.equal(title.textContent, 'Call');
});

test('admitting a call reveals the card its task already adopted, without scanning the room again', (t) => {
    const { cards, card, row, doc, setLive } = feedFixture({ live: () => '' });
    t.after(() => cards.destroy());
    // The opening already names its task: the card is held under the task, not under its pending address.
    row('system', 'The owner has just opened this call and can hear you now. Engine: Grok; no screen vision.',
        { clientMessageId: 'call:c1:open', taskId: 't1', systemType: 'call_open', rowAddress: 'row:1@t#1' });
    cards.scan();
    assert.equal(card().hidden, true);
    // A row that reached the room after the scan stays where it is: admitting adds no fold.
    const later = row('system', 'Heard in the call: Hello.', { taskId: 't1', systemType: 'call_heard' });
    setLive(() => 'c1');
    cards.admit('some-other-id');
    assert.equal(card().hidden, true);
    cards.admit('c1');
    assert.equal(card().hidden, false);
    assert.equal(card().dataset.callCard, 'live');
    assert.equal(later.classList.contains('call-folded'), false, 'no rescan');
    assert.equal(doc.feed.children.filter(node => node.className === 'call-card').length, 1);
    cards.admit('c1');  // a second window joining the same call, or a repeat, adds no card
    assert.equal(doc.feed.children.filter(node => node.className === 'call-card').length, 1);
});

test('the engine line of an admitted opening updates in place before any caption, without translating names', async (t) => {
    const { cards, card, row, doc, setLive } = feedFixture({ live: () => '' });
    t.after(() => { cards.destroy(); applyPayload({ language: 'en' }); });
    const engine = 'Example engine', model = 'The model {engine} $&';
    const template = '{engine}, {model}; no screen vision';
    const label = `${engine}, ${model}; no screen vision`;
    const sentence = `The owner has just opened this call and can hear you now. Engine: ${label}.`;
    const identity = { clientMessageId: 'call:c1:open', rowAddress: 'row:1@t#1' };
    const opening = row('system', sentence, { ...identity, systemType: 'call_open',
        callEngine: JSON.stringify({ engine, model, vision: false }) });
    cards.scan();
    const engineLine = card().querySelector('.call-card-engine');
    assert.equal(card().hidden, true);
    assert.equal(engineLine.textContent, label);
    setLive(() => 'c1');
    cards.admit('some-other-id');
    assert.equal(card().hidden, true);
    cards.admit('c1');
    assert.equal(card().hidden, false);
    assert.equal(card().dataset.callCard, 'live');
    assert.equal(card().querySelector('.call-card-lines').children.length, 0);

    applyPayload({ language: 'ru', entries: { [template]: { text: '{engine}, {model}; без экрана' } } });
    doc.defaultView.dispatchEvent(new Event('ouro:language-changed'));
    await Promise.resolve();
    assert.equal(card().querySelector('.call-card-engine'), engineLine);
    assert.equal(engineLine.textContent, `${engine}, ${model}; без экрана`);
    assert.equal(opening.querySelector('.message').textContent, sentence);
    assert.deepEqual([opening.dataset.clientMessageId, opening.dataset.rowAddress], Object.values(identity));

    applyPayload({ language: 'en' });
    doc.defaultView.dispatchEvent(new Event('ouro:language-changed'));
    await Promise.resolve();
    assert.equal(card().querySelector('.call-card-engine'), engineLine);
    assert.equal(engineLine.textContent, label);
});

test('a call with vision uses the other template; legacy and malformed openings keep their words', async (t) => {
    const { cards, card, row, doc } = feedFixture();
    t.after(() => { cards.destroy(); applyPayload({ language: 'en' }); });
    const base = { clientMessageId: 'call:c1:open', systemType: 'call_open' };
    const sentence = 'The owner opened the call. Engine: Example voice, v2; sees the shared screen.';
    const opening = row('system', sentence, { ...base,
        callEngine: JSON.stringify({ engine: 'Example voice', model: 'v2', vision: true }) });
    cards.scan();
    const engine = card().querySelector('.call-card-engine');
    const english = 'Example voice, v2; sees the shared screen';
    const change = async entries => {
        applyPayload({ language: 'ru', entries });
        doc.defaultView.dispatchEvent(new Event('ouro:language-changed'));
        await Promise.resolve();
    };
    const translation = { '{engine}, {model}; sees the shared screen': { text: '{engine}, {model}; с экраном' } };
    await change({});
    assert.equal(engine.textContent, english);
    await change(translation);
    assert.equal(engine.textContent, 'Example voice, v2; с экраном');
    for (const value of [undefined, '{"engine":"Example voice","model":"","vision":true}',
        '{"engine":"Example voice","model":"v2","vision":"yes"}', 'not json']) {
        if (value === undefined) delete opening.dataset.callEngine;
        else opening.dataset.callEngine = value;
        cards.scan();
        assert.equal(engine.textContent, english);
    }
});
