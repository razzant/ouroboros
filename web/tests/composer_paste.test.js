import test from 'node:test';
import assert from 'node:assert/strict';
import { bindImagePaste } from '../modules/composer_paste.js';

test('empty native Linux paste consumes only the local PNG and releases the temporary target', async t => {
    const input = new EventTarget(), files = [], busy = [];
    const target = { style: {}, focus() { document.activeElement = this; }, remove() { this.removed = true; },
        querySelector: () => ({ src: 'blob:https://example.org/png' }) };
    input.focus = () => { document.activeElement = input; };
    const doc = { activeElement: input, createElement: () => target, body: { append() {} } };
    for (const [key, value] of Object.entries({ document: doc, window: { pywebview: {} }, navigator: { platform: 'Linux' }, location: { origin: 'https://example.org' } })) {
        const prior = Object.getOwnPropertyDescriptor(globalThis, key);
        Object.defineProperty(globalThis, key, { configurable: true, value });
        t.after(() => prior ? Object.defineProperty(globalThis, key, prior) : delete globalThis[key]);
    }
    const read = t.mock.method(globalThis, 'fetch', async () => new Response(new Blob(['png'], { type: 'image/png' })));
    let paste;
    input.addEventListener = (_, fn) => { paste = fn; };
    const release = bindImagePaste(input, batch => files.push(...batch), active => busy.push(active), assert.fail);
    const event = { isTrusted: true, clipboardData: { items: [], types: [] } };
    paste({ ...event, isTrusted: false });
    paste({ ...event, clipboardData: { items: [], types: ['text/plain'] } });
    assert.deepEqual(busy, []);
    paste(event);
    assert.equal(doc.activeElement, target);
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(doc.activeElement, input);
    assert.equal(target.removed, true);
    assert.deepEqual(busy, [true, false]);
    assert.deepEqual(files.map(f => f.type), ['image/png']);
    paste(event);
    release();
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(read.mock.callCount(), 1);
});
