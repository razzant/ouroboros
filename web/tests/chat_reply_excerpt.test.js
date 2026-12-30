// Where a quoted passage stands in the message it was taken from (chat_reply_excerpt.js). The page's own selection knows its
// place; a chat reports the words alone (`start_utf16: null`), and they stand where the message holds them, if it holds them
// once. Fictional words; real selections and the painted landing are in the browser lane.
import assert from 'node:assert/strict';
import test from 'node:test';
import { excerptRange, validExcerpt } from '../modules/chat_reply_excerpt.js';
import { normalizeReplyRef } from '../modules/chat_reply_quote.js';
import { installDomDouble } from './dom_double.js';

test('a passage has a place or says it has none; nothing else is a place', () => {
    const passage = (start_utf16, text = 'harbor') => ({ text, start_utf16 });
    for (const place of [0, 7, null]) {
        assert.ok(validExcerpt(passage(place)), String(place));
        assert.deepEqual(normalizeReplyRef({ address: 'row:1@a#1', excerpt: passage(place) }).excerpt, passage(place), 'the quote keeps it');
    }
    for (const place of [undefined, -1, 1.5, true, '7', NaN]) assert.ok(!validExcerpt(passage(place)), String(place));
    assert.ok(!validExcerpt(passage(null, ' ')) && !validExcerpt(passage(null, '\ud800')));
});

test('a passage without a place lands where its words stand once, and nowhere when they stand twice or not at all', (t) => {
    const env = installDomDouble();
    t.after(env.restore);
    const { doc, el } = env, text = 'The harbor is quiet. The boat waits.';
    doc.createRange = () => ({ setStart(_node, at) { this.from = at; }, setEnd(_node, at) { this.to = at; }, intersectsNode: () => false });
    const words = Object.assign(doc.createTextNode(text), { length: text.length });
    const row = el('div', { className: 'chat-bubble assistant', dataset: { rowAddress: 'row:1@2026-12-01T10:00:00Z#abc' } },
        el('div', { className: 'message', dataset: { replyBody: '' } }, words));
    const landed = (passage, start_utf16 = null) => {
        const range = excerptRange(row, { text: passage, start_utf16 });
        return range && [range.from, text.slice(range.from, range.to)];
    };
    assert.deepEqual(landed('quiet. The boat'), [14, 'quiet. The boat']);
    assert.equal(landed('The'), null, 'two places: the message is shown, no words are marked by guess');
    assert.equal(landed('lighthouse'), null);
    assert.deepEqual([landed('The', 21), landed('The', 4)], [[21, 'The'], null], 'a place the page measured decides for itself');
});
