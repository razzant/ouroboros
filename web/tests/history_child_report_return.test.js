import assert from 'node:assert/strict';
import test from 'node:test';
import { createHistoryReveal } from '../modules/chat_history_reveal.js';
import { owesFullRead } from '../modules/chat_history_replay.js';
import { installDomDouble } from './dom_double.js';

test('Back can fall back to a child card after the page holding its authored report is released', async t => {
    const env = installDomDouble();
    t.after(() => env.restore());
    const drawn = env.el('div', { dataset: { liveLineKey: 'notice', expanded: '1' } });
    const timelineEl = env.el('div', {}, drawn);
    const root = env.el('div', { className: 'chat-live-card subagent', dataset: { taskId: 'child', expanded: '1' } }, timelineEl);
    env.doc.body.append(root);
    const item = { lineKey: 'notice', fullRef: 'child', fullBody: 'Result preview\n\nTrace preview',
        report: { copied: '1:final', result: 'Result preview', resultCut: true, traceCut: true },
        fetchedParts: { trace: 'The complete trace' } };
    const answer = { lineKey: 'answer', finalKey: '1:final' };
    const record = { groupId: 'child', isSubagent: true, root, timelineEl, items: [item, answer] };
    const records = new Map([['child', record]]);
    const reveal = createHistoryReveal({ feed: env.doc.body, records, pager: {}, reading: {}, present: () => true,
        expandLine(current, key) {
            assert.equal(current, record);
            assert.equal(key, item.lineKey);
            // discloseLine's passive reopen doesn't restart a read when fetchedParts already holds the trace.
            return undefined;
        } });
    const place = reveal.departure({ contentTaskId: 'child', lineKey: 'notice', lineExpanded: true, node: drawn });
    assert.equal(place.full, 'The complete trace');
    assert.equal(await reveal.prepareReturn(place, () => true), true, 'the original passage still matches');

    record.items.pop();
    assert.equal(owesFullRead(item, record), true, 'the unpaired notice now owes the full result');
    assert.equal(await reveal.prepareReturn(place, () => true), false, 'Back can land nearby, with no failed read to retry');
    assert.deepEqual(item.fetchedParts, { trace: 'The complete trace' });
});
