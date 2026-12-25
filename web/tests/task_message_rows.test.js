// Task-authored messages are visible where they land and where they were sent
// (owner 5=A / 7A): the receiving task's timeline names the sender by value,
// the sender's timeline shows the written/refused/unconfirmed outcome with the host's
// reason, and both file under the task family so the Logs task card groups them.
// In Logs the other task's id is a fact of the opened row, never the line (owner
// 27.11.2026: ids leave the collapsed line); the chat's live block keeps naming it.
// A place's event says the place on both surfaces (#4601).
import assert from 'node:assert/strict';
import test from 'node:test';

import { applyPayload, flushMisses, setMissTransport, CODE_PREFIX } from '../modules/i18n.js';
import { categorizeLogEvent, getLogTaskGroupId, isGroupedTaskEvent, summarizeChatLiveEvent, summarizeLogEvent } from '../modules/log_events.js';

test('a task message landing in a task names its sender in that task timeline', () => {
    const evt = { type: 'task_message_injected', task_id: 'receiver-1', source_task_id: 'sender-9', provenance: 'independent_task' };
    const view = summarizeLogEvent(evt);
    assert.equal(view.headline, 'Message from another task');
    assert.ok(!view.headline.includes('sender-9'), 'the line never carries the sender\'s id');
    assert.deepEqual(view.meta, ['from task sender-9', 'provenance independent_task'], 'its opened row names the sender by value');
    assert.equal(getLogTaskGroupId(evt), 'receiver-1');
    assert.equal(isGroupedTaskEvent(evt), true);
    assert.equal(categorizeLogEvent(evt, view), 'tasks');
});

test('a written task-authored message shows in the sender timeline with its target', () => {
    const evt = { type: 'task_message_routed', task_id: 'sender-9', target_task_id: 'receiver-1', status: 'written' };
    const view = summarizeLogEvent(evt);
    assert.equal(view.headline, 'Message sent to another task');
    assert.equal(view.phase, 'info');
    assert.doesNotMatch(view.headline, /receiver-1/, 'the line never carries the target\'s id');
    assert.deepEqual(view.meta, ['to task receiver-1', 'written'], 'its opened row names the target, apart from the sender');
    assert.equal(getLogTaskGroupId(evt), 'sender-9');
});

test('a refused task-authored message carries the host reason and warns', () => {
    const evt = { type: 'task_message_routed', task_id: 'sender-9', target_task_id: 'gone-2', status: 'refused', reason: 'target_finished' };
    const view = summarizeLogEvent(evt);
    assert.equal(view.headline, 'Message to another task refused');
    assert.equal(view.meta[0], 'to task gone-2');
    assert.equal(view.phase, 'warn');
    assert.equal(view.body, 'target_finished');
    assert.equal(categorizeLogEvent(evt, view), 'tasks');
});

test('an unconfirmed task-authored message warns without claiming refusal', () => {
    const evt = { type: 'task_message_routed', task_id: 'sender-9', target_task_id: 'receiver-1',
        status: 'unconfirmed', reason: 'mailbox_write_unconfirmed' };
    const view = summarizeLogEvent(evt);
    assert.equal(view.headline, 'Delivery to another task not confirmed');
    assert.equal(view.phase, 'warn');
    assert.equal(view.body, '');
    assert.deepEqual(view.meta, ['to task receiver-1', 'unconfirmed', 'mailbox_write_unconfirmed']);
    assert.equal(getLogTaskGroupId(evt), 'sender-9');
    assert.equal(categorizeLogEvent(evt, view), 'tasks');
});

test('a recipient read wins in Logs while the uncertain write remains in details', () => {
    const event = { type: 'task_message_routed', task_id: 'sender-9', target_task_id: 'receiver-1',
        status: 'read', mailbox_write_status: 'unconfirmed' };
    const view = summarizeLogEvent(event);
    assert.equal(view.phase, 'info');
    assert.equal(view.headline, 'Message read by another task');
    assert.equal(view.body, '');
    assert.deepEqual(view.meta, ['to task receiver-1', 'read', 'mailbox_write_unconfirmed']);
});


test('a place\'s event in Logs names the task that sent it, never the unknown sentinel: a real sender is kept', () => {
    // A peer's answer to a letter as the supervisor logs it (gateway/peer_letters_api.py: place_event provenance, no
    // sending task; owner_mailbox.deliver_task_message: the "unknown" sentinel; supervisor/telemetry_events.py: the row).
    const reply = { type: 'task_message_injected', task_id: 'asking-task', source_task_id: 'unknown', provenance: 'place_event',
        relayed_from_task_id: '', text_preview: 'A peer reply' };
    const place = summarizeLogEvent(reply);
    assert.deepEqual([place.headline, place.meta], ['Message received from a place', ['provenance place_event']]);
    // An ordinary place arrival: place_intake.py writes the same provenance with the task that took the arrival and hands
    // it on as its source; the opened row keeps that task by value beside the place's words.
    const arrival = summarizeLogEvent({ ...reply, source_task_id: 'arrival-task-17', text_preview: 'A place arrival' });
    assert.deepEqual([arrival.headline, arrival.meta], ['Message received from a place', ['from task arrival-task-17', 'provenance place_event']]);
    // Any other provenance with the sentinel: "another task", and no fact that reads the sentinel as an id.
    const unnamed = summarizeLogEvent({ ...reply, provenance: 'ancestor_task' });
    assert.deepEqual([unnamed.headline, unnamed.meta], ['Message from another task', ['provenance ancestor_task']]);
    // A task that sent it is named by value in the opened row, and the chat's live block reads as before.
    const peer = { ...reply, source_task_id: 'sender-9', provenance: 'peer_task' };
    assert.deepEqual([summarizeLogEvent(peer).headline, summarizeLogEvent(peer).meta],
        ['Message from another task', ['from task sender-9', 'provenance peer_task']]);
    assert.equal(summarizeChatLiveEvent(peer).headline, 'Message from task sender-9');
});

test('the live block says a place\'s event came from a place and never reads the sentinel as a task', () => {
    const reply = { type: 'task_message_injected', task_id: 'asking-task', source_task_id: 'unknown', provenance: 'place_event',
        text_preview: 'A peer reply', ts: '2026-11-30T12:00:00Z' };
    const arrival = { ...reply, source_task_id: 'arrival-task-17', text_preview: 'A place arrival' };
    const unnamed = { ...reply, provenance: 'ancestor_task' };
    const [peer, handed, other] = [reply, arrival, unnamed].map(summarizeChatLiveEvent);
    assert.deepEqual([peer.headline, peer.visible, peer.body], ['Message received from a place', true, 'A peer reply']);
    assert.equal(handed.headline, 'Message received from a place', 'the task that handed the arrival on is not its sender');
    assert.equal(other.headline, 'Message from another task', 'one whole sentence, never «task unknown» or «task another task»');
    assert.equal(summarizeChatLiveEvent({ ...unnamed, source_task_id: '' }).headline, 'Message from another task');
    // Two deliveries at one instant stay two rows: the key is the raw sender, never the shared words.
    assert.notEqual(peer.dedupeKey, handed.dedupeKey);
    // A translated install shows the same sentences in its language, through the codes Logs reads.
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'ru', english: false, revision: 1, entries: {
        [CODE_PREFIX + 'logs.message.from_place']: { text: 'Сообщение из места' },
        [CODE_PREFIX + 'logs.message.from_another_task']: { text: 'Сообщение от другой задачи' },
        'Message from task {source}': { text: 'Сообщение от задачи {source}' } } });
    try {
        assert.deepEqual([reply, arrival, unnamed, { ...reply, source_task_id: 'sender-9', provenance: 'peer_task' }]
            .map((evt) => summarizeChatLiveEvent(evt).headline),
        ['Сообщение из места', 'Сообщение из места', 'Сообщение от другой задачи', 'Сообщение от задачи sender-9']);
    } finally {
        applyPayload({ language: '', english: true, revision: 0, entries: {} });
        flushMisses();
    }
});

test('a task message landing in a task is a visible row in the receiver\'s chat block, with its preview', () => {
    const evt = { type: 'task_message_injected', task_id: 'receiver-1', source_task_id: 'sender-9',
        provenance: 'independent_task', text_preview: 'the PR is ready; please review it', ts: '2026-09-15T12:00:00Z' };
    const view = summarizeChatLiveEvent(evt);
    assert.equal(view.visible, true);
    assert.equal(view.headline, 'Message from task sender-9');
    assert.equal(view.body, 'the PR is ready; please review it');
    assert.ok(summarizeLogEvent(evt).body.includes('the PR is ready'));
});


test('a host message with no sending task says System, a task message keeps naming its sender', () => {
    // The silence fact reaches its work as provenance=system mail with no source task (owner_mailbox labels the
    // source "unknown"); the row must not read «Message from task unknown». A real sender keeps its name.
    for (const source of ['unknown', '', undefined]) {
        const host = { type: 'task_message_injected', task_id: 'receiver-1', source_task_id: source, provenance: 'system',
            text_preview: 'No recognized progress or active wait since 2026-11-09 02:10 UTC' };
        assert.equal(summarizeChatLiveEvent(host).headline, 'System message');
        assert.equal(summarizeLogEvent(host).headline, 'System message');
    }
    const relayed = { type: 'task_message_injected', task_id: 'receiver-1', source_task_id: 'sender-9', provenance: 'system' };
    assert.equal(summarizeChatLiveEvent(relayed).headline, 'Message from task sender-9');
    assert.equal(summarizeLogEvent(relayed).headline, 'Message from another task');
});
