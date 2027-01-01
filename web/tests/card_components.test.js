// Component cards (card_components.js): a living card's tree drawn in a CARD context, presses to the card's
// decisions. A press is the owner's act: it posts `card:<card_id>:<submit.id>` once per press, a failed or owed press
// is retried with the SAME request id, a `once` control locks after it counted, and local components never post.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createCardPresses, mountCardComponents, mountPinnedCard } from '../modules/card_components.js';
import { installCardDom } from './helpers/card_dom.js';

function recorder(...answers) {
    const sent = [];
    const post = async (body) => { sent.push(body); return answers.shift() || { status: 200, body: { ok: true, delivery: 'delivered' } }; };
    let n = 0;
    return { sent, post, newId: () => `req-${++n}` };
}

const tick = () => new Promise((resolve) => setImmediate(resolve));

test('a press posts the card decision; each delivered press is a new submission with a new request id', async () => {
    const r = recorder();
    const presses = createCardPresses({ cardId: 'card_0123456789abcdef', post: r.post, newId: r.newId });
    assert.deepEqual(await presses.press('approve'), { status: 'success', message: 'Sent ✓' });
    assert.deepEqual(await presses.press('approve'), { status: 'success', message: 'Sent ✓' });
    assert.deepEqual(r.sent, [
        { request_id: 'req-1', decision_id: 'card:card_0123456789abcdef:approve' },
        { request_id: 'req-2', decision_id: 'card:card_0123456789abcdef:approve' },
    ]);
});

test('a press that got no answer or failed on the server is retried with the same request id; new values start anew', async () => {
    const r = recorder({ status: 0, body: { error: 'Failed to fetch' } }, { status: 503, body: { error: 'disk full' } });
    const presses = createCardPresses({ cardId: 'card_a', post: r.post, newId: r.newId });
    const first = await presses.press('save', { values: { name: 'Ann' } });
    assert.equal(first.status, 'warning');
    assert.match(first.message, /^Submission not confirmed: Failed to fetch\. Submit the same values you sent before/);
    assert.match((await presses.press('save', { values: { name: 'Ann' } })).message, /disk full/);
    assert.equal((await presses.press('save', { values: { name: 'Ann' } })).message, 'Sent ✓');
    assert.deepEqual(r.sent.map((body) => body.request_id), ['req-1', 'req-1', 'req-1'], 'one submission, retried');
    assert.deepEqual(r.sent[0].values, { name: 'Ann' });

    const changed = recorder({ status: 0, body: {} });
    const other = createCardPresses({ cardId: 'card_a', post: changed.post, newId: changed.newId });
    await other.press('save', { values: { name: 'Ann' } });
    await other.press('save', { values: { name: 'Bob' } });
    assert.deepEqual(changed.sent.map((body) => body.request_id), ['req-1', 'req-2'], 'changed values are a new press');
});

test('an owed delivery (202) keeps the request id for the next press; a refusal (400) does not', async () => {
    const r = recorder({ status: 202, body: { ok: true, delivery: 'owed' } }, { status: 200, body: { ok: true } },
        { status: 400, body: { error: 'values name fields the form does not have: x', reason_code: 'values_invalid' } });
    const presses = createCardPresses({ cardId: 'card_b', post: r.post, newId: r.newId });
    assert.deepEqual(await presses.press('go'), { status: 'warning', message: 'Saved. Delivery not confirmed. Press again to retry.' });
    assert.equal((await presses.press('go')).message, 'Sent ✓');
    assert.equal((await presses.press('go')).message, 'Not sent: values name fields the form does not have: x');
    await presses.press('go');
    assert.deepEqual(r.sent.map((body) => body.request_id), ['req-1', 'req-1', 'req-2', 'req-3']);
});

test('a once control locks after its press counted, here or in the card\'s recorded presses; never a second post', async () => {
    const r = recorder();
    const presses = createCardPresses({ cardId: 'card_c', post: r.post, newId: r.newId });
    await presses.press('pick', { once: true });
    assert.equal(presses.locked('pick'), true);
    assert.equal((await presses.press('pick', { once: true })).message, 'Sent ✓');
    assert.equal(r.sent.length, 1);

    const late = recorder({ status: 409, body: { ok: false, reason_code: 'card_action_once', winner: { request_id: 'x', delivery: 'delivered' } } });
    const elsewhere = createCardPresses({ cardId: 'card_c', post: late.post, newId: late.newId });
    assert.equal((await elsewhere.press('pick', { once: true })).message, 'Already sent ✓');
    assert.equal(elsewhere.locked('pick'), true);

    const replayed = createCardPresses({ cardId: 'card_c', post: r.post, newId: r.newId });
    replayed.adopt([{ action_id: 'pick', label: 'Pick', at: 't', delivery: 'forwarded' },
        { action_id: 'more', label: 'More', at: 't', delivery: 'delivered' }], new Set(['pick']));
    assert.equal(replayed.locked('pick'), true);
    assert.equal(replayed.locked('more'), false, 'only a once control locks from history');
    // A control the replaced card no longer has locks with the host's word.
    const gone = recorder({ status: 404, body: { reason_code: 'action_not_found' } });
    const replaced = createCardPresses({ cardId: 'card_c', post: gone.post, newId: gone.newId });
    assert.equal((await replaced.press('old')).message, 'This control is no longer on the card.');
    assert.equal(replaced.locked('old'), true);
});

const CARD = {
    card_id: 'card_d',
    revision: 1,
    components: [
        { type: 'markdown', text: 'Pick a plan' },
        { type: 'tabs', tabs: [{ label: 'Monthly', components: [{ type: 'metric', label: 'Price', value: 9 }] },
            { label: 'Yearly', components: [{ type: 'metric', label: 'Price', value: 90 }] }] },
        { type: 'action', id: 'buy', label: 'Buy', submit: { id: 'buy', once: true } },
        { type: 'form', id: 'note', title: 'Note', submit_label: 'Send note', fields: [{ name: 'text', label: 'Text' }], submit: { id: 'note' } },
        { type: 'table', path: 'rows', columns: [{ label: 'Name', path: 'name' }] },
    ],
    data: { rows: [{ name: 'Basic' }] },
};

test('the card draws in place: data fills path fields, local tabs never post, presses post with their values', async () => {
    const dom = installCardDom();
    try {
        const r = recorder();
        const mount = document.createElement('div');
        const presses = createCardPresses({ cardId: CARD.card_id, post: r.post, newId: r.newId });
        const mounted = mountCardComponents(mount, CARD, { presses });
        assert.match(mount.innerHTML, /Pick a plan/);
        assert.match(mount.innerHTML, /<td data-label="Name">Basic<\/td>/, 'data is what path fields read');
        assert.match(mount.textContent, /Price9/);
        const markdown = mount.querySelector('.widget-markdown');
        mount.querySelectorAll('[data-widget-tab-key]')[1].click();
        assert.match(mount.textContent, /Price90/, 'the tab switched');
        assert.equal(mount.querySelector('.widget-markdown'), markdown, 'kept in place: the keyed patch, not a repaint');
        assert.equal(r.sent.length, 0, 'a tab is local');

        mount.querySelector('[data-widget-action]').click();
        assert.match(mount.querySelector('[data-widget-action]').textContent, /Sending…/);
        assert.equal(mount.querySelector('[data-widget-action]').disabled, true);
        await tick();
        assert.deepEqual(r.sent, [{ request_id: 'req-1', decision_id: 'card:card_d:buy', revision: 1 }]);
        assert.equal(mount.querySelector('[data-widget-action]').disabled, true, 'a once control locks');
        assert.match(mount.querySelector('[data-widget-feedback]').textContent, /Sent ✓/);

        const form = mount.querySelector('[data-widget-form]');
        form.elements = { namedItem: (name) => (name === 'text' ? { value: 'Call me' } : null) };
        form.dispatch('submit');
        await tick();
        assert.deepEqual(r.sent[1], { request_id: 'req-2', decision_id: 'card:card_d:note', revision: 1, values: { text: 'Call me' },
            entered: [] }, 'a form\'s press says which values were typed: here none (nothing was typed into the field)');
        mounted.dispose();
        mount.querySelector('[data-widget-action]').click();
        assert.equal(r.sent.length, 2, 'a disposed card listens to nothing');
    } finally {
        dom.restore();
    }
});

test('a card read again shows its recorded presses; a kept card on Widgets uses the same host', async () => {
    const dom = installCardDom();
    try {
        const mount = document.createElement('div');
        const mounted = mountCardComponents(mount, { ...CARD, submissions_summary: [] }, { presses: createCardPresses({ cardId: 'card_d', post: async () => ({ status: 200, body: {} }) }) });
        assert.equal(mount.querySelector('[data-widget-action]').disabled, false);
        mounted.update({ ...CARD, submissions_summary: [{ action_id: 'buy', label: 'Buy', at: 't', delivery: 'delivered' },
            { action_id: 'note', label: 'Send note', at: 't', delivery: 'owed' }] });
        assert.equal(mount.querySelector('[data-widget-action]').disabled, true);
        const feedback = mount.querySelectorAll('[data-widget-feedback]').map((node) => node.textContent);
        assert.deepEqual(feedback, ['Sent ✓', 'Delivery of the saved submission is unconfirmed. Submitting again starts a new submission; both could arrive.']);

        const sent = [];
        const prior = globalThis.fetch;
        globalThis.fetch = async (url, init) => { sent.push([url, JSON.parse(init.body)]); return { status: 200, json: async () => ({ ok: true }) }; };
        try {
            const board = document.createElement('div');
            const dispose = mountPinnedCard(board, { key: '_cards:card_d', skill: '_cards', tab_id: 'card_d', pinned_card: true,
                render: { kind: 'declarative', components: CARD.components, data: CARD.data } });
            assert.match(board.innerHTML, /Basic/);
            board.querySelector('[data-widget-action]').click();
            await tick();
            assert.equal(sent[0][0], '/api/decisions');
            assert.equal(sent[0][1].decision_id, 'card:card_d:buy');
            dispose();
        } finally {
            globalThis.fetch = prior;
        }
    } finally {
        dom.restore();
    }
});

test('a press that waits for its paused task says so until that task reads it, live and after a reload', async () => {
    const dom = installCardDom();
    try {
        const waiting = { ok: true, delivery: 'delivered', reason_code: 'awaiting_recipient_read' };
        const r = recorder({ status: 200, body: waiting }, { status: 200, body: { ok: true, delivery: 'delivered' } });
        const mount = document.createElement('div');
        const mounted = mountCardComponents(mount, CARD, { presses: createCardPresses({ cardId: CARD.card_id, post: r.post, newId: r.newId }) });
        mount.querySelector('[data-widget-action]').click();
        await tick();
        assert.equal(mount.querySelector('[data-widget-feedback]').textContent, 'Saved · the task reads it when it continues');
        assert.equal(mount.querySelector('[data-widget-action]').disabled, true, 'a once control still locks');
        mounted.update({ ...CARD, submissions_summary: [{ action_id: 'buy', label: 'Buy', at: 't', delivery: 'delivered', request_id: 'req-1' }] });
        assert.equal(mount.querySelector('[data-widget-feedback]').textContent, 'Sent ✓', 'its read ends the wait, live');

        const reread = document.createElement('div');
        const again = mountCardComponents(reread, { ...CARD, submissions_summary: [{ action_id: 'note', label: 'Send note', at: 't',
            delivery: 'delivered', request_id: 'req-9', reason_code: 'awaiting_recipient_read' }] },
        { presses: createCardPresses({ cardId: CARD.card_id, post: r.post, newId: r.newId }) });
        assert.deepEqual(reread.querySelectorAll('[data-widget-feedback]').map((node) => node.textContent), ['Saved · the task reads it when it continues']);
        const form = reread.querySelector('[data-widget-form]');
        form.elements = { namedItem: (name) => (name === 'text' ? { value: 'Later' } : null) };
        form.dispatch('submit');
        await tick();
        assert.deepEqual(reread.querySelectorAll('[data-widget-feedback]').map((node) => node.textContent), ['Sent ✓'],
            'a press to a task that reads its mail does not wait');
        again.dispose();

        // A kept copy on Widgets hears no card_state: it says Sent ✓ rather than a wait it could never see end.
        const prior = globalThis.fetch;
        globalThis.fetch = async () => ({ status: 200, json: async () => waiting });
        try {
            const board = document.createElement('div');
            const dispose = mountPinnedCard(board, { key: '_cards:card_d', skill: '_cards', tab_id: 'card_d', pinned_card: true,
                render: { kind: 'declarative', components: CARD.components, data: CARD.data } });
            board.querySelector('[data-widget-action]').click();
            await tick();
            assert.equal(board.querySelector('[data-widget-feedback]').textContent, 'Sent ✓');
            dispose();
        } finally {
            globalThis.fetch = prior;
        }
    } finally {
        dom.restore();
    }
});

test('a reloaded owed form warns before a new POST; a repeatable action and a once form still recover', async () => {
    const dom = installCardDom();
    const prior = globalThis.fetch;
    const sent = [];
    let mounted;
    try {
        globalThis.fetch = async (path, init) => {
            sent.push([path, init.method, JSON.parse(init.body)]);
            return { status: 200, json: async () => ({ ok: true }) };
        };
        const mount = document.createElement('div');
        const card = { card_id: 'card_reload', revision: 2, components: [
            { type: 'form', id: 'repeat', fields: [{ name: 'note' }], submit: { id: 'repeat' } },
            { type: 'action', id: 'action', label: 'Confirm', submit: { id: 'action' } },
            { type: 'form', id: 'once', fields: [{ name: 'note' }], submit: { id: 'once', once: true } },
        ], submissions_summary: ['repeat', 'action', 'once'].map((id) => ({ action_id: id, request_id: `owed-${id}`, delivery: 'owed',
            reason_code: id === 'action' ? 'mailbox_write_failed' : 'mailbox_write_unconfirmed' })) };
        mounted = mountCardComponents(mount, card, { presses: createCardPresses({ cardId: card.card_id, newId: () => 'new-press' }) });
        const labels = () => mount.querySelectorAll('[data-widget-feedback]').map((node) => node.textContent);
        assert.match(labels()[0], /Submitting again starts a new submission; both could arrive\./);
        assert.doesNotMatch(labels()[0], /retry/i);
        assert.deepEqual(labels().slice(1), ['Saved. Delivery not confirmed. Press again to retry.', 'Saved. Delivery not confirmed. Press again to check.']);
        assert.deepEqual(sent, []);
        const submit = (index) => {
            const form = mount.querySelectorAll('[data-widget-form]')[index];
            form.elements = { namedItem: () => ({ value: 'New note' }) };
            form.dispatch('submit');
        };
        submit(0);
        await tick();
        mount.querySelector('[data-widget-action]').click();
        await tick();
        submit(1);
        await tick();
        assert.deepEqual(sent, [
            ['/api/decisions', 'POST', { decision_id: 'card:card_reload:repeat', request_id: 'new-press', revision: 2,
                values: { note: 'New note' }, entered: [] }],
            ['/api/decisions', 'POST', { decision_id: 'card:card_reload:action', request_id: 'owed-action', recover: true }],
            ['/api/decisions', 'POST', { decision_id: 'card:card_reload:once', request_id: 'owed-once', recover: true }],
        ]);
        assert.deepEqual(labels(), ['Sent ✓', 'Sent ✓', 'Sent ✓']);
    } finally { mounted?.dispose(); globalThis.fetch = prior; dom.restore(); }
});

test('a retained owed form explains a changed submission before sending, including after a remount', async () => {
    const dom = installCardDom();
    try {
        const receipt = { action_id: 'note', request_id: 'req-1', delivery: 'owed', reason_code: 'mailbox_write_unconfirmed' };
        for (const [reopen, next] of [[false, 'lemon'], [true, ''], [true, 'mint']]) {
            const r = recorder({ status: 202, body: receipt });
            const mount = document.createElement('div');
            const presses = createCardPresses({ cardId: CARD.card_id, post: r.post, newId: r.newId });
            let mounted = mountCardComponents(mount, CARD, { presses });
            const draft = (value) => {
                const form = mount.querySelector('[data-widget-form]');
                const input = form.querySelector('[name="text"]');
                form.elements = { namedItem: () => input };
                input.value = value;
                input.dispatch('input');
                return form;
            };
            draft('mint').dispatch('submit');
            await tick();
            const reread = { ...CARD, submissions_summary: [receipt] };
            if (reopen) {
                mounted.dispose();
                mounted = mountCardComponents(mount, reread, { presses });
            } else {
                mounted.update(reread);
            }
            const form = draft(next);
            const warning = mount.querySelector('[data-widget-feedback]').textContent;
            assert.match(warning, /same values you sent before to check or retry it\./);
            assert.match(warning, /Different values start a new submission; both could arrive\./);
            assert.equal(r.sent.length, 1, 'reading, reopening and changing the draft never submit it');
            form.dispatch('submit');
            await tick();
            const { request_id, recover, values } = r.sent[1];
            assert.deepEqual({ request_id, recover, values }, next === 'mint'
                ? { request_id: 'req-1', recover: true, values: undefined }
                : { request_id: 'req-2', recover: undefined, values: { text: next } });
            mounted.dispose();
        }
    } finally { dom.restore(); }
});

test('an owed once press is retried under its recorded id, after a reload too; once delivered it locks', async () => {
    const r = recorder({ status: 202, body: { ok: true, delivery: 'owed' } }, { status: 200, body: { ok: true, delivery: 'forwarded' } });
    const presses = createCardPresses({ cardId: 'card_e', post: r.post, newId: r.newId });
    assert.equal((await presses.press('pick', { once: true })).message, 'Saved. Delivery not confirmed. Press again to retry.');
    // The live card_state that follows a 202 records the press as owed: that must not lock its retry.
    presses.adopt([{ action_id: 'pick', label: 'Pick', at: 't', delivery: 'owed', request_id: 'req-1' }], new Set(['pick']));
    assert.equal(presses.locked('pick'), false, 'owed: the press can still be delivered');
    assert.equal((await presses.press('pick', { once: true })).message, 'Sent ✓');
    assert.deepEqual(r.sent.map((body) => body.request_id), ['req-1', 'req-1'], 'the retry is the same press');
    assert.equal(presses.locked('pick'), true);

    // A reload starts a new ledger: the recorded owed press is retried under its own id, whatever the form holds now.
    const again = recorder();
    const reloaded = createCardPresses({ cardId: 'card_e', post: again.post, newId: again.newId });
    reloaded.adopt([{ action_id: 'pick', label: 'Pick', at: 't', delivery: 'owed', request_id: 'saved-7' }], new Set(['pick']));
    assert.equal(reloaded.locked('pick'), false);
    await reloaded.press('pick', { once: true, values: { note: 'changed' } });
    assert.equal(again.sent[0].request_id, 'saved-7');
    const counted = createCardPresses({ cardId: 'card_e', post: again.post, newId: again.newId });
    counted.adopt([{ action_id: 'pick', label: 'Pick', at: 't', delivery: 'forwarded', request_id: 'saved-7' }], new Set(['pick']));
    assert.equal(counted.locked('pick'), true, 'a delivered once press locks from history');
    await counted.press('pick', { once: true });
    assert.equal(again.sent.length, 1, 'a counted once control never posts again');
});

test('a press names the revision it was drawn from; a changed card is read again, a kept copy says it is out of date', async () => {
    const dom = installCardDom();
    const settle = async () => { for (let i = 0; i < 6; i += 1) await tick(); };
    try {
        const r = recorder({ status: 409, body: { ok: false, reason_code: 'card_stale', revision: 3 } });
        const mount = document.createElement('div');
        const stale = [];
        mountCardComponents(mount, { ...CARD, revision: 2 }, { presses: createCardPresses({ cardId: 'card_d', post: r.post, newId: r.newId }),
            onStale: (revision) => stale.push(revision) });
        mount.querySelector('[data-widget-action]').click();
        await settle();
        assert.equal(r.sent[0].revision, 2);
        assert.deepEqual(stale, [3], 'the feed reads the newer card');
        assert.match(mount.querySelector('[data-widget-feedback]').textContent, /changed since it was drawn/);
        assert.equal(mount.querySelector('[data-widget-action]').disabled, false, 'a stale press locks nothing');

        const sent = [];
        const prior = globalThis.fetch;
        globalThis.fetch = async (url, init) => {
            sent.push(JSON.parse(init.body));
            return { status: 409, json: async () => ({ ok: false, reason_code: 'card_stale', revision: 5 }) };
        };
        try {
            const board = document.createElement('div');
            mountPinnedCard(board, { key: '_cards:card_d', skill: '_cards', tab_id: 'card_d', pinned_card: true, revision: '4',
                render: { kind: 'declarative', components: CARD.components, data: CARD.data } });
            board.querySelector('[data-widget-action]').click();
            await settle();
            assert.equal(sent[0].revision, 4, 'a kept card presses the revision it was kept at');
            assert.match(board.querySelector('[data-widget-feedback]').textContent, /kept copy is out of date/);
        } finally {
            globalThis.fetch = prior;
        }
    } finally {
        dom.restore();
    }
});

test('a once press that lost to another press still owed retries that one; a delivered winner locks', async () => {
    const owedWinner = { status: 409, body: { ok: false, reason_code: 'card_action_once', winner: { request_id: 'first', delivery: 'owed' } } };
    const r = recorder(owedWinner, { status: 200, body: { ok: true, delivery: 'forwarded', duplicate: true } });
    const presses = createCardPresses({ cardId: 'card_f', post: r.post, newId: r.newId });
    const feedback = await presses.press('pick', { once: true, revision: 2 });
    assert.equal(feedback.message, 'Saved. Delivery not confirmed. Press again to retry.', 'never "Already sent" while the winner is owed');
    assert.equal(presses.locked('pick'), false);
    assert.equal((await presses.press('pick', { once: true, revision: 2 })).message, 'Sent ✓');
    assert.deepEqual(r.sent.map((body) => body.request_id), ['req-1', 'first'], 'the second press retries the winner');
    assert.equal(presses.locked('pick'), true);
});

test('a competing once press stays locked while the winning reader is paused, then shows its read', async () => {
    const winner = { action_id: 'pick', request_id: 'first', delivery: 'delivered', reason_code: 'awaiting_recipient_read' };
    const r = recorder({ status: 409, body: { reason_code: 'card_action_once', winner } });
    const presses = createCardPresses({ cardId: 'card_f', post: r.post, newId: r.newId });
    assert.match((await presses.press('pick', { once: true })).message, /reads it when it continues/);
    assert.equal(presses.locked('pick'), true);
    presses.adopt([{ ...winner, reason_code: '' }], new Set(['pick']));
    assert.equal((await presses.press('pick', { once: true })).message, 'Sent ✓');
    assert.equal(r.sent.length, 1);
});

test('a competing response cannot roll a winner’s read back to waiting', async () => {
    const read = { action_id: 'pick', request_id: 'first', delivery: 'delivered' };
    const r = recorder({ status: 409, body: { reason_code: 'card_action_once',
        winner: { ...read, reason_code: 'awaiting_recipient_read' } } });
    const presses = createCardPresses({ cardId: 'card_f', post: r.post, newId: r.newId });
    const pending = presses.press('pick', { once: true });
    presses.adopt([read], new Set(['pick']));
    assert.equal((await pending).message, 'Sent ✓');
    assert.equal(presses.lockedFeedback('pick').message, 'Sent ✓');
});

test('a competing once press checks the pinned winner instead of promising a retry', async () => {
    const winner = { request_id: 'first', delivery: 'owed', reason_code: 'mailbox_write_unconfirmed' };
    const r = recorder({ status: 409, body: { reason_code: 'card_action_once', winner } },
        { status: 200, body: { ok: true, delivery: 'delivered', duplicate: true } });
    const presses = createCardPresses({ cardId: 'card_f', post: r.post, newId: r.newId });
    assert.match((await presses.press('pick', { once: true, revision: 2 })).message, /Press again to check/);
    assert.equal((await presses.press('pick', { once: true, revision: 2 })).message, 'Sent ✓');
    assert.equal(r.sent[1].request_id, 'first');
});

test('a once control has one press: after an unanswered press, an edited form retries that press', async () => {
    const r = recorder({ status: 0, body: { error: 'Failed to fetch' } }, { status: 200, body: { ok: true } });
    const presses = createCardPresses({ cardId: 'card_g', post: r.post, newId: r.newId });
    await presses.press('dates', { once: true, values: { from: 'Mon' } });
    await presses.press('dates', { once: true, values: { from: 'Tue' } });
    assert.deepEqual(r.sent.map((body) => body.request_id), ['req-1', 'req-1'], 'never a second press of a once control');

    const other = recorder({ status: 0, body: {} });
    const ordinary = createCardPresses({ cardId: 'card_g', post: other.post, newId: other.newId });
    await ordinary.press('note', { values: { text: 'a' } });
    await ordinary.press('note', { values: { text: 'b' } });
    assert.deepEqual(other.sent.map((body) => body.request_id), ['req-1', 'req-2'], 'an ordinary form with new values is a new press');
});

// #7020: a retried or recovered one-shot press redelivers the earlier submission. The field must show the values that
// press actually carries, so "Sent" never labels a draft the host never received.
const ONE_SHOT_DAY = { card_id: 'card_7020', revision: 1, components: [
    { type: 'form', id: 'day', title: 'Day', submit_label: 'Submit', fields: [{ name: 'Day', label: 'Day' }], submit: { id: 'day', once: true } },
] };

test('a retried one-shot form shows Sent under the value it sent, not the edited draft (#7020)', async () => {
    const dom = installCardDom();
    try {
        const r = recorder({ status: 0, body: { error: 'Failed to fetch' } }, { status: 200, body: { ok: true, delivery: 'delivered' } });
        const mount = document.createElement('div');
        const mounted = mountCardComponents(mount, ONE_SHOT_DAY, { presses: createCardPresses({ cardId: 'card_7020', post: r.post, newId: r.newId }) });
        const form = mount.querySelector('[data-widget-form]');
        const input = form.querySelector('[name="Day"]');
        const edit = (value) => { input.value = value; input.dispatch('input'); form.elements = { namedItem: (name) => (name === 'Day' ? input : null) }; };
        edit('Tuesday');
        form.dispatch('submit');
        await tick();
        assert.equal(r.sent.length, 1);
        assert.equal(r.sent[0].values.Day, 'Tuesday');
        // The connection lost the first press; the form offers a retry. The owner edits the field and presses again.
        edit('Wednesday');
        form.dispatch('submit');
        await tick();
        // The retry reuses the earlier submission: the host receives Tuesday under the original request id.
        assert.equal(r.sent.length, 2);
        assert.equal(r.sent[1].request_id, r.sent[0].request_id, 'the retry keeps the original request id');
        assert.equal(r.sent[1].values.Day, 'Tuesday', 'the retry carries the earlier submission, not the edited draft');
        // The field and the feedback agree with what was sent: Tuesday, not Wednesday.
        assert.equal(input.value, 'Tuesday', 'the field shows the value that was sent');
        assert.match(mount.querySelector('[data-widget-feedback]').textContent, /Sent ✓/);
        mounted.dispose();
    } finally {
        dom.restore();
    }
});

test('a reloaded one-shot form shows the recovered value it sent, not an edited draft (#7020)', async () => {
    const dom = installCardDom();
    try {
        // The host rejoins the saved press and names the values it was recorded with.
        const r = recorder({ status: 200, body: { ok: true, delivery: 'delivered', duplicate: true, values: { Day: 'Tuesday' } } });
        const mount = document.createElement('div');
        const card = { ...ONE_SHOT_DAY, submissions_summary: [{ action_id: 'day', label: 'Submit', at: 't', delivery: 'owed',
            request_id: 'saved-7', reason_code: 'mailbox_write_unconfirmed' }] };
        const mounted = mountCardComponents(mount, card, { presses: createCardPresses({ cardId: 'card_7020', post: r.post, newId: r.newId }) });
        const form = mount.querySelector('[data-widget-form]');
        const input = form.querySelector('[name="Day"]');
        input.value = 'Wednesday';
        input.dispatch('input');
        form.elements = { namedItem: (name) => (name === 'Day' ? input : null) };
        form.dispatch('submit');
        await tick();
        // The recovery rejoins the saved press under its own id; no new values are sent.
        assert.deepEqual(r.sent, [{ request_id: 'saved-7', decision_id: 'card:card_7020:day', recover: true }]);
        // The field shows the value that was actually sent (the saved Tuesday), not the edited Wednesday.
        assert.equal(input.value, 'Tuesday');
        assert.match(mount.querySelector('[data-widget-feedback]').textContent, /Sent ✓/);
        mounted.dispose();
    } finally {
        dom.restore();
    }
});

test('a one-shot retry that changes nothing still shows Sent under its unchanged value (#7020)', async () => {
    const dom = installCardDom();
    try {
        const r = recorder({ status: 0, body: { error: 'Failed to fetch' } }, { status: 200, body: { ok: true, delivery: 'delivered' } });
        const mount = document.createElement('div');
        const mounted = mountCardComponents(mount, ONE_SHOT_DAY, { presses: createCardPresses({ cardId: 'card_7020', post: r.post, newId: r.newId }) });
        const form = mount.querySelector('[data-widget-form]');
        const input = form.querySelector('[name="Day"]');
        input.value = 'Tuesday';
        input.dispatch('input');
        form.elements = { namedItem: (name) => (name === 'Day' ? input : null) };
        form.dispatch('submit');
        await tick();
        form.dispatch('submit');  // a retry of the draft the field still holds
        await tick();
        assert.deepEqual(r.sent.map((body) => body.request_id), ['req-1', 'req-1'], 'the retry is the same press');
        assert.equal(r.sent[1].values.Day, 'Tuesday');
        assert.equal(input.value, 'Tuesday', 'the unchanged draft is what is sent');
        assert.match(mount.querySelector('[data-widget-feedback]').textContent, /Sent ✓/);
        mounted.dispose();
    } finally {
        dom.restore();
    }
});
test('only a text field the owner edits is named as entered; a checkbox or select choice is not', async () => {
    const dom = installCardDom();
    try {
        const r = recorder();
        const mount = document.createElement('div');
        const components = [{ type: 'form', title: 'Tea', submit: { id: 'brew' },
            fields: [{ name: 'note', type: 'text' }, { name: 'ice', type: 'checkbox' },
                { name: 'size', type: 'select', options: ['small', 'large'] }] }];
        mountCardComponents(mount, { card_id: 'card_t', revision: 1, components, data: {} },
            { presses: createCardPresses({ cardId: 'card_t', post: r.post, newId: r.newId }) });
        const form = mount.querySelector('[data-widget-form]');
        const note = form.querySelector('input[name="note"]');
        note.name = 'note'; note.value = 'no ice please';
        note.dispatch('input');
        const ice = form.querySelector('input[name="ice"]');
        ice.name = 'ice'; ice.checked = true;
        ice.dispatch('change');
        const size = form.querySelector('select[name="size"]');
        size.name = 'size'; size.value = 'large';
        size.dispatch('change');
        form.elements = { namedItem: (name) => ({ note: { value: 'no ice please' }, ice: { checked: true }, size: { value: 'large' } }[name] || null) };
        form.dispatch('submit');
        await tick();
        assert.deepEqual(r.sent[0].entered, ['note'], 'a typed note is the owner\'s words; a choice is not');
        assert.deepEqual(r.sent[0].values, { note: 'no ice please', ice: true, size: 'large' }, 'every value still submits as data');
    } finally {
        dom.restore();
    }
});

test('a tea or juice order keeps its typed request through redraws and a neighbouring revision, and a request field that left and returned starts clean', async () => {
    const dom = installCardDom();
    try {
        const r = recorder();  // the local receiver of every press: nothing leaves this process
        const mount = document.createElement('div');
        const drink = { name: 'drink', label: 'Напиток', type: 'select', options: ['Чай', 'Сок'], default: 'Чай' };
        const size = (proposal) => ({ name: 'size', label: 'Размер', type: 'text', default: proposal });
        const request = (prefill) => ({ name: 'note', label: 'Просьба', type: 'text', ...(prefill ? { default: prefill } : {}) });
        const order = (revision, fields) => ({ card_id: 'card_tea', revision, data: {},
            components: [{ type: 'form', title: 'Чай или сок', submit: { id: 'order' }, fields }] });
        const mounted = mountCardComponents(mount, order(1, [drink, size('Средний'), request()]),
            { presses: createCardPresses({ cardId: 'card_tea', post: r.post, newId: r.newId }) });
        const control = (name) => [...mount.querySelectorAll('input, select')].find((node) => node.getAttribute('name') === name);
        const press = async (values) => {
            const form = mount.querySelector('[data-widget-form]');
            form.elements = { namedItem: (name) => (name in values ? { value: values[name] } : null) };
            form.dispatch('submit');
            await tick();
            return r.sent.at(-1);
        };
        // The owner picks juice, keeps the proposed size and types a request of their own.
        const choice = control('drink');
        choice.value = 'Сок';
        choice.dispatch('change');
        const typed = control('note');
        typed.value = 'без льда';
        typed.dispatch('input');
        mounted.update(order(1, [drink, size('Средний'), request()]));  // an ordinary redraw of the same revision
        assert.equal(control('note'), typed, 'the same control, drawn without a break');
        assert.deepEqual((await press({ drink: 'Сок', size: 'Средний', note: 'без льда' })).entered, ['note']);
        // A neighbouring revision proposes another size: the request typed into that field is still theirs.
        mounted.update(order(2, [drink, size('Большой'), request()]));
        assert.deepEqual((await press({ drink: 'Сок', size: 'Средний', note: 'без льда' })).entered, ['note']);
        // An ordinary change of the form drops the request field, and its mark goes with it.
        mounted.update(order(3, [drink, size('Большой')]));
        assert.deepEqual((await press({ drink: 'Сок', size: 'Большой' })).entered, []);
        // The field returns prefilled with the same words: a new control, the task's proposal until the owner types in it.
        mounted.update(order(4, [drink, size('Большой'), request('без льда')]));
        const returned = control('note');
        assert.notEqual(returned, typed, 'a new control, not the one typed into');
        const clean = await press({ drink: 'Сок', size: 'Большой', note: 'без льда' });
        assert.deepEqual(clean.entered, [], 'equal text alone does not bring the mark back');
        assert.deepEqual(clean.values, { drink: 'Сок', size: 'Большой', note: 'без льда' }, 'the whole order still submits as data');
        mounted.update(order(5, [drink, size('Большой')]));
        mounted.update(order(6, [drink, size('Большой'), request()]));
        const blank = control('note');
        blank.value = 'с лимоном';
        blank.dispatch('input');
        assert.deepEqual((await press({ drink: 'Сок', size: 'Большой', note: 'с лимоном' })).entered, ['note']);
        assert.deepEqual(r.sent.map((body) => body.revision), [1, 2, 3, 4, 6]);
    } finally {
        dom.restore();
    }
});

test('an initially blank read-only tea note can record independent entry once enabled', async () => {
    const dom = installCardDom();
    try {
        const r = recorder();
        const mount = document.createElement('div');
        const order = (revision, disabled) => ({ card_id: 'card_tea', revision,
            components: [{ type: 'form', id: 'tea', title: 'Tea order', submit: { id: 'order' },
                fields: [{ type: 'textarea', name: 'note', label: 'Note', disabled }] }] });
        const mounted = mountCardComponents(mount, order(1, true),
            { presses: createCardPresses({ cardId: 'card_tea', post: r.post, newId: r.newId }) });
        const form = mount.querySelector('[data-widget-form]');
        // The DOM double does not implement form.elements; resolve the actual rendered control each time.
        form.elements = { namedItem: (name) => form.querySelector(`[name="${name}"]`) };
        const output = form.querySelector('output[name="note"]');
        assert.ok(output);
        assert.equal(output.value, '');
        mounted.update(order(2, false));
        assert.equal(mount.querySelector('[data-widget-form]'), form);
        const note = form.querySelector('textarea[name="note"]');
        assert.ok(note && !note.disabled);
        assert.equal(note.value, '');
        note.value = 'with lemon';
        note.dispatch('input');
        form.dispatch('submit');
        await tick();
        assert.deepEqual(r.sent, [{ request_id: 'req-1', decision_id: 'card:card_tea:order', revision: 2,
            values: { note: 'with lemon' }, entered: ['note'] }]);
        mounted.dispose();
    } finally {
        dom.restore();
    }
});

test('late receipts update only the matching repeatable form press after HTTP settles', async () => {
    const dom = installCardDom();
    try {
        const r = recorder({ status: 503, body: { error: 'first' } }, { status: 503, body: { error: 'second' } });
        const mount = document.createElement('div');
        const presses = createCardPresses({ cardId: CARD.card_id, post: r.post, newId: r.newId });
        const mounted = mountCardComponents(mount, CARD, { presses });
        const send = async (text) => {
            const form = mount.querySelector('[data-widget-form]');
            form.elements = { namedItem: () => ({ value: text }) };
            form.dispatch('submit');
            await tick();
            return r.sent.at(-1).request_id;
        };
        const show = (...rows) => mounted.update({ ...CARD, submissions_summary: rows });
        const status = () => mount.querySelector('[data-widget-feedback]').textContent;
        const first = { action_id: 'note', request_id: await send('mint'), delivery: 'delivered' };
        const second = { action_id: 'note', request_id: await send('lemon'), delivery: 'delivered' };
        assert.notEqual(first.request_id, second.request_id);
        assert.match(status(), /Submission not confirmed: second/);
        show(first);
        assert.match(status(), /Submission not confirmed: second/, 'the older receipt cannot settle the new press');
        show({ ...second, reason_code: 'awaiting_recipient_read' }, first);
        assert.equal(status(), 'Saved · the task reads it when it continues');
        show(first);
        assert.equal(status(), 'Saved · the task reads it when it continues');
        show(second);
        assert.equal(status(), 'Sent ✓');
        assert.notEqual(await send('lemon'), second.request_id, 'a confirmed submission is not retried');
        mounted.dispose();
    } finally { dom.restore(); }
});

test('a tea action replacement ignores the previous action’s pending state and result', async () => {
    const dom = installCardDom();
    try {
        const mount = document.createElement('div');
        const pending = new Map();
        const cardId = 'card_tea';
        const presses = createCardPresses({ cardId, post: (body) => new Promise((resolve) => {
            pending.set(body.decision_id, resolve);
        }) });
        const tea = (revision, id) => ({ card_id: cardId, revision, components: [
            { id: 'tea', type: 'action', label: id, submit: { id } },
        ] });
        const mounted = mountCardComponents(mount, tea(1, 'green'), { presses });
        const button = () => mount.querySelector('[data-widget-action]');
        button().click();
        assert.equal(button().disabled, true);
        mounted.update(tea(2, 'oolong'));
        assert.equal(button().disabled, false, 'the new action has not been sent');
        button().click();
        assert.equal(button().disabled, true);
        pending.get('card:card_tea:green')({ status: 200, body: { ok: true } });
        await tick();
        assert.equal(button().disabled, true, 'the second action is still pending');
        assert.doesNotMatch(mount.textContent, /Sent ✓/);
        pending.get('card:card_tea:oolong')({ status: 200, body: { ok: true } });
        await tick();
        assert.match(mount.textContent, /Sent ✓/);
        mounted.update(tea(3, 'mint'));
        assert.doesNotMatch(mount.textContent, /Sent ✓/, 'a settled result also stays with its own action');
        mounted.dispose();
    } finally {
        dom.restore();
    }
});

test('a tea note retains its leading newline and exact entered value after a tab remount', async () => {
    const dom = installCardDom();
    try {
        const r = recorder();
        const mount = document.createElement('div');
        const cardId = 'card_tea';
        const presses = createCardPresses({ cardId, post: r.post, newId: r.newId });
        const mounted = mountCardComponents(mount, { card_id: cardId, revision: 1, components: [{ type: 'tabs', tabs: [
            { label: 'Order', components: [{ type: 'form', title: 'Tea order', submit: { id: 'order' },
                fields: [{ type: 'textarea', name: 'note', label: 'Note' }] }] },
            { label: 'Menu', components: [{ type: 'markdown', text: 'Green tea' }] },
        ] }] }, { presses });
        const tab = (index) => mount.querySelectorAll('[data-widget-tab-key]')[index];
        const form = () => {
            const node = mount.querySelector('[data-widget-form]');
            node.elements = { namedItem: (name) => node.querySelector(`[name="${name}"]`) };
            return node;
        };
        const first = form().querySelector('textarea[name="note"]');
        const draft = '\nWith lemon\nNo ice';
        first.value = draft;
        first.dispatch('input');
        tab(1).click();
        assert.equal(mount.querySelector('textarea[name="note"]'), null);
        tab(0).click();
        const returned = form().querySelector('textarea[name="note"]');
        assert.notEqual(returned, first);
        assert.equal(returned.value, draft);
        form().dispatch('submit');
        await tick();
        assert.deepEqual(r.sent[0].values, { note: draft });
        assert.deepEqual(r.sent[0].entered, ['note']);
        mounted.dispose();
    } finally {
        dom.restore();
    }
});

test('one ordinary tea order keeps its first request body when an owed receipt arrives', async () => {
    const r = recorder({ status: 202, body: { ok: true, delivery: 'owed' } },
        { status: 200, body: { ok: true, delivery: 'delivered', duplicate: true } });
    const presses = createCardPresses({ cardId: 'card_0123456789abcdef', post: r.post, newId: r.newId });
    const order = { values: { tea: 'oolong', note: 'no ice' }, entered: [], once: true };
    await presses.press('order', { ...order, revision: 1 });
    presses.adopt([{ action_id: 'order', request_id: 'req-1', delivery: 'owed' }], new Set(['order']));
    await presses.press('order', { ...order, revision: 2 });
    assert.deepEqual(r.sent[0], {
        request_id: 'req-1', decision_id: 'card:card_0123456789abcdef:order', revision: 1,
        values: { tea: 'oolong', note: 'no ice' }, entered: [],
    });
    // Recover the accepted record rather than submitting this revision's form again.
    assert.deepEqual(r.sent[1], { request_id: r.sent[0].request_id, decision_id: r.sent[0].decision_id, recover: true });
    await presses.press('order', { ...order, revision: 2 });
    assert.equal(r.sent.length, 2, 'the counted once press cannot send again');
});
