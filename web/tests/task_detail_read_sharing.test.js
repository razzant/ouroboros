// One current task-detail read per card: Details, the census reconciliation and the Continue lookup agree on it.
// Each GET below is held by the test and answers the store as it was when the request was sent.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { applyPayload, currentPayload } from '../modules/i18n.js';
import { childFailureText, summarizeChatLiveEvent, taskReasonPhrase } from '../modules/log_events.js';
import { terminalChildFrame } from '../modules/settled_card.js';
import { READ_EPOCH, syncContinueAction } from '../modules/task_continue.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
import { projection, work } from './work_fixture.js';

const TS = '2026-11-18T09:00:00Z';
const OK = { execution: { status: 'ok' }, objective: { status: 'not_evaluated' } };
const STOPPED = { execution: { status: 'ok', task_completion: { action: 'stop', rationale: 'Not ready' } }, objective: { status: 'not_evaluated' } };
const drain = () => new Promise((resolve) => setImmediate(resolve));
const offer = { eligible: true, cause: 'author_stop' };
const admitted = (successor) => ({ eligible: false, refusal: 'already_continued', state: 'admitted', successor_task_id: successor });

/** One root card whose GET /api/tasks/{id} answers are held in `f.gets` until the test settles each one. */
function taskCard(taskId, detail, chatId = 1) {
    const f = { detail, gets: [], hold: true };
    const { prior, mount } = installDom(async (url) => {
        const own = String(url) === `/api/tasks/${taskId}`, body = f.detail;
        if (String(url) === `/api/tasks/${taskId}/continue`) {
            return { ok: true, json: async () => ({ ok: true, successor_task_id: f.successor }) };
        }
        if (!own) return { ok: true, json: async () => (String(url).startsWith('/api/chat/history')
            ? { messages: [], window: { complete: true } } : { active_direct_turns: [] }) };
        const get = { body, settle: null };
        f.gets.push(get);
        if (f.hold) await new Promise((resolve) => { get.settle = resolve; });
        if (get.fail) return { ok: false, status: 500, json: async () => ({}) };
        return { ok: true, json: async () => body };
    });
    const handlers = new Map();
    let instance;
    f.close = () => { instance?.destroy(); restoreDom(prior); };
    try {
        instance = createChatInstance({
            ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(chatId === 1 ? [] : [chatId]), unreadCount: 0 },
            updateUnreadBadge() {}, chatId, idPrefix: 'chat', mountEl: mount,
            stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
                isCurrent: () => true, apply() {} },
        });
        handlers.get('chat')({ chat_id: chatId, role: 'assistant', is_progress: true, task_id: taskId, ts: TS, content: 'Checking', narration: true });
    } catch (error) { f.close(); throw error; }
    f.card = walkCard(globalThis.document.byId.get('chat-messages'), taskId);
    f.chat = (data) => handlers.get('chat')({ chat_id: chatId, task_id: taskId, ts: TS, ...data });
    f.log = (data) => handlers.get('log')({ chat_id: chatId, data: { task_id: taskId, ...data } });
    f.census = (attempt) => instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
        active_chat_activities: attempt === null ? [] : [{ activity_id: taskId, chat_id: chatId, project_id: '', client_message_id: '',
            kind: 'managed_task', phase: 'running', detached: false, can_resume: false, cancelable: true,
            started_at: 1795000000, task_attempt: attempt }] });
    f.stopped = () => f.log({ type: 'task_done', status: 'completed', reason_code: 'author_stop', outcome_axes: STOPPED });
    f.settle = (index, fail = false) => { f.gets[index].fail = fail; f.gets[index].settle(); return drain(); };
    f.toggle = async () => { f.card.querySelector('[data-live-disclosure]').click(); await drain(); };
    f.button = () => f.card.querySelector('[data-continue-task]');
    f.retry = () => f.card.querySelector('[data-review-hydrate-retry]');
    f.finished = () => f.card.dataset.finished === '1';
    f.facts = () => f.card.querySelector('[data-live-facts]').innerHTML;
    return f;
}
const stored = (id, extra) => ({ task_id: id, status: 'completed', reason_code: 'author_stop', task_attempt: 1, outcome_axes: STOPPED, ...extra });
const running = (id, extra) => ({ task_id: id, status: 'running', task_attempt: 1, ...extra });
const done = (id, extra) => ({ task_id: id, status: 'completed', reason_code: 'final_message', task_attempt: 1, outcome_axes: OK, ...extra });
const finish = (f) => { f.hold = false; f.gets.forEach((g) => g.settle?.()); f.close(); };
const until = async (ok, what) => {
    for (let i = 0; i < 200 && !ok(); i += 1) await new Promise((resolve) => setTimeout(resolve, 5));
    assert.ok(ok(), what);
};
// The DOM stub's click does not bubble or match data selectors; hand the review host the press as a browser would.
function pressRetry(f) {
    const button = f.retry();
    let host = button.parentElement;
    while (host && !host.listeners.get('click')?.length) host = host.parentElement;
    for (const fn of host.listeners.get('click')) fn({ target: { closest: (sel) => (sel === '[data-review-hydrate-retry]' ? button : null) } });
}

test('a Continue lookup sent before the press cannot re-enable it when an eligible answer lands', async () => {
    const id = 'share-continue-press';
    const f = taskCard(id, stored(id, { continuation_offer: offer }));
    try {
        f.stopped();  // the terminal reads the offer once
        await drain();
        await f.settle(0);
        assert.equal(f.button()?.textContent, 'Continue');
        f.card.querySelector('[data-live-disclosure]').click();  // the open card reads its stored detail
        await drain();
        assert.equal(f.gets.length, 2);
        f.successor = 'share-successor';
        await f.button().onclick({ stopPropagation() {} });  // the press: the admission
        assert.equal(f.button().textContent, 'Continued');
        await f.settle(1);  // the read sent before the press answers the offer it found
        assert.equal(f.button().textContent, 'Continued', 'an older offer cannot undo a recorded admission');
        assert.equal(f.button().disabled, true);
        // Details stored through the same read apply as ever; a read sent after the press is later state.
        f.detail = stored(id, { continuation_offer: admitted(f.successor) });
        f.card.querySelector('[data-live-disclosure]').click();
        f.card.querySelector('[data-live-disclosure]').click();
        await drain();
        await f.settle(f.gets.length - 1);
        assert.equal(f.button().textContent, 'Continued');
    } finally { finish(f); }
});

test('an offer stated by a read sent before an admission never replaces it; a later read or an unnumbered row may', () => {
    const { prior } = installDom();
    try {
        const root = document.createElement('div');
        const record = { root, groupId: 'epochs', readEpoch: 2 };
        const at = (epoch, claim) => ({ continuation_offer: claim, ...(epoch === undefined ? {} : { [READ_EPOCH]: epoch }) });
        const label = () => root.querySelector('[data-continue-task]')?.textContent;
        syncContinueAction(record, at(2, admitted('next')));
        assert.equal(label(), 'Continued');
        assert.equal(record.admittedAfter, 2);
        syncContinueAction(record, at(1, offer));
        syncContinueAction(record, at(2, offer));
        assert.equal(label(), 'Continued', 'reads sent up to the admission are older than it');
        syncContinueAction(record, at(1, { eligible: false, refusal: 'hard_limit_reached', cause: 'round_limit' }));
        assert.equal(label(), 'Continued', 'no older answer of any kind');
        syncContinueAction(record, at(1, admitted('again')));
        assert.equal(label(), 'Continued', 'an older read naming the admission still says it');
        syncContinueAction(record, at(3, offer));
        assert.equal(label(), 'Continue', 'a read sent after the admission is later state');
        syncContinueAction(record, at(undefined, admitted('final')));
        assert.equal(label(), 'Continued', 'an unnumbered row says what it says');
    } finally { restoreDom(prior); }
});

test('a terminal under open Details reads the task detail once: the Continue lookup and Details are one GET', async () => {
    const id = 'share-terminal-open';
    const f = taskCard(id, running(id));
    try {
        await f.toggle();
        await f.settle(0);  // the open card has read the running record
        f.detail = stored(id, { continuation_offer: offer });
        f.stopped();
        await drain();
        assert.equal(f.gets.length, 2, 'the offer lookup and the settled Details are one read');
        await f.settle(1);
        await drain();
        assert.equal(f.button()?.textContent, 'Continue');
        assert.equal(f.gets.length, 2, 'and the one answer satisfied both');
        assert.equal(f.retry(), null);
    } finally { finish(f); }
});

test('a closed card still looks the offer up, without a Details read', async () => {
    const id = 'share-terminal-closed';
    const f = taskCard(id, stored(id, { continuation_offer: offer }));
    try {
        f.stopped();
        await drain();
        assert.equal(f.card.dataset.expanded, '0');
        assert.equal(f.gets.length, 1);
        await f.settle(0);
        assert.equal(f.button()?.textContent, 'Continue');
        assert.equal(f.gets.length, 1, 'nothing asked for the Details');
        assert.equal(f.retry(), null);
    } finally { finish(f); }
});

test('a lookup joining a snapshot sent before the terminal earns one authoritative read, not a loop', async () => {
    const id = 'share-lookup-older';
    const f = taskCard(id, running(id));
    try {
        await f.toggle();  // Details read of the running record, still in flight
        f.detail = stored(id, { continuation_offer: offer });
        f.stopped();  // the terminal's lookup joins it
        await drain();
        assert.equal(f.gets.length, 1);
        await f.settle(0);  // a running answer cannot say the offer
        await drain();
        assert.equal(f.gets.length, 2, 'one authoritative read follows');
        await f.settle(1);
        await drain();
        assert.equal(f.button()?.textContent, 'Continue');
        assert.equal(f.gets.length, 2);
    } finally { finish(f); }
});

test('Details first, then the census drops the work: the census joins that read and an older answer earns one more', async () => {
    const id = 'share-details-then-census';
    const f = taskCard(id, running(id));
    try {
        f.census(1);
        await f.toggle();  // the Details read of the running record is in flight
        f.detail = done(id);
        f.census(null);
        await drain();
        assert.equal(f.gets.length, 1, 'the census joins the Details read for this attempt');
        await f.settle(0);  // the running snapshot cannot settle the card
        await until(() => f.gets.length === 2, 'one authoritative read follows');
        await f.settle(1);
        await until(f.finished, 'the settled read finishes the card');
        assert.equal(f.retry(), null);
        assert.equal(f.gets.length, 2);
    } finally { finish(f); }
});

test('Details first, then the census drops the work, and the one read fails: one Retry, never beside a final', async () => {
    const id = 'share-details-then-census-failed';
    const f = taskCard(id, running(id));
    try {
        f.census(1);
        await f.toggle();
        f.detail = done(id);
        f.census(null);
        await drain();
        for (let i = f.gets.length - 1; i >= 0; i -= 1) await f.settle(i, i === 0);  // the earliest read fails
        await drain();
        assert.ok(!(f.finished() && f.retry()), 'a stale Retry beside a valid final');
        assert.ok(f.retry(), 'the failed read offers its Retry');
        const before = f.gets.length;
        pressRetry(f);
        await until(() => f.gets.length === before + 1, 'Retry reads once');
        await f.settle(f.gets.length - 1);
        await until(() => f.retry() === null, 'a success clears the failure');
        f.census(null);  // the card was never told the work ended: the next snapshot asks again
        await until(() => f.gets.length === before + 2, 'the census reads once more');
        await f.settle(f.gets.length - 1);
        await until(f.finished, 'the answer settles the card');
        assert.equal(f.retry(), null);
    } finally { finish(f); }
});

test('the census read of a newer attempt is a read of its own', async () => {
    const id = 'share-attempts';
    const f = taskCard(id, running(id));
    try {
        f.census(1);
        await f.toggle();  // attempt 1 is in flight
        f.detail = done(id, { task_attempt: 2 });
        f.census(2);
        f.census(null);
        await drain();
        assert.equal(f.gets.length, 2, 'a read of attempt 1 cannot answer attempt 2');
    } finally { finish(f); }
});

test('a read sent before a newer one that already answered speaks for no one: its late error shows no Retry', async () => {
    const id = 'share-superseded';
    const f = taskCard(id, stored(id, { continuation_offer: offer }));
    try {
        f.stopped();
        await drain();
        await f.settle(0);
        f.card.querySelector('[data-live-disclosure]').click();  // Details: a read in flight
        await drain();
        f.successor = 'share-superseded-next';
        f.detail = stored(id, { continuation_offer: admitted(f.successor) });  // the press is admitted in the store
        await f.button().onclick({ stopPropagation() {} });
        // The card's own chat reads the record now (work_portal.js); the stub's root does not bubble the press to it.
        for (const fn of document.byId.get('chat-messages').listeners.get('ouro:task-continued') || []) {
            fn({ detail: { taskId: id, successorId: f.successor } });
        }
        await drain();
        assert.equal(f.gets.length, 3, 'the press asked for a read of its own');
        await f.settle(2);  // the press's read, sent after the Details read, answers first
        await f.settle(1, true);  // the Details read fails afterwards
        assert.equal(f.retry(), null, 'a late failure of an older read leaves no Retry beside the newer answer');
        assert.equal(f.button().textContent, 'Continued');
    } finally { finish(f); }
});

// The same silence for the other way a card moves on: the census or a real retry names a newer attempt while a
// read of the old one is still in flight. Its answer belongs to no one, whoever asks, and it never owes a GET.
test('a read of a retired attempt speaks for no one: its late error leaves no Retry and asks for nothing more', async () => {
    const id = 'share-retired-attempt';
    const f = taskCard(id, running(id));
    try {
        f.census(1);
        await f.toggle();                       // Details: the read of attempt 1 is in flight
        assert.equal(f.gets.length, 1);
        f.detail = running(id, { task_attempt: 2 });
        f.census(2);                            // a real retry: this card is attempt 2 now
        await drain();
        await f.settle(0, true);                // the attempt-1 read fails late
        await drain();
        assert.equal(f.retry(), null, 'a retired attempt\'s failure is not this card\'s Retry');
        assert.equal(f.gets.length, 1, 'and it earns no read of its own');
    } finally { finish(f); }
});

// The census-first order applies a proved cancellation with one read; Details-first joins that same read, so the
// fact it carries (cancel_state pending) must satisfy it too, not ask for a second GET of the same task.
test('a cancellation the joined read already proved reaches the card without a second GET', async () => {
    const id = 'share-cancel-join';
    const f = taskCard(id, running(id, { cancel_state: 'pending' }));
    try {
        f.census(1);
        await f.toggle();                       // Details: the read of the cancelling task is in flight
        f.census(null);                         // the census drops the work: it joins that same read
        await drain();
        assert.equal(f.gets.length, 1, 'the census joins the Details read for this attempt');
        await f.settle(0);
        await until(() => f.card.querySelector('.chat-live-phase')?.textContent === 'Cancelling…',
            'the proved cancellation reaches the card');
        assert.equal(f.gets.length, 1, 'a fact the answer already carries needs no second read');
        assert.equal(f.finished(), false, 'a pending cancellation is not a final');
    } finally { finish(f); }
});

// A read is not a snapshot of the moment it was sent: its GET answers from the store as it is now. So a read sent
// while the card showed attempt 1 can truthfully carry attempt 2's stored record — the newer attempt's own
// evidence. The card takes it (rl-20261121T160100: a response naming the current attempt must stay usable), and
// that answered read owes nothing more. `liveRoot` answers each held GET from the store as it is when settled.
function liveRoot(taskId) {
    const f = { detail: running(taskId), gets: [], hold: true };
    const { prior, mount } = installDom(async (url) => {
        if (String(url) === `/api/tasks/${taskId}`) {
            const get = { settle: null, fail: false };
            f.gets.push(get);
            if (f.hold) await new Promise((resolve) => { get.settle = resolve; });
            return { ok: true, json: async () => f.detail };
        }
        if (String(url).startsWith('/api/chat/history')) return { ok: true, json: async () => ({ messages: [], window: { complete: true } }) };
        return { ok: true, json: async () => ({ active_direct_turns: [] }) };
    });
    const handlers = new Map();
    let instance;
    f.close = () => { instance?.destroy(); restoreDom(prior); };
    instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, chatId: 1, idPrefix: 'chat', mountEl: mount,
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    handlers.get('chat')({ chat_id: 1, role: 'assistant', is_progress: true, task_id: taskId, ts: TS, content: 'Checking', narration: true });
    f.card = walkCard(globalThis.document.byId.get('chat-messages'), taskId);
    f.census = (attempt) => instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
        active_chat_activities: [{ activity_id: taskId, chat_id: 1, kind: 'managed_task', phase: 'running', detached: false,
            can_resume: false, cancelable: true, started_at: 1795000000, task_attempt: attempt }] });
    f.stopped = () => handlers.get('log')({ chat_id: 1, data: { type: 'task_done', task_id: taskId, ts: TS,
        status: 'completed', reason_code: 'author_stop', outcome_axes: STOPPED } });
    f.settle = (index, fail = false) => { f.gets[index].fail = fail; f.gets[index].settle(); return drain(); };
    f.toggle = async () => { f.card.querySelector('[data-live-disclosure]').click(); await drain(); };
    f.button = () => f.card.querySelector('[data-continue-task]');
    f.retry = () => f.card.querySelector('[data-review-hydrate-retry]');
    return f;
}

test('a read sent for the retired attempt whose answer names the current attempt reaches the card', async () => {
    const id = 'share-current-evidence';
    const f = liveRoot(id);
    try {
        await f.toggle();                       // Details: the read sent while attempt 1 was shown
        assert.equal(f.gets.length, 1);
        f.detail = running(id, { task_attempt: 2 });
        f.census(2);                            // a real retry: this card is attempt 2 now
        await drain();
        f.stopped();                            // attempt 2's Stop settles through the card's own frames
        await drain();
        const asked = f.gets.length;            // the frame naming attempt 2 may ask its own read once
        assert.ok(asked === 1 || asked === 2, `the current attempt owes at most one read of its own, got ${asked}`);
        f.detail = stored(id, { task_attempt: 2, continuation_offer: offer });
        await f.settle(0);                      // the retired read answers with the CURRENT attempt's record
        assert.equal(f.button()?.textContent, 'Continue', 'what it truthfully names as current is evidence');
        assert.equal(f.retry(), null, 'a usable success leaves no failure word');
        assert.equal(f.gets.length, asked, 'the accepted answer earns no read of its own');
        for (let i = 1; i < f.gets.length; i += 1) await f.settle(i);
        assert.equal(f.gets.length, asked, 'nor does its settled sibling');
    } finally { finish(f); }
});

// The allowance is bounded by the fact the answer states, not by the moment it was sent: a response naming the
// retired attempt (or naming none) still speaks for no one. Its Stop offer must not reopen the card, and the
// still-owed detail is asked for once more by the frame that needs it — never by the retired answer itself.
test('an answer naming the retired attempt stays silent: no late offer on the card, one ask for the owed detail', async () => {
    const id = 'share-retired-offer';
    const f = taskCard(id, running(id));
    try {
        await f.toggle();
        f.detail = running(id, { task_attempt: 2 });
        f.census(2);
        await drain();
        f.stopped();
        await drain();
        f.detail = stored(id, { continuation_offer: offer });  // attempt 1: the card's retired own record
        await f.settle(0);
        assert.equal(f.button(), null, 'the retired attempt\'s offer does not reach the card');
        assert.equal(f.retry(), null, 'nor does its retired success fabricate a failure');
        for (let i = 1; i < f.gets.length; i += 1) await f.settle(i);  // the current frame's own ask, same retired answer
        assert.equal(f.button(), null, 'an answer still naming attempt 1 is evidence for no one either');
        await drain();
        const seen = f.gets.length;
        await drain();
        assert.ok(seen <= 2, `silence asks at most the one read owed to the current attempt, saw ${seen}`);
        assert.equal(f.gets.length, seen, 'a silent answer never breeds a read chain');
        assert.equal(f.button(), null);
    } finally { finish(f); }
});

// ── The child's two settle readers join the card's one read ─────────────────────────────────────────────
// A root's terminal and a complete membership census reconcile each open child's detail. Since R10B their
// answers become handover facts for the child's card, so the same attempt must go through the card's read
// (`readCardDetail`): a Details GET in flight is joined, and two GETs of one attempt can no longer answer with
// different fates — a stale Retry never sits over a Done the other reader proved.
/** Root card with one open subagent child; every GET of the child is held until the test settles it. */
function childPair(rootId, childId, childDetail, chatId = 1, history = null) {
    const f = { childDetail, gets: [], hold: true, missing: false };
    const { prior, mount } = installDom(async (url) => {
        if (String(url) === `/api/tasks/${childId}`) {
            const get = { settle: null, fail: false };
            f.gets.push(get);
            if (f.hold) await new Promise((resolve) => { get.settle = resolve; });
            if (get.fail) return { ok: false, status: 500, json: async () => ({}) };
            if (f.missing) return { ok: false, status: 404, json: async () => ({ error: 'missing' }) };
            return { ok: true, json: async () => f.childDetail };
        }
        if (String(url).startsWith('/api/chat/history')) {
            const cursor = new URL(String(url), 'http://local').searchParams.get('cursor');
            const page = history?.(cursor) || { messages: [], window: { complete: true } };
            return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, ...page }) };
        }
        if (String(url).startsWith('/api/tasks/')) return { ok: false, status: 404, json: async () => ({ error: 'missing' }) };
        return { ok: true, json: async () => ({ active_direct_turns: [] }) };
    }, { timelineText: Boolean(history) });
    const handlers = new Map();
    let instance;
    f.close = () => { instance?.destroy(); restoreDom(prior); };
    try {
        instance = createChatInstance({
            ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
            updateUnreadBadge() {}, chatId, idPrefix: 'chat', mountEl: mount, asPanel: Boolean(history),
            stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
                isCurrent: () => true, apply() {} },
        });
        handlers.get('chat')({ chat_id: chatId, role: 'assistant', is_progress: true, task_id: rootId, ts: TS,
            content: 'Root working', narration: true, cancelable: true });
        handlers.get('chat')({ chat_id: chatId, role: 'assistant', is_progress: true, task_id: childId, ts: TS,
            content: 'child working', subagent_task_id: childId, parent_task_id: rootId,
            delegation_role: 'subagent', subagent_role: 'reader', subagent_event: 'running' });
    } catch (error) { f.close(); throw error; }
    const messages = globalThis.document.byId.get('chat-messages');
    const childCard = walkCard(messages, childId);
    f.refresh = () => instance.refreshHistory({ revision: 1 });
    f.older = async () => {
        messages.scrollTop = 0;
        for (const handler of messages.listeners.get('wheel')) handler({ type: 'wheel', deltaY: -1 });
        for (const handler of messages.listeners.get('scroll')) handler({});
        await drain();
    };
    const deep = (el, sel) => el?.querySelector?.(sel)
        || (el?.children || []).reduce((hit, kid) => hit || deep(kid, sel), null);
    f.deep = sel => deep(childCard, sel);
    f.child = () => childCard;
    f.phase = () => deep(childCard, '[data-live-phase]')?.textContent || '';
    f.childRetry = () => deep(childCard, '[data-review-hydrate-retry]');
    f.chatChild = data => handlers.get('chat')({ chat_id: chatId, task_id: childId,
        subagent_task_id: childId, parent_task_id: rootId, root_task_id: rootId,
        delegation_role: 'subagent', subagent_role: 'reader', ...data });
    f.toggleChild = async () => { deep(childCard, '[data-live-disclosure]').click(); await drain(); };
    f.rootStopped = () => handlers.get('log')({ chat_id: chatId, data: { type: 'task_done', task_id: rootId,
        status: 'completed', reason_code: 'author_stop', outcome_axes: STOPPED, ts: TS } });
    f.childDone = data => handlers.get('log')({ chat_id: chatId, data: { type: 'task_done', task_id: childId, ...data } });
    f.censusRootOnly = () => instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
        ...projection(chatId, [work({ activity_id: rootId, chat_id: chatId, started_at: 1795000000 })]),
        active_chat_activities: [{ activity_id: rootId, chat_id: chatId, kind: 'managed_task', phase: 'running',
            detached: false, can_resume: false, cancelable: true, started_at: 1795000000, task_attempt: 1 }] });
    f.settle = (index, fail = false) => { f.gets[index].fail = fail; f.gets[index].settle(); return drain(); };
    return f;
}

test('a terminal root settles its open child through the child\'s one read: joining Details, one GET proves Done', async () => {
    const root = 'pair-root-terminal', kid = 'pair-child-shared';
    const f = childPair(root, kid, running(kid));
    try {
        await f.toggleChild();                  // the child's Details read is in flight
        assert.equal(f.gets.length, 1);
        f.rootStopped();                        // the root's terminal reconciles the open child
        await drain();
        assert.equal(f.gets.length, 1, 'the reconciliation joins the Details read of the same attempt');
        f.childDetail = done(kid);
        await f.settle(0);                      // the one answer carries the child's terminal
        await until(() => f.child().dataset.finished === '1' || f.phase() === 'Done',
            'the settled child shows its terminal');
        assert.equal(f.childRetry(), null, 'no stale Retry sits over the proved Done');
        assert.equal(f.gets.length, 1, 'and the settled fact earns no further read');
    } finally { finish(f); }
});

test('an absent child\'s membership read joins its open Details read; the shared 404 still proves absence', async () => {
    const root = 'pair-census-root', kid = 'pair-child-absent';
    const f = childPair(root, kid, running(kid));
    try {
        await f.toggleChild();                  // the child's Details read is in flight
        assert.equal(f.gets.length, 1);
        f.missing = true;                       // from here every read of the child is a confirmed 404
        f.censusRootOnly();                     // a complete body lists only the root: the child left membership
        await drain();
        assert.equal(f.gets.length, 1, 'the membership reconciliation joins the read in flight for this attempt');
        await f.settle(0);
        await until(() => f.deep('[data-live-phase]')?.hidden === true,
            'the proved absence reaches the child\'s card as it did through its own read');
        assert.equal(f.childRetry(), null, 'a genuine 404 is not a failed read: no Retry');
        assert.equal(f.gets.length, 1, 'and the shared answer asks for nothing more this round');
    } finally { finish(f); }
});

const REFUSAL = "The provider's content filter stopped this request";
const TIMEOUT = 'The provider reported a server timeout.';
const REQUIRED_BOOK = "The next request, with the development handbook this task requires, does not fit this model's window; it was not sent.";
const failedChild = (id, incident, attempt = 0, reason = 'provider_unavailable') => ({
    task_id: id, task_attempt: attempt, status: 'failed', reason_code: reason,
    updated_at: '2026-11-18T09:00:02Z',
    completion_notice: { provider_incident: incident },
    error: 'Independent diagnostic.', trace_summary: 'A separate trace.',
});
const partialChildAnswer = {
    role: 'assistant', terminal_origin: 'model_final', task_attempt: 0,
    ts: '2026-11-18T09:00:01Z', content: 'I catalogued one sample.', markdown: true,
    row_address: 'row:1@2026-11-18T09:00:01Z#012345abcdef', delivery_id: 'final:pair-child-failed:partial',
};
const childActivity = f => f.deep('[data-live-activity]')?.textContent || '';
const childRows = f => [...f.deep('[data-live-timeline]').children]
    .filter(row => row.classList?.contains('chat-live-line'));
function assertSavedChildAddress(f, answer = partialChildAnswer) {
    assert.equal(f.deep('[data-live-disclosure]').getAttribute('aria-expanded'), 'true');
    const rows = childRows(f).filter(row => row.dataset.rowAddress === answer.row_address);
    assert.equal(rows.length, 1, 'open Details has one row at the report’s original address');
    assert.equal(rows[0].dataset.workReplyRow, 'assistant');
    return rows[0];
}

const failures = [['provider_unavailable', REFUSAL], ['context_capacity', REQUIRED_BOOK], ['context_capacity', undefined]];
const failureLine = (reason, incident) => incident || taskReasonPhrase(reason);
for (const [reason, incident] of failures) for (const stale of [false, true]) {
    test(`Retry reads a child failure only for the card's attempt (${reason}, incident=${Boolean(incident)}, stale=${stale})`, async () => {
        const kid = 'pair-child-failed';
        const payload = failedChild(kid, incident, stale ? 1 : 0, reason);
        if (!incident) { delete payload.completion_notice; delete payload.error; }
        const f = childPair('pair-root-failed', kid, { ...payload, result: partialChildAnswer.content });
        try {
            f.chatChild(partialChildAnswer);
            assert.equal(f.phase(), 'Done', 'the report is present before the terminal fact');
            if (!incident) f.chatChild({ task_id: kid, task_attempt: 0, status: 'failed', error: 'Earlier raw diagnostic.',
                role: 'system', is_progress: true, narration: false, system_type: 'subagent_terminal_notice',
                subagent_event: 'failed', ts: '2026-11-18T09:00:02Z' });
            const before = incident ? 'Done' : 'Stopped';
            await f.toggleChild();
            await until(() => f.gets.length === 1, 'Details reads once');
            await f.settle(0, true);
            await until(() => Boolean(f.childRetry()), 'the failed read shows Retry');
            assert.equal(f.phase(), before, 'transport failure is not a task outcome');
            if (!incident) assert.equal(childActivity(f), 'Earlier raw diagnostic.');
            pressRetry({ retry: f.childRetry });
            await until(() => f.gets.length === 2, 'Retry reads once');
            await f.settle(1);
            await until(() => f.childRetry() === null, 'the successful GET retires Retry');
            assert.equal(f.phase(), stale ? before : 'Stopped');
            assertSavedChildAddress(f);
            if (!stale) {
                assert.equal(childActivity(f), failureLine(reason, incident));
                assert.equal(f.deep('[data-live-activity]').dataset.lead, undefined);
            } else assert.ok(!childActivity(f).includes(failureLine(reason, incident)));
        } finally { finish(f); }
    });
}

for (const copied of [false, true]) for (const label of [null, 'Stopped', 'Done']) {
    test(`Details recovers a child report with ${copied ? 'a proven copy' : 'a distinct result'}${label ? ` after a sparse ${label} frame` : ''}`, async () => {
        const kid = 'pair-child-failed', root = 'pair-root-failed';
        const storedResult = copied ? partialChildAnswer.content : 'Recovered report unavailable in chat.';
        const good = label === 'Done', phase = good ? 'done' : 'cancelled', authorPresent = !good || copied;
        const detail = { ...(good ? done(kid, {task_attempt: 0, trace_summary: 'A separate trace.'}) : failedChild(kid, REFUSAL)), result: storedResult,
            ...(copied ? { copied_final_delivery_id: partialChildAnswer.delivery_id } : {}) };
        const { content, ...authorship } = partialChildAnswer;
        const answer = { ...authorship, row_address: partialChildAnswer.row_address.replace('row:1@', 'row:2@'),
            history_id: 'chat:800', history_position: { source: 'chat:rotation-1', offset: 800 }, text: content,
            task_id: kid, subagent_task_id: kid, parent_task_id: root, root_task_id: root,
            delegation_role: 'subagent', subagent_role: 'reader' };
        const f = childPair(root, kid, detail, 2, cursor => {
            const i = cursor ? Number(cursor.split(':')[1]) : 0;
            const offset = i === 0 ? 900 : 800 - i;
            const marker = { role: 'assistant', text: `Message on page ${i}`, history_id: `chat:${offset}`,
                history_position: { source: 'chat:rotation-1', offset }, ts: i === 0 ? '2026-11-18T09:00:03Z' : TS };
            const next = i < 4 ? `before:${i + 1}` : null;
            return { messages: [i === 1 && authorPresent ? answer : marker], page_cursor: `page:${i}`, next_cursor: next,
                has_more: next !== null, window: { complete: next === null, truncated_by: next ? ['quota'] : [] } };
        });
        const says = (text) => childRows(f).filter(line => line.textContent.includes(text));
        try {
            assert.equal((await f.refresh()).painted, true);
            await f.older();
            if (authorPresent) assert.equal(f.phase(), 'Done', 'only the authored final arrived; the failure notice was missed');
            if (label) {
                const { result, trace_summary, error, copied_final_delivery_id, ...facts } = detail;
                f.childDone({ ...facts, outcome_final: true, outcome_phase: phase, ts: '2026-11-18T09:00:04Z' });
                assert.equal(f.phase(), label);
                if (!good) assert.equal(childActivity(f), REFUSAL);
            }
            await f.toggleChild();
            const authored = authorPresent ? assertSavedChildAddress(f, answer) : null;
            await until(() => f.gets.length === 1, 'Details reads the child once');
            await f.settle(0);
            const hostRow = row => row !== authored && row.classList.contains(phase) && row.querySelector('[data-live-line-toggle]');
            await until(() => f.phase() === (label || 'Stopped') && childRows(f).some(hostRow), 'the same-attempt GET adds expandable details');
            if (!good) assert.equal(childActivity(f), REFUSAL);
            const timeline = f.deep('[data-live-timeline]');
            const host = childRows(f).find(hostRow);
            timeline.listeners.get('click')[0]({
                target: { closest: selector => selector === '.chat-live-line.expandable' ? host : null }, stopPropagation() {},
            });
            assert.match(host.textContent, /A separate trace\./);
            assert.deepEqual(says(content), authorPresent ? [authored] : [], 'the original report keeps its address when present');
            if (!copied) {
                assert.deepEqual(says(storedResult), [host], 'the unmarked saved result also appears');
                return;
            }
            for (const node of [f.child(), ...f.child().querySelectorAll('*')]) {
                node.getBoundingClientRect = () => ({ top: 1000, bottom: 1020, left: 0, right: 100, width: 100, height: 20 });
            }
            for (let n = 0; n < 3; n += 1) await f.older();
            assert.equal(authored.isConnected, false, 'the page carrying the authored report was released');
            assert.deepEqual(says(content), [host], 'the saved GET copy returns in the recovered failure');
            assert.equal(host.dataset.expanded, '1');
            assert.match(host.textContent, /A separate trace\./);
            assert.equal(f.gets.length, 1, 'the copy returns without another detail read');
        } finally { finish(f); }
    });
}

// A child can close on its task_done alone, its notice missed: the one read of its record then brings the report, and can name another ending.
// The report reaches the line either way. The later-dated ending is the card's, save a proof of delivery, which no date undoes.
const CUT_SHORT = { status: 'failed', reason_code: 'finalization_incomplete',
    outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed', reason_code: 'finalization_incomplete' } } };
const UNSENT = { ...OK, objective: { ...OK.objective, warning: 'terminal_delivery_exhausted', warnings: ['terminal_delivery_exhausted'] } };
for (const [name, was, shown, saved, words, ends] of [
    ['a delivery that ran out', 'Done', {},
        { outcome_axes: UNSENT, terminal_delivery: { state: 'exhausted', preserved_path: '/saved/final.md' } },
        /a copy of the answer is saved at \/saved\/final\.md/, { newer: 'Done with warnings', older: 'Done' }],
    ['a cut-short answer proven delivered', 'Stopped', CUT_SHORT,
        { ...CUT_SHORT, terminal_origin: 'model_final', finalization_recovery: { cause: 'worker_crash', answer: 'delivered', attempt: 1, delivery_bound: true } },
        /The answer was delivered\./, { newer: 'Done', older: 'Done' }],
    ['warnings the record does not state', 'Done with warnings', { outcome_axes: { ...OK, objective: { status: 'best_effort' } } }, {},
        /A separate trace\./, { newer: 'Done', older: 'Done with warnings', undated: 'Done with warnings' }],
]) for (const [date, end] of Object.entries(ends)) {
    test(`a closed child takes its record's report, and its ending by date: ${name}, ${date} record`, async () => {
        const kid = 'pair-child-closed', report = 'Recovered report unavailable in chat.';
        const updated_at = { newer: '2026-11-18T09:00:06Z', older: '2026-11-18T09:00:02Z' }[date];
        const f = childPair('pair-root-closed', kid, { ...done(kid), ...saved, result: report, trace_summary: 'A separate trace.', updated_at }, 2, () => null);
        const says = () => childRows(f).filter(line => line.textContent.includes(report));
        try {
            f.childDone({ ...done(kid), ...shown, ts: '2026-11-18T09:00:04Z' });
            assert.equal(f.phase(), was);
            await f.toggleChild();
            await until(() => f.gets.length === 1, 'Details reads the child once');
            await f.settle(0);
            await until(() => says().length > 0, 'the report only the record holds reaches the line');
            assert.equal(f.phase(), end);
            if (end !== was) assert.equal(childActivity(f), report, 'the collapsed line leaves the earlier ending with it');
            const [host] = says();
            f.deep('[data-live-timeline]').listeners.get('click')[0]({
                target: { closest: selector => selector === '.chat-live-line.expandable' ? host : null }, stopPropagation() {},
            });
            for (const said of [words, /A separate trace\./]) assert.match(host.textContent, said);
            assert.equal(childRows(f).length, 1, 'one line says the ending, the report and the trace');
            assert.equal(f.gets.length, 1, 'and nothing more is read');
        } finally { finish(f); }
    });
}

for (const [reason, incident] of failures) for (const reportFirst of [true, false]) {
    test(`a published child cause survives another delivery of its report (${reason}, incident=${Boolean(incident)}, reportFirst=${reportFirst})`, async () => {
        const kid = 'pair-child-failed';
        const f = childPair('pair-root-failed', kid, running(kid, { task_attempt: 0 }));
        try {
            if (reportFirst) f.chatChild(partialChildAnswer);
            f.chatChild({ ...failedChild(kid, incident, 0, reason), role: 'system', is_progress: true, narration: false,
                system_type: 'subagent_terminal_notice', subagent_event: 'failed', ts: '2026-11-18T09:00:02Z',
                content: 'Subagent failed.' });
            f.chatChild(partialChildAnswer);
            f.chatChild(partialChildAnswer);
            assert.equal(f.phase(), 'Stopped');
            assert.equal(childActivity(f), failureLine(reason, incident));
            assert.equal(f.deep('[data-live-activity]').dataset.lead, undefined);
            f.hold = false;
            await f.toggleChild();
            const report = assertSavedChildAddress(f);
            assert.ok(childRows(f).some(row => row !== report && row.classList.contains('cancelled')
                && row.classList.contains('expandable')), 'the separate failure line offers Details');
        } finally { finish(f); }
    });
}

test('a failed timeout without a report displays the typed cause', () => {
    const kid = 'pair-child-timeout';
    const f = childPair('pair-root-timeout', kid, {});
    try {
        f.chatChild({ ...failedChild(kid, TIMEOUT), role: 'system', is_progress: true, narration: false,
            system_type: 'subagent_terminal_notice', subagent_event: 'failed', ts: '2026-11-18T09:00:02Z',
            content: 'Subagent failed.' });
        assert.equal(f.phase(), 'Stopped');
        assert.equal(childActivity(f), TIMEOUT);
    } finally { finish(f); }
});

const FILES_UNAVAILABLE = 'Some result files are missing or could not be preserved.';
const resultWithoutFiles = kid => done(kid, { task_attempt: 0, result: partialChildAnswer.content,
    error: '', trace_summary: 'A separate trace.', artifact_status: 'failed', updated_at: '2026-11-18T09:00:02Z' });

test('Retry shows why a completed child ends with warnings without replacing the report or its Reply address', async () => {
    const kid = 'pair-child-failed';
    const payload = resultWithoutFiles(kid);
    const f = childPair('pair-root-files', kid, payload);
    try {
        f.chatChild(partialChildAnswer);
        assert.equal(f.phase(), 'Done');
        await f.toggleChild();
        await until(() => f.gets.length === 1, 'Details reads once');
        await f.settle(0, true);
        await until(() => Boolean(f.childRetry()), 'a failed read shows Retry');
        assert.equal(f.phase(), 'Done', 'a failed GET is not an artifact failure');
        pressRetry({ retry: f.childRetry });
        await until(() => f.gets.length === 2, 'Retry reads once');
        await f.settle(1);
        await until(() => f.childRetry() === null, 'the successful GET retires Retry');
        assert.equal(f.phase(), 'Done with warnings');
        assert.equal(childActivity(f), FILES_UNAVAILABLE);
        f.chatChild({ ...payload, role: 'system', is_progress: true, subagent_event: 'completed',
            system_type: 'subagent_terminal_notice', ts: payload.updated_at });
        f.chatChild(partialChildAnswer);
        assert.equal(childActivity(f), FILES_UNAVAILABLE, 'neither repeated ending nor report hides the cause');
        assertSavedChildAddress(f);
    } finally { finish(f); }
});

test('only a child whose files alone were lost selects the translatable file cause', () => {
    const kid = 'child-files', info = { parentId: 'root-files', role: 'reader' };
    const completion = resultWithoutFiles(kid);
    const live = facts => summarizeChatLiveEvent({ ...facts, is_progress: true, subagent_task_id: kid,
        subagent_event: 'completed', system_type: 'subagent_terminal_notice' });
    const replay = facts => summarizeChatLiveEvent({ ...terminalChildFrame(kid, info, facts), is_progress: true });
    for (const view of [live(completion), replay(completion), live({ ...completion, artifact_status: undefined,
        outcome_axes: { ...OK, artifacts: { status: 'missing' } } })]) {
        assert.equal(view.phase, 'warn');
        assert.equal(view.activityPreview, FILES_UNAVAILABLE);
        assert.ok(view.fullOutput.includes(completion.result));
        assert.ok(view.fullOutput.includes(completion.trace_summary));
        assert.equal(view.fullBody.split(FILES_UNAVAILABLE).length, 2, 'Details names the cause once');
    }
    const saved = live({ ...completion, artifact_bundle: { status: 'ready' } });
    assert.equal(saved.phase, 'done');
    assert.equal(saved.activityPreview, completion.result);
    assert.doesNotMatch(saved.fullBody, /result files are missing/);
    const independentlyFailed = live({ ...completion, status: 'failed', outcome_axes: { execution: { status: 'failed' } } });
    assert.equal(independentlyFailed.phase, 'cancelled');
    assert.equal(independentlyFailed.childFailure, null, 'execution failure does not borrow the artifact warning');
    assert.ok(independentlyFailed.fullBody.includes(FILES_UNAVAILABLE));
    const incident = live({ ...completion, ...failedChild(kid, REFUSAL) });
    assert.equal(incident.activityPreview, REFUSAL);
    assert.ok(incident.fullBody.includes('Independent diagnostic.'));
    const source = live(completion).childFailure.source;
    const old = currentPayload();
    try {
        applyPayload({ language: 'ru', entries: { 'code:task.cause.artifacts_unavailable': {
            source: FILES_UNAVAILABLE, text: 'Не удалось сохранить часть файлов.', provenance: 'owner' } } });
        assert.equal(childFailureText(source), 'Не удалось сохранить часть файлов.');
    } finally { applyPayload(old || { language: 'en' }); }
});
