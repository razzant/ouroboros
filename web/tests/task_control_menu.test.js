// S3 (Q2/HQ1): the shared three-action task stop/hurry control — exact owner
// wording, action gating around a pending cancel, stable hurry request-id
// reuse, and the no-chat-bubble contract pinned at source for both surfaces.

import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';

import {
    ACTION_FINALIZE,
    ACTION_HURRY,
    ACTION_PAUSE,
    ACTION_RESUME,
    ACTION_STOP_EARLIER,
    ACTION_STOP_NOW,
    TASK_CONTROL_LABELS,
    TASK_CONTROL_TRIGGER_LABEL,
    closeExpiredAction,
    heldWorkFacts,
    hurryRequestId,
    hurryTaskAction,
    isRootTaskRow,
    pauseTaskAction,
    requestHurry,
    requestStop,
    requestStopAll,
    resumeAcceptedWords,
    resumeEligible,
    resumeTaskAction,
    stopPolicyFor,
    taskControlActions,
    taskControlBusy,
    taskControlTriggerLabel,
} from '../modules/task_control_menu.js';
import { ownerHurryProjection, summarizeChatLiveEvent, taskSoftStopPending } from '../modules/log_events.js';
import { applyPayload, currentPayload, flushMisses, pendingMisses, setMissTransport, tx } from '../modules/i18n.js';

const chat = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8');
const activity = readFileSync(new URL('../modules/activity.js', import.meta.url), 'utf8');
const menuSrc = readFileSync(new URL('../modules/task_control_menu.js', import.meta.url), 'utf8');
const workSrc = readFileSync(new URL('../modules/work_status.js', import.meta.url), 'utf8');

// --- the frozen owner dropdown (Q2/HQ1) ---

test('the dropdown offers exactly the owner-decided actions, in order', () => {
    // Q2/HQ1 froze Wrap up / Hurry up / Stop now; owner Batch4 (5A) added the
    // whole-tree Pause beside them, before the hard stop.
    assert.deepEqual(taskControlActions(), [ACTION_FINALIZE, ACTION_HURRY, ACTION_PAUSE, ACTION_STOP_NOW]);
    assert.equal(TASK_CONTROL_LABELS[ACTION_FINALIZE], 'Wrap up');
    assert.equal(TASK_CONTROL_LABELS[ACTION_HURRY], 'Hurry up');
    assert.equal(TASK_CONTROL_LABELS[ACTION_PAUSE], 'Pause');
    assert.equal(TASK_CONTROL_LABELS[ACTION_STOP_NOW], 'Stop now');
    // A held Continue's earlier attempt has its own Stop.
    assert.equal(TASK_CONTROL_LABELS[ACTION_STOP_EARLIER], 'Stop earlier attempt');
    // A paused member never offers a second Pause; Resume only where its work's Resume control asks for it.
    assert.deepEqual(taskControlActions({ budgetPaused: true }), [ACTION_STOP_NOW]);
    assert.deepEqual(taskControlActions({ budgetPaused: true, resume: true }), [ACTION_RESUME, ACTION_STOP_NOW]);
    assert.equal(stopPolicyFor(ACTION_PAUSE), '', 'Pause is not a stop');
});

test('Pause retries an unknown answer with the same id, then a new action gets a fresh id', async () => {
    const calls = [];
    const toasts = [];
    const pause = async (id, requestId) => {
        calls.push([id, requestId]);
        if (calls.length === 1) throw new Error('response lost');
        return { ok: true, state: calls.length === 2 ? 'requested' : 'paused' };
    };
    const toast = (text, kind) => toasts.push([text, kind]);
    assert.equal(await pauseTaskAction('root-1', { pause, toast }), false);
    assert.equal(await pauseTaskAction('root-1', { pause, toast }), true);
    await resumeTaskAction('root-1', { resume: async () => ({ ok: true }), toast });
    assert.equal(await pauseTaskAction('root-1', { pause, toast }), true);
    assert.equal(calls[0][1], calls[1][1], 'a retry reuses the SAME request id');
    assert.notEqual(calls[1][1], calls[2][1], 'a new owner Pause after Resume is a NEW action');
    assert.match(calls[0][1], /^pause-/);
    // Owner S1: Pause abandons a model answer still awaited; it never promises sent work finishes.
    assert.match(toasts[1][0], /^Pausing: new work is stopped; running work stops at its last saved point\. Reviews already started finish separately\.$/);
    assert.doesNotMatch(toasts[1][0], /already sent|then the tree is saved/);
    assert.match(toasts[3][0], /^Paused: the whole task tree is saved/);
    assert.equal(await pauseTaskAction('root-2', { pause: async () => { throw new Error('cancel_pending'); }, toast }), false);
    assert.match(toasts.at(-1)[0], /^Pause refused: cancel_pending/);
    // Both surfaces reach it through the shared menu, resolved from the anchor.
    assert.match(menuSrc, /anchor\.dataset\?\.id \|\| anchor\.closest\?\.\('\[data-task-id\]'\)/);
});

test("the owner's Pause press declares the owner through the shared client, the same on its retry", async () => {
    const prior = globalThis.fetch;
    const posts = [];
    globalThis.fetch = async (url, init) => {
        posts.push([url, init.method, JSON.parse(init.body)]);
        const latch = posts.length === 1;
        return { ok: true, status: latch ? 202 : 200, json: async () => ({ ok: true, state: 'requested', latch_pending: latch }) };
    };
    try {
        assert.equal(await pauseTaskAction('owner-root', { toast: () => {}, wait: async () => {} }), true);
    } finally { globalThis.fetch = prior; }
    assert.deepEqual(posts.map(([url, method]) => [url, method]),
        [['/api/tasks/owner-root/pause', 'POST'], ['/api/tasks/owner-root/pause', 'POST']]);
    const [[, , body], [, , retry]] = posts;
    assert.match(body.request_id, /^pause-/);
    assert.deepEqual(body, { request_id: body.request_id, actor: 'owner' }, 'the owner declares itself, with no text');
    assert.deepEqual(retry, body, 'completing the same action repeats the same declared press');
});

test('Resume retires an unconfirmed Pause id, but a refused Resume leaves it retryable', async () => {
    const ids = [];
    const pause = async (_id, requestId) => { ids.push(requestId); throw new Error('response lost'); };
    const toast = () => {};
    await pauseTaskAction('uncertain-pause', { pause, toast });
    await resumeTaskAction('uncertain-pause', { resume: async () => { throw new Error('still pausing'); }, toast });
    await pauseTaskAction('uncertain-pause', { pause, toast });
    assert.equal(ids[1], ids[0]);
    await resumeTaskAction('uncertain-pause', { resume: async () => null, toast });
    await pauseTaskAction('uncertain-pause', { pause, toast });
    assert.equal(ids[2], ids[0], 'an unknown Resume response cannot retire the pending Pause');
    await resumeTaskAction('uncertain-pause', { resume: async () => ({ ok: true }), toast });
    await pauseTaskAction('uncertain-pause', { pause, toast });
    assert.notEqual(ids[3], ids[0]);
});

test('tree Resume keeps helpers for selection and source refusals use the server sentence', async () => {
    const seen = [], toast = (text) => seen.push(text);
    await resumeTaskAction('answered', { resume: async () => ({ ok: true, tree_only: true }), toast });
    assert.equal(seen.pop(), 'Resumed. Ouroboros or you choose which subagents continue.');
    const refusal = Object.assign(new Error('pause_source_unreadable'), {
        status: 409,  // a real 4xx answer, as the server sends source refusals
        body: { message: 'Resume refused: Its saved state could not be restored' },
    });
    await resumeTaskAction('saved', { resume: async () => { throw refusal; }, toast });
    assert.equal(seen.pop(), refusal.body.message);
});

test('a null Pause acknowledgement keeps its id; a released replay never claims Pausing', async () => {
    const ids = [];
    const toasts = [];
    const pause = async (_id, requestId) => {
        ids.push(requestId);
        return ids.length === 1 ? null : { ok: true, duplicate: true, state: 'released' };
    };
    const toast = (...args) => toasts.push(args);
    assert.equal(await pauseTaskAction('late-pause', { pause, toast }), false);
    assert.equal(await pauseTaskAction('late-pause', { pause, toast }), true);
    assert.equal(ids[0], ids[1]);
    assert.match(toasts.at(-1)[0], /already resumed/i);
    assert.equal(toasts.at(-1)[1], 'info');
    assert.equal(await pauseTaskAction('late-pause', { pause, toast }), true);
    assert.notEqual(ids[1], ids[2]);
});

test('a durable Pause with a pending queue latch is never reported refused; the same id completes it', async () => {
    const toasts = [];
    const toast = (...args) => toasts.push(args);
    const wait = async () => {};
    const pending = { ok: true, state: 'requested', latch_pending: true, duplicate: false };
    const ids = [];
    const completes = async (_id, requestId) => {
        ids.push(requestId);
        if (ids.length === 2) throw new Error('response lost');
        return ids.length < 3 ? pending : { ok: true, state: 'requested', duplicate: true };
    };
    assert.equal(await pauseTaskAction('latch-1', { pause: completes, toast, wait }), true);
    assert.equal(ids.length, 3);
    assert.equal(new Set(ids).size, 1, 'every completion retry reuses the SAME request id');
    assert.match(toasts.at(-1)[0], /^Pausing: new work is stopped; running work stops at its last saved point/);
    assert.equal(toasts.length, 1);
    // Never confirmed within the bound: still accepted and truthful; the id is kept.
    const stuck = [];
    const always = async (_id, requestId) => { stuck.push(requestId); return pending; };
    assert.equal(await pauseTaskAction('latch-2', { pause: always, toast, wait }), true);
    assert.match(toasts.at(-1)[0], /^Pausing: new work is stopped\. The queue part .* not confirmed yet/);
    assert.doesNotMatch(toasts.at(-1)[0], /refused/i);
    await pauseTaskAction('latch-2', { pause: always, toast, wait });
    assert.equal(new Set(stuck).size, 1, 'the owner\'s next press finishes the SAME action');
});

test('a pending cancel offers ONLY the hard escalation — hurry is never shown then', () => {
    // Q1: the hard stop stays reachable DURING the soft-stop wait as the
    // monotonic escalation of the SAME intent; HQ1: a pending cancel refuses
    // hurry, so the menu does not offer it.
    assert.deepEqual(taskControlActions({ cancelPending: true }), [ACTION_STOP_NOW]);
});

test('stop actions map to the wire stop_policy; hurry is not a stop', () => {
    assert.equal(stopPolicyFor(ACTION_FINALIZE), 'finalize_then_cancel');
    assert.equal(stopPolicyFor(ACTION_STOP_NOW), 'immediate');
    assert.equal(stopPolicyFor(ACTION_HURRY), '');
});

// --- stable request-id reuse (HQ1 idempotent retry) ---

test('hurryRequestId is stable per task and distinct across tasks', () => {
    const first = hurryRequestId('t-1');
    assert.equal(hurryRequestId('t-1'), first, 'a retry reuses the SAME id');
    assert.match(first, /^hurry-/);
    assert.notEqual(hurryRequestId('t-2'), first);
});

test('Hurry distinguishes a lost receipt from admission refusal; retries POST the same ID', async (t) => {
    const prior = globalThis.fetch;
    t.after(() => { globalThis.fetch = prior; });
    const posts = [], notices = [];
    const replies = [
        [503, { ok: false, reason_code: 'mailbox_write_failed' }],
        null, // The connection lost its answer.
        [200, undefined], // HTTP returned; no readable acknowledgement did.
        [409, { ok: false, reason_code: 'cancel_pending', error: 'work is stopping' }],
        [503, { ok: false, reason_code: 'hurry_admission_failed', error: 'task state is unavailable' }],
        [200, { ok: true, duplicate: true }],
    ];
    globalThis.fetch = async (url, init) => {
        posts.push([url, init.method, JSON.parse(init.body)]);
        const reply = replies.shift();
        if (!reply) throw new Error('connection lost');
        const [status, body] = reply;
        return { status, ok: status === 200, json: async () => {
            if (!body) throw new SyntaxError('response cut');
            return body;
        } };
    };
    const press = () => hurryTaskAction('hurry-receipt', { toast: (...notice) => notices.push(notice) });
    for (let i = 0; i < 5; i++) assert.equal(await press(), false);
    assert.equal(await press(), true);
    assert.deepEqual(posts, Array(6).fill(['/api/tasks/hurry-receipt/hurry', 'POST', { request_id: hurryRequestId('hurry-receipt') }]));
    assert.deepEqual(notices, [
        ...Array(3).fill(['Hurry up was not confirmed. Choose Hurry up again to retry the same request.', 'warning']),
        ['Hurry up: refused — work is stopping', 'error'], ['Hurry up: refused — task state is unavailable', 'error'],
        ['Hurry up: already accepted for this task.', 'ok'],
    ]);
});

test('a refused control asks for its own words, and for the server\'s reason only as the server\'s', async (t) => {
    const prior = currentPayload(), priorFetch = globalThis.fetch;
    t.after(() => { globalThis.fetch = priorFetch; applyPayload(prior); flushMisses(); });
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'ru', english: false, revision: 1, entries: { Settings: { text: 'Настройки' } } });
    const refused = (reason) => async () => { throw Object.assign(new Error(reason), { status: 409, body: { error: reason } }); };
    const shown = [];
    const toast = (words, _tone, { translate = true } = {}) => shown.push(translate ? tx(words, '', { said: translate === 'server' ? 'server' : '' }) : words);  // as toast.js lets the overlay read it
    await pauseTaskAction('quill-1', { pause: refused('Settings'), toast });
    await closeExpiredAction('quill-1', 'a'.repeat(64), { close: refused('Settings'), toast });
    await requestStopAll(['quill-1', 'quill-2'], ACTION_STOP_NOW, { stopOne: refused('Quill 7 is busy'), toast });
    let stops = 0;
    await requestStopAll(['quill-1', 'quill-2'], ACTION_STOP_NOW, { stopOne: async () => { if (stops++) await refused('Quill 7 is busy')(); }, toast });
    globalThis.fetch = async () => ({ ok: false, status: 409, json: async () => ({ ok: false, error: 'Quill 7 is stopping' }) });
    await hurryTaskAction('quill-1', { toast });
    assert.deepEqual(shown, ['Pause refused: Settings', 'Настройки', 'Stop failed: Quill 7 is busy',
        'Stop failed for 1 of 2 parts of this work: Quill 7 is busy', 'Hurry up: refused — Quill 7 is stopping']);
    assert.deepEqual(pendingMisses(), ['Pause refused: {reason}', 'Stop failed: {reason}',
        'Stop failed for {failed} of {total} parts of this work: {reason}', 'Hurry up: refused — {reason}']);
});

// --- no chat message, ever (HQ1) ---

test('owner_hurry is hidden from the chat timeline (visible=false)', () => {
    const view = summarizeChatLiveEvent({ type: 'owner_hurry', task_id: 't1', phase: 'applied' });
    assert.equal(view.visible, false);
    assert.equal(view.promote, false);
});

test('ownerHurryProjection is the shared card/detail projection', () => {
    const proj = ownerHurryProjection({ type: 'owner_hurry', task_id: 't1', phase: 'applied' });
    assert.equal(proj.applied, true);
    assert.equal(proj.taskId, 't1');
    assert.match(proj.label, /applied/);
});

test('the hurry path never creates a chat bubble in either surface', () => {
    // Pinned at source: the chat handler consumes owner_hurry BEFORE the
    // timeline summarizer and returns; the shared flow acknowledges via toast
    // only; neither surface routes hurry anywhere near addMessage.
    assert.match(chat, /eventType === 'owner_hurry'/);
    assert.match(chat, /ownerHurryProjection\(evt\)\.applied/);
    assert.doesNotMatch(menuSrc, /addMessage|send_message|chat\.jsonl/);
});

// --- both surfaces share the ONE control module (owner parity) ---

test('Chat and Activity both wire the shared dropdown', () => {
    // Chat cards and the room's Shade open it through work_status.js on their work's controls (a card
    // no work lists keeps the record-aware adapter). Activity still calls the same lower-level dropdown.
    // Exact adapter effects are exercised in test_room_work_review_browser.py;
    // work_portal.test.js presses the real card's commands after a state change, not just their trigger.
    assert.match(activity, /openTaskControlMenu\(/);
    assert.match(activity, /hurryTaskAction\(/);
    assert.match(activity, /requestStop\(/);
    // The trigger renders the shared label on both surfaces; Activity names a single offered action itself.
    assert.match(activity, /taskControlTriggerLabel\(/);
    assert.equal(typeof TASK_CONTROL_TRIGGER_LABEL, 'string');
});

test('a compensated feed scroll keeps an anchored menu; moving or losing its trigger still dismisses it', async (t) => {
    const { closeTaskControlMenu, openTaskControlMenu } = await import('../modules/task_control_menu.js');
    const { installDomDouble } = await import('./dom_double.js');
    const env = installDomDouble();
    const prior = globalThis.IntersectionObserver;
    let observed;
    globalThis.IntersectionObserver = class {
        constructor(callback) { observed = callback; }
        observe() {} disconnect() {} takeRecords() { return []; }
    };
    // A scroll is measured on its frame, never inside its event (task_control_menu.js closeForViewportChange).
    const frames = [], priorFrame = globalThis.requestAnimationFrame, priorCancel = globalThis.cancelAnimationFrame;
    globalThis.requestAnimationFrame = (fn) => frames.push(fn);
    globalThis.cancelAnimationFrame = (id) => { frames[id - 1] = null; };
    t.after(() => {
        closeTaskControlMenu(); globalThis.IntersectionObserver = prior; env.restore();
        globalThis.requestAnimationFrame = priorFrame; globalThis.cancelAnimationFrame = priorCancel;
    });
    const feed = env.el('div'), other = env.el('div'), anchor = env.el('button');
    feed.nodeType = other.nodeType = 1;
    env.doc.body.append(feed, other);
    feed.append(anchor);
    const open = () => openTaskControlMenu(anchor, { actions: [ACTION_HURRY, ACTION_STOP_NOW] });
    const scroll = (target) => {
        for (const listener of [...env.doc.captures.get('scroll') || []]) listener({ type: 'scroll', target });
        for (const fn of frames.splice(0)) fn?.();
    };
    let menu = open();
    feed.scrollTop = 26;  // a late card fact grew above the trigger; the feed restored its place
    scroll(feed);
    assert.equal(menu.isConnected, true, 'the same on-screen trigger still owns the open choice');
    scroll(menu);
    assert.equal(menu.isConnected, true, 'a constrained menu can scroll inside itself');
    anchor.rect = { ...anchor.rect, top: 10, bottom: 40 };
    scroll(other);
    assert.equal(menu.isConnected, true, 'an unrelated scroller does not own dismissal');
    scroll(feed);
    assert.equal(menu.isConnected, false, 'a scroll that moved the trigger dismisses');
    assert.equal(env.doc.activeElement, anchor);
    menu = open();
    anchor.rect = { ...anchor.rect, left: 12, right: 112 };
    scroll(feed);
    assert.equal(menu.isConnected, false, 'horizontal movement dismisses too');
    menu = open();
    scroll(env.doc);
    assert.equal(menu.isConnected, false, 'the document keeps its page-level dismissal contract');
    menu = open();
    env.doc.defaultView.emit('resize');
    assert.equal(menu.isConnected, false, 'a changed viewport still dismisses');
    menu = open();
    observed([{ target: anchor, isIntersecting: false }]);
    assert.equal(menu.isConnected, false, 'an off-screen trigger cannot own a menu');
    menu = open();
    anchor.remove();
    observed([{ target: anchor, isIntersecting: true }]);
    assert.equal(menu.isConnected, false, 'a detached trigger cannot keep the old menu');
    assert.equal(env.doc.captures.get('scroll').size, 0, 'dismissal releases its listener');
});

test('a single offered action is the trigger itself: it names the action and a stop asks first', async (t) => {
    const { closeTaskControlMenu, openTaskControlMenu } = await import('../modules/task_control_menu.js');
    const { installDomDouble } = await import('./dom_double.js');
    const env = installDomDouble();
    const prior = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    t.after(() => { closeTaskControlMenu(); globalThis.IntersectionObserver = prior; env.restore(); });
    assert.equal(taskControlTriggerLabel([ACTION_STOP_NOW]), TASK_CONTROL_LABELS[ACTION_STOP_NOW]);
    assert.equal(taskControlTriggerLabel([ACTION_RESUME]), 'Resume');
    for (const many of [[ACTION_RESUME, ACTION_STOP_NOW], [], undefined]) {
        assert.equal(taskControlTriggerLabel(many), TASK_CONTROL_TRIGGER_LABEL, 'a menu keeps its ellipsis');
    }
    const anchor = env.doc.createElement('button');
    anchor.dataset.taskControlDirect = '1';
    env.doc.body.append(anchor);
    const settle = () => new Promise((resolve) => setImmediate(resolve));
    const done = [];
    const asked = [];
    for (const [action, answer, ran] of [[ACTION_STOP_NOW, true, true], [ACTION_STOP_EARLIER, false, false],
        [ACTION_RESUME, null, true]]) {
        done.length = 0;
        asked.length = 0;
        const menu = openTaskControlMenu(anchor, { actions: [action], onAction: (a) => done.push(a),
            askConfirm: async (dialog) => { asked.push(dialog); return answer; } });
        await settle();
        assert.equal(menu, null, 'no menu of one item');
        assert.equal(env.doc.body.querySelector('[role="menu"]'), null);
        assert.equal(anchor.getAttribute('aria-haspopup'), null, 'the trigger is a plain button');
        assert.deepEqual(done, ran ? [action] : [], action);
        if (answer === null) assert.equal(asked.length, 0, 'only a stop asks');
        else assert.deepEqual([asked.length, asked[0].confirmLabel, asked[0].danger], [1, TASK_CONTROL_LABELS[action], true]);
    }
    done.length = 0;
    openTaskControlMenu(anchor, { actions: [ACTION_STOP_NOW], busy: true, onAction: (a) => done.push(a), askConfirm: async () => true });
    await settle();
    assert.deepEqual(done, [], 'a busy task takes no second press');
    // Two actions are a real choice: the menu opens and nothing runs until an item is chosen.
    const menu = openTaskControlMenu(anchor, { actions: [ACTION_HURRY, ACTION_STOP_NOW], onAction: (a) => done.push(a),
        askConfirm: async () => { throw new Error('a menu item never asks again'); } });
    assert.ok(menu);
    assert.equal(anchor.getAttribute('aria-expanded'), 'true');
    menu.querySelector(`[data-task-control="${ACTION_STOP_NOW}"]`).click();
    await settle();
    assert.deepEqual(done, [ACTION_STOP_NOW]);
    closeTaskControlMenu();
    // A trigger that always says Stop… (a chat card's) keeps its menu even for one action: its label promised one.
    const plain = env.doc.createElement('button');
    env.doc.body.append(plain);
    assert.ok(openTaskControlMenu(plain, { actions: [ACTION_STOP_NOW], onAction: (a) => done.push(a),
        askConfirm: async () => { throw new Error('no dialog on a menu trigger'); } }));
    assert.deepEqual(done, [ACTION_STOP_NOW], 'nothing runs before an item is chosen');
});

test('the Stop confirmation of a work holding an accepted unbound start says Stop cannot reach it (#3428)', async (t) => {
    const { closeTaskControlMenu, openTaskControlMenu } = await import('../modules/task_control_menu.js');
    const { installDomDouble } = await import('./dom_double.js');
    const env = installDomDouble();
    const prior = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    t.after(() => { closeTaskControlMenu(); globalThis.IntersectionObserver = prior; env.restore(); });
    const settle = () => new Promise((resolve) => setImmediate(resolve));
    const anchor = env.doc.createElement('button');
    anchor.dataset.taskControlDirect = '1';
    env.doc.body.append(anchor);
    const asked = [];
    const askConfirm = async (dialog) => { asked.push(dialog); return false; };
    const open = () => openTaskControlMenu(anchor, { actions: [ACTION_STOP_NOW],
        onAction: () => { throw new Error('a declined confirm never runs'); }, askConfirm });

    open();
    await settle();
    assert.equal(asked.length, 1);
    assert.equal(asked[0].body, 'It stops at once, with the subagents it started.', 'a bound run keeps its words');

    // The same trigger on a work the server marks with an accepted unbound start (activity.js renders the fact):
    // no engine run answers it yet, so the confirmation says the Stop cannot reach it and where a Stop still needed
    // later is pressed (tests/test_settled_tree_run_stop.py: such a start admits no Stop until the sweep binds it).
    anchor.dataset.unboundStart = '1';
    open();
    await settle();
    assert.equal(asked.length, 2);
    assert.equal(asked[1].title, 'Stop this work now?');
    assert.equal(asked[1].danger, true);
    assert.equal(asked[1].confirmLabel, TASK_CONTROL_LABELS[ACTION_STOP_NOW]);
    assert.equal(asked[1].body, 'Stop is requested at once. It cannot reach a subagent whose start was never '
        + 'confirmed: if that subagent is found running later and still needs stopping, use Stop on its work in '
        + 'Activity.');
});

test('the dropdown replaced the old cancel confirm dialogs (dismiss = continue)', () => {
    // Q2: dismissing the menu continues the run — no separate confirm dialog
    // remains on either cancel path (Activity keeps its schedule-delete one).
    assert.doesNotMatch(chat, /Cancel this run and all its subagents\?/);
    assert.doesNotMatch(activity, /Cancel this task and all its subagents\?/);
    assert.match(menuSrc, /Escape/);
});

// --- pending soft stop presentation (Q1) ---

test('taskSoftStopPending distinguishes the soft episode from a hard cancel', () => {
    assert.equal(taskSoftStopPending({
        status: 'running', cancel_state: 'pending', stop_policy: 'finalize_then_cancel',
    }), true);
    assert.equal(taskSoftStopPending({ status: 'running', cancel_state: 'pending' }), false);
    assert.equal(taskSoftStopPending({
        status: 'cancelled', cancel_state: 'pending', stop_policy: 'finalize_then_cancel',
    }), false);
});

test('the chat card re-offers the escalation during a pending soft stop', () => {
    // Q1 pinned at source: after a soft 202 the trigger is re-enabled (the
    // pending menu offers only "Stop now"), while an immediate
    // stop keeps the button disabled until the terminal frame.
    assert.match(chat, /record\.cancelPendingPolicy === 'finalize'/);
    assert.match(workSrc, /const cancelPending = Boolean\(record\?\.cancelPendingPolicy\);/);
});

// --- budget-paused resume offer (#322) ---

test('a budget-paused member offers Resume (where its work asks for it) and the stop escalation only', () => {
    assert.deepEqual(taskControlActions({ budgetPaused: true, resume: true }), [ACTION_RESUME, ACTION_STOP_NOW]);
    // Work that goes on by itself can be kept still by its tree's Pause; a child's Pause would not name its own tree.
    assert.deepEqual(taskControlActions({ budgetPaused: true, resume: true, returns: true }), [ACTION_PAUSE, ACTION_RESUME, ACTION_STOP_NOW]);
    assert.deepEqual(taskControlActions({ budgetPaused: true, returns: true, wholeTree: false }), [ACTION_STOP_NOW]);
    assert.deepEqual(taskControlActions({ budgetPaused: true }), [ACTION_STOP_NOW],
        'a paused phase alone offers no Resume (a held Continue is never the owner\'s to resume)');
    // A pending cancel outranks the pause: only the hard escalation remains.
    assert.deepEqual(
        taskControlActions({ budgetPaused: true, cancelPending: true, resume: true }),
        [ACTION_STOP_NOW],
    );
    assert.equal(TASK_CONTROL_LABELS[ACTION_RESUME], 'Resume');
});

// --- Batch4 F14: the whole-tree Pause is a ROOT's action ---

test('a child row never offers the whole-tree Pause; its other actions stay', () => {
    assert.deepEqual(taskControlActions({ wholeTree: false }), [ACTION_FINALIZE, ACTION_HURRY, ACTION_STOP_NOW]);
    assert.deepEqual(taskControlActions({ wholeTree: false, budgetPaused: true }), [ACTION_STOP_NOW]);
    assert.deepEqual(taskControlActions({ wholeTree: false, budgetPaused: true, resume: true }), [ACTION_RESUME, ACTION_STOP_NOW]);
    assert.deepEqual(taskControlActions({ wholeTree: false, cancelPending: true }), [ACTION_STOP_NOW]);
    assert.deepEqual(taskControlActions({ wholeTree: true }), [ACTION_FINALIZE, ACTION_HURRY, ACTION_PAUSE, ACTION_STOP_NOW]);
});

test('isRootTaskRow mirrors the server lineage rule (task_results.resolve_task_lineage)', () => {
    assert.equal(isRootTaskRow({ root_task_id: 'r1' }, 'r1'), true);
    assert.equal(isRootTaskRow({}, 'r1'), true, 'no lineage fields: its own root');
    assert.equal(isRootTaskRow({ root_task_id: 'r1', parent_task_id: 'r1', delegation_role: 'subagent' }, 'c1'), false);
    assert.equal(isRootTaskRow({ parent_task_id: 'r1' }, 'c1'), false, 'any parent makes it a child');
    assert.equal(isRootTaskRow({ root_task_id: 'c1', delegation_role: 'subagent' }, 'c1'), false);
    assert.equal(isRootTaskRow({ metadata: { parent_task_id: 'r1' } }, 'c1'), false, 'metadata carries lineage');
    assert.equal(isRootTaskRow({ parent_task_id: '', metadata: { parent_task_id: 'stale' } }, 'r1'), true,
        'an explicit empty parent overrides stale metadata, like the server');
    // A top-level hard-timeout retry: a root attempt only when both host markers agree.
    const retry = { root_task_id: 'orig', delegation_role: 'root', original_task_id: 'orig', timeout_retry_from: 'orig' };
    assert.equal(isRootTaskRow(retry, 'retry-1'), true);
    assert.equal(isRootTaskRow({ ...retry, timeout_retry_from: 'other' }, 'retry-1'), false);
    assert.equal(isRootTaskRow({ root_task_id: 'orig' }, 'retry-1'), false);
});

test('Activity marks root rows and hides Pause for a child; Chat cards stay root-only', () => {
    // A compact retry row can omit lineage; its own root-only census identity still counts.
    assert.match(activity, /phases\.has\(ownId\) \|\| isRootTaskRow\(t, ownId\)/);
    assert.match(activity, /wholeTree: !hasHelperAttempt && btn\.dataset\.root === '1'/,
        'a confirmed expired helper attempt has no tree to pause, exactly as the SPA census shows');
    // activity_work_truth.test.js checks the root and target on rendered census and tail-only buttons.
    // A chat card offers the menu only for a root (never a subagent card).
    assert.match(chat, /cancelRunEligibility\(\{\s*groupId: record\.groupId, isSubagent: record\.isSubagent/);
});

test('Stop producer reuses uncertain action identity and distinguishes acknowledged later Stop', async () => {
    const { requestStop } = await import('../modules/task_control_menu.js');
    const oldFetch = globalThis.fetch;
    const calls = [];
    globalThis.fetch = async (url, init) => {
        calls.push({ url, ...JSON.parse(init.body) });
        if (calls.length === 1) throw new Error('response lost after acceptance');
        return { ok: true, status: 202, json: async () => ({ ok: true, cancel_state: 'pending' }) };
    };
    try {
        await assert.rejects(requestStop('retry-stop', ACTION_FINALIZE), /response lost/);
        await requestStop('retry-stop', ACTION_STOP_NOW);
        await requestStop('retry-stop', ACTION_FINALIZE);
        await requestStop('retry-stop', ACTION_FINALIZE);
        assert.equal(calls.length, 4);
        assert.match(calls[0].stop_action_id, /^stop-/);
        assert.equal(calls[0].stop_action_id, calls[2].stop_action_id);
        assert.notEqual(calls[0].stop_action_id, calls[1].stop_action_id);
        assert.notEqual(calls[0].stop_action_id, calls[3].stop_action_id);
        assert.equal(calls[0].stop_policy, 'finalize_then_cancel');
        assert.equal(calls[1].stop_policy, undefined); // immediate legacy encoding
        assert.ok(calls.every(call => call.cascade === true));
    } finally { globalThis.fetch = oldFetch; }
});

// --- #1721: a held Continue names what the census observed ---

const UNBOUND = { kind: 'delegated_run', task_id: 'pred-1', run_id: '', invocation_id: 'inv-1', review_owned: false,
    state: 'stop_unknown', stop_outcome: 'pending_invocation_unbound', source: 'delegated_subagent' };
const RUNNING = { kind: 'delegated_run', task_id: 'pred-1', run_id: 'run-leaf', invocation_id: '', review_owned: false,
    state: 'running', stop_outcome: '', source: 'delegated_subagent' };

test('held-work facts say what is known, and an unknown start is never called running', () => {
    assert.equal(heldWorkFacts([UNBOUND]), 'a delegated start has an unknown outcome (no run was recorded)');
    assert.equal(heldWorkFacts([RUNNING]), 'delegated run run-leaf is running');
    assert.equal(heldWorkFacts([{ kind: 'running_member', task_id: 'c-1' }, { kind: 'custody_unreadable', task_id: 'x' },
        { kind: 'attempt_custody_unreadable' }]), 'task c-1 is still running; its custody record could not be read');
    assert.equal(heldWorkFacts([
        { kind: 'process_custody_unreadable', detail: 'process exit has not been confirmed' },
        { kind: 'process_exit_unconfirmed', detail: 'launch of process 424242 unobserved' },
    ]), 'its custody record could not be read; process exit has not been confirmed');
    assert.equal(heldWorkFacts([{ kind: 'some_future_kind' }]), 'some_future_kind', 'a kind with no sentence stays raw');
    assert.equal(heldWorkFacts([1, 2, 3, 4].map((n) => ({ kind: 'running_member', task_id: `c-${n}` }))),
        'task c-1 is still running; task c-2 is still running; task c-3 is still running; and 1 more');
    // The server sends the whole census: a model request listed after 21 running runs is counted.
    const census = [...Array.from({ length: 21 }, (_, n) => ({ kind: 'delegated_run', run_id: `run-${n}`, state: 'running' })),
        { kind: 'model_handoff' }];
    assert.equal(heldWorkFacts(census),
        'delegated run run-0 is running; delegated run run-1 is running; delegated run run-2 is running; and 19 more');
    assert.ok(heldWorkFacts(census, 22).endsWith('; a model request has no recorded result'));
    assert.equal(heldWorkFacts(null), '');
});

test('held-work facts stay English by default and read the dictionary only where a surface opts in', async () => {
    const load = (payload) => {  // the dictionary alone, never walking a page
        const doc = globalThis.document;
        if (!doc?.body) return applyPayload(payload);
        const { body } = doc;
        doc.body = null;
        try { return applyPayload(payload); } finally { doc.body = body; }
    };
    const prior = currentPayload();
    const reported = [];
    setMissTransport(({ items }) => { reported.push(...items); return Promise.resolve(null); });
    try {
        load({ language: 'fr', english: false, revision: 4, entries: {
            'a delegated start has an unknown outcome (no run was recorded)': { text: 'un démarrage délégué à issue inconnue', provenance: 'generated' },
            'delegated run {id} is running': { text: 'exécution déléguée {id} en cours', provenance: 'generated' },
            'process exit has not been confirmed': { text: 'la sortie du processus reste à confirmer', provenance: 'generated' },
            'its custody record could not be read': { text: 'son dossier de suivi est illisible', provenance: 'generated' },
            '{facts}; and {n} more': { text: '{facts} ; et {n} de plus', provenance: 'generated' },
            'the {tool} call of task {id} returned; its {effects} are not confirmed': { text: '{tool} ({id}) : {effects} à confirmer', provenance: 'generated' },
            'the {tool} call of task {id} returned; its {effects} is not confirmed': { text: '{tool} ({id}) : {effects} à confirmer', provenance: 'generated' },
            '{left} and {right}': { text: '{right} et {left}', provenance: 'generated' },
            'MCP request': { text: 'requête MCP', provenance: 'generated' },
            'literal_effect_91': { text: 'ne pas traduire', provenance: 'generated' },
            'tool_id_92': { text: 'ne pas traduire', provenance: 'generated' },
            'tool': { text: 'outil', provenance: 'generated' },
            'outside effect': { text: 'effet externe', provenance: 'generated' } } });
        const blockers = [RUNNING, UNBOUND, { kind: 'running_member', task_id: 'c-1' }, { kind: 'some_future_kind' }];
        assert.equal(heldWorkFacts(blockers), 'delegated run run-leaf is running; a delegated start has an unknown '
            + 'outcome (no run was recorded); task c-1 is still running; and 1 more');
        assert.deepEqual(pendingMisses(), [], 'default wording makes no translation request');
        assert.equal(heldWorkFacts(blockers, 3, { localized: true }), 'exécution déléguée run-leaf en cours; '
            + 'un démarrage délégué à issue inconnue; task c-1 is still running ; et 1 de plus');
        assert.equal(heldWorkFacts([{ kind: 'some_future_kind' }], 3, { localized: true }), 'some_future_kind');
        assert.equal(heldWorkFacts([{ kind: 'process_exit_unconfirmed' }, { kind: 'process_custody_unreadable' }],
            3, { localized: true }),
        'la sortie du processus reste à confirmer; son dossier de suivi est illisible');
        const effect = { kind: 'tool_handoff', task_id: 'child-93', tool: 'tool_id_92', reason: 'returned_effect_unconfirmed',
            effects: ['MCP request', 'literal_effect_91'] };
        assert.equal(heldWorkFacts([effect]), 'the tool_id_92 call of task child-93 returned; its MCP request and literal_effect_91 are not confirmed');
        assert.equal(heldWorkFacts([effect], 3, { localized: true }), 'tool_id_92 (child-93) : literal_effect_91 et requête MCP à confirmer');
        assert.equal(heldWorkFacts([{ ...effect, effects: [], tool: '' }], 3, { localized: true }), 'outil (child-93) : effet externe à confirmer');
        await flushMisses();
        assert.deepEqual(reported.map((item) => item.key), ['task {id} is still running']);
        assert.doesNotMatch(JSON.stringify(reported), /run-leaf|c-1/);
    } finally {
        load(prior);
    }
});

test('a held tool call is worded by what is known, never as a call that has not returned', () => {
    const base = { kind: 'tool_handoff', task_id: '96ac2f7c981b4f54', tool: 'run_command' };
    assert.equal(heldWorkFacts([{ ...base, reason: 'local_completion_unknown' }]),
        'it is unknown whether the run_command call of task 96ac2f7c981b4f54 finished: its worker cannot be proven ended');
    assert.equal(heldWorkFacts([{ ...base, reason: 'local_call_live' }]),
        'the run_command call of task 96ac2f7c981b4f54 is in a live worker: still running, or its finished result is not recorded yet');
    assert.equal(heldWorkFacts([{ ...base, tool: 'mcp_gitlab__get_commit', reason: 'owner_ended_effect_unknown',
        effects: ['MCP request'] }]),
    'the mcp_gitlab__get_commit call of task 96ac2f7c981b4f54 ended with its worker; the outcome of its MCP request is unknown');
    assert.equal(heldWorkFacts([{ ...base, reason: 'returned_effect_unconfirmed', effects: [] }]),
        'the run_command call of task 96ac2f7c981b4f54 returned; its outside effect is not confirmed');
    assert.equal(heldWorkFacts([{ ...base }]), 'a run_command call of task 96ac2f7c981b4f54 is held');
    assert.ok(!menuSrc.includes('has not returned'), 'the false sentence is gone');
});

test('a held merge request is worded by what its receipt shows', () => {
    const base = { kind: 'merge_operation', task_id: 't-1', receipt_id: 'r-1' };
    assert.equal(heldWorkFacts([{ ...base, reason: 'merge_effect_unknown' }]),
        'the outcome of a merge request of task t-1 is unknown');
    assert.equal(heldWorkFacts([{ ...base, reason: 'merge_queued' }]), 'a merge of task t-1 is queued on GitHub');
    assert.equal(heldWorkFacts([{ ...base, reason: 'merge_call_unreturned' }]), 'a merge of task t-1 is not settled');
    assert.equal(heldWorkFacts([base]), 'a merge of task t-1 is not settled');
});

test('a refused Resume of a held Continue toasts its facts, with wait-or-stop only for running work', async () => {
    const toasts = [];
    const toast = (text, kind) => toasts.push([text, kind]);
    const refuse = (body) => async () => { throw Object.assign(new Error(body.error), { status: 409, body }); };
    await resumeTaskAction('succ-1', { resume: refuse({ error: 'predecessor_writers_unsettled', blockers: [UNBOUND] }), toast });
    await resumeTaskAction('succ-2', { resume: refuse({ error: 'predecessor_writers_unsettled', blockers: [RUNNING],
        action: 'wait_or_stop_the_previous_work' }), toast });
    await resumeTaskAction('succ-3', { resume: refuse({ error: 'replay_unsafe' }), toast });
    await resumeTaskAction('succ-4', { resume: refuse({ error: 'predecessor_writers_unsettled',
        blockers: [{ kind: 'process_exit_unconfirmed', detail: 'launch of process 424242 unobserved' },
            { kind: 'process_custody_unreadable' }] }), toast });
    assert.deepEqual(toasts, [
        ['Resume refused: a delegated start has an unknown outcome (no run was recorded).', 'error'],
        ['Resume refused: delegated run run-leaf is running. Wait for that work or stop it.', 'error'],
        ['Resume refused: replay_unsafe', 'error'],
        ['Resume refused: process exit has not been confirmed; its custody record could not be read.', 'error'],
    ]);
});

// #3891: a marked 503 is the supervisor's refusal of this attempt, said in its words as a 409; an unmarked 503,
// another 5xx (even marked) and a lost answer settle nothing (never a refusal, never retried); a 400 speaks the
// server's field sentence. Each Error is the one fetchJson builds: its message is the body's own error sentence.
test('a Resume 503 says the refusal only when marked; unmarked 503 and lost answers stay no answer', async () => {
    const push = (toasts) => (text, kind) => toasts.push([text, kind]);
    const httpError = (status, body) => Object.assign(new Error(body.error || body.message || `HTTP ${status}`), { status, body });
    const marked = [];
    await resumeTaskAction('store-refused', { resume: async () => { throw httpError(503, { error: 'snapshot_not_persisted',
        resume_refused: true, message: 'Resume refused: snapshot not persisted' }); }, toast: push(marked) });
    assert.deepEqual(marked, [['Resume refused: snapshot not persisted', 'error']]);
    const unmarked = [];
    await resumeTaskAction('proxy-503', { resume: async () => { throw httpError(503, { error: 'gateway hiccup' }); }, toast: push(unmarked) });
    assert.deepEqual(unmarked, [['The Resume outcome is unknown; read the task.', 'muted']]);
    const marked502 = [];
    await resumeTaskAction('proxy-502', { resume: async () => { throw httpError(502, { error: 'bad gateway', resume_refused: true }); }, toast: push(marked502) });
    assert.deepEqual(marked502, [['The Resume outcome is unknown; read the task.', 'muted']], 'only a 503 is marked; another 5xx settles nothing');
    const lost = [];
    await resumeTaskAction('lost', { resume: async () => { throw new Error('fetch failed'); }, toast: push(lost) });
    assert.deepEqual(lost, [['The Resume outcome is unknown; read the task.', 'muted']]);
    const bad = [];
    await resumeTaskAction('bad-reason', { resume: async () => { throw httpError(400, { error: 'Resume reason must be a string.', reason_code: 'invalid_reason_type' }); }, toast: push(bad) });
    assert.deepEqual(bad, [['Resume refused: Resume reason must be a string.', 'error']]);
});

test('a Resume over earlier work that still runs is accepted into its wait and says what it waits for', async () => {
    const toasts = [];
    await resumeTaskAction('succ-w', { resume: async () => ({ ok: true, task_id: 'succ-w', held: true, blockers: [RUNNING] }),
        toast: (text, kind) => toasts.push([text, kind]) });
    assert.deepEqual(toasts, [["Resume accepted; it starts by itself when the earlier attempt's work finishes: "
        + 'delegated run run-leaf is running.', 'info']]);
});

test("an accepted Resume names the Project hold it did not lift by that hold's own label", async () => {
    const UNPROVEN = 'Held: original Project not recorded. Nothing on record proves its original Project, so it does '
        + 'not start by itself: it waits until you stop it or its deadline passes. To go on, stop it and give again '
        + 'only what it has not finished.';
    const toasts = [];
    const labels = ['Waiting for Project verification', 'Held: original Project not recorded',
        'Waiting: previous run unconfirmed'];
    for (const [index, label] of labels.entries()) {
        await resumeTaskAction(`held-${index}`, { resume: async () => ({ ok: true, project_admission_hold: {
            reason: 'recorded', label } }), toast: (text, kind) => toasts.push([text, kind]) });
    }
    assert.deepEqual(toasts, labels.map((label) => [`Resume accepted. ${label}.`, 'info']));
    // The server's whole explanation, as written: never a promise the label alone would leave out.
    const explanation = 'Waiting for Project verification. Ouroboros checks it again by itself.';
    const said = [];
    await resumeTaskAction('held-x', { resume: async () => ({ ok: true, project_admission_hold: {
        reason: 'project_routing_fence_lookup_failed', label: 'Waiting for Project verification', explanation } }),
    toast: (text, kind, action) => said.push([text, kind, action]) });
    assert.deepEqual(said, [[`Resume accepted. ${explanation}`, 'info', { translate: false }]]);
    // Earlier work and a Project hold both keep it: each is said, and its settling promises no start.
    const both = resumeAcceptedWords({ ok: true, held: true, blockers: [RUNNING], project_admission_hold: {
        reason: 'project_assignment_unproven', label: 'Held: original Project not recorded',
        explanation: UNPROVEN } });
    assert.equal(both, "Resume accepted. It waits for the earlier attempt's work: delegated run run-leaf is running. "
        + UNPROVEN);
    // Resume of a row its Project hold keeps, with no Pause to lift: the server's whole refusal, nothing more.
    const refused = [];
    const message = `Resume refused: it is not paused. ${UNPROVEN}`;
    await resumeTaskAction('held-y', { resume: async () => { throw Object.assign(new Error('task_not_budget_paused'),
        { status: 409, body: { error: 'task_not_budget_paused', task_id: 'held-y', message } }); },
    toast: (...args) => refused.push(args) });
    assert.deepEqual(refused, [[message, 'error', { translate: false }]]);
    // No hold left: the ordinary words, never a hold's.
    assert.equal(resumeAcceptedWords({ ok: true, project_admission_hold: {} }),
        'Resuming: the task returns to the queue.');
});

test('a Resume held only by calls of unknown outcome asks once, then resumes naming them', async () => {
    const held = { kind: 'tool_handoff', task_id: '96ac2f7c981b4f54', tool: 'run_command',
        reason: 'local_completion_unknown', operation_id: 'op-1' };
    const toasts = [];
    const calls = [];
    const asked = [];
    const toast = (text, kind) => toasts.push([text, kind]);
    const resume = async (id, body) => {
        calls.push(body ?? null);
        if (!body) {
            throw Object.assign(new Error('owner_pause_effects_unsettled'), { status: 409,
                body: { error: 'owner_pause_effects_unsettled', blockers: [held], acceptable_unknown: ['op-1'] } });
        }
        return { ok: true };
    };
    await resumeTaskAction('root-u', { resume, toast, askOwner: async (dialog) => { asked.push(dialog); return true; } });
    assert.deepEqual(calls, [null, { accept_unknown: ['op-1'], reason: 'The owner resumed without this result.' }]);
    assert.equal(asked.length, 1);
    assert.match(asked[0].body, /^Held work: it is unknown whether the run_command call of task 96ac2f7c981b4f54 finished/);
    assert.match(asked[0].body, /this call is never run again/);
    assert.deepEqual(toasts, [['Resuming: the task returns to the queue.', 'info']]);

    calls.length = 0;
    toasts.length = 0;
    await resumeTaskAction('root-u', { resume, toast, askOwner: async () => false });
    assert.deepEqual(calls, [null], 'declining keeps the task paused');
    assert.deepEqual(toasts, []);

    const live = { ...held, operation_id: 'op-2', reason: 'local_call_live' };
    await resumeTaskAction('root-l', {
        resume: async () => { throw Object.assign(new Error('x'), { status: 409,
            body: { error: 'owner_pause_effects_unsettled', blockers: [held, live] } }); },
        toast, askOwner: async () => { throw new Error('a live call is never offered'); } });
    assert.equal(toasts.length, 1);
    assert.match(toasts[0][0], /^Resume refused: .*is in a live worker/);
});

test('the same confirmation exposes every addressed task and invocation before accepting running and spending risk', async () => {
    const { renderConfirmDialogDetails } = await import('../modules/confirm_dialog.js');
    const blockers = Array.from({ length: 7 }, (_, i) => ({
        kind: 'delegated_run', task_id: `helper-${i}`, invocation_id: `lost-${i}`, run_id: '',
        state: 'stop_unknown', stop_outcome: 'pending_invocation_unbound',
        choice_id: `delegate_start:tree/helper-${i}/lost-${i}/tree/fence-id/park-id`,
    }));
    blockers.push({ kind: 'tool_handoff', task_id: 'tree', reason: 'local_completion_unknown', operation_id: 'op-8' });
    const ids = blockers.map(b => b.choice_id || b.operation_id);
    const calls = [];
    const resume = async (task, body) => {
        calls.push(body);
        if (!body) throw Object.assign(new Error('held'), { status: 409, body: {
            error: 'owner_pause_effects_unsettled', blockers, acceptable_unknown: ids,
        } });
        return { ok: true };
    };
    for (const confirmed of [false, true]) {
        calls.length = 0;
        await resumeTaskAction('tree', { resume, toast: () => {}, askOwner: async (dialog) => {
            assert.match(dialog.body, /still be running, changing files or spending money/);
            assert.match(renderConfirmDialogDetails(dialog.details), /<details[^>]* open>/);
            assert.doesNotMatch(renderConfirmDialogDetails({ rows: dialog.details.rows }), /<details[^>]* open>/);
            assert.equal(dialog.details.rows.length, ids.length);
            dialog.details.rows.forEach(({ label, value }, i) => {
                assert.ok(label.includes(blockers[i].task_id));
                if (blockers[i].kind === 'delegated_run') {
                    assert.equal(value, `Start request ${blockers[i].invocation_id}`);
                } else assert.ok(value.includes(ids[i]));
            });
            return confirmed;
        } });
        assert.equal(calls.length, confirmed ? 2 : 1);
        if (confirmed) {
            assert.deepEqual(calls[1].accept_unknown, ids);
            assert.match(calls[1].reason, /spending/);
        }
    }
});

test('a proven read-only earlier request is not said to change files, and its start stays unknown', async () => {
    const start = { kind: 'delegated_run', task_id: 'helper-old', invocation_id: 'lost-old', run_id: '',
        state: 'stop_unknown', stop_outcome: 'pending_invocation_unbound', read_only: true,
        choice_id: 'delegate_start:old-root/helper-old/lost-old/successor/fence-id/' };
    const bodies = [];
    const cases = [[start], [start, { ...start, invocation_id: 'lost-2', read_only: undefined,
        choice_id: 'delegate_start:old-root/helper-old/lost-2/successor/fence-id/' }]];
    for (const [i, blockers] of cases.entries()) {
        const resume = async (task, body) => {
            if (!body) throw Object.assign(new Error('held'), { status: 409, body: {
                error: 'predecessor_writers_unsettled', blockers, acceptable_unknown: blockers.map(b => b.choice_id) } });
            return { ok: true };
        };
        await resumeTaskAction(`successor-${i}`, { resume, toast: () => {},
            askOwner: async (dialog) => { bodies.push(dialog.body); return false; } });
    }
    assert.match(bodies[0], /earlier request was read-only, without permission to change files; its work may still be running or spending money/);
    assert.doesNotMatch(bodies[0], /changing files|was started/);
    assert.match(bodies[1], /still be running, changing files or spending money/, 'one unproven start keeps the warning');
});

test('the choice to resume past earlier requests is said in the singular for one and the plural for several, with the same warning', async () => {
    const start = (i) => ({ kind: 'delegated_run', task_id: 'helper', invocation_id: `lost-${i}`, run_id: '',
        state: 'stop_unknown', stop_outcome: 'pending_invocation_unbound', read_only: true,
        choice_id: `delegate_start:old-root/helper/lost-${i}/successor///hold` });
    const asked = [];
    const sent = [];
    for (const count of [1, 2]) {
        const blockers = Array.from({ length: count }, (_, i) => start(i));
        const resume = async (task, body) => {
            if (!body) throw Object.assign(new Error('held'), { status: 409, body: {
                error: 'predecessor_writers_unsettled', blockers, acceptable_unknown: blockers.map((b) => b.choice_id) } });
            sent.push(body);
            return { ok: true };
        };
        await resumeTaskAction(`counted-${count}`, { resume, toast: () => {},
            askOwner: async (dialog) => { asked.push(dialog); return true; } });
    }
    const [one, many] = asked;
    assert.equal(one.title, 'Resume without this result?');
    assert.equal(many.title, 'Resume without these results?');
    assert.equal(one.details.summary, 'Inspect the request');
    const { fmt } = await import('../modules/i18n.js');
    assert.equal(fmt(many.details.summary, many.details.summaryParams), 'Inspect all 2 requests');
    assert.match(one.body, /listed result\? The earlier request was read-only, without permission to change files; its work may still/);
    assert.match(many.body, /listed results\? The earlier requests were read-only, without permission to change files; their work may still/);
    assert.match(one.body, /will not send this request again/);
    assert.match(many.body, /will not send these requests again/);
    for (const dialog of asked) assert.match(dialog.body, /may still be running or spending money/);
    assert.match(sent[0].reason, /the listed start may still be working or spending money\.$/);
    assert.match(sent[1].reason, /the listed starts may still be working or spending money\.$/);
});

test('the mounted Resume choice retranslates around the same literal facts and confirms the exact original decision', async (t) => {
    const { setup } = await import('./dashboard_dom_fixture.js');
    const { applyPayload, currentPayload, pendingMisses, setMissTransport } = await import('../modules/i18n.js');
    const { window } = setup(t);
    const previous = currentPayload();
    setMissTransport(async () => null);
    const take = payload => {
        const page = globalThis.document;
        try { globalThis.document = undefined; applyPayload(payload); } finally { globalThis.document = page; }
        window.dispatchEvent({ type: 'ouro:language-changed' });
    };
    t.after(() => { take(previous); setMissTransport(null); });
    const id = 'w<original>';
    const taskId = 'earlier<&>';
    const invocation = 'lost<&>';
    const choice = 'delegate_start:original/choice';
    const calls = [];
    const running = resumeTaskAction(id, { toast() {}, resume: async (target, body) => {
        calls.push([target, body]);
        if (!body) throw Object.assign(new Error('held'), { status: 409, body: { acceptable_unknown: [choice],
            blockers: [{ kind: 'delegated_run', task_id: taskId, invocation_id: invocation, choice_id: choice, read_only: true }] } });
        return { ok: true };
    } });
    await Promise.resolve(); // Resume's rejected request enters the confirmation before yielding.
    const dialog = document.body.querySelector('[role="dialog"]');
    const body = dialog.querySelector('[data-confirm-body]');
    const label = dialog.querySelector('dt');
    const value = dialog.querySelector('dd');
    const button = dialog.querySelector('[data-confirm-ok]');
    const disclosure = dialog.querySelector('details');
    assert.ok(body.hasAttribute('data-i18n-fmt') && label.hasAttribute('data-i18n-fmt'));
    assert.ok(value.hasAttribute('data-i18n-authored'));
    assert.equal(disclosure.hasAttribute('open'), true);
    button.focus();
    take({ language: 'fr', entries: {
        'Resume the saved task {id} without waiting for the listed result?': { text: 'Continuer la tâche {id} ?' },
        'Task {id}': { text: 'Tâche {id}' }, 'Start request {id}': { text: 'Requête {id}' },
        'Resume anyway': { text: 'Reprendre' }, [taskId]: { text: 'WRONG TRANSLATION' },
    } });
    assert.match(body.textContent, /^Continuer la tâche w<original> \?/);
    assert.equal(label.textContent, `Tâche ${taskId}`);
    assert.equal(value.textContent, `Requête ${invocation}`);
    assert.equal(button.textContent, 'Reprendre');
    assert.equal(document.activeElement, button);
    assert.equal(disclosure.hasAttribute('open'), true);
    assert.ok(!pendingMisses().some(key => [id, taskId, invocation, choice].some(fact => key.includes(fact))));
    assert.deepEqual(calls, [[id, undefined]]);
    await dialog.parentElement.fire('click', { target: button });
    await running;
    assert.deepEqual(calls, [[id, undefined], [id, { accept_unknown: [choice],
        reason: 'The owner accepted that the listed start may still be working or spending money.' }]]);
});

test('a Resume the owner cancels at that choice sends nothing; the next press asks again and Resume anyway sends the ids once', async () => {
    const choice = 'delegate_start:pred/pred/lost/succ///hold';
    const start = { kind: 'delegated_run', task_id: 'pred', invocation_id: 'lost', run_id: '', state: 'stop_unknown',
        stop_outcome: 'pending_invocation_unbound', read_only: true, choice_id: choice };
    const calls = [];
    const resume = async (id, body) => {
        calls.push(body ?? null);
        if (!body) throw Object.assign(new Error('held'), { status: 409, body: {
            error: 'predecessor_writers_unsettled', blockers: [start], acceptable_unknown: [choice] } });
        return { ok: true };
    };
    const toasts = [];
    const toast = (text, kind) => toasts.push([text, kind]);
    const asked = [];
    const answer = (confirmed) => async (dialog) => { asked.push(dialog.confirmLabel); return confirmed; };

    await resumeTaskAction('succ-choice', { resume, toast, askOwner: answer(false) });
    assert.deepEqual(calls, [null], 'Cancel sends nothing beyond the Resume that asked');
    assert.deepEqual(toasts, [], 'and says nothing: the task stays held');
    assert.equal(resumeEligible('succ-choice', () => true), true, 'the press ended with its answer: the next one is free');

    await resumeTaskAction('succ-choice', { resume, toast, askOwner: answer(true) });
    assert.deepEqual(calls.slice(1), [null, { accept_unknown: [choice],
        reason: 'The owner accepted that the listed start may still be working or spending money.' }]);
    assert.deepEqual(asked, ['Resume anyway', 'Resume anyway'], 'each press asked for itself');
    assert.deepEqual(toasts, [['Resuming: the task returns to the queue.', 'info']]);
});

// The one registry of a task's pending controls (docs/DESIGN.md "Work status": a press is pending until its answer and its
// reconciling read are in). A Resume door reads `resumeEligible`, so a census older than the press is no leave to send
// again; a menu reads `taskControlBusy` (a request awaiting its answer), which a Resume only awaiting its read is not.
test('a Resume keeps its task pending until the read that reconciles it has settled, whatever the answer was', async () => {
    const unknownOutcome = Object.assign(new Error('x'), { status: 409, body: { error: 'owner_pause_effects_unsettled',
        blockers: [{ kind: 'tool_handoff', task_id: 'held', tool: 'run_command', reason: 'local_completion_unknown' }],
        acceptable_unknown: ['op-1'] } });
    const answers = [
        ['accepted', async () => ({ ok: true })],
        ['refused', async () => { throw Object.assign(new Error('replay_unsafe'), { status: 409, body: { message: 'Not safe to replay.' } }); }],
        ['a network failure', async () => { throw new TypeError('Failed to fetch'); }],
        ['an unknown acknowledgement', async () => null],
        ['a declined Resume anyway', async () => { throw unknownOutcome; }],
    ];
    for (const [name, answer] of answers) {
        const id = `pending-${name.replaceAll(' ', '-')}`;
        const sent = [];
        const resume = async (task) => { sent.push(task); return answer(); };
        let reread;
        const settle = () => new Promise((resolve) => { reread = resolve; });
        const toast = () => {};
        const first = resumeTaskAction(id, { resume, toast, askOwner: async () => false, settle });
        for (let waited = 0; !reread && waited < 50; waited += 1) await new Promise((resolve) => setTimeout(resolve, 0));
        assert.ok(reread, `${name}: its reconciling read is out`);
        assert.equal(resumeEligible(id, () => true), false, `${name}: pending while that read is out`);
        assert.equal(taskControlBusy(id), false, `${name}: but no request is out: a menu stays enabled`);
        await resumeTaskAction(id, { resume, toast, settle: () => { throw new Error('a pending task reads nothing for a second press'); } });
        assert.deepEqual(sent, [id], `${name}: a second press of the pending task sends nothing`);
        reread();
        await first;
        assert.equal(resumeEligible(id, () => true), true, `${name}: the pending ends with its read`);
        assert.equal(resumeEligible(id, () => false), false, `${name}: and still follows the caller's own authority`);
        assert.equal(await resumeTaskAction(id, { resume: async () => ({ ok: true }), toast }), undefined);
    }
});

test('a Resume whose reconciling read fails still releases its task, and the failure reaches the door', async () => {
    const sent = [];
    const resume = async (id) => { sent.push(id); return { ok: true }; };
    await assert.rejects(resumeTaskAction('read-fails', { resume, toast: () => {}, settle: async () => { throw new Error('read lost'); } }),
        /read lost/);
    assert.equal(resumeEligible('read-fails', () => true), true, 'a read that ended badly is no lock');
    await resumeTaskAction('read-fails', { resume, toast: () => {} });
    assert.deepEqual(sent, ['read-fails', 'read-fails'], 'the owner\'s retry sends');
});

// Every pending control is a lease its own operation gives back, and only that one. A Stop or a Hurry that ends (a
// refusal too) must not free the wait of a Resume for its reconciling read: a census read before the Resume's answer
// would then unlock a second Resume. Stop stays available throughout; nothing forbids it to keep the wait.
test("a Stop, a Hurry or a second Stop that ends — refused too — frees only its own lease, never a Resume's wait", async (t) => {
    const prior = globalThis.fetch;
    t.after(() => { globalThis.fetch = prior; });
    const posts = [];
    globalThis.fetch = (url, init) => new Promise((resolve) => { posts.push({ url, method: init.method, resolve }); });
    const reply = (index, ok = true) => posts[index].resolve({ ok, status: ok ? 200 : 409,
        json: async () => (ok ? { ok: true } : { error: 'refused by the server' }) });
    const until = async (ready) => {
        for (let waited = 0; !ready() && waited < 100; waited += 1) await new Promise((resolve) => setImmediate(resolve));
        assert.ok(ready());
    };
    const id = 'lease-task';
    let reread;
    const waiting = resumeTaskAction(id, { resume: async () => ({ ok: true }), toast: () => {},
        settle: () => new Promise((resolve) => { reread = resolve; }) });
    await until(() => reread);
    const state = () => [resumeEligible(id, () => true), taskControlBusy(id)];
    assert.deepEqual(state(), [false, false], 'a Resume awaiting its read holds the task; no request is out');

    const refused = requestStop(id, 'stop_now');
    await until(() => posts.length === 1);
    assert.deepEqual(state(), [false, true], 'a Stop awaiting its answer is a request out');
    reply(0, false);
    await assert.rejects(refused, /refused by the server/);
    assert.deepEqual(state(), [false, false], 'a refused Stop frees nothing of the Resume');

    const accepted = requestStop(id, 'stop_now');
    await until(() => posts.length === 2);
    reply(1);
    assert.equal((await accepted).ok, true);
    assert.deepEqual(state(), [false, false], 'an accepted Stop frees nothing of the Resume');

    const hurried = requestHurry(id);
    await until(() => posts.length === 3);
    assert.match(posts[2].url, /\/hurry$/);
    reply(2);
    await hurried;
    assert.deepEqual(state(), [false, false], 'a Hurry frees nothing of the Resume');
    const hurryRefused = requestHurry(id);
    await until(() => posts.length === 4);
    reply(3, false);
    await assert.rejects(hurryRefused);
    assert.deepEqual(state(), [false, false], 'a refused Hurry neither');

    // Two Stops at once (a Wrap up, then its hard escalation): the first to end leaves the second's request out.
    const soft = requestStop(id, 'finalize');
    const hard = requestStop(id, 'stop_now');
    await until(() => posts.length === 6);
    reply(4);
    await soft;
    assert.deepEqual(state(), [false, true], 'the first Stop ended; the second still awaits its answer');
    reply(5);
    await hard;
    assert.deepEqual(state(), [false, false], 'both ended: only the Resume still holds the task');

    const sentAgain = [];
    await resumeTaskAction(id, { resume: async (task) => { sentAgain.push(task); return { ok: true }; }, toast: () => {} });
    assert.deepEqual(sentAgain, [], 'throughout, a second Resume of the pending task sent nothing');
    reread();
    await waiting;
    assert.deepEqual(state(), [true, false], 'the Resume\'s read settled: the task is free again');
});

test("a work menu keeps Stop available while its Resume awaits its read: neither that Stop nor the read's end frees the wait early", async (t) => {
    const { closeTaskControlMenu } = await import('../modules/task_control_menu.js');
    const { openWorkControls } = await import('../modules/work_status.js');
    const { installDomDouble } = await import('./dom_double.js');
    const env = installDomDouble();
    const prior = { observer: globalThis.IntersectionObserver, fetch: globalThis.fetch };
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    const posts = [];
    globalThis.fetch = (url, init) => new Promise((resolve) => { posts.push({ url, method: init.method, resolve }); });
    t.after(() => { closeTaskControlMenu(); Object.assign(globalThis, { IntersectionObserver: prior.observer, fetch: prior.fetch }); env.restore(); });
    const reply = (index, ok = true) => posts[index].resolve({ ok, status: ok ? 200 : 409, json: async () => (ok ? { ok: true } : { error: 'refused' }) });
    const until = async (ready) => {
        for (let waited = 0; !ready() && waited < 100; waited += 1) await new Promise((resolve) => setImmediate(resolve));
        assert.ok(ready());
    };
    const anchor = env.doc.createElement('button');
    env.doc.body.append(anchor);
    const id = 'held-task';
    const work = { episode: { task_id: id }, controls: [{ action: 'resume', target: id },
        { action: 'stop', target: id, scope: 'cascade' }] };
    const rereads = [];
    let end;
    const afterAction = (action) => {
        rereads.push(action);
        return action === 'resume' ? new Promise((resolve) => { end = resolve; }) : undefined;
    };
    const items = (menu) => menu.querySelectorAll('[data-task-control]').map((item) => [item.dataset.taskControl, item.disabled]);
    const free = () => resumeEligible(id, () => true);

    const first = openWorkControls(anchor, work, { withResume: true, afterAction });
    assert.deepEqual(items(first), [['resume', false], ['stop_now', false]]);
    first.querySelector('[data-task-control="resume"]').click();
    await until(() => posts.length === 1);
    assert.match(posts[0].url, /\/resume$/);
    reply(0);
    await until(() => end);
    assert.deepEqual(rereads, ['resume'], "its read is the Resume's own, asked once");
    assert.deepEqual([free(), taskControlBusy(id)], [false, false], 'the answer is in: the Resume awaits its read, no request is out');

    // Reopened meanwhile: Stop is there and enabled, Resume is not offered again.
    const again = openWorkControls(anchor, work, { withResume: true, afterAction });
    assert.deepEqual(items(again), [['stop_now', false]]);
    again.querySelector('[data-task-control="stop_now"]').click();
    await until(() => posts.length === 2);
    assert.match(posts[1].url, /\/cancel$/);
    assert.deepEqual([free(), taskControlBusy(id)], [false, true], 'the Stop awaits its answer');
    reply(1, false);  // refused
    await until(() => !taskControlBusy(id));
    assert.equal(free(), false, 'a refused Stop frees nothing of the Resume');
    assert.equal(posts.filter((post) => post.url.endsWith('/resume')).length, 1, 'one Resume POST so far');

    end();  // the Resume's read settles
    await until(free);
    const later = openWorkControls(anchor, work, { withResume: true, afterAction });
    assert.deepEqual(items(later), [['resume', false], ['stop_now', false]], 'the task is free: Resume is offered again');
    assert.equal(rereads.filter((action) => action === 'resume').length, 1, 'one read for the one Resume');
});

// Activity's own dispatch (activity.js `afterTaskControl`): a Resume's settle is its bounded state read alone, and the
// page's schedules/services reads — started beside the confirmation — never enter it. The menu awaits exactly what
// `afterAction('resume')` returns, so this pins the seam that keeps an unrelated read from prolonging the pending.
test("Activity's Resume confirmation is its own bounded state read: an independent schedules read never prolongs it", async (t) => {
    const { closeTaskControlMenu } = await import('../modules/task_control_menu.js');
    const { openWorkControls } = await import('../modules/work_status.js');
    const { installDomDouble } = await import('./dom_double.js');
    const env = installDomDouble();
    const prior = { observer: globalThis.IntersectionObserver, fetch: globalThis.fetch };
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    const posts = [];
    globalThis.fetch = (url, init) => new Promise((resolve) => { posts.push({ url, method: init.method, resolve }); });
    t.after(() => { closeTaskControlMenu(); Object.assign(globalThis, { IntersectionObserver: prior.observer, fetch: prior.fetch }); env.restore(); });
    const until = async (ready) => {
        for (let waited = 0; !ready() && waited < 100; waited += 1) await new Promise((resolve) => setImmediate(resolve));
        assert.ok(ready());
    };
    const anchor = env.doc.createElement('button');
    env.doc.body.append(anchor);
    const id = 'act-task';
    const work = { episode: { task_id: id }, controls: [{ action: 'resume', target: id },
        { action: 'stop', target: id, scope: 'cascade' }] };
    const items = (menu) => menu.querySelectorAll('[data-task-control]').map((item) => [item.dataset.taskControl, item.disabled]);
    const free = () => resumeEligible(id, () => true);

    // A Resume's settle is the bounded state read alone; an independent schedules read stays out the whole time.
    // afterAction runs only when something is pressed, so the healthy menu below can carry it from the start.
    let stateRead = null;
    const afterAction = (action) => (action === 'resume'
        ? new Promise((resolve) => { stateRead = resolve; })
        : new Promise(() => {}));  // an unrelated read that never settles: it must not be awaited

    // The healthy control first: free, both offered and enabled.
    const menu = openWorkControls(anchor, work, { withResume: true, afterAction });
    assert.deepEqual(items(menu), [['resume', false], ['stop_now', false]], 'nothing pending: Resume and Stop are offered, both enabled');
    menu.querySelector('[data-task-control="resume"]').click();
    await until(() => posts.length === 1);
    assert.match(posts[0].url, /\/resume$/);
    posts[0].resolve({ ok: true, status: 200, json: async () => ({ ok: true }) });
    await until(() => stateRead);
    assert.deepEqual([free(), taskControlBusy(id)], [false, false], 'the answer is in: only its own bounded read is awaited');
    stateRead();  // the bounded read settles while the independent one is still out
    await until(free);
    assert.equal(posts.filter((post) => post.url.endsWith('/resume')).length, 1, 'one Resume POST, one confirmation');
    const later = openWorkControls(anchor, work, { withResume: true, afterAction });
    assert.ok(later.querySelector('[data-task-control="resume"]'), 'free again with the independent read still out: Resume is offered');
});

test('a held model answer receiver is worded by what is known', () => {
    assert.equal(heldWorkFacts([{ kind: 'model_handoff', task_id: 't-1', reason: 'local_completion_unknown' }]),
        'it is unknown whether the model answer receiver of task t-1 ended: its worker cannot be proven ended');
    assert.equal(heldWorkFacts([{ kind: 'model_handoff', task_id: 't-1', reason: 'local_call_live' }]),
        'a model answer for task t-1 is awaited by a live worker');
    assert.equal(heldWorkFacts([{ kind: 'model_handoff', reason: 'no_local_receiver' }]),
        'a model request has no recorded result');
});

test('an accepted Resume keeps its own words and names the gap its Pause did not wait for', async () => {
    const { membershipGapWords } = await import('../modules/task_control_menu.js');
    const toasts = [];
    const toast = (...args) => toasts.push(args);
    const gaps = { rows: [{ task_id: 'stray', reason: 'body_unreadable' }, { task_id: 'stray-2', reason: 'body_not_object' }],
        count: 2 };
    // The server's own answer (queue_transitions.resume_budget_paused_task): its message words the same fact.
    await resumeTaskAction('gap-root', { resume: async () => ({ ok: true, membership_gaps: gaps,
        message: 'Resume accepted. The Pause did not wait for 2 saved task records ...' }), toast });
    assert.deepEqual(toasts[0], ['Resuming: the task returns to the queue.', 'info', { translate: false }]);
    assert.deepEqual(toasts[1], ['The Pause did not wait for 2 saved task records that could not be read and that '
        + 'nothing ties to this task (stray, stray-2); whether they belong here is unknown.', 'warn',
    { ttl: 0, dismissLabel: 'Dismiss notice', translate: false }]);
    toasts.length = 0;
    await resumeTaskAction('tree-gap', { resume: async () => ({ ok: true, tree_only: true,
        membership_gaps: { rows: [{ task_id: 'x', reason: 'identity_mismatch' }], count: 1 } }), toast });
    assert.equal(toasts[0][0], 'Resumed. Ouroboros or you choose which subagents continue.');
    assert.match(toasts[1][0], /^The Pause did not wait for 1 saved task record .* \(x\); whether it belongs here is unknown\.$/);
    toasts.length = 0;
    await resumeTaskAction('plain', { resume: async () => ({ ok: true }), toast });
    assert.deepEqual(toasts, [['Resuming: the task returns to the queue.', 'info', { translate: false }]], 'no gap, no second notice');
    // Malformed or empty gaps say nothing rather than guess.
    for (const bad of [null, {}, { count: 0, rows: [] }, { count: '2', rows: [] }, { count: -1 }]) {
        assert.equal(membershipGapWords(bad, 'resume'), '');
    }
    assert.equal(membershipGapWords({ count: 1, rows: [{ task_id: 'a' }] }, 'pause'), '', 'only the two actions');
    assert.match(membershipGapWords({ count: 3, rows: [] }, 'continue'), /\(…\)/, 'a count without names still counts');
});

test('a Resume refusal is said in the sentence the server answered with, never its code or a client copy of the words', async () => {
    const { resumeRefusalWords } = await import('../modules/task_control_menu.js');
    const refused = (body) => Object.assign(new Error(body.error), { status: 409, body });
    // The server owns the money refusals' words (`work_stop.resume_outcome`, tested there against the real 409).
    const message = 'Resume refused: a sentence only the server owns.';
    for (const error of ['consciousness_allowance_exhausted', 'consciousness_disabled', 'budget_still_exhausted', 'root_hard_cap_exhausted']) {
        assert.equal(resumeRefusalWords(refused({ error, task_id: 'w', message })), message, error);
    }
    const toasts = [];
    await resumeTaskAction('wake-held', { resume: async () => { throw refused({ error: 'consciousness_disabled', message }); },
        toast: (...args) => toasts.push(args) });
    assert.deepEqual(toasts, [[message, 'error', { translate: false }]]);
    // An answer with no sentence keeps the generic failure: the client holds no words of the server's.
    assert.equal(resumeRefusalWords(refused({ error: 'consciousness_disabled' })), 'Resume refused: consciousness_disabled');
});

test('typed Resume refusals use exact dictionary hits, with no translation request for recorded details', async () => {
    const prior = currentPayload(), seen = [], toast = (...args) => seen.push(args);
    const message = 'Resume refused: consciousness is off.';
    const translated = 'Возобновление отклонено: сознание выключено.';
    const unknown = 'Resume refused: the saved record for private-task-0874 is unreadable.';
    const held = 'Resume refused: it is not paused. Server hold detail.';
    applyPayload({ language: 'ru', entries: { [message]: { text: translated }, [held]: { text: 'Must stay literal' } } });
    try {
        for (const [status, body, words] of [
            [409, { error: 'consciousness_disabled', message }, translated],
            [503, { error: 'snapshot_not_persisted', resume_refused: true, message: unknown }, unknown],
            [409, { error: 'task_not_budget_paused', project_admission_hold: { explanation: 'Server hold detail.' }, message: held }, held],
        ]) {
            const error = Object.assign(new Error(body.error), { status, body });
            await resumeTaskAction('private-task-0874', { resume: async () => { throw error; }, toast });
            assert.deepEqual(seen.pop(), [words, 'error', { translate: false }]);
        }
        assert.deepEqual(pendingMisses(), []);
    } finally { applyPayload(prior); }
});

test('a consciousness wake resumed at its daily share says the room its Resume gave it, and only a number says one', async () => {
    const { resumeAcceptedWords } = await import('../modules/task_control_menu.js');
    const toasts = [];
    await resumeTaskAction('wake-held', { resume: async () => ({ ok: true, consciousness_resume: { additional_usd: 4.5 } }),
        toast: (...args) => toasts.push(args) });
    assert.deepEqual(toasts, [['Resuming: the task returns to the queue. It may spend up to $4.50 more of the consciousness '
        + 'allowance.', 'info', { translate: false }]]);
    assert.equal(resumeAcceptedWords({ ok: true, consciousness_resume: { additional_usd: 0 } }),
        'Resuming: the task returns to the queue. The consciousness allowance gives it nothing more, so it may pause again.');
    // The limit all work shares, whose name the answer does not carry, stands beside the allowance: what it leaves of the room now is said as an observation.
    assert.equal(resumeAcceptedWords({ ok: true, consciousness_resume: { additional_usd: 4.5, available_now_usd: 1.25 } }),
        'Resuming: the task returns to the queue. It may spend up to $4.50 more of the consciousness allowance; '
        + '$1.25 of it is available now under the spending limit.');
    for (const now of [undefined, null, '1', -1, 4.5]) {  // an older receipt, an unreadable or no narrower value says nothing of it
        assert.equal(resumeAcceptedWords({ ok: true, consciousness_resume: { additional_usd: 4.5, available_now_usd: now } }),
            'Resuming: the task returns to the queue. It may spend up to $4.50 more of the consciousness allowance.', String(now));
    }
    for (const room of [undefined, null, '4.5', -1, Number.NaN, {}]) {
        assert.equal(resumeAcceptedWords({ ok: true, consciousness_resume: { additional_usd: room } }),
            'Resuming: the task returns to the queue.', `${String(room)}: no amount is guessed`);
    }
    assert.equal(resumeAcceptedWords({ ok: true }), 'Resuming: the task returns to the queue.');
});

test('a gap notice keeps all its words beside its close button; the page stack it cuts is a keyboard region', async (t) => {
    const { announceMembershipGap } = await import('../modules/task_control_menu.js');
    const { showToast } = await import('../modules/toast.js');
    const { installDomDouble } = await import('./dom_double.js');
    const env = installDomDouble();
    const observer = globalThis.ResizeObserver;
    const observers = [];
    globalThis.ResizeObserver = class {
        constructor(callback) {
            this.callback = callback;
            this.observed = new Set();
            this.unobserved = [];
            observers.push(this);
        }
        observe(target) { this.observed.add(target); }
        unobserve(target) {
            this.observed.delete(target);
            this.unobserved.push(target);
        }
        disconnect() { this.observed.clear(); }
        trigger() { this.callback(); }
    };
    t.after(() => { env.restore(); globalThis.ResizeObserver = observer; });
    const make = env.doc.createElement;
    // The double has no layout: the measures are given (the browser lane measures them). Cut, the notice runs 900 px
    // down a 40 px window; released, it fits it.
    let cut = true;
    env.doc.createElement = (tag) => Object.defineProperties(make(tag), {
        scrollHeight: { get: () => (cut ? 900 : 40) }, clientHeight: { value: 40 },
        offsetTop: { value: 0, writable: true }, offsetHeight: { get: () => (cut ? 900 : 40) } });
    const rows = Array.from({ length: 20 }, (_, n) => ({ task_id: `${String(n).padStart(2, '0')}-${'f'.repeat(30)}`,
        reason: 'body_unreadable' }));
    const words = announceMembershipGap({ rows, count: 23 }, 'resume');
    const stack = env.doc.getElementById('toast-stack');
    const toast = stack.querySelector('.toast-warn');
    assert.equal(observers.length, 1, 'the page stack and its notices share one ResizeObserver');
    assert.ok(observers[0].observed.has(stack) && observers[0].observed.has(toast));
    const [box, close] = toast.children;
    assert.equal(box.className, 'toast-words scroll-fade-y');
    assert.equal(box.textContent, words, 'every name stays in the notice');
    assert.match(words, /\(00-f+, 01-f+, .*, 19-f+, …\); whether they belong here is unknown\.$/);
    assert.ok(!box.hasAttribute('tabindex'), 'the words never scroll on their own: the stack does');
    assert.deepEqual([stack.tabIndex, stack.getAttribute('role'), stack.getAttribute('aria-label')],
        [0, 'region', 'Scrollable notices']);
    assert.equal(close.getAttribute('aria-label'), 'Dismiss notice');
    // The words a cut column's edge hides carry the shared edge and the column's window; padding the column scrolls
    // into hides none. The double has no layout, so the places are given: a 40 px window over words 10-310 px down.
    toast.offsetTop = 0;
    toast.rect = { left: 0, right: 100, width: 100, top: 0, bottom: 330, height: 330 };
    box.rect = { left: 0, right: 80, width: 80, top: 10, bottom: 310, height: 300 };
    const edge = (at) => {
        stack.scrollTop = at;
        stack.emit('scroll');
        return [box.hasAttribute('data-scroll-above'), box.hasAttribute('data-scroll-below'),
            box.style.getPropertyValue('--toast-view-top'), box.style.getPropertyValue('--toast-view-height')];
    };
    assert.deepEqual(edge(0), [false, true, '-10px', '40px'], 'cut at the bottom: the window begins above the words');
    assert.deepEqual(edge(100), [true, true, '90px', '40px'], 'cut at both edges');
    assert.deepEqual(edge(290), [true, false, '280px', '40px'], 'cut at the top');
    assert.deepEqual(edge(320), [false, false, '', ''], 'words wholly out of sight show no edge');
    box.rect = { ...box.rect, bottom: 30, height: 20 };
    assert.deepEqual(edge(0), [false, false, '', ''], 'words inside the window show none, though the column scrolls');
    box.rect = { ...box.rect, bottom: 310, height: 300 };
    assert.deepEqual(edge(0), [false, true, '-10px', '40px']);
    // A notice above growing inside a capped column shifts this notice without resizing the stack; the shared
    // ResizeObserver recomputes --toast-view-top for the shifted words.
    toast.offsetTop = 20;
    observers[0].trigger();
    assert.deepEqual(
        [box.hasAttribute('data-scroll-above'), box.hasAttribute('data-scroll-below'),
            box.style.getPropertyValue('--toast-view-top'), box.style.getPropertyValue('--toast-view-height')],
        [false, true, '-30px', '40px'], 'shifted within the window moves --toast-view-top to the real cut',
    );
    toast.offsetTop = 0;
    observers[0].trigger();
    assert.deepEqual(
        [box.hasAttribute('data-scroll-above'), box.hasAttribute('data-scroll-below'),
            box.style.getPropertyValue('--toast-view-top'), box.style.getPropertyValue('--toast-view-height')],
        [false, true, '-10px', '40px'],
    );
    cut = false;  // released: the next measure clears the edge
    stack.emit('scroll');
    assert.deepEqual([box.hasAttribute('data-scroll-above'), box.hasAttribute('data-scroll-below'),
        box.style.getPropertyValue('--toast-view-top')], [false, false, ''], 'a column that fits fades nothing');
    cut = true;
    assert.deepEqual(edge(0), [false, true, '-10px', '40px']);
    toast.classList.add('is-hiding');  // a notice on its way out is left as it was
    assert.deepEqual(edge(320), [false, true, '-10px', '40px']);
    toast.classList.remove('is-hiding');
    cut = false;
    stack.scrollTop = 0;  // released: an engine clamps the column's offset to its shorter scroll (the double does not)
    toast.dispose();
    assert.ok(observers[0].observed.has(stack) && !observers[0].observed.has(toast),
        'disposing a notice stops observing it while keeping the stack watched');
    assert.ok(!stack.hasAttribute('tabindex') && !stack.hasAttribute('role') && !stack.hasAttribute('aria-label'),
        'once everything fits again the stack is no keyboard stop');
    const shortNotice = showToast('One short notice.', 'warn', { ttl: 0, dismissLabel: 'Dismiss notice' });
    const short = shortNotice.children[0];
    assert.equal(short.className, 'toast-words scroll-fade-y');
    assert.ok(!stack.hasAttribute('tabindex'), 'words that fit make no keyboard stop');
    const plain = showToast('Saved.', 'ok', { ttl: 0 });
    assert.equal(plain.querySelector('.toast-words')?.textContent, 'Saved.');
    assert.equal(plain.querySelector('.toast-dismiss')?.getAttribute('aria-label'), 'Dismiss notice',
        'a non-expiring toast always has a keyboard-reachable close');
    assert.equal(observers.length, 1, 'additional global notices reuse the stack observer');
    assert.ok(observers[0].observed.has(shortNotice) && observers[0].observed.has(plain));
    shortNotice.dispose();
    plain.dispose();
    plain.dispose();
    assert.deepEqual(observers[0].unobserved, [toast, shortNotice, plain],
        'every observed global notice is unobserved once on dispose');
    assert.deepEqual([...observers[0].observed], [stack], 'only the page stack remains observed');
    // A notice with no host goes to the page's one stack at the top right.
    assert.equal(env.doc.body.querySelectorAll('.toast-stack').length, 1);
});

// The toast's close is a small plain × in its top corner: the quiet icon control, without a plate even on hover, never
// the shell's round capsule; its place beside one line of words is measured in the browser
// (tests/test_toast_glide_browser.py). The material is guarded with the other floating objects
// (tests/test_floating_material_static.py). Rules are read parsed, every rule naming the bare selector, so a later
// override counts.
function cssDeclarations(css, selector) {
    const out = {};
    for (const [, selectors, body] of css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
        if (!selectors.split(',').map((part) => part.trim().replace(/\s+/g, ' ')).includes(selector)) continue;
        for (const decl of body.split(';')) {
            const at = decl.indexOf(':');
            if (at > 0) (out[decl.slice(0, at).trim()] ||= []).push(decl.slice(at + 1).trim().replace(/\s+/g, ' '));
        }
    }
    return out;
}

test('a toast\'s close is the plain corner ×, never a plate; a tone is its words\' ink', async (t) => {
    const { showToast } = await import('../modules/toast.js');
    const { installDomDouble } = await import('./dom_double.js');
    const env = installDomDouble();
    t.after(() => env.restore?.());
    const notice = showToast('Some saved history could not be loaded.', 'danger', { ttl: 0, haptic: false,
        action: { label: 'Retry', run() {} } });
    const parts = [...notice.children];
    const close = parts.at(-1);
    assert.ok(close.classList.contains('toast-dismiss') && close.classList.contains('btn-ghost'));
    assert.ok(!close.classList.contains('shell-icon-control'), 'the close is no shell capsule');
    assert.deepEqual(parts.map((node) => ['toast-words', 'toast-action', 'toast-dismiss']
        .find((name) => node.classList.contains(name))), ['toast-words', 'toast-action', 'toast-dismiss']);
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
    assert.equal(cssDeclarations(css, '.toast > .toast-dismiss')['box-shadow'], undefined);
    assert.deepEqual(cssDeclarations(css, '.toast > .toast-dismiss:not(:disabled):hover').background, ['transparent'],
        'no plate on hover either: the ghost control\'s quiet hover fill is taken back');
    for (const tone of ['.toast-ok', '.toast-danger', '.toast-warn', '.toast-muted']) {
        const rule = cssDeclarations(css, tone);
        assert.ok(rule.color, `${tone}: a tone is ink`);
        assert.equal(Object.keys(rule).some((name) => name.startsWith('border') || name.startsWith('background')), false,
            `${tone}: a tone is ink, never an edge or a fill`);
    }
});

test('two unconfirmed effects are worded in the plural, as on the server', () => {
    assert.equal(heldWorkFacts([{ kind: 'tool_handoff', task_id: 't', tool: 'run_command',
        reason: 'returned_effect_unconfirmed', effects: ['started process', 'MCP request'] }]),
    'the run_command call of task t returned; its started process and MCP request are not confirmed');
});
