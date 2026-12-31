import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { fetchTaskDetailStrict } from '../modules/api_client.js';
import { createReviewHydrator } from '../modules/review_presentation.js';
import { TASK_CAUSE_PHRASES } from '../modules/task_reason_words.js';
import { clock } from '../modules/work_status.js';
import { ElementStub, installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
import { projection, room, work } from './work_fixture.js';

const chatId = 77;
const taskId = 'context-analysis';
const progress = {
    task_id: taskId, chat_id: chatId, role: 'assistant', is_progress: true,
    text: 'Inspecting the saved context', suggested_name: 'Context analysis',
    ts: '2026-09-15T10:00:00Z', history_id: 'progress:1',
};
const cost = (amount, final = false) => ({
    cost_accounting_status: 'available', accounted_upper_bound_usd_with_children: amount,
    cost_final: final, cost_with_children_partial: !final,
});
const reference = (amount, final = false) => ({
    task_id: taskId, chat_id: chatId, presentation_owner_task_id: taskId,
    role: 'system', is_progress: true, system_type: 'review_reference',
    surface: 'task_acceptance', state_revision: 'a'.repeat(64),
    ts: '2026-09-15T10:00:01Z', history_id: 'progress:2', ...cost(amount, final),
});

test('task detail hydration retries migration quietly and cancels on disposal', async t => {
    const previous = globalThis.fetch;
    let migrating = true, reads = 0;
    const statuses = [], applied = [];
    globalThis.fetch = async () => {
        reads += 1;
        return { ok: !migrating, status: migrating ? 503 : 200,
            json: async () => migrating ? { reason_code: 'migrating' } : { status: 'completed' } };
    };
    const hydrator = createReviewHydrator({ fetchDetail: fetchTaskDetailStrict,
        applyDetail: (_id, row) => applied.push(row), onState: (_id, state) => statuses.push(state) });
    t.after(() => { hydrator.clear(); globalThis.fetch = previous; });
    await hydrator.hydrate('task1');
    assert.equal(statuses.at(-1), 'loading');
    assert.equal(hydrator.ready('task1'), false);
    migrating = false;
    await new Promise(resolve => setTimeout(resolve, 750));
    assert.deepEqual(applied, [{ status: 'completed' }]);
    assert.equal(hydrator.ready('task1'), true);
    assert.equal(statuses.includes('error'), false);
    assert.equal(reads, 2);
    migrating = true;
    await hydrator.hydrate('task2');
    hydrator.clear();
    await new Promise(resolve => setTimeout(resolve, 750));
    assert.equal(reads, 3, 'closing the consumer cancels the pending migration retry');
    globalThis.fetch = async () => {
        reads += 1;
        return { ok: false, status: 503, json: async () => ({ reason_code: 'unavailable' }) };
    };
    await hydrator.hydrate('task3');
    assert.equal(statuses.at(-1), 'error');
    await new Promise(resolve => setTimeout(resolve, 750));
    assert.equal(reads, 4, 'ordinary failures keep their existing Retry contract');
});

function fixture(rows = [progress], domOptions) {
    const data = { rows, detail: { task_id: taskId, status: 'running',
        review_projection: { panels: [{ panel_id: 'accept', surface: 'task_acceptance',
            aggregate_signal: 'PASS', actors: [] }] },
    } };
    const calls = [];
    const snapshot = {
        supervisor_ready: true, active_chat_activities_complete: true,
        active_chat_activities: [{ activity_id: taskId, chat_id: chatId,
            project_id: 'context-project', kind: 'direct_chat', phase: 'thinking' }],
    };
    const env = installDom(async (url) => {
        calls.push(String(url));
        if (String(url).startsWith('/api/chat/history')) {
            return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, messages: data.rows }) };
        }
        if (data.stopStatus && String(url).endsWith('/cancel')) {
            await data.stopWait?.();  // a test may hold the answer to let a census land first
            return { ok: data.stopStatus < 400, status: data.stopStatus,
                json: async () => (data.stopStatus < 400 ? { ok: true } : { error: 'task not found or not active' }) };
        }
        if (String(url).startsWith('/api/tasks/')) {
            await data.detailWait?.();  // a test may hold this read to settle a census race
            if (data.detailError) throw new Error('task detail unavailable');
            if (data.detailMigrating) return { ok: false, status: 503, json: async () => ({ reason_code: 'migrating' }) };
            return { ok: true, json: async () => data.detail };
        }
        return { ok: true, json: async () => snapshot };
    }, domOptions);
    const handlers = new Map();
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
            isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set([chatId]), unreadCount: 0 },
        updateUnreadBadge() {},
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId, idPrefix: 'chat', mountEl: env.mount, asPanel: true,
    });
    let revision = 0;
    return {
        instance, handlers, calls, data, snapshot,
        card: (id = taskId) => walkCard(globalThis.document.byId.get('chat-messages'), id),
        async replay() {
            await instance.refreshHistory({ revision: ++revision });
            await new Promise((resolve) => setImmediate(resolve));
        },
        hydrate: () => instance.hydrateStateSnapshot(snapshot),
        send(row, channel = 'chat') {
            handlers.get(channel)(channel === 'log'
                ? { chat_id: chatId, data: { ...row, type: row.type ?? row.system_type }, ts: row.ts }
                : { ...row, content: row.text || '' });
        },
        destroy() { instance.destroy(); restoreDom(env.prior); },
    };
}

// A chip's status mark (docs/DESIGN.md "Status marks"): its shape and hue, or `none` while it is hidden.
const markOf = (chip) => {
    const mark = chip.firstElementChild;
    return mark && !mark.hidden ? `${mark.dataset.shape}/${mark.dataset.hue}` : 'none';
};
const anatomy = (card) => ({
    phase: card.querySelector('[data-live-phase]').textContent,
    hidden: card.querySelector('[data-live-phase]').hidden,
    mark: markOf(card.querySelector('[data-live-phase]')),
    notes: card.querySelector('[data-live-count]').textContent,
    activity: card.querySelector('[data-live-activity]').textContent,
});

const findDescendant = (node, selector) => node.querySelector(selector)
    || node.children.map(child => findDescendant(child, selector)).find(Boolean) || null;

for (const kind of ['direct_chat', 'managed_task']) {
    for (const censusFirst of [false, true]) {
        test(`${kind} paused review work reaches the real card from census hydration (census first=${censusFirst})`, async () => {
            const fx = fixture();
            try {
                const activity = fx.snapshot.active_chat_activities[0];
                Object.assign(activity, { kind, phase: 'budget_paused', pause_cause: 'owner', finishing_reviews: true });
                // The server's work for that row: paused by the owner's press, its launched reviews finishing beside
                // the Pause as its tail, and the Resume its door accepts (gateway/work_status.roll_up_work, controls_for).
                const pressed = '2026-09-15T10:00:00Z';
                const review = { kind: 'review', state: 'live', code: 'review_work_finishing', text: 'Review work finishing' };
                const project = () => Object.assign(fx.snapshot, projection(activity.chat_id ?? 1, [work(activity,
                    activity.phase === 'budget_paused' ? { activity: 'paused', mark: 'pause',
                        because: [{ code: 'paused_by_owner', text: 'You paused it', since: pressed,
                            by: { actor: 'owner', text: '', at: pressed } }],
                        tails: activity.finishing_reviews ? [review] : [], live: Boolean(activity.finishing_reviews),
                        controls: [{ action: 'resume', target: taskId }, { action: 'stop', target: taskId }] }
                        : { mark: 'moving', controls: [{ action: 'stop', target: taskId }] })],
                    room(activity.phase === 'budget_paused' ? 'paused' : 'working')));
                project();
                if (censusFirst) fx.hydrate();
                await fx.replay();
                if (!censusFirst) fx.hydrate();
                // The chip says the work's word alone; who paused it and what still finishes are its line.
                const phase = () => [fx.card().querySelector('[data-live-phase]').textContent,
                    fx.card().querySelector('[data-live-phase-secondary]').textContent];
                const paused = `You paused it · ${clock(pressed)}`;
                assert.deepEqual(phase(), ['Paused', `${paused} · Review work finishing`]);
                assert.ok(findDescendant(fx.card(), '[data-resume-run]'), 'Resume is available while reviews finish');
                // The owner's own Pause is their decision, not a move waiting for them: its bars in neutral ink.
                assert.deepEqual([markOf(fx.card().querySelector('[data-live-phase]')),
                    fx.card().querySelector('[data-live-phase]').dataset.chipTone], ['pause/ink', 'neutral']);
                for (const finishing of [true, false, true, undefined]) {
                    if (finishing === undefined) delete activity.finishing_reviews;
                    else activity.finishing_reviews = finishing;
                    project();
                    fx.hydrate();
                    assert.deepEqual(phase(), ['Paused', finishing ? `${paused} · Review work finishing` : paused],
                        'each body replaces the fact, including false or absence');
                    assert.ok(findDescendant(fx.card(), '[data-resume-run]'));
                }
                Object.assign(activity, { phase: 'working', finishing_reviews: true });
                project();
                fx.hydrate();
                assert.deepEqual(phase(), ['Working', ''], 'a stale fact cannot keep the resumed task paused');
                assert.equal(findDescendant(fx.card(), '[data-resume-run]'), null);
            } finally { fx.destroy(); }
        });
    }
}

test('a bound direct activity restores its Project card and survives progress/history replay', async () => {
    const fx = fixture();
    try {
        await fx.replay();
        assert.equal(fx.card().querySelector('[data-live-phase]').hidden, true,
            'history alone does not attest current activity');
        fx.hydrate();
        assert.equal(fx.card().querySelector('[data-live-phase]').hidden, false);
        fx.send(progress);
        await fx.replay();
        assert.equal(fx.card().querySelector('[data-live-phase]').hidden, false);
        assert.equal(markOf(fx.card().querySelector('[data-live-phase]')), 'moving/ink');
        assert.doesNotMatch(fx.card().querySelector('[data-live-meta]').innerHTML, /unconfirmed/);
        fx.send({ task_id: taskId, chat_id: chatId, role: 'system', system_type: 'task_summary',
            task_terminal_status: 'completed', ts: '2026-09-15T10:00:03Z', content: 'Done' });
        assert.equal(fx.card().dataset.finished, '1');
        assert.equal(fx.card().querySelector('[data-live-phase]').textContent, 'Done');
    } finally { fx.destroy(); }
});

for (const firstDetail of ['completed', 'running', 'unavailable', 'migrating']) {
    test(`a vanished direct activity reconciles its visible card from durable detail: ${firstDetail}`, async () => {
        const fx = fixture();
        try {
            await fx.replay();
            fx.hydrate();
            fx.send(progress);
            fx.snapshot.active_chat_activities = [];
            fx.data.detail.status = firstDetail === 'completed' ? 'completed' : 'running';
            fx.data.detailError = firstDetail === 'unavailable';
            fx.data.detailMigrating = firstDetail === 'migrating';
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(fx.calls.some((url) => url.startsWith('/api/tasks/')),
                'census absence must not suppress the existing durable-result reader');
            if (firstDetail !== 'completed') {
                assert.equal(fx.card().dataset.finished, '0', 'absence/failure is not a terminal fact');
                fx.data.detail.status = 'completed';
                fx.data.detailError = false;
                fx.data.detailMigrating = false;
                fx.hydrate();
                await new Promise((resolve) => setImmediate(resolve));
            }
            assert.equal(fx.card().dataset.finished, '1');
            assert.equal(fx.card().querySelector('[data-live-phase]').textContent, 'Done');
            assert.equal(markOf(fx.card().querySelector('[data-live-phase]')), 'dot/ok');
        } finally { fx.destroy(); }
    });
}

for (const ending of ['completed', 'cancelled']) test(`returning to a mounted root keeps it open until ${ending}`, async () => {
    const fx = fixture();
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { kind: 'managed_task', phase: 'working', cancelable: true });
        await fx.replay();
        fx.hydrate();
        fx.send(progress);
        const card = fx.card();
        assert.ok(findDescendant(card, '[data-cancel-run]'));

        fx.instance.leave();
        fx.snapshot.active_chat_activities = [];
        fx.data.detail = { task_id: taskId, status: 'completed', task_phase: 'finalizing',
            root_phase_checkpoint: { post_task_synthesis: 'completed' } };
        const reads = () => fx.calls.filter(url => url === `/api/tasks/${taskId}`).length;
        const before = reads();
        fx.instance.stay();
        fx.hydrate(); // no live task_done/answer; only the existing complete census and its detail reader
        await new Promise(resolve => setImmediate(resolve));
        assert.ok(reads() > before, 'the mounted card reconciled through task detail');
        assert.equal(fx.card(), card);
        assert.equal(card.dataset.finished, '0');
        assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, 'Finalizing…');
        assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'presentation debt does not restore Stop');

        if (ending === 'completed') {
            fx.send({ task_id: taskId, chat_id: chatId, role: 'assistant', text: 'The answer arrived.',
                ts: '2026-09-15T10:00:02Z', task_phase: 'finalizing', task_terminal_status: 'completed' });
            assert.equal(card.dataset.finished, '0', 'the answer frame can precede the publication receipt');
            delete fx.data.detail.task_phase;
        } else {
            fx.data.detail.status = ending; // even contradictory stale display data cannot override a recorded Stop
        }
        fx.hydrate();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(fx.card(), card);
        assert.equal(card.dataset.finished, '1');
        assert.equal(card.querySelector('[data-live-phase]').textContent, ending === 'completed' ? 'Done' : 'Stopped');
    } finally { fx.destroy(); }
});

test('a stored cancelable row that lends its task’s finalizing outcome re-offers no Stop on catch-up', async () => {
    const step = { ...progress, task_attempt: 7, narration: true, cancelable: true };
    const outcome = { task_id: taskId, task_attempt: 7, status: 'completed', outcome_phase: 'done',
        outcome_axes: { lifecycle: { status: 'completed' } } };
    const fx = fixture([step]);
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { kind: 'managed_task', phase: 'working', task_attempt: 7 });
        await fx.replay();
        fx.hydrate();
        fx.send(step);
        const card = fx.card();
        assert.ok(findDescendant(card, '[data-cancel-run]'), 'the running task offers Stop');
        // The answer is owed: leaving and returning finds the task gone from the census, and durable
        // detail holds Done + Finalizing…; the departed task’s stored Stop authority left with it.
        fx.instance.leave();
        fx.snapshot.active_chat_activities = [];
        fx.data.detail = { ...outcome, task_phase: 'finalizing' };
        fx.instance.stay();
        fx.hydrate();
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
        assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, 'Finalizing…');
        assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'the held card offers no Stop');
        // The released history read lends the same stored row — stamped cancelable while the task
        // ran — its task’s real finalizing outcome. The marker spoke for the queue then, not now.
        fx.data.rows = [{ ...step, outcome_axes: outcome.outcome_axes, task_phase: 'finalizing', outcome_final: false }];
        await fx.replay();
        assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
        assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, 'Finalizing…');
        assert.equal(findDescendant(card, '[data-cancel-run]'), null,
            'a row that carries its task’s outcome cannot re-grant Stop authority');
    } finally { fx.destroy(); }
});

test('a stale same-attempt live replica re-offers no Stop after census and detail retired it', async () => {
    const attempt = 7;
    const step = { ...progress, task_attempt: attempt, narration: true, cancelable: true };
    const outcome = { task_id: taskId, task_attempt: attempt, status: 'completed', outcome_phase: 'done',
        outcome_axes: { lifecycle: { status: 'completed' } } };
    for (const channel of ['chat', 'log']) {
        const fx = fixture([step]);
        try {
            Object.assign(fx.snapshot.active_chat_activities[0], { kind: 'managed_task', phase: 'working', task_attempt: attempt });
            await fx.replay();
            fx.hydrate();
            fx.send(step);
            const card = fx.card();
            assert.ok(findDescendant(card, '[data-cancel-run]'), 'the running task offers Stop');
            // The answer is owed; the census drops the task and durable detail holds Done + Finalizing…
            fx.instance.leave();
            fx.snapshot.active_chat_activities = [];
            fx.data.detail = { ...outcome, task_phase: 'finalizing' };
            fx.instance.stay();
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
            assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, 'Finalizing…');
            assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'the held card offers no Stop');
            // The delayed live replica of the stored row, stamped cancelable while the task ran: the card knows
            // its attempt only from that grant, and on either channel the retired attempt's echo grants nothing.
            fx.send(step, channel);
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(findDescendant(card, '[data-cancel-run]'), null,
                `a ${channel} echo of the retired attempt cannot re-grant Stop`);
            // A census that vouches for the task again is genuine control, without any grant.
            fx.snapshot.active_chat_activities = [{ activity_id: taskId, chat_id: chatId,
                project_id: 'context-project', kind: 'managed_task', phase: 'working', task_attempt: attempt, cancelable: true }];
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(findDescendant(card, '[data-cancel-run]'), 'a current census activity keeps genuine Stop');
            fx.snapshot.active_chat_activities = [];
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'the departed card again offers no Stop');
            // A newer attempt is genuine work again: its host-attested marker re-earns Stop.
            fx.send({ ...step, task_attempt: attempt + 1, text: 'Retrying after publication',
                ts: '2026-09-15T10:00:05Z' }, channel);
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(findDescendant(card, '[data-cancel-run]'), `a ${channel} marker of a newer attempt re-earns Stop`);
        } finally { fx.destroy(); }
    }
});

test('a card restored from held history re-offers no Stop once its detail holds the outcome', async () => {
    const attempt = 7;
    const step = { ...progress, task_attempt: attempt, narration: true, cancelable: true };
    const stored = { lifecycle: { status: 'completed' } };
    for (const channel of ['chat', 'log']) {
        // The page opened after the work: history alone draws the card, its stored row (stamped cancelable while the
        // task ran) lending the task's held ending, and the complete census does not list the task.
        const fx = fixture([{ ...step, outcome_axes: stored, task_phase: 'finalizing', outcome_final: false }]);
        try {
            fx.snapshot.active_chat_activities = [];
            fx.data.detail = { task_id: taskId, task_attempt: attempt, status: 'completed', outcome_axes: stored,
                task_phase: 'finalizing' };
            await fx.replay();
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            const card = fx.card();
            assert.equal(card.dataset.finished, '0');
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
            assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, 'Finalizing…');
            assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'the held card offers no Stop');
            // Delayed live replicas of that row, numbered or not, speak for no work that can still be stopped.
            for (const echo of [step, { ...step, task_attempt: undefined }]) {
                fx.send(echo, channel);
                await new Promise((resolve) => setImmediate(resolve));
                assert.equal(findDescendant(card, '[data-cancel-run]'), null,
                    `a ${channel} echo of attempt ${echo.task_attempt ?? '(unnumbered)'} cannot grant Stop`);
            }
            // Controls: a census that lists the task is genuine Stop, its departure retires it, a newer attempt earns it.
            fx.snapshot.active_chat_activities = [{ activity_id: taskId, chat_id: chatId, project_id: 'context-project',
                kind: 'managed_task', phase: 'working', task_attempt: attempt, cancelable: true }];
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(findDescendant(card, '[data-cancel-run]'), 'a census listing the task offers Stop');
            fx.snapshot.active_chat_activities = [];
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'its departure retires Stop again');
            fx.send({ ...step, task_attempt: attempt + 1, text: 'Retrying after publication',
                ts: '2026-09-15T10:00:05Z' }, channel);
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(findDescendant(card, '[data-cancel-run]'), `a ${channel} marker of a newer attempt earns Stop`);
        } finally { fx.destroy(); }
    }
});

test('a Stop only the census offered stays retired for its attempt after the task leaves the census', async () => {
    const attempt = 7;
    const step = { ...progress, task_attempt: attempt, narration: true };
    for (const channel of ['chat', 'log']) {
        const fx = fixture([step]);
        try {
            // No progress the page saw carried the host's marker: Stop comes from the census row of attempt 7 alone.
            Object.assign(fx.snapshot.active_chat_activities[0], { kind: 'managed_task', phase: 'working',
                task_attempt: attempt, cancelable: true });
            await fx.replay();
            fx.hydrate();
            const card = fx.card();
            assert.ok(findDescendant(card, '[data-cancel-run]'), 'the census offers Stop');
            // Away and back: the census no longer lists the task, and its detail cannot be read.
            fx.instance.leave();
            fx.snapshot.active_chat_activities = [];
            fx.data.detailError = true;
            fx.instance.stay();
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(card.dataset.finished, '0', 'a failed read settles nothing');
            assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'the departed task offers no Stop');
            // The delayed marker of the attempt the census named, numbered or not, grants nothing.
            for (const echo of [{ ...step, cancelable: true }, { ...step, cancelable: true, task_attempt: undefined }]) {
                fx.send(echo, channel);
                await new Promise((resolve) => setImmediate(resolve));
                assert.equal(findDescendant(card, '[data-cancel-run]'), null,
                    `a ${channel} echo of attempt ${echo.task_attempt ?? '(unnumbered)'} cannot grant Stop`);
            }
            // A newer attempt is genuine work: its marker earns Stop.
            fx.send({ ...step, cancelable: true, task_attempt: attempt + 1, text: 'Retrying',
                ts: '2026-09-15T10:00:05Z' }, channel);
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(findDescendant(card, '[data-cancel-run]'), `a ${channel} marker of a newer attempt earns Stop`);
        } finally { fx.destroy(); }
    }
});

test('a Stop restored from cold history retires at the next census miss after its detail read running', async () => {
    const attempt = 7;
    const step = { ...progress, task_attempt: attempt, narration: true, cancelable: true };
    for (const channel of ['chat', 'log']) {
        // The page opened while the task ran: history alone draws the card, its stored row stamped cancelable, and
        // no live frame was observed. The complete census no longer lists the task.
        const fx = fixture([step]);
        try {
            fx.snapshot.active_chat_activities = [];
            fx.data.detail = { task_id: taskId, task_attempt: attempt, status: 'running' };
            await fx.replay();
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            const card = fx.card();
            assert.ok(findDescendant(card, '[data-cancel-run]'), 'the first miss awaits detail, and it reads running');
            // A newer complete census still does not list the task.
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(card.dataset.finished, '0', 'absence settles nothing');
            assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'the second miss retires Stop');
            for (const echo of [step, { ...step, task_attempt: undefined }]) {
                fx.send(echo, channel);
                await new Promise((resolve) => setImmediate(resolve));
                assert.equal(findDescendant(card, '[data-cancel-run]'), null,
                    `a ${channel} echo of attempt ${echo.task_attempt ?? '(unnumbered)'} cannot grant Stop`);
            }
            // Controls: a census listing the task offers Stop, its departure retires it, a newer attempt earns it.
            fx.snapshot.active_chat_activities = [{ activity_id: taskId, chat_id: chatId, project_id: 'context-project',
                kind: 'managed_task', phase: 'working', task_attempt: attempt, cancelable: true }];
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(findDescendant(card, '[data-cancel-run]'), 'a census listing the task offers Stop');
            fx.snapshot.active_chat_activities = [];
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'its departure retires Stop again');
            fx.send({ ...step, task_attempt: attempt + 1, text: 'Retrying', ts: '2026-09-15T10:00:05Z' }, channel);
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(findDescendant(card, '[data-cancel-run]'), `a ${channel} marker of a newer attempt earns Stop`);
        } finally { fx.destroy(); }
    }
});

for (const kind of ['direct_chat', 'presence']) {
    test(`a ${kind} turn the census concludes while its detail is unreadable retires its Stop; its continuation earns one`, async () => {
        // A first launch (physical attempt 0) goes on as attempt 1 under the same queue number 1 (first_launch_continued).
        const step = { ...progress, task_attempt: 0, narration: true, cancelable: true };
        for (const channel of ['chat', 'log']) {
            const fx = fixture([step]);
            try {
                Object.assign(fx.snapshot.active_chat_activities[0], { kind, phase: 'working', task_attempt: 1,
                    ...(kind === 'presence' ? { cancelable: true } : {}) });
                await fx.replay();
                fx.hydrate();
                const card = fx.card();
                assert.ok(findDescendant(card, '[data-cancel-run]'), 'the listed turn offers Stop');
                // The next complete census concludes the turn, and its detail cannot be read.
                fx.snapshot.active_chat_activities = [];
                fx.data.detailError = true;
                fx.hydrate();
                await new Promise((resolve) => setImmediate(resolve));
                assert.equal(card.dataset.finished, '0', 'a failed read settles nothing');
                assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'the concluded turn offers no Stop');
                for (const echo of [step, { ...step, task_attempt: undefined }]) {
                    fx.send(echo, channel);
                    await new Promise((resolve) => setImmediate(resolve));
                    assert.equal(findDescendant(card, '[data-cancel-run]'), null,
                        `a ${channel} echo of attempt ${echo.task_attempt ?? '(unnumbered)'} cannot grant Stop`);
                }
                fx.send({ ...step, task_attempt: 1, text: 'Going on with the first launch', ts: '2026-09-15T10:00:05Z' },
                    channel);
                await new Promise((resolve) => setImmediate(resolve));
                assert.ok(findDescendant(card, '[data-cancel-run]'), `a ${channel} marker of the continued attempt earns Stop`);
            } finally { fx.destroy(); }
        }
    });
}

test('a detail-recovered closed card states the delivery its missed update carried', async () => {
    const attempt = 7;
    const seeded = { ...progress, task_attempt: attempt, narration: true };
    // While the answer is held, the stored axes name no delivery problem. The refusal is recorded beside them
    // (canonical_terminal_projection.terminal_delivery); only the detail after it states it, with its warning.
    const stored = { lifecycle: { status: 'completed' }, objective: { status: 'not_evaluated', source: 'none' } };
    // The detail as served after the refusal (project_completion_facts.detail_ending_facts): the stored result, which
    // names no phase, with the delivery's card fields and its warning merged into the objective (outcomes.py).
    const outcome = { task_id: taskId, root_task_id: taskId, task_attempt: attempt,
        status: 'completed', terminal_origin: 'model_final',
        outcome_axes: { ...stored, objective: { ...stored.objective,
            warnings: ['terminal_delivery_exhausted'], warning: 'terminal_delivery_exhausted' } } };
    for (const delivery of [
        { state: 'exhausted', reason: 'first_send_unconfirmed', preserved_path: '/saved/context-analysis.txt' },
        // terminal_delivery_card_fields keeps the first-send reason only for the answer's own delivery.
        { state: 'exhausted', scope: 'task' },
    ]) {
        const fx = fixture([seeded]);
        try {
            Object.assign(fx.snapshot.active_chat_activities[0], { kind: 'managed_task', task_attempt: attempt });
            await fx.replay();
            fx.hydrate();
            const card = fx.card();
            // The saved step re-reads with its task's held ending: Done, awaiting publication.
            fx.data.rows = [{ ...seeded, outcome_axes: stored, task_phase: 'finalizing', outcome_final: false }];
            await fx.replay();
            assert.equal(card.dataset.finished, '0');
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
            assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, 'Finalizing…');
            // The outcome update the card missed, after the refusal, is what detail now carries: the delivery view.
            fx.snapshot.active_chat_activities = [];
            fx.data.detail = { ...outcome, terminal_delivery: delivery };
            fx.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(fx.card(), card);
            assert.equal(card.dataset.finished, '1');
            // The chip says the warning the missed update carried, in its outcome's dot and tone.
            const chip = card.querySelector('[data-live-phase]');
            assert.deepEqual([chip.textContent, markOf(chip), chip.dataset.chipTone], ['Done with warnings', 'dot/ok', 'ok']);
            const line = card.querySelector('[data-live-activity]').textContent;
            if (delivery.scope === 'task') {
                assert.ok(line.includes('Delivery of a terminal message from this task could not be confirmed'),
                    'a task-scoped delivery stays neutral on the recovered card');
                assert.ok(!line.includes('saved at'), 'no saved copy is attributed to an unidentified answer');
            } else {
                assert.ok(line.includes('The first attempt to send the final answer could not be confirmed'),
                    'the recovered card names its unconfirmed first send');
                assert.ok(line.includes('a copy of the answer is saved at /saved/context-analysis.txt'),
                    'the saved-copy pointer from the missed update reaches the recovered card');
            }
        } finally { fx.destroy(); }
    }
});

test('a pending-intent detail keeps the held card in its cancelling presentation', async () => {
    const step = { ...progress, task_attempt: 7, narration: true };
    const fx = fixture([step]);
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { kind: 'managed_task', phase: 'working', task_attempt: 7 });
        await fx.replay();
        fx.send(step);
        fx.hydrate();
        const card = fx.card();
        fx.snapshot.active_chat_activities = [];
        // The detail of the attempt the census named: an unnumbered one cannot speak for attempt 7.
        fx.data.detail = { task_id: taskId, task_attempt: 7, status: 'running', cancel_state: 'pending' };
        fx.hydrate();
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(card.dataset.finished, '0', 'pending intent settles no card');
        assert.equal(card.querySelector('[data-live-phase]').textContent, 'Cancelling…',
            'the reconcile branch honors the pending intent before any settled result');
    } finally { fx.destroy(); }
});

test('a census-vouched task keeps its open card when a slow detail read settles late', async () => {
    const step = { ...progress, task_attempt: 7, narration: true };
    const fx = fixture([step]);
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { kind: 'managed_task', phase: 'working', task_attempt: 7 });
        await fx.replay();
        fx.send(step);
        fx.hydrate();
        const card = fx.card();
        // The task disappears from one census; its reconcile detail read is held in flight.
        let release;
        const gate = new Promise((resolve) => { release = resolve; });
        fx.data.detailWait = () => gate;
        fx.snapshot.active_chat_activities = [];
        fx.hydrate();
        await new Promise((resolve) => setImmediate(resolve));
        // While that read is in flight, the census vouches for the task again.
        fx.snapshot.active_chat_activities = [{ activity_id: taskId, chat_id: chatId,
            project_id: 'context-project', kind: 'managed_task', phase: 'working', task_attempt: 7 }];
        // The read returns the stored result with its review projection: the reviews may attach, nothing settles.
        fx.data.detail = { ...fx.data.detail, task_attempt: 7, status: 'completed',
            outcome_axes: { lifecycle: { status: 'completed' } } };
        fx.hydrate();
        release();
        await new Promise((resolve) => setImmediate(resolve));
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(card.dataset.finished, '0', 'a stale terminal detail cannot close a census-vouched card');
        // Once the census drops the task again, the same terminal detail closes it.
        fx.data.detailWait = undefined;
        fx.snapshot.active_chat_activities = [];
        fx.hydrate();
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(card.dataset.finished, '1', 'the departed task closes from its terminal detail');
    } finally { fx.destroy(); }
});

test('a stored ending read before a fresher census listing attaches its reviews, closes nothing and offers no Continue', async () => {
    // The first direct launch (physical attempt 0) goes on as attempt 1 under the same queue number 1
    // (first_launch_continued): both share one handover attempt, so only the order of reads tells them apart.
    const fx = fixture([{ ...progress, task_attempt: 0, narration: true }]);
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { phase: 'working', task_attempt: 1 });
        await fx.replay();
        fx.hydrate();
        const card = fx.card();
        const reviews = () => card.querySelector('[data-live-reviews-host]').innerHTML;
        // The review reference asks for the card's detail; that read is held in flight.
        let release;
        const gate = new Promise((resolve) => { release = resolve; });
        fx.data.detailWait = () => gate;
        fx.send(reference(1));
        await new Promise((resolve) => setImmediate(resolve));
        assert.doesNotMatch(reviews(), /data-review-group="/);
        // A census taken after that read was sent still lists the task. The read then answers with the first
        // launch's stored ending: the author's stop, its Continue offer and its reviews.
        fx.hydrate();
        fx.data.detail = { ...fx.data.detail, task_attempt: 0, status: 'completed', reason_code: 'final_message',
            outcome_axes: { execution: { status: 'ok', task_completion: { action: 'stop', rationale: 'Unfinished.' } },
                objective: { status: 'fail', source: 'task_completion', reason: 'author_stop' } },
            continuation_offer: { eligible: true, cause: 'author_stop' } };
        release();
        await new Promise((resolve) => setImmediate(resolve));
        await new Promise((resolve) => setImmediate(resolve));
        assert.match(reviews(), /data-review-group="/, 'the late answer still attaches its reviews');
        assert.equal(card.dataset.finished, '0', 'its ending cannot close the busy card');
        assert.equal(findDescendant(card, '[data-continue-task]'), null, 'nor offer Continue');
        // Control: once the census drops the task, a read sent after that settles the card and offers Continue.
        fx.data.detailWait = undefined;
        fx.snapshot.active_chat_activities = [];
        fx.hydrate();
        await new Promise((resolve) => setImmediate(resolve));
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(card.dataset.finished, '1', 'a read after the departure settles the card');
        assert.ok(findDescendant(card, '[data-continue-task]'), 'and offers Continue');
        assert.match(reviews(), /data-review-group="/);
    } finally { fx.destroy(); }
});

test('a stored ending read after the census listed the task keeps the card open and its Stop until the census drops it', async () => {
    // The same first launch, but the review reference's read leaves after the census that lists the attempt going on
    // with it, and no census comes before the answer: the order of reads tells nothing, so the listing vouches.
    const fx = fixture([{ ...progress, task_attempt: 0, narration: true }]);
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { phase: 'working', task_attempt: 1, cancelable: true });
        await fx.replay();
        fx.hydrate();
        const card = fx.card();
        const reviews = () => card.querySelector('[data-live-reviews-host]').innerHTML;
        assert.ok(findDescendant(card, '[data-cancel-run]'), 'the listed work offers Stop');
        fx.data.detail = { ...fx.data.detail, task_attempt: 0, status: 'completed', reason_code: 'final_message',
            outcome_axes: { execution: { status: 'ok', task_completion: { action: 'stop', rationale: 'Unfinished.' } },
                objective: { status: 'fail', source: 'task_completion', reason: 'author_stop' } },
            continuation_offer: { eligible: true, cause: 'author_stop' } };
        fx.send(reference(1));
        await new Promise((resolve) => setImmediate(resolve));
        await new Promise((resolve) => setImmediate(resolve));
        assert.match(reviews(), /data-review-group="/, 'the answer attaches its reviews');
        assert.equal(card.dataset.finished, '0', 'its ending cannot close the listed card');
        assert.equal(findDescendant(card, '[data-continue-task]'), null, 'nor offer Continue');
        assert.ok(findDescendant(card, '[data-cancel-run]'), 'nor take its Stop');
        // Control: the next census drops the task, and the read that departure sends settles the card.
        fx.snapshot.active_chat_activities = [];
        fx.hydrate();
        await new Promise((resolve) => setImmediate(resolve));
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(card.dataset.finished, '1', 'the departure settles the card from the same stored ending');
        assert.ok(findDescendant(card, '[data-continue-task]'), 'and offers Continue');
        assert.equal(findDescendant(card, '[data-cancel-run]'), null, 'and retires Stop');
    } finally { fx.destroy(); }
});

test('the read a departure sends joins no read sent before the last listing, so the card closes on that census', async () => {
    const fx = fixture([{ ...progress, task_attempt: 0, narration: true }]);
    let release;
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { phase: 'working', task_attempt: 1 });
        await fx.replay();
        fx.hydrate();
        const card = fx.card();
        // The review reference's read is held in flight; a census taken after it was sent lists the task.
        const gate = new Promise((resolve) => { release = resolve; });
        fx.data.detailWait = () => gate;
        fx.send(reference(1));
        await new Promise((resolve) => setImmediate(resolve));
        fx.hydrate();
        // The task then ends, and the next census drops it: the held read's answer would be late, so it is not joined.
        fx.data.detail = { ...fx.data.detail, task_attempt: 1, status: 'completed',
            outcome_axes: { lifecycle: { status: 'completed' } } };
        fx.data.detailWait = undefined;
        fx.snapshot.active_chat_activities = [];
        const reads = () => fx.calls.filter(url => url === `/api/tasks/${taskId}`).length;
        const sent = reads();
        fx.hydrate();
        await new Promise((resolve) => setImmediate(resolve));
        await new Promise((resolve) => setImmediate(resolve));
        assert.ok(reads() > sent, 'the departure sends a read of its own');
        assert.equal(card.dataset.finished, '1', 'and that read closes the card without waiting for another census');
        release();
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(card.dataset.finished, '1', 'the held answer changes nothing');
    } finally { release?.(); fx.destroy(); }
});

// The first launch's stored ending: its author's stop and the Continue it offered.
const firstEnding = { task_attempt: 0, status: 'completed', reason_code: 'final_message',
    outcome_axes: { execution: { status: 'ok', task_completion: { action: 'stop', rationale: 'Unfinished.' } },
        objective: { status: 'fail', source: 'task_completion', reason: 'author_stop' } },
    continuation_offer: { eligible: true, cause: 'author_stop' } };
const doneEnding = { status: 'completed', outcome_axes: { lifecycle: { status: 'completed' } } };
const turns = async (count = 4) => { for (let i = 0; i < count; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

/** Hold every later read of the card's detail; `answer(index, detail)` settles one with what the store said then. */
function holdReads(fx) {
    const base = fx.data.detail, reads = [];
    fx.data.detailWait = () => new Promise((resolve) => {
        reads.push((detail) => { fx.data.detail = { ...base, ...detail }; resolve(); });
    });
    return { reads, answer: async (index, detail) => { reads[index](detail); await turns(); },
        close() { fx.data.detailWait = undefined; reads.forEach((settle) => settle({})); } };
}

for (const known of [false, true]) {
    test(`an ending read before the departure, with no listing between, waits for a read after it (attempt 1 ${known ? 'known' : 'unknown'})`, async () => {
        const fx = fixture([{ ...progress, task_attempt: 0, narration: true }]);
        let held;
        try {
            Object.assign(fx.snapshot.active_chat_activities[0], { phase: 'working', task_attempt: 1 });
            await fx.replay();
            if (known) fx.send({ task_id: taskId, type: 'task_started', task_attempt: 1, ts: '2026-09-15T10:00:00.500Z' }, 'log');
            fx.hydrate();
            const card = fx.card();
            const reviews = () => card.querySelector('[data-live-reviews-host]').innerHTML;
            // The Reviews read leaves after the last listing of attempt 1; the next census already misses the task.
            held = holdReads(fx);
            fx.send(reference(1));
            await turns();
            assert.equal(held.reads.length, 1);
            fx.snapshot.active_chat_activities = [];
            fx.hydrate();
            await turns();
            assert.equal(held.reads.length, 1, 'the departure joins the read in flight');
            await held.answer(0, firstEnding);
            assert.match(reviews(), /data-review-group="/, 'the early answer attaches its reviews');
            assert.equal(card.dataset.finished, '0', 'the first launch\'s ending cannot close its continuation');
            assert.equal(findDescendant(card, '[data-continue-task]'), null, 'nor offer its Continue');
            assert.equal(held.reads.length, 2, 'one read of the departure\'s own follows');
            // A later miss while that read is in flight neither outdates it nor sends another.
            fx.hydrate();
            await turns();
            assert.equal(held.reads.length, 2);
            await held.answer(1, { ...doneEnding, task_attempt: 1 });
            assert.equal(card.dataset.finished, '1', 'the read after the departure settles the card');
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
            assert.equal(findDescendant(card, '[data-continue-task]'), null, 'with no Continue of the first launch');
        } finally { held?.close(); fx.destroy(); }
    });
}

test('a store still holding the first launch\'s ending after the departure concludes nothing: the next census reads again', async () => {
    const fx = fixture([{ ...progress, task_attempt: 0, narration: true }]);
    let held;
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { phase: 'working', task_attempt: 1 });
        await fx.replay();
        fx.send({ task_id: taskId, type: 'task_started', task_attempt: 1, ts: '2026-09-15T10:00:00.500Z' }, 'log');
        fx.hydrate();
        const card = fx.card();
        held = holdReads(fx);
        fx.snapshot.active_chat_activities = [];
        fx.hydrate();
        await turns();
        assert.equal(held.reads.length, 1);
        await held.answer(0, firstEnding);
        assert.equal(card.dataset.finished, '0');
        assert.equal(findDescendant(card, '[data-continue-task]'), null, 'attempt 0 offers no Continue on attempt 1');
        fx.hydrate();
        await turns();
        assert.equal(held.reads.length, 2, 'the card was not marked concluded by an ending it refused');
        await held.answer(1, { ...doneEnding, task_attempt: 1 });
        assert.equal(card.dataset.finished, '1');
    } finally { held?.close(); fx.destroy(); }
});

test('a Reviews read sent after the departure cannot put the first launch\'s ending on a card that knows attempt 1', async () => {
    const fx = fixture([{ ...progress, task_attempt: 0, narration: true }]);
    let held;
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { phase: 'working', task_attempt: 1 });
        await fx.replay();
        fx.send({ task_id: taskId, type: 'task_started', task_attempt: 1, ts: '2026-09-15T10:00:00.500Z' }, 'log');
        fx.hydrate();
        const card = fx.card();
        const reviews = () => card.querySelector('[data-live-reviews-host]').innerHTML;
        held = holdReads(fx);
        fx.snapshot.active_chat_activities = [];
        fx.hydrate();
        await turns();
        await held.answer(0, { ...firstEnding, review_projection: undefined });
        assert.equal(card.dataset.finished, '0');
        assert.doesNotMatch(reviews(), /data-review-group="/, 'the census read brought no review');
        // The review's own reader asks now, after the departure, and the store still holds attempt 0.
        fx.send(reference(1));
        await turns();
        assert.equal(held.reads.length, 2, 'the new review revision sends its own read');
        await held.answer(1, firstEnding);
        assert.match(reviews(), /data-review-group="/, 'its reviews attach');
        assert.equal(card.dataset.finished, '0', 'attempt 0 cannot close attempt 1');
        assert.equal(findDescendant(card, '[data-continue-task]'), null, 'nor offer its Continue on it');
        fx.hydrate();
        await turns();
        assert.equal(held.reads.length, 3);
        await held.answer(2, { ...doneEnding, task_attempt: 1 });
        assert.equal(card.dataset.finished, '1', 'its own ending settles the card');
        assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
        assert.equal(findDescendant(card, '[data-continue-task]'), null);
    } finally { held?.close(); fx.destroy(); }
});

// A Stop answered 404 reads the stored record. Work that shows itself live while that read is in flight is not what
// the press asked to stop: whatever old record the read brings, it stays open, keeps its Stop and loses the old
// Cancelling…. The whole consumer runs here: the menu, the request, the read, the live frames and the reconcile.
const clickStop = (card) => {
    const press = (node) => { for (const fn of node.listeners.get('click') || []) fn({ target: node, stopPropagation() {}, preventDefault() {} }); };
    const find = (node) => (node?.dataset?.taskControl === 'stop_now' ? node
        : (node?.children || []).map(find).find(Boolean) || null);
    press(findDescendant(card, '[data-cancel-run]'));
    const item = find(globalThis.document.body);
    assert.ok(item, 'the menu offers Stop now');
    press(item);
};
const listed = (attempt) => [{ activity_id: taskId, chat_id: chatId, project_id: 'context-project',
    kind: 'direct_chat', phase: 'working', task_attempt: attempt, cancelable: true }];
/** `before`: the listing at the press; `during`: what the census says between the press and its 404. */
async function goneStop(run, { before, during } = {}) {
    const fx = fixture([{ ...progress, narration: true }]);
    const priorObserver = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
    const body = new ElementStub('body', globalThis.document);
    body.isConnected = true;
    globalThis.document.body = body;
    let held;
    try {
        fx.snapshot.active_chat_activities = [];
        await fx.replay();
        const step = { ...progress, narration: true, cancelable: true };
        fx.send({ ...step, text: 'Checking the rollback notes', ts: '2026-09-15T10:00:02Z', history_id: 'progress:3' });
        const card = fx.card(), phase = () => card.querySelector('[data-live-phase]').textContent;
        const stop = () => findDescendant(card, '[data-cancel-run]');
        assert.ok(stop(), 'the live work offers Stop');
        if (before) {
            fx.snapshot.active_chat_activities = before;
            fx.hydrate();
            await turns();
        }
        held = holdReads(fx);
        fx.data.stopStatus = 404;
        let answerStop;
        if (during) fx.data.stopWait = () => new Promise((resolve) => { answerStop = resolve; });
        clickStop(card);
        await turns();
        if (during) {
            assert.equal(held.reads.length, 0, 'the Stop is not answered yet');
            fx.snapshot.active_chat_activities = during;
            fx.hydrate();
            await turns();
            answerStop();
            await turns();
        }
        assert.equal(held.reads.length, 1, 'the 404 reads the stored record');
        if (!during) {
            assert.equal(phase(), 'Cancelling…');
            assert.equal(stop(), null, 'and retires the Stop it answered');
        }
        await run({ fx, held, card, phase, stop, live: (attempt) => fx.send({ ...step, task_attempt: attempt,
            text: 'Going on with a new attempt', ts: '2026-09-15T10:00:05Z', history_id: 'progress:5' }) });
    } finally {
        held?.close();
        fx.destroy();
        globalThis.IntersectionObserver = priorObserver;
    }
}

for (const [name, record] of [
    ['a completed attempt 7', { ...doneEnding, task_attempt: 7 }],
    ['an unnumbered finalizing', { ...doneEnding, task_phase: 'finalizing' }],
    ['the running attempt 8', { status: 'running', task_attempt: 8 }],
]) {
    test(`a Stop answered 404 whose read brings ${name} leaves attempt 8, live since, open with its own Stop`, () => goneStop(
        async ({ fx, held, card, phase, stop, live }) => {
            live(8);
            assert.ok(stop(), 'the live marker of attempt 8 earns its Stop');
            await held.answer(0, record);
            assert.equal(card.dataset.finished, '0', 'the old record cannot close attempt 8');
            assert.notEqual(phase(), 'Cancelling…', 'nor leave it the old press\'s Cancelling');
            assert.notEqual(phase(), 'Finalizing…');
            assert.ok(stop(), 'its Stop stays');
            assert.equal(Boolean(stop().disabled), false, 'and can be pressed');
            // Control: attempt 8 ends and the census misses it; its own ending closes the card.
            fx.hydrate();
            await turns();
            await held.answer(held.reads.length - 1, { ...doneEnding, task_attempt: 8 });
            assert.equal(card.dataset.finished, '1');
        }));
}

test('a census listing alone, with no marker, keeps the work open after a Stop answered 404', () => goneStop(
    async ({ fx, held, card, phase, stop }) => {
        fx.snapshot.active_chat_activities = [{ activity_id: taskId, chat_id: chatId, project_id: 'context-project',
            kind: 'direct_chat', phase: 'working', task_attempt: 1, cancelable: true }];
        fx.hydrate();
        await held.answer(0, firstEnding);
        assert.equal(card.dataset.finished, '0', 'the first launch\'s ending cannot close the listed work');
        assert.notEqual(phase(), 'Cancelling…');
        assert.equal(findDescendant(card, '[data-continue-task]'), null);
        assert.ok(stop(), 'the listed work offers Stop');
    }));

test('the next attempt\'s own pending Stop survives the old press\'s late answer', () => goneStop(
    async ({ fx, held, card, phase, live }) => {
        live(8);
        fx.data.stopStatus = 202;
        clickStop(card);  // the owner stops attempt 8 too, and this Stop is accepted
        await turns();
        assert.equal(held.reads.length, 2, 'the second press reads for itself');
        await held.answer(0, { ...doneEnding, task_attempt: 7 });
        assert.equal(card.dataset.finished, '0');
        assert.equal(phase(), 'Cancelling…', 'the first press takes back only its own Cancelling');
        await held.answer(1, { status: 'running', task_attempt: 8, cancel_state: 'pending' });
        assert.equal(phase(), 'Cancelling…');
    }));

test('a cancellation the read proves pending stays on the attempt that is live since a Stop answered 404', () => goneStop(
    async ({ held, card, phase, live }) => {
        live(8);
        await held.answer(0, { status: 'running', task_attempt: 8, cancel_state: 'pending' });
        assert.equal(card.dataset.finished, '0');
        assert.equal(phase(), 'Cancelling…');
    }));

test('a Stop answered 404 with nothing live since still closes the card from its record', () => goneStop(
    async ({ held, card }) => {
        await held.answer(0, { ...doneEnding, task_attempt: 7 });
        assert.equal(card.dataset.finished, '1');
    }));

for (const [name, appear, old, own] of [
    ['attempt 8, by its live marker', ({ live }) => live(8), { ...doneEnding, task_attempt: 7 }, 8],
    ['the continued first launch, by its census listing', ({ fx }) => {
        fx.snapshot.active_chat_activities = listed(1);
        fx.hydrate();
    }, firstEnding, 1],
]) {
    test(`a Stop answered 404: ${name}, came and left during its read and settles only by the read after it`, () => goneStop(
        async (stage) => {
            const { fx, held, card, phase } = stage;
            appear(stage);
            await turns();
            fx.snapshot.active_chat_activities = [];
            fx.hydrate();
            await turns();
            assert.equal(held.reads.length, 2, 'the departure sends its own read');
            await held.answer(0, old);
            assert.equal(card.dataset.finished, '0', 'the read sent before that work ended cannot close it');
            assert.notEqual(phase(), 'Cancelling…');
            assert.equal(findDescendant(card, '[data-continue-task]'), null);
            await held.answer(1, { ...doneEnding, task_attempt: own });
            assert.equal(card.dataset.finished, '1', 'its own result is not lost');
            assert.equal(phase(), 'Done');
            assert.equal(findDescendant(card, '[data-continue-task]'), null);
        }));
}

test('the continued first launch, listed between a Stop and its 404, stays open with its Stop', () => goneStop(
    async ({ held, card, phase, stop }) => {
        await held.answer(0, firstEnding);
        assert.equal(card.dataset.finished, '0', 'the first launch\'s ending cannot close the listed work');
        assert.notEqual(phase(), 'Cancelling…');
        assert.equal(findDescendant(card, '[data-continue-task]'), null);
        assert.ok(stop(), 'the listed work offers Stop');
        assert.equal(Boolean(stop().disabled), false);
    }, { during: listed(1) }));

test('listed between a Stop and its 404 and gone before the read returns, it settles by the read after it', () => goneStop(
    async ({ fx, held, card, phase }) => {
        fx.snapshot.active_chat_activities = [];
        fx.hydrate();
        await turns();
        assert.equal(held.reads.length, 1, 'the departure can join the read sent since the listing');
        await held.answer(0, firstEnding);
        assert.equal(card.dataset.finished, '0', 'the joined read cannot close this card with the first launch');
        assert.equal(held.reads.length, 2, 'the late ending earns exactly one read after departure');
        await held.answer(1, { ...doneEnding, task_attempt: 1 });
        assert.equal(card.dataset.finished, '1');
        assert.equal(phase(), 'Done');
    }, { during: listed(1) }));

test('a cancellation the read proves pending stands on work listed between a Stop and its 404', () => goneStop(
    async ({ held, card, phase }) => {
        await held.answer(0, { status: 'running', task_attempt: 1, cancel_state: 'pending' });
        assert.equal(card.dataset.finished, '0');
        assert.equal(phase(), 'Cancelling…');
    }, { during: listed(1) }));

// The census may list a first launch (physical 0) under its queue number 1: a listing that only repeats what the press
// already saw is no newer work.
test('a listing that repeats the one the press saw leaves the 404 its close', () => goneStop(
    async ({ held, card }) => {
        await held.answer(0, firstEnding);
        assert.equal(card.dataset.finished, '1');
    }, { before: listed(1), during: listed(1) }));

test('a history step carrying Finalizing cannot place the later Done line ahead of retained narration', async () => {
    const first = { ...progress, task_attempt: 7, narration: true,
        history_position: { source: 'progress', offset: 1 } };
    const retained = { ...first, text: 'Checked the rollback notes.', ts: '2026-09-15T10:00:02Z',
        history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        row_address: `row:${chatId}@2026-09-15T10:00:02Z#abcdef123456` };
    const fx = fixture([first], { timelineText: true });
    try {
        Object.assign(fx.snapshot.active_chat_activities[0], { kind: 'managed_task', task_attempt: 7 });
        await fx.replay();
        fx.hydrate();
        const card = fx.card();
        card.querySelector('[data-live-disclosure]').click();
        const timeline = card.querySelector('[data-live-timeline]');
        const titles = () => timeline.children.map(line => line.querySelector('.chat-live-line-title').textContent.trim());
        const outcome = { task_id: taskId, task_attempt: 7, status: 'completed', outcome_phase: 'done',
            outcome_axes: { lifecycle: { status: 'completed' } } };

        // Catch-up while the answer is owed: the saved narration now carries the host's current outcome.
        fx.snapshot.active_chat_activities = [];
        fx.data.detail = { ...outcome, task_phase: 'finalizing' };
        fx.data.rows = [{ ...first, outcome_axes: outcome.outcome_axes, task_phase: 'finalizing', outcome_final: false }];
        fx.hydrate();
        await fx.replay();
        assert.equal(card.dataset.finished, '0');
        assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
        assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, 'Finalizing…');
        assert.equal(findDescendant(card, '[data-cancel-run]'), null);

        const repaint = at => fx.send({ task_id: taskId, task_attempt: 7, chat_id: chatId,
            system_type: 'task_outcome_updated', ts: at, current_outcome: { ...outcome, revision: at } }, 'log');
        fx.data.detail = outcome;
        repaint('2026-09-15T10:00:03Z');
        assert.equal(card.dataset.finished, '1');
        assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, '');

        // The committed predecessor reaches this client on the next history page, after the live completion.
        fx.data.rows = [first, retained];
        await fx.replay();
        assert.deepEqual(titles(), [first.text, retained.text, 'Done']);
        assert.equal(timeline.children[1].dataset.historyId, retained.history_id);
        assert.equal(timeline.children[1].dataset.rowAddress, retained.row_address);
        assert.equal(timeline.children[1].dataset.workReplyRow, 'assistant');
        const ending = timeline.children[2];
        assert.equal(fx.card(), card);
        assert.equal(card.dataset.expanded, '1');

        // Work really can acquire a host receipt after completion. A later repaint keeps that receipt where it landed.
        const receipt = 'Delivery receipt checked.';
        fx.send({ task_id: taskId, chat_id: chatId, role: 'system', text: receipt,
            card_row: 'timeline', card_row_id: 'late-delivery', card_row_revision: 1, ts: '2026-09-15T10:00:04Z' });
        repaint('2026-09-15T10:00:05Z');
        assert.deepEqual(titles(), [first.text, retained.text, 'Done', receipt]);
        assert.equal(timeline.children[2], ending);
        assert.equal(findDescendant(card, '[data-cancel-run]'), null);
    } finally { fx.destroy(); }
});

// The outcome of a work is known before its wrap-up closes, and so is its cause: a calm Stopped beside Finalizing… never
// stands over the work's last step as if that were why it ended (DESIGN "Status, owner action, and urgent notification").
for (const road of ['live', 'replayed']) {
    test(`a cut-off work says its cause while its wrap-up runs, a finished one keeps its last step (${road})`, async () => {
        const step = { ...progress, task_attempt: 1, narration: true };
        const ending = (status, facts) => ({ task_id: taskId, task_attempt: 1, status, ...facts,
            outcome_axes: { lifecycle: { status }, execution: { status: status === 'failed' ? 'infra_failed' : 'ok' } } });
        const cut = ending('failed', { reason_code: 'provider_unavailable' }), done = ending('completed', {});
        const cause = TASK_CAUSE_PHRASES.provider_unavailable;
        const said = (card) => [...['[data-live-phase]', '[data-live-phase-secondary]', '[data-live-activity]']
            .map(part => card.querySelector(part).textContent), card.dataset.finished];
        for (const [first, last, early, closed] of [
            [cut, cut, ['Stopped', 'Finalizing…', cause, '0'], ['Stopped', '', cause, '1']],
            [done, done, ['Done', 'Finalizing…', step.text, '0'], ['Done', '', step.text, '1']],
            [cut, done, ['Stopped', 'Finalizing…', cause, '0'], ['Done', '', step.text, '1']],  // its cause left with it
        ]) {
            const fx = fixture([step]);
            try {
                fx.snapshot.active_chat_activities = [];
                await fx.replay();
                const { status, ...facts } = first, hold = { ...facts, task_phase: 'finalizing', outcome_final: false };
                if (road === 'live') fx.send({ ...hold, chat_id: chatId, role: 'assistant', text: 'What it had by then.',
                    task_terminal_status: status, ts: '2026-09-15T10:00:01Z' });
                else {
                    fx.data.rows = [{ ...step, ...hold }];
                    await fx.replay();
                }
                assert.deepEqual(said(fx.card()), early);
                fx.data.detail = last;
                fx.send({ ...last, type: 'task_done', ts: '2026-09-15T10:00:03Z' }, 'log');
                assert.deepEqual(said(fx.card()), closed);
                // The next attempt is cut too, and the census says so before any frame says why: never the last one's cause.
                fx.send({ task_id: taskId, task_attempt: 2, type: 'task_started', ts: '2026-09-15T10:00:04Z' }, 'log');
                fx.snapshot.active_chat_activities = [{ activity_id: taskId, chat_id: chatId, kind: 'managed_task', task_attempt: 2,
                    phase: 'finalizing', status: 'failed', outcome_axes: cut.outcome_axes }];
                fx.hydrate();
                fx.send({ ...step, history_id: undefined, task_attempt: 2, text: 'Reading it again', ts: '2026-09-15T10:00:05Z' });
                await new Promise((resolve) => setImmediate(resolve));
                const [word, beside, line] = said(fx.card());
                assert.deepEqual([word, beside, line === cause], ['Stopped', 'Finalizing…', false]);
            } finally { fx.destroy(); }
        }
    });
}

test('a stored row echoes its history line once on either channel; distinct stored ids never glue', async () => {
    const first = { ...progress, task_attempt: 7, narration: true, history_position: { source: 'progress', offset: 1 } };
    const retained = { ...first, text: 'Checked the rollback notes.', ts: '2026-09-15T10:00:02Z',
        history_id: 'progress:2', history_position: { source: 'progress', offset: 2 } };
    const echo = { task_id: taskId, chat_id: chatId, role: 'assistant', is_progress: true, narration: true,
        text: first.text, ts: first.ts, task_attempt: 7 };
    for (const channel of ['chat', 'log']) {
        const fx = fixture([first, retained], { timelineText: true });
        try {
            await fx.replay();
            fx.hydrate();
            const card = fx.card();
            card.querySelector('[data-live-disclosure]').click();
            const timeline = card.querySelector('[data-live-timeline]');
            const titles = () => timeline.children.map(line => line.querySelector('.chat-live-line-title').textContent.trim());
            assert.deepEqual(titles(), [first.text, retained.text]);
            // The delayed live publication of the row the history page already showed.
            fx.send({ ...echo, stored_history_id: first.history_id }, channel);
            await new Promise((resolve) => setImmediate(resolve));
            assert.deepEqual(titles(), [first.text, retained.text],
                `the ${channel} echo of a stored row appends no second line`);
            assert.equal(timeline.children.length, 2, `the ${channel} echo keeps the timeline count`);
            // Same words on another stored row: two steps, never one glued line.
            fx.send({ ...echo, stored_history_id: 'progress:9', ts: '2026-09-15T10:00:03Z' }, channel);
            await new Promise((resolve) => setImmediate(resolve));
            assert.deepEqual(titles(), [first.text, retained.text, first.text],
                'identical steps with distinct stored ids stay two lines');
        } finally { fx.destroy(); }
    }
});

test('a live stored frame precedes its history page without doubling the line', async () => {
    const { history_id, ...message } = progress;
    const rowAddress = `row:${chatId}@${progress.ts}#abcdef123456`;
    const note = { ...message, narration: true, row_address: rowAddress };
    for (const channel of ['chat', 'log']) {
        const fx = fixture([], { timelineText: true });
        try {
            fx.send({ ...note, stored_history_id: history_id,
                ...(channel === 'log' ? { type: 'send_message' } : {}) }, channel);
            await new Promise((resolve) => setImmediate(resolve));
            const card = fx.card();
            card.querySelector('[data-live-disclosure]').click();
            const timeline = card.querySelector('[data-live-timeline]');
            const [liveLine] = timeline.children;
            assert.equal(timeline.children.length, 1);
            assert.equal(liveLine.dataset.historyId, undefined, 'live identity alone does not prove a history read');

            fx.data.rows = [{ ...note, history_id, history_position: { source: 'progress', offset: 1 } }];
            await fx.replay();  // the page adopts the line its live echo already placed
            fx.hydrate();
            assert.equal(fx.card(), card);
            assert.deepEqual(timeline.children.map(line => line.querySelector('.chat-live-line-title').textContent.trim()),
                [progress.text]);
            assert.equal(timeline.children[0], liveLine, `${channel}: history enriches the existing node`);
            assert.equal(liveLine.dataset.historyId, history_id);
            assert.equal(liveLine.dataset.rowAddress, rowAddress);
            assert.equal(liveLine.dataset.workReplyRow, 'assistant');
        } finally { fx.destroy(); }
    }
});

test('an outcome ACK settles a mounted card or lets a late progress card converge through census', async () => {
    const attempt = 7;
    const seeded = { ...progress, task_attempt: attempt, narration: true };
    const outcome = { task_id: taskId, root_task_id: taskId, task_attempt: attempt,
        status: 'completed', terminal_origin: 'model_final', outcome_phase: 'done',
        outcome_axes: { lifecycle: { status: 'completed' } } };
    const hold = { task_phase: 'finalizing', outcome_final: false };
    const repaint = (fx, at) => fx.send({ type: 'task_outcome_updated', task_id: taskId, root_task_id: taskId,
        chat_id: chatId, task_attempt: attempt, ts: at, current_outcome: { ...outcome, revision: at } }, 'log');
    // A held completion is a supervisor log, separate from the assistant's answer bubble.
    const heldEnding = (fx, at, kind) => fx.send({ type: 'task_done', task_id: taskId, root_task_id: taskId,
        task_type: 'task', chat_id: chatId, _is_direct_chat: kind === 'direct_chat',
        task_attempt: attempt, status: outcome.status, terminal_origin: outcome.terminal_origin,
        outcome_axes: outcome.outcome_axes, ...hold, ts: at }, 'log');

    // State A: a card of the same attempt is open when the outcome ACK lands.
    const open = fixture([seeded], { timelineText: true });
    try {
        Object.assign(open.snapshot.active_chat_activities[0], { kind: 'managed_task', task_attempt: attempt });
        await open.replay();
        open.hydrate();
        const card = open.card();
        open.data.detail = { ...outcome };
        repaint(open, '2026-09-15T10:00:03Z');
        assert.equal(card.dataset.finished, '1', 'the valid outcome closes the open card directly');
        heldEnding(open, '2026-09-15T10:00:02Z', 'managed_task');
        assert.equal(open.card(), card);
        assert.equal(card.dataset.finished, '1', 'a held finalizing task_done never reopens the closed card');
    } finally { open.destroy(); }

    // State B: the ACK overtakes both the held notice and the page with the saved step.
    for (const kind of ['direct_chat', 'managed_task']) {
        const fresh = fixture([], { timelineText: true });
        try {
            Object.assign(fresh.snapshot.active_chat_activities[0], { kind, task_attempt: attempt, cancelable: false });
            fresh.hydrate();
            repaint(fresh, '2026-09-15T10:00:03Z');
            assert.equal(fresh.card(), null, 'an outcome ACK alone creates no card');
            heldEnding(fresh, '2026-09-15T10:00:02Z', kind);
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(fresh.card(), null, `a bare completion notice leaves no empty ${kind} activity card`);

            const rowAddress = `row:${chatId}@${seeded.ts}#abcdef123456`;
            fresh.data.rows = [{ ...seeded, history_position: { source: 'progress', offset: 1 }, row_address: rowAddress,
                task_terminal_status: outcome.status, outcome_axes: outcome.outcome_axes, ...hold }];
            await fresh.replay();
            const card = fresh.card();
            assert.ok(card, `the saved step opens the ${kind} card`);
            assert.equal(card.dataset.finished, '0', 'the held ending on the step keeps the card open');
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
            assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, 'Finalizing…');
            card.querySelector('[data-live-disclosure]').click();
            const step = findDescendant(card, '[data-history-id="progress:1"]');
            assert.equal(step?.querySelector('.chat-live-line-title').textContent.trim(), seeded.text);

            fresh.snapshot.active_chat_activities = [];
            fresh.data.detail = { ...outcome };  // the durable outcome: terminal, no open finalizing phase
            const reads = () => fresh.calls.filter(url => url === `/api/tasks/${taskId}`).length;
            const before = reads();
            fresh.hydrate();
            await new Promise((resolve) => setImmediate(resolve));
            assert.ok(reads() > before, `the ${kind} census absence reconciled the unconfirmed card through task detail`);
            assert.equal(fresh.card(), card);
            assert.equal(card.dataset.finished, '1');
            assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done');
            assert.equal(card.querySelector('[data-live-phase-secondary]').textContent, '');
            assert.equal(findDescendant(card, '[data-history-id="progress:1"]'), step);
        } finally { fresh.destroy(); }
    }
});

for (const channel of ['history', 'chat', 'log']) {
    test(`${channel} consumes review-reference cost without changing activity or note count`, async () => {
        const fx = fixture();
        try {
            await fx.replay();
            fx.hydrate();
            const before = anatomy(fx.card());
            const timestamp = fx.card().querySelector('[data-live-meta]').innerHTML;
            if (channel === 'history') {
                fx.data.rows = [progress, reference(8.53)];
                await fx.replay();
            } else {
                fx.send(reference(8.53), channel);
                await new Promise((resolve) => setImmediate(resolve));
            }
            assert.match(fx.card().querySelector('[data-live-meta]').innerHTML, /up to \$8\.53/);
            assert.deepEqual(anatomy(fx.card()), before);
            assert.ok(fx.card().querySelector('[data-live-meta]').innerHTML.includes(timestamp),
                'money leaves the observed activity time unchanged');
        } finally { fx.destroy(); }
    });
}

test('cold history recovers money even while the task activity remains unconfirmed', async () => {
    const fx = fixture([progress, reference(8.53)]);
    try {
        await fx.replay();
        assert.equal(fx.card().querySelector('[data-live-phase]').hidden, true);
        assert.match(fx.card().querySelector('[data-live-meta]').innerHTML, /Activity unconfirmed/);
        assert.match(fx.card().querySelector('[data-live-meta]').innerHTML, /up to \$8\.53/);
    } finally { fx.destroy(); }
});

test('reference cost is independent of review hydration revision and retains sticky precedence', async () => {
    const fx = fixture();
    try {
        await fx.replay();
        fx.hydrate();
        fx.send(reference(8.53));
        await new Promise((resolve) => setImmediate(resolve));
        const detailReads = fx.calls.filter((url) => url.startsWith('/api/tasks/')).length;
        const before = anatomy(fx.card());
        fx.send({ ...reference(9), ts: '2026-09-15T10:00:02Z' });
        assert.match(fx.card().querySelector('[data-live-meta]').innerHTML, /up to \$9\.00/);
        fx.send({ ...reference(99), ts: '2026-09-15T09:59:59Z' });
        assert.match(fx.card().querySelector('[data-live-meta]').innerHTML, /up to \$9\.00/);
        fx.send({ ...reference(10, true), ts: '2026-09-15T10:00:03Z' });
        fx.send({ ...reference(99), ts: '2026-09-15T10:00:04Z' });
        fx.send({ ...reference(0), ...Object.fromEntries(Object.keys(cost(0)).map((key) => [key, undefined])) });
        assert.match(fx.card().querySelector('[data-live-meta]').innerHTML, /\$10\.00/);
        assert.doesNotMatch(fx.card().querySelector('[data-live-meta]').innerHTML, /up to|\$99\.00|\$0\.00/);
        assert.deepEqual(anatomy(fx.card()), before);
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(fx.calls.filter((url) => url.startsWith('/api/tasks/')).length, detailReads);
    } finally { fx.destroy(); }
});

test('a nested review reference never charges its presentation owner for the carrier task', async () => {
    const fx = fixture([progress, { ...progress, task_id: 'review-rail', history_id: 'progress:3' }]);
    try {
        await fx.replay();
        fx.send(reference(2));
        fx.send({ ...reference(19), task_id: 'review-rail' });
        assert.match(fx.card().querySelector('[data-live-meta]').innerHTML, /up to \$2\.00/);
        assert.doesNotMatch(fx.card().querySelector('[data-live-meta]').innerHTML, /19\.00/);
        assert.match(fx.card('review-rail').querySelector('[data-live-meta]').innerHTML, /up to \$19\.00/);
        fx.send({ ...reference(47), task_id: 'missing-rail' });
        assert.equal(fx.card('missing-rail'), null, 'cost alone does not invent a task card');
        assert.doesNotMatch(fx.card().querySelector('[data-live-meta]').innerHTML, /47\.00/);
    } finally { fx.destroy(); }
});
