import test from 'node:test';
import assert from 'node:assert/strict';
import { activeModelWaits, createModelWaitController, isModelWaitReference, MAIN_KEEPS_TIER, MODEL_WAIT_REASONS, mergeModelWaits, modelWaitAction, modelWaitReasonLabel, modelWaitRoleLabel, pendingRequest, pickerDocument, unsavedPersistenceNotice } from '../modules/model_wait.js';
import { desiredLiveCardPhase } from '../modules/task_phase_chip.js';
import { emptyWorkState, roomStatusView } from '../modules/work_status.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';
import { setup as setupSettingsDom } from './dashboard_dom_fixture.js';
import { room } from './work_fixture.js';
import { applyPayload, currentPayload, pendingMisses } from '../modules/i18n.js';
import { adoptConnectionLabels } from '../modules/connection_labels.js';

const row = (patch = {}) => ({ wait_id: 'wait-light', revision: 1, task_attempt: 1,
    role: 'light', model: 'claudexor::source-a=same-model', source: 'source-a',
    credential_harness: 'codex', credential_profile_id: 'personal', reason: 'quota',
    auto_continue: true, state: 'waiting', worker_slot_held: true, ...patch });

test('independent waiting roles keep their own account even on the same model', () => {
    const light = row();
    const main = row({ wait_id: 'wait-main', role: 'main', credential_profile_id: 'work' });
    const waits = mergeModelWaits({}, { [light.wait_id]: light, [main.wait_id]: main });
    assert.equal(activeModelWaits(waits).length, 2);
    assert.equal(waits['wait-light'].credential_profile_id, 'personal');
    assert.equal(waits['wait-main'].credential_profile_id, 'work');
    assert.deepEqual(activeModelWaits(waits, true), []);
});

test('out of order snapshots neither rewind auto-continue nor reopen a resolved episode', () => {
    const current = row({ revision: 4, auto_continue: false });
    const state = { [current.wait_id]: current };
    assert.equal(mergeModelWaits(state, { [current.wait_id]: row() })[current.wait_id], current);
    const resolved = row({ revision: 6, state: 'resolved', resolution: 'model_switched' });
    const next = mergeModelWaits(state, { [current.wait_id]: resolved });
    assert.deepEqual(activeModelWaits(next), []);
    assert.deepEqual(mergeModelWaits(next, { [current.wait_id]: row({ revision: 7 }) }), next);
});

test('a new task attempt does not display waits from its predecessor', () => {
    const old = row();
    const next = row({ wait_id: 'next-attempt', task_attempt: 2 });
    assert.deepEqual(activeModelWaits({ [old.wait_id]: old, [next.wait_id]: next }), [next]);
    assert.deepEqual(activeModelWaits({ [old.wait_id]: old }, false, 2), []);
});

test('current task attempt outranks historical waits even before its first wait', () => {
    const controller = createModelWaitController({ getRecord: () => null, doc: () => null });
    const old = row();
    controller.observe('task', { model_waits: { [old.wait_id]: old } });
    assert.equal(controller.waiting('task'), true);
    controller.observe('task', { activity_id: 'task', task_attempt: 2 });
    assert.equal(controller.waiting('task'), false);
    controller.observe('task', { model_waits: { [old.wait_id]: old } });
    controller.observe('task', { task_attempt: 1, status: 'completed' });
    assert.equal(controller.waiting('task'), false);
    const current = row({ wait_id: 'current-wait', task_attempt: 2 });
    controller.observe('task', { type: 'task_model_wait', ...current });
    assert.equal(controller.waiting('task'), true);
    controller.destroy();
});

test('same-revision acceptance is pending, not applied, and stale snapshots cannot erase it', () => {
    const initial = row();
    const pending = { ...initial, pending_action: { request_id: 'accepted', revision: initial.revision, action: 'retry' } };
    const state = mergeModelWaits({ [initial.wait_id]: initial }, { [initial.wait_id]: pending });
    assert.equal(state[initial.wait_id].pending_action.request_id, 'accepted');
    assert.equal(mergeModelWaits(state, { [initial.wait_id]: initial })[initial.wait_id], state[initial.wait_id]);
    const applied = row({ revision: 2, state: 'resolved', applied_request_id: 'accepted' });
    assert.deepEqual(activeModelWaits(mergeModelWaits(state, { [applied.wait_id]: applied })), []);
});

test('a malformed row cannot acquire actionable wait identity', () => {
    for (const patch of [{ revision: '1' }, { revision: 0 }, { task_attempt: null },
        { state: 'done' }, { reason: 'transport' }, { wait_id: 'different' }]) {
        assert.deepEqual(mergeModelWaits({}, { 'wait-light': row(patch) }), {});
    }
});

test('confirmed mixed access keeps an actionable replay row without inventing an account', () => {
    const mixed = row({ reason: 'auth_quota', credential_profile_id: '' });
    const state = mergeModelWaits({}, { [mixed.wait_id]: mixed });
    assert.deepEqual(activeModelWaits(state), [mixed]);
    assert.equal(state[mixed.wait_id].credential_profile_id, '');
    assert.deepEqual(mergeModelWaits({}, { [mixed.wait_id]: row({ reason: 'pool' }) }), {});
});

test('an engine-dated unavailable pool is its own actionable reason, not quota or sign-in', () => {
    const pool = row({ reason: 'unavailable', credential_profile_id: '', reset_at: '2099-01-01T00:00:00Z' });
    assert.deepEqual(activeModelWaits(mergeModelWaits({}, { [pool.wait_id]: pool })), [pool]);
    assert.ok(MODEL_WAIT_REASONS.includes('unavailable') && !MODEL_WAIT_REASONS.includes('transport'));
    // A route whose connection the owner disabled or removed waits on its own typed reason ($0, no observer).
    const gone = row({ reason: 'connection_unavailable', credential_profile_id: '', availability_observation: 'unavailable' });
    assert.deepEqual(activeModelWaits(mergeModelWaits({}, { [gone.wait_id]: gone })), [gone]);
});

test('a route whose API key was turned off or removed waits on its card instead of dropping out', () => {
    const keyOff = row({ reason: 'connection_unavailable', model: 'openrouter@claude-credits::anthropic/claude-opus-5.5',
        credential_profile_id: '' });
    assert.deepEqual(activeModelWaits(mergeModelWaits({}, { [keyOff.wait_id]: keyOff })), [keyOff]);
});

test('switch payload binds the exact wait revision and defaults to temporary role change', () => {
    const body = modelWaitAction('task-a', row(), 'switch', {
        model: 'openai::owner-model', credential_profile_id: '', ignored: 'never sent',
    }, 'request-a');
    assert.deepEqual(body, { request_id: 'request-a', decision_id: 'model_wait:task-a:wait-light',
        revision: 1, action: 'switch', model: 'openai::owner-model', credential_profile_id: '',
        use_local: false, persist_role: false });
    const saved = modelWaitAction('task-a', row(), 'switch', {
        model: row().model, credential_profile_id: 'work', persist_role: true,
    }, 'request-b');
    assert.equal(saved.persist_role, true);
    assert.equal(saved.credential_profile_id, 'work');
});

test('auto-continue and explicit retry are distinct text-free actions', () => {
    assert.deepEqual(modelWaitAction('t', row(), 'auto_continue', { auto_continue: false }, 'a'), {
        request_id: 'a', decision_id: 'model_wait:t:wait-light', revision: 1,
        action: 'auto_continue', auto_continue: false,
    });
    assert.deepEqual(modelWaitAction('t', row(), 'retry', {}, 'b'), {
        request_id: 'b', decision_id: 'model_wait:t:wait-light', revision: 1, action: 'retry',
    });
    assert.throws(() => modelWaitAction('t', row(), 'auto_continue', {}, 'c'));
});

test('role labels distinguish human-facing roles without model-name inference', () => {
    assert.equal(modelWaitRoleLabel('consciousness'), 'Consciousness');
    assert.equal(modelWaitRoleLabel('safety'), 'Safety Supervisor');
    assert.equal(modelWaitRoleLabel('fallback:2'), 'Fallback 3');
    assert.equal(modelWaitRoleLabel('reviewer:scope-a'), 'Reviewer · scope-a');
    assert.equal(modelWaitRoleLabel('subagent:writer'), 'Subagent · writer');
});

test('the typed history discriminator survives a chat transport wrapper', () => {
    assert.equal(isModelWaitReference({ type: 'chat', system_type: 'task_model_wait' }), true);
    assert.equal(isModelWaitReference({ type: 'task_model_wait' }), true);
    assert.equal(isModelWaitReference({ text: 'task_model_wait' }), false);
});

test('waiting has no computation animation and yields to real work and terminal truth', () => {
    // The room waits for the model (the server's room); the card says the access wait itself.
    assert.deepEqual(roomStatusView({ ...emptyWorkState(), room: room('waiting') }), {
        kind: 'online', text: 'Waiting', tone: 'held', mark: 'still', owner: false, amber: '',
    });
    assert.equal(roomStatusView({ ...emptyWorkState(), room: room('working') }).text, 'Working');
    assert.equal(desiredLiveCardPhase({ modelWaiting: true }).text, 'Waiting for access');
    assert.equal(desiredLiveCardPhase({ modelWaiting: true, cancelPendingPolicy: 'immediate' }).text, 'Cancelling…');
    assert.equal(desiredLiveCardPhase({ modelWaiting: true, finished: true }, 'done').text, 'Done');
});

// A wait that resumes by itself is a neutral chip with still dots; one only the owner can end (sign-in, automatic
// continuation off, unobservable access, an unproven account: the host's `requires_owner_action`) is the owner's move, amber.
// A parked task runs no wait loop, so its old waits ask nothing of the owner (gateway/main_decisions.owner_actions).
test('only a wait that needs the owner turns the card amber, and a parked card ignores its old waits', () => {
    const look = (record) => { const view = desiredLiveCardPhase(record); return [view.text, view.tone, view.owner, view.mark]; };
    assert.deepEqual(look({ modelWaiting: true }), ['Waiting for access', 'neutral', false, 'still']);
    assert.deepEqual(look({ modelWaiting: true, modelOwnerAction: true }), ['Waiting for access', 'owner', true, 'still']);
    assert.deepEqual(look({ modelWaiting: false, modelOwnerAction: true }), ['Working', 'live', false, 'moving']);
    assert.deepEqual(look({ modelWaiting: true, modelOwnerAction: true, parkedPhase: 'budget_paused' }),
        ['Paused', 'neutral', false, 'pause']);
});

test('the controller tells its card whether an admitted wait needs the owner, from the host\'s own fact', (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    const record = { root, timelineEl, phaseEl: document.createElement('span'), finished: false };
    const controller = createModelWaitController({ getRecord: () => record });
    t.after(() => controller.destroy());
    const tone = () => [record.modelWaiting, record.modelOwnerAction, record.phaseEl.dataset.chipTone];
    // The wait's own row says the same: a quiet tray with a neutral sentence, amber only for the owner's move.
    const frame = () => { const node = root.querySelector('.model-wait-row');
        return [node?.dataset.owner, node?.querySelector('[data-wait-reason]')?.dataset.tone]; };
    controller.observe('task', { model_waits: { 'wait-light': row() } });
    assert.deepEqual(tone(), [true, false, 'neutral']);
    assert.deepEqual(frame(), ['0', 'neutral']);
    // The exact row Main's pill lands on (main_waiting.js): this card's keyed view, focusable without a tab stop.
    assert.equal(controller.shownAt('task', 'wait-light'), root.querySelector('.model-wait-row'));
    assert.equal(controller.shownAt('task', 'wait-light').tabIndex, -1);
    assert.equal(controller.shownAt('task', 'other-wait'), null);
    controller.observe('task', { model_waits: { 'wait-light': row({ revision: 2, auto_continue: false, requires_owner_action: true }) } });
    assert.deepEqual(tone(), [true, true, 'owner']);
    assert.deepEqual(frame(), ['1', 'warn']);
    controller.observe('task', { model_waits: { 'wait-light': row({ revision: 3, state: 'resolved' }) } });
    assert.deepEqual(tone(), [false, false, 'live']);
    assert.equal(controller.shownAt('task', 'wait-light'), null, 'a resolved wait has no row left to host');
});

test('localized wait decision words repaint without touching the picker, focus, controls or I/O', async () => {
    const env = installDom(undefined, { windowEvents: true }), prior = currentPayload();
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.append(timelineEl); env.mount.append(root);
    let reads = 0, sends = 0;
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
        store: { snapshot: {}, accountsKnown: true, subscribe: () => () => {} },
        read: async () => { reads++; return { _meta: { connections: [] }, items: [], model_sources: [] }; },
        send: async () => { sends++; throw new Error('raw transport'); } });
    const note = 'Request accepted; waiting for the task to apply it.';
    try {
        const ru = { language: 'ru', entries: { [note]: { text: 'Запрос принят.' },
            '{model} · {access}': { text: '{access}: {model}' }, 'Account: {id}': { text: 'Профиль {id}' } } };
        applyPayload(ru);
        controller.observe('task', { model_waits: { 'wait-light': row() } });
        const view = controller.shownAt('task', 'wait-light');
        const get = (name) => view.querySelector(`[data-wait-${name}]`);
        assert.equal(get('model').textContent, 'Профиль personal: same-model');
        get('change').click(); await settlePost();
        const editor = view.querySelector('[data-model-role-model]');
        assert.ok(editor);
        editor.value = 'MY literal draft'; editor.focus();
        get('persist').checked = true;
        let checkedWrites = 0;
        let checked = get('auto').checked;
        Object.defineProperty(get('auto'), 'checked', { get: () => checked, set: value => { checkedWrites++; checked = value; } });
        const readsBefore = reads;
        applyPayload({ language: 'en' });
        assert.equal(get('model').textContent, 'same-model · Account: personal');
        assert.equal(get('picker').hidden, false);
        assert.equal(view.querySelector('[data-model-role-model]'), editor);
        assert.equal(document.activeElement, editor);
        assert.equal(editor.value, 'MY literal draft');
        assert.equal(get('persist').checked, true);
        assert.equal(checkedWrites, 0, 'the language paint never re-applies the checkbox state');
        assert.deepEqual([reads, sends], [readsBefore, 0]);
        controller.forget('task');
        controller.observe('task', { model_waits: { 'wait-light': row({ pending_action: { request_id: 'accepted', revision: 1, action: 'retry' } }) } });
        const accepted = root.querySelector('[data-wait-notice]');
        assert.equal(accepted.textContent, note);
        applyPayload(ru);
        assert.equal(root.querySelector('[data-wait-notice]'), accepted);
        assert.equal(accepted.textContent, 'Запрос принят.');
        assert.ok(!pendingMisses().some(key => key.includes('model_wait.') || key === 'Retry request'));
    } finally { controller.destroy(); restoreDom(env.prior); applyPayload(prior); }
});

test('a code-only memory still resolves the review-portal wait words d8347fa8 keyed', async () => {
    const env = installDom(undefined, { windowEvents: true }), prior = currentPayload();
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.dataset.portal = '1'; root.append(timelineEl); env.mount.append(root);
    const controller = createModelWaitController({ chatId: 1, getRecord: () => ({ root, timelineEl, finished: false }),
        store: { snapshot: {}, accountsKnown: true, subscribe: () => () => {} },
        read: async () => ({ _meta: { connections: [] }, items: [], model_sources: [] }),
        send: async () => { throw new Error('raw transport'); } });
    const pending = 'Request accepted. Check its outcome in the project.';
    try {
        applyPayload({ language: 'ru', entries: { 'code:model_wait.review_pending_project':
            { text: 'Запрос принят. Проверьте результат в проекте.', source: pending, provenance: 'generated' } } });
        controller.observe('task', { model_waits: { 'wait-light': row({ model_wait_owner_id: 'rev-1',
            review_operation: { owner_id: 'rev-1', retry_key: 'rk', slot_id: 's1' },
            pending_action: { request_id: 'accepted', revision: 1, action: 'retry' } }) } });
        const notice = controller.shownAt('task', 'wait-light')?.querySelector('[data-wait-notice]');
        assert.ok(notice, 'the review-portal wait mounts its view');
        assert.equal(notice.textContent, 'Запрос принят. Проверьте результат в проекте.');
        assert.ok(!pendingMisses().includes(pending), 'a resolved code is not a miss');
    } finally { controller.destroy(); restoreDom(env.prior); applyPayload(prior); }
});

test('a spent Kimi Code window reads as a membership limit with a manual retry; other refusals keep their words', (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }) });
    t.after(() => controller.destroy());
    const said = (name) => root.querySelector(`[data-wait-${name}]`).textContent;
    // The direct route's row as the host publishes it (ouroboros/model_wait.py `wait`).
    const member = { model: 'openai-compatible@member::k3.1-pro', connection: 'openai-compatible@member', connection_profile: 'kimi-code',
        source: '', reason: 'quota', reset_at: '', auto_continue: false, availability_observation: 'unavailable', requires_owner_action: true };
    let revision = 0;
    const show = (extra = {}) => controller.observe('task', { model_waits: { 'wait-light': row({ ...member, ...extra, revision: ++revision }) } });
    show({ refusal_code: 'subscription_window_exhausted' });
    assert.deepEqual([said('reason'), said('model'), said('reset')], ['Membership usage limit reached', 'k3.1-pro · Kimi Code membership key',
        'Reset time not reported; check it in Kimi Code Console. Try again after the reset, choose another model, or stop.']);
    assert.deepEqual([root.querySelector('[data-wait-reason]').dataset.tone, root.querySelector('[data-wait-auto]').parentElement.hidden,
        root.querySelector('[data-wait-login]').hidden, root.querySelector('[data-wait-change]').hidden], ['warn', true, true, false]);
    show({ refusal_code: 'subscription_window_exhausted', managed: true });
    assert.equal(said('reset'), 'Reset time not reported; check it in Kimi Code Console. Try again after the reset, or stop. '
        + 'Your organization sets this model; only its administrator changes it.');
    // A 429 without the host's window fact (a credit limit) and another provider's row stay as they were.
    for (const extra of [{}, { connection_profile: undefined, refusal_code: 'subscription_window_exhausted' }]) {
        show(extra);
        assert.deepEqual([said('reason'), said('model')], ['Waiting for provider access', 'k3.1-pro · Configured API access']);
        assert.match(said('reset'), /^Automatic access checks are unavailable\./);
    }
});

test('a requested Settings save that did not land is told only once its wait resolved', () => {
    const resolved = row({ state: 'resolved', role: 'reviewer:one', applied_request_id: 'mine' });
    assert.equal(unsavedPersistenceNotice(resolved, { request_id: 'mine', saved: false }),
        'Reviewer · one: model change applied; it was not saved in Settings.');
    assert.equal(unsavedPersistenceNotice(resolved, { request_id: 'mine', saved: null }),
        'Reviewer · one: model change applied; whether it was saved in Settings is unconfirmed.');
    assert.equal(unsavedPersistenceNotice(resolved, { request_id: 'another', saved: false }),
        'Reviewer · one: model wait ended; it was not saved in Settings.');
    assert.equal(unsavedPersistenceNotice(resolved, { request_id: 'mine', saved: true }), '', 'a landed save is not news');
    assert.equal(unsavedPersistenceNotice(row(), { request_id: 'mine', saved: false }), '', 'a waiting row says it inline');
    assert.equal(unsavedPersistenceNotice({ ...resolved, applied_request_id: undefined }, { request_id: 'mine', saved: null }),
        'Reviewer · one: model wait ended; whether it was saved in Settings is unconfirmed.', 'missing receipt proves no application outcome');
    assert.equal(unsavedPersistenceNotice(resolved, { request_id: 'mine' }),
        'Reviewer · one: model change applied; no Settings save confirmation was received.');
    for (const saved of [false, null, undefined]) {
        const confirmed = { ...resolved, saved_request_id: 'mine' };
        assert.equal(unsavedPersistenceNotice(confirmed, { request_id: 'mine', saved }), '', 'canonical receipt wins over the POST');
        assert.notEqual(unsavedPersistenceNotice(confirmed, { request_id: 'another', saved }), '', 'a different request is not evidence');
    }
    const { wait_id: id } = resolved;
    const laterSave = { ...resolved, saved_request_id: 'mine' };
    const merged = mergeModelWaits({ [id]: resolved }, { [id]: laterSave });
    assert.deepEqual(merged[id], laterSave);
    assert.deepEqual(mergeModelWaits(merged, { [id]: resolved }), merged);
    assert.equal(unsavedPersistenceNotice(resolved, null), '', 'no Settings save was requested');
});

test('a wait of a work on its own model says so and offers no save in Settings, while its task can still switch', (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }) });
    t.after(() => controller.destroy());
    assert.equal(modelWaitRoleLabel('lead'), 'This work\'s model');
    controller.observe('task', { model_waits: { 'wait-light': row({ role: 'lead' }) } });
    assert.equal(root.querySelector('[data-wait-role]').textContent, 'This work\'s model');
    const persist = root.querySelector('[data-wait-persist]');
    assert.equal(root.querySelector('[data-wait-persist-offer]').hidden, true, '"Also save this role in Settings" is not offered');
    assert.equal(persist.disabled, true);
    assert.equal(persist.checked, false);
    assert.match(root.querySelector('[data-wait-scope]').textContent, /this work's model only/);
    persist.checked = true;
    controller.observe('task', { model_waits: { 'wait-light': row({ role: 'lead', revision: 2 }) } });
    assert.equal(persist.checked, false);
    assert.equal(modelWaitAction('task', row({ role: 'lead' }), 'switch', { model: 'openai::replacement' }, 'r').persist_role, false);
    // A role of Settings keeps the offer.
    const other = document.createElement('div');
    const otherTimeline = document.createElement('div');
    other.append(otherTimeline);
    const settingsRole = createModelWaitController({ getRecord: () => ({ root: other, timelineEl: otherTimeline, finished: false }) });
    t.after(() => settingsRole.destroy());
    settingsRole.observe('task', { model_waits: { 'wait-light': row({ role: 'light' }) } });
    assert.equal(other.querySelector('[data-wait-persist-offer]').hidden, false);
    assert.equal(other.querySelector('[data-wait-persist]').disabled, false);
});

test('each wait reason has the one label its row shows, and a route whose access cannot be watched says so', () => {
    assert.deepEqual(MODEL_WAIT_REASONS.map((reason) => modelWaitReasonLabel(reason)),
        ['Waiting for quota', 'Sign-in required', 'Waiting for access', 'Waiting for an account', 'Key unavailable']);
    assert.equal(modelWaitReasonLabel('quota', false), 'Waiting for provider access');
    assert.equal(modelWaitReasonLabel('connection_unavailable', false), 'Key unavailable', 'a key that is off is off, watched or not');
    assert.equal(modelWaitReasonLabel(''), 'Waiting for provider access', 'a current row that proved no cause promises none');
});

// What the card words and offers come from `access_reason`, the access the refusal proved; `reason` still governs
// the wait and its controls. A row from before the field names its source and reason; an unwatched route proves none.
test('the card words a wait and offers sign-in from the access its refusal proved, and an old row falls back to its source', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const api = { source: '', availability_observation: 'unavailable', credential_profile_id: '', model: 'openai::primary-test' };
    const dated = '2099-01-01T00:00:00Z';
    const cases = [
        // [row patch, words, sign-in offered, button next to it, automatic continuation offered]
        [{ reason: 'auth', access_reason: 'auth' }, 'Sign-in required', true, 'Settings', false],
        [{ access_reason: 'quota' }, 'Waiting for quota', false, 'Settings', true],
        [{ reason: 'auth_quota', access_reason: 'auth_quota', credential_profile_id: '' }, 'Waiting for access', false, 'Accounts', true],
        [{ reason: 'unavailable', access_reason: 'unavailable', credential_profile_id: '', reset_at: dated },
            'Waiting for an account', false, 'Settings', true],
        [{ reason: 'auth', access_reason: '' }, 'Waiting for provider access', false, 'Settings', false],
        [{ reason: 'quota', access_reason: '' }, 'Waiting for provider access', false, 'Settings', true],
        [{ reason: 'auth_quota', access_reason: '', credential_profile_id: '' }, 'Waiting for provider access', false,
            'Accounts', true],
        [{ reason: 'unavailable', access_reason: '', credential_profile_id: '' }, 'Waiting for provider access', false,
            'Settings', true],
        [{ reason: 'auth' }, 'Sign-in required', true, 'Settings', false],
        [{}, 'Waiting for quota', false, 'Settings', true],
        [{ reason: 'auth_quota', credential_profile_id: '' }, 'Waiting for access', false, 'Accounts', true],
        [{ reason: 'unavailable', credential_profile_id: '', reset_at: dated }, 'Waiting for an account', false, 'Settings', true],
        [{ ...api, reason: 'auth' }, 'Waiting for provider access', false, 'Settings', false],
    ];
    // The card's words are read at once: destroying a controller removes its rows.
    const look = (patch, hooks = {}) => {
        const root = document.createElement('div');
        const timelineEl = document.createElement('div');
        root.append(timelineEl);
        const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }), ...hooks });
        controller.observe('task', { model_waits: { 'wait-light': row(patch) } });
        const text = (name) => root.querySelector(`[data-wait-${name}]`).textContent;
        const words = Object.fromEntries(['reason', 'settings', 'model', 'reset', 'auto-label'].map((name) => [name, text(name)]));
        return { root, controller, words,
            seen: [words.reason, root.querySelector('[data-wait-login]').hidden === false, words.settings,
                root.querySelector('[data-wait-auto]').parentElement.hidden === false] };
    };
    for (const [patch, words, signIn, settings, automatic] of cases) {
        const card = look(patch);
        assert.deepEqual(card.seen, [words, signIn, settings, automatic], JSON.stringify(patch));
        assert.equal(card.seen[1], card.seen[0] === 'Sign-in required', 'sign-in is offered exactly when the card says it is required');
        card.controller.destroy();
    }
    const copy = (patch) => { const card = look(patch); card.controller.destroy(); return card.words; };
    assert.equal(copy({ access_reason: 'quota' }).reset, 'Quota reset time is not known.');
    assert.equal(copy({ access_reason: 'quota' })['auto-label'], 'Continue automatically when quota resets');
    // A generic 402 on an explicit Wait names quota as its admission reason while nothing proves it
    // (`access_reason` ''): the wait keeps the control the host polls, worded for access, and promises no quota.
    assert.equal(copy({ reason: 'quota', access_reason: '' }).reset, '');
    assert.equal(copy({ reason: 'quota', access_reason: '' })['auto-label'],
        'Continue automatically when access is restored');
    assert.equal(copy({})["reset"], 'Quota reset time is not known.',
        'a row from before the field names its source and reason');
    assert.equal(copy({ reason: 'quota', access_reason: null })['reset'], 'Quota reset time is not known.',
        'a null access reason is an omitted one, never the new empty evidence');
    const combined = copy({ reason: 'auth_quota', access_reason: 'auth_quota', credential_profile_id: '' });
    assert.match(combined.reset, /^Some accounts need sign-in; others are waiting for quota\./);
    assert.equal(combined['auto-label'], 'Continue automatically when access is restored');
    assert.match(combined.model, /Auto rotation/);
    // A pool that proved both causes carries the quota window like the confirmed-quota row: that detail is its
    // own evidence, while the button next to it keeps naming the access that has to be restored.
    assert.equal(combined.reset,
        'Some accounts need sign-in; others are waiting for quota. Quota reset time is not known.');
    assert.match(copy({ reason: 'auth_quota', access_reason: 'auth_quota', credential_profile_id: '',
        reset_at: dated }).reset,
    /^Some accounts need sign-in; others are waiting for quota\. Quota resets /);
    assert.equal(copy({ access_reason: 'auth_quota' })['auto-label'],
        'Continue automatically when access is restored', 'a mixed cause still names the access to restore');
    const pool = copy({ reason: 'unavailable', access_reason: 'unavailable', credential_profile_id: '', reset_at: dated });
    assert.match(pool.reset, /^No account can serve this model now\. The engine reported a reset at /);
    assert.doesNotMatch(pool.reset, /Quota/);
    assert.match(copy({ reason: 'auth', access_reason: 'auth' }).model, /Account: personal/);
    const unobserved = copy({ ...api, reason: 'auth' });
    assert.doesNotMatch(unobserved.model, /Account:|Auto rotation/);
    assert.equal(unobserved.reset,
        'Automatic access checks are unavailable. Retry after access is restored, choose another model, or stop.');
    // The sign-in the card offers goes to the exact account's own page, as for a row from before the field.
    const opened = [];
    const logins = [];
    const auth = look({ reason: 'auth', access_reason: 'auth', worker_slot_held: false }, {
        openSettings: async (path) => { opened.push(path); return true; },
        login: async (harness, profile) => { logins.push([harness, profile]); } });
    auth.root.querySelector('[data-wait-login]').click();
    await new Promise((done) => setTimeout(done, 0));
    assert.deepEqual([opened, logins], [['accounts/codex'], [['codex', 'personal']]]);
    auth.controller.destroy();
});

test('the picker tells its role editor the tier the waiting call pays, and no unrelated setting', () => {
    const settings = { OPENROUTER_API_KEY: '***set***', OUROBOROS_MODEL: 'anthropic/claude-opus-5.5' };
    const tier = (patch) => pickerDocument(settings, row(patch)).OUROBOROS_MODEL_PROCESSING_PREFERENCES.main;
    assert.equal(tier({ processing_preference: 'economy' }), 'economy', 'a Fast or Economy call: the editor names no catalog price');
    assert.equal(tier({ processing_preference: 'standard' }), 'standard', 'the call pays Standard');
    assert.equal(tier({ processing_preference: '' }), '', 'the route default, as captured');
    assert.equal(tier({}), '', 'a row without a captured tier takes route default');
    const loaded = pickerDocument(settings, row({ processing_preference: 'standard' }));
    assert.equal(loaded.OPENROUTER_API_KEY, '***set***');
    assert.equal(loaded.model, row().model);
    assert.deepEqual(loaded.OUROBOROS_MODEL_ACCOUNTS, { main: 'personal' });
    assert.equal('OUROBOROS_MODEL' in loaded, false, 'no other setting reaches the draft');
});

test('Sign in again opens the provider page that holds the sign-in card; Settings opens Accounts', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    const opened = [];
    const logins = [];
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
        openSettings: async (path) => { opened.push(path); return true; },
        login: async (harness, profile) => { logins.push([harness, profile]); } });
    t.after(() => controller.destroy());
    controller.observe('task', { model_waits: { 'wait-light': row({ reason: 'auth', worker_slot_held: false }) } });
    root.querySelector('[data-wait-login]').click();
    await new Promise((done) => setTimeout(done, 0));
    assert.deepEqual(opened, ['accounts/codex']);
    assert.deepEqual(logins, [['codex', 'personal']]);
    root.querySelector('[data-wait-settings]').click();
    assert.deepEqual(opened, ['accounts/codex', 'accounts'], 'Settings opens the list, not a provider');
    controller.observe('task', { model_waits: { 'wait-light': row({ reason: 'auth', revision: 2, credential_profile_id: '' }) } });
    root.querySelector('[data-wait-login]').click();
    await new Promise((done) => setTimeout(done, 0));
    assert.equal(opened.at(-1), 'accounts', 'without an exact account there is no provider page to sign in on');
    assert.equal(logins.length, 1);
});

test('Sign in on a named engine opens its Settings page without a local login; this computer keeps its sign-in card', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    const opened = [];
    const logins = [];
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
        openSettings: async (path) => { opened.push(path); return true; },
        login: async (harness, profile) => { logins.push([harness, profile]); } });
    t.after(() => controller.destroy());
    const show = (model, revision, extra = {}) => controller.observe('task', { model_waits: { 'wait-light':
        row({ reason: 'auth', model, revision, worker_slot_held: false, ...extra }) } });
    const signIn = () => root.querySelector('[data-wait-login]');
    const settle = () => new Promise((done) => setTimeout(done, 0));
    show('claudexor@build-box::codex=gpt-6', 1);
    signIn().click();
    await settle();
    assert.deepEqual([opened, logins], [['engines/build-box'], []]);
    assert.match(signIn().textContent, /Remote/);
    assert.match(root.querySelector('[data-wait-reset]').textContent, /remote computer/);
    // The separate Settings button keeps its own way to the accounts and keys.
    root.querySelector('[data-wait-settings]').click();
    assert.equal(opened.at(-1), 'accounts');
    show('claudexor@second::codex=gpt-6', 2, { credential_harness: '', credential_profile_id: '' });
    signIn().click();
    await settle();
    assert.deepEqual([opened.at(-1), logins], ['engines/second', []]);
    const beforeAccounts = opened.length;
    show('claudexor@second::codex=gpt-6', 3, { reason: 'auth_quota', access_reason: 'auth_quota',
        credential_harness: '', credential_profile_id: '' });
    assert.equal(signIn().hidden, true);
    root.querySelector('[data-wait-settings]').click();
    await settle();
    assert.deepEqual([opened.slice(beforeAccounts), logins], [['engines/second'], []]);
    show('claudexor@default::codex=gpt-6', 4);
    assert.equal(signIn().textContent, 'Sign in again');
    assert.doesNotMatch(root.querySelector('[data-wait-reset]').textContent, /remote computer/);
    signIn().click();
    await settle();
    assert.deepEqual([opened.at(-1), logins], ['accounts/codex', [['codex', 'personal']]]);
    show('claudexor@default::codex=gpt-6', 5, { reason: 'auth_quota', access_reason: 'auth_quota' });
    root.querySelector('[data-wait-settings]').click();
    assert.equal(opened.at(-1), 'accounts');
});

test('the sign-in card matches the page that opened, whatever the row became while it opened', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    const opened = [];
    const logins = [];
    let release = null;
    let answer = true;
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
        openSettings: (path) => { opened.push(path); return new Promise((done) => { release = () => done(answer); }); },
        login: async (harness, profile) => { logins.push([harness, profile]); } });
    t.after(() => controller.destroy());
    const show = (revision, harness, profile) => controller.observe('task', { model_waits: { 'wait-light':
        row({ reason: 'auth', revision, credential_harness: harness, credential_profile_id: profile, worker_slot_held: false }) } });
    const settle = () => new Promise((done) => setTimeout(done, 0));
    show(1, 'codex', 'personal');
    root.querySelector('[data-wait-login]').click();
    // The worker names another harness for the same wait while the page opens.
    show(2, 'claude', 'work');
    release();
    await settle();
    assert.deepEqual([opened, logins], [['accounts/codex'], [['codex', 'personal']]],
        'the card is the one the opened page holds, not an account on a page nobody opened');
    // A page that did not open starts no sign-in.
    show(3, 'claude', 'work');
    answer = false;
    root.querySelector('[data-wait-login]').click();
    release();
    await settle();
    assert.deepEqual([opened, logins], [['accounts/codex', 'accounts/claude'], [['codex', 'personal']]]);
});

test('saving Main from a wait card explains the Fast reset and Ultrafast confirmation before Apply', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    // Another tab can change Main's tier before Apply. The hint must cover both choices.
    const answers = { '/api/settings': { OUROBOROS_MODEL_PROCESSING_PREFERENCES: { main: 'fast' },
        _meta: { connections: [], role_fast_withheld: ['main'] } },
        '/api/model-catalog': { items: [], errors: [], model_sources: [] } };
    const store = { snapshot: {}, accountsKnown: true, subscribe: () => () => {} };
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }), store,
        read: async (url) => structuredClone(answers[url]) });
    t.after(() => controller.destroy());
    const main = (revision = 1, role = 'main') => controller.observe('task', { model_waits: { 'wait-main': row({ wait_id: 'wait-main', role, revision }) } });
    main();
    root.querySelector('[data-wait-change]').click();
    for (let i = 0; i < 6; i += 1) await new Promise((done) => setTimeout(done, 0));
    const scope = () => root.querySelector('[data-wait-scope]').textContent;
    assert.equal(scope(), 'This role changes until the task ends.', 'only for this task: nothing of Main\'s tier to say');
    root.querySelector('[data-wait-persist]').checked = true;
    main(2);
    assert.equal(scope(), MAIN_KEEPS_TIER);
    assert.ok(!root.querySelector('[data-model-role-processing]'), 'a wait edits the model and cannot confirm a withheld tier');
    assert.match(scope(), /Changing connections clears Main's Fast setting/);
    assert.match(scope(), /Ultrafast.*confirm it in Settings/);
    const waiting = row({ wait_id: 'wait-main', role: 'main', revision: 3 });
    const accepted = modelWaitAction('task', waiting, 'switch', { ...waiting, persist_role: true }, 'main-save');
    controller.observe('task', { model_waits: { 'wait-main': { ...waiting, pending_action: accepted,
        saved_request_id: accepted.request_id } } });
    assert.equal(scope(), '', 'the accepted request has its own status; hide prospective scope copy while it is pending');
    // Light has no warning about saving Main.
    main(4, 'light');
    assert.doesNotMatch(scope(), /tier|Fast|Ultrafast/);
});

test('the wait picker retries a Settings document flagged unreadable rather than mounting from defaults', async (t) => {
    // The model editor queries within its nested groups and rows; use the Settings DOM fixture that keeps that markup.
    const { document } = setupSettingsDom(t);
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.append(timelineEl);
    document.body.append(root);
    let reads = 0;
    const store = { snapshot: {}, accountsKnown: true, subscribe: () => () => {} };
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }), store,
        read: async (url, init, options) => {
            if (url !== '/api/settings') return { items: [], errors: [], model_sources: [] };
            assert.equal(init.cache, 'no-store');
            assert.equal(init.signal.aborted, false);
            assert.equal(options.requireBody, true);
            if (++reads === 1) return { _meta: { unreadable: true } };
            return { OPENAI_API_KEY: 'fixture', _meta: { connections: [] } };
        } });
    t.after(() => controller.destroy());
    const waiting = row({ model: 'openai::wait-model', source: '', credential_harness: '', credential_profile_id: '' });
    controller.observe('task', { model_waits: { [waiting.wait_id]: waiting } });
    const notice = () => root.querySelector('[data-wait-notice]').textContent;
    const model = () => root.querySelector('[data-wait-picker]').querySelector('[data-model-role-model]');
    const apply = root.querySelector('[data-wait-apply]');
    const open = async () => {
        await root.querySelector('[data-wait-change]').fire('click');
        await new Promise(setImmediate);
    };
    await open();
    assert.deepEqual([reads, apply.disabled, notice()], [1, true, 'Settings could not be read.']);
    assert.equal(model(), null);
    await open();
    assert.deepEqual([reads, apply.disabled, notice()], [2, false, '']);
    assert.ok(model(), 'a fresh readable document mounts the model editor');
    assert.equal(model().getAttribute('value'), 'wait-model');
    assert.equal(document.activeElement, model(), 'the mounted editor takes focus');
});

test('distinct wait pickers share only in-flight Settings and keep open Kimi drafts', async (t) => {
    const { document } = setupSettingsDom(t);
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.append(timelineEl);
    document.body.append(root);
    const member = { kind: 'openai-compatible', name: 'member-studio', label: 'Studio subscription', profile: 'kimi-code', api_key: 'synthetic-member' };
    const payg = { kind: 'openai-compatible', name: 'metered-studio', label: 'Studio tokens', profile: 'kimi-payg', api_key: 'synthetic-metered' };
    const settings = (...rows) => ({ OUROBOROS_CONNECTIONS: rows, _meta: { connections: rows.map(({ kind, name, label }) => ({
        id: `${kind}@${name}`, kind, name, display: `OpenAI-compatible endpoint · ${label}`, configured: true, enabled: true,
    })) } });
    let reads = 0, reply;
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
        store: { snapshot: {}, accountsKnown: true, subscribe: () => () => {} },
        read: async (url) => {
            if (url !== '/api/settings') return { items: [], errors: [], model_sources: [] };
            reads++;
            return new Promise((resolve) => { reply = resolve; });
        } });
    t.after(() => { controller.destroy(); adoptConnectionLabels([]); });
    const waiting = { model: 'openai-compatible@member-studio::k3.1-pro', connection_profile: 'kimi-code',
        refusal_code: 'subscription_window_exhausted', availability_observation: 'unavailable', credential_profile_id: '' };
    const open = async (id) => {
        controller.observe('task', { model_waits: { [id]: row({ ...waiting, wait_id: id }) } });
        const view = controller.shownAt('task', id);
        await view.querySelector('[data-wait-change]').fire('click');
        return view;
    };
    const choices = (view) => view.querySelector('[data-model-role-source]').querySelectorAll('option')
        .filter(option => option.getAttribute('value').startsWith('api:openai-compatible@'))
        .map(option => [option.getAttribute('value'), option.textContent, option.disabled]);
    const membership = ['api:openai-compatible@member-studio', 'Kimi Membership · Studio subscription', false];
    const first = await open('first'), overlapping = await open('overlapping');
    assert.equal(reads, 1, 'concurrent openings join one pending Settings read');
    reply(settings(member));
    await settlePost();
    assert.deepEqual(choices(first), [membership]);
    assert.deepEqual(choices(overlapping), [membership]);
    const model = (view) => view.querySelector('[data-model-role-model]');
    const draft = model(first);
    draft.value = 'unsaved-model';

    const later = await open('later');
    assert.equal(reads, 2, 'an independent opening after settlement reads again');
    reply(settings(member, payg));
    await settlePost();
    assert.deepEqual(choices(later), [membership, ['api:openai-compatible@metered-studio', 'Kimi Pay as you go · Studio tokens', false]]);
    await first.querySelector('[data-wait-change]').fire('click');
    assert.equal(reads, 2, 'reopening the same editor does not read again');
    assert.equal(model(first), draft);
    assert.equal(draft.value, 'unsaved-model');
    assert.doesNotMatch(JSON.stringify(pickerDocument(settings(member, payg), waiting)), /api_key|synthetic-/);
});

test('a collapsed key refusal names the payment plan only from the wait row', (t) => {
    const { document } = setupSettingsDom(t);
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.append(timelineEl);
    document.body.append(root);
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }) });
    t.after(() => { controller.destroy(); adoptConnectionLabels([]); });
    const connection = 'openai-compatible@studio';
    adoptConnectionLabels([{ id: connection, name: 'studio', label: 'Studio key' }]);
    for (const [patch, label] of [
        [{ reason: 'connection_unavailable', connection_profile: 'kimi-code' }, 'Studio key · membership key'],
        [{ reason: 'auth', refusal_code: 'api_key_auth', connection_profile: 'kimi-code' }, 'Studio key · membership key'],
        [{ reason: 'unavailable', refusal_code: 'api_key_billing', connection_profile: 'kimi-payg' }, 'Studio key · pay as you go'],
        [{ reason: 'unavailable', refusal_code: 'api_key_billing' }, 'Studio key'],
    ]) {
        const waiting = row({ ...patch, connection, model: `${connection}::kimi-test`,
            availability_observation: 'unavailable', credential_profile_id: '' });
        controller.forget('task');
        controller.observe('task', { model_waits: { [waiting.wait_id]: waiting } });
        assert.equal(root.querySelector('[data-wait-picker]').hidden, true);
        assert.equal(root.querySelector('[data-wait-model]').textContent, `kimi-test · ${label}`);
    }
});

test('a wait on a refused key says the provider\'s own sentence whole, its link live, and a wait without one says nothing', (t) => {
    const { document } = setupSettingsDom(t);
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.append(timelineEl);
    document.body.append(root);
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }) });
    t.after(() => controller.destroy());
    const said = 'This request requires more credits <b>now</b>. To increase, visit https://openrouter.ai/settings/credits and upgrade.';
    const show = (patch) => controller.observe('task', { model_waits: { 'wait-1': row({ wait_id: 'wait-1', reason: 'unavailable',
        refusal_code: 'api_key_billing', availability_observation: 'unavailable', ...patch }) } });
    show({ refusal_words: said });
    const words = root.querySelector('[data-wait-words]');
    assert.equal(words.hidden, false);
    assert.deepEqual([...words.querySelectorAll('a')].map((a) => a.getAttribute('href')), ['https://openrouter.ai/settings/credits']);
    assert.equal(words.querySelector('b'), null, 'the sentence is text, whatever marks it carries');
    show({ revision: 2 });
    assert.deepEqual([words.hidden, words.textContent], [true, '']);
});

test('live wait -> terminal refusal -> retry live wait transitions cleanly and deep-links key path', (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    const opened = [];
    const record = { root, timelineEl, finished: false };
    const controller = createModelWaitController({
        getRecord: () => record,
        openSettings: (path) => { opened.push(path); },
    });
    t.after(() => controller.destroy());

    // 1. Live wait on attempt 1 deep-links row.connection when Settings is clicked.
    controller.observe('task', {
        model_waits: { 'wait-1': row({ wait_id: 'wait-1', task_attempt: 1, connection: 'openrouter@or-anth' }) },
    });
    root.querySelector('[data-wait-settings]').click();
    assert.equal(opened.at(-1), 'accounts/key/openrouter/or-anth');

    // The row's own provider fact survives deletion from Settings.
    controller.observe('task', {
        model_waits: { 'wait-1': row({ wait_id: 'wait-1', task_attempt: 1, revision: 2,
            model: 'openai-compatible@member::k3.1-pro', connection: 'openai-compatible@member',
            connection_profile: 'kimi-code', reason: 'connection_unavailable', availability_observation: 'unavailable' }) },
    });
    assert.match(root.querySelector('[data-wait-reset]').textContent, /This membership key is turned off or removed/);

    // 2. Task terminates on attempt 1 with connection_refusal -> mounts dedicated terminal host with Open Accounts and keys.
    record.finished = true;
    controller.observe('task', {
        type: 'task_done',
        task_attempt: 1,
        status: 'failed',
        reason_code: 'provider_unavailable',
        completion_notice: {
            connection_refusal: {
                connection_id: 'openrouter@or-anth',
                connection_display: 'OpenRouter · Claude credits',
                status_code: 404,
                words: 'No endpoints available',
                org_fixed: false,
            },
        },
    });
    const refusalHost = root.querySelector('[data-terminal-connection-refusal="1"]');
    assert.ok(refusalHost, 'terminal refusal host must replace live wait host');
    refusalHost.querySelector('[data-terminal-refusal-settings]').click();
    assert.equal(opened.at(-1), 'accounts/key/openrouter/or-anth');

    // 3. Retry (attempt 2) enters a fresh live wait cleanly without throwing on missing [data-wait-rows].
    record.finished = false;
    controller.observe('task', {
        model_waits: { 'wait-2': row({ wait_id: 'wait-2', task_attempt: 2, revision: 1 }) },
    });
    assert.equal(root.querySelector('[data-terminal-connection-refusal="1"]'), null);
    assert.ok(root.querySelector('[data-wait-rows] [data-wait-id="wait-2"]'));
});

test('a card that did not send an accepted request repeats it exactly; one that saw it accepted waits for its task', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    // The host keeps the claim and checks its own saved recipient; the card sends neither a recipient nor a new id.
    const accepted = { request_id: 'accepted', revision: 1, action: 'switch', model: 'openai::owner-model',
        credential_profile_id: '', use_local: false, persist_role: true, recipient: { engine: 'judged by the host' } };
    const owed = row({ pending_action: accepted });
    const sent = [];
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
        send: async (body) => {
            sent.push(body);
            if (sent.length === 1) throw Object.assign(new Error('Reply unconfirmed'), { body: { wait: {} } });
            return { ok: true, duplicate: true, saved: true, wait: owed };
        } });
    t.after(() => controller.destroy());
    controller.observe('task', { model_waits: { [owed.wait_id]: owed } });  // a reload: this card sent nothing
    const engaged = () => controller.engagedAt('task', owed.wait_id);
    assert.equal(engaged(), false, 'a claim from elsewhere alone does not keep an editor on a portal');
    const repeat = root.querySelector('[data-wait-repeat]');
    assert.deepEqual([repeat.hidden, repeat.disabled, root.querySelector('[data-wait-retry]').disabled], [false, false, true]);
    assert.equal(root.querySelector('[data-wait-auto]').disabled, true);
    assert.equal(root.querySelector('[data-wait-change]').disabled, true);
    assert.equal(root.querySelector('[data-wait-settings]').disabled, false);
    root.querySelector('[data-wait-retry]').click();  // no second decision while one is owed
    repeat.click();
    assert.equal(engaged(), true, 'a replay in flight keeps the same editor even without a draft or focus');
    for (let i = 0; i < 4; i += 1) await new Promise((done) => setTimeout(done, 0));
    const exact = { ...accepted, decision_id: `model_wait:task:${owed.wait_id}` };
    delete exact.recipient;
    assert.deepEqual(sent, [exact]);
    assert.deepEqual(pendingRequest('task', owed), exact);
    assert.equal(repeat.hidden, false, 'an empty refusal row is not evidence that the request was withdrawn');
    repeat.click();
    for (let i = 0; i < 4; i += 1) await new Promise((done) => setTimeout(done, 0));
    assert.deepEqual(sent, [exact, exact]);
    assert.equal(repeat.hidden, true, 'this card has now seen the request accepted');
    assert.equal(engaged(), true, 'the replay receipt keeps this editor until the accepted request is applied');
    assert.match(root.querySelector('[data-wait-notice]').textContent, /^Settings saved\. Request accepted;/);
});

test('a failed auto-continue POST is retired by its canonical row in either HTTP and WS order', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    for (const wsFirst of [false, true]) {
        const root = document.createElement('div');
        const timelineEl = document.createElement('div');
        root.append(timelineEl);
        env.mount.append(root);
        let reject, body;
        const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
            send: (sent) => { body = sent; return new Promise((_, refuse) => { reject = refuse; }); } });
        t.after(() => controller.destroy());
        const show = (patch) => controller.observe('task', { type: 'task_model_wait', ...row(patch) });
        show();
        const get = (part) => root.querySelector(`[data-wait-${part}]`);
        get('auto').checked = false;
        get('auto').listeners.get('change')[0]({ target: get('auto') });
        assert.equal(body.action, 'auto_continue');
        const failure = { revision: 1, pending_action: { request_id: body.request_id, revision: 1,
            action: body.action, auto_continue: body.auto_continue } };
        const applied = { revision: 2, applied_request_id: body.request_id, auto_continue: body.auto_continue };
        if (wsFirst) {
            show(applied);
            assert.equal(get('notice').textContent, '', 'an application can settle the view before the POST replies');
            assert.equal(get('retry').disabled, false);
        }
        reject(Object.assign(new Error('mailbox_write_failed'), { body: {
            reason_code: 'mailbox_write_failed', saved: false, applied: false, wait: row(failure),
        } }));
        await new Promise((done) => setTimeout(done, 0));
        if (!wsFirst) {
            assert.equal(get('repeat').hidden, false);
            assert.match(get('notice').textContent, /waiting for the task to apply it.*Delivery.*not be confirmed/);
            assert.doesNotMatch(get('notice').textContent, /Settings/, 'auto-continue never asks for a Settings save');
            show(applied);
        }
        show(failure); // a delayed same-request snapshot cannot bring the failure back
        assert.equal(get('notice').textContent, '');
        assert.equal(get('auto').checked, body.auto_continue);
        assert.equal(get('retry').disabled, false);
        assert.equal(get('repeat').hidden, true);
        show({ ...applied, pending_action: { request_id: 'new-choice', revision: 2, action: 'retry' } });
        assert.match(get('notice').textContent, /^Request accepted/);
        assert.equal(get('repeat').hidden, false, 'only the genuinely current request can be repeated');
        assert.equal(get('retry').disabled, true);
    }
});

const settlePost = () => new Promise(setImmediate);

function savingWait(t, patch = {}, confirm) {
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    document.body.append(root);
    const record = { root, timelineEl, finished: false };
    const request = { request_id: 'this-save', revision: 1, action: 'switch', model: 'openai::replacement',
        credential_profile_id: '', use_local: false, persist_role: true };
    const waiting = row({ pending_action: request, ...patch });
    const sent = [], notices = [];
    let resolve, reject;
    const controller = createModelWaitController({ getRecord: () => record,
        send: (body) => { sent.push(body); return new Promise((yes, no) => { resolve = yes; reject = no; }); },
        notify: (...args) => notices.push(args), ...(confirm ? { confirm } : {}),
    });
    t.after(() => controller.destroy());
    const show = (next) => controller.observe('task', { type: 'task_model_wait', ...next });
    show(waiting);
    const get = (part) => root.querySelector(`[data-wait-${part}]`);
    get('repeat').click();
    assert.deepEqual(sent, [{ ...request, decision_id: 'model_wait:task:wait-light' }]);
    return { controller, record, request, waiting, get, show, sent, notices,
        resolve: (value) => resolve(value), reject: (error) => reject(error) };
}

function installWaitDom(t) {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
}

async function losingPersistentSwitch(t, { role = 'light', persistWinner = true, winnerRevision = 1, confirm } = {}) {
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    document.body.append(root);
    const notices = [], sent = [], replies = [];
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
        store: { snapshot: {}, accountsKnown: true, subscribe: () => () => {} },
        read: async () => ({ OPENAI_API_KEY: 'fixture', _meta: { connections: [] }, items: [], model_sources: [] }),
        send: (body) => { sent.push(body); return new Promise((resolve, reject) => replies.push({ resolve, reject })); },
        notify: (...args) => notices.push(args), ...(confirm ? { confirm } : {}) });
    t.after(() => controller.destroy());
    const scope = role === 'reviewer:main' ? { model_wait_owner_id: 'review-owner',
        review_operation: { owner_id: 'review-owner', retry_key: 'wave', slot_id: 'main' } } : {};
    const show = (patch) => controller.observe('task', { type: 'task_model_wait', ...row({ role, ...scope, ...patch }) });
    const get = (part) => root.querySelector(`[data-wait-${part}]`);
    show({ model: 'openai::loser', source: '', credential_profile_id: '' });
    get('change').click();
    await settlePost();
    get('persist').checked = true;
    get('apply').click();
    assert.equal(sent.length, 1);
    assert.equal(sent[0].persist_role, true);
    const winner = { request_id: 'winner', revision: winnerRevision, action: 'switch', model: 'openai::winner',
        credential_profile_id: '', use_local: false, persist_role: persistWinner };
    const acceptance = row({ role, ...scope, revision: winnerRevision, pending_action: winner,
        ...(persistWinner ? { saved_request_id: winner.request_id } : {}) });
    const conflict = (saved) => replies.at(-1).reject(Object.assign(new Error('model_wait_action_pending'), { status: 409, body: {
        reason_code: 'model_wait_action_pending', saved, applied: false, wait: acceptance,
    } }));
    return { controller, notices, sent, get, show, winner, acceptance, conflict, replies,
        resolve: (value) => replies.at(-1).resolve(value), reject: (error) => replies.at(-1).reject(error) };
}

function assertEarlierSave(notice) {
    assert.match(notice, /your choice was not accepted/i);
    assert.match(notice, /earlier accepted request: settings saved/i);
    assert.match(notice, /waiting for the task to apply/i);
}

test('a losing persistent switch adopts the winning save without a false toast when it applies', async (t) => {
    installWaitDom(t);
    const { notices, sent, get, show, winner, conflict } = await losingPersistentSwitch(t);
    show({ pending_action: winner, saved_request_id: winner.request_id });
    assert.match(get('notice').textContent, /^Sending your choice… Earlier accepted request: Settings saved\./);
    conflict(false);
    await settlePost();
    const notice = get('notice').textContent;
    show({ revision: 2, state: 'resolved', applied_request_id: winner.request_id, saved_request_id: winner.request_id });
    assert.deepEqual(notices, [], 'the winner applies on its own; the losing save is not a terminal Settings warning');
    assertEarlierSave(notice);
    assert.equal(sent.length, 1);
});

for (const stateFirst of [false, true]) {
    test(`a cross-revision 409 separates the losing choice and retries only its winner (${stateFirst ? 'snapshot' : '409'} first)`, async (t) => {
        installWaitDom(t);
        const { notices, sent, get, show, winner, acceptance, conflict, resolve } =
            await losingPersistentSwitch(t, { winnerRevision: 2 });
        const note = () => get('notice').textContent;
        const [own] = sent;
        assert.equal(own.revision, 1);
        if (stateFirst) {
            show(acceptance);
            assert.doesNotMatch(note(), /Your choice was not accepted/);
        }
        conflict(false);
        await settlePost();
        assert.match(note(), /^Your choice was not accepted\. Earlier accepted request: Settings saved\./);
        if (!stateFirst) show(acceptance);
        // A refresh can advance the row while retaining this exact pending command.
        show({ ...acceptance, revision: 3 });
        assertEarlierSave(note());
        assert.match(note(), /Retry resends the earlier request/);
        get('repeat').click();
        assert.deepEqual(sent, [own, { ...winner, decision_id: 'model_wait:task:wait-light' }]);
        assertEarlierSave(note());
        assert.match(note(), /Retrying the earlier request/);

        show({ revision: 4, state: 'resolved', applied_request_id: winner.request_id, saved_request_id: winner.request_id });
        resolve({ ok: true, duplicate: true, saved: true, wait: acceptance });
        await settlePost();
        assert.equal(get('notice'), null, 'the late replay does not reopen the wait');
        assert.deepEqual(notices, []);
        assert.equal(sent.length, 2);
    });
}

test('a late cross-revision 409 cannot attach the losing choice to a new claim after the winner retires', async (t) => {
    installWaitDom(t);
    const { sent, get, show, winner, conflict } = await losingPersistentSwitch(t, { winnerRevision: 2, persistWinner: false });
    const fresh = row({ revision: 3, pending_action: { ...winner, request_id: 'fresh-choice', revision: 3 } });
    // The new claim arrived after the winner was retired, before its old 409 reached this tab.
    show(fresh);
    conflict(false);
    await settlePost();
    assert.equal(get('notice').textContent, 'Request accepted; waiting for the task to apply it.');
    assert.equal(sent.length, 1, 'a stale response never sends a retry');
    const repeat = get('repeat');
    assert.deepEqual([repeat.hidden, repeat.disabled], [false, false]);
    repeat.click();
    assert.deepEqual(sent, [sent[0], { ...fresh.pending_action, decision_id: 'model_wait:task:wait-light' }]);
});

test('Retry request in a losing switch resends the earlier accepted choice, not the rejected draft', async (t) => {
    installWaitDom(t);
    const { sent, get, show, winner, conflict, reject, resolve } = await losingPersistentSwitch(t);
    conflict(false);
    await settlePost();
    const repeat = get('repeat');
    const note = () => get('notice').textContent;
    const exact = { ...winner, decision_id: 'model_wait:task:wait-light' };
    const waiting = row({ pending_action: winner, saved_request_id: winner.request_id });
    assert.deepEqual([repeat.hidden, repeat.disabled], [false, false]);
    assertEarlierSave(note());
    assert.match(note(), /retry resends the earlier request/i);
    repeat.click();
    assert.notEqual(sent[0].model, winner.model);
    assert.notEqual(sent[0].request_id, winner.request_id);
    assert.deepEqual(sent.slice(1), [exact]);
    assertEarlierSave(note());
    assert.match(note(), /retrying the earlier request/i);

    reject(Object.assign(new Error('Mailbox write failed'), { status: 503, body: {
        reason_code: 'mailbox_write_failed', saved: true, applied: false, wait: waiting,
    } }));
    await settlePost();
    assertEarlierSave(note());
    assert.match(note(), /delivery .* could not be confirmed/i);
    assert.match(note(), /retry resends the earlier request/i);
    assert.deepEqual([repeat.hidden, repeat.disabled], [false, false]);
    repeat.click();
    assert.deepEqual(sent.slice(1), [exact, exact]);
    assertEarlierSave(note());
    assert.doesNotMatch(note(), /delivery .* could not be confirmed/i);
    resolve({ ok: true, duplicate: true, saved: true, wait: waiting });
    await settlePost();
    assertEarlierSave(note());
    assert.doesNotMatch(note(), /retry|could not be confirmed/i);
    assert.equal(repeat.hidden, true);

    show({ revision: 2, applied_request_id: winner.request_id, saved_request_id: winner.request_id });
    assert.equal(note(), '');
    show({ revision: 2, pending_action: { request_id: 'next-choice', revision: 2, action: 'retry' } });
    assert.match(note(), /^Request accepted/);
    assert.equal(sent.length, 3, 'neither a pending duplicate nor an applied request sends again on its own');
});

for (const stateFirst of [true, false]) {
    test(`a competing save identifies the exact retry without claiming a refusal (${stateFirst ? 'state' : 'lost reply'} first)`, async (t) => {
        installWaitDom(t);
        const { controller, notices, sent, get, winner, reject, resolve } = await losingPersistentSwitch(t);
        const waiting = row({ pending_action: winner, saved_request_id: winner.request_id });
        const state = () => controller.observe('task', { model_waits: { [waiting.wait_id]: waiting } });
        const repeat = get('repeat');
        const note = () => get('notice').textContent;
        if (stateFirst) {
            state();
            assert.match(note(), /^Sending your choice… Earlier accepted request: Settings saved\./);
            assert.match(note(), /Retry resends the earlier request\./);
            assert.doesNotMatch(note(), /not accepted|were not saved/);
            assert.deepEqual([repeat.hidden, repeat.disabled], [false, true]);
        }
        reject(new Error('HTTP reply lost'));
        await settlePost();
        if (!stateFirst) state();
        assert.match(note(), /^Your choice is unconfirmed\. Earlier accepted request: Settings saved\./);
        assert.match(note(), /Retry resends the earlier request\./);
        assert.deepEqual([repeat.hidden, repeat.disabled], [false, false]);
        assert.equal(sent.length, 1, 'learning the other claim never sends a request');
        const [own] = sent;
        assert.notEqual(own.request_id, winner.request_id);
        repeat.click();
        assert.deepEqual(sent, [own, { ...winner, decision_id: 'model_wait:task:wait-light' }]);
        assert.match(note(), /^Your choice is unconfirmed\. Earlier accepted request: Settings saved\./);
        assert.match(note(), /Retrying the earlier request…/);
        resolve({ ok: true, duplicate: true, saved: true, wait: waiting });
        await settlePost();
        assert.match(note(), /^Your choice is unconfirmed\. Earlier accepted request: Settings saved\./);
        assert.doesNotMatch(note(), /Retry|not accepted|were not saved/);
        assert.equal(repeat.hidden, true);
        assert.deepEqual(notices, []);
    });
}

test('a later claim after retirement is independent of the old press, including after its lost reply', async (t) => {
    installWaitDom(t);
    const { sent, get, show, winner, reject } = await losingPersistentSwitch(t);
    show({ pending_action: winner, saved_request_id: winner.request_id });
    assert.match(get('notice').textContent, /Earlier accepted request/);
    // The tab can next see the fresh claim without ever seeing a row with no pending action.
    show({ revision: 2, pending_action: { request_id: 'fresh-choice', revision: 2, action: 'retry' } });
    assert.equal(get('notice').textContent, 'Request accepted; waiting for the task to apply it.');
    reject(new Error('HTTP reply lost'));
    await settlePost();
    assert.equal(get('notice').textContent, 'Request accepted; waiting for the task to apply it.');
    assert.deepEqual([get('repeat').hidden, get('repeat').disabled], [false, false]);
    assert.equal(sent.length, 1);
});

for (const [role, persistWinner, stateFirst] of [
    ['main', false, true], ['main', true, false], ['reviewer:main', false, false], ['reviewer:main', true, true],
]) {
    test(`${role}: exact replay of a ${persistWinner ? 'saved' : 'temporary'} rival keeps the choice's ending (${stateFirst ? 'state' : 'reply'} first)`, async (t) => {
        installWaitDom(t);
        for (const [evidence, words] of [
            ['lost reply', 'no Settings save confirmation was received.'],
            ['unconfirmed', 'whether it was saved in Settings is unconfirmed.'], ['lost claim', null],
        ]) {
            for (const replay of [false, true]) {
                const { controller, notices, sent, get, show, winner, acceptance, conflict, reject, resolve } =
                    await losingPersistentSwitch(t, { role, persistWinner });
                if (stateFirst) show(acceptance);
                if (evidence === 'lost reply') reject(new Error('HTTP reply lost'));
                else conflict(evidence === 'unconfirmed' ? null : false);
                await settlePost();
                if (!stateFirst) show(acceptance);
                assert.match(get('notice').textContent, evidence === 'lost reply'
                    ? /^Your choice is unconfirmed\./ : /^Your choice was not accepted\./);
                assert.equal(get('notice').textContent.includes('Earlier accepted request: Settings saved.'), persistWinner);
                assert.deepEqual(notices, []);

                const own = sent[0];
                if (replay) {
                    assert.deepEqual([get('repeat').hidden, get('repeat').disabled], [false, false]);
                    get('repeat').click();
                    assert.deepEqual(sent, [own, pendingRequest('task', acceptance)]);
                    assert.match(get('notice').textContent, /Retrying the earlier request/);
                }
                const settleReplay = () => resolve({ ok: true, duplicate: true, applied: false, saved: persistWinner, wait: acceptance });
                if (replay && !stateFirst) {
                    settleReplay();
                    await settlePost();
                    assert.equal(get('repeat').hidden, true);
                }
                if (role === 'reviewer:main') {
                    controller.finish('task');
                    assert.ok(get('repeat'), 'the exact review wait survives its author');
                    assert.deepEqual(notices, []);
                }
                show({ revision: 2, state: 'resolved', applied_request_id: winner.request_id, saved_request_id: acceptance.saved_request_id });
                const expected = words ? [[`${modelWaitRoleLabel(role)}: model wait ended; ${words}`, 'warn']] : [];
                assert.deepEqual(notices, expected, `${evidence}; replay=${replay}, even while its POST is outstanding`);
                if (replay && stateFirst) { settleReplay(); await settlePost(); }
                show({ ...acceptance, revision: 3 });
                assert.equal(get('repeat'), null, 'no late reply or snapshot reopens an ended wait');
                assert.deepEqual(notices, expected, 'one notification for the choice');
                assert.equal(sent.length, replay ? 2 : 1);
            }
        }
    });
}

for (const stateFirst of [false, true]) {
    test(`a rival's acceptance and replay keep the specific 400 or 403 refusal (${stateFirst ? 'state' : 'reply'} first)`, async (t) => {
        installWaitDom(t);
        for (const [status, reason, message, saved] of [
            [400, 'main_binding_invalid', 'Confirm Ultrafast for this model and account in Settings → Models, or choose Standard or Default for Main first. To switch only this task, uncheck ‘Also save this role in Settings’.', false],
            [403, 'managed_by_deployment', 'Your organization sets this model.', null],
        ]) {
            const { notices, sent, get, show, winner, reject, resolve } =
                await losingPersistentSwitch(t, { role: 'main', persistWinner: false });
            // When Switch is locked by policy, another tab can still send Try again.
            const action = status === 403 ? { request_id: winner.request_id, revision: 1, action: 'retry' } : winner;
            const old = row({ role: 'main', managed: status === 403 });
            const accepted = { ...old, pending_action: action };
            if (stateFirst) show(accepted);
            reject(Object.assign(new Error(message), { status, body: { reason_code: reason, saved, applied: false, wait: old } }));
            await settlePost();
            if (!stateFirst) show(accepted);
            const check = () => {
                const text = get('notice').textContent;
                assert.ok(text.startsWith(`Your choice was not accepted. ${saved === null ? 'Its Settings save is unconfirmed. ' : ''}${message} Earlier accepted request:`), text);
                assert.doesNotMatch(text, /Your choice is unconfirmed|Settings saved\./);
            };
            check();
            get('repeat').click();
            assert.deepEqual(sent, [sent[0], pendingRequest('task', accepted)]);
            check();
            resolve({ ok: true, duplicate: true, saved: false, wait: accepted });
            await settlePost();
            check();
            show({ ...old, revision: 2, state: 'resolved', applied_request_id: action.request_id });
            assert.deepEqual(notices, [[saved === false ? 'Main: model wait ended; it was not saved in Settings.'
                : 'Main: model wait ended; whether it was saved in Settings is unconfirmed.', 'warn']]);
        }
    });
}

test('declining a fresh confirmation is not a competing choice and cannot warn at the end', async (t) => {
    installWaitDom(t);
    let decline;
    const { get, notices, sent, show, winner, acceptance, reject, resolve } = await losingPersistentSwitch(t, {
        role: 'main', persistWinner: false, confirm: () => new Promise((done) => { decline = () => done(false); }),
    });
    reject(Object.assign(new Error('Confirm the recipient.'), { status: 409, body: {
        reason_code: 'remote_recipient_unconfirmed', recipients: { fingerprint: 'fixture' },
    } }));
    await settlePost();
    show(acceptance);
    decline();
    await settlePost();
    assert.equal(get('notice').textContent, 'Request accepted; waiting for the task to apply it.');
    assert.equal(sent.length, 1, 'the cancelled preview makes no confirmed POST');
    get('repeat').click();
    assert.deepEqual(sent, [sent[0], pendingRequest('task', acceptance)]);
    resolve({ ok: true, duplicate: true, saved: false, wait: acceptance });
    await settlePost();
    show({ revision: 2, state: 'resolved', applied_request_id: winner.request_id });
    assert.deepEqual(notices, []);
});

test('an independent replay error cannot replace a late proof that the original choice was saved', async (t) => {
    installWaitDom(t);
    for (const choiceFirst of [true, false]) {
        const { get, notices, sent, show, winner, acceptance, replies } =
            await losingPersistentSwitch(t, { role: 'main', persistWinner: false });
        // The worker can publish a higher revision while keeping the claim, e.g. after discovering the harness.
        const published = { ...acceptance, revision: 2, credential_harness: 'fixture' };
        show(published);
        get('repeat').click();
        assert.deepEqual(sent, [sent[0], pendingRequest('task', published)]);
        const choice = () => replies[0].reject(Object.assign(new Error('Receipt write failed'), { status: 503, body: {
            reason_code: 'model_wait_decision_failed', saved: true, applied: false, wait: row({ role: 'main' }),
        } }));
        const replay = () => replies[1].reject(Object.assign(new Error('Mailbox write failed'), { status: 503, body: {
            reason_code: 'mailbox_write_failed', saved: false, applied: false, wait: published,
        } }));
        (choiceFirst ? choice : replay)();
        await settlePost();
        (choiceFirst ? replay : choice)();
        await settlePost();
        assert.match(get('notice').textContent, /^Your choice was saved in Settings\. Earlier accepted request: Waiting for the task/);
        assert.match(get('notice').textContent, /Delivery to the task could not be confirmed/);
        assert.doesNotMatch(get('notice').textContent, /Earlier accepted request: Settings saved/);
        assert.deepEqual([get('repeat').hidden, get('repeat').disabled], [false, false]);
        show({ revision: 3, state: 'resolved', applied_request_id: winner.request_id });
        assert.deepEqual(notices, [], 'the reply confirms the choice was saved, not that it was applied');
    }
});

for (const [first, saved] of [['conflict reply', false], ['task_done', false], ['task_done', null]]) {
    test(`a lost reply stays distinct from a winning save (${first} first, loser saved=${saved})`, async (t) => {
        installWaitDom(t);
        const { controller, notices, sent, get, winner, conflict, reject } = await losingPersistentSwitch(t);
        reject(new Error('HTTP reply lost'));
        await settlePost();
        assert.match(get('notice').textContent, /^No Settings save confirmation/);
        assert.equal(get('repeat').hidden, false);
        get('repeat').click();
        assert.deepEqual(sent, [sent[0], sent[0]]);

        const last = row({ revision: 2, state: 'resolved', applied_request_id: winner.request_id,
            saved_request_id: winner.request_id });
        const end = () => controller.observe('task', { type: 'task_done', status: 'completed', task_attempt: 1,
            model_waits: { [last.wait_id]: last } });
        if (first === 'task_done') {
            end();
            assert.equal(get('repeat'), null);
            assert.deepEqual(notices, [], 'the exact retry is still returning its own evidence');
        }
        conflict(saved);
        await settlePost();
        if (first === 'conflict reply') {
            assertEarlierSave(get('notice').textContent);
            end();
        }
        assert.equal(get('repeat'), null, 'the late conflict cannot bring the wait back');
        assert.deepEqual(notices, saved === false ? [] : [
            ['Light: model wait ended; whether it was saved in Settings is unconfirmed.', 'warn'],
        ]);
        assert.equal(sent.length, 2);
    });
}

test('an unconfirmed save offers no exact repeat unless a matching save receipt makes delivery recoverable', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const { waiting, request, get, show, sent, reject, resolve } = savingWait(t);
    reject(Object.assign(new Error('Check Models in Settings, or stop the task.'), { body: {
        reason_code: 'model_wait_settings_unconfirmed', saved: null, wait: waiting,
    } }));
    await settlePost();
    assert.match(get('notice').textContent, /Settings save is unconfirmed.*Check Models in Settings/);
    assert.equal(get('repeat').hidden, true);
    get('repeat').click();
    assert.equal(sent.length, 1);
    show({ ...waiting, saved_request_id: request.request_id });
    assert.match(get('notice').textContent, /^Settings saved\. Request accepted;/);
    assert.doesNotMatch(get('notice').textContent, /unconfirmed|stop the task/);
    assert.equal(get('repeat').hidden, false);
    get('repeat').click();
    assert.deepEqual(sent, [sent[0], sent[0]]);
    resolve({ ok: true, duplicate: true, saved: true, wait: { ...waiting, saved_request_id: request.request_id } });
    await settlePost();
});

for (const first of ['POST loss', 'task finish']) {
    test(`a waiting row reports a lost Settings receipt once when ${first} arrives first`, async (t) => {
        const env = installDom();
        t.after(() => restoreDom(env.prior));
        const finishFirst = first === 'task finish';
        const { controller, waiting, get, show, sent, notices, reject } = savingWait(t, {
            saved_request_id: 'someone-else', applied_request_id: 'someone-else',
        });
        if (finishFirst) {
            controller.finish('task'); // the portal/card finish has no resolved wait snapshot
            assert.equal(get('repeat'), null);
            assert.deepEqual(notices, [], 'a live POST can still confirm the save');
        }
        reject(new Error('HTTP reply lost'));
        await settlePost();
        if (!finishFirst) {
            assert.deepEqual(notices, [], 'the live card discloses the gap inline');
            assert.match(get('notice').textContent, /No Settings save confirmation/);
            controller.finish('task');
        }
        controller.finish('task');
        show({ ...waiting, revision: 2, state: 'resolved' });
        assert.equal(get('repeat'), null);
        assert.deepEqual(notices, [['Light: model wait ended; no Settings save confirmation was received.', 'warn']]);
        assert.equal(sent.length, 1, 'neither retirement nor its late receipt replays the command');
    });

    test(`a lost retry keeps accurate Settings evidence when ${first} arrives first`, async (t) => {
        const env = installDom();
        t.after(() => restoreDom(env.prior));
        for (const saved of [false, true]) {
            const { controller, waiting, get, show, sent, notices, reject } = savingWait(t);
            reject(Object.assign(new Error('The first attempt failed.'), { body: {
                reason_code: saved ? 'mailbox_write_failed' : 'model_wait_decision_failed', saved, wait: waiting,
            } }));
            await settlePost();
            assert.match(get('notice').textContent, saved ? /^Settings saved\./ : /^Settings were not saved\./);
            get('repeat').click();
            const retryNotice = get('notice').textContent;
            assert.deepEqual(sent, [sent[0], sent[0]]);

            if (first === 'task finish') {
                controller.finish('task'); // no final wait snapshot came with task_done
                assert.deepEqual(notices, [], 'wait for the new POST to settle');
            }
            reject(new Error('The retry reply was lost.'));
            await settlePost();
            const liveNotice = get('notice')?.textContent;
            if (first === 'POST loss') {
                assert.deepEqual(notices, []);
                controller.finish('task');
            }
            show({ ...waiting, revision: 2, state: 'resolved' });
            show({ ...waiting, revision: 3 });
            assert.equal(get('repeat'), null, 'late snapshots reopen no recovery control');
            assert.deepEqual(notices, saved ? [] : [
                ['Light: model wait ended; no Settings save confirmation was received.', 'warn'],
            ]);
            assert.doesNotMatch(retryNotice, /Settings were not saved/);
            if (first === 'POST loss') assert.match(liveNotice, saved ? /^Settings saved\./ : /^No Settings save confirmation/);
            assert.equal(sent.length, 2);
        }
    });
}

test('declining a retry preview keeps the previous Settings non-save proof', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const { controller, waiting, get, sent, notices, reject } = savingWait(t, {}, async () => false);
    reject(Object.assign(new Error('The first save was refused.'), { body: { saved: false, wait: waiting } }));
    await settlePost();
    get('repeat').click();
    reject(Object.assign(new Error('Confirm the recipient.'), { body: {
        reason_code: 'remote_recipient_unconfirmed', recipients: { fingerprint: 'fixture' },
    } }));
    await settlePost();
    assert.equal(sent.length, 2, 'the preview does not send a confirmed switch');
    assert.match(get('notice').textContent, /^Settings were not saved\./);
    controller.finish('task');
    assert.deepEqual(notices, [['Light: model wait ended; it was not saved in Settings.', 'warn']]);
});

test('a terminal wait reports its own Settings and application receipts independently', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    for (const evidence of ['canonical save', 'late save', 'applied only']) {
        const { controller, record, request, waiting, notices, reject, resolve } = savingWait(t);
        const receipt = evidence === 'canonical save' ? { saved_request_id: request.request_id }
            : evidence === 'applied only' ? { applied_request_id: request.request_id } : {};
        const lastWait = { ...waiting, revision: 2, ...receipt };
        record.finished = true;
        controller.observe('task', { type: 'task_done', status: 'completed', task_attempt: 1,
            model_waits: { [waiting.wait_id]: lastWait } });
        assert.deepEqual(notices, []);
        if (evidence === 'late save') resolve({ ok: true, saved: true, wait: lastWait });
        else reject(new Error('HTTP reply lost'));
        await settlePost();
        assert.deepEqual(notices, evidence === 'applied only'
            ? [['Light: model change applied; no Settings save confirmation was received.', 'warn']] : []);
    }
});

test('rehoming or disposing a waiting card never announces an ending and a discarded POST cannot revive it', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const { controller, record, waiting, get, show, notices, sent, reject } = savingWait(t, { task_attempt: 2 });
    controller.observe('task', { type: 'task_done', status: 'completed', task_attempt: 1 });
    controller.observe('task', { type: 'task_done', status: 'completed', task_attempt: 2, outcome_final: false });
    assert.equal(controller.waiting('task'), true, 'neither an older ending nor an early result ends the current wait');
    controller.resetViews();
    record.root.dataset.portal = '1';
    controller.refresh('task');
    assert.ok(get('repeat'), 'the same card reattaches its wait on the new surface');
    controller.forget('task'); // leaving/dropping the card, not finishing the task
    show(row({ wait_id: 'replacement-wait', task_attempt: 3 }));
    reject(Object.assign(new Error('Late failure'), { body: {
        saved: false, wait: { ...waiting, revision: 2, state: 'resolved' },
    } }));
    await settlePost();
    assert.deepEqual(notices, []);
    assert.equal(sent.length, 1);
    assert.equal(controller.waiting('task'), true);
    assert.equal(record.root.querySelector('.model-wait-row').dataset.waitId, 'replacement-wait');
});

test('an exact live review keeps its wait after the author ends and warns only at its own resolution', async (t) => {
    const env = installDom();
    t.after(() => restoreDom(env.prior));
    const { controller, waiting, show, get, sent, notices, reject } = savingWait(t, {
        role: 'reviewer:proof', model_wait_owner_id: 'review-owner',
        review_operation: { owner_id: 'review-owner', retry_key: 'wave', slot_id: 'proof' },
    });
    controller.finish('task');
    reject(Object.assign(new Error('Unconfirmed save'), { body: { saved: null } }));
    await settlePost();
    assert.equal(controller.waiting('task'), true);
    assert.equal(get('repeat').hidden, false);
    assert.deepEqual(notices, []);
    show({ ...waiting, revision: 2, state: 'resolved' });
    assert.equal(get('repeat'), null);
    assert.deepEqual(notices, [['Reviewer · proof: model wait ended; whether it was saved in Settings is unconfirmed.', 'warn']]);
    assert.equal(sent.length, 1);
});

test('the existing Settings door deep-links only a proven local subscription pin', (t) => {
    const env = installDom(undefined, { windowEvents: true }), prior = currentPayload();
    t.after(() => { restoreDom(env.prior); applyPayload(prior); });
    const root = document.createElement('div');
    const timelineEl = document.createElement('div');
    root.append(timelineEl);
    (document.getElementById('content') || document.body).appendChild(root);
    const opened = [];
    const controller = createModelWaitController({ getRecord: () => ({ root, timelineEl, finished: false }),
        openSettings: (path, options) => opened.push({ path, ...options }) });
    t.after(() => controller.destroy());
    const button = () => root.querySelector('[data-wait-settings]');
    let revision = 0;
    const show = (extra = {}) => controller.observe('task', { model_waits: { 'wait-light': row({ ...extra, revision: ++revision }) } });
    show({ pinned_credential_profile_id: 'hard/pin' });
    assert.equal(root.querySelector('[data-wait-credits]'), null);
    const settings = button();
    applyPayload({ language: 'ru', entries: { Settings: { text: 'Настройки' } } });
    assert.equal(button(), settings);
    assert.equal(settings.textContent, 'Настройки');
    settings.click();
    assert.equal(opened[0].path, 'accounts/codex');
    assert.equal(opened[0].row, 'account-resources:hard%2Fpin');
    assert.equal(opened[0].current(), true);
    // An Auto refusal can still say which account was tried; that display name is not a pin.
    show({ credential_profile_id: 'soft-selection' });
    assert.equal(opened[0].current(), false);
    button().click();
    assert.equal(opened.at(-1).path, 'accounts/codex');
    assert.equal(opened.at(-1).row, '');
    for (const extra of [{ reason: 'auth', access_reason: 'auth' }, { reason: 'unavailable', access_reason: 'unavailable' },
        { reason: 'auth_quota', access_reason: 'auth_quota' }, { credential_harness: '' }, { managed: true },
        { availability_observation: 'unavailable' }, { model: 'claudexor@server::codex=gpt-test' }]) {
        show({ pinned_credential_profile_id: 'hard/pin', ...extra });
        button().click();
        assert.equal(opened.at(-1).path, 'accounts', JSON.stringify(extra));
        assert.equal(opened.at(-1).row, '');
    }
    const last = opened.at(-1);
    controller.destroy();
    assert.equal(last.current(), false);
});
