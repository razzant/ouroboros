// A work's proven repeat on Standard (docs/DESIGN.md "A work's model on its card"; web/modules/standard_retry.js): the
// face of a card says it as one short mark in its facts row, live and after the work, and says nothing of a routine
// substitution (that is the sheet's receipt and Details'). A direct reply with no card carries the fact as a note of its
// own, a Place history row as a word of its own. Each case here is one way the server's strict `true` reaches the page,
// always bound to one physical attempt: a live work's `processing`, a child's own member state, and the `model_execution`
// of a terminal frame, a late outcome (whichever ending it was ordered behind), a retained ending, a direct reply and a
// Place history row.
import assert from 'node:assert/strict';
import test, { after } from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { historyFactWords } from '../modules/place_history.js';
import { replayedTerminalRecords } from '../modules/settled_card.js';
import { createRetryNotes } from '../modules/standard_retry_notes.js';
import {
    addsOnlyRetry, attestedOutcome, bindStandardRetry, lateRetryAttempt, noteStandardRetry, retriedOnStandardWords, saysStandardRetry,
    standardRetryStands, syncStandardRetry, takeExecution,
} from '../modules/standard_retry.js';
import { applyCardWorkViews, emptyWorkState, reconcileWorkState } from '../modules/work_status.js';
import { ElementStub, PREVIEW_SCOPE, installDom, restoreDom, walkCard } from './chat_dom_fixture.js';
import { projection, room, work } from './work_fixture.js';

// The flat fixture's querySelector does not descend; the card's meta line, facts and bubbles need a real lookup.
const originalQuery = ElementStub.prototype.querySelector;
after(() => { ElementStub.prototype.querySelector = originalQuery; });
ElementStub.prototype.querySelector = function (selector) {
    const direct = originalQuery.call(this, selector);
    if (direct) return direct;
    for (const child of this.children) { const found = child.querySelector(selector); if (found) return found; }
    return null;
};

const WORDS = 'Retried on Standard';
const MARK = new RegExp(`<span class="chat-live-meta-text chat-live-meta-retried">${WORDS}</span>`);
// Details' `Retry` row says that one call of the work (a search too) ran again on Standard, apart from the last call that
// `Processing` holds. Its wording is the copy's: what is read here is that it names a call and Standard and carries no receipt.
const RETRY_ROW = /<dt>Retry<\/dt><dd>(?![^<]*\b(?:asked|sent|served)\b)[^<]*\bcall\b[^<]*\bStandard\b[^<]*<\/dd>/;
const ROUTINE = { requested: 'fast', submitted: 'standard', observed: 'standard' };
const FULL = { source: 'usable_solve_response', used_model: 'glm', used_local: false };
const SAID = { ...FULL, standard_retry: true };
const CALL = 'asked Fast · sent Standard · served Standard';
const lead = (model = 'z-ai/glm-5.3') => ({ model, use_local: false, basis: 'owner' });
const settle = () => new Promise((resolve) => setImmediate(resolve));
// A member state as a live body sends one (a work's `members.states` entry; work_fixture's work carries it).
const member = (extra = {}) => ({ activity: 'working', transition: 'none', call: '', release: 'self', live: true, confirmed: true,
    turn: [], because: [], tails: [], mark: 'moving', ...extra });

/* --- the shared rule (no DOM) --- */

test('only strict true says a repeat; once said it is one attempt\'s fact that nothing later withdraws or lends', () => {
    for (const not of [false, 'true', 1, 0, null, undefined, {}, []]) assert.equal(saysStandardRetry({ standard_retry: not }), false, String(not));
    assert.equal(saysStandardRetry({ standard_retry: true }), true);
    assert.equal(saysStandardRetry(null), false);
    assert.equal(saysStandardRetry({ requested: 'fast', submitted: 'standard', observed: 'standard', retried_as_standard: true }), false,
        'a receipt that merely reads like one, or carries another key, says no repeat');

    const record = { cardAttempt: 1 };
    assert.equal(standardRetryStands(record), false, 'nothing said yet');
    assert.equal(noteStandardRetry(record), true);
    assert.equal(noteStandardRetry(record), false, 'said again: held once');
    assert.equal(standardRetryStands(record), true);
    // The card moves to the next attempt: it inherits nothing; the older attempt's late word changes nothing.
    record.cardAttempt = 2;
    assert.equal(standardRetryStands(record), false);
    assert.equal(noteStandardRetry(record, 1), false);
    assert.equal(standardRetryStands(record), false);
    assert.equal(noteStandardRetry(record, 2), true, 'the new attempt says it itself');
    assert.equal(standardRetryStands(record), true);
    assert.equal(noteStandardRetry(record, 1), false, 'an older attempt never replaces a newer one');
    assert.equal(record.standardRetry.attempt, 2);

    // A fact said before the card knew its attempt belongs to the first one it selects.
    const early = {};
    assert.equal(noteStandardRetry(early), true);
    assert.equal(standardRetryStands(early), true);
    bindStandardRetry(early, 3);
    early.cardAttempt = 3;
    assert.equal(standardRetryStands(early), true);
    early.cardAttempt = 4;
    assert.equal(standardRetryStands(early), false, 'not the next attempt');
    assert.equal(retriedOnStandardWords(), WORDS);

    // A reply asks it of its own attempt: a card showing another attempt says nothing of that one.
    const shown = { cardAttempt: 2, standardRetry: { attempt: 2 } };
    assert.equal(standardRetryStands(shown, 2), true);
    assert.equal(standardRetryStands(shown, 1), false);
    assert.equal(standardRetryStands(shown, null), true, 'a reply that names no attempt asks of the card\'s own');

    // A fact said for attempt 0 before the card has told its attempt apart (a card just drawn from the census, before any
    // numbered start or Done) is that attempt's: it is not said for the reply of the next one.
    const fresh = {};
    assert.equal(noteStandardRetry(fresh, 0), true);
    assert.equal(fresh.cardAttempt, undefined);
    assert.equal(standardRetryStands(fresh), true, 'the card itself says it, as it always did');
    assert.equal(standardRetryStands(fresh, 0), true, 'and for the reply of attempt 0');
    assert.equal(standardRetryStands(fresh, 1), false, 'not for the reply of attempt 1, though the card shows no attempt yet');
    fresh.cardAttempt = 1;
    assert.equal(standardRetryStands(fresh), false, 'the card that shows attempt 1 does not say attempt 0\'s');
    assert.equal(standardRetryStands(fresh, 0), false);
    assert.equal(standardRetryStands(fresh, 1), false);
    // A fact that names no attempt stays with whichever reply asks, until the card learns which attempt it was.
    const unnamed = {};
    assert.equal(noteStandardRetry(unnamed), true);
    assert.equal(standardRetryStands(unnamed, 0) && standardRetryStands(unnamed, 1), true);
    assert.equal(addsOnlyRetry({ standard_retry: true }), true);
    assert.equal(addsOnlyRetry({ standard_retry: true, used_model: 'glm' }), false);
});

test('a late frame proves the repeat only of its own task and exact attempt; an unproven one is left out and the rest stays', () => {
    const frame = (type, top, outcome = {}) => ({ type, task_id: 'z', ...(top === undefined ? {} : { task_attempt: top }),
        current_outcome: { task_id: 'z', task_attempt: 0, status: 'completed', model_execution: { ...FULL, standard_retry: true }, ...outcome } });
    assert.equal(lateRetryAttempt(frame('task_outcome_updated', 0)), 0);
    assert.equal(lateRetryAttempt(frame('review_late_result', 0)), 0);
    assert.equal(lateRetryAttempt(frame('review_late_result', undefined)), 0, 'the legacy envelope numbers its outcome alone');
    for (const [wrong, why] of [
        [frame('task_outcome_updated', undefined), 'this frame numbers itself'],
        [frame('task_outcome_updated', 1), 'two attempts named'],
        [frame('review_late_result', 1), 'two attempts named'],
        [frame('review_late_result', 0, { task_id: 'other' }), 'another task\'s outcome'],
        [frame('review_late_result', 0, { task_id: undefined }), 'no task on the outcome'],
        [frame('review_late_result', 0, { task_attempt: undefined, outcome_attempt: 0 }), 'no physical ordinal on the outcome'],
    ]) {
        assert.equal(lateRetryAttempt(wrong), null, why);
        assert.deepEqual(attestedOutcome(wrong).model_execution, FULL, `${why}: the receipt stays, the repeat does not`);
    }
    assert.equal(attestedOutcome(frame('review_late_result', 1, { model_execution: { standard_retry: true } })).model_execution, undefined,
        'a body that only said the unproven repeat names no receipt');
    const proven = frame('task_outcome_updated', 0);
    assert.equal(attestedOutcome(proven), proven.current_outcome);
});

test('one applier takes a model_execution: a sparse repeat adds the mark alone, a full carrier is its attempt\'s own, a retained ending replaces none', () => {
    let repaints = 0;
    const card = () => ({ cardAttempt: 1, paintMeta() { repaints += 1; } });
    const solve = { ...FULL, processing: { ...ROUTINE } };

    const held = card();
    assert.equal(takeExecution(held, { standard_retry: true }), true);
    assert.equal(held.modelExecution, undefined, 'a body that names no model leaves none');
    assert.equal(standardRetryStands(held), true);
    assert.equal(repaints, 1, 'the mark repaints the line and the replies that follow it');
    held.modelExecution = solve;
    assert.equal(takeExecution(held, { standard_retry: true }), false, 'said again: nothing moved');
    assert.equal(held.modelExecution, solve, 'and the receipt is the ending\'s still');
    assert.equal(repaints, 1);

    const newer = { source: 'usable_solve_response', used_model: 'kimi', used_local: false };
    assert.equal(takeExecution(held, newer), true);
    assert.equal(held.modelExecution, newer, 'a full carrier owns its attempt: the receipt it does not carry is gone');
    assert.equal(takeExecution(held, solve, 1, true), false);
    assert.equal(held.modelExecution, newer, 'a retained ending replaces none the card holds');
    const bare = card();
    assert.equal(takeExecution(bare, solve, 1, true), true);
    assert.equal(bare.modelExecution, solve, 'and fills a card that holds none');
    for (const nothing of [null, undefined, 'x', 0]) assert.equal(takeExecution(card(), nothing), false);
    assert.equal(takeExecution(null, solve), false);
});

test('a live body names one physical attempt: the same one withdraws nothing, a newer one without the repeat retires it', () => {
    const record = {};
    assert.equal(syncStandardRetry(record, { task_attempt: 0, standard_retry: true }), true);
    for (const silent of [{ task_attempt: 0 }, { task_attempt: 0, standard_retry: false }, { standard_retry: 'true' }, {}, null, { queue_attempt: 4 }]) {
        assert.equal(syncStandardRetry(record, silent), false, JSON.stringify(silent));
        assert.equal(record.standardRetry.attempt, 0, 'kept');
    }
    assert.equal(syncStandardRetry(record, { task_attempt: 1 }), true, 'the next attempt inherits nothing, its start seen or not');
    assert.equal(record.standardRetry, null);
    assert.equal(syncStandardRetry(record, { task_attempt: 1 }), false);
    assert.equal(syncStandardRetry(record, { task_attempt: 1, standard_retry: true }), true, 'and says its own');
    assert.equal(syncStandardRetry(record, { task_attempt: 0, standard_retry: true }), false, 'an older attempt\'s word never replaces a newer one');
    assert.equal(record.standardRetry.attempt, 1);
    // A repeat held before its attempt was known is not retired by any body: it is not yet an attempt's.
    const unbound = { standardRetry: { attempt: null } };
    assert.equal(syncStandardRetry(unbound, { task_attempt: 2 }), false);
    assert.equal(unbound.standardRetry.attempt, null);
});

test('each card reads its own live fact: a root its processing, a child its own member state, and neither speaks for the other', () => {
    const pair = () => ({ root: { groupId: 'root', cardAttempt: 0 }, kid: { groupId: 'kid', isSubagent: true, cardAttempt: 0 } });
    const read = (cards, processing, kid, own) => applyCardWorkViews(new Map(Object.values(cards).map((record) => [record.groupId, record])),
        reconcileWorkState(emptyWorkState(), { supervisor_ready: true, ...projection(1, [work({ activity_id: 'root', chat_id: 1, kind: 'managed_task' },
            { processing, members: { ids: ['root', 'kid'], states: { kid, ...(own && { root: own }) } } })], room('working')) }, 1));
    const stand = (cards) => [standardRetryStands(cards.root), standardRetryStands(cards.kid)];

    const root = pair();
    read(root, { task_attempt: 0, standard_retry: true }, member({ task_attempt: 0 }));
    assert.deepEqual(stand(root), [true, false], 'a root\'s fact is not its child\'s');
    const kid = pair();
    read(kid, { task_attempt: 0 }, member({ task_attempt: 0, standard_retry: true, queue_attempt: 3 }));
    assert.deepEqual(stand(kid), [false, true], 'a child says its own, whatever its queue ordinal, and its parent stays clean');
    read(kid, { task_attempt: 0 }, member({ queue_attempt: 9 }));
    assert.deepEqual(stand(kid), [false, true], 'a member that names no physical attempt claims nothing and withdraws nothing');
    read(kid, { task_attempt: 0 }, member({ task_attempt: 1 }));
    assert.deepEqual(stand(kid), [false, false], 'its next attempt inherits nothing');
    assert.deepEqual([kid.kid.cardAttempt, kid.root.cardAttempt], [1, 0], 'only the child whose own body names a newer attempt moves to it');
    read(kid, { task_attempt: 0 }, member({ task_attempt: 0, standard_retry: true }));
    assert.deepEqual(stand(kid), [false, false], 'a stale older body does not stand on the attempt the child moved to');
    read(kid, { task_attempt: 0 }, member({ task_attempt: 1, standard_retry: 'true' }));
    assert.deepEqual(stand(kid), [false, false], 'only a strict true says it');

    // A paused or leadless root publishes no processing: its own member state says it, for its own attempt alone.
    const alone = pair();
    read(alone, undefined, member({ task_attempt: 0 }), member({ activity: 'paused', mark: 'pause', task_attempt: 1, standard_retry: true }));
    assert.deepEqual([...stand(alone), alone.root.cardAttempt], [true, false, 1]);
    const mixed = pair();
    read(mixed, { task_attempt: 1 }, member(), member({ task_attempt: 0, standard_retry: true }));
    assert.deepEqual(stand(mixed), [false, false], 'an older member word is not the processing\'s attempt\'s');
    read(mixed, { task_attempt: 1 }, member(), member({ task_attempt: 1, standard_retry: true }));
    assert.deepEqual(stand(mixed), [true, false], 'a processing silent of the same attempt withholds nothing');
});

test('a live card that missed its start is told its attempt by the first body that names one, and the previous attempt\'s delayed ending stands on it no longer', () => {
    const cards = () => ({ root: { groupId: 'root' }, kid: { groupId: 'kid', isSubagent: true } });
    const read = (record, processing, kid) => applyCardWorkViews(new Map([[record.groupId, record]]),
        reconcileWorkState(emptyWorkState(), { supervisor_ready: true, ...projection(1, [work({ activity_id: 'root', chat_id: 1, kind: 'managed_task' },
            { processing, members: { ids: ['root', 'kid'], states: { kid } } })], room('working')) }, 1));

    // The page opened while the work ran, so no start frame numbered the card. The first body that names the physical
    // attempt (0 is one) tells it; nothing that attempt already put on the card is reset, and the queue's ordinal
    // never numbers it.
    const root = cards().root;
    Object.assign(root, { causeHeld: true, collapsedActivity: 'Tests', mainMessageSent: true });
    read(root, { task_attempt: 0, standard_retry: true });
    assert.deepEqual([root.cardAttempt, root.standardRetry.attempt], [0, 0],
        'the card adopts the named attempt and notes that attempt\'s own repeat');
    assert.deepEqual([root.causeHeld, root.collapsedActivity, root.mainMessageSent], [true, 'Tests', true],
        'the telling resets nothing: what the attempt already put on the card stays');

    // The next attempt's body follows (a pause resumed, a worker retried): the card moves, the mark retires, and the
    // previous attempt's delayed Done cannot return its mark to the card the next attempt runs on.
    read(root, { task_attempt: 1 });
    assert.deepEqual([root.cardAttempt, root.standardRetry], [1, null], 'the newer body moves the card and retires the mark');
    assert.equal(noteStandardRetry(root, 0), false, 'the delayed Done of the previous attempt does not return its mark');
    assert.equal(standardRetryStands(root), false);
    assert.equal(noteStandardRetry(root, 1), true, 'the new attempt says its own');

    // A body that names no physical attempt, or only the queue's ordinal, tells nothing and withdraws nothing.
    const quiet = cards().root;
    quiet.standardRetry = { attempt: null };
    read(quiet, {});
    assert.deepEqual([quiet.cardAttempt, quiet.standardRetry.attempt], [undefined, null], 'no number is no guess');
    const queued = cards().root;
    read(queued, { queue_attempt: 1 });
    assert.equal(queued.cardAttempt, undefined, 'the queue\'s ordinal never numbers the card');

    // A finished card waits for the start that reopens it (acceptLiveFrame): a body does not reopen it by numbering.
    const done = cards().root;
    done.finished = true;
    read(done, { task_attempt: 2 });
    assert.equal(done.cardAttempt, undefined, 'a finished card is told no attempt by a body');

    // A child is told by its own member state alone: its own physical attempt, never the queue's or its root's.
    const kid = cards().kid;
    read(kid, { task_attempt: 5 }, member({ task_attempt: 1, queue_attempt: 9 }));
    assert.deepEqual([kid.cardAttempt, standardRetryStands(kid)], [1, false], 'the child adopts its member\'s own physical attempt');
});

test('a page row joining a sparse repeat applies it to its ending\'s own receipt; a card already showing a newer ending of that attempt takes the mark alone', () => {
    const solve = { ...FULL, processing: { ...ROUTINE } };
    const page = (current) => [{ task_id: 'u', task_attempt: 1, is_progress: true, text: 'Work', ts: '2026-12-11T10:00:00Z',
        historical_terminal: { status: 'completed', phase: 'done', ts: '2026-12-11T10:00:00Z', provenance: 'canonical_task_result_after_finalization',
            task_attempt: 1, model_execution: solve },
        current_outcome: { task_id: 'u', status: 'completed', task_attempt: 1, outcome_attempt: 1, revision: '2026-12-11T10:00:30Z', model_execution: current } }];
    const read = (current, card) => replayedTerminalRecords(page(current), new Map(card ? [['u', card]] : []), new Map()).get('u');
    assert.deepEqual(read({ standard_retry: true }).detail.model_execution, { ...solve, standard_retry: true }, 'a sparse repeat joins the ending\'s receipt');
    assert.deepEqual(read({ standard_retry: false }).detail.model_execution, solve, 'a sparse word without the repeat changes nothing');
    const full = { source: 'usable_solve_response', used_model: 'kimi', used_local: false };
    assert.deepEqual(read(full).detail.model_execution, full, 'a full carrier is its attempt\'s own');

    // The card's displayed ending outranks this page's, which is refused as older; the repeat is the attempt's, so it still lands.
    const shown = (cardAttempt, paintMeta) => ({ cardAttempt, paintMeta, replayedEnding: { attempt: 1, rank: 5, lifecycle: 'completed', time: NaN } });
    let painted = 0;
    const same = shown(1, () => { painted += 1; });
    assert.equal(read({ standard_retry: true }, same), null);
    assert.equal(standardRetryStands(same), true);
    assert.equal(painted, 1);
    const next = shown(2, () => assert.fail('another attempt\'s card is not repainted'));
    assert.equal(read({ standard_retry: true }, next), null);
    assert.equal(standardRetryStands(next), false, 'a card of the next attempt inherits nothing');
});

test('two endings of one attempt on a cold page: the winner takes the older one\'s repeat in either order, never its receipt or another attempt\'s', () => {
    const ending = (attempt, extra) => ({ task_id: 'r', task_attempt: attempt, status: 'completed', outcome_final: true, ts: '2026-12-11T10:00:00Z', ...extra });
    const older = (attempt) => ending(attempt, { model_execution: { ...FULL, used_model: 'earlier', standard_retry: true } });
    const winner = ending(1, { ts: '2026-12-11T10:01:00Z', reason_code: 'final_message',
        outcome_axes: { execution: { status: 'ok', reason_code: 'final_message' } }, model_execution: { ...FULL, used_model: 'kimi' } });
    const read = (rows) => replayedTerminalRecords(rows, new Map(), new Map()).get('r').detail.model_execution;
    for (const rows of [[older(1), winner], [winner, older(1)]]) {
        assert.deepEqual(read(rows), { ...FULL, used_model: 'kimi', standard_retry: true });
    }
    for (const rows of [[older(0), winner], [winner, older(0)]]) {
        assert.deepEqual(read(rows), { ...FULL, used_model: 'kimi' }, 'the attempt before lends nothing');
    }
});

/* --- one chat instance on the real modules --- */

function makeInstance(rows = [], details = {}) {
    const env = installDom(async (url) => String(url).startsWith('/api/tasks/')
        ? (details[String(url).split('/').at(-1)] ? { ok: true, json: async () => details[String(url).split('/').at(-1)] }
            : { ok: false, status: 404, json: async () => ({ error: 'missing' }) })
        : { ok: true, json: async () => String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: rows, window: { complete: true } } : { active_direct_turns: [] } });
    const handlers = new Map();
    let generation = 0;
    const instance = createChatInstance({
        ws: { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId: 1, idPrefix: 'chat', mountEl: env.mount,
    });
    const messages = () => globalThis.document.byId.get('chat-messages');
    const card = (id) => walkCard(messages(), id);
    const meta = (id) => card(id)?.querySelector('[data-live-meta]')?.innerHTML || '';
    const facts = (id) => card(id)?.querySelector('[data-live-facts]')?.innerHTML || '';
    return { ...env, handlers, instance, card, meta, facts, messages,
        // The census row of a work with its server-shaped work (the card's facts come from these).
        census: (rows, extraWork = {}) => instance.hydrateStateSnapshot({ active_chat_activities: rows, active_chat_activities_complete: true,
            supervisor_ready: true, ...projection(1, rows.map((row) => work(row, extraWork)), room('working')) }, Infinity, ++generation),
        // The same census, the work itself carrying the published fact (works[].processing is the work's own).
        withWork: (rows, perWork) => instance.hydrateStateSnapshot({ active_chat_activities: rows, active_chat_activities_complete: true,
            supervisor_ready: true, ...projection(1, rows.map((row) => work(row, perWork(row))), room('working')) }, Infinity, ++generation),
        progress: (id, extra = {}) => handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', is_progress: true, content: 'Working on it', ...extra }),
        done: (id, extra = {}) => handlers.get('log')({ chat_id: 1, data: { type: 'task_done', task_id: id, status: 'completed', ...extra } }),
        close() { instance.destroy(); restoreDom(env.prior); } };
}
const row = (id, extra = {}) => ({ activity_id: id, chat_id: 1, kind: 'managed_task', phase: 'working', task_attempt: 1, ...extra });
const markCount = (html) => (html.match(/chat-live-meta-retried/g) || []).length;

test('a live work whose published tier fact proves a repeat shows the mark in its facts row, with its meaning in Details', async () => {
    const fx = makeInstance();
    try {
        fx.progress('w1', { cancelable: true });
        fx.progress('plain', { cancelable: true });
        const active = row('w1');
        // Every known snapshot names its physical attempt (0 is one), the repeat or not.
        const proven = { lead: lead(), processing: { choice: '', source: '', last: { ...ROUTINE, requested: 'fast' }, standard_retry: true, task_attempt: 1 } };
        const routine = { lead: lead(), processing: { choice: '', source: '', last: { ...ROUTINE, requested: 'fast' }, task_attempt: 1 } };
        fx.withWork([active, row('plain')], (r) => (r.activity_id === 'w1' ? proven : routine));
        assert.match(fx.meta('w1'), MARK, 'the mark stands in the line beside the work\'s other facts');
        assert.match(fx.facts('w1'), RETRY_ROW);
        assert.equal(markCount(fx.meta('w1')), 1);
        assert.doesNotMatch(fx.meta('plain'), /Retried/, 'the other work of the same body inherits nothing');
        // The full receipt stays Details\': Processing, whole; the model slot says no receipt and no mark.
        assert.match(fx.facts('w1'), /<dt>Processing<\/dt><dd><span data-i18n-skip>[^<]*asked Fast · sent Standard · served Standard/);
        assert.doesNotMatch(fx.card('w1').querySelector('[data-live-model]').textContent, /Retried|asked|sent as/);
        // No retry effect on the phase, the offers or the card's place: it reads as the same work without the fact does.
        const shape = (id) => { const card = fx.card(id); const phase = card.querySelector('[data-live-phase]');
            return [phase.hidden, phase.textContent, Boolean(card.querySelector('[data-cancel-run]')), card.dataset.finished, Boolean(card.querySelector('[data-resume-run]'))]; };
        assert.deepEqual(shape('w1'), shape('plain'));

        // A body that does not repeat it (the next census) withdraws nothing of that attempt.
        fx.withWork([active], () => routine);
        assert.match(fx.meta('w1'), MARK, 'the same attempt keeps its repeat');
        assert.equal(markCount(fx.meta('w1')), 1, 'and says it once');
        fx.withWork([active], () => ({}));
        assert.match(fx.meta('w1'), MARK, 'even where the work publishes no model at all');
    } finally { fx.close(); }
});

test('the census row of a direct turn says it too, and the mark needs no model slot', async () => {
    const fx = makeInstance();
    try {
        fx.progress('d1');
        fx.census([{ activity_id: 'd1', chat_id: 1, kind: 'direct', phase: 'working', task_attempt: 0,
            processing: { choice: '', last: ROUTINE, standard_retry: true, task_attempt: 0 } }]);
        assert.match(fx.meta('d1'), MARK);
        assert.match(fx.facts('d1'), RETRY_ROW);
    } finally { fx.close(); }
});

test('a routine substitution leaves no mark: the face stays quiet and Details hold the receipt', async () => {
    const fx = makeInstance();
    try {
        fx.progress('w2');
        for (const [processing, receipt] of [
            [{ choice: 'fast', last: { requested: 'fast', submitted: 'standard', observed: 'standard' } }, 'asked Fast · sent Standard · served Standard'],
            [{ choice: '', last: { requested: 'standard', submitted: 'standard', observed: 'standard' } }, 'asked Standard · sent Standard · served Standard'],
            [{ choice: 'ultrafast', last: { requested: 'ultrafast', submitted: 'ultrafast', observed: 'fast', reason: 'provider_mode_changed' } },
                'asked Ultrafast · sent Ultrafast · served Fast'],
            [{ choice: '', last: { requested: 'fast', submitted: null, observed: 'unknown', reason: 'processing_not_submitted' } },
                'asked Fast · sent with no tier · served as not reported'],
            [{ choice: 'fast', standard_retry: 'true', last: ROUTINE }, 'asked Fast · sent Standard · served Standard'],
            [{ choice: 'fast', standard_retry: 1, last: ROUTINE }, 'asked Fast · sent Standard · served Standard'],
            [{ choice: 'fast', standard_retry: false, last: ROUTINE }, 'asked Fast · sent Standard · served Standard']]) {
            fx.withWork([row('w2')], () => ({ lead: lead(), processing }));
            assert.doesNotMatch(fx.meta('w2'), /Retried on Standard|chat-live-meta-retried/, JSON.stringify(processing));
            assert.doesNotMatch(fx.facts('w2'), /<dt>Retry<\/dt>/);
            assert.doesNotMatch(fx.card('w2').querySelector('[data-live-model]').textContent, /asked|served|sent/, 'no receipt on the face either');
            assert.ok(fx.facts('w2').includes(`last call: ${receipt}`), `Details hold the receipt: ${receipt}`);
        }
    } finally { fx.close(); }
});

test('Details say the repeat apart from the last call: the newest call went out as asked, an earlier one ran again', async () => {
    const fx = makeInstance();
    try {
        fx.progress('w3');
        fx.withWork([row('w3')], () => ({ lead: lead(), processing: { choice: 'fast', last: { requested: 'fast', submitted: 'fast', observed: 'fast' },
            standard_retry: true, task_attempt: 0 } }));
        assert.match(fx.meta('w3'), MARK);
        assert.match(fx.facts('w3'), RETRY_ROW);
        assert.ok(fx.facts('w3').includes('last call: asked Fast · sent Fast · served Fast'), 'the receipt is the newest call\'s and says no repeat');
    } finally { fx.close(); }
});

test('a newer attempt\'s live body moves a numbered card whose next start was missed: the old mark retires and no older word brings it back', async () => {
    const fx = makeInstance();
    try {
        fx.progress('m1');
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_started', task_id: 'm1', task_attempt: 1 } });
        const publish = (processing) => fx.withWork([row('m1')], () => ({ lead: lead(), processing: { choice: '', last: ROUTINE, ...processing } }));
        const card = fx.card('m1'), said = [];
        card.ownerDocument.defaultView = { Event };
        card.dispatchEvent = (event) => said.push([event.type, event.bubbles, card.dataset.standardRetry]);
        publish({ task_attempt: 1, standard_retry: true });
        assert.match(fx.meta('m1'), MARK);
        assert.deepEqual(said, [['ouro:work-standard-retry', true, '1']]);
        publish({ task_attempt: 1 });
        assert.match(fx.meta('m1'), MARK, 'the same attempt, silent: kept');
        assert.equal(said.length, 1, 'an unchanged answer is not said again');
        publish({ task_attempt: 2 });  // its start never arrived
        assert.doesNotMatch(fx.meta('m1'), /Retried/, 'the next attempt inherits nothing');
        assert.doesNotMatch(fx.facts('m1'), /<dt>Retry<\/dt>/);
        assert.deepEqual(said.slice(1), [['ouro:work-standard-retry', true, undefined]], 'its removal is said too');
        publish({ task_attempt: 1, standard_retry: true });  // an older body and an older late frame, heard afterwards
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_outcome_updated', task_id: 'm1', task_attempt: 1,
            current_outcome: { task_id: 'm1', status: 'completed', task_attempt: 1, revision: '2026-12-11T10:00:30Z', model_execution: { standard_retry: true } } } });
        await settle();
        assert.doesNotMatch(fx.meta('m1'), /Retried/, 'no older word stands on attempt 2');
        publish({ task_attempt: 2, standard_retry: true });
        assert.match(fx.meta('m1'), MARK, 'and the new attempt says its own');
        assert.equal(markCount(fx.meta('m1')), 1);
    } finally { fx.close(); }
});

/* --- the turn's end: fast Done, a retained ending, a late outcome --- */

test('a fast Done that says the repeat carries the mark to a card that was never seen live', async () => {
    const fx = makeInstance();
    try {
        fx.progress('f1');
        fx.done('f1', { task_attempt: 1, model_execution: { source: 'usable_solve_response', used_model: 'glm', used_local: false, standard_retry: true } });
        await settle();
        const card = fx.card('f1');
        assert.equal(card.dataset.finished, '1');
        assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done', 'a repeat changes no phase');
        assert.match(fx.meta('f1'), MARK);
        assert.match(fx.facts('f1'), RETRY_ROW);
        assert.equal(markCount(fx.meta('f1')), 1);
    } finally { fx.close(); }
});

test('a terminal frame that is silent about the repeat takes nothing back', async () => {
    const fx = makeInstance();
    try {
        fx.progress('f2');
        fx.withWork([row('f2')], () => ({ lead: lead(), processing: { choice: '', last: ROUTINE, standard_retry: true, task_attempt: 1 } }));
        assert.match(fx.meta('f2'), MARK);
        fx.done('f2', { task_attempt: 1, model_execution: { source: 'usable_solve_response', used_model: 'glm', used_local: false } });
        await settle();
        assert.equal(fx.card('f2').dataset.finished, '1');
        assert.match(fx.meta('f2'), MARK, 'the terminal body is silent about it and takes nothing back');
    } finally { fx.close(); }
});

test('a retained ending says it again after a cold re-open, with no live state at all', async () => {
    const terminal = { status: 'completed', phase: 'done', ts: '2026-09-09T09:02:00Z', provenance: 'canonical_task_result_after_finalization', task_attempt: 1,
        model_execution: { source: 'usable_solve_response', used_model: 'glm', used_local: false, standard_retry: true } };
    const fx = makeInstance([
        { task_id: 'past', is_progress: true, text: 'Work before the end', ts: '2026-09-09T09:00:00Z', historical_terminal: terminal },
        { task_id: 'past', role: 'assistant', text: 'The finished answer', ts: '2026-09-09T09:02:00Z', historical_terminal: terminal },
        { task_id: 'plain', is_progress: true, text: 'An ordinary work', ts: '2026-09-09T09:00:00Z', historical_terminal: { ...terminal, model_execution: { ...terminal.model_execution, standard_retry: undefined } } },
    ]);
    try {
        await fx.instance.refreshHistory({ revision: 1 });
        fx.instance.hydrateStateSnapshot({ active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }, Infinity, 2);
        await settle();
        assert.equal(fx.card('past').dataset.finished, '1');
        assert.match(fx.meta('past'), MARK, 'a reload shows the same mark the live card did');
        assert.equal(markCount(fx.meta('past')), 1);
        assert.match(fx.facts('past'), RETRY_ROW);
        assert.doesNotMatch(fx.meta('plain'), /Retried/, 'another work of the same reload inherits nothing');
        // Opening again (a refresh of the same history) neither doubles nor loses it.
        await fx.instance.refreshHistory({ revision: 2 });
        assert.equal(markCount(fx.meta('past')), 1);
    } finally { fx.close(); }
});

test('a late outcome adds the repeat once to a settled card; one for an older attempt adds nothing', async () => {
    const fx = makeInstance();
    try {
        fx.progress('l1');
        fx.done('l1', { task_attempt: 2, ts: '2026-12-11T10:00:00Z', model_execution: { source: 'usable_solve_response', used_model: 'glm', used_local: false } });
        await settle();
        assert.equal(fx.card('l1').dataset.finished, '1');
        assert.doesNotMatch(fx.meta('l1'), /Retried/);
        let tick = 0;
        const late = (attempt, retried) => fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_outcome_updated', task_id: 'l1', task_attempt: attempt,
            current_outcome: { task_id: 'l1', status: 'completed', task_attempt: attempt, outcome_attempt: attempt,
                revision: `2026-12-11T10:00:${String(10 + (tick += 1)).padStart(2, '0')}Z`,
                model_execution: { source: 'usable_solve_response', used_model: 'glm', used_local: false, ...(retried ? { standard_retry: true } : {}) } } } });
        late(1, true);
        await settle();
        assert.doesNotMatch(fx.meta('l1'), /Retried/, 'an older attempt\'s outcome is not this card\'s');
        late(2, true);
        await settle();
        assert.match(fx.meta('l1'), MARK, 'the exact attempt\'s late outcome says it');
        late(2, true);
        await settle();
        assert.equal(markCount(fx.meta('l1')), 1, 'said again: still one');
        late(2, false);
        await settle();
        assert.match(fx.meta('l1'), MARK, 'a newer projection without the fact does not erase it on the same attempt');
    } finally { fx.close(); }
});

test('a late proof for a card still Finalizing adds the mark and neither ends the work nor takes its controls', async () => {
    const fx = makeInstance();
    try {
        fx.progress('f1', { cancelable: true });
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_started', task_id: 'f1', task_attempt: 1 } });
        const open = { status: 'completed', root_phase_checkpoint: { post_task_synthesis: 'running' } };
        fx.done('f1', { task_attempt: 1, ts: '2026-12-11T10:00:00Z', ...open });
        fx.handlers.get('chat')({ chat_id: 1, task_id: 'f1', role: 'assistant', content: 'The answer.', task_attempt: 1,
            ts: '2026-12-11T10:00:01Z', task_phase: 'finalizing' });
        await settle();
        const shape = () => { const card = fx.card('f1'); return [card.dataset.finished, card.querySelector('[data-live-phase]').textContent,
            card.querySelector('[data-live-phase-secondary]')?.textContent, Boolean(card.querySelector('[data-cancel-run]'))]; };
        const before = shape();
        assert.deepEqual(before, ['0', 'Done', 'Finalizing…', true], 'the answer is in, the work is open, its Stop stays');
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_outcome_updated', task_id: 'f1', task_attempt: 1,
            current_outcome: { ...open, task_id: 'f1', task_attempt: 1, revision: '2026-12-11T10:00:30Z', model_execution: { standard_retry: true } } } });
        await settle();
        assert.match(fx.meta('f1'), MARK);
        assert.deepEqual(shape(), before);
    } finally { fx.close(); }
});

test('a new attempt of a work shows nothing of the previous attempt\'s receipt, even when its ending brings only the repeat', async () => {
    const fx = makeInstance();
    try {
        fx.progress('r1');
        fx.done('r1', { task_attempt: 1, ts: '2026-12-11T10:00:00Z', model_execution: { ...FULL, processing: { ...ROUTINE } } });
        await settle();
        assert.match(fx.meta('r1'), /glm/);
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_started', task_id: 'r1', task_attempt: 2 } });
        fx.done('r1', { task_attempt: 2, ts: '2026-12-11T10:01:00Z', model_execution: { standard_retry: true } });
        await settle();
        assert.match(fx.meta('r1'), MARK);
        assert.doesNotMatch(fx.meta('r1'), /glm/);
        assert.ok(!fx.facts('r1').includes('Last call'));
    } finally { fx.close(); }
});

test('a child\'s next start retires the previous attempt\'s mark before any body, and no older word restores it', async () => {
    const fx = makeInstance();
    try {
        fx.progress('p1');
        fx.progress('p1', { subagent_event: 'scheduled', subagent_task_id: 'k1', parent_task_id: 'p1', delegation_role: 'subagent' });
        const publish = () => fx.census([row('p1')], { members: { ids: ['p1', 'k1'], states: { k1: member({ task_attempt: 1, standard_retry: true }) } } });
        const start = (attempt) => fx.handlers.get('log')({ chat_id: 1,
            data: { type: 'task_started', task_id: 'k1', parent_task_id: 'p1', task_attempt: attempt } });
        publish();
        assert.match(fx.meta('k1'), /Retried on Standard/);
        assert.equal(fx.card('k1').dataset.standardRetry, undefined, 'the seam is a root work\'s own card');
        start(0);
        assert.match(fx.meta('k1'), /Retried on Standard/, 'an older start moves nothing');
        start(2);
        await settle();
        assert.doesNotMatch(fx.meta('k1'), /Retried/);
        publish();
        assert.doesNotMatch(fx.meta('k1'), /Retried/);
    } finally { fx.close(); }
});

for (const first of ['chat', 'log']) {
    test(`a child's ${first} start selects attempt 2 before the other start or an older snapshot arrives`, async () => {
        const fx = makeInstance();
        try {
            fx.progress('p1');
            const child = { subagent_task_id: 'k1', parent_task_id: 'p1', delegation_role: 'subagent' };
            fx.progress('p1', { ...child, subagent_event: 'scheduled' });
            const publish = task_attempt => fx.census([row('p1')], { members: { ids: ['p1', 'k1'],
                states: { k1: member({ task_attempt, standard_retry: true }) } } });
            const start = {
                chat: () => fx.handlers.get('chat')({ ...child, chat_id: 1, task_id: 'k1', role: 'system', is_progress: true,
                    system_type: 'subagent_started', subagent_event: 'running', task_attempt: 2, text: 'Subagent running.',
                    ts: '2026-12-12T10:00:02Z' }),
                log: () => fx.handlers.get('log')({ chat_id: 1,
                    data: { type: 'task_started', task_id: 'k1', parent_task_id: 'p1', task_attempt: 2 } }),
            };
            if (first === 'chat') {
                publish(1);
                assert.match(fx.meta('k1'), /Retried on Standard/);
            }  // In the other order the log is the first physical number the card hears.
            start[first]();
            await settle();
            assert.doesNotMatch(fx.meta('k1'), /Retried/, 'the previous mark retires immediately');
            publish(1);
            assert.doesNotMatch(fx.meta('k1'), /Retried/, 'a delayed body cannot restore it');
            publish(2);
            start[first === 'chat' ? 'log' : 'chat']();
            await settle();
            assert.equal(markCount(fx.meta('k1')), 1, 'the second start preserves attempt 2’s own mark');
        } finally { fx.close(); }
    });
}

test('a proof the ordering refused adds the mark to the same attempt\'s settled card and moves no phase, model or receipt', async () => {
    const fx = makeInstance();
    try {
        fx.progress('o1');
        fx.done('o1', { task_attempt: 1, ts: '2026-12-11T10:00:00Z', model_execution: { ...FULL, processing: { ...ROUTINE } } });
        await settle();
        const phase = () => fx.card('o1').querySelector('[data-live-phase]').textContent;
        const before = phase();
        const older = (attempt, task = 'o1') => fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_outcome_updated', task_id: 'o1', task_attempt: attempt,
            current_outcome: { task_id: task, status: 'failed', task_attempt: attempt, revision: '2026-12-11T09:00:00Z',
                model_execution: { ...FULL, used_model: 'kimi', standard_retry: true } } } });
        older(0);
        older(1, 'other');
        await settle();
        assert.doesNotMatch(fx.meta('o1'), /Retried/, 'another attempt, or another task\'s outcome, proves nothing here');
        older(1);
        await settle();
        assert.match(fx.meta('o1'), MARK);
        assert.equal(phase(), before, 'the refused revision moves no phase');
        assert.match(fx.meta('o1'), /glm/);
        assert.doesNotMatch(fx.meta('o1'), /kimi/);
        assert.ok(fx.facts('o1').includes(`Last call: ${CALL}`));
    } finally { fx.close(); }
});

test('a legacy review\'s late result that names two attempts or another task\'s outcome marks no card; the exact one does', async () => {
    const fx = makeInstance();
    try {
        fx.progress('z');
        fx.done('z', { task_attempt: 1, ts: '2026-12-11T10:00:00Z', model_execution: { ...FULL, processing: { ...ROUTINE } } });
        await settle();
        const heard = (frame) => fx.handlers.get('log')({ chat_id: 1, data: { chat_id: 1, ...frame } });
        const foreign = legacyProof('z', 1);
        foreign.current_outcome.task_id = 'other';
        heard(legacyProof('z', 1, 2));
        heard(foreign);
        await settle();
        assert.doesNotMatch(fx.meta('z'), /Retried/);
        heard(legacyProof('z', 1));
        await settle();
        assert.match(fx.meta('z'), MARK);
    } finally { fx.close(); }
});

/* --- a settled card's Details keep the whole last call, whether or not it carries the mark --- */

test('a settled card\'s Details keep the last call of the ending: with the mark, without it, after a cold open', async () => {
    const fx = makeInstance();
    try {
        // A fast Done whose ending carries its own receipt: the mark when the server proved a repeat, the receipt either way.
        fx.progress('s1');
        fx.progress('s2');
        fx.done('s1', { task_attempt: 1, model_execution: { ...FULL, standard_retry: true, processing: { ...ROUTINE } } });
        fx.done('s2', { task_attempt: 1, model_execution: { ...FULL, processing: { ...ROUTINE } } });
        await settle();
        assert.match(fx.meta('s1'), MARK);
        assert.ok(fx.facts('s1').includes(`Last call: ${CALL}`), 'the proven repeat keeps its whole receipt');
        assert.doesNotMatch(fx.meta('s2'), /Retried/, 'a routine send is no repeat');
        assert.ok(fx.facts('s2').includes(`Last call: ${CALL}`), 'the routine send keeps its receipt too');
        assert.doesNotMatch(fx.facts('s2'), /<dt>Retry<\/dt>/);
        assert.doesNotMatch(fx.card('s2').querySelector('[data-live-model]').textContent, /asked|served|sent/, 'never on the face');
    } finally { fx.close(); }

    const terminal = { status: 'completed', phase: 'done', ts: '2026-09-09T09:02:00Z', provenance: 'canonical_task_result_after_finalization', task_attempt: 1,
        model_execution: { ...FULL, processing: { requested: 'ultrafast', submitted: 'ultrafast', observed: 'fast', reason: 'provider_mode_changed' } } };
    const cold = makeInstance([
        { task_id: 'old', is_progress: true, text: 'Work before the end', ts: '2026-09-09T09:00:00Z', historical_terminal: terminal },
        { task_id: 'old', role: 'assistant', text: 'The finished answer', ts: '2026-09-09T09:02:00Z', historical_terminal: terminal },
    ]);
    try {
        await cold.instance.refreshHistory({ revision: 1 });
        cold.instance.hydrateStateSnapshot({ active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }, Infinity, 2);
        await settle();
        assert.equal(cold.card('old').dataset.finished, '1');
        assert.doesNotMatch(cold.meta('old'), /Retried/);
        assert.ok(cold.facts('old').includes('Last call: asked Ultrafast · sent Ultrafast · served Fast'), 'a cold open reads the receipt from the ending');
    } finally { cold.close(); }
});

// A plain Done is the weakest ending of an attempt, so a later word is the ending's own; a Done that carries its outcome facts
// outranks a bare late outcome, which is then refused as an older ending. Either way the sparse repeat is the attempt's fact.
const ENDINGS = [
    ['a late outcome the ending accepts', {}],
    ['a late outcome refused as an older ending', { outcome_final: true, reason_code: 'final_message',
        outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok', reason_code: 'final_message' } } }],
];
for (const [name, ending] of ENDINGS) {
    test(`${name} that adds only the repeat leaves the model and the receipt as they were and attaches the mark alone`, async () => {
        const fx = makeInstance();
        try {
            fx.progress('q1');
            fx.done('q1', { task_attempt: 1, ts: '2026-12-11T10:00:00Z', ...ending, model_execution: { ...FULL, processing: { ...ROUTINE } } });
            await settle();
            const before = { facts: fx.facts('q1'), meta: fx.meta('q1') };
            assert.doesNotMatch(before.meta, /Retried/);
            assert.match(before.meta, /glm/, 'the model the work solved on');
            assert.ok(before.facts.includes(`Last call: ${CALL}`));
            fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_outcome_updated', task_id: 'q1', task_attempt: 1,
                current_outcome: { task_id: 'q1', status: 'completed', task_attempt: 1, outcome_attempt: 1, revision: '2026-12-11T10:00:30Z',
                    model_execution: { standard_retry: true } } } });
            await settle();
            assert.match(fx.meta('q1'), MARK, 'the mark arrived');
            assert.equal(markCount(fx.meta('q1')), 1);
            assert.match(fx.facts('q1'), RETRY_ROW);
            assert.ok(fx.facts('q1').includes(`Last call: ${CALL}`), 'the receipt of that attempt is still there');
            // Taking the mark away from both views leaves what the card said before it: the words of its line, and every fact.
            const words = (html) => html.replace(/<[^>]*>/g, ' ').replace(/&nbsp;/g, ' ').replace(/[·\s]+/g, ' ').trim();
            assert.equal(words(fx.meta('q1').replace(MARK, '')), words(before.meta), 'the model fact is unchanged');
            assert.equal(fx.facts('q1').replace(/<div\b[^>]*\bdata-live-fact-key="retry"[^>]*><dt>Retry<\/dt><dd>[^<]*<\/dd><\/div>/, ''), before.facts,
                'and so are all the other facts');
        } finally { fx.close(); }
    });
}

// A cold re-open reads the ending's own receipt and the current outcome's sparse repeat from one row, numbered (the rich path)
// or not (the compact one): the repeat joins the receipt, it does not replace it.
for (const numbered of [true, false]) {
    test(`a cold re-open applies a sparse current outcome's repeat to the ending's own receipt, ${numbered ? 'numbered' : 'unnumbered'}`, async () => {
        const attempt = numbered ? { task_attempt: 1 } : {};
        const fx = makeInstance([{ task_id: 'cold', is_progress: true, text: 'Work before the end', ts: '2026-09-09T09:00:00Z', ...attempt,
            historical_terminal: { status: 'completed', phase: 'done', ts: '2026-09-09T09:02:00Z', provenance: 'canonical_task_result_after_finalization', ...attempt,
                model_execution: { ...FULL, processing: { ...ROUTINE } } },
            current_outcome: { task_id: 'cold', status: 'completed', revision: '2026-09-09T09:02:30Z', ...(numbered ? { task_attempt: 1, outcome_attempt: 1 } : {}),
                model_execution: { standard_retry: true } } }]);
        try {
            await fx.instance.refreshHistory({ revision: 1 });
            fx.instance.hydrateStateSnapshot({ active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }, Infinity, 2);
            await settle();
            assert.equal(fx.card('cold').dataset.finished, '1');
            assert.match(fx.meta('cold'), MARK);
            assert.match(fx.meta('cold'), /glm/, 'the model the ending recorded');
            assert.ok(fx.facts('cold').includes(`Last call: ${CALL}`), 'and its receipt');
            assert.match(fx.facts('cold'), RETRY_ROW);
        } finally { fx.close(); }
    });
}

/* --- a direct reply, which may leave no card --- */

const bubbles = (fx) => fx.messages().children.filter((node) => node.classList?.contains('chat-bubble') && !node.classList.contains('typing-bubble'));

test('a direct reply that ran again on Standard carries a quiet note by the reply when no card says it', async () => {
    const fx = makeInstance();
    try {
        await fx.instance.refreshHistory({ revision: 1 });
        fx.handlers.get('chat')({ chat_id: 1, task_id: 'r1', role: 'assistant', content: 'Here is the answer.',
            model_execution: { source: 'usable_solve_response', used_model: 'glm', used_local: false, standard_retry: true } });
        fx.handlers.get('chat')({ chat_id: 1, task_id: 'r2', role: 'assistant', content: 'And an ordinary one.',
            model_execution: { source: 'usable_solve_response', used_model: 'glm', used_local: false, standard_retry: false } });
        fx.handlers.get('chat')({ chat_id: 1, role: 'assistant', content: 'One with no execution fact.' });
        const [first, second, third] = bubbles(fx);
        assert.match(first.innerHTML, new RegExp(`<div class="msg-retried">${WORDS}</div>`));
        assert.ok(first.innerHTML.indexOf('msg-retried') < first.innerHTML.indexOf('msg-time'), 'before the time, after the words');
        assert.doesNotMatch(second.innerHTML, /msg-retried/);
        assert.doesNotMatch(third.innerHTML, /msg-retried/);
        assert.equal(fx.card('r1'), null, 'no card was made for the fact');
        // Said again by a later read of the same reply (history replay), the bubble keeps one note.
        fx.handlers.get('chat')({ chat_id: 1, task_id: 'r1', role: 'assistant', content: 'Here is the answer.',
            model_execution: { source: 'usable_solve_response', used_model: 'glm', used_local: false, standard_retry: true } });
        assert.equal((first.innerHTML.match(/msg-retried/g) || []).length, 1);
    } finally { fx.close(); }
});

test('a reply read from history takes the note from its row on a cold open, and a bubble drawn without it takes it in place from a later read', async () => {
    const said = { source: 'usable_solve_response', used_model: 'glm', used_local: false, standard_retry: true };
    const rows = [{ history_id: 'h1', history_position: 1, task_id: 'hist', role: 'assistant', text: 'An old answer.', ts: '2026-09-09T09:02:00Z', model_execution: said },
        { history_id: 'h2', history_position: 2, task_id: 'calm', role: 'assistant', text: 'A calm answer.', ts: '2026-09-09T09:03:00Z',
            model_execution: { ...said, standard_retry: undefined } }];
    const fx = makeInstance(rows);
    try {
        await fx.instance.refreshHistory({ revision: 1 });
        const [old, calm] = bubbles(fx);
        assert.match(old.innerHTML, new RegExp(`<div class="msg-retried">${WORDS}</div>`), 'a cold open reads it from the row');
        assert.doesNotMatch(calm.innerHTML, /msg-retried/);
        assert.equal(fx.card('hist'), null, 'and still makes no card for it');
    } finally { fx.close(); }

    // A reply bubble drawn without the fact (its live frame named none) takes the note in place when the history row that
    // matches it says it: a re-open after a refresh never loses what the live view could not know. The fixture's
    // `innerHTML` is the string last set, so the bubble's nodes are read.
    const stored = [{ history_id: 'hl', history_position: 3, task_id: 'lv', role: 'assistant', text: 'A live answer.', ts: '2026-09-09T09:04:00Z' }];
    const live = makeInstance(stored);
    try {
        await live.instance.refreshHistory({ revision: 1 });
        assert.equal(bubbles(live).length, 1);
        assert.equal(bubbles(live)[0].querySelector('.msg-retried'), null);
        stored[0] = { ...stored[0], model_execution: said };
        await live.instance.refreshHistory({ revision: 2 });
        assert.equal(bubbles(live).length, 1, 'the same bubble, not a second one');
        const note = bubbles(live)[0].querySelector('.msg-retried');
        assert.ok(note, 'the note joined the bubble in place');
        assert.equal(note.textContent, WORDS);
        const kids = bubbles(live)[0].children;
        assert.equal(kids.indexOf(note) + 1, kids.findIndex((node) => node.classList.contains('msg-time')), 'right before its time');
        stored[0] = { ...stored[0], model_execution: undefined };
        await live.instance.refreshHistory({ revision: 3 });
        assert.equal(bubbles(live)[0].querySelectorAll('.msg-retried').length, 1, 'once said, never taken back by a read that lacks it');
    } finally { live.close(); }
});

/* --- said once: by the card while it is on screen with the mark, else by the reply that proved it --- */

const said = (fx, id) => markCount(fx.meta(id)) + bubbles(fx).filter((node) => node.querySelector('.msg-retried')).length;
const replyTo = (fx, id) => fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant', content: 'The answer.', model_execution: SAID });
const wait = (patch = {}) => ({ chat_id: 1, role: 'system', system_type: 'task_model_wait', task_id: 'bare', wait_id: 'wait-main', revision: 1,
    task_attempt: 1, role_name: 'main', model: 'openai::gpt-5.5', reason: 'quota', state: 'waiting', auto_continue: true, ...patch });

test('a reply that came before its card said the repeat gives way when the card does: one mark per attempt, live', async () => {
    const fx = makeInstance();
    try {
        fx.progress('x');
        replyTo(fx, 'x');
        assert.doesNotMatch(fx.meta('x'), /Retried/);
        assert.equal(said(fx, 'x'), 1, 'the card does not say it yet: the reply does');
        // The positive ending reaches the card (a fast Done here; a late outcome takes the same road): the note is withdrawn.
        fx.done('x', { task_attempt: 1, model_execution: SAID });
        await settle();
        assert.match(fx.meta('x'), MARK);
        assert.equal(bubbles(fx).filter((node) => node.querySelector('.msg-retried')).length, 0, 'the card says it, the reply does not');
        assert.equal(said(fx, 'x'), 1);
        // A read of the same reply again does not bring the note back while the card says it.
        replyTo(fx, 'x');
        assert.equal(said(fx, 'x'), 1);
    } finally { fx.close(); }
});

test('a cold open says the fact once: on the card when the turn has one, on the reply when it has none', async () => {
    const terminal = { status: 'completed', phase: 'done', ts: '2026-09-09T09:02:00Z', provenance: 'canonical_task_result_after_finalization', task_attempt: 1,
        model_execution: SAID };
    const fx = makeInstance([
        { history_id: 'p1', history_position: 1, task_id: 'carded', is_progress: true, text: 'Work before the end', ts: '2026-09-09T09:00:00Z', historical_terminal: terminal },
        { history_id: 'p2', history_position: 2, task_id: 'carded', role: 'assistant', text: 'A carded answer.', ts: '2026-09-09T09:02:00Z', model_execution: SAID, historical_terminal: terminal },
        { history_id: 'p3', history_position: 3, task_id: 'bare', role: 'assistant', text: 'A bare answer.', ts: '2026-09-09T09:03:00Z', model_execution: SAID, historical_terminal: terminal },
    ]);
    try {
        await fx.instance.refreshHistory({ revision: 1 });
        fx.instance.hydrateStateSnapshot({ active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }, Infinity, 2);
        await settle();
        const [carded, bare] = bubbles(fx);
        assert.match(fx.meta('carded'), MARK);
        assert.equal(carded.querySelector('.msg-retried'), null, 'its card says it');
        assert.equal(fx.card('bare'), null, 'a bare turn shows no card');
        assert.ok(bare.querySelector('.msg-retried'), 'so its reply says it');
        assert.equal(said(fx, 'carded'), 2, 'one for each turn: the card\'s mark and the bare reply\'s note');
        await fx.instance.refreshHistory({ revision: 2 });
        assert.equal(bubbles(fx).filter((node) => node.querySelector('.msg-retried')).length, 1, 'and a second read adds none');
        assert.equal(markCount(fx.meta('carded')), 1);
    } finally { fx.close(); }
});

test('the note follows its card: a card that said it and then leaves with its bare Done hands the fact to the reply', async () => {
    const fx = makeInstance();
    try {
        const leave = cardedTurn(fx, 'bare');
        replyTo(fx, 'bare');
        assert.equal(said(fx, 'bare'), 1);
        assert.equal(bubbles(fx)[0].querySelector('.msg-retried'), null, 'the reply stays silent while its card says it');
        leave();
        assert.equal(fx.card('bare'), null, 'the bare card left with its wait');
        assert.equal(bubbles(fx)[0].querySelector('.msg-retried')?.textContent, WORDS, 'the fact stays in view, on the reply');
        fx.done('bare', { task_attempt: 1, model_execution: SAID });
        await settle();
        assert.equal(bubbles(fx).filter((node) => node.querySelector('.msg-retried')).length, 1, 'once, after Done too');
    } finally { fx.close(); }
});

/* --- the repeat said after the reply: a bare reply takes it by its own attempt, exact or not at all --- */

let revisionTick = 0;
const nextRevision = () => { revisionTick += 1; return `2026-12-11T11:${String(Math.floor(revisionTick / 60)).padStart(2, '0')}:${String(revisionTick % 60).padStart(2, '0')}Z`; };
// The terminal reply as the host sends it once it names the attempt (numbered 0 included); `attempt: undefined` is today's wire.
const terminalReply = (fx, id, attempt, words = 'The answer.', extra = {}) => fx.handlers.get('chat')({ chat_id: 1, task_id: id, role: 'assistant',
    content: words, task_terminal_status: 'completed', ...(attempt === undefined ? {} : { task_attempt: attempt }), model_execution: FULL, ...extra });
// The Done that folded a fact heard while the attempt ran: the host names the physical owner, its ordinal 0 included.
const doneOf = (fx, id, attempt, retried = true, extra = {}) => fx.done(id, { execution_owner: { task_id: id, task_attempt: attempt },
    model_execution: retried ? SAID : FULL, ...extra });
const lateProof = (fx, id, attempt, { outcomeAttempt = attempt, outcomeTask = id, fact = true } = {}) => fx.handlers.get('log')({ chat_id: 1, data: {
    type: 'task_outcome_updated', task_id: id, task_attempt: attempt,
    current_outcome: { task_id: outcomeTask, status: 'completed', task_attempt: outcomeAttempt, outcome_attempt: outcomeAttempt,
        revision: nextRevision(), model_execution: { standard_retry: fact } } } });
// The fixture parses a bubble's markup into childless nodes, so a note drawn with its bubble is read from the markup and one
// added in place from its node.
const noteOf = (node) => {
    const note = node.querySelector('.msg-retried');
    return note ? note.textContent || node.innerHTML.match(/<div class="msg-retried">([^<]*)<\/div>/)?.[1] || '' : null;
};
const replyOf = (fx, words) => bubbles(fx).find((node) => node.innerHTML.includes(words));
const notes = (fx, ...words) => words.map((text) => noteOf(replyOf(fx, text)));

test('a repeat said after a bare reply reaches it by the reply\'s own attempt, from its Done and from a late outcome', async () => {
    const fx = makeInstance();
    try {
        await fx.instance.refreshHistory({ revision: 1 });
        terminalReply(fx, 'done0', 0, 'Answer of Done.');
        terminalReply(fx, 'late0', 0, 'Answer of the late outcome.');
        terminalReply(fx, 'calm0', 0, 'Answer of a calm turn.');
        assert.deepEqual(notes(fx, 'Answer of Done.', 'Answer of the late outcome.', 'Answer of a calm turn.'), [null, null, null]);
        assert.equal(fx.card('done0'), null, 'a bare turn shows no card');

        doneOf(fx, 'done0', 0);  // the first carrier: the fact the attempt heard while it ran
        doneOf(fx, 'late0', 0, false);
        doneOf(fx, 'calm0', 0, false);
        await settle();
        assert.deepEqual(notes(fx, 'Answer of Done.', 'Answer of the late outcome.', 'Answer of a calm turn.'), [WORDS, null, null]);

        lateProof(fx, 'late0', 0);  // the second: the fact the attempt heard after it ended
        await settle();
        assert.deepEqual(notes(fx, 'Answer of Done.', 'Answer of the late outcome.', 'Answer of a calm turn.'), [WORDS, WORDS, null]);
        assert.equal(fx.card('late0'), null, 'and still no card was made for the fact');

        // Heard again, on either road: still one note each.
        doneOf(fx, 'done0', 0);
        lateProof(fx, 'late0', 0);
        lateProof(fx, 'done0', 0);
        await settle();
        assert.equal(bubbles(fx).reduce((sum, node) => sum + node.querySelectorAll('.msg-retried').length, 0), 2);
    } finally { fx.close(); }
});

test('a late proof reaches no reply of a neighbouring attempt, and a reply that names no attempt takes none', async () => {
    const fx = makeInstance();
    try {
        await fx.instance.refreshHistory({ revision: 1 });
        // One task, two attempts, each ending in its own reply; the first attempt is numbered 0.
        terminalReply(fx, 'two', 0, 'First attempt answer.');
        terminalReply(fx, 'two', 1, 'Second attempt answer.');
        terminalReply(fx, 'nameless', undefined, 'Answer that names no attempt.');  // today's wire: no ordinal on the reply
        terminalReply(fx, 'other', 0, 'Answer of another task.');
        lateProof(fx, 'two', 0);
        await settle();
        assert.deepEqual(notes(fx, 'First attempt answer.', 'Second attempt answer.', 'Answer of another task.'), [WORDS, null, null],
            'attempt 0 says it of itself, and of nothing next to it');
        lateProof(fx, 'two', 2);
        await settle();
        assert.deepEqual(notes(fx, 'First attempt answer.', 'Second attempt answer.'), [WORDS, null], 'an attempt no reply names takes nobody\'s');
        lateProof(fx, 'two', 1);
        await settle();
        assert.deepEqual(notes(fx, 'First attempt answer.', 'Second attempt answer.'), [WORDS, WORDS], 'attempt 1 says it of its own reply');

        // Nothing is guessed from the text, the time or an absence: a reply with no ordinal is no one attempt's.
        doneOf(fx, 'nameless', 0);
        lateProof(fx, 'nameless', 0);
        await settle();
        assert.equal(noteOf(replyOf(fx, 'Answer that names no attempt.')), null, 'it is not 0 because nothing else says otherwise');
        assert.equal(noteOf(replyOf(fx, 'Answer of another task.')), null, 'another task\'s reply never takes this one\'s');
    } finally { fx.close(); }
});

test('a late proof is exact task and attempt, strict true, and is read the same whichever of the reply and the proof came first', async () => {
    const fx = makeInstance();
    try {
        await fx.instance.refreshHistory({ revision: 1 });
        terminalReply(fx, 'x', 0, 'Reply of x.');
        for (const wrong of [
            { outcomeAttempt: 1 },                                                       // the event and its outcome name different attempts
            { outcomeTask: 'y' },                                                        // the outcome is another task's
            { fact: 'true' }, { fact: 1 }, { fact: false },                              // no strict true
        ]) lateProof(fx, 'x', 0, wrong);
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_outcome_updated', task_id: 'x',                    // no attempt at all
            current_outcome: { task_id: 'x', status: 'completed', revision: nextRevision(), model_execution: { standard_retry: true } } } });
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_done', task_id: 'x', status: 'completed', task_attempt: -1,  // not an ordinal
            model_execution: SAID } });
        fx.handlers.get('log')({ chat_id: 1, data: { type: 'task_done', task_id: 'x', status: 'completed', task_attempt: 0,  // a card's word, not the host's
            model_execution: { ...FULL, standard_retry: 'true' } } });
        await settle();
        assert.equal(noteOf(replyOf(fx, 'Reply of x.')), null, 'none of those proves the repeat of attempt 0');

        // The proof comes first, the reply after it: the reply is drawn with its note, and a re-read of its row keeps one.
        lateProof(fx, 'later', 0);
        await settle();
        terminalReply(fx, 'later', 0, 'Reply that came after its proof.');
        assert.equal(noteOf(replyOf(fx, 'Reply that came after its proof.')), WORDS);
        terminalReply(fx, 'later', 0, 'Reply that came after its proof.');
        assert.equal(replyOf(fx, 'Reply that came after its proof.').querySelectorAll('.msg-retried').length, 1);
    } finally { fx.close(); }
});

test('a reply read from history names its attempt in place, takes a proof heard earlier, and a later read never takes it back', async () => {
    const row = { history_id: 'n1', history_position: 1, task_id: 'hist0', role: 'assistant', text: 'Answer read from history.', ts: '2026-09-09T09:02:00Z' };
    const rows = [row];
    const fx = makeInstance(rows);
    try {
        lateProof(fx, 'hist0', 0);  // heard on the socket before the page drew that row
        await fx.instance.refreshHistory({ revision: 1 });
        assert.equal(noteOf(replyOf(fx, 'Answer read from history.')), null, 'a row that names no attempt is no attempt\'s');
        rows[0] = { ...row, task_attempt: 0 };  // the stored row numbered by the host
        await fx.instance.refreshHistory({ revision: 2 });
        assert.equal(bubbles(fx).length, 1, 'the same bubble');
        assert.equal(noteOf(replyOf(fx, 'Answer read from history.')), WORDS, 'it named its attempt in place and took the proof of that attempt');
        rows[0] = { ...row, task_attempt: 0, model_execution: FULL };
        await fx.instance.refreshHistory({ revision: 3 });
        assert.equal(replyOf(fx, 'Answer read from history.').querySelectorAll('.msg-retried').length, 1, 'a read that lacks the fact takes nothing back');
    } finally { fx.close(); }
});

test('a history row that joins the current outcome of its own attempt says the repeat on its reply, another attempt\'s outcome does not', async () => {
    const outcome = (attempt) => ({ task_id: 'o', status: 'completed', task_attempt: attempt, outcome_attempt: attempt, revision: '2026-12-11T10:00:30Z',
        model_execution: { standard_retry: true } });
    const rows = [
        { history_id: 'o1', history_position: 1, task_id: 'o', role: 'assistant', text: 'Reply of its own outcome.', ts: '2026-09-09T09:02:00Z', task_attempt: 0, current_outcome: outcome(0) },
        { history_id: 'o2', history_position: 2, task_id: 'o', role: 'assistant', text: 'Reply beside another attempt\'s outcome.', ts: '2026-09-09T09:03:00Z', task_attempt: 1, current_outcome: outcome(0) },
        { history_id: 'o3', history_position: 3, task_id: 'o', role: 'assistant', text: 'Reply that names no attempt.', ts: '2026-09-09T09:04:00Z', current_outcome: outcome(0) },
    ];
    const fx = makeInstance(rows);
    try {
        await fx.instance.refreshHistory({ revision: 1 });
        assert.deepEqual(notes(fx, 'Reply of its own outcome.', 'Reply beside another attempt\'s outcome.', 'Reply that names no attempt.'), [WORDS, null, null]);
        assert.equal(fx.card('o'), null);
    } finally { fx.close(); }
});

// A direct turn whose card is on screen (an open wait is what shows one with no work of its own) saying the repeat of attempt 1.
function cardedTurn(fx, id) {
    const direct = { activity_id: id, chat_id: 1, kind: 'direct_chat', phase: 'thinking', task_attempt: 1 };
    const publish = (n) => fx.instance.hydrateStateSnapshot({ active_chat_activities: [direct], active_chat_activities_complete: true, supervisor_ready: true,
        ...projection(1, [work(direct, { lead: lead(), processing: { choice: '', last: ROUTINE, standard_retry: true } })], room('working')) }, Infinity, n);
    publish(1);
    fx.handlers.get('chat')(wait({ task_id: id }));
    publish(2);
    assert.match(fx.meta(id), MARK, 'the live card says it');
    return () => fx.handlers.get('chat')(wait({ task_id: id, revision: 2, state: 'resolved', resolution: 'quota_restored' }));
}

test('a numbered reply whose card says the repeat stays silent through its Done and a late outcome: one mark per work', async () => {
    const fx = makeInstance();
    try {
        cardedTurn(fx, 'carded');
        terminalReply(fx, 'carded', 1, 'Answer under its card.');
        doneOf(fx, 'carded', 1);
        lateProof(fx, 'carded', 1);
        await settle();
        assert.equal(noteOf(replyOf(fx, 'Answer under its card.')), null, 'the card says it, the reply does not');
        assert.equal(said(fx, 'carded'), 1, 'one mark per work');
        // The card is on screen at another attempt: it says nothing of attempt 0, whose reply says its own.
        terminalReply(fx, 'carded', 0, 'Answer of the attempt before.');
        lateProof(fx, 'carded', 0);
        await settle();
        assert.equal(noteOf(replyOf(fx, 'Answer of the attempt before.')), WORDS, 'a card shows one attempt; an older one\'s reply says its own');
        assert.equal(noteOf(replyOf(fx, 'Answer under its card.')), null);
    } finally { fx.close(); }
});

test('the fact stays in view when the card leaves: the reply that names its attempt says it from its Done', async () => {
    const fx = makeInstance();
    try {
        const leave = cardedTurn(fx, 'leaving');
        terminalReply(fx, 'leaving', 1, 'Answer of the leaving turn.', { task_terminal_status: undefined });  // sent before its Done
        assert.equal(said(fx, 'leaving'), 1, 'the card says it');
        leave();
        assert.equal(fx.card('leaving'), null, 'the card left with its wait');
        doneOf(fx, 'leaving', 1);
        await settle();
        assert.equal(noteOf(replyOf(fx, 'Answer of the leaving turn.')), WORDS, 'the reply says it now');
        assert.equal(said(fx, 'leaving'), 1, 'still one');
    } finally { fx.close(); }
});

// A census row's ordinal is its queue's, not its executor's (work_contracts.py queue_attempt; terminal_time.py
// captured_task_attempt): the first direct turn is queue 1 while the host names its physical attempt 0. The live fact names
// its own attempt as `processing.task_attempt` (0 is one), and nothing else numbers the live mark.
test('the live mark names its own attempt: queue 1 with `processing.task_attempt` 0 keeps one mark through the terminal 0', async () => {
    for (const order of ['reply first', 'Done first']) {
        const fx = makeInstance();
        try {
            fx.progress('qd');
            fx.withWork([{ activity_id: 'qd', chat_id: 1, kind: 'direct_chat', phase: 'thinking', task_attempt: 1 }],  // the queue's ordinal
                () => ({ lead: lead(), processing: { choice: '', last: ROUTINE, standard_retry: true, task_attempt: 0 } }));
            assert.match(fx.meta('qd'), MARK, 'the card says it while the turn runs');
            const reply = () => terminalReply(fx, 'qd', 0, 'Answer of the first direct turn.');
            const done = () => doneOf(fx, 'qd', 0);
            if (order === 'reply first') { reply(); done(); } else { done(); reply(); }
            await settle();
            assert.equal(markCount(fx.meta('qd')), 1, `${order}: the card still says it`);
            assert.equal(noteOf(replyOf(fx, 'Answer of the first direct turn.')), null, `${order}: the reply stays silent while its card says it`);
            assert.equal(said(fx, 'qd'), 1, `${order}: one mark per work`);
            lateProof(fx, 'qd', 0);
            await settle();
            assert.equal(said(fx, 'qd'), 1, `${order}: and a late proof of the same attempt adds none`);
        } finally { fx.close(); }
    }
});

test('a published fact is bound to its own number: the attempt before does not mark the one that follows', async () => {
    const fx = makeInstance();
    try {
        fx.progress('nb');
        const publish = (queue, processing) => fx.withWork([{ activity_id: 'nb', chat_id: 1, kind: 'managed_task', phase: 'working', task_attempt: queue }],
            () => ({ lead: lead(), processing }));
        const first = { choice: '', last: ROUTINE, standard_retry: true, task_attempt: 1 };
        publish(1, first);
        assert.match(fx.meta('nb'), MARK, 'attempt 1 repeated on Standard, and its card says it');
        fx.done('nb', { task_attempt: 1, model_execution: FULL });
        fx.done('nb', { task_attempt: 2, model_execution: FULL });  // attempt 2 ends without a repeat: the card shows it
        await settle();
        assert.doesNotMatch(fx.meta('nb'), /Retried/, 'the next attempt inherits nothing');
        // The work still publishes the last call it made, which was attempt 1's, and its queue now reads 2.
        publish(2, first);
        assert.doesNotMatch(fx.meta('nb'), /Retried/, 'a fact of the attempt before is bound to that attempt, not to the queue\'s ordinal');
        publish(2, { ...first, task_attempt: 2 });
        assert.match(fx.meta('nb'), MARK, 'the attempt that repeated says its own');
        assert.equal(markCount(fx.meta('nb')), 1);
        publish(2, first);  // the older attempt's fact heard again replaces nothing
        assert.equal(markCount(fx.meta('nb')), 1, 'and an older number never takes the mark back');
    } finally { fx.close(); }
});

// A card that moves reads the replies of its own task: nothing before the room proved any reply, then one addressed read,
// never the whole column.
test('a moving card reads only its own task\'s replies, and nothing in a room where no reply proves a repeat', () => {
    const env = installDom(async () => ({ ok: true, json: async () => ({}) }));
    try {
        const asked = [];
        const bubbles = [];
        const feed = { querySelectorAll: (selector) => { asked.push(selector);
            return bubbles.filter((node) => selector.includes(`[data-task-id="${node.dataset.taskId}"]`)); } };
        const cards = new Map();
        const retryNotes = createRetryNotes({ cards, cardShown: () => true, feed });
        const reply = (taskId, row) => {
            const node = globalThis.document.createElement('div');
            node.className = 'chat-bubble assistant';
            node.dataset.taskId = taskId;
            retryNotes.html(node, 'assistant', false, { reply: row });
            bubbles.push(node);
            return node;
        };
        // Any number of lookups (or none, from an index), each of one task's rows.
        const only = (id) => asked.every((selector) => selector.includes(`[data-task-id="${id}"]`));
        const calm = reply('t2', { task_attempt: 0, model_execution: FULL });
        assert.equal(retryNotes.follow('t2'), false);
        assert.deepEqual(asked, [], 'no reply of the room proves a repeat');

        const own = reply('t1', { task_attempt: 0, model_execution: { standard_retry: true } });
        cards.set('t1', { cardAttempt: 0, standardRetry: { attempt: 0 } });
        assert.equal(retryNotes.follow('t1'), false, 'its card says it: nothing to change');
        assert.ok(only('t1'));
        cards.delete('t1');
        assert.equal(retryNotes.follow('t1'), true);
        assert.ok(only('t1'));
        assert.equal(own.querySelectorAll('.msg-retried').length, 1, 'the reply says it once the card does not');
        assert.equal(calm.querySelectorAll('.msg-retried').length, 0);

        // The host's word reads that task's rows alone, and a hostile id cannot reach another's.
        const done = (id) => ({ type: 'task_done', task_id: id, model_execution: { standard_retry: true }, execution_owner: { task_id: id, task_attempt: 0 } });
        asked.length = 0;
        assert.equal(retryNotes.heard(done('t2')), true);
        assert.ok(only('t2'));
        assert.equal(calm.querySelectorAll('.msg-retried').length, 1);
        asked.length = 0;
        retryNotes.heard(done('a"]b'));
        assert.ok(only('a\\"]b'), 'the id stays quoted inside the selector');
        asked.length = 0;
        for (const frame of [{ type: 'task_done', task_id: 'x' }, { type: 'tool_call', task_id: 'x' }, { type: 'task_outcome_updated', task_id: 'x' }, null, {}]) retryNotes.heard(frame);
        assert.deepEqual(asked, [], 'a frame that says no repeat reads nothing');
    } finally { restoreDom(env.prior); }
});

// A log frame's own write, card and replies alike, goes through the room's stable-viewport seam; a frame with nothing new
// to paint never reaches it, and none makes a card.
test('a log frame paints the card and the replies of its attempt in one stable-viewport write, once', () => {
    const env = installDom(async () => ({ ok: true, json: async () => ({}) }));
    try {
        const writes = [];
        let inside = false;
        const node = globalThis.document.createElement('div');
        node.className = 'chat-bubble assistant';
        node.dataset.taskId = 't1';
        node.dataset.taskAttempt = '0';
        const ending = { attempt: 0, rank: 5, lifecycle: 'completed', time: 1 };
        const painted = [];
        const card = { cardAttempt: 0, replayedEnding: ending, modelExecution: FULL, paintMeta: () => painted.push(inside) };
        const cards = new Map([['t1', card], ['next', { cardAttempt: 1, paintMeta: () => assert.fail('another attempt is not painted') }]]);
        const retryNotes = createRetryNotes({ cards, cardShown: () => false, feed: { querySelectorAll: (selector) =>
            (selector.includes('[data-task-id="t1"]') ? [node] : []) },
            onDomWrite: (write) => { writes.push('write'); inside = true; try { return write(); } finally { inside = false; } } });
        const done = (id) => ({ type: 'task_done', task_id: id, model_execution: { standard_retry: true }, execution_owner: { task_id: id, task_attempt: 0 } });
        for (const frame of [{ type: 'task_done', task_id: 'x' }, { type: 'tool_call', task_id: 'x' }, null, {}, done('next'), done('nocard')]) retryNotes.heard(frame);
        assert.deepEqual(writes, [], 'no repeat, another attempt, or nothing mounted: no viewport work');
        retryNotes.heard(done('t1'));
        retryNotes.heard(done('t1'));
        assert.deepEqual(writes, ['write'], 'said again it is not written again');
        assert.deepEqual(painted, [true], 'the card paints inside that write');
        assert.equal(node.querySelectorAll('.msg-retried').length, 1);
        assert.deepEqual([card.replayedEnding, card.modelExecution], [ending, FULL], 'the ending and the receipt stay');
        assert.deepEqual([...cards.keys()], ['t1', 'next'], 'and no card was made');
    } finally { restoreDom(env.prior); }
});

// A legacy review's late result as the host sends it: its attempt only on the outcome it revises, unless the frame numbers itself.
const legacyProof = (id, outcomeAttempt, frameAttempt) => ({ type: 'review_late_result', task_id: id, surface: 'result', record_id: `rec-${id}`,
    subject_sha: 'sha', status: 'settled', aggregate: 'PASS', ts: nextRevision(), ...(frameAttempt === undefined ? {} : { task_attempt: frameAttempt }),
    current_outcome: { task_id: id, status: 'completed', ...(outcomeAttempt === undefined ? {} : { task_attempt: outcomeAttempt }),
        revision: nextRevision(), model_execution: { standard_retry: true } } });

// A proof is accepted when it makes its task followed: the replies of that task are read, once.
function readingNotes() {
    const asked = [];
    const retryNotes = createRetryNotes({ feed: { querySelectorAll: (selector) => { asked.push(selector); return []; } } });
    return { retryNotes, asked, reads: (frame) => { asked.length = 0; retryNotes.heard(frame); return asked.length; } };
}

test('a legacy review\'s late result proves the repeat of the attempt its outcome names, and of none when the frame names another or no attempt is named', () => {
    const { reads } = readingNotes();
    assert.equal(reads(legacyProof('a', 0)), 1, 'its ordinal only inside the outcome is the real envelope');
    assert.equal(reads(legacyProof('b', 0, 0)), 1, 'a frame that numbers the same attempt agrees');
    assert.equal(reads(legacyProof('c', 0, 1)), 0, 'a frame that numbers another attempt than its outcome proves nothing');
    assert.equal(reads(legacyProof('d', undefined)), 0, 'no ordinal anywhere: none is guessed');
    assert.equal(reads(legacyProof('e', undefined, 0)), 0, 'a frame\'s own ordinal does not number an outcome that names none');
    const foreign = legacyProof('f', 0);
    foreign.current_outcome.task_id = 'other';
    assert.equal(reads(foreign), 0, 'another task\'s outcome');
});

// What a reply proved lives on the reply; only a proof no reply has met yet is buffered, under one bound for the room.
test('a mounted reply keeps its proof past any number of unmatched ones; the unmatched are bounded, exact and used once', () => {
    const env = installDom(async () => ({ ok: true, json: async () => ({}) }));
    try {
        const nodes = [];
        const feed = { querySelectorAll: (selector) => nodes.filter((node) => selector.includes(`[data-task-id="${node.dataset.taskId}"]`)) };
        const cards = new Map();
        let shown = true;
        const retryNotes = createRetryNotes({ cards, cardShown: () => shown, feed });
        const reply = (taskId, attempt = 0) => {
            const node = globalThis.document.createElement('div');
            node.className = 'chat-bubble assistant';
            node.dataset.taskId = taskId;
            retryNotes.sync(node, 'assistant', false, { reply: { task_id: taskId, task_attempt: attempt } });
            nodes.push(node);
            return node;
        };
        const count = (node) => node.querySelectorAll('.msg-retried').length;
        const proof = (id) => retryNotes.heard({ type: 'task_done', task_id: id, model_execution: { standard_retry: true },
            execution_owner: { task_id: id, task_attempt: 0 } });

        const own = reply('own');
        proof('own');
        assert.equal(count(own), 1, 'proved by the socket alone');
        for (let n = 0; n < 40; n += 1) proof(`t${n}`);  // forty proofs whose replies are not drawn: t0…t7 fall out
        cards.set('own', { cardAttempt: 0, standardRetry: { attempt: 0 } });
        retryNotes.follow('own');
        assert.equal(count(own), 0, 'the card that shows the attempt says it');
        shown = false;
        retryNotes.follow('own');
        assert.equal(count(own), 1, 'hidden again: the reply still holds its proof');

        assert.equal(count(reply('t7')), 0, 'past the bound the oldest is gone');
        assert.equal(count(reply('t8')), 1, 'the thirty-two newest wait for their replies');
        assert.equal(count(reply('t39', 1)), 0, 'not the neighbouring attempt');
        assert.equal(count(reply('t39')), 1, 'the exact one');
        assert.equal(count(reply('t39')), 0, 'and it was used once: a later bubble needs its own row or a new word');
    } finally { restoreDom(env.prior); }
});

// A card just drawn from the census holds the live fact of attempt 0 (`processing.task_attempt` 0) before any numbered start or
// Done has told it which attempt it shows. Its mark is attempt 0's: the reply of attempt 1 that proved its own repeat is not
// silenced by it, before or after the card learns what it shows.
test('a card holding attempt 0\'s fact says it for attempt 0\'s reply and never for the next attempt\'s, whether or not it shows an attempt yet', () => {
    const env = installDom(async () => ({ ok: true, json: async () => ({}) }));
    try {
        const nodes = [];
        const feed = { querySelectorAll: (selector) => nodes.filter((node) => selector.includes(`[data-task-id="${node.dataset.taskId}"]`)) };
        const card = { standardRetry: { attempt: 0 } };  // drawn from the census: its fact is attempt 0's, it shows no attempt yet
        const retryNotes = createRetryNotes({ cards: new Map([['t1', card]]), cardShown: () => true, feed });
        const reply = (attempt) => {
            const node = globalThis.document.createElement('div');
            node.className = 'chat-bubble assistant';
            node.dataset.taskId = 't1';
            const markup = retryNotes.html(node, 'assistant', false, { reply: { task_id: 't1', task_attempt: attempt, model_execution: { standard_retry: true } } });
            if (markup) {  // the bubble is drawn with the markup the notes gave it
                const note = globalThis.document.createElement('div');
                note.className = 'msg-retried';
                node.append(note);
            }
            nodes.push(node);
            return { node, markup };
        };
        const before = reply(0), next = reply(1);
        assert.equal(before.markup, '', 'the card says attempt 0\'s fact: attempt 0\'s reply stays silent');
        assert.match(next.markup, /msg-retried/, 'the card holds another attempt\'s fact: attempt 1\'s reply says its own');
        assert.equal(retryNotes.follow('t1'), false, 'the card moved and nothing changed');
        assert.equal(before.node.querySelectorAll('.msg-retried').length, 0);

        // It learns it shows attempt 1: it now says nothing of attempt 0, so that reply says its own; attempt 1's still does.
        card.cardAttempt = 1;
        assert.equal(retryNotes.follow('t1'), true);
        assert.equal(before.node.querySelectorAll('.msg-retried').length, 1, 'a card at another attempt gives attempt 0\'s reply its note');
        assert.equal(next.node.querySelectorAll('.msg-retried').length, 1, 'and attempt 1\'s keeps its own: one, not two');
        assert.equal(retryNotes.follow('t1'), false);
    } finally { restoreDom(env.prior); }
});

/* --- Place history (owner-only local reading of an external turn) --- */

const PLACE_WORDS = 'Ouroboros retried on Standard';

test('a Place history row says it once, on the incoming event whose work ran again, and only for strict true', () => {
    const incoming = { role: 'user', sender_label: 'Maya', place_history: { kind: 'message' } };
    assert.deepEqual(historyFactWords({ ...incoming, model_execution: { standard_retry: true } }).slice(0, 1), [PLACE_WORDS]);
    for (const model_execution of [undefined, {}, { standard_retry: false }, { standard_retry: 'true' }, { standard_retry: 1 }]) {
        assert.ok(!historyFactWords({ ...incoming, model_execution }).includes(PLACE_WORDS), JSON.stringify(model_execution));
    }
    // Ouroboros's own replies, receipts and notes are never the anchor, even if a row carried the field.
    for (const role of ['assistant', 'system']) {
        assert.ok(!historyFactWords({ role, place_history: {}, model_execution: { standard_retry: true } }).includes(PLACE_WORDS), role);
    }
    // It names who retried (not the sender), so it is not the card's word and never the sender's own text.
    assert.notEqual(PLACE_WORDS, WORDS);
    assert.ok(PLACE_WORDS.startsWith('Ouroboros'));
});
