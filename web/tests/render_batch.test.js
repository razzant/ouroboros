import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';

import {
    createHistoryControls,
    createHistoryResyncScheduler,
    createLiveCardBound,
    createTimelineAnchors,
    feedIsEmpty,
} from '../modules/chat_render_batch.js';
import { mergePlacedCardRow } from '../modules/chat_row_placement.js';
import { ElementStub } from './chat_dom_fixture.js';

const chatSource = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8');

// Events speak through the page's ordinary notice, a state of a place is shown by the place: a failed read and an inexact
// return are told once per episode, as their own kind, only while the room is the one shown, withdrawn when it is left or
// covered or the episode ends; the fact, its explanation and Retry stay at the feed's older edge while they are true.
function noticeRig(visible = true) {
    const doc = { byId: new Map(), createElement: tag => new ElementStub(tag, doc) };
    const messages = new ElementStub('div', doc);
    messages.isConnected = true;
    const notices = [];
    const state = { visible };
    const controls = createHistoryControls(messages, {
        isVisible: () => state.visible,
        notify: (text, kind) => {
            const notice = { text, kind, disposed: false, dispose() { this.disposed = true; } };
            notices.push(notice);
            return notice;
        },
    });
    const edge = () => messages.querySelector('.chat-load-older');
    const note = () => edge()?.querySelector('.chat-load-older-note');
    return { messages, notices, state, controls, edge, note };
}

test('a failed read is one ordinary notice per episode while its room shows; the edge keeps the fact and Retry', () => {
    const r = noticeRig(false);
    const snapshot = { initialized: true, canOlder: true };
    r.controls.render(snapshot, { gaps: true });
    assert.deepEqual(r.notices, [], 'a gap is a state: it notifies nothing');
    r.controls.render({ ...snapshot, error: new Error('read failed') }, { gaps: true });
    assert.deepEqual(r.notices, [], 'a hidden room spends nothing');
    r.state.visible = true;
    r.controls.showNotice();
    assert.deepEqual(r.notices.map(n => [n.text, n.kind]), [['Some saved history could not be loaded.', 'failed']],
        'the notice names its kind (a failure), and carries no action');
    assert.equal(r.note().textContent, 'Some saved history could not be loaded.', 'the edge says the failure in words');
    assert.equal(r.edge().querySelector('.chat-history-gap').hidden, false, 'with the gap beside it');
    assert.equal(r.controls.olderButton.textContent, 'Retry loading messages', 'and keeps its Retry');
    r.notices[0].dispose();  // the person closes it (or it times out): the fact is still found at the edge
    assert.equal(r.note().textContent, 'Some saved history could not be loaded.');
    // A reconnect begins a read (loading replaces the error) and fails again: the same episode, no news.
    r.controls.beginRecent();
    r.controls.render({ ...snapshot, loading: 'latest' }, {});
    r.controls.endRecent(new Error('read failed again'));
    r.controls.render(snapshot, {});
    r.controls.showNotice();
    assert.equal(r.notices.length, 1, 'once per episode');
    // Leaving or a cover withdraws a shown notice; the room shown again owes nothing already told.
    r.controls.endRecent();
    r.controls.render(snapshot, { complete: true });
    r.controls.render({ ...snapshot, error: new Error('failed later') }, {});
    assert.equal(r.notices.length, 2, 'a read that succeeded ended the episode: a new failure is news');
    r.controls.hideNotice();
    assert.equal(r.notices[1].disposed, true, 'left or covered: withdrawn');
    r.controls.showNotice();
    assert.equal(r.notices.length, 2, 'told once in this episode');
    r.controls.render({ ...snapshot, canOlder: false }, { complete: true });
    assert.equal(r.note().textContent, 'Beginning of saved history');
    r.controls.destroy();
});

test('an inexact return is plain news told once; its explanation stays at the edge while true; states never notify', () => {
    const r = noticeRig();
    const snapshot = { initialized: true, canOlder: false };
    r.controls.render(snapshot, { complete: true }, true);
    assert.deepEqual(r.notices.map(n => [n.text, n.kind]), [['Saved position could not be restored exactly.', 'approximate']]);
    r.notices[0].dispose();
    r.controls.render(snapshot, { complete: true }, true);
    assert.equal(r.notices.length, 1);
    assert.match(r.note().textContent, /^Saved position could not be restored exactly\./,
        'after the notice is gone the edge still says why the place moved');
    r.controls.render(snapshot, { complete: true }, false);
    assert.equal(r.note().textContent, 'Beginning of saved history');
    const migrating = Object.assign(new Error('importing'), { status: 503, body: { reason_code: 'migrating' } });
    r.controls.render({ ...snapshot, error: migrating }, { gaps: true });
    assert.equal(r.notices.length, 1, 'an upgrade is a state of the place');
    assert.equal(r.note().textContent, 'Saved history is being upgraded…');
    const gap = r.edge().querySelector('.chat-history-gap');
    assert.deepEqual([gap.hidden, gap.textContent], [false, 'Some saved history is not loaded. Shown messages may have gaps.'],
        'the gap stands beside it');
});

test('a failure turning into an upgrade ends its episode; the room\'s other notices leave with it', () => {
    const r = noticeRig();
    const snapshot = { initialized: true, canOlder: true };
    r.controls.render({ ...snapshot, error: new Error('read failed') }, {});
    assert.equal(r.notices.length, 1);
    const migrating = Object.assign(new Error('importing'), { status: 503, body: { reason_code: 'migrating' } });
    r.controls.render({ ...snapshot, error: migrating }, {});
    assert.equal(r.notices[0].disposed, true, 'an upgrade is no failure: the failure\'s notice ends');
    r.state.visible = false;
    r.controls.render({ ...snapshot, error: new Error('read failed') }, {});
    r.controls.render({ ...snapshot, error: migrating }, {});
    r.state.visible = true;
    r.controls.showNotice();
    assert.equal(r.notices.length, 1, 'a hidden room keeps no stale failure for its return');
    // Another notice of the room (the archive's restore, Main's Panic list) is withdrawn by the same call.
    const hidden = [];
    const other = { owed: true, announce() { this.owed = false; }, hide() { hidden.push('hide'); } };
    const doc = { byId: new Map(), createElement: tag => new ElementStub(tag, doc) };
    const messages = new ElementStub('div', doc);
    messages.isConnected = true;
    const controls = createHistoryControls(messages, { notify: () => ({ dispose() {} }), others: [other], isVisible: () => true });
    controls.render(snapshot, { complete: true });
    assert.equal(other.owed, false, 'announced while the room shows');
    controls.hideNotice();
    assert.deepEqual(hidden, ['hide']);
});

test('a room tells its history gap at the edge it concerns, never as a notice over its newest rows (U021)', () => {
    const r = noticeRig();
    r.controls.render({ initialized: true, canOlder: true }, { gaps: true });
    r.controls.showNotice();
    assert.deepEqual(r.notices, [], 'the room raises no notice for a gap');
    assert.equal(r.messages.children[0].classList.contains('chat-load-older'), true, 'the fact heads the loaded window');
    assert.match(r.note().textContent, /may have gaps/);
    r.controls.destroy();
});

test('history chrome shares one control and derives completeness from physical coverage', () => {
    const doc = { byId: new Map(), createElement: (tag) => new ElementStub(tag, doc) };
    const messages = new ElementStub('div', doc);
    messages.isConnected = true;
    const controls = createHistoryControls(messages);
    assert.equal('newerButton' in controls, false);
    const snapshot = { initialized: true, canOlder: true, canNewer: true,
        olderExhausted: false, loading: '', error: null };
    assert.equal(controls.render(snapshot).complete, false);
    assert.equal(controls.olderButton.textContent, 'Load more history');
    assert.deepEqual(messages.children.map((node) => node.className), ['chat-load-older']);
    assert.equal(messages.querySelector('.chat-load-newer'), null);
    // Conversation is all here, but this gesture still owes the last portions of its narration.
    controls.render({ ...snapshot, loading: 'older' }, { complete: true, gaps: false });
    assert.equal(controls.olderButton.disabled, true);
    assert.equal(messages.querySelector('.chat-load-older-note').hidden, true, 'no Beginning beside its own continuation');
    const exhausted = { ...snapshot, canOlder: false, canNewer: false, olderExhausted: true };
    assert.equal(controls.render(exhausted, { complete: false, gaps: true }).complete, false,
        'EOF cannot certify physical coverage');
    assert.equal(controls.render(exhausted, { complete: true, gaps: false }).complete, true);
    assert.deepEqual(messages.children.map((node) => node.className), ['chat-load-older']);
    assert.equal(messages.querySelector('.chat-load-older')
        .querySelector('.chat-load-older-note').textContent, 'Beginning of saved history');
    assert.equal(controls.olderButton.hidden, true);
});

test('at its older end a grown room offers the way on, a chain a navigation began does not', () => {
    const doc = { byId: new Map(), createElement: (tag) => new ElementStub(tag, doc) };
    const messages = new ElementStub('div', doc);
    messages.isConnected = true;
    const controls = createHistoryControls(messages);
    const exhausted = { initialized: true, canOlder: false, canNewer: false, olderExhausted: true, loading: '', error: null };
    controls.render(exhausted, { horizonGap: true });
    assert.equal(controls.olderButton.hidden, false, 'a grown room re-anchors to the present from here');
    controls.render({ ...exhausted, away: true }, { horizonGap: true });
    assert.equal(controls.olderButton.hidden, true, 'a page around a task never sends Load more to the present');
});

test('the empty-Main greeting and the reconnect notice are chrome: a read over them still shows its loading and failure', () => {
    const doc = { byId: new Map(), createElement: (tag) => new ElementStub(tag, doc) };
    const messages = new ElementStub('div', doc);
    messages.isConnected = true;
    const controls = createHistoryControls(messages);
    const node = (className) => { const element = doc.createElement('div'); element.className = className; return element; };
    messages.appendChild(node('chat-bubble assistant typing-bubble'));
    messages.appendChild(node('chat-empty-welcome'));
    const notice = node('chat-bubble system');
    notice.dataset.ephemeral = '1';
    messages.appendChild(notice);
    assert.equal(feedIsEmpty(messages), true);
    assert.equal(controls.beginRecent(), true);
    controls.render({ initialized: false }, { gaps: true });
    assert.equal(controls.olderButton.textContent, 'Loading saved history…');
    assert.equal(messages.querySelector('.chat-load-older').querySelector('.chat-load-older-note').hidden, true);
    controls.endRecent(new Error('offline'));
    assert.equal(controls.recentFailed(), true);
    controls.endRecent();
    messages.appendChild(node('chat-bubble assistant'));
    assert.equal(feedIsEmpty(messages), false);
    assert.equal(controls.beginRecent(), false, 'a painted transcript gets no loading chrome');
});

test('a migrating store is waiting for ↓, never a failed read, also while its automatic retry is out', () => {
    const doc = { byId: new Map(), createElement: (tag) => new ElementStub(tag, doc) };
    const messages = new ElementStub('div', doc);
    messages.isConnected = true;
    const controls = createHistoryControls(messages);
    const migrating = Object.assign(new Error('importing'), { status: 503, body: { reason_code: 'migrating' } });
    const snapshot = { initialized: true, canOlder: true };
    const facts = (state = snapshot) => { const { waiting, failed } = controls.render(state); return { waiting, failed }; };
    controls.endRecent(migrating);
    assert.equal(controls.recentFailed(), false);
    assert.deepEqual(facts(), { waiting: true, failed: false });
    assert.equal(controls.beginRecent(), true);
    assert.deepEqual(facts(), { waiting: true, failed: false }, 'the read that asks again still waits');
    controls.endRecent(new Error('offline'));
    assert.equal(controls.recentFailed(), true);
    assert.deepEqual(facts(), { waiting: false, failed: true }, 'an ordinary failure is one');
    controls.endRecent();
    assert.deepEqual(facts({ ...snapshot, error: migrating, retryDirection: 'latest' }), { waiting: true, failed: false },
        '↓\'s own read refused by the upgrade waits too');
    assert.deepEqual(facts({ ...snapshot, error: new Error('offline'), retryDirection: 'latest' }), { waiting: false, failed: true });
    controls.endRecent(new Error('cut short'), true);  // a partial read's note heads the edge
    assert.deepEqual(facts({ ...snapshot, error: migrating, retryDirection: 'latest' }), { waiting: true, failed: false },
        '↓\'s own read refused by the upgrade waits, whichever note heads the edge');
    controls.endRecent(new Error('offline'));
    assert.deepEqual(facts({ ...snapshot, error: migrating, retryDirection: 'latest' }), { waiting: false, failed: true },
        'an earlier refusal never hides the room\'s later ordinary failure');
});

// ─────────────── sticky hydration / replay contracts ──────────────────────

test('sticky single-flight never swallows the post-completion resync', () => {
    // [GPT#12 + Fable#1] scheduleHistorySync (700ms debounce after task
    // completion) must do a REAL fetch — a lost task_done is healed only by
    // refetching — so it reads through the pager (what arrived since the newest
    // read, else the newest page; chat_history_arrivals.test.js), never the
    // sticky awaitInitialHydration shortcut.
    const fn = chatSource.slice(
        chatSource.indexOf('function scheduleHistorySync('),
        chatSource.indexOf('function applyLiveCardState('),
    );
    // A fresh pager read carrying the reason its first asker gave (`...tags` first; the caller may add its own
    // currency guard after it), never the sticky hydration or the newest read directly. Behaviour:
    // chat_history_arrivals.test.js 'a card finish takes one read of what arrived' (real 700 ms debounce, reason 'settled').
    assert.match(fn, /run: tags => historyPager\.read\(\{ \.\.\.tags[,} ]/);
    assert.doesNotMatch(fn, /awaitInitialHydration|syncHistory\(/);
    // The pager owns recovery reads too. chat_reconnect_history.test.js drives first open, loss and return
    // through the real socket handlers and counts the resulting whole reads, including when one is outstanding.
    const boundary = chatSource.match(/createRoomHistoryReturn\(\{[^;]+\}\)/)?.[0];
    assert.ok(boundary?.includes('historyPager.read('));
    assert.doesNotMatch(boundary, /syncHistory\(/);
    // Every failed sync resets the sticky promise, which the room's profile lifecycle holds (chat_preview.js).
    assert.ok((chatSource.match(/roomProfile\.resetInitialHydration\(\);/g) || []).length >= 3);
});

// ──────────── replay-time resync suppression (double-fetch fix) ────────────

function makeFakeTimers() {
    const pending = [];
    return {
        pending,
        setTimer(fn, ms) {
            const id = { fn, ms };
            pending.push(id);
            return id;
        },
        clearTimer(id) {
            const i = pending.indexOf(id);
            if (i !== -1) pending.splice(i, 1);
        },
        fire() {
            const jobs = pending.splice(0);
            for (const job of jobs) job.fn();
        },
    };
}

test('a finished transition during a history replay does NOT schedule the resync', () => {
    const timers = makeFakeTimers();
    let runs = 0;
    let replayActive = true;
    const scheduler = createHistoryResyncScheduler({
        isReplayActive: () => replayActive,
        run: () => { runs += 1; },
        setTimer: timers.setTimer,
        clearTimer: timers.clearTimer,
    });
    assert.equal(scheduler.schedule(), false);
    assert.equal(timers.pending.length, 0);
    timers.fire();
    assert.equal(runs, 0);
    // The suppression is not sticky: the same scheduler works once the replay ends.
    replayActive = false;
    assert.equal(scheduler.schedule(), true);
});

test('a LIVE finished transition (outside a replay) schedules a real 700ms resync', () => {
    const timers = makeFakeTimers();
    let runs = 0;
    const scheduler = createHistoryResyncScheduler({
        isReplayActive: () => false,
        run: () => { runs += 1; },
        setTimer: timers.setTimer,
        clearTimer: timers.clearTimer,
    });
    assert.equal(scheduler.schedule(), true);
    assert.equal(timers.pending.length, 1);
    assert.equal(timers.pending[0].ms, 700);
    // Re-scheduling debounces: the previous timer is replaced, not stacked.
    scheduler.schedule();
    assert.equal(timers.pending.length, 1);
    timers.fire();
    assert.equal(runs, 1);
    // cancel() (instance destroy) clears a pending resync.
    scheduler.schedule();
    scheduler.cancel();
    assert.equal(timers.pending.length, 0);
});

test('the live-card bound arms past the cap relative to the last rebuild', () => {
    const bound = createLiveCardBound(200);
    assert.equal(bound.isArmed(), false);
    bound.observe(200);
    assert.equal(bound.isArmed(), false, 'the bound is exceeded-by-one, not reached');
    bound.observe(201);
    assert.equal(bound.isArmed(), true);
    // The rebuild consumes the arm and the population it produced becomes the floor:
    // a window that itself holds more than the cap must not re-arm on the next card.
    bound.settle({ rebuilt: true, size: 210 });
    assert.equal(bound.isArmed(), false);
    bound.observe(211);
    assert.equal(bound.isArmed(), false);
    bound.observe(411);
    assert.equal(bound.isArmed(), true);
});

test('an arm raised while a sync is in flight is not consumed by that sync', () => {
    // The window that sync fetched predates the arm, so it cannot answer for the
    // cards that raised it: consuming the arm there would rebuild from a stale
    // window, drop the newest cards, and leave nothing armed to replay them.
    const bound = createLiveCardBound(200);
    const armedAtStart = bound.begin();
    assert.equal(armedAtStart, false);
    bound.beginReplay();
    bound.observe(201);                       // the window's own rows cross the cap
    bound.settle({ rebuilt: false, size: 201 });
    assert.equal(bound.isArmed(), true, 'the arm survives for the next sync');
    const nextArmed = bound.begin();
    assert.equal(nextArmed, true);
    bound.settle({ rebuilt: true, size: 0 });
    assert.equal(bound.isArmed(), false);
});

test('an arm raised while the fetch was in flight outlives that rebuild', () => {
    // A reconnect (or first load, or Load older) fetches a window, and live cards
    // cross the cap while it is in flight. That rebuild erases those cards from a
    // window that never contained them, so its arm is NOT answered: the next sync
    // fetches a window that does contain them.
    const bound = createLiveCardBound(200);
    assert.equal(bound.begin(), false);
    bound.observe(201);                       // live frames, still in flight
    bound.beginReplay();                      // the synchronous replay starts here
    bound.settle({ rebuilt: true, size: 0 });
    assert.equal(bound.isArmed(), true, 'the older window did not answer this arm');
    assert.equal(bound.begin(), true);
    bound.beginReplay();
    bound.settle({ rebuilt: true, size: 0 });
    assert.equal(bound.isArmed(), false, 'the fresh window did');
});

test('a rebuild consumes an arm its own replay raised, and does not loop', () => {
    // The bootstrap rebuild replays a window that itself holds more than the cap.
    // That mints the cards, so the arm it raises is answered by the very replay that
    // raised it: the new floor is that population and the next sync stays routine.
    const bound = createLiveCardBound(200);
    assert.equal(bound.begin(), false);
    bound.beginReplay();
    bound.observe(210);                       // the window's own rows mint these
    assert.equal(bound.isArmed(), true);
    bound.settle({ rebuilt: true, size: 210 });
    assert.equal(bound.isArmed(), false);
    bound.observe(211);
    assert.equal(bound.isArmed(), false, 'no rebuild storm on a window above the cap');
});

test('while a full rebuild is armed, later completions cannot push the resync out', () => {
    // The live-card bound arms the rebuild and waits for the next history sync. That
    // sync is this debounced resync, and every completion used to restart its timer:
    // completions arriving faster than 700ms starved it for as long as the burst
    // lasted, which is precisely the busy session the bound exists for.
    const timers = makeFakeTimers();
    let runs = 0;
    const scheduler = createHistoryResyncScheduler({
        isReplayActive: () => false,
        run: () => { runs += 1; },
        setTimer: timers.setTimer,
        clearTimer: timers.clearTimer,
    });
    const armed = true;
    assert.equal(scheduler.schedule(armed), true);
    const first = timers.pending[0];
    for (let i = 0; i < 50; i += 1) scheduler.schedule(armed);
    assert.equal(timers.pending.length, 1);
    assert.equal(timers.pending[0], first, 'the original deadline survived the burst');
    timers.fire();
    assert.equal(runs, 1);
    // Unarmed scheduling keeps debouncing: a quiet session still coalesces.
    scheduler.schedule();
    const second = timers.pending[0];
    scheduler.schedule();
    assert.equal(timers.pending.length, 1);
    assert.notEqual(timers.pending[0], second);
});

test('the resync is read for the first reason a pending run serves, however many coalesce into it', () => {
    const timers = makeFakeTimers();
    const runs = [];
    const scheduler = createHistoryResyncScheduler({
        isReplayActive: () => false, run: (tags) => runs.push(tags), setTimer: timers.setTimer, clearTimer: timers.clearTimer,
    });
    scheduler.schedule(false, { reason: 'settled' });
    scheduler.schedule(false, { reason: 'bound_recheck' });  // debounced into the same run
    scheduler.schedule(true, { reason: 'retry', detail: 'migrating' });  // an armed deadline keeps it too
    timers.fire();
    scheduler.schedule(true, { reason: 'bound_recheck' });
    timers.fire();
    assert.deepEqual(runs, [{ reason: 'settled' }, { reason: 'bound_recheck' }], 'one read per run, named once');
});

test('chat.js hands the armed flag to the scheduler', () => {
    assert.match(chatSource, /historyResyncScheduler\.schedule\(liveCardBound\.isArmed\(\), \{ reason, \.\.\.tags \}\);/);
});

test('chat.js wires the replay flag around the replay and keeps live callsites intact', () => {
    // scheduleHistorySync delegates to the scheduler, whose replay gate reads
    // the dispatch order, with 0 for an unstamped replay. It covers both
    // replay passes and must be cleared even if one of them throws.
    assert.match(chatSource, /const isReplayActive = \(\) => replayOrder != null;/);
    assert.match(chatSource, /createHistoryResyncScheduler\(\{\s*isReplayActive,/);
    const replayStart = chatSource.indexOf('replayOrder = readOrder ?? 0;');
    const replayEnd = chatSource.indexOf('replayOrder = undefined;', replayStart);
    assert.ok(replayStart >= 0 && replayEnd > replayStart);
    const replaySection = chatSource.slice(replayStart, replayEnd);
    assert.match(chatSource.slice(replayEnd), /finally \{[^{}]*replayOrder = undefined;/);
    assert.match(replaySection, /batch\(\(\) => \{/);
    // The viewport now wraps both the replay batch and its final typing geometry.
    const status = readFileSync(new URL('../modules/chat_status.js', import.meta.url), 'utf8');
    assert.match(status, /function withHistoryRoomUpdate\(write\)[\s\S]*withStableViewport\(\(\) => \{[\s\S]*value = write\(\)[\s\S]*paintChatStatus\(\)/);
    assert.match(replaySection, /messages\.forEach\(learnSubagentLineage\);/);
    assert.doesNotMatch(replaySection, /await /);
    // Both finished-transition paths share settleLiveCard; the task-bound
    // review lifecycle keeps its own trigger. The replay decision stays ONLY
    // behind the scheduler's gate, so sharing cleanup cannot mute either path.
    assert.equal((chatSource.match(/settleLiveCard\(record, wasFinished\);/g) || []).length, 2);
    assert.match(chatSource, /if \(!wasFinished && blockVisible\(record\)\) scheduleHistorySync\('settled'\);/);
    // The third occurrence is the scheduler re-arming when a run settles with the bound
    // still armed, which is how a run that only JOINED an older in-flight fetch (and
    // spent its timer on a window fetched before the arm) keeps the deadline alive.
    // It is gated on !destroyed: a joined sync that settles after teardown must not
    // install a fresh timer on a dead instance (the disposer invariant).
    // The fourth is a live terminal receipt landing on a card that already settled (an
    // evolution cleanup a later campaign Stop ran): the card's stored line changed after
    // its terminal, and a row replayed from history never asks. Placed rows own this trigger.
    const placement = readFileSync(new URL('../modules/chat_row_placement.js', import.meta.url), 'utf8');
    assert.equal((placement.match(/\bsyncHistory\(\);/g) || []).length, 1);
    assert.equal((chatSource.match(/scheduleHistorySync\('(settled|bound_recheck)'\)/g) || []).length, 4);
    assert.match(
        chatSource,
        /if \(!destroyed && !leaving && lastHistorySyncSucceeded && liveCardBound\.isArmed\(\)\) scheduleHistorySync\('bound_recheck'\);/,
    );
    assert.doesNotMatch(chatSource, /_historyReplayActive[^\n]*scheduleHistorySync/);
});

test('a pinned saved System line makes room only for a newer exact live row', () => {
    const frame = (n, source) => ({ role: 'system', is_progress: true, card_row: 'timeline', card_row_id: 'status',
        system_type: 'host_progress', ts: `2026-12-20T10:00:0${n}Z`, text: `Status ${n}`, ...source });
    const address = n => `row:1@${frame(n).ts}#${String(n).repeat(12)}`;
    const record = { items: [] }, anchoredRecords = new Set();
    const anchor = { state: 'found', row_address: address(1), history_id: 'progress:1' };
    const merge = msg => mergePlacedCardRow(record, msg, { phase: 'warn' }, msg.ts, { anchor, anchoredRecords });
    assert.equal(merge(frame(1, { history_id: anchor.history_id, row_address: anchor.row_address })), true);
    const shown = record.items[0];
    assert.equal(merge(frame(0, { stored_history_id: 'progress:0', row_address: address(0) })), false);
    assert.equal(merge(frame(2, { pending_row: 'pending:status' })), false);
    assert.equal(record.items.length, 1);
    assert.equal(record.items[0], shown);
    assert.equal(anchoredRecords.size, 0);
    assert.equal(merge(frame(3, { stored_history_id: 'progress:3', row_address: address(3) })), true);
    assert.equal(record.items[0], shown);
    assert.deepEqual(record.items.map(item => item.replyAddress), [anchor.row_address, address(3)]);
    assert.equal(anchoredRecords.size, 1);
});

test('the Load-older control is excluded from viewport anchoring like typing', () => {
    // [GPT#13] the anchor must land on the first visible TIMESTAMPED node.
    // The anchor pair lives in chat_render_batch.js (extracted verbatim from
    // chat.js at the byte ratchet); the contract is unchanged.
    const anchorSource = readFileSync(new URL('../modules/chat_render_batch.js', import.meta.url), 'utf8');
    const fn = anchorSource.slice(
        anchorSource.indexOf('function captureVisibleTimelineAnchor('),
        anchorSource.indexOf('function restoreVisibleTimelineAnchor('),
    );
    assert.match(fn, /!node\.classList\.contains\('typing-bubble'\)/);
    assert.match(fn, /!node\.classList\.contains\('chat-load-older'\)/);
});

test('a reader inside Reviews stays anchored when content grows above the attempt', () => {
    const box = (top, bottom) => ({ top, bottom, left: 0, right: 600, width: 600, height: bottom - top });
    const makeAnchorNode = (name, bounds, classes = [], selectors = []) => {
        const node = {
            name,
            dataset: {},
            isConnected: true,
            parentElement: null,
            bounds,
            classNames: new Set(classes),
            selectors: new Set(selectors),
        };
        node.classList = { contains: (value) => node.classNames.has(value) };
        node.getBoundingClientRect = () => node.bounds;
        node.getClientRects = () => [node.bounds];
        node.matches = (selector) => node.selectors.has(selector);
        node.contains = (candidate) => {
            for (let current = candidate; current; current = current.parentElement) {
                if (current === node) return true;
            }
            return false;
        };
        node.closest = (selector) => {
            for (let current = node; current; current = current.parentElement) {
                if (selector === '.chat-live-card' && current.classNames?.has('chat-live-card')) {
                    return current;
                }
            }
            return null;
        };
        node.querySelectorAll = () => [];
        return node;
    };

    const messages = makeAnchorNode('messages', box(0, 500));
    messages.scrollTop = 1000;
    const card = makeAnchorNode('card', box(-1000, 1200), ['chat-live-card']);
    card.dataset.taskId = 'review-task';
    card.parentElement = messages;
    const summary = makeAnchorNode('summary', box(-1000, -900), [], ['[data-live-summary-button]']);
    const timeline = makeAnchorNode('timeline', box(-800, -100), ['chat-live-line'], ['.chat-live-line']);
    const reviewHost = makeAnchorNode('review-host', box(-100, 900));
    const reviewSection = makeAnchorNode('review-section', box(-100, 900), [], ['[data-review-section]']);
    const review = makeAnchorNode('review-attempt', box(-100, 900), [], ['[data-review-attempt]']);
    summary.parentElement = card;
    timeline.parentElement = card;
    reviewHost.parentElement = card;
    reviewSection.parentElement = reviewHost;
    review.parentElement = reviewSection;
    const descendants = [summary, timeline, reviewSection, review];
    card.querySelectorAll = (selector) => descendants.filter(
        (candidate) => [...candidate.selectors].some((token) => selector.includes(token)),
    );
    messages.children = [card];
    messages.contains = (candidate) => candidate === card || card.contains(candidate);

    const anchors = createTimelineAnchors({
        messagesDiv: messages,
        liveCardRecords: new Map([['review-task', { root: card }]]),
    });
    const anchor = anchors.captureVisibleTimelineAnchor();
    review.bounds = box(20, 1020);
    assert.equal(anchor.node, review);
    assert.equal(anchors.restoreVisibleTimelineAnchor(anchor), true);
    assert.equal(messages.scrollTop, 1120);
});

test('adopted live line bookmark serializes its row and restores the cold line with a different DOM key', () => {
    const box = (top, bottom) => ({ top, bottom, left: 0, right: 600, width: 600, height: bottom - top });
    const makeNode = (bounds, classes = []) => {
        const node = { bounds, dataset: {}, isConnected: true, parentElement: null };
        node.classList = { contains: value => classes.includes(value) };
        node.getBoundingClientRect = () => node.bounds;
        node.getClientRects = () => [node.bounds];
        node.matches = selector => classes.some(value => selector === `.${value}`);
        node.contains = candidate => {
            for (let current = candidate; current; current = current.parentElement) if (current === node) return true;
            return false;
        };
        node.closest = selector => {
            for (let current = node; current; current = current.parentElement) {
                if (selector === '.chat-live-card' && current.classList.contains('chat-live-card')) return current;
            }
            return null;
        };
        node.querySelectorAll = selector => selector.includes('.chat-live-line') && node.line ? [node.line] : [];
        return node;
    };
    const messages = makeNode(box(0, 400));
    messages.scrollTop = 200;
    const card = makeNode(box(-100, 500), ['chat-live-card']);
    card.dataset.taskId = 'owner'; card.parentElement = messages;
    const line = makeNode(box(20, 100), ['chat-live-line']);
    line.dataset.liveLineKey = 'line-random'; line.dataset.expanded = '1';
    line.parentElement = card; card.line = line; messages.children = [card];
    messages.contains = candidate => candidate === card || card.contains(candidate);
    const records = new Map([['owner', { root: card, items: [{
        lineKey: 'line-random', historyId: 'progress:41',
    }] }]]);
    const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });
    const saved = anchors.serializeTimelineAnchor();
    assert.equal(saved.lineKey, 'line-random');
    assert.equal(saved.lineHistoryId, 'progress:41');
    assert.equal(saved.lineExpanded, true);
    assert.equal('node' in saved, false);
    records.get('owner').items[0] = { lineKey: 'line-random',
        dedupeKey: 'subagent-lifecycle:child' };
    const liveLifecycle = anchors.serializeTimelineAnchor();
    assert.equal(liveLifecycle.lineLifecycleKey, 'subagent-lifecycle:child');
    assert.equal(liveLifecycle.lineHistoryId, '');

    card.isConnected = line.isConnected = false;
    const coldCard = makeNode(box(-20, 600), ['chat-live-card']);
    coldCard.dataset.taskId = 'owner'; coldCard.parentElement = messages;
    const coldLine = makeNode(box(120, 200), ['chat-live-line']);
    coldLine.dataset.liveLineKey = 'history-progress-41';
    coldLine.parentElement = coldCard; coldCard.line = coldLine; messages.children = [coldCard];
    messages.contains = candidate => candidate === coldCard || coldCard.contains(candidate);
    records.set('owner', { root: coldCard, groupId: 'owner', items: [{
        lineKey: coldLine.dataset.liveLineKey, historyId: 'progress:41',
    }] });
    assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { exact: true }), true);
    assert.equal(messages.scrollTop, 300);
});

test('a card crossing the top with nothing anchorable inside keeps the reader on what follows it', () => {
    // A wait-only block above the viewport (no title, no actions, no timeline
    // line) used to anchor on its own top; when a wait update shrank the block,
    // the messages the reader was on moved up. The reader's view of what
    // FOLLOWS the card is the anchor there.
    const box = (top, bottom) => ({ top, bottom, left: 0, right: 600, width: 600, height: bottom - top });
    const makeNode = (name, bounds, classes = [], selectors = []) => {
        const node = { name, dataset: {}, isConnected: true, parentElement: null, bounds,
            classNames: new Set(classes), selectors: new Set(selectors) };
        node.classList = { contains: (value) => node.classNames.has(value) };
        node.getBoundingClientRect = () => node.bounds;
        node.getClientRects = () => [node.bounds];
        node.matches = (selector) => node.selectors.has(selector);
        node.contains = (candidate) => {
            for (let current = candidate; current; current = current.parentElement) if (current === node) return true;
            return false;
        };
        node.closest = (selector) => {
            for (let current = node; current; current = current.parentElement) {
                if (selector === '.chat-live-card' && current.classNames?.has('chat-live-card')) return current;
            }
            return null;
        };
        node.querySelectorAll = () => [];
        return node;
    };
    const messages = makeNode('messages', box(0, 900));
    messages.scrollTop = 300;
    const card = makeNode('card', box(-244, 124), ['chat-live-card']);
    card.dataset.taskId = 'wait-task';
    card.parentElement = messages;
    const summary = makeNode('summary', box(-243, -200), [], ['[data-live-summary-button]']);
    summary.parentElement = card;
    card.querySelectorAll = (selector) => (selector.includes('[data-live-summary-button]') ? [summary] : []);
    const bubble = makeNode('bubble', box(124, 300), ['chat-bubble']);
    bubble.dataset.ts = '2026-09-06T21:02:00Z';
    bubble.parentElement = messages;
    messages.children = [card, bubble];
    messages.contains = (candidate) => candidate === card || candidate === bubble || card.contains(candidate);

    const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: new Map([['wait-task', { root: card }]]) });
    const anchor = anchors.captureVisibleTimelineAnchor();
    assert.equal(anchor.node, bubble, 'the following message is the anchor, not the card top');
    // The wait update shrank the card by 40 px: everything below moved up.
    card.bounds = box(-244, 84);
    bubble.bounds = box(84, 260);
    assert.equal(anchors.restoreVisibleTimelineAnchor(anchor), true);
    assert.equal(messages.scrollTop, 260, 'the reader stays on the same message');
});

test('a saved place at a card that left the feed is exact on the row that followed it; one no longer known is not', () => {
    const row = { isConnected: true, dataset: { historyId: 'chat:9' }, bounds: { top: 40, width: 600, height: 80 },
        getBoundingClientRect() { return this.bounds; }, getClientRects() { return [this.bounds]; } };
    const messages = { scrollTop: 500, offsetHeight: 400, children: [row], getBoundingClientRect: () => ({ top: 0, bottom: 400, height: 400 }),
        contains: node => node === row, querySelectorAll: selector => (selector === '[data-history-id]' ? [row] : []) };
    const gone = { isConnected: false, dataset: { taskId: 'wake' } }, records = new Map([['wake', { root: gone }]]);
    const { restoreVisibleTimelineAnchor } = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: records });
    // The reader left with the card at the top of the screen and that row 200 px below it (serializeTimelineAnchor).
    const saved = { historyId: '', lineKey: '', reviewKey: '', anchorRole: '[data-live-title]', offset: 12,
        cardChain: [{ taskId: 'wake', offset: 0 }], fallbacks: [{ historyId: 'chat:9', offset: 200 }] };
    assert.equal(restoreVisibleTimelineAnchor(saved, { exact: true }), true);
    assert.equal(messages.scrollTop, 340, 'the row stands where it was read');
    records.clear();
    assert.equal(restoreVisibleTimelineAnchor(saved, { exact: true }), false, 'a card paged out may come back: its read decides');
});

for (const [name, identity] of [['of saved history', { historyId: 'chat:9' }], ['only a live frame drew', { rowAddress: 'row:chat:9' }]]) test(
    `the return to a message read whole, ${name}, opens it if it is a line since, and never a row that was a line`, () => {
    let line = false;
    const row = { isConnected: true, dataset: { ...identity, ts: '1' }, bounds: { top: -300, bottom: 200, width: 600, height: 500 },
        classList: { contains: (name) => name === 'is-folded' && line }, querySelectorAll: () => [], matches: () => false,
        closest: (selector) => (selector === '[data-history-id]' && identity.historyId ? row : null),
        getBoundingClientRect() { return this.bounds; }, getClientRects() { return [this.bounds]; } };
    const messages = { scrollTop: 1000, offsetHeight: 400, children: [row], getBoundingClientRect: () => ({ top: 0, bottom: 400, height: 400 }),
        contains: (node) => node === row, querySelectorAll: () => [row] };
    const opened = [];
    const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: new Map(),
        surface: (node) => { opened.push(node); line = false; row.bounds = { top: 500, bottom: 1000, width: 600, height: 500 }; } });
    const whole = anchors.serializeTimelineAnchor();
    line = true;
    const folded = anchors.serializeTimelineAnchor();
    row.bounds = { top: 500, bottom: 530, width: 600, height: 30 };
    assert.equal(anchors.restoreVisibleTimelineAnchor(folded, { exact: true }), true);
    assert.equal(anchors.restoreVisibleTimelineAnchor(folded), true);
    assert.deepEqual(opened, [], 'a line he was at stays a line');
    // `{}`: a write in place that drew his message anew, as a line.
    for (const way of [{ exact: true }, {}]) {
        Object.assign(messages, { scrollTop: 1000 });
        opened.length = 0;
        row.bounds = { top: 500, bottom: 530, width: 600, height: 30 };
        assert.equal(anchors.restoreVisibleTimelineAnchor(whole, way), true);
        assert.deepEqual([opened, messages.scrollTop], [[row], 1800], 'opened first, then put where he read it');
    }
});

test('a restore that finds its node in place writes nothing to the feed', () => {
    // Even a write of the same scrollTop stops a scroll WebKit animates (End, PageDown).
    let scrollTop = 500, writes = 0;
    const bubble = { isConnected: true, bounds: { top: 40, width: 600, height: 80 },
        getBoundingClientRect() { return this.bounds; }, getClientRects() { return [this.bounds]; } };
    const messages = { getBoundingClientRect: () => ({ top: 0 }), contains: node => node === bubble,
        get scrollTop() { return scrollTop; }, set scrollTop(value) { writes += 1; scrollTop = value; } };
    const { restoreVisibleTimelineAnchor } = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: new Map() });
    assert.equal(restoreVisibleTimelineAnchor({ node: bubble, offset: 40 }), true);
    assert.deepEqual({ writes, scrollTop }, { writes: 0, scrollTop: 500 });
    bubble.bounds = { top: 70, width: 600, height: 80 }; // a card above grew 30 px
    assert.equal(restoreVisibleTimelineAnchor({ node: bubble, offset: 40 }), true);
    assert.deepEqual({ writes, scrollTop }, { writes: 1, scrollTop: 530 }, 'a moved node is put back');
});

test('scaled drawer restoration uses scroll pixels and ignores subpixel rounding noise', () => {
    let scale = .96, top = 3458, writes = 0;
    const feed = layoutNode({ height: 780, scroll: 6000 });
    feed.offsetHeight = 780;
    const row = layoutNode({ classes: ['chat-bubble'], data: {'data-history-id':'row'}, y:3401, height:150, parent:feed });
    // Model WebKit's integer scroll offset while CSS scales its entire room.
    const box = (y,h) => ({top:y*scale,bottom:(y+h)*scale,height:h*scale,width:390*scale});
    feed.getBoundingClientRect = () => box(0,780);
    row.getBoundingClientRect = () => box(3401-top,150);
    const messages = Object.create(feed);
    Object.defineProperty(messages,'scrollTop',{get:()=>top,set:v=>{writes++;top=Math.floor(v);}});
    messages.contains = n => n === row;
    const anchors=createTimelineAnchors({messagesDiv:messages,liveCardRecords:new Map()});
    const saved=anchors.captureVisibleTimelineAnchor();
    assert.ok(Math.abs(saved.offset+57)<.001);
    top=0;
    anchors.restoreVisibleTimelineAnchor(saved);
    assert.equal(top,3458);
    for (let i=0;i<30;i++) {scale=.96+i*.04/29; anchors.restoreVisibleTimelineAnchor(saved);}
    assert.equal(top,3458);
    assert.equal(writes,1);
});

// A small layout model: a child's top follows its parent's top, the parent's own
// scrollTop when the parent scrolls, and its offset in the parent's content. `floors`: the box keeps its scroll in whole
// pixels, a part of a pixel written floored (WebKit's).
function layoutNode({ classes = [], data = {}, y = 0, height = 0, scroll = null, parent = null, tag = '', floors = false } = {}) {
    const node = { classNames: new Set(classes), attrs: { ...data }, y, height, children: [], parentElement: null, isConnected: true, tag };
    let top = 0;
    Object.defineProperty(node, 'scrollTop', { get: () => top,
        set: value => { top = scroll === null ? 0 : Math.max(0, Math.min(scroll, floors ? Math.floor(value) : value)); } });
    Object.defineProperty(node, 'clientHeight', { get: () => node.height });
    Object.defineProperty(node, 'scrollHeight', { get: () => node.height + (scroll || 0) });
    node.dataset = new Proxy({}, { get: (_, key) => node.attrs[`data-${String(key).replace(/[A-Z]/g, c => `-${c.toLowerCase()}`)}`] });
    node.classList = { contains: value => node.classNames.has(value) };
    const one = selector => selector.startsWith('.') ? node.classNames.has(selector.slice(1))
        : selector.startsWith('[') ? selector.slice(1, -1).split('=')[0] in node.attrs : selector === node.tag;
    node.matches = selector => selector.split(',').some(part => one(part.trim()));
    node.getBoundingClientRect = () => {
        const parent = node.parentElement;
        const at = parent ? parent.getBoundingClientRect().top - parent.scrollTop + node.y : node.y;
        return { top: at, bottom: at + node.height, left: 0, right: 600, width: 600, height: node.height };
    };
    node.getClientRects = () => [node.getBoundingClientRect()];
    const descendants = () => node.children.flatMap(child => [child, ...child.querySelectorAll('*')]);
    node.querySelectorAll = selector => selector === '*' ? descendants() : descendants().filter(child => child.matches(selector));
    node.querySelector = selector => selector.startsWith(':scope > ')
        ? node.children.find(child => child.matches(selector.slice(9))) || null : node.querySelectorAll(selector)[0] || null;
    node.contains = candidate => {
        for (let current = candidate; current; current = current.parentElement) if (current === node) return true;
        return false;
    };
    node.closest = selector => {
        for (let current = node; current; current = current.parentElement) if (current.matches(selector)) return current;
        return null;
    };
    node.append = (...children) => { for (const child of children) { child.parentElement = node; node.children.push(child); } return node; };
    if (parent) parent.append(node);
    return node;
}

// One Project card: a bounded timeline holding `before` lines and the read line,
// whose fetched full output is itself bounded; one more line follows it.
function readingCard(feed, { before = 1, bodyMax = 900, full = true, key = 'line-warm', rowHeight = 60, timelineMax = 2000,
    floors = false } = {}) {
    const card = layoutNode({ classes: ['chat-live-card'], data: { 'data-task-id': 'reader' }, y: 0, height: 900, parent: feed });
    layoutNode({ data: { 'data-live-summary-button': '' }, y: 0, height: 40, parent: card });
    const timeline = layoutNode({ data: { 'data-live-timeline': '' }, y: 40, height: 420, scroll: timelineMax, parent: card, floors });
    const items = [];
    let y = 0;
    for (let index = 0; index < before; index += 1) {
        layoutNode({ classes: ['chat-live-line'], data: { 'data-live-line-key': `${key}-before-${index}` }, y, height: rowHeight, parent: timeline });
        items.push({ lineKey: `${key}-before-${index}`, historyId: `progress:${index}` });
        y += rowHeight + 8;
    }
    const line = layoutNode({ classes: ['chat-live-line'], y, height: 450, parent: timeline,
        data: { 'data-live-line-key': key, 'data-expanded': '1' } });
    layoutNode({ y: 0, height: 30, parent: line });
    const body = layoutNode({ classes: ['chat-live-line-body', ...(full ? ['chat-live-line-body-full'] : [])],
        y: 30, height: 420, scroll: full ? bodyMax : null, parent: line });
    const next = layoutNode({ classes: ['chat-live-line'], data: { 'data-live-line-key': `${key}-next` }, y: y + 458, height: 60, parent: timeline });
    items.push({ lineKey: key, historyId: 'progress:7', truncated: true, fullRef: 'child' }, { lineKey: `${key}-next`, historyId: 'progress:8' });
    return { card, timeline, line, body, next, record: { root: card, groupId: 'reader', timelineEl: timeline, items } };
}

test('a bookmark inside a bounded full output keeps its line, timeline offset and own scroll by identity', () => {
    const feed = layoutNode({ height: 800, scroll: 5000 });
    const records = new Map();
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records });
    const warm = readingCard(feed);
    records.set('reader', warm.record);
    warm.timeline.scrollTop = 24; warm.body.scrollTop = 360;
    feed.scrollTop = 150; // the read line's head is above the top edge; its output crosses it
    assert.ok(warm.body.getBoundingClientRect().top < 0 && warm.body.getBoundingClientRect().bottom > 0);
    assert.ok(warm.next.getBoundingClientRect().top >= 0, 'a later line is visible below the top edge');
    feed.scrollTop = 0; // the card's own chrome is first at the top edge; the output is fully in view
    assert.equal(anchors.captureVisibleTimelineAnchor().node, warm.line, 'a scrolled output on screen is the place being read');
    warm.body.scrollTop = 0;
    assert.equal(anchors.captureVisibleTimelineAnchor().node, warm.card, 'an unscrolled output below the edge is not: the first visible node anchors');
    warm.body.scrollTop = 360; feed.scrollTop = 150;
    const live = anchors.captureVisibleTimelineAnchor();
    assert.equal(live.node, warm.line, 'the top edge is inside the output: the reader is there, not at the next line');
    warm.body.scrollTop = 200; warm.timeline.scrollTop = 30;
    assert.equal(anchors.restoreVisibleTimelineAnchor(live), true);
    assert.deepEqual([warm.body.scrollTop, warm.timeline.scrollTop], [200, 30], 'live restores never rewrite the reader\'s own box scrolling');
    warm.body.scrollTop = 360; warm.timeline.scrollTop = 24;
    const saved = anchors.serializeTimelineAnchor();
    assert.equal(saved.lineHistoryId, 'progress:7');
    assert.equal(saved.innerTop, 360);
    assert.equal(saved.timelineOffset, 68 - 24);
    assert.deepEqual(JSON.parse(JSON.stringify(saved)), saved, 'the bookmark stays plain data');
    assert.equal(saved.nested, undefined, 'no positional DOM path');
    feed.children.length = 0;

    // Two more lines above the read one, new keys and new markup: identity, not position.
    for (const [bodyMax, full, exact] of [[900, true, true], [100, true, false], [900, false, false]]) {
        const cold = readingCard(feed, { before: 3, bodyMax, full, key: `line-cold-${bodyMax}-${full}` });
        records.set('reader', cold.record);
        assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { exact: true }), exact, { bodyMax, full });
        const within = cold.line.getBoundingClientRect().top - cold.timeline.getBoundingClientRect().top;
        assert.equal(within, saved.timelineOffset, 'the timeline puts the line back at its offset there');
        assert.equal(cold.line.getBoundingClientRect().top - feed.getBoundingClientRect().top, saved.offset);
        if (full) assert.equal(cold.body.scrollTop, Math.min(360, bodyMax));
        assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { cardOnly: true }), true,
            'a shorter or unfetched output still restores its line; the caller discloses the approximation');
        feed.children.length = 0;
    }

    // An earlier row reflowed and the timeline cannot scroll far enough (or at
    // all): at its limit the line still takes its exact feed offset. Only the
    // reader's own output box must reach its scroll.
    for (const [rowHeight, timelineMax, bodyMax, exact] of [[20, 0, 900, true], [100, 0, 900, true], [100, 10, 900, true], [100, 0, 100, false]]) {
        const cold = readingCard(feed, { rowHeight, timelineMax, bodyMax, key: `line-reflow-${rowHeight}-${timelineMax}-${bodyMax}` });
        records.set('reader', cold.record);
        assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { exact: true }), exact, { rowHeight, timelineMax, bodyMax });
        assert.equal(cold.timeline.scrollTop, Math.min(timelineMax, Math.max(0, rowHeight + 8 - saved.timelineOffset)));
        assert.equal(cold.line.getBoundingClientRect().top - feed.getBoundingClientRect().top, saved.offset);
        feed.children.length = 0;
    }
});

// The room as drawn: scaled by `s` about a point `a` px above the feed's top (the phone drawer's room card at .96, a
// handover's breath from .97), its pressed card (`press`) scaled about the card's own top; `single`: a box reported in
// single precision, as an engine's geometry is; `flow`: where a node lies in the feed's flow with every scale undone, as
// the reading owner measures it (chat_reading_position.js flowTop).
function drawnRoom(feed, room) {
    const layoutTop = node => node.parentElement
        ? layoutTop(node.parentElement) - node.parentElement.scrollTop + node.y : node.y;
    for (const node of [feed, ...feed.querySelectorAll('*')]) {
        node.getBoundingClientRect = () => {
            let top = layoutTop(node), bottom = top + node.height;
            const card = room.press !== 1 ? node.closest('.chat-live-card') : null;
            if (card) {
                const origin = layoutTop(card);
                top = origin + room.press * (top - origin); bottom = origin + room.press * (bottom - origin);
            }
            const at = room.single ? Math.fround : value => value;
            return { top: at(room.a + room.s * top), bottom: at(room.a + room.s * bottom), height: at(room.s * (bottom - top)),
                left: 0, right: at(600 * room.s), width: at(600 * room.s) };
        };
        node.getClientRects = () => [node.getBoundingClientRect()];
    }
    feed.offsetHeight = feed.height;
    return node => layoutTop(node) - layoutTop(feed);
}

test('a line inside its timeline comes back at its place there whatever scale the room is drawn at, saved or restored', () => {
    // The line's offset inside its timeline was once saved and put back as drawn, while the timeline
    // scrolls in its own pixels. Saved under the phone drawer's .96 and restored at 1 it came back off by 4 % of that
    // offset and still exact; restored under a handover's breath or a card still pressed it came back off too, and where
    // lines arrived above it meanwhile a true place read as missed, the return told as approximate. Both ends measure
    // where rows lie, as every other offset of the bookmark: by the reading owner's measure, else as drawn over the
    // feed's own scale (a consumer without that measure; a press inside the feed is then its own approximation).
    for (const measured of [false, true]) for (const [pressed, pressedBack] of measured ? [[1, 1], [0.985, 1], [1, 0.985]] : [[1, 1]])
    for (const [saveAt, backAt] of [[1, 1], [0.96, 1], [1, 0.94], [0.96, 0.97], [0.97, 0.96]]) for (const before of [4, 7]) {
        const name = JSON.stringify({ measured, pressed, pressedBack, saveAt, backAt, before });
        const feed = layoutNode({ height: 800, scroll: 5000 });
        const records = new Map(), room = { a: 30, s: saveAt, press: pressed };
        let flow = null;
        const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records,
            flowTop: measured ? node => flow(node) : null });
        const warm = readingCard(feed, { before: 4 });
        records.set('reader', warm.record);
        flow = drawnRoom(feed, room);
        warm.timeline.scrollTop = 24; warm.body.scrollTop = 360; feed.scrollTop = 150;
        const place = 4 * 68 - 24;  // where the line lies in its timeline, in the timeline's own pixels
        const saved = anchors.serializeTimelineAnchor();
        assert.equal(saved.lineHistoryId, 'progress:7', name);
        assert.ok(Math.abs(flow(warm.line) - saved.offset) < 1e-9, `${name}: the feed offset, where rows lie`);
        feed.children.length = 0;
        // Back to the room, the card drawn anew: `before` lines above the read one (7: three arrived meanwhile), its
        // timeline at its top.
        const cold = readingCard(feed, { before, key: `line-cold-${before}` });
        records.set('reader', cold.record);
        feed.scrollTop = 0;
        Object.assign(room, { s: backAt, press: pressedBack });
        flow = drawnRoom(feed, room);
        assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { exact: true }), true, `${name}: exact`);
        assert.ok(Math.abs(cold.timeline.scrollTop - (before * 68 - place)) < 1e-9,
            `${name}: the timeline's own scroll ${cold.timeline.scrollTop}, wanted ${before * 68 - place}`);
        assert.ok(Math.abs(flow(cold.line) - flow(cold.timeline) - place) < 1e-9, `${name}: the line where it was read there`);
        assert.ok(Math.abs(flow(cold.line) - saved.offset) < 1e-9, `${name}: and in the feed`);
        assert.equal(cold.body.scrollTop, 360, `${name}: its own output's scroll`);
    }
});

test('a line inside its timeline comes back by whole pixels where the engine floors a scroll written: not a pixel off, nor a pixel\'s tremble as the room comes back', () => {
    // In Playwright's WebKit, back from the phone drawer, the timeline's own scroll went 200 to 199 and the
    // passage stood a pixel lower. An engine reports a box in single precision: the line's offset saved under a scale
    // comes back a hair off its place there, and the timeline was written that hair; WebKit floors a part of a pixel
    // written, so a hair short is a whole pixel (Chromium rounds it away). Whole pixels are written, as the feed's own
    // place is (chat_reading_position.js settle).
    for (const saveAt of [0.96, 0.97, 0.99]) for (const warmScroll of [24, 200]) for (const before of [4, 7]) {
        const name = JSON.stringify({ saveAt, warmScroll, before });
        const feed = layoutNode({ height: 800, scroll: 5000, floors: true });
        const records = new Map(), room = { a: 56, s: saveAt, press: 1, single: true };
        const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records });
        const warm = readingCard(feed, { before: 4, floors: true });
        records.set('reader', warm.record);
        let flow = drawnRoom(feed, room);
        warm.timeline.scrollTop = warmScroll; warm.body.scrollTop = 360; feed.scrollTop = 150;
        const place = flow(warm.line) - flow(warm.timeline);
        const saved = anchors.serializeTimelineAnchor();
        feed.children.length = 0;
        const cold = readingCard(feed, { before, key: `line-cold-${before}`, floors: true });
        records.set('reader', cold.record);
        feed.scrollTop = 0;
        // The drawer closes: the room's scale eases back to 1, the place restored on each frame.
        const seen = new Set();
        for (let frame = 0; frame <= 12; frame += 1) {
            room.s = saveAt + (1 - saveAt) * frame / 12;
            flow = drawnRoom(feed, room);
            anchors.restoreVisibleTimelineAnchor(saved, { exact: true });
            seen.add(cold.timeline.scrollTop);
        }
        assert.deepEqual([...seen], [before * 68 - place], `${name}: the timeline written to its place once and left there`);
        assert.equal(flow(cold.line) - flow(cold.timeline), place, `${name}: the line where it was read there`);
    }
});

test('a full output overlapping the feed and its timeline at different places is not visible: it cannot take a visible Review anchor', () => {
    const feed = layoutNode({ height: 800, scroll: 5000 });
    const records = new Map();
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records });
    const card = readingCard(feed, { before: 4 });
    records.set('reader', card.record);
    // The card's Review detail follows its timeline; the reader scrolled inside it.
    const detail = layoutNode({ data: { 'data-review-attempt-detail': 'attempt-1' }, y: 480, height: 300, scroll: 400, parent: card.card });
    detail.scrollTop = 50;
    // The timeline has left the top edge. Its full output still overlaps the feed,
    // but only below the timeline, which clips it there.
    feed.scrollTop = 470;
    const body = card.body.getBoundingClientRect(), timeline = card.timeline.getBoundingClientRect();
    const top = feed.getBoundingClientRect().top;
    assert.ok(body.top < top && body.bottom > top, 'the output crosses the feed top');
    assert.ok(body.top < timeline.bottom && timeline.bottom <= top, 'and its timeline, but only above the feed');
    const captured = anchors.captureVisibleTimelineAnchor();
    assert.equal(captured.node, detail, 'the Review detail being read anchors');
    assert.equal(anchors.serializeTimelineAnchor().reviewValue, 'attempt-1');
    // Where the feed and its timeline overlap on the output, the output is read.
    feed.scrollTop = 400;
    assert.equal(anchors.captureVisibleTimelineAnchor().node, card.line);
    feed.children.length = 0;
});

test('header chrome followed directly by an expanded line anchors that line, so a reopen expands it again', () => {
    const feed = layoutNode({ height: 800, scroll: 5000 });
    const records = new Map();
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records });
    const card = readingCard(feed, { before: 0 });
    records.set('reader', card.record);
    // The card header is first at the top edge; its unscrolled output fills the view below.
    assert.equal(card.body.scrollTop, 0);
    const saved = anchors.serializeTimelineAnchor();
    assert.equal(saved.lineKey, 'line-warm', 'not the header alone');
    assert.equal(saved.lineHistoryId, 'progress:7');
    assert.equal(saved.lineExpanded, true);
    assert.equal(saved.anchorRole, '');
    assert.equal(saved.offset, 40);
    assert.deepEqual([saved.timelineOffset, saved.innerTop], [0, 0]);
    card.line.attrs['data-expanded'] = '0';
    assert.equal(anchors.captureVisibleTimelineAnchor().node, card.card, 'a collapsed line discloses nothing: the header anchors');
    feed.children.length = 0;
});

test('saved-place readiness waits for the Review detail and an expanded line full output', () => {
    const item = { lineKey: 'line', historyId: 'progress:3', _fetchingFull: true };
    const records = new Map([['owner', { groupId: 'owner', items: [item] }]]);
    const { anchorOwnersReady } = createTimelineAnchors({ messagesDiv: {}, liveCardRecords: records });
    const line = { lineKey: 'line', lineHistoryId: 'progress:3', lineExpanded: true, cardChain: [{ taskId: 'owner' }] };
    const reviewReady = id => id !== 'owner';
    assert.equal(anchorOwnersReady(null, reviewReady), true);
    assert.equal(anchorOwnersReady(line, reviewReady), false, 'the full output is still loading');
    assert.equal(anchorOwnersReady({ ...line, lineExpanded: false }, reviewReady), true);
    item._fetchingFull = false;
    assert.equal(anchorOwnersReady(line, reviewReady), true);
    assert.equal(anchorOwnersReady({ reviewKey: 'reviewAttemptDetail', cardChain: [{ taskId: 'owner' }] }, reviewReady), false);
    assert.equal(anchorOwnersReady({ reviewKey: 'reviewAttemptDetail', cardChain: [{ taskId: 'other' }] }, reviewReady), true);
});

test('a living card straddling the top edge anchors the visible row below it and never shrinks offscreen', () => {
    const feed = layoutNode({ height: 750, scroll: 5000 });
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: new Map() });
    const card = layoutNode({ classes: ['chat-bubble', 'chat-card-bubble'], data: { 'data-history-id': 'card:1' }, y: 1620, height: 520, parent: feed });
    const following = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:2' }, y: 2154, height: 120, parent: feed });
    feed.scrollTop = 2000; // card is [-380..140], following is [154..274]
    const anchor = anchors.captureVisibleTimelineAnchor();
    assert.equal(anchor.node, following, 'straddling card bubble anchors on the visible message below');
    card.height = 120;
    following.y = 1754;
    assert.equal(anchors.restoreVisibleTimelineAnchor(anchor), true);
    assert.equal(feed.scrollTop, 1600);
    assert.equal(following.getBoundingClientRect().top - feed.getBoundingClientRect().top, 154, 'following row stays stationary');
    assert.equal(card.getBoundingClientRect().bottom - feed.getBoundingClientRect().top, 140, 'card bottom stays in view without oscillating');

    feed.children.length = 0;
    const loneCard = layoutNode({ classes: ['chat-bubble', 'chat-card-bubble'], data: { 'data-history-id': 'card:lone' }, y: 1620, height: 1200, parent: feed });
    feed.scrollTop = 2000;
    const loneAnchor = anchors.captureVisibleTimelineAnchor();
    loneCard.height = 120;
    assert.equal(anchors.restoreVisibleTimelineAnchor(loneAnchor), true);
    assert.equal(loneCard.getBoundingClientRect().top - feed.getBoundingClientRect().top, 0);
});

test('disappearing temporary cards at or straddling the top keep the reference row below stationary without ts collision', () => {
    const feed = layoutNode({ height: 750, scroll: 5000 });
    const records = new Map();
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records, band: () => ({ top: 88, bottom: 750 }) });
    const distantSameTs = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:early', 'data-ts': '1700000000' }, y: 200, height: 100, parent: feed });
    const tempCard = layoutNode({ classes: ['chat-live-card'], data: { 'data-task-id': 'temp-1', 'data-ts': '1700000000' }, y: 2010, height: 98, parent: feed });
    const summary = layoutNode({ data: { 'data-live-summary-button': '1' }, y: 8, height: 40, parent: tempCard });
    const refRow = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:ref', 'data-ts': '1700000030' }, y: 2122, height: 140, parent: feed });
    records.set('temp-1', { groupId: 'temp-1', root: tempCard, items: [] });
    feed.scrollTop = 2000;
    assert.equal(distantSameTs.getBoundingClientRect().top, -1800);
    assert.equal(summary.getBoundingClientRect().top, 18);

    const anchor = anchors.captureVisibleTimelineAnchor();
    tempCard.isConnected = false;
    feed.children.splice(feed.children.indexOf(tempCard), 1);
    records.delete('temp-1');
    refRow.y = 2010;
    assert.equal(anchors.restoreVisibleTimelineAnchor(anchor), true);
    assert.equal(refRow.getBoundingClientRect().top - feed.getBoundingClientRect().top, 122, 'reference row stays at +122 px');
});

test('collapsing an expanded card whose top is above the viewport preserves the visible row below it', () => {
    const feed = layoutNode({ height: 750, scroll: 5000 });
    const records = new Map();
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records, band: () => ({ top: 88, bottom: 750 }) });
    const card = layoutNode({ classes: ['chat-live-card'], data: { 'data-task-id': 'portal-1', 'data-expanded': '1' }, y: 1700, height: 466, parent: feed });
    const timeline = layoutNode({ data: { 'data-live-timeline': '1' }, y: 80, height: 370, parent: card });
    const line = layoutNode({ classes: ['chat-live-line'], data: { 'data-live-line-key': 'line-1' }, y: 230, height: 80, parent: timeline });
    const refRow = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:after' }, y: 2180, height: 120, parent: feed });
    records.set('portal-1', { groupId: 'portal-1', root: card, items: [{ lineKey: 'line-1' }] });
    feed.scrollTop = 2000;

    const anchor = anchors.captureVisibleTimelineAnchor();
    assert.equal(anchor.node, line);
    card.attrs['data-expanded'] = '0';
    card.height = 162;
    line.height = 0;
    refRow.y = 1876;
    assert.equal(anchors.restoreVisibleTimelineAnchor(anchor), true);
    assert.equal(refRow.getBoundingClientRect().top - feed.getBoundingClientRect().top, 180, 'reference row moves 0 px');
});

test('an expanded live card collapsing under a floating bar keeps the row after it; with no bar its own top holds', () => {
    // The card's top is under the bar (+20 of a band from +88): the line read inside it goes when it collapses, and
    // the row below it holds the place. With no bar the same top is in the band, the card itself the place.
    for (const bar of [88, 0]) {
        const feed = layoutNode({ height: 750, scroll: 5000 });
        const records = new Map();
        const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records,
            band: () => (bar ? { top: bar, bottom: 750 } : null) });
        const card = layoutNode({ classes: ['chat-live-card'], data: { 'data-task-id': 'open-1', 'data-expanded': '1' }, y: 2020, height: 470, parent: feed });
        const line = layoutNode({ classes: ['chat-live-line'], data: { 'data-live-line-key': 'line-1' }, y: 90, height: 80, parent: card });
        const after = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:after' }, y: 2500, height: 120, parent: feed });
        records.set('open-1', { groupId: 'open-1', root: card, items: [{ lineKey: 'line-1' }] });
        feed.scrollTop = 2000;
        const anchor = anchors.captureVisibleTimelineAnchor();
        assert.equal(anchor.node, bar ? line : card, bar ? 'under the bar the line inside is read' : 'the card heads the band');
        card.attrs['data-expanded'] = '0';
        card.height = 166;
        line.height = 0;
        after.y = 2196;
        assert.equal(anchors.restoreVisibleTimelineAnchor(anchor), true);
        if (bar) assert.equal(after.getBoundingClientRect().top, 500, 'under the bar the row after the card stays');
        else assert.equal(card.getBoundingClientRect().top, 20, 'with no bar the card keeps its own top');
    }
});

test('the row read is the first in the read band, not a row under the bar', () => {
    for (const bar of [88, 0]) {
        const feed = layoutNode({ height: 750, scroll: 5000 });
        const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: new Map(),
            band: () => (bar ? { top: bar, bottom: 750 } : null) });
        const under = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:under' }, y: 2000, height: 60, parent: feed });
        const read = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:read' }, y: 2070, height: 100, parent: feed });
        feed.scrollTop = 2000;
        const anchor = anchors.captureVisibleTimelineAnchor();
        assert.equal(anchor.node, bar ? read : under, bar ? 'the bar covers the first row' : 'no bar: the first row is read');
        assert.equal(anchor.offset, bar ? 70 : 0, 'offsets stay feed-relative');
    }
});

test('a row whose picture still loads above the band is passed over; one whose picture starts in the band holds', () => {
    // A late picture grows when it lands: above the band's top it grows up out of view, so the row after it is read;
    // starting in the band it grows down, and its own row stays the place.
    for (const top of [40, 100]) {
        const feed = layoutNode({ height: 750, scroll: 5000 });
        const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: new Map(), band: () => ({ top: 88, bottom: 750 }) });
        const photo = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:photo' }, y: 2000 + top, height: 260, parent: feed });
        const picture = layoutNode({ tag: 'img', y: 0, height: 200, parent: photo });
        picture.complete = false;
        const next = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:next' }, y: 2310 + top, height: 100, parent: feed });
        feed.scrollTop = 2000;
        assert.equal(anchors.captureVisibleTimelineAnchor().node, top < 88 ? next : photo,
            top < 88 ? 'a picture above the band grows out of it' : 'a picture in the band is the place read');
        picture.complete = true;
        assert.equal(anchors.captureVisibleTimelineAnchor().node, photo, 'a picture landed is no reason to pass its row');
    }
});

test('captureVisibleTimelineAnchor ignores collapsed stack rows with zero rects before and after a straddling card', () => {
    const feed = layoutNode({ y: 0, height: 844, scroll: 5000 });
    feed.offsetHeight = 844;
    const records = new Map();
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records });
    const makeHiddenStackRow = (id) => {
        const hidden = layoutNode({
            classes: ['chat-bubble', 'chat-relay-note'],
            data: { 'data-history-id': id, 'data-deck-tucked': '1' },
            y: 0, height: 0, parent: feed,
        });
        hidden.getBoundingClientRect = () => ({ top: 0, bottom: 0, left: 0, right: 0, width: 0, height: 0 });
        hidden.getClientRects = () => [];
        return hidden;
    };

    const earlyStackRow = makeHiddenStackRow('stack:early');
    layoutNode({
        classes: ['chat-bubble', 'chat-card-bubble'],
        data: { 'data-history-id': 'card:straddle' },
        y: 1800, height: 300, parent: feed,
    });
    const middleStackRow = makeHiddenStackRow('stack:middle');
    const visibleFollowing = layoutNode({
        classes: ['chat-bubble'],
        data: { 'data-history-id': 'row:visible' },
        y: 2120, height: 120, parent: feed,
    });
    feed.scrollTop = 2000;

    const anchor = anchors.captureVisibleTimelineAnchor();
    assert.notEqual(anchor.node, earlyStackRow);
    assert.notEqual(anchor.node, middleStackRow);
    assert.equal(anchor.node, visibleFollowing);
});

test('a shrink above that clamps scrollTop before reflow still restores the exact 1600 px place with or without CSS anchoring', async () => {
    const priorCss = globalThis.CSS;
    try {
        for (const cssSupports of [undefined, { supports: () => true }]) {
            globalThis.CSS = cssSupports;
            let maxScroll = 2200, top = 1950;
            const feed = layoutNode({ height: 400, scroll: 2200 });
            feed.offsetHeight = 400;
            feed.clientWidth = 600;
            const messages = Object.create(feed);
            Object.defineProperty(messages, 'scrollHeight', { get: () => 400 + maxScroll });
            Object.defineProperty(messages, 'scrollTop', {
                get: () => top,
                set: (v) => { top = Math.max(0, Math.min(maxScroll, v)); feed.scrollTop = top; },
            });
            messages.scrollTop = 1950;
            const row = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:clamped' }, y: 1990, height: 120, parent: feed });
            const anchors = createTimelineAnchors({ messagesDiv: messages, liveCardRecords: new Map() });
            const anchor = anchors.captureVisibleTimelineAnchor();
            await Promise.resolve(); // settle microtasks as before a later ResizeObserver reflow
            // An element above shrinks by 350 px; the browser clamps scrollTop from 1950 to the new max 1850 before reflow.
            maxScroll = 1850;
            row.y = 1640;
            messages.scrollTop = 1850;
            assert.equal(anchors.restoreVisibleTimelineAnchor(anchor), true);
            assert.equal(messages.scrollTop, 1600, `expected 1600 when CSS=${Boolean(cssSupports)}`);
            assert.equal(row.getBoundingClientRect().top - messages.getBoundingClientRect().top, 40);
        }
    } finally {
        globalThis.CSS = priorCss;
    }
});

test('transient sending and routing notes step to the next message only when the note itself reaches the top edge', () => {
    const feed = layoutNode({ height: 750, scroll: 5000 });
    feed.offsetHeight = 750;
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: new Map() });

    // Case 5a: long message straddling top; a 60 px sending note below the read line (+40 px) disappears.
    const longBubble = layoutNode({ classes: ['chat-bubble', 'user'], data: { 'data-history-id': 'row:long' }, y: 1800, height: 500, parent: feed });
    const body = layoutNode({ classes: ['message'], y: 0, height: 440, parent: longBubble });
    const readLine = layoutNode({ y: 240, height: 24, parent: body });
    const sendingNote = layoutNode({ classes: ['msg-pending'], data: { 'data-ingress-unconfirmed': '1' }, y: 440, height: 60, parent: longBubble });
    const afterLong = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:after-long' }, y: 2314, height: 120, parent: feed });
    feed.scrollTop = 2000; // readLine is at +40 px; sendingNote is below it at [+240..+300]
    assert.equal(readLine.getBoundingClientRect().top, 40);

    const anchorBelow = anchors.captureVisibleTimelineAnchor();
    assert.equal(anchorBelow.node, longBubble, 'a note below the read passage does not step to the next message');
    longBubble.children.splice(longBubble.children.indexOf(sendingNote), 1);
    longBubble.height = 440;
    afterLong.y = 2254;
    assert.equal(anchors.restoreVisibleTimelineAnchor(anchorBelow), true);
    assert.equal(readLine.getBoundingClientRect().top - feed.getBoundingClientRect().top, 40, 'read line stays at +40 px');

    // Case 5b: reverse case where only .msg-routing-annotation (32 px) is visible at the top edge, next row at +34 px.
    feed.children.length = 0;
    const routedBubble = layoutNode({ classes: ['chat-bubble', 'user'], data: { 'data-history-id': 'row:routed' }, y: 1800, height: 220, parent: feed });
    layoutNode({ classes: ['message'], y: 0, height: 188, parent: routedBubble });
    const receipt = layoutNode({ classes: ['msg-routing-annotation'], y: 188, height: 32, parent: routedBubble });
    const nextRow = layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:next' }, y: 2034, height: 120, parent: feed });
    feed.scrollTop = 2000; // receipt crosses top at [-12..+20]; nextRow is at +34 px
    assert.equal(nextRow.getBoundingClientRect().top, 34);

    const anchorAtTop = anchors.captureVisibleTimelineAnchor();
    assert.equal(anchorAtTop.node, nextRow, '.msg-routing-annotation at the top edge steps to the following message');
    routedBubble.children.splice(routedBubble.children.indexOf(receipt), 1);
    routedBubble.height = 188;
    nextRow.y = 2002;
    assert.equal(anchors.restoreVisibleTimelineAnchor(anchorAtTop), true);
    assert.equal(nextRow.getBoundingClientRect().top - feed.getBoundingClientRect().top, 34, 'following row stays at +34 px');
});

// A Project work's portal in Main (work_portal.js): the card itself and its visible head are the reader's place there, so
// they return exactly; a line or Review the Project room holds is not Main's to return to.
test('a Project work portal in Main returns exactly as the place itself; its lines stay refused', () => {
    for (const head of [true, false]) {
        const feed = layoutNode({ height: 800, scroll: 5000 });
        const records = new Map();
        const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records, band: () => ({ top: 88, bottom: 750 }) });
        const card = layoutNode({ classes: ['chat-live-card'], data: { 'data-task-id': 'portal-1', 'data-portal': '1' }, y: 1700, height: 300, parent: feed });
        // The card crosses the band top at 88; the title, when shown, starts below it at 100.
        layoutNode({ data: { 'data-live-title': '' }, y: 190, height: head ? 40 : 0, parent: card });
        layoutNode({ classes: ['chat-live-line'], data: { 'data-live-line-key': 'line-1' }, y: 220, height: 0, parent: card });
        layoutNode({ classes: ['chat-bubble'], data: { 'data-history-id': 'row:after' }, y: 2100, height: 120, parent: feed });
        records.set('portal-1', { groupId: 'portal-1', root: card, items: [{ lineKey: 'line-1' }] });
        feed.scrollTop = 1790;
        const saved = anchors.serializeTimelineAnchor();
        assert.equal(saved.lineKey ? 'line' : saved.anchorRole ? 'head' : 'card', head ? 'head' : 'card', 'its own visible part is the place');
        feed.scrollTop = 0;
        assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { exact: true }), true, `${head ? 'head' : 'card'}: exact`);
        assert.equal(feed.scrollTop, 1790, 'back where it was read');
    }
    const feed = layoutNode({ height: 800, scroll: 5000 });
    const records = new Map();
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records, band: () => ({ top: 88, bottom: 750 }) });
    const card = layoutNode({ classes: ['chat-live-card'], data: { 'data-task-id': 'portal-1' }, y: 1700, height: 300, parent: feed });
    layoutNode({ data: { 'data-live-title': '' }, y: 170, height: 40, parent: card });
    layoutNode({ classes: ['chat-live-line'], data: { 'data-live-line-key': 'line-1' }, y: 230, height: 40, parent: card });
    records.set('portal-1', { groupId: 'portal-1', root: card, items: [{ lineKey: 'line-1' }] });
    feed.scrollTop = 1790;
    const saved = anchors.serializeTimelineAnchor();
    assert.equal(saved.lineKey, 'line-1');
    card.attrs['data-portal'] = '1';
    assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { exact: true }), false, 'a line the Project room holds is no exact place in Main');
    assert.equal(anchors.restoreVisibleTimelineAnchor(saved, { cardOnly: true }), true, 'the card itself is still the nearest place');
});
