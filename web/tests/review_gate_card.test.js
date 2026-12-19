import assert from 'node:assert/strict';
import test from 'node:test';
import { reviewGateLine, syncReviewGateItem } from '../modules/review_gate_card.js';
import { renderLiveCardMeta } from '../modules/chat_activity.js';
import { createChatInstance } from '../modules/chat.js';
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

const LONG = `[CRITICAL] [triad] tests_affected: ${'the changed contract has no test of its refusal; '.repeat(8)}`.trim();
const WHY = `The lock order is intended: ${'the writer takes the store first and the counter second; '.repeat(5)}`.trim();
const fact = (count, reason = 'critical_findings', taskId = 'work-1') => ({ count, latest: {
    reason, task_id: taskId, text: LONG, at: '2026-11-11T10:00:00+00:00' } });
const continued = (count, rationale = WHY) => ({ count, latest: { at: '2026-11-11T10:01:00+00:00',
    disposition: 'rejected', rationale, reason: 'critical_findings', record_id: 'rec-1' } });
const landed = (count) => ({ count, latest: { sha: 'abc123def4567890'.padEnd(40, '0'), at: '2026-11-11T10:02:00+00:00' } });
const skills = (count, skill = 'weather', reason = 'review_problems', door = 'turned_on', taskId = 'work-1') => ({ count,
    latest: { skill, reason, door, task_id: taskId, at: '2026-11-15T10:03:00+00:00' } });

test('the field names each recorded part, twin of review_overrides.card_line', () => {
    assert.equal(reviewGateLine({ count: 2, latest: { reason: 'review_quorum' } }),
        'Review: FAIL or no verdict 2× (latest: review quorum)');
    assert.equal(reviewGateLine({ count: 12 }), 'Review: FAIL or no verdict 12× (latest: unknown)');
    assert.equal(reviewGateLine({ ...fact(3), continued: continued(1, 'the lock order is intended'), landed: landed(2) }),
        'Review: FAIL or no verdict 3× (latest: critical findings) · author continued 1× (latest: rejected — "the lock '
        + 'order is intended") · landed over it: 2 commits');
    assert.equal(reviewGateLine({ continued: continued(2), landed: landed(1) }),
        `Review: author continued 2× over critical findings (latest: rejected — "${Array.from(WHY).slice(0, 79).join('')
            .trimEnd()}…") · landed over it: 1 commit`, 'a part another work counted is absent here, not zero: the next '
        + 'part names what it went over');
    assert.equal(reviewGateLine({ landed: landed(2) }), 'Review: landed over a FAIL or no verdict: 2 commits',
        'a landing alone names what it went over');
    assert.equal(reviewGateLine({ count: 1, continued: {}, landed: { count: 0 } }),
        'Review: FAIL or no verdict 1× (latest: unknown)', 'an old field shows no zero for a part it never recorded');
    for (const none of [undefined, null, {}, { count: 0 }, { count: '3' }, { continued: { count: 0 } }, 'fact']) {
        assert.equal(reviewGateLine(none), '');
    }
    assert.doesNotMatch(reviewGateLine({ ...fact(1), continued: continued(1), landed: landed(1) }), /Blocking|PASS|merged/);
    assert.equal(reviewGateLine({ ...fact(1), skills: skills(2, 'calendar') }),
        'Review: FAIL or no verdict 1× (latest: critical findings) · 2 skills left on over review problems or no verdict (latest: "calendar")');
    assert.equal(reviewGateLine({ skills: skills(1) }), 'Review: skill "weather" left on over review problems');
    assert.equal(reviewGateLine({ skills: { count: 0, latest: {} } }), '');
});

test('a skill left on over its review is its own part: its own headline alone, one more line beside the others', () => {
    const record = { groupId: 'work-1', items: [] };
    assert.equal(syncReviewGateItem(record, { review_overrides: { skills: skills(1) } }), true);
    assert.equal(record.items[0].headline, 'Skill left on without a passed review');
    assert.equal(record.items[0].body, 'Ouroboros turned on skill "weather" although its review found problems.');
    assert.equal(syncReviewGateItem(record, { review_overrides: { skills: skills(1) } }), false, 'the same skill again is no news');
    const more = { ...fact(1), skills: skills(3, 'calendar', 'no_review_verdict', 'after_review', 'child-7') };
    assert.equal(syncReviewGateItem(record, { review_overrides: more }), true, 'a part that grew is news');
    assert.equal(record.items.length, 1);
    assert.equal(record.items[0].headline, 'Review returned FAIL or no verdict');
    assert.ok(record.items[0].body.endsWith('\n3 skills were left on over review problems or no verdict. Latest: Skill "calendar" '
        + 'was left on although no review passed its current files (task child-7).'));
    assert.equal(record.items[0].bodyFormat, 'text', 'its lines stay lines and a quoted finding is never read as Markdown');
    assert.equal(record.items[0].sourceTs, '2026-11-15T10:03:00+00:00');
    const accepted = { groupId: 'work-2', items: [] };
    syncReviewGateItem(accepted, { review_overrides: { skills: skills(1, 'weather', 'no_review_verdict', 'author_finish', 'work-2') } });
    assert.equal(accepted.items[0].body,
        'Skill "weather" stayed on because Ouroboros accepted it as its author, although no review passed its current files.');
    // A skill left on again in the same work keeps its count and moves its latest: the newer read replaces the line
    // and the item, an older one arriving late does not.
    const first = skills(1, 'weather', 'no_review_verdict', 'turned_on', 'work-3');
    const later = { ...first, latest: { ...first.latest, reason: 'review_problems', door: 'after_review', at: '2026-11-15T10:09:00+00:00' } };
    const again = { groupId: 'work-3', items: [] };
    syncReviewGateItem(again, { review_overrides: { skills: first } });
    assert.equal(syncReviewGateItem(again, { review_overrides: { skills: later } }), true, 'the same count with a newer latest is news');
    assert.equal(again.reviewGateLine, 'Review: skill "weather" left on over review problems');
    assert.equal(again.items[0].body, 'Skill "weather" was left on although its review found problems.');
    assert.equal(syncReviewGateItem(again, { review_overrides: { skills: first } }), false, 'an older read never replaces a newer one');
    assert.equal(again.reviewGateLine, 'Review: skill "weather" left on over review problems');
});

test('Details names the local replacement that was left on over its review', () => {
    const record = { groupId: 'work-1', items: [] };
    assert.equal(syncReviewGateItem(record, { review_overrides: {
        skills: skills(1, 'weather', 'review_problems', 'candidate_activate'),
    } }), true);
    assert.equal(record.reviewGateLine, 'Review: skill "weather" left on over review problems');
    assert.equal(record.items[0].body,
        'Ouroboros installed a local replacement for skill "weather" and left it on although its review found problems.');
});

test('a skill left on again is ordered by its repeat count, whatever its clock read', () => {
    // review_overrides.note_skill_over_review counts each repeat of a seen skill in `again`, in the same write. The
    // times are what a coarse clock gives (one tick for every write) and a clock stepped back afterwards.
    const tick = '2026-11-15T10:03:00+00:00', back = '2026-11-15T10:02:00+00:00';
    const note = (again, reason, door, at) => ({ count: 1, again, seen: ['weather'],
        latest: { skill: 'weather', reason, door, task_id: 'work-4', at } });
    const outcome = { count: 1, latest: { reason: 'critical_findings', task_id: 'work-4', text: 'finding', at: tick } };
    const reads = [
        ['the first note', { skills: note(0, 'review_problems', 'after_review', tick) }, true],
        ["another task's outcome in the same tick", { ...outcome, skills: note(0, 'review_problems', 'after_review', tick) }, true],
        ['only the door changed, same tick', { ...outcome, skills: note(1, 'review_problems', 'turned_on', tick) }, true],
        ['only the reason changed, clock stepped back', { ...outcome, skills: note(2, 'no_review_verdict', 'turned_on', back) }, true],
        ['the same read twice', { ...outcome, skills: note(2, 'no_review_verdict', 'turned_on', back) }, false],
        ['an older read arriving late', { ...outcome, skills: note(1, 'review_problems', 'turned_on', tick) }, false],
    ];
    const record = { groupId: 'work-4', items: [] };
    for (const [why, fact, news] of reads) assert.equal(syncReviewGateItem(record, { review_overrides: fact }), news, why);
    assert.equal(record.items.length, 1);
    assert.equal(record.reviewGateLine,
        'Review: FAIL or no verdict 1× (latest: critical findings) · skill "weather" left on with no review verdict');
    assert.ok(record.items[0].body.endsWith('\nOuroboros turned on skill "weather" although no review passed its current files.'));
    assert.equal(record.items[0].sourceTs, tick, 'the item keeps the real times it was given, dated by the newest');
    // A fact stored before `again` existed orders its reads by time as before; a malformed `again` counts nothing.
    const legacy = { groupId: 'work-5', items: [] };
    const old = (at, door, extra = {}) => ({ skills: { count: 1, seen: ['weather'], ...extra,
        latest: { skill: 'weather', reason: 'review_problems', door, at } } });
    assert.equal(syncReviewGateItem(legacy, { review_overrides: old(tick, 'after_review') }), true);
    assert.equal(syncReviewGateItem(legacy, { review_overrides: old(back, 'turned_on') }), false);
    for (const bad of [-1, 1.5, '2', null, true]) {
        assert.equal(syncReviewGateItem(legacy, { review_overrides: old(tick, 'turned_on', { again: bad }) }), false, String(bad));
    }
    assert.equal(syncReviewGateItem(legacy, { review_overrides: old('2026-11-15T10:04:00+00:00', 'turned_on') }), true);
    assert.equal(legacy.items[0].body, 'Ouroboros turned on skill "weather" although its review found problems.');
});

test('one Details item and one meta phrase, replaced in place; an older read never wins', () => {
    const record = { groupId: 'work-1', items: [], metaEl: { isConnected: true, innerHTML: '' } };
    assert.equal(syncReviewGateItem(record, {}), false);
    assert.equal(syncReviewGateItem(record, { review_overrides: fact(11) }), true);
    assert.equal(syncReviewGateItem(record, { review_overrides: fact(11) }), false, 'the same decision again changes nothing');
    assert.equal(syncReviewGateItem(record, { review_overrides: fact(12, 'review_quorum', 'child-1') }), true);
    assert.equal(syncReviewGateItem(record, { review_overrides: fact(11) }), false, 'a stale read keeps the newer count');
    const decided = { ...fact(12, 'review_quorum', 'child-1'), continued: continued(1) };
    assert.equal(syncReviewGateItem(record, { review_overrides: decided }), true, "the author's continuation is news");
    assert.equal(syncReviewGateItem(record, { review_overrides: fact(12, 'review_quorum', 'child-1') }), false,
        'a read from before the continuation keeps it');
    assert.equal(syncReviewGateItem(record, { review_overrides: { ...decided, landed: landed(1) } }), true, 'so is a landing');
    assert.equal(record.items.length, 1);
    const [item] = record.items;
    assert.equal(item.headline, 'Review returned FAIL or no verdict');
    assert.equal(item.sourceTs, '2026-11-11T10:02:00+00:00', 'the newest part dates the item');
    assert.match(item.body, /^A review of this work returned FAIL or no verdict 12 times\./);
    assert.match(item.body, /\nLatest \(task child-1\): review quorum — \[CRITICAL\]/);
    assert.ok(item.body.includes(`${LONG}\n`), 'Details shows the stored reason as stored (its head, review_overrides.py)');
    assert.ok(item.body.includes(`\nThe author explicitly continued once; latest: rejected — "${WHY}"\n`),
        "Details quotes the author's stored head whole");
    assert.ok(item.body.endsWith('\nLanded over it: 1 commit; latest: abc123def456'));
    assert.doesNotMatch(item.body, /Blocking|prohibit/);
    const successor = { groupId: 'work-2', items: [] };  // a Continue successor counts no outcome of its own
    assert.equal(syncReviewGateItem(successor, { review_overrides: { continued: continued(1), landed: landed(1) } }), true);
    assert.ok(successor.items[0].body.startsWith('The author explicitly continued once over critical findings; latest: '));
    assert.ok(successor.items[0].body.endsWith('\nLanded over it: 1 commit; latest: abc123def456'));
    const alone = { groupId: 'work-3', items: [] };
    assert.equal(syncReviewGateItem(alone, { review_overrides: { landed: landed(2) } }), true);
    assert.equal(alone.items[0].body, 'Landed over a FAIL or no verdict: 2 commits; latest: abc123def456');
    const { prior } = installDom();
    try {
        renderLiveCardMeta(record);
    } finally { restoreDom(prior); }
    assert.ok(record.metaEl.innerHTML.includes(reviewGateLine({ ...decided, landed: landed(1) })));
    assert.doesNotMatch(record.metaEl.innerHTML, /CRITICAL/, 'the compact line never carries the long text');
    assert.ok(!record.metaEl.innerHTML.includes(WHY), "nor the author's whole reason");
});

function chat(mount, ws) {
    return createChatInstance({ ws, state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }),
            gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} },
        chatId: 1, idPrefix: 'chat', mountEl: mount });
}

test('a live decision marks the work card, never a row or a child card, and Details keeps it after the end', async () => {
    const id = 'work-1';
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith(`/api/tasks/${id}`) ? { task_id: id, status: 'running', review_overrides: fact(11) }
            : String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: [] } : { active_direct_turns: [] } }));
    const handlers = new Map();
    const ws = { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); }, isConnected: () => true, send() {} };
    let instance;
    try {
        instance = chat(mount, ws);
        await new Promise((resolve) => setTimeout(resolve, 0));
        handlers.get('chat')({ task_id: id, chat_id: 1, role: 'system', is_progress: true,
            content: 'Changing my body', ts: '2026-11-11T09:59:59Z' });
        const messages = globalThis.document.byId.get('chat-messages');
        const before = messages.children.length;
        handlers.get('log')({ chat_id: 1, data: { type: 'review_advisory_override', task_id: 'child-1', work_task_id: id,
            block_reason: 'critical_findings', review_overrides: fact(12, 'critical_findings', 'child-1') } });
        const card = walkCard(messages, id);
        assert.match(card.querySelector('[data-live-meta]').innerHTML,
            /Review: FAIL or no verdict 12× \(latest: critical findings\)/);
        assert.equal(messages.children.length, before, 'no row joins the feed');
        assert.equal(walkCard(messages, 'child-1'), null, "the work's card holds it, no card is minted for the actor");
        const toggle = () => card.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        if (card.dataset.expanded !== '1') toggle();
        await new Promise((resolve) => setTimeout(resolve, 0));  // the Details read answers an older count
        assert.match(card.querySelector('[data-live-meta]').innerHTML, /FAIL or no verdict 12×/);
        assert.equal(card.querySelector('[data-live-timeline]').children
            .filter((node) => node.dataset.liveLineKey === `review-gate-${id}`).length, 1);
        handlers.get('chat')({ task_id: id, chat_id: 1, role: 'system', system_type: 'task_summary',
            content: 'Finished.', task_terminal_status: 'completed', ts: '2026-11-11T10:05:00Z' });
        assert.equal(card.dataset.finished, '1');
        assert.match(card.querySelector('[data-live-meta]').innerHTML, /FAIL or no verdict 12×/);
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('a page load shows the field from its history row, before Details and without a detail read', async () => {
    // The history endpoint carries the work's fact on its summary row (gateway/history.py); a work without one shows
    // nothing. Opening the card is not needed, and no card fetches its detail for it. The next read's fact redraws the
    // same card even when a skill left on again kept its count and its time read the same tick: `again` tells them
    // apart (review_overrides.note_skill_over_review).
    const cold = (again, reason) => ({ ...fact(3), continued: continued(1), landed: landed(1),
        skills: { ...skills(1, 'weather', reason), again, seen: ['weather'] } });
    const rows = ['cold-work', 'plain-work'].flatMap((id) => [
        { task_id: id, chat_id: 1, role: 'system', is_progress: true, content: 'Changed my body', ts: '2026-11-11T09:00:00Z' },
        { task_id: id, chat_id: 1, role: 'system', system_type: 'task_summary', content: 'Finished.',
            task_terminal_status: 'completed', ts: '2026-11-11T09:10:00Z',
            ...(id === 'cold-work' ? { review_overrides: cold(1, 'review_problems') } : {}) },
    ]);
    const reads = [];
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () => {
        if (String(url).startsWith('/api/tasks/')) reads.push(String(url));
        return String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: rows } : { active_direct_turns: [] };
    } }));
    let instance;
    try {
        instance = chat(mount, { on() { return () => {}; }, isConnected: () => true, send() {} });
        await instance.refreshHistory({ revision: 1 });
        const card = (id) => walkCard(globalThis.document.byId.get('chat-messages'), id);
        const meta = (id) => card(id).querySelector('[data-live-meta]').innerHTML;
        assert.ok(meta('cold-work').includes(reviewGateLine(cold(1, 'review_problems'))));
        assert.match(meta('cold-work'), /· landed over it: 1 commit · skill "weather" left on over review problems/);
        assert.doesNotMatch(meta('plain-work'), /Review:/, 'a row without the fact shows no field');
        const shown = card('cold-work');
        rows[1].review_overrides = cold(2, 'no_review_verdict');  // the same skill left on again, in the same tick
        await instance.refreshHistory({ revision: 2 });
        assert.equal(card('cold-work'), shown, 'the next read redraws the same card');
        assert.ok(meta('cold-work').includes(reviewGateLine(cold(2, 'no_review_verdict'))));
        assert.doesNotMatch(meta('cold-work'), /over review problems/);
        assert.deepEqual(reads, [], 'no per-card detail read');
    } finally { instance?.destroy(); restoreDom(prior); }
});
