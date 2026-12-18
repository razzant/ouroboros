import assert from 'node:assert/strict';
import test from 'node:test';

import { mergeReviewGroup, reviewGroupFromHistoryRow, reviewGroupFromLifecycle } from '../modules/review_presentation.js';

const group_id = 'task:root:alpha';
const ts = '2026-12-15T10:00:00+00:00';
const saved = (offset, job_id, status, fields = {}) => ({
    ts, task_id: 'initiator', text: `Result ${offset}`, job_id, status,
    content_hash: 'snapshot', job_status: 'succeeded', executions: [],
    skill: 'alpha', group_id, presentation_owner_task_id: 'root',
    history_id: `chat:${offset}`, history_position: { source: 'chat', offset }, ...fields,
});

// Surviving rows in _fold_task_bound_skill_reviews order (history.py). The
// winner is the outer row; group.status and group.verdict are not on the wire.
function page(...rows) {
    return reviewGroupFromHistoryRow({
        ...rows.at(-1), system_type: 'skill_review',
        review_group: {
            surface: 'skill', id: group_id, skill: 'alpha', presentation_owner_task_id: 'root',
            projected_attempt_count: rows.length, count_is_authoritative: false,
            attempts: rows.map((row, index) => ({ ...row, superseded: index < rows.length - 1 })),
        },
    });
}

function expectSplit(whole, sequence) {
    const expected = mergeReviewGroup(new Map(), whole);
    const store = new Map();
    for (const part of sequence) mergeReviewGroup(store, part);
    assert.deepEqual(store.get(group_id), expected);
    for (const part of sequence) {
        const before = store.get(group_id);
        assert.strictEqual(mergeReviewGroup(store, part), before);
    }
    assert.equal(store.get(group_id).countIsAuthoritative, false);
}

test('jobless rows with identical snapshot ordinals retain their text after split and re-read', () => {
    const ordinals = { review_round: 4, snapshot_attempt: 1 };
    const legacyA = saved(90, '', 'warnings', ordinals);
    const legacyB = saved(100, '', 'blockers', ordinals);
    const newest = saved(110, 'job-2', 'clean', { record_id: 'rec-2' });
    const whole = page(legacyA, legacyB, newest);
    assert.equal(whole.attemptCount, 3);
    assert.equal(new Set(whole.attempts.map((attempt) => attempt.id)).size, 3);
    assert.deepEqual(whole.attempts.map((attempt) => attempt.summary), ['Result 90', 'Result 100', 'Result 110']);
    expectSplit(whole, [page(newest), page(legacyB), page(legacyA)]);
});

test('saved time orders attempts first, with numeric chat offset breaking equal-time ties', () => {
    for (const [olderOffset, olderTs] of [[90, ts], [110, '2026-12-15T09:00:00+00:00']]) {
        const older = saved(olderOffset, 'job-b', 'blockers', { ts: olderTs });
        const newer = saved(100, 'job-a', 'clean');
        const whole = page(older, newer);
        assert.equal(whole.verdict, 'clean');
        expectSplit(whole, [page(newer), page(older)]);
        expectSplit(whole, [page(older), page(newer)]);
    }
});

test('same job keeps the latest saved snapshot, including its detail source and execution facts', () => {
    for (const newerTime of [ts, '2026-12-15T11:00:00+00:00']) {
        const stale = saved(90, 'job-1', 'clean', { record_id: 'rec-stale' });
        const current = saved(100, 'job-1', 'blockers', {
            ts: newerTime, record_id: 'rec-current', snapshot_revised: true,
            executions: [{ kind: 'api', model: 'current' }],
        });
        const later = saved(110, 'job-2', 'warnings', { ts: newerTime });
        const whole = page(current, later);  // a whole read discards stale because its job_id is the same
        assert.equal(whole.attempts[0].detailRef.recordId, 'rec-current');
        expectSplit(whole, [page(current, later), page(stale)]);
        expectSplit(whole, [page(later), page(current), page(stale)]);
        expectSplit(page(current), [page(current), page(stale)]);
    }
});

const lifecycle = (job_id, status, finished_at = '2026-12-15T12:00:00+00:00') => reviewGroupFromLifecycle({ lifecycle: {
    kind: 'review', target: 'alpha', group_id, presentation_owner_task_id: 'root',
    job_id, status, finished_at,
} });

test('a stale same-job page cannot replace the group header when another job has lifecycle only', () => {
    const store = new Map();
    mergeReviewGroup(store, lifecycle('job-0', 'succeeded', '2026-12-15T09:00:00+00:00'));
    const current = mergeReviewGroup(store, page(saved(100, 'job-1', 'warnings', { job_status: '' })));
    assert.equal(current.verdict, 'warnings');
    const stale = page(saved(90, 'job-1', 'clean'));
    assert.strictEqual(mergeReviewGroup(store, stale), current);
});

test('the latest saved snapshot can be lifecycle-only without inheriting an earlier verdict', () => {
    const older = saved(90, 'job-1', 'clean');
    const newer = saved(100, 'job-1', 'completed');
    const whole = page(newer);
    assert.equal(whole.verdict, '');
    assert.equal(whole.tone, 'neutral');
    expectSplit(whole, [page(newer), page(older)]);
});

test('live activity does not supersede saved review evidence, and a late lifecycle failure stays visible', () => {
    const store = new Map();
    const current = page(saved(100, 'job-1', 'clean'));
    mergeReviewGroup(store, lifecycle('job-1', 'running'));
    assert.equal(mergeReviewGroup(store, current).state, 'terminal');
    assert.equal(mergeReviewGroup(store, lifecycle('job-1', 'running')).state, 'terminal');
    assert.equal(mergeReviewGroup(store, lifecycle('job-1', 'failed')).tone, 'error');
    const earlier = page(saved(90, 'job-1', 'blockers'));
    const after = mergeReviewGroup(store, earlier);
    assert.equal(after.state, 'terminal');
    assert.equal(after.verdict, 'clean');
    assert.equal(after.attempts[0].tone, 'error');
    assert.equal(after.activeCount, 0);

    const newerJob = mergeReviewGroup(store, lifecycle('job-2', 'succeeded'));
    assert.equal(newerJob.verdict, '');
    assert.equal(newerJob.tone, 'neutral');
    assert.equal(mergeReviewGroup(store, earlier).verdict, '');
});
