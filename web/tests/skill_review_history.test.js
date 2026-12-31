import assert from 'node:assert/strict';
import test from 'node:test';

import { fillFindingsOnOpen, installedSkillCardElement, patchInstalledSkillEnrichment, renderInstalledSkillCard } from '../modules/skill_card_renderer.js';
import { installCardDom } from './helpers/card_dom.js';

test('skill card shows the current review round over the runner-bounded ten-row window', () => {
    const history = Array.from({ length: 10 }, (_, idx) => ({
        status: 'clean',
        content_hash: `snapshot-${idx}`,
        group_id: 'manual:alpha',
        review_round: idx + 3,
        snapshot_attempt: 1,
        snapshot_revised: idx === 9,
        raw_actor_records: [{ raw_text: 'must stay private' }],
    }));
    const skill = {
        name: 'alpha',
        type: 'instruction',
        version: '1.0.0',
        description: 'test',
        source: 'external',
        enabled: false,
        review_status: 'clean',
        review_gate: { executable_review: true },
        review_findings: [],
        permissions: [],
        grants: {},
        skill_review: {
            current: history[history.length - 1],
            history,
        },
    };

    const html = renderInstalledSkillCard(skill);

    assert.match(html, /Skill review round 12 — snapshot snapshot-9 \(attempt 1\) — revised snapshot/);
    assert.match(html, /<details class="ui-disclosure skills-review-history ui-rich-content">/);
    assert.match(html, /Review history \(10\)/);
    assert.doesNotMatch(html, /must stay private/);
});

test('a bounded history window names the exact omitted remainder in its label', () => {
    const history = Array.from({ length: 10 }, (_, idx) => ({
        status: 'clean',
        content_hash: `snapshot-${idx}`,
        group_id: 'manual:alpha',
        review_round: idx + 15,
        snapshot_attempt: 1,
    }));
    const skill = {
        name: 'alpha',
        type: 'instruction',
        version: '1.0.0',
        description: 'test',
        source: 'external',
        enabled: false,
        review_status: 'clean',
        review_gate: { executable_review: true },
        review_findings: [],
        permissions: [],
        grants: {},
        skill_review: {
            current: history[history.length - 1],
            history,
            history_omitted: 14,
        },
    };

    const html = renderInstalledSkillCard(skill);
    assert.match(html, /Review history \(10 of 24\)/);
});

for (const [hash, label] of [['old-files', 'Earlier files'], ['new-files', 'Last in-place review']]) {
    test(`distinguish the replacement verdict from the installed job for ${hash}`, () => {
        const job = { content_hash: hash, review_round: 2, review_status: 'clean', lifecycle_status: 'succeeded' };
        const html = renderInstalledSkillCard({
            name: 'alpha', type: 'instruction', version: '2.0.0', description: 'test', source: 'external', enabled: true,
            content_hash: 'new-files', review_status: 'blockers', review_gate: { executable_review: false },
            review_findings: [], permissions: [], grants: {}, skill_review: { current: job, history: [job] },
        });
        assert.match(html, /Review found problems; it doesn’t run until you decide\./);
        assert.ok(html.includes(`${label} · Skill review round 2 — snapshot ${hash} (attempt 1) · clean</div>`));
        assert.deepEqual(historyOutcomes(html), [{ line: 'clean', reason: null }]);
    });
}

function reviewCard(skillReview) {
    return renderInstalledSkillCard({
        name: 'alpha', type: 'instruction', version: '1.0.0', description: 'test',
        source: 'external', enabled: false, review_status: 'pending',
        review_gate: { executable_review: false }, review_findings: [],
        permissions: [], grants: {}, skill_review: skillReview,
    });
}

const REASON_ROW = '(?:<div class="skills-review-reason"( title="[^"]*")?>Reason: ([^<]*)</div>)?';
// The current run reads as one meta line in Details (no bold title, no hover title on a long reason).

function currentOutcome(html) {
    const match = html.match(new RegExp(`<div class="skills-review-current">Last in-place review · Skill review round [^<]*? · ([^<]*)</div>${REASON_ROW}`));
    assert.ok(match, 'current review line is rendered');
    return { line: match[1], reason: match[3] ?? null, title: match[2] ?? null };
}

function historyOutcomes(html) {
    return [...html.matchAll(new RegExp(`<li>Skill review round \\d+ — snapshot [^ ]+ \\(attempt \\d+\\) · ([^<]*)${REASON_ROW}(?:<details class="ui-disclosure skills-review-reason">[\\s\\S]*?</details>)?</li>`, 'g'))]
        .map((match) => ({ line: match[1], reason: match[3] ?? null }));
}

const UNAVAILABLE_FAILED = 'review verdict unavailable · lifecycle failed';

// The job file keeps the lifecycle in `status` and the verdict in
// `review_status` (skill_review_runner._on_finished); a history row keeps the
// lifecycle in `job_status` and the verdict, or the lifecycle word when no
// verdict arrived, in `status` (_terminal_history_payload).
const OUTCOME_CASES = [
    {
        name: 'failed job without a verdict',
        current: { status: 'failed', lifecycle_status: 'failed', review_status: 'pending', terminal_reason: 'RuntimeError: reviewer offline' },
        history: { status: 'failed', job_status: 'failed', terminal_reason: 'RuntimeError: reviewer offline' },
        line: UNAVAILABLE_FAILED, reason: 'RuntimeError: reviewer offline',
    },
    {
        name: 'failed job whose result kept the pending verdict',
        current: { status: 'failed', lifecycle_status: 'failed', review_status: 'pending', terminal_reason: 'Skill file too large for one review pass' },
        history: { status: 'pending', job_status: 'failed', terminal_reason: 'Skill file too large for one review pass' },
        line: UNAVAILABLE_FAILED, reason: 'Skill file too large for one review pass',
    },
    {
        name: 'clean verdict whose dependency install failed',
        current: { status: 'failed', lifecycle_status: 'failed', review_status: 'clean', terminal_reason: 'pip exited with status 1' },
        history: { status: 'clean', job_status: 'failed', terminal_reason: 'pip exited with status 1' },
        line: 'clean · lifecycle failed', reason: 'pip exited with status 1',
    },
    {
        name: 'completed clean review',
        current: { status: 'completed', lifecycle_status: 'succeeded', review_status: 'clean', terminal_reason: 'succeeded' },
        history: { status: 'clean', job_status: 'succeeded', terminal_reason: 'succeeded' },
        line: 'clean', reason: null,
    },
    {
        name: 'completed job without a typed verdict',
        current: { status: 'completed', lifecycle_status: 'succeeded', review_status: 'pending', terminal_reason: 'succeeded' },
        history: { status: 'pending', job_status: 'succeeded', terminal_reason: 'succeeded' },
        line: 'pending', reason: null,
    },
    {
        name: 'interrupted job (dead owner)',
        current: { status: 'interrupted', lifecycle_status: 'interrupted', terminal_reason: 'owner_process_exited' },
        history: { status: 'interrupted', job_status: 'interrupted', terminal_reason: 'owner_process_exited' },
        line: 'review verdict unavailable · lifecycle interrupted', reason: 'owner_process_exited',
    },
    {
        name: 'timed-out job',
        current: { status: 'timeout', lifecycle_status: 'timeout', terminal_reason: 'TimeoutError: lifecycle deadline' },
        history: { status: 'timeout', job_status: 'timeout', terminal_reason: 'TimeoutError: lifecycle deadline' },
        line: 'review verdict unavailable · lifecycle timeout', reason: 'TimeoutError: lifecycle deadline',
    },
    {
        name: 'reason that only repeats the lifecycle word',
        current: { status: 'failed', lifecycle_status: 'failed', review_status: 'pending', terminal_reason: 'failed' },
        history: { status: 'failed', job_status: 'failed', terminal_reason: 'failed' },
        line: UNAVAILABLE_FAILED, reason: null,
    },
    {
        name: 'legacy verdict-only row',
        current: { status: 'pending' },
        history: { status: 'pending' },
        line: 'pending', reason: null,
    },
    {
        name: 'legacy row with no status at all',
        current: { review_round: 1 },
        history: { review_round: 1 },
        line: 'unknown', reason: null,
    },
];

test('a review run names its lifecycle outcome beside the verdict in both recorded shapes', () => {
    for (const item of OUTCOME_CASES) {
        const current = currentOutcome(reviewCard({ current: item.current, history: [] }));
        assert.deepEqual(
            { line: current.line, reason: current.reason },
            { line: item.line, reason: item.reason },
            `job file: ${item.name}`,
        );
        const rows = historyOutcomes(reviewCard({ current: { status: 'completed', review_status: 'clean' }, history: [item.history] }));
        assert.deepEqual(rows, [{ line: item.line, reason: item.reason }], `history row: ${item.name}`);
    }
});

test('a running review shows its lifecycle word with no reason', () => {
    const html = reviewCard({
        current: { status: 'running', lifecycle_status: 'running', terminal_reason: '' },
        history: [],
    });
    assert.deepEqual(currentOutcome(html), { line: 'running', reason: null, title: null });
});

test('a failed run never reads as pending and its history keeps the disclosed omission count', () => {
    const failed = { status: 'failed', job_status: 'failed', terminal_reason: 'RuntimeError: boom', review_round: 4 };
    const html = reviewCard({
        current: { status: 'failed', lifecycle_status: 'failed', review_status: 'pending', terminal_reason: 'RuntimeError: boom', review_round: 4 },
        history: [{ status: 'clean', job_status: 'succeeded', review_round: 3 }, failed],
        history_omitted: 2,
    });
    assert.equal(currentOutcome(html).line, UNAVAILABLE_FAILED);
    assert.doesNotMatch(html, /· pending</);
    assert.match(html, /Review history \(2 of 4\)/);
    assert.deepEqual(historyOutcomes(html).map((row) => row.line), ['clean', UNAVAILABLE_FAILED]);
});

test('a recorded reason is escaped and bounded after the outcome it explains', () => {
    const hostile = '<img src=x onerror="alert(1)">';
    const escaped = currentOutcome(reviewCard({
        current: { status: 'failed', lifecycle_status: 'failed', review_status: 'clean', terminal_reason: hostile },
        history: [],
    }));
    assert.equal(escaped.line, 'clean · lifecycle failed');
    assert.equal(escaped.reason, '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;');

    const giant = `ModuleNotFoundError: ${'x'.repeat(20_000)}`;
    const html = reviewCard({
        current: { status: 'failed', lifecycle_status: 'failed', review_status: 'pending', terminal_reason: giant },
        history: [{ status: 'failed', job_status: 'failed', terminal_reason: giant }],
    });
    const current = currentOutcome(html);
    assert.equal(current.line, UNAVAILABLE_FAILED);
    assert.ok(current.reason.length <= 420, `visible reason is bounded (${current.reason.length})`);
    assert.match(current.reason, /^ModuleNotFoundError: x+…\[truncated\]$/);
    assert.equal(current.title, null, 'nothing depends on a hover title; the full reason is a disclosure');
    assert.ok(html.includes(`<summary>Full reason</summary><div data-i18n-authored>${giant}</div>`), 'complete reason is also touch/keyboard accessible');
    // The tray names the cause too ("The review didn’t finish: …"); inside Details the outcome leads its reason.
    const record = html.slice(html.indexOf('skills-review-block'));
    assert.ok(record.indexOf(UNAVAILABLE_FAILED) < record.indexOf('ModuleNotFoundError'));
    assert.match(historyOutcomes(html)[0].reason, /…\[truncated\]$/);
});

// A card in the DOM double, ready to be patched the way a refresh patches it.
function mountedReviewCard(t, skill) {
    const dom = installCardDom();
    t.after(() => dom.restore());
    const card = installedSkillCardElement(dom.doc, skill, new Set(), new Set(), {}, {});
    dom.doc.body.appendChild(card);
    return { card, block: card.querySelector('.skills-review-block') };
}

const reviewRun = (extra = {}) => ({
    job_id: 'job-2', content_hash: 'bytes-v2', group_id: 'manual:alpha', review_round: 3, snapshot_attempt: 1,
    lifecycle_status: 'running', review_status: 'pending', status: 'running', source: 'tool', ...extra,
});

function reviewSkill(review, findings = []) {
    return {
        name: 'alpha', type: 'instruction', version: '1.0.0', description: 'Demo.', source: 'external', enabled: false,
        content_hash: 'bytes-v2', review_status: 'pending', review_gate: { executable_review: false },
        permissions: [], grants: {}, review_findings: findings, skill_review: review,
    };
}

// The double reads one compound selector at a time, so the findings block is sought inside the review block.
const findingsBlock = (block) => block.querySelector('[data-skill-findings="alpha"]');

test('a recorded ending arriving for an older run rewrites the review block that shows it', (t) => {
    const running = { job_id: 'job-1', content_hash: 'bytes-v1', group_id: 'manual:alpha', review_round: 2,
        snapshot_attempt: 1, job_status: 'running', status: 'pending', source: 'tool' };
    const ended = { ...running, snapshot_attempt: 2, job_status: 'succeeded', status: 'clean' };
    const current = reviewRun();
    const skill = reviewSkill({ current, history: [running, current], history_omitted: 0 });
    const { card, block } = mountedReviewCard(t, skill);
    assert.ok(block, 'Details carries the review block');
    assert.match(block.textContent, /round 2 — snapshot bytes-v1 \(attempt 1\) · pending/);

    // The same installed job, the same bytes, the same findings count: only the older run's recorded ending landed.
    skill.skill_review = { current, history: [ended, current], history_omitted: 0 };
    patchInstalledSkillEnrichment(card, skill, new Set(), new Set(), {}, {});

    assert.equal(card.querySelector('.skills-review-block'), block, 'the block is patched in place, the card is not rebuilt');
    assert.match(block.textContent, /round 2 — snapshot bytes-v1 \(attempt 2\) · clean/);
    assert.doesNotMatch(block.textContent, /round 2 — snapshot bytes-v1 \(attempt 1\)/);
});

test('a reworded finding replaces the list the reader already opened', (t) => {
    const current = reviewRun();
    const skill = reviewSkill({ current, history: [current], history_omitted: 0 },
        [{ verdict: 'blocker', item: 'Paths', reason: 'reads outside its own folder' }]);
    const { card, block } = mountedReviewCard(t, skill);
    const opened = findingsBlock(block);
    assert.ok(opened, 'the findings block is drawn with its count');
    opened.open = true;
    assert.equal(fillFindingsOnOpen(opened, [skill]), true, 'the list is built from the row already in memory');
    assert.match(opened.textContent, /reads outside its own folder/);

    // One finding before and after, the same job and bytes: only the reviewer's words changed.
    skill.review_findings = [{ verdict: 'blocker', item: 'Paths', reason: 'writes into the shared data root' }];
    patchInstalledSkillEnrichment(card, skill, new Set(), new Set(), {}, {});

    assert.doesNotMatch(block.textContent, /reads outside its own folder/, 'stale finding words do not survive the refresh');
    const fresh = findingsBlock(block);
    assert.equal(fresh, opened);
    assert.equal(fresh.open, true, 'the reader can see the correction without reopening the list');
    assert.equal(fillFindingsOnOpen(fresh, [skill]), false);
    assert.match(fresh.textContent, /writes into the shared data root/);
});

test('a refresh that changes nothing the block shows keeps its open findings list and its nodes', (t) => {
    const current = reviewRun();
    const skill = reviewSkill({ current, history: [current], history_omitted: 0 },
        [{ verdict: 'warning', item: 'Words', reason: 'says a secret out loud' }]);
    const { card, block } = mountedReviewCard(t, skill);
    const opened = findingsBlock(block);
    opened.open = true;
    assert.equal(fillFindingsOnOpen(opened, [skill]), true);
    const row = opened.querySelector('li');

    // A listing learned a new title for the skill: the heading follows, the review block keeps the reader's place.
    skill.catalog_title = 'Renamed by its source';
    patchInstalledSkillEnrichment(card, skill, new Set(), new Set(), {}, {});

    assert.equal(card.querySelector('.skills-review-block'), block);
    assert.equal(findingsBlock(block), opened, 'the opened disclosure keeps its identity');
    assert.equal(opened.open, true);
    assert.equal(opened.querySelector('li'), row, 'its built list is not rewritten');
    assert.match(opened.textContent, /says a secret out loud/);
    assert.match(card.querySelector('.skills-card-name').textContent, /Renamed by its source/);
});
