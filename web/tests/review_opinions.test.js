import test from 'node:test';
import assert from 'node:assert/strict';
import { createReviewPresentationController, reviewGroupFromHistoryRow, reviewGroupsFromTaskDetail, renderReviewsSection } from '../modules/review_presentation.js';
import { taskReviewSourceUrl, taskSkillReviewSourceUrl } from '../modules/api_client.js';
import { formatReviewProjection, reviewStateWords, seatStateView } from '../modules/review_record_card.js';
import { applyPayload, currentPayload, withPassiveLookups } from '../modules/i18n.js';

// Selected Reviews A (owner 25.10, quiz answer A): rows say what was reviewed and each reviewer's outcome in
// words; the recorded tokens, identifiers and codes stay in the one Record facts disclosure.
const panel = {
    record_id: 'record-a', surface: 'commit_gate', revision: 2, review_wave_id: 'wave-a', record_state: 'settled',
    subject: { kind: 'worktree', tree_sha: 'old-tree' }, goal: 'Readable saved Reviews',
    aggregate_signal: 'PASS', enforcement_impact: 'advisory', panel_facts: { strictness: 'advisory', pool: ['a', 'b'], seats: 2, chosen_by: 'ouroboros' },
    actors: [
        { slot_id: 'seat-one', model: 'same/model', observed_model: 'same/model', transport_status: 'success', parse_status: 'valid', semantic_verdict: 'PASS',
            findings: [{ item: 'A useful note', reason: 'Still present with PASS' }], findings_omitted: 4,
            sources: [{ role: 'response', part: 'change,coupling', status: 'retained', sha256: 'a'.repeat(64) }] },
        { slot_id: 'seat-two', model: '', requested_model: 'same/model', observed_model: '', transport_status: 'error', parse_status: 'none',
            failure_code: 'native_transcript_cap_exceeded', reason: 'native_transcript_cap_exceeded',
            reported_cause: 'Turn too long: 900000 characters, limit 850000', failure_details: { units: 'characters', limit: 850000, measured: 900000 } },
        { slot_id: 'seat-three', model: 'same/model', observed_model: 'same/model', transport_status: 'success', parse_status: 'valid', semantic_verdict: 'PASS', findings: [] },
    ],
};
const detail = (overrides = {}, projection = {}) => ({ task_id: 'task-a', review_projection: { panels: [{ ...panel, ...overrides }], review_records_omitted: '1+', ...projection } });
const groupId = 'review_record:task-a:record:record-a';
const open = (groups, id = groupId) => renderReviewsSection(groups, { sectionExpanded: true, expandedGroups: new Set([id]) });
// What the owner reads on the rows, without the Record facts that keep the recorded tokens.
const rows = (markup) => markup.replace(/<details class="review-facts"[\s\S]*?<\/details>/g, '');
const facts = (markup) => markup.match(/<details class="review-facts"[\s\S]*?<\/details>/)?.[0] || '';
// The words the rows show, without markup or attributes.
const visible = (markup) => rows(markup).replace(/<[^>]+>/g, ' ');
// Every state word the rows show (status sentence or the moving mark's word).
const states = (markup) => [...rows(markup).matchAll(/class="review-state[^"]*" data-tone="[^"]+">(?:<span class="status-mark"[^>]*>(?:<i><\/i>){3}<\/span><span class="review-state-word">)?([^<]*)</g)].map((m) => m[1]);
const seat = (markup, slot) => markup.match(new RegExp(`<div class="review-seat" data-review-opinion="[^"]*:${slot}">[\\s\\S]*?</div></div>`))?.[0] || '';

test('Review host labels are translated while reviewer words, model names and facts remain literal', () => {
    const prior = currentPayload();
    const label = 'No finding reported.';
    const hidden = 'not among the {shown} the card keeps; it is in the full answer ({total}).';
    const failure = 'Ouroboros could not complete this review; its note says which step failed.';
    try {
        applyPayload({ language: 'ru', english: false, entries: {
            [label]: { text: 'Замечаний не было.' }, [hidden]: { text: 'В полном ответе: {total}, здесь {shown}.' },
            [failure]: { text: 'Не удалось завершить проверку.' }, 'Critical': { text: 'Важно' }, 'counted': { text: 'Учитывается' },
            '{n} finding': { text: '{n} замечание' }, '{n} findings': { text: '{n} замечаний' },
        } });
        const html = withPassiveLookups(() => open(reviewGroupsFromTaskDetail(detail({ wave_failures: [{ source: {} }], actors: [
            { ...panel.actors[0], model: 'counted', observed_model: 'counted', semantic_verdict: 'FAIL',
                requested_model: 'Critical', answers: { change: { critical: 2 } }, findings: [{ item: 'Reviewer note' }], findings_omitted: 4 },
            { ...panel.actors[1], reported_cause: label }, panel.actors[2],
        ] }))));
        assert.match(seat(html, 'seat-one'), /review-seat-name">counted<.*review-seat-role">Учитывается<.*>Важно</);
        assert.match(seat(html, 'seat-one'), /В полном ответе: 5 замечаний, здесь 1 замечание\./);
        assert.match(seat(html, 'seat-two'), /review-line-text">No finding reported\.</);
        assert.match(seat(html, 'seat-three'), /review-line-text">Замечаний не было\.</);
        assert.match(html, /review-line-text">Не удалось завершить проверку\.</);
        assert.match(facts(html), /requested Critical · observed counted/);
    } finally { applyPayload(prior); }
});

test('a reviewed subject opens to one compact line per reviewer in words, the tokens kept in Record facts', () => {
    const html = open(reviewGroupsFromTaskDetail(detail()));
    assert.match(html, /<span class="review-check-subject">Code review · Readable saved Reviews<\/span><span class="review-state ui-status" data-tone="ok">passed<\/span>/);
    assert.match(html, /<span class="review-check-meta">[^<]*2 of 3 counted answered · 1 unavailable<\/span>/);
    // Same model twice stays two reviewers; a PASS keeps its notes.
    assert.match(seat(html, 'seat-one'), /<span class="review-seat-name">same\/model<\/span><span class="review-seat-role">counted<\/span><span class="review-state ui-status" data-tone="ok">passed it · 5 notes<\/span>/);
    assert.match(seat(html, 'seat-one'), /<span class="review-sev" data-tone="neutral">Note<\/span><span class="review-line-text">A useful note: Still present with PASS<\/span>/);
    assert.match(seat(html, 'seat-three'), /data-tone="ok">passed it<\/span>[\s\S]*No finding reported\./);
    // A refusal: the requested model is labelled as requested, the engine's own sentence and its typed limit.
    const refused = seat(html, 'seat-two');
    assert.match(refused, /<span class="review-seat-name">same\/model<\/span><span class="review-seat-note">requested · not reported<\/span>/);
    assert.match(refused, /data-tone="warn">unavailable<\/span>/);
    assert.match(refused, /<span class="review-line-by">Engine report: <\/span><span class="review-line-text">Turn too long: 900000 characters, limit 850000<\/span>/);
    assert.match(refused, /<span class="review-seat-meta">900,000 characters, limit 850,000 characters<\/span>/);
    assert.doesNotMatch(visible(html), /native_transcript_cap_exceeded|seat-one|record-a/);
    assert.ok(states(html).every((word) => !/PASS|FAIL|DEGRADED|UNKNOWN/.test(word)), String(states(html)));
    assert.doesNotMatch(html, /Show details|retry.*commit/i);
    // Read hands the exact retained source to the reader; no path, no regenerated review.
    const url = taskReviewSourceUrl('task-a', 'record-a', 'seat-one', { role: 'response', part: 'change,coupling', sha256: 'a'.repeat(64) });
    assert.ok(seat(html, 'seat-one').includes(`data-review-read-url="${url.replaceAll('&', '&amp;')}"`));
    assert.match(seat(html, 'seat-one'), /aria-label="Read same\/model answer">Read<svg/);
    // Record facts: one disclosure for the group, with the record, the verdict token and requested vs observed.
    assert.equal((html.match(/data-review-facts=/g) || []).length, 1);
    assert.match(facts(html), /<dt>Record<\/dt><dd>record-a · revision 2<\/dd>/);
    assert.match(facts(html), /<dt>Verdict<\/dt><dd>PASS<\/dd>/);
    assert.match(facts(html), /<dt>Reviewer seat-two model<\/dt><dd>requested same\/model · observed not reported<\/dd>/);
    assert.match(facts(html), /<dt>Reviewer seat-two failure<\/dt><dd>failure_code=native_transcript_cap_exceeded/);
    assert.match(facts(html), /<dt>Reviewer seat-one saved answer<\/dt><dd>part=change,coupling · status=retained · sha256=a{64}<\/dd>/);
    assert.match(html, /<span class="review-check-line">chosen by Ouroboros · 2 of 2 ticked reviewers<\/span>/);
});

test('a seat that ran without an answer names what ran, apart from a request nothing was seen running', () => {
    const asked = 'claudexor::codex=gpt-6.2-sol';
    const failed = { model: '', requested_model: asked, observed_model: '', transport_status: 'error', parse_status: 'none' };
    const html = open(reviewGroupsFromTaskDetail(detail({ aggregate_signal: 'QUORUM_FAILED', actors: [
        // Ran on the route the reply named, and left no answer.
        { ...failed, slot_id: 'ran', executions: [{ kind: 'api', model: 'anthropic/claude-opus-5.5' }], reported_cause: 'The route answered nothing.' },
        // A session whose harness reported no model.
        { ...failed, slot_id: 'unnamed', executions: [{ kind: 'harness', harness_id: 'codex' }] },
        // Asked, with nothing observed running; and a seat never sent.
        { ...failed, slot_id: 'asked', executions: [], reason: 'No reply was observed.' },
        { ...failed, slot_id: 'unsent', executions: [], transport_status: 'not_dispatched', operation_state: 'not_dispatched' },
        // Still running: what ran is named without a word about its answer.
        { ...failed, slot_id: 'running', executions: [{ kind: 'api', model: 'anthropic/claude-opus-5.5' }], transport_status: 'pending', operation_state: 'in_flight' },
        panel.actors[0],
    ], record_state: 'pending' })));
    const head = (slot) => seat(html, slot).match(/<div class="review-seat-head">[\s\S]*?<\/div>/)?.[0] || '';
    assert.match(head('ran'), /data-harness-identity="api"[\s\S]*<span class="review-seat-name">anthropic\/claude-opus-5\.5<\/span><span class="review-seat-note">ran · no readable answer<\/span>/);
    assert.match(head('ran'), /data-tone="warn">unavailable<\/span>/);
    assert.match(seat(html, 'ran'), /Engine report: <\/span><span class="review-line-text">The route answered nothing\.<\/span>/);
    assert.match(head('unnamed'), /data-harness-identity="codex"[\s\S]*<span class="review-seat-name">claudexor::codex=gpt-6\.2-sol<\/span><span class="review-seat-note">requested · ran, model not reported<\/span>/);
    for (const slot of ['asked', 'unsent']) {
        assert.match(head(slot), /<span class="review-seat-name">claudexor::codex=gpt-6\.2-sol<\/span><span class="review-seat-note">requested · not reported<\/span>/, slot);
        assert.doesNotMatch(head(slot), /data-harness-identity|\bran\b/, slot);
    }
    assert.match(head('unsent'), /data-tone="warn">not sent<\/span>/);
    assert.match(head('running'), /<span class="review-seat-note">ran<\/span>[\s\S]*review-state[^>]*>awaiting/);
    // An answered seat is unchanged: its observed model, no note.
    assert.match(head('seat-one'), /<span class="review-seat-name">same\/model<\/span><span class="review-seat-role">counted<\/span>/);
    // Record facts keep the three apart: what was asked, what ran, whose answer was read.
    assert.match(facts(html), /<dt>Reviewer ran model<\/dt><dd>requested claudexor::codex=gpt-6\.2-sol · ran api anthropic\/claude-opus-5\.5 · observed not reported<\/dd>/);
    assert.match(facts(html), /<dt>Reviewer unnamed model<\/dt><dd>requested claudexor::codex=gpt-6\.2-sol · ran harness codex model not reported · observed not reported<\/dd>/);
    assert.match(facts(html), /<dt>Reviewer asked model<\/dt><dd>requested claudexor::codex=gpt-6\.2-sol · observed not reported<\/dd>/);
    assert.match(facts(html), /<dt>Reviewer seat-one model<\/dt><dd>requested not recorded · observed same\/model<\/dd>/);
});

test('a wave of advisers alone (Cyber Pro) tallies its advisers, never a counted 0 of 0', () => {
    const advisers = panel.actors.map((actor) => ({ ...actor, additional: true }));
    const alone = open(reviewGroupsFromTaskDetail(detail({ aggregate_signal: 'DEGRADED', actors: advisers,
        panel_facts: { ...panel.panel_facts, seats: 0 } })));
    assert.match(alone, /<span class="review-check-meta">[^<]*2 of 3 advisers answered · 1 unavailable<\/span>/);
    assert.doesNotMatch(visible(alone), /0 of 0|counted answered/);
    assert.match(seat(alone, 'seat-one'), /<span class="review-seat-role">adviser, not counted<\/span>/);
    const mixed = open(reviewGroupsFromTaskDetail(detail({ actors: [panel.actors[0], ...advisers.slice(1)] })));
    assert.match(mixed, /<span class="review-check-meta">[^<]*1 of 1 counted answered<\/span>/);
});

test('a saved Plan card whose own actors cannot say its headcount shows no number; a known one keeps its tally', () => {
    // The old compact card: a marked seat and an adviser read, a member lost (`plan_saved_tally` leaves both unknown).
    const plan = { surface: 'intention', authority: 'review_ledger', panel_facts: { seats: 1, additional_seats: 1 } };
    const marked = { ...panel.actors[0], actor_role: 'intention reviewer', additional: false };
    const adviser = { ...panel.actors[2], slot_id: 'adviser', actor_role: 'intention additional reviewer', additional: true };
    const lost = open(reviewGroupsFromTaskDetail(detail({ ...plan, actors: [marked, null, adviser],
        quorum: { required: 0, contributed: 'unknown', configured: 'unknown' } })));
    assert.match(lost, /<span class="review-check-meta">[^<]*answer count not established<\/span>/);
    assert.doesNotMatch(visible(lost), /1 of 1|counted answered/);
    const known = open(reviewGroupsFromTaskDetail(detail({ ...plan, actors: [marked, adviser],
        quorum: { required: 0, contributed: 1, configured: 1 } })));
    assert.match(known, /<span class="review-check-meta">[^<]*1 of 1 counted answered<\/span>/);
    const none = open(reviewGroupsFromTaskDetail(detail({ ...plan, actors: [{ ...marked, parse_status: 'none', transport_status: 'error' }, adviser],
        quorum: { required: 0, contributed: 0, configured: 1 } })));
    assert.match(none, /<span class="review-check-meta">[^<]*0 of 1 counted answered · 1 unavailable<\/span>/);
    // Still awaited: the held progress keeps its state and tone, and its number only where the count is known.
    const late = { slot_id: 'late', actor_role: 'intention reviewer', additional: false, operation_state: 'in_flight', transport_status: 'pending', parse_status: 'none' };
    const running = (actors, quorum) => open(reviewGroupsFromTaskDetail({ task_id: 'task-a', status: 'running', review_projection: { panels: [{
        ...panel, ...plan, record_state: 'pending', aggregate_signal: 'NOT_PERFORMED', actors, quorum }] } }));
    const held = running([late, null, adviser], { required: 0, contributed: 'unknown', configured: 'unknown' });
    assert.match(held, /class="review-check-head"[\s\S]*?class="review-state" data-tone="working"><span class="status-mark"[^>]*data-shape="moving"[\s\S]*?review-state-word">in progress · answer count not established</);
    assert.doesNotMatch(visible(held), /\d+ of \d+ (counted )?answered/);
    const counted = running([late, adviser], { required: 0, contributed: 0, configured: 1 });
    assert.match(counted, /class="review-check-head"[\s\S]*?class="review-state" data-tone="working">[\s\S]*?review-state-word">in progress · 0 of 1 answered</);
});

test('no aggregate or seat token reaches a row: every reduction reads in the shared words', () => {
    const words = { PASS: ['passed', 'ok'], FAIL: ['rejected', 'error'], QUORUM_FAILED: ['no verdict', 'warn'],
        NOT_PERFORMED: ['no verdict', 'warn'], NOT_DISPATCHED: ['not sent', 'warn'], UNKNOWN: ['verdict not recorded', 'warn'] };
    for (const [token, [word, tone]] of Object.entries(words)) {
        const html = open(reviewGroupsFromTaskDetail(detail({ aggregate_signal: token })));
        assert.match(html, new RegExp(`class="review-state ui-status" data-tone="${tone}">${word}</span>`), token);
        assert.ok(states(html).every((word) => !word.includes(token)), `${token}: ${states(html)}`);
        assert.match(facts(html), new RegExp(`<dt>Verdict</dt><dd>${token}`), token);
    }
    for (const [verdict, word] of [['DEGRADED', 'inconclusive'], ['UNKNOWN', 'outcome unknown']]) {
        const actor = { slot_id: 's', semantic_verdict: verdict, parse_status: 'valid', transport_status: 'success' };
        assert.equal(seatStateView(actor, panel).word, word);
    }
    assert.equal(reviewStateWords('PASS so far · 2 of 3 answered'), 'passed so far · 2 of 3 answered');
    assert.equal(reviewStateWords('2 objections may hold'), '2 objections may hold');
});

test('a reviewer who answered in words reads as answered, with its own words and no vote', () => {
    const unread = { slot_id: 'words', model: '', requested_model: 'vendor/model', transport_status: 'success', parse_status: 'malformed',
        semantic_verdict: '', reported_cause: 'I reviewed NOTHING: every read was denied.', executions: [{ kind: 'api', model: 'vendor/model' }],
        sources: [{ role: 'response', part: 'result', status: 'retained', sha256: 'b'.repeat(64) }] };
    const html = open(reviewGroupsFromTaskDetail(detail({ aggregate_signal: 'QUORUM_FAILED', actors: [unread, panel.actors[1], panel.actors[2]] })));
    assert.match(seat(html, 'words'), /data-tone="warn">answered without a readable verdict<\/span>/);
    assert.match(seat(html, 'words'), /<span class="review-line-text">I reviewed NOTHING: every read was denied\.<\/span>/);
    assert.doesNotMatch(seat(html, 'words'), /Engine report|no readable answer|unavailable/);
    assert.match(seat(html, 'words'), /aria-label="Read vendor\/model answer">Read<svg/);
    assert.match(html, /<span class="review-check-meta">[^<]*1 of 3 counted answered · 1 without a readable verdict · 1 unavailable<\/span>/);
    // The count of a wave still running says the same, and an answer nobody saved stays unavailable.
    const late = { slot_id: 'late', operation_state: 'in_flight', transport_status: 'pending', parse_status: 'none' };
    const pending = open(reviewGroupsFromTaskDetail({ task_id: 'task-a', status: 'running', review_projection: { panels: [
        { ...panel, record_state: 'pending', aggregate_signal: 'NOT_PERFORMED', actors: [unread, late] }] } }));
    assert.match(pending, /data-tone="warn">in progress · 0 of 2 answered · 1 without a readable verdict</);
});

test('a reviewer who answered with nothing answered too: no engine speaks for it, and a run that failed stays unavailable', () => {
    const empty = { slot_id: 'empty', model: '', requested_model: 'vendor/model', transport_status: 'success', parse_status: 'malformed',
        semantic_verdict: '', reported_cause: 'It returned an empty answer.', sources: [] };
    const broken = { ...empty, slot_id: 'broken', transport_status: 'provider_transport_error', parse_status: 'unavailable', reported_cause: 'The connection closed.' };
    const html = open(reviewGroupsFromTaskDetail(detail({ aggregate_signal: 'QUORUM_FAILED', actors: [empty, broken, panel.actors[2]] })));
    assert.match(seat(html, 'empty'), /data-tone="warn">answered without a readable verdict<\/span>/);
    assert.match(seat(html, 'empty'), /<p class="[^"]*"><span class="review-line-text">It returned an empty answer\.<\/span>/);
    assert.match(seat(html, 'broken'), /data-tone="warn">unavailable<\/span>[\s\S]*Engine report: <\/span><span class="review-line-text">The connection closed\./);
    assert.match(html, /<span class="review-check-meta">[^<]*1 of 3 counted answered · 1 without a readable verdict · 1 unavailable<\/span>/);
});

test('rows a reviewer stated beside its verdict that nobody could count are numbered on its line', () => {
    const failed = { ...panel.actors[0], semantic_verdict: 'FAIL', transport_status: 'success', parse_status: 'valid',
        answers: { change: { status: 'responded', verdict: 'FAIL', findings: 1, critical: 1, uncounted: 2 } } };
    const html = open(reviewGroupsFromTaskDetail(detail({ actors: [failed, panel.actors[1], panel.actors[2]] })));
    assert.match(seat(html, failed.slot_id), /<span class="review-seat-meta">[^<]*2 not counted/);
    assert.doesNotMatch(seat(html, panel.actors[1].slot_id), /[0-9] not counted/);
});

test('a verdict the Light model read from a story, or words sent to the reviewer meanwhile, are said beside Read', () => {
    for (const [mark, words] of [['read_by_light', 'verdict read by the Light model'], ['author_wrote_to_it', 'Ouroboros wrote to it during the review']]) {
        const told = { ...panel.actors[2], [mark]: true };
        const html = open(reviewGroupsFromTaskDetail(detail({ actors: [panel.actors[0], told] })));
        assert.match(seat(html, told.slot_id), new RegExp(`passed it</span>[\\s\\S]*<span class="review-seat-meta">${words}`));
        assert.doesNotMatch(seat(html, panel.actors[0].slot_id), new RegExp(words));
    }
});

test('an owed seat reads with the existing wait owners, never a second definition', () => {
    const settled = { record_state: 'settled' };
    const pending = { record_state: 'pending' };
    const since = '2026-10-25T09:05:00+00:00';
    assert.match(seatStateView({ operation_state: 'pending_dispatch', transport_status: 'pending', awaiting_since: since }, pending).word, /^awaiting · since /);
    assert.equal(seatStateView({ operation_state: 'in_flight', transport_status: 'pending' }, pending, { live: true }).tone, 'working');
    assert.equal(seatStateView({ operation_state: 'in_flight', transport_status: 'pending' }, pending).tone, 'neutral');
    // A settled record's lost seat is terminal: its outcome is unknown, never awaited.
    assert.deepEqual(seatStateView({ operation_state: 'custody_lost' }, settled), { word: 'outcome unknown', tone: 'neutral', findings: 0 });
    assert.equal(seatStateView({ operation_state: 'custody_lost' }, pending).word, 'awaiting');
    assert.equal(seatStateView({ transport_status: 'not_dispatched' }, settled).word, 'not sent');
    // The same record's facts call the same seats awaited.
    const html = open(reviewGroupsFromTaskDetail({ task_id: 'task-a', status: 'running', review_projection: { panels: [{ ...panel, record_state: 'pending',
        aggregate_signal: 'NOT_PERFORMED', actors: [panel.actors[0], { slot_id: 'late', operation_state: 'in_flight', transport_status: 'pending', parse_status: 'none', semantic_verdict: 'pending' }] }] } }));
    assert.match(html, /class="review-check-head"[\s\S]*?class="review-state" data-tone="working"><span class="status-mark"[^>]*data-shape="moving"[\s\S]*?review-state-word">in progress · 1 of 2 answered</);
    assert.match(seat(html, 'late'), /class="review-state" data-tone="working">[\s\S]*?review-state-word">awaiting</);
    assert.match(facts(html), /<dt>Awaiting an answer<\/dt><dd>late<\/dd>/);
});

test('one unreadable record stays a local gap beside its neighbours, and Logs say so too', () => {
    const projection = { panels: [panel], gaps: [{ record_id: 'broken', review_gap: 'missing' }], review_records_omitted: 0 };
    const groups = reviewGroupsFromTaskDetail({ task_id: 'task-a', review_projection: projection });
    const html = renderReviewsSection(groups, { sectionExpanded: true, expandedGroups: new Set(['review_record:task-a:gap:broken']) });
    assert.match(html, /Code review · Readable saved Reviews/);
    assert.match(html, /<span class="review-check-subject">Review record unavailable<\/span><span class="review-state ui-status" data-tone="warn">could not be read<\/span>/);
    assert.match(html, /<span class="review-check-meta">record missing<\/span>/);
    assert.match(html, /This saved review could not be read\. The readable reviews beside it are unaffected\./);
    assert.match(facts(html.slice(html.indexOf('gap:broken'))), /Review record unavailable \(missing\)<\/dt><dd>broken<\/dd>|<dd class="review-facts-note">Review record unavailable \(missing\): broken<\/dd>/);
    const only = reviewGroupsFromTaskDetail({ task_id: 'task-gap', review_projection: { panels: [], gaps: [{ record_id: 'broken', review_gap: 'unreadable' }], review_records_omitted: 0 } });
    assert.equal(only.length, 1);
    assert.match(formatReviewProjection(projection), /\nReview record unavailable \(missing\): broken$/);
});

test('an omitted count alone makes no Reviews group, and uncertain history says may', () => {
    for (const omitted of ['unknown', '1+', 3, 0]) {
        assert.deepEqual(reviewGroupsFromTaskDetail({ task_id: 'quiet', review_projection: { panels: [], review_records_omitted: omitted } }), [], String(omitted));
    }
    const certain = renderReviewsSection(reviewGroupsFromTaskDetail(detail()), { sectionExpanded: true, expandedGroups: new Set(), historyTask: 'task-a', historyMore: true, historyCertain: true });
    assert.match(certain, /Earlier reviews outside this view<\/span><button type="button" class="review-read ui-hit-area" data-review-history>Read earlier reviews<\/button>/);
    const maybe = renderReviewsSection(reviewGroupsFromTaskDetail(detail({}, { review_records_omitted: 'unknown' })),
        { sectionExpanded: true, expandedGroups: new Set(), historyTask: 'task-a', historyMore: true, historyCertain: false });
    assert.match(maybe, /Earlier reviews may be outside this view/);
    const [group] = reviewGroupsFromTaskDetail(detail({}, { review_records_omitted: 0 }));
    assert.equal(group.historyMore, false);
});

test('source selectors are identity-bound and contain no filesystem location', () => {
    const source = taskReviewSourceUrl('t', 'record', 'slot', { role: 'failure', part: 'change', sha256: 'f'.repeat(64) });
    assert.match(source, /^\/api\/tasks\/t\/reviews\/record\/slot\?/);
    assert.match(source, /role=failure/);
    assert.doesNotMatch(source, /path=/);
    // A saved Skill review is read through its task's own review door (the desktop file bridge serves /api/tasks).
    assert.equal(taskSkillReviewSourceUrl('child task', 'job/1', 'alpha beta'), '/api/tasks/child%20task/reviews/skill/job%2F1?skill=alpha+beta&format=text');
});

test('two saved texts on one seat get two distinct Read names', () => {
    const twice = { ...panel.actors[0], sources: [
        { role: 'response', part: 'change,coupling', status: 'retained', sha256: 'a'.repeat(64) },
        { role: 'failure', part: 'change,coupling', status: 'retained', sha256: 'b'.repeat(64) },
    ] };
    const html = open(reviewGroupsFromTaskDetail(detail({ actors: [twice] })));
    assert.match(html, /aria-label="Read same\/model answer">Read answer<svg/);
    assert.match(html, /aria-label="Read same\/model failure note">Read failure note<svg/);
    // An answer opens as Markdown in the reader (Source keeps it exact); a failure note stays plain text.
    assert.match(html, /data-review-read-sha="a{64}" data-review-read-kind="markdown"/);
    assert.match(html, /data-review-read-sha="b{64}" data-review-read-kind="text"/);
});

test('a plan participant contributes and objects; nobody votes and the host fold decides what stands', () => {
    const groups = reviewGroupsFromTaskDetail({ task_id: 'plan-owner', status: 'completed', plan_record: { schema: 3,
        revisions: [{ n: 1, goal: 'Plan reader', done_when: [] }], asks: [{ ask_id: 'ask-a', revision: 1, host_added: ['critic-two'], participants: [
            { seat_id: 'critic', model: 'same/model', status: 'answered', owner_marked: true,
                reply: { prose: 'The plan needs one concrete check.', objections: [{ id: 'o1', text: 'Missing check' }], withdrawn: ['o0'] }, reply_ref: { ref: { sha256: 'b'.repeat(64) } } },
            { seat_id: 'critic-two', model: 'other/model', status: 'answered', owner_marked: false, reply: { prose: 'Fine.', objections: [{ id: 'o2', text: 'Naming' }] },
                capability_delta: [{ kind: 'capability_delta', author_wrote_to_it: 1 }] },
        ] }] },
        plan_objections: { open_objections: {
            critic: [{ id: 'o1', text: 'Missing check', ask_id: 'ask-a', revision: 1, holds: true, not_adjudicated: true }],
            'critic-two': [{ id: 'o2', text: 'Naming', ask_id: 'ask-a', revision: 1, holds: false }],
        } },
    });
    const html = open(groups, 'plan:plan-owner');
    assert.match(html, /<span class="review-check-subject">Plan · revision 1<\/span><span class="review-state ui-status" data-tone="warn">1 objection may hold<\/span>/);
    assert.match(html, /1 ask · 2 participants · nobody votes/);
    assert.match(seat(html, 'critic'), /<span class="review-seat-role">counts<\/span><span class="review-state ui-status" data-tone="warn">1 objection may hold · 1 withdrawn<\/span>/);
    assert.match(seat(html, 'critic'), /<span class="review-sev" data-tone="warn">May hold<\/span><span class="review-line-text">Missing check<\/span>/);
    assert.match(seat(html, 'critic-two'), /added — never holds<\/span><span class="review-state ui-status" data-tone="neutral">1 objection, never holds<\/span>/);
    assert.match(seat(html, 'critic'), /review-seat-name">critic<\/span><span class="review-seat-note">model not reported<\/span>/);
    assert.match(seat(html, 'critic'), /data-review-read-name="critic \(model not reported\) · answer"/);
    assert.match(seat(html, 'critic'), /domain=plan/);
    assert.match(seat(html, 'critic-two'), /<span class="review-seat-meta">Ouroboros wrote to it during the review<\/span>/);
    assert.doesNotMatch(seat(html, 'critic'), /wrote to it/);
    assert.ok(states(html).every((word) => !/PASS|FAIL/.test(word)));
    // The host's own facts stay whole in Record facts: who it added, the fold's standing, the withdrawal.
    assert.match(facts(html), /<dt>first ask on a body plan<\/dt><dd>the host added critic-two<\/dd>/);
    assert.match(facts(html), /\(not adjudicated\)/);
    assert.match(facts(html), /<dt>Withdrawn by critic<\/dt><dd>o0<\/dd>/);
    assert.match(facts(html), /<dt>Participant critic<\/dt><dd>status=answered · observed_model=not reported · saved_label=same\/model · reply_sha256=b{64}<\/dd>/);
});

test('plan seats name a reported API reply, a session reply or just the request without borrowing a model', () => {
    const participants = [
        { seat_id: 'named', route: 'api_chat', reported_model: 'api-reply', resolved_model: 'routing-target' },
        { seat_id: 'unnamed', route: 'api_chat', resolved_model: 'routing-target', reported_model: 'unknown' },
        { seat_id: 'session', route: 'agent_session', reported_model: 'unused', resolved_model: 'session-reply' },
        { seat_id: 'unsent', route: 'agent_session', resolved_model: 'no-reply', status: 'not_dispatched', reply_ref: null },
    ].map(row => ({ model: 'routing-target', request_model: 'routing-target', status: 'answered',
        reply_ref: { ref: { sha256: 'b'.repeat(64) } }, ...row }));
    const groups = reviewGroupsFromTaskDetail({ task_id: 'plan-owner', status: 'completed', plan_record: {
        revisions: [], asks: [{ ask_id: 'a1', revision: null, participants }],
    } });
    const html = open(groups, 'plan:plan-owner');
    for (const [id, expected] of [['named', 'api-reply'], ['session', 'session-reply']]) {
        assert.ok(seat(html, id).includes(`<span class="review-seat-name">${expected}</span>`), id);
        assert.ok(seat(html, id).includes(`aria-label="Read ${expected} answer"`), id);
        assert.ok(facts(html).includes(`<dt>Participant ${id}</dt><dd>status=answered · observed_model=${expected} · requested_model=routing-target`), id);
    }
    for (const id of ['unnamed', 'unsent']) {
        assert.match(seat(html, id), /review-seat-name">routing-target<\/span><span class="review-seat-note">requested · not reported<\/span>/);
        assert.ok(facts(html).includes(`<dt>Participant ${id}</dt><dd>status=${id === 'unsent' ? 'not_dispatched' : 'answered'} · observed_model=not reported · requested_model=routing-target`), id);
    }
    assert.match(seat(html, 'unnamed'), /aria-label="Read routing-target \(requested · not reported\) answer"/);
    assert.doesNotMatch(seat(html, 'unsent'), /data-review-read-url|no-reply/);
});

test('a saved Skill review reads its normalized text through the initiating task, labelled as saved', () => {
    const row = (attempt) => ({ system_type: 'skill_review', skill: 'alpha', status: 'clean', job_id: 'job-2',
        review_group: { surface: 'skill', id: 'task:root:alpha', presentation_owner_task_id: 'root', projected_attempt_count: 1,
            count_is_authoritative: true, attempts: [{ job_id: 'job-2', skill: 'alpha', status: 'clean', review_round: 1, snapshot_attempt: 1, ...attempt }] } });
    for (const [attempt, owner] of [[{ initiator_task_id: 'initiator-child' }, 'initiator-child'], [{}, 'root']]) {
        const group = reviewGroupFromHistoryRow(row(attempt));
        const html = renderReviewsSection([group], { sectionExpanded: true, expandedGroups: new Set([group.id]) });
        assert.ok(html.includes(`data-review-read-url="${taskSkillReviewSourceUrl(owner, 'job-2', 'alpha').replaceAll('&', '&amp;')}"`), owner);
        assert.match(html, /aria-label="Read the saved skill review of alpha">Read saved review<svg/);
        assert.match(html, /data-review-read-name="alpha · saved skill review"/);
        assert.doesNotMatch(html, /\/api\/skills\//);
    }
});

test('Read opens an answer as Markdown and a failure note as plain text, never regenerating a review', async () => {
    let click;
    const opened = [];
    const controller = createReviewPresentationController({
        host: { addEventListener(_event, handler) { click = handler; } },
        onRead: (...args) => opened.push(args[0]),
    });
    for (const [kind, name] of [['markdown', 'openai/gpt-5.6-sol · answer'], ['text', 'same/model · failure note']]) {
        const opener = { dataset: { reviewReadUrl: `/api/tasks/t/reviews/r/s?sha256=${'a'.repeat(64)}`, reviewReadName: name, reviewReadKind: kind } };
        await click({ target: { closest: selector => (selector === '[data-review-read-url]' ? opener : null) } });
    }
    assert.deepEqual(opened.map(file => [file.kind, file.mime, file.filename]), [
        ['markdown', 'text/markdown', 'openai-gpt-5.6-sol · answer.md'],
        ['text', 'text/plain', 'same-model · failure note.txt'],
    ]);
    assert.equal(controller.groups.size, 0);
});

test('a review Ouroboros itself stopped leads with that sentence and Read of its note; its words stay in Record facts', () => {
    const note = { block_reason: 'infra_failure', reported_cause: '⚠️ REVIEW_BLOCKED: durable review custody could not be reserved before dispatch — disk full',
        source: { seat_id: 'panel', role: 'failure', part: '', status: 'retained', sha256: 'c'.repeat(64), size: 900, chars: 880 } };
    const unsent = { slot_id: 'seat-four', model: '', requested_model: 'same/model', observed_model: '', transport_status: 'not_dispatched', parse_status: 'none' };
    const lost = { slot_id: 'seat-five', model: '', requested_model: 'same/model', observed_model: '', operation_state: 'custody_lost', parse_status: 'none' };
    const silent = { slot_id: 'seat-six', model: 'same/model', observed_model: 'same/model', transport_status: 'error', parse_status: 'none' };
    const html = open(reviewGroupsFromTaskDetail(detail({ aggregate_signal: 'NOT_DISPATCHED', reason: 'nothing_dispatched',
        actors: [unsent, lost, silent, panel.actors[1]], wave_failures: [note] })));
    const lead = rows(html).match(/<div class="review-seat-line" data-review-wave-failure="[^"]+">[\s\S]*?<\/button><\/div>/)?.[0] || '';
    assert.match(lead, /<span class="review-line-text">Ouroboros could not complete this review; its note says which step failed\.<\/span>/);
    const url = taskReviewSourceUrl('task-a', 'record-a', 'panel', { role: 'failure', part: '', sha256: 'c'.repeat(64) });
    assert.ok(lead.includes(`data-review-read-url="${url.replaceAll('&', '&amp;')}"`), lead);
    assert.match(lead, /data-review-read-kind="text" aria-label="Read Ouroboros failure note">Read<svg/);
    // It leads the seats; a seat it never sent or whose outcome it lost adds nothing, a seat that failed by itself
    // still says what it recorded, and one with its own cause keeps it.
    assert.ok(rows(html).indexOf('data-review-wave-failure') < rows(html).indexOf('data-review-opinion='));
    assert.doesNotMatch(seat(html, 'seat-four'), /No cause was recorded|review-seat-line/);
    assert.doesNotMatch(seat(html, 'seat-five'), /No cause was recorded|review-seat-line/);
    assert.match(seat(html, 'seat-six'), /No cause was recorded\./);
    assert.match(seat(html, 'seat-two'), /Engine report: <\/span><span class="review-line-text">Turn too long/);
    assert.doesNotMatch(visible(html), /REVIEW_BLOCKED|infra_failure|disk full/);
    assert.ok(states(html).every((word) => word !== 'rejected'), String(states(html)));
    assert.match(facts(html), /<dt>Wave failure<\/dt><dd>infra_failure · ⚠️ REVIEW_BLOCKED: durable review custody could not be reserved before dispatch — disk full<\/dd>/);
    assert.match(facts(html), /<dt>Saved wave failure note<\/dt><dd>status=retained · sha256=c{64} · size=900 · chars=880<\/dd>/);
    assert.match(formatReviewProjection({ panels: [{ ...panel, wave_failures: [note] }] }), /\nWave failure: infra_failure · ⚠️ REVIEW_BLOCKED/);
    // A record without a note keeps its old reading, the quiet "no cause" line included.
    const plain = open(reviewGroupsFromTaskDetail(detail({ aggregate_signal: 'NOT_DISPATCHED', actors: [unsent] })));
    assert.doesNotMatch(plain, /data-review-wave-failure|Wave failure/);
    assert.match(seat(plain, 'seat-four'), /No cause was recorded\./);
});
