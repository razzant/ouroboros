// Typed host-lifecycle rows: a checkpoint states WHICH checkpoint it is (#931)
// and the worker readiness frames state the fields they carry (#1073). Both are
// projections of already-typed producer facts — no name substrings, no taxonomy.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { updateLiveTimelineItem } from '../modules/chat_render_batch.js';
import { mergeHistoricalTimelineItem } from '../modules/chat_history_replay.js';
import { checkpointLabelFacts, foldWaitRow, waitEpisode, waitFoldLine } from '../modules/task_checkpoints.js';
import { buildTimelineItemHtml } from '../modules/chat_activity.js';
import { projectResultArtifacts } from '../modules/result_files.js';
import { causeOf, contextShown, lowMissedOf, observeContext } from '../modules/context_observation.js';
import { applyPayload, SCOPE_SEPARATOR, translateString } from '../modules/i18n.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';

import {
    duplicateLogEventKey,
    summarizeChatLiveEvent,
    summarizeLogEvent,
    taskCheckpointLabel,
} from '../modules/log_events.js';

test('#931 every typed checkpoint kind says what happened; only a kindless one is periodic', () => {
    for (const [kind, label] of [
        ['context_fit_low_retry', 'Books shown as chapter navigation during context-size recovery'],
        ['context_fit_refused', 'Context-size check found no room for results'],
        ['context_fit_route_rebound', 'Context fitted to the model now in use'],
        ['context_fit_physical_mode', 'Context starts in a smaller mode'],
        ['context_reclaim_manual', 'Context reclaimed on request'],
        ['context_reclaim_automatic', 'Context reclaimed automatically'],
        ['context_view', 'Context inspected'],
        ['context_view_renewed', 'Working view renewed: same task, fresh window'],
        ['context_reclaim_emergency', 'Context shrunk during context-size recovery (no model)'],
        ['context_memory_coarsened', 'Memory shown coarser during context-size recovery'],
        ['prompt_prefix_break', 'The request no longer continues the one before: the model reads it again from where they part'],
        ['cost_budget_milestone', 'Cost budget milestone'],
        ['cost_budget_wrapup', 'Cost budget wrap-up'],
        ['time_budget_milestone', 'Time budget milestone'],
        ['intrinsic_pacing', 'Pacing check'],
        ['nanny_economics_reminder', 'Economics reminder'],
        ['nanny_finalization_nudge', 'Finalization nudge'],
        ['budget_scope_paused', 'A spending limit stopped this work'],
        ['services_stopped', 'Background services stopped'],
        ['services_kept', 'Background services kept'],
        ['service_finalization_error', 'Background service cleanup unconfirmed'],
        ['forced_candidate_drift', 'The request for a final answer changed after its price was checked: Ouroboros tries to send it at its new price'],
        ['forced_candidate_unaffordable', 'Not enough budget left to ask for a final answer'],
        ['completion_held', 'Not finished yet: something has to be settled first'],
        ['budget_pause_hold', 'The state of this work cannot be saved or read yet; Ouroboros tries again'],
        ['continuation_tools_changed', 'Tools changed since this work last ran'],
        ['host_state_retired', 'Outdated status notes removed from the context'],
        ['image_refusal_retry', 'A request with images did not go through'],
        ['media_refusal_retry', 'A request with files did not go through'],
        ['task_input_by_source', 'The task text did not fit whole: Ouroboros has a saved copy to read'],
        ['wake_input_by_source', 'The wake-up overview did not fit whole: Ouroboros has a saved copy to read'],
        ['wake_input_inline', 'The wake-up overview fits whole now'],
    ]) {
        assert.equal(taskCheckpointLabel({ checkpoint_kind: kind, round: 30 }), label);
        assert.equal(summarizeLogEvent({ type: 'task_checkpoint', checkpoint_kind: kind, round: 30 }).headline, label);
    }
    const outputRecovery = { type: 'task_checkpoint', checkpoint_kind: 'context_reclaim_emergency', cause: 'output_exhaustion' };
    assert.equal(taskCheckpointLabel(outputRecovery), 'Source-address recovery after empty length-limited replies (no model)');
    assert.equal(summarizeLogEvent(outputRecovery).headline, taskCheckpointLabel(outputRecovery));
    // The mind's applied fold names what it saved; an inspection or a no-op stays an inspection.
    assert.equal(taskCheckpointLabel({ checkpoint_kind: 'context_view', status: 'applied', reclaimed_tokens: 129000 }),
        'Ouroboros folded its context (−129,000 tokens)');
    assert.equal(taskCheckpointLabel({ checkpoint_kind: 'context_view', status: 'no_op', reclaimed_tokens: 0 }),
        'Context inspected');
    // An unknown kind borrows neither the periodic sentence nor its own code; Logs keep the code among the row's facts.
    const unknown = { type: 'task_checkpoint', checkpoint_kind: 'brand_new_kind', round: 30 };
    assert.equal(summarizeChatLiveEvent(unknown).headline, 'Task checkpoint');
    assert.deepEqual([summarizeLogEvent(unknown).headline, ...summarizeLogEvent(unknown).meta], ['Task checkpoint', 'r30', 'brand_new_kind']);
    assert.deepEqual(summarizeLogEvent({ ...unknown, checkpoint_kind: 'context_view' }).meta, ['r30']);
    // Only a checkpoint with no kind at all is the periodic round self-check.
    assert.equal(taskCheckpointLabel({ round: 30 }), 'Task checkpoint');
    assert.equal(taskCheckpointLabel({ checkpoint_number: 7 }), 'Checkpoint 7 — periodic self-check');
});

test('a work that stands still says what it waits for, one row for the same words', () => {
    const hold = (extra) => ({ type: 'task_checkpoint', task_id: 't1', checkpoint_kind: 'budget_pause_hold', pause_id: 'p1',
        state: 'pausing', ...extra });
    const rows = [
        [hold({ hold_reason: 'local_producers_unsettled' }), 'Waiting until nothing of this work would run unwatched'],
        [hold({ hold_reason: 'cold_sleep_writers_unsettled' }), 'Waiting until nothing of this work would run unwatched'],
        [hold({ hold_reason: 'owner_pause_warm_hold' }), 'Paused until Resume: its state could not be saved, so it waits as it is'],
        [hold({ hold_reason: 'pause_record_unwritable' }), 'The state of this work cannot be saved or read yet; Ouroboros tries again'],
        [hold({ hold_reason: 'constructor' }), 'The state of this work cannot be saved or read yet; Ouroboros tries again'],
        [hold({ state: 'hold_ended', hold_reason: 'local_producers_unsettled', ended_by: 'cancelled' }), 'A stop or a limit interrupted pausing or resuming this work'],
    ];
    for (const [event, words] of rows) {
        assert.equal(summarizeChatLiveEvent(event).headline, words);
        assert.equal(summarizeLogEvent(event).headline, words);
        assert.equal(taskCheckpointLabel(checkpointLabelFacts(event)), words, 'a repaint in another language keeps the reason');
    }
    // A row repeated under one key keeps its first words, so the key follows them, and another pause has its own rows.
    const keyOf = (event) => summarizeChatLiveEvent(event).dedupeKey;
    assert.deepEqual(rows.map(([event]) => rows.findIndex(([other]) => keyOf(other) === keyOf(event))),
        rows.map(([, words]) => rows.findIndex(([, other]) => other === words)));
    assert.notEqual(keyOf(rows[0][0]), keyOf({ ...rows[0][0], pause_id: 'p2' }));
});

test('a request refused with its images or files is one row on the card: its note, or this one where no note was said', () => {
    for (const kind of ['image_refusal_retry', 'media_refusal_retry']) {
        const refusal = (outcome) => summarizeChatLiveEvent({ type: 'task_checkpoint', task_id: 't1', round: 4,
            checkpoint_kind: kind, outcome });
        assert.deepEqual(['answered', 'failed', 'not_sent', undefined].map((outcome) => refusal(outcome).visible), [false, false, true, true]);
    }
});

test('a start whose checks could not look is no clean start', () => {
    const start = (issues_count, checks) => ({ type: 'startup_verification', git_sha: 'a', issues_count, checks });
    const clean = start(0, { uncommitted_changes: { status: 'ok' }, budget: { status: 'skipped' }, model: { configured: 'm' } });
    const blind = start(0, { ...clean.checks, uncommitted_changes: { status: 'unchecked', error: 'git did not answer' } });
    const found = start(1, { ...blind.checks, version_sync: { status: 'warning' } });
    const said = (event) => { const { phase, body, meta } = summarizeLogEvent(event); return [phase, body, ...meta]; };
    assert.deepEqual(said(clean), ['ok', 'uncommitted_changes:ok | budget:skipped', '0 issues']);
    assert.deepEqual(said(blind), ['warn', 'uncommitted_changes:not checked | budget:skipped', '0 issues', '1 not checked']);
    assert.deepEqual(said(found), ['warn', 'uncommitted_changes:not checked | budget:skipped | version_sync:warning', '1 issues', '1 not checked']);
    assert.deepEqual(said(start(0, undefined)), ['ok', '', '0 issues']);  // a row saved without its checks
    // Two starts of one commit within minutes fold into one row: a blind one never hides behind a clean one.
    assert.equal(new Set([clean, blind, found].map(duplicateLogEventKey)).size, 3);
});

test('live, reopened and Logs service stops keep launch-specific links and a failed neighbour', () => {
    const driveUrl = (version) => `/api/tasks/task1/artifacts/${version}`;
    const run = (id, state, revision, files) => ({
        type: 'task_checkpoint', checkpoint_kind: 'service_stop', task_id: 'task1', card_row_revision: revision,
        artifact_outputs: '/private/raw-exception',
        service_stop: { launch_id: `launch-${id}`, name: 'demo',
            process: { state, returncode: state === 'stopped' ? 0 : null }, journal: { state: 'saved' },
            outputs: [{ name: 'report.txt', state: files.length ? 'saved' : 'pending', files },
                { name: 'not-created.txt', state: 'failed', files: [] }] },
    });
    const makeFile = (id) => ({ name: 'report.txt', path: `${id}.txt`, download_url: driveUrl(`${id}.txt`) });
    const pending = run('aa', 'unconfirmed', 1, []);
    const a = run('aa', 'stopped', 2, [makeFile('a')]);
    const b = run('bb', 'stopped', 2, [makeFile('b')]);
    const record = { items: [], expandedLineKeys: new Set() };
    for (const evt of [pending, a, b, pending, a]) {
        const summary = summarizeChatLiveEvent(evt);
        updateLiveTimelineItem(record, summary, { syntheticKey: summary.dedupeKey, headline: summary.headline });
    }
    assert.equal(record.items.length, 2);
    for (const [index, evt] of [a, b].entries()) {
        const logs = summarizeLogEvent(evt);
        assert.equal(logs.body, record.items[index].body);
        assert.match(logs.body, /Stopped · exit 0\nJournal: saved\nreport.txt: saved\nnot-created.txt: not saved/);
        // The card escapes its text through a real text node: the DOM rig a mounted chat provides.
        const { prior } = installDom();
        try {
            const html = buildTimelineItemHtml(record.items[index], record);
            assert.ok(html.includes(`href="${logs.serviceStop.links[0].download_url}" download="report.txt"`));
            assert.ok(!html.includes('/private/'));
        } finally { restoreDom(prior); }
    }
    for (const [index, evt] of [pending, a, b].entries()) {
        mergeHistoricalTimelineItem(record, summarizeChatLiveEvent(evt), { history_id: `row-${index}` }, '');
    }
    assert.deepEqual(record.items.map((item) => item.serviceStop.links[0].download_url), [driveUrl('a.txt'), driveUrl('b.txt')]);
    const versions = ['a', 'b'].map((id) => ({ name: `${id}.txt`, kind: 'service_output_version' }));
    const files = projectResultArtifacts('task1', [{ name: 'report.txt' }, ...versions]);
    assert.deepEqual(files.files.map((file) => file.name), ['report.txt']);
});

test('a lowered start names its recorded reason in the Context capsule\'s own words; a row without one names none', () => {
    // Audit item 23(a): the reason a person reads is the recorded one, on the capsule and on the task card alike.
    const row = (extra) => ({ checkpoint_kind: 'context_fit_physical_mode', preferred_mode: 'max', effective_mode: 'low',
        round: 1, ...extra });
    for (const cause of ['memory', 'request', 'route', 'window']) {
        const said = causeOf({ preferred_at_send: 'max', applied: 'low', cause }, 'max');
        assert.ok(said, cause);
        assert.equal(taskCheckpointLabel(row({ cause })), `Context starts in a smaller mode. ${said}`);
    }
    // A route change after the start lowered the work (the rebind's row): the capsule's sentence alone, never "starts".
    const moved = causeOf({ preferred_at_send: 'max', applied: 'low', cause: 'after_start' }, 'max');
    assert.ok(moved);
    assert.equal(taskCheckpointLabel(row({ cause: 'after_start' })), moved);
    assert.equal(taskCheckpointLabel(row({})), 'Context starts in a smaller mode', 'a row written before the reason was');
    assert.equal(taskCheckpointLabel(row({ cause: '' })), 'Context starts in a smaller mode', 'an unknown start');
});

test('physical lowering names the same modes as the selector, ahead of unrelated global pins', () => {
    const scope = '.chat-context-strip';
    const selected = (mode) => `[data-mode="${mode}"]`;
    const speak = (word) => translateString(word, { closest: (candidate) => candidate === scope
        || candidate === selected(word.toLowerCase()) });
    const lower = (effective_mode, preferred_mode) => taskCheckpointLabel({ checkpoint_kind: 'context_fit_physical_mode',
        cause: 'memory', books: 'body_map', preferred_mode, effective_mode });
    try {
        applyPayload({ language: 'ru', english: false, revision: 1, entries: {
            Low: { text: 'Общее Low', provenance: 'owner' },
            Nano: { text: 'Общее Nano', provenance: 'owner' },
            [`Low${SCOPE_SEPARATOR}${scope}`]: { text: 'Low в полосе', provenance: 'owner' },
            [`Low${SCOPE_SEPARATOR}${selected('low')}`]: { text: 'Компактный', provenance: 'owner' },
            [`Nano${SCOPE_SEPARATOR}${scope}`]: { text: 'Малый', provenance: 'owner' },
        } });
        assert.equal(speak('Low'), 'Компактный');
        assert.equal(speak('Nano'), 'Малый');
        assert.match(lower('low', 'max'), /Компактный for now, not Max:/);
        assert.match(lower('nano', 'low'), /Малый for now, not Компактный:/);
        assert.equal(translateString('Low'), 'Общее Low');
    } finally { applyPayload({ language: '', english: true, entries: {} }); }
});

test('where Low is chosen, a room whose last owner-Low start missed the target says what the rest took', () => {
    // Owner 15.11.2026, 3A: the screen says the target cannot be met; memory keeps its shortest tellings.
    const fact = { applied: 'low', profile: 'owner_low', target_missed: true, no_memory_tokens: 532_173, target_input_tokens: 250_000 };
    assert.equal(lowMissedOf(fact), 'Low’s 250K input target was not met at the last start here: without memory it '
        + 'already needed about 532K; memory keeps its shortest tellings.');
    assert.equal(lowMissedOf({ ...fact, target_input_tokens: null }), 'Low’s 250K target was not met at the last start here: '
        + 'without memory it already needed about 532K; memory keeps its shortest tellings.',
        'historical total-budget rows keep their original label');
    assert.equal(lowMissedOf({ ...fact, target_missed: false }), '', 'a met target keeps the mode\'s own meaning');
    assert.equal(lowMissedOf({ ...fact, no_memory_tokens: null }), '', 'an older row names no number');
    assert.equal(lowMissedOf({ ...fact, profile: 'task_local_low' }), '', 'only the owner\'s Low has this target');
});

test('a start the window took from Max is Low for now beside the owner\'s Max, on the capsule and the task card', () => {
    // Owner 21.11.2026: the work runs in Low for this window, and is named Low; the owner's choice stays
    // Max. Rows of 17-22 Nov named the same state Max with chapter maps (effective Max, books maps): they read as Low.
    const row = (extra) => ({ checkpoint_kind: 'context_fit_physical_mode', preferred_mode: 'max', effective_mode: 'low',
        books: 'maps', round: 1, ...extra });
    const at = '2026-11-17T10:00:00Z';
    const census = (applied, cause) => [{ chat_id: 1, activity_id: 'w', task_attempt: 1, context_attempt: {
        attempt_id: 'a', ledger_state: 'dispatched', task_attempt: 1, applied, books: 'maps', cause,
        preferred_at_send: 'max', observed_at: at } }];
    // A row of 17-22 Nov whose tool schemas tipped the start recorded `window`: the same Low for now (Astra 9).
    for (const cause of ['memory', 'request', 'route', 'window']) {
        const said = causeOf({ preferred_at_send: 'max', applied: 'low', cause }, 'max');
        assert.match(said, /^Low for now, not Max: /, cause);
        for (const effective of ['low', 'max']) {
            assert.equal(taskCheckpointLabel(row({ cause, effective_mode: effective })), `Context starts in a smaller mode. ${said}`);
            const observed = observeContext(null, census(effective, cause), 1);
            assert.deepEqual(observed.modes, ['low'], effective);
            const shown = contextShown(observed, 'max');
            assert.equal(shown.word, 'Low');
            assert.equal(shown.differs, true, 'the work runs in Low for now while the owner\'s choice stays Max');
            assert.equal(shown.label, 'Context: Low now, Max chosen');
            assert.ok(shown.fact.text.startsWith(said), cause);
        }
    }
    assert.equal(causeOf({ preferred_at_send: 'max', applied: 'low', cause: 'window' }, 'max'),
        'Low for now, not Max: the whole books did not fit beside the rest of the start.');
    assert.equal(causeOf({ preferred_at_send: 'low', applied: 'nano', cause: 'window' }, 'low'), 'Low did not fit at the start.');
    assert.equal(taskCheckpointLabel(row({ cause: 'after_start', effective_mode: 'max' })), 'The work moved to Low after it started.');
    // A row written before the books' form was kept tells the same start in the same words.
    const old = row({ books: undefined, cause: 'memory' });
    assert.equal(taskCheckpointLabel(old),
        `Context starts in a smaller mode. ${causeOf({ preferred_at_send: 'max', applied: 'low', cause: 'memory' }, 'max')}`);
    // Low chosen meanwhile: the observation agrees with the choice, and the closed capsule is today's; open, it keeps
    // the send's own reason before the time (Astra 10), which a Low chosen at send never has.
    const agreed = contextShown(observeContext(null, census('max', 'memory'), 1), 'low');
    assert.equal(agreed.differs, false);
    assert.equal(agreed.label, '');
    const reason = causeOf({ preferred_at_send: 'max', applied: 'low', cause: 'memory' }, 'low');
    assert.ok(agreed.fact.text.startsWith(`${reason} Request at `), agreed.fact.text);
    const chosen = contextShown({ state: 'now', modes: ['low'], latest: { applied: 'low', books: 'maps',
        preferred_at_send: 'low', cause: '', observed_at: at } }, 'low');
    assert.ok(chosen.fact.text.startsWith('Request at '), chosen.fact.text);
    // Whole books in Max add nothing to today's closed capsule.
    const whole = contextShown({ state: 'now', modes: ['max'],
        latest: { applied: 'max', books: 'whole', preferred_at_send: 'max', observed_at: at } }, 'max');
    assert.equal(whole.label, '');
    assert.ok(!whole.fact || !whole.fact.text.includes('for now'));
});

test('a row written since the Body Map became resident names the window; an older row keeps the words of its time', () => {
    // Owner 25.11.2026: no mode preloads a book, so a start the window takes from Max lost nothing to the books. The
    // backend marks such a send `books: body_map`; `maps`, `whole` and unmarked rows are older and keep their sentences.
    const now = { preferred_at_send: 'max', applied: 'low', books: 'body_map' };
    const before = { preferred_at_send: 'max', applied: 'low', books: 'maps' };
    const said = { memory: 'the history does not fit this model’s window even in its shortest tellings.',
        request: 'even without the history, the request leaves the work no room in this model’s window.',
        route: 'this model’s window cannot hold the start even without the history and the tools.' };
    for (const [cause, words] of Object.entries(said)) {
        assert.equal(causeOf({ ...now, cause }, 'max'), `Low for now, not Max: ${words}`, cause);
        assert.match(causeOf({ ...before, cause }, 'max'), /whole books/, cause);
        assert.equal(taskCheckpointLabel({ checkpoint_kind: 'context_fit_physical_mode', preferred_mode: 'max',
            effective_mode: 'low', books: 'body_map', cause }), `Context starts in a smaller mode. Low for now, not Max: ${words}`);
    }
    assert.equal(causeOf({ ...now, cause: 'window' }, 'max'), 'Max did not fit at the start.');
    const shown = contextShown(observeContext(null, [{ chat_id: 1, activity_id: 'w', task_attempt: 1, context_attempt: {
        attempt_id: 'a', ledger_state: 'dispatched', task_attempt: 1, ...now, cause: 'memory', observed_at: '2026-11-26T10:00:00Z' } }], 1), 'max');
    assert.equal(shown.label, 'Context: Low now, Max chosen');
    assert.ok(shown.fact.text.startsWith(`Low for now, not Max: ${said.memory}`), shown.fact.text);
    // Size recovery: the Map at its parts, said as that; the retry being prepared names the Map it shortened.
    const retry = (extra) => summarizeChatLiveEvent({ type: 'task_checkpoint', task_id: 't1',
        checkpoint_kind: 'context_fit_low_retry', round: 4, effective_mode: 'low', ...extra }).headline;
    assert.equal(retry({ books: 'body_map' }), 'Body map shown as its parts and addresses during context-size recovery');
    assert.equal(retry({ books: 'maps' }), 'Books shown as chapter navigation during context-size recovery');
    assert.equal(retry({ books: 'body_map', book_map: 'body_map' }), 'Preparing a smaller request: Body map shortened to its parts and addresses');
});

test('#931 typed checkpoints are task facts in the expanded card, never narration', () => {
    for (const kind of ['context_view', 'budget_scope_paused', 'brand_new_kind', '']) {
        const view = summarizeChatLiveEvent({ type: 'task_checkpoint', task_id: 't1', checkpoint_kind: kind, round: 30 });
        // Not promoted: the title and the collapsed activity line stay the turn's.
        assert.equal(view.promote, false);
        assert.equal(view.human, false);
        assert.equal(view.terminal, false);
        // No toast: the typed incident seam is the only one that fires one.
        assert.equal('receipt' in view, false);
        assert.equal(view.visible, true);
    }
    // The one owner-visible exception keeps its full sentence and its warning.
    const lowRetry = summarizeChatLiveEvent({
        type: 'task_checkpoint', task_id: 't1', checkpoint_kind: 'context_fit_low_retry', round: 4,
    });
    assert.equal(lowRetry.visible, true);
    assert.equal(lowRetry.phase, 'warn');
    assert.equal(lowRetry.headline, 'Books shown as chapter navigation during context-size recovery');
    // Distinct kinds on the same round are distinct rows, so one never hides another.
    const keyOf = (kind) => summarizeChatLiveEvent({
        type: 'task_checkpoint', task_id: 't1', checkpoint_kind: kind, round: 4,
    }).dedupeKey;
    assert.notEqual(keyOf('context_view'), keyOf('budget_scope_paused'));
    assert.equal(keyOf('context_view'), keyOf('context_view'));
    assert.equal(summarizeChatLiveEvent({ type: 'task_checkpoint', checkpoint_number: 2, round: 30 }).visible, false);
    assert.equal(summarizeChatLiveEvent({ type: 'task_checkpoint', checkpoint_kind: 'context_reclaim_manual', status: 'summarizer_failed' }).visible, false);
    assert.equal(summarizeChatLiveEvent({ type: 'context_reclaim', checkpoint_kind: 'context_reclaim_automatic' }).visible, true);
});

test('a book map shortened for a required handbook names its own map, one row per map', () => {
    // A Low view already shows both books as maps: the row names the map shortened for the retry being prepared,
    // before any send accepts or refuses it, never the books as newly shown; two maps of one round are two rows (#3649).
    const row = (map) => summarizeChatLiveEvent({
        type: 'task_checkpoint', task_id: 't1', checkpoint_kind: 'context_fit_low_retry', round: 4, book_map: map,
        effective_mode: 'low', books: 'maps',
    });
    const development = row('development_map');
    const architecture = row('architecture_map');
    assert.equal(development.headline, 'Preparing a smaller request: Development map shortened to its chapter list');
    assert.equal(architecture.headline, 'Preparing a smaller request: Architecture map shortened to its chapter list');
    assert.notEqual(development.dedupeKey, architecture.dedupeKey);
    assert.equal(development.phase, 'warn');
    assert.equal(summarizeLogEvent({ type: 'task_checkpoint', checkpoint_kind: 'context_fit_low_retry', round: 4,
        book_map: 'architecture_map' }).headline, 'Preparing a smaller request: Architecture map shortened to its chapter list');
    assert.equal(row('design_bible').headline, 'Preparing a smaller request: Design bible shortened to its map');
});

test('a Low size-recovery checkpoint does not claim a physical retry', () => {
    const event = {
        type: 'task_checkpoint', checkpoint_kind: 'context_fit_low_retry',
        model: 'openai/test-model', round: 4, context_tokens: 23000,
    };
    const view = summarizeLogEvent(event);
    assert.equal(view.headline, 'Books shown as chapter navigation during context-size recovery');
    assert.equal(view.phase, 'warn');
    assert.ok(view.meta.includes('r4') && view.meta.includes('~23000 tok'));
    assert.ok(!view.meta.some(item => /retry/i.test(item)));
    assert.equal(summarizeChatLiveEvent(event).terminal, false);
});

test('#1073 the worker readiness frames render their own fields in Logs', () => {
    const starting = summarizeLogEvent({
        type: 'worker_starting', worker_id: 0, pid: 5001, phase: 'entry',
    });
    assert.equal(starting.headline, 'Worker starting');
    assert.deepEqual(starting.meta, ['worker 0', 'pid 5001', 'phase entry']);
    // worker_id 0 is a real slot, not an absent one.
    assert.match(String(starting.meta[0]), /worker 0/);

    const extended = summarizeLogEvent({
        type: 'worker_ready_window_extended', attempt: 2, worker_ids: [0, 3],
        window_sec: 45.0, ceiling_sec: 120.0,
    });
    assert.equal(extended.phase, 'warn');
    assert.equal(extended.headline, 'Worker readiness window extended');
    assert.deepEqual(extended.meta, ['workers 0, 3', 'attempt 2', 'window 45s', 'ceiling 120s']);

    // A frame missing its optional fields drops them instead of printing blanks.
    assert.deepEqual(summarizeLogEvent({ type: 'worker_starting' }).meta, []);
    assert.deepEqual(summarizeLogEvent({ type: 'worker_ready_window_extended', worker_ids: [] }).meta, []);
    // The frames that already had rows keep them.
    assert.equal(summarizeLogEvent({ type: 'worker_boot', pid: 12 }).headline, 'Worker booted');
    assert.equal(summarizeLogEvent({ type: 'worker_spawn_start', count: 4 }).headline, 'Spawning 4 workers');
    for (const type of ['worker_starting', 'worker_ready_window_extended', 'worker_boot', 'worker_spawn_start']) {
        assert.equal(summarizeChatLiveEvent({ type }).visible, false);
    }
});


test('a paged reload and a reconnect place the folded wait row where live did', () => {
    // The newest history page arrives first; an older page brings an earlier episode of the same row.
    const at = (sec) => `2026-10-27T10:00:${String(sec).padStart(2, '0')}Z`;
    const wait = (episode_id, phase, sec, elapsed_sec) => ({ type: 'task_checkpoint', task_id: 't1',
        checkpoint_kind: 'usage_lock_wait', episode_id, phase, elapsed_sec, ts: at(sec) });
    const note = (text, sec) => ({ note: true, text, ts: at(sec) });
    const rows = [note('note1', 1), wait('A', 'entered', 2, 0), wait('A', 'ended', 3, 0.4), note('note2', 4),
        wait('B', 'entered', 5, 0), wait('B', 'ended', 6, 0.7), note('note3', 7)];
    const summaryOf = (row) => (row.note
        ? { phase: 'thinking', headline: row.text, body: '', visible: true, dedupeKey: `progress|${row.text}`, human: true }
        : summarizeChatLiveEvent(row));
    const live = (part, record = { items: [] }) => {
        for (const row of part) {
            const summary = summaryOf(row);
            updateLiveTimelineItem(record, summary, { ts: row.ts, rawTs: row.ts, syntheticKey: summary.dedupeKey,
                headline: summary.headline, inPlaceByKey: false });
        }
        return record;
    };
    const replay = (part, record = { items: [] }) => {
        for (const row of part) {
            const index = rows.indexOf(row);
            mergeHistoricalTimelineItem(record, summaryOf(row), { ...row, history_id: `progress:${index}`,
                history_position: { source: 'progress', offset: index } }, row.ts);
        }
        return record;
    };
    const view = (record) => record.items.map((item) => `${item.sourceTs.slice(17, 19)} ${item.headline}`);
    const expected = view(live(rows));
    assert.deepEqual(expected, ['01 note1', '02 Accounting waits ×2 · longest 0.7 s', '04 note2', '07 note3']);
    assert.deepEqual(view(replay(rows)), expected);
    assert.deepEqual(view(replay(rows.slice(0, 3), replay(rows.slice(3)))), expected, 'paged reload');
    assert.deepEqual(view(replay(rows, live(rows.slice(4, 6)))), expected, 'reconnect');
});

test('host wait folds word the shared Python/browser cases', () => {
    const { cases } = JSON.parse(readFileSync(new URL('./fixtures/wait_fold_parity.json', import.meta.url), 'utf8'));
    for (const { kind, rows, line } of cases) {
        const record = { items: [] };
        for (const [episode_id, phase, elapsed_sec] of rows) {
            const evt = { checkpoint_kind: kind, episode_id, phase, elapsed_sec };
            foldWaitRow(record, { waitEpisode: waitEpisode(evt), dedupeKey: `wait:${kind}` });
        }
        assert.equal(record.items.length, 1);
        assert.equal(record.items[0].headline, line, JSON.stringify(rows));
    }
});

for (const kind of ['launch_lock_wait', 'model_control_wait', 'actor_decision_wait', 'usage_lock_wait', 'control_store_wait']) {
    // The shared cases above check the wording. Here check which phases reach each surface.
    const labels = [false, true].map(ended => waitFoldLine(kind, new Map([['a', { ended, elapsed: null }]])));
    test(`${kind} phases stay distinct visible host checkpoints in chat and Logs`, () => {
        const frame = { type: 'task_checkpoint', task_id: 't1', checkpoint_kind: kind, round: 3 };
        const events = ['entered', 'ended'].map(phase => ({ ...frame, phase }));
        const views = events.map(summarizeChatLiveEvent);
        assert.deepEqual(views.map(view => view.headline), labels);
        assert.notEqual(views[0].dedupeKey, views[1].dedupeKey);
        for (const [index, view] of views.entries()) {
            assert.equal(view.visible, true);
            assert.equal(view.promote, false);
            assert.equal(view.terminal, false);
            assert.equal(summarizeLogEvent(events[index]).headline, view.headline);
        }
    });

    test(`${kind} episodes fold into one receipt row through live delivery, redelivery, history and reconnect`, () => {
        // A host wait is how the host ran, not the turn's work: one row per kind, live while an
        // episode is open, then the count and the longest closed one; it never makes a block.
        const [waiting, ended] = labels;
        const closed = { ended: true, elapsed: null };
        const pair = waitFoldLine(kind, new Map([['a', closed], ['b', closed]]));
        const events = [['first', 0.3], ['second', 0.5]].flatMap(([episode_id, elapsed_sec]) => ['entered', 'ended'].map(phase => ({
            type: 'task_checkpoint', task_id: 't1', checkpoint_kind: kind, episode_id, phase, elapsed_sec,
        }))).map((event, index) => ({ ...event, ts: `2026-09-27T01:00:0${index}Z` }));
        const live = { items: [] }, replay = { items: [] };
        const seen = [];
        const deliver = event => {
            const summary = summarizeChatLiveEvent(event);
            assert.equal(summary.receipt, true);
            updateLiveTimelineItem(live, summary, { ts: event.ts, rawTs: event.ts,
                syntheticKey: summary.dedupeKey, headline: summary.headline, inPlaceByKey: false });
            seen.push(live.items.map(row => row.headline));
        };
        events.forEach(deliver);
        assert.deepEqual(seen, [[waiting], [`${ended} · 0.3 s`], [`${waiting} · ${ended} · 0.3 s`], [`${pair} · longest 0.5 s`]]);
        events.forEach(deliver);
        assert.deepEqual(live.items.map(row => [row.headline, row.receipt]), [[`${pair} · longest 0.5 s`, true]],
            'redelivery counts each episode once');
        events.forEach((event, index) => {
            const summary = summarizeChatLiveEvent(event);
            const row = { ...event, history_id: `progress:${index}`,
                history_position: { source: 'progress', offset: index } };
            mergeHistoricalTimelineItem(replay, summary, row, event.ts);
            mergeHistoricalTimelineItem(live, summary, row, event.ts);
        });
        assert.deepEqual(replay.items.map(row => [row.headline, row.receipt]), [[`${pair} · longest 0.5 s`, true]]);
        assert.deepEqual(live.items.map(row => row.headline), replay.items.map(row => row.headline));
        // An episode still open after the others closed keeps the row live.
        const open = { type: 'task_checkpoint', task_id: 't1', checkpoint_kind: kind, episode_id: 'third', phase: 'entered' };
        deliver(open);
        assert.equal(live.items[0].headline, `${waiting} · ${pair} · longest 0.5 s`);
    });
}

test('unconfirmed service cleanup is visible without claiming stopped', () => {
    const pending = { type: 'task_checkpoint', task_id: 'task', round: 1,
        checkpoint_kind: 'service_finalization_error',
        services: [{ service_id: 'task:svc', lifecycle: 'cleanup_pending', stop_failed: true }] };
    const live = summarizeChatLiveEvent(pending);
    assert.equal(live.visible, true);
    assert.equal(live.headline, 'Background service cleanup unconfirmed');
    assert.equal(live.phase, 'warn');
    assert.equal(summarizeLogEvent(pending).phase, 'warn');
    const stopped = { ...pending, checkpoint_kind: 'services_stopped' };
    assert.equal(summarizeChatLiveEvent(stopped).phase, 'thinking');
    assert.equal(summarizeLogEvent(stopped).phase, 'thinking');
    assert.equal(live.terminal, false);
    assert.equal(live.promote, false);
    assert.notEqual(live.dedupeKey, summarizeChatLiveEvent({ ...pending,
        checkpoint_kind: 'services_stopped' }).dedupeKey);
});

// ---------------------------------------------------------------------------
// Threshold crossings (#1748/#1129): one row per crossing, each stating its own fact.
// The payloads are the shapes `task_pacing` emits; its checkpoint carries no round.
// ---------------------------------------------------------------------------

const crossing = (checkpoint_kind, ts, fields) => ({ type: 'task_checkpoint', task_id: 't1', ts, checkpoint_kind, ...fields });
const tree = (axis, spend, basis = 'tree_known') => ({
    budget_axis: axis, deciding_spend_usd: spend, task_cost_usd: spend, base_usd: 10, hard_stop: true, spend_basis: basis });
const wallet = (remaining) => ({
    budget_axis: 'shared_wallet', wallet_remaining_known_usd: remaining, wallet_baseline_usd: 40, wallet_limit_usd: 100,
    observed_at: '2026-10-13T01:00:00Z', hard_stop: true, task_cost_usd: 0.5 });
const CROSSINGS = [
    [crossing('cost_budget_milestone', '2026-10-13T01:00:01Z', { milestone: '50%', ...tree('in_task_cost_ceiling', 5.1) }),
        'Cost ceiling: 50% remaining'],
    [crossing('cost_budget_milestone', '2026-10-13T01:00:02Z', { milestone: '25%', ...tree('in_task_cost_ceiling', 7.6) }),
        'Cost ceiling: 25% remaining'],
    [crossing('cost_budget_wrapup', '2026-10-13T01:00:03Z', tree('in_task_cost_ceiling', 8.1)),
        'Cost ceiling: 81% spent'],
    [crossing('cost_budget_milestone', '2026-10-13T01:00:04Z', { milestone: '10%', ...tree('hard_tree_cap', 9.1) }),
        'Task tree cost cap: 10% remaining'],
    [crossing('cost_budget_milestone', '2026-10-13T01:00:05Z', { milestone: '50%', ...tree('whole_work_allowance', 5.5) }),
        'Whole-work cost allowance: 50% remaining'],
    [crossing('cost_budget_milestone', '2026-10-13T01:00:06Z', { milestone: '50%', ...wallet(19.5) }),
        'Shared wallet: 50% of starting headroom remaining'],
    [crossing('cost_budget_milestone', '2026-10-13T01:00:07Z', { milestone: '25%', ...wallet(9) }),
        'Shared wallet: 25% of starting headroom remaining'],
    [crossing('cost_budget_wrapup', '2026-10-13T01:00:08Z', wallet(7.5)),
        'Shared wallet: 81% of starting headroom spent'],
    [crossing('time_budget_milestone', '2026-10-13T01:00:09Z', { milestone: '50%', elapsed_sec: 30, remaining_sec: 30, deadline_at: '2026-10-13T01:01:00Z' }),
        'Time budget: 50% remaining'],
    [crossing('time_budget_milestone', '2026-10-13T01:00:10Z', { milestone: '25%', elapsed_sec: 45, remaining_sec: 15, deadline_at: '2026-10-13T01:01:00Z' }),
        'Time budget: 25% remaining'],
];

test('a crossing row states the bound and the share, from the typed payload', () => {
    for (const [event, label] of CROSSINGS) {
        assert.equal(taskCheckpointLabel(event), label);
        assert.equal(summarizeLogEvent(event).headline, label, 'Logs reads the same words');
        assert.equal(summarizeChatLiveEvent(event).headline, label);
        // The notice is a fact, not advice: no row keeps the retired "wrap-up" framing.
        assert.doesNotMatch(label, /wrap-up|milestone/i);
    }
    // An own-calls-only reading is a lower bound against the tree, as the notice says.
    assert.equal(taskCheckpointLabel(crossing('cost_budget_wrapup', '', tree('hard_tree_cap', 9, 'own_fallback_tree_unknown'))),
        'Task tree cost cap: at least 90% spent');
    // Missing or null numbers are never read as zero spend.
    for (const fields of [{ budget_axis: 'in_task_cost_ceiling' },
        { budget_axis: 'in_task_cost_ceiling', deciding_spend_usd: null, base_usd: 10 },
        { budget_axis: 'shared_wallet', wallet_baseline_usd: 40, wallet_remaining_known_usd: null }]) {
        assert.match(taskCheckpointLabel(crossing('cost_budget_wrapup', '', fields)), /: spend threshold crossed$/);
    }
});

test('historical rows without the typed bound keep their old label', () => {
    // The old producer's wrap-up was advice and carried no bound; its milestone carried none either.
    for (const [event, label] of [
        [crossing('cost_budget_wrapup', '', { deciding_spend_usd: 8.1, base_usd: 10 }), 'Cost budget wrap-up'],
        [crossing('cost_budget_milestone', '', { milestone: '50%', deciding_spend_usd: 5.1, base_usd: 10 }), 'Cost budget milestone'],
        [crossing('cost_budget_milestone', '', { milestone: '50%', budget_axis: 'a_future_axis' }), 'Cost budget milestone'],
        [crossing('cost_budget_milestone', '', { budget_axis: 'in_task_cost_ceiling' }), 'Cost budget milestone'],
        [crossing('time_budget_milestone', '', {}), 'Time budget milestone'],
    ]) assert.equal(taskCheckpointLabel(event), label);
});

test('every distinct crossing is its own row, and one event delivered twice is one row', () => {
    const live = { items: [] }, replay = { items: [] };
    const feed = (record, event, index, route) => {
        const summary = summarizeChatLiveEvent(event);
        if (route === 'live') {
            updateLiveTimelineItem(record, summary, { ts: event.ts, rawTs: event.ts,
                syntheticKey: summary.dedupeKey, headline: summary.headline });
        } else {
            mergeHistoricalTimelineItem(record, summary, { ...event, history_id: `progress:${index}`,
                history_position: { source: 'progress', offset: index } }, event.ts);
        }
    };
    CROSSINGS.forEach(([event], index) => feed(live, event, index, 'live'));
    // Time, the ceiling and the wallet each cross 50% in the same task: three rows, not one.
    const keys = CROSSINGS.map(([event]) => summarizeChatLiveEvent(event).dedupeKey);
    assert.equal(new Set(keys).size, CROSSINGS.length, `every crossing has its own identity: ${keys}`);
    assert.deepEqual(live.items.map((row) => row.headline), CROSSINGS.map(([, label]) => label));
    // The same events again — a re-delivered live frame — add nothing.
    CROSSINGS.forEach(([event], index) => feed(live, event, index, 'live'));
    assert.equal(live.items.length, CROSSINGS.length);
    // History replays the same facts into a fresh card, then reconnect enriches the live one in place.
    CROSSINGS.forEach(([event], index) => feed(replay, event, index, 'replay'));
    assert.deepEqual(replay.items.map((row) => row.headline), live.items.map((row) => row.headline));
    CROSSINGS.forEach(([event], index) => feed(live, event, index, 'replay'));
    assert.equal(live.items.length, CROSSINGS.length, 'reconnect adopts the live rows; it does not twin them');
});

test('other checkpoint kinds keep the round identity they had', () => {
    const keyOf = (patch) => summarizeChatLiveEvent({ type: 'task_checkpoint', task_id: 't1', ...patch }).dedupeKey;
    assert.notEqual(keyOf({ checkpoint_kind: 'context_view', round: 3 }), keyOf({ checkpoint_kind: 'context_view', round: 4 }));
    assert.equal(keyOf({ checkpoint_kind: 'context_view', round: 3 }), keyOf({ checkpoint_kind: 'context_view', round: 3 }));
    assert.equal(keyOf({ checkpoint_number: 7 }), 'task_checkpoint:t1::7');
});
