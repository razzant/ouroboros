// The update description: Ouroboros's own account of the pending official
// update, written as ordinary work (the owner's Check and describe, Write or
// Rewrite, or its own initiative), delivered inside the ordinary status payload
// and KEPT after the update lands.
//
// Two kinds of assertion live here, for two different failure modes. The
// projector cases pin the pure function (what the panel decides to say);
// the source pins guard the facts a pure test cannot see — where the section
// sits in the card, that the markdown pipeline is the sanitizing one, that
// its disposer runs before every re-render, and which request each control
// sends beside the authored body.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { attemptTime } from '../modules/update_status.js';
import { updateVerdict } from '../modules/updates.js';
import {
    checkFailureCause, checkFailureKind, headlineAction, requestFailureText, retainUnreadLetter as keepLetter,
    updateLetterView as projectLetter,
} from '../modules/update_letter_view.js';

const SOURCE = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8')
    .replace(/\r\n?/g, '\n');
// The pure projection (and the content key it answers) lives in its own module now: pins on it read that file.
const LETTER_SOURCE = readFileSync(new URL('../modules/update_letter_view.js', import.meta.url), 'utf8')
    .replace(/\r\n?/g, '\n');
// The controller hands the projection the verdict it paints (updates.js letterView, keepUnreadLetter); so do these.
const updateLetterView = (data = {}, phase = '', operation = {}) => projectLetter(data, phase, operation, updateVerdict(data, phase));
const retainUnreadLetter = (status, previous, receipt = null) => keepLetter(status, previous, receipt, updateVerdict(previous || {}));

const CURRENT = {
    managed: true,
    check_ok: true,
    available: false,
    current_version: '6.114.0',
    current_short_sha: 'abcd1234',
    current_sha: 'b'.repeat(40), running_sha: 'b'.repeat(40),
    checked_target_sha: 'b'.repeat(40),
};
const AVAILABLE = {
    managed: true,
    check_ok: true,
    available: true,
    safe_to_apply: true,
    current_version: '6.113.5',
    current_short_sha: 'abcd1234',
    latest_version: '6.114.0',
    latest_short_sha: 'ef567890',
    current_sha: 'a'.repeat(40), running_sha: 'a'.repeat(40),
    latest_sha: 'b'.repeat(40),
};

function letter(overrides = {}) {
    return {
        state: 'ready',
        relation: 'pending',
        description_current: true,
        text: 'This update makes the Updates panel explain itself.',
        author_version: '6.113.5',
        target_version: '6.114.0',
        written_at: new Date(Date.now() - 3 * 3600 * 1000).toISOString(),
        error_kind: '',
        error_text: '',
        key: { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40), update_channel: 'stable', target_ref: 'managed/main' },
        has_last_good: false,
        ...overrides,
    };
}


const REQUEST_KEY = { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) };
const DESCRIBE = { id: 'describe', label: 'Check and describe', disabled: false };
// Describe this update: the offer shown, as its last check recorded it (`checked_key`), asked for with no fetch.
const OFFER = (key, label = 'Describe this update') => ({ id: 'describe', mode: 'offer', key, disabled: false, label });

test('a payload without a description: hidden with nothing on offer, Check and describe when an update is', () => {
    for (const data of [CURRENT, { ...CURRENT, letter: null }, { ...CURRENT, letter: 'nope' }]) {
        const view = updateLetterView(data, '');
        assert.equal(view.state, 'none');
        assert.equal(view.markdown, '');
        assert.equal(view.action, null);
        assert.equal(view.rewrite, null);
    }
    assert.equal(updateLetterView().state, 'none');
    // An update on offer with nothing written yet keeps the section, with its one control: the offer its check
    // recorded is asked for by its key with no fetch; one no check recorded is Check and describe (the server checks).
    for (const letterPart of [null, { state: 'none', text: '', checked_key: REQUEST_KEY, revision: 0 }]) {
        const view = updateLetterView({ ...AVAILABLE, letter: letterPart }, '');
        assert.equal(view.state, 'empty');
        assert.equal(view.label, "What's new");
        assert.equal(view.note, 'No description of this update yet.');
        assert.deepEqual(view.action, letterPart ? OFFER(REQUEST_KEY) : DESCRIBE);
        assert.equal(view.rewrite, null);
        assert.deepEqual(view.writeKey, { ...(letterPart?.checked_key || {}), ...REQUEST_KEY });
        assert.equal(view.covers, '');
    }
});


test('a pending description is "What\'s new" with its provenance, its range and a quiet Rewrite', () => {
    const view = updateLetterView({ ...AVAILABLE, letter: letter() }, '');
    assert.equal(view.state, 'ready');
    assert.equal(view.relation, 'pending');
    assert.equal(view.label, "What's new");
    assert.match(view.markdown, /explain itself/);
    assert.equal(view.note, '');
    assert.equal(view.failure, null);
    assert.equal(view.meta.authorVersion, '6.113.5');
    assert.equal(view.meta.targetVersion, '6.114.0');
    assert.equal(view.covers, `${'a'.repeat(8)} → ${'b'.repeat(8)}`);
    // Its offer is described: the next check is Check again beside Update (render), asking again for this very
    // range is Rewrite, in Details.
    assert.equal(view.action, null);
    assert.equal(view.rewrite.mode, 'rewrite');
    assert.equal(view.rewrite.label, 'Rewrite');
    assert.equal(view.rewrite.key.target_sha, 'b'.repeat(40));
    // Same four buckets as the action row's "checked N ago" — one vocabulary.
    assert.equal(view.meta.ageText, '3 h ago');
    assert.equal(
        updateVerdict({ ...AVAILABLE, letter: letter() }, '').checkedAgo,
        '',
        'the description age is not the check age',
    );
});


test('an applied description is relabelled, never deleted, and may be rephrased for its own range', () => {
    const view = updateLetterView({ ...CURRENT, letter: letter({ relation: 'applied', description_current: false }) }, '');
    assert.equal(view.state, 'ready');
    assert.equal(view.label, 'What changed in this version');
    assert.equal(view.note, '', 'the running version IS the target: nothing to disclaim');
    assert.match(view.markdown, /explain itself/);
    assert.deepEqual(view.rewrite.key, letter().key, 'Rewrite names the text\'s own range, never the empty one');
    assert.equal(view.rewrite.mode, 'rewrite');
    assert.equal(view.action, null, 'nothing on offer and nothing retained: the headline\'s own check is the next step');
    // A kept description about a version this one has moved past keeps its provenance in Details.
    const older = updateLetterView({ ...CURRENT, current_version: '6.115.0', letter: letter({ relation: 'applied' }) }, '');
    assert.equal(older.meta.targetVersion, '6.114.0');
});


test('an installed text hides entirely while an update is on offer and reads again without one', () => {
    const installed = { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) };
    const onOffer = { ...AVAILABLE, current_sha: 'b'.repeat(40), running_sha: 'b'.repeat(40),
        latest_sha: 'c'.repeat(40), checked_target_sha: 'c'.repeat(40),
        letter: letter({ key: installed, relation: 'applied', description_current: false,
            checked_key: { base_sha: 'b'.repeat(40), target_sha: 'c'.repeat(40) } }) };
    const hidden = updateLetterView(onOffer, '');
    assert.equal(hidden.state, 'empty', 'the installed version\'s own text hides while the offer stands');
    assert.equal(hidden.markdown, '');
    assert.equal(hidden.covers, '');
    assert.deepEqual(hidden.rewrite, null, 'its Rewrite hides with it');
    assert.deepEqual(hidden.meta, { authorVersion: '', targetVersion: '', writtenAt: '', ageText: '' });
    assert.equal(hidden.label, "What's new");
    assert.deepEqual(hidden.action, OFFER(onOffer.letter.checked_key), 'the offered range\'s own description is the visible next step');
    assert.equal(hidden.note, 'No description of this update yet.');
    const read = updateLetterView({ ...CURRENT, current_sha: 'b'.repeat(40), running_sha: 'b'.repeat(40),
        checked_target_sha: 'b'.repeat(40), letter: letter({ key: installed, relation: 'applied',
            description_current: false }) }, '');
    assert.equal(read.state, 'ready', 'with no offer the saved text is readable again as before');
    assert.equal(read.label, 'What changed in this version');
    assert.match(read.markdown, /explain itself/);
});

test('the same SHAs are one exact text on every channel; with nothing on offer a text of another channel reads', () => {
    // Stable and QA name one target: the server answers current for it and Apply shows it, so the panel shows it too.
    const qa = { ...letter().key, update_channel: 'qa', target_ref: 'managed/ouroboros-stable' };
    const stable = { update_channel: 'stable', target_ref: 'refs/ouroboros-managed/tags/v6.114.0' };
    const exact = updateLetterView({ ...AVAILABLE, ...stable, letter: letter({ key: qa, checked_key: { ...REQUEST_KEY, ...stable } }) });
    assert.deepEqual([exact.markdown, exact.label, exact.descriptionCurrent, exact.rewrite?.key, exact.note],
        [letter().text, "What's new", true, qa, '']);
    // Installed from QA, the owner switched to Stable and its check found nothing: the installed text and its Rewrite.
    const installed = updateLetterView({ ...CURRENT, ...stable,
        letter: letter({ key: qa, relation: 'applied', description_current: false }) });
    assert.deepEqual([installed.markdown, installed.label, installed.rewrite?.key], [letter().text, 'What changed in this version', qa]);
});

test('Stable names each release by its own tag; an earlier release of the line keeps its readable text', () => {
    const tag = (version) => `refs/ouroboros-managed/tags/v${version}`;
    const key = { ...letter().key, update_channel: 'stable', target_ref: tag('6.114.0') };
    const offer = { ...key, target_sha: 'c'.repeat(40), target_ref: tag('6.115.0') };
    const data = { ...AVAILABLE, update_channel: 'stable', target_ref: offer.target_ref, latest_sha: offer.target_sha,
        letter: letter({ key, relation: 'superseded', description_current: false, checked_key: offer, target_in_offer: true }) };
    const view = updateLetterView(data);
    assert.deepEqual([view.markdown, view.label, view.action?.label], [letter().text, 'Earlier update', 'Update description']);
    // A branch channel's line is its ref too.
    const branch = (ref) => updateLetterView({ ...data, update_channel: 'qa', target_ref: 'managed/ouroboros-stable',
        letter: { ...data.letter, key: { ...key, update_channel: 'qa', target_ref: ref },
            checked_key: { ...offer, update_channel: 'qa', target_ref: 'managed/ouroboros-stable' } } });
    assert.equal(branch('managed/ouroboros-stable').markdown, letter().text);
    assert.equal(branch('managed/elsewhere').markdown, '');
});

test('an earlier uninstalled description keeps its scope and can be updated', () => {
    const key = letter().key;
    const newer = { ...key, target_sha: 'c'.repeat(40) };
    const view = updateLetterView({
        ...AVAILABLE,
        latest_version: '6.115.0', latest_sha: newer.target_sha,
        letter: letter({ relation: 'superseded', description_current: false, checked_key: newer, target_in_offer: true }),
    }, '');
    assert.equal(view.state, 'ready');
    // The heading answers which text this is before it is read: not the account of the update on offer, which the
    // section's own action asks for; no sentence repeats what that action says.
    assert.equal(view.label, 'Earlier update');
    assert.equal(view.note, `This description covers an earlier update (${'a'.repeat(8)} → ${'b'.repeat(8)}); `
        + 'changes found since are not in it.');
    assert.equal(view.covers, `${'a'.repeat(8)} → ${'b'.repeat(8)}`);
    assert.match(view.markdown, /explain itself/);
    assert.deepEqual(view.action, OFFER(newer, 'Update description'));
    assert.equal(view.writeKey.target_sha, 'c'.repeat(40));
    assert.equal(view.rewrite, null, 'the visible action updates the description, not the old range');
});


test('without the check\'s witness an earlier target is unrelated, whatever list the client could read', () => {
    // The branch moved from B..C to an unrelated D, or the check could not judge C: the same base and line prove
    // nothing about C inside D, and the panel does not judge it from a commit list of its own.
    const key = letter().key;
    const offeredKey = { ...key, target_sha: 'd'.repeat(40) };
    for (const witness of [{ target_in_offer: false }, {}, { target_in_offer: 'true' },
        { target_in_offer: false, qualification: { ...offeredKey, commits: [{ sha: key.target_sha }] } }]) {
        const view = updateLetterView({ ...AVAILABLE, latest_version: '6.116.0', latest_sha: offeredKey.target_sha,
            letter: letter({ relation: 'superseded', description_current: false, checked_key: offeredKey, ...witness }) });
        assert.deepEqual([view.state, view.markdown, view.label, view.covers, view.meta.writtenAt, view.rewrite],
            ['empty', '', "What's new", '', '', null]);
        assert.equal(view.note, 'No description of this update yet.');
        assert.deepEqual(view.action, OFFER(offeredKey), 'the offer\'s own description is the next step');
        assert.equal(view.writeKey.target_sha, 'd'.repeat(40));
    }
});


test('a same-range post-merge change never makes the description stale', () => {
    // The server compares ranges only; new qualification rides beside the text.
    const view = updateLetterView({ ...AVAILABLE, letter: letter({
        qualification: { ...REQUEST_KEY, github: { status: 'observed', runs: [{ sha: 'b'.repeat(40), conclusion: 'failure' }] } },
    }) }, '');
    assert.equal(view.descriptionCurrent, true);
    assert.equal(view.note, '');
});


test('a description whose HEAD moved elsewhere is marked, and an unnamed relation lands there too', () => {
    const moved = updateLetterView({ ...CURRENT, letter: letter({ relation: 'other', description_current: false }) }, '');
    assert.equal(moved.relation, 'other');
    assert.equal(moved.label, 'Earlier update', 'the heading says what the note says');
    assert.equal(moved.note, 'This description was written for an earlier update.');
    // A relation this client does not know is treated as the honest "other".
    const unnamed = updateLetterView({ ...CURRENT, letter: letter({ relation: 'sideways', description_current: false }) }, '');
    assert.equal(unnamed.relation, 'other');
    assert.equal(unnamed.label, 'Earlier update');
    assert.equal(unnamed.note, 'This description was written for an earlier update.');
});


test('a held request leaves only a check that writes nothing and says what its task really does', () => {
    // Over an offer that check is Check again beside Update (render); where the headline offers none, the section's.
    const CHECK = null;
    // Only a running task with no Stop being carried out writes: one waiting to run may be queued, paused or held (its
    // door shows which), an interrupted one says only that, and a Stop is the host's pending cancel beside the honest
    // status (or a legacy cancel_requested record).
    const states = [['requested', {}, 'is waiting to run'], ['scheduled', {}, 'is waiting to run'], ['running', {}, ''],
        ['interrupted', {}, 'was interrupted'], ['cancel_requested', {}, 'has been asked to stop'],
        ['scheduled', { stop_state: 'held' }, 'is on hold'], ['running', { stop_state: 'pausing' }, 'is being paused'],
        ['running', { cancel_state: 'pending' }, 'has been asked to stop'],
        ['running', { execution_observation: 'unknown', cancel_state: 'pending' }, 'has been asked to stop'],
        ['scheduled', { cancel_state: 'pending' }, 'has been asked to stop']];
    for (const [status, stop, state] of states) {
        const request = { task_id: 'd3adb33f', mode: 'rewrite', key: REQUEST_KEY, status, saved: false, ...stop };
        const view = updateLetterView({ ...AVAILABLE, letter: letter({ request }) }, '');
        assert.deepEqual(view.action, CHECK, status);
        if (stop.stop_state || stop.execution_observation) assert.equal(view.request.live, false);
        assert.equal(view.rewrite, null, 'nothing else is asked while its task can still save');
        const line = state ? `The description is not saved yet; its task ${state} (task d3adb33f).`
            : 'Ouroboros is writing the description (task d3adb33f).';
        assert.equal(view.note, `${line} The displayed text stays until its replacement is saved.`, status);
        if (state) assert.doesNotMatch(view.note, /writing|retries|Resume/, `${status} is neither writing nor promised back`);
        assert.match(view.markdown, /explain itself/);
        const empty = updateLetterView({ ...AVAILABLE, letter: { state: 'none', text: '', checked_key: REQUEST_KEY, request } }, '');
        assert.equal(empty.state, 'empty');
        assert.equal(empty.note, line);
        // Its own save landed while the task finishes: the shown text is the new one, and nothing more is prepared.
        const saved = updateLetterView({ ...AVAILABLE, letter: letter({ request: { ...request, saved: true } }) }, '');
        assert.equal(saved.note, `Ouroboros saved the description; its task (d3adb33f) ${state || 'is still running'}.`);
        assert.doesNotMatch(saved.note, /is writing|not saved yet|until its replacement/);
        assert.deepEqual(saved.action, CHECK, status);
        // A press finishes the package it found: a writer busy with another range names it, and the update on offer waits.
        for (const [base, target] of [['a', 'c'], ['c', 'b']]) {
            const key = { base_sha: base.repeat(40), target_sha: target.repeat(40) };
            const changed = updateLetterView({ ...AVAILABLE, running_sha: key.base_sha, latest_sha: key.target_sha,
                letter: { state: 'none', text: '', checked_key: key, request } });
            assert.equal(changed.note, `${state ? `The description of aaaaaaaa → bbbbbbbb is not saved yet; its task ${state}`
                : 'Ouroboros is writing the description of aaaaaaaa → bbbbbbbb'} (task d3adb33f). The available update `
                + `(${base.repeat(8)} → ${target.repeat(8)}) can be described once that task ends.`);
            assert.deepEqual(changed.action, CHECK);
        }
        const resolving = updateLetterView({ ...AVAILABLE, update_tx: { active: true, phase: 'other' }, letter: letter({ request }) });
        assert.deepEqual(resolving.action, { id: 'check', label: 'Check', disabled: true }, status);
        // When the headline's own action already checks, the section adds no second check.
        const retained = { ...CURRENT, letter: { state: 'none', text: '', request,
            material: { key: { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) } } } };
        assert.equal(updateVerdict(retained, '').action.id, 'check');
        assert.equal(updateLetterView(retained, '').action, null);
    }
});


test('a writer of an earlier range stays visible beside an independently saved checked description', () => {
    const key = { base_sha: AVAILABLE.running_sha, target_sha: 'c'.repeat(40) };
    const request = { task_id: 'original', current_task_id: 'successor', status: 'running', key: REQUEST_KEY };
    const view = updateLetterView({ ...AVAILABLE, latest_sha: key.target_sha,
        letter: letter({ key, checked_key: key, request, text: 'Already saved for the new update.' }) });
    assert.equal(view.markdown, 'Already saved for the new update.');
    assert.equal(view.action, null, 'Check again beside Update');
    assert.equal(view.request.taskId, 'successor');
    assert.equal(view.label, "What's new");
    assert.equal(view.note, 'This description covers the available update. Ouroboros is writing the description of '
        + 'aaaaaaaa → bbbbbbbb (task successor).');
    assert.doesNotMatch(view.note, /once that task ends|until its replacement is saved/);
});


test('a pending replacement shows actual task state; a failure restores only the labelled earlier text', () => {
    const key = letter().key, newer = { ...key, target_sha: 'c'.repeat(40) };
    const offer = { ...AVAILABLE, latest_sha: newer.target_sha, checked_target_sha: newer.target_sha,
        letter: letter({ relation: 'superseded', description_current: false, checked_key: newer, revision: 4,
            target_in_offer: true }) };
    const view = (request, op = {}) => updateLetterView({ ...offer, letter: { ...offer.letter, request } }, '', op);
    const earlier = 'This description covers an earlier update (aaaaaaaa → bbbbbbbb); changes found since are not in it.';
    assert.equal(view(null).note, earlier);
    assert.equal(view(null).covers, 'aaaaaaaa → bbbbbbbb');
    assert.equal(view(null, { pending: 'latest', pressRevision: 4 }).markdown, '');
    assert.equal(view(null, { pending: 'latest', pressRevision: 3 }).markdown, offer.letter.text, 'a newer partial text is not the one pressed');
    assert.equal(view(null, { pending: 'check' }).markdown, offer.letter.text, 'plain Check does not start replacing text');
    assert.equal(view(null, { taskId: 'receipt', replacesRevision: 4 }).markdown, '');
    assert.equal(view(null, { taskId: 'receipt', replacesRevision: 3 }).markdown, offer.letter.text);
    assert.equal(view(null, { taskId: 'receipt', replacesRevision: 5 }).markdown, offer.letter.text, 'an exact revision, never >=');
    assert.equal(view(null, { taskId: 'receipt' }).markdown, offer.letter.text);
    const request = { task_id: 'w1', mode: 'write', key: newer, saved: false, revision_at_request: 4, replaces_revision: 4 };
    for (const [state, note] of [
        [{ status: 'scheduled' }, /waiting to run/],
        [{ status: 'running', stop_state: 'held' }, /on hold/],
        [{ status: 'running', stop_state: 'pausing' }, /being paused/],
        [{ status: 'scheduled', stop_state: 'unknown' }, /status is unknown/],
        [{ status: 'unknown' }, /status is unknown/],
        [{ status: 'running' }, /is writing the description/],
        [{ status: 'running', cancel_state: 'pending' }, /asked to stop/],
    ]) {
        const visible = view({ ...request, ...state });
        assert.equal(visible.markdown, '');
        assert.equal(visible.label, "What's new");
        assert.match(visible.note, note);
        if (state.status !== 'running' || state.stop_state || state.cancel_state) assert.doesNotMatch(visible.note, /is writing/);
        assert.equal(visible.action, null);
    }
    const failed = view({ ...request, status: 'failed' });
    assert.equal(failed.markdown, offer.letter.text);
    assert.equal(failed.note, `The last description task failed without saving a description. ${earlier}`);
    assert.equal(failed.covers, 'aaaaaaaa → bbbbbbbb');
    const busy = view({ ...request, key, status: 'running', replaces_revision: undefined });
    assert.equal(busy.markdown, offer.letter.text, 'a writer still finishing the earlier package is named, not retargeted');
    assert.match(busy.note, /writing the description of aaaaaaaa → bbbbbbbb/);
    assert.match(busy.note, /can be described once that task ends/);
    const current = updateLetterView({ ...offer, letter: letter({ key: newer, checked_key: newer,
        request: { ...request, status: 'running', saved: true } }) });
    assert.deepEqual([current.label, current.note], ["What's new", 'Ouroboros saved the description; its task (w1) is still running.']);
});


test('a writer asked before this text was saved never replaces it, whatever package it writes', () => {
    // The writer of B..C was asked at revision 3; Main saved B..D independently (revision 4); the offer moved on to B..E.
    const key = { ...letter().key, target_sha: 'd'.repeat(40) }, offered = { ...key, target_sha: 'e'.repeat(40) };
    const writer = { task_id: 'c-writer', mode: 'write', status: 'running', saved: false, revision_at_request: 3,
        key: { ...key, target_sha: 'c'.repeat(40) } };
    const status = (request) => ({ ...AVAILABLE, latest_sha: offered.target_sha, checked_target_sha: offered.target_sha,
        letter: letter({ key, relation: 'superseded', description_current: false, checked_key: offered, revision: 4,
            target_in_offer: true, request }) });
    const kept = updateLetterView(status(writer));
    assert.equal(kept.markdown, letter().text, 'nobody asked to replace B..D');
    assert.equal(kept.note, 'This description covers an earlier update (aaaaaaaa → dddddddd); changes found since are not in '
        + 'it. Ouroboros is writing the description of aaaaaaaa → cccccccc (task c-writer). The available update '
        + '(aaaaaaaa → eeeeeeee) can be described once that task ends.');
    assert.equal(kept.action, null);
    // A legacy request may hold the slot even if its save CAS equals this revision. Only the admission's proof replaces it.
    assert.equal(updateLetterView(status({ ...writer, key: offered, revision_at_request: 4 })).markdown, letter().text);
    const asked = updateLetterView(status({ ...writer, key: offered, revision_at_request: 4, replaces_revision: 4 }));
    assert.equal(asked.markdown, '');
    assert.equal(asked.note, 'Ouroboros is writing the description (task c-writer).');
});

test('a rewritten offer does not replace the partial text it excluded, even after that text returns in another offer', () => {
    const dev = { update_channel: 'development', target_ref: 'managed/ouroboros' };
    const earlier = { ...REQUEST_KEY, ...dev }, offered = { ...earlier, target_sha: 'e'.repeat(40) };
    const intervening = { ...earlier, target_sha: 'd'.repeat(40) };
    const view = (key, replaces_revision, op = {}) => updateLetterView({ ...AVAILABLE, ...dev,
        latest_sha: offered.target_sha, letter: letter({ key: earlier, checked_key: offered, target_in_offer: true,
            relation: 'superseded', description_current: false, revision: 2,
            request: { task_id: 'writer', key, status: 'scheduled', revision_at_request: 2, replaces_revision },
        }) }, '', op);
    for (const foreign of [{}, { update_channel: 'qa', target_ref: 'managed/stable' },
        { target_ref: 'managed/another' }, { base_sha: 'f'.repeat(40) }]) {
        const kept = view({ ...intervening, ...foreign }, undefined, { taskId: 'old-receipt', replacesRevision: 2 });
        assert.deepEqual([kept.markdown, kept.label, kept.action?.id, kept.rewrite, kept.request?.taskId],
            [letter().text, 'Earlier update', undefined, null, 'writer']);
        assert.match(kept.note, /can be described once that task ends/);
    }
    assert.equal(view(intervening, 2).markdown, '', 'a proven replacement still owns the text after the line advances');
});

test('other feeds, moved bases, an inconsistent checked key and a failed check cannot reveal an old letter', () => {
    const key = letter().key, newer = { ...key, target_sha: 'c'.repeat(40) };
    const ready = { ...AVAILABLE, ...{ update_channel: key.update_channel, target_ref: key.target_ref },
        latest_sha: newer.target_sha, checked_target_sha: newer.target_sha,
        letter: letter({ relation: 'superseded', description_current: false, checked_key: newer, target_in_offer: true }) };
    assert.match(updateLetterView(ready).markdown, /explain itself/);
    // A checkout moved past the running base (a commit made on disk, not served yet) installs nothing.
    assert.match(updateLetterView({ ...ready, current_sha: 'd'.repeat(40) }).markdown, /explain itself/);
    for (const data of [
        { ...ready, update_channel: 'development' },
        { ...ready, target_ref: 'managed/another' },
        { ...ready, running_sha: 'd'.repeat(40), current_sha: 'd'.repeat(40) },
        { ...ready, letter: { ...ready.letter, checked_key: { ...newer, base_sha: 'd'.repeat(40) } } },
        { ...ready, letter: { ...ready.letter, checked_key: { ...newer, target_ref: 'managed/another' } } },
        { ...ready, letter: { ...ready.letter, key: { ...key, update_channel: 'development', target_ref: 'managed/ouroboros' } } },
        { ...ready, check_ok: false, available: false, latest_sha: '' },
        { ...ready, latest_sha: '' },
    ]) {
        const view = updateLetterView(data);
        assert.deepEqual([view.markdown, view.covers, view.meta.writtenAt, view.rewrite], ['', '', '', null]);
    }
    const held = { ...ready, running_sha: key.target_sha, current_sha: key.target_sha,
        letter: letter({ relation: 'applied', description_current: false,
            checked_key: { ...newer, base_sha: key.target_sha } }) };
    const unread = retainUnreadLetter({ letter_unavailable: true, warnings: ['status_error:offline'] }, held);
    assert.equal(updateLetterView(unread).markdown, '', 'the unread fallback cannot resurrect prose hidden by an offer');
});


test('a running request says when the owner asked, a fixed time, and names its current task', () => {
    // The owner's press is the one recorded instant: no elapsed counter, nothing that ticks.
    const requested_at = '2026-10-29T22:03:25.827937+00:00';
    const asked = attemptTime(requested_at);
    assert.match(asked, /\d{2}:\d{2}/);
    const request = { task_id: 'd3adb33f', current_task_id: 'c0ffee42', mode: 'rewrite', key: REQUEST_KEY,
        requested_at, status: 'running', saved: false };
    const view = updateLetterView({ ...AVAILABLE, letter: letter({ request }) }, '');
    assert.equal(view.request.taskId, 'c0ffee42', 'a Continue or host retry is the task the card follows');
    assert.equal(view.request.requestedAt, requested_at);
    assert.equal(view.note, `Ouroboros is writing the description you asked for on ${asked} (task c0ffee42). `
        + 'The displayed text stays until its replacement is saved.');
    const empty = updateLetterView({ ...AVAILABLE, letter: { state: 'none', text: '', checked_key: REQUEST_KEY, request } }, '');
    assert.equal(empty.note, `Ouroboros is writing the description you asked for on ${asked} (task c0ffee42).`);
    // An unreadable time says nothing about when rather than something false.
    const unreadable = updateLetterView({ ...AVAILABLE, letter: { state: 'none', text: '', checked_key: REQUEST_KEY,
        request: { ...request, requested_at: 'not a time' } } }, '');
    assert.equal(unreadable.note, 'Ouroboros is writing the description (task c0ffee42).');
});


test('an unknown writer keeps its task and prose without claiming it is running or offering another author', () => {
    for (const observed of [{ status: 'unknown', saved: false }, { status: 'unknown', saved: true },
        { status: 'running', execution_observation: 'unknown', saved: false }]) {
        const request = { task_id: 'original', current_task_id: 'successor', mode: 'write',
            key: REQUEST_KEY, ...observed };
        const data = { ...AVAILABLE, letter: letter({ request }) };
        const view = updateLetterView(data);
        assert.equal(view.request.taskId, 'successor');
        assert.equal(view.request.live, false);
        assert.match(view.note, /status is unknown \(task successor\)/);
        assert.doesNotMatch(view.note, /is writing|still running|nothing was saved/);
        assert.match(view.markdown, /explain itself/);
        assert.equal(view.action, null);
        assert.equal(view.rewrite, null);
        assert.equal(headlineAction(updateVerdict(CURRENT), data.letter).id, 'check');
        const empty = updateLetterView({ ...CURRENT, letter: { state: 'none', request } });
        assert.notEqual(empty.state, 'none', 'unknown work keeps the task door even without text or an offer');
        assert.match(empty.note, /status is unknown/);
    }
});


test('an ended request that saved nothing says so once; a saved one says nothing; nothing repeats', () => {
    const ended = (status, saved = false) => updateLetterView({ ...AVAILABLE, letter: { state: 'none', text: '',
        checked_key: REQUEST_KEY, request: { task_id: 'd3adb33f', mode: 'write', key: REQUEST_KEY, status, saved } } }, '');
    assert.equal(ended('completed').note, 'The last description task finished without saving a description.');
    assert.equal(ended('failed').note, 'The last description task failed without saving a description.');
    assert.equal(ended('cancelled').note, 'The last description task was stopped without saving a description.');
    assert.equal(ended('missing').note, 'The last description task left no readable result; nothing was saved.');
    for (const status of ['completed', 'failed', 'cancelled']) {
        assert.deepEqual(ended(status).action, OFFER(REQUEST_KEY), 'the owner may ask again; the panel never does');
    }
    const saved = updateLetterView({ ...AVAILABLE, letter: letter({ request: {
        task_id: 'd3adb33f', mode: 'write', key: REQUEST_KEY, status: 'completed', saved: true } }) }, '');
    assert.equal(saved.note, '');
    const stoppedRewrite = updateLetterView({ ...AVAILABLE, letter: letter({ request: {
        task_id: 'd3adb33f', mode: 'rewrite', key: REQUEST_KEY, status: 'failed', saved: false } }) }, '');
    assert.equal(stoppedRewrite.note, 'The last description task failed without saving a description.');
    assert.match(stoppedRewrite.markdown, /explain itself/);
});


test('the headline\'s ordinary check is Check and describe; recovery and a live writer keep the plain check', () => {
    // Up to date, never checked, unknown, or a check that failed: one press finds an update and asks for its text.
    const unchecked = { managed: true, check_ok: null, available: false, warnings: ['official_status_requires_check'] };
    const failed = { ...AVAILABLE, check_ok: false, warnings: ['status_error:offline'] };
    for (const [state, data] of [['current', CURRENT], ['unchecked', unchecked], ['check_failed', failed],
        ['unknown', { managed: true, check_ok: null, available: false }]]) {
        const verdict = updateVerdict(data, '');
        assert.equal(verdict.state, state, `fixture no longer produces ${state}`);
        assert.equal(verdict.action.id, 'check', 'the verdict itself is unchanged');
        assert.deepEqual(headlineAction(verdict, data.letter), { id: 'describe', label: 'Check and describe' }, state);
    }
    // The section adds no second Check and describe when the headline carries it.
    assert.equal(updateLetterView({ ...failed, letter: letter() }, '').action, null);
    assert.equal(updateLetterView({ ...failed, letter: letter() }, '').rewrite, null);
    // While a requested task can still save, the headline's check writes nothing.
    const writing = { ...CURRENT, letter: { state: 'none', text: '', request: { task_id: 'd3adb33f', mode: 'write',
        key: REQUEST_KEY, status: 'running', saved: false }, material: { key: REQUEST_KEY } } };
    assert.deepEqual(headlineAction(updateVerdict(writing, ''), writing.letter), updateVerdict(writing, '').action);
    // Recovery, a check already running, an update on offer and a restart keep their own action.
    const recovery = { managed: true, update_tx: { active: true, local_work_recovery: true, phase: 'pending_boot_smoke' } };
    for (const [data, phase] of [[recovery, ''], [CURRENT, 'checking'], [AVAILABLE, ''], [AVAILABLE, 'restart_required']]) {
        const verdict = updateVerdict(data, phase);
        assert.deepEqual(headlineAction(verdict, data.letter), verdict.action, `${verdict.state} keeps its action`);
    }
});


test('a press without a usable answer says refused only when the answer establishes it, else unknown', () => {
    const refused = [
        { status: 400, message: 'mode write or rewrite with base_sha and target_sha, or mode latest alone, is required.', body: {} },
        { status: 409, message: 'The check found an update, but its exact range cannot be described.',
            body: { reason: 'range_unavailable' } },
        { status: 503, message: 'The writing task was not accepted (worker_readiness_exhausted).',
            body: { reason: 'worker_readiness_exhausted' } },
        { status: 503, message: 'The update description record is busy; nothing was requested.', body: { reason: 'record_busy' } },
        { status: 503, message: 'The description record is missing or changed; nothing was requested. Check and describe again.',
            body: { reason: 'request_not_recorded' } },
    ];
    for (const err of refused) {
        assert.equal(requestFailureText(err), `Could not request a description: ${err.message}`);
    }
    // A 500, a gateway's 502 or 503 without the endpoint's facts, an unreadable 200 and a lost answer may all follow
    // an admission: the outcome is unknown and nothing is asked again.
    const unknown = [
        [{ status: 500, message: 'database is locked', body: { error: 'database is locked' } }, 'database is locked'],
        [{ status: 502, message: 'HTTP 502', body: { error: 'non-json response (HTTP 502)' } }, 'HTTP 502'],
        [{ status: 503, message: 'Service Unavailable', body: { error: 'Service Unavailable' } }, 'Service Unavailable'],
        [Object.assign(new Error(''), { unreadable: true, responseStatus: 200 }), 'no readable answer'],
        [new TypeError('Failed to fetch'), 'Failed to fetch'],
    ];
    for (const [err, detail] of unknown) {
        assert.equal(requestFailureText(err), `This press received no confirmation (${detail}); whether it requested a description is unknown.`);
    }
    // A 503 task_status_unknown is said in the endpoint's own words (ouroboros/gateway/control.py): they name the
    // existing writer whose status could not be read and that no new task was requested.
    const said = 'The existing writing task (c41d09) has unknown status; no new task was requested. '
        + 'Check its status before asking again.';
    assert.equal(requestFailureText({ status: 503, message: said,
        body: { error: said, reason: 'task_status_unknown', task_id: 'c41d09', task_status: 'unknown' } }), said);
});


test('a busy update phase disables the action and Rewrite but keeps the text', () => {
    const newer = { ...letter().key, target_sha: 'c'.repeat(40) };
    for (const phase of ['preflighting', 'updating']) {
        const view = updateLetterView({ ...AVAILABLE, letter: letter() }, phase);
        assert.equal(view.state, 'ready', phase);
        assert.equal(view.rewrite.disabled, true, phase);
        const partial = updateLetterView({ ...AVAILABLE, latest_sha: newer.target_sha, letter: letter({ relation: 'superseded',
            description_current: false, checked_key: newer, target_in_offer: true }) }, phase);
        assert.deepEqual([partial.state, partial.action.mode, partial.action.disabled], ['ready', 'offer', true], phase);
    }
});


test('an old failed letter with a last good text shows the text plus the failure reason', () => {
    const key = { ...letter().key, target_sha: 'c'.repeat(40) };
    const view = updateLetterView({
        ...AVAILABLE,
        latest_sha: 'c'.repeat(40),
        letter: letter({
            state: 'failed',
            relation: 'superseded',
            description_current: false,
            checked_key: key,
            latest_failed_key: key,
            target_in_offer: true,
            error_kind: 'provider_unavailable',
            error_text: 'openrouter 503',
            has_last_good: true,
        }),
    }, '');
    assert.equal(view.state, 'failed');
    assert.match(view.markdown, /explain itself/, 'the last good letter survives the failed rewrite');
    assert.deepEqual(view.failure, { kind: 'provider_unavailable', text: 'openrouter 503', failedAt: '', key });
    // Each axis says its own fact: the kept text after the failed refresh, and which update that text covers.
    assert.equal(view.note, 'Refresh failed. Previous description kept. This description covers an earlier update '
        + '(aaaaaaaa → bbbbbbbb); changes found since are not in it.');
    assert.equal(view.covers, 'aaaaaaaa → bbbbbbbb');
    assert.equal(view.label, 'Earlier update');
});


test('an old failed letter with no text still names why there is nothing to read', () => {
    const view = updateLetterView({
        ...AVAILABLE,
        letter: letter({ state: 'failed', text: '', description_current: false, error_kind: 'no_credentials', error_text: '', has_last_good: false }),
    }, '');
    assert.equal(view.state, 'failed');
    assert.equal(view.markdown, '');
    assert.deepEqual(view.failure, { kind: 'no_credentials', text: '', failedAt: '', key: null });
    assert.equal(view.note, 'Refresh failed. No description is available yet.');
});


test('the description hides wherever it could only mislead', () => {
    const hiddenByVerdict = [
        ['unmanaged', { managed: false, letter: letter() }],
    ];
    for (const [expected, data] of hiddenByVerdict) {
        assert.equal(updateVerdict(data, '').state, expected, `fixture no longer produces ${expected}`);
        assert.equal(updateLetterView(data, '').state, 'none', `${expected} must not carry a description`);
    }
    assert.equal(updateLetterView({ ...AVAILABLE, letter: letter() }, 'restarting').state, 'none');
    for (const phase of ['', 'loading', 'checking', 'preflighting', 'updating', 'restart_required', 'restart_needed']) {
        assert.equal(updateLetterView({ ...AVAILABLE, letter: letter() }, phase).state, 'ready', phase);
    }
    // The restart hides the section only for now: the first status after it that cannot read the letter keeps the
    // text last shown, never the empty section of the restart phase.
    const after = retainUnreadLetter({ ...CURRENT, running_sha: 'b'.repeat(40), letter: null, letter_unavailable: true },
        { ...AVAILABLE, letter: letter() });
    assert.deepEqual([updateLetterView(after).markdown, updateLetterView(after).label], [letter().text, 'Saved description']);
});


test('an unchecked channel hides unrelated prose but keeps the known writer and plain Check', () => {
    const key = letter().key;
    for (const unknown of [
        { warnings: ['official_status_requires_check'] },
        { warnings: ['status_error:offline'] },
    ]) {
        for (const text of ['', letter().text]) {
            const data = { managed: true, check_ok: null, available: false, ...unknown,
                update_channel: 'development', target_ref: 'managed/ouroboros',
                letter: letter({ text, description_current: false, request: {
                    task_id: 'writer-a', status: 'running', mode: 'write', key, saved: false,
                } }) };
            const view = updateLetterView(data);
            assert.equal(view.markdown, '');
            assert.equal(view.request.taskId, 'writer-a');
            assert.equal(view.request.live, true);
            assert.equal(view.action, null, 'the headline already offers the free check');
            assert.equal(headlineAction(updateVerdict(data), data.letter).id, 'check');
            assert.equal(view.rewrite, null, 'no implicit restart or duplicate writer');
            assert.equal(view.over, '');
            assert.match(view.note, /^Ouroboros is writing the description of aaaaaaaa → bbbbbbbb \(task writer-a\)/,
                'with no known offer the writer names the range it writes');
            assert.doesNotMatch(view.note, /available update|once that task ends/);
        }
        const history = updateLetterView({ managed: true, check_ok: null, available: false, ...unknown,
            letter: letter({ description_current: false }) });
        assert.equal(history.state, 'none');
        assert.equal(history.rewrite, null);
    }
});


test('stale check facts cannot remove Check and describe or label another range as qualified', () => {
    for (const text of ['', letter().text]) {
        const oldKey = { ...letter().key, base_sha: 'c'.repeat(40) };
        const view = updateLetterView({ ...AVAILABLE, letter: letter({ text, checked_key: oldKey,
            qualification: { ...oldKey, landed_over_review: [{ sha: 'd'.repeat(40) }] },
            description_current: false }) });
        assert.deepEqual(view.action, DESCRIBE);
        assert.equal(view.over, '');
        assert.equal(view.writeKey, null, 'stale facts name no current offer');
        assert.equal(view.markdown, '', 'stale facts reveal no prior prose');
    }
    const unavailable = updateLetterView({ ...AVAILABLE, running_sha: '', letter: letter({
        text: '', description_current: false, checked_key: REQUEST_KEY }) });
    assert.equal(unavailable.state, 'empty');
    assert.equal(unavailable.writeKey, null, 'an explicitly unknown runtime is never checkout HEAD');
    assert.deepEqual(unavailable.action, DESCRIBE, 'the server checks the range on this press');
});


test('a live offer with stale check facts shows only its confirmed exact description', () => {
    // The status names a..c. Unrecorded check facts grant no range for partial prose or qualification.
    const status = { ...AVAILABLE, latest_sha: 'c'.repeat(40), checked_target_sha: 'c'.repeat(40) };
    const stale = letter().key, live = { ...stale, target_sha: status.latest_sha };
    const applied = updateLetterView({ ...status, letter: letter({ key: { base_sha: 'e'.repeat(40), target_sha: 'a'.repeat(40) },
        relation: 'applied', description_current: false, checked_key: { base_sha: 'd'.repeat(40), target_sha: status.latest_sha } }) });
    assert.deepEqual([applied.label, applied.markdown, applied.rewrite], ["What's new", '', null]);
    assert.deepEqual([applied.action, applied.writeKey], [DESCRIBE, null], 'a fresh Check and describe still works');
    const facts = { ...stale, landed_over_review: [{ sha: stale.target_sha, subject: 'Older review', outcome: 'FAIL' }] };
    const record = letter({ key: live, checked_key: stale, qualification: facts, text: 'The new package.' });
    const exact = updateLetterView({ ...status, letter: record });
    assert.deepEqual([exact.markdown, exact.label, exact.descriptionCurrent, exact.rewrite?.key, exact.over, exact.overItems],
        ['The new package.', "What's new", true, live, '', []]);
    for (const saved of [live, stale]) {
        const other = updateLetterView({ ...status, letter: { ...record, key: saved,
            description_current: false, relation: 'superseded', target_in_offer: true } });
        assert.deepEqual([other.label, other.markdown, other.descriptionCurrent, other.rewrite, other.over],
            ["What's new", '', false, null, '']);
    }
});


test('the host\'s description_current settles which text this is; without it the retained cell keeps its reading', () => {
    // Its meaning: the text's range is exactly the running base to the checked target. Retained material of another
    // base does not make such a text an earlier one; the same text the host does not confirm reads as another range.
    const merge = 'd'.repeat(40);
    const retained = { ...CURRENT, current_sha: merge, running_sha: merge, checked_target_sha: 'c'.repeat(40),
        letter: letter({ key: { base_sha: merge, target_sha: 'c'.repeat(40) }, relation: 'pending', description_current: true,
            material: { key: { base_sha: 'b'.repeat(40), target_sha: 'c'.repeat(40) } } }) };
    assert.deepEqual([updateLetterView(retained).label, updateLetterView(retained).note], ["What's new", '']);
    const unconfirmed = updateLetterView({ ...retained, letter: { ...retained.letter, description_current: false } });
    assert.deepEqual([unconfirmed.label, unconfirmed.note], ['Different range',
        'This description covers the same target from another starting version (dddddddd → cccccccc).']);
});


test('the review history of the update on offer is one summary with its items, with or without a description, only from that range\'s facts', () => {
    const range = { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) };
    const receipt = { checks: [], review: { observed: 'FAIL', declared: 'PASS' } };
    const facts = { ...range, landed_over_review: [], commits: [{ sha: 'm'.repeat(40), subject: 'merge', receipt }] };
    const line = 'Went in over a review FAIL or no verdict: 1 merge.';
    const described = updateLetterView({ ...AVAILABLE, letter: letter({ qualification: facts, checked_key: range }) });
    assert.equal(described.over, line);
    assert.equal(described.overCounted, true);
    // Counted once by the summary, named once by its items: the summary names no commit, an item counts nothing.
    assert.deepEqual(described.overItems, [{ label: 'mmmmmmmm', value: 'merge\nMerged over a review FAIL.', commit: true }]);
    // No description yet: the section shows for the update on offer, and the summary with it.
    const bare = updateLetterView({ ...AVAILABLE, letter: { state: 'none', text: '', checked_key: range, qualification: facts } });
    assert.equal(bare.state, 'empty');
    assert.equal(bare.over, line);
    // Facts of another range, a range that is not on offer, or facts that name nothing: no line.
    const other = { ...facts, target_sha: 'c'.repeat(40) };
    assert.equal(updateLetterView({ ...AVAILABLE, letter: letter({ qualification: other, checked_key: range }) }).over, '');
    assert.equal(updateLetterView({ ...CURRENT, letter: letter({ relation: 'applied', qualification: facts }) }).over, '');
    const quiet = { ...facts, commits: [{ sha: 'm'.repeat(40), subject: 'merge', receipt: { checks: [], review: { observed: 'PASS' } } }] };
    assert.equal(updateLetterView({ ...AVAILABLE, letter: letter({ qualification: quiet, checked_key: range }) }).over, '');
    // Rows of this computer that were not read are said in Details, with or without a line; what is painted and
    // where is the browser test's (tests/test_update_description_browser.py).
    const { landed_over_review: _unread, ...blind } = quiet;
    const unreadView = updateLetterView({ ...AVAILABLE, letter: letter({ qualification: blind, checked_key: range }) });
    assert.match(unreadView.over, /^Made on this computer: Not read for this range/);
    assert.deepEqual([unreadView.overCounted, unreadView.overItems], [false, []], 'nothing counted, nothing named');
    // Older receipts not read join the same summary once, after the count.
    const short = { ...facts, commits: [...facts.commits, { sha: 'o'.repeat(40), subject: 'older', receipt: null, body_read: false }] };
    assert.equal(updateLetterView({ ...AVAILABLE, letter: letter({ qualification: short, checked_key: range }) }).over,
        `${line} The review receipts of 1 older commit were not read.`);
});

test('a description-bearing payload leaves the verdict byte-for-byte identical', () => {
    for (const base of [CURRENT, AVAILABLE, { managed: true, update_tx: { active: true, phase: 'rolling_back' } }]) {
        for (const phase of ['', 'checking', 'updating', 'restart_required']) {
            const without = updateVerdict(base, phase);
            const withLetter = updateVerdict({ ...base, letter: letter() }, phase);
            assert.equal(withLetter.state, without.state);
            assert.equal(withLetter.headline, without.headline);
            assert.equal(withLetter.tone, without.tone);
            assert.deepEqual(withLetter.action, without.action);
            assert.deepEqual(withLetter.chips, without.chips);
            assert.deepEqual(withLetter.warnings, without.warnings);
            assert.equal(withLetter.hint, without.hint);
        }
    }
});

test('currentness comes from the server range fact, never VERSION or mutable checkout', () => {
    const data = { ...AVAILABLE, current_sha: 'x'.repeat(40), letter: letter() };
    assert.equal(updateLetterView(data).descriptionCurrent, true, 'disk movement is not adoption');
    const baseChanged = updateLetterView({ ...data, running_sha: 'c'.repeat(40),
        letter: letter({ description_current: false }) });
    assert.equal(baseChanged.descriptionCurrent, false);
    assert.equal(updateLetterView({ ...data, letter: letter({ description_current: undefined }) }).descriptionCurrent, false);
});

test('applied old text keeps a current failure distinct from historical failure', () => {
    const failed = letter({ state: 'failed', relation: 'applied', has_last_good: true, description_current: false,
        failed_at: '2026-10-03T13:07:00Z', error_text: 'Capacity unavailable',
        latest_failed_key: { base_sha: 'b'.repeat(40), target_sha: 'c'.repeat(40) } });
    const status = { ...AVAILABLE, running_sha: 'b'.repeat(40), latest_sha: 'c'.repeat(40), letter: failed };
    const current = updateLetterView(status);
    assert.match(current.note, /^Refresh failed on/);
    assert.equal(current.failure.key.base_sha, 'b'.repeat(40));
    assert.equal(current.meta.writtenAt, '');
    assert.equal(current.markdown, '', 'the installed last_good text hides while the offer stands; its failure stays visible');
    const adopted = updateLetterView({ ...status, available: false, running_sha: 'c'.repeat(40) });
    assert.equal(adopted.failure, null);
    assert.equal(adopted.note, '');
    assert.equal(adopted.markdown, failed.text);
});

test('a failed check does not present the saved description or its controls as an offer', () => {
    const view = updateLetterView({ ...AVAILABLE, check_ok: false,
        warnings: ['fetch_error:offline'], letter: letter() });
    assert.equal(view.markdown, '');
    assert.equal(view.rewrite, null);
    // The status read after a failed Check and describe keeps the last good check's answer: nothing on offer reads
    // the installed text again; an update it had found keeps that text hidden.
    const after = { ...CURRENT, check_ok: null, checked_at: '2026-11-30T10:20:00Z',
        letter: letter({ relation: 'applied', description_current: false }) };
    assert.equal(updateLetterView(after).markdown, letter().text);
    assert.equal(updateLetterView({ ...after, available: true, latest_sha: 'c'.repeat(40), checked_target_sha: 'c'.repeat(40) })
        .markdown, '');
});

test('an observation keeps the text it showed with its mark and grants no action of its own', () => {
    const newer = { ...letter().key, target_sha: 'c'.repeat(40) };
    const shown = { ...AVAILABLE, latest_sha: newer.target_sha, checked_target_sha: newer.target_sha,
        letter: letter({ relation: 'superseded', description_current: false, checked_key: newer, target_in_offer: true }) };
    assert.equal(updateLetterView(shown).action.label, 'Update description');
    // Only the letter was unread: the offer is fresh, so a press may ask for its description, but the kept text is
    // an observation, never the text that press would update.
    const letterOnly = updateLetterView(retainUnreadLetter({ ...shown, letter: null, letter_unavailable: true }, shown));
    assert.deepEqual([letterOnly.markdown, letterOnly.label, letterOnly.action?.label, letterOnly.rewrite],
        [letter().text, 'Saved description', 'Check and describe', null]);
    assert.match(letterOnly.note, /^Showing the last readable description until the next successful refresh\. This description covers/);
    // A check that fetched nothing (`check_ok: false`) keeps the same observation, with no Apply, Rewrite or action.
    const failed = { ...shown, check_ok: false, available: false, latest_sha: '', warnings: ['fetch_error:offline'] };
    const checkFailed = retainUnreadLetter({ ...failed, letter_unavailable: true }, shown);
    assert.deepEqual([updateLetterView(checkFailed).markdown, updateLetterView(checkFailed).label,
        updateLetterView(checkFailed).action, updateLetterView(checkFailed).rewrite], [letter().text, 'Saved description', null, null]);
    assert.equal(updateVerdict(checkFailed).action.id, 'check');
    // A text the last read hid stays hidden in either observation.
    const hidden = { ...shown, letter: { ...shown.letter, target_in_offer: false } };
    for (const unread of [{ ...shown, letter: null, letter_unavailable: true }, { ...failed, letter_unavailable: true }]) {
        assert.equal(updateLetterView(retainUnreadLetter(unread, hidden)).markdown, '');
    }
});


test('a level check with no running SHA shows only the saved description and its own provenance', () => {
    const key = letter().key;
    const saved = letter({ relation: 'other', material: { key } });
    const level = { ...CURRENT, running_sha: '', letter: saved };
    for (const snapshot of [level, { ...level, check_ok: null, checked_at: '2026-12-02T11:00:00Z' }]) {
        const view = updateLetterView(snapshot);
        assert.deepEqual([view.markdown, view.label, view.relation, view.descriptionCurrent, view.covers],
            [saved.text, 'Saved description', 'other', false, 'aaaaaaaa → bbbbbbbb']);
        assert.equal(view.meta.writtenAt, saved.written_at);
        assert.deepEqual([view.action, view.rewrite, view.writeKey], [null, null, null]);
        assert.notEqual(updateVerdict(snapshot).action.id, 'update');
    }
    assert.equal(updateLetterView({ ...level, check_ok: null }).markdown, '');
});


// --- Source pins: the DOM contract a pure projector cannot see --------------

test('the description section keeps one compact action and a quiet Rewrite outside its authored body', () => {
    const actionRow = SOURCE.indexOf('<div class="dashboard-hero-actions"><button type="button" class="btn btn-primary" id="btn-update-primary" hidden>');
    const section = SOURCE.indexOf('<section class="updates-letter" id="updates-letter" aria-labelledby="updates-letter-label" hidden>');
    const recovery = SOURCE.indexOf('<details class="ui-disclosure updates-recovery">');
    assert.ok(actionRow > -1 && section > -1 && recovery > -1, 'the card template moved');
    assert.ok(actionRow < section, 'the letter belongs BELOW the single primary action');
    assert.ok(section < recovery, 'the letter belongs ABOVE the Recovery disclosure');

    const card = SOURCE.slice(section, recovery);
    assert.match(card, /class="updates-letter-head"/);
    // A real heading names the section (aria-labelledby above), like Recovery's h4.
    assert.match(card, /<h4 class="updates-letter-label" id="updates-letter-label">/);
    assert.match(card, /class="updates-letter-meta"/);
    assert.match(card, /class="updates-letter-note"/);
    assert.match(card, /class="updates-letter-body ui-rich-content" id="updates-letter-body">/);
    // The enhancer marks the body itself; a static or duplicate mark would claim
    // an un-enhanced node is enhanced.
    assert.doesNotMatch(card, /data-chat-markdown-enhanced/);
    assert.doesNotMatch(SOURCE, /chatMarkdownEnhanced/);
    assert.match(card, /class="btn btn-default btn-sm updates-letter-action" id="updates-letter-action"/);
    const head = card.slice(card.indexOf('class="updates-letter-actions"'), card.indexOf('class="updates-letter-note"'));
    assert.equal((head.match(/<button/g) || []).length, 1, 'the head holds the section\'s one action');
    // Asking again for the shown range waits in Details, after the sentence that says what writing costs.
    const details = card.slice(card.indexOf('<details class="ui-disclosure updates-letter-details"'));
    assert.ok(details.indexOf('id="updates-letter-resources"') < details.indexOf('id="updates-letter-rewrite"'));
    assert.match(details, /class="btn btn-default btn-sm updates-letter-rewrite" id="updates-letter-rewrite"/);
    // The body's one length control sits under it: the first part reads at once, Read all opens the rest.
    assert.match(card, /<button type="button" class="btn btn-ghost btn-sm ui-list-more" id="updates-letter-more" aria-expanded="false" aria-controls="updates-letter-body" hidden>Read all<\/button>/);
    // The note's words are the live region; the door to the running task's card sits beside it, outside it.
    assert.match(card, /<div class="updates-letter-note" id="updates-letter-note-line" hidden><span id="updates-letter-note" data-i18n-skip role="status" aria-live="polite"><\/span> <span id="updates-letter-task"><\/span><\/div>/);
    // Which text this is and who writes are read before the text itself: the note line precedes the body.
    assert.ok(card.indexOf('id="updates-letter-note-line"') < card.indexOf('id="updates-letter-body"'));
    // Which notes draw it and where a press lands: tests/test_update_description_browser.py, through app.js.
    assert.doesNotMatch(SOURCE, /ouro:open-task/, 'the one door module raises it');
    // Check and describe is ONE request whose server checks first; the check while a task writes never authors;
    // Write and Rewrite name their range to the same endpoint and never check.
    const fn = (name) => SOURCE.slice(SOURCE.indexOf(`async function ${name}(`)).split('\n    }\n')[0];
    assert.match(fn('describeUpdate'), /offer \? apiClient\.updateDescribeOffer\(offer\) : apiClient\.updateDescribeLatest\(\)/);
    // Describe this update sends the key of the offer the section shows; its failure is never a failed check.
    assert.match(SOURCE, /describeUpdate\(action\.mode === 'offer' \? action\.key : null\)/);
    // (nor one whose unsaved check the refusal reports: that press's own finding is said instead)
    assert.match(fn('describeUpdate'), /if \(!offer && !unsaved && err\?\.status !== 400/);
    // Beside Update, the hero's Check again is the check that writes nothing (the sidebar's gives way to its badge).
    assert.match(SOURCE, /id="btn-update-primary" hidden><\/button><button type="button" class="btn btn-default" id="btn-update-check" hidden>Check again<\/button>/);
    assert.match(SOURCE, /checkBtn\.hidden = action\?\.id !== 'update' \|\| Boolean\(action\.disabled\);/);
    assert.match(SOURCE, /checkBtn\.addEventListener\('click', \(\) => \{ if \(!checkBtn\.disabled && !checkBtn\.hidden\) checkChannel\(\); \}\);/);
    const fetchingCheck = /\b(?:updateCheck|checkChannel)\b|\bfetchRemote\s*:\s*true\b/;
    assert.doesNotMatch(fn('describeUpdate'), fetchingCheck);
    assert.match(fn('checkChannel'), /loadStatus\(\{ fetchRemote: true, preservePhase: true \}\)/);
    assert.doesNotMatch(fn('checkChannel'), /updateDescri/);
    assert.match(fn('requestDescription'), /apiClient\.updateDescription\(choice\.mode, choice\.key\)/);
    assert.doesNotMatch(fn('requestDescription'), fetchingCheck);
    assert.doesNotMatch(fn('requestDescription'), /\bupdateDescribe(?:Latest|Offer)\b/);
    assert.match(card, /<details class="ui-disclosure updates-letter-details"/);
});


test('the letter body goes through the sanitizing markdown pipeline and is disposed before re-render', () => {
    assert.match(SOURCE, /import \{ destroyChatMarkdown, enhanceChatMarkdown, mountChatMarkdown \} from '\.\/chat_markdown\.js'/);
    assert.match(SOURCE, /mountChatMarkdown\(letterBody, view\.markdown \|\| ''\)/);
    assert.match(SOURCE, /letterDisposer = enhanceChatMarkdown\(letterBody, \{[\s\S]*?onDomWrite:/);
    // Controls the pipeline adds are scrubbed after EVERY write it makes: a fenced block
    // gets its Copy button at render, a degrading mermaid block gets one asynchronously.
    assert.match(SOURCE, /function stripLetterControls\(root = letterBody\)[\s\S]*?querySelectorAll\('button'\)[\s\S]*?remove\(\)/);
    const enhanceCall = SOURCE.slice(SOURCE.indexOf('letterDisposer = enhanceChatMarkdown'));
    assert.match(enhanceCall.slice(0, 400), /onDomWrite: \(mutate\) => \{\s*mutate\(\);\s*stripLetterControls\(\);/);
    // The disposer (or the module-level destroyer, when none was kept) runs
    // BEFORE the innerHTML that would orphan its charts and timers — on the
    // content path and on the hide path alike.
    assert.match(SOURCE, /function releaseLetterBody\(\)[\s\S]*?letterDisposer\(\)[\s\S]*?destroyChatMarkdown\(letterBody\)/);
    const render = SOURCE.slice(SOURCE.indexOf('function renderLetter()'), SOURCE.indexOf('function render()'));
    assert.ok(render.indexOf('releaseLetterBody()') < render.indexOf('letterBody.innerHTML'), 'release before write');
    assert.equal((render.match(/releaseLetterBody\(\)/g) || []).length, 2, 'hide path and content path both release');
    // Unchanged content keeps its DOM (and the owner's selection with it); fold, Apply copy, and Recovery list
    // scroll-fade behavior live in tests/test_update_description_browser.py.
    assert.match(render, /const nextKey = letterContentKey\(view\);\s*if \(nextKey === letterKey\) return;/);
    // Content identity is the CONTENT: two different paragraphs of equal length must not
    // share a key, and a rewrite that produced the same text must not throw the DOM away.
    assert.match(LETTER_SOURCE, /function letterContentKey\(view\) \{[\s\S]*?return view\.markdown;/);
    assert.doesNotMatch(LETTER_SOURCE, /view\.markdown\.length/);
});


test('the letter rides the existing render path and never writes the verdict surfaces', () => {
    // No listener, timer or poll of its own: render() already runs on every
    // phase change and status load.
    const renderBody = SOURCE.slice(SOURCE.indexOf('function render()'), SOURCE.indexOf('async function reconcileRestartStatus'));
    assert.match(renderBody, /renderLetter\(\);/); // Same render owner; attempt details may render before the letter.
    const letterCode = SOURCE.slice(SOURCE.indexOf('function releaseLetterBody()'), SOURCE.indexOf('function render()'));
    for (const forbidden of ['dot.dataset.tone', '#updates-summary', 'summary.textContent', 'primaryBtn']) {
        assert.ok(!letterCode.includes(forbidden), `letter code must not touch ${forbidden}`);
    }
    // The apply flow reads the exact preflight description through its own helpers, never the
    // panel's letter state: the legacy-path slice that tests/test_packaged_runtime_and_lifecycle.py
    // reads must not gain letter code (or the 'replace'/'stash' literals its own guard forbids).
    const applyFn = SOURCE.split('async function applyUpdate')[1].split('\n    }')[0];
    for (const forbidden of ['letter', 'Letter', "'replace'", "'stash'"]) {
        assert.ok(!applyFn.includes(forbidden), `applyUpdate must not contain ${forbidden}`);
    }
    // Every unread observation (a press's answer, a restart, a notice, a failed read, another surface's read taken) is
    // the last readable view with this window's receipt, never the phase-bound panel view a restart or a press under way empties.
    // They all pass through keepUnreadLetter, whose one call names that receipt and the shown view's own verdict.
    const kept = [...SOURCE.matchAll(/retainUnreadLetter\(([^;]+?)\);/gs)].map((call) => call[1].split(/,\s*/).slice(1));
    assert.deepEqual(kept, [['latestStatus', 'unrefreshedReceipt', 'updateVerdict(latestStatus || {})']]);
    assert.equal(SOURCE.match(/keepUnreadLetter\(/g).length, 6, 'its definition and the five unread observations');
});


test('a level check after apply writes the retained update, not an older description', () => {
    for (const channel of ['stable', 'qa', 'development']) {
        const recent = { base_sha: 'b'.repeat(40), target_sha: 'c'.repeat(40),
            update_channel: channel, target_ref: `managed/${channel}` };
        // The older text was saved on another line; with nothing on offer it reads on every channel.
        const old = letter().key;
        const status = { ...CURRENT, current_sha: recent.target_sha, running_sha: recent.target_sha,
            checked_target_sha: recent.target_sha, update_channel: channel, target_ref: recent.target_ref,
            letter: letter({ key: old, relation: 'applied', description_current: false,
                checked_key: { ...recent, base_sha: recent.target_sha }, material: { key: recent } }) };
        const view = updateLetterView(status);
        assert.deepEqual(view.action, { id: 'write', mode: 'write', key: recent, label: 'Write description', disabled: false });
        // The Earlier update keeps its own Rewrite beside Write for the update just applied.
        assert.deepEqual(view.rewrite, { mode: 'rewrite', key: old, label: 'Rewrite', disabled: false });
        assert.equal(view.label, 'Earlier update');
        assert.match(view.note, /covers an earlier update/);
        assert.equal(view.markdown, letter().text);
        const empty = updateLetterView({ ...status, letter: { ...status.letter, text: '', state: 'none' } });
        assert.equal(empty.state, 'empty');
        assert.deepEqual(empty.action.key, recent);
        assert.deepEqual([empty.label, empty.note], ["What's new", 'No description of this update yet.']);
        // Before restart the disk holds the target while the server still runs its base: the check that offered
        // the update kept its material, so Write names that range and no word says this version runs it.
        const waiting = { ...status, running_sha: recent.base_sha, letter: { ...status.letter, checked_key: recent } };
        assert.deepEqual(updateLetterView(waiting).action.key, recent);
        assert.equal(updateLetterView(waiting).label, 'Earlier update');
        const waitingEmpty = updateLetterView({ ...waiting, letter: { ...waiting.letter, text: '', state: 'none' } });
        assert.deepEqual([waitingEmpty.state, waitingEmpty.label, waitingEmpty.action.key], ['empty', "What's new", recent]);
        // Without that material the checked pair alone proves no incoming change: only the shown text's Rewrite.
        const unproven = { ...waiting, letter: { ...waiting.letter, material: null } };
        assert.deepEqual(updateLetterView(unproven).rewrite,
            { mode: 'rewrite', key: old, label: 'Rewrite', disabled: false });
        assert.equal(updateLetterView(unproven).action, null);
        assert.equal(updateLetterView({ ...unproven, letter: { ...unproven.letter, text: '', state: 'none' } }).state,
            'none');
        // A new pending offer always wins; another target's, channel's or ref's retained material never does.
        const pending = { ...status, available: true, latest_sha: 'd'.repeat(40),
            checked_target_sha: 'd'.repeat(40), letter: { ...status.letter,
                checked_key: { ...recent, base_sha: recent.target_sha, target_sha: 'd'.repeat(40) } } };
        assert.equal(updateLetterView(pending).writeKey.target_sha, 'd'.repeat(40));
        assert.equal(updateLetterView(pending).action.id, 'describe');
        for (const other of [{ update_channel: 'other' }, { target_ref: 'managed/elsewhere' }, { checked_target_sha: 'e'.repeat(40) }]) {
            const noOffer = updateLetterView({ ...status, ...other });
            assert.deepEqual([noOffer.markdown, noOffer.rewrite?.key, noOffer.action], [letter().text, old, null]);
        }
    }
});


test('a merged install never writes its bare checked pair; a text just saved for the material reads neutrally', () => {
    const merge = 'd'.repeat(40);
    for (const channel of ['stable', 'qa', 'development']) {
        const recent = { base_sha: 'b'.repeat(40), target_sha: 'c'.repeat(40),
            update_channel: channel, target_ref: `managed/${channel}` };
        const old = letter().key;
        // The install serves its own merge M with the official target inside it: checkout and server are both M,
        // and the check records the pair M..T, which names no incoming commit.
        const merged = { ...CURRENT, current_sha: merge, running_sha: merge, checked_target_sha: recent.target_sha,
            update_channel: channel, target_ref: recent.target_ref,
            letter: letter({ key: old, relation: 'applied', description_current: false,
                checked_key: { ...recent, base_sha: merge }, material: { key: recent } }) };
        const view = updateLetterView(merged);
        assert.deepEqual(view.action, { id: 'write', mode: 'write', key: recent, label: 'Write description', disabled: false });
        assert.equal(view.label, 'Earlier update', 'a technical checked pair keeps no current-version heading');
        assert.equal(view.note, `This description covers an earlier update (${'a'.repeat(8)} → ${'b'.repeat(8)}).`);
        // Without material nothing proves an incoming range, whether the checkout is still M or a local commit C
        // moved it past M: no new Write; the shown text keeps its own Rewrite and no text hides the section.
        for (const checkout of [merge, 'e'.repeat(40)]) {
            const level = { ...merged, current_sha: checkout, letter: { ...merged.letter, material: null } };
            assert.equal(updateLetterView(level).action, null);
            assert.deepEqual(updateLetterView(level).rewrite,
                { mode: 'rewrite', key: old, label: 'Rewrite', disabled: false });
            assert.equal(updateLetterView({ ...level, letter: { ...level.letter, text: '', state: 'none' } }).state,
                'none');
        }
        // The text just saved for that material keeps its predecessor's ancestry (relation other) until the next
        // check: a neutral heading, no earlier note, and Rewrite of its own range.
        const fresh = updateLetterView({ ...merged, letter: { ...merged.letter, key: recent, relation: 'other',
            text: 'What b..c brings.' } });
        assert.deepEqual([fresh.label, fresh.note], ["What's new", '']);
        assert.deepEqual(fresh.rewrite, { mode: 'rewrite', key: recent, label: 'Rewrite', disabled: false });
        assert.equal(fresh.action, null);
    }
});


test('the same target from another base: Write keeps the material, the old text reads as a different range', () => {
    // The text was written for A..C before the install moved to B; B..C was then retained and applied.
    const recent = { base_sha: 'b'.repeat(40), target_sha: 'c'.repeat(40), update_channel: 'stable',
        target_ref: 'managed/main' };
    const old = { ...recent, base_sha: 'a'.repeat(40) };
    const view = updateLetterView({ ...CURRENT, current_sha: recent.target_sha, running_sha: recent.target_sha,
        checked_target_sha: recent.target_sha, update_channel: 'stable', target_ref: 'managed/main',
        letter: letter({ key: old, relation: 'applied', description_current: false, material: { key: recent } }) });
    assert.deepEqual(view.action, { id: 'write', mode: 'write', key: recent, label: 'Write description', disabled: false });
    // Rewrite keeps the shown text's own recorded range, never the material's.
    assert.deepEqual(view.rewrite, { mode: 'rewrite', key: old, label: 'Rewrite', disabled: false });
    assert.deepEqual([view.markdown, view.covers], [letter().text, `${'a'.repeat(8)} → ${'c'.repeat(8)}`]);
    // A shared target makes the text neither earlier nor this version's own account: a neutral heading and note.
    assert.equal(view.label, 'Different range');
    assert.equal(view.note,
        `This description covers the same target from another starting version (${'a'.repeat(8)} → ${'c'.repeat(8)}).`);
});


test('a failed check is said in owner words from its structure, never from its words', () => {
    // A timeout, a full disk or a Git index fault is not proof that the channel is down: only a code says "set up".
    const cases = [
        [['fetch_error:git fetch origin exceeded 300s and was terminated'], 'did not finish'],
        [['fetch_error:fatal: unable to access https://github.com/: Could not resolve host'], 'did not finish'],
        [['fetch_error:error: could not write index-pack: No space left on device'], 'did not finish'],
        [['remote_config_error:could not set the official remote'], 'could not run: the update source is not set up in this checkout'],
        [['missing_remote:origin'], 'could not run: the update source is not set up in this checkout'],
        [['branch_error:bad ref'], 'did not finish'],
    ];
    for (const [warnings, words] of cases) assert.equal(checkFailureCause(checkFailureKind({ warnings })), words, warnings[0]);
    // A lost answer and one that could not be read prove neither that the check ran nor that it did not: the words name
    // that gap, never a start or a completion. The hint, the toast, the last successful check left standing and the raw
    // reason in Details are asserted where they are shown: update_read_order.test.js and test_update_description_browser.py.
    assert.equal(checkFailureCause(checkFailureKind(null, Object.assign(new Error('x'), { unreadable: true }))),
        'got an answer that could not be read; whether it ran is unknown');
    assert.equal(checkFailureCause(checkFailureKind(null, new TypeError('Failed to fetch'))),
        'got no answer from Ouroboros; whether it ran is unknown');
    // An error ANSWER from Ouroboros (an HTTP error with no readable check result) proves neither that the check ran
    // nor that it did not: it is its own kind and names that gap, never a completion.
    assert.equal(checkFailureCause(checkFailureKind(null, Object.assign(new Error('HTTP 502'), { status: 502 }))),
        'got an error answer from Ouroboros; whether it ran is unknown');
    assert.equal(checkFailureKind(null, Object.assign(new Error('HTTP 500'), { status: 500 })), 'answered');
    // The cause is never read back from words.
    assert.equal(checkFailureKind({ warnings: ['fetch_error:remote_config_error missing_remote'] }), 'unfinished');
});
