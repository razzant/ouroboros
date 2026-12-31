import assert from 'node:assert/strict';
import test from 'node:test';
import { preflightDescription, preflightEvidenceRows, updateOverReview } from '../modules/update_letter_view.js';
import { afterUpdateRows, applyTitle, updateTarget } from '../modules/update_status.js';
import { factValueHtml, initUpdates } from '../modules/updates.js';
import { setup } from './dashboard_dom_fixture.js';

const plan = { base_sha: 'aaaa', target_sha: 'bbbb' };
const letter = { key: plan, text: '## Exact range\n\n- one change', description_current: true, state: 'ready', relation: 'pending' };

test('the confirmation reads only prose saved for both exact preflight pins', () => {
    assert.equal(preflightDescription({ merge_plan: plan, letter }), letter.text);
    for (const other of [{ ...plan, base_sha: 'cccc' }, { ...plan, target_sha: 'cccc' }, {}]) {
        assert.equal(preflightDescription({ merge_plan: other, letter }), '');
    }
    assert.equal(preflightDescription({ merge_plan: plan, letter: { ...letter, description_current: false } }), '');
    assert.equal(preflightDescription({ letter: { ...letter, key: {} } }), '');
});

const rowsText = (rows) => rows.map((row) => `${row.label}: ${row.value}`).join('\n');

test('confirmation details name failed, absent and green evidence without converting declarations to proof', () => {
    const receipt = { checks: [{ name: 'full_battery', status: 'failed', source: 'author_declared', detail: 'two FAILs accepted' }],
        review: { observed: 'FAIL', declared: 'AUTHOR ACCEPTED' } };
    const qualification = { ...plan, commits: [{ sha: 'bbbb', subject: '#123', receipt }, { sha: 'missing', subject: '#122' }],
        github: { status: 'observed', runs: [{ sha: 'bbbb', conclusion: 'failure', url: 'https://github.com/run/1' }] } };
    const rows = preflightEvidenceRows({ merge_plan: plan, letter, qualification });
    assert.ok(rows.every((row) => typeof row.label === 'string' && typeof row.value === 'string'));
    const text = rowsText(rows);
    for (const part of ['bbbb: #123', 'failed (author_declared)', 'two FAILs accepted', 'missing: #122\nNo qualification receipt',
        'post-merge: failure', 'Review observed FAIL, author declared AUTHOR ACCEPTED']) {
        assert.ok(text.includes(part), part);
    }
    assert.doesNotMatch(text, /Exact range/, 'the description never repeats inside the evidence');
    // This install's own commits the range brings back over a review outcome lead the rows; the host's one line counts
    // them and the merges whose receipt observed a FAIL or no verdict. A commit that is both counts once.
    assert.match(text, /Made on this computer: Not read for this range/, 'its rows were not read: unknown, never none');
    assert.match(text, /Review receipts: 1 of the 2 commits listed here carry one\. Without a receipt the review is unknown\./);
    assert.equal(updateOverReview(qualification).line, 'Went in over a review FAIL or no verdict: 1 merge.');
    const outcome = 'review FAIL: critical findings; author continued: accepted — "Read it."';
    qualification.landed_over_review = [{ sha: 'cccc1111dddd', subject: 'own change', reason: 'critical_findings', outcome },
        { sha: 'bbbb', subject: '#123', reason: 'review_quorum', outcome: 'no review verdict: review quorum' }];
    const own = preflightEvidenceRows({ merge_plan: plan, letter, qualification });
    assert.deepEqual(own[0], { label: 'Commits', value: 'aaaa → bbbb', authored: true }, 'the exact range leads its Details');
    // The review history follows once, counted; then this install's own commits by name.
    assert.deepEqual(own[1], { label: 'Review history',
        value: 'Went in over a review FAIL or no verdict: 2 commits Ouroboros made on this computer.' });
    assert.deepEqual(own[2], { label: 'cccc1111', value: `own change\nOuroboros made it on this computer; ${outcome}`, commit: true });
    assert.equal(own[3].value, '#123\nOuroboros made it on this computer; no review verdict: review quorum.');
    assert.equal(rowsText(own).match(/Went in over a review FAIL/g).length, 1, 'counted once');
    assert.doesNotMatch(rowsText(own), /Not read for this range/);
    const over = updateOverReview(qualification);
    assert.equal(over.line, 'Went in over a review FAIL or no verdict: 2 commits Ouroboros made on this computer.');
    assert.deepEqual(over.made, [{ label: 'cccc1111', value: `own change\nOuroboros made it on this computer; ${outcome}`, commit: true },
        { label: 'bbbb', value: '#123\nOuroboros made it on this computer; no review verdict: review quorum.', commit: true }]);
    assert.deepEqual(over.merges, [], 'a commit that is both counts once, as a commit');
    const at = (sha, review) => ({ sha, subject: sha, receipt: { checks: [], review } });
    assert.equal(updateOverReview({ ...plan, landed_over_review: [], commits: [
        at('m1', { observed: 'FAIL', declared: 'PASS' }), at('m2', { observed: 'QUORUM_FAILED' }), at('m3', { observed: 'unknown' }),
        at('earlier', { observed: 'PASS', relation: 'changes_after_review' }), at('sparse', {}), at('future', { observed: 'LATER' }),
        { sha: 'bare', subject: 'no receipt' }] }).line, 'Went in over a review FAIL or no verdict: 3 merges.');
    assert.deepEqual(updateOverReview({ ...plan, commits: [at('m1', { observed: 'FAIL' }), at('m3', { observed: 'unknown' })] }).merges,
        [{ label: 'm1', value: 'm1\nMerged over a review FAIL.', commit: true }, { label: 'm3', value: 'm3\nMerged with no review verdict recorded.', commit: true }]);
    // A range checked before every first-parent receipt was read: the commits behind its body bound are counted as
    // not read, beside what is named and also when nothing is, in the line and in Details alike.
    const unread = (sha) => ({ sha, subject: sha, receipt: null, body_read: false });
    const short = updateOverReview({ ...plan, landed_over_review: [], commits: [at('m1', { observed: 'FAIL' }), unread('o1'), unread('o2'),
        { sha: 'bare', subject: 'read, no receipt', receipt: null, body_read: true }] });
    assert.equal(short.line, 'Went in over a review FAIL or no verdict: 1 merge.');
    assert.deepEqual(short.notes, ['The review receipts of 2 older commits were not read.']);
    const none = updateOverReview({ ...plan, landed_over_review: [], commits: [unread('o1')] });
    assert.deepEqual([none.line, none.notes], ['', ['The review receipts of 1 older commit were not read.']]);
    // The confirmation says that once, in its receipts row, never again beside the count.
    const shortRows = rowsText(preflightEvidenceRows({ merge_plan: plan, letter, qualification: { ...plan, landed_over_review: [],
        commits: [at('m1', { observed: 'FAIL' }), unread('o1'), unread('o2')] } }));
    assert.match(shortRows, /Review history: Went in over a review FAIL or no verdict: 1 merge\.\n/);
    assert.match(shortRows, /Review receipts: 1 of the 3 commits listed here carry one; 2 commit bodies were not read\./);
    assert.doesNotMatch(shortRows, /older commits? were not read/);
    qualification.landed_over_review = [];
    qualification.commits = [{ sha: 'bbbb', subject: 'green', receipt: { checks: [{ name: 'full_battery', status: 'passed', source: 'author_declared' }], review: { observed: 'PASS', declared: 'PASS' } } }];
    qualification.github.runs[0].conclusion = 'success';
    const green = rowsText(preflightEvidenceRows({ merge_plan: plan, letter, qualification }));
    assert.match(green, /full_battery passed/);
    assert.doesNotMatch(green, /failed|failure|No qualification receipt|FAIL|Review receipts|this computer/);
    assert.deepEqual(updateOverReview(qualification), { line: '', made: [], merges: [], notes: [] }, 'nothing named is no line, never "clean"');
    assert.doesNotMatch(green, /Review history/);
    assert.doesNotMatch(green, /also covers/);
    qualification.github.runs[0].covered_shas = ['earlier-merge'];
    assert.match(rowsText(preflightEvidenceRows({ merge_plan: plan, letter, qualification })), /This run also covers: earlier-/);
    // Facts of another range are unknown for this one, never borrowed; its commits still lead the Details.
    assert.deepEqual(preflightEvidenceRows({ merge_plan: { ...plan, target_sha: 'cccc' }, letter, qualification }),
        [{ label: 'Commits', value: 'aaaa → cccc', authored: true }, { label: 'Checks', value: 'Qualification for this range is unknown.' }]);
});

test('an update is named by its versions, else by its count of changes, never by its commits', () => {
    // The Apply dialog's title and the Updates headline (DESIGN principle 7): hashes are the record's, in Details.
    assert.equal(updateTarget({ current_version: '7.12.0', latest_version: '7.13.0', current_sha: 'aaaa', latest_sha: 'bbbb' }),
        '7.12.0 → 7.13.0');
    assert.equal(updateTarget({ current_version: '7.12.0', latest_version: '7.12.0', behind: 3 }), '3 new changes');
    assert.equal(updateTarget({ current_version: '7.12.0', latest_version: '7.12.0', behind: 1 }), '1 new change');
    assert.equal(updateTarget({}), 'unknown');
    const source = (url) => import('node:fs').then((fs) => fs.readFileSync(new URL(url, import.meta.url), 'utf8'));
    return source('../modules/updates.js').then((text) => {
        assert.match(text, /title: applyTitle\(shownStatus, plan\)/, 'the dialog names the pinned range');
        assert.doesNotMatch(text, /title: `Update \$\{String\(plan\.base_sha\)/, 'no commit pair in the title');
    });
});

test('a rerun and its earlier red name and address different exact attempts', () => {
    const url = 'https://github.com/owner/repo/actions/runs/77';
    const run = { sha: 'bbbb', status: 'completed', run_id: 77, url };
    const qualification = { ...plan, github: { status: 'observed', runs: [
        { ...run, attempt: 2, conclusion: 'success' },
        { ...run, attempt: 1, conclusion: 'failure', retained: true, url: `${url}/attempts/2`, covered_shas: ['earlier-merge'] },
        { ...run, attempt: 3, conclusion: 'cancelled', url: 'https://example.org/owner/repo/actions/runs/77' },
        { ...run, attempt: 4, conclusion: 'failure', url: 'https://github.com/owner/repo/actions/runs/78' },
    ] } };
    const rows = preflightEvidenceRows({ merge_plan: plan, letter, qualification });
    assert.deepEqual(rows.filter(row => row.label.startsWith('bbbb post-merge')), [
        { label: 'bbbb post-merge · run ID 77, attempt 2', value: `success ${url}/attempts/2` },
        { label: 'bbbb post-merge · run ID 77, attempt 1', value: `failure (previously observed) ${url}/attempts/1\nThis run also covers: earlier-.` },
        { label: 'bbbb post-merge · run ID 77, attempt 3', value: 'cancelled' },
        { label: 'bbbb post-merge · run ID 77, attempt 4', value: 'failure' },
    ].map((row) => ({ ...row, commit: true })));
});

test('an attempt a newer one followed, never read as settled, keeps its exact link and says its outcome is unknown', () => {
    const url = 'https://github.com/owner/repo/actions/runs/77';
    const run = { sha: 'bbbb', run_id: 77, url, status: 'in_progress', conclusion: null };
    const qualification = { ...plan, github: { status: 'partial', runs: [{ ...run, attempt: 1, retained: true }, { ...run, attempt: 2 }] } };
    assert.deepEqual(preflightEvidenceRows({ merge_plan: plan, letter, qualification }).filter(row => row.label.startsWith('bbbb post-merge')), [
        { label: 'bbbb post-merge · run ID 77, attempt 1', value: `final outcome unknown, last seen in_progress (previously observed) ${url}/attempts/1` },
        { label: 'bbbb post-merge · run ID 77, attempt 2', value: `in_progress ${url}/attempts/2` },
    ].map((row) => ({ ...row, commit: true })));
});

test('each commit keeps its own verdict, record state and request-time relation; a legacy receipt invents neither', () => {
    const at = (sha, review) => ({ sha, subject: sha, receipt: { checks: [], review } });
    const qualification = { ...plan, github: { status: 'observed', runs: [] }, commits: [
        at('pass-different', { observed: 'PASS', state: 'settled', relation: 'changes_after_review', declared: 'PASS' }),
        at('fail-same', { observed: 'FAIL', state: 'settled', relation: 'covers_head', declared: 'PASS' }),
        at('legacy', { observed: 'PASS', declared: 'PASS' }),
        at('future', { observed: 'PASS', state: 'pending', relation: 'covers_head', declared: 'unknown', landing: 'same' }),
    ] };
    const value = Object.fromEntries(preflightEvidenceRows({ merge_plan: plan, letter, qualification })
        .map((row) => [row.label, row.value]));
    assert.ok(value['pass-dif'].endsWith(
        'Review observed PASS, author declared PASS; record settled, subject relation at the merge request changes_after_review.'));
    assert.ok(value['fail-sam'].endsWith(
        'Review observed FAIL, author declared PASS; record settled, subject relation at the merge request covers_head.'));
    assert.ok(value.legacy.endsWith(
        'Review observed PASS, author declared PASS; record state and subject relation at the merge request not recorded.'));
    assert.doesNotMatch(value.legacy, /settled|covers_head/);
    assert.ok(value.future.endsWith('record pending, subject relation at the merge request covers_head; landing same.'));
});

const sides = (rows) => {
    const at = rows.findIndex((row, index) => index > 0 && row.head);
    return [rows.slice(0, at), rows.slice(at)];
};
const values = (rows) => Object.fromEntries(rows.filter((row) => !row.head).map((row) => [row.label, row.value]));

test('after-update rows keep peak RSS, lifetime CPU, interval share and dispatch apart, each in full', () => {
    assert.deepEqual(afterUpdateRows(null), []);
    const source = 'c0ffee'.repeat(6) + 'abcd';
    const after = { source_sha: source, observed_at: '2026-10-21T09:12:05.123456+00:00', scope: 'server_process',
        rss_bytes: 734003200, rss_measure: 'peak', cpu_seconds: 412.5, cpu_percent: 12.3456, cpu_interval_seconds: 600,
        duty_overruns: { reconcile: 2 }, direct_message_first_dispatch: { task_id: 'turn-task', attempt_id: 'turn_1a2b3c4d5e6f',
            dispatch: 'observed_send', dispatched_at: '2026-10-21T09:10:00.5+00:00', seconds: 4.567, owner_wait_sec: 47.25 } };
    const [before, rows] = sides(afterUpdateRows({ operation_id: 'op', before: null, after }));
    assert.deepEqual(before, [{ head: 'Before the update' }, { label: 'Sample', value: 'unobserved' }]);
    assert.equal(rows[0].head, 'After the update (recorded sample, server process)');
    assert.deepEqual(rows.slice(1).map((row) => row.label), ['Source', 'Observed', 'RSS peak', 'CPU time, process lifetime',
        'CPU share, sample interval', 'Duty overruns', 'Direct message to first model call']);
    // Sizes and durations read as the other Dashboard tabs write them; the duties in words, each with its count.
    assert.deepEqual(values(rows), {
        Source: source, Observed: rows[2].value, 'RSS peak': '734 MB', 'CPU time, process lifetime': '7 min',
        'CPU share, sample interval': '12.3 % over 10 min', 'Duty overruns': 'reconcile ×2',
        'Direct message to first model call': '47 s from acceptance · handler 4.6 s · task turn-task',
    });
    assert.equal(values(afterUpdateRows({ after: { ...after, cpu_seconds: 17690.78, rss_bytes: 2363.23 * 1048576,
        duty_overruns: { 'custody-maintenance': 1, owner_pause_settlement: 1 } } }).slice(3))['CPU time, process lifetime'], '4 h 55 min');
    assert.equal(values(afterUpdateRows({ after: { ...after, duty_overruns: { 'custody-maintenance': 1, owner_pause_settlement: 1 } } })
        .slice(3))['Duty overruns'], 'custody maintenance ×1, owner pause settlement ×1');
    // The local minute to read; the exact recorded stamp is the raw record's alone.
    assert.match(rows[2].value, /UTC[+-]\d/);
    assert.ok(!JSON.stringify(rows).includes(after.observed_at));
    const text = JSON.stringify(rows);
    assert.doesNotMatch(text, /better|worse|regress|improv|healthy|median|average|latency|response time|current/i);
});

test('a zero is a measurement and a missing one stays unobserved; a current RSS drops the peak word', () => {
    const zero = { source_sha: 'a'.repeat(40), observed_at: '', rss_bytes: 0, rss_measure: 'current', cpu_seconds: 0,
        cpu_percent: 0, cpu_interval_seconds: 0, duty_overruns: {}, direct_message_first_dispatch: { task_id: '', seconds: 0 } };
    const missing = { source_sha: '', rss_bytes: null, rss_measure: 'unobserved', cpu_seconds: null, cpu_percent: null,
        cpu_interval_seconds: null, duty_overruns: null, direct_message_first_dispatch: null };
    const [before, after] = sides(afterUpdateRows({ before: zero, after: missing }));
    // A zero is a measurement and says so; a value the sample did not record leaves its row (the raw record keeps the
    // null), never a zero in its place.
    assert.deepEqual(values(before), {
        Source: 'a'.repeat(40), Observed: 'unknown time', RSS: '0 bytes', 'CPU time, process lifetime': '0.0 s',
        'CPU share, sample interval': '0.0 % over 0.0 s', 'Duty overruns': 'none',
        'Direct message to first model call': 'handler 0.0 s',
    });
    assert.deepEqual(values(after), { Source: 'unknown source', Observed: 'unknown time' });
    assert.doesNotMatch(JSON.stringify(after), /unobserved|\b0\b/);
    // A side with no sample at all still says so once.
    assert.deepEqual(sides(afterUpdateRows({ before: null, after: zero }))[0],
        [{ head: 'Before the update' }, { label: 'Sample', value: 'unobserved' }]);
    // One measured half of the share still says which half is missing.
    const half = sides(afterUpdateRows({ before: { ...missing, cpu_percent: 5 }, after: null }))[0];
    assert.equal(values(half)['CPU share, sample interval'], '5.0 % over unobserved');
});

test('the first model call names each wait it has; an older sample holds only the handler\'s', () => {
    const words = (direct) => values(sides(afterUpdateRows({ before: null, after: { direct_message_first_dispatch: direct } }))[1])[
        'Direct message to first model call'];
    const recorded = { task_id: '4e15961e', attempt_id: 'turn_602bcfa57861', dispatch: 'observed_send',
        dispatched_at: '2026-10-21T09:10:12.7+00:00', seconds: 2.04 };
    // From the message's acceptance, a boot wait included, beside the handler's own wait; never an answer's time.
    assert.equal(words({ ...recorded, owner_wait_sec: 47.3 }), '47 s from acceptance · handler 2.0 s · task 4e15961e');
    assert.equal(words({ ...recorded, owner_wait_sec: null, resumed: 'owner_wait' }),
        'resumed turn, wait from acceptance not measured · handler 2.0 s · task 4e15961e');
    assert.equal(words({ ...recorded, owner_wait_sec: null }), 'wait from acceptance unknown · handler 2.0 s · task 4e15961e');
    assert.equal(words({ ...recorded, owner_wait_sec: 2.03 }), 'wait from acceptance unknown · handler 2.0 s · task 4e15961e',
        'an inverted interval stays unknown even when the displayed seconds coincide');
    assert.equal(words({ ...recorded, owner_wait_sec: 5.5, dispatch: 'unobserved_call_start' }),
        "5.5 s from acceptance · handler 2.0 s · send not observed, timed to the call's start · task 4e15961e");
    assert.equal(words({ ...recorded, owner_wait_sec: 47.3, dispatch: 'engine_dispatch_observed' }),
        '47 s from acceptance · handler 2.0 s · to observed engine dispatch start · task 4e15961e');
    assert.equal(words({ ...recorded, dispatch: 'response_only', seconds: null, owner_wait_sec: null }),
        'Response confirmed, send time unknown · task 4e15961e');
    // A sample written before the server recorded receipts: its seconds were the handler's, never from acceptance.
    assert.equal(words({ task_id: 'c41f9e02', attempt_id: 'turn_5a1d2c3b4e5f', accepted_at: 90411.25, dispatched_at: 90413.75,
        seconds: 2.5 }), 'handler 2.5 s · task c41f9e02');
    // Without the handler's seconds the side observed no first call: no row, and no zero in its place.
    assert.equal(words(null), undefined);
    assert.equal(words({ ...recorded, seconds: null, owner_wait_sec: 3 }), undefined);
});

test('a long code in a fact offers one break at its middle; words and short codes read as they are', () => {
    // A full SHA in a narrow column broke before its last character ("…d7e65a" over a lone "c"): its one break is at
    // its middle, so it reads as two even halves, and copying it still copies it whole.
    const sha = 'c846227a389ed7ec0dc395d6cf02e1a55d7e65ac';
    assert.equal(factValueHtml(sha), 'c846227a389ed7ec0dc3<wbr>95d6cf02e1a55d7e65ac');
    assert.equal(factValueHtml(`source ${sha}`), 'source c846227a389ed7ec0dc3<wbr>95d6cf02e1a55d7e65ac');
    // Words break between themselves (the sheet balances their lines); a short code never needs a break.
    const duties = 'custody maintenance ×13, reconcile maintenance ×1';
    assert.equal(factValueHtml(duties), duties);
    assert.equal(factValueHtml('c846227a389e'), 'c846227a389e');
    // Each half is escaped as the whole value was.
    assert.equal(factValueHtml('<b>&'), '&lt;b&gt;&amp;');
    assert.equal(factValueHtml('&'.repeat(30)), `${'&amp;'.repeat(15)}<wbr>${'&amp;'.repeat(15)}`);
});

test('the Updates renderer puts a midpoint break in the served SHA and leaves ordinary facts whole', async (t) => {
    const { mount, window, ws, routes } = setup(t);
    const sha = 'c846227a389ed7ec0dc395d6cf02e1a55d7e65ac';
    const reply = (data) => ({ ok: true, json: async () => data });
    routes.set('/api/settings', reply({ OUROBOROS_UPDATE_CHANNEL: 'stable' }));
    routes.set('/api/update/status', reply({ managed: true, check_ok: true, available: false,
        running_sha: sha, current_sha: sha, checked_target_sha: sha,
        update_progress: { operation_id: 'sampled', result: 'failed', active: false },
        after_update: { operation_id: 'sampled', after: { source_sha: sha, rss_bytes: 0, rss_measure: 'current' } } }));
    routes.set('/api/git/commits', reply({ commits: [] }));
    initUpdates({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'updates' } });
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }));
    for (let i = 0; i < 8; i++) await new Promise(resolve => setImmediate(resolve));
    const facts = mount.querySelector('#updates-attempt-facts');
    const values = facts.querySelectorAll('dd');
    const source = values.find(value => value.textContent === sha);
    assert.ok(source, 'the actual status read reached the rendered facts');
    assert.deepEqual(source.children.map(node => node.tagName), ['wbr']);
    assert.ok(values.some(value => value.textContent !== sha && !value.children.length), 'ordinary facts need no break');
});

test('the Apply dialog names versions only for the very range preflight pinned (RV4 5)', () => {
    const status = { current_version: '1.0', latest_version: '1.1', running_sha: 'a'.repeat(40), latest_sha: 'b'.repeat(40) };
    assert.equal(applyTitle(status, { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) }), 'Update: 1.0 → 1.1');
    assert.equal(applyTitle(status, { base_sha: 'a'.repeat(40), target_sha: 'c'.repeat(40) }), 'Update',
        'a newer release pinned since the cached read: no cached version names the dialog');
    assert.equal(applyTitle({}, {}), 'Update');
    // RVD4 5: an unreadable version of the pinned range never puts "unknown" in the title.
    const pinned = { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) };
    assert.equal(applyTitle({ ...status, latest_version: '' }, pinned), 'Update');
    assert.equal(applyTitle({ ...status, current_version: '' }, pinned), 'Update');
    assert.equal(applyTitle({ ...status, latest_version: '1.0', behind: 2 }, pinned), 'Update: 2 new changes');
});
