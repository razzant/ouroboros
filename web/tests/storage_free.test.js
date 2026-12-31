import assert from 'node:assert/strict';
import test from 'node:test';
import { CAUSES, EMPTY_LIST, KEPT_REASONS, MANUAL_ROWS, OUTDATES_PLAN, acceptPage, confirmCopy, doneSentences, doorOffered, freeSum, goLabel, manualConfirmCopy, manualFacts, manualKnown, manualOf, namesPending, notStarted, resultSentences, savedGroups, sumComplete, trayHtml, trayState } from '../modules/storage_free.js';
import { whenLabel } from '../modules/storage_format.js';
import { holdsPhrase } from '../modules/storage_removers.js';

import { renderConfirmDialogDetails } from '../modules/confirm_dialog.js';
import { overlayPage } from './helpers/overlay_page.js';

// Text is escaped through document.createElement, as a browser's innerHTML does.
globalThis.document = globalThis.document || {
    createElement: () => ({
        set textContent(value) {
            this.innerHTML = String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        },
    }),
};

const GB = 1e9;
// Local wall clocks (an ISO text without a zone is local time): the day and clock said are these in every time zone.
const local = (wall) => new Date(wall).toISOString();
const NOW = new Date('2026-10-17T18:00:00');
const volume = { free_bytes: 148 * GB, total_bytes: 4000 * GB, observed_at: local('2026-10-17T15:40:00') };
const group = (id, overrides = {}) => ({
    id, count: 1629, inside_wait: 1620, in_use: 11, unreadable: 0, bytes: 6.84 * GB, bytes_complete: true,
    items: [{ id: 'direct:cde295b6', name: 'Run the QA wave on branch…', bytes: 1.966 * GB }], ...overrides,
});
const entry = (id, overrides = {}) => ({
    id, group: 'work_folders', kind: 'work_folder', name: `Task ${id}`, path: `/data/state/headless_tasks/${id}`, task_id: id, bytes: 1 * GB, bytes_complete: true,
    eligible_after: local('2026-11-03T08:00:00'), reason: null, outcome: null, ...overrides,
});
const rows = () => [entry('a'), entry('b', { kind: 'working_copy', bytes: 2 * GB }), entry('c', { kind: 'environment', bytes: 0.5 * GB, eligible_after: null })];
const pool = (overrides = {}) => ({ count: 3, bytes: 3.5 * GB, bytes_complete: true, kinds: { work_folder: 1, working_copy: 1, environment: 1 },
    excluded: [{ reason: 'capture_unproven', count: 2 }, { reason: 'in_use', count: 1 }], ...overrides });
const free = (state, overrides = {}) => ({
    state, plan: 'a1b2', started_at: '2026-10-17T16:10:03Z', finished_at: null, done: 0, total: 0, groups: [], pool: pool(), run: null, error: null,
    ...overrides,
});
const both = () => [group('work_folders'), group('working_copies', { count: 284, inside_wait: 0, in_use: 3, bytes: 2.1 * GB,
    items: [{ id: 'plain:t9', name: 'Port the header', bytes: 2.6 * GB }] })];
const saved = () => [group('review_evidence', { count: 40, inside_wait: 0, in_use: 2, bytes: 43 * GB }),
    group('result_pins', { count: 3, inside_wait: 0, in_use: 0, bytes: 2e5, items: [] })];
const run = (overrides = {}) => ({
    groups: [], selected: 1601, done: 1601, removed: 1584, removed_bytes: 8.2 * GB, deleting: 3,
    deleting_bytes: 0.3 * GB, stuck: 0, failed: 0, not_started: 0, kept: [{ reason: 'results_pending', count: 11 }, { reason: 'in_use', count: 3 }],
    free_before: 140 * GB, free_after: 148 * GB, stopped: false, error: null, outcomes_ready: true, ...overrides,
});
/** A flow whose pool was read whole: every id chosen unless named. */
const read = (items = rows(), { chosen = items.map((item) => item.id), ...rest } = {}) => ({
    pool: { ...EMPTY_LIST(), items, total: items.length, complete: true, next: null, want: Infinity }, chosen: new Set(chosen), checked: new Set(), dismissed: false, ...rest,
});
const AVOIDED = /At least|Excluded|System data|Junk|Clean\b|Prune|%|[Pp]ackage/;

test('at rest the flow is empty and the door stands alone; every phase up to Done holds the door back', () => {
    assert.equal(trayHtml(free('idle', { plan: null, pool: null }), read()), '<p class="storage-tray-text">See what finished work can be removed.</p>',
        'before a check a sentence, never a figure (U070)');
    assert.equal(trayState(free('idle')), 'rest');
    assert.deepEqual(['rest', 'empty', 'listing', 'ready', 'running', 'done', 'failed'].filter(doorOffered), ['rest', 'empty']);
    const listing = trayHtml(free('listing', { pool: null, revision: 0 }), read());
    assert.match(listing, /Checking for files to remove\. Nothing is removed\./);
    assert.match(listing, /data-free-stop[^>]*>Stop</);
    assert.doesNotMatch(listing, /type="checkbox"|data-free-go|data-free-measure/, 'no list of technical groups while it lists');
    assert.doesNotMatch(listing, /·|bytes|so far/, 'a listing without a known count invents no progress figures');
});

test('the current listing shows a real stage; only its own Stop holds the progress line', () => {
    const current = { stage: 'working_copies', operation: 'current', plan: null, pool: null, done: 4, total: 24 };
    const old = { operation: 'earlier', phase: 'listing', state: 'requested' };
    assert.match(trayHtml(free('listing', { ...current, stop: old }), read()), /Checking worktrees · 4 of 24/);
    const pending = trayHtml(free('listing', { ...current, stop: { ...old, operation: 'current' } }), read());
    assert.match(pending, /Stopping the check[\s\S]*data-free-stop[^>]+aria-disabled="true"/);
    assert.doesNotMatch(pending, /data-free-go|Check stopped/);
    const unresolved = free('idle', { ...current, operation: null, stop: { ...old, operation: 'current', state: 'exit_unconfirmed' } });
    const warning = /<p [^>]*data-tone="warn"[^>]*>The check may still be running after Stop\. Check again before removing anything\.<\/p>/;
    assert.match(trayHtml(unresolved, read()), warning);
    assert.doesNotMatch(trayHtml(unresolved, read()), /Stopping the check|Check stopped/);
    const stopped = trayHtml({ ...unresolved, stop: { ...unresolved.stop, state: 'stopped' } }, read());
    assert.match(stopped, /Check stopped/);
    assert.doesNotMatch(stopped, /data-tone="warn"|The check may still be running/);
});

test('ready names the exact composition and its observed size, one Remove last, the details folded', () => {
    const ready = trayHtml(free('ready', { groups: [...both(), ...saved()] }), read(), 7, { now: NOW });
    assert.match(ready, /Can be removed[\s\S]*3\.5 GB[\s\S]*Selected[\s\S]*3 of 3 items/);
    assert.match(ready, /Results, messages and model history of these tasks are already saved/);
    assert.match(ready, /free space can grow by less\./);
    assert.match(ready, /Each item is removed whole, with whatever was installed in it\./);
    assert.match(ready, /<summary[^>]*><span class="ui-caret" aria-hidden="true"><\/span>Review the 3 items<\/summary>/);
    assert.match(ready, /<summary[^>]*><span class="ui-caret" aria-hidden="true"><\/span>Kept ·[^<]+<\/summary>/);
    assert.match(ready, /data-free-cancel[^>]*>Cancel<[\s\S]*btn-primary[^>]*data-free-go[^>]*>Remove 3 selected items</);
    assert.equal((ready.match(/btn-danger/g) || []).length, 0, 'the ordinary action is no danger capsule');
    assert.ok(ready.lastIndexOf('data-free-go') > ready.lastIndexOf('data-free-cancel'));
    assert.doesNotMatch(ready, AVOIDED);
    const noEnvironment = trayHtml(free('ready', { pool: pool({ count: 2, bytes: 3 * GB, kinds: { work_folder: 1, working_copy: 1 } }) }), read(rows().slice(0, 2)));
    assert.doesNotMatch(noEnvironment, /temporary environment/, 'the sentence only when one is chosen');
});

test('the review never claims or sends a whole list it has not read: reading, failing and an incomplete pool', () => {
    const reading = trayHtml(free('ready'), { pool: { ...EMPTY_LIST(), items: rows().slice(0, 1), total: 3, loading: true, want: Infinity }, chosen: new Set(), checked: new Set() });
    assert.match(reading, /Can be removed[\s\S]*3\.5 GB[\s\S]*3 items/, 'the pool’s own facts are shown while its ids are read');
    assert.match(reading, /Reading the list · 1 of 3/);
    assert.match(reading, /data-free-go[^>]*aria-disabled="true"[^>]*>Reading the list…</);
    assert.doesNotMatch(reading, /Remove 3 selected items|Review the 3/);
    const failed = trayHtml(free('ready'), { pool: { ...EMPTY_LIST(), items: rows().slice(0, 1), total: 3, error: 'read', want: Infinity }, chosen: new Set(), checked: new Set() });
    assert.match(failed, /data-tone="warn"[^>]*>The whole list could not be read, so nothing can be removed from here yet\./);
    assert.match(failed, /data-free-retry-pool[^>]*>Try again</);
    assert.doesNotMatch(failed, /data-free-go/);
    const outdated = trayHtml(free('ready'), read(rows(), { outdated: 'refused' }));
    assert.match(outdated, /The list changed; check again\. Nothing was removed\./);
    const readRefused = trayHtml(free('ready'), read(rows(), { outdated: 'read', postUnknown: 'Remove' }));
    assert.match(readRefused, /The list changed; check again\./);
    assert.doesNotMatch(readRefused, /Nothing was removed/, 'only the server\'s refusal of a send says nothing was removed');
    assert.match(outdated, /data-free-preview[^>]*>Check again</);
    assert.doesNotMatch(outdated, /data-free-go/);
    const lost = trayHtml(free('ready'), read(rows(), { postUnknown: true, confirming: true }));
    assert.match(lost, /The answer to Remove was lost\. Reading what the server says now; nothing is sent again\./);
    assert.match(lost, /data-free-go[^>]*aria-disabled="true"/);
    const noPool = trayHtml(free('ready', { pool: null, groups: both() }), read([]));
    assert.match(noPool, /The ordinary list is not available/);
    assert.doesNotMatch(noPool, /data-free-go|Free 8\.9/, 'groups never stand in for the pool');
    assert.deepEqual([trayState(free('ready', { pool: null, groups: [group('work_folders', { count: 0 })] })), trayState(free('ready', { pool: null, groups: both() }))], ['empty', 'ready']);
});

test('Review the carries every row’s real facts, the counts follow the choice, and a long list says what is not shown', () => {
    const ready = trayHtml(free('ready'), read(rows(), { chosen: ['b'] }), 7, { now: NOW });
    assert.match(ready, /1 of 3 chosen/);
    assert.match(ready, /Choose all 3[\s\S]*Choose none/);
    assert.equal((ready.match(/type="checkbox"/g) || []).length, 3);
    assert.equal((ready.match(/ checked/g) || []).length, 1);
    assert.match(ready, /Selected[\s\S]*2\.0 GB[\s\S]*1 of 3 items/);
    assert.match(ready, /1 of 3 items/);
    assert.match(ready, />Remove 1 selected item</);
    assert.match(ready, /Task a[\s\S]*1\.0 GB[\s\S]*Work folder · the app may clear this by itself from 3 Nov at 08:00[\s\S]*\/data\/state\/headless_tasks\/a/);
    assert.match(ready, /Task c[\s\S]*Temporary environment · the app does not clear this by itself/);
    const none = trayHtml(free('ready'), read(rows(), { chosen: [] }));
    assert.match(none, /Selected[\s\S]*Nothing/);
    assert.match(none, /Nothing selected/);
    assert.doesNotMatch(none, /data-free-go/);
    const many = Array.from({ length: 250 }, (_, index) => entry(`i${index}`));
    const long = trayHtml(free('ready', { pool: pool({ count: 250, kinds: { work_folder: 250 } }) }), read(many));
    assert.equal((long.match(/type="checkbox"/g) || []).length, 100);
    assert.match(long, /250 of 250 chosen/);
    assert.match(long, /Showing 100 of 250\. The 150 not shown keep their choice: 150 chosen, and Remove takes those too\./);
    // Rows off screen keep exactly their own choice: the line counts the chosen ones among them, the action all of them.
    const mixed = trayHtml(free('ready', { pool: pool({ count: 250 }) }), read(many, { chosen: many.map((item) => item.id).filter((id) => !['i3', 'i150', 'i200'].includes(id)) }));
    assert.match(mixed, /247 of 250 chosen/);
    assert.match(mixed, /The 150 not shown keep their choice: 148 chosen, and Remove takes those too\./);
    assert.match(mixed, />Remove 247 selected items</);
    const onlyShown = trayHtml(free('ready', { pool: pool({ count: 250 }) }), read(many, { chosen: ['i0', 'i99'] }));
    assert.match(onlyShown, /The 150 not shown keep their choice: none chosen\./);
    assert.match(onlyShown, />Remove 2 selected items</);
    assert.doesNotMatch(long + mixed + onlyShown, /stay as they are/, 'nothing implies that a chosen row off screen is kept');
    assert.match(long, /data-free-more-picks[^>]*>Show 100 more</);
    assert.equal((trayHtml(free('ready', { pool: pool({ count: 250 }) }), read(many, { poolShown: 300 })).match(/type="checkbox"/g) || []).length, 250);
});

test('an unknown or incomplete size is never zero: the row, the sum, the saved groups and the dialog say so', () => {
    const unknown = trayHtml(free('ready', { pool: pool({ count: 1, bytes: null, bytes_complete: false, kinds: { work_folder: 1 } }) }), read([entry('a', { bytes: null, bytes_complete: false })]));
    assert.match(unknown, /Can be removed[\s\S]*size unknown[\s\S]*1 item/);
    assert.match(unknown, /storage-free-size is-qualified"[^>]*>size unknown</);
    assert.match(unknown, />Remove 1 selected item</);
    assert.doesNotMatch(unknown, /0 bytes/);
    const partial = trayHtml(free('ready', { pool: pool({ count: 2, bytes: 1 * GB, bytes_complete: false }) }), read([entry('a'), entry('b', { bytes: null })]));
    assert.match(partial, /Can be removed[\s\S]*1\.0 GB \(some could not be read\)/);
    const incomplete = trayHtml(free('ready'), read([entry('a', { bytes_complete: false })]));
    assert.match(incomplete, /1\.0 GB \(some could not be read\)/);

    const pins = group('result_pins', { count: 4, inside_wait: 0, in_use: 0, bytes: null, bytes_complete: false, items: [] });
    const evidence = group('review_evidence', { bytes: 5.1 * GB, bytes_complete: false });
    const flow = (checked) => ({ ...read(), saved: true, checked: new Set(checked) });
    const alone = trayHtml(free('ready', { groups: [pins] }), flow(['result_pins']));
    assert.match(alone, /storage-free-size is-qualified"[^>]*>size unknown</);
    assert.match(alone, /btn-danger[^>]*data-free-saved-go[^>]*data-i18n-fmt="storage\.free\.saved\.go"[^>]*>Free, size unknown</, 'the groups are selected: the capsule stays');
    assert.doesNotMatch(alone, /Nothing selected|0 bytes/);
    const mixed = trayHtml(free('ready', { groups: [evidence, pins] }), flow(['review_evidence', 'result_pins']));
    assert.match(mixed, /5\.1 GB \(some could not be read\)/);
    assert.match(mixed, /data-free-saved-go[^>]*>Free 5\.1 GB or more</);
    assert.equal(freeSum(free('ready', { groups: [evidence, pins] })), 5.1 * GB);
    assert.equal(sumComplete(free('ready', { groups: [evidence, pins] })), false);
    assert.equal(sumComplete(free('ready', { groups: both() })), true);
    assert.equal(goLabel(free('ready', { groups: both() }), new Set(['work_folders'])), 'Free 6.8 GB');
    const copy = confirmCopy(free('ready', { groups: [evidence, pins] }), new Set(['review_evidence', 'result_pins']));
    assert.match(copy.body, /^This removes the checked folders for good; some of their sizes could not be read\. Saved work goes too:/);
    assert.deepEqual(copy.details.rows.map((row) => row.value), ['5.1 GB (some could not be read) · 1,629 reviewer folders', 'size unknown · 4 results']);
    assert.equal(copy.confirmLabel, 'Free 5.1 GB or more');
});

test('a list ready before its sizes says they are not counted, offers Count sizes, and Remove never waits for it', () => {
    const unsized = (groups) => groups.map((entry) => ({ ...entry, bytes: null, bytes_complete: false, items: [] }));
    const listed = (overrides = {}) => free('ready', { revision: 0, pool: pool({ bytes: null, bytes_complete: false }), groups: unsized([...both(), ...saved()]), ...overrides });
    const items = rows().map((item) => ({ ...item, bytes: null, bytes_complete: false }));
    const ready = trayHtml(listed(), read(items), 7, { now: NOW });
    assert.deepEqual(
        [...ready.matchAll(/class="storage-cleanup-amount"[^>]*>([^<]*)</g)].map(([, value]) => value),
        ['3 items', '3 of 3 items'],
    );
    assert.match(ready, /data-free-sizes><p[^>]*>Counting sizes for this list is optional\.<\/p><button[^>]*data-free-measure[^>]*>Count sizes</);
    assert.match(ready, /storage-free-size is-qualified"[^>]*>not counted</, 'each row says its size is not counted yet');
    assert.match(ready, /btn-primary[^>]*data-free-go[^>]*>Remove 3 selected items</, 'Remove stands on the whole list, its sizes uncounted');
    assert.doesNotMatch(ready, /0 bytes|size unknown|could not be read/, 'not counted is said as such: never zero, never unknown');
    assert.doesNotMatch(ready, /free space can grow/, 'no size is explained before one is counted');

    const measuring = trayHtml(listed({ state: 'measuring', done: 2, total: 5 }), read(items), 7, { now: NOW });
    assert.equal(trayState(listed({ state: 'measuring' }), true), 'ready', 'a list being counted stays the review, even dismissed');
    assert.equal(trayState(listed(), true), 'rest');
    assert.match(measuring, /storage-progress[^>]*>[\s\S]*Counting sizes in every group · 2 of 5\. Nothing is removed\.[\s\S]*data-free-stop[^>]*>Stop</);
    assert.match(measuring, /data-free-go[^>]*aria-disabled="true"[^>]*>Counting sizes…</, 'the list waits for the count it asked for');
    assert.doesNotMatch(measuring, /data-free-measure|data-free-cancel/, 'one Stop: it gives the list back as it was');
    assert.match(trayHtml(listed({ state: 'measuring' }), read(items)), /Counting sizes\. Nothing is removed\./, 'no "0 of 0" before the first total');

    const failed = trayHtml(listed({ error: 'The disk did not answer.' }), read(items));
    assert.match(failed, /Sizes could not be counted: The disk did not answer\.[\s\S]*data-free-measure[^>]*>Count sizes</);
    assert.match(failed, />Remove 3 selected items</, 'a failed count takes nothing away');
    const busy = trayHtml(listed(), read(items, { sending: true }));
    assert.match(busy, /data-free-measure[^>]*aria-disabled="true"[^>]*>Count sizes</, 'nothing new while Remove is out');
    const asked = trayHtml(listed(), read(items, { sending: 'count' }));
    assert.match(asked, /data-free-measure[^>]*aria-disabled="true"[^>]*>Sending…</, 'Count sizes is out');
    assert.match(asked, /data-free-cancel[^>]*aria-disabled="true"[\s\S]*btn-default[^>]*data-free-go[^>]*aria-disabled="true"[^>]*>Remove 3 selected items</, 'the rest waits under its own words');
    assert.equal((asked.match(/data-free-pick="\d+"[^>]*disabled/g) || []).length, 3);
    assert.doesNotMatch(asked, /Counting sizes…|Counting sizes in|data-free-stop/, 'nothing says yet that the server counts');
    const counted = trayHtml(free('ready', { revision: 1, groups: both() }), read(), 7, { now: NOW });
    assert.doesNotMatch(counted, /data-free-sizes|data-free-measure|Not counted|not counted/, 'counted: the row is gone');

    // Saved groups alone, with no ordinary item, keep their count; their capsule and dialog say what is not counted.
    const savedOnly = listed({ pool: pool({ count: 0, bytes: 0, bytes_complete: true, kinds: {}, excluded: [] }), groups: unsized(saved()) });
    assert.match(trayHtml(savedOnly, read([]), 7, { now: NOW }), /data-free-measure[^>]*>Count sizes</);
    assert.match(trayHtml(savedOnly, read([], { sending: 'count' })), /data-free-preview[^>]*aria-disabled="true"[^>]*>Check again</, 'a new list waits for the count asked of this one');
    const checked = new Set(['review_evidence', 'result_pins']);
    const screen = trayHtml(savedOnly, { ...read([]), saved: true, checked });
    assert.match(screen, /data-free-sizes[\s\S]*data-free-measure[^>]*>Count sizes</);
    assert.match(screen, /storage-free-size is-qualified"[^>]*>not counted</);
    assert.match(screen, /data-free-saved-go[^>]*>Free, size not counted</);
    assert.match(screen, />Gone for good\.</, 'the loss is said, a size is not explained');
    assert.match(trayHtml(savedOnly, { ...read([]), saved: true, checked, sending: 'count' }),
        /data-free-saved-back[^>]*aria-disabled="true"[\s\S]*data-free-saved-go[^>]*aria-disabled="true"[^>]*>Free, size not counted</);
    assert.match(trayHtml(listed({ state: 'measuring', groups: unsized(saved()) }), { ...read([]), saved: true, checked }),
        /data-free-saved-go[^>]*aria-disabled="true"[^>]*>Counting sizes…</);
    const copy = confirmCopy(savedOnly, checked);
    assert.match(copy.body, /^This removes the checked folders for good; their sizes are not counted\./);
    assert.deepEqual(copy.details.rows.map((row) => row.value), ['not counted · 40 reviewer folders', 'not counted · 3 results']);
    assert.equal(copy.confirmLabel, 'Free, size not counted');
});

test('removing from a list never counted says no size, never zero; a partial count is a floor', () => {
    const removing = trayHtml(free('running', { revision: 0, total: 3, run: run({ selected: 3, done: 1, removed: 0, removed_bytes: 0, deleting: 1, deleting_bytes: null, bytes_complete: false, kept: [] }) }), read());
    assert.match(removing, /Removing · 1 of 3\. You can leave this tab\. 1 is still being deleted\./);
    assert.doesNotMatch(removing, /0 bytes|counted size/);
    const partial = trayHtml(free('running', { total: 3, run: run({ selected: 3, done: 2, removed: 2, removed_bytes: 2 * GB, bytes_complete: false, deleting: 0, kept: [] }) }), read());
    assert.match(partial, /Removing · 2 of 3 · at least 2\.0 GB of their counted size gone so far\./);
    const said = (overrides) => resultSentences(free('done', { run: run({ removed: 2, deleting: 0, kept: [], ...overrides }) }), volume, NOW).rest[0];
    assert.equal(said({ removed_bytes: 1e9, bytes_complete: false }), 'Their counted size was at least 1.0 GB.');
    assert.equal(said({ removed_bytes: null, bytes_complete: false }), 'Free now: 148 GB, read today at 15:40.', 'an uncounted size is left out');
    assert.equal(said({ removed: 0, removed_bytes: 0 }), 'Their counted size was 0 bytes.', 'a counted list says its zero');
    const never = free('done', { revision: 0, run: run({ removed: 0, removed_bytes: 0, deleting: 1, deleting_bytes: null, bytes_complete: false, kept: [] }) });
    assert.equal(resultSentences(never, volume, NOW).rest[0], 'Free now: 148 GB, read today at 15:40.', 'the result of a list never counted says no size, as its progress did');
    assert.doesNotMatch(trayHtml(never, read(), 7, { now: NOW, volume }), /counted size|0 bytes/);
});

test('a page that would leave an item missing or counted twice is refused, a moved version says so', () => {
    const fresh = () => EMPTY_LIST();
    const page = (overrides = {}) => ({ plan: 'p', view: 'pool', version: 'p', total: 3, counts: {}, next_cursor: 2, items: [entry('a'), entry('b')], ...overrides });
    const scope = { plan: 'p', view: 'pool', expected: 3 };
    const list = fresh();
    assert.equal(acceptPage(list, page(), scope), '');
    assert.equal(list.complete, false);
    assert.equal(list.next, 2);
    assert.equal(acceptPage(list, page({ next_cursor: null, items: [entry('c')] }), scope), '');
    assert.equal(list.complete, true);
    assert.deepEqual(list.items.map((item) => item.id), ['a', 'b', 'c']);
    for (const [label, bad] of [
        ['another plan', page({ plan: 'q' })], ['another view', page({ view: 'excluded' })], ['no items', page({ items: null })],
        ['total differs from the pool', page({ total: 4 })], ['ends short', page({ next_cursor: null })],
        ['a cursor that does not move', page({ next_cursor: 0 })], ['an empty page that goes on', page({ items: [] })],
        ['a repeated id', page({ items: [entry('a'), entry('a')] })], ['an empty id', page({ items: [entry('')] })],
    ]) assert.equal(acceptPage(fresh(), bad, scope), 'incomplete', label);
    const second = fresh();
    acceptPage(second, page(), scope);
    assert.equal(acceptPage(second, page({ version: 'other', items: [entry('c')] }), scope), 'moved');
    const growing = fresh();
    acceptPage(growing, page(), scope);
    assert.equal(acceptPage(growing, page({ total: 5, items: [entry('c')] }), { plan: 'p', view: 'pool' }), 'incomplete');
    // A page of another version than the summary shown (another window counted) is not taken, even as a first page.
    const counted = fresh();
    assert.equal(acceptPage(counted, page({ version: 'p.0' }), { ...scope, version: 'p.1' }), 'revision');
    assert.deepEqual([counted.items.length, counted.version], [0, ''], 'the list stays as it was');
    assert.equal(acceptPage(counted, page({ version: 'p.1' }), { ...scope, version: 'p.1' }), '');
    assert.equal(acceptPage(fresh(), page({ version: 'p.0' }), scope), '', 'a server without a summary version is read as before');
});

test('counts of one read as one: in use, kept, deleting, stuck, failed and not started', () => {
    const one = trayHtml(free('ready', { groups: [group('review_evidence', { count: 2, inside_wait: 0, in_use: 1, unreadable: 1 })] }), { ...read(), saved: true });
    assert.match(one, /1 stays\. Choose Back to see Kept\. 1 stays: its task record could not be read\./);
    const many = trayHtml(free('ready', { groups: [group('review_evidence', { count: 5, inside_wait: 0, in_use: 2, unreadable: 3 })] }), { ...read(), saved: true });
    assert.match(many, /2 stay\. Choose Back to see Kept\. 3 stay: their task record could not be read\./);
    assert.deepEqual(doneSentences(free('done', { run: run({ removed: 1, removed_bytes: 1e9, deleting: 1, deleting_bytes: 1e6, stuck: 1, failed: 1, not_started: 1,
        kept: [{ reason: 'in_use', count: 1 }] }) })), [
        '1 could not be deleted.', '1 could not be deleted yet; the app retries at its next maintenance run.',
        'Removed 1 item.', 'Their counted size was 1.0 GB.', 'Free space could not be read.', '1 is still being deleted.', '1 was kept: still in use.',
        '1 was not started and stays as it was.', 'The next count will show the new total.',
    ]);
    assert.deepEqual(resultSentences(free('done', { run: run({ deleting: 0, failed: 0, stuck: 2, kept: [] }) })).problems,
        ['2 could not be deleted yet; the app retries at its next maintenance run.']);
});

test('an empty preview says so and the door stays; a pool of nothing still shows what stays and why', () => {
    const emptyPool = pool({ count: 0, bytes: 0, kinds: {}, excluded: [] });
    const empty = free('ready', { pool: emptyPool, groups: [group('work_folders', { count: 0, inside_wait: 0, in_use: 0, bytes: 0, items: [] })] });
    assert.equal(trayState(empty), 'empty');
    assert.equal(trayHtml(empty, read([])), '<p class="storage-tray-text">No files of finished work are waiting.</p>', 'an empty answer is a sentence, not a figure');
    const staysOnly = free('ready', { pool: pool({ count: 0, bytes: 0, kinds: {}, excluded: [{ reason: 'in_use', count: 2 }] }) });
    assert.equal(trayState(staysOnly), 'ready');
    const html = trayHtml(staysOnly, read([]));
    assert.match(html, /Nothing right now[\s\S]*Check again[\s\S]*Kept ·/);
    assert.doesNotMatch(html, /data-free-go|data-free-disclosure="included"/);
});

test('running, done, stopped and failed read in the owner\'s words; the result leads with what went wrong and has one way out', () => {
    const running = trayHtml(free('running', { total: 1630, groups: both(), run: run({ selected: 1630, done: 412, removed: 0, removed_bytes: 0, deleting: 412, deleting_bytes: 2.1 * GB, kept: [] }) }), read());
    assert.match(running, /Removing · 412 of 1,630 · 0 bytes of their counted size gone so far\. You can leave this tab\. 412 are still being deleted\./);
    assert.match(running, /data-free-stop[^>]*>Stop</);
    assert.doesNotMatch(running, /btn-danger|type="checkbox"|data-free-go/);
    const done = trayHtml(free('done', { groups: both(), run: run() }), read(), 7, { volume, now: NOW });
    assert.doesNotMatch(done, /data-tone="warn"/, 'a kept item is a fact, not a failure');
    assert.match(done, /Removed 1,584 items\./);
    assert.match(done, /Their counted size was 8\.2 GB\. Free now: 148 GB, read today at 15:40\. 3 are still being deleted\. 11 were kept: their results are not copied yet\. 3 were kept: still in use\. The next count will show the new total\./);
    assert.doesNotMatch(done, /freed|reclaimed|data-free-preview/, 'no promise of space, no second start before Done');
    assert.match(done, /data-free-done[^>]*>Done</);
    assert.deepEqual(resultSentences(free('done', { run: run({ removed: 1, removed_bytes: 1e9, deleting: 0, kept: [] }) }), volume, NOW).rest.slice(0, 2),
        ['Their counted size was 1.0 GB.', 'Free now: 148 GB, read today at 15:40.']);
    const problems = trayHtml(free('done', { run: run({ failed: 2, stuck: 1 }) }), read());
    assert.ok(problems.indexOf('data-tone="warn"') < problems.indexOf('Removed 1,584 items.'), 'what went wrong comes first');
    assert.match(problems, /2 could not be deleted\. 1 could not be deleted yet/);
    const stopped = trayHtml(free('stopped', { groups: both(), run: run({ stopped: true, removed: 2, not_started: 7, deleting: 2 }) }), read());
    assert.match(stopped, /Removed 2 items, then stopped\. 2 are still being deleted\. 7 were not started and stay as they were\.</, 'all three parts lead together');
    for (const once of [/still being deleted/g, /were not started/g]) assert.equal(stopped.match(once).length, 1, 'each is said once');
    assert.doesNotMatch(stopped, /The rest was left/, 'what is still being deleted is not left as it was');
    assert.equal(resultSentences(free('stopped', { run: run({ stopped: true, removed: 2, not_started: 0, deleting: 0, kept: [] }) })).lead, 'Removed 2 items, then stopped.');
    assert.equal(trayState(free('stopped', { run: null })), 'rest', 'a stopped listing leaves nothing to report');
    assert.equal(trayState(free('done', { run: run() }), true), 'rest', 'Done dismisses the result');
    const failed = trayHtml(free('failed', { error: 'The sizes could not be read.', pool: null }), read());
    assert.match(failed, /data-tone="warn"[^>]*>Temporary space could not be listed: The sizes could not be read\. Nothing was removed\./);
    assert.match(failed, /data-free-preview[^>]*>Try again</);
    assert.equal(notStarted('preview_outdated'), 'Nothing was removed. The list changed; check again.');
    for (const reason of ['unknown_item', 'not_offered', 'unknown_group']) assert.equal(notStarted(reason), 'Nothing was removed. The list changed; check again.');
    assert.equal(notStarted('busy'), 'Nothing was removed. Something else is still running.');
    assert.equal(notStarted('selection_conflict'), 'Nothing was removed. Try again.');
    for (const html of [running, done, stopped, failed]) assert.doesNotMatch(html, AVOIDED);
});

test('what a screen reader hears of a result names a pending deletion without the figures each poll moves', () => {
    const spoken = (overrides) => resultSentences(free('done', { run: run({ kept: [], ...overrides }) })).spoken;
    assert.equal(spoken({ stopped: true, removed: 2, deleting: 2, not_started: 7 }), 'Removal stopped; some items are still being deleted. 7 were not started and stay as they were.');
    assert.equal(spoken({ stopped: true, removed: 3, deleting: 1, not_started: 7 }), spoken({ stopped: true, removed: 2, deleting: 2, not_started: 7 }), 'one more gone changes nothing heard');
    assert.equal(spoken({ stopped: true, removed: 4, deleting: 0, not_started: 7 }), 'Removed 4 items, then stopped. 7 were not started and stay as they were.', 'settled, the figures are said');
    assert.equal(spoken({ removed: 1584, deleting: 3 }), 'Removal ended; some items are still being deleted.');
    assert.equal(spoken({ removed: 1587, deleting: 0 }), 'Removed 1,587 items.');
});

test('a run whose Stop could not confirm a read\'s exit says so first, beside what is gone and what stays, never as a clean stop', () => {
    const stop = { operation: 'run-1', phase: 'running', state: 'exit_unconfirmed' };
    const halted = free('stopped', { stop, groups: both(), run: run({ stopped: true, removed: 2, not_started: 7, deleting: 2, kept: [] }) });
    const said = resultSentences(halted);
    const warning = 'A cleanup command may still be running after Stop. Check what was removed before trying again.';
    assert.deepEqual(said.problems, [warning]);
    assert.equal(said.lead, 'Removed 2 items before Stop. 2 are still being deleted. 7 were not started and stay as they were.');
    assert.equal(said.spoken, 'Removal ended; some items are still being deleted. 7 were not started and stay as they were.');
    const html = trayHtml(halted, read());
    assert.ok(html.indexOf('data-tone="warn"') < html.indexOf('Removed 2 items before Stop.'), 'the unconfirmed exit comes first');
    assert.doesNotMatch(html, /then stopped|Nothing was removed/, 'neither a clean stop nor a listing\'s sentence for a run that removed items');
    // Stop accepted after the last item: the run is done, what it removed stands, the exit is still said.
    const after = resultSentences(free('done', { stop, run: run({ removed: 3, deleting: 0, kept: [] }) }));
    assert.deepEqual([after.problems, after.lead], [[warning], 'Removed 3 items.']);
    const unknown = resultSentences(free('stopped', { stop, run: run({ stopped: true, removed: 0, deleting: 0, kept: [] }) }));
    assert.match(unknown.lead, /^No removals confirmed\./);
    const clean = resultSentences(free('stopped', { stop: { ...stop, state: 'stopped' }, run: run({ stopped: true, removed: 2, not_started: 0, deleting: 0, kept: [] }) }));
    assert.deepEqual([clean.problems, clean.lead], [[], 'Removed 2 items, then stopped.'], 'a confirmed Stop reads as before');
});

const LATER = 'When the count ends or is stopped, a new list can be checked.';

test('a lost answer or a changed list beside a running count says what happened and leaves only its Stop, on every screen', () => {
    const counting = free('measuring', { revision: 0, total: 4, done: 1, groups: saved(), pool: manualPool(3) });
    const screens = [['review', 'Remove', (flow) => read(rows(), flow)], ['saved groups', 'Free', (flow) => ({ ...read(rows(), flow), saved: true, checked: new Set(['review_evidence']) })],
        ['copies', 'Discard', (flow) => byHand(copies(3), { chosen: ['m0'], ...flow })]];
    for (const [label, action, flow] of screens) {
        const lost = trayHtml(counting, flow({ postUnknown: action }));
        assert.ok(lost.includes(`The answer to ${action} was lost. It may still start, so nothing is sent again from this list. ${LATER}`), label);
        const changed = trayHtml(counting, flow({ outdated: 'refused' }));
        assert.ok(changed.includes(`The list changed. ${LATER} Nothing was removed.`), label);
        for (const html of [lost, changed]) {
            assert.match(html, /Counting sizes in every group · 1 of 4\. Nothing is removed\.[\s\S]*data-free-stop[^>]*>Stop</, label);
            assert.doesNotMatch(html, /data-free-preview|[Cc]heck again|btn-danger|btn-primary/, `${label}: no check that cannot start, no send`);
        }
        const after = trayHtml({ ...counting, state: 'ready', revision: 1 }, flow({ postUnknown: action }));
        assert.match(after, /Check again for a new one\.[\s\S]*data-free-preview[^>]*>Check again</, `${label}: the count over, the way on is back`);
        assert.doesNotMatch(after, /btn-danger|btn-primary/, `${label}: and still nothing to send`);
    }
});

test('a failed free run preserves partial removals and reports its error first', () => {
    const partial = trayHtml(free('failed', { run: run({ error: 'OSError' }) }), read());
    assert.match(partial, /data-tone="warn"[^>]*>Freeing stopped: OSError\./);
    assert.match(partial, /Removed 1,584 items\./);
    assert.ok(partial.indexOf('Freeing stopped') < partial.indexOf('Removed 1,584'));
    assert.match(partial, /3 are still being deleted\./);
    assert.doesNotMatch(partial, /Nothing was removed|could not be listed/);
    const running = trayHtml(free('running', { total: 1, run: run({ selected: 1, done: 1, removed: 1, removed_bytes: 1e9, deleting: 0, deleting_bytes: 0 }) }), read());
    assert.match(running, /1\.0 GB of their counted size gone so far/);
    assert.doesNotMatch(running, /still being deleted/);
});

test('each item keeps its own outcome and reason, in the server’s order; a lost plan keeps the counts and says so', () => {
    const outcomes = { ...EMPTY_LIST(), total: 4, version: 'v', want: 100, complete: true, items: [
        entry('a', { outcome: 'failed' }), entry('b', { outcome: 'kept', reason: 'changed', kind: 'working_copy' }),
        entry('c', { outcome: 'not_started', kind: 'environment' }), entry('d', { outcome: 'deleting' }), entry('e', { outcome: 'removed' }), entry('f', { outcome: 'stuck' }),
    ] };
    const html = trayHtml(free('done', { run: run({ selected: 6 }) }), { ...read(), outcomes });
    assert.match(html, /<summary[^>]*><span class="ui-caret" aria-hidden="true"><\/span>Each item \(4\)<\/summary>/);
    assert.match(html, /data-outcome="failed"[\s\S]*Work folder · Could not be deleted\./);
    assert.match(html, /data-outcome="kept"[\s\S]*Worktree · Kept: changed after the check\./);
    assert.match(html, /data-outcome="not_started"[\s\S]*Temporary environment · Not started: left as it was\./);
    assert.match(html, /data-outcome="deleting"[\s\S]*Moved aside; still being deleted\./);
    assert.match(html, /data-outcome="stuck"[\s\S]*Not deleted yet; the app retries at its next maintenance run\./);
    assert.doesNotMatch(html, /data-free-more-outcomes/);
    const paged = trayHtml(free('done', { run: run() }), { ...read(), outcomes: { ...outcomes, total: 450, complete: false, next: 6 } });
    assert.match(paged, /Each item \(450\)/);
    assert.match(paged, /data-free-more-outcomes[^>]*>Show 100 more</);
    const reading = trayHtml(free('done', { run: run() }), { ...read(), outcomes: { ...EMPTY_LIST(), want: 100, loading: true } });
    assert.match(reading, /Each item \(1,601\)[\s\S]*Reading each item’s result…/);
    const broken = trayHtml(free('done', { run: run() }), { ...read(), outcomes: { ...EMPTY_LIST(), want: 100, error: 'read' } });
    assert.match(broken, /Each item’s result could not be read in full\.[\s\S]*data-free-retry-outcomes/);
    const lost = trayHtml(free('done', { run: run({ outcomes_ready: false }) }), read());
    assert.match(lost, /Each item’s result is not available for this run; the counts above stand\./);
    assert.doesNotMatch(lost, /Each item \(/);
});

test('a copy held by a folder Git could not list names that folder', () => {
    const excluded = { ...EMPTY_LIST(), total: 1, complete: true, want: 100, items: [
        entry('x', { reason: 'capture_unproven', cause: 'unlistable_directory', cause_path: 'outputs/inbox', bytes: null,
            bytes_complete: false, kind: 'working_copy' }),
    ] };
    const html = trayHtml(free('ready', { groups: [...both(), ...saved()] }), { ...read(), excluded });
    assert.match(html, /Worktree · Git could not list a folder inside it: outputs\/inbox/);
});

test('what the pool leaves out is named by reason, item by item, and the saved groups are read-only until asked for', () => {
    const excluded = { ...EMPTY_LIST(), total: 3, complete: true, want: 100, items: [
        entry('x', { reason: 'capture_unproven', bytes: null, bytes_complete: false, kind: 'working_copy' }),
        entry('y', { reason: 'in_use', bytes: null }), entry('z.json', { reason: 'unreadable_record', bytes: null, kind: 'other' }),
    ] };
    const html = trayHtml(free('ready', { groups: [...both(), ...saved()] }), { ...read(), excluded });
    assert.match(html, /Kept ·[\s\S]*2 unique work not verified saved · 1 still in use/);
    const reasons = trayHtml(free('ready', { pool: pool({ excluded: [
        { reason: 'unproven_excluded_inputs', count: 1 }, { reason: 'never_seen_before', count: 2 },
        { reason: 'checkout_ownership_unproven', count: 1 }, { reason: 'checkout_git_locked', count: 1 },
    ] }) }), read());
    assert.match(reasons, /1 a repository or files outside its patch could not be saved first · 2 for another reason/, 'a reason this client lacks words for is still counted');
    assert.match(reasons, /1 without proof the folder belongs to this review copy/, 'Kept does not imply a live reader');
    assert.match(reasons, /1 locked by Git/);
    assert.match(html, /data-free-excluded="capture_unproven"[\s\S]*Worktree · unique work not verified saved/);
    assert.match(html, /data-free-excluded="unreadable_record"[\s\S]*Other item · their task record could not be read[\s\S]*\/data\/state\/headless_tasks\/z\.json/);
    assert.doesNotMatch(html.split('data-free-excluded')[1], /size unknown/, 'an item the pool leaves out is not sized, which says nothing');
    assert.match(html, /Saved work in/);
    assert.match(html, /Only if you choose; a whole group is deleted permanently\./);
    assert.doesNotMatch(html, /data-free-group|data-kept-group="work_folders"|data-kept-group="working_copies"/, 'no checkbox and no ordinary group here');
    assert.match(html, /data-free-saved[^>]*>Choose groups…</);
    assert.match(html, /Saved work in/);
    assert.deepEqual(savedGroups(free('ready', { groups: [...both(), group('unknown_kind', { count: 2 }), group('lost_copies', { count: 0 })] })).map((row) => row.id), ['unknown_kind']);
    const paged = trayHtml(free('ready'), { ...read(), excluded: { ...excluded, total: 250, complete: false, next: 3 } });
    assert.match(paged, /data-free-more-excluded[^>]*>Show 100 more</);
    const reading = trayHtml(free('ready'), { ...read(), excluded: { ...EMPTY_LIST(), want: 100, loading: true } });
    assert.match(reading, /Reading the list…/);
    const failed = trayHtml(free('ready'), { ...read(), excluded: { ...EMPTY_LIST(), want: 100, error: 'read' } });
    assert.match(failed, /The list of what stays could not be read in full\.[\s\S]*data-free-retry-excluded/);
});

test('the saved groups: reached on purpose, nothing checked, a danger capsule last and the loss sentences', () => {
    const flow = (checked = []) => ({ ...read(), saved: true, checked: new Set(checked) });
    const groups = [...both(), ...saved()];
    const none = trayHtml(free('ready', { groups }), flow());
    assert.match(none, /Saved groups[\s\S]*These hold saved work, so nothing here starts checked\. Each says what goes\./);
    assert.equal((none.match(/type="checkbox"/g) || []).length, 2);
    assert.doesNotMatch(none, /data-free-group="work_folders"|data-free-group="working_copies"/, 'the pool covers those two');
    assert.doesNotMatch(none, / checked>/);
    assert.match(none, /Nothing selected/);
    assert.doesNotMatch(none, /btn-danger|data-free-go/);
    assert.match(none, /Reviewers’ saved files of finished tasks[\s\S]*43 GB[\s\S]*Their verdicts stay in the review results\./);
    assert.match(none, /Git marks of results never applied[\s\S]*can still be applied as a plain patch/);
    assert.match(none, /Gone for good\. Sizes are what the listed folders occupy; the space freed can be smaller\./);
    assert.match(none, /Largest items \(1 of 43\)[\s\S]*Freeing removes every checked group, not only these\.[\s\S]*Run the QA wave on branch…[\s\S]*2\.0 GB/);
    const chosenOne = trayHtml(free('ready', { groups }), flow(['review_evidence']));
    assert.equal((chosenOne.match(/btn-danger/g) || []).length, 1);
    assert.match(chosenOne, /data-free-saved-back[^>]*>Back<[\s\S]*btn-danger[^>]*data-free-saved-go[^>]*>Free 43 GB</);
    const lost = trayHtml(free('ready', { groups }), { ...flow(['review_evidence']), postUnknown: 'Free' });
    assert.match(lost, /The answer to Free was lost\./);
    assert.doesNotMatch(lost, /btn-danger/);
    assert.doesNotMatch(trayHtml(free('ready', { groups: both() }), flow()), /Saved groups/, 'no such groups: the review stays');
    const stale = trayHtml(free('ready', { groups }), { ...flow(['review_evidence']), outdated: 'refused' });
    assert.match(stale, /data-tone="warn"[^>]*>The list changed; check again\. Nothing was removed\./);
    assert.match(stale, /data-free-saved-back[^>]*>Back<[\s\S]*data-free-preview[^>]*>Check again</);
    assert.doesNotMatch(stale, /btn-danger|data-free-saved-go/, 'a refused plan offers nothing destructive');
});

test('the confirm dialog carries the sum, the loss sentence and one detail row per checked group', () => {
    const groups = [...both(), ...saved()];
    const copy = confirmCopy(free('ready', { groups }), new Set(['review_evidence', 'result_pins']));
    assert.equal(copy.title, 'Free temporary space?');
    assert.equal(copy.body, 'This removes 43 GB for good. Saved work goes too: Reviewers’ saved files of finished tasks; Git marks of results never applied.');
    assert.doesNotMatch(copy.body, /are kept/);
    assert.deepEqual(copy.details.rows, [
        { label: 'Reviewers’ saved files of finished tasks', value: '43 GB · 40 reviewer folders' },
        { label: 'Git marks of results never applied', value: '200 KB · 3 results' },
    ]);
    assert.deepEqual([copy.confirmLabel, copy.danger], ['Free 43 GB', true]);
    const one = confirmCopy(free('ready', { groups }), new Set(['result_pins']));
    assert.equal(one.details.rows.length, 1);
    assert.equal(one.confirmLabel, 'Free 200 KB');
    const ordinary = confirmCopy(free('ready', { groups }), new Set(['work_folders']));
    assert.match(ordinary.body, /Results, messages and the exact model history are kept\./);
});

test('names from the server are escaped text; titles and accessible names are fixed chrome: nothing minted per preview', () => {
    const hostile = [entry('a', { name: '<img src=x onerror=1>', path: '/tmp/"><script>' })];
    const html = trayHtml(free('ready', { pool: pool({ count: 1, kinds: { work_folder: 1 } }) }), read(hostile));
    assert.doesNotMatch(html, /<img|<script/);
    const attributes = (body) => [...body.matchAll(/\s(title|aria-label)="([^"]*)"/g)].map(([, name, value]) => `${name}=${value}`);
    assert.deepEqual(attributes(trayHtml(free('ready', { groups: both() }), read())), []);
    assert.deepEqual(attributes(trayHtml(free('done', { groups: both(), run: run() }), read())), []);
});

// Revision 4 of the backend contract (sections 2 and 3): every typed reason a page, a pool or a run's kept rows can carry.
const CONTRACT_REASONS = ['results_pending', 'in_use', 'busy', 'unreadable_record', 'restart', 'other', 'capture_unproven', 'retained_evidence',
    'undeclared_environment', 'owner_keep', 'changed', 'unproven_excluded_inputs', 'checkout_ownership_unproven', 'checkout_git_locked', 'advanced_group', 'payload_offer'];

test('every reason the server can send has its own words; none falls through to "another reason"', () => {
    for (const reason of CONTRACT_REASONS.filter((name) => name !== 'other')) {
        assert.ok(KEPT_REASONS[reason], reason);
        assert.notEqual(KEPT_REASONS[reason], KEPT_REASONS.other, reason);
    }
    assert.deepEqual(Object.keys(KEPT_REASONS).sort(), [...CONTRACT_REASONS].sort(), 'the words name exactly the contract\'s reasons');
});

// The exact codes beside a group: a Free item's `cause` (and a kept row's `causes`), which the server's listers and
// retirers send (`storage_free._KEPT_REASONS`, the seat and checkout listers), and the hold classes the five server
// retirers, the retirement job's closed recovery gate (`source_recovery_pending`) and the compression job's log plane
// (`closed_set_unrecorded`, `prior_workers_unconfirmed`, `closed_set_changed`) report on a place's remover line.
const CONTRACT_CAUSES = ['child_result_unadopted', 'adoption_deferred', 'child_refs_pending', 'call_inventory_pending', 'call_inventory_changed',
    'inputs_uncustodied', 'unread_mailbox_uncustodied', 'verification_receipts_uncustodied', 'raw_evidence_uncustodied',
    'artifact_source_missing', 'canonical_changed', 'drive_occupant_changed', 'canonical_not_settled', 'post_work_open',
    'artifacts_not_terminal', 'child_drive_mismatch', 'task_live', 'liveness_unknown', 'owner_processes_live', 'owner_not_terminal',
    'task_not_terminal', 'parent_not_terminal', 'parent_decision_pending', 'parent_unreadable', 'not_proven_over',
    'related_work_active', 'related_work_unreadable', 'open_start_unanswered', 'continuation_pending', 'task_process_exit_unconfirmed',
    'task_process_custody_unreadable', 'populated_gitlink',
    'custody_held', 'owner_paused', 'review_custody_active',
    'seat_checking', 'operation_live', 'checkout_ownership_unproven', 'checkout_git_locked', 'review_environment_held', 'copy_source_in_use', 'copy_records_unreadable', 'copy_records_changed',
    'custody_busy', 'mailbox_busy', 'store_busy', 'record_busy',
    'task_result_unreadable', 'unread_mailbox_unreadable', 'record_unreadable', 'review_state_unreadable', 'marker_unreadable',
    'capture_unproven', 'capture_incomplete', 'retained_process_environment', 'undeclared_environment', 'producer_retained',
    'changed', 'nothing_unsaved', 'nested_repository', 'commits_unprotected', 'unproven_excluded_inputs', 'owner_keep',
    'generation_closed', 'in_use', 'run_open', 'run_fate_unknown', 'seat_open', 'seat_busy', 'custody_unreadable', 'capture_failed', 'removal_failed',
    'younger_than_retention', 'no_call_records', 'source_recovery_pending', 'closed_set_unrecorded', 'prior_workers_unconfirmed',
    'closed_set_changed', 'child_container_changed', 'child_artifact_store_unsafe', 'child_artifact_store_unreadable',
    'owner_receipt_owed',
    'artifact_registration_unreadable', 'unlistable_directory'];

test('every exact cause reads its own words from the one map, the same in the Free tray and on the Storage line', () => {
    const escape = (said) => said.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    for (const cause of CONTRACT_CAUSES) {
        const said = CAUSES[cause] || KEPT_REASONS[cause];
        assert.ok(said && said !== KEPT_REASONS.other, cause);
        const tray = resultSentences(free('done', { run: run({ kept: [{ reason: 'other', count: 1, causes: [{ cause, count: 1 }] }] }) })).rest.join(' ');
        assert.match(tray, new RegExp(`1 was kept: 1 ${escape(said)}\\.`), cause);
        assert.equal(holdsPhrase({ holds: [{ class: cause, count: 1 }] }, NOW), `holding 1: 1 ${said}`, cause);
    }
    // A code without words stays visible by its name on both surfaces, never as "another reason" alone.
    const tray = resultSentences(free('done', { run: run({ kept: [{ reason: 'in_use', count: 1, causes: [{ cause: 'some_new_hold', count: 1 }] }] }) })).rest.join(' ');
    assert.match(tray, /1 was kept: 1 still in use \(some_new_hold\)\./);
    assert.equal(holdsPhrase({ holds: [{ class: 'some_new_hold', count: 1 }] }, NOW), 'holding 1: 1 some new hold');
});

test('a hold only its owner can end is said with its own age, not only the line’s earliest date', () => {
    const holds = [{ class: 'run_fate_unknown', count: 76, since: '2026-10-27T09:00:00Z' }, { class: 'run_open', count: 9, since: '2026-10-01T09:00:00Z' }];
    const said = holdsPhrase({ holds, held_since: holds[1].since }, NOW);
    assert.ok(said.includes(`76 ${CAUSES.run_fate_unknown} (the oldest from ${whenLabel(holds[0].since, NOW)})`), said);
    assert.ok(said.endsWith(`9 ${CAUSES.run_open}`), said);
});

test('a saved state the queue holds is said true whether a work may load it or the queue could not be read', () => {
    // saved_state_retirement holds as lent_to_receiver both a state a queued or running work may load and every state
    // of a work while the published queue is missing, stale or unreadable.
    const said = holdsPhrase({ holds: [{ class: 'lent_to_receiver', count: 2 }] }, NOW);
    assert.match(said, /^holding 2: 2 a queued or running work may still load it/);
    assert.match(said, /or the queue could not be read$/);
});

test('a saved state held without request proof implies neither absence nor a promised future check', () => {
    // #5376: missing, unreadable or oversized history provides no proof, even if the task made many model requests.
    for (const count of [1, 2]) {
        const said = holdsPhrase({ holds: [{ class: 'no_call_records', count }] }, NOW);
        assert.ok(said.startsWith(`holding ${count}: ${count} `), said);
        assert.match(said, /\bwithout\b.*\bverified model request\b.*\btask’s records\b/);
        assert.doesNotMatch(said, /\b(awaiting|waiting|yet|will|none)\b/);
    }
});

test('a busy store hold does not identify which store was busy', () => {
    // A proof read can meet contention in the call container or pack index even when the task store was readable.
    const said = holdsPhrase({ holds: [{ class: 'store_busy', count: 2 }] }, NOW);
    assert.match(said, /\ba store\b.*\bbusy\b/);
    assert.doesNotMatch(said, /\b(?:task store|call container|pack index)\b/);
});

test('saved-group items the pool leaves out are counted by the saved groups, not under what cannot go', () => {
    const html = trayHtml(free('ready', { groups: saved(), pool: pool({ excluded: [{ reason: 'advanced_group', count: 43 }, { reason: 'in_use', count: 1 }] }) }), {
        ...read(), excluded: { ...EMPTY_LIST(), total: 44, complete: false, next: 1, want: 100, items: [entry('s', { group: 'review_evidence', kind: 'other', reason: 'advanced_group', bytes: null })] },
    });
    assert.match(html, /Kept · 1 still in use</);
    assert.match(html, /data-free-excluded="advanced_group"[\s\S]*Other item · saved work: only its saved group can remove it/);
    const savedOnly = trayHtml(free('ready', { groups: saved(), pool: pool({ excluded: [{ reason: 'advanced_group', count: 43 }] }) }), read());
    assert.doesNotMatch(savedOnly, /Kept ·/, 'nothing is blocked: only saved work is left out');
});

test('a list cut short after its first page still says it is being read', () => {
    const html = trayHtml(free('ready'), { pool: { ...EMPTY_LIST(), items: rows().slice(0, 2), total: 3, next: 2, want: Infinity }, chosen: new Set(), checked: new Set() });
    assert.match(html, /Reading the list · 2 of 3/);
});

test('while Remove is out or its answer is lost the review takes no new choice and offers no way to hide it', () => {
    const sending = trayHtml(free('ready'), read(rows(), { sending: true }));
    assert.match(sending, /data-free-go[^>]*aria-disabled="true"[^>]*>Sending…</);
    assert.match(sending, /data-free-cancel[^>]*aria-disabled="true"/);
    assert.match(sending, /data-free-all[^>]*aria-disabled="true"/);
    assert.equal((sending.match(/data-free-pick="\d+"[^>]*disabled/g) || []).length, 3);
    const confirming = trayHtml(free('ready'), read(rows(), { postUnknown: true, confirming: true }));
    assert.match(confirming, /The answer to Remove was lost\. Reading what the server says now; nothing is sent again\./);
    assert.match(confirming, /data-free-go[^>]*aria-disabled="true"[^>]*>Checking what happened…</);
    assert.doesNotMatch(confirming, /data-free-cancel/);
    const held = trayHtml(free('ready'), read(rows(), { postUnknown: true }));
    assert.match(held, /The answer to Remove was lost\. It may still start, so nothing is sent again from this list\. Check again for a new one\./);
    assert.match(held, /data-free-preview[^>]*>Check again</);
    assert.doesNotMatch(held, /data-free-go|data-free-cancel|Nothing was removed/);
    const savedLost = trayHtml(free('ready', { groups: saved() }), read(rows(), { saved: true, postUnknown: 'Free', checked: new Set(['result_pins']) }));
    assert.match(savedLost, /The answer to Free was lost\. It may still start, so nothing is sent again from this list\. Check again for a new one\./);
    assert.doesNotMatch(savedLost, /data-free-saved-back|data-free-saved-go/);
    assert.match(savedLost, /data-free-group="result_pins"[^>]*disabled/);
});

test('what happened to the owner\'s attempt is said beside whatever the server holds now', () => {
    const idle = { ...free('idle'), plan: null, pool: null };
    assert.match(trayHtml(idle, { notice: 'refused' }), /Nothing was removed: the list you reviewed had changed\./);
    assert.match(trayHtml(idle, { notice: 'read' }), /The list you were reviewing changed\./);
    assert.match(trayHtml(free('listing', { plan: null }), { notice: 'lostFree' }), /The answer to Free was lost and the list has changed since/);
    assert.match(trayHtml(free('listing', { plan: null }), { notice: 'lost' }), /The answer to Remove was lost and the list has changed since; whether it removed anything is not known here\. Nothing is sent again\.[\s\S]*Checking for files to remove/);
    assert.match(trayHtml(free('ready', { plan: 'p2' }), read(rows(), { notice: 'refused' })), /Nothing was removed: the list you reviewed had changed\.[\s\S]*Remove 3 selected items/);
    assert.match(trayHtml(idle, { notice: 'refused', dismissed: true }), /See what finished work can be removed\./);
    assert.match(trayHtml(idle, {}), /See what finished work can be removed\./);
});

// ---------------------------------------------------------------------------
// Finished copies not verified saved, discarded by hand (backend seam v2, synthetic responses)
// ---------------------------------------------------------------------------

const unsaved = (overrides = {}) => ({ not_proven_saved_count: 3, not_proven_saved_bytes: 4.2e6, not_proven_saved: [
    { path: 'notes/draft.md', bytes: 3e6 }, { path: '.cache/x.bin', bytes: 1e6 }, { path: 'a.txt', bytes: 2e5 }], omitted_count: 0, keeps_commits: false, ...overrides });
const copy = (id, overrides = {}) => entry(id, { group: 'working_copies', kind: 'working_copy', bytes: 2 * GB, eligible_after: null, reason: 'capture_unproven',
    availability: 'manual_discard', manual: unsaved(), ...overrides });
const copies = (n = 3) => Array.from({ length: n }, (_, index) => copy(`m${index}`));
const manualPool = (count = 3, overrides = {}) => pool({ manual: { count, bytes: count * 2 * GB, bytes_complete: true }, excluded: [{ reason: 'capture_unproven', count, manual_count: count }], ...overrides });
/** A flow on the copies screen whose list was read whole: nothing chosen unless named. */
const byHand = (items = copies(), { chosen = [], ...rest } = {}) => read(rows(), {
    manualOpen: true, manual: { ...EMPTY_LIST(), items, total: items.length, complete: true, next: null, want: Infinity }, manualChosen: new Set(chosen), manualShown: MANUAL_ROWS, ...rest,
});

test('the door to copies by hand names them from the pool\'s own fact; each reason row gives up only its own manual share', () => {
    const excluded = [{ reason: 'capture_unproven', count: 5, manual_count: 3 }, { reason: 'retained_evidence', count: 4 }, { reason: 'busy', count: 2, manual_count: 2 },
        { reason: 'in_use', count: 1 }, { reason: 'advanced_group', count: 6 }];
    const html = trayHtml(free('ready', { pool: pool({ manual: { count: 5, bytes: 9.5 * GB, bytes_complete: true }, excluded }) }), read());
    // 5 − 3 and not 5 − 5 (the global manual count); a row with no manual share keeps its whole count; a row that is all manual is gone.
    assert.match(html, /Kept ·[\s\S]*2 unique work not verified saved · 4 marked as evidence, or could not be read through · 1 still in use</);
    assert.doesNotMatch(html.match(/Kept ·[\s\S]*?<\/p>/)[0], /busy|saved work|5: |6: /);
    assert.match(html, /finished cop(?:y|ies) not verified saved/);
    assert.match(html, /5 finished copies not verified saved[\s\S]*9\.5 GB/);
    assert.match(html, /btn-default[^>]*data-free-manual-open[^>]*>Choose copies…</);
    assert.doesNotMatch(html, /btn-danger|data-free-manual-go|type="checkbox"[^>]*data-free-manual-pick/, 'the door chooses nothing and discards nothing');
    assert.match(html, /Remove 3 selected items/, 'the ordinary pool is untouched');
    const one = trayHtml(free('ready', { pool: pool({ manual: { count: 1, bytes: null, bytes_complete: false }, excluded: [{ reason: 'capture_unproven', count: 1, manual_count: 1 }] }) }), read());
    assert.match(one, /1 finished copy not verified saved[\s\S]*size unknown/);
    assert.doesNotMatch(one, /Kept ·/, 'everything left out can be discarded by hand: nothing is blocked');
    const none = trayHtml(free('ready', { pool: pool({ manual: { count: 0, bytes: 0, bytes_complete: true } }) }), read());
    assert.doesNotMatch(none, /data-free-manual-open|Finished copies not verified saved/);
    assert.doesNotMatch(trayHtml(free('ready', { pool: pool() }), read()), /data-free-manual-open/, 'an older answer without the field offers nothing');
    assert.equal(manualOf(free('ready', { pool: pool() })), null);
    assert.equal(manualOf(free('ready', { pool: manualPool(2) })).count, 2);
    const held = trayHtml(free('ready', { pool: manualPool(2) }), read(rows(), { sending: true }));
    assert.match(held, /data-free-manual-open[^>]*aria-disabled="true"/);
});

test('a plan holding only copies by hand is still a review, and an item left out by hand never reads as "Can’t go"', () => {
    assert.equal(trayState(free('ready', { pool: pool({ count: 0, kinds: {}, excluded: [], manual: { count: 2, bytes: 4 * GB, bytes_complete: true } }) })), 'ready');
    assert.equal(trayState(free('ready', { pool: pool({ count: 0, kinds: {}, excluded: [] }) })), 'empty');
    const listed = { ...EMPTY_LIST(), total: 3, complete: true, want: 100, items: [
        copy('x'), entry('y', { reason: 'in_use', availability: 'none', bytes: null }), entry('z', { reason: 'advanced_group', availability: 'saved_group', kind: 'other', bytes: null }) ] };
    const html = trayHtml(free('ready', { pool: pool({ manual: { count: 1, bytes: 2 * GB, bytes_complete: true }, excluded: [
        { reason: 'capture_unproven', count: 1, manual_count: 1 }, { reason: 'in_use', count: 1 }, { reason: 'advanced_group', count: 1 }] }) }), { ...read(), excluded: listed });
    assert.match(html, /data-free-excluded="capture_unproven" data-availability="manual_discard"[\s\S]*Worktree · unique work not verified saved · can be reviewed by hand/);
    assert.doesNotMatch(html.match(/data-free-excluded="in_use"[\s\S]*?<\/li>/)[0], /reviewed by hand/);
    assert.doesNotMatch(html.match(/data-free-excluded="advanced_group"[\s\S]*?<\/li>/)[0], /reviewed by hand/);
    assert.match(html, /Kept · 1 still in use</);
});

test('the copies screen lists every copy unchosen, with what it would lose said by name and the whole folder going', () => {
    const items = [copy('m0'), copy('m1', { bytes: null, bytes_complete: false, manual: unsaved({ not_proven_saved_count: 61, not_proven_saved_bytes: 9e6, omitted_count: 11,
        not_proven_saved: Array.from({ length: 50 }, (_, index) => ({ path: `big/f${index}.bin`, bytes: 1e5 })) }) }),
    copy('m2', { manual: unsaved({ not_proven_saved_count: 0, not_proven_saved_bytes: 0, not_proven_saved: [], keeps_commits: true }) })];
    const html = trayHtml(free('ready', { pool: manualPool(3) }), byHand(items));
    assert.match(html, /<h3[^>]*>Copies not verified saved<\/h3>/);
    assert.doesNotMatch(html, /storage-tray-sum/, 'nothing chosen: no sum');
    assert.match(html, /Finished work copies the app’s own cleanup leaves alone, because some files in them are not verified saved\. Nothing here starts chosen\./);
    assert.match(html, /data-tone="warn"[^>]*>Discarding a copy deletes its whole folder, not only the files listed\. What is not verified saved can be lost for good\. Task results, history and commits on a branch that stays are kept\./);
    assert.equal((html.match(/type="checkbox"/g) || []).length, 3);
    assert.doesNotMatch(html, / checked/, 'nothing starts chosen');
    assert.match(html, /0 of 3 chosen/);
    assert.doesNotMatch(html, /Choose none/, 'nothing to clear yet');
    assert.match(trayHtml(free('ready', { pool: manualPool(3) }), byHand(items, { chosen: ['m0'] })), /1 of 3 chosen[\s\S]*data-free-manual-none[^>]*>Choose none</);
    assert.doesNotMatch(html, /Choose all/, 'there is no select-all on this screen');
    assert.match(html, /Nothing selected/);
    assert.doesNotMatch(html, /btn-danger|data-free-manual-go|data-free-go|data-free-saved-go/);
    assert.match(html, /Task m0[\s\S]*2\.0 GB[\s\S]*Worktree · the whole folder goes[\s\S]*\/data\/state\/headless_tasks\/m0[\s\S]*3 files not verified saved · 4\.2 MB\./);
    assert.match(html, /Show the 3 files[\s\S]*notes\/draft\.md[\s\S]*3\.0 MB[\s\S]*\.cache\/x\.bin/);
    assert.match(html, /Task m1[\s\S]*size unknown[\s\S]*61 files not verified saved · 9\.0 MB\./);
    assert.match(html, /Show the 50 largest of 61 files[\s\S]*11 more are not listed\./, 'the sample is disclosed as a sample');
    assert.match(html, /Task m2[\s\S]*No file in it is unsaved\. Its branch and the commits on it stay\./);
    assert.equal((html.match(/<summary[^>]*><span class="ui-caret" aria-hidden="true"><\/span>Show the /g) || []).length, 2, 'a copy with nothing to list has no list');
    assert.doesNotMatch(html, /only copy|only version|unique|nothing else|will be lost/i, 'not verified saved is the claim, never that it is the only one');
    assert.doesNotMatch(html, AVOIDED);
    assert.match(html, /data-free-manual-back[^>]*>Back</);
    assert.match(html, /Gone for good\. Sizes are what the whole folders occupy; the space freed can be smaller\./);
});

test('what is chosen drives the count, the size and the capsule; a choice not drawn on screen still counts', () => {
    const many = Array.from({ length: 30 }, (_, index) => copy(`c${index}`));
    const html = trayHtml(free('ready', { pool: manualPool(30) }), byHand(many, { chosen: ['c0', 'c27'] }));
    assert.match(html, /storage-tray-sum[^>]*>2 chosen · 4\.0 GB counted</);
    assert.equal((html.match(/data-free-manual-pick="\d+"/g) || []).length, MANUAL_ROWS, 'a screenful at a time');
    assert.equal((html.match(/ checked/g) || []).length, 1, 'only the drawn choice is drawn checked');
    assert.match(html, /2 of 30 chosen/);
    assert.match(html, /Showing 25 of 30\. The 5 not shown keep their choice: 1 chosen, and Discard takes those too\./);
    assert.match(html, /data-free-more-manual[^>]*>Show 5 more</);
    assert.match(html, /btn-danger[^>]*data-free-manual-go[^>]*data-i18n-fmt="storage\.free\.manual\.go"[^>]*>Discard 2 copies</);
    const unseen = trayHtml(free('ready', { pool: manualPool(30) }), byHand(many, { chosen: ['c0'] }));
    assert.match(unseen, /Showing 25 of 30\. The 5 not shown keep their choice: none chosen\./);
    assert.match(unseen, />Discard 1 copy</);
    assert.deepEqual(manualFacts(byHand(many).manual, new Set(['c0', 'c27', 'not-in-the-list'])).rows.map((row) => row.id), ['c0', 'c27'], 'an id the list does not hold is no choice');
    const sized = manualFacts(byHand([copy('a'), copy('b', { bytes: null }), copy('c', { bytes_complete: false })]).manual, new Set(['a', 'b', 'c']));
    assert.equal(sized.bytes, 4 * GB);
    assert.equal(sized.whole, false);
    assert.match(trayHtml(free('ready', { pool: manualPool(3) }), byHand([copy('a'), copy('b', { bytes: null })], { chosen: ['a', 'b'] })), /2 chosen · 2\.0 GB counted, some sizes unknown/);
});

test('a copy is chosen only when the server offered it by hand and described its loss; the rest are shown, never sendable', () => {
    const odd = [copy('ok'), copy('no-facts', { manual: undefined }), copy('partial', { manual: { not_proven_saved_count: 2 } }), copy('ordinary', { availability: 'ordinary' }),
        copy('saved', { availability: 'saved_group' }), copy('none', { availability: 'none' })];
    assert.deepEqual(odd.map(manualKnown), [true, false, false, false, false, false]);
    const html = trayHtml(free('ready', { pool: manualPool(6) }), byHand(odd, { chosen: odd.map((item) => item.id) }));
    assert.equal((html.match(/data-free-manual-pick="\d+"[^>]*disabled/g) || []).length, 5, 'five rows cannot be chosen');
    assert.equal((html.match(/data-free-manual-pick="\d+"[^>]*checked/g) || []).length, 1, 'and their ids, even if present in the state, are not drawn chosen');
    assert.match(html, /What it would lose could not be read, so it cannot be chosen here\./);
    assert.deepEqual(manualFacts(byHand(odd).manual, new Set(odd.map((item) => item.id))).rows.map((row) => row.id), ['ok'], 'no unoffered id reaches a request');
    assert.match(html, />Discard 1 copy</);
});

test('the capsule waits for the whole list: reading, a failed page and an outdated plan leave nothing to press', () => {
    const half = (extra = {}) => ({ ...EMPTY_LIST(), items: copies(2), total: 3, next: 2, want: Infinity, ...extra });
    const reading = trayHtml(free('ready', { pool: manualPool(3) }), byHand(copies(2), { manual: half({ loading: true }), chosen: ['m0'] }));
    assert.match(reading, /Reading the list · 2 of 3/);
    assert.match(reading, /btn-default[^>]*data-free-manual-go[^>]*aria-disabled="true"[^>]*>Reading the list…</);
    assert.doesNotMatch(reading, /btn-danger|type="checkbox"|Discard 1 copy|storage-tray-sum/, 'a part of the list is no list to choose from');
    const failed = trayHtml(free('ready', { pool: manualPool(3) }), byHand(copies(2), { manual: half({ error: 'read' }), chosen: ['m0'] }));
    assert.match(failed, /data-tone="warn"[^>]*>The whole list could not be read, so nothing can be discarded from here yet\./);
    assert.match(failed, /data-free-retry-manual[^>]*>Try again</);
    assert.doesNotMatch(failed, /data-free-manual-go|btn-danger|type="checkbox"/);
    for (const [label, flow] of [['refused', { outdated: 'refused' }], ['read', { outdated: 'read' }]]) {
        const stale = trayHtml(free('ready', { pool: manualPool(3) }), byHand(copies(3), { chosen: ['m0'], ...flow }));
        assert.match(stale, /The list changed; check again\./, label);
        assert.match(stale, /data-free-manual-back[^>]*>Back<[\s\S]*data-free-preview[^>]*>Check again</, label);
        assert.doesNotMatch(stale, /btn-danger|data-free-manual-go|type="checkbox"/, label);
    }
    assert.match(trayHtml(free('ready', { pool: manualPool(3) }), byHand(copies(3), { chosen: ['m0'], outdated: 'refused' })), /Nothing was removed\./);
});

test('while Discard is out or its answer is lost the screen takes no new choice and says which answer was lost', () => {
    const sending = trayHtml(free('ready', { pool: manualPool(3) }), byHand(copies(3), { chosen: ['m0'], sending: true }));
    assert.match(sending, /btn-danger[^>]*data-free-manual-go[^>]*aria-disabled="true"[^>]*>Sending…</);
    assert.match(sending, /data-free-manual-back[^>]*aria-disabled="true"/);
    assert.match(sending, /data-free-manual-none[^>]*aria-disabled="true"/);
    assert.equal((sending.match(/data-free-manual-pick="\d+"[^>]*disabled/g) || []).length, 3);
    const asked = trayHtml(free('ready', { revision: 0, pool: manualPool(3) }), byHand(copies(3), { chosen: ['m0'], sending: 'count' }));
    assert.match(asked, /data-free-manual-back[^>]*aria-disabled="true"[\s\S]*data-free-manual-go[^>]*aria-disabled="true"[^>]*>Discard 1 copy</, 'a count out holds them under their own words');
    const confirming = trayHtml(free('ready', { pool: manualPool(3) }), byHand(copies(3), { chosen: ['m0'], postUnknown: 'Discard', confirming: true }));
    assert.match(confirming, /The answer to Discard was lost\. Reading what the server says now; nothing is sent again\./);
    assert.match(confirming, /Checking what happened…/);
    assert.doesNotMatch(confirming, /data-free-manual-back|btn-danger|data-free-manual-go|type="checkbox"/, 'a list nothing can be sent from is not shown');
    const held = trayHtml(free('ready', { pool: manualPool(3) }), byHand(copies(3), { chosen: ['m0'], postUnknown: 'Discard' }));
    assert.match(held, /The answer to Discard was lost\. It may still start, so nothing is sent again from this list\. Check again for a new one\./);
    assert.match(held, /data-free-preview[^>]*>Check again</);
    assert.doesNotMatch(held, /btn-danger|data-free-manual-go|data-free-manual-back|type="checkbox"/);
    assert.match(trayHtml(free('listing', { plan: null }), { notice: 'lostDiscard' }), /The answer to Discard was lost and the list has changed since; whether it removed anything is not known here\. Nothing is sent again\./);
});

test('the dialog says the whole copy goes with what is not verified saved in it, once per chosen copy', () => {
    const items = [copy('a'), copy('b', { manual: unsaved({ not_proven_saved_count: 61, not_proven_saved_bytes: 9e6, omitted_count: 11 }) }), copy('c', { bytes: null, manual: unsaved({ not_proven_saved_count: 0, not_proven_saved_bytes: 0, not_proven_saved: [], keeps_commits: true }) }), copy('d')];
    const dialog = manualConfirmCopy(byHand(items).manual, new Set(['a', 'b', 'c']));
    assert.equal(dialog.title, 'Discard these copies?');
    assert.equal(dialog.body, 'This deletes 3 copies whole. 64 files in them are not verified saved (13 MB) and can be lost for good. Task results, history and commits on a branch that stays are kept.');
    assert.equal(dialog.danger, true);
    assert.equal(dialog.confirmLabel, 'Discard 3 copies');
    assert.deepEqual(dialog.details.rows, [
        { label: 'Task a', value: '2.0 GB · 3 files not verified saved' }, { label: 'Task b', value: '2.0 GB · 61 files not verified saved' },
        { label: 'Task c', value: 'size unknown · no file unsaved' }].map((row) => ({ ...row, authored: true })));
    const single = manualConfirmCopy(byHand([copy('a', { manual: unsaved({ not_proven_saved_count: 0, not_proven_saved_bytes: 0, not_proven_saved: [], keeps_commits: true }) })]).manual, new Set(['a']));
    assert.equal(single.body, 'This deletes 1 copy whole. No file in them is unsaved. Task results, history and commits on a branch that stays are kept.');
    assert.equal(single.confirmLabel, 'Discard 1 copy');
});

test('a copy whose loss lies in whole folders is named before their count, its files and folders apart, the unlisted too; counted, its dialog says both', () => {
    const listed = [{ path: 'vendor/a', bytes: null, folder: true }, { path: 'vendor/b', bytes: null, folder: true },
        ...Array.from({ length: 48 }, (_, index) => ({ path: `big/f${index}.bin`, bytes: 1e5 }))];
    const loss = { not_proven_saved_count: 61, omitted_count: 11, folder_count: 3 };
    const waiting = copy('m1', { manual: unsaved({ ...loss, not_proven_saved_bytes: null, needs_count: true, not_proven_saved: listed }) });
    const screen = (revision) => trayHtml(free('ready', { revision, pool: manualPool(2, { manual: { count: 2, bytes: 4 * GB, bytes_complete: true, needs_count: 1 } }) }), byHand([copy('m0'), waiting]));
    const html = screen(0);
    assert.match(html, /data-key="manual-m1"[^>]*disabled/, 'withheld until its folders are counted');
    assert.match(html, /Part of what it would lose is in a folder not counted yet\. It can be chosen after counting\.[\s\S]*Show 2 whole folders and 48 files[\s\S]*vendor\/a[\s\S]*size not counted[\s\S]*Whole folder, with everything in it[\s\S]*Not listed: 1 whole folder and 10 files\./);
    assert.match(html, /1 copy can be chosen after counting\.[\s\S]*data-free-measure/);
    assert.match(html, />Gone for good\.</, 'the loss is said, a size is not explained');
    // Counted and still waiting: the count could not read all of a folder. The same count again is offered, for when it can.
    const unread = screen(1);
    assert.match(unread, /data-key="manual-m1"[^>]*disabled/, 'an unknown loss is never chosen');
    assert.match(unread, /The count could not read all of a folder in it, so what it would lose is not known\. Once the folder can be read, count sizes again to choose it\.[\s\S]*vendor\/a[\s\S]*could not be read in full/);
    assert.match(unread, /1 copy holds a folder the count could not read in full\. Once it can be read, count again\.[\s\S]*data-free-measure/);
    assert.doesNotMatch(unread, /not counted|after counting/, 'a counted folder is never called not counted yet');
    const counted = copy('m1', { manual: unsaved({ ...loss, not_proven_saved_bytes: 9 * GB, not_proven_saved: listed.map((row) => (row.folder ? { ...row, bytes: 3 * GB } : row)) }) });
    assert.match(trayHtml(free('ready', { revision: 2, pool: manualPool(2) }), byHand([copy('m0'), counted])), /3 whole folders and 58 files not verified saved · 9\.0 GB\.[\s\S]*vendor\/a[\s\S]*3\.0 GB/);
    const dialog = manualConfirmCopy(byHand([copy('m0'), counted]).manual, new Set(['m0', 'm1']));
    assert.equal(dialog.body, 'This deletes 2 copies whole. 3 whole folders and 61 files in them are not verified saved (9.0 GB) and can be lost for good. Task results, history and commits on a branch that stays are kept.');
    assert.deepEqual(dialog.details.rows.map((row) => row.value), ['2.0 GB · 3 files not verified saved', '2.0 GB · 3 whole folders and 58 files not verified saved']);
    // Without `folder_count` the folders listed are all of them.
    const older = copy('m2', { manual: unsaved({ not_proven_saved_count: 4, not_proven_saved_bytes: 5.2e6, not_proven_saved: [{ path: 'vendor/a', bytes: 1e6, folder: true }, ...unsaved().not_proven_saved] }) });
    assert.match(trayHtml(free('ready', { pool: manualPool(1) }), byHand([older])), /1 whole folder and 3 files not verified saved · 5\.2 MB\.[\s\S]*Show 1 whole folder and 3 files/);
});

test('the saved groups neither say nor offer a count only copies shown elsewhere wait for; a count whose answer was lost is checked, never called failed', () => {
    const counted = free('ready', { revision: 1, groups: saved(), pool: manualPool(2, { manual: { count: 2, bytes: 4 * GB, bytes_complete: true, needs_count: 1 } }) });
    const savedScreen = (envelope) => trayHtml(envelope, { ...read(), saved: true, checked: new Set() });
    assert.match(trayHtml(counted, read()), /1 copy holds a folder the count could not read in full\. Once it can be read, count again\.[\s\S]*data-free-measure/, 'the review holds the copies row it is about');
    assert.match(trayHtml({ ...counted, error: 'The disk did not answer.' }, read()), /Sizes could not be counted: The disk did not answer\. 1 copy holds a folder the count could not read in full\. Once it can be read, count again\.</, 'a failed count and the copy still waiting for one are said together');
    assert.doesNotMatch(savedScreen(counted), /data-free-sizes|after counting|could not read/);
    assert.doesNotMatch(savedScreen({ ...counted, error: 'The disk did not answer.' }), /data-free-sizes/, 'a failed count for those copies is said where they are');
    assert.match(savedScreen({ ...counted, revision: 0 }), /data-free-sizes><p[^>]*>Counting sizes for this list is optional\.<\/p><button[^>]*data-free-measure/, 'its own sizes still offer the count');
    const lost = trayHtml({ ...counted, revision: 0 }, { ...read(), confirming: 'count' });
    assert.match(lost, /data-free-sizes><p[^>]*>The answer to Count sizes was lost\. Checking whether the count started…<\/p><button[^>]*data-free-measure[^>]*aria-disabled="true"[^>]*>Count sizes</);
    assert.doesNotMatch(lost, /could not be counted/);
});

const MARKER = 'retention marker or unreadable subtree: /var/tmp/obs-1/held/OUROBOROS_RETAINED.txt';
const marked = (id, overrides = {}) => entry(id, { group: 'service_folders', kind: 'scratch', bytes: 5e6, eligible_after: null, reason: 'retained_evidence',
    cause: 'producer_retained', path: `/data/state/custody_trash/${id}+scratch-1`, availability: 'manual_discard',
    manual: { not_proven_saved_count: 0, not_proven_saved_bytes: 0, not_proven_saved: [], omitted_count: 0, keeps_commits: false,
        producer_retained: true, loss: MARKER, paths: [`/var/tmp/obs-${id}`] }, ...overrides });

test('marked session scratch reads as scratch its run kept, never as a copy; copies beside it keep their own words', () => {
    const scratchPool = pool({ manual: { count: 1, bytes: 5e6, bytes_complete: true, retained: 1 }, excluded: [{ reason: 'retained_evidence', count: 1, manual_count: 1 }] });
    const door = trayHtml(free('ready', { pool: scratchPool }), read());
    assert.match(door, /1 session scratch its run marked to keep[\s\S]*5\.0 MB[\s\S]*>Choose scratch…</);
    assert.doesNotMatch(door, /finished cop(?:y|ies)|Choose copies/);
    const left = trayHtml(free('ready', { pool: scratchPool }), { ...read(), excluded: { ...EMPTY_LIST(), total: 1, complete: true, want: 100, items: [marked('s')] } });
    assert.match(left, /data-free-excluded="retained_evidence"[\s\S]*Session scratch · its producer marked it to keep · can be reviewed by hand/);
    const html = trayHtml(free('ready', { pool: scratchPool }), byHand([marked('s')], { chosen: ['s'] }));
    assert.match(html, /<h3[^>]*>Session scratch marked to keep<\/h3>/);
    assert.doesNotMatch(html, /[Cc]op(?:y|ies)|commits on a branch/, 'nothing on the screen calls it a copy');
    assert.match(html, /Task s[\s\S]*5\.0 MB[\s\S]*Session scratch its run marked to keep · the whole folder goes[\s\S]*\/var\/tmp\/obs-s</);
    assert.equal((html.match(/retention marker or unreadable subtree/g) || []).length, 1, 'the marker is said once');
    assert.match(html, /Discarding deletes it and what it holds for good\. Its marker says: retention marker/, 'its words end the line, whatever their punctuation');
    assert.match(html, />Discard 1 scratch folder</);
    const dialog = manualConfirmCopy(byHand([marked('s')]).manual, new Set(['s']));
    assert.equal(dialog.title, 'Discard the marked scratch?');
    assert.equal(dialog.body, 'This deletes 1 scratch folder its run marked to keep, and the evidence in it. Task results and history are kept.');
    assert.deepEqual(dialog.details.rows, [{ label: 'Task s', authored: true, value: `5.0 MB · marked to keep: ${MARKER}` }]);
    assert.equal(dialog.confirmLabel, 'Discard 1 scratch folder');
    // Both kinds at once: each says its own words, and the door and the dialog name both.
    const mixed = pool({ manual: { count: 3, bytes: 4e9, bytes_complete: true, retained: 1 }, excluded: [{ reason: 'capture_unproven', count: 2, manual_count: 2 }] });
    assert.match(trayHtml(free('ready', { pool: mixed }), read()), /2 finished copies not verified saved · 1 session scratch its run marked to keep[\s\S]*>Choose…</);
    const both = manualConfirmCopy(byHand([copy('a'), marked('s')]).manual, new Set(['a', 's']));
    assert.equal(both.title, 'Discard these copies and marked scratch?');
    assert.equal(both.body, 'This deletes 1 copy whole. 3 files in them are not verified saved (4.2 MB) and can be lost for good. '
        + 'This deletes 1 scratch folder its run marked to keep, and the evidence in it. Task results, history and commits on a branch that stays are kept.');
    assert.equal(both.confirmLabel, 'Discard 2 items');
});

test('a manual run reports in the existing outcome words; a copy whose work could not be saved first says it stayed whole', () => {
    const outcomes = { ...EMPTY_LIST(), total: 4, version: 'v', want: 100, complete: true, items: [
        copy('a', { outcome: 'removed', reason: null }), copy('b', { outcome: 'kept', reason: 'capture_unproven' }), copy('c', { outcome: 'kept', reason: 'changed' }),
        copy('d', { outcome: 'kept', reason: 'in_use' }), copy('e', { outcome: 'failed', reason: null }) ] };
    const html = trayHtml(free('done', { run: run({ selected: 5, removed: 1 }) }), { ...read(), outcomes });
    assert.match(html, /data-outcome="removed"[\s\S]*Worktree · Removed\./);
    assert.match(html, /data-outcome="kept"[\s\S]*Worktree · Kept: its work could not be saved first, so nothing was removed\./);
    assert.match(html, /Worktree · Kept: changed after the check\./);
    assert.match(html, /Worktree · Kept: still in use\./);
    assert.match(html, /data-outcome="failed"[\s\S]*Could not be deleted\./);
    // The pool's own kept item keeps the pool's words.
    const pooled = trayHtml(free('done', { run: run() }), { ...read(), outcomes: { ...outcomes, items: [entry('p', { outcome: 'kept', reason: 'capture_unproven', availability: 'none' })] } });
    assert.match(pooled, /Kept: unique work not verified saved\./);
    assert.equal(notStarted('loss_not_accepted'), 'Nothing was removed. The loss was not confirmed.');
    assert.equal(OUTDATES_PLAN.has('loss_not_accepted'), false, 'a refused acknowledgement leaves the list as it was');
    assert.ok(OUTDATES_PLAN.has('not_offered') && OUTDATES_PLAN.has('unknown_item'));
});

test('names and paths from the server are escaped text on the copies screen', () => {
    const hostile = copy('h', { name: '<img src=x onerror=1>', path: '/data/<b>x</b>', manual: unsaved({ not_proven_saved: [{ path: '"><script>.js', bytes: 5 }] }) });
    const html = trayHtml(free('ready', { pool: manualPool(1) }), byHand([hostile]));
    assert.doesNotMatch(html, /<img|<b>|<script/);
    assert.match(html, /&lt;img src=x onerror=1&gt;/);
});


test('exact cleanup causes remain distinct and unknown codes stay visible beside compatible categories', () => {
    const outcomes = { ...EMPTY_LIST(), complete: true, total: 3, items: [
        entry('a', { reason:'in_use', cause:'liveness_unknown', outcome:'kept' }),
        entry('b', { reason:'results_pending', cause:'canonical_changed', outcome:'kept' }),
        entry('c', { reason:'results_pending', cause:'new_retention_cause', outcome:'kept' }),
    ] };
    const html = trayHtml(free('done', { run:run({ kept:[{reason:'in_use',count:1,causes:[{cause:'liveness_unknown',count:1}]}] }) }), { ...read(), outcomes });
    assert.match(html, /whether the task is still in use could not be established/);
    assert.match(html, /the task record changed during cleanup/);
    assert.match(html, /new_retention_cause/);
    const mixed = resultSentences(free('done', { run:run({ kept:[{reason:'in_use',count:2,causes:[
        {cause:'in_use',count:1}, {cause:'task_live',count:1}]}] }) }));
    assert.match(mixed.rest.join(' '), /2 were kept: 1 still in use · 1 the task has a live owner/);
});

test('preservation causes remain kept outcomes rather than becoming deletion failures', () => {
    const outcomes = { ...EMPTY_LIST(), complete: true, total: 3, items: [
        entry('raw', { reason:'results_pending', cause:'raw_evidence_uncustodied', outcome:'kept' }),
        entry('artifact', { reason:'results_pending', cause:'artifact_source_missing', outcome:'kept' }),
        entry('environment', { reason:'retained_evidence', cause:'undeclared_environment', outcome:'kept' }),
    ] };
    const html = trayHtml(free('done', { run:run({ kept:[{ reason:'results_pending', count:2 }, { reason:'retained_evidence', count:1 }] }) }),
        { ...read(), outcomes });
    assert.doesNotMatch(html, /Could not be deleted/);
    assert.match(html, /raw evidence is not saved yet/);
    assert.match(html, /the source of a saved artifact could not be found/);
    assert.match(html, /the environment has no recorded owner/);
});

test('another POST out (a Refresh sizes) holds every send of the flow, never a choice, Cancel or the count\'s Stop', () => {
    const waiting = trayHtml(free('ready', { revision: 0, groups: saved() }), read(rows(), { waiting: true }));
    assert.match(waiting, /btn-default[^>]*data-free-go[^>]*aria-disabled="true"[^>]*>Remove 3 selected items</, 'Remove says it waits, in the neutral tone');
    assert.match(waiting, /data-free-measure[^>]*aria-disabled="true"[^>]*>Count sizes</);
    assert.doesNotMatch(waiting, /data-free-(cancel|all|none|saved)[^>]*aria-disabled/, 'Cancel, the choices and the way to the saved groups stay live');
    assert.equal((waiting.match(/data-free-pick="\d+"[^>]*disabled/g) || []).length, 0, 'each box can still change');
    const savedScreen = trayHtml(free('ready', { groups: saved() }), { ...read(), saved: true, checked: new Set(['result_pins']), waiting: true });
    assert.match(savedScreen, /btn-default[^>]*data-free-saved-go[^>]*aria-disabled="true"[^>]*>Free 200 KB</, 'no held text on red');
    assert.doesNotMatch(savedScreen, /data-free-group="[^"]*"[^>]*disabled|data-free-saved-back[^>]*aria-disabled/);
    const copiesScreen = trayHtml(free('ready', { pool: manualPool(3) }), byHand(copies(3), { chosen: ['m0'], waiting: true }));
    assert.match(copiesScreen, /btn-default[^>]*data-free-manual-go[^>]*aria-disabled="true"[^>]*>Discard 1 copy</);
    assert.equal((copiesScreen.match(/data-free-manual-pick="\d+"[^>]*disabled/g) || []).length, 0);
    assert.doesNotMatch(copiesScreen, /data-free-manual-(none|back)[^>]*aria-disabled/);
    const counting = trayHtml(free('measuring', { revision: 0, total: 4, done: 1 }), read(rows(), { waiting: true }));
    assert.doesNotMatch(counting, /data-free-stop[^>]*aria-disabled/, 'the count\'s own Stop goes beside it');
    assert.match(trayHtml(free('ready'), read(rows(), { outdated: 'read', waiting: true })), /data-free-preview[^>]*aria-disabled="true"[^>]*>Check again</);
    assert.doesNotMatch(trayHtml(free('ready', { revision: 0 }), read()), /data-free-(go|measure)[^>]*aria-disabled/, 'nothing out: both live');
});

test('the leftover environments\' group says it also deletes the ordinary list\'s temporary environments, and the dialog names them', () => {
    const leftover = group('service_folders', { count: 4, inside_wait: 0, in_use: 0, bytes: 3 * GB });
    const env = entry('env1', { group: 'service_folders', kind: 'environment', name: 'Port the header', path: '/copies/dlg_env1.env' });
    const flow = { ...read([entry('a'), env]), saved: true, checked: new Set(['service_folders']) };
    const ready = free('ready', { groups: [leftover], pool: pool({ count: 2, kinds: { work_folder: 1, environment: 1 } }) });
    assert.match(trayHtml(ready, flow), /Leftover environments and test-run records[\s\S]*It also deletes 1 temporary environment of the ordinary list, chosen there or not\./);
    const dialog = confirmCopy(ready, flow.checked, flow.pool.items);
    assert.match(dialog.body, /It also deletes 1 temporary environment of the ordinary list, chosen there or not\.$/);
    assert.deepEqual(dialog.details.rows.at(-1), { label: 'Port the header', authored: true, value: 'Temporary environment of the ordinary list · /copies/dlg_env1.env' });
    assert.equal(dialog.details.rows.length, 2, 'the work folder of the pool is not named');
    const unread = confirmCopy(ready, flow.checked);
    assert.match(unread.body, /It also deletes 1 temporary environment/, 'the count stands without the list read');
    assert.equal(unread.details.rows.length, 1);
    const none = free('ready', { groups: [leftover], pool: pool({ count: 1, kinds: { work_folder: 1 } }) });
    assert.doesNotMatch(trayHtml(none, flow) + confirmCopy(none, flow.checked, flow.pool.items).body, /also deletes/, 'no overlap, no sentence');
    const other = free('ready', { groups: saved(), pool: ready.pool });
    assert.doesNotMatch(confirmCopy(other, new Set(['result_pins']), flow.pool.items).body, /also deletes/, 'only that group overlaps the pool');
});

test('a release that moved only part of its files says so on its row and, from the rows read, in the result', () => {
    const items = [entry('p1', { kind: 'payload', outcome: 'deleting', cause: 'release_partial' }), entry('p2', { kind: 'payload', outcome: 'removed', cause: 'release_partial' }),
        entry('p3', { kind: 'payload', outcome: 'removed' })];
    const html = trayHtml(free('done', { run: run({ selected: 3, removed: 2, deleting: 1, kept: [] }) }), { ...read(), outcomes: { ...EMPTY_LIST(), total: 3, want: 100, complete: true, items } });
    assert.match(html, /data-outcome="deleting"[\s\S]*Moved aside; still being deleted\. Some files were left in place\./);
    assert.match(html, /data-outcome="removed"[^]*?Stored files of finished work · Released\. Some files were left in place\./, 'never a plain Removed for it');
    assert.match(html, /2 releases among the results read left some files in place\./);
    const whole = html.slice(html.indexOf('Task p3'));
    assert.match(whole, /Stored files of finished work · Removed\./);
    assert.doesNotMatch(whole, /Some files were left in place\./, 'a whole release says nothing of the kind');
    assert.doesNotMatch(html, AVOIDED);
    const unread = trayHtml(free('done', { run: run({ selected: 3, removed: 2, deleting: 1, kept: [] }) }), read());
    assert.doesNotMatch(unread, /left some files|Some files were left/, 'unread results are not claimed either way');
    const offered = pool({ manual: { count: 1, bytes: 7e9, bytes_complete: true, payloads: 1 } });
    assert.equal(resultSentences(free('done', { pool: offered, run: run({ removed: 2, kept: [] }) })).lead, 'Finished with 2 items.', 'a by-hand release claims no removal');
    assert.match(resultSentences(free('done', { pool: offered, run: run({ removed: 2, kept: [], stopped: true }) })).lead, /^Finished with 2 items, then stopped\./);
    assert.equal(resultSentences(free('done', { pool: offered, run: run({ groups: [{ id: 'work_folders' }], removed: 2, kept: [] }) })).lead, 'Removed 2 items.');
    assert.equal(resultSentences(free('done', { run: run({ removed: 2, kept: [] }) })).lead, 'Removed 2 items.', 'no heavy files offered: the old words');
});

test('Free for the leftover environments waits for the ordinary list it overlaps, says why, and retries a failed read; other groups do not wait', () => {
    const leftover = group('service_folders', { count: 4, inside_wait: 0, in_use: 0, bytes: 3 * GB });
    const ready = free('ready', { groups: [leftover, ...saved()] });
    const late = (pooled, checked = ['service_folders']) => ({ ...read(), pool: { ...EMPTY_LIST(), want: Infinity, total: 3, ...pooled }, saved: true, checked: new Set(checked) });
    const reading = trayHtml(ready, late({ items: rows().slice(0, 1), loading: true }));
    assert.match(reading, /Reading the ordinary list to name the temporary environments that go too…/);
    assert.match(reading, /btn-default[^>]*data-free-saved-go[^>]*aria-disabled="true"[^>]*>Reading the list…</, 'no Free until every name is read');
    assert.doesNotMatch(reading, /data-free-group="[^"]*"[^>]*disabled/, 'the choices stay');
    const failed = trayHtml(ready, late({ items: [], error: 'read' }));
    assert.match(failed, /cannot be named yet\.[\s\S]*data-free-retry-pool[^>]*>Try again</);
    assert.doesNotMatch(trayHtml(ready, late({ loading: true, items: [] }, ['result_pins'])), /Reading the list…|to name the temporary|cannot be named yet/, 'another group goes at once');
    assert.doesNotMatch(trayHtml(ready, { ...read(), saved: true, checked: new Set(['service_folders']) }), /Reading the list…|to name the temporary|cannot be named yet/, 'read whole: Free stands');
    assert.equal(namesPending(ready, late({ loading: true })), true);
    assert.equal(namesPending(free('ready', { groups: [leftover], pool: pool({ kinds: { work_folder: 1 } }) }), late({ loading: true })), false, 'nothing overlaps: nothing to wait for');
});

test('the questions before a removal never hand a task\'s name, a path or a finished sentence to the translator, and ask for their templates', (t) => {
    const page = overlayPage(t);
    const env = entry('env1', { group: 'service_folders', kind: 'environment', name: 'Quill: port the header', path: '/copies/quill.env' });
    const ready = free('ready', { groups: [group('service_folders', { count: 4, bytes: 3 * GB })], pool: pool({ count: 1, kinds: { environment: 1 } }) });
    const dialogs = [manualConfirmCopy(byHand([copy('a', { name: 'Settings' }), copy('b', { name: 'Quill banner' })]).manual, new Set(['a', 'b'])),
        confirmCopy(ready, new Set(['service_folders']), [env])];
    for (const dialog of dialogs) assert.equal(dialog.composed, true, 'its body, labels and button are said here (confirm_dialog.js keeps the overlay off them)');
    const root = page.draw(dialogs.map((dialog) => renderConfirmDialogDetails(dialog.details, dialog.composed)).join(''));
    assert.equal(root.querySelector('dt').textContent, 'Settings', 'a task may be called Settings');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const words of ['{count} copies', 'Discard {copies}', '{files} not verified saved', 'Temporary environment of the ordinary list']) assert.ok(asked.includes(words), words);
});
