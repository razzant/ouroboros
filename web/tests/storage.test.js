import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
    announceSentence,
    barSegments,
    durationLabel,
    formatBytes,
    groupRows,
    placeRows,
    renderStorage,
    storageState,
    whenLabel,
} from '../modules/storage.js';
import { NodeStub } from './dashboard_dom_fixture.js';
import { removerLine } from '../modules/storage_removers.js';
import { overlayPage } from './helpers/overlay_page.js';

// renderStorage escapes text through document.createElement, as a browser's innerHTML does.
globalThis.document = globalThis.document || {
    createElement: () => ({
        set textContent(value) {
            this.innerHTML = String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        },
    }),
};

const GB = 1e9;
const place = (id, group, bytes, overrides = {}) => ({
    id, group, roots: [`/data/${id}`], present: true, same_volume: true, bytes, logical_bytes: bytes, files: 10,
    unreadable: 0, parts: [], rest: { count: 0, bytes: 0 }, ...overrides,
});
// The count's moments are local wall clocks (an ISO text without a zone is local time): its day and clock are the
// ones the sentences say in every time zone, east or west of UTC, whole-hour or not.
const local = (wall) => new Date(wall).toISOString();
const volume = { free_bytes: 170 * GB, total_bytes: 4000 * GB, observed_at: local('2026-10-17T15:40:12') };
const count = (overrides = {}) => ({
    started_at: local('2026-10-17T15:21:40'), finished_at: local('2026-10-17T15:40:12'), duration_seconds: 1112, io_priority: 'utility',
    basis: 'allocated', bytes: 400 * GB, logical_bytes: 390 * GB, files: 3_000_000, unreadable: 0, volume,
    places: [
        place('model_calls', 'records', 156 * GB, { growth_bytes: 20 * GB, parts: [{ name: 'blobs', bytes: 151 * GB, files: 9 }, { name: 'calls', bytes: 5 * GB, files: 1 }], rest: { count: 3, bytes: 2 * GB } }),
        place('engine', 'engine', 146 * GB, { growth_bytes: 4 * GB, parts: [{ name: 'projects', bytes: 76 * GB, files: 1 }, { name: 'profiles', bytes: 59 * GB, files: 1 }] }),
        place('task_results', 'work', 48 * GB, { growth_bytes: 18 * GB }),
        place('archives', 'work', 16 * GB, { growth_bytes: 0 }),
        place('deliverables', 'work', 0, { present: false }),
        place('work_folders', 'temporary', 7 * GB, { growth_bytes: 2 * GB }),
        place('working_copies', 'temporary', 27 * GB, { growth_bytes: 5 * GB, same_volume: false }),
        place('app_state', 'other', 0, { bytes: null, unreadable: 1, growth_bytes: null, growth_flag: 'unreadable' }),
        place('program', 'other', 0.4 * GB),
    ],
    growth_bytes: 52 * GB, growth_since: '2026-10-16T15:10:05Z',
    ...overrides,
});
const free = { state: 'idle', plan: null, started_at: null, finished_at: null, done: 0, total: 0, groups: [], pool: null, run: null, error: null };
const response = (overrides = {}) => ({ count: null, counting: null, error: null, volume, retention_days: 7, free, ...overrides });
const counting = (overrides = {}) => ({
    started_at: '2026-10-17T16:05:10Z', place: 'engine', current: 'projects', places_done: 1, places_total: 12,
    bytes: 182 * GB, files: 1_200_000, done: [{ name: 'model_calls', bytes: 156 * GB, files: 9, unreadable: 0 }], glance: [],
    basis: 'allocated', ...overrides,
});
const NOW = new Date('2026-10-17T18:00:00');
const AVOIDED = /At least|Excluded|System data|Junk|Clean\b|Prune|%/;

test('storage sizes keep neighbouring rows distinguishable, up to the disk itself', () => {
    assert.equal(formatBytes(null), '');
    assert.equal(formatBytes(999), '999 bytes');
    assert.equal(formatBytes(1000), '1.0 KB');
    assert.equal(formatBytes(1.4e6), '1.4 MB');
    assert.equal(formatBytes(12.3e6), '12 MB');
    assert.equal(formatBytes(999_960), '1.0 MB', 'the unit follows the rounded value');
    assert.equal(formatBytes(2.4e9), '2.4 GB');
    assert.equal(formatBytes(4000 * GB), '4.0 TB');
    assert.equal(durationLabel(1112), '19 min');
    assert.equal(durationLabel(4.2), '4.2 s');
    assert.equal(durationLabel(7200), '2 h 0 min');
});

test('dates and times keep one format inside the English sentence, never the browser locale', () => {
    const then = new Date(2026, 9, 16, 18, 10);
    assert.equal(whenLabel(then.toISOString(), NOW), '16 Oct at 18:10');
    const today = new Date(NOW.getFullYear(), NOW.getMonth(), NOW.getDate(), 9, 5);
    assert.equal(whenLabel(today.toISOString(), NOW), 'today at 09:05');
    // Neighbours across local midnight: the day is the viewer's, whatever date the two moments have in UTC.
    assert.equal(whenLabel(local('2026-10-16T23:30:00'), new Date('2026-10-17T00:30:00')), '16 Oct at 23:30');
    assert.equal(whenLabel(local('2026-10-17T00:30:00'), new Date('2026-10-17T23:30:00')), 'today at 00:30');
    assert.equal(whenLabel('', NOW), '');
});

test('places keep server order under their five groups; an absent place is omitted; unknown is never zero', () => {
    const rows = placeRows(count(), 7);
    assert.deepEqual(rows.map((row) => row.id), ['model_calls', 'engine', 'task_results', 'archives', 'work_folders', 'working_copies', 'app_state', 'program']);
    assert.equal(rows.find((row) => row.id === 'work_folders').why, 'Removed by the app’s own cleanup 7 days after a task finishes.');
    assert.equal(rows.find((row) => row.id === 'app_state').bytes, null);
    assert.equal(rows.find((row) => row.id === 'working_copies').otherDisk, true);
    assert.match(rows.find((row) => row.id === 'engine').split, /^Run history 76 GB · Account data 59 GB · Engine files 11 GB$/);
    // The split reads its two parts by name, wherever the server ranks them among the listed parts.
    const ranked = [...Array(8)].map((_, index) => ({ name: `copy-${index}`, bytes: 1 * GB, files: 1 }));
    const engine = place('engine', 'engine', 146 * GB, { parts: [...ranked, { name: 'profiles', bytes: 59 * GB, files: 1 }, { name: 'projects', bytes: 76 * GB, files: 1 }] });
    assert.match(placeRows(count({ places: [engine] }), 7)[0].split, /^Run history 76 GB · Account data 59 GB · Engine files 11 GB$/);
    const groups = groupRows(rows);
    assert.deepEqual(groups.map((group) => [group.id, group.bytes]), [
        ['records', 156 * GB], ['engine', 146 * GB], ['work', 64 * GB], ['temporary', 34 * GB], ['other', 0.4 * GB],
    ]);
    assert.match(rows.find((row) => row.id === 'working_copies').why, /Removed 7 days after they were made, once their task has finished, their work is saved and you have not asked to keep them\.$/);
    // A group whose only member could not be listed has no size, never zero.
    const unknownOnly = groupRows(placeRows(count({ places: [place('app_state', 'other', null, { unreadable: 1 })] }), 7));
    assert.deepEqual(unknownOnly.map((group) => [group.id, group.bytes]), [['other', null]]);
    const { places: html } = renderStorage(response({ count: count({ places: [place('app_state', 'other', null, { unreadable: 1 })] }) }), { now: NOW });
    assert.match(html, /storage-folder-fold[\s\S]*storage-place-size is-unknown"[^>]*>unknown<\/span>/);
    assert.doesNotMatch(html, /0 bytes/);
    assert.deepEqual(barSegments(count({ places: [place('app_state', 'other', null, { unreadable: 1 })] })), []);
});

test('the live region carries one sentence per phase, never the progress figures', () => {
    const tray = { checked: new Set(), dismissed: false };
    assert.equal(announceSentence(null), '');
    assert.equal(announceSentence(response(), { now: NOW }), 'Not counted yet.');
    assert.equal(announceSentence(response({ count: count() }), { now: NOW }), 'Ouroboros uses 400 GB.');
    const early = announceSentence(response({ counting: counting() }), { now: NOW });
    const later = announceSentence(response({ counting: counting({ current: 'profiles', bytes: 190 * GB, places_done: 2 }) }), { now: NOW });
    assert.equal(early, 'Measuring. You can leave this tab.');
    assert.equal(later, early, 'a second of progress changes nothing a screen reader hears');
    assert.match(announceSentence(response({ count: count(), error: { at: 'x', message: 'Stopped before it finished.', stopped: true } }), { now: NOW }), /^Stopped before it finished\. Showing the count from today at 15:40\.$/);
    assert.equal(announceSentence(response({ count: count(), free: { ...free, state: 'listing', total: 3 } }), { now: NOW, tray }), 'Ouroboros uses 400 GB. Checking for files to remove. Nothing is removed.');
    assert.equal(announceSentence(response({ count: count(), free: { ...free, state: 'running', total: 3, run: {} } }), { now: NOW, tray }), 'Ouroboros uses 400 GB. Removing. You can leave this tab.');
    const sizing = { ...free, state: 'measuring', plan: 'p', revision: 0, total: 9, pool: { count: 9, bytes: null, bytes_complete: false, kinds: {}, excluded: [] } };
    assert.equal(announceSentence(response({ count: count(), free: sizing }), { now: NOW, tray }), 'Ouroboros uses 400 GB. Counting sizes. Nothing is removed.');
    assert.equal(announceSentence(response({ count: count(), free: { ...sizing, done: 4 } }), { now: NOW, tray: { ...tray, dismissed: true } }),
        'Ouroboros uses 400 GB. Counting sizes. Nothing is removed.', 'a count is heard even on a dismissed list, without its figures');
    assert.equal(announceSentence(response({ free: sizing }), { now: NOW, tray: { ...tray, postUnknown: 'Remove' } }),
        'Not counted yet. The answer to Remove was lost. It may still start, so nothing is sent again from this list. When the count ends or is stopped, a new list can be checked. Counting sizes. Nothing is removed.',
        'nothing heard asks for a check the count holds back');
    const stopped = (run) => announceSentence(response({ free: { ...free, state: 'stopped', plan: 'p', run: { stopped: true, not_started: 4, kept: [], ...run } } }), { now: NOW, tray });
    assert.equal(stopped({ removed: 1, deleting: 2 }), 'Not counted yet. Removal stopped; some items are still being deleted. 4 were not started and stay as they were.');
    assert.equal(stopped({ removed: 2, deleting: 1 }), stopped({ removed: 1, deleting: 2 }), 'a deletion that ends changes nothing heard until the last');
    assert.equal(stopped({ removed: 3, deleting: 0 }), 'Not counted yet. Removed 3 items, then stopped. 4 were not started and stay as they were.');
    const unconfirmed = { ...free, state: 'stopped', plan: 'p', stop: { operation: 'o', phase: 'running', state: 'exit_unconfirmed' }, run: { stopped: true, removed: 3, not_started: 4, kept: [] } };
    assert.equal(announceSentence(response({ free: unconfirmed }), { now: NOW, tray }),
        'Not counted yet. A cleanup command may still be running after Stop. Check what was removed before trying again. Removed 3 items before Stop. 4 were not started and stay as they were.', 'the run\'s unconfirmed exit is heard once, never "Nothing was removed"');
    const ready = { ...free, state: 'ready', plan: 'p', pool: { count: 9, bytes: 1, bytes_complete: true, kinds: {}, excluded: [] } };
    assert.equal(announceSentence(response({ free: ready }), { now: NOW, tray }), 'Not counted yet. 9 items ready to remove.');
    const failedRun = { ...free, state: 'failed', plan: 'p', run: { removed: 2, failed: 1, error: 'OSError', kept: [] } };
    assert.equal(announceSentence(response({ free: failedRun }), { now: NOW, tray }), 'Not counted yet. Freeing stopped: OSError. 1 could not be deleted. Removed 2 items.', 'what went wrong is heard first');
    assert.equal(announceSentence(response({ free: { ...free, state: 'failed', error: 'x' } }), { now: NOW, tray }), 'Not counted yet. Temporary space could not be listed. Nothing was removed.');
    assert.equal(announceSentence(response(), { readFailed: true, now: NOW }), 'Storage status could not be read. Not counted yet.');
    assert.equal(renderStorage(response({ counting: counting() }), { now: NOW }).announce, early);
});

test('the bar exists only for a finished count, its five shares sum to 100 and stay while a new count runs', () => {
    assert.deepEqual(barSegments(null), []);
    const segments = barSegments(count());
    assert.deepEqual(segments.map((segment) => segment.group), ['records', 'engine', 'work', 'temporary', 'other']);
    assert.equal(Math.round(segments.reduce((sum, segment) => sum + segment.share, 0)), 100);
    const never = renderStorage(response(), { now: NOW });
    assert.equal(never.places, '', 'no bar and no list before a finished count');
    assert.equal(renderStorage(response({ counting: counting() }), { now: NOW }).places, '', 'a first count sums nothing into a headline');
    const counted = renderStorage(response({ count: count() }), { now: NOW });
    assert.match(counted.bar, /class="storage-bar" role="img" aria-label="Share of each group; sizes are listed below"/);
    assert.equal((counted.bar.match(/storage-bar-seg/g) || []).length, 5);
    assert.doesNotMatch(counted.places, /is-unmeasured|title=/);
    const recount = renderStorage(response({ count: count(), counting: counting() }), { now: NOW });
    assert.equal(recount.places, counted.places, 'the saved bar and list stay exactly as they were');
    const stopped = renderStorage(response({ count: count(), error: { at: 'x', message: 'Stopped before it finished.', stopped: true } }), { now: NOW });
    assert.equal(stopped.places, counted.places);
});

test('the footprint leads, free disk is secondary, every folder opens independently', () => {
    const view = renderStorage(response({ count: count({ unreadable: 12, growth_flag: 'unreadable' }) }), { now: NOW });
    assert.match(view.summary, /Space used by Ouroboros[\s\S]*storage-total"[^>]*>400 GB</);
    // The count's age and its growth are the hero's own lines; how it was taken is said once, in its Details (U068).
    assert.match(view.summary, /Counted today at 15:40<\/p>[\s\S]*>\+52 GB since [^<]+<\/p>/);
    assert.doesNotMatch(view.summary, /could not be read|[Tt]ook /, 'the caveat and how long it took leave the main view');
    assert.match(view.facts, /Took 19 min\.[\s\S]*12 items could not be read\./);
    assert.equal((view.facts.match(/could not be read/g) || []).length, 1, 'the caveat is said once');
    assert.doesNotMatch(view.summary, /Free on this disk|170 GB/);
    assert.match(view.places, /This disk: 170 GB free of 4.0 TB · read/);
    assert.equal('auto' in view, false, 'how long finished work is kept is the Cleanup row of dashboard_settings.test.js');
    assert.deepEqual(view.measure, { label: 'Refresh sizes', busy: false });
    const rows = [...view.places.matchAll(/data-storage-place="([^"]+)"/g)].map((match) => match[1]);
    assert.equal(new Set(rows).size, 8);
    // Each folder is the shared disclosure (its caret leads the row and turns as it opens), and every one starts closed:
    // the rendered details read by selector, whatever order their attributes come in.
    const rendered = new NodeStub();
    rendered.innerHTML = view.places;
    const folds = rendered.querySelectorAll('.storage-folder-fold');
    assert.equal(folds.length, 8);
    assert.ok(folds.every((fold) => fold.tagName === 'details' && fold.classList.contains('ui-disclosure')), 'a folder draws no caret of its own');
    assert.ok(folds.every((fold) => !fold.hasAttribute('open')), 'every folder starts closed');
    const unknown = renderStorage(response({ count: count(), volume: { free_bytes: null } }), { now: NOW });
    assert.match(unknown.places, /Free space on this disk could not be read/);
    assert.match(renderStorage(response({ count: count({ growth_bytes: 0 }) }), { now: NOW }).summary, /No change since/);
    // An older count says how old it is; the earlier count's unreadable items alone still qualify the growth.
    const older = renderStorage(response({ count: count({ unreadable: 0, growth_flag: 'unreadable' }) }), { now: new Date('2026-10-23T12:00:00') });
    assert.match(older.summary, />Counted 17 Oct — 6 days ago</);
    // An hour before local midnight is yesterday's count, whatever date UTC gives the two moments.
    const lastNight = count({ finished_at: local('2026-10-16T23:30:00') });
    assert.match(renderStorage(response({ count: lastNight }), { now: new Date('2026-10-17T00:30:00') }).summary, />Counted 16 Oct — 1 day ago</);
    assert.match(older.facts, /Some items could not be read, so the growth is approximate\./);
    assert.equal(renderStorage(response({ count: count({ duration_seconds: undefined }) }), { now: NOW }).facts, '', 'nothing to say draws no Details');
    assert.match(renderStorage(response({ count: count({ growth_bytes: -3 * GB }) }), { now: NOW }).summary, /−3.0 GB since/);
});

test('rows carry their size, growth, reason and the largest parts; growth never shows for a missing or zero delta', () => {
    const { places } = renderStorage(response({ count: count() }), { now: NOW });
    const row = (id) => places.split(/(?=data-storage-place=")/).find((chunk) => chunk.startsWith(`data-storage-place="${id}"`));
    assert.match(row('model_calls'), /156 GB[\s\S]*\+20 GB[\s\S]*The exact prompts and answers behind every decision\. Kept; this screen cannot delete them\./);
    assert.match(row('model_calls'), /<summary[^>]*><span class="ui-caret" aria-hidden="true"><\/span>Largest parts<\/summary>[\s\S]*blobs[\s\S]*151 GB[\s\S]*and 3 more, 2\.0 GB/);
    assert.match(row('engine'), /Run history 76 GB · Account data 59 GB · Engine files 11 GB/);
    assert.match(row('archives'), /16 GB/);
    assert.doesNotMatch(row('archives'), /\+0|−0/);
    assert.match(row('working_copies'), /on another disk/);
    assert.match(row('app_state'), /storage-place-size is-unknown"[^>]*>unknown<\/span>[\s\S]*Could not be read\./);
    assert.match(row('program'), /Ouroboros program[\s\S]*The installed app and its history\. Updated by the app\./);
    assert.doesNotMatch(places, AVOIDED);
    assert.doesNotMatch(renderStorage(response({ count: count() }), { now: NOW }).summary, AVOIDED);
});

test('a work folder whose default could not be chosen stays listed as unknown with the server\'s reason', () => {
    const reason = 'the default projects folder is undecided: this data root\'s work-root basis is unknown. Set OUROBOROS_SUBAGENT_PROJECTS_ROOT to the folder to use; nothing was created or moved.';
    const undecided = place('project_folders', 'work', null, { roots: [], unreadable: 1, logical_bytes: 0, files: 0, undecided: reason });
    const saved = count({ unreadable: 1, places: [place('task_results', 'work', 48 * GB), undecided] });
    assert.deepEqual(placeRows(saved, 7).map((row) => [row.id, row.bytes]), [['task_results', 48 * GB], ['project_folders', null]]);
    const view = renderStorage(response({ count: saved }), { now: NOW });
    const row = view.places.split(/(?=data-storage-place=")/).find((chunk) => chunk.startsWith('data-storage-place="project_folders"'));
    assert.match(row, /storage-place-size is-unknown"[^>]*>unknown<\/span>[\s\S]*Your project files\. Not deleted here\. · Not counted: the default projects folder is undecided/);
    assert.match(row, /Set OUROBOROS_SUBAGENT_PROJECTS_ROOT to the folder to use/);
    assert.doesNotMatch(row, /Could not be read\.|0 bytes/);
    assert.match(view.facts, /1 item could not be read\./);
});

test('a running count shows its progress sentence, Stop and the measure action busy; a first count lists finished places', () => {
    const first = renderStorage(response({ counting: counting() }), { now: NOW });
    assert.match(first.summary, /Not measured yet/);
    assert.match(first.summary, /Not measured yet/);
    assert.match(first.status, /Measuring Agent engine · projects · 182 GB so far · 2 of 12 places\. You can leave this tab\./);
    // The work that runs now is the shared moving mark in the line's ink (web/modules/status_mark.js).
    assert.match(first.status, /<p class="storage-progress"[^>]*><span class="status-mark" aria-hidden="true" data-shape="moving" data-hue="ink"><i><\/i><i><\/i><i><\/i><\/span><span>Measuring/);
    assert.doesNotMatch(first.status, /chat-live-typing/);
    assert.match(first.status, /storage-measured[\s\S]*Model call records<\/span><span[^>]*>156 GB/);
    assert.deepEqual(first.measure, { label: 'Measuring…', busy: true });
    assert.equal(first.stop, true);
    const recount = renderStorage(response({ count: count(), counting: counting() }), { now: NOW });
    assert.match(recount.summary, /400 GB/);
    assert.match(recount.status, /Measuring Agent engine[\s\S]*storage-measured[\s\S]*Model call records[\s\S]*156 GB/,
        'a repeat count lists its places too, under the saved count');
    assert.doesNotMatch(recount.status, /400 GB|since/, 'the saved total and its growth stay out of the new slice');
    assert.deepEqual(renderStorage(response(), { pending: true }).measure, { label: 'Measuring…', busy: true });
});

test('a first look lists each folder on its own as it answers, marked and never summed; the count takes its row', () => {
    const look = counting({ place: 'first_look', current: 'archives', places_done: 0, bytes: 0, files: 0, done: [],
        glance: [{ name: 'task_results', bytes: 0.83 * GB, files: 4, unreadable: 0 },
            { name: 'app_state', bytes: 2.1 * GB, files: 9, unreadable: 3 }, { name: 'later_place', bytes: 1, files: 1, unreadable: 0 }] });
    const first = renderStorage(response({ counting: look }), { now: NOW });
    assert.match(first.status, /First look at Archives\. You can leave this tab\./);
    assert.doesNotMatch(first.status, /so far|of 12 places/, 'nothing is counted while the look runs');
    assert.match(first.status, /data-place="task_results" data-first-look>\s*<span[^>]*>Task results and files · first look<\/span><span[^>]*>830 MB/);
    assert.match(first.status, /App state · first look · some items could not be read<\/span><span[^>]*>2\.1 GB/);
    assert.doesNotMatch(first.status, /later_place/, 'a place this page cannot name is left out');
    assert.match(first.status, /First look: each folder on its own, so a file two folders share counts in both and these sizes do not add up\./);
    const counted = counting({ place: 'archives', current: '', places_done: 3, bytes: 1.5 * GB, glance: look.glance,
        done: [{ name: 'model_calls', bytes: 1.2 * GB, files: 9, unreadable: 0 }, { name: 'task_results', bytes: 0.3 * GB, files: 4, unreadable: 0 }] });
    const order = [...renderStorage(response({ count: count(), counting: counted }), { now: NOW }).status.matchAll(/data-place="(\w+)"( data-first-look)?/g)]
        .map(([, name, marked]) => `${name}${marked ? '*' : ''}`);
    assert.deepEqual(order, ['task_results', 'app_state*', 'model_calls'], 'a counted place takes its first-look row in place');
    assert.match(renderStorage(response({ counting: counted }), { now: NOW }).status, /task_results">\s*<span[^>]*>Task results and files<\/span><span[^>]*>300 MB/);
    const plain = renderStorage(response({ counting: counting() }), { now: NOW }).status;
    assert.doesNotMatch(plain, /first look|do not add up/, 'counted places alone carry no first-look words');
    assert.match(renderStorage(response({ counting: counting({ place: '', current: '' }) }), { now: NOW }).status,
        /<span>Measuring\. You can leave this tab\.<\/span>/, 'before the child names a place');
    assert.match(renderStorage(response({ counting: counted }), { now: NOW }).status,
        /<span>Measuring Archives · 1\.5 GB so far · 4 of 12 places\. You can leave this tab\.<\/span>/, 'as a place starts');
});

test('a look its turn ended shows what it read as not finished, in a plain size, until the count takes its row', () => {
    const cut = { name: 'archives', bytes: 16 * GB, files: 3, unreadable: 0, partial: true };
    const look = counting({ place: 'first_look', current: 'engine', places_done: 0, bytes: 0, files: 0, done: [],
        glance: [cut, { name: 'app_state', bytes: 2.1 * GB, files: 9, unreadable: 3, partial: true }] });
    const view = renderStorage(response({ counting: look }), { now: NOW });
    assert.match(view.status, /data-place="archives" data-first-look>\s*<span[^>]*>Archives · first look · not finished<\/span><span[^>]*>16 GB<\/span>/);
    assert.match(view.status, /App state · first look · not finished · some items could not be read<\/span><span[^>]*>2\.1 GB</);
    assert.doesNotMatch(view.status, AVOIDED, 'a floor is said in words, never as a bound or a sign');
    const counted = renderStorage(response({ counting: counting({ glance: [cut], done: [{ name: 'archives', bytes: 17 * GB, files: 4, unreadable: 0 }] }) }), { now: NOW });
    assert.match(counted.status, /data-place="archives">\s*<span[^>]*>Archives<\/span><span[^>]*>17 GB/);
    assert.doesNotMatch(counted.status, /not finished/, 'the count reads the place whole');
    const attempt = { started_at: local('2026-10-17T16:05:10'), basis: 'allocated', glance: [cut], done: [] };
    const stopped = renderStorage(response({ count: count(), attempt, error: { at: 'x', message: 'Stopped before it finished.', stopped: true } }), { now: NOW });
    assert.match(stopped.status, /before it stopped:[\s\S]*Archives · first look · not finished<\/span><span[^>]*>16 GB/);
});

test('past its places a count adds only its progress: the saved count above holds them, its file sizes said once', () => {
    const SIZES = /File sizes, not the space they take on disk\./g;
    for (const basis of ['allocated', 'logical']) {
        const outside = counting({ place: 'deleted_projects', current: 'Old project', places_done: 12, bytes: 3 * GB, basis,
            glance: [{ name: 'archives', bytes: 16 * GB, files: 3, unreadable: 0 }] });
        const view = renderStorage(response({ count: count({ basis }), counting: outside }), { now: NOW });
        assert.match(view.status, /^<p class="storage-progress"[\s\S]*?<span>Measuring folders of deleted projects outside these places · Old project · 3\.0 GB so far\. You can leave this tab\.<\/span><\/p>$/,
            `${basis}: the progress line alone`);
        assert.doesNotMatch(view.status, /storage-measured|first look|Model call records/, `${basis}: the saved places are not listed again`);
        const said = (view.summaryMeta + view.status + view.bar + view.places).match(SIZES) || [];
        assert.equal(said.length, basis === 'logical' ? 1 : 0, `${basis}: said by the hero alone`);
    }
    // Its places saved under its own start while its child has not exited: the count above is this one.
    const saving = counting({ place: '', current: '', places_done: 12, glance: [{ name: 'archives', bytes: 16 * GB, files: 3, unreadable: 0 }] });
    const view = renderStorage(response({ count: count({ started_at: saving.started_at }), counting: saving }), { now: NOW });
    assert.match(view.status, /^<p class="storage-progress"[\s\S]*?<span>Measuring\. You can leave this tab\.<\/span><\/p>$/);
    assert.match(renderStorage(response({ count: count(), counting: saving }), { now: NOW }).status, /storage-measured[\s\S]*Model call records/,
        'beside the count it followed, its rows stay');
});

test('a measured row wraps its long name, never its size', () => {
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
    const rule = css.match(/\.storage-measured > li > :last-child \{([^}]*)\}/);
    assert.ok(rule, 'the size, the last of a measured row\'s two spans, keeps its own rule');
    assert.match(rule[1], /flex-shrink: 0;/);
    assert.match(rule[1], /white-space: nowrap;/);
    const { status } = renderStorage(response({ counting: counting() }), { now: NOW });
    assert.match(status, /<li data-place="model_calls">\s*<span[^>]*>Model call records<\/span><span data-i18n-fmt="storage\.size">156 GB<\/span><\/li>/,
        'the size is that last span');
});

test('an unfinished count that followed the saved one shows what it measured under its own start, apart from the saved count', () => {
    const attempt = { started_at: local('2026-10-17T16:05:10'), basis: 'allocated',
        glance: [{ name: 'archives', bytes: 16 * GB, files: 3, unreadable: 0 }], done: [{ name: 'model_calls', bytes: 157 * GB, files: 9, unreadable: 0 }] };
    const stopped = renderStorage(response({ count: count(), attempt, error: { at: 'x', message: 'Stopped before it finished.', stopped: true } }), { now: NOW });
    assert.match(stopped.summary, /400 GB/);
    assert.match(stopped.status, /Stopped before it finished\. Showing the count from today at 15:40\.[\s\S]*Measured by the count started today at 16:05 before it stopped:[\s\S]*Archives · first look<\/span><span[^>]*>16 GB[\s\S]*Model call records<\/span><span[^>]*>157 GB/);
    const restarted = renderStorage(response({ attempt }), { now: NOW });  // after a restart the server holds no error
    assert.match(restarted.status, /Measuring reads file sizes only[\s\S]*Measured by the count started today at 16:05 before it stopped:/);
    assert.equal(restarted.measure.label, 'Measure sizes');
    assert.match(restarted.summary, /Not measured yet/, 'an unfinished count is never a total');
    assert.doesNotMatch(renderStorage(response({ count: count(), counting: counting(), attempt }), { now: NOW }).status, /before it stopped/);
});

test('rows the disk refused say beside them, live or stopped, that a restart loses them; kept rows say nothing', () => {
    const LOST = /These sizes could not be saved on disk, so a restart loses them\./;
    const attempt = { started_at: local('2026-10-17T16:05:10'), basis: 'allocated', glance: [], done: [{ name: 'model_calls', bytes: 157 * GB, files: 9, unreadable: 0 }] };
    const stopped = { at: 'x', message: 'Stopped before it finished.', stopped: true };
    const live = renderStorage(response({ count: count(), counting: counting({ kept: false }) }), { now: NOW }).status;
    assert.match(live, /Model call records<\/span><span[^>]*>156 GB<\/span><\/li><\/ul><p class="storage-meta"[^>]*>These sizes could not be saved/);
    assert.match(renderStorage(response({ count: count(), attempt: { ...attempt, kept: false }, error: stopped }), { now: NOW }).status,
        /before it stopped:[\s\S]*157 GB<\/span><\/li><\/ul><p class="storage-meta"[^>]*>These sizes could not be saved on disk, so a restart loses them\./);
    assert.doesNotMatch(renderStorage(response({ count: count(), counting: counting() }), { now: NOW }).status, LOST);
    assert.doesNotMatch(renderStorage(response({ count: count(), attempt, error: stopped }), { now: NOW }).status, LOST);
    assert.doesNotMatch(renderStorage(response({ counting: counting({ kept: false, done: [] }) }), { now: NOW }).status, LOST,
        'no rows, nothing to lose');
});

test('file sizes are said only for a logical basis, in the block whose figures they are; a stated allocated or no basis says nothing new', () => {
    const SIZES = /File sizes, not the space they take on disk\./g;
    const said = (html) => (html.match(SIZES) || []).length;
    const stoppedError = { at: 'x', message: 'Stopped before it finished.', stopped: true };
    const attempt = { started_at: local('2026-10-17T16:05:10'), basis: 'logical', done: [],
        glance: [{ name: 'archives', bytes: 16 * GB, files: 3, unreadable: 2 }] };
    const first = renderStorage(response({ count: count({ basis: 'logical', unreadable: 2 }) }), { now: NOW });
    assert.equal(first.value, '400 GB', 'the figure stays the count\'s total, nothing minted into it');
    assert.match(first.summaryMeta, /^<p class="dashboard-hero-meta"[^>]*>File sizes, not the space they take on disk\.<\/p>/);
    assert.match(first.facts, /2 items could not be read\./, 'a floor stays a floor');
    assert.equal(first.announce, 'Ouroboros uses 400 GB. File sizes, not the space they take on disk.');
    assert.equal(said(first.status + first.bar + first.places), 0, 'said once, by the hero');
    const fresh = renderStorage(response({ count: count(), counting: counting({ basis: 'logical' }) }), { now: NOW });
    assert.equal(said(fresh.summaryMeta), 0, 'the saved allocated count keeps its own words');
    assert.match(fresh.status, /182 GB so far[\s\S]*Model call records<\/span><span[^>]*>156 GB[\s\S]*File sizes, not the space/);
    assert.equal(said(fresh.status), 1);
    const back = renderStorage(response({ count: count({ basis: 'logical' }), counting: counting() }), { now: NOW });
    assert.equal(said(back.summaryMeta), 1);
    assert.equal(said(back.status), 0, 'an allocated count running beside it says nothing new');
    const stopped = renderStorage(response({ count: count(), attempt, error: stoppedError }), { now: NOW });
    assert.match(stopped.status, /before it stopped:[\s\S]*Archives · first look · some items could not be read<\/span><span[^>]*>16 GB[\s\S]*File sizes, not the space/);
    assert.equal(said(stopped.summaryMeta + stopped.announce), 0);
    for (const view of [renderStorage(response({ counting: counting({ basis: 'logical' }) }), { now: NOW }),
        renderStorage(response({ attempt }), { now: NOW })]) {  // no full total: nothing stands as one
        assert.equal(view.value, 'Not measured yet');
        assert.equal(said(view.summaryMeta), 0);
        assert.equal(said(view.status), 1);
    }
    assert.equal(said(renderStorage(null, { readFailed: true }).summary), 0);
    const unstated = ({ basis, ...rest }) => rest;
    for (const shown of [{ count: count(), counting: counting() }, { count: count(), attempt: { ...attempt, basis: 'allocated' }, error: stoppedError }]) {
        const missing = Object.fromEntries(Object.entries(shown).map(([key, value]) => [key, key === 'error' ? value : unstated(value)]));
        assert.deepEqual(renderStorage(response(missing), { now: NOW }), renderStorage(response(shown), { now: NOW }), 'a missing basis is never logical');
        assert.equal(said(Object.values(renderStorage(response(shown), { now: NOW })).join('')), 0);
    }
});

test('a stopped or failed count never replaces the saved one and says so; a first failure reads "Could not be counted"', () => {
    const stopped = renderStorage(response({ count: count(), error: { at: 'x', message: 'Stopped before it finished.', stopped: true } }), { now: NOW });
    assert.match(stopped.summary, /400 GB/);
    assert.match(stopped.status, /data-tone="warn"[^>]*>Stopped before it finished\. Showing the count from today at 15:40\./);
    assert.equal(stopped.measure.label, 'Refresh sizes');
    const failed = renderStorage(response({ count: count(), error: { at: 'x', message: 'The count failed: OSError.', stopped: false } }), { now: NOW });
    assert.match(failed.status, /This count stopped: The count failed: OSError\. Showing the count from today/);
    const nothing = renderStorage(response({ error: { at: 'x', message: 'The data folder could not be found.', stopped: false } }), { now: NOW });
    assert.match(nothing.status, /This count stopped: The data folder could not be found\./);
    assert.equal(nothing.measure.label, 'Try again');
    const stoppedFirst = renderStorage(response({ error: { at: 'x', message: 'Stopped before it finished.', stopped: true } }), { now: NOW });
    assert.match(stoppedFirst.status, /Stopped before it finished\.</);
    assert.equal(stoppedFirst.measure.label, 'Measure sizes');
    assert.equal(storageState(null), 'loading');
    assert.equal(storageState(response()), 'never');
    assert.equal(storageState(response({ counting: counting() })), 'counting');
});

test('before any count the empty state names what Measure does; a failed read keeps the last answer', () => {
    const never = renderStorage(response(), { now: NOW });
    assert.match(never.status, /Measuring reads file sizes only and changes nothing\. It can take a while on a large data folder\./);
    assert.deepEqual(never.measure, { label: 'Measure sizes', busy: false });
    assert.match(never.summary, /<p class="storage-meta storage-disk" data-i18n-fmt="storage\.disk">This disk: 170 GB free of 4\.0 TB/, 'the free space shows before a first count');
    assert.match(renderStorage(response({ count: count() }), { now: NOW }).summary, /^(?![\s\S]*storage-disk)/, 'with a count the disk line stands under the folders');
    assert.match(renderStorage(response({ count: count() }), { now: NOW }).places, /storage-disk/);
    assert.match(renderStorage(null).summary, /Loading…/);
    assert.match(renderStorage(null, { readFailed: true }).summary, /Could not be read/);
    const stale = renderStorage(response({ count: count() }), { readFailed: true, now: NOW });
    assert.match(stale.summary, /400 GB[\s\S]*Storage status could not be read\. Showing the last answer\./);
});

test('the door is offered whenever an answer exists at rest, before any count too; a phase of the flow holds it back', () => {
    const never = renderStorage(response(), { now: NOW });
    assert.equal(never.door, true);
    // Before a check the tray says what a check is for in a sentence; the figure slot waits for a real size (U070).
    assert.match(never.tray, /<p class="storage-tray-text">See what finished work can be removed\.<\/p>/);
    assert.doesNotMatch(never.tray, /storage-cleanup-amount|Can be removed/);
    assert.equal(renderStorage(null).tray, '');
    assert.equal(renderStorage(null).door, false);
    const listing = renderStorage(response({ count: count(), free: { ...free, state: 'listing', plan: 'p', total: 3 } }), { now: NOW });
    assert.equal(listing.door, false);
    assert.match(listing.tray, /Checking for files to remove/);
    assert.doesNotMatch(listing.tray, AVOIDED);
    const dismissed = renderStorage(response({ free: { ...free, state: 'done', plan: 'p', run: { removed: 1, kept: [] } } }), { now: NOW, tray: { checked: new Set(), dismissed: true } });
    assert.equal(dismissed.door, true);
    assert.match(dismissed.tray, /<p class="storage-tray-text">Not checked since the last removal\.<\/p>/);
});

test('titles and accessible names are fixed chrome: no size or name is minted per count', () => {
    // The language overlay translates every title and aria-label by its English text, so a value
    // that changes with the count would be a new miss each time.
    const attributes = (view) => [...(view.summary + view.status + view.bar + view.places).matchAll(/\s(title|aria-label)="([^"]*)"/g)].map(([, name, value]) => `${name}=${value}`);
    const small = attributes(renderStorage(response({ count: count() }), { now: NOW }));
    const large = attributes(renderStorage(response({ count: count({ bytes: 9e12, places: count().places.map((row) => ({ ...row, bytes: row.bytes === null ? null : row.bytes * 23 })) }) }), { now: NOW }));
    assert.deepEqual(small, ['aria-label=Share of each group; sizes are listed below', 'aria-label=Groups of the bar']);
    assert.deepEqual(large, small);
    assert.deepEqual(attributes(renderStorage(response({ count: count({ basis: 'logical' }), counting: counting({ basis: 'logical' }) }), { now: NOW })), small);
    for (const entry of small) assert.doesNotMatch(entry, /\d/, entry);
});

test('each place says who removes it and how its last pass or change ended, unknown never as zero', () => {
    const at = '2026-10-17T15:05:00Z';
    const held = [{ id: 'engine', state: 'held', at, freed_bytes: 2e9, held: 357, held_since: '2026-10-16T09:00:00Z', errors: 0, first_error: null }];
    assert.equal(removerLine(held, NOW), `Removed by engine retention · last pass ${whenLabel(at, NOW)} · 2.0 GB freed · `
        + `holding 357 folders since ${whenLabel('2026-10-16T09:00:00Z', NOW)}`);
    const failed = [{ id: 'engine', state: 'failed', at, freed_bytes: 0, held: 0, errors: 2, first_error: 'upload prune threw' }];
    assert.equal(removerLine(failed, NOW), `Removed by engine retention · last pass ${whenLabel(at, NOW)} failed · 0 bytes freed · 2 errors`);
    const heldNone = [{ id: 'engine', state: 'held', at, freed_bytes: 0, held: 0, errors: 0, first_error: null }];
    assert.equal(removerLine(heldNone, NOW), `Removed by engine retention · last pass ${whenLabel(at, NOW)} held · 0 bytes freed`,
        'a pass that held is said so though it held no folder');
    for (const [state, said] of [['unavailable', 'last pass unknown: the engine is not answering'],
        ['unsupported', 'last pass unknown: this engine does not report it'], ['none', 'no pass yet']]) {
        const line = removerLine([{ id: 'engine', state, at: null }], NOW);
        assert.equal(line, `Removed by engine retention · ${said}`);
        assert.doesNotMatch(line, /freed|\b0\b/, 'an unknown pass shows no amount');
    }
    const jobs = [
        { id: 'runtime_retirement', state: 'pending', at, last_error: { class: 'OSError', at } },
        { id: 'record_compression', state: 'done', at, compressed: 1204, saved_bytes: 2.1e9 },
        { id: 'custody_trash', state: 'done', at },
    ];
    assert.equal(removerLine(jobs, NOW), `Retirement: stopped by an error (OSError, ${whenLabel(at, NOW)}) · `
        + 'Compression: 1,204 files compressed, 2.1 GB saved · Deleting moved folders: done');
    assert.equal(removerLine([{ id: 'record_compression', state: 'unsupported', at }], NOW), 'Compression: not supported on this system');
    assert.equal(removerLine([{ id: 'record_compression', state: 'done', at, compressed: 3, saved_bytes: null }], NOW),
        'Compression: 3 files compressed', 'an unreported saving is left out, never zero');
    assert.equal(removerLine([{ id: 'record_compression', state: 'pending', at, compressed: 1204, saved_bytes: 2.1e9 }], NOW),
        'Compression: 1,204 files compressed, 2.1 GB saved, in progress', 'an unfinished pass is said as such');
    // Finished tasks' call records: before the version that starts it, while it runs, and what it left as it was.
    assert.equal(removerLine([{ id: 'call_records', state: 'never', at }], NOW), 'Compression: not run yet');
    assert.equal(removerLine([{ id: 'call_records', state: 'pending', at, holds: [], held: 0, compressed: 1204, saved_bytes: 2.1e9 }], NOW),
        'Compression: 1,204 finished tasks compressed, 2.1 GB saved, in progress');
    assert.equal(removerLine([{ id: 'call_records', state: 'done', at, compressed: 1, saved_bytes: 2.1e9, held: 1, held_since: at,
        holds: [{ class: 'record_unreadable', count: 1, since: at }] }], NOW),
    `Compression: 1 finished task compressed, 2.1 GB saved · holding 1 since ${whenLabel(at, NOW)}: 1 the record could not be read`);
    // A job's shared words: an error is what its line says, never done; an unreadable record is unknown, never zero.
    assert.equal(removerLine([{ id: 'runtime_retirement', state: 'never', at: null }], NOW), 'Retirement: not run yet');
    assert.equal(removerLine([{ id: 'runtime_retirement', state: 'done', at, last_error: { class: 'OSError', at } }], NOW),
        `Retirement: stopped by an error (OSError, ${whenLabel(at, NOW)})`, 'an error is never said as done');
    assert.equal(removerLine([{ id: 'runtime_retirement', state: 'unavailable', at: null }], NOW),
        'Retirement: unknown, its record could not be read');
    // Another job keeps its own rule: a throw leaves its state, and the error is what its line says.
    assert.equal(removerLine([{ id: 'record_compression', state: 'running', at, last_error: { class: 'OSError', at } }], NOW),
        `Compression: stopped by an error (OSError, ${whenLabel(at, NOW)})`);
    assert.equal(removerLine(undefined, NOW), '');

    const view = renderStorage(response({ count: count(), removers: { engine: held, app_state: jobs, model_calls: [] } }), { now: NOW });
    const engineRow = view.places.split('data-storage-place="engine"')[1].split('</li>')[0];
    assert.match(engineRow, /class="storage-place-remover"[^>]*>Removed by engine retention · last pass/);
    const appState = view.places.split('data-storage-place="app_state"')[1].split('</li>')[0];
    assert.match(appState, /storage-place-remover[^>]*>Retirement: stopped by an error/);
    const calls = view.places.split('data-storage-place="model_calls"')[1].split('</li>')[0];
    assert.doesNotMatch(calls, /storage-place-remover/, 'a place nothing removes carries no line');
    assert.doesNotMatch(view.places, /style=/);

    const planes = renderStorage(response({ count: count(), removers: {
        task_results: [{ id: 'record_compression', state: 'pending', at, compressed: 1204, saved_bytes: 2.1e9 }],
        app_state: [{ id: 'record_compression', state: 'pending', at, compressed: 3, saved_bytes: null }] } }), { now: NOW });
    const placeLine = (id) => planes.places.split(`data-storage-place="${id}"`)[1].split('</li>')[0];
    assert.match(placeLine('task_results'), /storage-place-remover[^>]*>Compression: 1,204 files compressed, 2\.1 GB saved, in progress</);
    assert.match(placeLine('app_state'), /storage-place-remover[^>]*>Compression: 3 files compressed, in progress</);
    assert.doesNotMatch(placeLine('app_state'), /1,204/, 'each place its own plane, never one total under two places');
});

test('Storage keeps a retirement error visible while retrying until the job reports recovery', () => {
    const pending = { id: 'runtime_retirement', state: 'pending', errors: 1, first_error: 'call_wire' };
    const line = (fact) => renderStorage(response({ count: count(), removers: { app_state: [fact] } }), { now: NOW })
        .places.split('data-storage-place="app_state"')[1].split('</li>')[0];
    assert.match(line(pending), /storage-place-remover[^>]*>Retirement: in progress · 1 error</);
    assert.match(line({ ...pending, errors: 2 }), /Retirement: in progress · 2 errors</);
    assert.equal((line({ ...pending, released: 2 }).match(/1 error/g) || []).length, 1);
    const stopped = line({ ...pending, last_error: { class: 'OSError', at: NOW.toISOString() } });
    assert.match(stopped, /Retirement: stopped by an error \(OSError/);
    assert.doesNotMatch(stopped, /in progress|1 error/);
    const recovered = line({ id: pending.id, state: 'done' });
    assert.match(recovered, /Retirement: done</);
    assert.doesNotMatch(recovered, /error/);
});

test('a retirer pass says what it released and what it holds, by typed reason since when; a place of scratch has words', () => {
    const at = '2026-11-05T09:00:00Z';
    const pass = [{ id: 'drive_settlement', state: 'done', at, released: 2, held: 3, held_since: '2026-11-04T09:00:00Z',
        holds: [{ class: 'task_live', count: 2, example: 'task-1', since: '2026-11-04T09:00:00Z' },
            { class: 'child_result_unadopted', count: 1, example: 'task-2', since: at }] }];
    assert.equal(removerLine(pass, NOW), `Work folder settlement: last change ${whenLabel(at, NOW)} · 2 released · `
        + `holding 3 since ${whenLabel('2026-11-04T09:00:00Z', NOW)}: 2 the task has a live owner, 1 the child result is not adopted yet`);
    const quiet = [{ id: 'session_scratch_release', state: 'done', at, released: 0, held: 0, holds: [] }];
    assert.equal(removerLine(quiet, NOW), `Scratch release: last change ${whenLabel(at, NOW)} · 0 released`, 'nothing held says so, never a fake hold');
    const unknownClass = [{ id: 'copy_retirement', state: 'done', at, released: 1, held: 1, held_since: at, holds: [{ class: 'some_new_reason', count: 1, example: '', since: at }] }];
    assert.match(removerLine(unknownClass, NOW), /holding 1 since .*: 1 some new reason$/, 'a class this client lacks words for is shown by its name');
    const withErrors = [{ id: 'engine_runtime_prune', state: 'done', at, released: 0, errors: 2, first_error: 'x' }];
    assert.equal(removerLine(withErrors, NOW), `Engine program copies: last change ${whenLabel(at, NOW)} · 0 released · 2 errors`);
    const upkeep = [{ id: 'body_git', state: 'failed', at, released: 0, errors: 1, first_error: 'x' }];
    assert.equal(removerLine(upkeep, NOW), `Git upkeep: last change ${whenLabel(at, NOW)} · 0 released · 1 error`);
    // A job that holds without counting what it released (the retirement job's closed gate, compression's log plane):
    // the count is said only where the fact carries it, never as a zero.
    // The gate keeps every task tree and service log unlisted: how many is unknown (`count: null`), said by its reason alone.
    const gate = [{ id: 'runtime_retirement', state: 'done', at, held: 0, held_since: at,
        holds: [{ class: 'source_recovery_pending', count: null, example: 'startup recovery report missing', since: at }] }];
    assert.equal(removerLine(gate, NOW), `Retirement: last change ${whenLabel(at, NOW)} · `
        + `held since ${whenLabel(at, NOW)}: startup recovery is not confirmed complete: old task folders and service logs are kept`);
    assert.doesNotMatch(removerLine(gate, NOW), /holding \d/, 'an unknown count is never said as a number');
    const logs = [{ id: 'record_compression', state: 'done', at, compressed: 1204, saved_bytes: 2.1e9, held: 37, held_since: at,
        holds: [{ class: 'prior_workers_unconfirmed', count: 37, example: 'events_20261101T000000.jsonl', since: at }] }];
    const held = `holding 37 since ${whenLabel(at, NOW)}: 37 closed log files waiting for the next app restart (the previous run’s background processes are not confirmed stopped)`;
    assert.equal(removerLine(logs, NOW), `Compression: 1,204 files compressed, 2.1 GB saved · ${held}`,
        'the log plane: its hold beside what it compressed and saved, with no released count');
    assert.equal(removerLine([{ ...logs[0], state: 'pending' }], NOW), `Compression: 1,204 files compressed, 2.1 GB saved, in progress · ${held}`,
        'an unfinished pass with a hold is said as such');
    assert.equal(removerLine([{ ...logs[0], state: 'pending', compressed: 0, saved_bytes: 0 }], NOW), `Compression: in progress · ${held}`,
        'an unfinished pass that compressed nothing here yet is in progress too, never just a date');
    for (const facts of [gate, logs]) assert.doesNotMatch(removerLine(facts, NOW), /released/);
    const rows = placeRows(count({ places: [{ id: 'session_scratch', group: 'temporary', roots: ['/var/tmp/obs-1'], present: true, same_volume: true,
        bytes: 5e8, logical_bytes: 5e8, files: 10, unreadable: 0, parts: [], rest: { count: 0, bytes: 0 } }] }), 7, { session_scratch: quiet }, NOW);
    assert.equal(rows[0].label, 'Session scratch');
    assert.match(rows[0].why, /Released by the app once their task or reviewer seat is over/);
    assert.match(rows[0].remover, /^Scratch release: last change/);
});

test('the places a count found reach the translator as templates: no finished line, no part\'s name', (t) => {
    const page = overlayPage(t, { entries: { 'Run history {size}': { text: 'История запусков {size}' } } });
    const named = place('app_state', 'other', 9 * GB, { parts: [{ name: 'Settings', bytes: GB, files: 1 }, { name: 'quill-notes', bytes: GB, files: 1 }] });
    const root = page.draw(renderStorage(response({ count: count({ places: [...count().places.slice(0, 2), named] }) }), { now: NOW }).places);
    assert.match(root.textContent, /История запусков 76 GB · Account data 59 GB/);
    assert.ok(root.querySelectorAll('.storage-parts-list span').length, 'its largest parts are drawn');
    assert.match(root.textContent, /Settings/, 'a folder may be called Settings');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill|История/i.test(key)), []);
    for (const words of ['Account data {size}', 'Largest parts', 'App state']) assert.ok(asked.includes(words), words);
});
