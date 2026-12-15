import assert from 'node:assert/strict';
import test from 'node:test';
import { CAUSES, EMPTY_LIST, MANUAL_ROWS, manualFacts, manualKnown, trayHtml } from '../modules/storage_free.js';
import { mayIncludePayloads, payloadConfirmCopy, payloadFacts, payloadKnown, payloadOf } from '../modules/storage_payloads.js';
import { renderConfirmDialogDetails } from '../modules/confirm_dialog.js';

globalThis.document = globalThis.document || {
    createElement: () => ({
        set textContent(value) {
            this.innerHTML = String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        },
    }),
};

const GB = 1e9;
const proposal = (id, overrides = {}) => ({
    id: `payload:${id}+payload-p1`, group: 'stored_payloads', kind: 'payload', name: `Compare sample catalogs ${id}`,
    path: `/data/task_results/artifacts/${id}`, task_id: id, bytes: 7.4 * GB, bytes_complete: true, eligible_after: null,
    reason: 'payload_offer', outcome: null, availability: 'manual_discard',
    manual: {
        not_proven_saved_count: 0, not_proven_saved_bytes: 0, not_proven_saved: [], omitted_count: 0, keeps_commits: false,
        payload_release: true, consequence: 'The sample snapshot cannot be measured again on the same bytes.',
        proposed_at: '2024-02-03T12:00:00Z', root_task_id: id,
        files: [{ path: 'delegated_runs/r/evidence/files/catalog.sqlite', bytes: 7.4 * GB, role: 'frozen copy of catalog.sqlite', loss: 'no rerun on the same bytes' }],
        retained: [{ role: 'report', path: 'delegated_runs/r/evidence/files/REPORT.md', bytes: 900 },
            { role: 'method', path: 'delegated_runs/r/evidence/files/measure.py', bytes: 400 }, { role: 'result', path: 'task_result', bytes: null }],
    },
    ...overrides,
});
const copy = (id) => ({ id: `plain:${id}`, group: 'working_copies', kind: 'working_copy', name: `Copy ${id}`, path: `/c/${id}`, task_id: id,
    bytes: 1 * GB, bytes_complete: true, eligible_after: null, reason: 'capture_unproven', outcome: null, availability: 'manual_discard',
    manual: { not_proven_saved_count: 1, not_proven_saved_bytes: 10, not_proven_saved: [{ path: 'a', bytes: 10 }], omitted_count: 0, keeps_commits: false } });
const free = (manual) => ({ state: 'ready', plan: 'p1', started_at: '2024-02-03T12:00:00Z', finished_at: null, done: 0, total: 0, groups: [],
    pool: { count: 0, bytes: 0, bytes_complete: true, kinds: {}, excluded: [{ reason: 'payload_offer', count: manual.payloads, manual_count: manual.payloads }], manual }, run: null, error: null });
const ui = (items, rest = {}) => ({ pool: EMPTY_LIST(), chosen: new Set(), checked: new Set(), dismissed: false, manualOpen: true, manualKind: 'payload',
    manual: { ...EMPTY_LIST(), items, total: items.length, complete: true, next: null, want: Infinity }, manualChosen: new Set(), payloadChosen: new Set(),
    manualShown: MANUAL_ROWS, ...rest });
// What each element marked KEY says, so a size is read where it is drawn rather than anywhere in the tray.
const said = (html, key) => [...html.matchAll(new RegExp(`data-i18n-fmt="${key.replaceAll('.', '\\.')}"[^>]*>([^<]*)<`, 'g'))].map((match) => match[1]);
const SHARED = 'Space shared with other files stays in use, so less may be freed.';
// A row as `view=excluded` and `view=outcomes` send it (`storage_free_view.entry`): no `manual`, only `kind` names a proposal.
const entryOf = ({ manual: _notSent, ...row }, rest = {}) => ({ ...row, ...rest });

test('a proposal is its own row in the decisions, apart from copies, and opens its own screen', () => {
    const door = trayHtml(free({ count: 2, bytes: 8.4 * GB, bytes_complete: true, retained: 0, payloads: 1 }), { ...ui([]), manualOpen: false });
    assert.match(door, /1 proposal to release heavy files of finished work[\s\S]*data-free-payload-open/);
    assert.match(door, /1 finished copy not verified saved[\s\S]*data-free-manual-open/);
});

test('Cleanup keeps proposal sizes inside their own screen before and after counting', () => {
    const offered = entryOf(proposal('t1'));  // its sizes here would be logical bytes under "Sizes are what the files take on disk"
    for (const revision of [0, 1]) {
        for (const mixed of [false, true]) {
            const ready = free({ count: mixed ? 2 : 1, bytes: (mixed && revision ? 8.4 : 7.4) * GB,
                bytes_complete: !mixed || revision > 0, retained: 0, payloads: 1 });
            ready.revision = revision;
            const ordinary = { id: 'folder', kind: 'work_folder', name: 'Finished work folder', path: '/work/folder',
                bytes: revision ? 2 * GB : null, bytes_complete: revision > 0 };
            if (mixed) {
                Object.assign(ready.pool, { count: 1, bytes: ordinary.bytes, bytes_complete: ordinary.bytes_complete });
                ready.pool.excluded.push({ reason: 'capture_unproven', count: 1, manual_count: 1 });
            }
            const html = trayHtml(ready, ui([], {
                manualOpen: false,
                pool: { ...EMPTY_LIST(), complete: true, items: mixed ? [ordinary] : [] },
                chosen: new Set(mixed ? [ordinary.id] : []),
                excluded: { ...EMPTY_LIST(), items: [offered] },
            }));
            const entry = html.match(/<li class="storage-decision-row">[^]*?<\/li>/g)
                .find((row) => row.includes('data-free-payload-open'));
            assert.match(entry, /1 proposal[^]*data-free-payload-open[^>]*>Choose files…</);
            assert.doesNotMatch(entry, /storage-decision-size/);
            assert.match(html, /data-free-excluded="payload_offer"[^]*Compare sample catalogs t1/);
            assert.doesNotMatch(html, /7\.4 GB|8\.4 GB/);
            assert.equal(html.includes('Sizes are what the files take on disk'), revision > 0);
            if (mixed) {
                assert.match(html, /data-free-manual-open/);
                assert.match(html, /data-free-go[^>]*>Remove 1 selected item</);
                assert.match(html, revision ? /Finished work folder[^]*?2\.0 GB/ : /data-free-measure[^>]*>Count sizes</);
            }
        }
    }
});

test('release progress and outcomes do not present logical bytes as a counted size', () => {
    const ready = free({ count: 1, bytes: 7.4 * GB, bytes_complete: true, retained: 0, payloads: 1 });
    const run = { groups: [], selected: 1, done: 1, removed: 1, removed_bytes: 7.4 * GB,
        bytes_complete: true, outcomes_ready: true };
    const outcome = entryOf(proposal('t1'), { reason: null, outcome: 'removed', cause: 'release_partial' });
    const shown = ui([], { outcomes: { ...EMPTY_LIST(), items: [outcome], total: 1 } });
    const running = trayHtml({ ...ready, state: 'running', run }, shown);
    assert.match(running, /Removing · 1 of 1[^]*data-free-stop[^>]*>Stop</);
    const done = trayHtml({ ...ready, state: 'done', run }, shown);
    assert.match(done, /Some files were left in place\.[^]*data-free-done[^>]*>Done</);
    assert.doesNotMatch(running + done, /counted size/);
    assert.doesNotMatch(running, /7\.4 GB/);
    assert.deepEqual(said(done, 'storage.free.payload.result'), ['Size of moved files: 7.4 GB'], 'the moved files\' own, labelled');
    assert.equal(done.match(/7\.4 GB/g).length, 1, 'nowhere else, bare or as a total');
    const ordinary = { ...run, groups: ['work_folders'], removed_bytes: 2 * GB };
    assert.match(trayHtml({ ...ready, state: 'done', run: ordinary }, ui([])), /Their counted size was 2\.0 GB/);
});

// After a Stop or a withdrawn proposal one task's proposals can end differently under its one title: each result row says
// its file size, labelled, from the row the server sends (no `manual`): where files went, theirs (`_settled`: the moved
// files' bytes, a partial release's too), where none went, the whole proposal's; a release still being handed over or a
// record not read may hold either, so it says none. A copy's row keeps its bare counted size.
test('each proposal of one task says its own labelled file size on the result', () => {
    const name = 'Compare sample catalogs';
    const row = (offer, outcome, bytes, rest = {}) => entryOf(proposal('t1', { id: `payload:t1+${offer}`, name, bytes }),
        { reason: null, outcome, ...rest });
    const table = [  // the row, the size it says ('' none), its words; in the server's order (`OUTCOME_ORDER`)
        [row('p6', 'failed', 3.3 * GB, { cause: 'other' }), 'File size 3.3 GB', 'Could not be deleted.'],
        [row('p5', 'stuck', 4.4 * GB), 'Size of moved files: 4.4 GB', 'Not deleted yet; the app retries'],
        [row('p2', 'kept', 2.8 * GB, { reason: 'changed', cause: 'changed' }), 'File size 2.8 GB', 'Kept: '],
        [row('p7', 'kept', 5.5 * GB, { reason: 'busy', cause: 'release_pending' }), '', 'Kept: released files are handed to deletion'],
        [row('p8', 'kept', 6.6 * GB, { reason: 'unreadable_record', cause: 'record_unreadable' }), '', 'Kept: the record could not be read.'],
        [row('p3', 'not_started', 2.8 * GB), 'File size 2.8 GB', 'Not started: left as it was.'],
        [row('p4', 'deleting', 1.2 * GB, { cause: 'release_partial' }), 'Size of moved files: 1.2 GB', 'Moved aside; still being deleted. Some files were left in place.'],
        [row('p1', 'removed', 26.4 * GB), 'Size of moved files: 26 GB', 'Removed.'],
    ];
    const items = [...table.map(([item]) => item), entryOf(copy('c1'), { reason: null, outcome: 'removed' })];
    assert.ok(items.every((item) => !('manual' in item)));
    const run = { groups: [], selected: items.length, done: items.length, removed: 2, removed_bytes: 27.4 * GB, deleting: 1, deleting_bytes: 1.2 * GB,
        stuck: 1, failed: 1, not_started: 1, kept: [], bytes_complete: true, outcomes_ready: true, includes_payloads: true };
    const done = trayHtml({ ...free({ count: 9, bytes: 52 * GB, bytes_complete: true, retained: 0, payloads: 8 }), state: 'done', run },
        ui([], { outcomes: { ...EMPTY_LIST(), items, total: items.length, complete: true } }));
    const rows = done.match(/<li class="storage-free-group" data-outcome="[^"]*">[^]*?<\/li>/g);
    assert.equal(rows.length, items.length);
    table.forEach(([item, size, words], index) => {
        const drawn = rows[index];
        assert.match(drawn, new RegExp(`data-outcome="${item.outcome}"[^]*data-i18n-authored>${name}<`), item.id);
        assert.deepEqual(said(drawn, 'storage.free.payload.result'), size ? [size] : [], item.id);
        assert.doesNotMatch(drawn, /data-i18n-fmt="storage\.size"/, `${item.id}: never a bare size`);
        assert.ok(said(drawn, 'storage.free.item')[0].startsWith(`Stored files of finished work · ${words}`), item.id);
    });
    assert.deepEqual(said(rows.at(-1), 'storage.size'), ['1.0 GB'], 'a copy keeps its counted size');
    assert.doesNotMatch(done, /Their counted size|freed/, 'no removal total, no space promised');
});

// Beside a proposal `free.pool.manual.bytes` mixes logical bytes into the copies' counted ones: the copies' row says no
// size rather than a false "size unknown" or "not counted"; the copies' own screen sizes each. Alone, they keep theirs.
test('beside proposals neither by-hand row says a size; copies alone keep their counted size', () => {
    const rows = (manual, revision) => {
        const html = trayHtml({ ...free(manual), revision }, { ...ui([]), manualOpen: false });
        const doors = html.match(/<li class="storage-decision-row">[^]*?<\/li>/g) || [];
        return ['data-free-manual-open', 'data-free-payload-open'].map((door) => doors.find((row) => row.includes(door)) || '');
    };
    for (const revision of [0, 1]) {
        const [copies, proposals] = rows({ count: 2, bytes: 8.4 * GB, bytes_complete: revision > 0, retained: 0, payloads: 1 }, revision);
        assert.match(copies, /1 finished copy not verified saved/);
        assert.match(proposals, /1 proposal to release heavy files of finished work/);
        for (const drawn of [copies, proposals]) {
            assert.doesNotMatch(drawn, /storage-decision-size|size unknown|not counted|GB/, `revision ${revision}`);
        }
    }
    const [copies, proposals] = rows({ count: 1, bytes: 1 * GB, bytes_complete: true, retained: 0, payloads: 0 }, 1);
    assert.match(copies, /storage-decision-size"[^>]*>1\.0 GB</);
    assert.equal(proposals, '');
});

test('a run by hand says whether it released a proposal: copies alone keep their counted size beside an offer', () => {
    const offered = free({ count: 2, bytes: 8.4 * GB, bytes_complete: true, retained: 0, payloads: 1 });
    const run = (rest) => ({ groups: [], selected: 1, done: 1, removed: 1, removed_bytes: 1 * GB, deleting: 0, deleting_bytes: 0,
        bytes_complete: true, outcomes_ready: true, ...rest });
    const other = { ...ui([]), manualOpen: false };  // a second client: it chose nothing and goes by the server's word
    const shown = (state, rest) => trayHtml({ ...offered, state, run: run(rest) }, other);
    for (const [flag, lead, counted] of [
        [false, 'Removed 1 item.', true],
        [true, 'Finished with 1 item.', false],
        [undefined, 'Finished with 1 item.', false],  // an older server: any run by hand of a plan that offered a proposal
        ['false', 'Finished with 1 item.', false],  // a value that is not a boolean says nothing
    ]) {
        const rest = flag === undefined ? {} : { includes_payloads: flag };
        assert.equal(mayIncludePayloads(offered, run(rest)), !counted);
        assert.deepEqual(said(shown('done', rest), 'storage.free.done'), [lead]);
        assert.equal(said(shown('done', rest), 'storage.free.done.rest')[0].includes('Their counted size was 1.0 GB.'), counted);
        assert.equal(shown('running', rest).includes('Removing · 1 of 1 · 1.0 GB of their counted size gone so far.'), counted);
    }
    // Where nothing was offered the old rule never held, and a group run keeps its counted size whatever the plan offered.
    assert.equal(mayIncludePayloads(free({ count: 1, bytes: GB, bytes_complete: true, retained: 0 }), run({})), false);
    assert.equal(mayIncludePayloads(offered, run({ groups: ['work_folders'] })), false);
});

test('nothing starts chosen; every file, its role and loss and every ref that stays are on the row', () => {
    const html = trayHtml(free({ count: 1, bytes: 7.4 * GB, bytes_complete: true, retained: 0, payloads: 1 }), ui([proposal('t1'), copy('c1')]));
    assert.match(html, /<h3[^>]*>Heavy files of finished work<\/h3>/);
    assert.doesNotMatch(html, / checked/);
    assert.match(html, /catalog\.sqlite[\s\S]*frozen copy of catalog\.sqlite · no rerun on the same bytes/);
    assert.match(html, /What stays[\s\S]*REPORT\.md[\s\S]*measure\.py[\s\S]*the task’s own answer/);
    assert.match(html, /cannot be measured again/);
    assert.doesNotMatch(html, /Copy c1/, 'copies stay on their own screen');
    assert.match(html, /data-free-manual-pick="0"/, 'the row keeps its index in the whole list');
});

test('a lost Discard beside a running count leaves only the count\'s Stop; its end gives Check again back', () => {
    const ready = free({ count: 1, bytes: 7.4 * GB, bytes_complete: true, retained: 0, payloads: 1 });
    const held = ui([proposal('t1')], { postUnknown: 'Discard', payloadChosen: new Set([proposal('t1').id]) });
    const counting = trayHtml({ ...ready, state: 'measuring', total: 4, done: 1 }, held);
    assert.match(counting, /The answer to Discard was lost\.[^<]*When the count ends or is stopped, a new list can be checked\.[\s\S]*data-free-stop[^>]*>Stop</);
    assert.doesNotMatch(counting, /data-free-preview|data-free-payload-go|[Cc]heck again/);
    const after = trayHtml(ready, held);
    assert.match(after, /data-free-preview[^>]*>Check again</);
    assert.doesNotMatch(after, /data-free-payload-go/);
});

test('a proposal is never a copy\'s choice, and its loss words are complete before it can be chosen', () => {
    const items = [proposal('t1'), copy('c1')];
    const list = { complete: true, items };
    assert.ok(payloadOf(items[0]) && payloadKnown(items[0]) && manualKnown(items[0]));
    assert.equal(manualFacts(list, new Set(items.map((item) => item.id))).count, 1, 'manual facts count the copy only');
    assert.deepEqual(payloadFacts(list, new Set([items[0].id])).files, 1);
    const unnamed = proposal('t2', { manual: { ...proposal('t2').manual, consequence: '' } });
    assert.ok(!payloadKnown(unnamed));
});

test('the confirm dialog names exactly what goes and what stays', () => {
    const items = [proposal('t1')];
    const copyText = payloadConfirmCopy({ complete: true, items }, new Set([items[0].id]));
    assert.equal(copyText.title, 'Release these files?');
    assert.equal(copyText.body, 'This deletes the chosen file for good; it cannot be checked again. Reports, methods, results and history stay.\n'
        + `File size 7.4 GB · On-disk size unknown. ${SHARED}`);
    assert.doesNotMatch(copyText.body, /\btasks?\b|will free|frees? up/i, 'the files chosen are counted, never tasks, and nothing is forecast');
    // The host's words label each proposal; the task's title and its author's consequence stay as written, then each file.
    assert.deepEqual(copyText.details, { summary: 'Show what goes', stacked: true, rows: [{ label: '1 file · File size 7.4 GB · On-disk size unknown',
        value: `${items[0].name}\n${items[0].manual.consequence}\n`
            + 'delegated_runs/r/evidence/files/catalog.sqlite · File size 7.4 GB · On-disk size unknown', authored: true }] });
    assert.equal(copyText.confirmLabel, 'Release 1 file');
    assert.ok(copyText.danger);
    assert.equal(copyText.composed, true, 'its words are said with their counts and sizes: the overlay never takes them for keys');
    // Said again (another interface language) over the same proposals, whatever list is read meanwhile.
    items.push(proposal('t2'));
    const again = copyText.recompose();
    assert.deepEqual([again.title, again.body, again.details, again.confirmLabel], [copyText.title, copyText.body, copyText.details, copyText.confirmLabel]);
});

// Paths are text: the dialog escapes them where it draws them, and the copy never holds markup of its own.
test('a path, a title and a consequence are drawn as text in the dialog', () => {
    const odd = proposal('t1', { name: 'Catalog <b>A</b> & B' });
    odd.manual = { ...odd.manual, consequence: 'Rows <i>&</i> gone.',
        files: [{ ...odd.manual.files[0], path: 'evidence/<img src=x onerror=1>&amp;.sqlite', allocated_bytes: 0 }] };
    const copyText = payloadConfirmCopy({ complete: true, items: [odd] }, new Set([odd.id]));
    assert.equal(copyText.details.rows[0].value, 'Catalog <b>A</b> & B\nRows <i>&</i> gone.\n'
        + 'evidence/<img src=x onerror=1>&amp;.sqlite · File size 7.4 GB · On disk 0 bytes', 'written once, as given');
    const html = renderConfirmDialogDetails(copyText.details, copyText.composed);
    assert.match(html, /<dl class="confirm-dialog-detail-list is-stacked">/);
    assert.ok(html.includes('Catalog &lt;b&gt;A&lt;/b&gt; &amp; B\nRows &lt;i&gt;&amp;&lt;/i&gt; gone.\n'
        + 'evidence/&lt;img src=x onerror=1&gt;&amp;amp;.sqlite · File size 7.4 GB · On disk 0 bytes</dd>'), html);
    assert.doesNotMatch(html, /<(b|i|img)\b/);
    assert.match(html, /<dt data-i18n-fmt="confirm\.detail">1 file · File size 7\.4 GB · On disk 0 bytes<\/dt>\s*<dd data-i18n-authored>/);
    assert.doesNotMatch(renderConfirmDialogDetails({ rows: [{ label: 'Place', value: 'Garden' }] }), /is-stacked/, 'other dialogs keep their two columns');
});

// Two proposals of one task with one title, one consequence and equal sizes: only their files tell them apart, so the
// dialog names each file's path under its own proposal.
test('two proposals of equal size under one title differ in the dialog by the paths they delete', () => {
    const twin = (offer, path) => {
        const item = proposal('t1', { id: `payload:t1+${offer}`, name: 'Compare sample catalogs' });
        item.manual = { ...item.manual, files: [{ ...item.manual.files[0], path, allocated_bytes: 4096 }] };
        return item;
    };
    const items = [twin('payload-p1', 'evidence/run-1/catalog.sqlite'), twin('payload-p2', 'evidence/run-2/catalog.sqlite')];
    const list = { complete: true, items };
    const labels = (picked) => payloadConfirmCopy(list, picked).details.rows.map((row) => row.label);
    const values = (picked) => payloadConfirmCopy(list, picked).details.rows.map((row) => row.value.split('\n'));
    const line = (run) => `evidence/run-${run}/catalog.sqlite · File size 7.4 GB · On disk 4.1 KB`;
    const head = ['Compare sample catalogs', items[0].manual.consequence];
    assert.deepEqual(labels(new Set([items[0].id])), labels(new Set([items[1].id])), 'the same count and sizes');
    assert.deepEqual(values(new Set([items[0].id])), [[...head, line(1)]]);
    assert.deepEqual(values(new Set([items[1].id])), [[...head, line(2)]]);
    assert.deepEqual(values(new Set(items.map((item) => item.id))), [[...head, line(1)], [...head, line(2)]]);
});

test('two proposals of one finished task are two choices under its one title; the dialog counts the files chosen', () => {
    const name = 'Compare sample catalogs';
    const frozen = (path, bytes) => ({ path, bytes, role: `frozen copy of ${path}`, loss: 'no rerun on the same bytes' });
    const first = proposal('t1', { name });
    first.manual = { ...first.manual, files: [frozen('evidence/before.sqlite', 7.4 * GB), frozen('evidence/after.sqlite', 2.6 * GB)] };
    const second = proposal('t1', { id: 'payload:t1+payload-p2', name });
    second.manual = { ...second.manual, consequence: 'The VM disk of the smoke run cannot be booted again.',
        files: [{ ...frozen('vm/disk.img', 9.9 * GB), allocated_bytes: 0 }] };
    const items = [first, second];
    const list = { complete: true, items };
    const html = trayHtml(free({ count: 2, bytes: 19.9 * GB, bytes_complete: true, retained: 0, payloads: 2 }), ui(items));
    assert.deepEqual([...html.matchAll(/data-free-payload-item="([^"]+)"/g)].map((match) => match[1]), [first.id, second.id]);
    assert.deepEqual(said(html, 'storage.free.payload.item').map((words) => words.split(' · proposed ')[0]),
        ['File size 10 GB · On-disk size unknown · 2 files', 'File size 9.9 GB · On disk 0 bytes · 1 file']);

    const both = payloadConfirmCopy(list, new Set([first.id, second.id]));
    assert.match(both.body, /^This deletes the 3 chosen files for good; they cannot be checked again\. /);
    assert.ok(both.body.includes(`\nFile size 20 GB · On-disk size unknown. ${SHARED}`), both.body);
    assert.doesNotMatch(both.body, /\btasks?\b/);
    const vm = `${name}\n${second.manual.consequence}\nvm/disk.img · File size 9.9 GB · On disk 0 bytes`;
    assert.deepEqual(both.details.rows, [
        { label: '2 files · File size 10 GB · On-disk size unknown', value: `${name}\n${first.manual.consequence}\n`
            + 'evidence/before.sqlite · File size 7.4 GB · On-disk size unknown\nevidence/after.sqlite · File size 2.6 GB · On-disk size unknown', authored: true },
        { label: '1 file · File size 9.9 GB · On disk 0 bytes', value: vm, authored: true },
    ]);
    assert.equal(both.confirmLabel, 'Release 3 files');

    const one = new Set([second.id]);
    assert.deepEqual(payloadFacts(list, one).rows.map((item) => item.id), ['payload:t1+payload-p2'], 'the exact proposal, not its task');
    const alone = payloadConfirmCopy(list, one);
    assert.match(alone.body, /^This deletes the chosen file for good; it cannot be checked again\. /);
    assert.ok(alone.body.includes('\nFile size 9.9 GB · On disk 0 bytes. '), alone.body);
    assert.deepEqual(alone.details.rows.map((row) => row.value), [vm], 'no file of the proposal not chosen');
    assert.equal(alone.confirmLabel, 'Release 1 file');
});

test('only the whole selection has an allocation total, and a known zero counts', () => {
    const sparse = proposal('sparse');
    const first = { ...sparse.manual.files[0], path: 'sparse.img', allocated_bytes: 1e6 };
    sparse.manual.files = [first, { ...first, path: 'empty-blocks.img', allocated_bytes: 0 }];
    const other = proposal('other');
    other.manual.files[0].allocated_bytes = 2e6;
    const mixed = proposal('mixed');
    mixed.manual.files.push({ ...first, path: 'unknown.img', allocated_bytes: null });
    const items = [sparse, other, mixed];
    const list = { complete: true, items };
    const ready = free({ count: 3, bytes: 5 * 7.4 * GB, bytes_complete: true, retained: 0, payloads: 3 });
    const picked = new Set([sparse.id, other.id]);
    assert.equal(payloadFacts(list, picked).allocated_bytes, 3e6);
    assert.match(payloadConfirmCopy(list, picked).body, /File size 22 GB · On disk 3\.0 MB/);
    const html = trayHtml(ready, ui(items, { payloadChosen: picked }));
    assert.match(html, /2 of 3 chosen · File size 22 GB · On disk 3\.0 MB/);
    assert.match(html, /File size 15 GB · On disk 1\.0 MB/);
    assert.match(html, /empty-blocks\.img[\s\S]*?File size 7\.4 GB · On disk 0 bytes/);
    assert.match(html, /unknown\.img[\s\S]*?File size 7\.4 GB · On-disk size unknown/);

    picked.add(mixed.id);
    assert.equal(payloadFacts(list, picked).allocated_bytes, null);
    assert.match(payloadConfirmCopy(list, picked).body, /File size 37 GB · On-disk size unknown/);
    assert.equal(payloadFacts({ ...list, complete: false }, picked).files, 0);
});

test('each file says its own on-disk reading; a total needs every reading, and a zero is one', () => {
    const file = (n, allocated) => {  // a 1 GB file; `undefined` leaves the key out, as a platform without block counts does
        const row = { path: `evidence/part-${n}.bin`, bytes: GB, role: 'run data', loss: 'no rerun on the same bytes' };
        return allocated === undefined ? row : { ...row, allocated_bytes: allocated };
    };
    const unknown = 'On-disk size unknown';
    const size = (n) => `File size ${n}.0 GB`;
    const other = proposal('b');
    other.manual = { ...other.manual, files: [file(0, 0)] };  // another proposal, its one file read as zero
    // One proposal's readings, what each of its files says, what the proposal says, and the on-disk total with the other.
    for (const [readings, perFile, disk, total] of [
        [[0], ['On disk 0 bytes'], 'On disk 0 bytes', 0],
        [[4096, 0], ['On disk 4.1 KB', 'On disk 0 bytes'], 'On disk 4.1 KB', 4096],
        [[0, null], ['On disk 0 bytes', unknown], unknown, null],
        [[0, undefined], ['On disk 0 bytes', unknown], unknown, null],
        [[null], [unknown], unknown, null],
        [[undefined], [unknown], unknown, null],
    ]) {
        const read = proposal('a');
        read.manual = { ...read.manual, files: readings.map((allocated, n) => file(n, allocated)) };
        const items = [read, other];
        const picked = new Set(items.map((item) => item.id));
        const files = readings.length === 1 ? '1 file' : `${readings.length} files`;
        const html = trayHtml(free({ count: 2, bytes: (readings.length + 1) * GB, bytes_complete: true, retained: 0, payloads: 2 }),
            ui(items, { payloadChosen: picked }));
        const at = `readings ${JSON.stringify(readings)}`;
        assert.equal(payloadFacts({ complete: true, items }, picked).allocated_bytes, total, at);
        assert.deepEqual(said(html, 'storage.free.payload.size'), [...perFile, 'On disk 0 bytes'].map((words) => `${size(1)} · ${words}`), at);
        assert.deepEqual(said(html, 'storage.free.payload.item').map((words) => words.split(' · proposed ')[0]),
            [`${size(readings.length)} · ${disk} · ${files}`, `${size(1)} · On disk 0 bytes · 1 file`], at);
        assert.deepEqual(said(html, 'storage.free.picked'), [`2 of 2 chosen · ${size(readings.length + 1)} · ${disk}`], at);
        const dialog = payloadConfirmCopy({ complete: true, items }, picked);
        assert.ok(dialog.body.includes(`\n${size(readings.length + 1)} · ${disk}. `), `${at}: ${dialog.body}`);
        assert.deepEqual(dialog.details.rows.map((row) => row.label), [`${files} · ${size(readings.length)} · ${disk}`, `1 file · ${size(1)} · On disk 0 bytes`], at);
        // In the dialog too each file says its own path and reading under its proposal: a zero beside a missing one.
        assert.deepEqual(dialog.details.rows.map((row) => row.value.split('\n').slice(2)),
            [perFile.map((words, n) => `evidence/part-${n}.bin · ${size(1)} · ${words}`), [`evidence/part-0.bin · ${size(1)} · On disk 0 bytes`]], at);
    }
});

test('sizes and the note on shared space are drawn over a list read whole, never over a part of it or a held screen', () => {
    const items = [proposal('t1'), proposal('t2')];
    items[0].manual.files = [{ ...items[0].manual.files[0], allocated_bytes: 0 }];
    const picked = new Set([items[0].id]);
    const ready = free({ count: 2, bytes: 14.8 * GB, bytes_complete: true, retained: 0, payloads: 2 });
    const whole = trayHtml(ready, ui(items, { payloadChosen: picked }));
    assert.deepEqual(said(whole, 'storage.free.payload.disk'), [SHARED], 'said once, under the sizes it qualifies');
    assert.doesNotMatch(whole, /from this check/);
    const partial = { ...EMPTY_LIST(), prior: items, loading: true, want: Infinity };  // read again: the rows before, unsized
    for (const [label, shown] of [
        ['a list read again', ui([], { manual: partial, payloadChosen: picked })],
        ['a refused send', ui(items, { payloadChosen: picked, outdated: 'refused' })],
        ['a lost answer', ui(items, { payloadChosen: picked, postUnknown: 'Discard' })],
    ]) {
        assert.doesNotMatch(trayHtml(ready, shown), /File size|On disk|On-disk|\b0 bytes\b|[Ss]pace shared/, label);
    }
    assert.deepEqual(said(trayHtml(ready, ui([], { manual: partial, payloadChosen: picked })), 'storage.free.picked'), ['1 of 2 chosen'], 'the choice holds, unsized');
    assert.deepEqual(payloadFacts(partial, picked), { rows: [], count: 0, files: 0, bytes: null, allocated_bytes: null }, 'no sizes, never zeros');
});

test('every hold of a proposal reads its own words', () => {
    for (const cause of ['payload_changed', 'payload_missing', 'payload_shared', 'payload_linked', 'payload_not_regular', 'retained_changed',
        'release_partial', 'release_pending', 'retained_by_other_offer', 'payload_protected', 'payload_unreadable', 'release_unexplained']) {
        assert.ok(CAUSES[cause], cause);
    }
});

test('proposals alone, sized when listed, offer no Count sizes; a count already running shows its progress and Stop on either screen', () => {
    const only = { ...free({ count: 1, bytes: 7.4 * GB, bytes_complete: true, retained: 0, payloads: 1 }), revision: 0 };
    const review = { ...ui([]), manualOpen: false };
    assert.doesNotMatch(trayHtml(only, review), /data-free-measure/, 'nothing here waits for a count');
    assert.doesNotMatch(trayHtml(only, ui([proposal('t1')])), /data-free-measure/);
    const counting = { ...only, state: 'measuring', done: 1, total: 3 };
    for (const shown of [review, ui([proposal('t1')])]) {
        assert.match(trayHtml(counting, shown), /Counting sizes in every group · 1 of 3\. Nothing is removed\.[\s\S]*data-free-stop/);
    }
});

test('another POST out holds Release under its own words; the files can still be chosen', () => {
    const ready = free({ count: 1, bytes: 7.4 * GB, bytes_complete: true, retained: 0, payloads: 1 });
    const html = trayHtml(ready, ui([proposal('t1')], { payloadChosen: new Set([proposal('t1').id]), waiting: true }));
    assert.match(html, /btn-default[^>]*data-free-payload-go[^>]*aria-disabled="true"[^>]*>Release 1 file</);
    assert.doesNotMatch(html, /data-free-manual-pick="0"[^>]*disabled/);
    assert.doesNotMatch(trayHtml(ready, ui([proposal('t1')], { payloadChosen: new Set([proposal('t1').id]) })), /data-free-payload-go[^>]*aria-disabled/);
});
