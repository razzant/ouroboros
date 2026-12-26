// Ordinary folders stay one row with the host's ZIP facts. Earlier captures can
// expose exact individual addresses. Wrap up's saved work stays uncounted.
import assert from 'node:assert/strict';
import test from 'node:test';
import { projectResultArtifacts, resultFilesItemHtml, syncQuestionMaterials, syncResultFilesItem } from '../modules/result_files.js';
import { applyPayload } from '../modules/i18n.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';

const TASK = 'task-files';
const RECORDS = [
    { kind: 'task_artifact', name: 'report.md', size: 2150, status: 'ready', errors: [] },
    { kind: 'task_artifact', name: 'README.md', relpath: 'repo/README.md', size: 500, status: 'ready', errors: [] },
    { kind: 'task_artifact', name: 'app.py', relpath: 'repo/src/app.py', size: 1548, status: 'missing', errors: [] },
    { kind: 'task_artifact', name: 'json.py', relpath: 'venv/lib/json.py', size: 1000, measured: false },
    { kind: 'task_artifact', name: 'notes.md', size: 10, status: 'missing', errors: [] },
    { kind: 'task_artifact', name: 'listed.txt', size: 5, measured: false },
];

test('root files stay rows; each nested tree is one folder record keeping its relative paths', () => {
    const view = projectResultArtifacts(TASK, RECORDS);
    assert.deepEqual(view.files, [
        { name: 'report.md', bytes: 2150, note: '', url: `/api/tasks/${TASK}/artifacts/report.md` },
        { name: 'notes.md', bytes: 10, note: 'missing', url: '' },
        { name: 'listed.txt', bytes: 5, note: 'unverified', url: `/api/tasks/${TASK}/artifacts/listed.txt` },
    ]);
    assert.deepEqual(view.folders, [
        { name: 'repo', fileCount: 2, bytes: 2048, unavailableCount: 1, relpaths: ['repo/README.md', 'repo/src/app.py'], archive: null },
        { name: 'venv', fileCount: 1, bytes: 1000, unavailableCount: 0, relpaths: ['venv/lib/json.py'], archive: null },
    ]);
    assert.equal(view.fileCount, 6);
    assert.ok(!view.files.some((file) => file.name === 'json.py'), 'a nested file never stands in for a root name');
    assert.equal(projectResultArtifacts(TASK, []), null);
    assert.equal(projectResultArtifacts(TASK, [null, 'x', { size: 3 }]), null);
});

function render(view) {
    const { prior } = installDom();
    try { return resultFilesItemHtml({ phase: 'result', lineKey: 'line-1', resultArtifacts: view }); }
    finally { restoreDom(prior); }
}

test('the Files row translates and escapes chrome but keeps the recorded filename and download', (t) => {
    t.after(() => applyPayload({ language: 'en' }));
    applyPayload({ language: 'ru', entries: { Files: { text: 'Файлы <тест>' },
        '{count} file': { text: 'Файлов: {count}' }, 'report.md': { text: 'не имя' } } });
    const html = render(projectResultArtifacts(TASK, [RECORDS[0]]));
    assert.match(html, /Файлы &lt;тест&gt;/);
    assert.match(html, /Файлов: 1/);
    assert.match(html, /download="report\.md">report\.md<\/a>/);
});

test('kept Files view translates fixed notes and a capture gap at paint, with literal unknown diagnostics', (t) => {
    const { prior } = installDom();
    t.after(() => { restoreDom(prior); applyPayload({ language: 'en' }); });
    applyPayload({ language: 'en' });
    const record = { groupId: TASK, items: [] };
    const gap = "The task's execution files are no longer available. The shared folder was not captured again.";
    const detail = { status: 'completed', artifact_status: 'missing', workspace_capture_gap: 'retired_source', artifact_error: gap,
        artifacts: [{ kind: 'workspace_capture_history', name: 'report.md', relpath: 'old/report.md', status: 'missing' }] };
    assert.equal(syncResultFilesItem(record, detail), true);
    const [item] = record.items;
    assert.match(resultFilesItemHtml(item), /earlier capture, missing/);
    applyPayload({ language: 'ru', entries: { [gap]: { text: 'Предыдущие файлы недоступны <сведения>' },
        Files: { text: 'Файлы' }, missing: { text: 'отсутствует' }, 'earlier capture, {status}': { text: '{status} в прежнем снимке' },
        'OSError: <custom>': { text: 'DO NOT TRANSLATE' } } });
    const html = resultFilesItemHtml(item);
    assert.match(html, />Файлы</);
    assert.match(html, /Предыдущие файлы недоступны &lt;сведения&gt;/);
    assert.match(html, /old\/report\.md · отсутствует в прежнем снимке/);
    assert.equal(syncResultFilesItem(record, { ...detail, artifact_error: 'OSError: <custom>' }), true);
    assert.equal(record.items[0], item);
    assert.match(resultFilesItemHtml(item), /OSError: &lt;custom&gt;/);
});

const ARCHIVES = {
    repo: { name: 'repo.zip', files: 1, size: 500, excluded: 1, available: true },
    venv: { name: 'venv.zip', files: 0, size: 0, excluded: 1, available: false },
};

test('the Files row renders real links and a folder that opens its list, never a nested file address', () => {
    const html = render(projectResultArtifacts(TASK, RECORDS, ARCHIVES));
    assert.match(html, /data-result-files/);
    assert.match(html, /<span class="chat-live-line-time">6 files<\/span>/);
    assert.match(html, /<a class="md-link" href="\/api\/tasks\/task-files\/artifacts\/report\.md" download="report\.md">report\.md<\/a> · 2\.1 KB/);
    assert.match(html, /notes\.md · 10 bytes · missing/);
    assert.match(html, /listed\.txt<\/a> · 5 bytes · unverified/);
    assert.match(html, /<summary><span><a class="md-link" href="\/api\/tasks\/task-files\/artifacts\/repo\.zip\?archive=repo" download="repo\.zip">repo\/<\/a> · folder · 1 file · 500 bytes · 1 not archived<\/span><\/summary><div><span class="md-li">• repo\/README\.md<\/span><span class="md-li">• repo\/src\/app\.py<\/span><\/div>/);
    assert.match(html, /<summary><span>venv\/ · folder · 1 file · 1\.0 KB · no archive<\/span><\/summary><div><span class="md-li">• venv\/lib\/json\.py<\/span><\/div>/);
    assert.doesNotMatch(html, /title=/, 'a phone has no hover');
    assert.equal((html.match(/href=/g) || []).length, 3);
    assert.doesNotMatch(html, /artifacts\/json\.py|artifacts\/README|relpath=/, 'no bare or nested member address');
});

test('earlier capture members keep distinct exact addresses under one folder disclosure', () => {
    const earlier = (row) => ({ kind: 'workspace_capture_history', status: 'ready', sha256: 'a'.repeat(64), ...row });
    const history = [
        earlier({ name: 'report.txt', relpath: 'captures/first/report.txt' }),
        earlier({ name: 'report.txt', relpath: 'captures/second/report.txt' }),
        earlier({ name: 'missing.txt', relpath: 'captures/second/missing.txt', status: 'missing' }),
        earlier({ name: 'released.txt', relpath: 'captures/second/released.txt', released: {} }),
        earlier({ name: 'pending.txt', relpath: 'captures/second/pending.txt', release_pending: true }),
        earlier({ name: 'manifest.json', relpath: 'captures/before&after/manifest.json', measured: false }),
        earlier({ name: 'invalid.txt', relpath: 'captures/./invalid.txt' }),
        { name: 'current.txt', relpath: 'captures/current/current.txt' },
    ];
    const view = projectResultArtifacts(TASK, history, { captures: { available: true, files: 4 } });
    assert.equal(view.folders.length, 1);
    assert.equal(view.fileCount, history.length);
    assert.deepEqual(view.folders[0].earlierFiles.map(({ url }) => url), [
        `/api/tasks/${TASK}/artifacts/report.txt?relpath=captures%2Ffirst%2Freport.txt`,
        `/api/tasks/${TASK}/artifacts/report.txt?relpath=captures%2Fsecond%2Freport.txt`,
        '', '', '', `/api/tasks/${TASK}/artifacts/manifest.json?relpath=captures%2Fbefore%26after%2Fmanifest.json`, '',
    ]);
    const html = render(view);
    assert.match(html, /captures\.zip\?archive=captures/);
    assert.match(html, /<details class="ui-disclosure md-li"><summary>Files from earlier captures<\/summary>/);
    assert.match(html, /captures\/second\/report\.txt<\/a> · earlier capture, checked on download/);
    assert.match(html, /captures\/before&amp;after\/manifest\.json<\/a> · earlier capture, unverified/);
    assert.doesNotMatch(html, /href="[^"]*\/(current|missing|released|pending|invalid)\.txt/);
    // Each file is named in one list: the folder's own row opens only what the list with the links does not hold.
    assert.match(html, /<\/summary><div><span class="md-li">• captures\/current\/current\.txt<\/span><\/div><\/details>/);
    assert.equal(html.split('captures/first/report.txt').length, 2);
    const onlyEarlier = render(projectResultArtifacts(TASK, history.slice(0, 2)));
    assert.match(onlyEarlier, /<span class="md-li">• captures\/ · folder · 2 files<\/span><details class="ui-disclosure md-li"><summary>Files from earlier captures</);
    assert.equal(onlyEarlier.split('<details').length, 2, 'nothing to open twice');
});

test('the row bounds its length, escapes names and lists at most twenty files of a folder', () => {
    const many = Array.from({ length: 12 }, (_, index) => ({ name: `f${index}.txt`, size: 1, status: 'ready' }));
    const tree = Array.from({ length: 25 }, (_, index) => ({ name: `m${index}`, relpath: `tree/m${index}`, size: 1 }));
    const html = render(projectResultArtifacts(TASK, [...many, ...tree]));
    assert.equal((html.match(/class="md-li">•/g) || []).length, 8);
    assert.match(html, /\+29 more files/, 'four root files and the 25-file folder are counted, not dropped');
    assert.match(render(projectResultArtifacts(TASK, tree)), /• tree\/m19<\/span><span class="md-li">… 5 more<\/span><\/div>/);
    const hostile = render(projectResultArtifacts(TASK, [
        { name: '<img src=x onerror=1>.md', size: 1, status: 'missing' },
        { name: 'a', relpath: '"><b>/a', size: 1, status: 'ready' },
    ]));
    assert.doesNotMatch(hostile, /<img|<b>/);
    assert.match(hostile, /&lt;img src=x onerror=1&gt;\.md/);
});

test('the Files row and material reader distinguish POSIX name bytes from literal escapes', () => {
    const rawName = 'fixture-\uDCFF.txt';
    const literalName = String.raw`fixture-\xff.txt`;
    const normalName = 'файл🪶.txt';
    const view = projectResultArtifacts(TASK, [
        ...[rawName, literalName, normalName].map((name) => ({ name, status: 'ready' })),
        { name: 'a', relpath: 'folder\uDC80/a', status: 'ready' },
        ...[rawName, literalName].map((name) => ({ name, relpath: `regular/${name}`, status: 'ready' })),
    ], { ['folder\uDC80']: { available: true, files: 1 } });
    assert.deepEqual(view.files.map(({ name }) => name), [rawName, literalName, normalName]);
    // Whitespace is part of a POSIX name, not a hint to select a different file.
    const spaced = ` ${rawName} `;
    assert.equal(projectResultArtifacts(TASK, [{ name: spaced }]).files[0].name, spaced);
    assert.deepEqual(view.files.map(({ url }) => url), ['', '', `/api/tasks/${TASK}/artifacts/${encodeURIComponent(normalName)}`]);
    const html = render(view);
    assert.ok(html.includes(String.raw`fixture-\xff.txt · download unavailable`));
    assert.ok(html.includes(String.raw`fixture-\\xff.txt · download unavailable`));
    assert.ok(html.includes(String.raw`folder\x80/ · folder · 1 file · no archive`));
    assert.ok(html.includes(String.raw`• regular/fixture-\xff.txt</span><span class="md-li">• regular/fixture-\\xff.txt</span>`));
    assert.equal((html.match(/href=/g) || []).length, 1);
    assert.match(html, /файл🪶\.txt<\/a>/);
    assert.doesNotMatch(html, /[\uD800-\uDFFF]/u);

    const { prior } = installDom();
    try {
        const card = document.createElement('div');
        // The host retains a material under a safe name and carries its display text in `label`: a raw name byte
        // arrives already spelled as a literal backslash and `udcff` (`_question_materials`) and shows as stored, not
        // quoted again; a label still holding the raw byte (an older row) keeps the file rows' spelling.
        // A name the address authority refuses is not a validated reference, so no row stands for it.
        const hostLabel = String.raw`fixture-\udcff.txt`;
        syncQuestionMaterials(card, [
            ...[hostLabel, rawName, 'R&D — файл🪶.txt'].map((label, index) => ({ task_id: TASK, name: `material-${index}.txt`, label, sha256: 'fixture' })),
            ...[rawName, literalName, normalName].map((name) => ({ task_id: TASK, name, sha256: 'fixture' })),
        ]);
        const materials = card.querySelector('.chat-quiz-materials');
        assert.deepEqual(materials.children.map((child) => [child.tagName, child.textContent, child.href]), [
            ['A', hostLabel, `/api/tasks/${TASK}/artifacts/material-0.txt`],
            ['A', String.raw`fixture-\xff.txt`, `/api/tasks/${TASK}/artifacts/material-1.txt`],
            ['A', 'R&D — файл🪶.txt', `/api/tasks/${TASK}/artifacts/material-2.txt`],
            ['A', normalName, view.files[2].url],
        ]);
        // The retained copy's name stays the type/address identity; the label is display text and
        // `saveAs` the safe save suggestion. The ordinary question download keeps the original filename.
        const seen = [];
        syncQuestionMaterials(document.createElement('div'), [
            { task_id: TASK, name: 'material-0.md', label: 'Design.txt', sha256: 'x' },
            { task_id: TASK, name: 'material-1.txt', label: hostLabel, sha256: 'x' },
            { task_id: TASK, name: 'material-2.txt', label: rawName, sha256: 'x' },
        ], (row, options) => { seen.push([row.filename, row.download_url, options]); return null; });
        assert.deepEqual(seen, [
            ['material-0.md', `/api/tasks/${TASK}/artifacts/material-0.md`, { displayName: 'Design.txt', saveAs: 'Design.txt' }],
            ['material-1.txt', `/api/tasks/${TASK}/artifacts/material-1.txt`, { displayName: hostLabel, saveAs: 'material-1.txt' }],
            ['material-2.txt', `/api/tasks/${TASK}/artifacts/material-2.txt`, { displayName: String.raw`fixture-\xff.txt`, saveAs: 'material-2.txt' }],
        ]);
        const plain = document.createElement('div');
        syncQuestionMaterials(plain, [{ task_id: TASK, name: 'material-0.png', label: 'Design.png', sha256: 'x' }]);
        assert.equal(plain.querySelector('a').download, 'Design.png');
    } finally { restoreDom(prior); }
});

test('a card keeps one Files row in step with a settled detail only', () => {
    const record = { groupId: TASK, items: [] };
    assert.equal(syncResultFilesItem(record, { status: 'running', artifacts: RECORDS }), false, 'not settled');
    assert.equal(syncResultFilesItem(record, { status: 'completed' }), false, 'no record list: unchanged');
    assert.equal(syncResultFilesItem(record, { status: 'completed', artifacts: RECORDS, artifact_archives: ARCHIVES }), true);
    assert.equal(record.items.length, 1);
    assert.equal(record.items[0].dedupeKey, `files|${TASK}`);
    assert.equal(syncResultFilesItem(record, { status: 'completed', artifacts: RECORDS, artifact_archives: ARCHIVES }), false);
    assert.equal(syncResultFilesItem(record, { status: 'completed', artifacts: [] }), true);
    assert.deepEqual(record.items, []);
});

test('earlier files remain downloadable beside the missing current capture', () => {
    const record = { groupId: TASK, items: [] };
    const detail = { status: 'completed', artifact_status: 'missing',
        artifact_error: 'The earlier workspace capture could not be confirmed <for this run>.',
        artifacts: [{ kind: 'workspace_capture_history', name: 'earlier.zip', status: 'ready', size: 17, sha256: 'a'.repeat(64) }] };
    assert.equal(syncResultFilesItem(record, detail), true);
    const html = render(record.items[0].resultArtifacts);
    assert.match(html, /capture could not be confirmed &lt;for this run&gt;/);
    assert.match(html, /earlier\.zip<\/a> · 17 bytes · earlier capture, checked on download/);
    assert.match(html, /href="\/api\/tasks\/task-files\/artifacts\/earlier\.zip"/);
    assert.equal(syncResultFilesItem(record, { ...detail, artifact_status: 'ready' }), true);
    assert.doesNotMatch(render(record.items[0].resultArtifacts), /capture could not be confirmed/);
    const withExportFailure = { ...detail, artifact_status: 'failed', workspace_capture: { status: 'missing', manifest: '' },
        artifact_error: `${detail.artifact_error} The child’s memory export could not be saved.`,
        artifacts: [...detail.artifacts, { kind: 'workspace_capture_history', name: 'legacy.json', measured: false }] };
    assert.equal(syncResultFilesItem(record, withExportFailure), true);
    const failedHtml = render(record.items[0].resultArtifacts);
    assert.match(failedHtml, /capture could not be confirmed.*memory export could not be saved/s);
    assert.match(failedHtml, /legacy\.json.*earlier capture, unverified/);
});

test('a retired capture source keeps Files openable even with no file rows', () => {
    const record = { groupId: TASK, items: [] };
    const detail = { status: 'completed', workspace_capture: { status: 'missing', manifest: '' },
        artifact_error: 'The shared folder was not captured again.', artifacts: [] };
    assert.equal(syncResultFilesItem(record, detail), false, 'ordinary missing or prose alone is not a historical gap');
    assert.equal(syncResultFilesItem(record, { ...detail, workspace_capture_gap: 'retired_source' }), true);
    const html = render(record.items[0].resultArtifacts);
    assert.match(html, /data-result-files/);
    assert.match(html, /The shared folder was not captured again\./);
    assert.doesNotMatch(html, /href=|0 files|earlier capture,/);
    assert.equal(syncResultFilesItem(record, { ...detail, workspace_capture_gap: 'retired_source' }), false);
    assert.equal(syncResultFilesItem(record, { ...detail, workspace_capture_gap: 'retired_source',
        workspace_capture: { status: 'ready', manifest: 'workspace_patch.json' } }), true);
    assert.deepEqual(record.items, []);
});

test('a stopped task says that its edits stayed in the folder; one that never ran says nothing', () => {
    const record = { groupId: TASK, items: [] };
    const said = ['The task was stopped while a session could still be writing in its folder, so the changes are not in the result. They are still in the folder.',
        'The changes in the task\'s folder could not be saved when it was stopped.'];
    const detail = { status: 'cancelled', artifact_status: 'missing', artifact_error: 'Task cancelled before workspace patch finalization.', artifacts: [] };
    assert.equal(syncResultFilesItem(record, detail), false);
    for (const artifact_error of said) {
        assert.equal(syncResultFilesItem(record, { ...detail, artifact_error, workspace_capture_gap: 'not_saved_at_stop' }), true);
        assert.ok(render(record.items[0].resultArtifacts).includes(artifact_error));
    }
});

test('the typed capture gap keeps earlier rows out of the ordinary limit even without an error message', () => {
    const record = { groupId: TASK, items: [] };
    const ordinary = Array.from({ length: 12 }, (_, i) => ({ name: `report-${i}.txt`, status: 'ready' }));
    const earlier = [
        { name: 'missing.zip', status: 'missing', sha256: 'a'.repeat(64) },
        { name: 'unreadable.txt', status: 'ready', errors: ['read failed'] },
        { name: 'workspace_patch.json', status: 'ready' },
        { name: 'notes.txt', relpath: 'registered_outputs/notes.txt', status: 'missing' },
    ].map((row) => ({ ...row, kind: 'workspace_capture_history' }));
    const detail = { status: 'completed', artifact_status: 'missing',
        workspace_capture: { status: 'missing', manifest: '' }, artifacts: [...ordinary, ...earlier] };
    assert.equal(syncResultFilesItem(record, detail), true);
    const html = render(record.items[0].resultArtifacts);
    assert.match(html, /The earlier capture could not be linked to this run\. The shared folder was not captured again\. Earlier files may be incomplete\./);
    assert.match(html, /missing\.zip · earlier capture, missing/);
    assert.match(html, /unreadable\.txt · earlier capture, unavailable/);
    assert.match(html, /workspace_patch\.json<\/a> · earlier capture, unverified/);
    assert.match(html, /registered_outputs\/ · folder · 1 file · 1 unavailable/);
    assert.match(html, /registered_outputs\/notes\.txt · earlier capture, missing/);
    assert.doesNotMatch(html, /href="[^"]*\/(missing\.zip|unreadable\.txt|notes\.txt)/);
    assert.ok(html.indexOf('missing.zip') < html.indexOf('report-0.txt'));
    assert.match(html, /\+4 more files/);
    for (const artifact_error of ['', ' \n ']) {
        assert.equal(syncResultFilesItem(record, { ...detail, artifact_error }), false, 'same visible gap');
    }
    assert.equal(syncResultFilesItem(record, { ...detail,
        workspace_capture: { status: 'ready', manifest: 'captures/1/workspace_patch.json' } }), true);
    assert.doesNotMatch(render(record.items[0].resultArtifacts), /could not be linked|missing\.zip/);
});

test('a file left out of the result is named in the Files row', () => {
    const record = { groupId: TASK, items: [] };
    const manifest = { kind: 'workspace_patch_manifest', name: 'workspace_patch.json', size: 10, status: 'ready',
        left_out: Array.from({ length: 9 }, (_, index) => ({ path: index ? `big${index}.bin` : 'a<b>.env', reason: index ? 'why' : 'dotenv secret',
            ...(index === 1 && { files: 2 }) })), left_out_total: 12 };
    assert.equal(syncResultFilesItem(record, { status: 'completed', artifacts: [manifest] }), true);
    const html = render(record.items[0].resultArtifacts);
    assert.match(html, /<summary>Not included in the result: a&lt;b&gt;\.env, big1\.bin \(2 files\), .*big7\.bin, … 4 more<\/summary>/);
    assert.match(html, /• a&lt;b&gt;\.env: may hold passwords or keys<.*• big8\.bin: why<.*does not delete it from the folder/);
    const rare = { path: 'late.txt', reason: 'gone or unreadable when the patch was made' };
    const alias = { path: 'LATE.txt', reason: 'same workspace entry as a recovery-only path' };
    assert.equal(syncResultFilesItem(record, { status: 'completed', artifacts: [{ ...manifest, left_out: [rare, alias], left_out_total: 2 }] }), true);
    assert.match(render(record.items[0].resultArtifacts), /late\.txt: gone or unreadable when the result was saved<.*LATE\.txt: another name of a file that was kept separately/);
    // A result that left nothing out, or was written before the fact was kept, says nothing of it.
    assert.equal(syncResultFilesItem(record, { status: 'completed', artifacts: [{ ...manifest, left_out: undefined }] }), true);
    assert.doesNotMatch(render(record.items[0].resultArtifacts), /Not included/);
});

const SAVED = { name: 'work-saved-at-wrap-up-task-files.md', request_id: 'ci_1' };

test("Wrap up's saved work leads the Files row, uncounted and unsized, past any number of files", () => {
    const many = Array.from({ length: 12 }, (_, index) => ({ name: `f${index}.txt`, size: 1, status: 'ready' }));
    const view = projectResultArtifacts(TASK, many, null, SAVED);
    assert.deepEqual(view.wrapUp, { name: SAVED.name, url: `/api/tasks/${TASK}/artifacts/${SAVED.name}?wrap_up=ci_1` });
    assert.equal(view.fileCount, 12, 'saved work is no counted file');
    const html = render(view);
    assert.match(html, /<span class="chat-live-line-time">12 files<\/span>/);
    assert.match(html, /<div class="chat-live-line-body"><span class="md-li">• <a class="md-link" href="\/api\/tasks\/task-files\/artifacts\/work-saved-at-wrap-up-task-files\.md\?wrap_up=ci_1" download="work-saved-at-wrap-up-task-files\.md">Work saved at Wrap up<\/a> · every saved text<\/span>/);
    assert.equal((html.match(/class="md-li">•/g) || []).length, 9, 'eight file rows plus the saved work');
    assert.match(html, /\+4 more files/);
    const alone = render(projectResultArtifacts(TASK, [], null, SAVED));
    assert.match(alone, /<span class="chat-live-line-time"><\/span>/, 'no file count is invented');
    assert.equal((alone.match(/href=/g) || []).length, 1);
    for (const refused of [{ name: '../x.md', request_id: 'ci_1' }, { name: SAVED.name }, null]) {
        assert.equal(projectResultArtifacts(TASK, [], null, refused), null, JSON.stringify(refused));
    }
});

test('a settled detail naming only saved work still gets its Files row', () => {
    const record = { groupId: TASK, items: [] };
    assert.equal(syncResultFilesItem(record, { status: 'running', wrap_up_document: SAVED }), false, 'not settled');
    assert.equal(syncResultFilesItem(record, { status: 'failed', wrap_up_document: SAVED }), true, 'no file list needed');
    assert.equal(record.items[0].resultArtifacts.wrapUp.name, SAVED.name);
    assert.equal(syncResultFilesItem(record, { status: 'failed', artifacts: [], wrap_up_document: SAVED }), false, 'the same view');
    assert.equal(syncResultFilesItem(record, { status: 'failed', artifacts: [] }), true, 'gone from the detail: gone');
    assert.deepEqual(record.items, []);
});

test('a file the owner released in Storage offers no download, at the root or in a folder', () => {
    const released = { at: '2024-02-03T12:00:00Z', operation: 'op1', loss: 'no rerun', status_before: 'ready', bytes_now: 'deleting' };
    const view = projectResultArtifacts(TASK, [
        { kind: 'task_artifact', name: 'snapshot.sqlite', size: 70000, status: 'ready', errors: [], released },
        { kind: 'task_artifact', name: 'db.sqlite', relpath: 'runs/r1/db.sqlite', size: 9000, measured: false, released },
        { kind: 'task_artifact', name: 'REPORT.md', relpath: 'runs/r1/REPORT.md', size: 900, measured: false },
    ]);
    assert.deepEqual(view.files, [{ name: 'snapshot.sqlite', bytes: 70000, note: 'released', url: '' }]);
    assert.equal(view.folders[0].unavailableCount, 1, 'the released member is not offered; the report is');
});
