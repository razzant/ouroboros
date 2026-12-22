// Files says its actions from facts (files_say.js): a template the translation memory knows and values that stand in it
// as written. The collision's producer is the gateway (tests/test_file_browser_api.py pins its answers over HTTP) and
// the page's actions are driven in tests/test_ui_smoke_files_project_drafts.py; here are the consumer's rules, on answers
// shaped as the three writers and an older core send them, through the real client.
import assert from 'node:assert/strict';
import test from 'node:test';

import { fetchJson } from '../modules/api_client.js';
import { applyPayload, flushMisses, pendingMisses, SCOPE_SEPARATOR, setMissTransport } from '../modules/i18n.js';
import { bindFilesWords, factText, markField, markNote, PATH_ALREADY_EXISTS, refreshFailed, requestFailed, say, sizeLine, sizeWords } from '../modules/files_say.js';
import { NodeStub } from './dashboard_dom_fixture.js';

const sent = [];
setMissTransport((payload) => { sent.push(payload); return Promise.resolve({ ok: true }); });
const EN = { language: '', english: true, entries: {} };
const russian = (entries = {}) => ({ language: 'ru', english: false, entries: Object.fromEntries(Object.entries(entries).map(([key, text]) => [key, { text }])) });
const RU = russian({
    'Request failed: {detail}': 'Запрос не выполнен: {detail}',
    'Path already exists: {name}': 'Путь уже существует: {name}',
    'File already exists: {name}': 'Файл уже существует: {name}',
    'Folder {name} created.': 'Папка {name} создана.',
    'Moved {path}.': 'Перенесено: {path}.',
    'Folder refresh failed: {detail}': 'Папку не удалось обновить: {detail}',
    'Saved.': 'Сохранено.',
    '{count} bytes': '{count} байт',
    editable: 'можно править',
    'read-only': 'только чтение',
    'preview truncated': 'показана часть',
    'PDF preview': 'просмотр PDF',
});

// A name a person gave can hold anything: markup, a placeholder of ours, a replacement pattern, another language's words.
// (Synthetic client bodies only: the gateway test keeps its on-disk names portable.)
const NAMES = ['report.pdf', '<b>x</b> & {detail} {name} $& $1', 'Путь {n}'];

const answer = (status, body) => async () => ({ ok: false, status, json: async () => body });
const failure = (status, body) => fetchJson('/api/files/mkdir', {}, { fetchImpl: answer(status, body) }).then(() => null, (err) => err);

test('a collision answer says its own template around the name, whatever the name holds', async () => {
    for (const name of NAMES) {
        const body = { error: `Path already exists: ${name}`, code: PATH_ALREADY_EXISTS, name };
        const err = await failure(409, body);
        assert.equal(err.message, body.error, 'the legacy sentence is still the error\'s message');
        applyPayload(EN);
        assert.equal(factText(requestFailed(err, 'Path already exists: {name}')), `Request failed: ${body.error}`, 'English reads as it always did');
        applyPayload(RU);
        assert.equal(factText(requestFailed(err, 'Path already exists: {name}')), `Запрос не выполнен: Путь уже существует: ${name}`);
        // The upload keeps its own, earlier wording.
        const upload = await failure(409, { error: `File already exists: ${name}`, code: PATH_ALREADY_EXISTS, name });
        assert.equal(factText(requestFailed(upload, 'File already exists: {name}')), `Запрос не выполнен: Файл уже существует: ${name}`);
    }
    assert.deepEqual(pendingMisses(), [], 'no template missed, and no name was ever asked for');
    applyPayload(EN);
});

test('an older core, an unknown code or a missing name reads raw inside the static wrapper; English is never parsed', async () => {
    applyPayload(RU);
    const cases = [
        [409, { error: 'Path already exists: old.txt' }, 'no code: an older core'],
        [409, { error: 'Path already exists: old.txt', code: 'something_new', name: 'old.txt' }, 'an unknown code'],
        [409, { error: 'Path already exists: old.txt', code: PATH_ALREADY_EXISTS }, 'a code without its name'],
        [409, { error: 'Path already exists: old.txt', code: PATH_ALREADY_EXISTS, name: '' }, 'an empty name'],
        [409, { error: 'Path already exists: old.txt', code: PATH_ALREADY_EXISTS, name: 7 }, 'a name that is no string'],
        [400, { error: 'Not a directory: old.txt', code: PATH_ALREADY_EXISTS, name: 'old.txt' }, 'the code on another status'],
        [409, { error: 'Path already exists: <b>{detail}</b>', code: 'something_new', name: '<b>{detail}</b>' }, 'markup and a placeholder in the diagnostic'],
    ];
    for (const [status, body, why] of cases) {
        const err = await failure(status, body);
        assert.equal(factText(requestFailed(err, 'Path already exists: {name}')), `Запрос не выполнен: ${body.error}`, why);
    }
    // An action that has no collision to say reads the same answer raw too.
    const err = await failure(409, { error: 'Path already exists: a', code: PATH_ALREADY_EXISTS, name: 'a' });
    assert.equal(factText(requestFailed(err)), 'Запрос не выполнен: Path already exists: a');
    // A lost connection and a thrown non-Error: their own words, as they came.
    assert.equal(factText(requestFailed(new TypeError('Failed to fetch'), 'Path already exists: {name}')), 'Запрос не выполнен: Failed to fetch');
    assert.equal(factText(requestFailed('plain', '')), 'Запрос не выполнен: plain');
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

test('the status and meta lines are said from facts: a language change says them again in place, nothing is reported', () => {
    const statusEl = new NodeStub('div'), metaEl = new NodeStub('div');
    const words = bindFilesWords({ statusEl, metaEl });
    const name = NAMES[1];
    applyPayload(EN);
    words.status('Folder {name} created.', 'success', { name });
    words.meta(sizeLine(9, say('editable')));
    assert.deepEqual([statusEl.textContent, metaEl.textContent], [`Folder ${name} created.`, '9 bytes · editable']);
    assert.equal(statusEl.dataset.i18nFmt, 'Folder {name} created.', 'marked as composed words: the page overlay never reads the line');
    applyPayload(RU);
    words.repaint();
    assert.deepEqual([statusEl.textContent, metaEl.textContent], [`Папка ${name} создана.`, '9 байт · можно править'], 'the size is read again with its unit');
    assert.equal(statusEl.dataset.tone, 'ok', 'the tone stays');
    assert.equal(statusEl.hidden, false);
    assert.deepEqual(pendingMisses(), []);
    // Several facts, a nested fact and a diagnostic that holds markup and a placeholder of ours.
    const detail = 'HTTP 500: <i>{detail}</i>';
    words.status([say('Saved.'), say('Folder refresh failed: {detail}', { detail })], 'error');
    assert.equal(statusEl.textContent, `Сохранено. Папку не удалось обновить: ${detail}`);
    assert.equal(statusEl.dataset.tone, 'danger');
    words.status(requestFailed(new Error(detail)), 'error');
    assert.equal(statusEl.textContent, `Запрос не выполнен: ${detail}`);
    // Back to English: the same facts, the same lines.
    applyPayload(EN);
    words.repaint();
    assert.deepEqual([statusEl.textContent, metaEl.textContent], [`Request failed: ${detail}`, '9 bytes · editable']);
    // Cleared: nothing left to say again, and the marker goes so the line is the overlay's once more.
    words.status('');
    assert.deepEqual([statusEl.hidden, statusEl.dataset.i18nFmt], [true, undefined]);
    applyPayload(RU);
    words.repaint();
    assert.equal(statusEl.textContent, '');
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

test('a meta line reads the size when it is said; a media type and an unknown size stand as they are; other words are never painted over', () => {
    const statusEl = new NodeStub('div'), metaEl = new NodeStub('div');
    const words = bindFilesWords({ statusEl, metaEl });
    applyPayload(RU);
    const metas = [
        [sizeLine(2048, 'image/x-{n}'), '2.0 KB · image/x-{n}'],
        [sizeLine(12, say('PDF preview')), '12 байт · просмотр PDF'],
        [sizeLine(5000, say('preview truncated'), say('read-only')), '5.0 KB · показана часть · только чтение'],
        [sizeLine(undefined, say('editable')), 'можно править'],
        [sizeLine(undefined), ''],
    ];
    for (const [fact, said] of metas) {
        words.meta(fact);
        assert.equal(metaEl.textContent, said);
    }
    // Another producer's line (an unrelated meta) takes the fact away: a later change leaves it as written.
    words.meta('12 B · editable');
    applyPayload(EN);
    words.repaint();
    assert.equal(metaEl.textContent, '12 B · editable');
    assert.deepEqual(pendingMisses(), []);
});

test('a template the memory lacks is reported alone: its parameter names, never their values', async () => {
    const words = bindFilesWords({ statusEl: new NodeStub('div'), metaEl: new NodeStub('div') });
    applyPayload(russian({ 'Request failed: {detail}': 'Запрос не выполнен: {detail}' }));
    sent.length = 0;
    const name = NAMES[1];
    const err = await failure(409, { error: `Path already exists: ${name}`, code: PATH_ALREADY_EXISTS, name });
    words.status(requestFailed(err, 'Path already exists: {name}'), 'error');
    words.status('Folder {name} created.', 'success', { name });
    await flushMisses();
    const items = sent.flatMap((payload) => payload.items.map((item) => [payload.language, item.key, item.context.source, item.context.params]));
    assert.deepEqual(items, [
        ['ru', 'Path already exists: {name}', 'Path already exists: {name}', ['name']],
        ['ru', 'Folder {name} created.', 'Folder {name} created.', ['name']],
    ], 'one key per template, with its parameter names');
    assert.doesNotMatch(JSON.stringify(sent), /<b>|\{detail\}|\$&/, 'no name or diagnostic is ever sent');
    applyPayload(EN);
});

// A language change on the page. A pin the owner or an import saved for one element (`Saved.` under #files-preview-status)
// answers for that element alone. The page overlay used to read the status line, so the line said from a fact reads what the
// overlay would have: the entry scoped to the line first, then the plain one, and only a sentence the memory lacks is asked for.
const STATUS_SCOPE = '#files-preview-status';
const pins = (entries, language = 'ru') => ({ language, english: false,
    entries: Object.fromEntries(Object.entries(entries).map(([key, text]) => [key, { text, provenance: 'imported' }])) });
const scoped = (word, text) => ({ [word + SCOPE_SEPARATOR + STATUS_SCOPE]: text });
const statusLine = () => {
    const element = new NodeStub('div');
    element.id = 'files-preview-status';
    return element;
};

test('a fixed sentence reads the entry its line is scoped to, then the plain one; a scoped memory alone asks for nothing', async () => {
    const statusEl = statusLine(), metaEl = new NodeStub('div');
    const words = bindFilesWords({ statusEl, metaEl });
    applyPayload(pins(scoped('Saved.', 'Записано.')));
    words.status('Saved.', 'success');
    assert.equal(statusEl.textContent, 'Записано.');
    assert.deepEqual(pendingMisses(), [], 'the scoped entry answered: the plain sentence was never asked for');
    applyPayload(pins({ 'Saved.': 'Сохранено.', ...scoped('Saved.', 'Записано.') }));
    words.repaint();
    assert.equal(statusEl.textContent, 'Записано.', 'on its line the scoped entry wins');
    assert.deepEqual([factText(say('Saved.'), new NodeStub('div')), factText(say('Saved.'))], ['Сохранено.', 'Сохранено.'],
        'beside the line, or with no element at all, the plain entry answers');
    applyPayload(pins({ 'Saved.': 'Сохранено.' }));
    words.repaint();
    assert.equal(statusEl.textContent, 'Сохранено.', 'a memory with no scoped entry: the plain one');
    // A memory that lacks the sentence: it shows as written and is asked for once; said again it asks for nothing.
    applyPayload(pins({ 'Request failed: {detail}': 'Запрос не выполнен: {detail}' }));
    words.status('Saved.', 'success');
    assert.deepEqual([statusEl.textContent, pendingMisses()], ['Saved.', ['Saved.']]);
    await flushMisses();
    applyPayload(pins({}, 'fr'));
    words.repaint();
    assert.deepEqual([statusEl.textContent, pendingMisses()], ['Saved.', []]);
    assert.equal(statusEl.dataset.i18nFmt, 'Saved.', 'whichever entry answered, the overlay never reads the line');
    applyPayload(EN);
});

test('a fixed scoped label follows every language change: the language in force answers, never an earlier one', () => {
    const statusEl = statusLine(), metaEl = new NodeStub('div');
    const words = bindFilesWords({ statusEl, metaEl });
    applyPayload(EN);
    words.status('Saved.', 'success');
    words.meta(sizeLine(16, say('editable')));
    const rounds = [
        [pins({ 'Saved.': 'Сохранено.', '{count} bytes': '{count} байт', editable: 'можно править', ...scoped('Saved.', 'Записано.') }),
            'Записано.', '16 байт · можно править'],
        [pins({ '{count} bytes': '{count} Bytes', editable: 'bearbeitbar', ...scoped('Saved.', 'Gespeichert.') }, 'de'),
            'Gespeichert.', '16 Bytes · bearbeitbar'],
        [EN, 'Saved.', '16 bytes · editable'],
        [pins({ 'Saved.': 'Сохранено.', '{count} bytes': '{count} байт', editable: 'можно править' }),
            'Сохранено.', '16 байт · можно править'],
        [pins({ '{count} bytes': '{count} байт', editable: 'можно править', ...scoped('Saved.', 'Записано.') }),
            'Записано.', '16 байт · можно править'],
        [EN, 'Saved.', '16 bytes · editable'],
    ];
    for (const [payload, line, meta] of rounds) {
        applyPayload(payload);
        words.repaint();
        assert.deepEqual([statusEl.textContent, metaEl.textContent, pendingMisses()], [line, meta, []], payload.language || 'en');
    }
});

test('a name or a diagnostic that reads like a fixed sentence stays as written, and every line is marked for the overlay to skip', () => {
    const statusEl = statusLine(), metaEl = new NodeStub('div');
    const words = bindFilesWords({ statusEl, metaEl });
    applyPayload(pins({
        'Saved.': 'Сохранено.', ...scoped('Saved.', 'Записано.'), editable: 'можно править', '{count} bytes': '{count} байт',
        'Folder {name} created.': 'Папка {name} создана.', 'Request failed: {detail}': 'Запрос не выполнен: {detail}',
        'Folder refresh failed: {detail}': 'Папку не удалось обновить: {detail}',
    }));
    const lines = [
        [say('Folder {name} created.', { name: 'Saved.' }), 'Папка Saved. создана.', 'Folder {name} created.'],
        [requestFailed(new Error('Saved.')), 'Запрос не выполнен: Saved.', 'Request failed: {detail}'],
        [refreshFailed(say('Saved.'), new Error('Saved.')), 'Записано. Папку не удалось обновить: Saved.', 'Saved.'],
        [[say('Folder {name} created.', { name: 'editable' }), say('Saved.')], 'Папка editable создана. Записано.', 'Folder {name} created.'],
    ];
    for (const [fact, said, marker] of lines) {
        words.status(fact, 'error');
        assert.deepEqual([statusEl.textContent, statusEl.dataset.i18nFmt], [said, marker]);
        words.repaint();
        assert.deepEqual([statusEl.textContent, statusEl.dataset.i18nFmt], [said, marker], 'said again: the same words, the same mark');
    }
    // A line that starts with a size, or holds nothing at all, is marked all the same.
    for (const fact of [sizeLine(5, say('editable')), []]) {
        words.status(fact, 'muted');
        assert.notEqual(statusEl.dataset.i18nFmt, undefined, 'marked before any word is written');
    }
    // The preview's meta line: a media type or a note kept as text reads as it came, whatever it says.
    const metas = [
        [sizeLine(2048, 'Saved.'), '2.0 KB · Saved.'],
        [sizeLine(2048, say('Saved.'), 'Saved.'), '2.0 KB · Сохранено. · Saved.'],
        [sizeLine(16, say('editable'), 'editable'), '16 байт · можно править · editable'],
    ];
    for (const [fact, said] of metas) {
        words.meta(fact);
        assert.equal(metaEl.textContent, said);
        words.repaint();
        assert.equal(metaEl.textContent, said);
    }
    assert.deepEqual(pendingMisses(), ['{n} KB'], 'only the unit of a larger size is asked for, never a name or a note');
    applyPayload(EN);
});

// The folder's file rows: each size cell is marked `data-i18n-fmt` where the row is drawn (files.js renderList), so the
// overlay never reads it, and a language change writes the cell's text again from the entries the page holds.
const sizeRow = (path, words) => {
    const row = new NodeStub('button');
    if (path !== null) row.dataset.path = path;
    row.className = 'files-entry';
    const meta = new NodeStub('span'), cell = new NodeStub('span');
    cell.className = 'files-entry-size';
    cell.textContent = words;
    meta.appendChild(cell);
    row.appendChild(meta);
    return { row, cell };
};

test('row sizes are said again in place from the entries the page holds, in every language, writing only the cells that change', () => {
    applyPayload(EN);
    const listEl = new NodeStub('div');
    const parent = sizeRow(null, ''), folder = sizeRow('docs', ''), small = sizeRow('sample.txt', '31 bytes'),
        large = sizeRow('big.bin', '2.0 KB'), gone = sizeRow('renamed.txt', '9 bytes');
    listEl.append(parent.row, folder.row, small.row, large.row, gone.row);
    const rows = [...listEl.children];
    const entries = [
        { name: 'docs', path: 'docs', type: 'dir', size: 4096 },
        { name: 'sample.txt', path: 'sample.txt', type: 'file', size: 31 },
        { name: 'big.bin', path: 'big.bin', type: 'file', size: 2048 },
    ];
    const words = bindFilesWords({ statusEl: new NodeStub('div'), metaEl: new NodeStub('div'), listEl, entries: () => entries });
    const cells = [small, large, folder, gone, parent];
    const written = cells.map(({ cell }) => {
        const seen = [];
        let value = cell.textContent;
        Object.defineProperty(cell, 'textContent', { configurable: true, get: () => value, set: (text) => { seen.push(text); value = text; } });
        return seen;
    });
    const read = () => cells.map(({ cell }) => cell.textContent);
    const russianBytes = () => russian({ '{count} bytes': '{count} байт' });
    applyPayload(russianBytes());
    words.repaint();
    assert.deepEqual(read(), ['31 байт', '2.0 KB', '', '9 bytes', ''],
        'a small size says its unit; a larger one stays a figure and a unit; a folder, the parent row and a row the folder no longer lists are left');
    applyPayload(EN);
    words.repaint();
    assert.deepEqual(read(), ['31 bytes', '2.0 KB', '', '9 bytes', '']);
    applyPayload(russian({}));  // a memory that lacks the unit words: the template as written, and nothing asked for
    words.repaint();
    assert.deepEqual([read(), pendingMisses()], [['31 bytes', '2.0 KB', '', '9 bytes', ''], []]);
    applyPayload(russianBytes());
    words.repaint();
    assert.deepEqual(read(), ['31 байт', '2.0 KB', '', '9 bytes', '']);
    assert.deepEqual(written.map((seen) => seen.length), [3, 0, 0, 0, 0], 'only the cell whose words changed is written, each time it changes');
    assert.deepEqual(written[0], ['31 байт', '31 bytes', '31 байт']);
    assert.ok(rows.every((row, at) => row === listEl.children[at]), 'the rows stay the rows: nothing was drawn again');
    assert.equal(small.row.children[0].children[0], small.cell);
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

// A page put away keeps its words as they were and owes one pass: the shell puts Files away by dropping `active` from the
// page and shows it again by adding it back and saying `ouro:page-shown` (app.js commitPage), where `returned` runs. The
// mounted page, its navigation and its real saves are driven in tests/test_ui_smoke_files_project_drafts.py.
test('a page put away keeps its words and owes one pass; shown again it says them once, in the language now in force', () => {
    applyPayload(EN);
    const page = new NodeStub('div'), statusEl = statusLine(), metaEl = new NodeStub('div'), listEl = new NodeStub('div');
    const sample = sizeRow('sample.txt', '31 bytes');
    listEl.append(sample.row);
    const entries = [{ name: 'sample.txt', path: 'sample.txt', type: 'file', size: 31 }];
    const words = bindFilesWords({ page, statusEl, metaEl, listEl, entries: () => entries });
    words.status('Saved.', 'success');
    words.meta(sizeLine(16, say('editable')));
    let passes = 0;  // the meta line is written whenever it is said, so its writes count the passes
    let metaText = metaEl.textContent;
    Object.defineProperty(metaEl, 'textContent', { configurable: true, get: () => metaText, set: (text) => { passes += 1; metaText = text; } });
    const read = () => [statusEl.textContent, metaEl.textContent, sample.cell.textContent];
    const english = ['Saved.', '16 bytes · editable', '31 bytes'], russianWords = ['Записано.', '16 байт · можно править', '31 байт'];
    const pinned = () => pins({ '{count} bytes': '{count} байт', editable: 'можно править', ...scoped('Saved.', 'Записано.') });
    applyPayload(pinned());
    words.repaint();
    applyPayload(EN);
    words.repaint();
    applyPayload(pinned());
    words.repaint();
    assert.deepEqual([read(), passes], [english, 0], 'put away: nothing is written, however many changes came');
    page.classList.add('active');
    words.returned();
    assert.deepEqual([read(), passes], [russianWords, 1], 'shown again: one pass, in the language now in force');
    words.returned();
    assert.equal(passes, 1, 'the debt is paid once');
    applyPayload(EN);
    words.repaint();
    assert.deepEqual([read(), passes], [english, 2], 'in sight: a change is said at once');
    words.returned();
    assert.equal(passes, 2, 'and leaves nothing owed');
    page.classList.remove('active');
    words.repaint();
    page.classList.add('active');
    applyPayload(pinned());
    words.repaint();  // a change that finds the page in sight pays what was owed
    words.returned();
    assert.deepEqual([read(), passes, pendingMisses()], [russianWords, 3, []]);
    applyPayload(EN);
});

// A size the memory knew as the overlay read it (`{n} KB`, `{n} bytes`, an import's or an owner's) keeps answering in the row and in
// the preview's meta line; `{count} bytes` is what a memory made since asks for, and answers when the older key is absent.
test('a size reads the number-aware entry an earlier memory holds, then the template of today; the figure stays as written', () => {
    const old = pins({ '{n} bytes': '{n} байт(а)', '{n} byte': '{n} байт', '{n} KB': '{n} КБ', '{n} MB': '{n} МБ' });
    applyPayload(old);
    const cell = new NodeStub('span');
    const said = [[0, '0 байт(а)'], [1, '1 байт'], [31, '31 байт(а)'], [1000, '1.0 КБ'], [2048, '2.0 КБ'], [12_300, '12 КБ'], [1.4e6, '1.4 МБ'], [2.4e9, '2.4 GB']];
    for (const [bytes, words] of said) assert.equal(sizeWords(bytes, cell), words, String(bytes));
    const statusEl = new NodeStub('div'), metaEl = new NodeStub('div');
    const words = bindFilesWords({ statusEl, metaEl });
    words.meta(sizeLine(2048, say('editable')));
    assert.equal(metaEl.textContent, '2.0 КБ · editable', 'the preview line reads the same entry as the row');
    // The older key wins over today's template; without it today's template answers, and a unit nobody saved stays English.
    applyPayload(pins({ '{n} bytes': '{n} б', '{count} bytes': '{count} байт' }));
    assert.equal(sizeWords(31, cell), '31 б');
    applyPayload(pins({ '{count} bytes': '{count} байт' }));
    assert.deepEqual([sizeWords(31, cell), sizeWords(2048, cell), sizeWords(undefined, cell)], ['31 байт', '2.0 KB', '']);
    assert.deepEqual(pendingMisses(), ['{n} KB'], 'a unit nobody saved is asked for as its fixed template, never the figure');
    // English reads as it always did, and asks the memory for nothing.
    applyPayload(EN);
    assert.deepEqual([sizeWords(31, cell), sizeWords(2048, cell), sizeWords(1, cell)], ['31 bytes', '2.0 KB', '1 byte']);
    assert.deepEqual(pendingMisses(), []);
});

// The preview line and the list rows are said from the same rule, so a language change rewrites both with the entry that applies.
test('row sizes and the meta line follow an older memory through a language change, writing nothing else', () => {
    applyPayload(EN);
    const listEl = new NodeStub('div'), sample = sizeRow('big.bin', '2.0 KB');
    listEl.append(sample.row);
    const entries = [{ name: 'big.bin', path: 'big.bin', type: 'file', size: 2048 }];
    const metaEl = new NodeStub('div');
    const words = bindFilesWords({ statusEl: new NodeStub('div'), metaEl, listEl, entries: () => entries });
    words.meta(sizeLine(2048));
    applyPayload(pins({ '{n} KB': '{n} КБ' }));
    words.repaint();
    assert.deepEqual([sample.cell.textContent, metaEl.textContent, pendingMisses()], ['2.0 КБ', '2.0 КБ', []]);
    applyPayload(EN);
    words.repaint();
    assert.deepEqual([sample.cell.textContent, metaEl.textContent], ['2.0 KB', '2.0 KB']);
});

// `formatBytes` has a template for a small size only: a larger one is asked for as its fixed unit key by the paint that
// draws it, and a language change's repaint asks for nothing.
test('a larger size asks for its fixed unit template when first painted, never on a repaint', async () => {
    const listEl = new NodeStub('div'), sample = sizeRow('big.bin', ''), metaEl = new NodeStub('div');
    listEl.append(sample.row);
    const entries = [{ name: 'big.bin', path: 'big.bin', type: 'file', size: 2048 }];
    const words = bindFilesWords({ statusEl: new NodeStub('div'), metaEl, listEl, entries: () => entries });
    applyPayload(russian({ editable: 'можно править' }));
    sent.length = 0;
    words.sizes();
    words.meta(sizeLine(2048, say('editable')));
    assert.deepEqual([sample.cell.textContent, metaEl.textContent], ['2.0 KB', '2.0 KB · можно править'], 'the figure as written');
    await flushMisses();
    assert.deepEqual(sent.flatMap((payload) => payload.items.map((item) => [item.key, item.context.source, item.context.params])),
        [['{n} KB', '{n} KB', ['n']]], 'one key for the unit, the figure never in it');
    applyPayload(russian({ editable: 'можно править' }));
    words.repaint();
    assert.deepEqual([sample.cell.textContent, pendingMisses()], ['2.0 KB', []]);
    applyPayload(EN);
});

test('the preview\'s path line says only a nameless draft\'s placeholder; a path or a typed name stays as written', () => {
    const pathEl = new NodeStub('div');
    const words = bindFilesWords({ statusEl: new NodeStub('div'), pathEl, metaEl: new NodeStub('div') });
    applyPayload(EN);
    words.path(say('New file'));
    assert.equal(pathEl.textContent, 'New file', 'English reads as it always did');
    applyPayload(pins({ 'New file': 'Новый файл', 'Saved.': 'Сохранено.' }));
    words.repaint();
    assert.equal(pathEl.textContent, 'Новый файл', 'the placeholder follows the language');
    for (const literal of ['New file', 'Saved.', '/home/me/New file', NAMES[1]]) {
        words.path(literal);
        assert.equal(pathEl.textContent, literal);
        words.repaint();
        assert.equal(pathEl.textContent, literal, 'a name is never translated');
    }
    assert.deepEqual(pendingMisses(), [], 'and never asked for');
    applyPayload(pins({}));
    words.path(say('New file'));
    assert.deepEqual([pathEl.textContent, pendingMisses()], ['New file', ['New file']], 'only the placeholder is a template');
    applyPayload(EN);
});

// The scoped pin of the finished line (`Saved.` on the status line while it reads ok) must find its line already ok and shown:
// the first paint after `Saving…` is the one that counts, not the one a language change makes later.
class SelectorStub extends NodeStub {
    matches(selector) {
        const compound = selector.match(/^#([\w-]+)((?:\[[^\]]+\])*)$/);
        if (!compound) return super.matches(selector);
        // The fixture keeps `dataset` apart from attributes; a browser reads the same value either way.
        const holds = (part) => { const [, name, value] = part.match(/^\[data-([\w-]+)="([^"]*)"\]$/); return this.dataset[name] === value; };
        return this.id === compound[1] && (compound[2].match(/\[[^\]]+\]/g) || []).every(holds);
    }
}

test('the first paint of Saved. reads the pin scoped to the ok status line, the tone and visibility already set', () => {
    applyPayload(EN);
    const statusEl = new SelectorStub('div');
    statusEl.id = 'files-preview-status';
    const words = bindFilesWords({ statusEl, metaEl: new NodeStub('div') });
    const onOk = '#files-preview-status[data-tone="ok"]';
    applyPayload(pins({ 'Saving…': 'Сохраняю…', 'Saved.': 'Сохранено.', ['Saved.' + SCOPE_SEPARATOR + onOk]: 'Записано.' }));
    words.status('Saving…');
    assert.deepEqual([statusEl.textContent, statusEl.dataset.tone, statusEl.hidden], ['Сохраняю…', 'muted', false]);
    words.status('Saved.', 'success');
    assert.deepEqual([statusEl.textContent, statusEl.dataset.tone], ['Записано.', 'ok'], 'the pin for the ok line answers at once');
    // The same sentence on another tone is not that line: the plain entry answers.
    words.status('Saved.', 'error');
    assert.equal(statusEl.textContent, 'Сохранено.');
    // From hidden: the line is shown and ok before its words are looked up.
    words.status('');
    assert.equal(statusEl.hidden, true);
    words.status('Saved.', 'success');
    assert.deepEqual([statusEl.textContent, statusEl.hidden], ['Записано.', false]);
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

// Sentences of the page's own in the preview (the empty pane, a kind with no preview) and the new file's meta are interface words
// under the overlay's exclusions: said from facts, again on a language change, while a file's own text is never one.
test('the preview\'s own sentences and a new file\'s meta are said from the English they carry and again on a language change', () => {
    applyPayload(EN);
    const notesEl = new NodeStub('div'), metaEl = new NodeStub('div');
    const note = markNote(new NodeStub('p'), 'Choose a file to preview it.');
    const body = new NodeStub('pre');
    body.textContent = 'Choose a file to preview it.';  // a file whose text reads like a sentence of ours
    notesEl.append(note, body);
    const words = bindFilesWords({ statusEl: new NodeStub('div'), metaEl, notesEl });
    words.meta(say('Not saved yet'));
    assert.deepEqual([note.textContent, metaEl.textContent], ['Choose a file to preview it.', 'Not saved yet']);
    applyPayload(russian({ 'Choose a file to preview it.': 'Выберите файл для просмотра.', 'Not saved yet': 'Ещё не сохранён', 'Only part of this folder is listed.': 'Показана только часть папки.' }));
    words.repaint();
    assert.deepEqual([note.textContent, metaEl.textContent, body.textContent], ['Выберите файл для просмотра.', 'Ещё не сохранён', 'Choose a file to preview it.']);
    // loadDirectory's cut-folder line is the same kind of fact: localized when the memory has it, its English when not.
    words.meta(say('Only part of this folder is listed.'));
    assert.equal(metaEl.textContent, 'Показана только часть папки.');
    applyPayload(russian({}));
    words.repaint();
    assert.equal(metaEl.textContent, 'Only part of this folder is listed.', 'no entry: the English stands');
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
    words.repaint();
    assert.equal(note.textContent, 'Choose a file to preview it.');
});

// A memory made since holds today's keys (`{count} bytes`, `{n} byte`, `{n} KB`); it can still hold entries saved for how a size
// once read, some of them generated. An owner's or an import's words on today's key are not hidden by a weaker one of those.
const from = (entries) => ({ language: 'ru', english: false, entries: Object.fromEntries(
    Object.entries(entries).map(([key, [text, provenance]]) => [key, { text, ...(provenance ? { provenance } : {}) }])) });
const rowCell = () => { const cell = new NodeStub('span'); cell.className = 'files-entry-size'; return cell; };

test('a pin on today\'s size key outranks a weaker saved rendering; equal sources keep the saved one; scopes stand', () => {
    applyPayload(EN);
    const cases = [
        ['owner over generated', { '{n} bytes': ['{n} ген', 'generated'], '{count} bytes': ['{count} мой', 'owner'] }, 31, '31 мой'],
        ['import over unmarked', { '{n} bytes': ['{n} старый'], '{count} bytes': ['{count} пакет', 'imported'] }, 31, '31 пакет'],
        ['owner over import', { '{n} bytes': ['{n} пакет', 'imported'], '{count} bytes': ['{count} мой', 'owner'] }, 31, '31 мой'],
        ['saved owner over generated', { '{n} bytes': ['{n} мой', 'owner'], '{count} bytes': ['{count} ген', 'generated'] }, 31, '31 мой'],
        ['saved owner over import', { '{n} bytes': ['{n} мой', 'owner'], '{count} bytes': ['{count} пакет', 'imported'] }, 31, '31 мой'],
        ['equals keep the saved one', { '{n} bytes': ['{n} прежний', 'owner'], '{count} bytes': ['{count} новый', 'owner'] }, 31, '31 прежний'],
        ['a saved literal and the one-byte pin', { '1 byte': ['1 ген', 'generated'], '{n} byte': ['{n} мой', 'owner'] }, 1, '1 мой'],
        ['a saved literal and the unit pin', { '2.0 KB': ['2 ген', 'generated'], '{n} KB': ['{n} мой', 'owner'] }, 2048, '2.0 мой'],
        ['generated only', { '{n} bytes': ['{n} ген', 'generated'], '{count} bytes': ['{count} новый', 'generated'] }, 31, '31 ген'],
    ];
    for (const [why, entries, bytes, said] of cases) {
        applyPayload(from(entries));
        assert.equal(sizeWords(bytes, rowCell()), said, why);
        assert.deepEqual(pendingMisses(), [], why);
    }
    // A matching scope answers before any plain entry, as before; beside it the pin on today's key answers.
    applyPayload(from({ ['31 bytes' + SCOPE_SEPARATOR + '.files-entry-size']: ['31 в строке', 'imported'], '{n} bytes': ['{n} ген', 'generated'], '{count} bytes': ['{count} мой', 'owner'] }));
    assert.deepEqual([sizeWords(31, rowCell()), sizeWords(31, new NodeStub('div')), sizeWords(31)], ['31 в строке', '31 мой', '31 мой']);
    // A pin that yields no words hides nothing.
    applyPayload({ language: 'ru', english: false, entries: { '{n} bytes': { text: '{n} ген' }, '{count} bytes': { provenance: 'owner', forms: {} } } });
    assert.equal(sizeWords(31, rowCell()), '31 ген');
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

test('the rows and the preview line follow the stronger size pin through a language change and report no miss', () => {
    applyPayload(EN);
    const listEl = new NodeStub('div'), sample = sizeRow('sample.txt', '31 bytes'), metaEl = new NodeStub('div');
    listEl.append(sample.row);
    const words = bindFilesWords({ statusEl: new NodeStub('div'), metaEl, listEl, entries: () => [{ name: 'sample.txt', path: 'sample.txt', type: 'file', size: 31 }] });
    words.meta(sizeLine(31));
    for (const [entries, said] of [
        [{ '{n} bytes': ['{n} ген', 'generated'] }, '31 ген'],
        [{ '{n} bytes': ['{n} ген', 'generated'], '{count} bytes': ['{count} мой', 'owner'] }, '31 мой'],
    ]) {
        applyPayload(from(entries));
        words.repaint();
        assert.deepEqual([sample.cell.textContent, metaEl.textContent, pendingMisses()], [said, said, []]);
    }
    applyPayload(from({}));
    words.repaint();
    assert.deepEqual([sample.cell.textContent, pendingMisses()], ['31 bytes', []], 'a repaint asks for nothing');
    words.sizes();
    assert.deepEqual(pendingMisses(), ['{count} bytes'], 'a first paint asks for the fixed template');
    applyPayload(EN);
});

test('the editor\'s fixed labels and placeholder are said again on a language change; its text, selection and name hint stay', () => {
    applyPayload(EN);
    const page = new NodeStub('div'), notesEl = new NodeStub('div'), name = new NodeStub('input'), text = new NodeStub('textarea');
    page.className = 'active';
    text.className = 'files-editor';
    notesEl.append(name, text);
    markField(name, 'aria-label', 'File name');
    name.placeholder = 'new-file.txt';
    markField(text, 'aria-label', 'File contents');
    markField(text, 'placeholder', 'Start typing file contents...');
    Object.assign(text, { value: 'synthetic draft', selectionStart: 2, selectionEnd: 7 });
    const words = bindFilesWords({ page, statusEl: new NodeStub('div'), metaEl: new NodeStub('div'), notesEl });
    const labels = () => [name.getAttribute('aria-label'), text.getAttribute('aria-label'), text.getAttribute('placeholder')];
    words.preview();
    assert.deepEqual(labels(), ['File name', 'File contents', 'Start typing file contents...']);
    const russianEditor = { 'File name': 'Имя файла', 'File contents': 'Содержимое', 'Start typing file contents...': 'Пишите...' };
    applyPayload(russian(russianEditor));
    words.repaint();
    assert.deepEqual(labels(), ['Имя файла', 'Содержимое', 'Пишите...']);
    assert.deepEqual([name.placeholder, text.value, text.selectionStart, text.selectionEnd, pendingMisses()], ['new-file.txt', 'synthetic draft', 2, 7, []]);
    const writes = [];
    for (const control of [name, text]) {
        const set = control.setAttribute.bind(control);
        control.setAttribute = (key, value) => { writes.push(key); set(key, value); };
    }
    applyPayload(russian(russianEditor));
    words.repaint();
    assert.deepEqual(writes, [], 'the same words are not written again');
    // A pin scoped to the control answers; a put-away page owes the pass and pays it when shown.
    applyPayload(pins({ 'File contents': 'Позже', ['File contents' + SCOPE_SEPARATOR + '.files-editor']: 'Текст файла' }));
    page.className = '';
    words.repaint();
    assert.equal(text.getAttribute('aria-label'), 'Содержимое', 'put away: untouched');
    page.className = 'active';
    words.returned();
    assert.deepEqual([labels(), pendingMisses()], [['File name', 'Текст файла', 'Start typing file contents...'], []]);
    applyPayload(EN);
    words.repaint();
    assert.deepEqual(labels(), ['File name', 'File contents', 'Start typing file contents...']);
    // First paint of a memory that lacks them asks for the three fixed templates, never for content.
    applyPayload(russian({}));
    words.preview();
    assert.deepEqual(pendingMisses(), ['File name', 'File contents', 'Start typing file contents...']);
    applyPayload(EN);
});
