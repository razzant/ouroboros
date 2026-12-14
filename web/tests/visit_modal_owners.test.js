import test from 'node:test';
import assert from 'node:assert/strict';
import { openMcpImportDialog } from '../modules/mcp_import_dialog.js';
import { openSkillDetailSheet } from '../modules/skill_detail_sheet.js';
import { openAddSourceDialog } from '../modules/skill_dialogs.js';
import { dismissVisitOverlays, visitOverlaysHoldWork } from '../modules/ui_interactions.js';
import { setup } from './dashboard_dom_fixture.js';

const tick = () => new Promise((resolve) => setImmediate(resolve));

test('native guest Main dismisses a clean source prompt but keeps fields and an outstanding Check', async (t) => {
    const { document } = setup(t);
    let complete;
    let calls = 0;
    const api = { probe() { calls += 1; return new Promise((resolve) => { complete = resolve; }); } };
    const initialAddress = 'https://example.test/skills';
    const open = () => {
        const answer = openAddSourceDialog({ api, initialAddress });
        const dialog = document.body.querySelector('.skills-dialog');
        // Like a browser parsing these inputs: the stub stores attributes but has no initial value property.
        for (const field of dialog.querySelectorAll('input')) field.value = field.getAttribute('value') ?? '';
        return answer;
    };
    const untouched = open();
    assert.equal(visitOverlaysHoldWork(document), false, 'a prefill is not an edit');
    dismissVisitOverlays(document);
    assert.equal(await untouched, null);
    const task = open();
    const dialog = document.body.querySelector('.skills-dialog');
    const field = dialog.querySelector('[data-source-address]');
    field.value = 'https://example.test/edited';
    dismissVisitOverlays(document);
    assert.equal(document.body.querySelector('.skills-dialog'), dialog);
    assert.equal(visitOverlaysHoldWork(document), true);
    field.value = initialAddress;
    assert.equal(visitOverlaysHoldWork(document), false, 'the original values need no retention');
    const check = dialog.querySelector('[data-add-check]').fire('click');
    assert.equal(visitOverlaysHoldWork(document), true, 'an outstanding Check holds even with unchanged fields');
    dismissVisitOverlays(document);
    assert.equal(calls, 1);
    assert.equal(document.body.querySelector('.skills-dialog'), dialog);
    complete({ found: ['example'], suggested_name: 'Example' });
    await check;
    assert.ok(dialog.querySelector('[data-add-ok]'));
    await dialog.parentElement.fire('click', { target: dialog.querySelector('[data-dialog-cancel]') });
    assert.equal(await task, null);
    assert.equal(visitOverlaysHoldWork(document), false);
});

test('native guest Main closes passive skill details, cancelling its read without restoring opener focus', (t) => {
    const { document } = setup(t);
    const region = document.createElement('section');
    const opener = document.createElement('button');
    document.body.appendChild(region);
    region.appendChild(opener);
    region.focus();
    const contains = region.contains.bind(region);
    region.contains = (node) => {
        // Match the native method's Node-or-null requirement on this path.
        assert.ok(node === null || typeof node === 'object', 'contains takes a DOM node or null');
        return contains(node);
    };
    let read;
    const sheet = openSkillDetailSheet({ item: { name: 'Example', source_id: 'builtin' }, returnFocus: opener,
        readDetail: ({ signal }) => { read = signal; return new Promise(() => {}); } });
    region.focus();
    assert.equal(visitOverlaysHoldWork(document), false);
    dismissVisitOverlays(document);
    assert.equal(sheet.closed, true);
    assert.equal(document.body.querySelector('.skills-detail-sheet'), null);
    assert.equal(read.aborted, true);
    assert.equal(document.activeElement, region, 'closing for native Main preserves the current focus');
});

test('a dispatched Skill Details action keeps its sheet while native guest Main returns', async (t) => {
    const { document } = setup(t);
    let settle;
    const writes = [];
    const sheet = openSkillDetailSheet({ item: { name: 'Example', source_id: 'builtin' },
        actionsHtml: '<button data-sheet-action="install">Install</button>',
        onAction: (action) => { writes.push(action); return new Promise((resolve) => { settle = resolve; }); } });
    const dialog = document.body.querySelector('.skills-detail-sheet');
    const write = dialog.fire('click', { target: dialog.querySelector('[data-sheet-action]') });
    dismissVisitOverlays(document);
    assert.equal(sheet.closed, false);
    assert.deepEqual(writes, ['install']);
    assert.equal(visitOverlaysHoldWork(document), true);
    settle();
    await write;
    assert.equal(visitOverlaysHoldWork(document), false);
    dismissVisitOverlays(document);
    assert.equal(sheet.closed, true);
});

test('MCP import distinguishes native Main from ordinary navigation and holds replacement through Apply', async (t) => {
    const { document, window, routes } = setup(t);
    let saved, writes = 0;
    routes.set('/api/mcp/import/preview', () => ({ ok: true, status: 200, json: async () => ({
        ok: true, entries: [{ action: 'add', source_name: 'example', transport: 'streamable_http', patch: {} }],
    }) }));
    const open = () => openMcpImportDialog({ draftServers: () => [], draftFreshness: () => 'unchanged', draftUrl: () => '',
        onApply: () => { writes += 1; return new Promise((resolve) => { saved = resolve; }); } });
    const find = () => document.body.querySelector('.mcp-import-dialog');
    const pageShown = (peerMain) => window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat', peerMain } }));
    const untouched = open();
    dismissVisitOverlays(document);
    assert.equal(await untouched, null);
    const leaving = open();
    const text = '{"mcpServers": {"example": {}}}';
    find().querySelector('#mcp-import-text').value = text;
    pageShown(false);
    assert.equal(await leaving, null, 'the old ordinary navigation contract still applies');
    const answer = open(), dialog = find();
    const field = dialog.querySelector('#mcp-import-text');
    field.value = text;
    dismissVisitOverlays(document);
    pageShown(true);
    assert.equal(find(), dialog);
    assert.equal(field.value, text);
    await dialog.querySelector('[data-mcp-import-preview-btn]').fire('click');
    await dialog.querySelector('[data-mcp-import-apply]').fire('click');
    assert.equal(writes, 1);
    assert.equal(find(), null);
    assert.equal(visitOverlaysHoldWork(document), true, 'the actual write is still unresolved');
    saved({ state: 'saved' });
    assert.deepEqual(await answer, { state: 'saved' });
    await tick();
    assert.equal(visitOverlaysHoldWork(document), false);
});
