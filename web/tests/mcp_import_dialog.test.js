// Import mcp.json (mcp_import_dialog.js): what its preview says of a file's servers on a non-English page. The names, IDs, headers,
// addresses and problems of the file stand as written; only the dialog's own words are asked of the translator.
import assert from 'node:assert/strict';
import test from 'node:test';

import { openMcpImportDialog } from '../modules/mcp_import_dialog.js';
import { overlayPage } from './helpers/overlay_page.js';

test('the preview keeps a file’s names, headers and addresses as written and asks for its own words alone', async (t) => {
    const page = overlayPage(t);
    const preview = { ok: true, wrapper: 'mcpServers', ignored_keys: ['quillKey'], entries: [
        { index: 0, action: 'update', source_name: 'Settings', server_id: 'quill_srv', transport: 'streamable_http', patch: { url: 'https://new.quill.example/mcp' },
            header_changes: { added: ['X-Quill'], replaced: ['X-Old-Quill'], removed: [] }, legacy_header: 'x-old-quill', env_names: ['QUILL_ENV'], unsupported_keys: ['quillish'] },
        { index: 1, action: '', source_name: 'Quill two', problems: ['several imported names resolve to server ID quill_two; rename all but one'] }] };
    const fetchBefore = globalThis.fetch;
    globalThis.fetch = async () => ({ ok: true, status: 200, headers: { get: () => 'application/json' }, json: async () => preview, text: async () => JSON.stringify(preview) });
    t.after(() => { globalThis.fetch = fetchBefore; });
    const done = openMcpImportDialog({ draftServers: () => [], draftFreshness: () => 'same', draftUrl: () => 'https://old.quill.example/mcp', onApply: () => null });
    const dialog = page.doc.body;  // the double closes the dialog's box at its textarea, whose example is quoted another way
    dialog.querySelector('[data-mcp-import-preview-btn]').click();
    for (let round = 0; round < 12; round += 1) await new Promise((resolve) => setImmediate(resolve));
    page.read(dialog);
    assert.deepEqual(dialog.querySelectorAll('strong').map((node) => node.textContent), ['Settings', 'Quill two'], 'a server may be called Settings');
    assert.match(dialog.querySelector('[data-mcp-import-status]').textContent, /^1 of 2 servers can be applied; 1 needs changes first\. Other top-level keys are not imported: quillKey\.$/);
    assert.match(dialog.textContent, /Address changes from https:\/\/old\.quill\.example to https:\/\/new\.quill\.example\./);
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['Address changes from {from} to {to}.', 'Adds: {names}', '{header} (saved single token)', 'Environment: {names}', 'Not imported: {names}', 'Not applied',
        '{count} of {n} servers can be applied; {blocked} needs changes first. Other top-level keys are not imported: {names}.', 'Server ID']) assert.ok(asked.includes(key), `${key} is asked for`);
    dialog.querySelector('[data-mcp-import-cancel]').click();
    await done;
});
