// The shared confirm dialog itself (confirm_dialog.js): the real dialog on the dashboard test DOM. Its callers'
// decisions are tested with injected dialogs (web_dialogs.test.js); this file holds what only the dialog can prove:
// its caller's content may rename the confirming button while the dialog is open, and nothing else of it.
import assert from 'node:assert/strict';
import test from 'node:test';
import { openConfirmDialog } from '../modules/confirm_dialog.js';
import { applyPayload, pendingMisses, setMissTransport } from '../modules/i18n.js';
import { setup } from './dashboard_dom_fixture.js';

const opened = () => document.body.querySelector('[role="dialog"]');
const press = (dialog, selector) => dialog.parentElement.fire('click', { target: dialog.querySelector(selector) });

test('content may rename the confirming button while the dialog is open: plain words, or a filled template', async (t) => {
    setup(t);
    let sheet = null;
    const answer = openConfirmDialog({ title: 'Change Main', body: 'A window set by hand is cleared.', confirmLabel: 'Change Main',
        content: { label: 'Main model', mount(container, dialog) { sheet = dialog; container.textContent = 'What Main becomes'; } } });
    const dialog = opened();
    const ok = dialog.querySelector('[data-confirm-ok]');
    assert.equal(ok.textContent, 'Change Main', 'as the caller named it');
    assert.equal(typeof sheet?.setConfirmLabel, 'function', 'the content is handed the seam');

    sheet.setConfirmLabel('Change Main and move {n} more', { n: 2 });
    assert.equal(ok.textContent, 'Change Main and move 2 more');
    assert.equal(ok.dataset.i18nFmt, 'Change Main and move {n} more', 'a filled template is not translated a second time');
    sheet.setConfirmLabel('Change Main');
    assert.deepEqual([ok.textContent, ok.dataset.i18nFmt], ['Change Main', undefined], 'plain words again are the overlay\'s');
    sheet.setConfirmLabel('');
    assert.equal(ok.textContent, 'Change Main', 'no words: the label it was opened with');
    assert.equal(dialog.querySelector('[data-confirm-cancel]').textContent, 'Cancel', 'the seam renames the confirming button only');
    assert.equal(dialog.querySelector('h3').textContent, 'Change Main');

    await press(dialog, '[data-confirm-ok]');
    assert.equal(await answer, true, 'a renamed button still confirms');
    assert.equal(opened(), null);
});

test('a dialog without content has no seam and keeps the label it was opened with', async (t) => {
    setup(t);
    const answer = openConfirmDialog({ title: 'Delete the note?', body: 'This cannot be undone.', confirmLabel: 'Delete', danger: true });
    const dialog = opened();
    assert.equal(dialog.querySelector('[data-confirm-ok]').textContent, 'Delete');
    assert.equal(dialog.querySelector('[data-confirm-content]'), null);
    await press(dialog, '[data-confirm-cancel]');
    assert.equal(await answer, false);
});

test('content that never renames the button changes nothing, and its disposer still runs when the dialog closes', async (t) => {
    setup(t);
    const seen = [];
    const answer = openConfirmDialog({ title: 'Apply the update?', body: 'The app restarts.', confirmLabel: 'Apply',
        content: { mount(container) { seen.push('mounted'); container.textContent = 'What changed'; return () => seen.push('disposed'); } } });
    const dialog = opened();
    assert.equal(dialog.querySelector('[data-confirm-ok]').textContent, 'Apply');
    await press(dialog, '[data-confirm-cancel]');
    assert.equal(await answer, false);
    assert.deepEqual(seen, ['mounted', 'disposed']);
});

// A body that names something someone named (a Project's Rename and Delete): the template is the words the memory
// is asked for and translates, the name stands in it as given, and the overlay leaves the filled sentence alone.
test('a body template is filled on the device, its name never part of what is translated', async (t) => {
    setup(t);
    setMissTransport(() => Promise.resolve(null));
    const take = (payload) => {
        const page = globalThis.document;
        globalThis.document = undefined;  // the producer alone: no overlay walks this stub
        try { applyPayload(payload); } finally { globalThis.document = page; }
    };
    t.after(() => take({ language: '', english: true, entries: {} }));
    const template = 'Delete “{name}”? Running work will be cancelled.';
    const ask = (name) => openConfirmDialog({ title: 'Delete project', body: template, bodyParams: { name },
        confirmLabel: 'Delete', danger: true });
    let answer = ask('Pin');
    let body = opened().querySelector('[data-confirm-body]');
    assert.deepEqual([body.textContent, body.dataset.i18nFmt], ['Delete “Pin”? Running work will be cancelled.', template]);
    await press(opened(), '[data-confirm-cancel]');
    assert.equal(await answer, false);
    take({ language: 'art-x-test', english: false, revision: 1, entries: { Pin: { text: 'Ṗïñ' },
        [template]: { text: 'Ðëłëţë «{name}»?' } } });
    answer = ask('Pin');
    body = opened().querySelector('[data-confirm-body]');
    assert.equal(body.textContent, 'Ðëłëţë «Pin»?', 'the template translated, the name as it was given');
    await press(opened(), '[data-confirm-cancel]');
    assert.equal(await answer, false);
    answer = ask('Garden notes');
    assert.equal(opened().querySelector('[data-confirm-body]').textContent, 'Ðëłëţë «Garden notes»?');
    await press(opened(), '[data-confirm-cancel]');
    await answer;
    take({ language: 'art-x-test', english: false, revision: 2, entries: {} });
    answer = ask('Garden notes');
    assert.equal(opened().querySelector('[data-confirm-body]').textContent, template.replace('{name}', 'Garden notes'));
    const asked = pendingMisses();
    assert.ok(asked.includes(template), asked);
    assert.deepEqual(asked.filter((key) => key.includes('Garden')), [], 'the memory is asked for the template, not the name');
    await press(opened(), '[data-confirm-cancel]');
    await answer;
});

// An open Rename or Delete when another interface language or dictionary arrives (i18n.js applyPayload says it on the
// window): the filled body follows the title into the new words in place, from its template; the field keeps what was
// typed and the keyboard, and the name is still never asked of the translation memory.
test('an open dialog says its filled body again in a new language, keeping the field and the keyboard', async (t) => {
    const { window } = setup(t);
    setMissTransport(() => Promise.resolve(null));
    const take = (payload) => {
        const page = globalThis.document;
        globalThis.document = undefined;  // the producer alone: no overlay walks this stub
        try { applyPayload(payload); } finally { globalThis.document = page; }
        window.dispatchEvent({ type: 'ouro:language-changed' });  // what applyPayload says where a page is
    };
    t.after(() => take({ language: '', english: true, entries: {} }));
    const template = 'New name for “{name}”:';
    const answer = openConfirmDialog({ title: 'Rename project', body: template, bodyParams: { name: 'Garden notes' },
        input: true, initialValue: 'Garden notes', confirmLabel: 'Rename' });
    const dialog = opened(), body = dialog.querySelector('[data-confirm-body]'), field = dialog.querySelector('[data-confirm-input]');
    assert.equal(body.textContent, 'New name for “Garden notes”:');
    field.value = 'Garden notes, winter';
    field.focus();
    take({ language: 'art-x-test', english: false, revision: 1, entries: { [template]: { text: 'Ñëẅ ñåṁë ƒöř «{name}»:' } } });
    assert.equal(opened(), dialog, 'the same dialog stays open');
    assert.deepEqual([body.textContent, body.dataset.i18nFmt], ['Ñëẅ ñåṁë ƒöř «Garden notes»:', template]);
    assert.deepEqual([field.value, globalThis.document.activeElement], ['Garden notes, winter', field], 'typed words and the keyboard stay');
    take({ language: 'art-x-test', english: false, revision: 2, entries: {} });
    assert.equal(body.textContent, 'New name for “Garden notes”:', 'a dictionary without it: the template as written');
    assert.deepEqual(pendingMisses().filter((key) => key.includes('Garden')), [], 'the name is never asked for');
    await press(dialog, '[data-confirm-ok]');
    assert.deepEqual(await answer, { confirmed: true, value: 'Garden notes, winter' });
    take({ language: 'art-x-test', english: false, revision: 3, entries: { [template]: { text: '«{name}»' } } });
    assert.equal(body.textContent, 'New name for “Garden notes”:', 'a closed dialog listens no more');
});
