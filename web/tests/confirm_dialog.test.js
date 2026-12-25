// The shared confirm dialog itself (confirm_dialog.js): the real dialog on the dashboard test DOM. Its callers'
// decisions are tested with injected dialogs (web_dialogs.test.js); this file holds what only the dialog can prove:
// its caller's content may rename the confirming button while the dialog is open, and nothing else of it.
import assert from 'node:assert/strict';
import test from 'node:test';
import { openConfirmDialog } from '../modules/confirm_dialog.js';
import { EXCLUDE_SELECTOR, SKIP_ROOTS, applyPayload, fmt, pendingMisses, setMissTransport } from '../modules/i18n.js';
import { createLayerStack } from '../modules/layers.js';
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

// The dialog offers its fixed templates to the translation memory once, when it says them first (a body or title filled
// from a template, a label its content renames with values). Another language or dictionary says them again in place from
// the template it holds and reports nothing, as every mounted surface says its words again: a re-say that asked again
// would queue the same templates for the generator at each change for as long as the dialog stays open.
test('an open dialog offers its fixed templates once, as it says them first; each new language says them again and asks for nothing', async (t) => {
    const { window } = setup(t);
    setMissTransport(() => Promise.resolve(null));
    const take = (payload) => {
        const page = globalThis.document;
        globalThis.document = undefined;  // the producer alone: no overlay walks this stub
        try { applyPayload(payload); } finally { globalThis.document = page; }
        window.dispatchEvent({ type: 'ouro:language-changed' });  // what applyPayload says where a page is
    };
    t.after(() => take({ language: '', english: true, entries: {} }));
    const body = 'Remove “{name}” from the list?', title = 'Remove {kind}', label = 'Remove {n} items';
    const templates = [body, title, label].sort();
    const offered = () => pendingMisses().filter((key) => templates.includes(key)).sort();
    const memory = (revision, entries = {}) => ({ language: 'art-x-test', english: false, revision, entries });
    const translated = { [body]: { text: 'Ŕëṁöṿë «{name}»?' }, [title]: { text: 'Ŕëṁöṿë {kind}' }, [label]: { text: 'Ŕëṁöṿë {n} ïţëṁš' } };
    take(memory(1));
    let sheet = null;
    const answer = openConfirmDialog({ title, titleParams: { kind: 'item' }, body, bodyParams: { name: 'Garden notes' },
        input: true, initialValue: 'Garden notes', confirmLabel: 'Remove',
        content: { label: 'Items', mount(container, dialog) { sheet = dialog; container.textContent = 'What goes'; } } });
    sheet.setConfirmLabel(label, { n: 3 });
    const dialog = opened(), heading = dialog.querySelector('h3'), words = dialog.querySelector('[data-confirm-body]');
    const ok = dialog.querySelector('[data-confirm-ok]'), field = dialog.querySelector('[data-confirm-input]');
    const said = () => [heading.textContent, words.textContent, ok.textContent];
    const asWritten = ['Remove item', 'Remove “Garden notes” from the list?', 'Remove 3 items'];
    const translatedWords = ['Ŕëṁöṿë item', 'Ŕëṁöṿë «Garden notes»?', 'Ŕëṁöṿë 3 ïţëṁš'];
    assert.deepEqual(said(), asWritten);
    assert.deepEqual(offered(), templates, 'each template is offered once, as the dialog says it first');
    field.value = 'Garden notes, winter';
    field.focus();
    const kept = () => [field.value, globalThis.document.activeElement];
    const quiet = () => [offered(), pendingMisses().filter((key) => key.includes('Garden'))];
    take(memory(2));  // a dictionary that lacks them: the templates as written, nothing asked for again
    assert.deepEqual([said(), quiet(), kept()], [asWritten, [[], []], ['Garden notes, winter', field]]);
    take(memory(3, translated));
    assert.deepEqual([said(), quiet(), kept()], [translatedWords, [[], []], ['Garden notes, winter', field]]);
    assert.deepEqual([opened(), ok.dataset.i18nFmt], [dialog, label], 'the same dialog; the filled label keeps its mark');
    take({ language: '', english: true, entries: {} });
    assert.deepEqual([said(), quiet()], [asWritten, [[], []]], 'English again');
    take(memory(4, translated));  // the same change repeated
    assert.deepEqual([said(), quiet(), kept()], [translatedWords, [[], []], ['Garden notes, winter', field]]);
    sheet.setConfirmLabel('Remove all');  // plain words again: the overlay's, so no language change says them
    take(memory(5, translated));
    assert.deepEqual([ok.textContent, ok.dataset.i18nFmt, quiet()], ['Remove all', undefined, [[], []]]);
    assert.deepEqual(said().slice(0, 2), translatedWords.slice(0, 2), 'the filled title and body still follow');
    await press(dialog, '[data-confirm-ok]');
    assert.deepEqual(await answer, { confirmed: true, value: 'Garden notes, winter' });
});

// Words the caller composed from templates with counts in them are said again through `recompose`, in place from its own
// facts; that pass reports nothing to the generator either.
test('composed words said again through recompose land in place and ask for nothing', async (t) => {
    const { window } = setup(t);
    setMissTransport(() => Promise.resolve(null));
    const take = (payload) => {
        const page = globalThis.document;
        globalThis.document = undefined;  // the producer alone: no overlay walks this stub
        try { applyPayload(payload); } finally { globalThis.document = page; }
        window.dispatchEvent({ type: 'ouro:language-changed' });
    };
    t.after(() => take({ language: '', english: true, entries: {} }));
    const sentence = 'This deletes {n} files for good.', action = 'Release {n} files';
    const templates = [sentence, action].sort();
    const offered = () => pendingMisses().filter((key) => templates.includes(key)).sort();
    const memory = (revision, entries = {}) => ({ language: 'art-x-test', english: false, revision, entries });
    const compose = () => ({ body: fmt(sentence, { n: 3 }), confirmLabel: fmt(action, { n: 3 }) });
    take(memory(1));
    const first = compose();
    const answer = openConfirmDialog({ title: 'Release these files?', body: first.body, confirmLabel: first.confirmLabel,
        composed: true, recompose: compose });
    const dialog = opened(), words = dialog.querySelector('[data-confirm-body]'), ok = dialog.querySelector('[data-confirm-ok]');
    assert.deepEqual([words.textContent, ok.textContent], ['This deletes 3 files for good.', 'Release 3 files']);
    assert.deepEqual(offered(), templates, 'the caller offered them when it said them first');
    take(memory(2));
    assert.deepEqual([words.textContent, ok.textContent, offered()], ['This deletes 3 files for good.', 'Release 3 files', []]);
    take(memory(3, { [sentence]: { text: 'Ðëłëţëš {n} ƒïłëš ƒöř ĝööđ.' }, [action]: { text: 'Ŕëłëäšë {n} ƒïłëš' } }));
    assert.deepEqual([words.textContent, ok.textContent, offered()], ['Ðëłëţëš 3 ƒïłëš ƒöř ĝööđ.', 'Ŕëłëäšë 3 ƒïłëš', []]);
    await press(dialog, '[data-confirm-cancel]');
    assert.equal(await answer, false);
});

// Words a caller put together from several templates with counts and sizes in them (Storage's release of proposals) are
// already said: with `composed` they lie outside the overlay's reach (i18n.js createTranslator's own selectors), so a
// filled sentence is neither asked of the translation memory nor translated again. What the caller did not compose keeps
// its rule: an authored value stays as written, the title, the summary and Cancel are the overlay's. Without it, as before.
test('composed words stay as the caller said them; an authored value and the dialog\'s own words keep their rule', async (t) => {
    setup(t);
    const body = 'This deletes the 3 chosen files for good. File size 36 GB · On-disk size unknown.';
    const label = '2 files · File size 26 GB · On disk 1.2 GB';
    for (const composed of [true, false, undefined]) {
        const answer = openConfirmDialog({ title: 'Release these files?', body, confirmLabel: 'Release 3 files', danger: true,
            details: { summary: 'Show what goes', rows: [{ label, value: 'Compare sample catalogs', authored: true }] },
            ...(composed === undefined ? {} : { composed }) });
        const dialog = opened();
        const [sentence, dt, dd, ok, cancel, title, summary] = ['[data-confirm-body]', 'dt', 'dd', '[data-confirm-ok]', '[data-confirm-cancel]', 'h3', 'summary']
            .map((selector) => dialog.querySelector(selector));
        const reached = (node) => !node.closest(EXCLUDE_SELECTOR) && !node.closest(SKIP_ROOTS);
        assert.deepEqual([sentence.textContent, dt.textContent, ok.textContent], [body, label, 'Release 3 files'], `${composed}: as given`);
        assert.deepEqual([sentence, dt, ok].map(reached), Array(3).fill(composed !== true), `${composed}: composed words are not the overlay's`);
        assert.ok(dd.closest(SKIP_ROOTS), `${composed}: an authored value stays as written`);
        assert.deepEqual([title, summary, cancel].map(reached), [true, true, true], `${composed}: the dialog's own words stay the overlay's`);
        await press(dialog, '[data-confirm-cancel]');
        assert.equal(await answer, false);
    }
});

// A question that belongs to a sheet opened as a native modal (the place sheet's Disconnect, owner decision 27.11.2026,
// #4373 item 2): mounted in the page's body it would lie under that modal, inert, so it mounts in its host. The rest of
// the host is inert while it asks; the safe answer has the first focus; focus goes back to the control read at close;
// the question ends with its owner; its title keeps a name someone gave out of what is translated. Without a host,
// nothing of that applies: the body, the confirming button first.
test('a question over a sheet mounts in its host, holds the rest of the host inert until answered, and ends with its owner', async (t) => {
    setup(t);
    const host = document.createElement('dialog');
    const panel = document.createElement('div');
    const opener = document.createElement('button');
    panel.appendChild(opener);
    host.appendChild(panel);
    document.body.appendChild(host);
    opener.focus();
    let target = opener;
    const owner = new AbortController();
    const answer = openConfirmDialog({ title: 'Disconnect {place}?', titleParams: { place: 'Acme' }, body: 'Its history stays.',
        confirmLabel: 'Disconnect', cancelLabel: 'Keep it', danger: true, focusCancel: true, host, signal: owner.signal,
        returnFocus: () => target });
    const dialog = opened();
    assert.equal(dialog.parentElement.parentElement, host, 'the question mounts in its host, never in the page under it');
    assert.equal(panel.inert, true, 'what else the host holds is inert while it asks');
    assert.equal(document.activeElement, dialog.querySelector('[data-confirm-cancel]'), 'the safe answer has the first focus');
    const title = dialog.querySelector('h3');
    assert.deepEqual([title.textContent, title.dataset.i18nFmt], ['Disconnect Acme?', 'Disconnect {place}?'], 'the name stays out of the overlay');
    target = document.createElement('button');  // a repaint replaced the control that asked
    panel.appendChild(target);
    await press(dialog, '[data-confirm-cancel]');
    assert.equal(await answer, false);
    assert.deepEqual([opened(), panel.inert, document.activeElement === target], [null, false, true], 'focus goes back to the control read at close');
    const ended = openConfirmDialog({ title: 'Disconnect?', host, signal: owner.signal });
    assert.equal(panel.inert, true);
    owner.abort();  // its owner closed
    assert.equal(await ended, false, 'a question its owner left ends as a cancel');
    assert.deepEqual([opened(), panel.inert], [null, false]);
    const plain = openConfirmDialog({ title: 'Delete the note?', confirmLabel: 'Delete', danger: true });
    const top = opened();
    // `inert` reports an element's own state, never an ancestor's: the body's own children are what a question over the
    // page could make inert.
    const outside = document.body.children.filter((node) => node !== top.parentElement);
    assert.deepEqual([top.parentElement.parentElement, outside.length, outside.filter((node) => node.inert)], [document.body, 1, []],
        'without a host: the body, and no child of it outside the question made inert');
    assert.equal(document.activeElement, top.querySelector('[data-confirm-ok]'), 'and the confirming button first, as every other caller has it');
    await press(top, '[data-confirm-cancel]');
    assert.equal(await plain, false);
});

// Nobody has to say so: a question asked while a native modal holds the page (Skip review or Update pressed in Browse's
// detail sheet) mounts in the last one opened. In the page's body it lay under that sheet and took no press.
test('a question asked while a sheet is open mounts in that sheet by itself, and a sheet that closes takes it along', async (t) => {
    setup(t);
    const [under, sheet] = [0, 1].map(() => document.createElement('dialog'));
    for (const modal of [under, sheet]) document.body.appendChild(Object.assign(modal, { matches: (selector) => ['dialog[open]', ':modal'].includes(selector) }));
    document.querySelectorAll = (selector) => document.body.querySelectorAll(selector);
    const answer = openConfirmDialog({ title: 'Skip review?' });
    assert.equal(opened().parentElement.parentElement, sheet);
    sheet.dispatchEvent({ type: 'close', target: sheet });
    assert.deepEqual([await answer, opened()], [false, null], 'as a cancel');
    for (const gone of [under, sheet]) gone.remove();
    const plain = openConfirmDialog({ title: 'Skip review?' });
    assert.equal(opened().parentElement.parentElement, document.body);
    await press(opened(), '[data-confirm-cancel]');
    assert.equal(await plain, false);
});

// Over a sheet the question is one layer more of the shell's stack, over its sheet's (layers.js), so Back takes it first
// and Telegram keeps its Back while either is open (review A1); over the page it is no layer, as before: Back finds it as
// the dialog on top.
test('a question over a sheet is one layer more of the stack while it asks; over the page it is none', async (t) => {
    setup(t);
    const layers = createLayerStack({ win: null, doc: null });
    t.after(() => layers.destroy());
    const host = document.createElement('dialog');
    document.body.appendChild(host);
    layers.push({ id: 'sheet', el: host, modal: false, focus: false, opener: null });
    const answer = openConfirmDialog({ title: 'Disconnect?', host, layers });
    const dialog = opened();
    assert.deepEqual([layers.size(), layers.get(layers.top())?.el === dialog], [2, true], 'one layer more, on top of its sheet\'s');
    layers.back('host-back');
    assert.equal(await answer, false, 'Back takes the question as a cancel');
    assert.deepEqual([layers.ids(), opened()], [['sheet'], null], 'and leaves its sheet');
    const plain = openConfirmDialog({ title: 'Delete the note?', layers });
    assert.deepEqual(layers.ids(), ['sheet'], 'a question over the page is no layer');
    await press(opened(), '[data-confirm-cancel]');
    assert.equal(await plain, false);
});

// A question in a host keeps the host's own ways out to itself while it asks (review A2, N1): the host's `cancel` (the
// system's Back, a close watcher) and an Escape that reaches the host outside the question end the question and never
// reach the host's own listeners; a focus the host takes (a press on the veil) goes back into the question. Once the
// question has ended they are the host's again.
test('a question in its host takes the host\'s cancel and Escape while it asks, and hands back a focus the host took', async (t) => {
    setup(t);
    const host = document.createElement('dialog');
    const panel = document.createElement('div');
    const opener = document.createElement('button');
    panel.appendChild(opener);
    host.appendChild(panel);
    document.body.appendChild(host);
    const event = (type, extra = {}) => ({ type, prevented: false, stopped: false, ...extra,
        preventDefault() { this.prevented = true; }, stopImmediatePropagation() { this.stopped = true; } });
    let answer = openConfirmDialog({ title: 'Disconnect?', host, focusCancel: true, returnFocus: opener });
    const cancel = event('cancel');
    host.dispatchEvent(cancel);
    assert.deepEqual([opened(), cancel.prevented, cancel.stopped], [null, true, true], 'the host\'s cancel ends the question, never the host\'s own');
    assert.equal(await answer, false);
    answer = openConfirmDialog({ title: 'Disconnect?', host, focusCancel: true, returnFocus: opener });
    const question = opened();
    const inside = event('keydown', { key: 'Escape', target: question.querySelector('[data-confirm-cancel]') });
    host.dispatchEvent(inside);
    assert.deepEqual([inside.prevented, opened()], [false, question], 'an Escape inside the question is the question\'s own');
    host.focus();  // the host really takes the focus (a press on the veil), then tells of it
    host.dispatchEvent(event('focusin', { target: host }));
    assert.ok(question.contains(document.activeElement), 'a focus the host took goes back into the question');
    const outside = event('keydown', { key: 'Escape', target: host });
    host.dispatchEvent(outside);
    assert.deepEqual([opened(), outside.prevented, outside.stopped], [null, true, true], 'an Escape at the host ends the question alone');
    assert.equal(await answer, false);
    assert.deepEqual(['cancel', 'keydown', 'focusin'].map((type) => host.events.get(type)?.length || 0), [0, 0, 0],
        'released when the question ends: the host\'s own ways out again');
});

// The question is described by its words (review A8): a screen reader says what answering does as the question opens, as
// the chosen mockup announces it. Every caller gains it; the words are unchanged.
test('the question is described by its words', async (t) => {
    setup(t);
    const answer = openConfirmDialog({ title: 'Delete the note?', body: 'This cannot be undone.', confirmLabel: 'Delete', danger: true });
    const dialog = opened();
    const words = dialog.querySelector('[data-confirm-body]');
    assert.deepEqual([dialog.getAttribute('aria-describedby'), words.id, words.textContent],
        ['confirm-dialog-body', 'confirm-dialog-body', 'This cannot be undone.']);
    await press(dialog, '[data-confirm-cancel]');
    assert.equal(await answer, false);
});

// An owner already gone (its signal aborted before it asks) is answered no at once and changes nothing: another open
// question stays, nothing mounts in the host, nothing is made inert, the focus stays where it was (review N5).
test('a question whose owner has already gone answers no at once and touches nothing', async (t) => {
    setup(t);
    const host = document.createElement('dialog');
    const panel = document.createElement('div');
    host.appendChild(panel);
    document.body.appendChild(host);
    // What the host is asked to do, even for a moment: a question mounted in it, its panel made inert or released.
    const touched = [];
    const mount = host.appendChild.bind(host);
    host.appendChild = (node) => { touched.push('mount'); return mount(node); };
    Object.defineProperty(panel, 'inert', { get: () => false, set: (value) => touched.push(`inert ${value}`) });
    const open = openConfirmDialog({ title: 'Delete the note?', confirmLabel: 'Delete', danger: true });
    const first = opened();
    const focused = document.activeElement;
    const gone = new AbortController();
    gone.abort();
    assert.equal(await openConfirmDialog({ title: 'Disconnect?', host, signal: gone.signal }), false);
    assert.deepEqual([opened(), touched, document.activeElement === focused], [first, [], true],
        'the open question stays; nothing mounts in the host, nothing is made inert, the focus stays');
    assert.deepEqual(await openConfirmDialog({ title: 'Rename?', input: true, signal: gone.signal }), { confirmed: false, value: '' },
        'in the shape its mode promises');
    assert.equal(opened(), first);
    await press(first, '[data-confirm-cancel]');
    assert.equal(await open, false);
});
