// The shared confirm dialog itself (confirm_dialog.js): the real dialog on the dashboard test DOM. Its callers'
// decisions are tested with injected dialogs (web_dialogs.test.js); this file holds what only the dialog can prove:
// its caller's content may rename the confirming button while the dialog is open, and nothing else of it.
import assert from 'node:assert/strict';
import test from 'node:test';
import { captureQuestionPlace, captureQuestionTurn, openConfirmDialog } from '../modules/confirm_dialog.js';
import { EXCLUDE_SELECTOR, SKIP_ROOTS, applyPayload, catalogLabel, createTranslator, fmt, pendingMisses, setMissTransport } from '../modules/i18n.js';
import { createLayerStack } from '../modules/layers.js';
import { openAddSourceDialog, openRenameSourceDialog } from '../modules/skill_dialogs.js';
import { resumeTaskAction } from '../modules/task_control_menu.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { shellStack } from './helpers/shell_stack.js';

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

/** Says a dictionary of these entries (none: English) and the event an open page hears after it. */
function dictionaries(t, window) {
    setMissTransport(() => Promise.resolve(null));
    let revision = 0;
    const say = (entries) => {
        const page = globalThis.document;
        globalThis.document = undefined;  // the producer alone: no overlay walks this stub
        try {
            applyPayload(entries ? { language: 'art-x-test', english: false, revision: ++revision, entries }
                : { language: '', english: true, entries: {} });
        } finally { globalThis.document = page; }
        window.dispatchEvent({ type: 'ouro:language-changed' });
    };
    t.after(() => say(null));
    return say;
}

test('a question composes its scoped words on the mounted elements and passively says them again', async (t) => {
    const { window } = setup(t);
    const say = dictionaries(t, window);
    const pins = (word) => ({
        'Take control of this app?\u001fh3': { text: `${word}?`, provenance: 'owner' },
        'Pause actions.\u001f[data-confirm-body]': { text: `${word}.`, provenance: 'owner' },
        'Take control\u001f[data-confirm-ok]': { text: word, provenance: 'owner' },
    });
    say(pins('First'));
    const answer = openConfirmDialog({ composed: true, recompose: ({ title, body, confirmLabel }) => ({
        title: catalogLabel(title, 'test.take_title', 'Take control of this app?'),
        body: catalogLabel(body, 'test.take_body', 'Pause actions.'),
        confirmLabel: catalogLabel(confirmLabel, 'test.take', 'Take control'),
    }) });
    const dialog = opened();
    const nodes = ['h3', '[data-confirm-body]', '[data-confirm-ok]'].map((selector) => dialog.querySelector(selector));
    const words = () => nodes.map((node) => node.textContent);
    assert.deepEqual(words(), ['First?', 'First.', 'First']);
    assert.ok(nodes.every((node) => node.closest(EXCLUDE_SELECTOR)));
    say(pins('Next'));
    assert.deepEqual([words(), pendingMisses()], [['Next?', 'Next.', 'Next'], []]);
    say({});
    assert.deepEqual([words(), pendingMisses()], [['Take control of this app?', 'Pause actions.', 'Take control'], []]);
    await press(dialog, '[data-confirm-cancel]');
    assert.equal(await answer, false);
});

/** One Text in the element, as an engine keeps it: `textContent` puts a new one in its place. */
function ownText(node) {
    let leaf = { nodeType: 3, data: node.textContent };
    Object.defineProperties(node, {
        firstChild: { configurable: true, get: () => leaf },
        childNodes: { configurable: true, get: () => [leaf] },
        textContent: { configurable: true, get: () => leaf.data, set(value) { leaf = { nodeType: 3, data: String(value) }; } },
    });
    return leaf;
}

// The owner may have selected the name to copy it: a dictionary that arrives rewords the sentence around it, or says the
// same words again, and the selection stays on the name.
test('a selected name stays selected while a new dictionary rewords the title and the composed body around it', async (t) => {
    const { window } = setup(t);
    const say = dictionaries(t, window), app = 'Garden notes';
    const title = 'Take control of {app}?', sentence = 'Only {app} is paused.';
    const translated = { [title]: { text: '«{app}»: ţäķë ċöñţŕöļ?' }, [sentence]: { text: 'Ṗäüšëđ: {app}.' } };
    const compose = () => ({ body: fmt(sentence, { app }), confirmLabel: 'Take control' });
    const answer = openConfirmDialog({ title, titleParams: { app }, ...compose(), composed: true, recompose: compose });
    const dialog = opened();
    const selection = { rangeCount: 1, getRangeAt() { return { startContainer: this.anchorNode }; },
        setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
            Object.assign(this, { anchorNode, anchorOffset, focusNode, focusOffset });
        } };
    dialog.ownerDocument.getSelection = () => selection;
    for (const [selector, english, other] of [['h3', 'Take control of Garden notes?', '«Garden notes»: ţäķë ċöñţŕöļ?'],
        ['[data-confirm-body]', 'Only Garden notes is paused.', 'Ṗäüšëđ: Garden notes.']]) {
        const node = dialog.querySelector(selector), leaf = ownText(node), at = leaf.data.indexOf(app);
        selection.setBaseAndExtent(leaf, at, leaf, at + app.length);
        for (const [entries, said] of [[{}, english], [translated, other], [null, english]]) {
            say(entries);
            assert.deepEqual([node.textContent, node.firstChild === leaf, leaf.data.slice(selection.anchorOffset, selection.focusOffset)],
                [said, true, app], selector);
            assert.deepEqual(pendingMisses().filter((key) => [title, sentence].includes(key)), [], 'nothing is asked for again');
        }
    }
    await press(dialog, '[data-confirm-cancel]');
    assert.equal(await answer, false);
});

// The body has a name only while it scrolls (scroll_fade.js): it follows the language whether it scrolls already or later.
test('the scrolling body is named in the language of the moment, and its name is asked for once', async (t) => {
    const { window } = setup(t);
    const say = dictionaries(t, window), code = 'code:confirm.body_region';
    const view = document.defaultView, frames = [], resized = [];
    const fakes = {
        ResizeObserver: class { constructor(changed) { resized.push(changed); } observe() {} unobserve() {} disconnect() {} },
        MutationObserver: class { observe() {} disconnect() {} },
        requestAnimationFrame: (fn) => frames.push(fn), cancelAnimationFrame() {},
        getComputedStyle: () => ({ visibility: 'visible', overflowY: 'auto' }),
    };
    for (const [name, value] of Object.entries(fakes)) {
        const own = Object.getOwnPropertyDescriptor(view, name);
        Object.defineProperty(view, name, { configurable: true, writable: true, value });
        t.after(() => { if (own) Object.defineProperty(view, name, own); else delete view[name]; });
    }
    say({});
    const answer = openConfirmDialog({ title: 'Resume?', body: 'What goes on, and what does not.' });
    const body = opened().querySelector('.ui-modal-body');
    const layout = (scrollHeight) => {
        for (const [name, value] of Object.entries({ clientHeight: 100, scrollHeight, scrollTop: 0 })) {
            Object.defineProperty(body, name, { configurable: true, writable: true, value });
        }
        resized.forEach((changed) => changed());
        while (frames.length) frames.shift()();
    };
    const named = () => [body.hasAttribute('aria-label') ? body.getAttribute('aria-label') : null, pendingMisses().includes(code)];
    layout(100);
    assert.deepEqual(named(), [null, true], 'it fits: no name yet, asked for as the dialog opened');
    say({ [code]: { text: 'Ţëẋţ öñë' } });
    assert.deepEqual(named(), [null, false], 'a new language names no body that fits');
    layout(400);
    assert.deepEqual(named(), ['Ţëẋţ öñë', false], 'it scrolls only now: the words of now');
    say({ [code]: { text: 'Ţëẋţ ţŵö' } });
    assert.deepEqual(named(), ['Ţëẋţ ţŵö', false], 'it scrolls already: renamed in place');
    say({ [code]: { text: 'Generated', provenance: 'generated' },
        'Confirmation text': { text: 'Pinned', provenance: 'owner' } });
    assert.deepEqual(named(), ['Pinned', false]);
    say({ 'Confirmation text\u001f.ui-modal-body': { text: 'Scoped', provenance: 'owner' } });
    assert.deepEqual(named(), ['Scoped', false]);
    // A dictionary refresh walks attributes before announcing its language change. The old name belongs to the dialog.
    const page = globalThis.document;
    globalThis.document = undefined;
    try { applyPayload({ language: 'fr', english: false, entries: {} }); } finally { globalThis.document = page; }
    createTranslator().applyTo({ ownerDocument: { createTreeWalker: () => ({ nextNode: () => null }) },
        querySelectorAll: () => [body] });
    assert.deepEqual(pendingMisses(), [], 'the previous translation never becomes a source');
    say({});
    assert.deepEqual(named(), ['Confirmation text', false], 'a dictionary without it: English, and nothing asked for again');
    layout(100);
    assert.deepEqual(named(), [null, false], 'it fits again: the name is given back');
    await press(opened(), '[data-confirm-cancel]');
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
// the question ends with its owner; its title keeps a name someone gave out of what is translated. Over the page alone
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
        'over the page alone: the body, and no child of it outside the question made inert');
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

// A caller that names no host (Compare…, Skip review and the like, pressed in a skill's sheet) is asked in the native modal
// open over the page all the same, and that window closing by itself (its page was left) ends the question as a cancel.
test('a question that names no host is asked in the native modal open over the page, and ends when that closes', async (t) => {
    const { document } = setup(t);
    document.querySelectorAll = (selector) => document.body.querySelectorAll(selector);
    const layers = createLayerStack({ win: null, doc: null });
    t.after(() => layers.destroy());
    const sheet = document.createElement('dialog');
    const matches = sheet.matches.bind(sheet);
    sheet.matches = (selector) => selector === ':modal' || matches(selector);  // opened by showModal()
    sheet.setAttribute('open', '');
    const action = document.createElement('button');
    sheet.appendChild(action);
    document.body.appendChild(sheet);
    for (const end of [() => layers.back('host-back'), () => sheet.dispatchEvent({ type: 'close', target: sheet })]) {
        action.focus();
        const answer = openConfirmDialog({ title: 'Skip review?', layers });
        sheet.dispatchEvent({ type: 'close', target: action });  // on its way to something inside: not the window's own
        assert.deepEqual([opened()?.parentElement.parentElement === sheet, action.inert, layers.size()], [true, true, 1]);
        end();
        assert.deepEqual([await answer, opened(), action.inert, layers.size(), document.activeElement === action], [false, null, false, 0, true]);
    }
});

// Such a question may come late: Resume is refused over a lost result while its owner, in an open file by then, is about to
// press the file's Open. That key accepts nothing; the question's own button still does, and the keyboard goes back to Open.
test('a late question in an open window takes no key meant for that window, and its own button still confirms', async (t) => {
    const { document } = setup(t);
    document.querySelectorAll = (selector) => document.body.querySelectorAll(selector);
    const sent = [], lost = 'delegate_start:later/lost';
    let refuse;
    const resumed = resumeTaskAction('later', { toast() {}, resume: (_id, accepted) => {
        sent.push(accepted?.accept_unknown);
        return accepted ? Promise.resolve({ ok: true }) : new Promise((_resolve, reject) => { refuse = reject; });
    } });
    const file = document.body.appendChild(document.createElement('dialog'));
    const matches = file.matches.bind(file);
    file.matches = (selector) => selector === ':modal' || matches(selector);  // opened by showModal()
    file.setAttribute('open', '');
    const open = file.appendChild(document.createElement('button'));
    open.focus();
    refuse(Object.assign(new Error('held'), { status: 409, body: { acceptable_unknown: [lost],
        blockers: [{ kind: 'delegated_run', task_id: 'later', invocation_id: 'lost', choice_id: lost }] } }));
    await new Promise((resolve) => setImmediate(resolve));
    const question = opened();
    assert.equal(question.parentElement.parentElement === file, true);
    await question.parentElement.fire('click', { target: document.activeElement });  // what Enter does to a button
    assert.deepEqual([opened() === question, document.activeElement === question, sent], [true, true, [undefined]]);
    await press(question, '[data-confirm-ok]');
    await resumed;
    assert.deepEqual([sent, opened(), document.activeElement === open], [[undefined, [lost]], null, true]);
});

// From any door the question is one layer of the shell's stack while it asks (layers.js bindDialogLayer), over its sheet's
// if it has one, so Telegram keeps its Back and one press takes the question alone; however it ends, its layer ends too.
test('a question is one layer while it asks, over its sheet\'s or over the page alone; Back cancels it, and no end leaves a layer', async (t) => {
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
    layers.remove('sheet');
    const owner = new AbortController();
    const ends = [[() => layers.back('host-back'), false], [() => press(opened(), '[data-confirm-ok]'), true],
        [() => press(opened(), '[data-confirm-cancel]'), false], [() => owner.abort(), false]];
    for (const [end, said] of ends) {
        const plain = openConfirmDialog({ title: 'Delete the note?', layers, signal: owner.signal });
        assert.deepEqual([layers.size(), layers.get(layers.top())?.el === opened()], [1, true]);
        await end();
        assert.deepEqual([await plain, layers.size(), opened()], [said, 0, null]);
    }
    const [replaced, asked] = [1, 2].map((n) => openConfirmDialog({ title: `Question ${n}`, layers }));
    assert.deepEqual([await replaced, layers.size(), layers.get(layers.top()).el.querySelector('h3').textContent], [false, 1, 'Question 2'],
        'a question that takes another\'s place takes its layer\'s');
    layers.back('host-back');
    assert.deepEqual([await asked, layers.size()], [false, 0]);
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
    assert.deepEqual(['close', 'cancel', 'keydown', 'focusin'].map((type) => host.events.get(type)?.length || 0), [0, 0, 0, 0],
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

// A question asked after a read belongs to where it was pressed. A menu opened meanwhile lies over that place: a question
// mounted now would stand under it and take the menu's Back. A closed menu, or the picture of one leaving, covers nothing,
// and a menu already open at the press was never opened over it.
test('a deferred question gives way to a menu opened after the press, only while that menu is open', (t) => {
    const { document } = setup(t);
    document.querySelectorAll = (selector) => document.body.querySelectorAll(selector);
    const here = captureQuestionPlace(() => 1);
    assert.equal(here(), true);
    const menu = document.createElement('div');
    menu.className = 'ui-popup';
    document.body.appendChild(menu);
    assert.deepEqual([here(), captureQuestionPlace(() => 1)()], [false, true]);
    for (const [name, value] of [['hidden', ''], ['inert', ''], ['aria-hidden', 'true']]) {
        menu.setAttribute(name, value);
        assert.equal(here(), true, name);
        menu.removeAttribute(name);
    }
    menu.getClientRects = () => [];  // `display: none`: a closed <dialog>, or a menu of a page not on screen
    assert.equal(here(), true, 'not drawn');
    delete menu.getClientRects;
    assert.equal(here(), false);
    menu.remove();
    assert.equal(here(), true);
});

// A request that reads before it asks (Restart, an update, the switch of consciousness) takes its turn at the press. What was
// opened since keeps the screen and the keyboard; once the keyboard has moved to another control, the question opens on Cancel.
test('a late request is told how to ask by what has the keyboard, or the screen, since its press', async (t) => {
    const { document } = setup(t);
    document.querySelectorAll = (selector) => document.body.querySelectorAll(selector);
    const add = (tag, attrs = {}, into = document.body) => {
        const node = into.appendChild(document.createElement(tag));
        Object.entries(attrs).forEach(([name, value]) => node.setAttribute(name, value));
        return node;
    };
    const onCancel = { focusCancel: true };
    for (const [since, begin, asks] of [
        ['nothing', () => {}, {}],
        ['the pressed control drawn again', () => { document.activeElement = document.body; }, {}],
        ['a closed menu', () => add('div', { class: 'ui-popup', hidden: '' }), {}],
        ['a menu', () => add('div', { class: 'ui-popup' }), null],
        ['a task\'s menu', () => add('div', { class: 'task-control-menu' }), null],
        ['a note typed in a window', () => add('textarea', {}, add('dialog')).focus(), null],
        ['words edited in a window', () => Object.assign(add('div', {}, add('dialog')), { isContentEditable: true }).focus(), null],
        ['a question already closed', async () => {
            const other = openConfirmDialog({ title: 'Delete the note?' });
            await press(opened(), '[data-confirm-cancel]');
            await other;
        }, null],
        ['a window only read', () => add('button', {}, add('dialog')).focus(), onCancel],
        ['another control of the page', () => add('button').focus(), onCancel],
        ['a field of the page', () => add('textarea').focus(), onCancel],
    ]) {
        document.body.replaceChildren();
        add('button').focus();  // the pressed control
        add('div', { class: 'ui-popup' });  // open at the press: it was not opened over it
        const newest = captureQuestionTurn();
        await begin();
        assert.deepEqual(newest(), asks, since);
    }
});

// What an engine does with `inert`, which this DOM keeps as a plain property: an attribute, and no focus inside it.
function engineInert(t) {
    const proto = NodeStub.prototype, focus = proto.focus;
    Object.defineProperty(proto, 'inert', { configurable: true,
        get() { return this.hasAttribute('inert'); }, set(on) { this.toggleAttribute('inert', Boolean(on)); } });
    proto.focus = function focusUnlessInert() { if (!this.closest('[inert]')) focus.call(this); };
    t.after(() => { delete proto.inert; proto.focus = focus; });
}

// A question may come late, from a press its owner has left behind (a stale warning, a result nobody waited for), while a
// form is being filled. The form stays whole under it: the real Add source here, each of its two requests held until a
// question stands over it.
test('a late question stands over the form being filled and takes neither its words, its requests nor its keys', async (t) => {
    const layers = shellStack(t);
    const { document } = setup(t);
    engineInert(t);
    const [door, elsewhere] = [1, 2].map(() => document.body.appendChild(document.createElement('button')));
    const dialogs = () => document.body.querySelectorAll('[role="dialog"]');
    const held = () => { let answer; const sent = new Promise((resolve) => { answer = resolve; }); return { sent, answer }; };
    const [probe, add] = [held(), held()];
    door.focus();
    const added = openAddSourceDialog({ api: { probe: () => probe.sent, add: () => add.sent } });
    const form = opened(), field = (name) => form.querySelector(`[data-source-${name}]`), revision = field('revision');
    field('address').value = 'https://example.com/skills.git';
    field('subfolder').value = 'skills/team';
    revision.value = 'release/2.0';
    revision.focus();

    const warned = openConfirmDialog({ title: 'Nothing was sent', alert: true, returnFocus: elsewhere });
    assert.deepEqual([dialogs().length, opened() === form, revision.value, layers.size()], [2, true, 'release/2.0', 2]);
    assert.ok(document.activeElement === dialogs()[1], 'it opens on its own words, where no key confirms it');
    layers.back('host-back');
    assert.deepEqual([await warned, opened() === form, layers.size()], [false, true, 1], 'Back takes the question alone');
    assert.ok(document.activeElement === revision, 'the keyboard is in the field again, whatever control the caller named');

    const check = form.querySelector('[data-add-check]');
    check.focus();
    check.fire('click');
    const asked = openConfirmDialog({ title: 'Resume without this result?', confirmLabel: 'Resume' });
    const question = dialogs()[1];
    probe.answer({ found: ['notes'], suggested_name: 'Team skills' });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(field('name')?.getAttribute('value'), 'Team skills', 'what the form had sent settles in it: its second step is drawn');
    assert.ok(document.activeElement === question, 'and takes no keyboard from the question over it');
    await press(question, '[data-confirm-cancel]');
    assert.deepEqual([await asked, document.activeElement === form], [false, true], 'the pressed button is gone: the form has the keyboard');

    field('name').value = 'Team skills';
    form.querySelector('[data-add-ok]').fire('click');
    const told = openConfirmDialog({ title: 'Rename failed', alert: true });
    add.answer({ source: { id: 'team' } });
    assert.deepEqual([await added, dialogs().length, layers.size()], [{ id: 'team' }, 1, 1], 'the source is added; the question stays');
    await press(opened(), '[data-confirm-ok]');
    assert.deepEqual([await told, document.activeElement === door, layers.size()], [true, true, 0], 'the keyboard goes where the form would have given it');
});

// Renaming a source is a form of Skills on the shared dialog: a late alert leaves the name being typed whole, and an Escape
// pressed where nothing has the keyboard takes the alert alone.
test('a late alert stands over the new name being typed for a source and leaves it whole', async (t) => {
    const { document } = setup(t);
    engineInert(t);
    const door = document.body.appendChild(document.createElement('button'));
    const dialogs = () => document.body.querySelectorAll('[role="dialog"]');
    door.focus();
    const renamed = openRenameSourceDialog({ name: 'Team skills' });
    const form = opened(), field = form.querySelector('[data-confirm-input]');
    field.value = 'Garden skills';
    const told = openConfirmDialog({ title: 'Nothing was sent', alert: true });
    assert.deepEqual([dialogs().length, opened() === form, document.activeElement === dialogs()[1]], [2, true, true]);
    document.dispatchEvent({ type: 'keydown', key: 'Escape', target: document.body, preventDefault() { this.defaultPrevented = true; } });
    assert.deepEqual([dialogs().length, opened() === form, document.activeElement === field], [1, true, true]);
    assert.equal(await told, false);
    await press(form, '[data-confirm-ok]');
    assert.deepEqual([await renamed, document.activeElement === door], [{ confirmed: true, value: 'Garden skills' }, true]);
});

// Both are in the page then, and a reference finds the first element with its id: the alert says its own title and words, the
// form and its field theirs. The Enter that pressed the alert's OK may still be held when the field has the keyboard again:
// its repeat sends nothing, a new press does.
test('an alert over a form says its own words, and an Enter still held from its OK does not send the form', async (t) => {
    const { document } = setup(t);
    engineInert(t);
    const door = document.body.appendChild(document.createElement('button'));
    door.focus();
    const renamed = openRenameSourceDialog({ name: 'Team skills' });
    const form = opened(), field = form.querySelector('[data-confirm-input]');
    field.value = 'Garden skills';
    const told = openConfirmDialog({ title: 'Nothing was sent', body: 'The task still waits.', alert: true });
    const warning = document.body.querySelectorAll('[role="dialog"]')[1];
    const says = (node, reference) => document.getElementById(node.getAttribute(reference))?.textContent;
    assert.deepEqual([warning, form].map((dialog) => [says(dialog, 'aria-labelledby'), says(dialog, 'aria-describedby')]),
        [['Nothing was sent', 'The task still waits.'], ['Rename Team skills', 'The name is shown on its skills’ cards.']]);
    assert.equal(says(field, 'aria-labelledby'), 'Rename Team skills');

    const enter = (repeat) => document.dispatchEvent({ type: 'keydown', key: 'Enter', repeat, target: document.activeElement,
        preventDefault() { this.defaultPrevented = true; } });
    await press(warning, '[data-confirm-ok]');  // what Enter does to a button, and the key stays down
    assert.deepEqual([await told, document.activeElement === field], [true, true]);
    enter(true);
    assert.deepEqual([opened() === form, field.value], [true, 'Garden skills'], 'the held key sends nothing');
    enter(false);
    assert.deepEqual([await renamed, document.activeElement === door], [{ confirmed: true, value: 'Garden skills' }, true], 'a new press sends the name');
});

// A question with a field (a Project's Rename) is a question like any other: a newer one takes its place and settles it in the
// shape its mode promises. The next key was meant for the older one, its field or its button, so it confirms nothing.
test('a question that takes the place of another opens on its own words', async (t) => {
    const { document } = setup(t);
    const door = document.body.appendChild(document.createElement('button'));
    for (const [older, settled] of [[{ title: 'Rename project', input: true, initialValue: 'Garden' }, { confirmed: false, value: '' }],
        [{ title: 'Delete the note?', confirmLabel: 'Delete', danger: true }, false]]) {
        door.focus();
        const replaced = openConfirmDialog(older);
        const asked = openConfirmDialog({ title: 'Resume without this result?' });
        assert.deepEqual([await replaced, document.body.querySelectorAll('[role="dialog"]').length], [settled, 1]);
        assert.ok(document.activeElement === opened(), older.title);
        await press(opened(), '[data-confirm-cancel]');
        assert.deepEqual([await asked, document.activeElement === door], [false, true]);
    }
});

// A window that is no question of this module (New project, a place to connect) may be the one being filled: the keyboard in
// its field says so. From its button the question is as good as asked by that window, and opens as ever.
test('a question gives the keyboard back to the field of a window it came over, not to the control its caller named', async (t) => {
    const { document } = setup(t);
    const sheet = document.body.appendChild(document.createElement('div'));
    sheet.setAttribute('aria-modal', 'true');
    const [field, button, named] = ['input', 'button', 'button'].map((tag) => document.createElement(tag));
    sheet.append(field, button);
    document.body.append(named);
    for (const [at, first, back] of [[field, '[role="dialog"]', field], [button, '[data-confirm-ok]', named]]) {
        at.focus();
        const told = openConfirmDialog({ title: 'Rename failed', alert: true, returnFocus: named });
        assert.ok(document.activeElement === document.body.querySelector(first), `asked from the window's ${at.tagName}`);
        await press(opened(), '[data-confirm-ok]');
        assert.deepEqual([await told, document.activeElement === back], [true, true], `back from it, asked from the ${at.tagName}`);
    }
});
