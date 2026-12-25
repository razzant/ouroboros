import test from 'node:test';
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { bindModelChooser, matchingModelOptions, modelChooserHtml, MODEL_ID_HELP, modelOptions } from '../modules/model_chooser.js';
import { appendHtml, domDouble } from './dom_double.js';
import { overlaid } from './helpers/overlay_page.js';

test('model suggestions filter values and labels without a result-count ceiling', () => {
    const items = Array.from({ length: 40 }, (_, i) => ({ value: `provider/model-${i}`, label: `Reasoner ${i}` }));
    assert.equal(matchingModelOptions(items, 'provider/').length, 40);
    assert.equal(matchingModelOptions(items, 'reasoner 12')[0].value, 'provider/model-12');
    assert.deepEqual(matchingModelOptions(items, 'new-owner-model'), []);
    assert.equal(items.length, 40);
});

test('model choice markup escapes catalog text and retains arbitrary current IDs', () => {
    const html = modelChooserHtml('aria-label="Main model"', 'owner/"<new>', 'main-options', [
        { value: '"<script>', label: '<img src=x>' },
    ]);
    assert.match(html, /value="owner\/&quot;&lt;new&gt;"/);
    assert.doesNotMatch(html, /<script>|<img/);
    assert.match(html, /role="combobox"/);
    assert.match(html, /aria-controls="main-options"/);
    assert.doesNotMatch(html, /datalist/);
    assert.deepEqual(modelOptions(['a', 'a', { id: 'b', name: 'B' }, { value: '', label: 'Engine default' }]), [
        { value: 'a', label: 'a' }, { value: 'b', label: 'B' }, { value: '', label: 'Engine default' },
    ]);
});
test('the supplying-program footer closes the hidden popup outside the selectable list', () => {
    const programs = [{harness: 'future', label: 'Future', programs: [{path: '/vendor/future', version: '7'}]}];
    const html = modelChooserHtml('', 'typed', 'models', [], {programs});
    assert.match(html, /data-model-popup hidden><div id="models" class="scroll-fade-y" role="listbox"><\/div><div class="ui-model-footer"/);
    assert.match(html, /role="group" aria-label="Supplying program"/);
    assert.match(html, /hidden><\/div><\/div><span class="ui-field-help" data-model-custom/);
    assert.equal((html.match(/data-model-footer/g) || []).length, 1);
});

// What the page's overlay leaves alone (web/modules/i18n.js): a node marked so, or inside one, never changes language.
const OVERLAY_SKIPS = '[data-i18n-skip], [data-i18n-authored], [data-i18n-fmt]';

test('an empty suggestion list leaves one help line, without a popup over the form actions', () => {
    // Owner decision 27.11.2026 (#4375 item 1): the words say that any id the source supports can be entered, and
    // promise nothing about its availability; the Model sheet says the same sentence under its field. Plain words of
    // the page, so its overlay says them in the interface language where they stand and again after a switch or a late
    // dictionary (the words beside them, "No matching suggestions…", do the same).
    const HELP = 'You can enter a model ID your source supports.';
    assert.equal(MODEL_ID_HELP, HELP);
    const html = modelChooserHtml('aria-label="Main"', '', 'models', ['vendor/listed']);
    assert.doesNotMatch(html, /Not in this list/);
    const { doc } = domDouble({ parseHtml: true });
    appendHtml(doc.body, html);
    const input = doc.body.querySelector('[data-model-chooser]');
    const status = doc.body.querySelector('[data-model-custom]');
    const empty = () => doc.getElementById('models').querySelector('.ui-model-empty');
    const dispose = bindModelChooser(input);
    const typed = (text) => { input.value = text; input.emit('input'); };
    assert.equal(status.hidden, true, 'nothing typed: no help');
    typed('owner/new-model');
    assert.deepEqual([status.hidden, status.textContent, empty(), input.getAttribute('aria-expanded')], [false, HELP, null, 'false']);
    assert.equal(doc.body.querySelector('[data-model-popup]').hidden, true);
    assert.equal(status.closest(OVERLAY_SKIPS), null, 'the help is still translated in place');
    typed('vendor/listed');
    assert.deepEqual([status.hidden, empty(), input.getAttribute('aria-expanded')], [true, null, 'true'], 'a listed id still has a suggestion');
    dispose();
    // A chooser that does not label an unlisted id keeps its own words for an empty list.
    const { doc: plain } = domDouble({ parseHtml: true });
    appendHtml(plain.body, modelChooserHtml('aria-label="Agent"', '', 'agent', ['vendor/listed'], { labelUnlisted: false }));
    const field = plain.body.querySelector('[data-model-chooser]');
    const disposePlain = bindModelChooser(field);
    field.value = 'owner/new-model';
    field.emit('input');
    assert.equal(plain.getElementById('agent').querySelector('.ui-model-empty').textContent,
        'No matching suggestions. You can keep this model ID.');
    disposePlain();
});

test('the chooser positions against the input and protects its labelled field', () => {
    const source = readFileSync(new URL('../modules/model_chooser.js', import.meta.url), 'utf8');
    assert.match(source, /bindPopoverPosition\(popup, \{ anchor: input, field: input\.closest\('\.ui-field'\) \|\| input \}\)/);
});

test('a model or a host is shown as written and never asked of the translator; the page\'s own options and notes are', () => {
    const { page, asked } = overlaid(() => modelChooserHtml('aria-label="Model"', '', 'models', [{ value: '', label: 'Engine default model' }, { value: 'settings', label: 'Settings' },
        { value: 'quill-1', label: 'Quill One', meta: '$4 in' }, { value: 'quill-2', label: 'quill-2 (shipped list)' }, 'quill@private.test']));
    assert.deepEqual(page.querySelectorAll('[data-model-value]').map((option) => option.textContent), ['Engine default model', 'Settings', 'Quill One $4 in', 'quill-2 (shipped list)', 'quill@private.test']);
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['Engine default model', '{model} (shipped list)', 'Choose a model']) assert.ok(asked.includes(key), `${key} is asked for`);
});
