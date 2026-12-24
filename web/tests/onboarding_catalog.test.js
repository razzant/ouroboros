// The wizard's catalog reads (onboarding_catalog.js): what the press that lists a server's models says when it is refused.
import assert from 'node:assert/strict';
import test from 'node:test';
import { bindCompatibleModelLoader } from '../modules/onboarding_catalog.js';
import { overlayPage } from './helpers/overlay_page.js';

test('a server\'s refusal is never asked of the translator; the sentence that says it is', async (t) => {
    const page = overlayPage(t);
    const step = page.draw('<select id="compatible-model-source"></select><button id="load-compatible-models"></button><p id="compatible-load-status"></p>');
    const [source, press, status] = step.children;
    source.value = 'openai-compatible';
    page.doc.body.append(step);
    page.doc.getElementById = (id) => step.children.find((node) => node.getAttribute('id') === id);
    t.mock.method(globalThis, 'fetch', async () => new Response(JSON.stringify({ error: 'quill@private.test refused' }), { status: 502 }));
    bindCompatibleModelLoader(() => ({ OPENAI_COMPATIBLE_BASE_URL: 'https://quill.test/v1' }), () => assert.fail('nothing was listed'));
    press.click();
    for (let turn = 0; turn < 10; turn += 1) await new Promise((resolve) => setImmediate(resolve));
    page.read(status);
    assert.equal(status.textContent, 'Could not load models: quill@private.test refused. You can type a model ID below.');
    assert.deepEqual(page.asked(), ['Could not load models: {error}. You can type a model ID below.']);
});
