import './fixtures/call_modules.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import { installDomDouble } from './dom_double.js';
import { applyPayload } from '../modules/i18n.js';
const { callSettingsHtml, mountCallSettings, scheduleSave, autosaves } = await import('../../skills/live_conversation/ui/call_settings.js');

const catalog = { id:'fixture:voice', label:'Fixture engine', privacy:'Synthetic audio stays here.', models:[
    {id:'first', label:'First model', default:true, vision:false, voices:[{id:'quiet',label:'Quiet'}], honours:['pause'],
        notes:[['thinking','This model has no thinking setting.'],['search','This model cannot search.']],
        facts:{conversation_window_tokens:12345,source:'Measured synthetic route.'}},
    {id:'second',label:'Second model',voices:[{id:'bright',label:'Bright'}],honours:['thinking','search','interruptions'],
        thinking_levels:['small','large'],facts:{conversation_window_tokens:23456,source:'Not yet measured.'}},
] };

test('settings choices, hidden knobs and notes come from the selected catalog', () => {
    const config = { provider:catalog.id, catalogs:[catalog], enabled:true, model:'', voice:'quiet' };
    const first = callSettingsHtml(config);
    assert.match(first, /Fixture engine/);
    assert.match(first, /First model/);
    assert.match(first, /Quiet/);
    assert.match(first, /name="pause"/);
    assert.doesNotMatch(first, /name="thinking"|name="search"/);
    assert.match(first, /This model has no thinking setting/);
    assert.match(first, /Synthetic audio stays here/);
    assert.match(first, /12,345/);
    const second = callSettingsHtml({...config,model:'second'});
    assert.match(second, /name="thinking"/);
    assert.match(second, /value="large"/);
    assert.match(second, /Bright/);
    assert.doesNotMatch(second, /name="pause"/);
    assert.match(second, /Not yet measured/);
    assert.doesNotMatch(second, /Gemini|Grok|OpenAI/);
});

test('an unavailable selected engine is named rather than silently replaced', () => {
    const html = callSettingsHtml({provider:'missing:voice',catalogs:[catalog],model:'lost-model',voice:'lost-voice'});
    assert.match(html, /missing:voice/);
    assert.match(html, /not available/);
    assert.match(html, /value="missing:voice" selected/);
});

test('the Gemini engine choice carries its regional availability note only for Gemini', () => {
    const note = /Google does not offer Gemini Live in Russia or Belarus\./;
    const gemini = { ...catalog, id:'gemini_live:gemini', label:'Gemini' };
    assert.match(callSettingsHtml({provider:gemini.id, catalogs:[gemini,catalog]}), note);
    assert.doesNotMatch(callSettingsHtml({provider:catalog.id, catalogs:[gemini,catalog]}), note);
});

test('memory disclosures keep the catalog window unit and measurement source', () => {
    const render = basis => callSettingsHtml({provider:catalog.id, catalogs:[{...catalog, models:[{
        ...catalog.models[0], facts:{conversation_window_tokens:80000, basis, source:'Measured route.'},
    }]}]});
    assert.match(render('estimator'), /a declared window of about 80,000 tokens by Ouroboros(?:’|&#39;)s own estimate\./);
    assert.match(render('estimator'), /Measured route\./);
    assert.doesNotMatch(render('estimator'), /provider tokens/);
    assert.match(render('provider'), /a declared window of about 80,000 provider tokens\./);
    assert.doesNotMatch(render('provider'), /own estimate/);
    assert.match(callSettingsHtml({provider:'missing',catalogs:[]}), /memory window for this selection is not known/);
});

test('thinking labels its default level honestly and keeps explicit levels and other defaults', () => {
    const thinking = {...catalog.models[1], default:true, notes:[['thinking', 'Fixture thinking note.']]};
    const config = {provider:catalog.id, catalogs:[{...catalog,models:[thinking]}]};
    assert.match(callSettingsHtml({...config, thinking:'obsolete'}), /value="" selected>Default \(small\)<\/option>/);
    const named = {provider:catalog.id, catalogs:[{...catalog,models:[{...thinking, thinking_default:'large'}]}]};
    assert.match(callSettingsHtml({...named, thinking:''}), /value="" selected>Default \(large\)<\/option>/);
    const blank = callSettingsHtml({...config, thinking:''});
    assert.match(blank, /value="" selected>Default \(small\)<\/option>/);
    assert.doesNotMatch(blank, />Engine’s default<\/option>/);
    assert.match(blank, /Engine’s default model/);
    assert.match(blank, /Engine’s default voice/);
    assert.match(blank, /data-call-knob-note="thinking">Fixture thinking note\./);
    assert.match(callSettingsHtml({...config, thinking:'large'}), /value="large" selected/);
    assert.doesNotMatch(callSettingsHtml({provider:catalog.id,catalogs:[catalog]}), /name="thinking"/);
});

test('an unavailable engine offers status guidance without making manual grants the setup flow', () => {
    const available = callSettingsHtml({provider:catalog.id, catalogs:[catalog]});
    const missing = callSettingsHtml({provider:'missing:voice', catalogs:[catalog]});
    assert.match(missing, /Choose another engine or check its status in Skills\./);
    assert.doesNotMatch(missing, /Enable an engine skill|grant its credential/);
    assert.doesNotMatch(available, /check its status in Skills/);
    assert.match(available, /ordinary memory and tools/);
});

test('a source refusal appears only for the selected engine, even when calls are off', () => {
    const blocked = {...catalog, id:'fixture:direct', credential_issue:{code:'credential_source', detail:'Choose an engine or fix <source> in Accounts and keys.'}};
    const config = {provider:blocked.id, catalogs:[blocked,catalog], enabled:false};
    assert.match(callSettingsHtml(config), /data-call-credential-note[^>]*>Choose an engine or fix &lt;source&gt; in Accounts and keys\./);
    assert.match(callSettingsHtml({...config,provider:catalog.id}), /data-call-credential-note[^>]* hidden><\/p>/);
    assert.match(callSettingsHtml({...config,catalogs:[{...blocked,credential_issue:null},catalog]}), /data-call-credential-note[^>]* hidden><\/p>/);
    assert.match(callSettingsHtml(config), /value="fixture:direct" selected/);
});

test('a call setting saves itself through the host Save, once per burst and after a Save in flight', () => {
    const timers = new Map(); let next = 0;
    const env = { setTimeout: (fn) => { timers.set(++next, fn); return next; }, clearTimeout: id => timers.delete(id) };
    const run = () => { const pending = [...timers.values()]; timers.clear(); pending.forEach(fn => fn()); };
    const save = { disabled: false }, submitted = [];
    const form = { requestSubmit: button => submitted.push(button) };
    const autosave = scheduleSave(form, save, env);
    autosave.change(); autosave.change(); autosave.change();
    assert.equal(timers.size, 1);
    run();
    assert.deepEqual(submitted, [save]);
    save.disabled = true;              // the host is still saving
    autosave.change(); run();
    assert.equal(submitted.length, 1);
    save.disabled = false; run();
    assert.equal(submitted.length, 2);
    autosave.change(); autosave.cancel(); run();
    assert.equal(submitted.length, 2);
});

test('only the declared call fields save themselves; device choices stay local', () => {
    for (const name of ['enabled', 'provider', 'model', 'voice', 'instructions', 'pause', 'interruptions', 'thinking', 'search']) {
        assert.equal(autosaves(name), true, name);
    }
    assert.equal(autosaves(''), false);
    assert.equal(autosaves('microphone'), false);
});

test('Calls keeps the host lock and locks its own placeholders until the catalog is read', async () => {
    const field = { disabled: false }, save = { disabled: false }, status = {};
    const fields = { querySelectorAll: () => [field] };
    const form = Object.assign(new EventTarget(), { dataset: { extensionSettingsBlocked: '1' },
        querySelector: selector => ({ '.form-grid': fields, 'button[type="submit"]': save, '[data-extension-settings-status]': status })[selector] });
    const blocked = mountCallSettings(form, { read() { assert.fail('the host still owns the blocked form'); } });
    await blocked.ready;
    blocked.dispose();
    assert.equal(form.dataset.extensionSettingsBlocked, '1');

    delete form.dataset.extensionSettingsBlocked;
    const waiting = mountCallSettings(form, { read: async () => ({ error: 'No catalog yet' }) });
    try {
        assert.equal(field.disabled, true);
        assert.equal(save.disabled, true);
        assert.equal(form.dataset.extensionSettingsBlocked, '1');
        await waiting.ready;
        assert.equal(field.disabled, true);
        assert.equal(save.disabled, true);
        assert.match(status.textContent, /Open this page again to retry/);
    } finally { waiting.dispose(); }
});

// --- The mounted form on the DOM double, with no overlay over it: what the page says itself, and in which nodes. ---------
function callsHarness() {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    const env = Object.assign(dom.doc.defaultView, { setTimeout: () => 0, clearTimeout() {}, requestAnimationFrame: () => 0,
        cancelAnimationFrame() {}, localStorage: { getItem: () => null, setItem() {} },
        navigator: { mediaDevices: { enumerateDevices: async () => [] } } });
    const form = dom.doc.createElement('form');
    form.innerHTML = '<div class="form-grid two"><input name="provider"></div>'
        + '<div class="settings-extension-actions"><button type="submit">Save</button></div>'
        + '<p class="settings-inline-note" data-extension-settings-status role="status"></p>';
    form.elements = { namedItem: name => form.querySelector(`[name="${name}"]`) };
    dom.doc.body.append(form);
    return { doc: dom.doc, env, form, $: selector => form.querySelector(selector), done: dom.restore };
}
async function mountCalls(h, catalogs) {
    const calls = mountCallSettings(h.form, { env: h.env,
        read: async () => structuredClone({ provider: catalog.id, catalogs, enabled: true, model: '', voice: '' }) });
    await calls.ready;
    await new Promise(resolve => setImmediate(resolve));  // the device list
    return calls;
}
const ENGLISH = { language: 'en', english: true, entries: {} };
// Another language takes effect with no document, so no overlay runs over the form: only what the page says again.
function speak(h, payload) {
    const { document } = globalThis;
    globalThis.document = undefined;
    try { applyPayload(payload); } finally { globalThis.document = document; }
    h.env.emit('ouro:language-changed', {});
}

test('Calls describes the engine by the help and the note as they stand, a fresh catalog included', async () => {
    const h = callsHarness();
    let calls;
    try {
        calls = await mountCalls(h, [catalog]);
        const engine = h.form.elements.namedItem('provider'), help = engine.nextElementSibling;
        // What a screen reader reads is what the engine points at; a copy drawn once into the field would go stale.
        const described = () => engine.getAttribute('aria-describedby').split(' ').map(id => h.doc.getElementById(id).textContent).join(' ');
        assert.equal(help.textContent, 'Synthetic audio stays here.');
        assert.equal(engine.getAttribute('aria-description'), null);
        assert.equal(described(), 'Synthetic audio stays here.');

        // A fresh catalog: another declaration and a refused credential, said at once in the nodes already there.
        const issue = { code: 'credential_source', detail: 'Fix the source in Accounts and keys.' };
        calls.refreshAvailability([{ ...catalog, privacy: 'A newer declaration.', credential_issue: issue }]);
        assert.equal(engine.nextElementSibling, help);
        assert.equal(help.textContent, 'A newer declaration.');
        assert.equal(engine.getAttribute('aria-description'), null);
        assert.equal(described(), 'A newer declaration. Fix the source in Accounts and keys.');

        // It no longer declares: the sentence this page composes around the engine's name takes its place, and is this page's to say.
        calls.refreshAvailability([{ ...catalog, privacy: '' }]);
        assert.match(help.textContent, /^Fixture engine receives call audio and the call’s context, including the Ouroboros memory/);
        assert.equal(help.hasAttribute('data-i18n-fmt'), true);
        assert.equal(described(), help.textContent);

        // Declared again: the engine's own words, which the overlay reads.
        calls.refreshAvailability([catalog]);
        assert.equal(help.textContent, 'Synthetic audio stays here.');
        assert.equal(help.hasAttribute('data-i18n-fmt'), false);
        assert.equal(engine.nextElementSibling, help);

        calls.refreshAvailability([]);
        assert.equal(engine.nextElementSibling, null, 'the removed engine no longer describes the selection');
        assert.equal(engine.getAttribute('aria-describedby'), null);
        assert.equal(h.$('[data-call-engine-absent]').hidden, false);
        calls.refreshAvailability([catalog]);
        assert.equal(h.form.elements.namedItem('provider'), engine);
        assert.equal(h.$('[data-call-engine-absent]').hidden, true);
        assert.equal(described(), 'Synthetic audio stays here.');
    } finally { calls?.dispose(); h.done(); }
});

test('a language change says the newest catalog, in the nodes the form already has', async () => {
    const h = callsHarness();
    let calls;
    try {
        calls = await mountCalls(h, [catalog]);
        const engine = h.form.elements.namedItem('provider'), help = engine.nextElementSibling;
        const sentence = () => h.$('[data-call-memory-words]');
        const source = () => h.$('[data-call-memory]').querySelector('[data-i18n-skip]')?.textContent;
        assert.equal(sentence().textContent, 'Fixture engine: a declared window of about 12,345 tokens.');
        assert.equal(source(), 'Measured synthetic route.');

        // The catalog read again: another name, window and source, and no declaration of the engine's own.
        const measured = { conversation_window_tokens: 54321, basis: 'provider' };
        const fresh = { ...catalog, label: 'Newer engine', privacy: '', models: [
            { ...catalog.models[0], facts: { ...measured, source: 'A newer measurement.' } }, catalog.models[1]] };
        Object.defineProperty(engine, 'options', { get: () => engine.querySelectorAll('option') });
        const currentOption = () => engine.querySelector('option');
        const option = currentOption();
        option.value = option.getAttribute('value');
        engine.value = option.value;
        engine.focus();
        const provider = engine.value;
        calls.refreshAvailability([fresh]);
        assert.equal(currentOption(), option);
        assert.equal(option.textContent, 'Newer engine');
        assert.equal(engine.value, provider);
        assert.equal(engine.ownerDocument.activeElement, engine);
        assert.equal(sentence().textContent, 'Newer engine: a declared window of about 54,321 provider tokens.');
        assert.equal(source(), 'A newer measurement.');
        assert.match(help.textContent, /^Newer engine receives call audio/);

        // The words follow the catalog as it stands now, not the one the form was drawn from, and nothing is drawn again.
        const composed = help.textContent.replace('Newer engine', '{engine}');  // the help's template is its key
        speak(h, { language: 'ru', entries: {
            '{engine}: a declared window of about {tokens} provider tokens.': { text: '{engine}: заявленное окно около {tokens} токенов провайдера.' },
            [composed]: { text: '{engine} получает звук звонка.' } } });
        const said = sentence();
        assert.match(said.textContent, /^Newer engine: заявленное окно около 54\s321 токенов провайдера\.$/u);
        assert.equal(source(), 'A newer measurement.');
        assert.equal(help.textContent, 'Newer engine получает звук звонка.');
        assert.equal(help.hasAttribute('data-i18n-fmt'), true);
        assert.equal(engine.nextElementSibling, help);
        speak(h, ENGLISH);
        assert.equal(sentence(), said);
        assert.equal(said.textContent, 'Newer engine: a declared window of about 54,321 provider tokens.');
        assert.match(help.textContent, /^Newer engine receives call audio/);

        // A measurement that names no source leaves none beside the sentence; one that names it again brings it back.
        calls.refreshAvailability([{ ...fresh, models: [{ ...fresh.models[0], facts: measured }, catalog.models[1]] }]);
        assert.equal(source(), undefined);
        assert.equal(sentence().textContent, 'Newer engine: a declared window of about 54,321 provider tokens.');
        calls.refreshAvailability([fresh]);
        assert.equal(source(), 'A newer measurement.');
    } finally { speak(h, ENGLISH); calls?.dispose(); h.done(); }
});
