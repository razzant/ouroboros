/** The granted page module enhances its declared Settings form; catalogs stay server-owned.
 *
 * Language: the host overlay reads this form's fixed words, the host's own Save line among them, and an engine's own
 * declarations (its privacy note, a knob note). Catalog values and measurement sources stay literal, apart from
 * the fixed thinking controls below. A sentence composed here around a catalog name is this
 * page's (`fmt`): a language change says it again where it stands, and nothing else moves. The same words are said
 * again when a fresh catalog changes them, from that catalog. The provider is described by its help and credential
 * note alone (`aria-describedby`), so what a screen reader reads is what is on screen. The owner's choices, focus,
 * half-typed instructions, the device tests and an unread form's block stay as they are. */
import { escapeHtmlAttr as esc, renderSafeField, collectSafeFieldValues } from '/static/modules/ui_primitives.js';
import { fetchJson } from '/static/modules/api_client.js';
import { chromeTextSource, currentLanguage, fmt, isEnglish, lookupString, translateNow, tx, withPassiveLookups }
    from '/static/modules/i18n.js';
import { bindDeviceSettings, devicesHtml, optionWord, returnedTo } from './call_device_settings.js';

export const CONFIG_FIELDS = ['enabled', 'provider', 'model', 'voice', 'instructions', 'pause', 'interruptions', 'thinking', 'search']
    .map(name => ({ name, type: ['enabled', 'interruptions', 'search'].includes(name) ? 'checkbox' : 'text' }));
// The selects whose options a catalog names. Those names stay as the catalog gives them (each select's own accessible
// name is still chrome); the few words of ours among the options are said here.
const NAMED = ['provider', 'model', 'voice', 'thinking'];
// The stock thinking control words, not a provider's arbitrary setting labels.
const THINKING = new Set(['none', 'minimal', 'low', 'medium', 'high', 'xhigh']);
const field = (name, label, type, options, help) => ({ name, label, type, options, help });
const options = rows => rows.map(row => ({ value: row.id, label: row.label || row.id }));
const select = (name, label, rows, value) => {
    const choices = options(rows);
    if (value && !choices.some(row => row.value === value)) {
        choices.push({ value, label: fmt('{value} (not available)', { value }) });
    }
    return field(name, label, 'select', choices);
};
const credentialNote = (catalogs, provider) => {
    const issue = catalogs?.find(row => row.id === provider)?.credential_issue;
    return issue?.code === 'credential_source' ? issue.detail : '';
};
// Older catalogs may say nothing about destination, but the selected engine still receives the call.
const DESTINATION = {
    vision: '{engine} receives call audio, the frames you show, and the call’s context, including the Ouroboros memory '
        + 'and room messages included in the call. The engine does not say where it processes this data.',
    audio: '{engine} receives call audio and the call’s context, including the Ouroboros memory and room messages '
        + 'included in the call. The engine does not say where it processes this data.',
};
const REGION = 'Google does not offer Gemini Live in Russia or Belarus.';
const ENGINE_ABSENT = 'The selected engine is not available. Choose another engine or check its status in Skills.';
const WINDOW = {
    estimator: '{engine}: a declared window of about {tokens} tokens by Ouroboros’s own estimate.',
    provider: '{engine}: a declared window of about {tokens} provider tokens.',
    other: '{engine}: a declared window of about {tokens} tokens.',
};
let formNumber = 0;

/** The engine's help: its own declaration (the overlay reads it, as any skill's help), or ours around its name. */
function engineHelp(catalog, model) {
    if (!catalog) return { text: '', said: false };
    const region = catalog.id === 'gemini_live:gemini' ? REGION : '';
    if (catalog.privacy) return { text: [catalog.privacy, region].filter(Boolean).join(' '), said: false };
    const destination = fmt(DESTINATION[model?.vision ? 'vision' : 'audio'], { engine: catalog.label });
    return { text: [destination, region && tx(region)].filter(Boolean).join(' '), said: true };
}

/** Digits grouped as the reader's language groups them: in Russian "80,000" reads as eighty. */
function grouped(value) {
    const language = isEnglish() ? '' : currentLanguage();
    try { return Number(value).toLocaleString(language ? [language, 'en-US'] : 'en-US'); }
    catch { return Number(value).toLocaleString('en-US'); }
}

function memoryWords(catalog, model) {
    const tokens = model?.facts?.conversation_window_tokens;
    if (!tokens) return tx('The memory window for this selection is not known.');
    const basis = ['estimator', 'provider'].includes(model.facts.basis) ? model.facts.basis : 'other';
    return fmt(WINDOW[basis], { engine: catalog.label, tokens: grouped(tokens) });
}

const defaultLevel = model => model?.thinking_default || model?.thinking_levels?.[0];

/** What the form says for one configuration, in the current language. */
function callSettingsView(config) {
    const catalogs = config.catalogs || [];
    const catalog = catalogs.find(row => row.id === config.provider);
    const model = catalog?.models.find(row => config.model ? row.id === config.model : row.default);
    if (config.thinking && model?.thinking_levels?.length && !model.thinking_levels.includes(config.thinking)) {
        config = {...config, thinking:''};  // a level this model lacks falls back to the model's own default
    }
    const level = defaultLevel(model);
    // The fixed words this page puts among the catalog's names, each on its select's '' option.
    const own = { model: 'Engine’s default model', voice: 'Engine’s default voice',
        thinking: level ? '' : 'Default (lowest)' };
    const fields = [field('enabled', 'Calls (beta)', 'checkbox'),
        select('provider', 'Engine', catalogs, config.provider),
        select('model', 'Model', [{id:'', label:tx(own.model)}, ...(catalog?.models || [])], config.model),
        select('voice', 'Voice', [{id:'', label:tx(own.voice)}, ...(model?.voices || [])], config.voice)];
    const help = engineHelp(catalog, model);
    fields[1].help = help.text;
    const knobs = {
        pause: field('pause', 'Pause before answering', 'select', ['short','normal','long']),
        interruptions: field('interruptions', 'Speaking interrupts Ouroboros', 'checkbox'),
        thinking: field('thinking', 'Thinking', 'select', [{value:'',
            label:level ? fmt('Default ({level})', { level }) : tx(own.thinking)}, ...(model?.thinking_levels || [])]),
        search: field('search', 'Built-in search', 'checkbox'),
    };
    const notes = [];
    for (const [name, spec] of Object.entries(knobs)) {
        if (model?.honours?.includes(name)) fields.push(spec);
        const note = Object.fromEntries(model?.notes || [])[name];
        if (note) notes.push([name, note]);
    }
    fields.push(field('instructions', 'Instructions for calls', 'textarea', undefined, 'Applies to the next call.'));
    return { config, catalog, fields, notes, help, own, level, memory: memoryWords(catalog, model),
        source: model?.facts?.source || '', credential: credentialNote(catalogs, config.provider) };
}

// The window's sentence is this page's words (`fmt`); the source of the measurement is the catalog's, never looked up.
const memoryMarkup = view => `<span data-call-memory-words data-i18n-fmt="call">${esc(view.memory)}</span>${
    view.source ? ` <span data-i18n-skip>${esc(view.source)}</span>` : ''}`;

function settingsMarkup(view) {
    const { catalog, credential } = view;
    return `<div class="settings-section-copy">Calls use this room’s ordinary memory and tools. Changes apply to the next call.</div>
        <p class="settings-inline-note" data-call-engine-absent${catalog ? ' hidden' : ''}>${catalog ? '' : ENGINE_ABSENT}</p>
        <p class="settings-inline-note" data-call-credential-note data-tone="warn" role="status"${credential ? '' : ' hidden'}>${esc(credential)}</p>
        <div class="form-grid two">${view.fields.map(spec => renderSafeField(spec, view.config, {fieldClass:'form-field'})).join('')}</div>
        ${view.notes.map(([name, note]) => `<div class="settings-inline-note" data-call-knob-note="${name}">${esc(note)}</div>`).join('')}
        <p class="settings-inline-note" data-call-memory>${memoryMarkup(view)}</p>`;
}

export const callSettingsHtml = config => settingsMarkup(callSettingsView(config));

/** A call setting saves as it changes; the Settings page's own Save Settings never reaches this form. */
export const autosaves = name => CONFIG_FIELDS.some(spec => spec.name === name);

/** Submit through the host's own Save, after a short pause, and after a Save still in flight. */
export function scheduleSave(form, save, env = globalThis, delay = 150) {
    let timer = 0;
    const submit = () => {
        if (save.disabled) { timer = env.setTimeout(submit, 300); return; }
        form.requestSubmit(save);
    };
    return {
        change() { env.clearTimeout(timer); timer = env.setTimeout(submit, delay); },
        cancel() { env.clearTimeout(timer); },
    };
}

export function mountCallSettings(form, { skill, env = globalThis, read = () => fetchJson(`/api/extensions/${encodeURIComponent(skill)}/config`) } = {}) {
    // Leave an unread host form (including its explicit Edit anyway choice) to the host.
    if (form.dataset.extensionSettingsBlocked) return { ready: Promise.resolve(), dispose() {} };
    const fields = form.querySelector('.form-grid');
    const save = form.querySelector('button[type="submit"]');
    const status = form.querySelector('[data-extension-settings-status]');
    const formId = ++formNumber;
    const noteId = 'call-credential-note-' + formId;
    // `painted` is the configuration the standing drawing says its words from: the choices as drawn, the newest catalogs.
    let disposed = false, draft, painted, availability, devices = null;
    let stopDevices = () => {};
    // The declarative controls are placeholders until the catalog arrives. A failed catalog read must not strand a draft.
    form.dataset.extensionSettingsBlocked = '1';
    for (const field of fields.querySelectorAll('input, select, textarea')) field.disabled = true;
    save.disabled = true;
    const autosave = scheduleSave(form, save, env);
    // What the catalog says about the selection, where it stands: the engine's help and the memory window. A help is
    // the engine's own declaration (the overlay reads it) or our sentence around its name (`data-i18n-fmt`, ours to say
    // again), and the marker follows what the catalog says now. Only what differs is written, so a translation standing
    // in place, the nodes a reader holds, the owner's choices and focus stay.
    function sayCatalogWords(view) {
        const absent = fields.querySelector('[data-call-engine-absent]');
        if (absent) {
            const message = view.catalog ? '' : ENGINE_ABSENT;
            if (chromeTextSource(absent) !== message) absent.textContent = message;
            absent.hidden = !message;
        }
        const engine = form.elements.namedItem('provider');
        let help = engine?.nextElementSibling;
        if (!help?.classList.contains('ui-field-help')) help = null;
        if (help && !view.help.text) help.remove();
        if (engine && view.help.text) {
            if (!help) {
                help = engine.ownerDocument.createElement('small');
                help.className = 'ui-field-help widget-field-help';
                engine.parentElement.append(help);
            }
            help.toggleAttribute('data-i18n-fmt', view.help.said);
            if ((view.help.said ? help.textContent : chromeTextSource(help)) !== view.help.text) {
                help.textContent = view.help.text;
                // The engine's own words are read in the reader's language where they are seen; a level put aside says
                // them when it comes back (section_levels.js).
                if (!view.help.said && help.isConnected) translateNow(help);
            }
        }
        const memory = fields.querySelector('[data-call-memory]');
        const words = memory?.querySelector('[data-call-memory-words]');
        if (!memory) return;
        // The measured source is the catalog's own and is not looked up: it comes and goes with the catalog.
        if (!words || (memory.querySelector('[data-i18n-skip]')?.textContent ?? '') !== view.source) memory.innerHTML = memoryMarkup(view);
        else if (words.textContent !== view.memory) words.textContent = view.memory;
    }
    // The options of the catalog's selects as the current language says them, written only where they differ. A fixed
    // word of ours is read on its own option, mounted by now.
    function sayOptionWords(view) {
        for (const spec of view.fields) {
            const control = NAMED.includes(spec.name) && form.elements.namedItem(spec.name);
            if (!control?.options) continue;
            const labels = new Map(spec.options.map(option => (typeof option === 'object' && option !== null
                ? [String(option.value ?? ''), String(option.label ?? option.value ?? '')] : [String(option), String(option)])));
            for (const option of control.options) {
                const ours = option.value === '' && view.own[spec.name];
                let label = ours ? optionWord(ours, option) : labels.get(option.value);
                if (spec.name === 'thinking' && !isEnglish()) {
                    if (THINKING.has(option.value)) label = optionWord(option.value, option);
                    else if (!option.value && THINKING.has(view.level)) {
                        const legacy = lookupString(`Default (${view.level})`, option, undefined, { key: 'Default ({level})' });
                        if (legacy.found && legacy.text) label = legacy.text;
                    }
                }
                if (label !== undefined && option.textContent !== label) option.textContent = label;
            }
        }
    }
    function paint() {
        const focused = form.ownerDocument.activeElement;
        const name = fields.contains(focused) && focused.name;
        fields.classList.remove('two');
        painted = {...draft};
        const view = callSettingsView(painted);
        const note = fields.querySelector('[data-call-credential-note]');
        if (note) {
            // The live status is the mounted node itself: redraw the section around it so neither it nor an ancestor is ever removed from the document.
            const template = fields.ownerDocument.createElement('template');
            template.innerHTML = settingsMarkup(view);
            const freshNote = template.content.querySelector('[data-call-credential-note]');
            for (const child of Array.from(fields.childNodes)) if (child !== note) child.remove();
            // Fresh nodes that precede the fresh note go before the mounted one; the rest follow it.
            let anchor = note, behindNote = false;
            for (const node of Array.from(template.content.childNodes)) {
                if (node === freshNote) { behindNote = true; continue; }
                if (!behindNote) fields.insertBefore(node, note);
                else { fields.insertBefore(node, anchor.nextSibling); anchor = node; }
            }
        } else {
            fields.innerHTML = settingsMarkup(view);
        }
        // The catalog's names are never looked up; an engine help composed here is this page's to say again.
        for (const named of NAMED) form.elements.namedItem(named)?.setAttribute('data-i18n-skip', '');
        sayOptionWords(view);
        sayCatalogWords(view);
        updateCredentialNote();
        translateNow(fields);  // the fresh words read in this language from their first frame
        if (name) form.elements.namedItem(name)?.focus({preventScroll:true});
    }
    function updateCredentialNote() {
        const note = fields.querySelector('[data-call-credential-note]');
        const engine = form.elements.namedItem('provider');
        const help = engine.nextElementSibling;
        const message = credentialNote(draft.catalogs, draft.provider);
        note.id = noteId;
        // The overlay's translation standing in place is this message: compare its English, so a redraw never churns it.
        if (chromeTextSource(note) !== message) {
            note.textContent = message;
            if (note.isConnected) translateNow(note);
        }
        note.hidden = !message;
        const descriptions = [];
        if (help?.classList.contains('ui-field-help')) {
            help.id = 'call-engine-help-' + formId;
            descriptions.push(help.id);
        }
        if (message) descriptions.push(noteId);
        if (descriptions.length) engine.setAttribute('aria-describedby', descriptions.join(' '));
        else engine.removeAttribute('aria-describedby');
        // The field drew a copy of the help into `aria-description`, which no language change or fresh catalog reaches
        // (the overlay does not read it): the engine is described by the help and the note as they stand on screen.
        engine.removeAttribute('aria-description');
    }
    function refreshAvailability(catalogs) {
        if (disposed || !Array.isArray(catalogs)) return;
        availability = catalogs;
        if (!draft) return;
        draft.catalogs = catalogs;
        if (painted) {
            // The drawing's words follow the newest catalogs where they stand, and so does its next language change.
            painted.catalogs = catalogs;
            language();
        }
        updateCredentialNote();
    }
    const changed = event => {
        if (!draft || !autosaves(event.target.name)) return;
        if (['provider', 'model'].includes(event.target.name)) {
            Object.assign(draft, collectSafeFieldValues(form, CONFIG_FIELDS));
            if (event.target.name === 'provider') draft.model = '';
            draft.voice = '';
            draft.thinking = '';  // a new engine or model starts at its own default level
            paint();
        }
        autosave.change();
    };
    // Another language says the drawing's own words again where they stand: options keep their values and the
    // owner's choice. The overlay re-reads every other word, the host's Save line included; an unread form keeps
    // its block and its failure line (nothing was painted).
    function language() {
        if (disposed || !painted) return;
        withPassiveLookups(() => {
            const view = callSettingsView(painted);
            sayOptionWords(view);
            sayCatalogWords(view);
        });
    }
    const returned = event => { if (returnedTo(form, event)) language(); };
    form.addEventListener('change', changed);
    env.addEventListener?.('ouro:language-changed', language);
    env.addEventListener?.('ouro:settings-page-shown', returned);
    const ready = read().then(config => {
        if (disposed) return;
        if (!Array.isArray(config?.catalogs)) throw new Error('No call settings catalog');
        draft = {...config, catalogs: availability ?? config.catalogs};
        paint();
        devices = form.ownerDocument.createElement('div');
        devices.innerHTML = devicesHtml();
        // The host groups Save with optional actions such as Edit anyway.
        form.insertBefore(devices, save.closest('.settings-extension-actions') || save);
        stopDevices = bindDeviceSettings(devices, env);
        delete form.dataset.extensionSettingsBlocked;
        save.disabled = false;
    }).catch(() => {
        if (!disposed) status.textContent = 'Call settings could not be read. Open this page again to retry.';
    });
    return { ready, refreshAvailability, dispose() {
        disposed = true;
        autosave.cancel();
        form.removeEventListener('change', changed);
        env.removeEventListener?.('ouro:language-changed', language);
        env.removeEventListener?.('ouro:settings-page-shown', returned);
        stopDevices(); devices?.remove();
    } };
}
