/** The granted page module enhances its declared Settings form; catalogs stay server-owned. */
import { escapeHtmlAttr as esc, renderSafeField, collectSafeFieldValues } from '/static/modules/ui_primitives.js';
import { fetchJson } from '/static/modules/api_client.js';
import { bindDeviceSettings, devicesHtml } from './call_device_settings.js';

export const CONFIG_FIELDS = ['enabled', 'provider', 'model', 'voice', 'instructions', 'pause', 'interruptions', 'thinking', 'search']
    .map(name => ({ name, type: ['enabled', 'interruptions', 'search'].includes(name) ? 'checkbox' : 'text' }));
const field = (name, label, type, options, help) => ({ name, label, type, options, help });
const options = rows => rows.map(row => ({ value: row.id, label: row.label || row.id }));
const select = (name, label, rows, value) => {
    const choices = options(rows);
    if (value && !choices.some(row => row.value === value)) choices.push({ value, label: `${value} (not available)` });
    return field(name, label, 'select', choices);
};
const credentialNote = (catalogs, provider) => {
    const issue = catalogs?.find(row => row.id === provider)?.credential_issue;
    return issue?.code === 'credential_source' ? issue.detail : '';
};
let formNumber = 0;

export function callSettingsHtml(config) {
    const catalogs = config.catalogs || [];
    const catalog = catalogs.find(row => row.id === config.provider);
    const model = catalog?.models.find(row => config.model ? row.id === config.model : row.default);
    if (config.thinking && model?.thinking_levels?.length && !model.thinking_levels.includes(config.thinking)) {
        config = {...config, thinking:''};  // a level this model lacks falls back to the model's own default
    }
    const fields = [field('enabled', 'Calls (beta)', 'checkbox'),
        select('provider', 'Engine', catalogs, config.provider),
        select('model', 'Model', [{id:'',label:"Engine’s default model"}, ...(catalog?.models || [])], config.model),
        select('voice', 'Voice', [{id:'',label:"Engine’s default voice"}, ...(model?.voices || [])], config.voice)];
    // Older catalogs may say nothing about destination, but the selected engine still receives the call.
    const media = model?.vision ? 'call audio, the frames you show, and' : 'call audio and';
    const privacy = catalog && (catalog.privacy || `${catalog.label} receives ${media} the call’s context, `
        + 'including the Ouroboros memory and room messages included in the call. '
        + 'The engine does not say where it processes this data.');
    fields[1].help = [privacy, catalog?.id === 'gemini_live:gemini'
        ? 'Google does not offer Gemini Live in Russia or Belarus.' : ''].filter(Boolean).join(' ');
    const knobs = {
        pause: field('pause', 'Pause before answering', 'select', ['short','normal','long']),
        interruptions: field('interruptions', 'Speaking interrupts Ouroboros', 'checkbox'),
        thinking: field('thinking', 'Thinking', 'select', [{value:'',label:`Default (${model?.thinking_default || model?.thinking_levels?.[0] || 'lowest'})`}, ...(model?.thinking_levels || [])]),
        search: field('search', 'Built-in search', 'checkbox'),
    };
    const notes = [];
    for (const [name, spec] of Object.entries(knobs)) {
        if (model?.honours?.includes(name)) fields.push(spec);
        const note = Object.fromEntries(model?.notes || [])[name];
        if (note) notes.push(`<div class="settings-inline-note" data-call-knob-note="${name}">${esc(note)}</div>`);
    }
    fields.push(field('instructions', 'Instructions for calls', 'textarea', undefined, 'Applies to the next call.'));
    const window = model?.facts?.conversation_window_tokens;
    const unit = model?.facts?.basis === 'estimator' ? 'tokens by Ouroboros’s own estimate'
        : model?.facts?.basis === 'provider' ? 'provider tokens' : 'tokens';
    const memory = window ? `${catalog.label}: a declared window of about ${Number(window).toLocaleString('en-US')} ${unit}.`
        : 'The memory window for this selection is not known.';
    const credential = credentialNote(catalogs, config.provider);
    return `<div class="settings-section-copy">Calls use this room’s ordinary memory and tools. Changes apply to the next call.</div>
        ${!catalog ? '<p class="settings-inline-note">The selected engine is not available. Choose another engine or check its status in Skills.</p>' : ''}
        <p class="settings-inline-note" data-call-credential-note data-tone="warn" role="status"${credential ? '' : ' hidden'}>${esc(credential)}</p>
        <div class="form-grid two">${fields.map(spec => renderSafeField(spec, config, {fieldClass:'form-field'})).join('')}</div>
        ${notes.join('')}
        <p class="settings-inline-note" data-call-memory>${esc(memory)} ${esc(model?.facts?.source || '')}</p>`;
}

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
    let disposed = false, draft, availability, devices = null;
    let stopDevices = () => {};
    // The declarative controls are placeholders until the catalog arrives. A failed catalog read must not strand a draft.
    form.dataset.extensionSettingsBlocked = '1';
    for (const field of fields.querySelectorAll('input, select, textarea')) field.disabled = true;
    save.disabled = true;
    const autosave = scheduleSave(form, save, env);
    function paint() {
        const focused = form.ownerDocument.activeElement;
        const name = fields.contains(focused) && focused.name;
        fields.classList.remove('two');
        const note = fields.querySelector('[data-call-credential-note]');
        if (note) {
            // The live status is the mounted node itself: redraw the section around it so neither it nor an ancestor is ever removed from the document.
            const template = fields.ownerDocument.createElement('template');
            template.innerHTML = callSettingsHtml(draft);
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
            fields.innerHTML = callSettingsHtml(draft);
        }
        updateCredentialNote();
        if (name) form.elements.namedItem(name)?.focus({preventScroll:true});
    }
    function updateCredentialNote() {
        const note = fields.querySelector('[data-call-credential-note]');
        const engine = form.elements.namedItem('provider');
        const help = engine.nextElementSibling;
        const message = credentialNote(draft.catalogs, draft.provider);
        note.id = noteId;
        if (note.textContent !== message) note.textContent = message;
        note.hidden = !message;
        const descriptions = [];
        if (help?.classList.contains('ui-field-help')) {
            help.id = 'call-engine-help-' + formId;
            descriptions.push(help.id);
        }
        if (message) descriptions.push(noteId);
        if (descriptions.length) engine.setAttribute('aria-describedby', descriptions.join(' '));
        else engine.removeAttribute('aria-describedby');
    }
    function refreshAvailability(catalogs) {
        if (disposed || !Array.isArray(catalogs)) return;
        availability = catalogs;
        if (!draft) return;
        draft.catalogs = catalogs;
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
    form.addEventListener('change', changed);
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
        stopDevices(); devices?.remove();
    } };
}
