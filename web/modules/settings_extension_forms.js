/** Skill forms and skill sources, pages of Extensions (docs/DESIGN.md "Settings"; extensions.js opens them, their old
 * Settings addresses lead there).
 *
 * `skill` lists the skills that registered a settings form, one door each; search lands on it by the names this
 * list had ("Extension Settings", under Advanced). `skill/<id>` is the form a skill registered (its reviewed,
 * host-rendered settings sections), opened from that list, the skill's card, a place's Connect, Voice and calls,
 * and search. Each opened form has its own host element, `#extension-settings-sections`. A jump retains that same
 * host until its return is consumed or cleared; ordinary closure releases clean forms. Skill modules bind each drawing
 * and only their forms in the page. Only that skill's routes are read, and `ouro:extension-settings-mounted` tells
 * a skill's own page module that its form stands (the bundled Calls skill enhances its form on it). The host draws
 * every field, reads the stored values from the route it posts to and owns the Save outcome.
 *
 * `skill-sources` is where skills come from on this computer: the skills folder and the ClawHub address, two rows
 * that save themselves (settings_rows.js). It is opened over Sources and from search. */

import { apiClient, apiFetch, cleanExtensionRoute, extensionRoutePath } from './api_client.js';
import { getContributions } from './contributions.js';
import { extensionActionStatus } from './extension_status_text.js';
import { callModelRefusal } from './host_notice_text.js';
import { fmt } from './i18n.js';
import { bindSettingRows, settingsRow } from './settings_controls.js';
import { registerSettingsPage } from './settings_pages.js';
import { rowsOf } from './settings_rows.js';
import { skillTitle } from './skill_presentation.js';
import { collectSafeFieldValues, normalizeTone, renderSafeField, setInlineStatus } from './ui_helpers.js';
import { errorWords, setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { createWidgetScrollFades, renderWidgetJson } from './widget_render.js';

const pendingExtensionSettings = new Set();

// A declarative extension form must show what is STORED (posting the bare schema once unbound the
// Telegram skill's owner chat id). The host reads the current values from the SAME route it posts
// to. A route with no GET handler (404/405) cannot say what is stored: its fields start locked
// behind a warning until the owner chooses Edit anyway; any other failed read leaves both fields and Save locked
// until a new read, and a successful `{}` is a real empty document.
const EXTENSION_VALUES_UNREADABLE = 'Current values could not be read; Save is disabled so it does not overwrite them. Open this page again to retry.';
const EXTENSION_VALUES_UNAVAILABLE = 'Current values are unavailable. These are defaults. Sending this form may change saved settings.';
const EXTENSION_EDITING_UNREAD = 'You chose to edit without reading the saved values. Review every field before sending.';

const extensionFormKey = (section, component, idx) =>
    `${section.key || `${section.skill}:${section.section_id}`}:${component.id || idx}`;

/** Read one form's stored values from its own route: `read` is ok, unsupported or failed. Exported for node tests. */
export async function readExtensionFormValues(skill, route) {
    try {
        const resp = await apiFetch(extensionRoutePath(skill, route));
        if (resp.status === 404 || resp.status === 405) return { values: {}, read: 'unsupported' };
        if (!resp.ok) return { values: {}, read: 'failed' };
        const data = await resp.json();
        if (!data || typeof data !== 'object' || Array.isArray(data)) return { values: {}, read: 'failed' };
        return { values: data, read: 'ok' };
    } catch {
        return { values: {}, read: 'failed' };
    }
}

/** A form or action whose fields are all read-only: it reports a status, and its submit is a check, not a save. */
export function isStatusForm(component = {}) {
    const fields = Array.isArray(component.fields) ? component.fields : [];
    return fields.length > 0 && fields.every((field) => Boolean(field?.disabled));
}

const submitLabel = (spec, check) => spec.submit_label || spec.label || (check ? 'Check status' : 'Save');

/** A result whose words are partly a skill's own: `lead` is the host's framing, read by the overlay in the interface
 *  language; `said` is what the skill answered (its message, the states it reports), which can name an account or an
 *  address, so it stands as written beside the lead and never becomes a lookup. */
function setOutcome(node, { lead = '', said = '', tone = 'muted', ends = false }) {
    if (!said) { setResult(node, { text: lead, tone, ends }); return; }
    if (!lead) { setResult(node, { text: said, tone, ends, authored: true }); return; }
    setResult(node, { text: lead, tone, ends });
    const words = node.ownerDocument.createElement('span');
    words.dataset.i18nAuthored = '';
    words.textContent = ` ${said}`;
    node.append(words);
}

// The refusals a Save says in the interface language besides a missing model: the constant sentences the bundled Calls
// Save and its core checks write. Any other answer stays its own words, so no reply ever becomes a dictionary key.
const SAVE_REFUSALS = [  // [template, the code its `error` opens with, the phrase's own code when that differs]
    ['instructions must be text up to 8000 characters', 'configuration', 'call_instructions_invalid'],
    ['Choose an engine.', 'configuration'],
    ['The selected engine is not loaded.', 'provider_unavailable'],
    ["Choose a voice from the selected model's catalog.", 'voice_unavailable'],
    ["Choose a thinking level from the selected model's catalog.", 'configuration'],
];

function settingsRefusal(body) {
    const model = callModelRefusal(body);
    if (model) return model;
    const notice = body?.notice, values = notice?.values;
    const known = SAVE_REFUSALS.find(([template, code, said = code]) => notice?.template === template
        && notice.code === said && body.error === `${code}: ${template}`);
    if (!known || body.ok !== false || Object.keys(notice).length !== 3
        || !values || typeof values !== 'object' || Array.isArray(values) || Object.keys(values).length !== 0) return null;
    return { code: notice.code, template: notice.template, values: {} };
}

/** A refused Save whose phrase the host owns: that phrase composed in the interface language (its template is the only
 *  key, its values stand as written), the answer's English behind Details. */
const SAVED_REFUSALS = new WeakMap();  // the live result node owns the values; replacing it releases them
// An empty stored translation still says the English: the line keeps a phrase, and a later language says it again.
const phraseWords = ({ template, values }, passive = false) => fmt(template, values, template, { passive })
    || template.replace(/\{([A-Za-z_][A-Za-z0-9_]*)\}/g, (slot, name) => (name in values ? String(values[name]) : slot));
function setHostRefusal(node, err, refusal) {
    setResult(node, { ...errorWords(err), text: phraseWords(refusal), authored: true });
    // The overlay leaves composed words alone (`data-i18n-fmt`), as it leaves authored ones.
    const words = [...(node.children || [])].find((child) => child?.dataset && 'i18nAuthored' in child.dataset);
    if (words) {
        delete words.dataset.i18nAuthored;
        words.dataset.i18nFmt = refusal.template;
        SAVED_REFUSALS.set(words, refusal);
    }
}

export async function renderExtensionSettingsSections(root, sections, {
    isCurrent = () => true, edits = new Map(), nextEdit = () => Symbol(), scrollFades,
} = {}) {
    const host = root.querySelector('#extension-settings-sections');
    if (!host) return;
    const painted = () => {
        scrollFades?.sync();
        globalThis.window?.dispatchEvent(new CustomEvent('ouro:extension-settings-mounted', { detail: { root: host } }));
    };
    const items = Array.isArray(sections) ? sections : [];
    if (!items.length) {
        host.innerHTML = '<div class="muted">No extension settings registered.</div>';
        painted();
        return;
    }
    const hydrated = new Map();
    await Promise.all(items.flatMap((section) => (Array.isArray(section.render?.components) ? section.render.components : [])
        .map(async (component, idx) => {
            const rawRoute = component.route || component.api_route || '';
            // Only a component with fields has values to read; an action's route is a
            // side effect and must not be probed on every Settings load.
            if (!['form', 'action'].includes(String(component.type || '')) || !cleanExtensionRoute(rawRoute)) return;
            if (!(Array.isArray(component.fields) && component.fields.length)) return;
            hydrated.set(extensionFormKey(section, component, idx),
                await readExtensionFormValues(section.skill || '', rawRoute));
        })));
    // A newer load or an owner edit may have landed while those reads were in
    // flight; a stale hydration must never overwrite the newer render.
    if (!isCurrent()) return;
    const formSpecs = new Map();
    const componentHtml = (section, component, idx) => {
        const type = String(component.type || '');
        if (type === 'markdown') {
            return `<div class="settings-section-copy">${escapeHtml(component.text || '')}</div>`;
        }
        if (type === 'json') {
            return renderWidgetJson(component.value || component.data || {}, component.label || 'JSON');
        }
        if (type === 'form' || type === 'action') {
            const fields = Array.isArray(component.fields) ? component.fields : [];
            const rawRoute = component.route || component.api_route || '';
            if (!cleanExtensionRoute(rawRoute)) {
                return '<div class="settings-inline-note">Invalid extension settings route.</div>';
            }
            const formKey = extensionFormKey(section, component, idx);
            formSpecs.set(formKey, component);
            // Fieldless actions are never read, so they keep `ok`.
            const { values = {}, read = 'ok' } = hydrated.get(formKey) || {};
            const disabled = Boolean(component.disabled);
            // Every field read-only: the form shows what its route reports, and its submit checks again.
            const check = isStatusForm(component);
            const unread = read === 'unsupported' && !disabled;
            const failed = read === 'failed';
            const fieldOptions = {
                disabled: disabled || failed || unread,
                fieldClass: 'form-field ui-field',
                inlineClass: 'settings-extension-checkbox ui-field ui-field-inline',
                helpClass: 'settings-inline-note ui-field-help',
            };
            return `
                <form class="settings-extension-form" data-extension-settings-form data-extension-settings-key="${escapeHtml(formKey)}" data-skill="${escapeHtml(section.skill || '')}" data-route="${escapeHtml(rawRoute)}"${failed || unread ? ' data-extension-settings-blocked="1"' : ''}>
                    ${unread ? `<div class="settings-inline-status" data-extension-settings-read data-tone="${normalizeTone('warn')}">${escapeHtml(EXTENSION_VALUES_UNAVAILABLE)}</div>` : ''}
                    <div class="form-grid two">${fields.map((field) => renderSafeField(field, values, fieldOptions)).join('')}</div>
                    <div class="settings-extension-actions ui-action-row">
                        <button class="btn${check ? ' btn-default' : type === 'form' ? ' btn-save' : ''}"${type === 'form' || check ? '' : ' data-primary'} type="submit"${disabled || failed || unread ? ' disabled' : ''}>${escapeHtml(submitLabel(component, check))}</button>
                        ${unread ? '<button class="btn btn-default" type="button" data-extension-settings-edit-anyway>Edit anyway</button>' : ''}
                        <div class="ui-result" data-extension-settings-status${failed ? ` data-tone="${normalizeTone('warn')}"` : ''}>${failed ? escapeHtml(EXTENSION_VALUES_UNREADABLE) : ''}</div>
                    </div>
                </form>
            `;
        }
        return `<div class="settings-inline-note">${escapeHtml(fmt('Unsupported extension settings component {number}: {type}', { number: idx + 1, type: type || { own: 'unknown' } }))}</div>`;
    };
    host.innerHTML = items.map((section) => {
        const id = section.title ? '' : section.section_id || section.key || '';  // its form's title translates, an id never
        const components = Array.isArray(section.render?.components) ? section.render.components : [];
        return `
            <article class="settings-extension-section">
                <div class="settings-extension-section-head">
                    <strong${id ? ' data-i18n-authored' : ''}>${escapeHtml(section.title || id || 'Extension settings')}</strong>
                    ${section.skill ? `<span class="settings-inline-note">${escapeHtml(fmt('from {skill}', { skill: section.skill }))}</span>` : ''}
                </div>
                <div class="settings-extension-components">
                    ${components.length ? components.map((component, idx) => componentHtml(section, component, idx)).join('') : '<div class="muted">No declarative components.</div>'}
                </div>
            </article>
        `;
    }).join('');
    host.querySelectorAll('[data-extension-settings-form]').forEach((form) => {
        const spec = formSpecs.get(form.dataset.extensionSettingsKey) || {};
        const fields = Array.isArray(spec.fields) ? spec.fields : [];
        const result = form.querySelector('[data-extension-settings-status]');
        const onEdit = (event) => {
            const field = event.target;
            if (form.dataset.extensionSettingsBlocked || field.disabled || !field.name
                || form.elements?.namedItem?.(field.name) !== field
                || !fields.some((item) => !item?.disabled && String(item?.name || '') === field.name)) return;
            // Text already reported its edit on input. Blur may deliver change after Save.
            if (event.type === 'change' && field.matches('textarea, input:not([type="checkbox"]):not([type="radio"])')) return;
            edits.set(form, nextEdit());
            setResult(result, {});
        };
        // Capture before a skill's own change handler can redraw its controls. Only a field we submit owns a draft.
        form.addEventListener('input', onEdit, true);
        form.addEventListener('change', onEdit, true);
        // The owner's explicit choice to send this form without its stored values: it unlocks
        // the fields the schema does not disable, and Save sends every one of them as before.
        form.querySelector('[data-extension-settings-edit-anyway]')?.addEventListener('click', (event) => {
            for (const field of fields) {
                const input = field.disabled ? null : form.elements?.namedItem?.(String(field.name || ''));
                if (input) input.disabled = false;
            }
            delete form.dataset.extensionSettingsBlocked;
            form.querySelector('button[type="submit"]').disabled = false;
            event.currentTarget.disabled = true;
            setInlineStatus(form.querySelector('[data-extension-settings-read]'), EXTENSION_EDITING_UNREAD, 'warn');
        });
        form.addEventListener('submit', async (event) => {
            event.preventDefault();
            const status = form.querySelector('[data-extension-settings-status]');
            const skill = form.dataset.skill || '';
            const route = form.dataset.route || '';
            const requestKey = `${skill}:${route}`;
            if (!skill || !route || spec.disabled || form.dataset.extensionSettingsBlocked
                || pendingExtensionSettings.has(requestKey)) return;
            const values = collectSafeFieldValues(form, fields);
            const sentRevision = edits.get(form);
            const button = form.querySelector('button[type="submit"]');
            const check = isStatusForm(spec);
            const busy = spec.busy_label || (check ? 'Checking…' : 'Saving…');
            pendingExtensionSettings.add(requestKey);
            if (button) {
                button.disabled = true;
                button.textContent = busy;
            }
            setResult(status, { text: busy, tone: 'muted' });
            try {
                const cleanRoute = cleanExtensionRoute(route);
                if (!cleanRoute) throw new Error('invalid extension settings route');
                const resp = await apiFetch(extensionRoutePath(skill, route), {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(values),
                });
                const data = await resp.json().catch(() => ({}));
                if (!resp.ok || data.error) {
                    throw Object.assign(new Error(data.error || `HTTP ${resp.status}`), { status: resp.ok ? undefined : resp.status, body: data });
                }
                // A read-only field shows what the route answered just now, from the same source as its
                // first render; an editable one keeps what the owner typed.
                for (const field of fields) {
                    const name = String(field?.name || '');
                    const input = field?.disabled && name && Object.prototype.hasOwnProperty.call(data, name)
                        ? form.elements?.namedItem?.(name) : null;
                    if (!input) continue;
                    if (input.type === 'checkbox') input.checked = Boolean(data[name]);
                    else input.value = String(data[name] ?? '');
                }
                const { text: said, tone } = extensionActionStatus(data, '');
                if (data.ok === false) {
                    setOutcome(status, { lead: said ? '' : 'Request failed.', said, tone: 'danger' });
                    return;
                }
                const fallback = check ? 'Status checked.' : 'Saved.';
                // A status check can echo its fixed acknowledgement. Other answers stand as written.
                const reply = check && said === fallback ? '' : said;
                const stillSent = edits.get(form) === sentRevision;
                if (!check && !stillSent) {
                    // The lead already says the earlier changes were saved: a bare "Saved." adds nothing to it.
                    setOutcome(status, { lead: 'Earlier changes saved. Your latest edits are unsaved.',
                        said: said === fallback ? '' : said, tone: 'warn' });
                } else {
                    setOutcome(status, { lead: reply ? '' : fallback, said: reply, tone, ends: tone === 'ok' });
                }
                // A check saves nothing, so it announces no settings change to other pages.
                if (!check) {
                    if (stillSent) edits.delete(form);
                    globalThis.window?.dispatchEvent(new CustomEvent('ouro:settings-updated', {
                        detail: { reason: 'extension settings saved', source: 'settings', skill, route },
                    }));
                }
            } catch (err) {
                // The extension's reason can quote a saved field. It belongs to this result, not the dictionary, unless
                // it is a refusal the host words itself.
                const refusal = settingsRefusal(err?.body);
                if (refusal) setHostRefusal(status, err, refusal);
                else setResult(status, errorWords(err, { authored: true }));
            } finally {
                pendingExtensionSettings.delete(requestKey);
                if (button) {
                    button.disabled = Boolean(spec.disabled);
                    button.textContent = submitLabel(spec, check);
                }
            }
        });
    });
    // Already-granted page modules may enhance their own declared forms. The
    // schema, hydration, write route and Save outcome remain host-owned.
    painted();
}

/* ---- The pages ----------------------------------------------------------------------------------------------- */

// The page the owner is looking at: the section that opened it is shown, this path is its top level and the window is
// not hidden (section_levels.js onScreen). A lifecycle signal reads only for a page on screen; a read already on its
// way paints only while its page still is (a mount outside a section has no such fact and paints as it always did).
// A page left or covered is read and drawn again by the shell's "shown" signal when it comes back.
const onScreen = (ctx, path) => Boolean(ctx?.onScreen?.(path));
const stillShown = (ctx, path) => typeof ctx?.onScreen !== 'function' || ctx.onScreen(path);
const FORMS = new Map();  // skill id → { skill, name, sections }: what the last read of the installed skills says
// The order of those reads, the newest answer and the skills it lists (an answer without a list leaves the last one).
let skillsAsked = 0, skillsHeard = { order: 0, data: null, skills: [] };
const SKILL_READERS = new Set();

/** The installed skills as the newest answer lists them, whichever surface read them. */
export const installedSkills = () => skillsHeard.skills;
/** Hear each newer answer; returns the disposer. */
export function onSkillsRead(listener) {
    SKILL_READERS.add(listener);
    return () => SKILL_READERS.delete(listener);
}

/** One read of the installed skills (`GET /api/extensions`, a passive read). It answers the list and remembers which
 *  skills registered a settings form, for the skill page, its title and search. An answer older than one already here
 *  changes nothing: its reader is given that newer one. */
export async function readSkills({ signal } = {}) {
    const order = ++skillsAsked, data = await apiClient.extensions({ signal });
    if (order < skillsHeard.order) return skillsHeard.data;
    skillsHeard = { order, data, skills: Array.isArray(data?.skills) ? data.skills : skillsHeard.skills };
    const names = new Map((Array.isArray(data?.skills) ? data.skills : []).map((skill) => [String(skill?.name || ''), skill]));
    FORMS.clear();
    for (const section of Array.isArray(data?.live?.settings_sections) ? data.live.settings_sections : []) {
        const skill = String(section?.skill || '');
        if (!skill) continue;
        const known = names.get(skill);
        if (!FORMS.has(skill)) FORMS.set(skill, { skill, name: String((known && skillTitle(known)) || skill), sections: [] });
        FORMS.get(skill).sections.push(section);
    }
    SKILL_READERS.forEach((listener) => listener());
    return data;
}

/** The skill forms the last read knows: `{ skill, name, sections }` each. */
export const skillForms = () => [...FORMS.values()];

const skillOf = (path) => { try { return decodeURIComponent(String(path).split('/')[1] || ''); } catch { return ''; } };

const ownTitle = (form) => (form?.sections.length === 1 ? String(form.sections[0].title || '') : '');

/** A skill page's title: its one section's own title, else the skill's name; the id until the skills are read. The
 *  page without a skill is the list of them. */
export function skillFormTitle(path) {
    const form = FORMS.get(skillOf(path));
    return ownTitle(form) || form?.name || skillOf(path) || 'Skill settings';
}

// `skill` alone: one door per skill that registered a form. A list that could not be read says so and claims nothing.
function mountSkillList(container, { path, ctx }) {
    let alive = true;
    let rows = null;
    let drawn = null;
    let drawing = null;
    // One read at a time: the page's first draw and the signal that it is shown ask together.
    const draw = () => (drawing ||= read().finally(() => { drawing = null; }));
    const read = async () => {
        let failure = null;
        try { await readSkills(); } catch (err) { failure = err; }
        if (!alive || !stillShown(ctx, path)) return;
        const doors = failure ? [] : skillForms().map((form) => {
            const name = skillFormTitle(`skill/${encodeURIComponent(form.skill)}`);
            return { id: `skill:${form.skill}`, keys: [], page: path, name, meta: form.name === name ? '' : form.name, control: { kind: 'door' } };
        });
        // The same list is not drawn again: a door that holds focus keeps it.
        const signature = failure ? `failed:${failure?.message}` : JSON.stringify(doors.map((row) => [row.id, row.name, row.meta]));
        if (signature === drawn) return;
        drawn = signature;
        rows?.dispose();
        container.innerHTML = `<section class="ui-card settings-card" data-skill-forms>${doors.length
            ? `<div class="settings-rows">${doors.map((row) => settingsRow(row)).join('')}</div>`
            : `<p class="${failure ? 'ui-result' : 'settings-card-lead'}">${failure ? '' : 'No installed skill has settings.'}</p>`}</section>`;
        // A skill's name (the row's own, or the note under its form's title) stands as written, as its card shows it.
        container.querySelectorAll('[data-setting-row]').forEach((node, at) => {
            node.querySelector(doors[at].meta ? '[data-setting-meta]' : '.ui-row-title')?.setAttribute('data-i18n-authored', '');
        });
        if (failure) setResult(container.querySelector('.ui-result'), errorWords(failure, { authored: true }));
        rows = bindSettingRows(container, { rows: doors,
            openDoor: (row, opener) => ctx.openSettings(`skill/${encodeURIComponent(row.id.slice('skill:'.length))}`, { opener }) });
    };
    const onShown = (event) => { if (event.detail?.path === path) void draw(); };
    window.addEventListener('ouro:settings-page-shown', onShown);
    // Every way a skill changes ends in the one lifecycle signal (contributions.js): this page's own action, a job
    // that finished, another window, Ouroboros itself. A section that is not on screen reads nothing: the shell says
    // "shown" on the way back and the page reads then; so does a list under an open form.
    const offLifecycle = getContributions().onLifecycle(() => { if (onScreen(ctx, path)) void draw(); });
    return draw().then(() => ({
        unmount() {
            alive = false;
            window.removeEventListener('ouro:settings-page-shown', onShown);
            offLifecycle();
            rows?.dispose();
        },
    }));
}

function mountSkillForm(container, { path, ctx }) {
    const skill = skillOf(path);
    if (!skill) return mountSkillList(container, { path, ctx });
    const host = Object.assign(document.createElement('div'), { id: 'extension-settings-sections', className: 'settings-extension-sections' });
    container.replaceChildren(host);
    const scrollFades = createWidgetScrollFades(host);
    let alive = true;
    let serial = 0;
    let filling = null;
    const edits = new Map();
    // Titled by the skill's name where its form has no title of its own: the name stands as written.
    const retitle = () => ctx?.setLiteralTitle?.(ownTitle(FORMS.get(skill)) ? undefined : skillFormTitle(path));
    // A field the owner is in, or has typed into, is not redrawn: not by a read that starts now and not by one that
    // was on its way when the owner began (a skill changed elsewhere starts such a read at any moment).
    const untouched = () => !edits.size && !(host.contains(document.activeElement) && host !== document.activeElement);
    // The skills are read, then only this skill's routes.
    const fill = () => (filling ||= (async () => {
        if (!untouched()) return;
        const run = ++serial;
        const current = () => alive && run === serial && host.parentElement === container && untouched() && stillShown(ctx, path);
        try { await readSkills(); } catch (err) {
            if (current() && !host.innerHTML) setResult(host.appendChild(Object.assign(document.createElement('p'), { className: 'ui-result' })), errorWords(err, { authored: true }));
            return;
        }
        if (alive) retitle();
        if (current()) await renderExtensionSettingsSections(container, FORMS.get(skill)?.sections || [], {
            isCurrent: current, edits, nextEdit: () => ++serial, scrollFades,
        });
    })().finally(() => { filling = null; }));
    const sayRefusals = () => {
        if (!host.isConnected || !stillShown(ctx, path)) return;
        for (const words of host.querySelectorAll('[data-extension-settings-status] > [data-i18n-fmt]')) {
            const notice = SAVED_REFUSALS.get(words);
            if (!notice) continue;
            const text = phraseWords(notice, true);
            if (words.textContent !== text) words.textContent = text;
        }
    };
    const onShown = (event) => { if (event.detail?.path === path) { sayRefusals(); void fill(); } };
    window.addEventListener('ouro:settings-page-shown', onShown);
    window.addEventListener('ouro:language-changed', sayRefusals);
    const offLifecycle = getContributions().onLifecycle(() => { if (onScreen(ctx, path)) void fill(); });  // as the list above
    retitle();
    return Promise.resolve(fill()).then(() => ({
        unsaved: () => edits.size > 0,
        unmount() {
            alive = false;
            window.removeEventListener('ouro:settings-page-shown', onShown);
            window.removeEventListener('ouro:language-changed', sayRefusals);
            offLifecycle();
            scrollFades.dispose();
            window.dispatchEvent(new CustomEvent('ouro:extension-settings-unmounted', { detail: { root: host } }));
            if (host.parentElement === container) host.remove();
        },
    }));
}

function mountSkillSources(container, { path, ctx }) {
    container.innerHTML = `<section class="ui-card settings-card">
        <p class="settings-card-lead">Skills are installed from the sources under Sources. These two say where else this computer looks.</p>
        <div class="settings-rows">${rowsOf(path).map((row) => settingsRow(row)).join('')}</div></section>`;
    const rows = bindSettingRows(container);
    const read = () => Promise.resolve(ctx.readSettings?.()).then(() => { if (stillShown(ctx, path)) rows.paint(); }, () => {});
    const onShown = (event) => { if (event.detail?.path === path) void read(); };
    window.addEventListener('ouro:settings-page-shown', onShown);
    void read();
    return { unmount() { window.removeEventListener('ouro:settings-page-shown', onShown); rows.dispose(); } };
}

registerSettingsPage('skill', { title: skillFormTitle, mount: mountSkillForm, exists: async (path) => {
    if (path === 'skill') return true;
    await readSkills();
    return FORMS.has(skillOf(path));
} });
registerSettingsPage('skill-sources', { title: 'Skill sources', mount: mountSkillSources });
