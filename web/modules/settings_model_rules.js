/**
 * Settings › Models › Model rules (`models/rules`), the model one skill's own tools may ask (`models/skill/<name>`), and
 * the card of Settings › Models that opens them (docs/DESIGN.md "Model rules"; the words and the write: model_routing.js).
 *
 * Both pages are one form over one saved profile, each its own part of it with its own Save (`createForm`). What is
 * typed or chosen is a draft until then: a state body arriving meanwhile moves what the draft stands on and never a word
 * of it, and a change of the same part made elsewhere is said beside it. A Save goes as it was pressed. One refused
 * because the other part changed meanwhile goes once more; an answer that never came is read back and never sent again
 * by itself. What keeps a saved part from applying stands over the form, each with the press that answers it: Confirm
 * sends what is saved, never the draft. A chat that sent the owner here to set the rules up is put on them by the Save
 * (`takeAsked`).
 *
 * Who receives what stands where it is chosen; the exact recipients are the server's own question on the Save
 * (recipient_disclosure.js).
 */
import { readStateJson } from './api_client.js';
import { catalogLocalRoute, describeRoute, normalizeRoute, routeKey } from './chat_model_routes.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { failureValue } from './harness_presentation.js';
import { fmt, tr, tx } from './i18n.js';
import { patchMarkupRows, writeText } from './kept_rows.js';
import { isCoarsePointer, isStackLayout } from './layout.js';
import { modelCatalog, watchModelCatalog } from './model_catalog_store.js';
import { routeFacts } from './model_list.js';
import { LEAD_WITHDRAWAL, READS, dropsLeadRoute, isStale, leadsHere, optionOf, readWords, refusedWords, routingOf,
    rulesFacts, rulesState, saveRouting, staysHere, takeAsked, toolFacts, waits } from './model_routing.js';
import { openModelSheet } from './model_sheet.js';
import { sourceMark } from './model_source_mark.js';
import { PICK_ORIGINAL_MODEL } from './recipient_disclosure.js';
import { restoreFocusWithoutReveal } from './scroll_fade.js';
import { writeTextInPlace } from './selection_lifecycle.js';
import { SAVE_ROW, STALE_DISCARD, doorSign, holdActions, setButtonBusy } from './settings_controls.js';
import { registerSettingsPage } from './settings_pages.js';
import { HAND_WRITTEN } from './settings_rows.js';
import { readStateSnapshot } from './state_snapshots.js';
import { showToast } from './toast.js';
import { bindPopoverPosition } from './ui_interactions.js';
import { errorWords, setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const RULES = 'models/rules';
const SKILL = 'models/skill/';
const ROUTING_KEY = 'OUROBOROS_MODEL_ROUTING';
const DRAFT_CHANGED = 'ouro:model-draft-changed';
const SAVING = 'Saving…';
const NOT_SAVED = { text: 'Not saved yet. Use Save to apply your changes.', tone: 'muted' };
const MOVED = { text: 'Changed on another device. Discard changes to see it, or save yours.', tone: 'warn' };
const CONFLICT = { text: 'Not saved. It changed on another device. Discard changes to see it, or save again.', tone: 'warn' };
const REMOVE_CONFLICT = { text: 'Not removed. It changed on another device. Review it before removing it again.', tone: 'warn' };
const UNSURE = { text: 'Save not confirmed. Nothing here was lost; press again to retry.', tone: 'warn' };
const WAITING = { text: 'Saved, but a model here could not be checked, so this does not apply yet. Press Confirm once it answers.', tone: 'warn' };
const READY_TO_USE = { text: 'The rules are saved. Press Save and use to apply them to the chat.', tone: 'ok' };
/** A result around somebody's own words (a model, a chat, the server's sentence): `again` says it in a language chosen since. */
const composed = (again, tone) => ({ text: again(), again, tone, authored: true });
/** Such a result as it is said now; null where no word of it changes. */
const saidNow = (words) => { const text = words.again?.(); return text && text !== words.text ? { ...words, text } : null; };
// Where a result stands: beside Save, or under what waits for the owner's answer (Confirm).
const SAVE_LINE = '[data-editor-result]';
const CONFIRM_LINE = '[data-confirm-result]';
const listen = (name, handler) => {
    globalThis.window?.addEventListener(name, handler);
    return () => globalThis.window?.removeEventListener(name, handler);
};

/** The state the pages stand on: the app's one clock (state_snapshots.js), whose reads reach every chat too, or a read
 *  of their own where there is none. `renew()` follows a save: a body read before it may still be on its way, so that
 *  one is dropped first. */
function stateSource(clock) {
    if (!clock?.gate) {
        const read = () => readStateJson().catch(() => null);
        return { latest: () => null, watch: () => () => {}, read, renew: read };
    }
    const read = async () => {
        const request = await clock.gate(true);
        if (request) await readStateSnapshot(clock, request);
        return clock.latest();
    };
    return { latest: () => clock.latest(), watch: (told) => clock.watch(told), read,
        renew: () => { clock.retire(); return read(); } };
}

/* ---- one part of the profile as a form ---------------------------------------------------------------------------- */

/** Over a form: what the page says until its first body, then what keeps the saved part from applying. */
const FORM_HEAD = `<div class="ui-action-row" data-form-reading><span class="ui-result" role="status" aria-live="polite"></span>
        <button type="button" class="btn btn-default btn-sm" data-form-retry hidden>Retry</button></div>
    <section class="ui-card settings-card" data-form-state hidden><div class="settings-rows"></div>
        <span class="ui-result" data-confirm-result role="status" aria-live="polite"></span></section>`;
/** One thing in the way, with the press that answers it where there is one. */
const obstacle = (key, words, { why = '', act = '', label = '' } = {}) => `<div class="ui-row settings-row" data-row-key="${key}"${why ? '' : ' data-no-meta'}>
    <span class="ui-row-title">${words}</span><span class="ui-row-meta">${why}</span>
    <span class="ui-row-actions">${act ? `<button type="button" class="btn btn-default btn-sm" ${act}>${label}</button>` : ''}</span></div>`;
const CONFIRM = { act: 'data-form-confirm', label: 'Confirm' };
const EXTENSIONS = { act: 'data-door="page:skills"', label: 'Open Extensions' };
const skillDoor = (skill) => `data-door="skills:skill/${encodeURIComponent(skill)}"`;

/**
 * The form of one part. `part(routing)` is what is saved (null: nothing yet), `draftOf(part, seen)` the draft that says
 * it, a first one for nothing yet; `changes(draft, routing)` its write (null removes it), `missing(draft)` what a Save
 * still needs, `saved(first)` and `removed` what a landed one says. `obstacles(seen)` are the rows over the form and
 * `paint(form)` draws the draft; `name()` is the page's in a notice (a value of `fmt`), `skill` whose answer it waits for ('' the rules'),
 * `asks` whether a chat may have sent the owner here. `form.seen` is `{ routing, main }` of the newest body, null until
 * one came. Returns the form; its `handle` is the page's.
 */
function createForm(container, { path, ctx }, { name, skill = '', asks = false, part, draftOf, changes, missing, saved, removed, obstacles, paint }) {
    const source = stateSource(ctx.stateSnapshots), dialog = ctx.ask || openConfirmDialog;
    const $ = (selector) => container.querySelector(selector);
    const body = $('[data-form-body]'), readRow = $('[data-form-reading]'), card = $('[data-form-state]');
    const [readLine, retry] = readRow.children;
    const form = { seen: null, draft: null, saving: false, asked: null };
    // `seed`: the saved part as a draft's text. `unsure`: a write whose answer never came, `{ wanted, stood, at }`.
    let seed = '', asking = true, older = false, unsure = null, told = '', closed = false, reading = null, last = [{}];
    const text = () => JSON.stringify(form.draft);
    const keyOf = (value) => (value ? JSON.stringify(draftOf(value, form.seen)) : '');
    form.dirty = () => form.draft !== null && text() !== seed;
    form.status = () => (form.saving ? SAVING : unsure ? 'Save not confirmed' : form.dirty() ? 'Not saved yet' : '');
    const say = (words = {}, at = SAVE_LINE) => { last = [words, at]; for (const line of [SAVE_LINE, CONFIRM_LINE]) setResult($(line), line === at ? words : {}); };

    function draw() {
        if (closed) return;
        const { seen } = form, rows = seen ? obstacles(seen) : [];
        readRow.hidden = Boolean(seen);
        retry.hidden = asking || older;
        setResult(readLine, seen ? {} : older ? { text: 'This Ouroboros server has no model rules yet.', tone: 'warn' }
            : asking ? { text: 'Reading…', tone: 'neutral' } : { text: 'Could not be read', tone: 'danger' });
        card.hidden = !rows.length;
        patchMarkupRows(card.children[0], rows);
        body.hidden = !seen;
        if (seen) paint(form);
        hold();
    }
    /** What the draft's own state changes: Discard, the held buttons and the word on the list of models. */
    function hold() {
        $('[data-editor-discard]').hidden = !form.dirty();
        holdActions(container, form.saving);
        setButtonBusy($('[data-form-confirm]'), form.saving);
        const status = form.status();
        if (status !== told) { told = status; globalThis.window?.dispatchEvent?.(new Event(DRAFT_CHANGED)); }
    }
    /** What is saved now, by the newest body or this form's own Save: an untouched draft follows it, a changed one stays.
     *  Returns whether this part is another than before. */
    function stand(routing, main = form.seen?.main || null) {
        const untouched = !form.dirty(), before = form.seen && keyOf(part(form.seen.routing));
        form.seen = { routing, main };
        seed = JSON.stringify(draftOf(part(routing), form.seen));
        if (untouched) form.draft = JSON.parse(seed);
        return before !== null && keyOf(part(routing)) !== before;
    }
    const standOn = (data, routing) => stand(routing, normalizeRoute(data.main_route) || undefined);
    /** Whether `routing` holds what was sent: the part itself and, where that stood saved already, the owner's answer. */
    const holds = (routing, { wanted, stood }) => keyOf(part(routing)) === wanted && (wanted !== stood || !waits(routing, skill));
    const landedWords = (routing, { wanted, stood, at, asked }) => (!wanted ? removed : waits(routing, skill) ? WAITING
        : asked ? READY_TO_USE
        : at === CONFIRM_LINE ? { text: 'Confirmed', tone: 'ok', ends: true } : saved(!stood));

    function take(data) {
        if (!data || closed || form.saving) return;
        const routing = routingOf(data);
        older = !routing;
        if (routing) {
            const moved = standOn(data, routing);
            if (unsure && holds(routing, unsure)) {  // the answer that never came
                const sent = unsure;
                unsure = null;
                settled(landedWords(routing, sent), sent.at);
                return;
            }
            if (moved && form.dirty()) { unsure = null; say(MOVED); }
        }
        draw();
    }
    const read = () => (reading ||= (async () => {
        asking = true;
        draw();
        const data = await source.read();
        asking = false;
        if (data && !form.saving) take(data); else draw();
        return Boolean(data);
    })().finally(() => { reading = null; }));

    /** One write and what became of it: `{ landed, words }`, else `{ words }` with the draft as it was. `wanted` is the
     *  draft's text, '' to remove the part, and `stood` what was saved of it when it was pressed. */
    async function send(sent, again = true) {
        const { routing } = form.seen, change = changes(sent.wanted ? JSON.parse(sent.wanted) : null, routing);
        try {
            return { landed: await saveRouting(change, { revision: routing.revision, savedPolicy: routing.policy, dialog }) };
        } catch (error) {
            if (error?.declined) return { words: { text: 'Nothing was saved.' } };
            const receipt = error?.body?.saved, status = Number(error?.status) || 0, stale = isStale(error);
            if (!stale && (receipt === false || (receipt === undefined && status >= 400 && status < 500))) {
                return { words: composed(() => fmt('Not saved. {why}', { why: refusedWords(error, change, modelCatalog.index()) }), 'danger') };
            }
            // Somebody saved first, or no answer came: what is saved now settles it.
            const data = await source.read(), now = routingOf(data);
            const partly = receipt === true ? composed(() => fmt('Saved, but a later step failed: {why}', { why: failureValue(error) }), 'warn') : null;
            if (now && holds(now, sent)) return { landed: now, words: partly, readBack: true };
            const moved = now && standOn(data, now);
            if (!stale) return { unsure: true, words: partly || { ...UNSURE, details: errorWords(error).details } };
            return now && !moved && again ? send(sent, false) : { words: sent.wanted ? CONFLICT : REMOVE_CONFLICT };
        }
    }
    /** A press of Save (the draft), of Confirm (what is saved, once more) or of a removal (`wanted` ''). */
    async function save(wanted, at = SAVE_LINE) {
        if (form.saving || !form.seen) return;
        const { routing } = form.seen, asked = wanted && at === SAVE_LINE ? form.asked : null;
        const sent = { wanted, stood: keyOf(part(routing)), at, asked };
        const gap = wanted && missing(JSON.parse(wanted));
        if (gap) { say({ text: gap, tone: 'danger' }, at); return; }
        const unchanged = wanted === sent.stood && !waits(routing, skill);
        if (unchanged && !asked) { settled({ text: 'Nothing to save.' }, at); return; }
        form.saving = true;
        unsure = null;
        say({ text: SAVING, tone: 'neutral' }, at);
        draw();
        let words, renew = unchanged;
        try {
            if (unchanged) words = await use(asked, routing);
            else {
                const done = await send(sent);
                if (done.unsure) unsure = sent;
                renew = Boolean(done.landed);
                words = done.landed ? await landed(done, sent) : done.words;
            }
        } catch (error) { words = errorWords(error, { authored: 'server' }); }
        finally { form.saving = false; }
        // Read after both writes: a snapshot between saving the rules and choosing them does not show the chat's pick.
        if (renew) void source.renew();
        settled(words, at);
    }
    async function landed({ landed: routing, words, readBack }, sent) {
        const typed = Boolean(sent.wanted) && text() !== sent.wanted;
        stand(routing);
        if (!typed) form.draft = JSON.parse(seed);
        globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:settings-updated', { detail: { reason: 'setting saved',
            source: 'settings-row', row: 'models:rules', page: path, keys: [ROUTING_KEY] } }));
        const said = sent.asked && !readBack && !waits(routing, skill) ? await use(sent.asked, routing, true) : words || landedWords(routing, sent);
        const both = () => `${(said.again?.() ?? tx(said.text)).replace(/\.?$/, '.')} ${tx('Your other changes are not saved yet.')}`;
        return typed ? { ...said, ends: false, ...composed(both, said.tone) } : said;
    }
    /** The chat takes the exact rules shown at the press or returned by its Save; its own receipt confirms the pick. */
    async function use(asked, routing, first = false) {
        let on = false;
        try { on = await asked.choose(routing); } catch { /* said below */ }
        if (!on) return { text: first ? 'The rules are saved. The chat’s choice was not confirmed. Check its model before sending.'
            : 'The chat’s choice was not confirmed. Check its model before sending.', tone: 'warn' };
        if (form.asked === asked) form.asked = null;
        return composed(() => {
            const room = roomName(asked, true);
            return first ? fmt('Saved. {room} is on your model rules now.', { room }) : fmt('{room} is on your model rules now.', { room });
        }, 'ok');
    }
    /** Said where it was pressed; where that is gone, or the page with a problem is, as a notice. */
    function settled(words, at) {
        say(words, at);
        draw();
        const away = closed || ctx.onScreen?.(path) === false, gone = (at === CONFIRM_LINE ? card : body).hidden;
        if (words.text && (gone || (away && ['danger', 'warn'].includes(words.tone)))) {
            showToast(fmt('{name}: {result}', { name: name(), result: words.again?.() ?? { own: words.text, said: words.authored } }), words.tone, { translate: false });
        }
        // A held or removed button gave the keyboard up to the page: it goes back to it, or to the first choice left.
        const doc = container.ownerDocument;
        if (!away && doc?.body && doc.activeElement === doc.body) {
            restoreFocusWithoutReveal(gone ? $('[data-model-pick]') : $(at === CONFIRM_LINE ? '[data-form-confirm]' : '[data-editor-save]'));
        }
        ctx.releaseAside?.(path);
    }
    async function discard() {
        form.draft = JSON.parse(seed);
        unsure = null;
        say();
        draw();
        if (!(await read()) && !form.dirty() && !form.saving) say(STALE_DISCARD);
    }
    /** One change of the draft by the owner. `words` alone (a keystroke) leaves the rest of the page as it stands. */
    form.edit = (change, { words = false } = {}) => {
        if (!form.draft) return;
        change(form.draft);
        unsure = null;
        if (!form.saving) say(form.dirty() ? NOT_SAVED : {});
        if (words) hold(); else draw();
    };
    form.remove = async ({ title, body: why, confirmLabel }) => {
        if (form.saving || !form.seen) return;
        const stood = keyOf(part(form.seen.routing));
        if (!stood || !(await dialog({ title, body: why, confirmLabel, danger: true })) || closed || form.saving) return;
        // A state poll can land behind the dialog. Rebase on unrelated edits, not a replacement of the part just shown.
        if (keyOf(part(form.seen.routing)) !== stood) { settled(REMOVE_CONFLICT, SAVE_LINE); return; }
        await save('');
    };
    const onPress = (event) => {
        const hit = (selector) => event.target.closest?.(selector), door = hit('[data-door]');
        if (door) ctx.openSettings(door.dataset.door, { opener: door });
        else if (hit('[data-form-retry]')) void read();
        else if (hit('[data-form-confirm]')) void save(keyOf(part(form.seen.routing)), CONFIRM_LINE);
        else if (hit('[data-editor-save]')) void save(text());
        else if (hit('[data-editor-discard]')) void discard();
    };
    // A chat's request stands until the rules are opened to be edited (null); another door to the page leaves it as it is.
    const ask = () => { const asked = asks ? takeAsked() : undefined; if (asked !== undefined) form.asked = asked; };
    const onShown = ({ detail } = {}) => { if (detail?.path === path) { ask(); void read(); } };
    container.addEventListener('click', onPress);
    // The catalogue or another language says the composed words again, the last result's too, over the draft as it stands.
    const again = () => {
        const [words, at] = last, now = saidNow(words);
        if (now) say(now, at);
        if (form.seen) draw();
    };
    const offs = [source.watch(() => take(source.latest())), listen('ouro:settings-page-shown', onShown), watchModelCatalog(again),
        listen('ouro:language-changed', again)];
    form.start = () => {
        ask();
        take(source.latest());
        return read();
    };
    form.handle = { unsaved: () => form.saving || form.dirty(), saveStatus: form.status, unmount() {
        closed = true;
        container.removeEventListener('click', onPress);
        offs.forEach((off) => off?.());
    } };
    return form;
}

/* ---- what both pages draw ----------------------------------------------------------------------------------------- */

/** A model as a row's words: its name, then its source's mark, how it is paid and where it runs. */
function routeHtml(route, { name = '', id = '' } = {}) {
    const said = describeRoute(modelCatalog.index(), route);
    const gone = said.available === false;
    const facts = [routeFacts(said), said.computer ? fmt('on {computer}', { computer: said.computerLabel }) : '',
        gone ? tr('model.unavailable', 'Unavailable') : ''].filter(Boolean).join(' · ');
    return `<span class="ui-row-title" data-i18n-authored${id ? ` id="${escapeHtml(id)}"` : ''}>${escapeHtml(name || said.short)}</span>
        <span class="ui-row-meta models-main-meta" data-i18n-skip${gone || said.cannotSend ? ' data-tone="warn"' : ''}>${sourceMark(said)}<span>${escapeHtml(facts)}</span></span>`;
}
/** The one chosen model of a card and the button that changes it. */
const pickedHtml = (route, key) => `<div class="ui-row settings-row models-route-row" data-row-key="${key}"${route ? '' : ' data-no-meta'}>
    ${route ? routeHtml(route) : '<span class="ui-row-title">Not chosen yet</span><span class="ui-row-meta"></span>'}
    <span class="ui-row-actions"><button type="button" class="btn btn-default btn-sm" data-model-pick>${route ? 'Change' : 'Choose a model'}</button></span></div>`;
/** The four readings as boxes of the form; their ticks are written after, so a repaint never takes one back. */
const readsHtml = (id, legend) => `<div role="group" aria-labelledby="${id}" class="models-reads"><p class="models-reads-title" id="${id}">${legend}</p>
    <div class="models-form">${READS.map((kind) => `<label class="ui-field ui-field-inline"><input class="ui-checkbox" type="checkbox" data-read="${kind}"><span>${readWords(kind).name}</span><span class="ui-field-help">${readWords(kind).help}</span></label>`).join('')}</div></div>`;
function paintReads(container, reads) {
    for (const box of container.querySelectorAll('[data-read]')) {
        const on = reads.includes(box.dataset.read);
        if (box.checked !== on) box.checked = on;
    }
}
/** A tick of one reading, kept in the host's order. */
const tickRead = (draft, kind, on) => { draft.reads = READS.filter((each) => (each === kind ? on : draft.reads.includes(each))); };
/** The chat that asked, by its name; the Main chat at the start of a sentence or inside one. */
const roomName = ({ main, room }, start = false) => (!main && room ? room : start ? tr('routing.room.main', 'The Main chat') : tr('routing.room.main_inline', 'the Main chat'));

/** The Model sheet of a page: `pick(anchor, label, current, onRoute)` opens it by the button pressed, which closes it too. */
function createPicker(ctx, form) {
    let sheet = null, off = () => {};
    const close = (focus = false) => sheet?.close({ focus });
    return { close, pick(anchor, label, current, onRoute) {
        if (sheet?.anchor === anchor) { close(true); return; }
        const store = modelCatalog;
        sheet = openModelSheet({
            anchor, label, returnFocus: anchor, stack: () => isStackLayout(), coarse: () => isCoarsePointer(),
            place: (el, at) => bindPopoverPosition(el, { anchor: at, align: 'end' }),
            list: { store, main: () => form.seen?.main || null, current, recents: () => store.recents(), mainRow: false,
                onRoute: (route) => { close(true); onRoute(route); },
                onPin: (route, pinned) => store.setPinned(route, pinned).catch((error) => { showToast(error?.message || 'Could not change the pinned models.', 'error', { translate: error?.status === undefined || 'server' }); }),
                onSettings: () => { close(); ctx.openSettings('accounts'); } },
            onClose: () => { off(); sheet = null; },
        });
        void store.read();
        void store.readRecents();
        off = store.subscribe(() => sheet?.paint());
    } };
}

/* ---- Model rules ---------------------------------------------------------------------------------------------------- */

const routeOf = (raw) => { const route = normalizeRoute(raw); return route ? { model: route.model, use_local: route.use_local } : null; };
const skillOfRouter = (router) => String(router || '').split(':')[0];
/** The rules as a draft: the saved ones, or a first set on the model Main runs now. No router model is guessed. */
function rulesDraft(policy, { routing, main }) {
    if (policy) {
        return { router: policy.router, rules: policy.rules, evaluator: routeOf(policy.evaluator),
            options: policy.options.map((row) => ({ id: row.id, name: row.name, ...routeOf(row) })),
            default: policy.default, reads: READS.filter((kind) => policy.reads.includes(kind)) };
    }
    const index = modelCatalog.index(), first = main?.use_local ? catalogLocalRoute(index) : main;
    const options = first ? [optionOf(first, [], index)] : [];
    const router = routing.routers.find((row) => row.available !== false) || routing.routers[0];
    return { router: router?.id || '', rules: '', evaluator: null, options, default: options[0]?.id || '',
        reads: ['conversation', 'decisions', 'attachments'] };
}
const rulesGap = (draft) => (!draft.options.length ? 'Add a model that may lead.' : !draft.evaluator ? 'Choose the router model.' : '');

/** What keeps the saved rules from choosing, each on its own: the owner's answer, and the skill that applies them. */
function rulesObstacles({ routing }) {
    const { skill, router } = rulesState(routing), some = routing.routers.length > 0;
    if (!routing.policy) {
        return [waits(routing) ? obstacle('unreadable', 'Your saved model rules cannot be read.', { why: some ? 'A Save here replaces them.' : '' }) : '',
            some ? '' : obstacle('none', 'Model rules need a skill that applies them.', { why: 'Install one, or turn it on if you have it.', ...EXTENSIONS })].filter(Boolean);
    }
    return [waits(routing) ? obstacle('unconfirmed', 'Your model rules wait for your confirmation of what they send.', CONFIRM) : '',
        skill === 'gone' ? obstacle('gone', 'The skill that applies these rules is off or not installed.', EXTENSIONS)
            : skill === 'off' ? obstacle('off', 'The skill that applies these rules is not running.', { act: skillDoor(skillOfRouter(router.id)), label: 'Open skill' }) : ''].filter(Boolean);
}

const SKILL_HELP = 'Applies your rules in code, with the router model, or both.';
const rulesHtml = (id) => `<p class="settings-page-lead">When a chat is set to “By my rules”, the routing skill picks the model that leads each new task. A model you pick by name in the chat always wins.</p>
    ${FORM_HEAD}
    <div class="settings-stack" data-form-body hidden>
        <section class="ui-card settings-card">
            <h3 class="settings-card-title" id="${id}-title">When to use which model</h3>
            <textarea class="ui-control settings-rules-text" rows="5" data-rules-text aria-labelledby="${id}-title" aria-describedby="${id}-help"
                placeholder="For example: quick questions go to a small model; code and long research go to a strong one."></textarea>
            <p class="settings-card-note" id="${id}-help">Write it as you would tell a person, with the models’ names from the list below.</p>
        </section>
        <section class="ui-card settings-card">
            <div class="settings-card-head"><h3 class="settings-card-title">Models that may lead</h3>
                <span class="ui-result" data-lead-result role="status" aria-live="polite"></span>
                <div class="ui-section-actions"><button type="button" class="btn btn-default btn-sm" data-lead-add>Add a model</button></div></div>
            <p class="settings-card-lead">The chosen lead gets the usual task context, including images and any memory available from other rooms.</p>
            <div class="settings-rows" data-leads></div>
        </section>
        <section class="ui-card settings-card">
            <h3 class="settings-card-title">Router model</h3>
            <p class="settings-card-lead">The skill can ask this model one or more times before the task starts. Those requests count toward the task’s budget.</p>
            <div class="settings-rows" data-router></div>
            <p class="settings-card-note">The skill can send the request, your rules, the chat’s name, file names, types and sizes, and the model choices.</p>
            ${readsHtml(`${id}-reads`, 'It may also read')}
            <div class="settings-rows" data-router-skill></div>
            <p class="settings-card-note">${PICK_ORIGINAL_MODEL}</p>
            <p class="settings-card-note" data-rules-fallback></p>
            <p class="settings-card-note" data-rules-here hidden>${ALL_HERE}</p>
            <p class="settings-card-note" data-lead-withdrawal hidden>${LEAD_WITHDRAWAL}</p>
            ${SAVE_ROW}
        </section>
        <div class="ui-action-row settings-foot"><button type="button" class="btn btn-danger" data-form-remove>Remove rules</button></div>
    </div>`;

// A router picking no model uses the rules' default; a failed router falls back to the chat's usual model (route_rules.py).
const NO_PICK = 'If the router picks no model, the rules use their default.';
const FAILURE = 'If routing fails or the budget rules out that default, the chat falls back to its usual model.';
const FAILURE_HERE = 'If routing fails or the budget rules out that default, the task starts only if the chat’s usual model runs on this computer.';
const UNCONFIRMED = 'If any recipient needs confirmation, the task won’t start.';
const ALL_HERE = 'All of this runs on this computer. Subagents, safety checks and other roles keep their own models.';

let serial = 0;
function mountRules(container, { path, ctx }) {
    const id = `model-rules-${++serial}`;
    container.innerHTML = rulesHtml(id);
    const $ = (selector) => container.querySelector(selector);
    const field = $('[data-rules-text]');
    const form = createForm(container, { path, ctx }, {
        name: () => ({ own: 'Model rules' }), asks: true, part: (routing) => routing.policy, draftOf: rulesDraft, missing: rulesGap,
        changes: (draft) => ({ policy: draft }), obstacles: rulesObstacles, paint,
        saved: (first) => (first ? { text: 'Saved. To use them, pick “By my rules” in a chat’s model list.', tone: 'ok' } : { text: 'Saved', tone: 'ok', ends: true }),
        removed: { text: 'Removed. Chats that used them start tasks on the model they had before.', tone: 'ok' },
    });
    const picker = createPicker(ctx, form);

    function leadHtml(option, only) {
        const words = `${id}-lead-${encodeURIComponent(option.id)}`;
        return `<div class="ui-row settings-row models-route-row" data-row-key="${escapeHtml(option.id)}">${routeHtml(option, { name: option.name, id: words })}
            <span class="ui-row-actions">${only ? '' : `<label class="ui-field ui-field-inline"><input class="ui-radio" type="radio" name="${id}-default" data-default="${escapeHtml(option.id)}" aria-labelledby="${escapeHtml(words)} ${escapeHtml(words)}-d"><span id="${escapeHtml(words)}-d">Default</span></label>
                <button type="button" class="btn btn-ghost btn-sm" data-drop="${escapeHtml(option.id)}" aria-describedby="${escapeHtml(words)}">Remove</button>`}</span></div>`;
    }
    /** The skill behind the rules: a door to it, or a choice where several can apply them. */
    function skillHtml({ routing }, { router }) {
        const known = routing.routers.find((row) => row.id === router);
        const title = known?.title || skillOfRouter(router);
        if (routing.routers.length > 1 || (!known && routing.routers.length)) {
            const rows = [...(known || !router ? [] : [{ id: router, title }]), ...routing.routers];
            return `<div class="ui-row settings-row" data-row-key="choice"><label class="ui-row-title" for="${id}-router">Skill</label>
                <span class="ui-row-meta">${SKILL_HELP}</span>
                <span class="ui-row-actions"><select class="ui-control" id="${id}-router" data-router-choice data-i18n-authored>${rows.map((row) => `<option value="${escapeHtml(row.id)}">${escapeHtml(row.title || row.id)}</option>`).join('')}</select></span></div>`;
        }
        if (!router) return '';
        return `<button type="button" class="ui-row settings-row" data-row-key="door" data-kind="door" ${skillDoor(skillOfRouter(router))}><span class="ui-row-title">Skill</span>
            <span class="ui-row-meta">${SKILL_HELP}</span><span class="ui-row-actions"><span class="settings-row-value" data-i18n-authored>${escapeHtml(title)}</span>${doorSign('skills:skill')}</span></button>`;
    }
    function paint({ seen, draft }) {
        // Nothing can apply rules, none are saved and none are begun: the page says what is needed, with no form to
        // fill in vain.
        $('[data-form-body]').hidden = !seen.routing.policy && !seen.routing.routers.length && !form.dirty();
        if (field.value !== draft.rules) field.value = draft.rules;
        patchMarkupRows($('[data-leads]'), draft.options.map((option) => leadHtml(option, draft.options.length < 2)));
        for (const radio of container.querySelectorAll('[data-default]')) radio.checked = radio.dataset.default === draft.default;
        const now = saidNow(lead);
        if (now) sayLead(now);
        patchMarkupRows($('[data-router]'), [pickedHtml(draft.evaluator, 'router')]);
        paintReads(container, draft.reads);
        const skill = skillHtml(seen, draft);
        patchMarkupRows($('[data-router-skill]'), skill ? [skill] : []);
        const choice = $('[data-router-choice]');
        if (choice && choice.value !== draft.router) choice.value = draft.router;
        writeText($('[data-rules-fallback]'), `${NO_PICK} ${leadsHere(draft) ? FAILURE_HERE : FAILURE} ${UNCONFIRMED}`);
        $('[data-rules-here]').hidden = !staysHere(draft);
        $('[data-lead-withdrawal]').hidden = !dropsLeadRoute(seen.routing.policy, draft);
        $('[data-form-remove]').hidden = !seen.routing.policy;
        // The Save's own words: a chat that waits for the rules is named on it.
        const save = $('[data-editor-save]'), { asked } = form;
        save.toggleAttribute('data-i18n-skip', Boolean(asked));
        writeText(save, asked ? fmt('Save and use in {room}', { room: roomName(asked) }) : 'Save');
    }
    let lead = {};  // what the line beside Add a model says; `paint` says it again in another language
    const sayLead = (words = {}) => setResult($('[data-lead-result]'), lead = words);
    function addLead(route) {
        const { draft } = form;
        if (!draft) return;
        const found = draft.options.find((option) => routeKey(normalizeRoute(option)) === routeKey(route));
        sayLead(found ? composed(() => fmt('{model} is already here', { model: found.name })) : {});
        if (found) return;
        form.edit((now) => {
            now.options.push(optionOf(route, now.options, modelCatalog.index()));
            now.default ||= now.options[0].id;
        });
    }
    function dropLead(button) {
        const gone = button.dataset.drop, at = form.draft.options.findIndex((option) => option.id === gone);
        sayLead();
        form.edit((now) => {
            now.options = now.options.filter((option) => option.id !== gone);
            if (now.default === gone) now.default = now.options[0]?.id || '';
        });
        // The row left with its focus: it goes to the neighbour that took its place, else to the way to add one.
        const next = [...container.querySelectorAll('[data-drop]')];
        (next[Math.min(at, next.length - 1)] || $('[data-lead-add]')).focus?.();
    }
    const onClick = (event) => {
        const hit = (selector) => event.target.closest?.(selector);
        const drop = hit('[data-drop]'), pick = hit('[data-model-pick]'), add = hit('[data-lead-add]');
        if (drop) dropLead(drop);
        else if (add) { sayLead(); picker.pick(add, 'Add a model that may lead', () => null, addLead); }
        else if (pick) picker.pick(pick, 'Router model', () => normalizeRoute(form.draft?.evaluator), (route) => form.edit((now) => { now.evaluator = routeOf(route); }));
        else if (hit('[data-form-remove]')) {
            void form.remove({ title: 'Remove your model rules?', confirmLabel: 'Remove rules',
                body: `Chats set to “By my rules” start new tasks on the model they had before. A running task still using a model chosen by these rules ends before its next model call. To keep the task running, change the model on its task card before removing the rules. ${PICK_ORIGINAL_MODEL}` });
        }
    };
    const onInput = (event) => { if (event.target === field) form.edit((now) => { now.rules = field.value; }, { words: true }); };
    const onChange = ({ target }) => {
        if (target.dataset?.read) form.edit((now) => tickRead(now, target.dataset.read, target.checked));
        else if (target.dataset?.default) form.edit((now) => { now.default = target.dataset.default; });
        else if (target.hasAttribute?.('data-router-choice')) form.edit((now) => { now.router = target.value; });
    };
    container.addEventListener('click', onClick);
    container.addEventListener('input', onInput);
    container.addEventListener('change', onChange);
    void form.start();
    return { ...form.handle, unmount() {
        picker.close();
        form.handle.unmount();
        container.removeEventListener('click', onClick);
        container.removeEventListener('input', onInput);
        container.removeEventListener('change', onChange);
    } };
}

/* ---- the model one skill's own tools may ask ----------------------------------------------------------------------- */

const TITLES = new Map();  // a skill → its title as the server said it, kept for the page's name while the skill is off
const remember = (routing) => routing?.tools.forEach((row) => TITLES.set(row.skill, row.title || row.skill));
const skillOf = (path) => decodeURIComponent(String(path).slice(SKILL.length));
const titleOf = (skill) => TITLES.get(skill) || skill;

const toolHtml = (id) => `<p class="settings-page-lead" data-i18n-skip></p>
    ${FORM_HEAD}
    <div class="settings-stack" data-form-body hidden>
        <section class="ui-card settings-card">
            <h3 class="settings-card-title">Model</h3>
            <p class="settings-card-lead">When the agent uses this skill’s tool, its code can ask this model one or more times. Those requests count toward the task’s budget.</p>
            <div class="settings-rows" data-tool-model></div>
            ${readsHtml(`${id}-reads`, 'What it may read of that task and send to this model')}
            <p class="settings-card-note">With any of these it can also read the message that started the task. Without them the model gets only what the skill itself writes to it. Video, audio and PDF files are never sent this way.</p>
            ${SAVE_ROW}
        </section>
        <div class="ui-action-row settings-foot"><button type="button" class="btn btn-danger" data-form-remove>Stop using a model</button></div>
    </div>`;

function mountTool(container, { path, ctx }) {
    const skill = skillOf(path), id = `model-tool-${++serial}`;
    remember(routingOf(ctx.stateSnapshots?.latest?.()));
    container.innerHTML = toolHtml(id);
    const $ = (selector) => container.querySelector(selector);
    // Said in place, also while nothing could be read: at once, in another language, and by the title a body brought.
    // The page is titled by that name as it is written: no dictionary is asked for it.
    const sayLead = () => {
        const name = titleOf(skill);
        ctx.setLiteralTitle?.(name);
        writeTextInPlace($('.settings-page-lead'),
            fmt('{skill} can ask a model for its own work. It asks the one you choose here, and none until then.', { skill: name }));
    };
    sayLead();
    const part = ({ toolModels }) => (Object.hasOwn(toolModels, skill) ? toolModels[skill] : null);
    const form = createForm(container, { path, ctx }, {
        name: () => titleOf(skill), skill, part,
        draftOf: (value) => ({ route: routeOf(value), reads: READS.filter((kind) => value?.reads?.includes(kind)) }),
        missing: (draft) => (draft.route ? '' : 'Choose a model first.'),
        // The whole map goes, on the newest one the server gave: another skill's model is never put back.
        changes: (draft, { toolModels }) => ({ toolModels: draft ? { ...toolModels, [skill]: { ...draft.route, reads: draft.reads } }
            : Object.fromEntries(Object.entries(toolModels).filter(([each]) => each !== skill)) }),
        obstacles: ({ routing }) => [
            waits(routing, skill) ? part(routing) ? obstacle('unconfirmed', 'This model waits for your confirmation of what it receives.', CONFIRM)
                : obstacle('unreadable', 'Its saved model cannot be read.', { why: 'A Save here replaces it.' }) : '',
            routing.tools.some((row) => row.skill === skill) ? '' : obstacle('gone', 'This skill is off, not installed, or asks no model.', EXTENSIONS)].filter(Boolean),
        saved: () => ({ text: 'Saved', tone: 'ok', ends: true }), removed: { text: 'Removed. This skill can no longer ask a model.', tone: 'ok' }, paint,
    });
    const picker = createPicker(ctx, form);
    function paint({ seen: { routing }, draft }) {
        remember(routing);
        sayLead();
        patchMarkupRows($('[data-tool-model]'), [pickedHtml(draft.route, 'model')]);
        paintReads(container, draft.reads);
        $('[data-form-remove]').hidden = !part(routing);
    }
    const onClick = (event) => {
        const pick = event.target.closest?.('[data-model-pick]');
        if (pick) picker.pick(pick, 'Model for this skill', () => normalizeRoute(form.draft?.route), (route) => form.edit((now) => { now.route = routeOf(route); }));
        else if (event.target.closest?.('[data-form-remove]')) {
            void form.remove({ title: 'Stop using a model here?', confirmLabel: 'Stop using a model',
                body: 'This skill’s tools can no longer ask one until you choose it again.' });
        }
    };
    const onChange = ({ target }) => { if (target.dataset?.read) form.edit((now) => tickRead(now, target.dataset.read, target.checked)); };
    container.addEventListener('click', onClick);
    container.addEventListener('change', onChange);
    const offLanguage = listen('ouro:language-changed', sayLead);
    void form.start();
    return { ...form.handle, unmount() {
        picker.close();
        form.handle.unmount();
        offLanguage();
        container.removeEventListener('click', onClick);
        container.removeEventListener('change', onChange);
    } };
}

/* ---- the card on Settings › Models --------------------------------------------------------------------------------- */

/** Its place on the page; hidden until a state body says the server knows of model rules. */
export const MODEL_RULES_CARD = '<section class="ui-card settings-card" data-models-rules hidden><div class="settings-rows"></div></section>';

/** A door to the rules, and one to the model of each skill that may ask for one or has one saved. Returns its disposer. */
export function bindModelRulesCard(container, { ctx }) {
    const card = container.querySelector('[data-models-rules]'), source = stateSource(ctx.stateSnapshots);
    const words = HAND_WRITTEN.find((row) => row.id === 'models:rules');
    let routing = null;
    const doorHtml = ({ row = '', to, name, authored = false, meta, value, warn }) => {
        const status = ctx.pageHandle?.(to)?.saveStatus?.() || '';
        return `<button type="button" class="ui-row settings-row" data-row-key="${escapeHtml(to)}" data-kind="door" data-rules-door="${escapeHtml(to)}"${row ? ` data-setting-row="${row}"` : ''}>
            <span class="ui-row-title"${authored ? ' data-i18n-authored' : ''}>${escapeHtml(name)}</span><span class="ui-row-meta">${escapeHtml(meta)}</span>
            <span class="ui-row-actions"><span class="settings-row-value" ${status ? 'role="status"' : 'data-i18n-skip'}${(status ? status !== SAVING : warn) ? ' data-tone="warn"' : ''}>${escapeHtml(status || value)}</span>${doorSign(to)}</span></button>`;
    };
    const draw = () => {
        card.hidden = !routing;
        if (!routing) return;
        const index = modelCatalog.index();
        const skills = [...new Set([...routing.tools.map((row) => row.skill), ...Object.keys(routing.toolModels)])];
        patchMarkupRows(card.children[0], [
            doorHtml({ row: words.id, to: RULES, name: words.name, meta: words.meta, value: rulesFacts(routing, index),
                warn: waits(routing) || !['ready', 'unset'].includes(rulesState(routing).state) }),
            ...skills.map((skill) => doorHtml({ to: `${SKILL}${encodeURIComponent(skill)}`, name: titleOf(skill), authored: true,
                meta: 'The model this skill may ask for its own work.', value: toolFacts(routing, skill, index), warn: waits(routing, skill) })),
        ]);
    };
    const take = (data) => {
        const next = routingOf(data);
        if (next) { routing = next; remember(next); }
        if (data) draw();
    };
    const onClick = (event) => {
        const door = event.target.closest?.('[data-rules-door]');
        if (door) ctx.openSettings(door.dataset.rulesDoor, { opener: door });
    };
    card.addEventListener('click', onClick);
    const offs = [source.watch(() => take(source.latest())), watchModelCatalog(draw), listen(DRAFT_CHANGED, draw),
        listen('ouro:settings-page-shown', draw), listen('ouro:language-changed', draw)];
    take(source.latest());
    if (!routing) void source.read().then(take);
    return () => {
        card.removeEventListener('click', onClick);
        offs.forEach((off) => off?.());
    };
}

registerSettingsPage(RULES, { title: 'Model rules', mount: mountRules });
registerSettingsPage('models/skill', { title: (path) => titleOf(skillOf(path)), mount: mountTool,
    // An address kept by the device may name a skill that no longer has a model and asks for none.
    exists: async (path) => {
        const routing = routingOf(await readStateJson().catch(() => null));
        remember(routing);
        return Boolean(routing && (Object.hasOwn(routing.toolModels, skillOf(path)) || routing.tools.some((row) => row.skill === skillOf(path))));
    } });
