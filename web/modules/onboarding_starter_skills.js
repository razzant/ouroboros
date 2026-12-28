// The Skills step of first-run setup (owner 2026-11-21: «показать что есть много крутых скилов анимированным списком, но
// юзер может поснимать галочки»). The server offers it only where completion honors the ticks (`stepOrder`: this data
// root's starter list never ran). Every skill stands in sight at once, in columns of names, each with its box: built-ins
// first, the hub's categories after them, categories of one skill together as «More», and last those that need a key or
// an account. What a skill does and what it lacks is said in the line under the list, for the row under the pointer or
// the keyboard; a phone, which has neither, says it under each name. The row's accessible text always holds all of it.
// The maintainer's recommended ones are ticked; voice also needs a confirmed matching key. The rows arrive in one short
// sequence when the step is entered, never on a repaint (DESIGN §7). A skill that declares a connection card stands
// first, as that card (onboarding_connection_card.js); while it is open the list waits folded in one row.
//
// Nothing installs here: the one atomic Finish carries the ticked ids with the source view each was shown from
// (`source_view`) and a card's values, and the host installs them after the start. How a hub's skills install is said
// under the list as Extensions › Sources has it, and changed only there, so Finish confirms no source nobody chose
// here. A tick whose source changes under it (a later read, or Finish's 409 `starter_source_changed`) is unticked and
// its row says so until the person ticks it again; nothing else of the draft moves. Review shows the step's rows. A
// list that cannot be read leaves the host's defaults in place and says so.
import { skillSourcesApi } from './api_client.js';
import { isKeyMask } from './settings_controls.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { saidMetaParts } from './harness_presentation.js';
import { fmt, tx } from './i18n.js';
import { createConnectionCard, normalizeConnection } from './onboarding_connection_card.js';
import { reviewRowHtml } from './onboarding_summary.js';
import { statusMarkHtml } from './status_mark.js';

const BUILT_IN_TITLE = 'Built in';
const MORE = { category: 'more', label: 'More' };  // categories of a single skill stand together
const LACKING = { category: 'lacking', label: 'Need a key or an account' };
const ARRIVE_LAST = 12;  // a column's twelfth place and later arrive together
const RECHECK_TEXT = 'The source for this skill changed. Tick it again to install it.';
const FOCUS_KEYS = ['starterItem', 'starterAll', 'connectionToggle', 'connectionToken',
    'connectionCheck', 'connectionOption'];

/** Built-in skills lead as their own group; the rest keep the host's category order. */
export function normalizeStarterGroups(groups = []) {
    const list = Array.isArray(groups) ? groups : [];
    if (list.some((group) => group?.category === 'builtin')) {
        return list.map((group) => ({ ...group, label: group.category === 'builtin' ? (group.label || BUILT_IN_TITLE) : (group.label || group.category), items: group.items || [] }))
            .filter((group) => group.items.length);
    }
    const builtin = [];
    const rest = list.map((group) => {
        const items = [];
        for (const item of group?.items || []) (item.builtin ? builtin : items).push(item);
        return { ...group, label: group?.label || group?.category || '', items };
    }).filter((group) => group.items.length);
    return builtin.length ? [{ category: 'builtin', label: BUILT_IN_TITLE, items: builtin }, ...rest] : rest;
}

const keyWords = (key) => String(key).toLowerCase().split('_').filter(Boolean)
    .map((word, index) => (word === 'api' ? 'API' : index ? word : word[0].toUpperCase() + word.slice(1))).join(' ');

/** The prerequisite in words: the catalog's own (`needs`; "" says it has none), else the first setting the skill
 * reads, named by the setup contract's label or in words, and how many more it reads. */
export function needsText(item, keyLabels = {}) {
    if (typeof item?.needs === 'string') return item.needs.trim();
    const keys = (Array.isArray(item?.needs_keys) ? item.needs_keys : [])
        .map((key) => (typeof key === 'string' ? key : key?.label || key?.name)).filter(Boolean);
    const more = keys.length - 1;
    return keys.length ? `Uses your ${keyLabels[keys[0]] || keyWords(keys[0])}${more ? ` and ${more} more setting${more === 1 ? '' : 's'}` : ''}` : '';
}

/** A new or cleared Accounts field overrides the saved voice default. An uneditable or masked field leaves it alone. */
export function starterDraftHasKey(settingKey, state, providerFields, secretPlaceholder) {
    const field = providerFields.find((entry) => entry.settingKey === settingKey);
    const draft = field && state[field.stateKey];
    if (draft == null) return undefined;
    const value = String(draft).trim();
    // Match the setup writer's markers: these keep the host's value, never supply a key.
    if (value === secretPlaceholder || isKeyMask(settingKey, value)) return undefined;
    // The read-only legacy address determines which service owns the flat OpenAI key (provider_models.legacy_openai_base).
    return Boolean(value) && !(settingKey === 'OPENAI_API_KEY' && state.legacyCompatibleBaseUrl?.trim());
}

// How the catalog's skills install, as Extensions › Sources has it for each hub now. The Official part and the community's
// are named by what they are, a hub the owner added by its own name.
const PART_WORDS = { official: 'official ones', community: 'the community’s' };
export function installWords(rows = []) {
    const added = {};
    const named = (trusted) => rows.filter((row) => (row.trust === 'trusted') === trusted).map((row) => {
        if (PART_WORDS[row.part]) return PART_WORDS[row.part];
        const slot = `hub${Object.keys(added).length + 1}`;
        added[slot] = row.name;  // a value of the sentence, never asked of the translator
        return `those from {${slot}}`;
    }).join(', ').replace(/, ([^,]*)$/, ' and $1');
    const [atOnce, reviewed] = [named(true), named(false)];
    const line = atOnce && reviewed ? `${atOnce} install at once, ${reviewed} after a review`
        : atOnce ? `${atOnce} install at once` : reviewed ? `${reviewed} install after a review` : '';
    return line && fmt(`${line.charAt(0).toUpperCase()}${line.slice(1)}.`, added);
}

const quote = (value) => String(value).replace(/["\\]/g, '\\$&');
// Where a row sits in the page's layout, whatever an entrance's transform does to it at this moment.
const layoutTop = (node) => { let top = 0; for (let at = node; at; at = at.offsetParent) top += at.offsetTop; return top; };
const dataAttr = (key) => `data-${key.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)}`;

/** The step and its rows on Review. `offered`: the bootstrap's `stepOrder` has the step (else Review only says where
 * skills change); `open` returns to the step from Review; `edited` and `sync` are the wizard's, for an act of the person
 * and for a late read. `read()` defaults to GET /api/onboarding/starter-skills; `draftHasKey` answers presence (undefined
 * keeps the server's fact). `card` passes the connection card its check, randomness and encoder (tests). */
export function createStarterSkillsStep({ offered = true, open = () => {}, edited = () => {}, sync = () => {}, keyLabels = {}, draftHasKey = () => undefined,
    read = () => skillSourcesApi.starterSkills(), setTimer = setTimeout, clearTimer = clearTimeout, now = Date.now, card = {} } = {}) {
    const state = { status: 'loading', groups: [], ticked: new Set(), rows: [], sources: [], more: 0, error: '', ticksChanged: false, untickNew: false };
    const editedTicks = new Set();
    const recheck = new Set();  // ticks whose source changed after the page showed them: asked again, never re-ticked
    let host = null;
    let view = '';  // what the mounted node shows: the step's list, Summary's row, or nothing
    let painted = '';
    let arrived = false;  // this entry of the step has shown its rows once
    let destroyed = false;
    let timer = null;
    let deadline = null;
    let told = '';  // the row the line under the list speaks of now
    let connection = null;  // the first item's declared connection card, made once and kept until Finish
    const items = () => state.groups.flatMap((group) => group.items);
    const tickedItems = () => items().filter((item) => state.ticked.has(item.id));
    const hubs = () => state.sources.filter((source) => source.kind === 'hub' || state.rows.some((row) => row.id === source.id));
    const reading = () => hubs().some((source) => source.state === 'reading');
    const useDefaults = () => !state.ticksChanged && hubs().some((source) => source.state !== 'ready');

    function refreshVoiceDefaults() {
        if (!offered || state.untickNew) return;
        for (const item of items()) {
            if (!item.default_with_keys || editedTicks.has(item.id)) continue;
            const keys = Object.entries(item.default_with_keys);
            if (keys.length && keys.every(([key, saved]) => draftHasKey(key) ?? saved)) {
                state.ticked.add(item.id);
            } else state.ticked.delete(item.id);
        }
    }

    function chooseTick(id, checked) {
        state.ticksChanged = true;
        editedTicks.add(id);
        if (checked) { state.ticked.add(id); recheck.delete(id); } else state.ticked.delete(id);
    }

    // A tick stays bound to the source the page showed it from: when that source changes, the tick goes and the row
    // asks again, rather than carrying the old tick over to the new source.
    function askAgain(id) {
        state.ticksChanged = true;  // the list is explicit from here: an unread hub never turns it back into defaults
        editedTicks.add(id);
        recheck.add(id);
        state.ticked.delete(id);
    }

    async function refresh({ force = false } = {}) {
        if (destroyed || (!force && deadline !== null && now() > deadline)) return;
        try {
            const data = await read();
            if (destroyed) return;
            const shown = new Map(items().map((item) => [item.id, item]));  // whatever category it was shown in
            const known = new Set(shown.keys());
            const incoming = normalizeStarterGroups(data?.groups);
            const moved = new Map(incoming.flatMap((group) => group.items.map((item) => [item.id, group.category])));
            // One row per id: an item that moved category leaves its old group, so no stale twin keeps its old view.
            const groups = new Map(state.groups.map((group) => [group.category, { ...group,
                items: group.items.filter((item) => !moved.has(item.id) || moved.get(item.id) === group.category) }]));
            for (const group of incoming) {
                const merged = new Map((groups.get(group.category)?.items || []).map((item) => [item.id, item]));
                for (const item of group.items) {
                    // Any difference asks again, a view that went missing or appeared included: a tick never moves
                    // silently to what a later read says.
                    if (state.ticked.has(item.id) && shown.has(item.id)
                        && shown.get(item.id).source_view !== item.source_view) askAgain(item.id);
                    merged.set(item.id, item);
                    if (!known.has(item.id) && item.recommended && !state.untickNew && !recheck.has(item.id)) state.ticked.add(item.id);
                }
                groups.set(group.category, { ...group, items: [...merged.values()] });
            }
            state.groups = [...groups.values()].filter((group) => group.items.length);
            refreshVoiceDefaults();
            state.rows = Array.isArray(data?.hub_rows) ? data.hub_rows.filter((row) => row?.id) : [];
            state.sources = Array.isArray(data?.sources) ? data.sources : [];
            state.more = Number.isInteger(data?.catalog_more) && data.catalog_more > 0 ? data.catalog_more : 0;
            state.status = items().length || state.rows.length ? 'ready' : 'empty';
            state.error = '';
            const declared = !connection && items().find((item) => normalizeConnection(item.connection));
            if (declared) {
                connection = createConnectionCard(declared, normalizeConnection(declared.connection), { ...card, repaint: () => paint(), edited: () => { touched = true; edited(); },
                    ticked: () => state.ticked.has(declared.id), tick: () => chooseTick(declared.id, true) });
            }
        } catch (error) {
            if (destroyed) return;
            if (state.status === 'loading') state.status = 'error';
            state.error = error?.message || String(error);
        }
        if (destroyed) return;
        paint();
        sync();
        if (deadline !== null && reading() && now() + 3000 <= deadline) timer = setTimer(refresh, 3000);
    }
    const loading = Promise.resolve().then(refresh);

    function pendingText() {
        const words = [reading() ? 'Reading the Ouroboros hub…' : '',
            useDefaults() ? 'If you finish before it is ready, Ouroboros installs the default starter list once it can read the hub.' : ''].filter(Boolean).join(' ');
        return state.error && state.status === 'ready' ? saidMetaParts([words, fmt('The list couldn’t be refreshed ({error}).', { error: state.error })], ' ') : words;
    }
    const unreadText = () => fmt('The list couldn’t be read ({error}). Ouroboros installs the recommended skills after it starts. Manage them in Extensions › Skills.', { error: state.error });
    // Counts are composed words (`fmt`): the span keeps its mark, so the overlay never keys a number of its own.
    const COUNT = '{n} of {total} on';
    const countText = () => fmt(COUNT, { n: tickedItems().length, total: items().length });
    const waiting = (words) => `${statusMarkHtml('', { shape: 'moving' })}<span>${escapeHtml(words)}</span>`;

    // Review's rows: how many skills are on and, where a card was offered, where its connection stands.
    function rowHtml() {
        const skills = { icon: 'hat-graduation', title: 'Skills' };
        if (!offered) return reviewRowHtml({ ...skills, value: tx('As they are now'), note: tx('Add or remove them in Extensions › Skills.') });
        const value = { loading: 'Reading the list…', error: 'The recommended set', empty: 'None offered' }[state.status];
        const card = connection?.summary();
        return reviewRowHtml({ ...skills, value: value ? tx(value) : countText(), note: state.status === 'error' ? unreadText() : pendingText(), change: 'data-starter-change' })
            + (card ? reviewRowHtml({ icon: 'chat', ...card, change: 'data-starter-change="card"' }) : '');
    }

    // Inside a group the recommended ones lead.
    const label = (item) => String(item.title || item.name || '');
    const inOrder = (rows) => [...rows].sort((a, b) => Boolean(b.recommended) - Boolean(a.recommended) || label(a).localeCompare(label(b), 'en'));
    const lacks = (item) => Boolean(needsText(item, keyLabels));

    // What a skill is, in one place for its row and for the line under the list: the title, what it gives and what it
    // lacks. The catalog's own words translate (the interface layer); a name, a skill author's text and a line composed
    // from setting names stay as they are.
    function wordsHtml(item) {
        const title = String(item.title || '').trim(), pitch = String(item.pitch || '').trim(), needs = needsText(item, keyLabels);
        const authored = (own) => (own ? '' : ' data-i18n-authored');
        return `<strong${authored(title)}>${escapeHtml(title || item.name)}</strong>
                <span class="skills-starter-pitch"${authored(pitch)}>${escapeHtml(pitch || item.description || '')}</span>${needs ? `
                <span class="skills-starter-needs"${authored(typeof item.needs === 'string')}>${escapeHtml(needs)}</span>` : ''}`;
    }

    function skillHtml(item, order) {
        const on = state.ticked.has(item.id);
        return `<label class="skills-starter-skill" data-starter-skill="${escapeHtml(item.id)}" style="--arrive: ${order}">
            <input type="checkbox" class="ui-checkbox" data-starter-item="${escapeHtml(item.id)}"${on ? ' checked' : ''}>
            <span class="skills-starter-words">${wordsHtml(item)}${recheck.has(item.id) && !on ? `
                <span class="skills-starter-recheck" data-starter-recheck>${escapeHtml(RECHECK_TEXT)}</span>` : ''}</span>
        </label>`;
    }

    // The list's groups: built-ins, the hub's categories, categories of one skill as «More», and those that lack something.
    function listed() {
        const all = state.groups.map((group) => [group, group.items.filter((item) => item.id !== connection?.item.id)]);
        const ready = all.map(([group, rows]) => [group, rows.filter((item) => !lacks(item))]).filter(([, rows]) => rows.length);
        const alone = ready.filter(([group, rows]) => rows.length === 1 && group.category !== 'builtin');
        return [...ready.filter((entry) => !alone.includes(entry)), [MORE, alone.flatMap(([, rows]) => rows)],
            [LACKING, all.flatMap(([, rows]) => rows.filter(lacks))]].filter(([, rows]) => rows.length).map(([group, rows]) => [group, inOrder(rows)]);
    }

    function moreText() {
        const more = state.more ? fmt(state.more === 1 ? '{n} more skill in Extensions.' : '{n} more in Extensions.', { n: state.more }) : '';
        return [more, installWords(state.rows)].filter(Boolean).join(' ');
    }
    // The line under the list speaks of the row under the pointer or the keyboard, else of the rest of the catalog.
    const tellHtml = () => { const item = told && items().find(({ id }) => id === told); return item ? wordsHtml(item) : ''; };

    function stepHtml(arrive) {
        if (state.status !== 'ready') {
            const words = { error: unreadText(), empty: tx('No skills are offered here. You can add skills any time in Extensions › Browse.') }[state.status];
            return `<p class="skills-starter-sub${words ? '' : ' sheet-dots'}" role="status" data-i18n-fmt="skills">${words ? escapeHtml(words) : waiting(tx('Reading the list…'))}</p>`;
        }
        let order = 0;
        const next = () => Math.min(order++, ARRIVE_LAST);
        const card = connection ? connection.html(next()) : '', count = `<span class="skills-starter-count" role="status" data-i18n-fmt="${COUNT}">${escapeHtml(countText())}</span>`;
        if (connection?.opened()) {
            return `<div class="skills-starter-list">${card}<div class="sheet-row skills-starter-fold"><span class="skills-starter-name"><b>Skills</b>${count}</span>
                <button type="button" class="btn btn-default btn-sm" data-starter-show>Show</button></div></div>`;
        }
        // What is still being read stands under the list, where the hub's skills will join it: its going moves no row.
        const pending = pendingText(), more = moreText(), telling = tellHtml();
        return `<div class="skills-starter-list"${arrive ? ' data-arrive' : ''}>${card}
            ${items().length ? `<div class="skills-starter-bar"><h3>Skills ${count}</h3><span class="skills-starter-bulk"><button type="button" data-starter-all="1">Tick all</button><span aria-hidden="true">·</span><button type="button" data-starter-all="0">Untick all</button></span></div>` : ''}
            <div class="skills-starter-groups">${listed().map(([group, [first, ...rest]]) => `<section class="skills-starter-group">
                <div><h3 style="--arrive: ${Math.min(order, ARRIVE_LAST)}">${escapeHtml(group.label)}</h3>${skillHtml(first, next())}</div>
                ${rest.map((item) => skillHtml(item, next())).join('')}</section>`).join('')}</div>
            <div class="skills-starter-line"${telling ? ' data-telling' : ''}><div>${pending ? `<p class="skills-starter-sub${reading() ? ' sheet-dots' : ''}" role="status" data-i18n-fmt="skills">${reading() ? waiting(pending) : escapeHtml(pending)}</p>` : ''}
                ${more ? `<p class="skills-starter-sub" data-starter-more data-i18n-fmt="skills">${escapeHtml(more)}</p>` : ''}</div>
                <p class="skills-starter-tell" data-starter-tell aria-hidden="true">${telling}</p></div>
        </div>`;
    }

    // Says what `id` does in the line under the list, in place. A row that shows its words by itself (a phone) needs none.
    function tell(id) {
        const line = view === 'step' && host.querySelector?.('.skills-starter-line');
        if (!line || id === told) return;
        const pitch = id && host.querySelector(`[data-starter-skill="${quote(id)}"]`)?.querySelector('.skills-starter-pitch');
        told = pitch && pitch.getBoundingClientRect().width <= 1 ? id : '';
        const html = tellHtml();
        line.toggleAttribute('data-telling', Boolean(html));
        if (html) line.querySelector('[data-starter-tell]').innerHTML = html;
    }
    const rowAt = (node) => { const id = node?.closest?.('[data-starter-skill]')?.dataset?.starterSkill; return id && id !== connection?.item.id ? id : ''; };
    const onPoint = ({ target }) => tell(rowAt(target) || rowAt(host.ownerDocument?.activeElement));
    const onLeave = () => tell(rowAt(host.ownerDocument?.activeElement));
    const onFocus = ({ target }) => tell(rowAt(target));

    // The reading place a repaint keeps (DESIGN principle 6): the focused control and the first row in view.
    function readingPlace() {
        if (typeof host.querySelectorAll !== 'function') return null;
        const active = host.ownerDocument?.activeElement;
        const key = active && host.contains(active) ? FOCUS_KEYS.find((name) => active.dataset?.[name] !== undefined) : '';
        const focus = key ? `[${dataAttr(key)}="${quote(active.dataset[key])}"]` : '';
        const caret = focus && typeof active.selectionStart === 'number' ? [active.selectionStart, active.selectionEnd] : null;
        const scroller = host.closest?.('.sheet-body'), top = scroller?.getBoundingClientRect().top || 0;
        const row = [...host.querySelectorAll('[data-starter-skill]')].find((node) => node.getBoundingClientRect().bottom > top);
        const anchor = row && { id: row.dataset.starterSkill, top: layoutTop(row) };
        return () => {
            const field = focus ? host.querySelector(focus) : null;
            field?.focus({ preventScroll: true });
            if (caret && field?.setSelectionRange) field.setSelectionRange(...caret);  // typing goes on where it was
            const again = anchor && host.querySelector(`[data-starter-skill="${quote(anchor.id)}"]`);
            const moved = again ? layoutTop(again) - anchor.top : 0;
            if (moved && scroller) scroller.scrollTop += moved;
        };
    }

    // Chromium reports a focused field's unreported edit (`change`) from inside the rewrite that removes it; a repaint
    // the card's handler asks for then would rewrite the list under that rewrite, which throws. It follows instead.
    let painting = false;
    let touched = false;  // the card changed its markup in place since the last write: the next paint writes anew
    function paint() {
        if (!host?.isConnected) return;
        if (painting) { queueMicrotask(paint); return; }
        const html = view === 'step' ? stepHtml(false) : view === 'row' ? rowHtml() : '';
        if (html === painted && !touched) return;  // a read that changed nothing rewrites nothing
        const arrive = view === 'step' && !arrived && state.status === 'ready' && items().length > 0;
        const restore = painted && view === 'step' ? readingPlace() : null;
        painting = true;
        try { host.innerHTML = arrive ? stepHtml(true) : html; } finally { painting = false; }
        painted = html;
        touched = false;
        sayCopy();
        connection?.painted();  // a QR the page now shows is one the person could scan: only then may its code ride
        arrived ||= arrive;
        if (arrive) paceColumns();
        restore?.();
    }

    // The step's lead speaks of the phone only where a card to connect one is offered.
    let lead = '';
    const leadText = () => (connection ? lead : 'Untick what you don’t need.');
    function sayCopy() {
        const copy = view === 'step' && host.parentNode?.querySelector?.('[data-starter-lead]');
        if (copy && copy.dataset.starterLead !== leadText()) copy.textContent = copy.dataset.starterLead = leadText();
    }

    // Every column builds at one pace: a group's head and rows take their place within their own column (the card and
    // anything above the columns come first), set before the first frame so the entrance starts with them.
    function paceColumns() {
        if (typeof host.querySelectorAll !== 'function') return;
        const places = new Map();
        for (const node of host.querySelectorAll('.skills-starter-group h3, .skills-starter-group .skills-starter-skill')) {
            const column = Math.round(node.getBoundingClientRect().left);
            const place = places.get(column) || 0;  // each column's head starts with the card, at once
            places.set(column, place + 1);
            node.style.setProperty('--arrive', String(Math.min(place, ARRIVE_LAST)));
        }
    }

    function onClick(event) {
        const change = event.target.closest('[data-starter-change]');
        if (change) {
            if (change.dataset?.starterChange === 'card') connection?.look();
            open();
            return;
        }
        if (connection?.click(event.target)) { edited(); return; }
        if (event.target.closest('[data-starter-show]')) {
            connection.close();
            host.querySelector?.('[data-connection-toggle]')?.focus({ preventScroll: true });
            return;
        }
        const bulk = event.target.closest('[data-starter-all]');
        if (bulk) {
            const checked = bulk.dataset.starterAll === '1';
            state.untickNew = !checked;
            for (const item of items()) chooseTick(item.id, checked);
            paint();
            edited();
        }
    }

    function onChange(event) {
        if (connection?.change(event.target)) return;
        const box = event.target.closest('[data-starter-item]');
        if (!box) return;
        chooseTick(box.dataset.starterItem, box.checked);
        if (box.dataset.starterItem === connection?.item.id) paint();  // what the card promises stands or falls with its box
        if (box.checked) box.closest('[data-starter-skill]')?.querySelector('[data-starter-recheck]')?.remove();
        const count = host.querySelector('.skills-starter-count');
        if (count) count.textContent = countText();
        tell(rowAt(box));  // a finger points at nothing: the press itself asks what this is
        edited();
    }
    const onInput = (event) => connection?.input(event);
    const onKeydown = (event) => connection?.keydown(event);
    const listen = (node, on) => [['click', onClick], ['change', onChange], ['input', onInput], ['keydown', onKeydown],
        ['mouseover', onPoint], ['mouseleave', onLeave], ['focusin', onFocus]]
        .forEach(([type, fn]) => node?.[on ? 'addEventListener' : 'removeEventListener'](type, fn));

    return {
        loading,
        offered: () => offered,
        /** The step's title and lead (the contract's) over the node its list paints into. */
        html({ title = 'Skills', copy = '' } = {}) {
            lead = copy;
            return `<h2 class="step-title">${escapeHtml(title)}</h2>
            <p class="step-copy" data-starter-lead="${escapeHtml(leadText())}">${escapeHtml(leadText())}</p>
            <div class="skills-starter-step" data-starter-skills="step"></div>`;
        },
        /** The words under the step's name in the rail. */
        rail: () => (state.status === 'ready' && items().length ? countText() : ''),
        /** Mount into the node a wizard render gives (`data-starter-skills`: "step" or Review's "row"); the ticks
         * survive re-renders, and the rows arrive once each time the step is entered. */
        mount(node) {
            if (host === node) return;
            listen(host, false);
            host = node && (offered || node.dataset?.starterSkills === 'row') ? node : null;
            const next = !host ? '' : host.dataset?.starterSkills === 'step' ? 'step' : 'row';
            if (next === 'step' && view !== 'step') arrived = false;
            view = next;
            painted = told = '';
            if (!host) return;
            if (deadline === null) {
                deadline = now() + 180_000;
                if (state.status !== 'loading' && reading()) timer = setTimer(refresh, 3000);
            }
            refreshVoiceDefaults();
            listen(host, true);
            paint();
        },
        /** What the one atomic Finish carries; nothing when the list could not be read or the step is not offered. A
         * connection card's values ride as `connections`, apart from the settings (DESIGN §7). */
        payload() {
            if (state.status !== 'ready' || !offered) return {};
            const connections = connection?.payload();
            const ticked = tickedItems();
            // The view each tick was shown from; a list without them (an older host) sends none and the host says so.
            const views = ticked.every((item) => typeof item.source_view === 'string')
                ? { starter_sources: Object.fromEntries(ticked.map((item) => [item.id, item.source_view])) } : {};
            return {
                ...(useDefaults() ? {} : { starter_skills: ticked.map((item) => item.id), ...views }),
                ...(connections ? { connections } : {}),
            };
        },
        /** Finish's 409 `starter_source_changed`: these ticks are unticked and asked again, and the list is read anew so
         * a fresh tick carries the source as it is now; every other tick and choice stays. */
        async reconfirm(ids) {
            if (!offered) return;
            for (const id of Array.isArray(ids) ? ids : []) if (typeof id === 'string') askAgain(id);
            connection?.close();  // the list has to stand open: its rows ask
            open();  // back to the list in the same draft, as Review's Change does
            paint();
            await refresh({ force: true });
        },
        snapshot: () => ({ ...state, ticked: [...state.ticked], recheck: [...recheck], view, arrived, connection: connection?.snapshot() || null }),
        destroy() {
            destroyed = true;
            clearTimer(timer);
            listen(host, false);
            host = null;
        },
    };
}
