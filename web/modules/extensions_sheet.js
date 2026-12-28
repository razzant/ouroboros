/** Settings › Extensions (docs/DESIGN.md §10 "A section with pages"): one sheet of what Ouroboros is connected to. The search
 *  on top; under it what stopped, each part with the one button that mends it; then every service as one row by what it is for,
 *  with one fact about it, the way to all MCP servers at once, and the installed skills as two counts. A row opens its
 *  service's page (service_page.js). A service with nothing connected yet has Connect at its end: the sign-in its skill declares
 *  opens under the row, with its refusal and Try again, while the rest of the sheet stays in use; its Cancel, its ×, Escape and
 *  the host's Back close it alone. The choice of its first chat opens the dialog Circles has for it.
 *
 *  The search finds services, chats, skills and the pages behind them, and always ends with Browse and a server added by hand.
 *  Which parts make a service and what its row says is connections.js; what is read, and when, service_facts.js. */
import { authored, connectionRowHtml, mountSignIns, noteOf, paintLines, pressLine, readConnections, serviceGlyph, skillPages, standPage } from './service_facts.js';
import { findConnections, rowWords, skillCounts } from './connections.js';
import { placeTitle } from './consciousness_words.js';
import { fmt, tr, tx } from './i18n.js';
import { patchMarkupRows, writeText } from './kept_rows.js';
import { MCP_ADD_PATH, configuredServerCount } from './mcp_recovery.js';
import { SHELL_ICONS, fluentIcon } from './page_icons.js';
import { openConnectPlace } from './place_connect.js';
import { openPlaceSheet } from './place_sheet.js';
import { registerSettingsPage } from './settings_pages.js';
import { rowsOf } from './settings_rows.js';
import { nameMatch, skillTitle } from './skill_presentation.js';
import { statusMarkHtml, markView } from './status_mark.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const PAGE = 'extensions';
const FIND = 'Find or connect anything';
const GROUPS = [['talk', 'Where it talks'], ['work', 'Your work'], ['host', 'On this computer']];
// The pages behind the sheet, by the words a person may look for; the bands of the three skill views say these names too. The
// servers' page is found by whatever its own rows say: the file it imports, the wait, the client.
const PAGES = [
    { path: 'extensions/skills', title: 'Skills', glyph: 'hat-graduation', words: ['Installed skills'] },
    { path: 'extensions/browse', title: 'Browse', glyph: 'globe', words: ['Skill catalog'] },
    { path: 'extensions/sources', title: 'Sources', glyph: 'link', words: ['Skill sources'] },
    { path: 'tools', title: 'All MCP servers', glyph: 'plug-connected', words: ['Tool servers', ...rowsOf('tools').filter((row) => row.control.kind !== 'door').flatMap((row) => [row.name, row.meta, ...row.aliases])] },
];
const count = (n, one, many) => fmt(n === 1 ? one : many, { n });
const glyphHtml = (name) => `<span class="connection-glyph" aria-hidden="true">${fluentIcon(name, 20, name === 'add' ? 'regular' : 'filled')}</span>`;

function connectHtml(row) {
    if (!row.connect) return '';
    // Signed in already: what is left is where it talks.
    const chosen = row.connect.act === 'place' && row.services.some((service) => service.accounts?.length);
    const words = chosen ? tr('places.choose.where', 'Choose where') : tx('Connect');
    return `<button type="button" class="btn btn-default btn-sm" data-row-key="connect" data-connect="${escapeHtml(row.path)}" aria-label="${escapeHtml(`${words}: ${row.name}`)}">${escapeHtml(words)}</button>`;
}
function serviceRow(row) {
    const { text, owner } = rowWords(row);
    return connectionRowHtml({ key: row.path, attrs: `data-extensions-open="${escapeHtml(row.path)}"`, glyph: serviceGlyph(row.icon), name: authored(row.name),
        fact: text, owner, quiet: !row.on || Boolean(row.connect), button: connectHtml(row) });
}

const groupHtml = (key, title, rows) => `<section class="section-group" data-row-key="${key}" data-group="${key}"><h3 class="section-group-title">${escapeHtml(tx(title))}</h3>`
    + `<div class="ui-card connections-rows">${rows.join('')}</div></section>`;

/** Every saved MCP server in one list, whichever service it is of, with Import and the client's own switch: always a way there. */
function serversHtml({ servers, status }) {
    const n = servers ? servers.length : status && configuredServerCount(status.servers || []);
    return connectionRowHtml({ key: 'servers', attrs: 'data-extensions-open="tools"', glyph: glyphHtml('plug-connected'), name: `>${escapeHtml(tx('All MCP servers'))}`, fact: String(n ?? '') });
}

/** The installed skills in two counts, each with what of it needs the owner or else its first names, then the way to more. */
function skillsHtml({ skills, rows, said: facts }) {
    const counts = skillCounts(skills, rows), read = Array.isArray(skills);
    const [on, off] = ['on', 'off'].map((side) => {
        const needs = side === 'off' ? facts.needsOff || 0 : (facts.needs || 0) - (facts.needsOff || 0);
        return { n: counts[side].n, owner: needs > 0, fact: needs ? count(needs, '{n} needs you', '{n} need you') : counts[side].names.join(', ') };
    });
    const row = (key, side, name, fact, more = {}) => connectionRowHtml({ key, attrs: `data-extensions-open="extensions/skills"${side ? ` data-side="${side}"` : ''}`,
        glyph: glyphHtml('hat-graduation'), name: `data-i18n-fmt="connections.count">${escapeHtml(name)}`, fact, ...more });
    const more = Number.isFinite(facts.sources) && !facts.sourcesFailed ? (facts.catalog ? fmt(facts.sources === 1 ? '{count} from {n} source' : '{count} from {n} sources', { count: facts.catalog, n: facts.sources })
        : count(facts.sources, '{n} source', '{n} sources')) : '';
    return groupHtml('skills', 'Skills', [
        ...(read ? [row('on', 'on', fmt('{n} on', { n: on.n }), on.fact, { owner: on.owner, mark: facts.working ? statusMarkHtml('', markView({ mark: 'moving' })) : '' }),
        row('off', 'off', fmt('{n} switched off', { n: off.n }), off.fact, { owner: off.owner, quiet: true })] : [row('all', '', tx('Installed skills'), '')]),
        connectionRowHtml({ key: 'browse', attrs: 'data-extensions-open="extensions/browse"', glyph: glyphHtml('add'), name: `>${escapeHtml(tx('Browse more'))}`, fact: more }),
    ]);
}

const offHtml = (rows) => `<details class="connection-off" data-row-key="off"><summary>${fluentIcon('chevron-down', 16, 'regular')}<span data-i18n-fmt="connections.count">${
    escapeHtml(fmt('{n} switched off', { n: rows.length }))}</span></summary><div class="connections-rows">${rows.map(serviceRow).join('')}</div></details>`;

/** The groups of the sheet; `step` stands under the row it belongs to. */
export function groupsHtml(now, step = null) {
    const on = now.rows.filter((row) => row.on), off = now.rows.filter((row) => !row.on);
    const drawn = (rows) => rows.flatMap((row) => (step?.under === row.path ? [serviceRow(row), step.html] : [serviceRow(row)]));
    return [...GROUPS.flatMap(([key, title]) => {
        const rows = drawn(on.filter((row) => row.group === key));
        if (key === 'work') rows.push(...(off.length ? [offHtml(off)] : []), serversHtml(now));
        return rows.length ? [groupHtml(key, title, rows)] : [];
    }), skillsHtml(now)];
}

/** What the search finds for `query`: the closest first, each by where it leads, then the two ways to connect more. */
export function foundHtml(now, query) {
    const hits = findConnections(query, now);
    const places = hits.places.map((place) => connectionRowHtml({ key: `place:${place.id}`, attrs: `data-place="${escapeHtml(place.id)}"`, glyph: serviceGlyph(place.icon),
        name: authored(placeTitle(place)), fact: [now.places.circles?.find((circle) => circle.id === place.circle?.id)?.name, place.serviceLabel].filter(Boolean).join(' · ') }));
    const skills = hits.skills.map((skill) => connectionRowHtml({ key: `skill:${skill.name}`, attrs: `data-skill="${escapeHtml(skill.name)}"`, glyph: serviceGlyph(skill.icon || { name: 'skills' }),
        name: authored(skillTitle(skill)), fact: tx(skill.enabled ? 'Skill' : 'Skill off'), quiet: !skill.enabled }));
    const pages = PAGES.filter(({ title, words }) => nameMatch(query, [title, ...words].flatMap((word) => [word, tx(word)])) < 3)
        .map(({ path, title, glyph }) => connectionRowHtml({ key: path, attrs: `data-extensions-open="${path}"`, glyph: glyphHtml(glyph), name: `>${escapeHtml(tx(title))}` }));
    const found = [...hits.rows.map(serviceRow), ...places, ...skills, ...pages];
    return `<div class="ui-card connections-rows">${found.length ? '' : `<p class="connection-none" data-row-key="none">${escapeHtml(tx('Nothing here has these words.'))}</p>`}${found.join('')}${
        connectionRowHtml({ key: 'browse', attrs: 'data-browse', glyph: glyphHtml('globe'), name: `>${escapeHtml(tx('Browse more'))}`, fact: fmt('“{words}” in the catalog', { words: query }) })}${
        connectionRowHtml({ key: 'add', attrs: `data-extensions-open="${MCP_ADD_PATH}"`, glyph: glyphHtml('add'), name: `>${escapeHtml(tx('Add a server by hand'))}` })}</div>`;
}

const STEP = 'data-connection-step', STEP_LAYER = 'connection-step';
const stepHtml = ({ skill, service, label }) => `<div class="connection-step" data-row-key="step:${escapeHtml(skill)}:${escapeHtml(service)}" ${STEP} role="group" tabindex="-1" aria-label="${
    escapeHtml(fmt('Connect {service}', { service: label }))}"><div data-step-body></div><button type="button" class="connection-step-close ui-hit-area" data-step-close aria-label="${escapeHtml(tx('Close'))}">${SHELL_ICONS.close}</button></div>`;

function mount(el, { ctx }) {
    el.innerHTML = `<div class="connections"><label class="ui-search connections-search">${SHELL_ICONS.search}<input type="search" data-connections-search placeholder="${FIND}" aria-label="${FIND}" autocomplete="off" spellcheck="false" enterkeyhint="search"></label>`
        + '<p class="connections-said" role="status" data-connections-said></p><p class="ui-status" data-connections-told role="status" hidden></p><div class="connection-lines" data-connection-lines hidden></div>'
        + '<div class="connections-note" data-connections-note hidden><span data-note-words></span><button type="button" class="btn btn-default btn-sm" data-note-act></button></div>'
        + '<div class="connection-groups" data-connection-groups></div><div data-connections-found hidden></div></div>';
    const [search, said, told, linesEl, noteEl, groupsEl, foundEl] = ['[data-connections-search]', '[data-connections-said]', '[data-connections-told]',
        '[data-connection-lines]', '[data-connections-note]', '[data-connection-groups]', '[data-connections-found]'].map((part) => el.querySelector(part));
    const wanted = () => (search.value || '').trim();
    let now = null, note = null;
    // The sign-in open on the sheet, under a line of what is broken (`line`) or under a row: `{ under, line, skill, service, label, ask, el, off }`.
    let step = null;

    function paint(facts) {
        now = facts;
        if (step && !step.line && !facts.rows.some((row) => row.on && row.path === step.under)) { step.off?.(); step = null; }  // its row left the sheet
        const query = wanted(), open = step && { under: step.under, html: stepHtml(step) };
        writeText(said, paintLines(linesEl, facts.lines, step?.line ? open : null));
        writeText(told, facts.told);
        told.hidden = !facts.told;
        note = noteOf(facts);
        noteEl.hidden = !note;
        if (note) { writeText(noteEl.querySelector('[data-note-words]'), note.words); writeText(noteEl.querySelector('[data-note-act]'), note.button); }
        patchMarkupRows(groupsEl, groupsHtml(facts, step?.line ? null : open));
        patchMarkupRows(foundEl, query ? [foundHtml(facts, query)] : []);
        foundEl.hidden = !query;
        if (query) [linesEl, noteEl, groupsEl].forEach((part) => { part.hidden = true; }); else groupsEl.hidden = false;
        holdStep();
        layerStep();
    }

    // The open sign-in is a layer of the shell while its page is the one shown: Escape, the system's Back and Telegram's close it
    // alone. The band has a Back for it only where it has one for the page under it.
    function layerStep() {
        const { layers } = ctx;
        if (!step?.el || !ctx.ownsRoute(PAGE)) layers?.remove(STEP_LAYER);
        else if (!layers?.has(STEP_LAYER)) {
            layers?.push({ id: STEP_LAYER, el: step.el, page: true, modal: false, focus: false, opener: null,
                back: layers.page()?.back && { label: 'Extensions' }, onClose: () => closeStep() });
        }
    }

    // The sign-in lives in the row that holds it: a drawing that keeps that row keeps it, one that made the row anew mounts it again.
    function holdStep() {
        const at = step && el.querySelector(`[${STEP}]`);
        if (!step || at === step.el) return;
        step.off?.();
        Object.assign(step, { el: at, off: at && mountSignIns(at.querySelector('[data-step-body]'), step.skill, { only: step.service, ask: step.ask, cancelled: closeStep }), ask: null });
        if (!at) return;
        at.focus({ preventScroll: true });
        [at, at.previousElementSibling].forEach((node) => node?.scrollIntoView?.({ block: 'nearest' }));  // and what it belongs to stays above it
    }
    function openStep(next) {
        step?.off?.();
        step = next;
        search.value = '';
        paint(now);
    }
    function closeStep() {
        const { under } = step, named = (selector, name) => [...el.querySelectorAll(selector)].find((node) => node.dataset[name] === under);
        step.off?.();
        step = null;
        paint(now);
        // Back to what opened it: the row's button, its door once it is connected, the line of what is broken; that may be mended.
        (named('[data-connect]', 'connect') || named('[data-extensions-open]', 'extensionsOpen')
            || named('[data-connection-line]', 'connectionLine')?.querySelector('[data-line-act]') || search).focus({ preventScroll: true });
    }

    const page = { path: PAGE, ctx, paint, signIn: ({ key, row, part, service, account }) => openStep({ under: key, line: true, skill: part.name, service: service.service,
        label: row.name, ask: { service: service.service, account: account.key, begin: true } }) };

    function connect(row, opener) {
        const { act, part, skill, service, connector } = row.connect;
        if (act === 'server') ctx.openSettings(part.path, { opener });
        else if (act === 'sign-in') openStep({ under: row.path, skill, service, label: row.name, ask: { service, account: '', begin: true } });
        else openConnectPlace({ returnFocus: opener, openSettings: ctx.openSettings, connector });
    }
    const presses = {
        'data-line-act': (node) => pressLine(now.lines.find((line) => line.key === node.closest('[data-connection-line]').dataset.connectionLine), page, node),
        'data-step-close': closeStep,
        'data-note-act': () => (note?.retry ? readConnections(page) : ctx.openSettings('tools', { opener: noteEl.querySelector('[data-note-act]') })),
        'data-connect': (node) => connect(now.rows.find((row) => row.path === node.dataset.connect), node),
        'data-place': (node) => openPlaceSheet(now.places.places.find((place) => place.id === node.dataset.place), { returnFocus: node, circles: now.places.circles }),
        'data-skill': (node) => skillPages().showSkill(node.dataset.skill, node),
        'data-browse': (node) => skillPages().browseFor(wanted(), node),
        'data-extensions-open': (node) => {
            if (node.dataset.side) skillPages().showSide(node.dataset.side);  // which column of the skills page the count leads to
            ctx.openSettings(node.dataset.extensionsOpen, { opener: node });
        },
    };
    const onClick = (event) => {
        const node = event.target.closest?.('button'), act = node && el.contains(node) && Object.keys(presses).find((name) => node.hasAttribute(name));
        if (act) presses[act](node);
    };
    const onSearch = () => paint(now);
    const onKey = (event) => {  // Enter opens the closest find, as a press on it would
        if (event.key !== 'Enter' || event.isComposing || !wanted()) return;
        event.preventDefault();
        foundEl.querySelector('.connection-door')?.click();
    };
    el.addEventListener('click', onClick);
    search.addEventListener('input', onSearch);
    search.addEventListener('keydown', onKey);
    const off = standPage(page);
    return { unmount() {
        off();
        step?.off?.();
        ctx.layers?.remove(STEP_LAYER);
        el.removeEventListener('click', onClick);
        search.removeEventListener('input', onSearch);
        search.removeEventListener('keydown', onKey);
    } };
}

registerSettingsPage(PAGE, { title: (path) => PAGES.find((page) => page.path === path)?.title || 'Extensions', mount });
