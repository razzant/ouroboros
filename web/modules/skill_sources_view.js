// Extensions › Sources (UX §6, boards B3, B4, B9): where skills come from and how
// much each place is trusted. Rows are equivalent (no row is heavier for being
// first or official); the trust value on the right is the setting the owner
// chose once, the health sentence in the meta line is live evidence — two axes,
// never merged. Changing a row's trust never rewrites what is already installed.
import { bindMenu } from './ui_interactions.js';
import { doorSignHtml, SHELL_ICONS } from './page_icons.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { skillSourcesApi } from './api_client.js';
import { fmt } from './i18n.js';
import { isBuiltIn } from './skill_card_renderer.js';
import {
    openAddSourceDialog, openFirstStartDialog, openRemoveSourceDialog, openRenameSourceDialog, openTrustDialog, sourceProblemsHtml,
} from './skill_dialogs.js';
import { captureQuestionPlace } from './confirm_dialog.js';
import {
    authored, buttonHtml, chipHtml, isOwnSource, officialMarkHtml, plural, relativeAge, sourceAboutText, sourceAddressText,
    sourceWords, statusHtml, trayHtml, trustValueText,
} from './skill_presentation.js';

/**
 * Health of one source as a status sentence (dot + words): the host's read state
 * (ready | reading | error | search) with the age of the list it has.
 */
export function sourceHealthHtml(source, health) {
    if (source.kind === 'builtin') return '';  // it ships with the app: nothing is read
    if (!health?.state) return source.kind === 'registry' ? statusHtml('read when chosen or searched', 'muted') : statusHtml('not read yet', 'muted');
    const age = relativeAge(health.last_read_at);
    if (health.state === 'reading' || (health.refreshing && health.state !== 'error')) {
        return statusHtml(age ? `reading… (list from ${escapeHtml(age)})` : 'reading…', 'muted', { work: true });
    }
    if (health.state === 'error' || health.error) {
        const said = fmt(health.state === 'ready' && age ? 'couldn’t be read: {error} — showing the list from {age}' : 'couldn’t be read: {error}',
            { error: health.error || { own: 'no answer' }, age: { own: age } });
        return `${statusHtml(escapeHtml(said), 'warn')} ${buttonHtml('Try again', { tone: 'ghost', attrs: `data-source-action="refresh" data-source-id="${escapeHtml(source.id)}"` })}`;
    }
    if (source.kind === 'registry' || health.state === 'search') return statusHtml('read when chosen or searched', 'muted');
    return statusHtml(age ? `read ${escapeHtml(age)}` : 'read', 'muted');
}

/** Hub rows still waiting for the owner's one-time confirmation of their suggested trust. */
export const unconfirmedHubRows = (sources = []) => sources.filter((source) => source.kind === 'hub' && source.confirmed === false);

/** A source row's facts line: its address, the count of a list read for it, then its health sentence. */
function sourceFactsHtml(source, { items = null, health = null, installed = null } = {}) {
    const meta = [];
    const state = health || source;
    const address = sourceAddressText(source);
    if (address) meta.push(authored(address));
    // A count is a fact of a list read for this source: Built in counts what is installed, any other source what its own
    // catalogue read answered (0 when it answered empty). Unknown, it is never 0: the health sentence says the list is
    // unread, or, where that sentence reads as read, "count not read" says it once.
    if (source.kind === 'builtin' ? installed !== null : health?.state === 'ready' && Array.isArray(items)) {
        const authors = source.kind === 'builtin' ? 0 : new Set(items.map((item) => item.owner).filter(Boolean)).size;
        meta.push(source.kind === 'builtin' ? `${installed} installed`
            : `${plural(items.length, 'skill')}${source.kind === 'hub' && source.part !== 'official' && authors > 1 ? ` by ${plural(authors, 'author')}` : ''}`);
    } else if (source.kind === 'builtin' || (source.kind !== 'registry' && state.state === 'ready' && !state.error && !state.refreshing)) {
        meta.push('count not read');
    }
    const healthHtml = sourceHealthHtml(source, state);
    if (healthHtml) meta.push(healthHtml);
    return meta.join(' · ');
}

/**
 * One source row: name and marks, trust value and ⋯, about and meta (DESIGN §6 row anatomy).
 * `health` is the catalog read's state of this source; without it the row's own state is used. `items` is the list
 * that read answered for it (null before one answered), `installed` the built-in skills installed here (null unread).
 */
export function renderSourceRow(source, { items = null, health = null, installed = null } = {}) {
    const id = escapeHtml(source.id);
    const marks = [
        source.kind === 'hub' && source.part === 'official' ? officialMarkHtml({ sourceId: source.id }) : '',  // this row's own mark
        source.kind === 'local' ? chipHtml('Folder', 'neutral') : '',
        // A row a build's settings supply (B9) — only when the host marks it so.
        source.managed ? chipHtml('Set by your organization', 'neutral') : '',
    ].join('');
    const state = health || source;
    const suggested = source.confirmed === false;
    const name = sourceWords(source.name), more = escapeHtml(fmt('More actions for {source}', { source: name }));
    const setting = `${trustValueText(source)}${suggested ? ' (suggested)' : ''}`;
    return `<div class="skills-source-row" data-source-row="${id}">
        <div class="skills-source-main"><strong${isOwnSource(source.name) ? '' : ' data-i18n-authored'}>${escapeHtml(source.name)}</strong>${marks}</div>
        <div class="skills-source-actions">
            <button type="button" class="skills-trust-value${suggested ? ' is-suggested' : ''} ui-hit-area" data-source-action="trust" data-source-id="${id}" aria-label="${escapeHtml(fmt('{source}: {setting}. Change', { source: name, setting: { own: setting } }))}">${escapeHtml(setting)}${doorSignHtml()}</button>
            <div class="skills-card-menu"><button type="button" class="btn btn-ghost btn-sm skills-card-menu-trigger" aria-label="${more}" title="${more}" aria-haspopup="menu" aria-expanded="false" data-source-menu="${id}">${SHELL_ICONS.more}</button></div>
        </div>
        <div class="skills-source-meta">
            <div class="skills-source-about">${escapeHtml(sourceAboutText(source))}</div>
            <div class="skills-source-facts">${sourceFactsHtml(source, { items, health, installed })}</div>
            ${sourceProblemsHtml(Array.isArray(state.problems) ? state.problems : [])}
        </div>
    </div>`;
}

/** A saved source this version cannot use, with its reason: it is kept, used for nothing, and Remove takes it out. */
const unusableRowHtml = (source) => `<div class="skills-source-row" data-source-row="${escapeHtml(source.id)}">
        <div class="skills-source-main"><strong${source.id === '#list' ? '' : ' data-i18n-authored'}>${escapeHtml(source.name)}</strong></div>
        <div class="skills-source-actions">${buttonHtml(source.id === '#list' ? 'Use defaults…' : 'Remove…', { attrs: `data-source-action="remove" data-source-id="${escapeHtml(source.id)}"` })}</div>
        <div class="skills-source-meta"><div class="skills-source-about" data-i18n-authored>${escapeHtml(source.error)}</div></div>
    </div>`;

/**
 * Mount the Sources view. `host` = { sources(options), sourceSnapshot(): { rows, error, problem, unusable }, sourceSuggestions(),
 *   catalog({refresh}), installedSkills(): rows|null, reloadAll(): Promise, toast(msg, tone, options), showMadeHere(),
 *   openSettings(path, options) }.
 */
export function createSkillSources({ pane, host, api = skillSourcesApi, readView }) {
    let catalog = null;
    let destroyed = false;
    let generation = 0;
    let activeMenu = null;
    const sourceRows = () => host.sourceSnapshot().rows || [];

    const itemsBySource = () => {
        const map = new Map();
        for (const item of Array.isArray(catalog?.items) ? catalog.items : []) {
            if (!map.has(item.source_id)) map.set(item.source_id, []);
            map.get(item.source_id).push(item);
        }
        return map;
    };
    const healthById = () => new Map((catalog?.sources || []).map((health) => [health.id, health]));
    // How many skills a source's own catalogue read listed; null while that read has not answered for it.
    const listedCount = (id) => (healthById().get(id)?.state === 'ready' ? (itemsBySource().get(id) || []).length : null);
    const builtInInstalled = () => host.installedSkills()?.filter(isBuiltIn).length ?? null;
    const installedFrom = (id) => (host.installedSkills() || []).filter((row) => row?.install?.source?.id === id).map((row) => row.name);

    function paintMadeHereCopy() {
        const copy = pane.querySelector('[data-source-made-copy]');
        if (!copy) return;
        const madeHere = host.installedSkills()?.filter((row) => !row.install && ['external', 'self_authored'].includes(String(row.source || ''))).length;
        const words = madeHere === undefined ? fmt('Skills made on this computer don’t come from a source.')
            : fmt('Skills made on this computer ({n}) don’t come from a source.', { n: madeHere });
        if (copy.textContent !== words) copy.textContent = words;
    }

    function render() {
        if (destroyed) return;
        const { rows, error, problem, unusable = [] } = host.sourceSnapshot();
        const sources = rows || [];
        const summary = error ? statusHtml(escapeHtml(fmt('couldn’t be read: {error}', { error: error.message || error })), 'danger')
            : rows ? statusHtml(`${plural(sources.length, 'source')} connected`, 'muted') : '';
        // Keep the footer's navigation controls mounted: a jump's return may hold one during a Sources read.
        if (!pane.querySelector('.skills-sources-card')) pane.innerHTML = `
            <section class="ui-card skills-card skills-sources-card"></section>
            <div class="skills-sources-foot">
                <p><span data-source-made-copy data-i18n-skip></span> <button type="button" class="skills-link-quiet ui-hit-area" data-source-action="made_here">Publish one to share it${doorSignHtml()}</button></p>
                <p>Automatic keys for skills that may run: <button type="button" class="skills-link-quiet ui-hit-area" data-source-action="auto_grant">Permissions and checks${doorSignHtml(true)}</button></p>
                <p>The skills folder on this computer and the ClawHub address: <button type="button" class="skills-link-quiet ui-hit-area" data-source-action="skill_sources">Skill sources${doorSignHtml()}</button></p>
            </div>`;
        const card = pane.querySelector('.skills-sources-card');
        const active = document.activeElement;
        const focused = card.contains(active) ? active?.closest('[data-source-action], [data-source-menu], [data-official-mark]') : null;
        const items = itemsBySource();
        const health = healthById();
        const installed = builtInInstalled();
        paintMadeHereCopy();
        const pendingRows = unconfirmedHubRows(sources);
        card.innerHTML = `
                <div class="skills-sources-head">
                    <div class="skills-sources-id"><h3>Sources</h3>${summary}</div>
                    ${buttonHtml('Add source', { attrs: 'data-source-action="add"' })}
                </div>
                <p class="skills-sources-copy">Skills come from these sources. For each one you chose once whether its skills install without review or are reviewed first.</p>
                ${problem ? trayHtml({ sentence: escapeHtml(problem) }) : ''}
                ${pendingRows.length ? trayHtml({ sentence: 'Confirm how skills from the Ouroboros hub install. Suggested choices are shown until you do.',
                    actions: buttonHtml('Confirm…', { tone: 'primary', attrs: 'data-source-action="first_start"' }) }) : ''}
                <div class="skills-source-rows">${sources.map((source) => renderSourceRow(source, { items: catalog ? items.get(source.id) || [] : null,
                    health: health.get(source.id), installed })).join('')}${unusable.map(unusableRowHtml).join('')}</div>`;
        // A row drawn again keeps focus on its current control, not an old one.
        if (focused) {
            const target = [...pane.querySelectorAll('[data-source-action], [data-source-menu], [data-official-mark]')].find((node) =>
                ['sourceAction', 'sourceId', 'sourceMenu', 'officialSource'].every((key) => node.dataset[key] === focused.dataset[key]));
            (target || pane.querySelector('[data-source-action="add"]'))?.focus({ preventScroll: true });
        }
    }

    // The installed list moved: only what counts it is painted again (Built in's facts, the footer's sentence), so every
    // row stays mounted and an open row menu keeps its ⋯.
    function repaintInstalledCounts() {
        if (destroyed) return;
        paintMadeHereCopy();
        const installed = builtInInstalled();
        for (const row of pane.querySelectorAll('[data-source-row]')) {
            const source = sourceRows().find((item) => item.id === row.dataset.sourceRow);
            const facts = source?.kind === 'builtin' ? row.querySelector('.skills-source-facts') : null;
            const words = facts ? sourceFactsHtml(source, { installed }) : '';
            if (facts && facts.innerHTML !== words) facts.innerHTML = words;
        }
    }

    async function readCatalog({ refresh = false } = {}) {
        const current = ++generation;
        const read = await host.catalog({ refresh }).catch(() => null);
        if (destroyed || current !== generation || !read || read === catalog) return;
        catalog = read;
        render();
    }

    async function load({ refresh = false } = {}) {
        render();
        await Promise.all([host.sources({ fresh: true, replace: refresh }).catch(() => null), readCatalog({ refresh })]);
    }

    async function afterChange(message) {
        await host.reloadAll();
        await readCatalog();
        if (message) host.toast(message, 'ok');
    }

    async function confirmFirstStart(canOpen = captureQuestionPlace(readView)) {
        if (!catalog) await readCatalog();
        const rows = unconfirmedHubRows(sourceRows());
        if (!rows.length || destroyed || !canOpen()) return;
        // A count only from this source's own read list; unread, the words stand without a number.
        const counted = (id) => (listedCount(id) === null ? 'Skills' : plural(listedCount(id), 'skill'));
        const choice = await openFirstStartDialog(rows.map((row) => ({
            id: row.id, name: row.name, trust: row.trust,
            markHtml: row.part === 'official' ? officialMarkHtml({ control: false }) : '',
            about: row.part === 'official' ? `${counted(row.id)} marked Official by the maintainer` : `${counted(row.id)} shared by other people`,
        })));
        if (!choice) return;
        for (const [id, trust] of Object.entries(choice)) await api.update(id, { trust, confirmed: true });
        await afterChange('Saved. You can change it any time here.');
    }

    function openMenu(trigger) {
        activeMenu?.close();
        const id = trigger.dataset.sourceMenu;
        const source = sourceRows().find((row) => row.id === id);
        if (!source) return;
        const menu = document.createElement('div');
        menu.className = 'ui-popup skills-card-menu-dialog';
        menu.setAttribute('role', 'menu');
        menu.innerHTML = [
            `<button type="button" role="menuitem" class="skills-menu-item" data-menu-action="refresh">Refresh</button>`,
            `<button type="button" role="menuitem" class="skills-menu-item" data-menu-action="rename">Rename…</button>`,
            source.kind === 'builtin' ? '' : `<button type="button" role="menuitem" class="skills-menu-item" data-menu-action="remove">Remove…</button>`,
        ].join('');
        document.body.appendChild(menu);
        trigger.setAttribute('aria-expanded', 'true');
        const binding = bindMenu(menu, { anchor: trigger, onClose: () => { menu.remove(); trigger.setAttribute('aria-expanded', 'false'); if (activeMenu?.menu === menu) activeMenu = null; } });
        activeMenu = { menu, close: () => binding.close() };
        menu.addEventListener('click', (event) => {
            const item = event.target.closest('[data-menu-action]');
            if (!item) return;
            binding.close({ restoreFocus: true });
            run(item.dataset.menuAction, source).catch((err) => host.toast(fmt('{source}: {error}', { source: source.name, error: err?.message || err }), 'danger'));
        });
    }

    async function run(action, source) {
        if (action === 'refresh') {
            await api.refresh(source.id);
            host.toast(fmt('Reading {source}…', { source: sourceWords(source.name) }), 'muted');
            await afterChange();
        } else if (action === 'rename') {
            const result = await openRenameSourceDialog(source);
            const name = String(result?.value || '').trim();
            if (result?.confirmed && name && name !== source.name) {
                await api.update(source.id, { name });
                await afterChange(fmt('Renamed to {name}.', { name }));
            }
        } else if (action === 'remove') {
            if (await openRemoveSourceDialog(source, installedFrom(source.id)) === true) {
                await api.remove(source.id);
                await afterChange(source.id === '#list' ? 'The default sources are back.' : fmt('{source} removed.', { source: source.name }));
            }
        } else if (action === 'trust') {
            const trust = await openTrustDialog(source, { installedCount: installedFrom(source.id).length });
            if (trust && (trust !== source.trust || source.confirmed === false)) {
                await api.update(source.id, { trust, confirmed: true });
                await afterChange(fmt(trust === 'trusted' ? 'Skills from {source} now install without review.' : 'Skills from {source} are now reviewed first.', { source: sourceWords(source.name) }));
            }
        }
    }

    const onClick = async (event) => {
        const menuTrigger = event.target.closest('[data-source-menu]');
        if (menuTrigger) { openMenu(menuTrigger); return; }
        const target = event.target.closest('[data-source-action]');
        if (!target || target.disabled) return;
        const action = target.dataset.sourceAction;
        const unusable = (host.sourceSnapshot().unusable || []).map((row) => ({ ...row, unusable: true }));
        const source = [...sourceRows(), ...unusable].find((row) => row.id === target.dataset.sourceId);
        try {
            if (action === 'add') {
                const added = await openAddSourceDialog({ api, suggestions: host.sourceSuggestions?.() || [] });
                if (added) await afterChange(added.name ? fmt('{source} added. Its skills are in Browse.', { source: added.name }) : 'The source added. Its skills are in Browse.');
            } else if (action === 'first_start') await confirmFirstStart();
            else if (action === 'made_here') await host.showMadeHere();
            else if (action === 'auto_grant') host.openSettings('permissions', { row: 'OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS', opener: target });
            else if (action === 'skill_sources') host.openSettings('skill-sources', { opener: target });
            else if (source) await run(action, source);
        } catch (err) {
            host.toast(err?.message || String(err), 'danger', { translate: false });  // the host's own words
        }
    };
    pane.addEventListener('click', onClick);
    window.addEventListener('ouro:language-changed', paintMadeHereCopy);
    return {
        show: (options) => load(options),
        refresh: () => load({ refresh: true }),
        repaint: render,
        repaintInstalledCounts,
        confirmFirstStart,
        destroy() {
            destroyed = true;
            activeMenu?.close();
            pane.removeEventListener('click', onClick);
            window.removeEventListener('ouro:language-changed', paintMadeHereCopy);
        },
    };
}
