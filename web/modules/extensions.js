/** Settings › Extensions (docs/DESIGN.md §10 "A section with pages"): what Ouroboros can use beyond its core, as the rows
 * of one page, each opening a level over it: Skills (the installed skills), MCP servers, then the skill catalog's Browse and
 * Sources. Nothing here reads a catalog or starts a server: the rows' answers come from what skills.js has read
 * (`sayExtensions`) and from the passive MCP status read. */

import { fmt } from './i18n.js';
import { refreshStatus, mcpStatusSeen } from './mcp_settings.js';
import { configuredServerCount, mcpServerOn, serverFacts } from './mcp_recovery.js';
import { fluentIcon } from './page_icons.js';
import { registerSettingsPage } from './settings_pages.js';
import { markView, paintStatusMark, statusMarkHtml } from './status_mark.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const PAGE = 'extensions';
const ROWS = [
    { path: 'extensions/skills', title: 'Skills', group: '', glyph: 'hat-graduation' },
    { path: 'tools', title: 'MCP servers', group: '', glyph: 'plug-connected' },
    { path: 'extensions/browse', title: 'Browse', group: 'Skill catalog', glyph: 'globe' },
    { path: 'extensions/sources', title: 'Sources', group: 'Skill catalog', glyph: 'link' },
];

/** The MCP servers row's answer from the passive status read (`GET /api/mcp/status`): what stopped first, then how many are
 *  on (a server whose configuration could not be loaded has no runtime facts and is not) and the rest (serverFacts). */
export function mcpServersAnswer(tools) {
    if (tools === null) return { text: fmt('Not checked'), owner: false };
    if (!tools || typeof tools !== 'object') return null;
    if (tools.enabled === false) return { text: fmt('Off'), owner: false };
    if (tools.sdk_available === false) return { text: fmt('MCP client unavailable'), owner: false };
    const servers = Array.isArray(tools.servers) ? tools.servers : [];
    if (!servers.length) return { text: fmt('None yet'), owner: false };
    const words = fmt('{on} of {n} on', { on: servers.filter(mcpServerOn).length, n: configuredServerCount(servers) });
    const { owner, stopped, rest } = serverFacts(servers, 'brief');  // two short lines: a long name must not push the state off
    return { text: [stopped, words, ...rest].filter(Boolean).join(' · '), owner };
}

/** The Skills row's answer: how many are installed and how many wait for the owner (the Needs you filter's count). */
export function installedAnswer({ installed = null, needs = 0 } = {}) {
    if (!Number.isFinite(installed)) return null;
    if (!installed) return { text: fmt('None yet'), owner: false };
    const words = fmt('{n} installed', { n: installed });
    return { text: needs ? `${words} · ${fmt(needs === 1 ? '{n} needs you' : '{n} need you', { n: needs })}` : words, owner: needs > 0 };
}

function readAnswer(answer, failed) {
    if (!failed) return answer;
    return { text: answer ? fmt('Last known: {answer}', { answer: answer.text }) : fmt('Could not read'), owner: false };
}

function rowHtml(row) {
    return `<button type="button" class="section-row" data-extensions-open="${escapeHtml(row.path)}" data-section-out>`
        + `<span class="section-row-glyph" aria-hidden="true">${fluentIcon(row.glyph, 18)}</span>`
        + `<span class="section-row-words"><span class="section-row-title">${escapeHtml(row.title)}</span>`
        + '<span class="section-row-answer" data-extensions-answer data-i18n-skip></span></span>'
        + `<span class="section-row-end" aria-hidden="true">${statusMarkHtml('extensions-mark')}${fluentIcon('chevron-right', 14, 'regular')}</span></button>`;
}

let skills = { facts: () => ({}), shown: () => {} };  // what skills.js says of its three pages
let page = null;                                        // the page while it is mounted: `{ el, ctx }`

/** `facts()` answers `{ installed, needs, working, sources }` with a failure flag for each listing (`installedFailed`,
 *  `sourcesFailed`); `shown()` hears the page come on screen, when these are worth reading. */
export function sayExtensions(source) {
    skills = source;
    paintExtensions();
}

export const extensionsOnScreen = () => Boolean(page?.ctx.onScreen(PAGE));

export function paintExtensions() {
    if (!page) return;
    const read = skills.facts();
    const sources = Number.isFinite(read.sources) ? { text: fmt('{n} connected', { n: read.sources }), owner: false } : null;
    const answers = { 'extensions/skills': readAnswer(installedAnswer(read), read.installedFailed),
        tools: mcpServersAnswer(mcpStatusSeen()), 'extensions/sources': readAnswer(sources, read.sourcesFailed) };
    for (const row of page.el.querySelectorAll('[data-extensions-open]')) {
        const answer = answers[row.dataset.extensionsOpen], words = row.querySelector('[data-extensions-answer]'), text = answer?.text || '';
        if (words.textContent !== text) words.textContent = text;
        const working = row.dataset.extensionsOpen === 'extensions/skills' && !read.installedFailed && read.working;
        paintStatusMark(row.querySelector('.extensions-mark'), markView({ mark: working ? 'moving' : 'none', owner: Boolean(answer?.owner) }));
    }
}

function mount(el, { ctx }) {
    page = { el, ctx };
    const mine = page;
    el.innerHTML = [...new Set(ROWS.map((row) => row.group))].map((group) => '<section class="section-group">'
        + `${group ? `<h3 class="section-group-title">${escapeHtml(group)}</h3>` : ''}<div class="ui-card section-rows">`
        + `${ROWS.filter((row) => row.group === group).map(rowHtml).join('')}</div></section>`).join('');
    const onClick = (event) => {
        const row = event.target.closest?.('[data-extensions-open]');
        if (row) ctx.openSettings(row.dataset.extensionsOpen, { opener: row });
    };
    const onShown = ({ detail }) => {
        if (detail?.path !== PAGE) return;
        paintExtensions();
        void refreshStatus({ join: true });
        if (!detail.passive) skills.shown();  // skills.js hears the tab's return and the socket itself
    };
    el.addEventListener('click', onClick);
    const listeners = [['ouro:settings-page-shown', onShown], ['ouro:mcp-status-updated', paintExtensions], ['ouro:language-changed', paintExtensions]];
    listeners.forEach(([type, hear]) => window.addEventListener(type, hear));
    paintExtensions();
    return { unmount() {
        if (page === mine) page = null;
        el.removeEventListener('click', onClick);
        listeners.forEach(([type, hear]) => window.removeEventListener(type, hear));
    } };
}

registerSettingsPage(PAGE, { title: (path) => ROWS.find((row) => row.path === path)?.title || 'Extensions', mount });
