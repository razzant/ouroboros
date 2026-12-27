/** Settings › Claudexor engines, a page of its own beside Accounts and keys (docs/DESIGN.md "Claudexor engines"): This Mac (Built-in, with the local engine's state as Accounts reads it), a head per saved server engine with
 * what this Mac last observed and who is signed in there (no host is checked), the engines planned and not built yet as
 * Soon rows (another engine on this Mac, your other Ouroboros's), Add engine in the list's head, and `Default engine for
 * agents` (OUROBOROS_NEW_SESSIONS_COMPUTER) as its own strip under the order sentence. `engines/<name>` and
 * `engines/new`, an engine's page and Add engine, are settings_engine_connections.js's. */
import { apiClient } from './api_client.js';
import { computersLead, LOCAL, NEW_SESSIONS_KEY, ORDER_SENTENCE, THIS_COMPUTER, isLocal } from './computers.js';
import { controlIcon } from './page_icons.js';
import { ENGINE_CONNECTIONS_KEY, engineDetails, computerHeads, engineConnectionRows, enginePath, engineTitle,
    mountEnginePage, parseEnginePath, readComputerFacts, removedOwedLine } from './settings_engine_connections.js';
import { DAEMON_STATES_STOPPED, claudexorStatus, enginePhase } from './claudexor_status_store.js';
import { daemonAnswered } from './harness_accounts.js';
import { fmt } from './i18n.js';
import { commitSetting, doorSign, outcomeLine } from './settings_controls.js';
import { registerSettingsPage } from './settings_pages.js';
import { HAND_WRITTEN } from './settings_rows.js';
import { revealNewRow } from './ui_helpers.js';
import { setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const glyphHtml = (name) => `<span class="settings-head-glyph" aria-hidden="true">${controlIcon(isLocal(name) ? 'monitor' : 'server', 16)}</span>`;
const chipHtml = (chip) => (chip ? `<span class="ui-chip settings-chip" data-tone="${chip.tone}">${escapeHtml(chip.text)}</span>` : '');

/* ---- The card ------------------------------------------------------------------------------------------ */

const DEFAULT_ROW = HAND_WRITTEN.find((row) => row.id === NEW_SESSIONS_KEY) || { id: NEW_SESSIONS_KEY, keys: [NEW_SESSIONS_KEY], name: 'Default engine for agents' };

/** The page: its lead, the engines' card (Add engine in its head), then the default strip in a card of its own. */
function listHtml() {
    return `<p class="settings-page-lead" data-computers-lead>${escapeHtml(computersLead())}</p>
        <section class="ui-card settings-card" data-setting-row="${ENGINE_CONNECTIONS_KEY}" data-computers>
            <div class="settings-card-head"><h3 class="settings-card-title">Engines</h3>
                <span class="ui-result" data-engine-result role="status" aria-live="polite"></span>
                <button type="button" class="btn btn-default btn-sm" data-open-path="${enginePath()}">Add engine</button></div>
            <p class="settings-card-note" data-engine-owed data-tone="warn" hidden></p>
            <div class="settings-rows" data-engine-rows></div>
            <details class="ui-disclosure" data-engine-more><summary>More: what runs where</summary><p class="settings-card-note" data-computers-more>${escapeHtml(engineDetails())}</p></details>
        </section>
        <section class="ui-card settings-card" data-computers-default hidden></section>`;
}

/** This Mac's word from the shared Claudexor status (the store Accounts reads; `asked`: it was read or is being read).
 *  Ready only when the local engine answered and serves product work; otherwise what that read says. */
export function localEngineWords(payload, { asked = false } = {}) {
    const daemon = payload?.daemon || {};
    const runtime = String(daemon.runtime?.state || '');
    if (!asked) return 'Built-in · Not checked yet';
    if (daemon.ownership_problem) return 'Built-in · Not managed here';
    if (runtime === 'installing') return 'Built-in · Preparing';
    if (runtime === 'error') return 'Built-in · Needs repair';
    if (enginePhase(payload) === 'recovers') return 'Built-in · Recovering';
    if (daemonAnswered(payload)) return 'Built-in · Ready';
    if (enginePhase(payload) === 'silent') return 'Built-in · Not answering';
    if (daemon.state === 'not_provisioned') return 'Built-in · Not set up';
    if (DAEMON_STATES_STOPPED.includes(String(daemon.state || ''))) return 'Built-in · Not running';
    return 'Built-in · Status unknown';
}

const localHeadHtml = (words) => `<div class="ui-row settings-head" data-computer-local>
        ${glyphHtml(LOCAL)}<span class="settings-head-open"><span class="ui-row-title">${THIS_COMPUTER}</span>
        <span class="ui-row-meta" data-computer-local-meta>${escapeHtml(words)}</span></span></div>`;

/** Engines shown but not built yet: read in full, inactive, never a door. */
export const SOON_ENGINES = Object.freeze([
    { key: 'claudexor-app', title: 'Claudexor app', meta: 'Another engine on this computer, with its own sign-ins' },
    { key: 'your-ouroboros', title: 'Your other Ouroboros', meta: 'Its engine, over your link in Circles' },
]);
const soonHtml = () => SOON_ENGINES.map((soon) => `<div class="ui-row settings-head" data-engine-soon aria-disabled="true">
        ${glyphHtml(soon.key)}<span class="settings-head-open"><span class="ui-row-title settings-head-soon">${escapeHtml(soon.title)}<span class="ui-chip settings-chip" data-tone="neutral">Soon</span></span>
        <span class="ui-row-meta">${escapeHtml(soon.meta)}</span></span></div>`).join('');

const headHtml = (head) => `<div class="ui-row settings-head" data-entry-id="engine:${escapeHtml(head.name)}" data-engine-name="${escapeHtml(head.name)}" data-open-path="${escapeHtml(head.path)}">
        ${glyphHtml(head.name)}
        <button type="button" class="settings-head-open ui-hit-area" data-entry-open>
            <span class="ui-row-title" data-i18n-skip>${escapeHtml(head.title)}${chipHtml(head.chip)}</span>
            <span class="ui-row-meta">${escapeHtml(head.meta)}</span>
        </button>
        <div class="ui-row-actions">${doorSign()}</div>
    </div>`;

/** "Default engine for agents": This Mac and each trusted engine, the saved default chosen; a saved default no engine
 *  has any more stays chosen and says so. */
export function defaultChoices(settings = {}) {
    const saved = String(settings?.[NEW_SESSIONS_KEY] || '');
    const rows = engineConnectionRows(settings?.[ENGINE_CONNECTIONS_KEY]).filter((row) => row.name && row.trusted === true);
    const choices = [{ value: LOCAL, label: THIS_COMPUTER }, ...rows.map((row) => ({ value: row.name, label: row.label || row.name }))];
    if (!isLocal(saved) && !choices.some((choice) => choice.value === saved)) choices.push({ value: saved, label: `${saved} · needs your trust` });
    return { saved: isLocal(saved) ? LOCAL : saved, choices };
}

function defaultRowHtml(settings) {
    const { saved, choices } = defaultChoices(settings);
    return `<div class="ui-row settings-row" data-setting-row="${NEW_SESSIONS_KEY}" data-kind="strip" data-wide>
        <p class="ui-row-title" id="computers-default-name">${escapeHtml(DEFAULT_ROW.name)}</p>
        <div class="ui-row-meta"><span id="computers-default-meta">${escapeHtml(ORDER_SENTENCE)}</span></div>
        <div class="ui-row-actions"><div class="ui-segment-group" role="radiogroup" aria-labelledby="computers-default-name" aria-describedby="computers-default-meta">${choices.map((choice) =>
        `<button type="button" class="ui-segment${choice.value === saved ? ' active' : ''}" role="radio" aria-checked="${choice.value === saved}" data-computer-default="${escapeHtml(choice.value)}" data-i18n-skip>${escapeHtml(choice.label)}</button>`).join('')}</div></div>
        <span class="ui-result settings-row-result" data-computers-default-result role="status" aria-live="polite"></span></div>`;
}

/**
 * The list's painter inside the mounted Claudexor engines page (`card`: the page body `listHtml` drew). `paint(settings)`
 * draws from the settings read; `read()` reads what this Mac observed and who is signed in where (no host is checked);
 * `say(note, added, warning)` says what a computer's page did, the head it added taking the caret.
 */
export function createComputersList(card, { api = apiClient, reread = () => {} } = {}) {
    const find = (selector) => card.querySelector(selector);
    let settings = null;
    let facts = { connections: null, catalogs: new Map() };
    let read = false;
    let reveal = '';
    let saving = false;
    let gone = false;
    let local = localEngineWords(null);  // This Mac's word, from the status the Accounts list reads (`paintLocal`)
    const drawn = { heads: '', strip: '' };
    function paint(next = settings) {
        settings = next;
        if (!settings || gone) return;
        const heads = computerHeads(settings, read ? (facts.connections ?? engineConnectionRows(settings[ENGINE_CONNECTIONS_KEY])
            .map((row) => ({ name: row.name, observation: { state: 'unread' }, owed_stops: null }))) : null, facts.catalogs);
        const html = localHeadHtml(local) + heads.map(headHtml).join('') + soonHtml();
        if (drawn.heads !== html) find('[data-engine-rows]').innerHTML = drawn.heads = html;
        const strip = heads.some((head) => head.trusted) || !isLocal(settings[NEW_SESSIONS_KEY])
            ? `<div class="settings-rows">${defaultRowHtml(settings)}</div>` : '';
        const host = find('[data-computers-default]');
        if (drawn.strip !== strip && !saving) { host.innerHTML = drawn.strip = strip; host.hidden = !strip; }
        const owed = removedOwedLine(facts.connections || []);
        Object.assign(find('[data-engine-owed]'), { textContent: owed, hidden: !owed });
        const added = reveal && [...find('[data-engine-rows]').querySelectorAll('[data-engine-name]')].find((node) => node.dataset.engineName === reveal);
        if (added) { reveal = ''; revealNewRow(added, added.querySelector('[data-entry-open]')); }
    }
    async function choose(button) {
        const value = button.dataset.computerDefault;
        if (saving || button.getAttribute('aria-checked') === 'true') return;
        saving = true;
        const before = [...card.querySelectorAll('[data-computer-default]')];
        before.forEach((node) => { const on = node === button; node.classList.toggle('active', on); node.setAttribute('aria-checked', String(on)); });
        const outcome = await commitSetting(DEFAULT_ROW, value === LOCAL ? '' : value);
        saving = false;
        if (gone) return;
        const line = outcomeLine(DEFAULT_ROW, outcome);
        drawn.strip = '';
        reread();
        if (line && line.tone !== 'ok') setResult(find('[data-computers-default-result]'), { text: line.text, tone: line.tone });
    }
    const onClick = (event) => {
        const button = event.target?.closest?.('[data-computer-default]');
        if (button && card.contains(button)) void choose(button);
    };
    card.addEventListener('click', onClick);
    return {
        paint,
        async read() {
            const answer = await readComputerFacts({ api });
            if (gone) return;
            facts = answer;
            read = true;
            // The listing named this computer (`adoptListing`): the words drawn before it say it now.
            for (const [selector, words] of [['[data-computers-lead]', computersLead()], ['[data-computers-more]', engineDetails()]]) {
                const node = find(selector);
                if (node) node.textContent = words;
            }
            paint();
        },
        /** The local engine's status as the shared accounts store last read it. */
        paintLocal(payload, { asked = false } = {}) {
            const words = localEngineWords(payload, { asked });
            if (words === local) return;
            local = words;
            paint();
        },
        say(note, added = '', warning = '') {
            reveal = added;
            setResult(find('[data-engine-result]'), warning ? { text: fmt('{note} {warning}', { note, warning }), tone: 'warn' } : { text: note, tone: 'ok' });
        },
        dispose() { gone = true; card.removeEventListener('click', onClick); },
    };
}

/* ---- The page family: `engines`, `engines/<name>`, `engines/new` ---- */

let list = null;  // the mounted list: an engine's page says there what it connected or removed

function mountList(container, { ctx = {} }) {
    const store = claudexorStatus;
    container.innerHTML = listHtml();
    const computers = createComputersList(container, { reread: () => void read() });
    let gone = false;
    async function read() {
        const document = await Promise.resolve().then(() => ctx.readSettings()).catch(() => null);
        if (gone) return;
        if (document) computers.paint(document); else computers.paint();
    }
    // This Mac's word from the shared accounts store as it stands, none from a lost status: a subscriber that is never
    // a visible surface arms no poll and asks the engine nothing.
    const paintLocal = (view = {}) => computers.paintLocal((!store.error && (view.snapshot || store.snapshot)) || {},
        { asked: Boolean(store.everSettled || store.loading) });
    const offStore = store.subscribe(paintLocal, { visible: () => false });
    const onClick = (event) => {
        const door = event.target?.closest?.('[data-open-path]');
        if (door && container.contains(door)) ctx.openSettings?.(door.dataset.openPath, { opener: event.target.closest?.('button') || door });
    };
    // The settings and what this Mac observed of each engine are read when the list is shown, as the shell says it is.
    const onShown = (event) => { if (event.detail?.path === 'engines') { void read(); void computers.read(); } };
    const win = globalThis.window;
    container.addEventListener('click', onClick);
    win?.addEventListener?.('ouro:settings-page-shown', onShown);
    paintLocal();
    const mine = list = computers;
    return { unmount() {
        gone = true;
        if (list === mine) list = null;
        offStore();
        computers.dispose();
        container.removeEventListener('click', onClick);
        win?.removeEventListener?.('ouro:settings-page-shown', onShown);
    } };
}

/** An engine's page tells the list what it connected or removed, and returns there. */
const backToList = (ctx) => (note, added = '', warning = '') => {
    ctx.openSettings?.('engines');
    list?.say(note, added, warning);
};

function mount(container, { path, ctx = {} }) {
    if (path === 'engines') return mountList(container, { ctx });
    // Back needs the disposer before any read can draw. The engine page titles itself through setLiteralTitle.
    if (parseEnginePath(path)) return mountEnginePage(container, { path, ctx, left: backToList(ctx) });
    container.innerHTML = '<p class="settings-page-lead">No engine has this name.</p>';
    return null;
}

registerSettingsPage('engines', { title: (path) => (path === 'engines' ? 'Claudexor engines' : engineTitle(path)), mount });
