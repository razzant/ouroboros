/** The page registry (docs/DESIGN.md "Settings") and the addresses of its pages: the shell that opens them (settings.js,
 * over the levels of section_levels.js) draws every page's title and Back.
 *
 * A page module registers its family once, when it is imported: `prefix` is the first part of a Settings path
 * (`agents` serves `agents`, `agents/<id>` and `agents/new`), `title` a string or `(path) => string`, and
 * `mount(container, { path, row, ctx })` renders the body for that path and may return `{ unmount() }`. The shell
 * imports the page modules; a path no page serves opens the home with the path's last word searched.
 * `exists(path)` may verify a dynamic address before restoring it from device memory. Without it the registered
 * page and its children are trusted at landing. `revealRow(node, { focus })` may finish a live row landing itself, and
 * takes the focus only where `focus` says so. */

import { HAND_WRITTEN } from './settings_rows.js';

const PAGES = new Map();

export function registerSettingsPage(prefix, { title, mount, exists, revealRow } = {}) {
    const key = String(prefix || '').trim();
    if (!key || typeof mount !== 'function') throw new TypeError('registerSettingsPage: a prefix and a mount');
    PAGES.set(key, { prefix: key, title, mount, exists, revealRow });
}

/** The page registered under the longest prefix of `path`, whole parts only (`agents` serves `agents/a1`, never
 * `agentsx`); null when none does. */
export function settingsPageFor(path) {
    const target = String(path || '');
    let best = null;
    for (const page of PAGES.values()) {
        const serves = target === page.prefix || target.startsWith(`${page.prefix}/`);
        if (serves && (!best || page.prefix.length > best.prefix.length)) best = page;
    }
    return best;
}

// Addresses that moved, as links, events, skills and bookmarks still say them. Extensions was a place of its own, `skills`:
// its first page is `extensions` now, its skill views lie over it, and its other pages keep the addresses they always had.
const MOVED = new Map([['page:skills', 'extensions'], ['skills:', 'extensions'], ['installed', 'extensions/skills'],
    ['browse', 'extensions/browse'], ['sources', 'extensions/sources']]);

/** Where `path` stands now: asked first of every address, before it is taken for a door or a page. `row` is the row it was
 *  asked for: the global tool timeout lived beside the servers' own wait, the engines' rows and pages under Accounts. */
export function settingsAddress(path, row = '') {
    const target = String(path || '').replace(/^skills:(?=.)/, '');
    if (target === 'tools' && row === 'OUROBOROS_TOOL_TIMEOUT_SEC') return 'computer/advanced';
    if (target === 'accounts' && HAND_WRITTEN.some((each) => each.id === row && each.page === 'engines')) return 'engines';
    return MOVED.get(target) || target.replace(/^accounts\/engine(?=\/|$)/, 'engines');
}

// What the pages of Extensions with addresses of their own lie over: the page itself, then one of its entries. A server's
// settings lie over the page of its service, Add's form over the list of servers.
const OVER = new Map([['tools', ['extensions', (id) => (id.startsWith('+') ? 'tools' : `extensions/server/${id}`)]],
    ['skill', ['extensions', () => 'extensions/skills']], ['skill-sources', ['extensions/sources']]]);

/** The page an address lies over when nothing else opened it: by its first part, any other page's own (`accounts/codex`
 *  over `accounts`); '' for a page of Settings' list. */
export function settingsParent(path) {
    const [head, entry] = String(path || '').split('/'), over = OVER.get(head);
    return over ? (entry ? over[1](entry) : over[0]) : entry ? head : '';
}

/** The page of Settings' list that `path` belongs to. */
export function settingsRoot(path) {
    const over = settingsParent(path);
    return over ? settingsRoot(over) : String(path || '');
}

/** A door that leaves Settings: a Dashboard tab, another place, Main (`dashboard:costs`, `page:circles`, `main:context`). */
export const isDoorId = (path) => /^(dashboard|page|main):/.test(String(path || ''));

/** Of these, a door into a conversation: it alone closes the window over the rooms and wears ↗. One to another place
 *  changes what the same window shows, and wears the chevron of any row that opens a page. */
export const leadsToRoom = (path) => /^main:/.test(String(path || ''));

/** The arrow's destination in words for a reader; an internal row already names its own page. */
export function settingsDoorName(name, to) {
    const section = String(to).startsWith('dashboard:') ? 'Dashboard' : String(to).startsWith('main:') ? 'Main' : '';
    return section ? `${name}, ${section}` : name;
}

/** The registered prefixes, for search and the tests that walk every page. */
export function settingsPagePrefixes() {
    return [...PAGES.keys()];
}
