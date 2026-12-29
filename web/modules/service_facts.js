/** What the pages of connections know and do alike: the sheet (extensions_sheet.js) and a service's own page (service_page.js).
 *  One memory of what was read, joined by connections.js, painted on every page of theirs that stands and heard by the list of
 *  Settings (`onExtensions`). It is read when one of them comes on screen and when something says it changed: no timer, and no
 *  server is asked for its tools because a page opened. Here are also the lines of what is broken, each with its one button,
 *  and the sign-in of a skill's service, opened where it is pressed. The installed skills, with their jobs, their locks and
 *  what waits to be removed, their sign-ins and their acts are skills.js's alone, which lends them (`sayExtensions`). */
import { PLACES_CHANGED_EVENT, readPlaces } from './consciousness_api.js';
import { breakLines, serviceRows, statusPairs } from './connections.js';
import { getContributions } from './contributions.js';
import { getHostModules } from './host_modules.js';
import { tx } from './i18n.js';
import { patchMarkupRows } from './kept_rows.js';
import { askForTools, detailsHtml, reconnect, seenOf } from './mcp_mend.js';
import { mcpStatusSeen, refreshStatus, statusNow } from './mcp_settings.js';
import { controlIcon, doorSignHtml } from './page_icons.js';
import { onSettingsRead, settingsSnapshot } from './settings_controls.js';
import { installedSkillModel } from './skill_card_renderer.js';
import { skillIconHtml } from './skill_presentation.js';
import { mountSkillSignIn } from './skill_sign_in.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const NOTHING = { facts: () => ({ skills: null }), shown() {} };
let lent = NOTHING;                // what skills.js lends: its facts, its acts, and `shown`, which has the listing read
const pages = new Set();           // the pages that stand, each `{ path, ctx, paint, signIn }`
const hearers = new Set();         // who else says something of it
let places, placesFailed = false, settingsFailed = false;
let placesAsked = 0, placesHeard = 0;  // the reads of the chats by their numbers: the last begun, and the last that answered
let mends = new Map();             // the Reconnects of this visit (mcp_mend.js), by the server's id
let pairing = { key: '', done: false };  // the one more read of a status and a saved list that name two revisions
let last = '';                     // the page of Settings shown last, of theirs or not
let told = { path: '', words: '' };  // what another page did to a service, said on the page where the person landed after it
let frame = null;

/** What skills.js says of its pages and lends of a skill's own acts. `facts()`: `skills`, the installed ones as their page has
 *  them (`leaving`: one whose removal waits or is on its way), null until they were read; `signIn`, the status of their sign-ins
 *  (`stale`: it could not be read again); how many `needs` the owner and how many of these are off (`needsOff`), `working`,
 *  `sources`, `catalog`, and a failure flag for each read. `shown()` is asked when a page of connections comes on screen and
 *  `read()` when an act has to know where a skill stands; `readSignIn`, `turn`, `act`, `showSkill`, `browseFor`, `showSide`. */
export function sayExtensions(source) {
    lent = source || NOTHING;
    paintExtensions();
}
export const skillPages = () => lent;
/** Hear that something of it may have changed; answers what stops the hearing. */
export function onExtensions(listener) {
    hearers.add(listener);
    return () => hearers.delete(listener);
}

/** Whether a page of connections is the one on screen: while it is, a changed skill has the listing read again. */
export const extensionsOnScreen = () => [...pages].some(({ path, ctx }) => ctx.onScreen(path));

const list = (value) => (Array.isArray(value) ? value : []);
const token = () => String(settingsSnapshot()?._meta?.tokens?.MCP_SERVERS || '');
// What a skill's card knows of it, its sign-ins aside: the row says those itself.
function look(skill) {
    const model = installedSkillModel(skill, { pageModules: getHostModules()?.pageModuleFacts?.() || {} });
    return { needs: Boolean(model.needs), lock: model.lockReason, busy: model.busy };
}

/** Everything read so far, with the rows and the lines made of it. A service keeps its parts together while one of its skills
 *  waits to be removed; one that would go with that skill has gone already, and no count and no search knows it. */
export function known() {
    const saved = settingsSnapshot()?.MCP_SERVERS, said = lent.facts();
    const facts = { skills: said.skills, servers: Array.isArray(saved) ? saved : null, token: token(), status: mcpStatusSeen(), signIn: said.signIn, places, look };
    const rows = serviceRows(facts).filter((row) => row.places.length || !row.parts.length || row.parts.some((part) => !part.skill?.leaving));
    return { ...facts, said, skills: said.skills?.filter((skill) => !skill.leaving), rows, lines: breakLines(rows, { mends, status: facts.status, token: facts.token }),
        told: told.words, placesAsked, placesHeard };
}

/** Paint every page of connections that stands, once for all that asked before the next frame. */
export function paintExtensions() {
    hearers.forEach((hear) => hear());
    if (frame || !pages.size) return;
    const mine = frame = {};
    const run = () => {
        if (frame !== mine) return;
        frame = null;
        const now = known();
        pair(now);
        pages.forEach((page) => page.paint(now));
    };
    if (globalThis.requestAnimationFrame) requestAnimationFrame(run); else queueMicrotask(run);
}

// A status of another list than the saved one says nothing of these servers (connections.js statusPairs): both are read once
// more, and what still does not agree is said with its Retry (`unreadWords`).
const apart = ({ status, token: saved }) => (statusPairs(status, saved) ? '' : `${saved}|${status.server_list_token}`);
function pair(now) {
    const key = apart(now), page = key && [...pages].find(({ path, ctx }) => ctx.onScreen(path));
    if (pairing.key === key || (key && !page)) return;
    if (!key) { pairing = { key, done: false }; return; }
    const mine = pairing = { key, done: false };
    Promise.all([Promise.resolve(page.ctx.readSettings?.()).catch(() => {}), statusNow()]).then(() => { mine.done = true; paintExtensions(); });
}

// The reads that failed, in words; '' while everything was read or is on its way.
function unreadWords(now) {
    const unpaired = pairing.done && pairing.key === apart(now);
    const failed = [now.said.installedFailed && 'The installed skills could not be read.', now.said.signInFailed && 'The sign-ins could not be read.', placesFailed && 'The chats could not be read.',
        settingsFailed ? 'The MCP server settings could not be read.' : now.servers?.length && (now.status === null || unpaired) && 'MCP status unavailable.'];
    return failed.filter(Boolean).map((words) => tx(words)).join(' ');
}

/** One quiet fact with one way on: a read that failed, with Retry, or the client's own switch over `rows`' servers, with the
 *  page it is on. `{ words, button, retry }`, or null. */
export function noteOf(now, rows = now.rows) {
    const unread = unreadWords(now);
    if (unread) return { words: unread, button: tx('Retry'), retry: true };
    const held = rows.flatMap((row) => row.parts).find((part) => part.kind === 'server' && part.on && ['off', 'missing'].includes(part.waits));
    return held ? { words: tx(held.waits === 'off' ? 'MCP servers are off.' : 'MCP client unavailable.'), button: tx('Open'), retry: false } : null;
}

async function readPlacesNow() {
    if (!extensionsOnScreen()) return;  // read when a page of theirs is shown again
    const mine = ++placesAsked;
    try {
        const read = await readPlaces();
        if (mine === placesAsked) { places = read; placesFailed = false; placesHeard = mine; }
    } catch { if (mine === placesAsked) placesFailed = true; }
    if (mine === placesAsked) paintExtensions();
}

/** Read what `page` shows. `passive`: the same visit seen again, when skills.js hears the tab's return and the socket itself.
 *  `near`: come from another page of theirs, where every change of a skill and of a place was heard as it happened. */
export function readConnections(page, { passive = false, near = false } = {}) {
    if (!passive && !near) lent.shown();
    void refreshStatus({ join: true });
    void Promise.resolve(page.ctx.readSettings?.({ join: true, acceptedOnly: true })).catch(() => {});
    if (!near) void readPlacesNow();
}

// A place written in this window stands as its answer says at once; the list is read behind it.
function placeWritten({ detail }) {
    const saved = detail?.place;
    if (saved && places) places = { ...places, places: places.places.map((each) => (each.id === saved.id ? { ...saved, serviceLabel: each.serviceLabel } : each)) };
    paintExtensions();
    void readPlacesNow();
}

const LISTENERS = [
    ['ouro:mcp-status-updated', paintExtensions], ['ouro:language-changed', paintExtensions], [PLACES_CHANGED_EVENT, placeWritten],
    ['ouro:settings-page-shown', ({ detail }) => {
        const theirs = (path) => [...pages].find((page) => page.path === path), page = theirs(detail?.path), near = last !== detail?.path && Boolean(theirs(last));
        last = detail?.path || '';
        if (last !== told.path) told = { path: '', words: '' };
        if (!page) { mends = new Map(); return; }  // what a press was told does not outlive the visit it was made in
        paintExtensions();
        readConnections(page, { passive: detail.passive, near });
    }],
    ['ouro:page-shown', ({ detail }) => { if (detail?.page !== 'settings') { mends = new Map(); told = { path: '', words: '' }; last = ''; paintExtensions(); } }],
    ['ouro:connection-told', ({ detail }) => {
        told = { path: [...pages].find(({ path, ctx }) => ctx.onScreen(path))?.path || '', words: String(detail?.words || '') };
        paintExtensions();
    }],
];
let silence = null;
function listen() {
    const contributions = getContributions();
    const offs = [contributions.onLifecycle(readPlacesNow), contributions.onPlaceChange?.(readPlacesNow),
        onSettingsRead(() => { settingsFailed = false; paintExtensions(); }, () => { settingsFailed = true; paintExtensions(); })];
    LISTENERS.forEach(([type, hear]) => window.addEventListener(type, hear));
    return () => { offs.forEach((off) => off?.()); LISTENERS.forEach(([type, hear]) => window.removeEventListener(type, hear)); };
}

/** A page of connections is mounted: `paint(known)` draws it, `signIn(line)` opens a sign-in its lines ask for. Drawn at once
 *  from what was read before. Answers what takes it away again. */
export function standPage(page) {
    silence ||= listen();
    pages.add(page);
    page.paint(known());
    return () => {
        pages.delete(page);
        if (pages.size) return;
        silence?.();
        silence = null;
        frame = null;
        last = '';
    };
}

/* ---- What both pages draw alike ------------------------------------------------------------------------------- */

const capital = (words) => words.charAt(0).toUpperCase() + words.slice(1);
export const serviceGlyph = (icon) => `<span class="connection-glyph" aria-hidden="true">${skillIconHtml(icon || { name: 'plug' }, 20)}</span>`;
/** What a person wrote, as a row's name. A dot between its parts goes to a second line with the part it begins, never alone. */
export const authored = (words) => `data-i18n-authored>${escapeHtml(String(words).replaceAll(' · ', ' ·\u00a0'))}`;

/** One row: a door, `attrs` its way, and at its end one fact with the chevron, or the row's own `button` beside the door.
 *  `name` finishes the tag of the name's span: `authored(…)` for what a person wrote. `quiet`: off, or not connected yet;
 *  `owner`: the fact is the owner's move. */
export function connectionRowHtml({ key, attrs, name, glyph = '', fact = '', owner = false, quiet = false, mark = '', button = '' }) {
    return `<div class="connections-row" data-row-key="${escapeHtml(key)}"${quiet ? ' data-quiet' : ''}><button type="button" class="connection-door" data-row-key="door" ${attrs}>`
        + `${glyph}<span class="connection-name" ${name}</span><span class="connection-fact"${owner ? ' data-owner' : ''} data-i18n-fmt="connections.fact">${escapeHtml(fact)}</span>`
        + `${mark}${button ? '' : doorSignHtml()}</button>${button}</div>`;
}

/* ---- What is broken: one line and one button for each part ----------------------------------------------------- */

function lineHtml(line) {
    const why = line.whyHtml ?? escapeHtml(capital(tx(line.why)));
    return `<div class="connection-line" data-row-key="${escapeHtml(line.key)}" data-connection-line="${escapeHtml(line.key)}" data-tone="${line.tone}" tabindex="-1">`
        + `<div data-row-key="glyph">${serviceGlyph(line.row.icon)}</div><div class="connection-line-words" data-row-key="words"><p class="connection-line-said" data-i18n-fmt="connections.line">${escapeHtml(line.said)}</p>`
        + `${why ? `<p class="connection-line-why" data-i18n-fmt="connections.line">${why}</p>` : ''}</div>`
        + `${line.act ? `<button type="button" class="btn btn-default" data-row-key="act" data-line-act aria-label="${escapeHtml(line.label)}"${line.asking ? ' aria-disabled="true"' : ''}>${escapeHtml(tx(line.button))}</button>`
            : line.tone === 'ok' ? `<span class="connection-glyph" data-row-key="done" aria-hidden="true">${controlIcon('check', 20)}</span>` : ''}`
        + `${line.details ? `<div class="connection-line-raw" data-row-key="raw">${detailsHtml(line.details)}</div>` : ''}</div>`;
}

/** Draw the lines in place: a line keeps its nodes, and the focus its button held stays with it once it has no button. `step`
 *  is markup that stands under the line it names (`{ under, html }`), and goes on standing once that line is gone. Answers
 *  what the presses of this visit were told, for the page's live words. */
export function paintLines(host, lines, step = null) {
    const at = document.activeElement, held = host.contains(at) ? at.closest('[data-connection-line]') : null;
    const rows = lines.map(lineHtml), under = lines.findIndex(({ key }) => key === step?.under);
    if (step) rows.splice(under < 0 ? rows.length : under + 1, 0, step.html);
    patchMarkupRows(host, rows);
    host.hidden = !rows.length;
    if (held && !held.contains(at) && host.contains(held)) held.focus({ preventScroll: true });
    return lines.filter((line) => line.asking || mends.get(line.part.id)?.seen).map((line) => [line.said, tx(line.why)].filter(Boolean).join(': ')).join('. ');
}

/** The button of a line: a server is asked for its tools again, a skill's sign-in opens on this page, anything else is done on
 *  the server's own page. */
export function pressLine(line, page, opener) {
    if (line.act === 'account') { page.signIn(line); return; }
    if (line.act !== 'reconnect') { page.ctx.openSettings(line.part.path, { opener }); return; }
    const visit = mends, id = line.part.id;
    const seen = () => { const status = mcpStatusSeen(); return seenOf(token(), list(status?.servers).find((row) => String(row?.id) === id), status); };
    void reconnect(id, line.part.move, { mends: visit, seen, paint: () => { if (mends === visit) paintExtensions(); },
        ask: () => askForTools(id, { list: token(), read: async (changed) => {
            if (changed) await Promise.resolve(page.ctx.readSettings?.()).catch(() => {});
            await statusNow();
        } }) });
}

/** The sign-ins of a skill, all of them or `only` one service's, on `host`; `ask` begins one: `{ service, account, begin }`,
 *  and `cancelled` hears that the person let it go. Answers the disposer. */
export const mountSignIns = (host, skill, options = {}) => mountSkillSignIn(host, skill, { status: lent.facts().signIn || null, reload: lent.readSignIn, ...options });
