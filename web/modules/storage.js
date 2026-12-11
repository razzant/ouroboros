// Dashboard -> Storage: the whole footprint and coloured bar first, then Cleanup and every folder. The last
// finished count of everything Ouroboros owns (the data folder with the engine home, working copies, project
// folders, Deliverables, the installed program), its date and the growth since the count before it.
// `POST /api/storage/measure` starts one complete count in a server child; `GET /api/storage` is its passive
// projection, polled only while counting, listing or freeing (including trash deletion, not an entry the
// maintenance child reported stuck) or once after an answer a count's admission crossed, AND this tab is on screen.
// The bar is drawn only for a finished count (the
// owner's choice «Полоса и группы», 2026-10-05): five group shares that sum to the headline; a count replaces the saved
// one only once its places finish, so the bar and the list stay while a new count runs (its places under them). Each group
// folds under its head, its places, sizes and removers one press away. Unknown is never zero: a place that could
// not be listed has no size. The first card holds the flow of Free temporary space (storage_free.js): a pure
// preview, the ordinary pool read whole by its real ids, one Remove, progress and the result in place. Finished
// copies not verified saved are a separate, deliberate form: their own list read whole, each id chosen by the owner
// (nothing chosen to begin with), the shared confirm dialog as the acknowledgement of the whole copy's loss.
// The folders deleted projects left behind are one read-only fold under the groups (storage_deleted.js).

import { apiClient, isStoreMigrating } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { fmt } from './i18n.js';
import { showToast } from './toast.js';
import { escapeHtmlAttr, escapeHtmlText } from './utils.js';
import { DOTS, durationLabel, formatBytes, isSize, largestPartsHtml, number, plural, signedBytes as signed, whenLabel } from './storage_format.js';
import { DELETED_ROWS, deletedProjectsHtml } from './storage_deleted.js';
import { removerLine } from './storage_removers.js';
import { mountTabSettings, setDashboardAnswerText } from './dashboard.js';
import { livePageShown, mountLivePage, watchLivePage } from './live_pages.js';
import { EMPTY_LIST, MANUAL_ROWS, OUTDATES_PLAN, acceptPage, attemptSentences, confirmCopy, doorOffered, excludedCount, lostNotice, manualConfirmCopy, manualFacts, manualKnown, manualOf, notStarted, payloadConfirmCopy, payloadFacts, payloadOf, resultSentences, savedGroups, trayHtml, trayState } from './storage_free.js';

export { durationLabel, formatBytes, whenLabel };

const POLL_MS = 1000;
const POOL_PAGE = 500;  // the contract's largest page: the pool is read whole before anything can be sent
const LIST_PAGE = 100;
const MANUAL_PAGE = 50;  // a copy's entry lists its fifty largest unsaved paths: smaller pages than the other lists
const LIST_RESTARTS = 3;  // a list whose version keeps moving stops and says so; the owner may try again
const text = escapeHtmlText;
const attr = escapeHtmlAttr;

/** The five groups of the bar and the list, in display order (server `place.group`). */
export const STORAGE_GROUPS = [
    { id: 'records', label: 'Model call records' },
    { id: 'engine', label: 'Agent engine' },
    { id: 'work', label: 'Work and history' },
    { id: 'temporary', label: 'Task work folders and copies' },
    { id: 'other', label: 'App state and the rest' },
];

// Server place id -> the words this screen says about it. `parts` offers the "Largest parts" disclosure,
// `split` the engine's three parts (`projects` and `profiles` read by name: the server lists them whatever
// their rank). A place this client does not know is shown by its id.
const PLACE_WORDS = {
    model_calls: { label: 'Model call records', why: 'The exact prompts and answers behind every decision. Kept; this screen cannot delete them.', parts: true },
    engine: { label: 'Agent engine', why: 'Kept by the engine. Not a cache.', split: true },
    task_results: { label: 'Task results and files', why: 'Kept with each task. The states a work saved to continue from are removed {days} days after the work finishes or moves on to a newer one, unless you asked Ouroboros to keep that work.' },
    archives: { label: 'Archives', why: 'Kept. Rotated logs and backups.' },
    memory_skills: { label: 'Memory, notes and skills', why: 'Kept until you delete that project or skill.' },
    project_folders: { label: 'Project folders', why: 'Your project files. Not deleted here.' },
    deliverables: { label: 'Deliverables', why: 'Files Ouroboros made for you. Not deleted here.' },
    work_folders: { label: 'Task work folders', why: 'Removed by the app’s own cleanup {days} days after a task finishes.' },
    working_copies: { label: 'Worktrees', why: 'Worktrees subagents work in. Removed {days} days after they were made, once their task has finished, their work is saved and you have not asked to keep them.' },
    session_scratch: { label: 'Session scratch', why: 'Short-lived folders coding sessions write test files and package caches into, outside the data folder. Released by the app once their task or reviewer seat is over; the Storage line says what still holds them.' },
    app_state: { label: 'App state', why: 'The task database, settings, caches and working state.', parts: true },
    data_other: { label: 'Everything else in the data folder', why: 'Logs, attachments and anything not listed above.', parts: true },
    program: { label: 'Ouroboros program', why: 'The installed app and its history. Updated by the app.' },
};

// ---------------------------------------------------------------------------
// Pure presentation
// ---------------------------------------------------------------------------

const words = (place) => PLACE_WORDS[place?.id] || { label: String(place?.id || ''), why: '' };

function engineSplit(place) {
    const part = (name) => place.parts.find((row) => row.name === name)?.bytes || 0;
    const history = part('projects');
    const accounts = part('profiles');
    return [
        fmt('Run history {size}', { size: formatBytes(history) }),
        fmt('Account data {size}', { size: formatBytes(accounts) }),
        fmt('Engine files {size}', { size: formatBytes(Math.max(0, (place.bytes || 0) - history - accounts)) }),
    ].join(' · ');
}

/** The count's places as rows in server order (absent places omitted), each with its words, growth, its
 *  removers' line (`removers`: the server's per-place facts) and the parts its disclosure lists. `days` is
 *  the server's retention for the two temporary rows. */
export function placeRows(count, days = 7, removers = {}, now = new Date()) {
    return (Array.isArray(count?.places) ? count.places : []).filter((place) => place && place.present !== false).map((place) => {
        const said = words(place);
        const parts = Array.isArray(place.parts) ? place.parts : [];
        return {
            id: String(place.id),
            group: STORAGE_GROUPS.some((group) => group.id === place.group) ? place.group : 'other',
            label: fmt(said.label),
            why: said.why ? fmt(said.why, { days }) : '',
            bytes: isSize(place.bytes) ? place.bytes : null,
            unreadable: isSize(place.unreadable) ? place.unreadable : 0,
            growth: isSize(place.growth_bytes) ? place.growth_bytes : null,
            caveat: place.growth_flag === 'unreadable',
            undecided: typeof place.undecided === 'string' ? place.undecided : '',
            otherDisk: place.same_volume === false,
            split: said.split && parts.length ? engineSplit({ ...place, parts }) : '',
            remover: removerLine(removers?.[place.id], now),
            parts: said.parts ? parts.filter((row) => isSize(row?.bytes)) : [],
            rest: said.parts && place.rest && place.rest.count > 0 ? place.rest : null,
        };
    });
}

/** The groups with members, in display order: bytes summed over the known members (unknown when none is
 *  known: never zero), growth summed only when every sized member has one. */
export function groupRows(rows) {
    return STORAGE_GROUPS.map((group) => {
        const members = rows.filter((row) => row.group === group.id);
        const sized = members.filter((row) => row.bytes !== null);
        return {
            id: group.id,
            label: fmt(group.label),
            members,
            bytes: sized.length ? sized.reduce((sum, row) => sum + row.bytes, 0) : null,
            growth: sized.length && sized.every((row) => row.growth !== null) ? sized.reduce((sum, row) => sum + row.growth, 0) : null,
            caveat: members.some((row) => row.caveat),
        };
    }).filter((group) => group.members.length);
}

/** One segment per group with bytes, its share of the finished headline (the shares sum to 100). */
export function barSegments(count, days = 7) {
    const groups = groupRows(placeRows(count, days)).filter((group) => group.bytes > 0);
    const total = groups.reduce((sum, group) => sum + group.bytes, 0);
    if (!(total > 0)) return [];
    return groups.map((group) => ({ group: group.id, bytes: group.bytes, share: Number(((group.bytes / total) * 100).toFixed(2)) }));
}

/** 'loading' before the first answer; 'counting' while a count runs; 'counted' with a saved count;
 *  'failed' after a failure with nothing saved; 'never' before any count. */
export function storageState(response) {
    if (!response) return 'loading';
    if (response.counting) return 'counting';
    if (response.count) return 'counted';
    return response.error && !response.error.stopped ? 'failed' : 'never';
}

/** How old the count is (the fact a Refresh answers): "Counted today at 18:40", "Counted 30 Oct — 6 days ago". */
function countedWords(iso, now) {
    const at = new Date(iso);
    if (!iso || Number.isNaN(at.getTime())) return '';
    const days = Math.round((new Date(now).setHours(0, 0, 0, 0) - new Date(iso).setHours(0, 0, 0, 0)) / 864e5);
    if (days < 1) return fmt('Counted {when}', { when: whenLabel(iso, now) });
    return fmt('Counted {date} — {age}', { date: at.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }), age: plural(days, '{n} day ago', '{count} days ago') });
}

// A count's figures where the platform reports no allocated blocks (server `basis` 'logical'): said once in that
// count's own block (the saved count, a running one, an unfinished one), never for 'allocated' or a basis not stated.
const sizesOf = (counted) => (counted?.basis === 'logical' ? fmt('File sizes, not the space they take on disk.') : '');
const metaLine = (words) => (words ? `<p class="storage-meta" data-i18n-fmt="storage.measured">${text(words)}</p>` : '');

/** The hero's meta lines under the footprint: what its figures are, its age, what it grew by since the count before. */
function countLines(count, now) {
    const lines = [sizesOf(count), countedWords(count.finished_at, now)];
    if (isSize(count.growth_bytes) && count.growth_since) {
        const when = whenLabel(count.growth_since, now);
        lines.push(count.growth_bytes === 0 ? fmt('No change since {when}', { when })
            : fmt(count.growth_bytes > 0 ? '+{size} since {when}' : '−{size} since {when}', { size: formatBytes(Math.abs(count.growth_bytes)), when }));
    }
    return lines.filter(Boolean).map((line) => `<p class="dashboard-hero-meta" data-i18n-fmt="storage.facts">${text(line)}</p>`).join('');
}

/** How the count was taken, each fact once (the hero's Details): how long it took, what it could not read (this
 *  count's items, or the earlier count's when only the growth is qualified). '' when there is nothing to say. */
function countFactsHtml(count) {
    const took = durationLabel(count?.duration_seconds);
    const facts = [took ? fmt('Took {duration}.', { duration: took }) : '',
        count?.unreadable > 0 ? `${plural(count.unreadable, '{n} item could not be read', '{count} items could not be read')}.`
            : count?.growth_flag === 'unreadable' ? fmt('Some items could not be read, so the growth is approximate.') : ''];
    return facts.filter(Boolean).map((fact) => `<p class="storage-meta" data-i18n-fmt="storage.facts">${text(fact)}</p>`).join('');
}

const FIRST_LOOK = 'first_look';  // a count's first look at each place on its own (storage.GLANCE_PHASE)
const OUTSIDE = 'deleted_projects';  // folders outside every place (storage.OUTSIDE_PHASE): its places are saved by then

const placeFacts = (counting) => ({
    place: words({ id: counting.place }).label ? fmt(words({ id: counting.place }).label) : '',
    current: counting.current,
    size: formatBytes(counting.bytes || 0),
    done: Math.min(Number(counting.places_done || 0) + 1, Number(counting.places_total || 0)),
    total: number(counting.places_total),
});

function progressHtml(counting) {
    const sentence = counting.place === OUTSIDE ? fmt('Measuring folders of deleted projects outside these places · {current} · {size} so far. You can leave this tab.', {
        current: counting.current || '',
        size: formatBytes(counting.bytes || 0),
    }) : counting.place === FIRST_LOOK ? fmt('First look at {place}. You can leave this tab.', { place: fmt(words({ id: counting.current }).label) })
        : !counting.place ? fmt('Measuring. You can leave this tab.')
        : counting.current ? fmt('Measuring {place} · {current} · {size} so far · {done} of {total} places. You can leave this tab.', placeFacts(counting))
        : fmt('Measuring {place} · {size} so far · {done} of {total} places. You can leave this tab.', placeFacts(counting));
    return `<p class="storage-progress" data-i18n-fmt="storage.progress">${DOTS}<span>${text(sentence)}</span></p>`;
}

/** What a running or an unfinished count has measured, one row per place in the order it first answered: its first
 *  look (that folder on its own; `partial`: what its turn read before it ended) until the count reaches the place and
 *  puts its share in that row. Never summed into a headline, never beside the saved count's figures; a place without a
 *  size has no row. */
function measuredRows(counted) {
    const rows = new Map();  // a later row of the same place keeps the first one's position
    for (const key of ['glance', 'done']) {
        for (const row of Array.isArray(counted?.[key]) ? counted[key] : []) {
            if (isSize(row?.bytes) && PLACE_WORDS[row.name]) rows.set(row.name, { ...row, firstLook: key === 'glance' });
        }
    }
    return [...rows.values()];
}

function measuredHtml(counted, lead = '') {
    const rows = measuredRows(counted);
    if (!rows.length) return '';
    const label = (row) => [fmt(PLACE_WORDS[row.name].label), row.firstLook ? fmt('first look') : '',
        row.firstLook && row.partial === true ? fmt('not finished') : '',
        row.unreadable > 0 ? fmt('some items could not be read') : ''].filter(Boolean).join(' · ');
    const note = metaLine(rows.some((row) => row.firstLook) ? fmt(
        'First look: each folder on its own, so a file two folders share counts in both and these sizes do not add up.') : '');
    // The server's `kept: false`: the disk refused these rows, so only this server shows them until a write takes.
    const lost = metaLine(counted.kept === false ? fmt('These sizes could not be saved on disk, so a restart loses them.') : '');
    return `${lead}<ul class="storage-measured" data-storage-measured>${rows.map((row) => `<li data-place="${attr(row.name)}"${row.firstLook ? ' data-first-look' : ''}>
        <span data-i18n-fmt="storage.measured">${text(label(row))}</span><span data-i18n-fmt="storage.size">${text(formatBytes(row.bytes))}</span></li>`).join('')}</ul>${note}${lost}`;
}

/** An unfinished count that followed the saved one (Stop, a failure, a restart): its own start, apart from the saved count. */
const attemptLead = (attempt, now) => `<p class="storage-meta" data-i18n-fmt="storage.measured">${text(
    fmt('Measured by the count started {when} before it stopped:', { when: whenLabel(attempt.started_at, now) }))}</p>`;

function statusSentence(error, count, now) {
    const when = count ? whenLabel(count.finished_at, now) : '';
    const reason = String(error.message || '').replace(/\.$/, '');  // the server's reason is a sentence
    if (error.stopped) return count ? fmt('Stopped before it finished. Showing the count from {when}.', { when }) : fmt('Stopped before it finished.');
    return count ? fmt('This count stopped: {reason}. Showing the count from {when}.', { reason, when })
        : fmt('This count stopped: {reason}.', { reason });
}

function statusHtml(error, count, now) {
    return `<p class="ui-status storage-status" data-tone="warn" data-i18n-fmt="storage.error">${text(statusSentence(error, count, now))}</p>`;
}

/** One stable sentence per phase for the live region: a screen reader hears a count start, end, stop or
 *  fail, and the tray's phases, never the per-second figures of the progress line. */
export function announceSentence(response, { readFailed = false, now = new Date(), tray = null } = {}) {
    const parts = [];
    if (readFailed) parts.push(fmt('Storage status could not be read.'));
    if (response) {
        const { count, counting, error } = response;
        if (counting) parts.push(fmt('Measuring. You can leave this tab.'));
        else if (error) parts.push(statusSentence(error, count, now));
        else if (count) parts.push(fmt('Ouroboros uses {size}.', { size: formatBytes(count.bytes) }), sizesOf(count));
        else parts.push(fmt('Not counted yet.'));
        const free = freeOf(response);
        const state = trayState(free, tray?.dismissed);
        parts.push(...attemptSentences(tray));  // what happened to the owner's attempt, before the phase it stands beside
        if (state === 'listing') parts.push(fmt('Checking for files to remove. Nothing is removed.'));
        else if (state === 'ready' && free.pool?.count > 0) parts.push(fmt('{items} ready to remove.', { items: plural(free.pool.count, '{n} item', '{count} items') }));
        else if (state === 'running') parts.push(fmt('Removing. You can leave this tab.'));
        else if (state === 'done') {
            const { problems, lead } = resultSentences(free);
            parts.push(...problems, lead);
        } else if (state === 'failed') parts.push(fmt('Temporary space could not be listed. Nothing was removed.'));
    }
    return parts.filter(Boolean).join(' ');
}

/** The disk's free space: one reading, drawn under the total before a first count and under the folders after it. */
function diskHtml(response, now) {
    const volume = response?.volume;
    if (!response) return '';
    const disk = isSize(volume?.free_bytes) ? fmt('This disk: {free} free of {total} · read {when}', { free: formatBytes(volume.free_bytes), total: isSize(volume.total_bytes) ? formatBytes(volume.total_bytes) : fmt('unknown'), when: whenLabel(volume.observed_at, now) }) : fmt('Free space on this disk could not be read');
    return `<p class="storage-meta storage-disk" data-i18n-fmt="storage.disk">${text(disk)}</p>`;
}

/** The hero's words (style.css "The Dashboard tab body"): the whole footprint, its count's age and growth; the free
 *  space of the disk stands under it only while there is no count yet. */
const storageHero = (value = '', count = null) => `<p class="dashboard-hero-kicker">Space used by Ouroboros</p><p class="dashboard-hero-figure storage-total${count ? '' : ' is-unknown'}" data-i18n-fmt="storage.total">${text(value)}</p>`;
const storageValue = (count, empty) => count ? formatBytes(count.bytes) : fmt(empty);
const emptyValue = (response, readFailed) => readFailed ? 'Could not be read' : response ? 'Not measured yet' : 'Loading…';

function summaryMetaHtml(response, { readFailed, now }) {
    return `${response?.count ? countLines(response.count, now) : diskHtml(response, now)}
        ${readFailed ? '<p class="ui-status storage-status" data-tone="warn">Storage status could not be read. Showing the last answer.</p>' : ''}`;
}

/** Under the saved count's bar: a running count's progress and what it has measured, how the last one ended, an
 *  unfinished count's measured places, or why there is no count yet. */
function countStatusHtml(response, now) {
    if (!response) return '';
    const { count, counting, error, attempt } = response;
    const lines = [];
    if (counting) {  // past its places they stand in the saved count above: then only the progress is new
        const saved = counting.place === OUTSIDE || count?.started_at === counting.started_at;
        lines.push(progressHtml(counting), ...(saved ? [] : [measuredHtml(counting), metaLine(sizesOf(counting))]));
    } else {
        if (error) lines.push(statusHtml(error, count, now));
        else if (!count) lines.push('<div class="storage-meta">Measuring reads file sizes only and changes nothing. It can take a while on a large data folder.</div>');
        const measured = attempt ? measuredHtml(attempt, attemptLead(attempt, now)) : '';
        if (measured) lines.push(measured, metaLine(sizesOf(attempt)));
    }
    return lines.join('');
}

function sizeCells(row) {
    const size = row.bytes === null ? fmt('unknown') : formatBytes(row.bytes);
    const growth = row.growth === null || row.growth === 0 ? '' : signed(row.growth);
    return `<span class="storage-place-size${row.bytes === null ? ' is-unknown' : ''}" data-i18n-fmt="storage.size">${text(size)}</span>
        <span class="storage-place-delta" data-i18n-fmt="storage.growth">${text(growth)}</span>`;
}

/** The reason, then what qualifies the row: unreadable (or a folder not chosen yet, with the server's
 *  sentence naming the setting), on another disk, a growth some items escaped. */
function whyLine(row) {
    const notes = [row.why];
    if (row.bytes === null) notes.push(row.undecided ? fmt('Not counted: {reason}', { reason: row.undecided }) : fmt('Could not be read.'));
    if (row.otherDisk) notes.push(fmt('on another disk'));
    if (row.caveat && row.growth) notes.push(fmt('(some items could not be read)'));
    return `<span class="storage-place-why" data-i18n-fmt="storage.why">${text(notes.filter(Boolean).join(' · '))}</span>`;
}

const partsHtml = (row) => largestPartsHtml(row.parts, row.rest, `parts-${row.id}`, `parts-${row.id}-open`);

const removerHtml = (row) => (row.remover
    ? `<span class="storage-place-remover" data-i18n-fmt="storage.remover">${text(row.remover)}</span>` : '');

function memberHtml(row) {
    return `<li class="storage-folder" data-storage-place="${attr(row.id)}"><details class="ui-disclosure storage-folder-fold" data-key="place-${attr(row.id)}">
        <summary data-key="place-${attr(row.id)}-open"><span class="storage-key" data-group="${attr(row.group)}"></span><span class="storage-place-label">${text(row.label)}</span>${sizeCells(row)}</summary>
        <div class="storage-folder-open">${whyLine(row)}${row.split ? `<span class="storage-place-split">${text(row.split)}</span>` : ''}${removerHtml(row)}${partsHtml(row)}</div>
    </details></li>`;
}

function barHtml(response, now) {
    const count = response?.count;
    if (!count) return '';
    const days = response.retention_days ?? 7;
    const segments = barSegments(count, days).map((segment) => `<span class="storage-bar-seg" data-group="${attr(segment.group)}" data-share="${segment.share}"></span>`);
    const groups = groupRows(placeRows(count, days, response.removers, now));
    return `${segments.length ? `<div class="storage-bar" role="img" aria-label="Share of each group; sizes are listed below">${segments.join('')}</div>` : ''}
        <ul class="storage-legend" aria-label="Groups of the bar">${groups.map((group) => `<li><span class="storage-key" data-group="${attr(group.id)}"></span><span data-i18n-fmt="storage.group">${text(group.label)}</span><b data-i18n-fmt="storage.size">${text(group.bytes === null ? fmt('unknown') : formatBytes(group.bytes))}</b></li>`).join('')}</ul>`;
}

function placesHtml(response, now, deletedShown = {}) {
    const count = response?.count;
    if (!count) return '';
    const groups = groupRows(placeRows(count, response.retention_days ?? 7, response.removers, now));
    const rows = groups.flatMap((group) => [...group.members].sort((a, b) => (b.bytes ?? -1) - (a.bytes ?? -1)));
    const middle = Math.ceil(rows.length / 2);
    const deleted = deletedProjectsHtml(count, { placeLabel: (id) => fmt(words({ id }).label), shown: deletedShown, now });
    return `<div class="storage-folders">${[rows.slice(0, middle), rows.slice(middle)].map((half) => `<ul>${half.map(memberHtml).join('')}</ul>`).join('')}</div>${deleted}${diskHtml(response, now)}`;
}

export const freeOf = (response) => response?.free || { state: 'idle', groups: [], run: null, error: null, done: 0, total: 0, pool: null };

/** The whole view for one response: markup per region, the measure action's label and busy flag, whether
 *  Stop and the door are offered, and the flow for the owner's state (see `trayHtml`). */
export function renderStorage(response, { pending = false, readFailed = false, now = new Date(), tray = null, deletedShown = {} } = {}) {
    const state = storageState(response);
    const counting = state === 'counting';
    const label = counting || (pending && !response?.count) ? 'Measuring…' : response?.count ? 'Refresh sizes' : state === 'failed' ? 'Try again' : 'Measure sizes';
    const value = storageValue(response?.count, emptyValue(response, readFailed));
    const summaryMeta = summaryMetaHtml(response, { readFailed, now });
    return {
        state,
        value,
        summary: storageHero(value, response?.count) + summaryMeta, summaryMeta,
        facts: countFactsHtml(response?.count),
        bar: barHtml(response, now),
        status: countStatusHtml(response, now),
        announce: announceSentence(response, { readFailed, now, tray }),
        places: placesHtml(response, now, deletedShown),
        tray: response ? trayHtml(freeOf(response), tray || { checked: new Set(), dismissed: false }, response.retention_days ?? 7, { volume: response.volume, now }) : '',
        door: Boolean(response) && doorOffered(trayState(freeOf(response), tray?.dismissed)),
        measure: { label, busy: Boolean(pending || counting) },
        stop: counting,
    };
}

// ---------------------------------------------------------------------------
// The Dashboard tab
// ---------------------------------------------------------------------------

/** Replace a region only when its markup changed, keeping open disclosures and the focused control by key. */
function patch(node, html, painted) {
    if (painted.get(node) === html) return;
    painted.set(node, html);
    const open = Array.from(node.querySelectorAll('details[open][data-key]'), (element) => element.dataset.key);
    const focused = node.contains(document.activeElement) ? document.activeElement?.dataset?.key : '';
    node.innerHTML = html;
    open.forEach((key) => node.querySelector(`details[data-key="${key}"]`)?.setAttribute('open', ''));
    if (focused) node.querySelector(`[data-key="${focused}"]`)?.focus({ preventScroll: true });
    // A bar share is a measured runtime value: one narrowly named custom property.
    node.querySelectorAll('[data-share]').forEach((element) => element.style?.setProperty('--storage-share', element.dataset.share));
}

export function initStorage({ state, mount, onTabAnswer = null } = {}) {
    if (!mount) return null;
    const page = document.createElement('div');
    page.id = 'page-storage';
    page.className = 'dashboard-body scroll-fade-y';  // the tab's one root and scroller (style.css "The Dashboard tab body")
    page.innerHTML = `
        <section class="storage-summary ui-card" aria-label="Space used by Ouroboros">
            <p class="storage-announce" data-storage-live role="status" aria-live="polite"></p>
            <div class="dashboard-hero">
                <div class="storage-summary-text" data-storage-summary>${storageHero()}<div class="storage-summary-text" data-storage-summary-meta></div></div>
                <div class="dashboard-hero-actions storage-summary-actions">
                    <button type="button" class="btn btn-default" data-storage-action="measure">Measure sizes</button>
                    <button type="button" class="btn btn-default" data-storage-action="stop" hidden>Stop</button>
                </div>
            </div>
            <details class="ui-disclosure storage-count-details" data-storage-details hidden><summary>Details</summary><div data-storage-facts></div></details>
            <div data-storage-bar></div><div data-storage-status></div>
        </section>
        <section class="storage-panel storage-cleanup ui-card" aria-label="Cleanup">
            <h3 class="storage-card-title">Cleanup</h3>
            <div class="storage-retention dashboard-settings" data-storage-settings></div>
            <div class="storage-tray" data-storage-tray></div>
            <div class="storage-actions storage-cleanup-door"><button type="button" class="btn btn-primary" data-free-preview data-key="data-free-preview" data-storage-door hidden>Check for files to remove</button></div>
        </section>
        <section class="storage-panel ui-card" aria-label="Folders" data-storage-panel hidden>
            <div class="storage-tray-head"><h3 class="storage-card-title">Folders</h3></div>
            <div data-storage-places></div>
        </section>
    `;
    mount.appendChild(page);
    const unmount = mountLivePage('storage', { state, body: page });  // the one body both lists show (live_pages.js)
    const regions = {
        summary: page.querySelector('[data-storage-summary-meta]'),
        facts: page.querySelector('[data-storage-facts]'),
        status: page.querySelector('[data-storage-status]'),
        bar: page.querySelector('[data-storage-bar]'),
        places: page.querySelector('[data-storage-places]'),
        tray: page.querySelector('[data-storage-tray]'),
    };
    // The one live region, never replaced: it carries one sentence per phase (announceSentence), so a
    // screen reader hears phase changes and not the figures the progress line repaints every second.
    const live = page.querySelector('[data-storage-live]');
    const panel = page.querySelector('[data-storage-panel]');
    // The owner's flow state, for one plan: the lists read so far, the items chosen (every one, once all are read),
    // the saved groups checked (none to begin with). A dismissed list or result hides without asking the server.
    // `sending`: a Remove, Free or Discard is out. `postUnknown`: the action ('Remove', 'Free' or 'Discard') whose answer was lost, so this plan
    // is never sent again; `confirming`
    // while no read has answered since. `outdated`: 'refused' or 'read' when the server no longer holds this plan.
    // `notice`: what happened to the owner's attempt under a plan the server has since replaced (attemptSentences).
    // `manualOpen`: a by-hand screen (`manualKind` 'copies', or 'payload': proposals of stored files, `payloadChosen`);
    // `manualChosen`: the copy ids the owner chose there, none to begin with.
    const freshFlow = (plan = null) => ({ plan, chosen: new Set(), checked: new Set(), dismissed: false, saved: false, sending: false, outdated: '',
        postUnknown: false, confirming: false, notice: '', poolShown: LIST_PAGE, pool: EMPTY_LIST(), excluded: EMPTY_LIST(), outcomes: EMPTY_LIST(),
        manual: EMPTY_LIST(), manualOpen: false, manualKind: 'copies', manualChosen: new Set(), payloadChosen: new Set(), manualShown: MANUAL_ROWS });
    let ui = freshFlow();
    // The measure node is never replaced, and a running count marks it aria-disabled rather than disabled,
    // so keyboard focus stays on it through a count and every repaint.
    const measureButton = page.querySelector('[data-storage-action="measure"]');
    const stopButton = page.querySelector('[data-storage-action="stop"]');
    const door = page.querySelector('[data-storage-door]');
    // How long finished work is kept saves itself; a saved value reads the tab again, since it shapes the cleanup planned.
    const retention = mountTabSettings(page.querySelector('[data-storage-settings]'), 'storage', { state, onSaved: () => void refresh() });
    const scroller = page;
    const details = page.querySelector('[data-storage-details]');
    const total = page.querySelector('.storage-total');
    const painted = new Map();
    let response = null;
    let crossed = false;  // the last answer was read across a count's admission: it held no count's state
    let readFailed = false;
    let pending = false;  // any POST out: a second one is dropped until it answers
    let measuring = false;  // the measure POST out: the one that reads "Measuring…" before the server does
    let disposed = false;
    let generation = 0;
    let controller = null;
    let timer = 0;
    const deletedShown = {};  // how far the owner continued each list of deleted projects' folders

    const onScreen = () => !document.hidden && Boolean(livePageShown('storage'));

    /** A new plan is a new flow: whatever was read or chosen under the last one means nothing now. What happened to the
     *  owner's attempt on it is still said beside the new facts, never merged into them. */
    function syncPlan() {
        const { plan = null, run = null } = freeOf(response);
        if (plan !== ui.plan) {
            abortLists();
            const { dismissed } = ui;
            const notice = ui.postUnknown ? lostNotice(ui.postUnknown) : ui.outdated || ui.notice;
            ui = freshFlow(plan);
            ui.dismissed = plan === null ? dismissed : false;
            ui.notice = notice;
        }
        // A run of this plan is the answer a lost request could not give. One that began after this list was
        // dismissed has a result to show: only Done dismisses that.
        if (run && !ui.runSeen) Object.assign(ui, { runSeen: true, dismissed: false, postUnknown: false, confirming: false });
    }

    const repaintValue = () => { if (!disposed) setDashboardAnswerText(total, storageValue(response?.count, emptyValue(response, readFailed))); };
    function paint() {
        syncPlan();
        const view = renderStorage(response, { pending: measuring, readFailed, tray: ui, deletedShown });
        const top = scroller.scrollTop;
        const flowHeld = regions.tray.contains(document.activeElement) || document.activeElement === door;
        total.classList.toggle('is-unknown', !response?.count);
        setDashboardAnswerText(total, view.value);
        patch(regions.summary, view.summaryMeta, painted);
        if (response || readFailed) {
            const count = response?.count, empty = emptyValue(response, readFailed);
            onTabAnswer?.({ key: count ? count.bytes ?? 'unknown size' : empty, say: () => storageValue(count, empty), repaint: repaintValue });
        }
        patch(regions.facts, view.facts, painted);
        details.hidden = !view.facts;
        if (live.textContent !== view.announce) live.textContent = view.announce;
        patch(regions.status, view.status, painted);
        patch(regions.bar, view.bar, painted);
        patch(regions.places, view.places, painted);
        patch(regions.tray, view.tray, painted);
        panel.hidden = !response?.count;
        door.hidden = !view.door;
        door.parentElement.parentElement.classList.toggle('has-door', view.door);
        door.textContent = freeOf(response).run ? fmt('Check again') : fmt('Check for files to remove');
        door.parentElement.hidden = !view.door;  // the empty row takes no room on a phone
        door.setAttribute('aria-disabled', pending ? 'true' : 'false');
        if (measureButton.textContent !== view.measure.label) measureButton.textContent = view.measure.label;
        measureButton.setAttribute('aria-disabled', view.measure.busy ? 'true' : 'false');
        if (view.measure.busy) measureButton.setAttribute('aria-busy', 'true');
        else measureButton.removeAttribute('aria-busy');
        stopButton.hidden = !view.stop;
        // The control that held focus can leave with its phase: focus follows the flow instead of falling to the body.
        if (flowHeld && !regions.tray.contains(document.activeElement) && (document.activeElement !== door || door.hidden)) refocusTray();
        if (scroller.scrollTop !== top) scroller.scrollTop = top;
    }

    function abortLists() {
        for (const list of [ui.pool, ui.excluded, ui.manual, ui.outcomes]) {
            list.abort?.abort();
            list.abort = null;
            list.loading = false;
            list.run = (list.run || 0) + 1;
        }
    }

    function stopPolling() {
        clearTimeout(timer);
        timer = 0;
    }

    // A passive GET is only useful while this panel is the visible tab. Abort it as soon as the owner
    // leaves the panel so a hidden read cannot repaint a later view, and advance the generation first.
    function cancelRead() {
        generation += 1;
        controller?.abort();
        controller = null;
        stopPolling();
        abortLists();
    }

    const working = () => crossed || Boolean(response?.counting) || ['listing', 'running'].includes(freeOf(response).state)
        || freeOf(response).run?.deleting > 0 || ui.confirming;

    function schedule() {
        stopPolling();
        if (disposed || !onScreen()) return;
        if (working()) timer = setTimeout(refresh, POLL_MS);
    }

    /** A read that names the count it holds gets no `count`: the held one stays. One read across a count's admission
     *  (`crossed`) holds no count's state: what is shown stays, and the next ordinary poll reads again. */
    function apply(next) {
        crossed = next.crossed === true;
        if (crossed) {
            paint();
            schedule();
            return;
        }
        response = { ...next, count: 'count' in next ? next.count : (response?.count ?? null) };
        readFailed = false;
        // A read answered; it cannot say a lost request will never land, so the plan stays unsendable (syncPlan).
        ui.confirming = false;
        paint();
        schedule();
        syncLists();
    }

    async function refresh() {
        // While a POST is out its own answer is the next truth: a read now could answer from before it and be dropped
        // or overtake it. act() reads once it is answered when the tab moved meanwhile.
        if (disposed || pending) return;
        stopPolling();
        controller?.abort();
        const mine = ++generation;
        const abort = new AbortController();
        controller = abort;
        try {
            const next = await apiClient.storage({ signal: abort.signal, count: response?.count?.finished_at || '' });
            if (!disposed && mine === generation) apply(next);
        } catch {
            if (disposed || mine !== generation || abort.signal.aborted) return;
            readFailed = true;
            paint();
            schedule();
            syncLists();  // the held plan's lists read on; a plan the server lost answers so itself
        } finally {
            if (controller === abort) controller = null;
        }
    }

    /** A flow action replaces the control it came from; keyboard focus moves to the flow's next control
     *  (Stop while it works, Remove on the review, the door at rest) instead of falling to the body. */
    function refocusTray() {
        if (disposed || regions.tray.contains(document.activeElement)) return;
        const next = ['stop', 'go', 'done', 'preview', 'saved-back', 'manual-back', 'cancel'].map((name) => regions.tray.querySelector(`[data-free-${name}]`)).find(Boolean);
        if (next) next.focus({ preventScroll: true });
        else if (!door.hidden) door.focus({ preventScroll: true });
    }

    /** The owner's own press replaced the flow: bring its start into view. A poll never moves the page. */
    function revealFlow() {
        const edge = regions.tray.getBoundingClientRect?.();
        const box = scroller.getBoundingClientRect?.();
        if (edge && box && (edge.top < box.top || edge.bottom > box.bottom)) scroller.scrollTop += edge.top - box.top - 12;
    }

    // ---------------------------------------------------------------------------
    // The lists: read only while this tab is on screen, one reader per list, never a timer of their own.
    // ---------------------------------------------------------------------------

    const LISTS = { pool: { size: POOL_PAGE }, excluded: { size: LIST_PAGE }, manual: { size: MANUAL_PAGE }, outcomes: { size: LIST_PAGE } };

    /** Read `view` until it holds `want` items or all of them. A version that moved restarts from the first page,
     *  so nothing is silently missed or shown twice; a refusal or failure stops and says so, with no retry loop. */
    async function readList(view) {
        const list = ui[view];
        const plan = ui.plan;
        if (disposed || list.loading || !plan || !onScreen()) return;
        const mine = (list.run || 0) + 1;
        const abort = new AbortController();
        Object.assign(list, { run: mine, abort, loading: true, error: '' });
        paint();
        const restart = () => {
            Object.assign(list, { items: [], ids: new Set(), total: null, version: '', next: 0, complete: false, restarts: list.restarts + 1 });
            if (view === 'manual') Object.assign(ui, { manualChosen: new Set(), payloadChosen: new Set() });  // read again, chosen again
        };
        try {
            while (!list.complete && list.items.length < list.want) {
                let page = null;
                try {
                    page = await apiClient.storageFreeItems({ plan, view, cursor: list.next, limit: LISTS[view].size, version: list.version, signal: abort.signal });
                } catch (error) {
                    if (error?.body?.reason_code !== 'view_changed') throw error;
                    if (list.run !== mine) return;
                    if (list.restarts >= LIST_RESTARTS) { list.error = 'changing'; return; }
                    restart();
                    paint();
                    continue;
                }
                if (disposed || list.run !== mine) return;
                const expected = view === 'pool' ? freeOf(response).pool?.count ?? null : view === 'manual' ? manualOf(freeOf(response))?.count ?? null : null;
                const problem = acceptPage(list, page, { plan, view, expected });
                if (problem === 'moved' && list.restarts < LIST_RESTARTS) restart();
                else if (problem) { list.error = problem; return; }
                if (view === 'pool' && list.complete) ui.chosen = new Set(list.items.map((item) => item.id));
                paint();
            }
            list.restarts = 0;
        } catch (error) {
            if (disposed || list.run !== mine || abort.signal.aborted) return;
            if (error?.body?.reason_code === 'preview_outdated') {
                ui.outdated = 'read';
                if (onScreen()) void refresh();
            } else list.error = error?.body?.reason_code || 'read';
        } finally {
            if (list.run === mine) {
                list.loading = false;
                list.abort = null;
                if (!disposed) {
                    paint();
                    syncLists();  // the run may have moved while this read was out
                }
            }
        }
    }

    /** A fingerprint of what the run reports: the outcomes are read again only when it moved. */
    const runMark = (run) => JSON.stringify([run?.removed, run?.deleting, run?.stuck, run?.failed, run?.not_started, run?.kept]);

    /** What the current phase needs read: the whole pool at a ready plan, an open list when it has more to show. */
    function syncLists() {
        if (disposed || !onScreen()) return;
        const free = freeOf(response);
        const state = trayState(free, ui.dismissed);
        if (state === 'ready' && free.pool?.count > 0 && !ui.outdated) {
            ui.pool.want = Infinity;
            if (!ui.pool.complete && !ui.pool.error) void readList('pool');
        }
        // The copies by hand are read whole once their screen is open, never earlier and never on a plan the server refused.
        if (state === 'ready' && ui.manualOpen && manualOf(free) && !ui.outdated) {
            ui.manual.want = Infinity;
            if (!ui.manual.complete && !ui.manual.error) void readList('manual');
        }
        // A plan the server no longer holds is not read for: its answer is known, and a failing status read must not loop.
        if (state === 'ready' && !ui.outdated && ui.excluded.want > ui.excluded.items.length && !ui.excluded.complete && !ui.excluded.error) void readList('excluded');
        if (state === 'done' && ui.outcomes.want > 0 && free.run?.outcomes_ready) {
            const mark = runMark(free.run);
            if (mark !== ui.outcomes.mark && !ui.outcomes.loading) {
                // The trash settled: the same number of rows is read again from the first page, under its new version.
                const { want } = ui.outcomes;
                ui.outcomes = { ...EMPTY_LIST(), want, mark };
            }
            if (!ui.outcomes.complete && ui.outcomes.items.length < ui.outcomes.want && !ui.outcomes.error) void readList('outcomes');
        }
    }

    /** A disclosure opened: its list starts being read, one page's worth. */
    function wantList(view) {
        if (ui[view].want <= 0) ui[view].want = LIST_PAGE;
        syncLists();
    }

    function showMore(view) {
        ui[view].want = ui[view].items.length + LIST_PAGE;
        syncLists();
    }

    function retryList(view) {
        // A failed request resumes where it stopped; an answer that could not be trusted starts the list over.
        const untrusted = ['incomplete', 'moved', 'changing'].includes(ui[view].error);
        Object.assign(ui[view], { error: '', restarts: 0 }, untrusted ? { items: [], ids: new Set(), total: null, version: '', next: 0, complete: false } : {});
        if (view === 'manual' && untrusted) Object.assign(ui, { manualChosen: new Set(), payloadChosen: new Set() });
        paint();
        syncLists();
    }

    /** One POST whose answer is the same envelope as the GET; `measure` marks the measure POST, `removal` a Remove, Free
     *  or Discard ('Remove' | 'Free' | 'Discard'), whose flow is held (`sending`) until it is answered. */
    async function act(request, failure, { measure = false, removal = false } = {}) {
        if (disposed || pending) return;
        pending = true;
        measuring = measure;
        const flow = ui;
        if (removal) flow.sending = true;
        stopPolling();
        controller?.abort();
        const mine = ++generation;
        paint();
        let next = null;
        let failed = null;
        try {
            next = await request();
        } catch (error) {
            failed = error || new Error(fmt(failure));
        }
        pending = false;
        measuring = false;
        flow.sending = false;
        if (disposed) return;
        if (failed) {
            // No HTTP status (also an OK answer whose body could not be read), or a 5xx: the request may have reached the server, and a 5xx can follow a started run (the
            // answer failed after the start). A 4xx and the migration gate answered before any handler ran, so they are
            // definite. An unknown one is never sent again; a read says what happened, and the toast claims neither way
            // (`failure` says nothing was removed; the browser's own text says nothing).
            const unknown = !failed.status || failed.status >= 500 && !isStoreMigrating(failed);
            const lost = Boolean(removal && unknown);
            if (lost) Object.assign(flow, { postUnknown: removal, confirming: true });
            showToast(lost ? fmt(`The answer to ${removal === 'Free' || removal === 'Discard' ? removal : 'Remove'} was lost; nothing is sent again.`)
                : failed.message || fmt(failure), 'warn');
            paint();
            if ((mine === generation || removal) && onScreen()) void refresh();
            else schedule();
            return;
        }
        // A hide moved the generation while the POST was out: a hidden tab reads nothing until it is shown again
        // (onSubtab/onPage), and a shown one reads now rather than trust an answer it stopped waiting for.
        if (mine === generation) apply(next);
        else {
            paint();
            if (onScreen()) void refresh();
        }
    }

    function measure() {
        if (response?.counting || measureButton.getAttribute('aria-disabled') === 'true') return Promise.resolve();
        return act(() => apiClient.measureStorage(), 'Storage could not be measured.', { measure: true });
    }

    const stopCount = () => act(() => apiClient.cancelStorageMeasure(), 'The count could not be stopped.');
    const stopFree = () => act(() => apiClient.cancelStorageFree(), 'Freeing could not be stopped.').then(refocusTray);

    /** The answer's new plan opens the flow; until then the dismissed one stays dismissed. */
    function preview() {
        // The owner's new start: a refusal's sentence has been read. A lost answer stays unknown and is still said.
        Object.assign(ui, { notice: '', outdated: '' });
        return act(() => apiClient.previewStorageFree(), 'Temporary space could not be listed. Nothing was removed.').then(refocusTray);
    }

    /** One POST for this plan; a refusal says why and a stale list stops offering Remove. Nothing is ever resent. */
    async function postRemoval(send, failure, action) {
        ui.notice = '';  // the owner's next send: an earlier attempt's sentence has been read
        await act(async () => {
            const next = await send();
            if (next?.started === false) {
                showToast(notStarted(next.reason), 'warn');
                if (OUTDATES_PLAN.has(next.reason)) ui.outdated = 'refused';
            }
            return next;
        }, failure, { removal: action });
        refocusTray();
        revealFlow();
    }

    /** The review was the one confirmation: its Remove sends the real ids of exactly the items chosen. */
    async function removeChosen() {
        const free = freeOf(response);
        const items = ui.pool.items.filter((item) => ui.chosen.has(item.id)).map((item) => item.id);
        if (trayState(free, ui.dismissed) !== 'ready' || pending || ui.outdated || ui.postUnknown) return;
        if (free.plan !== ui.plan || !ui.pool.complete || !items.length) return;
        await postRemoval(() => apiClient.freeStorageItems(free.plan, items), 'Nothing was removed.', 'Remove');
    }

    /** The saved groups: the shared confirm dialog, then one POST naming the plan and the checked groups. */
    async function freeSavedGroups() {
        const free = freeOf(response);
        const groups = savedGroups(free).filter((group) => ui.checked.has(group.id)).map((group) => group.id);
        const sendable = () => trayState(freeOf(response), ui.dismissed) === 'ready' && !pending && !ui.outdated && !ui.postUnknown;
        if (!sendable() || !groups.length) return;
        const confirmed = await openConfirmDialog(confirmCopy(free, ui.checked));
        // The dialog was open while the server could answer: the plan must still be this one and still sendable.
        if (!confirmed || disposed || freeOf(response).plan !== free.plan || !sendable()) return;
        await postRemoval(() => apiClient.freeStorage(free.plan, groups), 'Nothing was removed.', 'Free');
    }

    /** The copies chosen by hand: the shared confirm dialog states the whole copy's loss, and only its confirmation sends
     *  one POST of the chosen ids with the acknowledgement. Nothing is sent from a list not read whole, for an id not
     *  chosen, or from a refused plan; the acknowledgement alone never stands in for a choice. */
    async function discardChosen(payload = false) {  // proposals of stored files go the same way, from their own choice
        const free = freeOf(response);
        const sendable = () => trayState(freeOf(response), ui.dismissed) === 'ready' && !pending && !ui.outdated && !ui.postUnknown
            && ui.manualOpen && ui.manual.complete && !ui.manual.error;
        const chosen = payload ? ui.payloadChosen : ui.manualChosen;
        const ids = (payload ? payloadFacts : manualFacts)(ui.manual, chosen).rows.map((item) => item.id);
        if (!sendable() || free.plan !== ui.plan || !ids.length) return;
        const confirmed = await openConfirmDialog((payload ? payloadConfirmCopy : manualConfirmCopy)(ui.manual, chosen));
        // The dialog was open while the server could answer: the plan must still be this one and still sendable.
        if (!confirmed || disposed || freeOf(response).plan !== free.plan || !sendable()) return;
        await postRemoval(() => apiClient.freeStorageManual(free.plan, ids, true), 'Nothing was removed.', 'Discard');
    }

    // A Remove, Free or Discard that is out or whose answer was lost holds the flow: nothing hides or re-chooses it.
    const held = () => ui.sending || ui.postUnknown;

    const dismiss = () => {
        if (held()) return;
        abortLists();
        ui.notice = '';
        ui.dismissed = true;
        ui.saved = false;
        ui.manualOpen = false;
        paint();
        door.focus({ preventScroll: true });
    };

    const onClick = (event) => {
        if (event.currentTarget === measureButton) void measure();
        else if (event.currentTarget === stopButton) void stopCount();
    };
    const onTrayClick = (event) => {
        const target = event.target?.closest?.('button');
        if (!target || target.disabled || target.getAttribute('aria-disabled') === 'true') return;
        const has = (name) => target.hasAttribute(name);
        if (has('data-free-preview')) void preview();
        else if (has('data-free-cancel') || has('data-free-done')) dismiss();
        else if (has('data-free-go')) void removeChosen();
        else if (has('data-free-stop')) void stopFree();
        else if (has('data-free-saved-go')) void freeSavedGroups();
        else if (has('data-free-manual-go') || has('data-free-payload-go')) void discardChosen(has('data-free-payload-go'));
        else if (has('data-free-retry-pool')) retryList('pool');
        else if (has('data-free-retry-excluded')) retryList('excluded');
        else if (has('data-free-retry-manual')) retryList('manual');
        else if (has('data-free-retry-outcomes')) retryList('outcomes');
        else if (has('data-free-more-excluded')) showMore('excluded');
        else if (has('data-free-more-outcomes')) showMore('outcomes');
        else {
            if (held() && !has('data-free-more-picks') && !has('data-free-more-manual')) return;
            if (has('data-free-saved')) ui.saved = true;
            else if (has('data-free-saved-back')) ui.saved = false;
            else if (has('data-free-manual-open') || has('data-free-payload-open')) Object.assign(ui, { manualOpen: true, manualKind: has('data-free-payload-open') ? 'payload' : 'copies' });
            else if (has('data-free-manual-back')) ui.manualOpen = false;
            else if (has('data-free-manual-none')) ui[ui.manualKind === 'payload' ? 'payloadChosen' : 'manualChosen'] = new Set();
            else if (has('data-free-more-manual')) ui.manualShown += MANUAL_ROWS;
            else if (has('data-free-all')) ui.chosen = new Set(ui.pool.items.map((item) => item.id));
            else if (has('data-free-none')) ui.chosen = new Set();
            else if (has('data-free-more-picks')) ui.poolShown += LIST_PAGE;
            else return;
            paint();
            const opened = has('data-free-manual-open') || has('data-free-payload-open');
            if (opened) syncLists();  // its list starts being read, whole
            if (has('data-free-saved') || has('data-free-saved-back') || opened || has('data-free-manual-back')) {
                refocusTray();
                revealFlow();
            }
        }
    };
    const onTrayChange = (event) => {
        const box = event.target?.closest?.('[data-free-group], [data-free-pick], [data-free-manual-pick]');
        if (!box) return;
        if (held()) {
            paint();  // the box shows the choice that was sent again
            return;
        }
        if (box.hasAttribute('data-free-group')) {
            if (box.checked) ui.checked.add(box.dataset.freeGroup);
            else ui.checked.delete(box.dataset.freeGroup);
        } else if (box.hasAttribute('data-free-manual-pick')) {
            // One copy, one choice: only a row the server offered by hand and described can be chosen.
            const copy = ui.manual.complete ? ui.manual.items[Number(box.dataset.freeManualPick)] : null;
            if (!copy || !manualKnown(copy)) {
                paint();
                return;
            }
            const chosen = payloadOf(copy) ? ui.payloadChosen : ui.manualChosen;  // a proposal is never a copy's choice
            if (box.checked) chosen.add(copy.id);
            else chosen.delete(copy.id);
        } else {
            const item = ui.pool.items[Number(box.dataset.freePick)];
            if (!item) return;
            if (box.checked) ui.chosen.add(item.id);
            else ui.chosen.delete(item.id);
        }
        paint();
    };
    // `toggle` does not bubble: a capture listener sees each disclosure of the flow as it opens.
    const onTrayToggle = (event) => {
        if (!event.target?.hasAttribute?.('open')) return;
        const which = event.target.dataset?.freeDisclosure;
        if (which === 'left' && excludedCount(freeOf(response).pool) > 0) wantList('excluded');
        else if (which === 'each') wantList('outcomes');
    };
    /** Show more on a list of deleted projects' folders: draws the next rows, and focus lands on the first of them, where the button was. */
    const onPlacesClick = (event) => {
        const key = event.target?.closest?.('[data-deleted-more]')?.dataset.deletedMore;
        if (!key) return;
        const from = deletedShown[key] || DELETED_ROWS;
        deletedShown[key] = from + DELETED_ROWS;
        paint();
        regions.places.querySelector(`[data-deleted-list="${key}"]`)?.children[from]?.focus({ preventScroll: true });
    };
    // The page shown under either list (live_pages.js), and the window seen again or put away while it is.
    const onShown = () => {
        if (onScreen()) void refresh();
        else cancelRead();
    };
    measureButton.addEventListener('click', onClick);
    stopButton.addEventListener('click', onClick);
    door.addEventListener('click', onTrayClick);
    regions.tray.addEventListener('click', onTrayClick);
    regions.tray.addEventListener('change', onTrayChange);
    regions.tray.addEventListener('toggle', onTrayToggle, true);
    regions.places.addEventListener('click', onPlacesClick);
    const offShown = watchLivePage('storage', state, { shown: onShown, hidden: cancelRead });
    document.addEventListener('visibilitychange', onShown);

    function destroy() {
        if (disposed) return;
        disposed = true;
        cancelRead(), retention.dispose();
        measureButton.removeEventListener('click', onClick);
        stopButton.removeEventListener('click', onClick);
        door.removeEventListener('click', onTrayClick);
        regions.tray.removeEventListener('click', onTrayClick);
        regions.tray.removeEventListener('change', onTrayChange);
        regions.tray.removeEventListener('toggle', onTrayToggle, true);
        regions.places.removeEventListener('click', onPlacesClick);
        offShown();
        unmount();
        document.removeEventListener('visibilitychange', onShown);
    }

    paint();
    if (onScreen()) void refresh();
    return { refresh, measure, destroy };
}
