// Dashboard -> Storage: the whole footprint and coloured bar first, then Cleanup and every folder. The last finished count
// of everything Ouroboros owns (data folder with the engine home, working copies, project folders, Deliverables, the
// installed program), its date and the growth since the count before. `POST /api/storage/measure` starts one complete
// count in a server child; `GET /api/storage` is its passive projection, polled only while this tab is on screen AND a
// count, listing or freeing runs (trash deletion included, not an entry the maintenance child reported stuck), or once
// after an answer a count's admission crossed. The bar is drawn only for a finished count (the owner's choice «Полоса и
// группы», 2026-10-05): five group shares summing to the headline; a new count replaces it only once its places finish.
// Each group folds under its head. Unknown is never zero: a place that could not be listed has no size. Cleanup holds
// Free temporary space (storage_free.js): a pure preview, the ordinary pool read whole by its real ids, one Remove,
// progress and the result in place; finished copies not verified saved are a separate, deliberate form (each id chosen,
// nothing to begin with, the shared confirm dialog as the acknowledgement). Deleted projects' folders: storage_deleted.js.

import { apiClient, isStoreMigrating } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { fmt } from './i18n.js';
import { showToast } from './toast.js';
import { escapeHtmlAttr, escapeHtmlText } from './utils.js';
import { DOTS, durationLabel, formatBytes, freePhaseWords, freeStopResult, isSize, largestPartsHtml, number, plural, signedBytes as signed, whenLabel } from './storage_format.js';
import { DELETED_ROWS, deletedProjectsHtml } from './storage_deleted.js';
import { removerLine } from './storage_removers.js';
import { mountTabSettings, setDashboardAnswerText } from './dashboard.js';
import { canShowOpenedFiles, showOpenedFiles } from './ui_helpers.js';
import { livePageShown, mountLivePage, watchLivePage } from './live_pages.js';
import { EMPTY_LIST, MANUAL_ROWS, OUTDATES_PLAN, acceptPage, attemptSentences, confirmCopy, countProgress, doorOffered, excludedCount, heldFlow, lostNotice, manualConfirmCopy, manualFacts, manualKnown, manualOf, namesPending, notStarted, payloadConfirmCopy, payloadFacts, payloadOf, listRows, resultSentences, savedGroups, trayHtml, trayState, uncounted } from './storage_free.js';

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
    opened_files: { label: 'Files opened from chat', why: 'A file opened from chat in the desktop app gets a copy here. A copy you changed stays until you delete it. An unchanged one is removed by the app’s own cleanup {term} after you last opened it.', parts: true },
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
        // A folder of `opened_files` is the file's name and the start of its digest, which says nothing to a reader.
        const parts = (Array.isArray(place.parts) ? place.parts : []).map((row) => (place.id === 'opened_files' ? { ...row, name: row.name.replace(/-[0-9a-f]{12}$/, '') } : row));
        return {
            id: String(place.id),
            group: STORAGE_GROUPS.some((group) => group.id === place.group) ? place.group : 'other',
            label: fmt(said.label),
            why: said.why ? fmt(said.why, { days, term: plural(days, '{n} day', '{count} days') }) : '',
            bytes: isSize(place.bytes) ? place.bytes : null,
            unmeasured: place.unmeasured === true,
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
 *  known: never zero). */
export function groupRows(rows) {
    return STORAGE_GROUPS.map((group) => {
        const members = rows.filter((row) => row.group === group.id);
        const sized = members.filter((row) => row.bytes !== null);
        return {
            id: group.id,
            label: fmt(group.label),
            members,
            bytes: sized.length ? sized.reduce((sum, row) => sum + row.bytes, 0) : null,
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
    return fmt('Counted {date} — {age}', { date: { own: at.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }) }, age: plural(days, '{n} day ago', '{count} days ago') });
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
        parts.push(...attemptSentences(tray, free.state === 'measuring'), freeStopResult(free));
        if (['listing', 'measuring', 'running'].includes(free.state)) parts.push(freePhaseWords(free));
        else if (state === 'ready' && free.pool?.count > 0) parts.push(fmt('{items} ready to remove.', { items: plural(free.pool.count, '{n} item', '{count} items') }));
        else if (state === 'done') {
            const { problems, spoken } = resultSentences(free);
            parts.push(...problems, spoken);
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
    if (row.bytes === null) notes.push(row.unmeasured ? fmt('Not measured yet.') : row.undecided ? fmt('Not counted: {reason}', { reason: row.undecided }) : fmt('Could not be read.'));
    if (row.otherDisk) notes.push(fmt('on another disk'));
    if (row.caveat && row.growth) notes.push(fmt('(some items could not be read)'));
    if (row.id === 'opened_files' && !canShowOpenedFiles()) notes.push('data/opened_files');  // no button leads there from here
    return `<span class="storage-place-why" data-i18n-fmt="storage.why">${text(notes.filter(Boolean).join(' · '))}</span>`;
}

const removerHtml = (row) => (row.remover
    ? `<span class="storage-place-remover" data-i18n-fmt="storage.remover">${text(row.remover)}</span>` : '');

function memberHtml(row) {
    return `<li class="storage-folder" data-storage-place="${attr(row.id)}"><details class="ui-disclosure storage-folder-fold" data-key="place-${attr(row.id)}">
        <summary data-key="place-${attr(row.id)}-open"><span class="storage-key" data-group="${attr(row.group)}"></span><span class="storage-place-label">${text(row.label)}</span>${sizeCells(row)}</summary>
        <div class="storage-folder-open">${whyLine(row)}${row.split ? `<span class="storage-place-split" data-i18n-fmt="storage.split">${text(row.split)}</span>` : ''}${removerHtml(row)}${largestPartsHtml(row.parts, row.rest, `parts-${row.id}`, `parts-${row.id}-open`)}${row.id === 'opened_files' && canShowOpenedFiles() ? '<button type="button" class="btn btn-default btn-sm" data-opened-files data-key="opened-files">Show files</button>' : ''}</div>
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
    const rowsOf = (places) => placeRows({ places }, response.retention_days ?? 7, response.removers, now);
    // Files opened since this count, or before any, have their row all the same; with the last of them it goes.
    const count = response?.count, counted = (count ? rowsOf(count.places) : []).filter((row) => row.id !== 'opened_files' || response.opened_files !== false);
    if (response?.opened_files && !counted.some((row) => row.id === 'opened_files')) counted.push(...rowsOf([{ id: 'opened_files', group: 'work', bytes: null, unmeasured: true }]));
    if (!counted.length && !count) return '';
    const rows = groupRows(counted).flatMap((group) => [...group.members].sort((a, b) => (b.bytes ?? -1) - (a.bytes ?? -1)));
    const middle = Math.ceil(rows.length / 2);
    const deleted = deletedProjectsHtml(count, { placeLabel: (id) => fmt(words({ id }).label), shown: deletedShown, now });
    return `<div class="storage-folders">${[rows.slice(0, middle), rows.slice(middle)].filter((half) => half.length).map((half) => `<ul>${half.map(memberHtml).join('')}</ul>`).join('')}</div>${deleted}${count ? diskHtml(response, now) : ''}`;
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

/** Replace a region only when its markup changed, keeping open disclosures and the focus by key (compared, never put into
 *  a selector: it can carry an item's id), never from a waiting control to a live one. Returns the scroll that keeps a seen
 *  focused list checkbox where the reader saw it in `scroller` (a re-sort moved it or lines above changed height); else 0. */
function patch(node, html, painted, scroller = null) {
    if (painted.get(node) === html) return 0;
    painted.set(node, html);
    const open = new Set(Array.from(node.querySelectorAll('details[open][data-key]'), (element) => element.dataset.key));
    const active = node.contains(document.activeElement) ? document.activeElement : null;
    const waited = active?.getAttribute?.('aria-disabled') === 'true';
    const [box, was, from] = [scroller?.getBoundingClientRect?.(), active?.getBoundingClientRect?.(), scroller?.scrollTop];
    node.innerHTML = html;
    node.querySelectorAll('details[data-key]').forEach((element) => { if (open.has(element.dataset.key)) element.setAttribute('open', ''); });
    const again = active?.dataset?.key ? Array.from(node.querySelectorAll('[data-key]')).find((element) => element.dataset.key === active.dataset.key) : null;
    const kept = again && (!waited || again.getAttribute('aria-disabled') === 'true');
    if (kept) again.focus({ preventScroll: true });
    const seen = kept && box && was && was.bottom > box.top && was.top < box.bottom && active.dataset.freePick !== undefined;
    const shift = seen ? (again.getBoundingClientRect?.()?.top ?? was.top) - was.top + scroller.scrollTop - from : 0;  // net of a clamp
    // A bar share is a measured runtime value: one narrowly named custom property.
    node.querySelectorAll('[data-share]').forEach((element) => element.style?.setProperty('--storage-share', element.dataset.share));
    return shift;
}

export function initStorage({ state, mount, onTabAnswer = null } = {}) {
    if (!mount) return null;
    const page = document.createElement('div');
    page.id = 'page-storage';
    page.className = 'dashboard-body scroll-fade-y';  // the tab's one root and scroller (style.css "The Dashboard tab body")
    page.innerHTML = `
        <section class="storage-summary ui-card" aria-label="Space used by Ouroboros">
            <p class="storage-announce" data-storage-live data-i18n-fmt="storage.announce" role="status" aria-live="polite"></p>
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
    // The owner's flow state for one plan: the lists read, the items chosen (all, once read), the saved groups checked (none
    // at first); a dismissed list or result hides without asking the server. `sending`: the action out ('Remove', 'Free',
    // 'Discard', 'count'). `postUnknown`: the removal whose answer was lost, never sent again; `confirming` until a read answers.
    // `outdated`: 'refused' or 'read' when the server no longer holds this plan. `notice`: the owner's attempt under a replaced
    // plan (attemptSentences). `manualOpen`: a by-hand screen (`manualKind` 'copies' with `manualChosen`, or 'payload' with
    // `payloadChosen`), nothing chosen to begin with.
    const freshFlow = (plan = null, revision = 0, version = '') => ({ plan, revision, version, pooled: false, chosen: new Set(), checked: new Set(), dismissed: false, saved: false, sending: false, outdated: '',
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
    let pending = 0;  // the POSTs out: another one is dropped until they answer, except one tray Stop that names its operation (act)
    let measuring = false;  // the measure POST out: the one that reads "Measuring…" before the server does
    let stopping = false;  // that named Stop out: a second press of it is dropped
    let disposed = false;
    let generation = 0;
    let controller = null;
    let timer = 0;
    const deletedShown = {};  // how far the owner continued each list of deleted projects' folders

    const onScreen = () => !document.hidden && Boolean(livePageShown('storage'));

    /** A new plan is a new flow: whatever was read or chosen under the last one means nothing now. What happened to the
     *  owner's attempt on it is still said beside the new facts, never merged into them. */
    function syncPlan() {
        const { plan = null, run = null, revision = 0, version = '', state: phase } = freeOf(response);
        if (plan !== ui.plan) {
            abortLists();
            const { dismissed } = ui;
            const notice = ui.postUnknown ? lostNotice(ui.postUnknown) : ui.outdated || ui.notice;
            ui = freshFlow(plan, revision, version);
            ui.dismissed = plan === null ? dismissed : false;
            ui.notice = notice;
        } else if (revision !== ui.revision || version !== ui.version) {
            // Reread the lists that gained sizes (their page version moved). The plan, ids and choices stay, and the rows of
            // the pool and of the by-hand list stay drawn, without their old sizes, until each is whole again (`listRows`).
            abortLists();
            const unsized = (view) => listRows(ui[view]).map(({ bytes, bytes_complete, ...row }) => row);
            const prior = { pool: unsized('pool'), manual: unsized('manual') };
            for (const view of ['pool', 'excluded', 'manual']) ui[view] = { ...EMPTY_LIST(), want: ui[view].want, prior: prior[view] };
            Object.assign(ui, { revision, version });
        }
        // A count of this plan, joined here or started elsewhere, opens the review it counts even when it was dismissed.
        if (phase === 'measuring') ui.dismissed = false;
        // A run of this plan is the answer a lost request could not give. One that began after this list was
        // dismissed has a result to show: only Done dismisses that.
        if (run && !ui.runSeen) Object.assign(ui, { runSeen: true, dismissed: false, postUnknown: false, confirming: false });
    }

    const repaintValue = () => { if (!disposed) setDashboardAnswerText(total, storageValue(response?.count, emptyValue(response, readFailed))); };
    function paint() {
        syncPlan();
        // `waiting`: another POST is out, so the flow's sends would be dropped (act): they say so; choices and its Stop stay live.
        const view = renderStorage(response, { pending: measuring, readFailed, tray: { ...ui, liveProgress: true, waiting: pending > 0 }, deletedShown });
        let top = scroller.scrollTop;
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
        top += patch(regions.tray, view.tray, painted, scroller);
        // A progress tick leaves the list nodes (and native text selections) in place.
        const moving = regions.tray.querySelector('[data-storage-moving]');
        if (moving) setDashboardAnswerText(moving, countProgress(freeOf(response)));
        // The copies drawn now hold their places through a fresh read (`manualEntries`) until the screen is opened anew.
        const drawn = [...regions.tray.querySelectorAll('[data-free-manual-item]')].map((row) => row.getAttribute('data-free-manual-item'));
        if (drawn.length) ui.manualDrawn = drawn;
        panel.hidden = !view.places;
        door.hidden = !view.door;
        door.parentElement.parentElement.classList.toggle('has-door', view.door);
        door.textContent = freeOf(response).run ? fmt('Check again') : fmt('Check for files to remove');
        door.parentElement.hidden = !view.door;  // the empty row takes no room on a phone
        for (const control of [door, stopButton]) control.setAttribute('aria-disabled', pending ? 'true' : 'false');
        if (measureButton.textContent !== view.measure.label) measureButton.textContent = view.measure.label;
        measureButton.setAttribute('aria-disabled', view.measure.busy || pending ? 'true' : 'false');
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

    const working = () => crossed || Boolean(response?.counting) || ['listing', 'measuring', 'running'].includes(freeOf(response).state)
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

    /** A flow action or a fresh answer replaced the focused control: focus moves to the flow's next control that removes
     *  nothing (Stop, Count sizes, Done, Check again, Back, the open list's summary, Cancel, else one that waits), else the door. */
    function refocusTray() {
        if (disposed || regions.tray.contains(document.activeElement)) return;
        const named = (name) => regions.tray.querySelector(`[data-free-${name}]`);
        const next = ['stop', 'measure', 'done', 'preview', 'saved-back', 'manual-back'].map(named).find(Boolean)
            || regions.tray.querySelector('details[open]')?.querySelector('summary') || named('cancel') || regions.tray.querySelector('[aria-disabled="true"]');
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
        // Sizing can reorder the same ids without changing choices. Outcomes move as the trash settles.
        const restart = () => Object.assign(list, { items: [], ids: new Set(), total: null, version: '', next: 0, complete: false, restarts: list.restarts + 1 });
        try {
            while (!list.complete && list.items.length < list.want) {
                // The server's 409 for a version that moved under the list brings the news of a page that moved ('moved').
                const page = await apiClient.storageFreeItems({ plan, view, cursor: list.next, limit: LISTS[view].size, version: list.version, signal: abort.signal })
                    .catch((error) => { if (error?.body?.reason_code === 'view_changed') return null; throw error; });
                if (disposed || list.run !== mine) return;
                const free = freeOf(response);
                const expected = view === 'pool' ? free.pool?.count ?? null : view === 'manual' ? manualOf(free)?.count ?? null : null;
                // A page of another version than the summary shown (another window counted): one status read, which
                // rereads the list itself if the version moved there, else this list again from its first page.
                const problem = page ? acceptPage(list, page, { plan, view, expected, version: view === 'outcomes' ? '' : free.version }) : 'moved';
                if ((problem === 'moved' || problem === 'revision') && list.restarts < LIST_RESTARTS) {
                    restart();
                    if (problem === 'revision') await refresh();
                    if (disposed || list.run !== mine) return;
                } else if (problem) { list.error = problem; return; }
                // The whole pool starts chosen once per plan; a reread keeps the owner's choices by id and drops the rows drawn meanwhile.
                if (view === 'pool' && list.complete) Object.assign(ui, { chosen: new Set(list.items.map((item) => item.id).filter((id) => !ui.pooled || ui.chosen.has(id))), pooled: true });
                if (list.complete) delete list.prior;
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
        const untrusted = ['incomplete', 'moved', 'revision'].includes(ui[view].error);
        Object.assign(ui[view], { error: '', restarts: 0 }, untrusted ? { items: [], ids: new Set(), total: null, version: '', next: 0, complete: false } : {});
        if (view === 'manual' && untrusted) Object.assign(ui, { manualChosen: new Set(), payloadChosen: new Set() });
        paint();
        syncLists();
    }

    /** One POST whose answer is the same envelope as the GET; `measure` marks the measure POST, `removal` a Remove, Free or Discard
     *  ('Remove' | 'Free' | 'Discard') and `count` Count sizes, whose flow is held (`sending`) until it is answered. `stop`, the operation
     *  a tray Stop names, goes at once beside another POST: their answers can cross, so neither is applied and one read follows both. */
    async function act(request, failure, { measure = false, removal = false, count = false, stop = '' } = {}) {
        if (disposed || (pending && (!stop || stopping))) return;
        pending += 1;
        if (measure) measuring = true;
        if (stop) stopping = true;
        const flow = ui;
        if (removal || count) flow.sending = removal || 'count';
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
        pending -= 1;
        if (measure) measuring = false;
        if (stop) stopping = false;
        if (pending) generation += 1;  // the one still out is not applied either: its end reads (`refresh` waits for it)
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
            // Another start that may have landed (a count, a listing, a Stop) is read for, never sent again, until a read answers;
            // Count sizes says so beside its button (`confirming: 'count'`) rather than that it failed.
            else if (unknown) ui.confirming = count ? 'count' : true;
            showToast(lost ? fmt(`The answer to ${removal === 'Free' || removal === 'Discard' ? removal : 'Remove'} was lost; nothing is sent again.`)
                : unknown && count ? fmt('The answer to Count sizes was lost; checking whether the count started.') : failed.message || fmt(failure), 'warn', { translate: false });  // said here, or the error's own words
        } else if (mine === generation) return apply(next);
        // A hide, or a Stop beside another POST, moved the generation: a hidden tab reads nothing until it is shown again
        // (onSubtab/onPage), and a shown one reads, until a read answers, rather than trust an answer it stopped waiting for.
        else ui.confirming = true;
        paint();
        if (onScreen()) void refresh();
        else schedule();
    }

    const measure = () => (response?.counting ? Promise.resolve() : act(() => apiClient.measureStorage(), 'Storage could not be measured.', { measure: true }));
    const stopCount = () => act(() => apiClient.cancelStorageMeasure(), 'The count could not be stopped.');
    // The Stop names the listing, count or run this page saw, so a late one never stops another; without a name it never goes beside another POST.
    const stopFree = ({ operation } = freeOf(response)) => act(() => apiClient.cancelStorageFree(operation), 'Freeing could not be stopped.', { stop: operation }).then(refocusTray);
    /** Count the sizes of the list on screen; a refusal keeps the plan and is said once: another phase or a list the server
     *  replaced by a toast, a count the system could not start by the answer's `free.error` beside Count sizes (`sizesHtml`). */
    const countSizes = () => act(async () => {
        const next = await apiClient.measureStorageFree(ui.plan);
        if (next?.started === false && next.reason !== 'start_failed') showToast(fmt(next.reason === 'busy' ? 'Sizes were not counted: something else is still running.' : 'Sizes were not counted: the list changed.'), 'warn');
        return next;
    }, 'Sizes could not be counted.', { count: true }).then(refocusTray);

    /** The answer's new plan opens the flow; until then the dismissed one stays dismissed. */
    function preview() {
        // The owner's new start: a refusal's sentence has been read. A lost answer stays unknown and is still said.
        Object.assign(ui, { notice: '', outdated: '' });
        return act(() => apiClient.previewStorageFree(), 'Temporary space could not be listed. Nothing was removed.').then(refocusTray);
    }

    /** One POST for this plan; a refusal says why and a stale list stops offering Remove. Nothing is ever resent. */
    async function postRemoval(send, failure, action) {
        // A count seen while the dialog stood open holds the server: the confirmed press is answered, not sent.
        if (freeOf(response).state === 'measuring') return void showToast(notStarted('busy'), 'warn');
        ui.notice = '';  // the owner's next send: an earlier attempt's sentence has been read
        await act(async () => {
            const next = await send();
            if (next?.started === false) {
                showToast(notStarted(next.reason), 'warn');
                if (OUTDATES_PLAN.has(next.reason)) ui.outdated = 'refused';
                // The copies' page moved after the confirmation read it: the same plan is read again, then chosen and confirmed anew.
                if (next.reason === 'view_changed') ui.notice = 'changed';
            }
            return next;
        }, failure, { removal: action });
        refocusTray();
        revealFlow();
    }

    // A Remove, Free or Discard goes only from a ready list, with no POST out and no refusal or lost answer on it.
    const sendable = () => trayState(freeOf(response), ui.dismissed) === 'ready' && !pending && !ui.outdated && !ui.postUnknown;

    /** The review was the one confirmation: its Remove sends the real ids of exactly the items chosen. */
    async function removeChosen() {
        const free = freeOf(response);
        const items = ui.pool.items.filter((item) => ui.chosen.has(item.id)).map((item) => item.id);
        if (!sendable() || free.plan !== ui.plan || !ui.pool.complete || !items.length) return;
        await postRemoval(() => apiClient.freeStorage(free.plan, { items }), 'Nothing was removed.', 'Remove');
    }

    /** The saved groups: the shared confirm dialog, then one POST naming the plan and the checked groups. */
    async function freeSavedGroups() {
        const free = freeOf(response);
        const groups = savedGroups(free).filter((group) => ui.checked.has(group.id)).map((group) => group.id);
        if (!sendable() || !groups.length || namesPending(free, ui)) return;  // the dialog names every pool environment it also deletes
        const confirmed = await openConfirmDialog(confirmCopy(free, ui.checked, listRows(ui.pool)));
        // The dialog was open while the server could answer: the plan must still be this one and still sendable.
        if (!confirmed || disposed || freeOf(response).plan !== free.plan || !sendable() || namesPending(freeOf(response), ui)) return;
        await postRemoval(() => apiClient.freeStorage(free.plan, { groups }), 'Nothing was removed.', 'Free');
    }

    /** The copies chosen by hand: the shared confirm dialog states the whole copy's loss, and only its confirmation sends
     *  one POST of the chosen ids with the acknowledgement. Nothing is sent from a list not read whole, for an id not
     *  chosen, or from a refused plan; the acknowledgement alone never stands in for a choice. */
    async function discardChosen(payload = false) {  // proposals of stored files go the same way, from their own choice
        const free = freeOf(response);
        const ready = () => sendable() && ui.manualOpen && ui.manual.complete && !ui.manual.error;
        const chosen = payload ? ui.payloadChosen : ui.manualChosen;
        const ids = (payload ? payloadFacts : manualFacts)(ui.manual, chosen).rows.map((item) => item.id);
        // Copies and scratch carry the page version the dialog shows (a server without `free.version` gets none); proposals, sized when listed, none.
        const version = !payload && free.version ? ui.manual.version : '';
        if (!ready() || free.plan !== ui.plan || !ids.length) return;
        const confirmed = await openConfirmDialog((payload ? payloadConfirmCopy : manualConfirmCopy)(ui.manual, chosen, uncounted(free)));
        // The dialog was open while the server could answer: the plan must still be this one and still sendable, and a
        // count seen meanwhile moved the page it showed, so nothing goes until the copies are read again and confirmed anew.
        if (!confirmed || disposed || freeOf(response).plan !== free.plan) return;
        if (version && freeOf(response).version !== version) { ui.notice = 'changed'; paint(); }
        else if (ready()) await postRemoval(() => apiClient.freeStorageManual(free.plan, ids, true, version), 'Nothing was removed.', 'Discard');
    }

    const dismiss = () => {
        if (heldFlow(ui)) return;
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
        const retry = ['pool', 'excluded', 'manual', 'outcomes'].find((view) => has(`data-free-retry-${view}`));
        const more = ['excluded', 'outcomes'].find((view) => has(`data-free-more-${view}`));
        if (has('data-free-preview')) void preview();
        else if (has('data-free-cancel') || has('data-free-done')) dismiss();
        else if (has('data-free-go')) void removeChosen();
        else if (has('data-free-stop')) void stopFree();
        else if (has('data-free-measure')) void countSizes();
        else if (has('data-free-saved-go')) void freeSavedGroups();
        else if (has('data-free-manual-go') || has('data-free-payload-go')) void discardChosen(has('data-free-payload-go'));
        else if (retry) retryList(retry);
        else if (more) showMore(more);
        else {
            if (heldFlow(ui) && !has('data-free-more-picks') && !has('data-free-more-manual')) return;
            if (has('data-free-saved')) ui.saved = true;
            else if (has('data-free-saved-back')) ui.saved = false;
            else if (has('data-free-manual-open') || has('data-free-payload-open')) Object.assign(ui, { manualOpen: true, manualKind: has('data-free-payload-open') ? 'payload' : 'copies', manualDrawn: [] });
            else if (has('data-free-manual-back')) ui.manualOpen = false;
            else if (has('data-free-manual-none')) ui[ui.manualKind === 'payload' ? 'payloadChosen' : 'manualChosen'] = new Set();
            else if (has('data-free-more-manual')) ui.manualShown += MANUAL_ROWS;
            else if (has('data-free-all')) ui.chosen = new Set(listRows(ui.pool).map((item) => item.id));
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
        if (heldFlow(ui)) {
            paint();  // the box shows the choice that was sent again
            return;
        }
        if (box.hasAttribute('data-free-group')) {
            if (box.checked) ui.checked.add(box.dataset.freeGroup);
            else ui.checked.delete(box.dataset.freeGroup);
        } else if (box.hasAttribute('data-free-manual-pick')) {
            // One copy, one choice: only a row the server offered by hand and described can be chosen; while the list is read
            // again after a count, one of the rows drawn from before it (Discard waits for the whole list).
            const copy = listRows(ui.manual)[Number(box.dataset.freeManualPick)];
            if (!copy || !manualKnown(copy)) {
                paint();
                return;
            }
            const chosen = payloadOf(copy) ? ui.payloadChosen : ui.manualChosen;  // a proposal is never a copy's choice
            if (box.checked) chosen.add(copy.id);
            else chosen.delete(copy.id);
        } else {
            const item = listRows(ui.pool)[Number(box.dataset.freePick)];  // the rows drawn: while a count's sizes are read again, those before it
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
    /** Show files, or Show more on a list of deleted projects' folders: draws the next rows, focus on the first of them, where the button was. */
    const onPlacesClick = (event) => {
        const key = event.target?.closest?.('[data-deleted-more]')?.dataset.deletedMore;
        if (!key) return void (event.target?.closest?.('[data-opened-files]') && showOpenedFiles());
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
    // Every listener the tab adds, in one table that destroy() removes the same way.
    const listeners = [[measureButton, 'click', onClick], [stopButton, 'click', onClick], [door, 'click', onTrayClick], [regions.tray, 'click', onTrayClick],
        [regions.tray, 'change', onTrayChange], [regions.tray, 'toggle', onTrayToggle, true], [regions.places, 'click', onPlacesClick], [document, 'visibilitychange', onShown],
        [window, 'ouro:language-changed', paint]];  // the lines said here follow the language
    for (const [node, type, handler, capture] of listeners) node.addEventListener(type, handler, capture);
    const offShown = watchLivePage('storage', state, { shown: onShown, hidden: cancelRead });

    function destroy() {
        if (disposed) return;
        disposed = true;
        cancelRead(), retention.dispose();
        for (const [node, type, handler, capture] of listeners) node.removeEventListener(type, handler, capture);
        offShown();
        unmount();
    }

    paint();
    if (onScreen()) void refresh();
    return { refresh, measure, destroy };
}
