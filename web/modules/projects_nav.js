/**
 * The sidebar's Projects (DESIGN "Shell"). app.js supplies the compact /api/state feed, cursors and request order.
 * Find and Show more read an ordered slice and the rooms still shown (project_catalog.js). Registry changes
 * refresh an open list. A moved message revision refreshes a browse or a find showing rooms beyond the feed.
 * No timer or read acknowledgement here. app.js opens a feed room directly and checks older rows by id.
 * Unread includes all feed rooms and only the older rooms actually listed (unreadRows, onShown, onListRead).
 * The state's count or reservations say whether more rooms exist.
 *
 * A read is as fresh as its request. Requests are ordered by the state reads' own generation (state_snapshots.js):
 * a feed carries the generation it was read under, and a list read or a confirmed change takes the next one, so two
 * reads in one millisecond keep their order. Each Project keeps its newest observation. A complete page can retire
 * only exact addresses asked for. Only Show all and the old server's full list can speak for the whole registry.
 * A read with a gap keeps the rows of its data profile it omits as last observed, takes the rows it names
 * (a rename, a deletion begun), says so with the time of the read that left the rows it kept, and offers to read again;
 * an answer of another data profile keeps nothing of the list held before it.
 * While a read is unanswered, failed or incomplete, nothing is said to be missing. A failed read offers Retry.
 * The resting list and browse sort pins then ordinary rows, newest message first. A browse keeps every shown row.
 * A find takes its order from its first answer, then holds its rows while the query stands. Off the top a repaint
 * anchors the first visible row whose place did not change, and keeps the keyboard on its row wherever it moved.
 */
import { fmt, fmtInto, tr } from './i18n.js';
import { SHELL_ICONS, controlIcon } from './page_icons.js';
import { IDLE_SUMMARY, markWords } from './project_activity.js';
import { pinWords, repositionProjectRowMenu } from './project_create.js';
import { createStatusMark, markView, paintStatusMark } from './status_mark.js';
import { clockTime, dayTime, listTime } from './utils.js';
import { PROJECT_PAGE_SIZE as PAGE, createProjectLookup, listOrder, projectsLeft,
    readProjectWindow, recency, refreshedPage } from './project_catalog.js';
import { withinRequestLifetime } from './api_client.js';

export const PROJECT_LIST_TIMEOUT_MS = 30000;
export { listOrder };
const ELIGIBLE = new Set(['active', 'deleting']);
const listable = (row) => Boolean(row?.id) && ELIGIBLE.has(String(row.lifecycle || 'active'));
const isDeleting = (row) => String(row?.lifecycle || 'active') === 'deleting';

/** A name and a query compare as the text a person reads: compatibility forms, accents and case folded, every run of
 *  space one. Each word of the query must be inside the name, in any order; nothing beyond the letters is guessed. */
function foldName(text) {
    return String(text ?? '').normalize('NFKD').replace(/\p{M}+/gu, '').toLowerCase().replace(/\s+/g, ' ').trim();
}

/** A mark's words go into its place's name (its tooltip and accessible name): the hue is never the only way it is
 *  told. Every row here names itself this way. */
function setActivityOwnerName(owner, baseName, words) {
    if (!owner) return;
    const name = words ? `${baseName} · ${words}` : baseName;
    if (owner.getAttribute('aria-label') !== name) owner.setAttribute('aria-label', name);
    if (owner.title !== name) owner.title = name;
}

/** What the time beside a row's name stands for, in words (its tooltip, its name for readers and its menu): the row's
 *  own fact says whether it is the newest message or, in a room with none yet, its creation; a row without that fact
 *  (an older host) says the moment alone, and an undated row says nothing. Never inferred from equal times. */
export function whenWords(row, now = Date.now()) {
    const time = dayTime(row?.last_message_at, now);
    if (!time) return '';
    if (row.last_message_source === 'message') return fmt('Last message {time}', { time });
    return row.last_message_source === 'created' ? fmt('Created {time}', { time }) : time;
}

/** The one line a row says under its name: what waits for the owner (the waiting question's own opening words when the
 *  room has them, else the sentence that says what waits), else what its work is doing, else nothing. A pause says
 *  what its work was doing as a run does: its two bars and the row's name say Paused. */
export function rowLine(summary = IDLE_SUMMARY) {
    if (summary.owner) return { kind: 'ask', text: summary.ask?.words || summary.note || summary.word || '' };
    if (!['moving', 'still', 'pause'].includes(summary.mark)) return { kind: 'rest', text: '' };
    const text = summary.focus || summary.name || summary.line || summary.word || '';
    return { kind: summary.mark === 'pause' ? 'rest' : 'live', text };
}

export function createProjectsNav({ header, list, feed, feedOrder, nextOrder, reserved, listableCount, activeId,
    isUnread, readList, readPage, profileScope = () => '', foreignProfile = () => false,
    onListRead, onShown, open, openMenu, pin, isPinPending, messagesRevision = () => null }) {
    // `listed` includes provisional matches. Only `found` holds a confirmed order for these words.
    const state = { query: '', browse: null, found: null, budget: PAGE, resume: null, handoff: null };
    // Newest observations by Project id, each with its request order. A page's cursor belongs to one query only.
    let held = null;
    let reading = null;
    let failure = '';      // why the last read failed; '' once one answered
    let listed = new Set();  // the rooms an open find or browse showed at the last paint; none at rest
    let activity = { byChat: new Map() };  // the census index the last patch painted from
    let pointerPress = null;  // the in-flight list press { target, touch }; cleared on click/cancel/menu/focus/key
    let destroyed = false;
    const folded = new Map();  // name → its folded form

    const feedRows = () => (Array.isArray(feed()) ? feed() : []);
    const searching = () => state.query.trim() !== '';
    const beyondFeed = () => searching() || Boolean(state.browse);
    const wholeBrowse = () => !searching() && state.browse?.all;
    const wholeList = () => held && !held.initial && !held.page;
    const currentList = () => wholeList() || (!wholeBrowse() && held?.page?.query === state.query.trim());
    const scopeNow = () => profileScope() ?? '';
    const lookup = createProjectLookup(nextOrder, scopeNow);
    const hasNext = () => held?.page?.key != null;
    // A cleared find's clock can predate the feed's first message dates.
    const basis = () => beyondFeed() && currentList() && held?.page?.basis;
    const orderByTime = (a, b) => listOrder(a, b, basis());
    const placeKey = row => `${row.pinned === true}|${recency(row, basis())}`;
    const failed = () => Boolean(failure) && !reading;
    // A feed row carries its unread from app.js; a listed row's is read from the shared cursors the same way.
    const unreadOf = row => row.chat_id !== 1 && (row._unread ?? (!isDeleting(row) && isUnread(row)));
    const foldOf = (row) => {
        const name = String(row.name || row.id || '');
        if (!folded.has(name)) folded.set(name, foldName(name));
        return folded.get(name);
    };
    const matcher = query => {
        const words = foldName(query).split(' ').filter(Boolean);
        return row => listable(row) && words.every(word => foldOf(row).includes(word));
    };
    const readTime = () => clockTime(held.time);  // the chat's clock: the interface's words, the 24-hour day
    const plain = (row) => { const { _unread, ...copy } = row; return copy; };  // unread is read from the cursors
    const initialFeed = (scope, at = feedOrder()) => ({ initial: true, scope, profile: scope, folded: at,
        wholeAt: 0, absent: new Map(), rows: new Map(feedRows().map(row => [row.id, { row: plain(row), at }])) });

    // A late feed can name a room the page was never asked about. Only a later observation of that address wins.
    function observeFeed() {
        if (!held || foreignProfile()) return;
        const at = feedOrder(), scope = scopeNow(), fresh = at > held.folded;
        if (held.scope !== scope) {
            // A socket can name the profile after a find started. Only a new feed may replace the old view.
            if (!fresh) return;
            if (scope && held.profile === scope) held.scope = scope;  // the page already named it
            else {
                held = initialFeed(scope, at);
                state.found = state.resume = null;
                if (state.browse) state.browse = { ...state.browse, shown: new Set(), hidden: null };
                if (beyondFeed() && !reading) failure ||= fmt('the answer could not be read');
                return;
            }
        }
        // An unscoped document may hear the registry's profile before the socket names the feed's.
        if (held.profile && held.profile !== scope) { held.folded = at; return; }
        if (fresh) {
            held.folded = at;
            if (!beyondFeed() && !wholeList()) {
                const feedIds = new Set(feedRows().map(row => row.id));
                for (const id of held.rows.keys()) if (!feedIds.has(id)) held.rows.delete(id);
            }
        }
        for (const row of feedRows()) {
            const seen = held.rows.get(row.id);
            if (fresh && at > (seen?.at ?? held.absent.get(row.chat_id) ?? held.wholeAt)) {
                held.rows.set(row.id, { row: plain(row), at });
            } else if (held.profile === scope && seen && seen.row.chat_id === row.chat_id && row._unread
                && Number(row.visible_revision) > Number(seen.row.visible_revision)) {
                // A late state response may advance unread without restoring an older name, rank or removed room.
                held.rows.set(row.id, { ...seen, row: { ...seen.row, visible_revision: row.visible_revision } });
            }
        }
    }
    function observeList({ answer, page, checked, confirm, legacy }, { at, time, revision, keep, more, scope }) {
        observeFeed();
        const profile = String(answer.profile_scope ?? ''), complete = answer.complete === true;
        const prior = held.profile === profile && held.scope === scope ? held : null;
        if (!prior && page) state.found = null;
        if (!prior && state.browse) {
            state.browse.shown.clear();
            delete state.browse.hidden;
        }
        if (!page) mergeBrowse(true);
        const before = prior?.rows || new Map();
        const absent = new Map(prior?.absent);
        const live = new Set([...feedRows().map(row => row.id), ...listed]);
        const next = new Map();
        for (const row of answer.projects.filter(listable)) {
            const seen = before.get(row.id);
            next.set(row.id, seen && seen.at > at ? seen : { row, at });
        }
        for (const [id, seen] of before) {
            if (next.has(id)) continue;
            const covered = !page || checked.get(seen.row.chat_id) === id;
            if (seen.at <= at && complete && covered) {
                if (page) absent.set(seen.row.chat_id, at);
                state.browse?.hidden?.delete(id);
            } else if (seen.at > at || !page || live.has(id) || keep.has(id) || page.ranked.has(id)) next.set(id, seen);
        }
        // A later feed supersedes old absence evidence. Do not accumulate a record of former searches.
        for (const [chat, order] of absent) if (order < feedOrder()) absent.delete(chat);
        const older = !complete && Boolean(prior && currentList());
        if (!more && complete && prior?.complete) page = refreshedPage(page, prior.page, next);
        held = { rows: next, at, time: older ? prior.time : time, folded: feedOrder(), revision, complete, profile, older,
            page, legacy, scope, absent, wholeAt: !page && complete ? at : prior?.wholeAt ?? 0 };
        const unavailable = lookup.list(held, keep, checked);
        // A refresh may bring a new match above a full page. Keep the rows already being read and append it.
        if (page?.query && state.found && !more) state.found = [...new Set([...state.found, ...page.ranked])];
        confirm?.(id => next.get(id)?.at > at, unavailable);
    }
    // A find can cover a very deep browse. Park it by reference and carry back only fresh observations of its rows.
    function mergeBrowse(restore) {
        const hidden = state.browse?.hidden;
        if (!hidden) return;
        for (const [id, seen] of held.rows) if (restore || hidden.has(id)) hidden.set(id, seen);
        if (!restore) return;
        held.rows = hidden;
        delete state.browse.hidden;
    }
    // Every Project's newest row: the held list's, or the feed's before one is read.
    function facts() {
        if (!held) return new Map(feedRows().map((row) => [row.id, row]));
        observeFeed();
        return new Map([...held.rows].map(([id, seen]) => [id, seen.row]));
    }
    // One Project's newest row as facts() tells it, without a copy of every row (an open menu reads it at each paint).
    function factOf(id) {
        if (!held) return feedRows().find((row) => row.id === id) || null;
        observeFeed();
        return held.rows.get(id)?.row || null;
    }
    // What this sidebar shows unread: the feed's rooms, hidden or not (a find shows only its matches), and the
    // rooms an open find or browse lists. A room only the held list names is shown nowhere here, so it counts nowhere.
    const unreadRows = () => {
        observeFeed();
        const rows = held ? Array.from(new Set([...feedRows().map(row => row.id), ...listed]), id => held.rows.get(id)?.row) : feedRows();
        return rows.filter(row => listable(row) && unreadOf(row));
    };
    // The resting list: the feed's rooms, each as its newest observation tells it, in the list's order.
    const resting = (rows) => feedRows().map((row) => rows.get(row.id)).filter(listable).sort(orderByTime);
    // Pins lead any order: a row pinned meanwhile ends the pins, one unpinned starts the rest.
    const pinsFirst = (ids, rows) => [...ids.filter((id) => rows.get(id).pinned === true),
        ...ids.filter((id) => rows.get(id).pinned !== true)];
    // Only a feed address opens directly. An older row carries its address for comparison with the exact lookup.
    const pressed = row => row.chat_id !== 1 && (!held || held.profile === scopeNow()) && !foreignProfile()
        && feedRows().some(item => item.id === row.id && item.chat_id === row.chat_id)
        ? row : { id: row.id, name: row.name, expectedChatId: row.chat_id, profileScope: held?.profile };
    // Without a listable count, a reservation outside the feed says only “maybe more” (tombstones keep theirs).
    const roomsBeyond = () => {
        const total = listableCount?.();
        if (Number.isSafeInteger(total) && total >= 0) {
            return Math.max(0, total - feedRows().filter(listable).length);
        }
        const shown = new Set(feedRows().map((row) => Number(row.chat_id)));
        for (const chat of reserved() || []) if (!shown.has(Number(chat))) return true;
        return false;
    };

    // ---- the find field, the list's first control, always there: "+" (New project) ends its row ------------------
    const find = document.createElement('div');
    find.className = 'nav-projects-find ui-search';
    find.setAttribute('role', 'search');
    const glyph = document.createElement('span');
    glyph.className = 'nav-find-glyph';
    glyph.setAttribute('aria-hidden', 'true');
    glyph.innerHTML = SHELL_ICONS.search;
    const input = document.createElement('input');
    input.type = 'search';
    input.className = 'nav-find-input';
    input.addEventListener('focus', () => find.setAttribute('data-focused', ''));
    input.addEventListener('blur', () => find.removeAttribute('data-focused'));
    input.placeholder = 'Find a project';
    input.setAttribute('aria-label', 'Find a project by name');
    input.setAttribute('aria-controls', list.id);
    input.autocomplete = 'off';
    input.spellcheck = false;
    input.setAttribute('enterkeyhint', 'search');
    const clear = document.createElement('button');
    clear.type = 'button';
    clear.className = 'nav-projects-add nav-find-clear';
    clear.innerHTML = SHELL_ICONS.close;
    clear.title = 'Clear search';
    clear.setAttribute('aria-label', 'Clear search');
    clear.hidden = true;
    const status = document.createElement('span');
    status.className = 'nav-find-status';
    status.setAttribute('role', 'status');
    status.setAttribute('aria-live', 'polite');
    status.dataset.i18nSkip = '';
    find.append(glyph, input, clear, status);
    // The whole capsule is the field (style.css: a text cursor): a press on its glyph or padding focuses the words and
    // is never the window's handle in the macOS title band (launcher_window_chrome.py takes no prevented press).
    find.addEventListener('mousedown', (event) => {
        if (event.button !== 0 || event.target === input || clear.contains(event.target)) return;
        event.preventDefault();
        input.focus();
    });
    header.prepend(find);  // owner 13.11: the list starts with its search; "+" ends the same row

    // ---- the list's own commands: Project-row geometry in the meta ink, so none reads as one more Project --------
    const command = (className) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = `nav-projects-more${className ? ` ${className}` : ''}`;
        return button;
    };
    const more = command('');
    const showAll = command('');
    const clearCommand = command('nav-projects-clear');
    const retry = command('');
    const note = document.createElement('p');
    note.className = 'nav-projects-note';
    const labelled = (button, key, params = {}) => {
        button.replaceChildren();
        const words = document.createElement('span');
        fmtInto(words, key, params);
        // Each command shows what it does in the icon column: Show more and Show all projects open the list further
        // (the chevron), Clear search empties the field and returns to the resting list (the field's own ×).
        const glyph = button === clearCommand ? SHELL_ICONS.close
            : button === more || button === showAll ? controlIcon('chevron', 18) : '';
        if (glyph) {
            button.insertAdjacentHTML('afterbegin', glyph);
            button.firstElementChild.setAttribute('aria-hidden', 'true');
        }
        button.append(words);
        return button;
    };
    // The note says words, or a function of the moment for words that tell when the list was read (`asRead`): every
    // patch says those again, so the day they name follows the calendar (`23:40`, from midnight `Nov 29, 23:40`) with no
    // read of its own.
    let noteWords = null;
    const said = (words) => {
        noteWords = typeof words === 'function' ? words : null;
        note.textContent = noteWords ? noteWords() : words;
        note.dataset.i18nSkip = '';
        return note;
    };
    const asRead = (key, params = {}) => () => fmt(key, { ...params, time: readTime() });
    const busy = (button, key) => { labelled(button, key); button.setAttribute('aria-busy', 'true'); return button; };
    const moreOf = left => left === true ? labelled(more, 'Show more') : labelled(more, 'Show {n} more', { n: Math.min(PAGE, left) });
    const leftToShow = (shown, local) => projectsLeft(held.page, shown, local);

    // ---- what the list shows ------------------------------------------------------------------------------------
    function view() {
        const rows = facts();
        const rest = resting(rows);
        const all = [...rows.values()].filter(listable);
        if (searching()) return found(rows, all);
        if (state.browse) return browsed(rows, rest, all);
        const ids = new Set(rest.map((row) => row.id));
        // Show more says how many it adds whenever that is known (owner's sweep 14.11: one control, one wording); only
        // a state that counts no rooms leaves it unsaid.
        const left = wholeList() ? all.filter(row => !ids.has(row.id)).length : roomsBeyond();
        return { shown: rest, after: left ? [moreOf(left)] : [] };
    }

    // A browse shows every room it has shown, sorted with the list: the feed's rooms (a new one too), the rows Show more
    // brought and, from every answer held, the next ones it owes; a room the registry no longer lists goes.
    function browsed(rows, rest, all) {
        const shown = new Set([...state.browse.shown, ...rest.map((row) => row.id)].filter((id) => listable(rows.get(id))));
        const current = currentList();
        const candidates = current ? all.filter(row => !shown.has(row.id) && (!held.page || held.page.ranked.has(row.id))) : [];
        if (current && !reading) {
            // A pin takes no room from the next fifty. A browse retains an unpinned row in its new place.
            for (const row of candidates) if (row.pinned === true) shown.add(row.id);
            const paid = candidates.filter(row => !shown.has(row.id)).sort(orderByTime).slice(0, state.browse.owed);
            for (const row of paid) shown.add(row.id);
            state.browse.owed = held.complete && !hasNext() ? 0 : Math.max(0, state.browse.owed - paid.length);
        }
        state.browse.shown = shown;
        // The state can bring one of the requested rows while the catalog read is out. Finish the same press.
        if (current && state.browse.owed && held.complete && hasNext() && !reading && !failure) load(true);
        const after = [];
        const waiting = Boolean(reading && state.browse.owed);
        if (!current || waiting) {
            after.push(...(failed() ? [said(fmt('Could not load more projects: {error}', { error: failure })),
                labelled(retry, 'Try again')] : [busy(wholeBrowse() ? showAll : more, 'Loading projects…')]));
        } else {
            if (failed()) {
                after.push(said(asRead('Could not read all projects again: {error}. Older rows are as read at {time}.',
                    { error: failure })), labelled(retry, 'Try again'));
            } else if (!held.complete) {
                // The rows it could not read stand as an earlier read left them, or, with none before it, are not here.
                after.push(said(held.older ? asRead('Some projects could not be read again. Older rows are as read at {time}.')
                    : fmt('Some projects could not be read, so they are not listed.')), labelled(retry, 'Try again'));
            }
            const left = leftToShow(shown, candidates.filter(row => !shown.has(row.id)).length);
            if (left && !state.browse.owed) after.push(moreOf(left));
        }
        // A keyboard Retry hands focus to a new row only when the read settles.
        return { shown: [...shown].map((id) => rows.get(id)).sort(orderByTime), after, waiting };
    }

    // A find keeps confirmed matches in place. New matches join in the order the server returned them.
    function found(rows, all) {
        const matches = matcher(state.query), current = currentList() && (state.found !== null || (!reading && !failure));
        const order = (state.found || []).filter((id) => matches(rows.get(id)));
        const known = new Set(order);
        const ranked = current && held.page?.ranked;
        const local = all.filter(row => (!ranked || (!ranked.has(row.id)
            && (!held.complete || known.has(row.id) || held.rows.get(row.id).at > held.at))) && matches(row)).sort(orderByTime);
        const hits = ranked ? [...ranked].map(id => rows.get(id)).filter(matches).concat(local) : local;
        let others = order.filter((id) => rows.get(id).pinned !== true).length;
        for (const row of hits) {
            if (known.has(row.id) || (row.pinned !== true && others >= state.budget)) continue;
            order.push(row.id);
            if (row.pinned !== true) others += 1;
        }
        const ids = pinsFirst(order, rows);
        if (current) state.found = ranked && !held.complete ? ids.filter(id => ranked.has(id) || known.has(id)) : ids;
        if (current && others < state.budget && held.complete && hasNext() && !reading && !failure) load(true);
        const left = current && leftToShow(new Set(order), hits.length - order.length);
        const after = [];
        let spoken;
        if (failed()) {
            spoken = said(!currentList() ? fmt('Could not search all projects: {error}', { error: failure })
                : order.length ? asRead('Could not search all projects again: {error}. These matches are from the list read at {time}.',
                    { error: failure }) : fmt('Could not search all projects again: {error}.', { error: failure })).textContent;
            after.push(note, labelled(retry, 'Try again'));
        } else if (!current || (reading && !hits.length)) {
            spoken = fmt('Searching all projects…');  // unanswered: nothing is said to be missing
            after.push(said(spoken));
            // Read again: both ways on stay where the last answer put them, the keyboard with them.
            if (current && held.complete) after.push(labelled(clearCommand, 'Clear search'), labelled(showAll, 'Show all projects'));
        } else if (!held.complete) {
            // An answer that could not read every row proves no name absent: its matches show, a no-match is never
            // said, and the way to read it again stands beside them; a match it could not read again is as an earlier
            // read left it.
            const partial = said(held.older && hits.length
                ? asRead('Some projects could not be read again. Older rows are as read at {time}.')
                : fmt('Some projects could not be read, so their names were not searched.')).textContent;
            spoken = hits.length ? fmt(hits.length === 1 ? '{n} project found' : '{n} projects found', { n: hits.length })
                : partial;
            after.push(note, labelled(retry, 'Try again'));
        } else if (!hits.length) {
            // The names hold no such words: said of the names, never of the Projects, with both ways on.
            spoken = fmt('No project names contain “{query}”.', { query: state.query.trim() });
            after.push(said(spoken), labelled(clearCommand, 'Clear search'), labelled(showAll, 'Show all projects'));
        } else {
            const total = Number.isSafeInteger(left) ? order.length + left : hits.length;
            spoken = fmt(total === 1 ? '{n} project found' : '{n} projects found', { n: total });
        }
        if (reading && reading.more) after.push(busy(more, 'Loading projects…'));
        else if (left && !failed()) after.push(moreOf(left));
        if (status.textContent !== spoken) status.textContent = spoken;
        return { shown: ids.map(id => rows.get(id)), after, waiting: Boolean(reading) };
    }

    // ---- painting -----------------------------------------------------------------------------------------------
    function itemFor(project, keyed) {
        const deleting = isDeleting(project);
        let item = keyed.get(project.id);
        keyed.delete(project.id);
        if (item && item.classList.contains('is-deleting') !== deleting) { item.remove(); item = null; }
        if (!item) {
            item = document.createElement('div');
            item.dataset.navProjectId = project.id;
            item.className = `nav-project-item${deleting ? ' is-deleting' : ''}`;
            const btn = document.createElement('button');
            btn.className = 'nav-row nav-project-row';
            btn.type = 'button';
            btn.dataset.projectId = project.id;
            // Two lines (owner 12.11, the fifth round): the name and the time of the newest message; under them the
            // one line that matters (what waits for the owner, else what the work is doing) and the row's mark.
            const line1 = document.createElement('span');
            line1.className = 'nav-project-line1';
            const label = document.createElement('span');
            label.className = 'nav-row-label';
            label.dir = 'auto';
            const time = document.createElement('span');
            time.className = 'nav-project-time';
            line1.append(label, time);
            const line2 = document.createElement('span');
            line2.className = 'nav-project-line2';
            const says = document.createElement('span');
            says.className = 'nav-project-says';
            says.dir = 'auto';
            const slot = document.createElement('span');
            slot.className = 'nav-mark-slot';
            slot.append(createStatusMark(document, 'nav-mark'));
            line2.append(says, slot);
            btn.append(line1, line2);
            item.appendChild(btn);
            if (deleting) {
                const deletingStatus = document.createElement('span');
                deletingStatus.className = 'nav-project-deleting-status';
                deletingStatus.textContent = 'Deleting…';
                item.appendChild(deletingStatus);
            } else {
                // Pressing a row opens its Project; pressing the open one again keeps it open (like every reference).
                const openRow = (pointer) => open(pressed(item.project), { pointer });
                btn.addEventListener('click', (event) => {
                    pointerPress = null;
                    openRow(event.detail > 0);
                });
                // Sibling actions, never nested buttons: Pin at line 1's end, ⋯ just before it (drawn, they take the time's place).
                // A finger always opens the row even when Pin is a hit target (on a fine-pointer pinned row or after
                // mouse hover; a long press opens the row menu via row_menu_gesture.js). Keyboard activation (detail=0),
                // a non-touch single click begun on Pin, or a no-pointer semantic detail=1 click on the visibly focused
                // Pin asks for its painted state. A double click's second press may hit a moved neighbour; it pins or
                // opens nothing.
                const pinControl = document.createElement('button');
                pinControl.type = 'button';
                pinControl.className = 'nav-project-pin';
                pinControl.addEventListener('click', (event) => {
                    const from = pointerPress;
                    pointerPress = null;
                    if (event.detail === 0) {
                        pin(item.project, pinControl.dataset.action === 'pin');
                        return;
                    }
                    const isTouch = event.pointerType ? event.pointerType === 'touch' : from?.touch === true;
                    if (isTouch) {
                        if (event.detail === 1) openRow(true);
                        return;
                    }
                    if (event.detail === 1
                        && (from?.target === pinControl || (from?.target !== btn && pinControl.matches(':focus-visible')))) {
                        pin(item.project, pinControl.dataset.action === 'pin');
                    } else if (from?.target !== pinControl) openRow(true);
                });
                item.prepend(pinControl);
                const kebab = document.createElement('button');
                kebab.type = 'button';
                kebab.className = 'nav-project-kebab';
                kebab.innerHTML = SHELL_ICONS.more;  // the shell's one ⋯ (page_icons.js)
                kebab.addEventListener('focus', () => kebab.setAttribute('data-focused', ''));
                kebab.addEventListener('blur', () => kebab.removeAttribute('data-focused'));
                kebab.addEventListener('click', (event) => {
                    event.stopPropagation();
                    // A finger that landed on the row before the hover its tap brought drew the ⋯ under it opens the
                    // row, as on Pin above; a finger that lands on a drawn ⋯ (a mouse hovering beside it) opens the menu.
                    const from = pointerPress;
                    pointerPress = null;
                    const isTouch = event.pointerType ? event.pointerType === 'touch' : from?.touch === true;
                    if (event.detail > 0 && isTouch && from?.target === btn) openRow(true);
                    else openMenu(item, { anchor: kebab });
                });
                item.appendChild(kebab);
            }
        }
        item.project = project;
        item.paintedPlaceKey = placeKey(project);  // the shared project may change before the next repaint
        item.toggleAttribute('data-pinned', project.pinned === true);
        const btn = item.querySelector('.nav-project-row');
        btn.disabled = deleting;
        const label = btn.querySelector('.nav-row-label');
        if (label.textContent !== (project.name || project.id)) label.textContent = project.name || project.id;
        const active = project.id === activeId();
        btn.classList.toggle('active', active);
        if (active) btn.setAttribute('aria-current', 'page');
        else btn.removeAttribute('aria-current');
        const pinControl = item.querySelector('.nav-project-pin');
        if (pinControl) {
            const action = project.pinned === true ? 'unpin' : 'pin';
            if (pinControl.dataset.action !== action) {
                pinControl.dataset.action = action;
                // Unpinned: the pin action. Pinned: the resting pin mark, swapping to slashed Unpin on button hover/focus.
                pinControl.innerHTML = action === 'pin' ? SHELL_ICONS.pin : SHELL_ICONS.pin + SHELL_ICONS.unpin;
            }
            const pending = isPinPending(project.id);
            const words = pinWords(action === 'unpin', pending);
            if (pending) pinControl.setAttribute('aria-disabled', 'true');
            else pinControl.removeAttribute('aria-disabled');
            pinControl.title = fmt(words);
            pinControl.setAttribute('aria-label', fmt(`${words} {name}`, { name: project.name || project.id }));
        }
        const kebab = item.querySelector('.nav-project-kebab');
        if (kebab) {
            // The overlay never enters the row (i18n.js USER_CONTENT): every paint says its ⋯ in the interface language.
            const title = tr('project.kebab_title', 'Project actions');
            if (kebab.title !== title) kebab.title = title;
            kebab.setAttribute('aria-label', fmt('Actions for {name}', { name: project.name || project.id }));
        } else {
            const deletion = item.querySelector('.nav-project-deleting-status');
            deletion.title = project.delete_error || 'Cancellation and cleanup are in progress';
            deletion.toggleAttribute('data-i18n-skip-attrs', Boolean(project.delete_error));  // the server's own words
        }
        return item;
    }

    // Where the list starts to show: its own top, or in a short window, where the whole column scrolls under its
    // pinned head (style.css), that head's foot once the list runs under it; never above the window.
    const shownTop = () => Math.max(list.getBoundingClientRect().top,
        header.closest?.('.sidebar-head')?.getBoundingClientRect().bottom ?? 0, 0);
    const firstInView = () => {
        const top = shownTop();
        return [...list.children].find((el) => el.dataset.navProjectId && el.getBoundingClientRect().bottom > top + 0.5)
            || null;
    };
    // The rows in view, each with what of it shows first whole and that part's top, measured before a repaint moves
    // anything: the row, or for a row the head cuts, the first of its two lines shown whole. The place being read is
    // the first words a reader sees whole, so a cut row taking a line more or less moves nothing under it, and a row
    // the head cuts to no whole line (the air at its foot, a line cut through) is no place: the next one is. None
    // while the list's first row is in view, so what a new message brings to the top shows there.
    function rowsInView() {
        const top = shownTop();
        const rows = [...list.children].filter((el) => el.dataset.navProjectId);
        if (!rows.length || rows[0].getBoundingClientRect().top >= top - 0.5) return [];
        const bottom = Math.min(list.getBoundingClientRect().bottom, window.innerHeight);
        const seen = [];
        for (const el of rows) {
            const box = el.getBoundingClientRect();
            if (box.top >= bottom) break;
            if (box.bottom <= top + 0.5) continue;
            const part = box.top >= top - 0.5 ? el : [...el.querySelectorAll('.nav-project-line1, .nav-project-line2')]
                .find((line) => line.getClientRects().length && line.getBoundingClientRect().top >= top - 0.5);
            if (part) seen.push([el, part === el ? box.top : part.getBoundingClientRect().top, part]);
        }
        return seen;
    }
    // Scroll whatever scrolls (the list, or the whole column in a short window) by what the anchor moved.
    function keepOnScreen(anchor, top) {
        let moved = anchor.getBoundingClientRect().top - top;
        for (let box = list; box && Math.abs(moved) >= 0.5; box = box.parentElement) {
            if (box.scrollHeight <= box.clientHeight) continue;
            const before = box.scrollTop;
            box.scrollTop = before + moved;
            moved -= box.scrollTop - before;
        }
    }

    // Keyed: a row keeps its node (and so its focus, its menu's anchor and its mark's phase) however the list moves.
    function paintRows() {
        if (destroyed) return;
        more.removeAttribute('aria-busy');
        showAll.removeAttribute('aria-busy');
        const beyond = beyondFeed();
        const measured = rowsInView();
        const { shown, after, waiting } = view();
        // The place being read is held by the first row in view whose place in the order holds (its pin and time):
        // a row a new message moves never takes the view with it (style.css turns the engine's anchoring off).
        const next = new Map(shown.map((row) => [row.id, row]));
        const [anchor, anchorTop, part] = measured.find(([el]) => next.has(el.dataset.navProjectId)
            && el.paintedPlaceKey === placeKey(next.get(el.dataset.navProjectId))) || [];
        // The rooms an open find or browse lists count toward the unread app.js shows, so a change of them is said.
        const showing = new Set(beyond ? shown.map((row) => row.id) : []);
        const relisted = showing.size !== listed.size || [...showing].some((id) => !listed.has(id));
        listed = showing;
        const keyed = new Map([...list.children].filter((el) => el.dataset.navProjectId)
            .map((el) => [el.dataset.navProjectId, el]));
        const focused = document.activeElement;
        const ownedFocus = focused && list.contains(focused);
        const nodes = [...shown.map((project) => itemFor(project, keyed)), ...after];
        nodes.forEach((node, index) => {
            if (list.children[index] !== node) list.insertBefore(node, list.children[index] || null);
        });
        const keep = new Set(nodes);
        for (const el of [...list.children]) if (!keep.has(el)) el.remove();
        list.toggleAttribute('data-finding', searching());
        if (!searching() && status.textContent) status.textContent = '';
        markPinGroup();  // the pin group's gap belongs to the geometry we restore
        if (anchor?.isConnected) keepOnScreen(part, anchorTop);
        // Moving an existing node can blur it even though its identity survives.
        if (focused?.isConnected && list.contains(focused) && focused !== document.activeElement) focused.focus({ preventScroll: true });
        // A removed row hands its lost keyboard to Find; a control that already took it keeps it, and a key's Show more
        // whose read failed hands it on below (to Try again).
        else if (ownedFocus && !focused.isConnected && state.handoff?.from !== focused &&
            (!document.activeElement || document.activeElement === document.body || document.activeElement === focused)) {
            keyboardHome()?.focus({ preventScroll: true });
        }
        if (state.handoff && !waiting) handOff(state.handoff, nodes);
        repositionProjectRowMenu();  // anchoring may have scrolled its row after visibility settled
        if (relisted) onShown();  // app.js says its marks and ☰ again, in place: no read, no render
        // A browse, or a find showing a room the feed does not carry, reads its rows again once a room's
        // newest message or what it is (a first message in its creation's second) moved since that list was asked
        // for: only a moved revision reads, a read in flight or a failed one waits (its answer, or Try again, repaints).
        const carried = new Set(feedRows().map(({ id }) => id));
        const older = searching() ? shown.some(row => !carried.has(row.id)) : state.browse;
        if (older && currentList() && !reading && !failure && messagesRevision() !== held.revision) refresh();
    }

    // A key's Show more or Show all hands the keyboard on once, when its rows have settled (read, or the read
    // failed): to the first row it brought; when none came and its command is gone, to Try again or the field.
    // Once the owner has moved the keyboard elsewhere, it stays there.
    function handOff({ before, from }, nodes) {
        state.handoff = null;
        const at = document.activeElement;
        if (at && at !== document.body && at !== from) return;
        const first = nodes.find(node => node.dataset?.navProjectId && !before.has(node.dataset.navProjectId)
            && !node.querySelector('.nav-project-row')?.disabled);
        const fallback = list.contains(retry) ? retry : list.contains(from) ? from : input;
        const target = first?.querySelector('.nav-project-row') || fallback;
        if (at !== target) target.focus();
    }

    /** The marks, times and names of the shown rows, in place: focus, menus and keyboard navigation stay. Every state
     *  read patches, so a time said by the calendar (Yesterday, a weekday) follows a day that changed under an open
     *  window with no read of its own, and so does the time the list's note says it was read at. */
    function patch(activityIndex = activity) {
        activity = activityIndex || activity;
        lookup.feed(feedRows(), feedOrder());
        if (reading && !reading.current()) reading.controller.abort();
        const now = Date.now();
        // What each shown row says now, before any of it is written.
        const rows = [];
        for (const item of list.children) {
            const row = item.project;
            if (!row || !item.dataset.navProjectId) continue;
            const summary = activity.byChat?.get(String(row.chat_id)) || IDLE_SUMMARY;
            const deleting = isDeleting(row);
            const unreadRow = unreadOf(row) && !deleting;
            // A deleting row draws only `Deleting…`; its census fact stays in its name.
            const view = deleting ? markView() : markView({ mark: summary.mark, owner: summary.owner, unread: unreadRow });
            rows.push({ item, row, summary, deleting, unreadRow, view, said: deleting ? null : rowLine(summary),
                when: listTime(row.last_message_at, now), button: item.querySelector('.nav-project-row') });
        }
        // A find's rows grow with their names (style.css `[data-finding]`): a new time or line beside a name there may
        // change a row's height, so the place being read is measured before such a write and kept after it, as a
        // repaint keeps it; a read that changes neither measures nothing.
        const grows = searching() && rows.some(({ button, said, when }) => button.hasAttribute('data-solo') !== !said?.text
            || button.querySelector('.nav-project-time').textContent !== when
            || button.querySelector('.nav-project-says').textContent !== (said?.text || ''));
        const [anchor, anchorTop, part] = (grows && rowsInView()[0]) || [];
        for (const { item, row, summary, deleting, unreadRow, view, said, when, button } of rows) {
            button.toggleAttribute('data-unread', unreadRow);
            paintStatusMark(button.querySelector('.nav-mark'), view);
            const says = button.querySelector('.nav-project-says');
            if (says.textContent !== (said?.text || '')) says.textContent = said?.text || '';
            const kind = said?.kind || '';
            if (says.dataset.kind !== kind) says.dataset.kind = kind;
            // With nothing to say under it, a long name takes both lines; with no mark either, the name stands in the
            // middle of its row (style.css `data-plain`).
            button.toggleAttribute('data-solo', !said?.text);
            item.toggleAttribute('data-plain', !said?.text && view.shape === 'none');
            const time = button.querySelector('.nav-project-time');
            if (time.textContent !== when) time.textContent = when;
            // The pin is said in the row's full name (its tooltip and accessible name) beside its quiet resting glyph.
            // The overlay never enters the row (i18n.js USER_CONTENT): its words are translated here, the name kept.
            const name = [row.name || row.id, row.pinned === true ? fmt('Pinned') : ''].filter(Boolean).join(' · ');
            // A waiting question's words follow the state's in the row's name, as they stand in its line; what its time
            // stands for ends it.
            const asked = !deleting && summary.owner ? summary.ask?.words || '' : '';
            setActivityOwnerName(button, deleting ? `${name} — ${fmt('Deleting…')}${row.delete_error ? ` ${row.delete_error}` : ''}` : name,
                [markWords(summary, unreadRow), asked, whenWords(row, now)].filter(Boolean).join(' · '));
        }
        if (noteWords && note.isConnected) {
            const words = noteWords();
            if (note.textContent !== words) note.textContent = words;
        }
        if (anchor?.isConnected) keepOnScreen(part, anchorTop);
    }

    // Pins lead the list; air before the first row after them is the group's one boundary, no caption (style.css
    // `[data-after-pins]`). An open row menu follows its anchor once the rows have settled, or closes with a row gone.
    function markPinGroup() {
        if (destroyed) return;
        let pinsShown = false;
        let afterPins = null;
        for (const item of list.children) {
            if (!item.classList.contains('nav-project-item')) continue;
            if (item.hasAttribute('data-pinned')) pinsShown = true;
            else if (pinsShown) afterPins ||= item;
        }
        for (const item of list.children) item.toggleAttribute('data-after-pins', item === afterPins);
        repositionProjectRowMenu();
    }

    // Where the keyboard goes when what held it inside the list is gone (a row deleted, archived or no longer found):
    // the list's first control, Find a project, or New project when the field is not shown.
    function keyboardHome() {
        const shown = input.isConnected && !input.closest?.('[hidden]') && input.getClientRects?.().length > 0;
        return shown ? input : header.querySelector('#nav-projects-add');
    }

    function render() {
        if (destroyed) return;
        paintRows();
        patch();
    }

    // ---- reading beyond the feed --------------------------------------------------------------------------------
    function retire() {
        reading?.controller.abort();
        reading = null;
    }

    function load(more = false) {
        const replacing = Boolean(reading);
        if (more && replacing) retire();  // Show more overtook a refresh whose request did not include this step
        if (reading || destroyed) return;
        if (foreignProfile()) { failure = fmt('the answer could not be read'); return; }
        const query = state.query.trim(), scope = scopeNow(), matches = matcher(query);
        const current = () => scope === scopeNow() && !foreignProfile();
        // Keep browsed rows even if a new feed displaces them during a failed first read.
        held ||= initialFeed(scope);
        const same = held.scope === scope;
        const rows = same ? facts() : new Map();
        const feedIds = feedRows().map(row => row.id).filter(id => rows.has(id));
        const shown = new Set(!same ? [] : query ? state.found : [...feedIds, ...state.browse.shown]);
        // Local guesses do not spend a slot or ask the server to repeat a previous search or the hidden browse.
        const keep = new Map();
        for (const id of [...feedIds, ...shown, activeId()]) if (rows.has(id)) keep.set(id, rows.get(id));
        const goal = query ? state.budget : state.browse.owed;
        const prior = same && more && !replacing && currentList() && hasNext() && held.complete && !failure ? held : null;
        const request = { controller: new AbortController(), at: nextOrder(), time: Date.now(), scope, current,
            revision: messagesRevision(), keep, more };
        reading = request;
        const page = wholeBrowse() ? null : readPage;
        const wanted = () => reading === request && !request.superseded && current();
        withinRequestLifetime(signal => readProjectWindow({ readPage: page, readList, signal, query, scope,
            keep, shown, goal, matches, prior, current: wanted }), { signal: request.controller.signal, lifetimeMs: PROJECT_LIST_TIMEOUT_MS })
        .then(result => {
            if (!wanted()) return;
            if (result) observeList(result, request);
            failure = '';
        }).catch((err) => {
            if (!wanted()) return;
            // Only a failed find needs to search a covered browse locally. These guesses never become its order.
            if (same && query && !state.found && state.browse?.hidden) {
                let left = PAGE;
                for (const [id, seen] of state.browse.hidden) {
                    if (held.rows.has(id) || (!seen.row.pinned && !left) || !matches(seen.row)) continue;
                    held.rows.set(id, seen);
                    if (!seen.row.pinned) --left;
                }
            }
            failure = err?.reason === 'expired' ? fmt('Project list did not arrive within {seconds} seconds',
                { seconds: Math.round(PROJECT_LIST_TIMEOUT_MS / 1000) }) : err?.message || 'unknown error';
        }).finally(() => {
            if (reading !== request) return;
            reading = null;
            if (!current()) failure = fmt('the answer could not be read');
            else if (request.superseded) return load();
            render();
            if (current()) onListRead();
        });
    }

    // Registry change or reconnect: read only an open browse or find again.
    function refresh(id, chat) {
        lookup.changed(id, chat);
        if (destroyed || !beyondFeed()) return;
        retire();
        load();
        // No-match is no longer said while this is unanswered; rows and focus stay. A failure says nothing is missing,
        // so it stands with its Try again until this read answers.
        if (!failure) render();
    }

    function setQuery(value, { typed = false, handoff = null } = {}) {
        const was = searching();
        const now = value.trim() !== '';
        const changed = state.query.trim() !== value.trim();
        // Measure before changing the field or its clear button: WebKit can reveal a focused field while that
        // layout changes, losing the whole-column browsing position before we had a chance to keep it.
        if (now && !was) {
            const row = firstInView();
            state.resume = row && { id: row.dataset.navProjectId, top: row.getBoundingClientRect().top };
        }
        state.query = value;
        if (!typed && input.value !== value) input.value = value;
        clear.hidden = !value;
        if (changed) {
            Object.assign(state, { found: null, budget: PAGE, handoff });
            folded.clear();
            if (now && !was && state.browse && readPage && held && !held.legacy) {
                state.browse.hidden = held.rows;
                const rows = new Map();
                for (const id of [...feedRows().map(row => row.id), activeId()]) {
                    if (held.rows.has(id)) rows.set(id, held.rows.get(id));
                }
                held = { ...held, rows, page: null, initial: true };
            } else mergeBrowse(!now);
            if (readPage && (!wholeList() || reading)) {
                failure = '';
                // Aborting fetch cannot stop the registry scan. Paint local matches now and read only the
                // latest words as soon as this find settles. Clearing or leaving a paging step takes effect now.
                if (was && now && reading && !reading.more && reading.current()) reading.superseded = true;
                else {
                    retire();
                    if (beyondFeed()) load();
                }
            } else if (now && !was && !state.browse) load();
        }
        render();
        let restored = null;
        if (now && !was) {
            // The matches from their first, in whatever scrolls: the list, or a short window's whole column, where the
            // first match comes into view under the pinned head (its scroll margin) and never stays above the view.
            list.scrollTop = 0;
            list.firstElementChild?.scrollIntoView?.({ block: 'nearest', behavior: 'instant' });
        }
        else if (was && !now && state.resume) {
            restored = [...list.children].find((el) => el.dataset.navProjectId === state.resume.id) || null;
            if (restored && !handoff) keepOnScreen(restored, state.resume.top);
            state.resume = null;
        }
        return restored;
    }

    // After Clear or Escape the reader is back where the find began. The keyboard stays in the field while the field
    // shows (in a short window the column may have carried it off, or under the sticky head), else it goes to that
    // row, or the first one in view; neither moves the column again. Typing that empties the field is just typing.
    function settleAfterClear(restored) {
        const box = input.getBoundingClientRect();
        const shown = find.contains(document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2));
        const row = (restored?.isConnected ? restored : firstInView())?.querySelector('.nav-project-row');
        (shown || !row ? input : row).focus({ preventScroll: true });
    }

    // A browse starts from the resting rows as they stand; Show all projects owes every other room.
    const browseFrom = owed => ({ shown: new Set(resting(facts()).map(row => row.id)), owed, all: owed === Infinity });

    // ---- the owner's keys and presses ---------------------------------------------------------------------------
    const rowStops = () => [...list.querySelectorAll(':scope > .nav-project-item > .nav-project-row:not(:disabled), :scope > .nav-projects-more')];
    const onInput = () => setQuery(input.value, { typed: true });
    const onFieldKey = (event) => {
        if (event.isComposing) return;
        if (event.key === 'ArrowDown') {
            const first = rowStops()[0];
            if (first) { event.preventDefault(); first.focus(); }
        } else if (event.key === 'Enter' && searching()) {
            const first = list.querySelector(':scope > .nav-project-item > .nav-project-row:not(:disabled)');
            event.preventDefault();
            if (first) first.click();
        } else if (event.key === 'Escape' && input.value) {
            event.preventDefault();  // the field's own Escape: the drawer or the room stays (layers.js)
            settleAfterClear(setQuery(''));
        }
    };
    const onListKey = (event) => {
        pointerPress = null;
        if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
        const stops = rowStops();
        const at = stops.indexOf(document.activeElement);
        if (at < 0) return;
        event.preventDefault();
        const next = stops[at + (event.key === 'ArrowDown' ? 1 : -1)];
        if (next) next.focus();
        else if (event.key === 'ArrowUp') input.focus();
    };
    const onMore = (event) => {
        if (more.getAttribute('aria-busy') === 'true') return;
        const start = !beyondFeed();
        state.handoff = event.detail === 0
            ? { before: new Set([...list.children].map((el) => el.dataset.navProjectId).filter(Boolean)), from: more } : null;
        if (searching()) {
            const rows = facts();  // pin changes can have left more ordinary rows than the last budget
            state.budget = PAGE + (state.found || []).filter(id => rows.get(id)?.pinned !== true).length;
        }
        else if (state.browse) state.browse.owed += PAGE;
        else state.browse = browseFrom(PAGE);
        if (start || hasNext()) load(true);
        render();
    };
    const onClearCommand = () => settleAfterClear(setQuery(''));
    const onShowAll = (event) => {
        if (showAll.getAttribute('aria-busy') === 'true') return;
        state.browse ||= browseFrom(0);
        Object.assign(state.browse, { owed: Infinity, all: true });
        // Register the key before the first repaint removes its button. Hand it on after the full read settles.
        const handoff = event.detail === 0 ? { before: new Set(state.browse.shown), from: showAll } : null;
        const restored = setQuery('', { handoff });
        if (!handoff) settleAfterClear(restored);
    };
    const onRetry = (event) => {
        if (reading) return;
        state.handoff = event.detail === 0
            ? { before: new Set([...list.children].map((el) => el.dataset.navProjectId).filter(Boolean)), from: retry } : null;
        load();
        render();
    };
    const onListPress = (event) => {
        if (event.button > 0) { pointerPress = null; return; }
        const target = event.target.closest?.('.nav-project-pin, .nav-project-row') || null;
        pointerPress = target ? { target, touch: event.pointerType === 'touch' } : null;
    };
    const clearPress = () => { pointerPress = null; };
    const onListFocusIn = (event) => {
        if (!pointerPress) return;
        if (event.target !== pointerPress.target || event.target.matches?.(':focus-visible')) pointerPress = null;
    };
    const bindings = [[input, 'input', onInput], [input, 'keydown', onFieldKey], [clear, 'click', onClearCommand],
        [list, 'keydown', onListKey], [list, 'pointerdown', onListPress], [list, 'pointercancel', clearPress],
        [list, 'contextmenu', clearPress], [list, 'focusin', onListFocusIn],
        [more, 'click', onMore], [clearCommand, 'click', onClearCommand], [showAll, 'click', onShowAll],
        [retry, 'click', onRetry]];
    for (const [node, type, handler] of bindings) node.addEventListener(type, handler);

    return {
        /** The feed changed (app.js renderProjectsNav, a cursor move, a pin): repaint the rows from it. */
        paint: paintRows,
        patch,
        markPinGroup,
        keyboardHome,
        refresh,
        watchLookup: lookup.watch,
        disconnected() {
            lookup.clear();
            if (!reading) return;
            retire();
            failure = fmt('the answer could not be read');
            render();
        },
        /** A pin or deletion must survive any read that started before the change. Until the first catalog
         *  request, app.js owns the only copy of the row. */
        noteChange(id, fields) {
            if (isDeleting(fields)) lookup.changed(id);
            const row = factOf(id) || state.browse?.hidden?.get(id)?.row;  // Find may have covered a pending pin
            if (held && row) held.rows.set(id, { row: { ...plain(row), ...fields }, at: nextOrder() });
        },
        /** Every Project this list shows unread, the feed's hidden or not and those an open find or browse lists: what
         *  ☰ and the re-read of the shared cursors go by. */
        unreadRows,
        /** The row shown for an id as its freshest read tells it, with its unread said; null when no read names it. */
        row(id) {
            const row = factOf(id);
            return row ? { ...row, _unread: unreadOf(row) } : null;
        },
        destroy() {
            destroyed = true;
            lookup.clear();
            retire();
            for (const [node, type, handler] of bindings) node.removeEventListener(type, handler);
            find.remove();
        },
    };
}
