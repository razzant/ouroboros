/** A Projects page returns ordered matches and the exact rooms requested in keep. Only matches advance the cursor.
 * Completeness covers the registry even when a room's history cannot prove activity. Publish each step together
 * so a changed catalog, a new query or a failed second request cannot half-replace the rows or erase a preview. */
import { forgetUnlistedProjectPreviews, projectPreviewCheck } from './chat_preview.js';
import { fmt } from './i18n.js';

export const PROJECT_PAGE_SIZE = 50;
const count = value => value === null || (Number.isSafeInteger(value) && value >= 0);
// Older registries admit 1. The row has a Project id, but its number alone cannot open a room (app.js).
const address = chat => Number.isSafeInteger(chat) && chat > 0;
const unreadable = () => new Error(fmt('the answer could not be read'));

// project_pages._select and projects_summary both keep an explicitly empty date at the end.
// Only a store still dating its history omits the message clock and uses activity instead.
export const recency = (row, basis) => basis !== 'activity' && typeof row.last_message_at === 'string'
    ? row.last_message_at : String(row.last_active_at ?? row.updated_at ?? row.created_at ?? '');

export function listOrder(a, b, basis) {
    if ((a.pinned === true) !== (b.pinned === true)) return a.pinned === true ? -1 : 1;
    const x = recency(a, basis), y = recency(b, basis);
    if (x !== y) return x < y ? 1 : -1;
    return String(a.id) < String(b.id) ? 1 : String(a.id) > String(b.id) ? -1 : 0;
}

// Only the latest press can still open a room. Watch it through the page's leave guard.
// A reference may have no sidebar row and may learn its chat only when the lookup answers.
export function createProjectLookup(nextOrder, scopeNow) {
    let pending;
    return {
        watch({ id, expectedChatId, profileScope }) {
            const request = { id, profile: profileScope ?? scopeNow(), at: nextOrder() };
            pending = request;
            return {
                agrees: answer => (answer?.complete !== false || answer.projects?.length > 0)
                    && (profileScope === undefined || (answer?.profile_scope ?? '') === profileScope)
                    && (expectedChatId == null || !answer?.projects?.length || answer.projects[0]?.chat_id === expectedChatId),
                current: row => pending === request && !request.changedChats?.has(row?.chat_id ?? expectedChatId),
                release() { if (pending === request) pending = null; },
            };
        },
        clear() { pending = null; },
        changed(id, chat) {
            if (!pending) return;
            // An unaddressed registry notice (chat 0) leaves every target uncertain. An ordinary refresh has no notice.
            if (id === pending.id || (!id && chat === 0)) pending = null;
            else if (!id && chat > 0) (pending.changedChats ??= new Set()).add(chat);
        },
        feed(rows, at) {
            if (pending && at > pending.at && pending.profile === scopeNow()
                && rows.some(row => row.id === pending.id && row.lifecycle === 'deleting')) pending = null;
        },
        list({ rows, at, profile, complete, page }, keep, checked) {
            if (!pending || at <= pending.at || profile !== pending.profile) return;
            const seen = rows.get(pending.id);
            // A complete whole list checks every id. A page checks only the requested pairs.
            if (seen ? seen.at > pending.at && seen.row.lifecycle === 'deleting'
                : complete && (!page || checked.get(keep.get(pending.id)?.chat_id) === pending.id)) pending = null;
            // Preview-only pairs stay outside rows. The late answer must match both parts of a retired address.
            const request = pending;
            if (request) return ({ project, chat }) => {
                if (project === request.id) (request.changedChats ??= new Set()).add(chat);
            };
        },
    };
}

// Older cores lack this route. A typed refusal (including one about a profile) never asks for all rooms.
function missingRoute(error) {
    if (error?.status !== 404 && error?.status !== 405) return false;
    const body = error.body ?? error.payload;
    if (body == null || typeof body === 'string') return true;
    return typeof body === 'object' && !Array.isArray(body) && Object.entries(body).every(([key, value]) =>
        ['error', 'message', 'detail'].includes(key) && typeof value === 'string');
}

function checkPage(data, scope) {
    if (!Array.isArray(data?.projects) || typeof data.complete !== 'boolean'
        || (data.next_key !== null && !(typeof data.next_key === 'string' && data.next_key))
        || !['message', 'activity'].includes(data.basis) || !count(data.remaining) || !count(data.total)
        || (data.catalog_revision !== null && typeof data.catalog_revision !== 'string')
        || (scope && data.profile_scope !== scope) || (data.profile_scope != null && typeof data.profile_scope !== 'string')
        || data.projects.some(row => !row?.id || typeof row.id !== 'string' || !address(row.chat_id)
            || !['active', 'deleting'].includes(row.lifecycle || 'active'))) throw unreadable();
}

// A refresh of a deep browse reads its head and the rows on screen. If the catalog is unchanged and the whole
// earlier prefix is still here, the next Show more can continue there without walking those pages again.
export function refreshedPage(page, previous, rows) {
    if (!page?.revision || page.revision !== previous?.revision || page.profile !== previous.profile
        || page.query !== previous.query || page.basis !== previous.basis || page.ranked.size >= previous.ranked.size) return page;
    for (const id of previous.ranked) if (!rows.has(id)) return page;
    for (const id of page.kept) if (previous.ranked.has(id)) page.kept.delete(id);
    return { ...previous, kept: page.kept };
}

// A later feed can introduce rooms without a registry event. Charge only matches this snapshot
// actually returned (including visible keep rows beyond the key) against its count.
export function projectsLeft(page, shown, local) {
    if (page?.key == null) return local;
    if (page.total === null && page.remaining === null) return true;
    let left = page.total ?? page.ranked.size + page.remaining;
    for (const id of shown) if (page.ranked.has(id) || page.kept.has(id)) --left;
    return Math.max(local, left);
}

/** A browse owes `goal` new rows. A find owes `goal` ordinary matches including those already confirmed for these
 * words (`shown`). A fresh page checks their addresses, the feed, the open room and saved previews. */
export async function readProjectWindow({ readPage, readList, signal, query, scope, keep, shown, goal, matches, prior, current = () => true }) {
    const whole = async () => {
        const asked = Date.now(), answer = await readList({ signal });
        if (signal.aborted || !current()) return null;
        if (!Array.isArray(answer?.projects) || 'next_key' in answer
            || (scope && answer.profile_scope && scope !== answer.profile_scope)) throw unreadable();
        return { answer, legacy: Boolean(readPage), confirm: () => forgetUnlistedProjectPreviews(answer, asked) };
    };
    if (!readPage) return whole();
    const keys = new Set();
    let restarted = false;
    for (;;) {
        const cursor = prior?.page;
        let after = cursor?.key ?? null;
        const previews = cursor ? null : projectPreviewCheck(scope);
        const checked = new Map();
        if (!cursor) {
            for (const [id, row] of keep) if (address(row.chat_id)) checked.set(row.chat_id, id);
        }
        const addresses = [...new Set([...checked.keys(), ...(previews?.chats || [])])];
        const ranked = new Set(cursor?.ranked), kept = new Set(cursor?.kept), paid = new Set(), rows = new Map();
        const beyond = new Set([...shown].filter(id => !ranked.has(id) && keep.get(id)?.pinned !== true));
        const offer = row => {
            if (row.pinned === true) return;
            if (query ? (ranked.has(row.id) || shown.has(row.id)) && matches(row)
                : ranked.has(row.id) && !shown.has(row.id)) paid.add(row.id);
        };
        if (cursor) for (const { row } of prior.rows.values()) offer(row);
        if (cursor && paid.size >= goal) return null;  // the last slice already holds this step
        let version = cursor, complete = true, proof = null;
        for (;;) {
            const need = goal - paid.size;
            // Include room for overlaps, also after a refresh put the key above rows already on screen.
            const overlap = query && after === null ? 0 : beyond.size;
            const limit = Math.min(200, need > 0 ? need + overlap : PROJECT_PAGE_SIZE);
            if (signal.aborted || !current()) return null;
            let data;
            try {
                data = await readPage({ mode: query ? 'find' : 'browse', ...(query && { query }), after, limit,
                    ...(after === null && addresses.length && { keep: addresses }) }, { signal });
            } catch (error) {
                if (signal.aborted || !current()) return null;
                if (!restarted && after === null && missingRoute(error)) return whole();
                if (restarted || error.status !== 409
                    || error.body?.error_code !== 'project_catalog_changed') throw error;
                break;  // one fresh read, including every row the reader was looking at
            }
            if (signal.aborted || !current()) return null;
            checkPage(data, scope);
            const profile = data.profile_scope ?? '';
            if (version && (profile !== version.profile || data.catalog_revision !== version.revision
                || data.basis !== version.basis)) throw unreadable();
            version = { profile, revision: data.catalog_revision, basis: data.basis };
            complete &&= data.complete;
            if (after === null) proof = data;
            let ordinary = 0;
            const previousSize = ranked.size;
            for (const row of data.projects) {
                // A different id at the checked address cannot vouch for its absence, even on a complete page.
                if ((checked.has(row.chat_id) && checked.get(row.chat_id) !== row.id)
                    || (keep.has(row.id) && keep.get(row.id).chat_id !== row.chat_id)) throw unreadable();
                const pin = row.pinned === true;
                // The server puts all matching pins first, then at most limit ordinary matches. Remaining rows
                // answer keep, including nonmatches. They cannot decide which matches lead this find.
                const match = matches(row);
                const primary = match && (pin ? after === null : ordinary++ < limit);
                if (primary) { ranked.add(row.id); kept.delete(row.id); beyond.delete(row.id); }
                else if (match && keep.has(row.id)) kept.add(row.id);
                // A preview alone never adds its room to the list.
                if (primary || keep.has(row.id)) rows.set(row.id, row);
                offer(row);
            }
            const key = data.next_key;
            if (key !== null && (key === after || keys.has(key) || ranked.size === previousSize)) throw unreadable();
            if (complete && !ranked.size && (key !== null || data.total > 0)) throw unreadable();
            if (key === null || paid.size >= goal) {
                return {
                    answer: { projects: [...rows.values()], complete, profile_scope: profile },
                    page: { ...version, query, key, ranked, kept, total: complete ? data.total : null,
                        remaining: complete ? data.remaining : null },
                    checked, confirm: complete && previews ? previews.applyCatalogProof.bind(previews, proof) : null,
                };
            }
            keys.add(key);
            after = key;
        }
        restarted = true;
        prior = null;
        keys.clear();
    }
}
