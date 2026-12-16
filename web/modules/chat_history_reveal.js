/**
 * One explicit navigation to one place in a room's history (DESIGN "History edges", "Room work status"):
 * the page around a task, or the page a reader left read again, through the chat instance's own history
 * pager and reading intent, and the node such a landing focuses. It keeps no pager, cache, poller or timer
 * of its own; a navigation the reader moved on from (a gesture, another navigation, the room hidden) is
 * dropped before it changes anything.
 */
import { historyNodeIsProtected, historyStamps } from './chat_history_replay.js';
import { reconcileDelegatedItems } from './delegated_activity.js';

function cardPosition(card) {
    const data = card?.dataset;
    return data?.historySource ? `${data.historySource}:${data.historyOffset}` : '';
}

// An episode carries its own timeline and Reviews inside a different card; a nested
// member's own card, when nearer, still owns its content.
export function contentTaskOf(node) {
    const owner = node?.closest?.('.chat-live-card, [data-episode-task]');
    return owner?.dataset?.episodeTask || owner?.dataset?.taskId;
}
export const anchorTaskId = anchor => anchor?.contentTaskId || anchor?.cardChain?.[0]?.taskId;
export const historyNodeInRoom = node => node?.dataset?.portal !== '1' && node?.dataset?.originProjected !== '1'
    && !node?.parentElement?.closest?.('[data-portal="1"]');

/** Mounted keys preserve selection; the row or lifecycle identity survives replay. */
export function timelineItemForAnchor(record, anchor) {
    if (!anchor?.lineKey || record?.groupId && anchorTaskId(anchor) && record.groupId !== anchorTaskId(anchor)) return null;
    return record?.items?.find(item => anchor.lineHistoryId ? item.historyId === anchor.lineHistoryId
        : anchor.lineLifecycleKey ? item.dedupeKey === anchor.lineLifecycleKey : item.lineKey === anchor.lineKey) || null;
}

const reviewSources = (record, groupId) => record?.reviewController?.groups.get(groupId)?.attempts
    .map(attempt => attempt.historyId).filter(Boolean) || [];

/** A rendered delegated line may contain words and sources from several physical rows of the same run.
 * Include exact technical observations between those fragments, since they prove their join covers the gap. */
function lineSources(record, item) {
    const view = item?.delegatedView;
    if (!view) return [];
    const sources = new Set([view.activity, ...(view.stretch?.members || []), ...view.parts.flatMap(part =>
        [part.from, ...(part.sources || []), ...(part.pieces || []).map(piece => piece.from)])].filter(Boolean));
    const exact = [...sources].filter(activity => Number.isInteger(activity.source?.read_through));
    const lo = Math.min(...exact.map(source => source.after_seq)), hi = Math.max(...exact.map(source => source.source.read_through));
    const run = view.activity.run_id;
    return record.items.filter(({ activity }) => sources.has(activity) || activity?.run_id === run
        && activity.after_seq < hi && activity.source?.read_through > lo)
        .map(row => row.historyId || row.sourceHistoryId).filter(Boolean);
}

/** Sample the actual reading nodes, not every source of a card whose header happens to be visible. */
export function protectedHistoryRows(feed, records, stamps = historyStamps(feed)) {
    const bounds = feed.getBoundingClientRect(), doc = feed.ownerDocument, selection = doc?.getSelection?.();
    const viewport = { getBoundingClientRect: () => bounds };
    const result = new Set(), timelines = new Map(), items = new Map();
    const protectedNode = node => {
        const box = node?.closest?.('[data-live-timeline]');
        if (!box) return historyNodeIsProtected(node, viewport, selection);
        if (!timelines.has(box)) {
            const { top, bottom } = box.getBoundingClientRect();
            const clip = { top: Math.max(top, bounds.top), bottom: Math.min(bottom, bounds.bottom) };
            timelines.set(box, { getBoundingClientRect: () => clip });
        }
        return historyNodeIsProtected(node, timelines.get(box), selection);
    };
    for (const [id, node] of stamps) {
        if (!protectedNode(node)) continue;
        result.add(id);
        const key = node.dataset?.liveLineKey, record = key && records.get(contentTaskOf(node));
        if (!record) continue;
        if (!items.has(record)) items.set(record, new Map(record.items.map(item => [item.lineKey, item])));
        for (const source of lineSources(record, items.get(record).get(key))) result.add(source);
    }
    for (const record of records.values()) {
        const id = cardPosition(record.root);
        const reviews = record.reviewsHostEl, reviewsProtected = protectedNode(reviews);
        // A closed episode's focused heading stands for its physical task's saved rows, not the successor's stamp.
        if (doc?.activeElement && record.episodeDisclosure?.firstElementChild?.contains(doc.activeElement)) {
            for (const source of record.historyIds || []) result.add(source);
        }
        if (id && (record.modelEl?.querySelector?.('[aria-expanded="true"]')
            || reviewsProtected || [record.summaryButtonEl, record.footEl, record.episodeDisclosure].some(protectedNode))) result.add(id);
        if (!reviewsProtected || !historyNodeInRoom(reviews)) continue;
        for (const group of reviews.querySelectorAll('[data-review-group]')) {
            if (protectedNode(group)) for (const source of reviewSources(record, group.dataset.reviewGroup)) result.add(source);
        }
    }
    return result;
}

/**
 * @param {{
 *   pager: { around: Function, revisit: Function, pageOf: (id: string) => ?string },
 *   reading: { claim: () => () => boolean, stick: boolean, nearBottom: () => boolean },
 *   feed: Element,
 *   records: Map<string, { root?: Element, items?: Array<Object>, parentGroupId?: string }>,
 *   present: () => boolean,  // the room is still shown and alive
 *   expand?: (record: Object) => void,  // existing card disclosure/materialization owner
 *   hydrate?: (record: Object, wasOpen: boolean) => void, // the card owner decides if shown Details need a read
 * }} owners
 */
export function createHistoryReveal({ pager, reading, feed, records, present, expand = () => {}, hydrate = () => {}, pin = () => {}, surface = (node) => node }) {
    // One history read for a navigation (the pager lets a window read in flight finish first): null once
    // the reader has moved on.
    async function read(isCurrent, load, claim = true) {
        const claimed = claim ? reading.claim() : () => true;
        const wanted = () => present() && isCurrent() && claimed();
        const result = await load(wanted).catch((error) => ({ status: 'error', error }));
        return wanted() ? result : null;
    }

    // A folded episode's shell names the currently represented card, even if a later episode is not loaded yet.
    const episodeCard = (shell) => records.get(shell?.dataset?.episodeOf)?.root;

    // What a navigation may land on here is this room's own: neither a copy projected from another room nor anything a
    // portal holds (its work, the earlier attempt's team and lines folded into it included, lives in its Project). The
    // portal is Main's one card of that work: a quote of it, or of the attempt folded into it, lands on it, shut.
    const elsewhere = (node) => node?.dataset?.originProjected === '1' || Boolean(node?.parentElement?.closest?.('[data-portal="1"]'));
    // A record whose card (a folded episode's: the card shown in its place) this room shows as its own.
    const shownHere = (record) => {
        const card = record?.root?.hidden ? episodeCard(record.root) : record?.root;
        return card?.dataset?.portal !== '1' && !elsewhere(card);
    };

    // A team's map shows the member that holds a target itself (task_map.js surface): a card holding it only through that
    // map, an ancestor on its way up or the map's root, stays as its reader left it.
    const memberOf = (node) => node?.closest?.('.chat-subagents[data-map] .chat-live-card.subagent') || null;
    const throughMap = (card, member) => {
        const box = member?.closest?.('.chat-subagents[data-map]');
        return Boolean(box && card) && card !== member && (box.contains(card) || card.dataset?.taskId === box.dataset.subagentsFor);
    };

    // A deck owns its rows' visibility (including nested lines inside a tucked card), and a team's map the visibility of
    // its members, placed or not yet: their surface opens them before landing.
    const visible = (node) => node?.isConnected && !node.closest?.('[hidden]')
        && (node.getClientRects?.().length !== 0 || node.closest?.('[data-deck-tucked="1"]') || memberOf(node));

    // After a history read: the card, else its own row, else the row the read named. Only task references may
    // substitute a visible work card for a hidden episode; an exact row reference still has to show its own row.
    function landing(taskId, anchor) {
        const root = records.get(taskId)?.root;
        const card = root?.hidden ? episodeCard(root) : root;
        if (card?.isConnected) return reveal(card);
        const own = [...feed.querySelectorAll('[data-task-id]')]
            .find((node) => node.dataset.taskId === taskId && !node.closest?.('[hidden]'));
        if (own) return reveal(own);
        const id = anchor?.history_id;
        const row = id ? [...feed.querySelectorAll('[data-history-id], [data-source-history-id]')]
            .find((node) => node.dataset.historyId === id || node.dataset.sourceHistoryId === id) || null : null;
        const shell = row?.closest?.('[data-task-id][data-episode-of]');
        return reveal(shell ? episodeCard(shell) : row);
    }

    function disclose(record, opened) {
        if (opened.has(record)) return;
        opened.set(record, record.root?.dataset.expanded === '1');
        expand(record);
    }

    function reveal(target, opened = new Map()) {
        if (!target?.isConnected || target.closest?.('[hidden]') || elsewhere(target)) return null;
        const member = memberOf(target);
        for (let node = target.parentElement; node && node !== feed; node = node.parentElement) {
            if (node.matches?.('details')) node.open = true;
            const record = records.get(node.dataset.taskId);
            if (node.matches?.('.chat-live-card') && record && node.dataset.portal !== '1' && !throughMap(node, member)) {
                disclose(record, opened);
            }
        }
        if (!visible(target)) return null;
        // Earlier episodes have their own native toggle reader; portals have no Details here.
        for (const [record, wasOpen] of opened) {
            if (!record.episodeDisclosure && record.root?.dataset.portal !== '1') hydrate(record, wasOpen);
        }
        return surface(target) || target;
    }

    // A task quote names this room's card, including a Main portal; a folded predecessor names its shown
    // representative, while a child keeps its own card.
    function cardOf(address) {
        const record = records.get(address.slice(5));
        const root = record?.root;
        return root?.hidden ? episodeCard(root) : record?.isSubagent || root?.dataset.rowAddress === address ? root : null;
    }

    // A task quote lands on that card; an exact row must instead land on the line itself.
    function exact(address, id = '') {
        if (address.startsWith('task:')) return reveal(cardOf(address));
        // A row is drawn under its address's first 12 hex. A longer digest names it only through the host's read, which
        // matches all of it (chat_chain.resolve_row) and brings back that row's id (`id`, from its caller's anchor):
        // before that read nothing here answers to it.
        const hash = address.startsWith('row:') ? address.lastIndexOf('#') : -1;
        const drawnAs = hash < 0 || address.length <= hash + 13 ? address : id ? address.slice(0, hash + 13) : '';
        const opened = new Map();
        function find() {
            const nodes = [...feed.querySelectorAll('[data-row-address], [data-history-id]')].filter(node =>
                !elsewhere(node) && node.dataset.portal !== '1');
            // A gallery tile owns both identities and includes its filename and caption; its wrapper may hold other rows.
            const matches = drawnAs ? nodes.filter(node => node.dataset.rowAddress === drawnAs) : [];
            return matches.find(node => node.matches?.('.chat-gallery-item, .chat-file-item')) || matches[0]
                || (id && nodes.find(node => node.dataset.historyId === id && !node.dataset.rowAddress)) || null;
        }
        let target = find();
        if (!target) {
            // A collapsed child card keeps an evolving System line by its source row (`sourceHistoryId`) and the
            // address a Reply to it names (`replyAddress`), never by `historyId` once the page is read again.
            // A line that already carries a different address cannot match this exact reference.
            const names = item => (drawnAs && item.replyAddress === drawnAs)
                || (id && !item.replyAddress && (item.historyId === id || item.sourceHistoryId === id));
            const record = [...records.values()].find(record => shownHere(record) && record.items?.some(names));
            // Before anything opens: a line held by a card this room does not show as its own, at any depth, lands
            // nowhere here; the read decides.
            const chain = [];
            for (let owner = record; owner && !chain.includes(owner); owner = records.get(owner.parentGroupId)) chain.push(owner);
            if (!chain.every((owner) => shownHere(owner))) return null;
            const holder = memberOf(record?.root);
            for (const owner of chain) {
                if (!throughMap(owner.root, holder)) disclose(owner, opened);
                if (owner.episodeDisclosure) owner.episodeDisclosure.open = true;
            }
            target = find();
        }
        return reveal(target, opened);
    }

    return {
        exact,
        // Whether a reveal of `address` lands here without a read, by a look only: app.js asks before it shows this room,
        // so nothing opens, hydrates or is picked on a map before the reveal itself lands. A task's card as exact() picks
        // it, else its drawn row; by the rule every landing here keeps (`elsewhere`), and none kept hidden.
        draws(address) {
            const lands = (node) => node?.isConnected && !elsewhere(node) && !node.closest?.('[hidden]');
            return Boolean(address.startsWith('task:') ? lands(cardOf(address))
                : [...feed.querySelectorAll('[data-row-address]')].some((node) => node.dataset.rowAddress === address && lands(node)));
        },
        pin,
        surface,
        canOlder: () => Boolean(pager?.getState?.()?.canOlder),
        // Reply's caller claims once before any I/O and carries that intent across destination lookup.
        // Task references keep their work-card semantics; only row references require an exact node.
        // A failed read keeps its typed error (the host's reason code); `left`: a page was drawn without it.
        async reference(address, isCurrent, prepared = null) {
            const result = await read(isCurrent, wanted => pager.around(address, wanted, prepared), false);
            if (!result) return null;
            if (result.status === 'anchor') return result.anchor;
            if (result.status === 'error') return { state: 'unknown', error: result.error };
            if (result.status !== 'applied') return { state: 'unknown' };
            const target = address.startsWith('task:') ? landing(address.slice(5), result.anchor)
                : result.anchor?.row_address === address ? exact(address, result.anchor.history_id) : null;
            return target ? { target } : { state: 'unavailable', left: true };
        },
        // Where a return goes: the passage on screen, the page of the reader's chain that holds it (read again
        // if it was let go meanwhile) and whether the reader was following the present: held to the newest
        // message and still at it (a view moved without a gesture, by focus or find in page, is a passage).
        departure(anchor) {
            const present = reading.stick === true && reading.nearBottom() === true;
            // A card's header names no row of its own: the card stands where its earliest row is (chat.js stamps it).
            const card = anchor?.cardChain?.find(link => cardPosition(link.node))?.node;
            const id = anchor?.historyId || cardPosition(card)
                || anchor?.fallbacks?.find((f) => f.historyId)?.historyId || '';
            const owner = anchorTaskId(anchor), itemOf = record => timelineItemForAnchor(record, anchor);
            const record = records.get(owner), item = itemOf(record);
            const group = anchor?.reviewKey && anchor.node?.closest?.('[data-review-group]');
            const review = anchor?.reviewKey ? { group: group?.dataset.reviewGroup,
                expanded: group?.dataset.open === '1', facts: anchor.reviewKey === 'reviewAttemptDetail' } : null;
            const groupState = review?.group && record?.reviewController?.groups.get(review.group);
            const selected = anchor?.reviewKey === 'reviewAttempt' && groupState?.surface === 'skill'
                && groupState.attempts.find(attempt => `${review.group}:${attempt.id}` === anchor.reviewValue);
            const reviewed = (review?.group ? reviewSources(record, review.group) : []).filter(source =>
                // A loaded attempt is addressable even if its controller remembers previously retired siblings.
                !selected?.historyId || source === selected.historyId || pager.pageOf?.(source));
            const sources = [...new Set([...lineSources(record, item), ...reviewed])];
            const saved = pager.bookmark?.(sources);
            const cursor = (id && pager.pageOf?.(id)) || null;
            const held = () => Boolean(id && pager.pageOf?.(id));
            const speech = current => JSON.stringify(current?.delegatedView?.parts.map(part => part.text));
            const words = speech(item);
            const place = { anchor, cursor: saved || cursor, present, held: saved ? () => pager.heldReturn(saved) : held };
            if (review) place.review = review;
            if (words || selected || reviewed.length) place.exact = () => {
                const current = records.get(owner);
                if (words) {
                    // A cold helper postpones rendering, not its claim to these words. Project its loaded
                    // fragments before comparing, without opening the card or asking for details.
                    if (current?._timelineDirty) reconcileDelegatedItems(current);
                    if (speech(itemOf(current)) !== words) return false;
                }
                if (selected && !current?.reviewController?.groups.get(review.group)?.attempts.some(attempt =>
                    attempt.id === selected.id && attempt.historyId === selected.historyId)) return false;
                if (!reviewed.length) return true;
                const mounted = new Set(reviewSources(current, review.group));
                return reviewed.every(source => mounted.has(source));
            };
            return place;
        },
        prepareReturn(anchor, review) {
            const record = records.get(anchorTaskId(anchor));
            const body = (anchor.lineKey ? record?.timelineEl : anchor.reviewKey ? record?.reviewsHostEl : null) || record?.root;
            if (!body?.isConnected || body.closest?.('[data-origin-projected="1"]') || !historyNodeInRoom(body)) return;
            if (record.episodeDisclosure?.contains(body)) {
                const holder = records.get(body.closest('.chat-live-card')?.dataset.taskId);
                if (holder) expand(holder);
                record.episodeDisclosure.open = true;
                expand(record);
            } else if (record.isSubagent || record.root?.matches?.('.chat-live-card.subagent')) surface(body);
            else if (anchor.lineKey) expand(record);
            if (review) record.reviewController?.restoreReading(review);
        },
        // The page around a task: `{ target }` to land on; `{ state }` 'absent' (no message of it in this
        // room's history), 'moved' (another room's) or 'unknown' (the read could not tell, or its drawn page
        // shows nothing of it: `left`, the reader's chain was replaced); null when dropped.
        async task(taskId, isCurrent) {
            const result = await read(isCurrent, (wanted) => pager.around(`task:${taskId}`, wanted));
            if (!result) return null;
            const target = result.status === 'applied' ? landing(taskId, result.anchor) : null;
            if (target) return { target };
            if (result.status === 'applied') return { state: 'unknown', left: true };
            return { state: result.status === 'anchor' ? result.anchor.state : 'unknown' };
        },
        // The page a reader left, read again by its cursor: true once it is drawn, false when the read failed
        // for now, 'gone' when it cannot be read again (the room's view changed), null when dropped.
        async revisit(cursor, isCurrent) {
            const result = await read(isCurrent, (wanted) => pager.revisit(cursor, wanted));
            if (!result || result.status === 'applied') return result && true;
            return result.error?.status >= 400 && result.error.status < 500 ? 'gone' : false;
        },
    };
}
