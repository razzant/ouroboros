/**
 * One explicit navigation to one place in a room's history (DESIGN "History edges", "Room work status"):
 * the page around a task, or the page a reader left read again, through the chat instance's own history
 * pager and reading intent, and the node such a landing focuses. It keeps no pager, cache, poller or timer
 * of its own; a navigation the reader moved on from (a gesture, another navigation, the room hidden) is
 * dropped before it changes anything.
 */
import { historyNodeIsProtected, historyNodeOnScreen, historyStamps, owesFullRead, shownLine } from './chat_history_replay.js';
import { reconcileDelegatedItems } from './delegated_activity.js';

function cardPosition(card) {
    const data = card?.dataset;
    return data?.historySource ? `${data.historySource}:${data.historyOffset}` : '';
}

// The card's own positional stamp can come from a helper or an earlier episode. After paging it may
// outlive that row. A later address left by a time-only move is useful as an owned source, not a borrowed placement.
function retainedCardPlacement(record, holdsSource) {
    const position = cardPosition(record.root);
    return position && (record.historyIds?.has(position) || (!record.root.dataset.historyLater && holdsSource?.(position))) ? position : '';
}

function retainedCardSource(record, holdsSource) {
    const placement = retainedCardPlacement(record, holdsSource);
    if (placement) return placement;
    const sources = record.historyIds;
    if (!sources?.size) return '';
    const line = record.items?.find(item => sources.has(item.historyId || item.sourceHistoryId));
    return line ? line.historyId || line.sourceHistoryId : sources.values().next().value;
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
 * Include exact technical observations between those fragments, since they prove their join covers the gap.
 * Collect the spans for one selection together, so each card's rows need only one pass. */
function heldLineSources(record, heldItems) {
    if (!record?.items) return [];
    const sources = new Set(), spans = new Map();
    for (const item of heldItems) {
        const view = item?.delegatedView;
        if (!view) continue;
        const own = [view.activity, ...(view.stretch?.members || []), ...view.parts.flatMap(part =>
            [part.from, ...(part.sources || []), ...(part.pieces || []).map(piece => piece.from)])].filter(Boolean);
        for (const activity of own) sources.add(activity);
        const exact = own.filter(activity => Number.isInteger(activity.source?.read_through));
        if (!exact.length) continue;
        const run = view.activity.run_id;
        if (!spans.has(run)) spans.set(run, []);
        spans.get(run).push([Math.min(...exact.map(source => source.after_seq)),
            Math.max(...exact.map(source => source.source.read_through))]);
    }
    if (!sources.size) return [];
    // A row intersects some span iff among starts below its end, the furthest end exceeds its start.
    // Store that prefix maximum in the scratch pairs. This also keeps disjoint selections disjoint.
    for (const list of spans.values()) {
        list.sort((a, b) => a[0] - b[0]);
        for (let i = 1; i < list.length; i++) list[i][1] = Math.max(list[i][1], list[i - 1][1]);
    }
    const spansReach = (activity) => {
        const run = spans.get(activity?.run_id);
        if (!run) return false;
        let low = 0, high = run.length;
        while (low < high) {
            const mid = (low + high) >> 1;
            if (run[mid][0] < activity.source?.read_through) low = mid + 1;
            else high = mid;
        }
        return low > 0 && activity.after_seq < run[low - 1][1];
    };
    return record.items.filter(({ activity }) => sources.has(activity) || spansReach(activity))
        .map(row => row.historyId || row.sourceHistoryId).filter(Boolean);
}

/** Sample the actual reading nodes, not every source of a card whose header happens to be visible. */
export function protectedHistoryRows(feed, records, stamps = historyStamps(feed)) {
    const bounds = feed.getBoundingClientRect(), doc = feed.ownerDocument, selection = doc?.getSelection?.();
    const viewport = { getBoundingClientRect: () => bounds };
    const result = new Set(), timelines = new Map(), items = new Map(), heldLines = new Map();
    // Make one index for this sample only, and only if a held heading's placement isn't among its own rows.
    let retained;
    const holdsSource = id => {
        if (!retained) {
            retained = new Set();
            for (const record of records.values()) for (const source of record.historyIds || []) retained.add(source);
        }
        return retained.has(id);
    };
    const protectedNode = node => {
        const box = node?.closest?.('[data-live-timeline]');
        if (!box) return historyNodeIsProtected(node, viewport, selection);
        if (!timelines.has(box)) {
            // Measuring inside a sleeping card forces a layout. Its row already clips every line.
            const row = box.closest?.('[data-laid]');
            const { top, bottom } = row && !historyNodeOnScreen(row, feed, bounds)
                ? { top: 0, bottom: 0 } : box.getBoundingClientRect();
            const clip = { top: Math.max(top, bounds.top), bottom: Math.min(bottom, bounds.bottom) };
            timelines.set(box, { getBoundingClientRect: () => clip });
        }
        return historyNodeIsProtected(node, timelines.get(box), selection);
    };
    // While a helper is read, the line its task's Details stood at and the words selected in it wait for its return (task_map_face.js).
    const waiting = [...records.values()].filter(({ root, left }) => left && root?.dataset?.readingHelper && protectedNode(root))
        .flatMap(({ left: { place, words } }) => [place?.child, words?.[0], words?.[2]]).filter(Boolean);
    for (const [id, node] of stamps) {
        if (!protectedNode(node) && !waiting.some(held => node.contains(held))) continue;
        result.add(id);
        const key = node.dataset?.liveLineKey, record = key && records.get(contentTaskOf(node));
        if (!record) continue;
        if (!items.has(record)) items.set(record, new Map(record.items.map(item => [item.lineKey, item])));
        const item = items.get(record).get(key);
        // One card's held lines are read together below, so a large selection walks its rows once.
        if (!item?.delegatedView) continue;
        if (!heldLines.has(record)) heldLines.set(record, []);
        heldLines.get(record).push(item);
    }
    for (const [record, held] of heldLines) for (const source of heldLineSources(record, held)) result.add(source);
    for (const record of records.values()) {
        const reviews = record.reviewsHostEl, reviewsProtected = protectedNode(reviews);
        // A closed episode's focused heading stands for its physical task's saved rows, not the successor's stamp.
        if (doc?.activeElement && record.episodeDisclosure?.firstElementChild?.contains(doc.activeElement)) {
            for (const source of record.historyIds || []) result.add(source);
        }
        const read = record.modelEl?.querySelector?.('[aria-expanded="true"]')
            || reviewsProtected || [record.summaryButtonEl, record.footEl, record.episodeDisclosure].some(protectedNode)
            || record.root?.dataset?.readingHelper && protectedNode(record.root);  // its own words wait behind its helper's
        const source = read && retainedCardSource(record, holdsSource);
        if (source) result.add(source);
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
 *   expandLine?: (record: Object, key: string) => void | Promise<void>, // the same owner as a reader's opening
 *   readReview?: (id: string, missing: boolean) => ?Promise<unknown>, // join the owner read, requesting one only if needed
 *   reviewReady?: (id: string) => boolean,
 *   show?: (record: Object) => void, // a card Main keeps no more stands again (task_origin.js createQuietCards)
 * }} owners
 */
export function createHistoryReveal({ pager, reading, feed, records, present, expand = () => {}, hydrate = () => {},
    expandLine = () => {}, readReview = () => null, reviewReady = () => true, pin = () => {}, surface = (node) => node, show = () => {} }) {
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
    // The cards around a record, its own first. Someone comes to it: the outermost stands in the feed.
    function stand(record) {
        const chain = [];
        for (let owner = record; owner && !chain.includes(owner); owner = records.get(owner.parentGroupId)) chain.push(owner);
        const top = chain.at(-1), card = top?.root?.hidden ? records.get(top.root.dataset.episodeOf) : top;
        if (card) show(card);
        return chain;
    }

    // A team's map shows the member that holds a target itself (task_map.js surface): a card holding it only through that
    // map, an ancestor on its way up or the map's root, stays as its reader left it.
    const memberOf = (node) => node?.closest?.('.chat-subagents[data-map] .chat-live-card.subagent') || null;
    const throughMap = (card, member) => {
        const box = member?.closest?.('.chat-subagents[data-map]');
        return Boolean(box && card) && card !== member && (box.contains(card) || card.dataset?.taskId === box.dataset.subagentsFor);
    };

    // What a root says itself, put away while a helper is read in its card (task_map_face.js): its map's surface brings
    // the root's words back, so a landing among them is asked whether it shows only then.
    const showOwn = (node) => {
        const card = node?.closest?.('[data-reading-helper]');
        if (card && ![...card.children].some((box) => box.matches('.chat-subagents') && box.contains(node))) surface(node);
    };

    // A deck owns its rows' visibility (including nested lines inside a tucked card), and a team's map the visibility of
    // its members, placed or not yet: their surface opens them before landing.
    const visible = (node) => node?.isConnected && !node.closest?.('[hidden]')
        && (node.getClientRects?.().length !== 0 || node.closest?.('[data-deck-tucked="1"]') || memberOf(node));

    // After a history read: the card, else its own row, else the row the read named. Only task references may
    // substitute a visible work card for a hidden episode; an exact row reference still has to show its own row.
    function landing(taskId, anchor) {
        const root = stand(records.get(taskId))[0]?.root;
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
        showOwn(target);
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

    // A task quote lands on that card; an exact row must instead land on the line itself. What no row's address names
    // (a letter's part) is found by its own `find`.
    function exact(address, id = '', find = null) {
        if (find) return reveal(find());
        if (address.startsWith('task:')) { stand(records.get(address.slice(5))); return reveal(cardOf(address)); }
        // A row is drawn under its address's first 12 hex. A longer digest names it only through the host's read, which
        // matches all of it (chat_chain.resolve_row) and brings back that row's id (`id`, from its caller's anchor):
        // before that read nothing here answers to it.
        const hash = address.startsWith('row:') ? address.lastIndexOf('#') : -1;
        const drawnAs = hash < 0 || address.length <= hash + 13 ? address : id ? address.slice(0, hash + 13) : '';
        const opened = new Map();
        function drawn() {
            const nodes = [...feed.querySelectorAll('[data-row-address], [data-history-id]')].filter(node =>
                !elsewhere(node) && node.dataset.portal !== '1');
            // A gallery tile owns both identities and includes its filename and caption; its wrapper may hold other rows.
            const matches = drawnAs ? nodes.filter(node => node.dataset.rowAddress === drawnAs) : [];
            return matches.find(node => node.matches?.('.chat-gallery-item, .chat-file-item')) || matches[0]
                || (id && nodes.find(node => node.dataset.historyId === id && !node.dataset.rowAddress)) || null;
        }
        let target = drawn();
        if (!target) {
            // A collapsed child card keeps an evolving System line by its source row (`sourceHistoryId`) and the
            // address a Reply to it names (`replyAddress`), never by `historyId` once the page is read again.
            // A line that already carries a different address cannot match this exact reference.
            const names = item => (drawnAs && item.replyAddress === drawnAs)
                || (id && !item.replyAddress && (item.historyId === id || item.sourceHistoryId === id));
            const record = [...records.values()].find(record => shownHere(record) && record.items?.some(names));
            // Before anything opens: a line held by a card this room does not show as its own, at any depth, lands
            // nowhere here; the read decides.
            const chain = stand(record);
            if (!chain.every((owner) => shownHere(owner))) return null;
            const holder = memberOf(record?.root);
            for (const owner of chain) {
                if (!throughMap(owner.root, holder)) disclose(owner, opened);
                if (owner.episodeDisclosure) owner.episodeDisclosure.open = true;
            }
            target = drawn();
        }
        return reveal(target, opened);
    }

    const delegatedDetails = (line) => [...(line?.querySelector('.chat-delegated-activity')?.children || [])]
        .filter(node => node.tagName === 'DETAILS');

    return {
        exact,
        // Whether a reveal of `address` lands here without a read, by a look only: app.js asks before it shows this room,
        // so nothing opens, hydrates or is picked on a map before the reveal itself lands. A task's card as exact() picks
        // it, else its drawn row; by the rule every landing here keeps (`elsewhere`), and none kept hidden.
        draws(address) {
            // A card out of the feed stands again only if it still has work to show (`replyable`, chat_reply.js syncCard).
            const lands = (node) => (node?.isConnected || records.get(node?.dataset.taskId)?.replyable)
                && !elsewhere(node) && !node.closest?.('[hidden]');
            return Boolean(address.startsWith('task:') ? lands(cardOf(address))
                : [...feed.querySelectorAll('[data-row-address]')].some((node) => node.dataset.rowAddress === address && lands(node)));
        },
        pin,
        surface,
        // Reply's caller claims once before any I/O and carries that intent across destination lookup.
        // Task references keep their work-card semantics; only row references require an exact node.
        // A failed read keeps its typed error (the host's reason code); `left`: a page was drawn without it.
        // `ready(page, signal)` reads what the landing needs beyond that page, before it is drawn (pager `around`).
        async reference(address, isCurrent, prepared = null, find = null, ready = null) {
            const result = await read(isCurrent, wanted => pager.around(address, wanted, prepared, ready), false);
            if (!result) return null;
            if (result.status === 'anchor') return result.anchor;
            if (result.status === 'error') return { state: 'unknown', error: result.error };
            if (result.status !== 'applied') return { state: 'unknown' };
            const target = address.startsWith('task:') ? landing(address.slice(5), result.anchor)
                : result.anchor?.row_address === address ? exact(address, result.anchor.history_id, find) : null;
            return target ? { target } : { state: 'unavailable', left: true };
        },
        // Where a return goes: the passage on screen, the page of the reader's chain that holds it (read again
        // if it was let go meanwhile) and whether the reader was following the present: held to the newest
        // message and still at it (a view moved without a gesture, by focus or find in page, is a passage).
        departure(anchor) {
            const present = reading.stick === true && reading.nearBottom() === true;
            const owner = anchorTaskId(anchor), itemOf = record => timelineItemForAnchor(record, anchor);
            const record = records.get(owner), item = itemOf(record);
            // A borrowed page alone need not reconstruct this card. Prefer an owned page, or try only the card's
            // own still-held placement. Geometry may inherit another card's row; exact line and Review keys stay as-is.
            const heading = record?.root && (record.isSubagent || historyNodeInRoom(record.root)) && !anchor?.lineKey && !anchor?.reviewKey;
            const pageOf = id => id && pager.pageOf?.(id);
            const own = heading && retainedCardSource(record), ownCursor = pageOf(own);
            const holdsSource = id => {
                for (const card of records.values()) if (card.historyIds?.has(id)) return true;
                return false;
            };
            const id = heading ? ownCursor && own || retainedCardPlacement(record, holdsSource) : anchor?.historyId
                || cardPosition(anchor?.cardChain?.find(link => cardPosition(link.node))?.node)
                || anchor?.fallbacks?.find((f) => f.historyId)?.historyId || '';
            const group = anchor?.reviewKey && anchor.node?.closest?.('[data-review-group]');
            const review = anchor?.reviewKey ? { group: group?.dataset.reviewGroup,
                expanded: group?.dataset.open === '1', facts: anchor.reviewKey === 'reviewAttemptDetail' } : null;
            const groupState = review?.group && record?.reviewController?.groups.get(review.group);
            const selected = anchor?.reviewKey === 'reviewAttempt' && groupState?.surface === 'skill'
                && groupState.attempts.find(attempt => `${review.group}:${attempt.id}` === anchor.reviewValue);
            const retired = selected?.historyId && !pager.pageOf?.(selected.historyId);
            const reviewed = (review?.group ? reviewSources(record, review.group) : []).filter(source =>
                !selected?.historyId || source === selected.historyId || !retired && pager.pageOf?.(source));
            const sources = [...new Set([...heldLineSources(record, [item]), ...reviewed])];
            const saved = pager.bookmark?.(sources, retired ? selected.historyPage : null);
            const cursor = ownCursor || pageOf(id) || null;
            const held = () => Boolean(pageOf(id));
            const speech = current => JSON.stringify(current?.delegatedView?.parts.map(part => part.text));
            const words = speech(item);
            const target = heading && anchor.historyId ? { ...anchor, historyId: '' } : anchor;
            const place = { anchor: target, cursor: saved || cursor, present, held: saved ? () => pager.heldReturn(saved) : held };
            if (review) place.review = { ...review, fromHistory: Boolean(reviewed.length) };
            if (item?.delegatedView) place.notes = delegatedDetails(anchor.node).map(node => [node.className, node.open]);
            const full = anchor?.lineExpanded && item && shownLine(item, record).fetchedFull;
            if (full) place.full = full;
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
        // True permits exact geometry, false permits an honest fallback, and retry keeps the bookmark.
        async prepareReturn({ anchor, review, notes, full }, current) {
            const wanted = () => current() && present();
            if (!wanted()) return null;
            const owner = anchorTaskId(anchor), record = stand(records.get(owner))[0];
            for (const { node } of anchor.fallbacks || []) {  // and the cards he had below it: a work's message stands by itself
                if (node?.classList?.contains('chat-live-card')) stand(records.get(node.dataset.taskId));
            }
            const body = (anchor.lineKey ? record?.timelineEl : anchor.reviewKey ? record?.reviewsHostEl : null) || record?.root;
            if (!body?.isConnected || body.closest?.('[data-origin-projected="1"]') || !historyNodeInRoom(body)) {
                return !anchor.lineKey && !anchor.reviewKey;
            }
            if (review && !review.fromHistory) {
                const attribute = anchor.reviewKey.replace(/[A-Z]/g, letter => `-${letter.toLowerCase()}`);
                const holdsReview = () => [...body.querySelectorAll(`[data-${attribute}]`)]
                    .some(node => node.dataset[anchor.reviewKey] === anchor.reviewValue);
                const pending = readReview(owner, !holdsReview());
                if (pending) await pending;
                if (!wanted()) return null;
                if (records.get(owner) !== record) return false;
                if (!holdsReview()) return reviewReady(owner) ? false : 'retry';
            }
            const line = anchor.lineKey ? timelineItemForAnchor(record, anchor) : null;
            if (anchor.lineKey && !line) return false;
            if (body !== record.root) showOwn(body);
            if (record.episodeDisclosure?.contains(body)) {
                const holder = records.get(body.closest('.chat-live-card')?.dataset.taskId);
                if (holder) expand(holder);
                record.episodeDisclosure.open = true;
                expand(record);
            } else {
                if (record.isSubagent || record.root?.matches?.('.chat-live-card.subagent')) surface(body);
                // A team map opens its member for a line; a helper returned without its parent has no map.
                if (line && record.root?.dataset.expanded !== '1') expand(record);
            }
            if (review) record.reviewController?.restoreReading(review);
            if (!line || (!anchor.lineExpanded && !notes?.length)) return true;
            if (anchor.lineExpanded) {
                const pending = expandLine(record, line.lineKey);
                if (pending) await pending;
                if (!wanted()) return null;
                if (records.get(owner) !== record || timelineItemForAnchor(record, anchor) !== line) return false;
                // The projection may change when a paired answer leaves the page. A return that neither
                // started nor joined a read falls back to the retained card instead of asking to retry it.
                if (full && full !== shownLine(line, record).fetchedFull) return pending && owesFullRead(line, record) ? 'retry' : false;
            }
            const mounted = [...body.children].find(node => node.dataset.liveLineKey === line.lineKey);
            if (!mounted || (anchor.lineExpanded && mounted.dataset.expanded !== '1')) return false;
            if (notes?.length) {
                const details = delegatedDetails(mounted);
                if (details.length !== notes.length || details.some((node, i) => node.className !== notes[i][0])) return false;
                details.forEach((node, i) => { if (node.open !== notes[i][1]) node.open = notes[i][1]; });
            }
            return true;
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
            const result = await read(isCurrent, (wanted) => pager.revisit(cursor, wanted), false);
            if (!result || result.status === 'applied') return result && true;
            return result.error?.status >= 400 && result.error.status < 500 ? 'gone' : false;
        },
    };
}
