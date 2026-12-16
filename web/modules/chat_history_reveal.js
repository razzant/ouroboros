/**
 * One explicit navigation to one place in a room's history (DESIGN "History edges", "Room work status"):
 * the page around a task, or the page a reader left read again, through the chat instance's own history
 * pager and reading intent, and the node such a landing focuses. It keeps no pager, cache, poller or timer
 * of its own; a navigation the reader moved on from (a gesture, another navigation, the room hidden) is
 * dropped before it changes anything.
 */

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
            const card = anchor?.cardChain?.find((link) => link.node?.dataset?.historySource)?.node.dataset;
            const id = anchor?.historyId || (card ? `${card.historySource}:${card.historyOffset}` : '')
                || anchor?.fallbacks?.find((f) => f.historyId)?.historyId || '';
            // `held()`: whether a page of the chain still holds it at Back's time (one let go is read again first).
            return { anchor, cursor: (id && pager.pageOf?.(id)) || null, present, held: () => Boolean(id && pager.pageOf?.(id)) };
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
