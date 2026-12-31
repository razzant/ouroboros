/** One call is one card in the room (the owner's choice for how a call reads in the chat): the call's
 * own rows fold into it as lines — the owner's spoken words (`client_message_id` `call:<call>:<item>`),
 * Ouroboros's spoken narration of the same task, the call's work card and its closing notice — and
 * the live captions stream at its end. The transcript is kept, never the call's focus: one's own
 * words running past while one speaks pull attention from the conversation, so a card is one folded
 * line, live or ended, until the owner opens it. The rows stay the room's and stay mounted, only
 * hidden (memory, replies, history and Copy keep reading them); a link Ouroboros sends during the
 * call stays an ordinary message.
 *
 * The opening echo names its call before a task exists; the owner's spoken row later names both.
 * A task is a call once that owner row is seen. A caption that arrives before that row opens the
 * card at the room's end, and the row adopts it. Engines send partial captions as additions and the
 * final one whole; a room row for an utterance retires its caption (the chat paints the row first:
 * it subscribed first), so the words never show twice.
 *
 * The folded work card's `Retried on Standard` mark would be hidden with it, so the call card says it too:
 * it reads `data-standard-retry` of its own task's work card and follows that card's `ouro:work-standard-retry`.
 * A search before the owner's first words stays on the work card, which is not folded until then.
 */
import { fmt, tx } from '/static/modules/i18n.js';

const CALL_PREFIX = 'call:';
const NARRATION = 'model_narration';
// The work card's own statement of its answered Standard retry (chat's standard_retry.js); only the call's built-in
// web search marks a call's work.
const RETRY_EVENT = 'ouro:work-standard-retry';
// How close to the newest message still counts as reading it: the feed then follows the words.
const FOLLOW_SLACK_PX = 48;
const KEPT_CALLS = 4;

/** What a mounted room node is to a call: `{task, kind, call?}` or null for any other row. */
export function callMemberOf(node, callTasks, openings = null) {
    const list = node?.classList;
    if (!list || !(list.contains('chat-bubble') || list.contains('chat-live-card'))) return null;
    if (list.contains('call-caption')) return null;
    const task = String(node.dataset?.taskId || '');
    const clientId = String(node.dataset?.clientMessageId || '');
    const opening = /^call:([^:]+):open$/.exec(clientId);
    if (opening && list.contains('system') && node.dataset.systemType === 'call_open') {
        return { task, kind: 'opening', call: opening[1] };
    }
    if (task && list.contains('user') && clientId.startsWith(CALL_PREFIX)) {
        return { task, kind: 'owner', call: clientId.slice(CALL_PREFIX.length).split(':')[0] };
    }
    if (task && list.contains('system') && openings) {
        // A closing notice answers the opening row (its quote names that row): the reply names the call,
        // so a call nobody joined still gathers its notice and its work card.
        const call = openings.get(String(node.querySelector?.('.chat-quote')?.dataset?.address || ''));
        if (call) return { task, kind: 'notice', call };
    }
    if (!task || !callTasks.has(task)) return null;
    if (list.contains('chat-live-card')) return { task, kind: 'work' };
    // A meeting participant's words are the call's transcript (System rows only to keep them apart from the owner's
    // instructions), never its closing notice (R15-3).
    if (list.contains('system') && node.dataset.systemType === 'call_heard') return { task, kind: 'heard' };
    if (list.contains('assistant') && node.dataset.systemType === NARRATION) return { task, kind: 'ouroboros' };
    if (list.contains('system')) return { task, kind: 'notice' };
    return null;
}

/** "3 min 30 s", "45 s": how long the call's lines span. */
export function callSpan(ms, options) {
    const seconds = Math.max(0, Math.round(Number(ms || 0) / 1000));
    const minutes = Math.floor(seconds / 60);
    const template = !minutes ? '{seconds} s' : seconds % 60 ? '{minutes} min {seconds} s' : '{minutes} min';
    return fmt(template, { minutes, seconds: seconds % 60 }, template, options);
}

function spokenText(node) {
    const message = node.querySelector?.('.message');
    return String((message || node).textContent || '').trim().replace(/^💬\s*/u, '');
}

function setWords(node, words) {
    if (node && node.textContent !== words) node.textContent = words;
}

/** The engine and model a typed opening row names (`data-call-engine`, from the row's `call_engine`), or null: an
 * older opening, or a value that is not exactly that shape, stays the English sentence its words say. */
function engineFactOf(node) {
    try {
        const fact = JSON.parse(node?.dataset?.callEngine || 'null');
        const named = fact && [fact.engine, fact.model].every(name => typeof name === 'string' && name.trim());
        return named && typeof fact.vision === 'boolean' ? { engine: fact.engine, model: fact.model, vision: fact.vision } : null;
    } catch {
        return null;
    }
}

/** The engine line in the reader's language: the names are values, only the sentence around them is translated. */
function engineWords(card, options) {
    const fact = card.engineFact;
    if (!fact) return card.engine;
    const template = fact.vision ? '{engine}, {model}; sees the shared screen' : '{engine}, {model}; no screen vision';
    return fmt(template, { engine: fact.engine, model: fact.model }, template, options);
}

// The default author word every chat surface shares (chat_reply_quote.js `authorOf`): the reader's pin of this
// exact English, else the shared `chat.sender.*` code.
const who = (owner, options) => owner ? tx('You', 'chat.sender.you', options)
    : tx('Ouroboros', 'chat.sender.ouroboros', options);

export function createCallCards({ feed, ws = null, doc = feed?.ownerDocument, live = () => '', sign = null } = {}) {
    const cards = new Map();        // task id, or `call:<id>` before its task is known → card
    const callTasks = new Map();    // task id → call id
    const captions = new Map();     // `call␀item` → caption line
    const settled = new Map();      // call id → item ids the room already holds
    const key = (call, item) => `${call}\u0000${item}`;
    let observer = null;
    let applying = false;

    const following = () => !feed || feed.scrollHeight - feed.scrollTop - feed.clientHeight <= FOLLOW_SLACK_PX;
    const follow = (was) => { if (was && feed) feed.scrollTop = feed.scrollHeight; };
    /** A reader of older messages keeps the row at the top of the view while rows above it fold. */
    function readingAnchor() {
        const node = [...feed.children].find(child => !child.classList?.contains('call-folded')
            && !child.classList?.contains('call-card') && child.offsetTop + child.offsetHeight > feed.scrollTop);
        return node ? { node, top: node.offsetTop } : null;
    }

    function element(tag, className, text) {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (text != null) node.textContent = text;
        return node;
    }

    function createCard(id) {
        const node = element('div', 'call-card');
        const head = element('button', 'call-card-head');
        head.type = 'button';
        const facts = element('span', 'call-card-facts');
        const title = element('span', 'call-card-title');
        // A card that is one notice line reads its phrase as the title and the notice's next step under it.
        const step = element('span', 'call-card-step');
        // The engine line (from the opening row) reads under the title.
        const engineLine = element('span', 'call-card-engine');
        // Its search ran again on Standard: said here while the work card that carries the mark is folded.
        const retry = element('span', 'call-card-retry');
        // The call's own small sign (the visual's, as on Talk) leads the card.
        head.append(sign?.() || element('span', 'call-entry-mark'), title, facts, retry, step, engineLine);
        const lines = element('div', 'call-card-lines');
        // A card that is one notice line keeps that notice's Details (its folded row carries them) under the line.
        const details = element('div', 'call-card-details');
        node.append(head, details, lines);
        const card = { id, task: '', call: '', node, head, title, facts, retry, step, engineLine, lines, details, copies: new Map(),
            open: null, count: 0, span: 0, engine: '', engineFact: null, silent: '', silentStep: '', notices: [], retried: false };
        head.addEventListener?.('click', () => {
            if (card.silent) return;  // one notice line has nothing to open
            const was = following();
            card.open = !isOpen(card);
            paint(card);
            follow(was && card.open);
        });
        cards.set(id, card);
        return card;
    }

    const isLive = card => Boolean(card.call) && live() === card.call;
    const isOpen = card => card.open === true;

    function paint(card) {
        const liveNow = isLive(card);
        // A call nobody joined (or that ended before a word) is one notice line, not a card of nothing;
        // an ended call with neither words nor notice shows nothing until its rows arrive.
        const kind = liveNow ? 'live' : card.silent ? 'silent'
            : (!card.count && !card.notices.length && !card.retried && !card.lines.children?.length ? 'empty' : 'ended');
        card.node.dataset.callCard = kind;
        card.node.hidden = kind === 'empty';
        card.node.dataset.callOpen = isOpen(card) ? '1' : '0';
        card.head.setAttribute?.('aria-expanded', isOpen(card) ? 'true' : 'false');
        card.retry.hidden = !card.retried;
        paintWords(card);
    }

    function paintWords(card, options) {
        setWords(card.title, card.silent || tx('Call', '', options));
        setWords(card.retry, tx('Web search retried on Standard', '', options));
        setWords(card.engineLine, engineWords(card, options));
        card.engineLine.hidden = !card.engineLine.textContent;
        if (card.silent) setWords(card.facts, '');
        else {
            const word = card.count === 1 ? '{n} line' : '{n} lines';
            const lines = fmt(word, { n: card.count }, word, options);
            setWords(card.facts, isLive(card) ? fmt('Live · {lines}', { lines }, 'Live · {lines}', options)
                : card.span ? `${callSpan(card.span, options)} · ${lines}` : lines);
        }
        setWords(card.step, card.silent ? card.silentStep : '');
        card.step.hidden = !card.step.textContent;
    }

    function line(speaker, text) {
        const node = element('div', `call-line ${speaker}`);
        if (speaker !== 'notice' && speaker !== 'heard') {
            node.append(element('span', 'call-line-who', who(speaker === 'owner')));
        }
        node.append(element('span', 'call-line-text', text));
        return node;
    }

    /** The card a call's caption streams into: its task's card, or one opened at the room's end. */
    function cardForCall(call) {
        for (const card of cards.values()) if (card.call === call) return card;
        const card = createCard(`${CALL_PREFIX}${call}`);
        card.call = call;
        const typing = [...feed.children].find(child => child.classList?.contains('typing-bubble'));
        applying = true;
        try { if (typing) feed.insertBefore(card.node, typing); else feed.append(card.node); } finally { applying = false; }
        paint(card);
        return card;
    }

    function cardForTask(task, call) {
        let card = cards.get(task);
        if (card) return card;
        const pending = cards.get(`${CALL_PREFIX}${call}`);
        if (pending) {  // the caption's card is adopted by its task
            cards.delete(pending.id);
            pending.id = task;
            cards.set(task, pending);
            card = pending;
        } else {
            card = createCard(task);
        }
        card.task = task;
        card.call = call || card.call;
        return card;
    }

    /** Fold every call row mounted in the room into its call's card. */
    function scan() {
        if (!feed) return;
        const was = following();
        const anchor = was ? null : readingAnchor();
        const nodes = [...feed.children];
        const openings = new Map();  // opening row address → call id, for the notices that answer it
        for (const node of nodes) {
            const member = callMemberOf(node, callTasks);
            if (member?.kind === 'opening' && node.dataset?.rowAddress) openings.set(node.dataset.rowAddress, member.call);
            if (member?.call && member.task) callTasks.set(member.task, member.call);
        }
        for (const node of nodes) {
            const member = callMemberOf(node, callTasks, openings);
            if (member?.call && member.task) callTasks.set(member.task, member.call);
        }
        const groups = new Map();
        for (const node of nodes) {
            const member = callMemberOf(node, callTasks, openings);
            if (!member) continue;
            const call = member.call || callTasks.get(member.task);
            if (!groups.has(call)) groups.set(call, []);
            groups.get(call).push({ node, ...member });
        }
        applying = true;
        try {
            for (const [call, members] of groups) {
                const task = members.find(member => member.task)?.task;
                fold(task ? cardForTask(task, call) : cardForCall(call), members);
            }
        } finally {
            applying = false;
        }
        if (anchor?.node.isConnected) feed.scrollTop += anchor.node.offsetTop - anchor.top;
        follow(was);
    }

    function fold(card, members) {
        const focused = doc.activeElement;
        const summary = focused?.matches?.('.ui-disclosure summary') && card.node.contains(focused) ? focused : null;
        if (members[0].node.previousElementSibling !== card.node) feed.insertBefore(card.node, members[0].node);
        const spoken = [];
        let first = NaN;
        let last = NaN;
        const notices = [];
        for (const member of members) {
            member.node.classList.add('call-folded');
            if (member.kind === 'opening') {
                // The typed engine fact says it in the reader's language; an opening without one keeps its English sentence.
                const fact = engineFactOf(member.node);
                if (fact) card.engineFact = fact;
                else {
                    const engine = /Engine: ([^]+?)\.?$/u.exec(spokenText(member.node));
                    if (engine) { card.engine = engine[1]; card.engineFact = null; }
                }
                continue;
            }
            if (member.kind === 'work') {
                if (member.task === card.task) card.retried = member.node.dataset.standardRetry === '1';
                continue;
            }
            const text = spokenText(member.node);
            if (!text) continue;
            // The span runs from the first words to the call's end, its closing notice.
            const ts = Number(member.node.dataset.ts);
            if (Number.isFinite(ts)) last = Math.max(Number.isFinite(last) ? last : ts, ts);
            // The closing notice says how the call ended; it reads under the words, not as one of them.
            if (member.kind === 'notice') {
                notices.push({ source: member.node, node: line('notice', text), text });
                continue;
            }
            spoken.push(line(member.kind, text));
            if (Number.isFinite(ts)) first = Number.isFinite(first) ? Math.min(first, ts) : ts;
        }
        const streaming = [...captions.values()].filter(entry => entry.call === card.call).map(entry => entry.node);
        card.lines.replaceChildren(...spoken, ...streaming, ...notices.map(notice => notice.node));
        card.count = spoken.length;
        card.notices = notices;
        // Exactly one notice and no words: the call is that line; a second notice keeps an openable card (R15 opus-2).
        readSilent(card, !isLive(card) && !spoken.length && !streaming.length && notices.length === 1 ? notices[0] : null);
        // A notice's Details (its folded row carries them) are copied once per source row and kept, so a rescan keeps
        // the reader's open Details open: under the head while the card is that one line, else under the notice's own
        // line, where the opened card says how the call ended.
        const copies = new Map();
        for (const notice of notices) {
            const source = notice.source.querySelector?.('.ui-disclosure');
            if (!source?.cloneNode) continue;
            const copy = card.copies.get(source) || source.cloneNode(true);
            copies.set(source, copy);
            if (!card.silent) notice.node.append(copy);
        }
        card.copies = copies;
        const own = card.silent ? [...copies.values()] : [];
        const held = card.details.children || [];
        if (own.length !== held.length || own.some((node, i) => node !== held[i])) card.details.replaceChildren(...own);
        card.span = Number.isFinite(first) && Number.isFinite(last) ? last - first : 0;
        if (Number.isFinite(first)) card.node.dataset.ts = String(first);
        paint(card);
        if (summary && doc.activeElement === doc.body && card.node.contains(summary)) summary.focus({ preventScroll: true });
    }

    function readSilent(card, notice) {
        const text = notice?.text || '';
        // Chat publishes the displayed phrase; the remainder of the notice is its next step.
        const phrase = notice?.source.dataset?.noticePhrase || '';
        card.silentStep = phrase && text.startsWith(phrase) ? text.slice(phrase.length).trim() : '';
        card.silent = card.silentStep ? phrase : text;
    }

    let languageQueued = false;
    function onLanguage() {
        if (languageQueued || !cards.size) return;
        languageQueued = true;
        // Let the feed say its mounted notices first. Do not recreate any spoken or Details nodes.
        queueMicrotask(() => {
            if (!languageQueued) return;
            languageQueued = false;
            const passive = { passive: true };
            for (const card of cards.values()) {
                for (const notice of card.notices) {
                    notice.text = spokenText(notice.source);
                    setWords(notice.node.querySelector('.call-line-text'), notice.text);
                }
                if (card.silent) readSilent(card, card.notices[0]);
                for (const [source, copy] of card.copies) {
                    const label = source.querySelector('summary');
                    if (label) setWords(copy.querySelector('summary'), label.textContent);
                }
                for (const node of card.lines.children) {
                    const label = node.querySelector('.call-line-who');
                    if (label) setWords(label, who(node.classList.contains('owner'), passive));
                }
                paintWords(card, passive);
            }
        });
    }

    function dropCaption(id) {
        const entry = captions.get(id);
        if (!entry) return;
        entry.node.remove();
        captions.delete(id);
    }

    /** A caption of the live call: a line at its card's end, streaming until the room's row comes. */
    function update(msg) {
        const call = String(msg?.call_id || '');
        const item = String(msg?.item_id || '');
        if (!feed || !call || !item || settled.get(call)?.has(item)) return;
        const id = key(call, item);
        const text = String(msg.text || '');
        if (msg.final && !text.trim()) { dropCaption(id); return; }
        let entry = captions.get(id);
        // An item named before its words (the audio's bind: empty, not final, no replace) shows nothing, and an earlier line keeps its place.
        if (!text && (!entry || (!msg.final && !msg.replace))) return;
        const was = following();
        const card = cardForCall(call);
        if (!entry) {
            // A new utterance of the same speaker means the earlier one was cut short.
            for (const other of captions.values()) if (other.speaker === msg.speaker) other.node.dataset.callCaption = 'final';
            entry = { call, speaker: msg.speaker, text: '', node: line(msg.speaker === 'owner' ? 'owner' : 'ouroboros', '') };
            entry.node.classList.add('call-caption');
            captions.set(id, entry);
        }
        entry.text = (msg.final || msg.replace) ? text : entry.text + text;
        entry.node.lastChild.textContent = entry.text;
        entry.node.dataset.callCaption = msg.final ? 'final' : 'streaming';
        if (entry.node.parentNode !== card.lines) card.lines.append(entry.node);
        paint(card);
        follow(was);
    }

    /** A room row for a call utterance retires its caption line. */
    function settle(frame) {
        let call = '';
        let item = '';
        const clientId = String(frame?.client_message_id || '');
        if (frame?.role === 'user' && clientId.startsWith(CALL_PREFIX)) {
            const rest = clientId.slice(CALL_PREFIX.length);
            const colon = rest.indexOf(':');
            if (colon > 0) { call = rest.slice(0, colon); item = rest.slice(colon + 1); }
        } else if (frame?.spoken && typeof frame.spoken === 'object') {
            call = String(frame.spoken.call_id || '');
            item = String(frame.spoken.item_id || '');
        }
        if (!call || !item) return;
        if (!settled.has(call)) {
            settled.set(call, new Set());
            while (settled.size > KEPT_CALLS) settled.delete(settled.keys().next().value);
        }
        settled.get(call).add(item);
        dropCaption(key(call, item));
    }

    /** The call ended: what is still streaming is as complete as it will get, and its card folds. A notice that
     * arrived while this page held the call folds the card into that one line (the rescan copies its Details);
     * cards that hold only captions are not visited by the scan, so every card is painted after it. */
    function finish() {
        for (const entry of captions.values()) entry.node.dataset.callCaption = 'final';
        scan();
        for (const card of cards.values()) paint(card);
    }

    /** The work card's mark changed after it was folded: its own call card follows, the reading place kept. */
    function onRetry(event) {
        const node = event.target;
        const card = node?.classList?.contains('chat-live-card') && cards.get(String(node.dataset?.taskId || ''));
        if (!card) return;
        const was = following();
        const anchor = was ? null : readingAnchor();
        card.retried = node.dataset.standardRetry === '1';
        paint(card);
        if (anchor?.node.isConnected) feed.scrollTop += anchor.node.offsetTop - anchor.top;
        follow(was);
    }

    feed?.addEventListener?.(RETRY_EVENT, onRetry);
    doc?.defaultView?.addEventListener?.('ouro:language-changed', onLanguage);
    const offChat = ws?.on?.('chat', settle);
    const offOpen = ws?.on?.('open', (info) => {
        if (!info?.previouslyConnected) return;
        for (const [id, entry] of captions) if (entry.node.dataset.callCaption === 'final') dropCaption(id);
    });
    const Observer = doc?.defaultView?.MutationObserver;
    if (feed && Observer) {
        let queued = false;
        observer = new Observer(() => {
            if (applying || queued) return;
            queued = true;
            queueMicrotask(() => { queued = false; scan(); });
        });
        observer.observe(feed, { childList: true });
    }
    scan();
    return {
        // The opening can reach the room before POST names this call. If it did, reveal that call's card
        // as soon as the page holds the call, without waiting for a caption or rescanning the feed.
        admit(callId) {
            // The card of this call under whatever key it holds now: its pending address, or its task's once a row or
            // another window adopted it.
            const card = [...cards.values()].find(entry => entry.call === callId);
            if (!card || !isLive(card)) return;
            const was = following();
            paint(card);
            follow(was);
        },
        update,
        settle,
        finish,
        scan,
        count: () => captions.size,
        destroy() {
            offChat?.();
            offOpen?.();
            observer?.disconnect();
            feed?.removeEventListener?.(RETRY_EVENT, onRetry);
            doc?.defaultView?.removeEventListener?.('ouro:language-changed', onLanguage);
            languageQueued = false;
            for (const id of [...captions.keys()]) dropCaption(id);
            for (const card of cards.values()) card.node.remove();
            for (const node of feed ? [...feed.children] : []) node.classList?.remove('call-folded');
            cards.clear();
            settled.clear();
        },
    };
}
