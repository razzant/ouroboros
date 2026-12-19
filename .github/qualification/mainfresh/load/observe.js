// Instrument the real SPA. No chat or routing methods are replaced.
({ markers, draft, corrected, correctionId, noiseAddresses, taskIds, questionProbe, timelineTask }) => {
    const ws = window.__ouroWs;
    const feed = document.querySelector('#chat-messages');
    const chat = document.querySelector('#page-chat');
    const settings = document.querySelector('#page-settings');
    const statusNode = () => chat.querySelector('#chat-status, .rw-trigger .status-badge');
    if (!ws?.ws || !feed || !chat || !statusNode()) throw new Error('Main/socket/status not mounted');
    const header = chat.querySelector('.chat-page-header');
    const composer = chat.querySelector('#chat-input-area');
    const noise = new Set(noiseAddresses), seenNoise = new Set();
    const status = () => {
        const el = statusNode();
        return { word: el?.textContent.trim() ?? '', tone: el?.dataset.tone ?? '' };
    };
    const socketIds = new WeakMap(), received = [], timeline = [];
    const first = { main: null, canonical: null, joint: null, awayJoint: null, coveringFrame: null,
        markers: Object.fromEntries(markers.map(m => [m.key, { attached: null, readable: null, awayReadable: null }])) };
    let sockets = 0, mutations = 0, returning = null, frame = null, extra = 0, previousStatus = null;
    let armed = false, lastInput = null;
    let left = false, coveringResponse = null;
    const acknowledgements = [];
    let questionFrame = null, questionClick = null;
    const now = () => performance.now();
    const main = () => chat.classList.contains('active');
    const onSettings = () => settings?.classList.contains('active') ?? false;
    const note = (kind, data = {}) => timeline.push({ kind, t: now(), ...data });
    function socket(s) {
        if (!s) return null;
        if (!socketIds.has(s)) socketIds.set(s, ++sockets);
        return socketIds.get(s);
    }
    function pick(marker) {
        return [...feed.querySelectorAll(marker.selector)].filter(el => el.textContent.includes(marker.text));
    }
    function clipTo(a, b) {
        return { left: Math.max(a.left, b.left), top: Math.max(a.top, b.top),
            right: Math.min(a.right, b.right), bottom: Math.min(a.bottom, b.bottom) };
    }
    function drawn(el) {
        if (!el?.getClientRects().length || getComputedStyle(el).visibility !== 'visible') return false;
        let opacity = 1;
        for (let p = el; p; p = p.parentElement) opacity *= Number(getComputedStyle(p).opacity);
        return opacity >= .85;
    }
    function canRead(el, words, band) {
        // Exact phrase range; a tall visible wrapper or unrelated text cannot certify it.
        // The fixture puts each marker in one plain text node; fail conservatively if a new renderer splits it.
        if (!band || !words || !drawn(el)) return false;
        const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        const range = document.createRange();
        for (let n = walker.nextNode(); n; n = walker.nextNode()) {
            const start = n.data.indexOf(words);
            if (start < 0) continue;
            range.setStart(n, start);
            range.setEnd(n, start + words.length);
            const rects = Array.from(range.getClientRects()).filter(r => r.width > 1 && r.height > 1);
            if (rects.length && rects.every(r => {
                const q = clipTo(r, band);
                if (q.right - q.left < r.width * .9 || q.bottom - q.top < r.height * .9) return false;
                const y = (q.top + q.bottom) / 2;
                return [.1, .5, .9].every(fraction => {
                    const hit = document.elementFromPoint(q.left + (q.right - q.left) * fraction, y);
                    return hit && (el === hit || el.contains(hit));
                });
            })) return true;
        }
        return false;
    }
    const correction = () => feed.querySelector(`[data-history-id="${correctionId}"] .message`)?.textContent.trim() ?? null;
    const quizSelector = `[data-quiz-id="${markers.find(m => m.key === 'question').quizId}"]`;
    function quizOperable() {
        const card = feed.querySelector(quizSelector);
        if (card?.dataset.state !== 'open' || card.closest('[inert], [hidden]')) return false;
        return Array.from(card.querySelectorAll('.chat-quiz-option')).some(btn =>
            !btn.matches(':disabled, [aria-disabled="true"]') && drawn(btn));
    }
    function questionControl(band, promptReadable) {
        const cards = feed.querySelectorAll(quizSelector);
        const card = cards.length === 1 ? cards[0] : null;
        const button = card?.querySelector('.chat-quiz-option');
        if (!band || !promptReadable || !button || card.dataset.state !== 'open' ||
            button.closest('[inert], [hidden]') || button.matches(':disabled, [aria-disabled="true"]')) return null;
        const r = button.getBoundingClientRect();
        const x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2;
        if (x <= band.left || x >= band.right || y <= band.top || y >= band.bottom ||
            !button.contains(document.elementFromPoint(x, y)) || !canRead(button, 'East', band)) return null;
        return { x, y, promptReadable, hitTested: true };
    }
    function timelineView() {
        if (!timelineTask) return null;
        const card = feed.querySelector(`.chat-live-card[data-task-id="${timelineTask}"]`);
        const panel = card?.querySelector(':scope > [data-live-timeline]');
        const rows = [...(panel?.querySelectorAll('.chat-live-line') ?? [])];
        return { expanded: card?.dataset.expanded === '1' &&
                           card.querySelector('[data-live-disclosure]')?.getAttribute('aria-expanded') === 'true',
            drawn: drawn(panel), rows: rows.length,
            newRows: rows.filter(row => row.querySelector('.chat-live-line-title')?.textContent.includes('Survey telemetry ')).length };
    }
    function sample(isFrame = false) {
        const screen = { left: 0, top: 0, right: innerWidth, bottom: innerHeight };
        const band = main() && !document.hidden ? clipTo(feed.getBoundingClientRect(), screen) : null;
        if (band && header?.getClientRects().length) {
            const tint = header.querySelector(':scope > .room-edge[data-edge="tint"]');
            band.top = Math.max(band.top, (tint?.getBoundingClientRect() ?? header.getBoundingClientRect()).bottom);
        }
        if (band && composer?.getClientRects().length) band.bottom = Math.min(band.bottom, composer.getBoundingClientRect().top);
        const facts = {};
        for (const marker of markers) {
            const nodes = pick(marker);
            facts[marker.key] = { copies: nodes.length, readable: nodes.some(el => canRead(el, marker.text, band)),
                canonicalCopies: feed.querySelectorAll(marker.canonical).length };
        }
        const focused = document.hasFocus(), shown = !!band && band.right > band.left && band.bottom > band.top;
        const operable = shown && quizOperable(), edited = correction();
        const question = questionProbe && focused && shown ? questionControl(band, facts.question.readable) : null;
        const current = status();
        const statusReadable = !!band && canRead(statusNode(), current.word, screen);
        // Geometry is timestamped after layout/hit testing. Browser samples requested by
        // Python are diagnostics only: they never make a reading/paint witness.
        const t = now();
        if (isFrame) {
            const after = returning !== null && focused && shown;
            if (questionProbe) questionFrame = after && question ? { ...question, t } : null;
            for (const [key, geometry] of Object.entries(facts)) {
                const observed = first.markers[key];
                if (geometry.copies) observed.attached ??= t;
                if (geometry.readable && after) observed.readable ??= t;
                if (geometry.readable && left && returning === null) observed.awayReadable ??= t;
            }
            const both = facts.result.readable && facts.reply.readable;
            if (both && left && returning === null) first.awayJoint ??= { t, focused, operable };
            if (after && both && operable) first.joint ??= { t, focused, operable, result: facts.result, reply: facts.reply };
            if (after) first.main ??= t;
            if (shown && (previousStatus?.word !== current.word || previousStatus?.tone !== current.tone
                    || previousStatus?.readable !== statusReadable)) {
                current.readable = statusReadable;
                previousStatus = current;
                note('status', { ...current, t });
            }
            if (after && edited === corrected) {
                first.canonical ??= t;
                // The fixture identifies the HTTP response with the corrected row and
                // newest arrival. Those exact canonical rows must actually be on the feed.
                if (coveringResponse && facts.reply.readable && facts.reply.canonicalCopies === 1
                        && facts.result.canonicalCopies === 1) {
                    first.coveringFrame ??= { t, revision: coveringResponse.revision, response_t: coveringResponse.t };
                }
            }
        }
        return { t, markers: facts, focused, operable, statusReadable, correction: edited, question };
    }
    function tick() {
        frame = null;
        sample(true);
        if (extra > 0) {
            extra -= 1;
            frame = requestAnimationFrame(tick);
        }
    }
    function schedule(tail = 0) {
        extra = Math.max(extra, tail);
        if (frame === null) frame = requestAnimationFrame(tick);
    }
    function beginReturn() {
        if (returning !== null) return;
        returning = now();
        note('return-start');
        previousStatus = null;
        schedule(22); // a bounded tail samples after room transition animations as well
    }
    const fetch = window.fetch;
    window.fetch = function (resource, init) {
        const url = new URL(resource instanceof Request ? resource.url : String(resource), location.href);
        if (url.pathname === '/api/ui/preferences' && init?.method === 'POST' && typeof init.body === 'string') {
            const revision = JSON.parse(init.body).main_seen_revision;
            if (Number.isSafeInteger(revision)) acknowledgements.push({ t: now(), revision,
                focused: document.hasFocus(), main: main(), hidden: document.hidden, coveringFrame: first.coveringFrame });
        }
        const response = fetch.apply(this, arguments);
        if (url.pathname === '/api/chat/history') response.then(value => {
            const revision = Number(value.headers.get('X-Mainfresh-Coverage'));
            if (value.ok && revision > 0) coveringResponse ??= { t: now(), revision };
        }, () => {});
        return response;
    };
    const feedWatch = new MutationObserver(batch => {
        mutations += batch.length;
        if (main() && !document.hidden) schedule();
    });
    feedWatch.observe(feed, { subtree: true, childList: true, characterData: true });
    const chromeWatch = new MutationObserver(() => schedule());
    chromeWatch.observe(statusNode(), { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['data-tone'] });
    for (const p of [chat, settings].filter(Boolean)) chromeWatch.observe(p, { attributes: true, attributeFilter: ['class', 'hidden'] });
    const onVisibility = () => { note('visibility', { hidden: document.hidden }); schedule(); };
    const onAttention = e => { note(e.type, { focused: document.hasFocus(), hidden: document.hidden }); schedule(); };
    const onScroll = () => schedule(2);
    const onTransition = () => { if (returning !== null) schedule(); };
    const onClick = e => {
        if (e.target?.closest?.('[data-nav-page="chat"]')) beginReturn();
        if (questionProbe && e.target?.closest?.(`${quizSelector} .chat-quiz-option`)) {
            const hit = sample().question;
            questionClick = { t: now(), trusted: e.isTrusted, frame: questionFrame, joint: hit,
                onProvenOption: !!hit && e.target.closest('.chat-quiz-option') === feed.querySelector(`${quizSelector} .chat-quiz-option`) };
        }
    };
    const onInput = e => {
        if (!armed || e.target?.id !== 'chat-input') return;
        armed = false;
        const sample = lastInput = { t: now(), raf: null, trusted: e.isTrusted, inputType: e.inputType };
        requestAnimationFrame(() => { sample.raf = now(); });
    };
    const off = [ws.on('message', msg => {
        // ws.js has already admitted the serving profile at this point. This says nothing about room paint.
        if (noise.has(msg.row_address)) seenNoise.add(msg.row_address);
        const marker = markers.find(m => m.address === msg.row_address || (m.quizId && m.quizId === msg.quiz_id));
        if (marker) received.push({ key: marker.key, t: now(), socket: socket(ws.ws), profile: ws.servingProfileScope(),
            settings: onSettings(), main: main(), hidden: document.hidden, focused: document.hasFocus() });
    }), ws.on('open', () => note('transport-open', { socket: socket(ws.ws) })), ws.on('close', () => note('transport-close'))];
    document.addEventListener('click', onClick, true);
    document.addEventListener('input', onInput, true);
    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('focus', onAttention);
    window.addEventListener('blur', onAttention);
    feed.addEventListener('scroll', onScroll, { passive: true });
    chat.addEventListener('transitionend', onTransition);
    window.__mainLoad = {
        record: () => ({ timeOrigin: performance.timeOrigin, returning, first, coveringResponse, acknowledgements,
            timeline, received, noiseReceived: seenNoise.size }),
        questionFrame: () => questionFrame,
        questionClick: () => questionClick,
        firstMain: () => first.main,
        acknowledged: revision => acknowledgements.some(a => a.revision >= revision),
        markAway: () => { left = true; },
        receivedCount: () => new Set(received.map(e => e.key)).size,
        // Require actual canonical rows + the HTTP-only edit, not simply a transport event or a successful request.
        settled() {
            if (first.canonical === null) return false;
            return markers.every(m => feed.querySelectorAll(m.canonical).length === 1);
        },
        gateSnapshot: () => ({ ...sample(), workTimeline: timelineView() }),
        snapshot() {
            return { ...sample(), main: main(), settings: onSettings(), hidden: document.hidden,
                socket: socket(ws.ws), connected: ws.isConnected(), profile: ws.servingProfileScope(), mutations,
                status: status(), draftKept: document.querySelector('#chat-input')?.value === draft, workTimeline: timelineView(),
                bottomGap: feed.scrollHeight - feed.scrollTop - feed.clientHeight,
                layout: document.documentElement.dataset.layout, theme: document.documentElement.dataset.theme,
                width: innerWidth, height: innerHeight, dpr: devicePixelRatio,
                taskCards: Object.fromEntries(taskIds.map(id => [id, !!feed.querySelector(`.chat-live-card[data-task-id="${id}"]`)])) };
        },
        visibility(away) {
            if (!away) beginReturn();
            Object.defineProperty(document, 'hidden', { configurable: true, value: away });
            Object.defineProperty(document, 'visibilityState', { configurable: true, value: away ? 'hidden' : 'visible' });
            document.hasFocus = () => !away;
            document.dispatchEvent(new Event('visibilitychange'));
        },
        focus(away) {
            if (!away) beginReturn();
            document.hasFocus = () => !away;
            window.dispatchEvent(new FocusEvent(away ? 'blur' : 'focus'));
        },
        armInput() { armed = true; lastInput = null; return now(); },
        input: () => lastInput,
    };
    socket(ws.ws);
    schedule();
}
