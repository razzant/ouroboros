// WKUserScript after #5282: observe the actual SPA and native visibility; never override focus/visibility or a product handler.
(() => {
    if (location.hostname !== '127.0.0.1' || location.protocol !== 'http:') return;
    const markers = [
        { key: 'result', id: 'chat:33', text: 'Survey result: twelve routes checked.' },
        { key: 'reply', id: 'chat:34', text: 'New reply: the north route is clear.' },
    ];
    let sequence = 0;
    const post = (kind, fields = {}) => {
        const seq = ++sequence;
        window.webkit.messageHandlers.probe.postMessage({
            kind, seq, wall_ms: Date.now(), perf_ms: performance.now(), hidden: document.hidden, focused: document.hasFocus(), ...fields,
        });
        return seq;
    };
    const byId = id => document.getElementById(id);
    const active = name => byId('page-' + name)?.classList.contains('active') === true;
    const main = () => active('chat') && !document.hidden;
    const root = () => byId('chat-messages');
    const box = el => el.getBoundingClientRect();
    let scene, ws, socket, watch, away, received = new Set(), mutations = 0, returned;
    let raf = 0, firstMain = false, seen = false, firstReadableFrame = null, early = false, settled = false;
    let coveringResponse = null, coveringFrame = null, pendingFrame = null;
    const seenWords = new Set();
    let lastStatus = '';
    const nodesFor = (feed, text) => [...feed.querySelectorAll('.chat-bubble .message')].filter(n => n.textContent.includes(text));
    function hitBoxes(el, text, band) {
        if (el.closest('[inert], [hidden]')) return [];
        for (let n = el; n && n !== root(); n = n.parentElement) {
            const css = getComputedStyle(n);
            if (css.visibility !== 'visible' || Number(css.opacity) < 0.85) return [];
        }
        const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        for (let t; (t = walker.nextNode());) {
            const i = t.data.indexOf(text);
            if (i < 0) continue;
            const range = document.createRange();
            range.setStart(t, i); range.setEnd(t, i + text.length);
            const rects = [...range.getClientRects()];
            if (rects.length && rects.every(r => r.width > 0 && r.height > 0 &&
                r.top >= band.top && r.bottom <= band.bottom && r.left >= band.left && r.right <= band.right &&
                [r.left + 0.5, (r.left + r.right) / 2, r.right - 0.5].every(x =>
                    el.contains(document.elementFromPoint(x, (r.top + r.bottom) / 2))))) return rects.map(r => r.toJSON());
        }
        return [];
    }
    function sample() {
        const feed = root();
        if (!feed) return { ready: false };
        const row = feed.querySelector('[data-history-id="chat:32"]');
        const badge = byId('page-chat')?.querySelector('#chat-status, .rw-trigger .status-badge');
        const out = { ready: feed.dataset.historyHydrated === 'true', rows: feed.querySelectorAll('.chat-bubble').length,
            oldText: row?.querySelector('.message')?.textContent.trim() ?? null, oldAddress: row?.dataset.rowAddress ?? null,
            connected: ws?.isConnected(), sameSocket: socket === ws?.ws,
            status: badge ? { text: badge.textContent.trim(), tone: badge.dataset.tone || '' } : null,
            viewport: { w: innerWidth, h: innerHeight, dpr: devicePixelRatio }, markers: {} };
        if (main()) {
            const header = byId('page-chat').querySelector('.chat-page-header'), composer = byId('chat-input-area');
            if (header && composer) {
                const f = box(feed), h = box(header), tint = header.querySelector(':scope > .room-edge[data-edge="tint"]');
                const css = getComputedStyle(header);
                const extra = tint ? parseFloat(getComputedStyle(tint).height) - header.clientHeight
                    : parseFloat(css.getPropertyValue('--edge-reach')) || 0;
                const edge = Number.isFinite(extra) ? Math.max(0, extra) * (header.offsetHeight ? h.height / header.offsetHeight : 1) : 0;
                out.band = { top: Math.max(0, f.top, h.bottom + edge),
                    bottom: Math.min(f.bottom, box(composer).top, innerHeight), left: Math.max(0, f.left), right: Math.min(innerWidth, f.right) };
                out.bottomGap = feed.scrollHeight - feed.scrollTop - feed.clientHeight;
            }
        }
        for (const m of markers) {
            const nodes = nodesFor(feed, m.text);
            out.markers[m.key] = { copies: nodes.length, canonical: nodes.filter(n => n.closest('.chat-bubble')?.dataset.historyId === m.id).length,
                id: nodes.length === 1 ? nodes[0].closest('.chat-bubble')?.dataset.historyId ?? null : null,
                boxes: out.band && nodes.length === 1 ? hitBoxes(nodes[0], m.text, out.band) : [] };
        }
        return out;
    }
    const readable = v => markers.every(m => v.markers[m.key].copies === 1 && v.markers[m.key].boxes.length);
    function forgetFrame() { coveringFrame = null; pendingFrame = null; }
    function draw() {
        raf = 0;
        if (returned === undefined) return;
        if (!main() || !document.hasFocus()) {
            firstReadableFrame = null;
            forgetFrame();
            if (performance.now() - returned < 3000) schedule();
            return;
        }
        const v = sample();
        if (!firstMain) { firstMain = true; post('first-main', { view: v }); }
        const statusKey = JSON.stringify(v.status);
        if (statusKey !== lastStatus) { lastStatus = statusKey; post('status', { status: v.status }); }
        for (const [key, value] of Object.entries(v.markers)) if (value.boxes.length && !seenWords.has(key)) {
            seenWords.add(key); post('first-word', { key, boxes: value.boxes });
        }
        const read = readable(v);
        if (!coveringFrame && !pendingFrame && coveringResponse && read && v.sameSocket && v.connected &&
            v.oldText === 'The old map now says Monday.' && v.oldAddress === coveringResponse.editAddress &&
            markers.every(m => v.markers[m.key].id === m.id && v.markers[m.key].canonical === 1)) {
            const frame = pendingFrame = post('covering-frame', { view: v, responseSeq: coveringResponse.seq, revision: coveringResponse.revision });
            // A task posted from rAF cannot run in another callback of the same
            // rendering update. A dispatch inside that update earns no proof.
            setTimeout(() => {
                if (pendingFrame !== frame) return;
                pendingFrame = null;
                if (main() && document.hasFocus()) coveringFrame = post('after-covering-frame', { frameSeq: frame });
            }, 0);
        }
        const consecutive = read && firstReadableFrame !== null;
        if (consecutive && !seen) {
            seen = true;
            post('readable', { view: v, first_frame_wall_ms: firstReadableFrame });
        }
        if (!early && performance.now() - returned >= 650) { early = true; post('early', { view: v }); }
        if (early && consecutive && !settled && v.oldText === 'The old map now says Monday.' &&
            markers.every(m => v.markers[m.key].canonical === 1)) {
            settled = true;
            post('settled', { view: v });
        }
        const nextFrame = !early || (read && !consecutive);
        firstReadableFrame = read && nextFrame ? Date.now() : null;
        if (nextFrame) schedule();
    }
    function schedule() { if (!raf) raf = requestAnimationFrame(draw); }
    function feedProof() {
        mutations += watch.takeRecords().length;
        return { mutations, sameMarkup: away.html === root().innerHTML,
            copies: markers.map(m => nodesFor(root(), m.text).length) };
    }
    function beginAway() {
        if (!scene || away) return;
        watch.takeRecords(); mutations = 0;
        away = { html: root().innerHTML };
        post('away', { main: active('chat'), settings: active('settings'), proof: feedProof() });
    }
    function beginReturn(trigger) {
        if (!away || returned !== undefined) return;
        returned = performance.now();
        post('return', { trigger, proof: feedProof() });
        schedule();
    }
    document.addEventListener('visibilitychange', () => {
        post('visibility');
        if (document.hidden) { firstReadableFrame = null; forgetFrame(); }
        if (!document.hidden && scene === 'hide') beginReturn('visibilitychange');
    }, true);
    window.addEventListener('focus', () => {
        post('focus');
        if (main() && scene === 'occlusion') beginReturn('focus');
        if (returned !== undefined) schedule();
    });
    window.addEventListener('blur', () => {
        post('blur');
        if (!document.hasFocus()) { firstReadableFrame = null; forgetFrame(); }
        if (main() && scene === 'occlusion' && !document.hasFocus()) beginAway();
    });
    window.addEventListener('pagehide', () => post('pagehide'));
    window.addEventListener('error', e => { if (e instanceof ErrorEvent) post('page-error'); });
    window.addEventListener('unhandledrejection', () => post('page-error'));
    document.addEventListener('click', e => {
        const page = e.target.closest?.('#primary-sidebar [data-nav-page]')?.dataset.navPage;
        if (!scene || !['settings', 'chat'].includes(page)) return;
        post('nav-click', { page, trusted: e.isTrusted });
        if (scene === 'settings' && page === 'chat' && e.isTrusted && active('settings')) beginReturn('trusted Main click');
    }, true);
    const fetch = window.fetch;
    window.fetch = function (resource, init) {
        const url = new URL(resource instanceof Request ? resource.url : String(resource), location.href);
        const sameOrigin = url.origin === location.origin;
        if (scene && sameOrigin && url.pathname === '/api/ui/preferences' && init?.method === 'POST' && typeof init.body === 'string') {
            let revision;
            try { revision = JSON.parse(init.body).main_seen_revision; } catch { /* leave behavior to fetch */ }
            if (Number.isSafeInteger(revision) && revision > 32) {
                post('ack-dispatch', { revision, main: main(), afterFrameSeq: coveringFrame });
            }
        }
        const response = fetch.apply(this, arguments);
        if (scene && sameOrigin && url.pathname === '/api/chat/history') response.then(value => {
            const proof = value.headers.get('X-Mainfresh-Coverage')?.match(/^(\d+) (row:\S+)$/);
            if (!value.ok || !proof || coveringResponse) return;
            const revision = Number(proof[1]), editAddress = proof[2];
            coveringResponse = { seq: post('covering-response', { revision, editAddress }), revision, editAddress };
            schedule();
        }, () => {});
        return response;
    };
    window.__mainfresh = {
        target(page) {
            // Only return a hit-tested coordinate; AppKit supplies the mouse down/up.
            const el = document.querySelector(`#primary-sidebar [data-nav-page="${page}"]`);
            if (!el || el.closest('[inert], [hidden]')) return null;
            const r = box(el), x = r.left + r.width / 2, y = r.top + r.height / 2;
            return el.contains(document.elementFromPoint(x, y)) ? [x, y, innerWidth, innerHeight] : null;
        },
        arm(which) {
            if (scene) return;
            ws = window.__ouroWs;
            if (!ws?.isConnected() || ws.servingProfileScope() !== '0123456789abcdef' || !main() || !document.hasFocus()) {
                post('not-ready'); return;
            }
            socket = ws.ws;
            const view = sample();
            if (!view.ready || view.rows < 30 || Math.abs(view.bottomGap) >= 12 || view.oldText !== 'The old map says Friday.' || !view.status) {
                post('not-ready', { view }); return;
            }
            scene = which;
            watch = new MutationObserver(records => { mutations += records.length; if (returned !== undefined) schedule(); });
            watch.observe(root(), { childList: true, characterData: true, subtree: true, attributes: true,
                attributeFilter: ['data-history-id', 'data-row-address', 'data-stored-history-id'] });
            root().addEventListener('scroll', () => { if (returned !== undefined) schedule(); }, { passive: true });
            const chrome = new MutationObserver(() => {
                if (!main()) forgetFrame();
                if (scene === 'settings' && active('settings') && !active('chat')) beginAway();
                if (returned !== undefined) schedule();
            });
            for (const target of [byId('page-chat'), byId('page-settings'), byId('page-chat')?.querySelector('#chat-status, .rw-trigger .status-badge')]) {
                if (target) chrome.observe(target, { attributes: true, childList: true, characterData: true, subtree: target.matches('#chat-status, .status-badge') });
            }
            document.addEventListener('visibilitychange', () => { if (scene === 'hide' && document.hidden && active('chat')) beginAway(); });
            ws.on('open', () => post('socket-open'));
            ws.on('close', () => { forgetFrame(); post('socket-close'); });
            ws.on('message', value => {
                const marker = markers.find(m => m.id === value.stored_history_id);
                const text = marker?.key === 'result' ? value.completion_answer : value.content;
                if (!marker || value.type !== 'chat' || text !== marker.text) return;
                post('accepted-marker', { key: marker.key, address: value.row_address, sameSocket: ws.ws === socket,
                    scope: ws.servingProfileScope(), main: active('chat'), settings: active('settings'), unseen: returned === undefined });
                received.add(marker.key);
                if (received.size !== markers.length || !away || returned !== undefined) return;
                // Hidden evaluation can wake WKWebView. Let its own callback make the before-return observation.
                if (scene === 'occlusion') requestAnimationFrame(() => requestAnimationFrame(() => post('away-pair', { proof: feedProof(), view: sample() })));
                else queueMicrotask(() => post('away-pair', { proof: feedProof() }));
            });
            post('armed', { view });
        },
    };
    post('loaded');
})();
