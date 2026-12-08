/** Live browser pixels belong to one visible work card and its disposable fullscreen viewer. */
import { openBrowserView } from './api_client.js';
import { panicButtonHtml } from './chat_header.js';
import { sendPanic } from './chat_activity.js';
import { SHELL_ICONS, doorSignHtml } from './page_icons.js';
import { shellLayers } from './layers.js';

const keys = new Set(['Backspace', 'Delete', 'Enter', 'Tab', 'ArrowUp', 'ArrowDown', 'ArrowLeft',
    'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown']);

export function createBrowserViews({ chatId, ws, isVisible, withStableViewport }) {
    const cards = new Map();
    const observer = typeof IntersectionObserver === 'function' ? new IntersectionObserver(entries => {
        for (const entry of entries) {
            const card = cards.get(entry.target);
            if (card) {
                card.visible = entry.isIntersecting;
                card.update();
            }
        }
    }) : null;
    let suspended = false;
    const refresh = () => cards.forEach(card => card.update());
    document.addEventListener('visibilitychange', refresh);
    const panic = () => { suspended = true; refresh(); };
    window.addEventListener('ouro:panic', panic);

    function observe(record) {
        const node = document.createElement('button');
        node.type = 'button';
        node.className = 'task-browser-preview btn btn-default';
        node.hidden = true;
        node.setAttribute('aria-label', 'Open live task browser');
        node.innerHTML = `<img alt=""><span>Live browser ${doorSignHtml(true)}</span>`;
        const thumbnail = node.querySelector('img');
        record.root.querySelector('[data-live-foot]').before(node);

        let socket = null, attempt = null, timer = null, generation = 0, queue = [], pending = '';
        let section = null, image = null, action = null, status = null;
        const layer = `task-browser:${chatId}:${record.groupId}`;
        let header = null, shown = null, blobUrl = '', lease = '', seq = 0, visible = false, disposed = false;
        let inputUnknown = false;

        const body = () => shown && { generation: shown.generation, document: shown.document, navigation: shown.navigation };
        const mode = () => shown?.mode;
        const eligible = () => !disposed && !suspended && !record.finished && isVisible() && (visible || section?.open);
        const showThumbnail = (visible) => {
            if (node.hidden === visible) withStableViewport(() => { node.hidden = !visible; });
        };
        function statusText(text = '') {
            if (!section) return;
            const words = inputUnknown ? 'The last input may have taken effect. Check the page.' : text || ({ owner: 'You control the browser', other: 'Another viewer controls the browser',
                agent: 'Ouroboros controls the browser' }[mode()] ?? 'Waiting for the task browser');
            if (status.textContent !== words) status.textContent = words;
            const label = mode() === 'owner' ? 'Return control' : 'Take control';
            if (action.textContent !== label) action.textContent = label;
            action.disabled = !shown || mode() === 'other';
        }
        function forgetFrame() {
            shown = null;
            lease = '';
            showThumbnail(false);
            thumbnail.removeAttribute('src');
            image?.removeAttribute('src');
            if (blobUrl) URL.revokeObjectURL(blobUrl);
            blobUrl = '';
            statusText();
        }
        function schedule(delay) {
            clearTimeout(timer);
            if (eligible()) timer = setTimeout(tick, delay);
        }
        function awaitReply() {
            clearTimeout(timer);
            timer = setTimeout(() => {
                stopConnection();
                schedule(1600);
            }, 12000);
        }
        function pump() {
            if (pending || socket?.readyState !== WebSocket.OPEN || !queue.length) return false;
            const command = queue.shift();
            pending = command.op;
            socket.send(JSON.stringify(command));
            awaitReply();
            return true;
        }
        function request(command) {
            if (!socket || socket.readyState !== WebSocket.OPEN || queue.length >= 24) return;
            queue.push(command);
            pump();
        }
        async function tick() {
            if (!eligible()) return;
            if (socket) {
                if (!pump() && !pending) request({ op: 'frame' });
                return;
            }
            const thisGeneration = ++generation;
            attempt = new AbortController();
            try {
                const peer = await openBrowserView(record.groupId, chatId, attempt.signal);
                if (generation !== thisGeneration || !eligible()) {
                    peer.close();
                    return;
                }
                socket = peer;
                socket.binaryType = 'arraybuffer';
                pending = 'ready';
                awaitReply();
                socket.addEventListener('message', async ({ data }) => {
                    if (generation !== thisGeneration) return;
                    if (typeof data === 'string') {
                        const reply = JSON.parse(data);
                        if (reply.frame) {
                            header = reply;
                            return;
                        }
                        const operation = pending;
                        pending = '';
                        if (reply.state === 'input_unknown') {
                            inputUnknown = true;
                            queue = [];
                            forgetFrame();
                        }
                        if (reply.state === 'unavailable' || reply.state === 'stale') {
                            queue = [];
                            forgetFrame();
                        }
                        if (reply.state === 'stale') {
                            statusText('The page changed. Updating the view…');
                        }
                        if (reply.state === 'busy' && section) {
                            if (operation === 'input') queue = [];
                            statusText('The browser is busy. Try again shortly.');
                        }
                        if (reply.state === 'released') {
                            lease = '';
                            queue = [];
                        }
                        if (!pump()) schedule(reply.state === 'unavailable' ? 1600 : 360);
                        return;
                    }
                    if (!header) return;
                    const frame = header;
                    header = null;
                    const nextUrl = URL.createObjectURL(new Blob([data], { type: 'image/jpeg' }));
                    const next = new Image();
                    next.src = nextUrl;
                    try {
                        await next.decode();
                        if (generation !== thisGeneration) return;
                        const previous = blobUrl;
                        blobUrl = nextUrl;
                        shown = frame;
                        lease = frame.lease;
                        thumbnail.src = nextUrl;
                        if (image) image.src = nextUrl;
                        if (previous) URL.revokeObjectURL(previous);
                        showThumbnail(true);
                        statusText();
                    } catch {
                        // A damaged frame owes a fresh read, never a new input target.
                    } finally {
                        if (blobUrl !== nextUrl) URL.revokeObjectURL(nextUrl);
                        if (generation === thisGeneration) {
                            pending = '';
                            if (!pump()) schedule(360);
                        }
                    }
                });
                socket.addEventListener('close', () => {
                    if (generation !== thisGeneration) return;
                    stopConnection();
                    schedule(1600);
                });
                socket.addEventListener('error', () => peer.close());
            } catch (error) {
                if (generation === thisGeneration && ![401, 403, 404].includes(error?.status)) schedule(2000);
            } finally {
                if (generation === thisGeneration) attempt = null;
            }
        }
        function stopConnection({ keepThumbnail = false } = {}) {
            if (pending === 'input') inputUnknown = true;
            generation += 1;
            clearTimeout(timer);
            timer = null;
            attempt?.abort();
            attempt = null;
            socket?.close();
            socket = null;
            pending = '';
            queue = [];
            header = null;
            if (keepThumbnail) {
                shown = null;
                lease = '';
            } else {
                forgetFrame();
            }
        }
        function stop() {
            if (section) closeViewer(false);
            else stopConnection();
        }
        function update() {
            if (!eligible()) {
                stop();
            } else if (!socket && !attempt && timer === null) {
                schedule(0);
            }
        }
        function input(event) {
            if (!lease || !body()) return;
            if (inputUnknown) {
                inputUnknown = false;
                statusText();
            }
            request({ op: 'input', ...body(), lease, seq: ++seq, event });
        }
        function point(event) {
            const bounds = image.getBoundingClientRect();
            const scale = Math.min(bounds.width / image.naturalWidth, bounds.height / image.naturalHeight);
            const width = image.naturalWidth * scale, height = image.naturalHeight * scale;
            const x = (event.clientX - bounds.left - (bounds.width - width) / 2) / width;
            const y = (event.clientY - bounds.top - (bounds.height - height) / 2) / height;
            return x >= 0 && x < 1 && y >= 0 && y < 1 ? { x, y } : null;
        }
        function closeViewer(reconnect = true) {
            if (!section) return;
            shellLayers()?.remove(layer);
            section.close();
            section.remove();
            section = image = action = status = null;
            if (!node.hidden) node.focus({ preventScroll: true });
            stopConnection({ keepThumbnail: reconnect && eligible() });
            if (reconnect) update();
        }
        function open() {
            if (!shown || section) return;
            section = document.createElement('dialog');
            section.className = 'ui-modal task-browser-viewer';
            section.innerHTML = `
                <div class="ui-modal-head">
                    <div class="task-browser-heading">
                        <h3 data-i18n-authored></h3>
                        <div role="status" class="task-browser-status"></div>
                    </div>
                    <div class="ui-modal-actions">
                        <button class="btn btn-default" type="button" data-primary data-browser-control>Take control</button>
                        ${panicButtonHtml()}
                        <button class="btn btn-default btn-glyph" type="button" data-browser-close aria-label="Close browser">${SHELL_ICONS.close}</button>
                    </div>
                </div>
                <div class="task-browser-screen" aria-label="Task browser screen" tabindex="0"><img alt="Live task browser"></div>
            `;
            const title = section.querySelector('h3');
            title.textContent = record.titleEl.textContent || 'Task browser';
            section.setAttribute('aria-label', title.textContent);
            const screen = section.querySelector('.task-browser-screen');
            action = section.querySelector('[data-browser-control]');
            status = section.querySelector('[role="status"]');
            image = section.querySelector('img');
            image.src = blobUrl;
            statusText();
            action.addEventListener('click', () => {
                if (!body()) return;
                if (lease) {
                    queue = [];
                    request({ op: 'return', ...body(), lease });
                    screen.blur();
                } else {
                    request({ op: 'take', ...body() });
                    screen.focus();
                }
            });
            section.querySelector('[data-browser-close]').addEventListener('click', () => closeViewer());
            section.querySelector('[data-chat-command="panic"]').addEventListener('click', () => sendPanic({ ws }));
            section.addEventListener('cancel', (event) => {
                event.preventDefault();
                closeViewer();
            });
            screen.addEventListener('click', event => {
                const at = point(event);
                if (at) input({ kind: 'click', ...at });
            });
            screen.addEventListener('wheel', event => {
                const at = point(event);
                if (!lease || !at) return;
                event.preventDefault();
                input({ kind: 'scroll', ...at, delta: Math.max(-1500, Math.min(1500, Math.round(event.deltaY))) });
            }, { passive: false });
            screen.addEventListener('keydown', event => {
                if (!lease || event.isComposing || event.altKey || event.key === 'Escape') return;
                const key = event.key;
                if (event.ctrlKey || event.metaKey) {
                    if (key.toLowerCase() !== 'a') return;
                    input({ kind: 'key', key: 'ControlOrMeta+a' });
                } else if (keys.has(key)) {
                    input({ kind: 'key', key: event.shiftKey && key === 'Tab' ? 'Shift+Tab' : key });
                } else if (Array.from(key).length === 1) {
                    input({ kind: 'text', text: key });
                } else {
                    return;
                }
                event.preventDefault();
            });
            screen.addEventListener('paste', event => {
                if (!lease) return;
                input({ kind: 'text', text: event.clipboardData.getData('text/plain').slice(0, 1024) });
                event.preventDefault();
            });
            document.body.append(section);
            section.showModal();
            shellLayers()?.push({ id: layer, el: section, modal: false, focus: false, onClose: () => { closeViewer(); return true; } });
        }
        node.addEventListener('click', open);
        cards.set(record.root, { get visible() { return visible; }, set visible(value) { visible = value; }, stop, update });
        observer?.observe(record.root);
        return () => {
            disposed = true;
            observer?.unobserve(record.root);
            cards.delete(record.root);
            stop();
            node.remove();
        };
    }

    return {
        observe,
        suspend() { suspended = true; refresh(); },
        resume() { suspended = false; refresh(); },
        destroy() {
            this.suspend();
            observer?.disconnect();
            document.removeEventListener('visibilitychange', refresh);
            window.removeEventListener('ouro:panic', panic);
        },
    };
}
