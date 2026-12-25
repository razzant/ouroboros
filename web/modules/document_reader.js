/**
 * Read-only reader for a Markdown or plain-text document in chat, and the
 * in-chat view of an image (DESIGN "Document reading"). A document is read only
 * from the exact copy its message carries — the live frame's inline bytes, the
 * immutable task-artifact route or the owner's own upload — never a current
 * file path, and at most DOCUMENT_READER_MAX_BYTES of it. An image shows the
 * very source its tile displays, decoded by the engine in a detached <img>,
 * never another address.
 *
 * The body is streamed to that byte bound; a read or an image load stops after
 * the read timeout, and a transport failure offers Retry. Every close path
 * (`close`, `chat_media.release`, `closeTransient`, `destroy`) aborts the
 * in-flight read or load and disposes Markdown enhancements, so a late answer
 * or image event paints nothing.
 */

import { apiFetch } from './api_client.js';
import { fmtInto } from './i18n.js';
import { disposeNotices, showToast } from './toast.js';
import { bindDialogFocus } from './ui_interactions.js';
import { bindDialogLayer } from './layers.js';
import { bindScrollFade } from './scroll_fade.js';
import { SHELL_ICONS } from './page_icons.js';
import { destroyChatMarkdown, enhanceChatMarkdown, mountChatMarkdown } from './chat_markdown.js';

// A long report is far below this. Decoding and rendering it run on the main
// thread and are not measured on slow devices; larger files show this prefix as
// an explicit partial and keep Download for the whole.
export const DOCUMENT_READER_MAX_BYTES = 1024 * 1024;
// One bound for the whole read, answer and body. A read that outlasts it stops
// and says so; only the owner's Retry starts another.
export const DOCUMENT_READER_TIMEOUT_MS = 30000;
// A refusal's body is read only this far, for its reason code.
const ERROR_BODY_MAX_BYTES = 4096;

const MARKDOWN_EXTENSIONS = new Set(['md', 'markdown', 'mdown', 'mkd']);
const TEXT_EXTENSIONS = new Set(['txt', 'text']);
// Raster formats the engines decode; SVG stays a file (Open/Download), never a document view.
const IMAGE_TYPES = { png: 'png', jpg: 'jpeg', jpeg: 'jpeg', gif: 'gif', webp: 'webp', avif: 'avif' };

/**
 * `markdown`, `text`, `image`, or '' when the reader does not open this file.
 * The extension decides when there is one, so `page.html` sent as `text/plain`
 * is not read; an extensionless file falls back to its MIME type.
 */
export function documentReaderKind(filename, mime) {
    const extension = String(filename || '').match(/\.([^.\s/\\]+)$/)?.[1]?.toLowerCase() || '';
    if (MARKDOWN_EXTENSIONS.has(extension)) return 'markdown';
    if (TEXT_EXTENSIONS.has(extension)) return 'text';
    if (Object.hasOwn(IMAGE_TYPES, extension)) return 'image';
    if (extension) return '';
    const type = String(mime || '').split(';')[0].trim().toLowerCase();
    if (Object.values(IMAGE_TYPES).some((name) => type === `image/${name}`)) return 'image';
    return type === 'text/markdown' ? 'markdown' : type === 'text/plain' ? 'text' : '';
}

export class DocumentReadError extends Error {
    constructor(code, { status = 0, reason = '' } = {}) {
        super(reason || code);
        this.name = 'DocumentReadError';
        this.code = code;
        this.status = status;
        this.reason = reason;
    }
}

function inlineBytes(base64, limit) {
    const padding = base64.endsWith('==') ? 2 : base64.endsWith('=') ? 1 : 0;
    const total = Math.max(0, Math.floor(base64.length * 3 / 4) - padding);
    // Whole base64 quanta only: the cut decodes on its own without the rest.
    const binary = atob(total > limit ? base64.slice(0, Math.ceil(limit / 3) * 4) : base64);
    const bytes = new Uint8Array(Math.min(binary.length, limit));
    for (let index = 0; index < bytes.length; index += 1) bytes[index] = binary.charCodeAt(index);
    return { bytes, total, partial: total > bytes.length };
}

const aborted = (signal, error) => signal?.aborted || error?.name === 'AbortError';

/**
 * At most `limit` bytes of a response body, and `more` when it went on. Only
 * that prefix is held — an overflowing chunk is copied down to what fits — and
 * the stream is cancelled however the read ends. A body that cannot be
 * streamed is refused rather than read whole.
 */
async function readPrefix(response, limit, signal) {
    const reader = response.body?.getReader?.();
    if (!reader) {
        if (response.body?.cancel) response.body.cancel().catch(() => {});
        throw new DocumentReadError('unsupported');
    }
    const chunks = [];
    let kept = 0;
    let more = false;
    let finished = false;
    // An abort ends a pending chunk read even when the body does not follow the signal.
    const stop = () => { reader.cancel().catch(() => {}); };
    signal?.addEventListener('abort', stop, { once: true });
    try {
        for (;;) {
            if (signal?.aborted) throw new DOMException('The read was stopped.', 'AbortError');
            const { done, value } = await reader.read();
            if (signal?.aborted) throw new DOMException('The read was stopped.', 'AbortError');
            if (done) { finished = true; break; }
            const room = limit - kept;
            if (value.length > room) {
                if (room > 0) chunks.push(value.slice(0, room));
                kept += Math.max(room, 0);
                more = true;
                break;
            }
            chunks.push(value);
            kept += value.length;
        }
    } catch (error) {
        if (aborted(signal, error)) throw error;
        throw new DocumentReadError('incomplete', { status: response.status });
    } finally {
        signal?.removeEventListener('abort', stop);
        if (!finished) reader.cancel().catch(() => {});
    }
    const bytes = new Uint8Array(kept);
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }
    return { bytes, more };
}

async function errorReason(response, signal) {
    try {
        const { bytes } = await readPrefix(response, ERROR_BODY_MAX_BYTES, signal);
        return String(JSON.parse(new TextDecoder().decode(bytes))?.reason_code || '');
    } catch (error) {
        if (aborted(signal, error)) throw error;
        return '';
    }
}

async function fetchDocument(url, { signal, limit, knownSize, fetchImpl }) {
    const size = Number(knownSize);
    // A known small file is fetched whole: a Range on an empty file answers 416.
    const ranged = !(knownSize !== null && knownSize !== '' && Number.isFinite(size) && size >= 0 && size <= limit);
    let response;
    try {
        response = await fetchImpl(url, { signal, headers: ranged ? { Range: `bytes=0-${limit - 1}` } : {} });
    } catch (error) {
        if (aborted(signal, error)) throw error;
        throw new DocumentReadError('network', { reason: String(error?.message || error) });
    }
    // Only the exact empty-file answer is an empty document; any other 416 is a refusal.
    if (response.status === 416 && /^bytes \*\/0$/.test(response.headers.get('content-range') || '')) {
        response.body?.cancel?.().catch(() => {});
        return { bytes: new Uint8Array(0), total: 0, partial: false };
    }
    if (response.status !== 200 && response.status !== 206) {
        throw new DocumentReadError('http', { status: response.status, reason: await errorReason(response, signal) });
    }
    const range = (response.headers.get('content-range') || '').match(/^bytes (\d+)-(\d+)\/(\d+)$/);
    if (response.status === 206 && (!range || Number(range[1]) !== 0)) {
        response.body?.cancel?.().catch(() => {});
        throw new DocumentReadError('http', { status: 206, reason: 'unexpected_range' });
    }
    // A content-length counts encoded bytes once a content-encoding applies.
    const length = response.headers.has('content-length') && !response.headers.has('content-encoding')
        ? Number(response.headers.get('content-length')) : NaN;
    const total = range ? Number(range[3]) : Number.isFinite(length) ? length : null;
    const expected = range ? Number(range[2]) + 1 : total;
    const { bytes, more } = await readPrefix(response, limit, signal);
    // A body that stops before its own declared length is a broken transfer,
    // not a deliberate prefix: it is never presented as the document.
    if (!more && expected !== null && bytes.length < Math.min(expected, limit)) {
        throw new DocumentReadError('incomplete', { status: response.status });
    }
    return { bytes, total, partial: more || (total !== null && total > bytes.length) };
}

/**
 * Bounded read of one delivered copy: `{bytes, total, partial}`. `total` is the
 * file's full size when the source states it, else null. A refused or
 * unavailable copy throws DocumentReadError with the route's status and
 * reason code; there is no fallback to another address of the file. The read
 * ends with `signal` and, as `timeout`, after `timeoutMs`.
 */
export async function readDocumentBytes(source, {
    signal, limit = DOCUMENT_READER_MAX_BYTES, knownSize = null, timeoutMs = DOCUMENT_READER_TIMEOUT_MS,
    fetchImpl = apiFetch,
} = {}) {
    if (source?.base64) return inlineBytes(source.base64, limit);
    if (!source?.url) throw new DocumentReadError('unavailable');
    const controller = new AbortController();
    const stop = () => controller.abort();
    if (signal?.aborted) stop();
    else signal?.addEventListener('abort', stop, { once: true });
    let timedOut = false;
    const timer = setTimeout(() => { timedOut = true; stop(); }, timeoutMs);
    try {
        return await fetchDocument(source.url, { signal: controller.signal, limit, knownSize, fetchImpl });
    } catch (error) {
        if (timedOut && !signal?.aborted) throw new DocumentReadError('timeout');
        throw error;
    } finally {
        clearTimeout(timer);
        signal?.removeEventListener('abort', stop);
    }
}

/**
 * The image at `src`, loaded and decoded by the engine in a detached <img>,
 * which the promise resolves with. It rejects DocumentReadError `image` when the
 * engine cannot load or show it and `timeout` after `timeoutMs`; with `signal`
 * it stops loading (its source is dropped) and rejects as an abort. However it
 * ends, its listeners and timer are gone, so a late event does nothing.
 */
export function loadReaderImage(src, { signal, alt = '', doc = globalThis.document, timeoutMs = DOCUMENT_READER_TIMEOUT_MS } = {}) {
    return new Promise((resolve, reject) => {
        const image = doc.createElement('img');
        image.className = 'document-reader-image';
        image.setAttribute('alt', alt);
        let timer = null;
        const finish = (error) => {
            clearTimeout(timer);
            image.removeEventListener('load', onLoad);
            image.removeEventListener('error', onError);
            signal?.removeEventListener('abort', onAbort);
            if (!error) { resolve(image); return; }
            image.removeAttribute('src');
            reject(error);
        };
        const onLoad = () => finish(null);
        const onError = () => finish(new DocumentReadError('image'));
        const onAbort = () => finish(new DOMException('The load was stopped.', 'AbortError'));
        if (signal?.aborted) { onAbort(); return; }
        image.addEventListener('load', onLoad);
        image.addEventListener('error', onError);
        signal?.addEventListener('abort', onAbort, { once: true });
        timer = setTimeout(() => finish(new DocumentReadError('timeout')), timeoutMs);
        image.setAttribute('src', src);
    });
}

/**
 * UTF-8 text of the read bytes. A partial prefix may end inside a character:
 * that trailing sequence is withheld, not called malformed. Bytes that are not
 * UTF-8 show as U+FFFD with `malformed`; a NUL byte marks the file `binary`.
 */
export function decodeDocumentText(bytes, { partial = false } = {}) {
    if (bytes.includes(0)) return { text: '', binary: true, malformed: false };
    try {
        return { text: new TextDecoder('utf-8', { fatal: true }).decode(bytes, { stream: partial }), binary: false, malformed: false };
    } catch {
        return { text: new TextDecoder('utf-8').decode(bytes, { stream: partial }), binary: false, malformed: true };
    }
}

const FAILURES = {
    review_source_changed: 'The selected saved answer changed or is unavailable. This view has not switched to another answer.',
    review_source_unavailable: 'The selected saved review text is missing, unreadable, or failed its integrity check. Readable neighboring reviews remain available.',
    review_source_invalid: 'This review has no valid saved source selector.',
    artifact_unverified: 'This delivered copy is missing or did not pass its integrity check, so it is not shown. Ask Ouroboros to send the file again.',
    artifact_identity_changed: 'This file changed after it was delivered, so the delivered copy cannot be shown. Ask Ouroboros to send the file again.',
    artifact_unavailable: 'This device cannot read the delivered copy right now.',
    upload_unavailable: 'This attachment is no longer stored, so it cannot be shown. Attach the file again to share it.',
    upload_unreadable: 'Ouroboros cannot read this attachment right now.',
};

// `[template, params, retriable]`: what the owner reads and whether Retry can help.
function failure(error, file) {
    if (file.kind === 'image') {
        if (error?.code === 'timeout') {
            return ['The image did not arrive within {seconds} seconds, so loading stopped.',
                { seconds: Math.round(DOCUMENT_READER_TIMEOUT_MS / 1000) }, true];
        }
        // Inline bytes the engine refused stay refused; an address may answer next time.
        return String(file.src).startsWith('data:')
            ? ['This app cannot show the image. Download it to open it in another app.', {}, false]
            : ['Could not load the image. Retry, or download it to open it in another app.', {}, true];
    }
    if (error?.code === 'unavailable') return ['This message carries no readable copy of the file.', {}, false];
    if (error?.code === 'incomplete') return ['The transfer ended before the whole document arrived.', {}, true];
    if (error?.code === 'timeout') {
        return ['The document did not arrive within {seconds} seconds, so loading stopped.',
            { seconds: Math.round(DOCUMENT_READER_TIMEOUT_MS / 1000) }, true];
    }
    if (error?.code === 'unsupported') return ['This app cannot read the document here. Download it to open it in another app.', {}, false];
    if (error?.code !== 'http') return ['Could not reach Ouroboros to load the document.', {}, true];
    const gone = error.status === 404 || error.reason === 'artifact_identity_changed';
    if (FAILURES[error.reason]) return [FAILURES[error.reason], {}, !gone];
    if (error.status === 404) return ['The delivered copy is no longer available. Ask Ouroboros to send the file again.', {}, false];
    return ['Could not load the document (HTTP {status}).', { status: error.status }, true];
}

let readerCount = 0;

const IMAGE_MIN_SCALE = 1;
const IMAGE_MAX_SCALE = 4;
const IMAGE_ZOOM_STEP = 1.5;
const IMAGE_POINTER_SLOP = 8;

/**
 * Own the image-only viewport interaction without making the document reader a
 * second image component. The image stays the exact decoded node supplied by
 * the reader; this object owns only transient scale/translation and pointer
 * capture. All coordinates are relative to the stage's visual centre, which
 * keeps focal zoom stable when a phone pinches or a trackpad emits a wheel.
 */
function createImageViewport(stage, image) {
    let scale = IMAGE_MIN_SCALE;
    let translateX = 0;
    let translateY = 0;
    let baseWidth = 0;
    let baseHeight = 0;
    let pointers = new Map();
    let gesture = null;
    let suppressClick = false;
    const disposers = [];

    const listen = (target, type, handler, options) => {
        if (!target?.addEventListener) return;
        target.addEventListener(type, handler, options);
        disposers.push(() => target.removeEventListener(type, handler, options));
    };

    const rect = () => {
        const value = stage.getBoundingClientRect?.();
        return value && value.width ? value : {
            left: 0,
            top: 0,
            width: stage.clientWidth || 1,
            height: stage.clientHeight || 1,
        };
    };

    const dimensions = () => {
        const value = image.getBoundingClientRect?.();
        return {
            width: value?.width || image.offsetWidth || image.naturalWidth || 1,
            height: value?.height || image.offsetHeight || image.naturalHeight || 1,
        };
    };

    const setPosition = () => {
        stage.style?.setProperty('--image-scale', String(scale));
        stage.style?.setProperty('--image-x', `${translateX}px`);
        stage.style?.setProperty('--image-y', `${translateY}px`);
        stage.classList?.toggle('is-image-panned', scale > IMAGE_MIN_SCALE
            && (Math.abs(translateX) > 0.5 || Math.abs(translateY) > 0.5));
    };

    const clampPosition = () => {
        const viewport = rect();
        const width = baseWidth * scale;
        const height = baseHeight * scale;
        const limitX = Math.max(0, (width - viewport.width) / 2);
        const limitY = Math.max(0, (height - viewport.height) / 2);
        translateX = Math.max(-limitX, Math.min(limitX, translateX));
        translateY = Math.max(-limitY, Math.min(limitY, translateY));
    };

    const rel = (event) => {
        const viewport = rect();
        return {
            x: (event.clientX ?? viewport.left) - viewport.left - viewport.width / 2,
            y: (event.clientY ?? viewport.top) - viewport.top - viewport.height / 2,
        };
    };

    const apply = () => {
        clampPosition();
        setPosition();
    };

    const relPoint = (point) => {
        const viewport = rect();
        return {
            x: point.x - viewport.left - viewport.width / 2,
            y: point.y - viewport.top - viewport.height / 2,
        };
    };

    const zoomAt = (factor, point = null) => {
        const next = Math.max(IMAGE_MIN_SCALE, Math.min(IMAGE_MAX_SCALE, scale * factor));
        if (Math.abs(next - scale) < 0.001) return false;
        const focus = point ? relPoint(point) : { x: 0, y: 0 };
        const ratio = next / scale;
        translateX = focus.x - ratio * (focus.x - translateX);
        translateY = focus.y - ratio * (focus.y - translateY);
        scale = next;
        apply();
        return true;
    };

    const reset = () => {
        scale = IMAGE_MIN_SCALE;
        translateX = 0;
        translateY = 0;
        apply();
    };

    const panBy = (x, y) => {
        if (scale <= IMAGE_MIN_SCALE) return false;
        translateX += x;
        translateY += y;
        apply();
        return true;
    };

    const centerOf = (first, second) => ({
        x: (first.x + second.x) / 2,
        y: (first.y + second.y) / 2,
    });

    const distance = (first, second) => Math.hypot(first.x - second.x, first.y - second.y);

    const startGesture = () => {
        const values = [...pointers.values()];
        if (values.length >= 2) {
            const first = values[0];
            const second = values[1];
            gesture = {
                mode: 'pinch',
                distance: Math.max(1, distance(first, second)),
                center: centerOf(first, second),
                startScale: scale,
                startX: translateX,
                startY: translateY,
                moved: false,
            };
        } else if (values.length === 1) {
            gesture = { mode: 'pan', last: { ...values[0] }, moved: false };
        }
    };

    const pointerDown = (event) => {
        if (event.pointerType === 'mouse' && event.button !== 0) return;
        pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
        try { stage.setPointerCapture?.(event.pointerId); } catch {}
        startGesture();
    };

    const pointerMove = (event) => {
        const previous = pointers.get(event.pointerId);
        if (!previous) return;
        const next = { x: event.clientX, y: event.clientY };
        pointers.set(event.pointerId, next);
        if (!gesture) return;
        if (gesture.mode === 'pan' && pointers.size === 1) {
            const moved = Math.hypot(next.x - gesture.last.x, next.y - gesture.last.y);
            if (moved > IMAGE_POINTER_SLOP) gesture.moved = true;
            if (gesture.moved) panBy(next.x - gesture.last.x, next.y - gesture.last.y);
            gesture.last = next;
            return;
        }
        if (pointers.size < 2) return;
        const values = [...pointers.values()];
        const first = values[0];
        const second = values[1];
        const currentDistance = Math.max(1, distance(first, second));
        const currentCenter = centerOf(first, second);
        if (currentDistance !== gesture.distance
            || Math.hypot(currentCenter.x - gesture.center.x, currentCenter.y - gesture.center.y) > IMAGE_POINTER_SLOP) {
            gesture.moved = true;
        }
        const nextScale = Math.max(IMAGE_MIN_SCALE, Math.min(IMAGE_MAX_SCALE,
            gesture.startScale * currentDistance / gesture.distance));
        const ratio = nextScale / gesture.startScale;
        const start = relPoint(gesture.center);
        const current = relPoint(currentCenter);
        scale = nextScale;
        translateX = current.x - ratio * (start.x - gesture.startX);
        translateY = current.y - ratio * (start.y - gesture.startY);
        apply();
    };

    const pointerEnd = (event) => {
        if (gesture?.moved) suppressClick = true;
        pointers.delete(event.pointerId);
        try { stage.releasePointerCapture?.(event.pointerId); } catch {}
        if (pointers.size === 1) startGesture();
        else if (!pointers.size) gesture = null;
    };

    const wheel = (event) => {
        if (event.ctrlKey) {
            event.preventDefault();
            zoomAt(Math.max(0.5, 1 - event.deltaY * 0.01), { x: event.clientX, y: event.clientY });
        } else if (scale > IMAGE_MIN_SCALE) {
            event.preventDefault();
            panBy(-event.deltaX, -event.deltaY);
        }
    };

    listen(stage, 'pointerdown', pointerDown);
    listen(stage, 'pointermove', pointerMove);
    listen(stage, 'pointerup', pointerEnd);
    listen(stage, 'pointercancel', pointerEnd);
    listen(stage, 'wheel', wheel, { passive: false });

    return {
        zoomIn(point) { return zoomAt(IMAGE_ZOOM_STEP, point); },
        zoomOut(point) { return zoomAt(1 / IMAGE_ZOOM_STEP, point); },
        reset,
        zoomAt,
        panBy,
        relayout() {
            const old = dimensions();
            if (scale === IMAGE_MIN_SCALE || !baseWidth) {
                baseWidth = old.width;
                baseHeight = old.height;
            } else {
                baseWidth = old.width / scale;
                baseHeight = old.height / scale;
            }
            apply();
        },
        takeClick() {
            const result = !suppressClick;
            suppressClick = false;
            return result;
        },
        handleKey(key) {
            if (key === '+' || key === '=') return zoomAt(IMAGE_ZOOM_STEP);
            if (key === '-' || key === '_') return zoomAt(1 / IMAGE_ZOOM_STEP);
            if (key === '0' || key === 'Home') { reset(); return true; }
            if (key === 'ArrowLeft') return panBy(40, 0);
            if (key === 'ArrowRight') return panBy(-40, 0);
            if (key === 'ArrowUp') return panBy(0, 40);
            if (key === 'ArrowDown') return panBy(0, -40);
            return false;
        },
        destroy() {
            for (const dispose of disposers) dispose();
            pointers.clear();
            gesture = null;
        },
        get scale() { return scale; },
    };
}

const DIALOG_HTML = `
    <div class="document-reader-panel">
        <header class="document-reader-head has-lead">
            <div class="document-reader-lead">
                <div class="document-reader-identity" data-i18n-authored>
                    <h2 class="document-reader-title scroll-fade-y" tabindex="0"></h2>
                    <div class="document-reader-meta"></div>
                </div>
                <div class="document-reader-actions">
                    <div class="document-reader-views ui-segment-group" role="group" aria-label="View" hidden>
                        <button type="button" class="ui-segment active" data-reader-view="formatted" aria-pressed="true">Formatted</button>
                        <button type="button" class="ui-segment" data-reader-view="source" aria-pressed="false">Source</button>
                    </div>
                    <div class="document-reader-zoom" role="group" aria-label="Image zoom" hidden>
                        <button type="button" class="btn btn-default btn-glyph" data-reader-zoom="out" aria-label="Zoom out" title="Zoom out">${SHELL_ICONS.minus}</button>
                        <button type="button" class="btn btn-default" data-reader-zoom="reset">Reset</button>
                        <button type="button" class="btn btn-default btn-glyph" data-reader-zoom="in" aria-label="Zoom in" title="Zoom in">${SHELL_ICONS.plus}</button>
                    </div>
                    <div class="document-reader-file">
                        <button type="button" class="btn btn-default" data-reader-action="copy" hidden>Copy</button>
                        <button type="button" class="btn btn-default" data-reader-action="open">Open</button>
                        <button type="button" class="btn btn-default" data-reader-action="download">Download</button>
                    </div>
                </div>
            </div>
            <button type="button" class="btn btn-default btn-glyph document-reader-close" data-reader-action="close" aria-label="Close document" title="Close document">${SHELL_ICONS.close}</button>
        </header>
        <div class="document-reader-notice" role="note" hidden></div>
        <div class="document-reader-body-frame scroll-fade-focus-frame">
            <div class="document-reader-body scroll-fade-y" tabindex="0" role="region" aria-label="Document text" aria-busy="true"></div>
        </div>
    </div>`;

/**
 * One reader per chat instance. `open(file, {owner, returnFocus, pointer})`
 * shows a modal over the conversation with the reading region focused, so keys
 * scroll it at once; opened by a pointer, its focus ring waits for the first key.
 * A document `file` carries its message's copy as `reader`; an `image` one, the
 * `src` its tile shows (and `title` when its header names more than the file).
 * `release(root)` closes it when the message that opened it leaves; `destroy()`
 * with the chat. `holds(root)` checks ownership, including a nested opener, while the
 * reader is portalled; `onRelease` is called after teardown and focus return.
 * Closing aborts the read, disposes Markdown enhancements and
 * returns focus to the card when it is still there, without scrolling, so the
 * conversation keeps its place. `actions.open/download` are the card's existing
 * file actions, and `actions.copy` the photo menu's, offered for an image.
 */
export function createDocumentReader({ actions = {}, formatSize = (bytes) => `${bytes} B`, doc = globalThis.document,
    onRelease = () => {} } = {}) {
    let session = null;
    let destroyed = false;

    function setNotice(current, lines) {
        const notice = current.dialog.querySelector('.document-reader-notice');
        notice.replaceChildren(...lines.map(([key, params]) => {
            const line = doc.createElement('p');
            fmtInto(line, key, params);
            return line;
        }));
        notice.hidden = !lines.length;
    }

    function setSceneChrome(current, visible) {
        if (current.kind !== 'image') return;
        const head = current.dialog.querySelector('.document-reader-head');
        current.sceneChromeVisible = visible;
        head.hidden = !visible;
        current.dialog.classList.toggle('is-scene-chrome-hidden', !visible);
        if (visible) {
            current.dialog.removeAttribute('aria-label');
            current.dialog.setAttribute('aria-labelledby', current.title.id);
        } else {
            // The labelled heading is hidden with the chrome. Keep the dialog
            // named for assistive technology while the body remains focused.
            current.dialog.removeAttribute('aria-labelledby');
            const name = current.file.title || current.file.filename;
            if (name) current.dialog.dataset.i18nSkipAttrs = '';  // its label is the file's name; the words inside it translate
            current.dialog.setAttribute('aria-label', name || 'Image');
            current.body.focus({ preventScroll: true });
        }
    }

    function sceneTouchEnabled(current) {
        const matchMedia = current.dialog.ownerDocument.defaultView?.matchMedia;
        return current.kind === 'image'
            && Boolean(matchMedia?.('(pointer: coarse)')?.matches)
            && Boolean(matchMedia?.('(max-width: 620px)')?.matches);
    }

    function showStatus(current, key, params = {}, { retry = false, tone = 'info' } = {}) {
        const body = current.body;
        destroyChatMarkdown(body);
        current.viewport?.destroy();
        current.viewport = null;
        current.dialog.querySelector('.document-reader-zoom').hidden = true;
        body.classList.remove('is-image', 'is-actual');
        setSceneChrome(current, true);
        const status = doc.createElement('div');
        status.className = `document-reader-status is-${tone}`;
        status.setAttribute('role', tone === 'error' ? 'alert' : 'status');
        const text = doc.createElement('p');
        fmtInto(text, key, params);
        status.append(text);
        if (retry) {
            const button = doc.createElement('button');
            button.type = 'button';
            button.className = 'btn btn-default';
            button.dataset.readerAction = 'retry';
            button.textContent = 'Retry';
            status.append(button);
        }
        body.replaceChildren(status);
        body.setAttribute('aria-busy', String(tone === 'loading'));
    }

    function showContent(current) {
        const body = current.body;
        destroyChatMarkdown(body);
        const formatted = current.kind === 'markdown' && current.view === 'formatted';
        // The chosen view is the strip's own state (.active, which its travelling fill follows), pressed for a reader.
        for (const button of current.dialog.querySelectorAll('[data-reader-view]')) {
            const chosen = button.dataset.readerView === current.view;
            button.classList.toggle('active', chosen);
            button.setAttribute('aria-pressed', String(chosen));
        }
        let content;
        if (current.kind === 'image') {
            current.viewport?.destroy();
            content = doc.createElement('div');
            content.className = 'document-reader-image-stage';
            content.setAttribute('role', 'img');
            content.setAttribute('aria-label', current.file.title || current.file.filename || 'Image');
            content.append(current.image);
            body.classList.add('is-image');
            body.classList.remove('is-actual');
        } else if (formatted) {
            content = doc.createElement('div');
            content.className = 'document-reader-markdown';
            // Document semantics: a single newline inside a paragraph is a soft break.
            mountChatMarkdown(content, current.text, { softBreaks: true });
        } else {
            content = doc.createElement('pre');
            content.className = 'document-reader-source';
            content.textContent = current.text;
        }
        // The document's own words, attributes included, are never interface text.
        content.setAttribute('data-i18n-authored', '');
        body.replaceChildren(content);
        body.setAttribute('aria-busy', 'false');
        body.scrollTop = 0;
        if (formatted) enhanceChatMarkdown(content);
        if (current.kind === 'image') {
            current.viewport = createImageViewport(content, current.image);
            current.viewport.relayout();
            current.dialog.querySelector('.document-reader-zoom').hidden = false;
        }
    }

    async function load(current) {
        current.controller?.abort();
        const controller = new AbortController();
        current.controller = controller;
        current.loaded = false;
        const views = current.dialog.querySelector('.document-reader-views');
        const zoom = current.dialog.querySelector('.document-reader-zoom');
        views.hidden = true;
        zoom.hidden = true;
        setNotice(current, []);
        const image = current.kind === 'image';
        showStatus(current, image ? 'Loading the image…' : 'Loading the document…', {}, { tone: 'loading' });
        let result;
        try {
            result = image
                ? await loadReaderImage(current.file.src, { signal: controller.signal, alt: current.file.title || current.file.filename, doc })
                : await readDocumentBytes(current.file.reader, { signal: controller.signal, knownSize: current.file.size });
        } catch (error) {
            if (session !== current || controller.signal.aborted) return;
            const [key, params, retry] = failure(error, current.file);
            showStatus(current, key, params, { retry, tone: 'error' });
            return;
        }
        if (session !== current || controller.signal.aborted) return;
        if (image) {
            current.image = result;
            current.loaded = true;
            showContent(current);
            return;
        }
        const decoded = decodeDocumentText(result.bytes, { partial: result.partial });
        if (decoded.binary) {
            showStatus(current, 'This file does not look like text, so it is not shown here. Download it to open it in another app.', {}, { tone: 'error' });
            return;
        }
        const notices = [];
        if (result.partial) {
            notices.push(result.total
                ? ['Showing the first {shown} of {total}. Download the file to read all of it.',
                    { shown: formatSize(result.bytes.length), total: formatSize(result.total) }]
                : ['Showing the first {shown}. Download the file to read all of it.', { shown: formatSize(result.bytes.length) }]);
        }
        if (decoded.malformed) notices.push(['Some bytes are not valid UTF-8 text and show as �.', {}]);
        setNotice(current, notices);
        current.text = decoded.text;
        current.loaded = true;
        views.hidden = current.kind !== 'markdown';
        showContent(current);
    }

    function close({ restoreFocus = true } = {}) {
        const current = session;
        if (!current) return;
        session = null;
        current.controller?.abort();
        current.viewport?.destroy();
        current.viewport = null;
        destroyChatMarkdown(current.body);
        for (const dispose of current.disposers) {
            try { dispose(); } catch {}
        }
        // Closed before focus returns: the card behind a modal dialog is inert.
        if (typeof current.dialog.close === 'function' && current.dialog.open) current.dialog.close();
        else current.dialog.removeAttribute('open');
        current.disposeFocus?.({ restoreFocus });
        current.dialog.remove();
        if (current.owner) onRelease();
    }

    function open(file, { owner = null, returnFocus = doc.activeElement, pointer = false } = {}) {
        if (destroyed || !file?.kind || !(file.kind === 'image' ? file.src : file.reader)) return false;
        close({ restoreFocus: false });
        const dialog = doc.createElement('dialog');
        dialog.className = 'document-reader';
        dialog.setAttribute('aria-modal', 'true');
        dialog.innerHTML = DIALOG_HTML;
        const title = dialog.querySelector('.document-reader-title');
        readerCount += 1;
        title.id = `document-reader-title-${readerCount}`;
        dialog.setAttribute('aria-labelledby', title.id);
        title.textContent = file.title || file.filename;
        dialog.querySelector('.document-reader-meta').textContent = file.meta || '';
        dialog.querySelector('[data-reader-action="copy"]').hidden = file.kind !== 'image' || !actions.copy;
        dialog.querySelector('[data-reader-action="open"]').hidden = !actions.open || !file.canOpen;
        dialog.querySelector('[data-reader-action="download"]').hidden = !actions.download;
        const current = {
            dialog, file, owner, kind: file.kind, view: 'formatted', text: '', image: null, loaded: false, controller: null,
            disposers: [], body: dialog.querySelector('.document-reader-body'), disposeFocus: null, viewport: null,
            title, sceneChromeVisible: true, scenePointer: null,
        };
        if (file.kind === 'image') {
            dialog.classList.add('is-image-scene');
            current.body.setAttribute('aria-label', 'Image');
        }
        const listen = (target, type, handler) => {
            if (!target?.addEventListener) return;
            target.addEventListener(type, handler);
            current.disposers.push(() => target.removeEventListener(type, handler));
        };
        // The page behind a modal is inert, so what an action answers is this dialog's own notice and leaves with it. An
        // answer that outlives this opening (a native close included, its event still queued) is the page's, never a
        // later reader's.
        const notice = (message, tone, options = {}) => showToast(message, tone,
            { ...options, ...(session === current && dialog.open ? { host: dialog } : {}) });
        current.disposers.push(() => disposeNotices(dialog));
        listen(doc.defaultView, 'resize', () => {
            if (current.kind !== 'image') return;
            current.viewport?.relayout();
            if (!sceneTouchEnabled(current) && !current.sceneChromeVisible) setSceneChrome(current, true);
        });
        listen(dialog, 'click', (event) => {
            if (session !== current) return;
            // The panel fills the dialog box, so the dialog itself is only hit through its backdrop.
            if (event.target === dialog) { close(); return; }
            const action = event.target.closest?.('[data-reader-action]')?.dataset.readerAction;
            const view = event.target.closest?.('[data-reader-view]')?.dataset.readerView;
            const zoom = event.target.closest?.('[data-reader-zoom]')?.dataset.readerZoom;
            const sceneTarget = event.target.closest?.('.document-reader-body.is-image');
            if (action === 'close') close();
            else if (action === 'retry') {
                // The status that held Retry is replaced: the reading region keeps the focus.
                void load(current);
                current.body.focus();
            }
            else if (action === 'open' || action === 'download' || action === 'copy') void actions[action]?.(file, notice);
            else if (view && view !== current.view && current.loaded) {
                current.view = view;
                showContent(current);
            } else if (zoom && current.loaded && current.viewport) {
                if (zoom === 'in') current.viewport.zoomIn();
                else if (zoom === 'out') current.viewport.zoomOut();
                else current.viewport.reset();
                current.body.focus({ preventScroll: true });
            } else if (sceneTarget && current.loaded && current.viewport?.takeClick()) {
                if (event.detail >= 2) current.viewport.zoomAt(IMAGE_ZOOM_STEP, event);
                else if (sceneTouchEnabled(current)) setSceneChrome(current, !current.sceneChromeVisible);
            }
        });
        listen(dialog, 'cancel', (event) => { event.preventDefault(); close(); });
        current.body.classList.toggle('is-quiet-focus', pointer);
        listen(dialog, 'keydown', (event) => {
            if (event.target.closest?.('[aria-modal="true"]') !== dialog) return;  // a question over the document has its own keys
            current.body.classList.remove('is-quiet-focus');
            if (current.kind === 'image' && !current.sceneChromeVisible && event.key !== 'Escape') setSceneChrome(current, true);
            // The plain keys move the picture; with ⌘, Ctrl or Alt they are the window's (its size, a browser's zoom), and
            // one the app has already answered (interface_size.js) is not the picture's too.
            if (current.kind === 'image' && current.loaded && current.viewport && event.key !== 'Escape'
                && !event.defaultPrevented && !event.metaKey && !event.ctrlKey && !event.altKey) {
                if (current.viewport.handleKey(event.key)) event.preventDefault();
            }
        });
        listen(dialog, 'close', () => { if (session === current) close({ restoreFocus: false }); });
        doc.body.appendChild(dialog);
        session = current;
        current.disposers.push(bindScrollFade(current.title), bindScrollFade(current.body));
        // The engine refocuses what was focused at showModal when the dialog closes; WebKit does
        // not focus a pressed button, so the opener takes focus first, in place.
        if (returnFocus && returnFocus !== doc.activeElement) returnFocus.focus?.({ preventScroll: true });
        if (typeof dialog.showModal === 'function') dialog.showModal(); else dialog.setAttribute('open', '');
        current.disposeFocus = bindDialogFocus(dialog, {
            initialFocus: current.body, returnFocus, onEscape: () => close(), preventScroll: true,
        });
        current.disposers.push(bindDialogLayer(dialog, close));
        void load(current);
        return true;
    }

    function holds(root) {
        const owner = session?.owner;
        return Boolean(owner && (owner === root || root?.contains?.(owner)));
    }

    function release(root) {
        if (holds(root)) close({ restoreFocus: false });
    }

    function destroy() {
        close({ restoreFocus: false });
        destroyed = true;
    }

    return { open, close, release, destroy, holds, isOpen: () => session !== null };
}
