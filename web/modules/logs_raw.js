import { apiFetch, fetchJson } from './api_client.js';
import { fmt, tr, tx, withPassiveLookups } from './i18n.js';
import { bindScrollFade } from './scroll_fade.js';
import { downloadBlobViaHostBridge, shellBridgeApi } from './ui_helpers.js';
import { escapeHtmlAttr as escape, machineWords } from './utils.js';

// One explicit opening owns one page. The source is fixed until it is closed: a repeated event must never
// silently substitute newer bytes. File rows use the gateway's verified reader; unreferenced live events say
// "Received event" and serialize large snapshots off the UI thread. Neither path accumulates pages in the DOM.
// The record is the last section of the event's one fold (logs.js): opening the fold reads it, closing it lets the
// page go. Paging shows only for a record of more than one page. The tools are small neutral capsules, as every other
// Retry is (UI_CONTROL_TEXT_INVENTORY.md).
const firstLabel = () => tx('First page'), nextLabel = () => tx('Next page'), retryLabel = () => tx('Retry'), downloadLabel = () => tx('Download full');
export const logRawHtml = () => `<div class="scroll-fade-focus-frame"><pre class="log-raw scroll-fade-y" hidden></pre></div>
    <div class="log-raw-tools" hidden><div class="log-raw-status ui-status" role="status"></div>
        <div class="log-raw-pages"><button class="btn btn-default btn-sm" data-raw-action="first" type="button" hidden>${escape(firstLabel())}</button>
        <button class="btn btn-default btn-sm" data-raw-action="next" type="button" hidden>${escape(nextLabel())}</button>
        <button class="btn btn-default btn-sm" data-raw-action="retry" type="button" hidden>${escape(retryLabel())}</button>
        <a class="btn btn-default btn-sm log-raw-download" download="log-row.json" hidden>${escape(downloadLabel())}</a></div></div>`;
const PAGE_BYTES = 65536;
const SOURCE_KEYS = ['v', 'kind', 'placement', 'task_id', 'log', 'start', 'length', 'sha256'];
const sameSource = (a, b) => a && b && SOURCE_KEYS.every(key => a[key] === b[key]);
const rawUrl = (raw, params) => `/api/logs/${encodeURIComponent(raw.source.log)}/raw?${new URLSearchParams({ ref: raw.ref, ...params })}`;
// A reconstruction whose receipt could not be used is the stored event served whole: its status names what it lacks.
const RECEIPT_GAPS = { receipt_unavailable: 'receipt unavailable', receipt_mismatch: 'receipt does not match' };
function receiptGap(data) {
    const missing = data.unavailable_fields?.length || 0;
    if (!missing) return '';
    const reason = tx(Object.hasOwn(RECEIPT_GAPS, data.unavailable_reason) ? RECEIPT_GAPS[data.unavailable_reason] : 'receipt not used');
    return ` · ${fmt(missing === 1 ? '{reason}: {n} declared field missing' : '{reason}: {n} declared fields missing', { reason, n: missing })}`;
}
const digest = (sha) => `${String(sha).slice(0, 12)}…`;  // a glance compares it; a download is checked whole
// A record of one page reads whole: no paging, no byte range, one JSON value indented. A longer one's page is as read.
const whole = (data) => data.offset === 0 && !data.has_more;
function wholeText(data) {
    if (!whole(data)) return data.text;
    try { return JSON.stringify(JSON.parse(data.text), null, 2); } catch { return data.text; }
}

// Only a demonstrably small JSON value is serialized on the UI thread. The budget includes escaping and nesting;
// the worker handles the rest, including a received 17 MB checkpoint with no canonical file reference yet.
function smallText(value) {
    let budget = 8000;
    const seen = new Set();
    const fits = (item, depth = 0) => {
        budget -= 4 + depth * 2;
        if (budget < 0 || depth > 32) return false;
        if (typeof item === 'string') budget -= item.length;
        else if (item && typeof item === 'object') {
            if (seen.has(item)) return false;
            seen.add(item);
            for (const key of Object.keys(item)) {
                budget -= key.length + 4;
                if (!fits(item[key], depth + 1)) return false;
            }
            seen.delete(item);
        }
        return budget >= 0;
    };
    if (!fits(value)) return null;
    const text = JSON.stringify(value, null, 2);
    if (typeof text !== 'string') throw new Error('this event has no JSON form');
    return new TextEncoder().encode(text).length <= PAGE_BYTES ? text : null;
}

export function createLogRaw({ visible }) {
    const bindings = new WeakMap(), opened = new Set();
    function stop(view) {
        view.turn += 1;
        view.abort?.abort(); view.abort = null;
        view.downloadAbort?.abort(); view.downloadAbort = null;
        view.worker?.terminate(); view.worker = null;
        view.rejectWorker?.(new DOMException('Raw closed', 'AbortError')); view.rejectWorker = null;
    }
    function release(view) {
        stop(view);
        if (view.url) { URL.revokeObjectURL(view.url); view.download.removeAttribute('href'); view.download.hidden = true; }
        view.url = null; view.blob = null;
    }
    const shown = view => visible() && !view.fold.closest?.('[hidden]');
    const current = (view, turn) => opened.has(view) && view.turn === turn && shown(view);
    // Another page takes focus after Logs leaves; WebKit clears its selection even though Raw's text stays.
    function keepSelection(view) {
        const selection = view.pre.ownerDocument?.getSelection?.();
        view.ranges = selection?.rangeCount && !selection.isCollapsed && view.pre.contains(selection.anchorNode)
            && view.pre.contains(selection.focusNode)
            ? Array.from({ length: selection.rangeCount }, (_, index) => selection.getRangeAt(index).cloneRange()) : null;
    }
    function restoreSelection(view) {
        const selection = view.pre.ownerDocument?.getSelection?.(), ranges = view.ranges;
        view.ranges = null;
        if (!selection || !ranges?.length || !ranges.every(range => view.pre.contains(range.startContainer) && view.pre.contains(range.endContainer))) return;
        selection.removeAllRanges();
        ranges.forEach(range => selection.addRange(range));
    }
    function status(view, say) { view.sayStatus = say; view.status.textContent = say(); }
    function resay(view) {
        withPassiveLookups(() => {
            for (const [node, label] of [[view.first, firstLabel], [view.nextButton, nextLabel], [view.retry, retryLabel],
                [view.download, downloadLabel], [view.status, view.sayStatus]]) {
                if (!label) continue;
                const words = label();
                if (node.textContent !== words) node.textContent = words;
            }
        });
    }
    function showPage(view, data) {
        view.ranges = null;
        view.next = data.next_offset;
        view.shown = data.offset;
        view.pre.textContent = wholeText(data);
        view.pre.scrollTop = 0;
        view.pre.scrollLeft = 0;
        view.first.disabled = data.offset === 0;
        view.nextButton.disabled = !data.has_more;
        view.first.hidden = view.nextButton.hidden = whole(data);
        view.retry.hidden = true;
        view.download.hidden = false;
        const { text: _text, ...facts } = data;
        status(view, () => {
            const identity = view.raw ? `${machineWords(facts.representation)}${receiptGap(facts)} · ${fmt('Source SHA-256 {hash}', { hash: digest(facts.source.sha256) })}` : tx('Received event');
            return whole(facts) ? identity : fmt('{start}–{end} of {total} bytes · {identity}', {
                start: facts.offset, end: facts.next_offset, total: facts.total_bytes, identity,
            });
        });
        view.loading = false;
    }
    async function read(view, offset = 0) {
        stop(view);
        const turn = view.turn;
        // Shown again, a received event's page is still on screen: only its download is built again, the page is not
        // written, so its scroll and a selection in it stay. Moving to a page shows that page from its top.
        const again = !view.raw && view.shown === offset;
        view.offset = offset; view.loading = true; view.owed = false;
        if (!again) {
            view.first.disabled = view.nextButton.disabled = true;
            view.retry.hidden = true;
            status(view, () => tx('Loading Raw…'));
        }
        try {
            if (view.raw) {
                const raw = view.raw;
                if (!['events', 'tools', 'supervisor'].includes(raw.source?.log) || typeof raw.ref !== 'string') throw new Error('Invalid Raw reference');
                view.abort = new AbortController();
                const data = await fetchJson(rawUrl(raw, { offset, limit: PAGE_BYTES }), { cache: 'no-store', signal: view.abort.signal });
                if (!current(view, turn)) return;
                if (!sameSource(raw.source, data.source) || data.representation !== raw.representation
                    || (view.payloadHash && (view.payloadHash !== data.sha256 || view.total !== data.total_bytes))) {
                    throw new Error('Raw source changed; this page was not substituted');
                }
                const bytes = typeof data.text === 'string' ? new TextEncoder().encode(data.text).length : -1;
                if (data.offset !== offset || !Number.isSafeInteger(data.next_offset) || !Number.isSafeInteger(data.total_bytes)
                    || !/^[a-f0-9]{64}$/.test(data.sha256 || '') || bytes < 0 || bytes > PAGE_BYTES
                    || data.next_offset !== offset + bytes || data.next_offset > data.total_bytes
                    || data.has_more !== (data.next_offset < data.total_bytes) || (data.has_more && !bytes)
                    || (data.unavailable_fields !== undefined && (!Array.isArray(data.unavailable_fields)
                        || data.unavailable_fields.some(name => typeof name !== 'string')))) throw new Error('Invalid Raw page');
                view.payloadHash = data.sha256; view.total = data.total_bytes;
                view.download.href = rawUrl(raw, { download: 1 });
                showPage(view, data);
            } else {
                if (!view.blob) {
                    const small = smallText(view.event);
                    const blob = small !== null ? new Blob([small], { type: 'application/json' }) : await new Promise((resolve, reject) => {
                        view.rejectWorker = reject;
                        const worker = view.worker = new Worker(new URL('./logs_raw_worker.js', import.meta.url), { type: 'module' });
                        worker.onmessage = ({ data }) => data.error ? reject(new Error(data.error)) : resolve(data.blob);
                        worker.onerror = () => reject(new Error('Received event could not be serialized'));
                        worker.postMessage(view.event);
                    });
                    if (!current(view, turn)) return;
                    view.rejectWorker = null;
                    view.blob = blob;
                }
                if (!current(view, turn)) return;
                view.worker?.terminate(); view.worker = null;
                if (!view.url) view.url = URL.createObjectURL(view.blob);
                view.download.href = view.url;
                if (again) { view.download.hidden = false; view.loading = false; restoreSelection(view); return; }
                // Withhold an unfinished UTF-8 code point, just as the gateway does. No character-count cursor.
                const bytes = new Uint8Array(await view.blob.slice(offset, offset + PAGE_BYTES + 1).arrayBuffer());
                let end = Math.min(PAGE_BYTES, bytes.length);
                if (end < bytes.length) while (end && (bytes[end] & 0xc0) === 0x80) end -= 1;
                const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes.subarray(0, end));
                if (!current(view, turn)) return;
                showPage(view, { offset, next_offset: offset + end, total_bytes: view.blob.size, has_more: offset + end < view.blob.size, text });
            }
        } catch (error) {
            if (!current(view, turn)) return;
            view.worker?.terminate(); view.worker = null;
            view.loading = false;
            view.retry.hidden = false;
            view.download.hidden = true;
            const code = [error.status && `HTTP ${error.status}`, error.body?.reason_code].filter(Boolean).join(', ');
            const reason = error.message;
            status(view, () => code ? fmt('Raw unavailable ({code}): {reason}', { code, reason })
                : fmt('Raw unavailable: {reason}', { reason }));
        }
    }
    function close(view) {
        opened.delete(view); release(view);
        view.disposeFade?.(); view.disposeFade = null;
        view.pre.hidden = true; view.pre.textContent = ''; view.tools.hidden = true;
    }
    async function download(view) {
        // Packaged launchers accept only their older file routes. An explicit download uses their existing bytes
        // bridge; ordinary browsers stream the attachment URL. Neither path puts the full value in the DOM.
        const turn = view.turn, abort = view.downloadAbort = new AbortController();
        status(view, () => tx('Downloading full Raw…'));
        try {
            const response = await apiFetch(rawUrl(view.raw, { download: 1 }), { signal: abort.signal, cache: 'no-store' });
            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                throw new Error(`HTTP ${response.status}${body.reason_code ? `, ${body.reason_code}` : ''}`);
            }
            const blob = await response.blob();
            if (!current(view, turn) || abort.signal.aborted) return;
            const bytes = await blob.arrayBuffer();
            const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(n => n.toString(16).padStart(2, '0')).join('');
            if (!current(view, turn) || abort.signal.aborted) return;
            if (blob.size !== view.total || hash !== view.payloadHash) throw new Error('Raw source changed; download was not substituted');
            const result = await downloadBlobViaHostBridge(blob, 'log-row.json');
            if (current(view, turn)) status(view, () => result.ok ? tx('Full Raw saved.')
                : fmt('Raw download unavailable: {reason}', { reason: result.error || { own: 'save refused' } }));
        } catch (error) {
            if (current(view, turn) && !abort.signal.aborted) {
                const reason = error.message;
                status(view, () => fmt('Raw download unavailable: {reason}', { reason }));
            }
        } finally { if (view.downloadAbort === abort) view.downloadAbort = null; }
    }
    return {
        resayLabels() {
            for (const view of opened) if (shown(view)) resay(view);
        },
        rememberSelection() { for (const view of opened) if (shown(view)) keepSelection(view); },
        bind(fold, source) { bindings.set(fold, source); },
        changed(root) {
            for (const view of opened) {
                if (!root.contains(view.fold)) continue;
                const next = view.source();
                if (next === view.event || (view.raw?.ref && next?._raw?.ref === view.raw.ref && sameSource(next._raw.source, view.raw.source))
                    || (!view.raw && view.event?.cancel_record_id && next?.cancel_record_id === view.event.cancel_record_id)) continue;
                release(view); view.invalid = true;
                view.first.disabled = view.nextButton.disabled = true; view.retry.hidden = view.download.hidden = true;
                status(view, () => tx('This entry changed. Close and reopen its record to read its current source.'));
            }
        },
        remove(root) { for (const view of opened) if (root.contains(view.fold)) { opened.delete(view); release(view); view.disposeFade?.(); view.disposeFade = null; } },
        exposure() {
            for (const view of opened) {
                if (shown(view)) {
                    resay(view);
                    if (!view.invalid && view.owed) void read(view, view.offset);
                } else if (!view.invalid) { view.owed ||= view.loading || !view.raw; release(view); }
            }
        },
        // The record follows its fold: opened, its first page is read; closed, the page is let go.
        toggled(fold) {
            const source = bindings.get(fold);
            if (!source) return false;
            const existing = [...opened].find(view => view.fold === fold);
            if (!fold.open) { if (existing) close(existing); return true; }
            if (existing) return true;
            const event = source();
            const view = { source, fold, event, raw: event?._raw, turn: 0,
                pre: fold.querySelector('.log-raw'), tools: fold.querySelector('.log-raw-tools'), status: fold.querySelector('.log-raw-status'),
                first: fold.querySelector('[data-raw-action="first"]'), nextButton: fold.querySelector('[data-raw-action="next"]'),
                retry: fold.querySelector('[data-raw-action="retry"]'), download: fold.querySelector('.log-raw-download') };
            resay(view);
            opened.add(view); view.pre.hidden = view.tools.hidden = false;
            view.disposeFade = bindScrollFade(view.pre, { region: tr('logs.raw_record', 'Raw log record') });
            void read(view);
            return true;
        },
        click(target, event) {
            const link = target?.closest?.('.log-raw-download');
            if (link && shellBridgeApi(window)) {
                const view = [...opened].find(item => item.download === link);
                if (view?.raw) {
                    event?.preventDefault();
                    if (!view.invalid && !view.downloadAbort) void download(view);
                    return true;
                }
            }
            const action = target?.closest?.('[data-raw-action]');
            if (!action) return false;
            const view = [...opened].find(item => item.fold.contains(action));
            if (view && !view.invalid && !action.disabled) void read(view, action.dataset.rawAction === 'first' ? 0 : action.dataset.rawAction === 'next' ? view.next : view.offset);
            return true;
        },
    };
}
