import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import {
    classifyShellUrl,
    copyTextToClipboard,
    copyTextWithToast,
    downloadViaHostBridge,
    downloadBlobViaHostBridge,
    installDesktopShellLinkInterceptor,
    openViaHostBridge,
    openExternalViaHostBridge,
    openListedFile,
    showOpenedFiles,
} from '../modules/ui_helpers.js';
import { applyPayload, pendingMisses, setMissTransport, tx } from '../modules/i18n.js';
import { createLoginCardController } from '../modules/harness_login_cards.js';
import { domDouble } from './dom_double.js';

const BASE = 'http://127.0.0.1:8765/';

// --- classifier -----------------------------------------------------------

test('classifyShellUrl routes loopback file forms to the bridge (path-only url)', () => {
    assert.deepEqual(
        classifyShellUrl('/api/files/download?path=docs/report.pdf', BASE),
        { kind: 'file', url: '/api/files/download?path=docs/report.pdf' },
    );
    assert.deepEqual(
        classifyShellUrl(`${BASE}api/tasks/t-1/artifacts/chat-media-abc.png`, BASE),
        { kind: 'file', url: '/api/tasks/t-1/artifacts/chat-media-abc.png' },
    );
    assert.deepEqual(
        classifyShellUrl('/api/extensions/skill/asset.png', BASE),
        { kind: 'file', url: '/api/extensions/skill/asset.png' },
    );
    // A reviewer's report is a file of the task like any other, its selectors kept; the list of reviews is none, and
    // the same path at another address is another site.
    const report = '/api/tasks/t-1/reviews/record-1/sol?role=response&part=change&sha256=ab&domain=ledger';
    assert.deepEqual(classifyShellUrl(report, BASE), { kind: 'file', url: report });
    for (const other of ['/api/tasks/t-1/reviews', '/api/tasks/t-1/reviews/', '/api/tasks/t-1', `https://example.com${report}`])
        assert.equal(classifyShellUrl(other, BASE).kind, 'external', other);
});

test('classifyShellUrl routes any other http(s) target to the external opener', () => {
    assert.deepEqual(
        classifyShellUrl('https://example.com/page', BASE),
        { kind: 'external', url: 'https://example.com/page' },
    );
    // Same-origin non-file pages have no tab inside the shell either.
    assert.deepEqual(
        classifyShellUrl('/dashboard', BASE),
        { kind: 'external', url: `${BASE}dashboard` },
    );
    // Different port on the loopback host is NOT the file bridge.
    assert.equal(classifyShellUrl('http://127.0.0.1:9999/api/files/download?path=a', BASE).kind, 'external');
    // mailto: is a real chat-link surface and belongs to the OS default handler.
    assert.deepEqual(
        classifyShellUrl('mailto:owner@example.com', BASE),
        { kind: 'external', url: 'mailto:owner@example.com' },
    );
});

test('classifyShellUrl routes data:/blob: payloads to byte saving', () => {
    assert.equal(classifyShellUrl('data:image/png;base64,AAAA', BASE).kind, 'bytes');
    assert.equal(classifyShellUrl(`blob:${BASE}0-1-2`, BASE).kind, 'bytes');
});

test('classifyShellUrl leaves everything else to the default handler', () => {
    assert.equal(classifyShellUrl('', BASE).kind, 'default');
    assert.equal(classifyShellUrl('javascript:void(0)', BASE).kind, 'default');
    assert.equal(classifyShellUrl('#anchor', '').kind, 'default');
});

// --- harness --------------------------------------------------------------

function makeAnchor(attrs) {
    return {
        getAttribute: (name) => (Object.hasOwn(attrs, name) ? attrs[name] : null),
        hasAttribute: (name) => Object.hasOwn(attrs, name),
    };
}

function makeEvent(anchor) {
    return {
        defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        target: { closest: (selector) => (selector === 'a[href]' ? anchor : null) },
    };
}

function makeHarness({ api, pywebview = true, parent = null, openFileImpl = null, downloadFileImpl = null } = {}) {
    const calls = { open: [], copied: [], toasts: [], openFile: [], downloadFile: [] };
    const docListeners = {};
    const winListeners = {};
    const doc = {
        addEventListener(type, fn) { (docListeners[type] ||= []).push(fn); },
        createElement: () => ({ setAttribute() {}, select() {}, remove() {}, value: '' }),
        body: { appendChild() {} },
        execCommand: () => true,
    };
    const win = {
        location: { href: BASE },
        navigator: { clipboard: { writeText: async (text) => { calls.copied.push(text); } } },
        addEventListener(type, fn) { (winListeners[type] ||= []).push(fn); },
        open(...args) { calls.open.push(args); return 'native-window'; },
    };
    if (pywebview) win.pywebview = { api: api || {} };
    // A top-level window is its own parent; a framed document gets a fake one.
    win.parent = parent || win;
    installDesktopShellLinkInterceptor({
        win,
        doc,
        toast: (message, tone) => calls.toasts.push({ message, tone }),
        openFile: openFileImpl || (async (url, name) => { calls.openFile.push([url, name]); }),
        downloadFile: downloadFileImpl || (async (url, name) => { calls.downloadFile.push([url, name]); }),
    });
    const click = async (anchor) => {
        const event = makeEvent(anchor);
        for (const fn of docListeners.click || []) fn(event);
        await new Promise((resolve) => setTimeout(resolve, 0));
        return event;
    };
    return { win, doc, calls, docListeners, winListeners, click };
}

const FILE_API = { open_file_with_default_app: async () => ({ ok: true }), download_file_to_downloads: async () => ({ ok: true }) };

// --- install gating -------------------------------------------------------

test('browser mode installs nothing: no click listener, native window.open kept', () => {
    const hx = makeHarness({ pywebview: false });
    assert.equal(hx.docListeners.click, undefined, 'no delegated click listener');
    assert.equal(hx.win.open('https://example.com', '_blank'), 'native-window');
    assert.equal(hx.calls.open.length, 1, 'window.open is the untouched native one');
    assert.equal((hx.winListeners.pywebviewready || []).length, 1, 'armed only for a late bridge');
});

test('a late pywebviewready announcement installs the interceptor', async () => {
    const hx = makeHarness({ pywebview: false });
    const external = [];
    hx.win.pywebview = { api: { open_external_url: async (url) => { external.push(url); return { ok: true }; } } };
    for (const fn of hx.winListeners.pywebviewready) fn();
    assert.equal(hx.docListeners.click.length, 1, 'delegated listener installed on the ready event');
    const event = await hx.click(makeAnchor({ href: 'https://example.com/x', target: '_blank' }));
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual(external, ['https://example.com/x']);
});

// --- framed wizard document (two-document pattern) ------------------------

test('a framed document resolves the bridge from the PARENT window: sign-in link routes external', async () => {
    const external = [];
    const parent = {
        pywebview: { api: { open_external_url: async (url) => { external.push(url); return { ok: true }; } } },
        addEventListener() {},
    };
    const hx = makeHarness({ pywebview: false, parent });
    assert.equal(hx.docListeners.click.length, 1, 'parent bridge present at load: installed immediately');
    // The Agents step's primary action is exactly this anchor shape.
    const event = await hx.click(makeAnchor({ href: 'https://vendor.example/oauth/device', target: '_blank', rel: 'noopener' }));
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual(external, ['https://vendor.example/oauth/device']);
});

test('a late pywebviewready on the PARENT window installs the framed interceptor', async () => {
    const parentListeners = {};
    const parent = { addEventListener(type, fn) { (parentListeners[type] ||= []).push(fn); } };
    const hx = makeHarness({ pywebview: false, parent });
    assert.equal(hx.docListeners.click, undefined, 'nothing installed before the bridge exists');
    assert.equal(parentListeners.pywebviewready.length, 1, 'armed on the top-level window too');
    const external = [];
    parent.pywebview = { api: { open_external_url: async (url) => { external.push(url); return { ok: true }; } } };
    for (const fn of parentListeners.pywebviewready) fn();
    assert.equal(hx.docListeners.click.length, 1);
    const event = await hx.click(makeAnchor({ href: 'https://vendor.example/signin', target: '_blank' }));
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual(external, ['https://vendor.example/signin']);
});

test('the onboarding wizard document installs the shell interceptor (source pin)', () => {
    const source = readFileSync(new URL('../modules/onboarding_wizard.js', import.meta.url), 'utf8');
    assert.match(source, /installDesktopShellLinkInterceptor\(\);/,
        'the wizard is a separate document and must install its own interceptor');
    assert.match(source, /import \{ installAltMenuSuppression, installDesktopShellLinkInterceptor \} from '\.\/ui_helpers\.js';/);
});

// --- click routing --------------------------------------------------------

test('external link rides open_external_url; a settled bridge failure degrades to copy-link', async () => {
    const external = [];
    let hx = makeHarness({ api: { open_external_url: async (url) => { external.push(url); return { ok: true }; } } });
    const event = await hx.click(makeAnchor({ href: 'https://example.com/docs', target: '_blank' }));
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual(external, ['https://example.com/docs']);
    assert.deepEqual(hx.calls.toasts, [], 'success is silent — the browser opening IS the feedback');

    // {ok:false} = the host PROVED no browser could be launched: same honest
    // hand-the-owner-the-link degradation as a launcher without the method.
    hx = makeHarness({ api: { open_external_url: async () => ({ ok: false, error: 'no handler found' }) } });
    await hx.click(makeAnchor({ href: 'https://example.com/x', target: '_blank' }));
    assert.deepEqual(hx.calls.copied, ['https://example.com/x']);
    assert.deepEqual(hx.calls.toasts, [{ message: 'Link copied — open it in your browser.', tone: 'info' }]);
});

test('mailto links route through the external opener like any OS-handled link', async () => {
    const external = [];
    const hx = makeHarness({ api: { open_external_url: async (url) => { external.push(url); return { ok: true }; } } });
    const event = await hx.click(makeAnchor({ href: 'mailto:owner@example.com', target: '_blank' }));
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual(external, ['mailto:owner@example.com']);
});

test('old launcher without open_external_url copies the link with an honest toast', async () => {
    const hx = makeHarness({ api: {} });
    const event = await hx.click(makeAnchor({ href: 'https://example.com/release', target: '_blank' }));
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual(hx.calls.copied, ['https://example.com/release']);
    assert.deepEqual(hx.calls.toasts, [{ message: 'Link copied — open it in your browser.', tone: 'info' }]);
});

test('base64 data: payload rides save_bytes_to_downloads with a mime-derived name', async () => {
    const saved = [];
    const hx = makeHarness({
        api: { save_bytes_to_downloads: async (name, b64) => { saved.push([name, b64]); return { ok: true, path: '/home/o/Downloads/download.png' }; } },
    });
    const event = await hx.click(makeAnchor({ href: 'data:image/png;base64,AAECAw==', download: '' }));
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual(saved, [['download.png', 'AAECAw==']]);
    assert.deepEqual(hx.calls.toasts, [{ message: 'Saved to Downloads: download.png', tone: 'ok' }]);
});

test('a download-named anchor keeps its filename for byte saves', async () => {
    const saved = [];
    const hx = makeHarness({
        api: { save_bytes_to_downloads: async (name, b64) => { saved.push([name, b64]); return { ok: true }; } },
    });
    await hx.click(makeAnchor({ href: 'data:text/plain;base64,aGk=', download: 'notes.txt' }));
    assert.deepEqual(saved, [['notes.txt', 'aGk=']]);
});

test('text/plain data: payload saves with the conventional .txt extension', async () => {
    const saved = [];
    const hx = makeHarness({
        api: { save_bytes_to_downloads: async (name, b64) => { saved.push([name, b64]); return { ok: true } } },
    });
    await hx.click(makeAnchor({ href: 'data:text/plain;base64,aGk=', download: '' }));
    assert.deepEqual(saved, [['download.txt', 'aGk=']]);
});

test('bridge failures toast with the verb of what actually failed', async () => {
    let hx = makeHarness({ api: FILE_API, downloadFileImpl: async () => { throw new Error('guard refused'); } });
    await hx.click(makeAnchor({ href: '/api/files/download?path=a.txt', download: '' }));
    assert.deepEqual(hx.calls.toasts, [{ message: 'Could not download file: guard refused', tone: 'error' }]);

    hx = makeHarness({ api: FILE_API, openFileImpl: async () => { throw new Error('guard refused'); } });
    await hx.click(makeAnchor({ href: '/api/tasks/t-1/artifacts/chat-media-aa.png', target: '_blank' }));
    assert.deepEqual(hx.calls.toasts, [{ message: 'Could not open file: guard refused', tone: 'error' }]);
});

test('a save, a failed open and a failed copy ask for their words, never for the file or the reason', async (t) => {
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'ru', english: false, revision: 1, entries: {} });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    const saves = makeHarness({ api: { save_bytes_to_downloads: async () => ({ ok: true, path: '/home/o/Downloads/Quill 3.png' }) } });
    await saves.click(makeAnchor({ href: 'data:image/png;base64,AAECAw==', download: 'Quill 3.png' }));
    const opens = makeHarness({ api: FILE_API, openFileImpl: async () => { throw new Error('no such file: /Users/quill/7.md'); } });
    await opens.click(makeAnchor({ href: '/api/tasks/t-1/artifacts/7.md', target: '_blank' }));
    const said = [...saves.calls.toasts, ...opens.calls.toasts].map(({ message }) => tx(message));  // the overlay's own question about a toast
    await copyTextWithToast('x', { win: { navigator: {} }, doc: copyPage({ exec: false }), toast: (message) => said.push(tx(message)) });
    assert.deepEqual(said, ['Saved to Downloads: Quill 3.png', 'Could not open file: no such file: /Users/quill/7.md', 'Could not copy: Clipboard access is unavailable']);
    assert.deepEqual(pendingMisses(), ['Saved to Downloads: {name}', 'Could not open file: {reason}', 'Clipboard access is unavailable', 'Could not copy: {reason}']);
});

test('old launcher without save_bytes_to_downloads toasts that saving is unavailable', async () => {
    const hx = makeHarness({ api: {} });
    const event = await hx.click(makeAnchor({ href: 'data:image/png;base64,AAAA', download: '' }));
    assert.equal(event.defaultPrevented, true);
    assert.deepEqual(hx.calls.toasts, [{ message: "Saving isn't available in the app — open in a browser.", tone: 'warn' }]);
});

test('loopback artifact link opens via the host bridge; download attr downloads instead', async () => {
    const hx = makeHarness({ api: FILE_API });
    const openEvent = await hx.click(makeAnchor({ href: '/api/tasks/t-9/artifacts/chat-media-ff.png', target: '_blank' }));
    assert.equal(openEvent.defaultPrevented, true);
    assert.deepEqual(hx.calls.openFile, [['/api/tasks/t-9/artifacts/chat-media-ff.png', 'chat-media-ff.png']]);

    await hx.click(makeAnchor({ href: '/api/files/download?path=logs/run.txt', download: '' }));
    assert.deepEqual(hx.calls.downloadFile, [['/api/files/download?path=logs/run.txt', 'run.txt']]);
});

test('a file the desktop app saved is said by the name it took; a refusal that handed over the link says nothing more', async () => {
    for (const [answer, said] of [[{ ok: true, native: true, path: '/home/o/Downloads/review-1.txt' }, ['Saved to Downloads: review-1.txt']],
        [{ ok: false, native: false, degraded: 'copy-link' }, []]]) {
        const hx = makeHarness({ api: FILE_API, downloadFileImpl: async () => answer });
        await hx.click(makeAnchor({ href: '/api/tasks/t/reviews/r/seat?sha256=ab', download: 'review.txt' }));
        assert.deepEqual(hx.calls.toasts.map((toast) => toast.message), said);
    }
});

test('without ANY file bridge method the file class degrades to copy-link (no loop, no silence)', async () => {
    const hx = makeHarness({ api: {} });
    const event = await hx.click(makeAnchor({ href: '/api/files/download?path=a.txt', target: '_blank' }));
    assert.equal(event.defaultPrevented, true, 'the dead native default is never left in place');
    assert.deepEqual(hx.calls.openFile, [], 'helpers skipped: they would fall back into the shim');
    assert.deepEqual(hx.calls.downloadFile, []);
    assert.deepEqual(hx.calls.copied, [`${BASE}api/files/download?path=a.txt`], 'copied as an absolute URL');
    assert.deepEqual(hx.calls.toasts, [{ message: 'Link copied — open it in your browser.', tone: 'info' }]);
});

test('ordinary same-tab anchors and non-anchor clicks stay untouched', async () => {
    const hx = makeHarness({ api: { open_external_url: async () => ({ ok: true }) } });
    const plain = await hx.click(makeAnchor({ href: 'https://example.com/inline' }));
    assert.equal(plain.defaultPrevented, false, 'no target=_blank and no download attribute');
    const event = makeEvent(null);
    for (const fn of hx.docListeners.click) fn(event);
    assert.equal(event.defaultPrevented, false);
});

// --- window.open shim -----------------------------------------------------

test('window.open shim routes external URLs over the bridge and returns null', async () => {
    const external = [];
    const hx = makeHarness({ api: { open_external_url: async (url) => { external.push(url); return { ok: true }; } } });
    const result = hx.win.open('https://example.com/photo', '_blank', 'noopener');
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(result, null);
    assert.deepEqual(external, ['https://example.com/photo']);
    assert.deepEqual(hx.calls.open, [], 'native open was not reached');
});

test('window.open shim opens durable media via the file bridge and passes the rest through', async () => {
    const hx = makeHarness({ api: FILE_API });
    assert.equal(hx.win.open('/api/tasks/t-1/artifacts/chat-media-aa.png', '_blank', 'noopener'), null);
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual(hx.calls.openFile, [['/api/tasks/t-1/artifacts/chat-media-aa.png', 'chat-media-aa.png']]);
    // Unclassifiable targets keep the native behavior.
    assert.equal(hx.win.open('javascript:void(0)'), 'native-window');
    assert.equal(hx.calls.open.length, 1);
});

test('window.open shim degrades file URLs to copy-link on an ancient launcher', async () => {
    const hx = makeHarness({ api: {} });
    assert.equal(hx.win.open('/api/files/download?path=a.txt', '_blank'), null);
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual(hx.calls.open, [], 'the dead native open is not reached');
    assert.deepEqual(hx.calls.openFile, []);
    assert.deepEqual(hx.calls.copied, [`${BASE}api/files/download?path=a.txt`]);
    assert.deepEqual(hx.calls.toasts, [{ message: 'Link copied — open it in your browser.', tone: 'info' }]);
});

test('inside the framed wizard the file helpers reach the PARENT bridge (no window.open loop)', async () => {
    const prior = globalThis.window;
    try {
        const opened = [];
        const downloads = [];
        const win = {
            open: () => { throw new Error('window.open must never be reached with a live parent bridge'); },
            parent: {
                pywebview: { api: {
                    show_file: async () => ({ ok: true }),
                    open_file_with_default_app: async (url, name) => { opened.push([url, name]); return { ok: true }; },
                    download_file_to_downloads: async (url, name, ext) => { downloads.push([url, name, ext]); return { ok: true }; },
                } },
            },
        };
        globalThis.window = win;
        const openResult = await openViaHostBridge('/api/tasks/t/artifacts/chat-media-aa.png', 'a.png', { toast() {} });
        assert.deepEqual(openResult, { ok: true, native: true });
        assert.deepEqual(opened, [['/api/tasks/t/artifacts/chat-media-aa.png', 'a.png']]);
        const downloadResult = await downloadViaHostBridge('/api/files/download?path=x.txt', 'x.txt');
        assert.deepEqual(downloadResult, { ok: true, native: true });
        assert.deepEqual(downloads, [['/api/files/download?path=x.txt', 'x.txt', false]]);
    } finally {
        globalThis.window = prior;
    }
});

test('the parent pywebviewready listener is released when the framed document unloads', () => {
    const parentListeners = [];
    const parent = { addEventListener(type, fn, options) { parentListeners.push({ type, fn, options }); } };
    const hx = makeHarness({ pywebview: false, parent });
    const armed = parentListeners.find((entry) => entry.type === 'pywebviewready');
    assert.ok(armed, 'parent window armed for the bridge announcement');
    assert.ok(armed.options?.signal, 'parent listener carries an abort signal (disposer rule)');
    const pagehide = (hx.winListeners.pagehide || [])[0];
    assert.ok(pagehide, 'the framed document arms its own unload disposer');
    pagehide();
    assert.equal(armed.options.signal.aborted, true, 'unloading the frame releases the parent listener');
});

// --- where an opened document's changes live ------------------------------

test('Open is silent, an edited copy is said and leads to its folder; a shell that clears its copies saves to Downloads', async () => {
    const prior = globalThis.window;
    const calls = [], said = [];
    const toast = (message, tone, options = {}) => { said.push([message, tone, options.action ?? null, options.ttl, options.replace, options.translate]); return `notice ${message}`; };
    const bridge = (method, answer) => async (...args) => { calls.push([method, ...args]); return answer; };
    const gate = '/api/files/download?path=r.docx', own = '/api/tasks/t/artifacts/r.docx', name = 'r {name}.docx';
    const kept = '/data/opened_files/r-0123456789ab/r.docx';
    const open = (api) => {
        globalThis.window = { pywebview: { api } };
        return openViaHostBridge(gate, name, { browserUrl: own, toast });
    };
    const older = { open_file_with_default_app: bridge('open', { ok: true, path: '/tmp/ouroboros-open-x/r.docx' }),
        download_file_to_downloads: bridge('download', { ok: true, path: 'C:\\Users\\o\\Downloads\\r-1.docx' }) };
    const keeping = (edited, shown = { ok: true }) => ({ ...older, open_file_with_default_app: bridge('open', { ok: true, path: kept, edited }),
        show_file: bridge('show', shown) });
    try {
        // Asked at the document's own address: the other follows the Files folder and may lead nowhere by now.
        assert.deepEqual(await open(keeping(false)), { ok: true, path: kept, edited: false, native: true });
        assert.deepEqual([calls.splice(0), said], [[['open', own, name]], []], 'the document in its program is the answer');

        await open(keeping(true));
        const [message, tone, action, ttl, , translate] = said.pop();
        const words = `Opened your edited copy of ${name}. Download gives the original.`;
        assert.deepEqual([message, tone, action.label, ttl], [words, 'info', 'Show file', 0], 'it waits: another program is in front now');
        assert.equal(translate, false, 'the name in it is never read as interface text');
        await action.run();
        assert.deepEqual([calls.splice(0), said], [[['open', own, name], ['show', kept]], []]);
        await open(keeping(true, { ok: false, error: 'gone' }));
        const [, , again, , replaced] = said.pop();
        assert.equal(replaced, `notice ${words}`, 'one such notice at a time');
        await again.run();
        assert.deepEqual(said.pop().slice(0, 2), ['gone', 'error'], 'a folder that could not be shown is said');
        // The document itself is untouched, what the person made of it stands beside it: named, with the same way there.
        await open({ ...keeping(false), open_file_with_default_app: bridge('open', { ok: true, path: kept, edited: false, beside: 'r.pages' }) });
        const [other, , there] = said.pop();
        assert.deepEqual([other, there.label], [`Opened ${name}. You also saved r.pages beside it.`, 'Show file']);
        calls.length = 0;

        // An older launcher answers Open too, and erases that copy with its changes at its next start: never asked for it.
        assert.equal((await open(older)).native, true);
        assert.deepEqual(calls.splice(0), [['download', gate, name, true]]);
        assert.deepEqual(said.pop().slice(0, 4), ['Saved to Downloads: r-1.docx', 'ok', null, 0], 'by the name the file took, and it waits as well');
    } finally {
        globalThis.window = prior;
    }
});

test('the notice of earlier changes starts its time when the person is back at the window, and waits under the pointer', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const prior = globalThis.window;
    try {
        // An app older than the page has only one thing to say, where it saved the document: that waits as well.
        for (const api of [{ show_file() {}, open_file_with_default_app: async () => ({ ok: true, edited: true, path: '/data/opened_files/r/r.docx' }) },
            { open_file_with_default_app() {}, download_file_to_downloads: async () => ({ ok: true, path: '/me/Downloads/r.docx' }) }]) {
            const heard = [];
            let over = true, held = true, closed = 0;
            const notice = { isConnected: true, matches: () => over, parentElement: { hasAttribute: (name) => name === 'data-held' && held }, querySelector: () => ({ click() { closed += 1; notice.isConnected = false; } }) };
            globalThis.window = { addEventListener: (...args) => heard.push(args), pywebview: { api } };
            await openViaHostBridge('/api/tasks/t/artifacts/r.docx', 'r.docx', { toast: () => notice });
            t.mock.timers.tick(600000);
            assert.deepEqual([closed, heard.map(([type, , options]) => [type, options])], [0, [['focus', { once: true }]]], 'the other program is in front');
            heard[0][1]();
            t.mock.timers.tick(6000);
            assert.equal(closed, 0, 'the pointer is on it');
            over = false;
            t.mock.timers.tick(6000);
            assert.equal(closed, 0, 'a dialog covers it');
            held = false;
            t.mock.timers.tick(6000);
            assert.equal(closed, 1);
        }
    } finally {
        globalThis.window = prior;
    }
});

test('a folder the app could not show is said in the app\'s own words, as they came; the page\'s own sentence translates', async () => {
    const prior = globalThis.window, said = [];
    try {
        for (const answer of [{ ok: false, error: 'No such file: /Users/quill/opened' }, null]) {
            globalThis.window = { pywebview: { api: { show_file: async () => answer } } };
            await showOpenedFiles('', (...args) => said.push(args));
        }
        assert.deepEqual(said, [['No such file: /Users/quill/opened', 'error', { translate: false }],
            ['The folder could not be opened.', 'error', { translate: true }]]);
    } finally {
        globalThis.window = prior;
    }
});

test('Open externally opens the listed file itself where the shell can; elsewhere the caller keeps its own way', async () => {
    const prior = globalThis.window, asked = [];
    try {
        globalThis.window = { pywebview: { api: { open_listed_file: async (path) => { asked.push(path); return { ok: path !== 'gone' , error: 'Not a file: gone' }; } } } };
        assert.equal(await openListedFile('Reports/a b.csv'), true);
        await assert.rejects(openListedFile('gone'), /Not a file: gone/);
        assert.deepEqual(asked, ['Reports/a b.csv', 'gone']);
        for (const older of [{}, { pywebview: { api: { download_file_to_downloads() {} } } }]) {
            globalThis.window = older;
            assert.equal(await openListedFile('a'), false);
        }
    } finally {
        globalThis.window = prior;
    }
});

// --- bridge refusal degrades to copy-link ---------------------------------

// Observe notices mounted in the document, not assignments to textContent.
function toastDocument() {
    const { doc } = domDouble();
    return { doc, get toasts() { return doc.querySelectorAll('.toast').map((toast) => toast.textContent); } };
}

function bridgeRefusalWindow(api, copied) {
    return {
        location: { href: BASE },
        navigator: { clipboard: { writeText: async (text) => { copied.push(text); } } },
        pywebview: { api },
    };
}

test('an open an older shell refuses degrades to the copy-link handoff; one that knows every address failed, and says so', async () => {
    const prior = { window: globalThis.window, document: globalThis.document };
    const copied = [];
    try {
        const host = toastDocument();
        globalThis.document = host.doc;
        const failed = async () => ({ ok: false, error: 'the transfer stopped before the end, and nothing was saved' });
        globalThis.window = bridgeRefusalWindow({ show_file() {}, open_file_with_default_app: failed, download_file_to_downloads: failed }, copied);
        for (const ask of [openViaHostBridge, downloadViaHostBridge]) await assert.rejects(ask('/api/tasks/t/artifacts/a.png', 'a.png'), /nothing was saved/);
        assert.deepEqual(copied, []);
        // So it is asked at the document's own address: the other follows the Files folder and may lead nowhere by now.
        const asked = [], answers = async (url) => { asked.push(url); return { ok: true }; };
        globalThis.window = bridgeRefusalWindow({ show_file() {}, open_file_with_default_app: answers, download_file_to_downloads: answers }, copied);
        for (const ask of [openViaHostBridge, downloadViaHostBridge]) await ask('/api/files/download?path=a.png', 'a.png', { browserUrl: '/api/tasks/t/artifacts/a.png' });
        assert.deepEqual(asked, ['/api/tasks/t/artifacts/a.png', '/api/tasks/t/artifacts/a.png']);
        globalThis.window = bridgeRefusalWindow({ download_file_to_downloads: async () => ({ ok: false, error: 'unsupported path' }) }, copied);
        const result = await openViaHostBridge('/api/tasks/t/artifacts/chat-media-aa.png', 'a.png');
        assert.deepEqual(result, { ok: false, native: false, degraded: 'copy-link' });
        assert.deepEqual(copied, [`${BASE}api/tasks/t/artifacts/chat-media-aa.png`]);
        assert.deepEqual(host.toasts, ['Link copied — open it in your browser.']);
    } finally {
        globalThis.window = prior.window;
        globalThis.document = prior.document;
    }
});

test('a refused download degrades the same way', async () => {
    const prior = { window: globalThis.window, document: globalThis.document };
    const copied = [];
    try {
        globalThis.window = bridgeRefusalWindow({
            download_file_to_downloads: async () => ({ ok: false, error: 'path not allowed' }),
        }, copied);
        const host = toastDocument();
        globalThis.document = host.doc;
        const result = await downloadViaHostBridge('/api/files/download?path=x.txt', 'x.txt');
        assert.deepEqual(result, { ok: false, native: false, degraded: 'copy-link' });
        assert.deepEqual(copied, [`${BASE}api/files/download?path=x.txt`]);
        assert.deepEqual(host.toasts, ['Link copied — open it in your browser.']);
    } finally {
        globalThis.window = prior.window;
        globalThis.document = prior.document;
    }
});

test('a refusal the owner cannot even copy still surfaces as an error to the caller', async () => {
    const prior = { window: globalThis.window, document: globalThis.document };
    try {
        globalThis.window = {
            location: { href: BASE },
            navigator: {},
            pywebview: { api: { download_file_to_downloads: async () => ({ ok: false, error: 'gate refused' }) } },
        };
        globalThis.document = {
            createElement: () => ({ setAttribute() {}, select() {}, remove() {} }),
            body: { appendChild() {} },
        };
        await assert.rejects(
            () => openViaHostBridge('/api/tasks/t/artifacts/chat-media-aa.png', 'a.png'),
            /gate refused/,
        );
    } finally {
        globalThis.window = prior.window;
        globalThis.document = prior.document;
    }
});

// --- shared copy contract --------------------------------------------------

test('copyTextWithToast falls back to the textarea path and always reports', async () => {
    const toasts = [];
    const toast = (message, tone) => toasts.push({ message, tone });
    const selected = [];
    const doc = {
        createElement: () => ({
            value: '',
            setAttribute() {},
            select() { selected.push(this.value); },
            remove() {},
        }),
        body: { appendChild() {} },
        execCommand: () => true,
    };

    // No async clipboard at all (non-secure origin / desktop shell).
    const win = { navigator: {} };
    assert.equal(await copyTextWithToast('device-code-42', { win, doc, toast, okMessage: 'Code copied.' }), true);
    assert.deepEqual(selected, ['device-code-42']);
    assert.deepEqual(toasts, [{ message: 'Code copied.', tone: 'ok' }]);

    // Nothing copyable at all is reported, never a silent no-op.
    toasts.length = 0;
    assert.equal(await copyTextWithToast('', { win, doc, toast }), false);
    assert.deepEqual(toasts, [{ message: 'Nothing to copy.', tone: 'warn' }]);

    // A genuinely failing copy is an honest error, not a fake success.
    toasts.length = 0;
    assert.equal(
        await copyTextWithToast('x', { win, doc: { ...doc, execCommand: () => false }, toast }),
        false,
    );
    assert.equal(toasts[0].tone, 'error');
});

// A page double for the selection path. The throwaway field records how it was placed, focused and selected;
// `execCommand` sees what the engine would copy (the focused field's selection) and answers as told.
function copyPage({ exec = true, modals = [], active = null } = {}) {
    const doc = {
        activeElement: active,
        areas: [],
        seen: [],
        execCalls: 0,
        body: { appended: [], appendChild(node) { this.appended.push(node); } },
        querySelectorAll: (selector) => (selector === 'dialog[open]' ? modals : []),
        createElement() {
            const area = {
                value: '', attrs: {}, owner: null, removed: false, range: null,
                setAttribute(name, value) { this.attrs[name] = value; },
                focus() { doc.activeElement = this; },
                select() { this.range = [0, this.value.length]; },
                setSelectionRange(start, end) { this.range = [start, end]; },
                remove() { this.removed = true; if (doc.activeElement === this) doc.activeElement = doc.body; },
            };
            doc.areas.push(area);
            return area;
        },
        execCommand(command) {
            doc.execCalls += 1;
            const node = doc.activeElement;
            doc.seen.push({ command, tag: node === doc.areas.at(-1) ? 'area' : 'other',
                text: node?.value?.slice(...node.range) ?? '' });
            if (typeof exec === 'function') return exec();
            return exec;
        },
    };
    return doc;
}
// A dialog: `modal` decides what `:modal` answers; `holds` are the nodes inside it besides the fields it receives.
function dialogOf({ modal = true, holds = [] } = {}) {
    const dialog = {
        fields: [], holds,
        matches: (selector) => modal && selector === ':modal',
        contains(node) { return Boolean(node) && (this.holds.includes(node) || this.fields.includes(node)); },
        appendChild(node) { this.fields.push(node); node.owner = 'dialog'; },
    };
    return dialog;
}
function fieldOf(doc, [start, end, direction] = [0, 8, 'forward']) {
    return {
        selectionStart: start, selectionEnd: end, selectionDirection: direction, isConnected: true, restored: [],
        focus() { doc.activeElement = this; },
        setSelectionRange(...args) { this.restored.push(args); },
    };
}
const PAYLOAD = 'neutral copy payload';

test('the shared copy succeeds only after the async write settled or the engine accepted the selection', async () => {
    // A write still in flight is no copy yet; once it settles the selection path is never touched.
    let release;
    const doc = copyPage();
    const win = { navigator: { clipboard: { writeText: () => new Promise((resolve) => { release = resolve; }) } } };
    let settled = false;
    const copying = copyTextToClipboard(PAYLOAD, { win, doc }).then(() => { settled = true; });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(settled, false, 'a pending write is not reported as a copy');
    release();
    await copying;
    assert.deepEqual([doc.areas.length, doc.execCalls], [0, 0], 'a settled async write leaves the page alone');

    // Refused or missing: the engine's answer decides, and only `true` is a copy.
    const refusing = { navigator: { clipboard: { writeText: async () => { throw new Error('Synthetic denial'); } } } };
    const missing = { navigator: {} };
    const throwingSync = { navigator: { clipboard: { writeText: () => { throw new Error('Synthetic denial'); } } } };
    for (const [label, engineWin] of [['refused', refusing], ['missing', missing], ['throws at once', throwingSync]]) {
        const accepted = copyPage({ exec: true });
        await copyTextToClipboard(PAYLOAD, { win: engineWin, doc: accepted });
        assert.deepEqual(accepted.seen, [{ command: 'copy', tag: 'area', text: PAYLOAD }], `${label}: the payload was what got selected`);
        assert.equal(accepted.areas[0].removed, true, `${label}: the field is gone`);
        for (const exec of [false, () => { throw new Error('blocked'); }, undefined]) {
            const refused = copyPage({ exec });
            if (exec === undefined) refused.execCommand = undefined;
            await assert.rejects(() => copyTextToClipboard(PAYLOAD, { win: engineWin, doc: refused }), /Clipboard access is unavailable/,
                `${label}: a false, throwing or absent execCommand is a failure`);
            assert.equal(refused.areas[0].removed, true, `${label}: a failed copy still removes its field`);
        }
    }

    // The public wrapper keeps its words: success only after the write, the error as the shared host reports it.
    const toasts = [];
    const toast = (message, tone) => toasts.push([message, tone]);
    assert.equal(await copyTextWithToast(PAYLOAD, { win: refusing, doc: copyPage({ exec: false }), toast, okMessage: 'Copied now.' }), false);
    assert.equal(await copyTextWithToast(PAYLOAD, { win: refusing, doc: copyPage({ exec: true }), toast, okMessage: 'Copied now.' }), true);
    assert.deepEqual(toasts, [['Could not copy: Clipboard access is unavailable', 'error'], ['Copied now.', 'ok']]);
});

test('inside an open modal dialog the field joins the dialog, and focus and selection are given back', async () => {
    const doc = copyPage();
    const field = fieldOf(doc);  // the dialog's own text field, focused with "original" selected
    const dialog = dialogOf({ holds: [field] });
    doc.querySelectorAll = (selector) => (selector === 'dialog[open]' ? [dialog] : []);
    doc.activeElement = field;
    const win = { navigator: {} };
    await copyTextToClipboard(PAYLOAD, { win, doc });
    assert.equal(doc.areas[0].owner, 'dialog', 'a body field would be inert under the modal');
    assert.deepEqual(doc.body.appended, [], 'nothing was appended to the inert page');
    assert.deepEqual(doc.seen, [{ command: 'copy', tag: 'area', text: PAYLOAD }],
        'the payload, not the dialog field\'s own selection, was what the engine copied');
    assert.equal(doc.areas[0].attrs.readonly, '');
    assert.equal(doc.areas[0].removed, true);
    assert.equal(doc.activeElement, field, 'focus went back to the field');
    assert.deepEqual(field.restored, [[0, 8, 'forward']], 'and so did its selection');
});

test('the owner of the field is the topmost modal; a plain dialog and a missing anchor fall back to the page', async () => {
    const win = { navigator: {} };
    const copyWith = async ({ dialogs, active = null, anchor = null }) => {
        const doc = copyPage({ active });
        doc.querySelectorAll = (selector) => (selector === 'dialog[open]' ? dialogs : []);
        await copyTextToClipboard(PAYLOAD, { win, doc, anchor });
        return doc;
    };
    // Focus lives only in the topmost modal, so it names the owner among two.
    const upperField = {};
    let lower = dialogOf();
    let upper = dialogOf({ holds: [upperField] });
    let doc = await copyWith({ dialogs: [lower, upper], active: upperField });
    assert.deepEqual([lower.fields.length, upper.fields.length, doc.body.appended.length], [0, 1, 0]);
    // A click that moved no focus (a WebKit button) is named by its anchor...
    const lowerButton = {};
    lower = dialogOf({ holds: [lowerButton] });
    upper = dialogOf();
    await copyWith({ dialogs: [lower, upper], anchor: lowerButton });
    assert.deepEqual([lower.fields.length, upper.fields.length], [1, 0]);
    // ...and with neither, the last modal in the document is the guess.
    lower = dialogOf();
    upper = dialogOf();
    await copyWith({ dialogs: [lower, upper] });
    assert.deepEqual([lower.fields.length, upper.fields.length], [0, 1]);
    // A dialog that is not modal leaves the rest of the page live: the field stays on the page.
    lower = dialogOf({ modal: false });
    doc = await copyWith({ dialogs: [lower] });
    assert.deepEqual([lower.fields.length, doc.body.appended.length], [0, 1]);
});

test('the page selection a copy disturbed is restored after focus returns, and a focused control stays focused', async () => {
    const doc = copyPage();
    // A stateful selection that, like WebKit's, is dropped when a control takes focus: the order of the two restores matters.
    const selection = {
        held: [{ cloneRange: () => 'first-range' }, { cloneRange: () => 'second-range' }],
        get rangeCount() { return this.held.length; },
        getRangeAt(index) { return this.held[index]; },
        removeAllRanges() { this.held = []; },
        addRange(range) { this.held.push(range); },
    };
    const button = { isConnected: true, focuses: 0, focus() { this.focuses += 1; doc.activeElement = this; selection.held = []; } };
    doc.activeElement = button;
    await copyTextToClipboard(PAYLOAD, { win: { navigator: {}, getSelection: () => selection }, doc });
    assert.deepEqual(selection.held, ['first-range', 'second-range'], 'the reader\'s selected words are selected again, after the focus');
    assert.equal(doc.activeElement, button);
    assert.equal(button.focuses, 1, 'a keyboard owner stays on the control that asked');
});

test('the agent login card never writes to the clipboard without a fallback', async (t) => {
    const source = readFileSync(new URL('../modules/harness_login_cards.js', import.meta.url), 'utf8');
    // Copying the sign-in link, the device code, and the attach command are
    // STEPS of signing in; a bare optional-chained clipboard write is a control
    // that dies silently on every non-secure origin.
    assert.equal(source.includes('navigator.clipboard'), false);
    // So each of the three controls of a mounted card is pressed on a page with no async clipboard at all:
    // its own fact goes through the shared copy's selection fallback, and the copy is said.
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const presses = new Map();
    const host = {
        innerHTML: '', contains: () => false, querySelectorAll: () => [],
        querySelector(selector) {
            if (!this.innerHTML.includes(selector.slice(1, -1))) return null;
            return { addEventListener: (type, press) => type === 'click' && presses.set(selector, press) };
        },
    };
    const answer = {
        job_id: 'job-1', job: { state: 'waiting_for_input' }, attach_command: 'fixture-attach --job job-1',
        disclosure_native: false,
        deviceCode: { flow: 'chatgpt', verificationUrl: 'https://example.test/login', userCode: 'CODE-42' },
    };
    const card = createLoginCardController({ host, store: null, doc: null,
        fetchImpl: async () => ({ ok: true, status: 200, json: async () => answer }) });
    await card.start('codex', '');
    const prior = { window: globalThis.window, document: globalThis.document };
    const said = toastDocument();
    const copied = [];
    said.doc.execCommand = (command) => {
        const field = said.doc.activeElement;
        copied.push({ command, tag: field.tagName, text: field.selected ? field.value : '' });
        return true;
    };
    try {
        globalThis.window = { navigator: {} };
        globalThis.document = said.doc;
        for (const control of ['[data-copy-signin-link]', '[data-copy-device-code]', '[data-copy-attach]']) {
            assert.ok(presses.has(control), `${control} is mounted and wired`);
            presses.get(control)();
            for (let turn = 0; turn < 20; turn += 1) await Promise.resolve();
        }
    } finally {
        globalThis.window = prior.window;
        globalThis.document = prior.document;
        card.detach();
    }
    assert.deepEqual(copied, ['https://example.test/login', 'CODE-42', 'fixture-attach --job job-1']
        .map((text) => ({ command: 'copy', tag: 'TEXTAREA', text })));
    assert.deepEqual(said.toasts, ['Sign-in link copied.', 'Code copied.', 'Command copied.']);
});

test('without a bridge the download fetches the canonical URL, not the compat form', async () => {
    // downloadViaHostBridge reads the real module globals: give it a bridgeless
    // window, a stub DOM, and a recording fetch.
    const priorWindow = globalThis.window;
    const priorDocument = globalThis.document;
    const priorFetch = globalThis.fetch;
    const priorURL = globalThis.URL;
    const fetched = [];
    globalThis.window = { location: { href: BASE } };
    globalThis.document = {
        createElement: () => ({ click() {}, remove() {}, setAttribute() {} }),
        body: { appendChild() {} },
    };
    globalThis.fetch = async (url) => { fetched.push(String(url)); return { ok: true, blob: async () => ({}) }; };
    globalThis.URL = Object.assign(function URLStub(u) { return new priorURL(u, BASE); }, priorURL, {
        createObjectURL: () => 'blob:stub', revokeObjectURL: () => {},
    });
    try {
        await downloadViaHostBridge('/api/files/download?path=x.png', 'x.png', { browserUrl: '/api/tasks/t/artifacts/chat-media-aa.png' });
        assert.equal(fetched.length, 1);
        assert.ok(fetched[0].includes('/api/tasks/t/artifacts/chat-media-aa.png'), fetched[0]);
    } finally {
        globalThis.window = priorWindow;
        globalThis.document = priorDocument;
        globalThis.fetch = priorFetch;
        globalThis.URL = priorURL;
    }
});

test('file-backed browser download checks HEAD then lets the browser stream the body', async () => {
    const prior = { window: globalThis.window, document: globalThis.document, fetch: globalThis.fetch };
    const calls = [];
    const link = { click() { calls.push(['download', this.href, this.download]); }, remove() {} };
    globalThis.window = { location: { href: BASE } };
    globalThis.document = { createElement: () => link, body: { appendChild() {} } };
    globalThis.fetch = async (url, options) => {
        calls.push(['request', url, options.method]);
        return { ok: true, blob() { throw new Error('file body must not become a JS Blob'); } };
    };
    try {
        await downloadViaHostBridge('/api/files/download?path=old', 'dataset.bin', {
            browserUrl: '/api/tasks/task/artifacts/captured.bin', streaming: true,
        });
        assert.deepEqual(calls, [
            ['request', '/api/tasks/task/artifacts/captured.bin', 'HEAD'],
            ['download', '/api/tasks/task/artifacts/captured.bin', 'dataset.bin'],
        ]);
    } finally {
        Object.assign(globalThis, prior);
    }
});

test('owned Blob and legacy data URL share the native bytes save owner', async () => {
    const saves = [];
    const win = { pywebview: { api: { save_bytes_to_downloads: async (name, data) => {
        saves.push([name, data]);
        return { ok: true, path: '/private/Downloads/actual.txt' };
    } } } };
    const blob = new Blob(['owned bytes'], { type: 'text/plain' });
    const result = await downloadBlobViaHostBridge(blob, 'requested.txt', { win, doc: {} });
    assert.deepEqual(saves, [['requested.txt', 'b3duZWQgYnl0ZXM=']]);
    assert.equal(result.filename, 'actual.txt');
    assert.equal(result.native, true);
    await downloadBlobViaHostBridge('data:text/plain;base64,aGk=', '', { win, doc: {} });
    assert.deepEqual(saves[1], ['download.txt', 'aGk=']);
    win.pywebview.api.save_bytes_to_downloads = async () => ({ ok: false, cancelled: true, error: 'cancelled by owner' });
    assert.equal((await downloadBlobViaHostBridge(blob, 'x', { win, doc: {} })).cancelled, true);
    await assert.rejects(() => downloadBlobViaHostBridge(new Response('network body'), 'x', { win, doc: {} }), /Expected a Blob/);
    await assert.rejects(() => downloadBlobViaHostBridge('https://example.com/data', 'x', { win, doc: {} }), /Expected a Blob/);
});

for (const streaming of [false, true]) {
    test(`direct download from an old desktop bridge reports copy-link (streaming=${streaming})`, async () => {
        const prior = { window: globalThis.window, document: globalThis.document, fetch: globalThis.fetch };
        const copied = [];
        try {
            globalThis.window = bridgeRefusalWindow({}, copied);
            const host = toastDocument();
            globalThis.document = host.doc;
            globalThis.fetch = async () => { throw new Error('old shell must not fall into browser download'); };
            const result = await downloadViaHostBridge('/api/files/download?path=compat', 'data.bin', {
                browserUrl: '/api/tasks/task/artifacts/data.bin', streaming,
            });
            assert.deepEqual(result, { ok: false, native: false, degraded: 'copy-link' });
            assert.deepEqual(copied, [`${BASE}api/tasks/task/artifacts/data.bin`]);
            assert.deepEqual(host.toasts, ['Link copied — open it in your browser.']);
        } finally { Object.assign(globalThis, prior); }
    });
}

test('a shell with neither file method hands an Open to the notice its caller names; a browser opens its own tab', async () => {
    const prior = { window: globalThis.window, document: globalThis.document };
    try {
        const copied = [];
        const opened = [];
        globalThis.document = { createElement: () => ({ setAttribute() {}, select() {}, remove() {} }), body: { appendChild() {} } };
        globalThis.window = { location: { href: BASE }, navigator: { clipboard: { writeText: async (text) => { copied.push(text); } } },
            pywebview: { api: {} }, open: (...args) => { opened.push(args); return null; } };
        const heard = [];
        const result = await openViaHostBridge('/api/tasks/t/artifacts/chat-media-aa.png', 'a.png',
            { browserUrl: '/api/tasks/t/artifacts/chat-media-aa.png', toast: (message, tone) => heard.push({ message, tone }) });
        assert.deepEqual(result, { ok: false, native: false, degraded: 'copy-link' });
        assert.deepEqual(copied, [`${BASE}api/tasks/t/artifacts/chat-media-aa.png`]);
        assert.deepEqual(heard, [{ message: 'Link copied — open it in your browser.', tone: 'info' }], 'said where it was asked');
        assert.deepEqual(opened, [], 'no tab in a shell that has none');
        delete globalThis.window.pywebview;
        assert.deepEqual(await openViaHostBridge('/api/tasks/t/artifacts/chat-media-aa.png', 'a.png', { toast: () => assert.fail('quiet') }),
            { ok: true, native: false });
        assert.deepEqual(opened, [['/api/tasks/t/artifacts/chat-media-aa.png', '_blank', 'noopener']]);
    } finally { Object.assign(globalThis, prior); }
});

test('direct old-shell download propagates an unavailable copy fallback', async () => {
    const prior = { window: globalThis.window, document: globalThis.document, fetch: globalThis.fetch };
    try {
        globalThis.window = { location: { href: BASE }, navigator: {}, pywebview: { api: {} } };
        globalThis.document = { createElement: () => ({ setAttribute() {}, select() {}, remove() {} }), body: { appendChild() {} } };
        globalThis.fetch = async () => { throw new Error('must not fetch'); };
        await assert.rejects(() => downloadViaHostBridge('/api/tasks/task/artifacts/data.bin', 'data.bin', { streaming: true }), /Desktop file download is unavailable/);
    } finally { Object.assign(globalThis, prior); }
});


test('external host handoff preserves browser activation and accepts noopener null', async () => {
    const calls = [];
    const win = { open(...args) { calls.push(args); return null; } };
    const result = openExternalViaHostBridge('https://example.com', { win, doc: {} });
    assert.deepEqual(calls, [['https://example.com/', '_blank', 'noopener']], 'physical handoff occurs before yielding');
    assert.equal((await result).ok, true);
    for (const url of ['javascript:alert(1)', 'file:///tmp/x', '/relative', 'blob:https://example.com/x']) {
        await assert.rejects(openExternalViaHostBridge(url, { win, doc: {} }), /Unsupported/);
    }
    assert.equal(calls.length, 1);
});

test('Telegram host uses the ready SDK and never queues an unavailable click', async () => {
    const calls = [];
    const win = { open(...args) { calls.push(['browser', ...args]); } };
    const doc = { documentElement: { dataset: { ouroborosHost: 'telegram' } } };
    await assert.rejects(openExternalViaHostBridge('https://example.com', { win, doc }), /not ready/);
    win.Telegram = { WebApp: { openLink(url) { calls.push(['telegram', url]); } } };
    assert.deepEqual(calls, [], 'SDK arrival does not replay a prior click');
    const result = openExternalViaHostBridge('https://example.com', { win, doc });
    assert.deepEqual(calls, [['telegram', 'https://example.com/']]);
    assert.equal((await result).host, 'telegram');
    await openExternalViaHostBridge('mailto:owner@example.com', { win, doc });
    assert.deepEqual(calls.at(-1), ['browser', 'mailto:owner@example.com', '_blank', 'noopener']);
});

test('the same-origin onboarding frame uses its parent Telegram opener', async () => {
    const calls = [];
    const parent = { document: { documentElement: { dataset: { ouroborosHost: 'telegram' } } } };
    const win = { parent, open() { calls.push('browser'); } };
    await assert.rejects(openExternalViaHostBridge('https://example.com', { win, doc: {} }), /not ready/);
    parent.Telegram = { WebApp: { openLink(url) { calls.push(url); } } };
    const opened = openExternalViaHostBridge('https://example.com', { win, doc: {} });
    assert.deepEqual(calls, ['https://example.com/'], 'the inherited handoff keeps the live gesture');
    assert.equal((await opened).host, 'telegram');
    Object.defineProperty(win, 'parent', { get() { throw new Error('cross-origin'); } });
    assert.equal((await openExternalViaHostBridge('https://example.com', { win, doc: {} })).host, 'browser');
    assert.deepEqual(calls, ['https://example.com/', 'browser']);
});
