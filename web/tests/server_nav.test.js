import assert from 'node:assert/strict';
import test from 'node:test';
import { applyPayload, pendingMisses, setMissTransport } from '../modules/i18n.js';
import { createServerNav, MAX_SIDEBAR_SERVERS } from '../modules/server_nav.js';
import {
    REMOTE_VIEW_STATE_EVENT,
    SERVER_DESTINATIONS_CHANGED_EVENT,
    buildProjectPermalink,
    saveDestination,
} from '../modules/server_projects.js';
import { installDomDouble } from './dom_double.js';

const SCOPE_A = '0123456789abcdef';

function memoryStorage() {
    const map = new Map();
    return {
        getItem: (k) => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => map.set(k, String(v)),
        removeItem: (k) => map.delete(k),
    };
}

function makeWin(extra = {}) {
    const listeners = new Map();
    return {
        CustomEvent,
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
        },
        removeEventListener(type, fn) {
            listeners.get(type)?.delete(fn);
        },
        dispatchEvent(event) {
            for (const fn of [...(listeners.get(event.type) || [])]) fn(event);
            return true;
        },
        listenerCount() {
            return [...listeners.values()].reduce((n, s) => n + s.size, 0);
        },
        ...extra,
    };
}

test('createServerNav stays hidden when empty and renders saved origins & exact project links in sidebar', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    const win = makeWin();
    const container = dom.doc.createElement('div');
    dom.doc.body.appendChild(container);
    const storage = memoryStorage();
    const opened = [];

    const nav = createServerNav({
        container,
        storage,
        win,
        doc: dom.doc,
        openDestination: async (url, opts) => {
            opened.push({ url, label: opts?.label });
            return { ok: true, inApp: false };
        },
    });
    t.after(() => nav.dispose());

    assert.equal(container.hidden, true, 'hidden when no saved destinations exist');

    // Save a bare server origin (older example server UI root) and an exact versioned project permalink.
    const permalink = buildProjectPermalink({
        origin: 'https://vps.example',
        projectId: 'night-run',
        roomId: 19,
        scope: SCOPE_A,
    });
    saveDestination({ input: 'http://127.0.0.1:18421', label: 'Tunnel Box' }, { storage, win, now: () => 100 });
    saveDestination({ input: permalink, label: 'Night Run' }, { storage, win, now: () => 200 });

    assert.equal(container.hidden, false);
    const items = container.querySelectorAll('.nav-server-item');
    assert.equal(items.length, 2);
    assert.equal(items[0].querySelector('.nav-server-name').textContent, 'Night Run');
    assert.equal(items[0].querySelector('.nav-server-meta').textContent, 'Project · vps.example');
    assert.equal(items[1].querySelector('.nav-server-name').textContent, 'Tunnel Box');
    assert.equal(items[1].querySelector('.nav-server-meta').textContent, '127.0.0.1:18421');

    // Clicking exact project link preserves origin, project, room, and scope; clicking bare origin opens root '/'.
    items[0].querySelector('[data-sn-open]').emit('click');
    items[1].querySelector('[data-sn-open]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(opened, [
        { url: permalink, label: 'Night Run' },
        { url: 'http://127.0.0.1:18421/', label: 'Tunnel Box' },
    ]);
});

test('createServerNav caps sidebar rows, opens manage on overflow, tracks parked macOS remote view, and disposes listeners', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    let closeCalls = 0;
    const win = makeWin({
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
                open_server_view: async (url, label) => ({ ok: true, origin: 'http://127.0.0.1:18421', host: '127.0.0.1:18421', entry_url: url, label }),
                server_view_status: async () => ({ supported: true, ready: true, open: false, active: false, phase: '', origin: '', entry_url: '', label: '' }),
                close_server_view: async () => {
                    closeCalls += 1;
                    return { ok: true, open: false, active: false, phase: '', origin: '', entry_url: '', label: '' };
                },
            },
        },
    });

    const container = dom.doc.createElement('div');
    dom.doc.body.appendChild(container);
    const storage = memoryStorage();
    for (let i = 1; i <= MAX_SIDEBAR_SERVERS + 2; i += 1) {
        saveDestination({ input: `https://box-${i}.example`, label: `Box ${i}` }, { storage, now: () => i * 10 });
    }

    let managed = 0;
    const nav = createServerNav({
        container,
        storage,
        win,
        doc: dom.doc,
        onManage: () => { managed += 1; },
    });
    await new Promise((resolve) => setImmediate(resolve));

    assert.equal(container.querySelectorAll('.nav-server-item').length, MAX_SIDEBAR_SERVERS);
    const moreBtn = container.querySelector('[data-sn-manage]');
    assert.ok(moreBtn, 'overflow renders compact More servers command');
    moreBtn.emit('click');
    assert.equal(managed, 1);

    // Native macOS parks an unsaved remote session -> appears at top with Open status and Close button.
    win.dispatchEvent(new CustomEvent(REMOTE_VIEW_STATE_EVENT, {
        detail: {
            supported: true,
            open: true,
            active: false,
            origin: 'http://127.0.0.1:18421',
            host: '127.0.0.1:18421',
            entry_url: 'http://127.0.0.1:18421/',
            label: 'Temp VPS',
        },
    }));
    const first = container.querySelector('.nav-server-item');
    assert.ok(first.classList.contains('is-open'));
    assert.equal(first.querySelector('.nav-server-name').textContent, 'Temp VPS');
    assert.equal(first.querySelector('.nav-server-meta').textContent, 'Open · 127.0.0.1:18421');

    first.querySelector('[data-sn-close]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(closeCalls, 1);
    assert.equal(container.querySelector('.nav-server-item.is-open'), null);

    // Disposing removes every window listener and stops reacting to updates.
    nav.dispose();
    assert.equal(win.listenerCount(), 0, 'all window listeners released on dispose');
    const beforeHtml = container.innerHTML;
    win.dispatchEvent(new CustomEvent(SERVER_DESTINATIONS_CHANGED_EVENT));
    assert.equal(container.innerHTML, beforeHtml);
});

test('createServerNav translates chrome without leaking user hostnames or labels to i18n misses', (t) => {
    setMissTransport(() => {});
    applyPayload({
        language: 'ru',
        english: false,
        revision: 42,
        entries: {
            'Other servers': { text: 'Другие серверы' },
            'Project · {host}': { text: 'Проект · {host}' },
            'Open · {host}': { text: 'Открыт · {host}' },
        },
    });
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => {
        dom.restore();
        applyPayload({ language: '', english: true, revision: 0, entries: {} });
        setMissTransport(null);
    });

    const win = makeWin();
    const storage = memoryStorage();
    saveDestination({ input: 'https://secret-box.example', label: 'My Private Box' }, { storage });
    const container = dom.doc.createElement('div');
    dom.doc.body.appendChild(container);
    const nav = createServerNav({ container, storage, win, doc: dom.doc });
    t.after(() => nav.dispose());

    assert.equal(container.querySelector('.nav-server-heading').textContent, 'Другие серверы');
    assert.equal(container.querySelector('.nav-server-name').textContent, 'My Private Box');
    assert.equal(container.querySelector('.nav-server-meta').textContent, 'secret-box.example');

    const leaked = pendingMisses().filter((k) => k.includes('secret-box.example') || k.includes('My Private Box'));
    assert.deepEqual(leaked, []);
});

test('createServerNav shows a parked exact project first with its own Resume/Close while keeping root and other room bookmarks independent', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    const openCalls = [];
    let resumed = 0;
    let closeCalls = 0;
    const room12 = buildProjectPermalink({
        origin: 'http://127.0.0.1:18421',
        projectId: 'alpha',
        roomId: 12,
        scope: SCOPE_A,
    });
    const room99 = buildProjectPermalink({
        origin: 'http://127.0.0.1:18421',
        projectId: 'alpha',
        roomId: 99,
        scope: SCOPE_A,
    });

    const win = makeWin({
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
                open_server_view: async (url, label) => {
                    openCalls.push({ url, label });
                    return { ok: true, origin: 'http://127.0.0.1:18421', host: '127.0.0.1:18421', entry_url: url, label };
                },
                resume_server_view: async () => { resumed++; return { ok: true }; },
                server_view_status: async () => ({
                    supported: true,
                    ready: true,
                    open: true,
                    active: false,
                    phase: 'connected',
                    origin: 'http://127.0.0.1:18421',
                    host: '127.0.0.1:18421',
                    entry_url: room12,
                    label: '',
                    project_id: 'alpha',
                }),
                close_server_view: async () => {
                    closeCalls += 1;
                    return { ok: true, open: false, active: false, phase: '', origin: '', host: '', entry_url: '', label: '', project_id: '' };
                },
            },
        },
    });

    const container = dom.doc.createElement('div');
    dom.doc.body.appendChild(container);
    const storage = memoryStorage();
    saveDestination({ input: 'http://127.0.0.1:18421', label: 'Tunnel Root' }, { storage, now: () => 10 });
    saveDestination({ input: room99, label: 'Room 99' }, { storage, now: () => 20 });

    const nav = createServerNav({ container, storage, win, doc: dom.doc });
    t.after(() => nav.dispose());
    await new Promise((resolve) => setImmediate(resolve));

    const items = container.querySelectorAll('.nav-server-item');
    assert.equal(items.length, 3, 'unsaved parked exact project gets its own row alongside root and other room bookmarks');
    assert.equal(items[0].classList.contains('is-open'), true, 'parked exact project is first');
    assert.equal(items[0].querySelector('.nav-server-name').textContent, 'alpha');
    assert.equal(items[0].querySelector('.nav-server-meta').textContent, 'Open · 127.0.0.1:18421');
    assert.ok(items[0].querySelector('[data-sn-resume]'));
    assert.equal(items[0].querySelector('[data-sn-open]'), null);
    assert.ok(items[0].querySelector('[data-sn-close]'), 'parked exact project has its own Close button');

    assert.equal(items[1].classList.contains('is-open'), false, 'other room bookmark stays independent');
    assert.equal(items[1].querySelector('[data-sn-close]'), null);
    assert.equal(items[1].querySelector('[data-sn-open]').dataset.snOpen, room99);

    assert.equal(items[2].classList.contains('is-open'), false, 'root bookmark on same origin stays independent');
    assert.equal(items[2].querySelector('[data-sn-close]'), null);
    assert.equal(items[2].querySelector('[data-sn-open]').dataset.snOpen, 'http://127.0.0.1:18421/');

    // Resume must not reload even when the server doesn't publish which project it is showing.
    items[0].querySelector('[data-sn-resume]').emit('click');
    items[2].querySelector('[data-sn-open]').emit('click');
    items[1].querySelector('[data-sn-open]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(resumed, 1);
    assert.deepEqual(openCalls.map((c) => c.url), ['http://127.0.0.1:18421/', room99]);

    // Saved exact project past MAX_SIDEBAR_SERVERS is still promoted to first when parked, with only its own Close.
    const deepStorage = memoryStorage();
    saveDestination({ input: room12, label: 'Deep Exact Project' }, { storage: deepStorage, now: () => 1 });
    for (let i = 1; i <= MAX_SIDEBAR_SERVERS; i += 1) {
        saveDestination({ input: `https://other-${i}.example`, label: `Other ${i}` }, { storage: deepStorage, now: () => 10 + i });
    }
    saveDestination({ input: 'http://127.0.0.1:18421', label: 'Tunnel Root' }, { storage: deepStorage, now: () => 100 });
    saveDestination({ input: room99, label: 'Room 99' }, { storage: deepStorage, now: () => 110 });

    const deepContainer = dom.doc.createElement('div');
    dom.doc.body.appendChild(deepContainer);
    const deepNav = createServerNav({ container: deepContainer, storage: deepStorage, win, doc: dom.doc, onManage: () => {} });
    t.after(() => deepNav.dispose());
    await new Promise((resolve) => setImmediate(resolve));

    const deepItems = deepContainer.querySelectorAll('.nav-server-item');
    assert.equal(deepItems.length, MAX_SIDEBAR_SERVERS);
    assert.equal(deepItems[0].classList.contains('is-open'), true);
    assert.equal(deepItems[0].querySelector('.nav-server-name').textContent, 'Deep Exact Project');
    assert.ok(deepItems[0].querySelector('[data-sn-resume]'));
    assert.equal(deepContainer.querySelectorAll('.nav-server-item.is-open').length, 1);
    assert.equal(deepContainer.querySelectorAll('[data-sn-close]').length, 1);

    deepItems[0].querySelector('[data-sn-close]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(closeCalls, 1);
    assert.equal(deepContainer.querySelector('.nav-server-item.is-open'), null);
});

test('createServerNav avoids rendering an unlabeled host twice in both saved and parked states', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    const win = makeWin({
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
                open_server_view: async (url, label) => ({ ok: true, origin: 'http://127.0.0.1:18421', host: '127.0.0.1:18421', entry_url: url, label }),
                server_view_status: async () => ({ supported: true, ready: true, open: false, active: false, phase: '', origin: '', host: '', entry_url: '', label: '', project_id: '' }),
            },
        },
    });
    const storage = memoryStorage();
    saveDestination({ input: 'http://127.0.0.1:18421', label: '' }, { storage, now: () => 10 });
    saveDestination({ input: 'https://dup.example', label: 'dup.example' }, { storage, now: () => 20 });

    const container = dom.doc.createElement('div');
    dom.doc.body.appendChild(container);
    const nav = createServerNav({ container, storage, win, doc: dom.doc });
    t.after(() => nav.dispose());
    await new Promise((resolve) => setImmediate(resolve));

    const items = container.querySelectorAll('.nav-server-item');
    assert.equal(items[0].querySelector('.nav-server-name').textContent, 'dup.example');
    assert.equal(items[0].querySelector('.nav-server-meta'), null, 'host equal to label is not rendered twice');
    assert.equal(items[1].querySelector('.nav-server-name').textContent, '127.0.0.1:18421');
    assert.equal(items[1].querySelector('.nav-server-meta'), null, 'unlabeled host is not rendered twice');

    // Parking an unlabeled server shows Open status without duplicating the host.
    win.dispatchEvent(new CustomEvent(REMOTE_VIEW_STATE_EVENT, {
        detail: {
            supported: true,
            ready: true,
            open: true,
            active: false,
            origin: 'http://127.0.0.1:18421',
            host: '127.0.0.1:18421',
            entry_url: 'http://127.0.0.1:18421/',
            label: '',
            project_id: '',
        },
    }));
    const openRow = container.querySelector('.nav-server-item.is-open');
    assert.equal(openRow.querySelector('.nav-server-name').textContent, '127.0.0.1:18421');
    assert.equal(openRow.querySelector('.nav-server-meta').textContent, 'Open');
    assert.ok(openRow.querySelector('[data-sn-resume]'));
    assert.ok([...container.querySelectorAll('[data-sn-open]')].some(btn => btn.dataset.snOpen === 'http://127.0.0.1:18421/'), 'explicit server home is still available beside Resume');
});

test('createServerNav respects pending desktop_shell before pywebview injection and never opens external browser or copies link', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    let browserOpens = 0;
    let clipboardWrites = 0;
    const notices = [];
    const inAppOpens = [];
    const win = makeWin({
        pywebview: { api: {} },
        open: () => { browserOpens += 1; return null; },
        navigator: { clipboard: { writeText: async () => { clipboardWrites += 1; } } },
    });
    const storage = memoryStorage();
    saveDestination({ input: 'http://127.0.0.1:18421', label: 'Tunnel Box' }, { storage });

    const container = dom.doc.createElement('div');
    dom.doc.body.appendChild(container);
    const nav = createServerNav({
        container,
        storage,
        win,
        doc: dom.doc,
        showNotice: (msg, tone) => notices.push({ msg, tone }),
    });
    t.after(() => nav.dispose());
    await new Promise((resolve) => setImmediate(resolve));

    assert.equal(container.querySelector('.nav-server-ext'), null, 'pending desktop shell does not flash external arrow');

    // Early click before pywebviewready must stay fail-closed (no window.open, no clipboard copy-link fallback).
    container.querySelector('[data-sn-open]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(browserOpens, 0, 'early click while pending must not launch external browser');
    assert.equal(clipboardWrites, 0, 'early click while pending must not fall back to copy-link');
    assert.equal(notices.length, 1);
    assert.match(notices[0].msg, /starting up/i);

    // Once pywebview injects the macOS API and fires pywebviewready, the next click opens in-app.
    win.pywebview.api = {
        shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
        open_server_view: async (url, label) => {
            inAppOpens.push({ url, label });
            return { ok: true, origin: 'http://127.0.0.1:18421', host: '127.0.0.1:18421', entry_url: url, label };
        },
        server_view_status: async () => ({ supported: true, ready: true, open: false, active: false, phase: '', origin: '', host: '', entry_url: '', label: '', project_id: '' }),
    };
    win.dispatchEvent(new CustomEvent('pywebviewready'));
    await new Promise((resolve) => setImmediate(resolve));

    container.querySelector('[data-sn-open]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(inAppOpens, [{ url: 'http://127.0.0.1:18421/', label: 'Tunnel Box' }]);
    assert.equal(browserOpens, 0);
    assert.equal(clipboardWrites, 0);
});

test('createServerNav gates loopback engines on established native shell capability, deduplicates duplicate engine and manual server origins, and guards stale clicks', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    // 1. Plain browser on localhost (no native shell) -> loopback engine omitted; HTTPS engine shown.
    const browserContainer = dom.doc.createElement('div');
    dom.doc.body.appendChild(browserContainer);
    const baseComputers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'vps', label: 'Lab VPS', enabled: true, trusted: true, ui_origin: 'http://127.0.0.1:19443', ui_binding: '1111111111111111' },
            { name: 'vps-alias', label: 'Duplicate Engine', enabled: true, trusted: true, ui_origin: 'http://127.0.0.1:19443', ui_binding: '2222222222222222' },
            { name: 'cloud', label: 'Cloud Box', enabled: true, trusted: true, ui_origin: 'https://cloud.example', ui_binding: '3333333333333333' },
            { name: 'ssh-only', label: 'SSH Only', enabled: true, trusted: true },
        ],
    };
    const browserNav = createServerNav({
        container: browserContainer,
        storage: memoryStorage(),
        win: makeWin({ location: { hostname: '127.0.0.1' } }),
        doc: dom.doc,
        computers: baseComputers,
    });
    t.after(() => browserNav.dispose());
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(browserContainer.querySelectorAll('.nav-server-name').map((el) => el.textContent), ['Cloud Box']);

    // 2. Pending or failed shell -> loopback engine still omitted; HTTPS engine still shown.
    const failedContainer = dom.doc.createElement('div');
    dom.doc.body.appendChild(failedContainer);
    const failedNav = createServerNav({
        container: failedContainer,
        storage: memoryStorage(),
        win: makeWin({
            location: { hostname: 'localhost' },
            pywebview: { api: { shell_info: async () => { throw new Error('shell error'); } } },
        }),
        doc: dom.doc,
        computers: baseComputers,
    });
    t.after(() => failedNav.dispose());
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(failedContainer.querySelectorAll('.nav-server-name').map((el) => el.textContent), ['Cloud Box']);

    // 3. Resolved supported native desktop shell -> loopback engine appears, deduplicated across BOTH second engine and manual server bookmark,
    //    while exact project permalinks, unrelated manual servers, and parked Open/Resume rows stay intact.
    const storage = memoryStorage();
    saveDestination({ input: 'http://127.0.0.1:19443', label: 'Duplicate Manual' }, { storage, now: () => 10 });
    saveDestination({ input: 'https://other.example', label: 'Manual Other' }, { storage, now: () => 20 });
    const projectLink = buildProjectPermalink({ origin: 'http://127.0.0.1:19443', projectId: 'alpha', roomId: 12, scope: SCOPE_A });
    saveDestination({ input: projectLink, label: 'Alpha Room' }, { storage, now: () => 30 });

    const opened = [];
    const notices = [];
    let currentFreshComputers = baseComputers;
    const nativeWin = makeWin({
        location: { hostname: '127.0.0.1' },
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
                server_view_status: async () => ({ supported: true, ready: true, open: false, active: false, phase: '', origin: '', host: '', entry_url: '', label: '', project_id: '' }),
                open_server_view: async () => ({ ok: true }),
            },
        },
    });
    const container = dom.doc.createElement('div');
    dom.doc.body.appendChild(container);
    const nav = createServerNav({
        container,
        storage,
        win: nativeWin,
        doc: dom.doc,
        computers: baseComputers,
        refreshComputers: async () => currentFreshComputers,
        showNotice: (msg, type) => notices.push({ msg, type }),
        openDestination: async (url, opts) => {
            opened.push({ url, label: opts?.label, requireInApp: opts?.requireInApp });
            return { ok: true, inApp: true, origin: 'http://127.0.0.1:19443', host: '127.0.0.1:19443', entry_url: url, label: opts?.label };
        },
    });
    t.after(() => nav.dispose());
    await new Promise((resolve) => setImmediate(resolve));

    const items = container.querySelectorAll('.nav-server-item');
    assert.deepEqual(
        items.map((el) => el.querySelector('.nav-server-name').textContent),
        ['Lab VPS', 'Cloud Box', 'Alpha Room', 'Manual Other'],
        'deduplicates second engine AND manual server bookmark sharing the same origin while keeping project permalink and unrelated manual server',
    );
    assert.equal(items[0].querySelector('[data-sn-open]').dataset.snOpen, 'http://127.0.0.1:19443/');

    // Stale click guard: if refreshComputers reports a changed ui_binding, sidebar refuses without opening.
    currentFreshComputers = {
        ...baseComputers,
        engines: baseComputers.engines.map((e) => (e.name === 'vps' ? { ...e, ui_binding: '9999999999999999' } : e)),
    };
    items[0].querySelector('[data-sn-open]').click();
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(opened.length, 0);
    assert.match(notices[0].msg, /configuration changed/i);

    // After re-render with fresh binding, clicking opens natively with requireInApp: true and transitions row to Open/Resume.
    container.querySelectorAll('.nav-server-item')[0].querySelector('[data-sn-open]').click();
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(opened, [{ url: 'http://127.0.0.1:19443/', label: 'Lab VPS', requireInApp: true }]);
    assert.ok(container.querySelector('[data-sn-resume]'), 'opened server row transitions cleanly to Open/Resume');
});

test('createServerNav gates HTTPS localhost., *.localhost, and numerical loopback spellings in browser vs native shell within the 4-row cap', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    const computers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'dot', label: 'Dot Localhost', enabled: true, trusted: true, ui_origin: 'https://localhost.:8443', ui_binding: '1111111111111111' },
            { name: 'sub', label: 'Sub Localhost', enabled: true, trusted: true, ui_origin: 'https://sub.localhost:8443', ui_binding: '2222222222222222' },
            { name: 'v6m', label: 'Mapped IPv6', enabled: true, trusted: true, ui_origin: 'https://[::ffff:127.0.0.1]:8443', ui_binding: '4444444444444444' },
            { name: 'bad-http', label: 'Widened HTTP', enabled: true, trusted: true, ui_origin: 'http://localhost.:19443', ui_binding: '6666666666666666' },
            { name: 'pub', label: 'Public HTTPS', enabled: true, trusted: true, ui_origin: 'https://public.example', ui_binding: '5555555555555555' },
        ],
    };

    const browserContainer = dom.doc.createElement('div');
    dom.doc.body.appendChild(browserContainer);
    const browserNav = createServerNav({
        container: browserContainer,
        storage: memoryStorage(),
        win: makeWin({ location: { hostname: 'localhost.' } }),
        doc: dom.doc,
        computers,
    });
    t.after(() => browserNav.dispose());
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(
        browserContainer.querySelectorAll('.nav-server-name').map((el) => el.textContent),
        ['Public HTTPS'],
        'plain browser omits HTTPS localhost., *.localhost, IPv4-mapped IPv6, and invalid widened HTTP engines while keeping ordinary HTTPS',
    );

    const opened = [];
    const nativeWin = makeWin({
        location: { hostname: '127.0.0.1' },
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
                server_view_status: async () => ({ supported: true, ready: true, open: false, active: false, phase: '', origin: '', host: '', entry_url: '', label: '', project_id: '' }),
                open_server_view: async () => ({ ok: true }),
            },
        },
    });
    const nativeContainer = dom.doc.createElement('div');
    dom.doc.body.appendChild(nativeContainer);
    const nativeNav = createServerNav({
        container: nativeContainer,
        storage: memoryStorage(),
        win: nativeWin,
        doc: dom.doc,
        computers,
        refreshComputers: async () => computers,
        openDestination: async (url, opts) => {
            opened.push({ url, label: opts?.label, requireInApp: opts?.requireInApp });
            return { ok: true, inApp: true, origin: new URL(url).origin, entry_url: url, label: opts?.label };
        },
    });
    t.after(() => nativeNav.dispose());
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(
        nativeContainer.querySelectorAll('.nav-server-name').map((el) => el.textContent),
        ['Dot Localhost', 'Sub Localhost', 'Mapped IPv6', 'Public HTTPS'],
        'native shell exposes the 3 valid HTTPS host-local aliases plus ordinary HTTPS within MAX_SIDEBAR_SERVERS=4 while still rejecting widened HTTP',
    );
    nativeContainer.querySelectorAll('[data-sn-open]')[0].click();
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(opened, [{ url: 'https://localhost.:8443/', label: 'Dot Localhost', requireInApp: true }]);

    // Separate numerical HTTPS loopback check (0x7f000001 / 2130706433) also omitted in browser and opened in-app on native.
    const numComputers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'hex', label: 'Hex HTTPS', enabled: true, trusted: true, ui_origin: 'https://0x7f000001:8443', ui_binding: '7777777777777777' },
            { name: 'pub', label: 'Public HTTPS', enabled: true, trusted: true, ui_origin: 'https://public.example', ui_binding: '5555555555555555' },
        ],
    };
    const numBrowser = dom.doc.createElement('div');
    dom.doc.body.appendChild(numBrowser);
    const numBrowserNav = createServerNav({ container: numBrowser, storage: memoryStorage(), win: makeWin(), doc: dom.doc, computers: numComputers });
    t.after(() => numBrowserNav.dispose());
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(numBrowser.querySelectorAll('.nav-server-name').map((el) => el.textContent), ['Public HTTPS']);
    nativeNav.setComputers(numComputers);
    assert.deepEqual(
        nativeContainer.querySelectorAll('[data-sn-resume]').map((el) => el.querySelector('.nav-server-name').textContent),
        ['Dot Localhost'],
        'previously opened host-local server stays parked as a Resume row separate from direct Open entries',
    );
    assert.deepEqual(
        nativeContainer.querySelectorAll('[data-sn-open]').map((el) => el.querySelector('.nav-server-name').textContent),
        ['Hex HTTPS', 'Public HTTPS'],
        'native shell exposes numerical HTTPS loopback alongside ordinary HTTPS as explicit Open rows',
    );
});
