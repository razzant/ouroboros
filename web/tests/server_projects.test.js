import assert from 'node:assert/strict';
import test from 'node:test';
import { applyPayload, pendingMisses, setMissTransport } from '../modules/i18n.js';
import { openInitialPage } from '../modules/page_navigation.js';
import { openNewProjectDialog, openProjectRowMenu } from '../modules/project_create.js';
import { runProjectEntryPage } from '../modules/project_entry_page.js';
import { captureObserverMode, ownerReads } from '../modules/read_ahead.js';
import { bindSegmentFill } from '../modules/segment_fill.js';
import {
    BOOT_PARAM_NEW_PROJECT,
    BOOT_PARAM_PROJECT,
    BOOT_PARAM_ROOM,
    BOOT_PARAM_SCOPE,
    PROJECT_ENTRY_PATH,
    SERVER_PROJECTS_STORAGE_KEY,
    buildProjectPermalink,
    buildRootEntryPath,
    buildServerNewProjectUrl,
    checkOriginReachabilityOnClient,
    clearProjectBootParams,
    copyProjectPermalink,
    detectInAppServerView,
    hasDesktopShellObject,
    isHostLocalHostname,
    isLoopbackHostname,
    isLoopbackOrigin,
    loadSavedDestinations,
    normalizeServerUiUrl,
    openServerDestination,
    parseDestinationInput,
    projectEngineDestinations,
    readInAppServerViewState,
    parseProjectBootIntent,
    readProjectForEntry,
    removeDestination,
    resolveProjectPermalink,
    retainProjectPermalinkAddress,
    saveDestination,
} from '../modules/server_projects.js';
import { installDomDouble } from './dom_double.js';

const SCOPE_A = '0123456789abcdef';
const SCOPE_B = 'fedcba9876543210';

function memoryStorage({ failWrite = false } = {}) {
    const map = new Map();
    return {
        getItem: (k) => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => {
            if (failWrite) throw new Error('QuotaExceededError');
            map.set(k, String(v));
        },
        removeItem: (k) => map.delete(k),
        dump: () => Object.fromEntries(map),
    };
}

function docWithScope(scope = '') {
    return {
        querySelector: (sel) => (scope && sel === 'meta[name="ouroboros-chat-preview-scope"]'
            ? { content: scope }
            : null),
    };
}

test('isLoopbackHostname, isHostLocalHostname, and normalizeServerUiUrl preserve strict HTTP admission while gating HTTPS host-local aliases', () => {
    // Strict plain-HTTP admission: canonical localhost, ::1/[::1], and dotted IPv4 127.0.0.0/8 only.
    for (const strictHost of ['localhost', 'LOCALHOST', '127.0.0.1', '127.0.1.2', '[::1]', '::1']) {
        assert.equal(isLoopbackHostname(strictHost), true, `expected strict loopback for ${strictHost}`);
        assert.equal(isHostLocalHostname(strictHost), true, `expected host-local for ${strictHost}`);
    }
    for (const notStrictHttp of [
        'localhost.',
        'sub.localhost',
        'a.b.localhost.',
        '127.1',
        '2130706433',
        '0x7f000001',
        '0x7f.0.0.1',
        '0177.0.0.1',
        '127.0.0.1.',
        '[0:0:0:0:0:0:0:1]',
        '0:0:0:0:0:0:0:1',
        '[::ffff:127.0.0.1]',
        '::ffff:127.0.0.1',
        '[::ffff:7f00:1]',
        '[0:0:0:0:0:ffff:127.2.3.4]',
    ]) {
        assert.equal(isLoopbackHostname(notStrictHttp), false, `strict plain-HTTP predicate must reject ${notStrictHttp}`);
        assert.equal(isHostLocalHostname(notStrictHttp), true, `host-local predicate must gate ${notStrictHttp}`);
    }
    for (const nonLoopback of [
        '',
        '127.evil.example',
        '127.0.0.999',
        '10.0.0.5',
        '0.0.0.0',
        '[::]',
        '[::ffff:10.0.0.1]',
        '[::ffff:7e00:1]',
        '[::ffff:8000:1]',
        'localhost.evil.example',
        'evil-localhost',
        '.localhost',
        'a..localhost',
        'localhost..',
        '127.0.0.1:8765',
        'localhost:8765',
        'user@127.0.0.1',
        'http://127.0.0.1',
    ]) {
        assert.equal(isLoopbackHostname(nonLoopback), false, `expected non-loopback for ${nonLoopback}`);
        assert.equal(isHostLocalHostname(nonLoopback), false, `expected non-host-local for ${nonLoopback}`);
    }

    assert.deepEqual(normalizeServerUiUrl('http://127.0.0.1:8765/'), {
        ok: true,
        origin: 'http://127.0.0.1:8765',
        host: '127.0.0.1:8765',
    });
    assert.deepEqual(normalizeServerUiUrl('https://localhost.:8443/'), {
        ok: true,
        origin: 'https://localhost.:8443',
        host: 'localhost.:8443',
    });
    assert.deepEqual(normalizeServerUiUrl('https://app.localhost:8443/'), {
        ok: true,
        origin: 'https://app.localhost:8443',
        host: 'app.localhost:8443',
    });
    assert.deepEqual(normalizeServerUiUrl('https://[::ffff:127.0.0.1]:8443/'), {
        ok: true,
        origin: 'https://[::ffff:7f00:1]:8443',
        host: '[::ffff:7f00:1]:8443',
    });
    assert.deepEqual(normalizeServerUiUrl('https://server.example'), {
        ok: true,
        origin: 'https://server.example',
        host: 'server.example',
    });

    for (const bad of [
        '',
        'not-a-url',
        'http://localhost.:8765',
        'http://app.localhost:8765',
        'http://a.b.localhost.:8765',
        'http://[::ffff:127.0.0.1]:8765',
        'http://127.evil.example:8765',
        'http://10.0.0.5:8765',
        'http://server.example',
        'javascript:alert(1)',
        'file:///etc/passwd',
        'https://user:secret@server.example',
        'https://server.example/subpath',
        'https://server.example/?foo=bar',
        'https://server.example/#settings',
    ]) {
        const res = normalizeServerUiUrl(bad);
        assert.equal(res.ok, false, `expected reject for ${bad}`);
        assert.ok(res.error);
    }
    assert.equal(hasDesktopShellObject({ pywebview: {} }), true);
    assert.equal(hasDesktopShellObject({ parent: { pywebview: {} } }), false, 'top-level pywebview check must not consult parent bridge');
});

test('versioned entry URLs use /static/project-entry-v1.html and parseDestinationInput recognizes both bare origins and permalinks', () => {
    const newUrl = buildServerNewProjectUrl('http://127.0.0.1:8765');
    assert.equal(newUrl, `http://127.0.0.1:8765${PROJECT_ENTRY_PATH}?${BOOT_PARAM_NEW_PROJECT}=1`);

    const link = buildProjectPermalink({
        origin: 'https://server.example',
        projectId: 'alpha-proj',
        roomId: 42,
        scope: SCOPE_A,
    });
    assert.equal(
        link,
        `https://server.example${PROJECT_ENTRY_PATH}?${BOOT_PARAM_PROJECT}=alpha-proj&${BOOT_PARAM_ROOM}=42&${BOOT_PARAM_SCOPE}=${SCOPE_A}`,
    );

    const parsedServer = parseDestinationInput('https://server.example');
    assert.equal(parsedServer.ok, true);
    assert.equal(parsedServer.kind, 'server');
    assert.equal(parsedServer.url, 'https://server.example/');

    const parsedProject = parseDestinationInput(link);
    assert.equal(parsedProject.ok, true);
    assert.equal(parsedProject.kind, 'project');
    assert.equal(parsedProject.projectId, 'alpha-proj');
    assert.equal(parsedProject.roomId, 42);
    assert.equal(parsedProject.scope, SCOPE_A);

    // Root query string without the versioned path is rejected as a saved destination.
    assert.equal(parseDestinationInput(`https://server.example/?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=42&${BOOT_PARAM_SCOPE}=${SCOPE_A}`).ok, false);
    // Versioned entry with new_project is not a reopen permalink.
    assert.equal(parseDestinationInput(newUrl).ok, false);
    // Fragment on a permalink is rejected.
    assert.equal(parseDestinationInput(`${link}#frag`).ok, false);
});

test('parseProjectBootIntent fails closed and retainProjectPermalinkAddress / clearProjectBootParams manage address state', () => {
    assert.equal(parseProjectBootIntent('https://server.example/'), null);
    for (const bad of [
        `https://server.example${PROJECT_ENTRY_PATH}?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12`,
        `https://server.example${PROJECT_ENTRY_PATH}?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=1&${BOOT_PARAM_SCOPE}=${SCOPE_A}`,
        `https://server.example${PROJECT_ENTRY_PATH}?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=bad`,
        `https://server.example${PROJECT_ENTRY_PATH}?${BOOT_PARAM_PROJECT}=../bad&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}`,
        `https://server.example${PROJECT_ENTRY_PATH}?${BOOT_PARAM_PROJECT}=a&${BOOT_PARAM_PROJECT}=b&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}`,
        `https://server.example${PROJECT_ENTRY_PATH}?${BOOT_PARAM_NEW_PROJECT}=1&${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}`,
    ]) {
        assert.equal(parseProjectBootIntent(bad)?.kind, 'invalid', bad);
    }

    const calls = [];
    const win = {
        location: {
            href: `https://server.example/?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=7&${BOOT_PARAM_SCOPE}=${SCOPE_A}#settings`,
            pathname: '/',
            search: `?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=7&${BOOT_PARAM_SCOPE}=${SCOPE_A}`,
            hash: '#settings',
        },
        history: {
            state: { ouroLayers: 1 },
            replaceState: (_state, _title, url) => {
                calls.push(url);
                const u = new URL(url, 'https://server.example');
                win.location.href = u.toString();
                win.location.pathname = u.pathname;
                win.location.search = u.search;
            },
        },
    };
    const shown = [];
    openInitialPage((...args) => shown.push(args), 'chat', win, { getElementById: (id) => id === 'page-settings' });
    assert.deepEqual(shown, [], 'hash page nav yields when a project boot intent is present');

    assert.equal(retainProjectPermalinkAddress({ projectId: 'alpha', roomId: 7, scope: SCOPE_A }, win), true);
    assert.equal(calls.at(-1), `${PROJECT_ENTRY_PATH}?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=7&${BOOT_PARAM_SCOPE}=${SCOPE_A}`);

    assert.equal(clearProjectBootParams(win, { resetEntryPath: true }), true);
    assert.equal(win.location.pathname, '/');
    assert.equal(win.location.search, '');
});

test('resolveProjectPermalink requires affirmative fresh answer.profile_scope and rejects doc/socket mismatches', async () => {
    const intent = { kind: 'project', projectId: 'alpha', roomId: 14, scope: SCOPE_A };
    const activeRow = { id: 'alpha', name: 'Alpha', chat_id: 14, lifecycle: 'active' };

    // 1. Exact affirmative match.
    const ok = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [activeRow], profile_scope: SCOPE_A }) },
        doc: docWithScope(SCOPE_A),
        socketScope: SCOPE_A,
    });
    assert.equal(ok.ok, true);
    assert.deepEqual(ok.project, activeRow);

    // 2. Missing answer.profile_scope MUST fail closed even when docScope matches!
    const missingAnswerScope = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [activeRow] }) },
        doc: docWithScope(SCOPE_A),
        socketScope: SCOPE_A,
    });
    assert.equal(missingAnswerScope.ok, false);
    assert.equal(missingAnswerScope.reason, 'unproven_scope');

    // 3. Mismatched document scope fails closed before trusting the page.
    const docMismatch = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [activeRow], profile_scope: SCOPE_A }) },
        doc: docWithScope(SCOPE_B),
    });
    assert.equal(docMismatch.ok, false);
    assert.equal(docMismatch.reason, 'profile_mismatch');

    // 4. Mismatched socket scope or foreignProfile fails closed.
    const sockMismatch = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [activeRow], profile_scope: SCOPE_A }) },
        doc: docWithScope(SCOPE_A),
        socketScope: SCOPE_B,
    });
    assert.equal(sockMismatch.ok, false);
    assert.equal(sockMismatch.reason, 'profile_mismatch');

    const foreign = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [activeRow], profile_scope: SCOPE_A }) },
        doc: docWithScope(SCOPE_A),
        foreignProfile: true,
    });
    assert.equal(foreign.ok, false);
    assert.equal(foreign.reason, 'profile_mismatch');

    // 5. Recreated profile on server (same id + room, different answer.profile_scope) fails closed.
    const recreated = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [activeRow], profile_scope: SCOPE_B }) },
        doc: docWithScope(''),
    });
    assert.equal(recreated.ok, false);
    assert.equal(recreated.reason, 'profile_mismatch');

    // 6. Room mismatch, absent, deleting, network error, 401.
    const wrongRoom = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [{ ...activeRow, chat_id: 99 }], profile_scope: SCOPE_A }) },
        doc: docWithScope(SCOPE_A),
    });
    assert.equal(wrongRoom.ok, false);
    assert.equal(wrongRoom.reason, 'room_mismatch');

    const forgotten = [];
    const absent = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [], profile_scope: SCOPE_A }) },
        doc: docWithScope(SCOPE_A),
        forgetPreviews: (ids, scope) => forgotten.push([ids, scope]),
    });
    assert.equal(absent.ok, false);
    assert.equal(absent.reason, 'not_found');
    assert.deepEqual(forgotten, [[['alpha'], SCOPE_A]]);

    const deleting = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => ({ projects: [{ ...activeRow, lifecycle: 'deleting' }], profile_scope: SCOPE_A }) },
        doc: docWithScope(SCOPE_A),
        forgetPreviews: () => {},
    });
    assert.equal(deleting.ok, false);
    assert.equal(deleting.reason, 'deleting');

    const offline = await resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => { throw new Error('Connection refused'); } },
        doc: docWithScope(SCOPE_A),
    });
    assert.equal(offline.ok, false);
    assert.equal(offline.reason, 'network_error');
    assert.equal(offline.retryable, true);

    await assert.rejects(() => resolveProjectPermalink(intent, {
        apiClient: { projectById: async () => { throw Object.assign(new Error('Unauthorized'), { status: 401 }); } },
        doc: docWithScope(SCOPE_A),
    }), (err) => err?.status === 401);
});

test('storage reports unreadable data and write failures truthfully without silently overwriting', () => {
    const storage = memoryStorage();
    storage.setItem(SERVER_PROJECTS_STORAGE_KEY, '{corrupt');
    const read = loadSavedDestinations(storage);
    assert.equal(read.ok, false);
    assert.equal(read.unreadable, true);
    assert.equal(storage.getItem(SERVER_PROJECTS_STORAGE_KEY), '{corrupt', 'read never wipes corrupt data');

    const writeOnCorrupt = saveDestination({ input: 'https://server.example' }, { storage });
    assert.equal(writeOnCorrupt.ok, false);
    assert.equal(storage.getItem(SERVER_PROJECTS_STORAGE_KEY), '{corrupt', 'save refuses to overwrite unreadable store');

    const failing = memoryStorage({ failWrite: true });
    const saveFail = saveDestination({ input: 'https://server.example' }, { storage: failing });
    assert.equal(saveFail.ok, false);
    assert.match(saveFail.error, /Could not save/);

    // Clean storage saves and removes both kinds cleanly.
    const clean = memoryStorage();
    const link = buildProjectPermalink({ origin: 'https://server.example', projectId: 'job', roomId: 11, scope: SCOPE_A });
    const s1 = saveDestination({ input: 'https://server.example', label: 'My server' }, { storage: clean, now: () => 10 });
    assert.equal(s1.ok, true);
    const s2 = saveDestination({ input: link, label: 'Nightly job' }, { storage: clean, now: () => 20 });
    assert.equal(s2.ok, true);
    assert.equal(s2.entries.length, 2);
    const rm = removeDestination(s2.entry.key, { storage: clean });
    assert.equal(rm.ok, true);
    assert.equal(rm.entries.length, 1);
});

test('runProjectEntryPage verifies read-only, stays on persistent error with retry on failure, and hands off on success', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    dom.doc.body.innerHTML = `
        <main data-entry-root>
            <h1 data-entry-title></h1>
            <p data-entry-status></p>
            <div data-entry-actions hidden>
                <a href="/" data-entry-home>Open server home</a>
                <button type="button" data-entry-retry hidden>Try again</button>
                <a href="/onboarding" data-entry-setup hidden>Open setup</a>
            </div>
        </main>
    `;
    const link = buildProjectPermalink({ origin: 'https://server.example', projectId: 'alpha', roomId: 12, scope: SCOPE_A });
    const replaced = [];
    const win = {
        location: { href: link, origin: 'https://server.example', host: 'server.example', replace: (u) => replaced.push(u) },
    };

    // First attempt fails with missing answer.profile_scope: stays on entry page with Retry visible.
    let calls = 0;
    const client = {
        projectById: async () => {
            calls += 1;
            if (calls === 1) return { projects: [{ id: 'alpha', name: 'Alpha', chat_id: 12, lifecycle: 'active' }] };
            return { projects: [{ id: 'alpha', name: 'Alpha', chat_id: 12, lifecycle: 'active' }], profile_scope: SCOPE_A };
        },
    };
    const first = await runProjectEntryPage({
        win,
        doc: dom.doc,
        fetchImpl: async () => ({ status: 204 }),
        client,
        signIn: () => assert.fail('should not sign in'),
    });
    assert.equal(first.ok, false);
    assert.equal(replaced.length, 0, 'failed verification must never navigate away to Main');
    assert.equal(dom.doc.querySelector('[data-entry-retry]').hidden, false);
    assert.match(dom.doc.querySelector('[data-entry-status]').textContent, /did not confirm its data profile/);

    // Clicking Try again re-verifies read-only and succeeds once profile_scope is returned.
    dom.doc.querySelector('[data-entry-retry]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(calls, 2);
    assert.equal(replaced[0], `https://server.example/?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}`);
});

test('copyProjectPermalink mints versioned /static/project-entry-v1.html link and refuses unproven or foreign profiles', async () => {
    const copied = [];
    const win = { location: { origin: 'https://server.example' } };
    const ok = await copyProjectPermalink({ id: 'alpha', name: 'Alpha', chat_id: 22 }, {
        win,
        doc: docWithScope(SCOPE_A),
        copy: async (text) => { copied.push(text); },
        toast: () => {},
    });
    assert.equal(ok.ok, true);
    assert.equal(copied[0], `https://server.example${PROJECT_ENTRY_PATH}?ouro_project=alpha&ouro_room=22&ouro_scope=${SCOPE_A}`);

    const noScope = await copyProjectPermalink({ id: 'alpha', name: 'Alpha', chat_id: 22 }, {
        win,
        doc: docWithScope(''),
        apiClient: { projectById: async () => ({ projects: [{ id: 'alpha', name: 'Alpha', chat_id: 22, lifecycle: 'active' }] }) },
        copy: async () => assert.fail('must not copy unbound link'),
        toast: () => {},
    });
    assert.equal(noScope.ok, false);
    assert.equal(noScope.reason, 'unproven_scope');
});

test('compact New project dialog supports serverHost context, unified server/permalink input, no local browsing, and truthful storage errors', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    // 1. Destination server context clearly names the server and never creates without user click.
    let createCalls = 0;
    let fsDirsCalls = 0;
    const apiClient = {
        fsDirs: async () => { fsDirsCalls += 1; return { path: '/home', dirs: [] }; },
        projectCreate: async () => { createCalls += 1; return { project: { id: 'created' } }; },
    };
    const hostPromise = openNewProjectDialog({ apiClient, serverHost: 'server.example' });
    const hostDialog = dom.doc.body.querySelector('[role="dialog"]');
    assert.match(hostDialog.querySelector('[data-np-title]').textContent, /New project on server\.example/);
    assert.match(hostDialog.querySelector('[data-np-server-context]').textContent, /created on server\.example/);
    assert.equal(createCalls, 0);
    hostDialog.querySelector('[data-np-cancel]').emit('click');
    assert.equal(await hostPromise, null);
    assert.equal(createCalls, 0);

    // 2. Client Another server mode: unified input, combined saved list without raw scope/room IDs or multiple primary buttons.
    const storage = memoryStorage();
    const opened = [];
    const p1 = openNewProjectDialog({
        apiClient,
        storage,
        openDestination: async (url) => { opened.push(url); return { ok: true }; },
    });
    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    dialog.querySelector('[data-np-where="server"]').emit('click');
    assert.equal(dialog.querySelector('[data-np-local]').hidden, true);
    assert.equal(fsDirsCalls, 0);

    // Save a copied versioned permalink via the unified input.
    const link = buildProjectPermalink({ origin: 'http://127.0.0.1:8765', projectId: 'remote-job', roomId: 33, scope: SCOPE_A });
    dialog.querySelector('[data-sp-input]').value = link;
    dialog.querySelector('[data-sp-input]').emit('input');
    dialog.querySelector('[data-sp-label]').value = 'Overnight work';
    assert.match(dialog.querySelector('[data-sp-primary]').textContent, /Reopen project/);
    assert.equal(dialog.querySelector('[data-sp-secondary]').textContent, 'Save');
    dialog.querySelector('[data-sp-secondary]').emit('click');

    const row = dialog.querySelector('[data-sp-entry-key]');
    assert.ok(row);
    assert.match(row.textContent, /Overnight work/);
    assert.match(row.textContent, /Project · 127\.0\.0\.1:8765/);
    assert.doesNotMatch(row.textContent, new RegExp(SCOPE_A.slice(0, 8)), 'raw scope hash stays out of primary view');
    assert.doesNotMatch(row.textContent, /room #33/, 'raw room ID stays out of primary view');
    assert.equal(row.querySelectorAll('[data-primary]').length, 0, 'no multiple primary buttons inside saved rows');

    row.querySelector('[data-sp-row-reopen]').emit('click');
    assert.equal(await p1, null);
    assert.deepEqual(opened, [link]);
    assert.equal(fsDirsCalls, 0);
    assert.equal(createCalls, 0);

    // 3. Storage write failure on Save is reported truthfully.
    const failingStorage = memoryStorage({ failWrite: true });
    const p2 = openNewProjectDialog({
        apiClient,
        storage: failingStorage,
        openDestination: async () => ({ ok: true }),
    });
    const d2 = dom.doc.body.querySelector('[role="dialog"]');
    d2.querySelector('[data-np-where="server"]').emit('click');
    d2.querySelector('[data-sp-input]').value = link;
    d2.querySelector('[data-sp-input]').emit('input');
    d2.querySelector('[data-sp-secondary]').emit('click');
    assert.match(d2.querySelector('[data-sp-error]').textContent, /Could not save/);
    d2.querySelector('[data-np-cancel]').emit('click');
    assert.equal(await p2, null);
});

test('openProjectRowMenu includes Copy project link and invokes onCopyLink', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    const anchor = dom.doc.createElement('button');
    dom.doc.body.append(anchor);
    const copiedProjects = [];
    openProjectRowMenu({ id: 'alpha', name: 'Alpha', chat_id: 12 }, {
        apiClient: {},
        anchorEl: anchor,
        onCopyLink: async (project) => { copiedProjects.push(project); },
    });
    const menu = dom.doc.body.querySelector('.project-row-menu');
    assert.deepEqual([...menu.querySelectorAll('[data-prm]')].map((el) => el.dataset.prm), ['pin', 'rename', 'folder', 'copy-link', 'delete']);
    menu.querySelector('[data-prm="copy-link"]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(copiedProjects.length, 1);
    assert.equal(copiedProjects[0].id, 'alpha');
});

test('buildRootEntryPath builds validated native root handoff paths and retainProjectPermalinkAddress preserves unrelated URL context', () => {
    assert.equal(buildRootEntryPath(null), '/');
    assert.equal(buildRootEntryPath(null, { observer: '1' }), '/?observer=1');
    assert.equal(buildRootEntryPath({ kind: 'new_project' }), `/?${BOOT_PARAM_NEW_PROJECT}=1`);
    assert.equal(buildRootEntryPath({ kind: 'new_project' }, { observer: '1' }), `/?${BOOT_PARAM_NEW_PROJECT}=1&observer=1`);
    assert.equal(
        buildRootEntryPath({ kind: 'project', projectId: 'alpha', roomId: 12, scope: SCOPE_A }, { observer: '1' }),
        `/?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}&observer=1`,
    );

    const replaced = [];
    const win = {
        location: {
            href: `https://server.example/?keep=yes&${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}#section`,
            pathname: '/',
            search: `?keep=yes&${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}`,
            hash: '#section',
        },
        history: {
            state: { ouroLayers: 1 },
            replaceState: (s, _t, u) => {
                replaced.push({ s, u });
                const next = new URL(u, 'https://server.example');
                win.location.href = next.toString();
                win.location.pathname = next.pathname;
                win.location.search = next.search;
                win.location.hash = next.hash;
            },
        },
    };
    assert.equal(clearProjectBootParams(win, { resetEntryPath: true }), true);
    assert.equal(win.location.href, 'https://server.example/?keep=yes#section');

    retainProjectPermalinkAddress({ projectId: 'alpha', roomId: 12, scope: SCOPE_A }, win);
    assert.equal(replaced.length, 2);
    assert.deepEqual(replaced[1].s, { ouroLayers: 1 });
    assert.equal(
        replaced[1].u,
        `${PROJECT_ENTRY_PATH}?keep=yes&${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}`,
    );
});

test('runProjectEntryPage preserves observer mode across redirects, native setup handoff and sign-in, and keeps one primary button', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => {
        captureObserverMode({ href: 'https://server.example/?observer=0' }, { replaceState() {} });
        dom.restore();
    });

    const mountEntry = () => {
        dom.doc.body.innerHTML = `
            <main data-entry-root>
                <h1 data-entry-title></h1>
                <p data-entry-status></p>
                <div class="ui-section-actions" data-entry-actions hidden>
                    <a class="btn btn-default" href="/" data-entry-home>Open server home</a>
                    <button type="button" class="btn btn-default" data-entry-retry hidden>Try again</button>
                    <a class="btn btn-default" href="/" data-entry-setup hidden>Open setup</a>
                </div>
            </main>
        `;
    };

    // 1. Setup required (200) links Open setup to native root '/?...' preserving intent + observer=1, and makes ONLY Open setup primary.
    mountEntry();
    const newEntryHref = `https://server.example${PROJECT_ENTRY_PATH}?${BOOT_PARAM_NEW_PROJECT}=1&observer=1`;
    const historyCalls = [];
    const winSetup = {
        location: { href: newEntryHref, origin: 'https://server.example', host: 'server.example', replace() {} },
        history: { state: null, replaceState: (_s, _t, u) => historyCalls.push(u) },
    };
    const setupRes = await runProjectEntryPage({
        win: winSetup,
        doc: dom.doc,
        fetchImpl: async () => ({ status: 200 }),
        client: {},
        signIn: () => assert.fail('should not sign in'),
    });
    assert.equal(setupRes.ok, false);
    assert.equal(setupRes.reason, 'setup_required');
    assert.equal(ownerReads(), false, 'observer=1 must disable automatic owner reads');
    assert.equal(dom.storage.get('ouroboros.observer'), '1');
    const setupLink = dom.doc.querySelector('[data-entry-setup]');
    const retryBtn = dom.doc.querySelector('[data-entry-retry]');
    const homeLink = dom.doc.querySelector('[data-entry-home]');
    assert.equal(setupLink.hidden, false);
    assert.equal(setupLink.getAttribute('href'), `/?${BOOT_PARAM_NEW_PROJECT}=1&observer=1`);
    assert.equal(homeLink.getAttribute('href'), '/?observer=1');
    assert.equal(dom.doc.querySelectorAll('[data-entry-actions] [data-primary]').length, 1);
    assert.equal(setupLink.hasAttribute('data-primary'), true);
    assert.equal(retryBtn.hasAttribute('data-primary'), false);
    assert.equal(homeLink.hasAttribute('data-primary'), false);
    for (const control of [homeLink, retryBtn, setupLink]) {
        assert.equal(control.classList.contains('btn-default'), true);
    }

    // 2. 401 sign-in carries observer=1 through the return URL without treating it as authentication.
    mountEntry();
    const signInTargets = [];
    const authRes = await runProjectEntryPage({
        win: {
            location: { href: newEntryHref, origin: 'https://server.example', host: 'server.example', replace() {} },
            history: { state: null, replaceState() {} },
        },
        doc: dom.doc,
        fetchImpl: async () => ({ status: 401 }),
        client: {},
        signIn: (href) => signInTargets.push(href),
    });
    assert.equal(authRes.reason, 'auth_required');
    assert.equal(signInTargets.length, 1);
    assert.equal(new URL(signInTargets[0]).searchParams.get('observer'), '1');

    // 3. Successful project redirect preserves observer=1 on target URL.
    mountEntry();
    const replaced = [];
    const projLink = `${buildProjectPermalink({ origin: 'https://server.example', projectId: 'alpha', roomId: 12, scope: SCOPE_A })}&observer=1`;
    const winOk = {
        location: { href: projLink, origin: 'https://server.example', host: 'server.example', replace: (u) => replaced.push(u) },
        history: { state: null, replaceState() {} },
    };
    const okRes = await runProjectEntryPage({
        win: winOk,
        doc: dom.doc,
        fetchImpl: async () => ({ status: 204 }),
        client: { projectById: async () => ({ projects: [{ id: 'alpha', name: 'Alpha', chat_id: 12, lifecycle: 'active' }], profile_scope: SCOPE_A }) },
        signIn: () => assert.fail('should not sign in'),
    });
    assert.equal(okRes.ok, true);
    assert.equal(
        replaced[0],
        `https://server.example/?${BOOT_PARAM_PROJECT}=alpha&${BOOT_PARAM_ROOM}=12&${BOOT_PARAM_SCOPE}=${SCOPE_A}&observer=1`,
    );

    // 4. Terminal invalid link hides retry/setup and makes ONLY Open server home primary.
    captureObserverMode({ href: 'https://server.example/?observer=0' }, { replaceState() {} });
    mountEntry();
    const winBad = {
        location: { href: `https://server.example${PROJECT_ENTRY_PATH}`, origin: 'https://server.example', host: 'server.example', replace() {} },
        history: { state: null, replaceState() {} },
    };
    const badRes = await runProjectEntryPage({ win: winBad, doc: dom.doc, fetchImpl: async () => ({ status: 204 }) });
    assert.equal(badRes.reason, 'missing_intent');
    assert.equal(dom.doc.querySelector('[data-entry-retry]').hidden, true);
    assert.equal(dom.doc.querySelector('[data-entry-setup]').hidden, true);
    assert.equal(dom.doc.querySelectorAll('[data-entry-actions] [data-primary]').length, 1);
    assert.equal(dom.doc.querySelector('[data-entry-home]').hasAttribute('data-primary'), true);
});

test('New project on A disclosure hides on Another server; bare origin keeps Open server primary and New project on server secondary', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    const storage = memoryStorage();
    const opened = [];
    const p = openNewProjectDialog({
        apiClient: { fsDirs: async () => ({ path: '/home', dirs: [] }) },
        storage,
        serverHost: 'alpha.example:8765',
        openDestination: async (url) => { opened.push(url); return { ok: true }; },
    });
    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    const title = dialog.querySelector('[data-np-title]');
    const context = dialog.querySelector('[data-np-server-context]');
    assert.equal(title.textContent, 'New project on alpha.example:8765');
    assert.equal(context.hidden, false);
    assert.match(context.textContent, /alpha\.example:8765/);

    // Switching to Another server clears server-A disclosure/title; bare origin keeps Open server primary and New project on server secondary.
    dialog.querySelector('[data-np-where="server"]').emit('click');
    assert.equal(title.textContent, 'New project');
    assert.equal(context.hidden, true);
    assert.equal(dialog.querySelector('[data-np-local]').hidden, true);
    assert.equal(dialog.querySelectorAll('.ui-modal-actions [data-primary]').length, 1);
    assert.equal(dialog.querySelector('[data-sp-primary]').hasAttribute('data-primary'), true);
    assert.match(dialog.querySelector('[data-sp-primary]').textContent, /Open server/);
    assert.equal(dialog.querySelector('[data-sp-secondary]').hasAttribute('data-primary'), false);
    assert.match(dialog.querySelector('[data-sp-secondary]').textContent, /New project on server/);
    for (const btn of dialog.querySelectorAll('.ui-modal-actions button')) {
        assert.equal(btn.classList.contains('btn-default'), true);
    }

    // Pasting a scoped project permalink makes Reopen project primary and Save secondary.
    const permalink = buildProjectPermalink({ origin: 'https://beta.example', projectId: 'job', roomId: 12, scope: SCOPE_A });
    dialog.querySelector('[data-sp-input]').value = permalink;
    dialog.querySelector('[data-sp-input]').emit('input');
    assert.match(dialog.querySelector('[data-sp-primary]').textContent, /Reopen project/);
    assert.equal(dialog.querySelector('[data-sp-primary]').hasAttribute('data-primary'), true);
    assert.equal(dialog.querySelector('[data-sp-secondary]').textContent, 'Save');
    assert.equal(dialog.querySelector('[data-sp-secondary]').hasAttribute('data-primary'), false);

    // Bare origin primary click opens '/' (compatible with older servers).
    dialog.querySelector('[data-sp-input]').value = 'https://beta.example';
    dialog.querySelector('[data-sp-input]').emit('input');
    assert.match(dialog.querySelector('[data-sp-primary]').textContent, /Open server/);

    // Switching back to This server restores the server-A title and disclosure, with native Create project sole primary.
    dialog.querySelector('[data-np-where="local"]').emit('click');
    assert.equal(title.textContent, 'New project on alpha.example:8765');
    assert.equal(context.hidden, false);
    assert.equal(dialog.querySelectorAll('.ui-modal-actions [data-primary]').length, 1);
    assert.equal(dialog.querySelector('[data-np-create]').hasAttribute('data-primary'), true);

    // Switch back to server mode and click primary Open server -> opens root '/'.
    dialog.querySelector('[data-np-where="server"]').emit('click');
    dialog.querySelector('[data-sp-primary]').emit('click');
    assert.equal(await p, null);
    assert.deepEqual(opened, ['https://beta.example/']);
});

test('non-English i18n translates host-parameterized entry and dialog strings without leaking user hosts to misses', async (t) => {
    setMissTransport(() => Promise.resolve({ ok: true }));
    applyPayload({
        language: 'ru',
        english: false,
        revision: 42,
        entries: {
            'Checking {host}…': { text: 'Проверяем {host}…' },
            'Project “{name}” was not found on this server.': { text: 'Проект «{name}» не найден на этом сервере.' },
            'New project on {host}': { text: 'Новый проект на {host}' },
            'This project will be created on {host}. Files, tasks and history stay on this server, not on another device.': {
                text: 'Проект будет создан на {host}. Файлы, задачи и история останутся на этом сервере.',
            },
            'Project · {host}': { text: 'Проект · {host}' },
            'Server · {host}': { text: 'Сервер · {host}' },
        },
    });
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => {
        dom.restore();
        applyPayload({ language: '', english: true, revision: 0, entries: {} });
    });

    // 1. Entry page parameterized status translates without leaking host or project id.
    dom.doc.body.innerHTML = `
        <main data-entry-root>
            <h1 data-entry-title></h1>
            <p data-entry-status></p>
            <div class="ui-section-actions" data-entry-actions hidden>
                <a class="btn btn-default" href="/" data-entry-home>Open server home</a>
                <button type="button" class="btn btn-default" data-entry-retry hidden>Try again</button>
                <a class="btn btn-default" href="/" data-entry-setup hidden>Open setup</a>
            </div>
        </main>
    `;
    let seenChecking = '';
    const link = buildProjectPermalink({ origin: 'https://private-box.example', projectId: 'secret_proj', roomId: 12, scope: SCOPE_A });
    await runProjectEntryPage({
        win: { location: { href: link, origin: 'https://private-box.example', host: 'private-box.example', replace() {} }, history: { state: null, replaceState() {} } },
        doc: dom.doc,
        fetchImpl: async () => {
            seenChecking = dom.doc.querySelector('[data-entry-status]').textContent;
            return { status: 204 };
        },
        client: { projectById: async () => ({ projects: [], profile_scope: SCOPE_A }) },
    });
    assert.equal(seenChecking, 'Проверяем private-box.example…');
    assert.equal(dom.doc.querySelector('[data-entry-status]').textContent, 'Проект «secret_proj» не найден на этом сервере.');
    assert.ok(dom.doc.querySelector('[data-entry-status]').hasAttribute('data-i18n-fmt'));

    // 2. New project dialog translates host-parameterized title, context, and saved-row meta using .ui-row.
    const storage = memoryStorage();
    saveDestination({ input: link, label: 'Night job' }, { storage });
    const p = openNewProjectDialog({
        apiClient: {},
        storage,
        serverHost: 'private-box.example',
        openDestination: async () => ({ ok: true }),
    });
    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    assert.equal(dialog.querySelector('[data-np-title]').textContent, 'Новый проект на private-box.example');
    assert.match(dialog.querySelector('[data-np-server-context]').textContent, /Проект будет создан на private-box\.example/);
    dialog.querySelector('[data-np-where="server"]').emit('click');
    const row = dialog.querySelector('.ui-row[data-sp-entry-key]');
    assert.ok(row, 'saved destination reuses .ui-row');
    assert.equal(row.querySelector('.ui-row-meta').textContent, 'Проект · private-box.example');
    dialog.querySelector('[data-np-cancel]').emit('click');
    assert.equal(await p, null);

    const leaked = pendingMisses().filter((key) => key.includes('private-box.example') || key.includes('secret_proj'));
    assert.deepEqual(leaked, [], `user-supplied host/project must never leak to i18n misses: ${leaked}`);
});

test('readProjectForEntry aborts an open error dialog cleanly when superseded', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    const intent = { kind: 'project', projectId: 'alpha', roomId: 12, scope: SCOPE_A };
    const abort = new AbortController();
    let current = true;
    const win = {
        location: { href: `https://server.example/?${BOOT_PARAM_PROJECT}=alpha`, pathname: '/', search: `?${BOOT_PARAM_PROJECT}=alpha` },
        history: { state: null, replaceState: (_s, _t, u) => { win.location.href = new URL(u, 'https://server.example').toString(); } },
    };
    const pending = readProjectForEntry(intent, {
        apiClient: { projectById: async () => ({ projects: [], profile_scope: SCOPE_A }) },
        ws: {},
        isCurrent: () => current,
        signal: abort.signal,
        win,
        doc: dom.doc,
    });
    await new Promise((resolve) => setImmediate(resolve));
    assert.ok(dom.doc.body.querySelector('.confirm-dialog'), 'error dialog opens on lookup failure');
    current = false;
    abort.abort();
    assert.equal(await pending, null);
    assert.equal(dom.doc.body.querySelector('.confirm-dialog'), null, 'superseded error dialog closes cleanly');
});

test('openServerDestination routes to macOS in-app view when supported, preserves external on other clients, and never downgrades refusals', async () => {
    const inAppCalls = [];
    const extCalls = [];
    const macWin = {
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: true }),
                open_server_view: async (url, label) => {
                    inAppCalls.push({ url, label });
                    return { ok: true, origin: 'http://127.0.0.1:18421', url, label };
                },
            },
        },
    };
    assert.equal(await detectInAppServerView({ win: macWin }), true);
    const opened = await openServerDestination('http://127.0.0.1:18421/', {
        win: macWin,
        label: 'Lab VPS',
        openExternal: async (url) => { extCalls.push(url); return { ok: true }; },
    });
    assert.equal(opened.ok, true);
    assert.equal(opened.inApp, true);
    assert.deepEqual(inAppCalls, [{ url: 'http://127.0.0.1:18421/', label: 'Lab VPS' }]);
    assert.deepEqual(extCalls, [], 'macOS in-app view must not launch an external browser');

    // Explicit security refusal from macOS bridge must stay an error and NEVER fall back to external browser.
    const refusingWin = {
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: true }),
                open_server_view: async () => ({ ok: false, reason: 'local_origin', error: 'That address is this local Ouroboros app.' }),
            },
        },
    };
    const refused = await openServerDestination('http://127.0.0.1:8765/', {
        win: refusingWin,
        openExternal: async (url) => { extCalls.push(url); return { ok: true }; },
    });
    assert.equal(refused.ok, false);
    assert.equal(refused.inApp, true);
    assert.equal(refused.reason, 'local_origin');
    assert.deepEqual(extCalls, [], 'refused local origin must not fall back to external browser');

    // Windows/Linux desktop shell reports in_app_server_view: {supported: false} -> preserves default external handling.
    const winDesktop = {
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: { supported: false, ready: false, reason: 'not_macos' } }),
                open_server_view: async () => ({ ok: false, unsupported: true }),
            },
        },
    };
    assert.equal((await readInAppServerViewState({ win: winDesktop })).state, 'unsupported');
    assert.equal(await detectInAppServerView({ win: winDesktop }), false);
    const extDesktop = await openServerDestination('https://vps.example/', {
        win: winDesktop,
        openExternal: async (url) => { extCalls.push(url); return { ok: true, native: true }; },
    });
    assert.equal(extDesktop.ok, true);
    assert.deepEqual(extCalls, ['https://vps.example/']);

    // macOS supported but temporarily unavailable -> MUST NOT silently open external browser!
    const macUnavailable = {
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: { supported: true, ready: false, reason: 'not_ready' } }),
                open_server_view: async () => ({ ok: false, unsupported: false, unavailable: true, error: 'Temporarily unavailable.' }),
            },
        },
    };
    assert.equal((await readInAppServerViewState({ win: macUnavailable })).state, 'unavailable');
    const unavailRes = await openServerDestination('https://vps.example/', {
        win: macUnavailable,
        openExternal: async (url) => { extCalls.push(url); return { ok: true }; },
    });
    assert.equal(unavailRes.ok, false);
    assert.equal(unavailRes.inApp, true);
    assert.deepEqual(extCalls, ['https://vps.example/'], 'temporarily unavailable macOS view must not open external browser');

    // Bridge error during capability/open on a shell exposing open_server_view -> MUST NOT silently open external browser!
    const macBroken = {
        pywebview: {
            api: {
                shell_info: async () => { throw new Error('ipc timeout'); },
                open_server_view: async () => { throw new Error('bridge busy'); },
            },
        },
    };
    assert.equal((await readInAppServerViewState({ win: macBroken })).state, 'unknown');
    const brokenRes = await openServerDestination('https://vps.example/', {
        win: macBroken,
        openExternal: async (url) => { extCalls.push(url); return { ok: true }; },
    });
    assert.equal(brokenRes.ok, false);
    assert.equal(brokenRes.inApp, true);
    assert.equal(brokenRes.reason, 'bridge_error');
    assert.deepEqual(extCalls, ['https://vps.example/'], 'bridge error must not silently launch external browser');

    // Older launcher / plain browser without open_server_view -> preserves default external handling.
    assert.equal((await readInAppServerViewState({ win: {} })).state, 'none');
    assert.equal(await detectInAppServerView({ win: {} }), false);
    const extBrowser = await openServerDestination('https://vps2.example/', {
        win: {},
        openExternal: async (url) => { extCalls.push(url); return { ok: true, host: 'browser' }; },
    });
    assert.equal(extBrowser.ok, true);
    assert.deepEqual(extCalls, ['https://vps.example/', 'https://vps2.example/']);
});

test('New project Another server reflects in-app macOS mode, passes label, and keeps error visible on refusal', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    const storage = memoryStorage();
    saveDestination({ input: 'http://127.0.0.1:18421', label: 'Lab Box' }, { storage });

    const opened = [];
    let nextOutcome = { ok: false, inApp: true, error: 'That address is this local Ouroboros app.' };
    const p = openNewProjectDialog({
        apiClient: {},
        storage,
        inAppServerView: true,
        initialLocation: 'server',
        openDestination: async (url, opts) => {
            opened.push({ url, label: opts?.label });
            return nextOutcome;
        },
    });
    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    assert.equal(dialog.querySelector('[data-np-server]').hidden, false, 'initialLocation=server opens Another server directly');
    assert.match(dialog.querySelector('[data-sp-help]').textContent, /Opens inside this app in an isolated view/);
    assert.equal(dialog.querySelector('[data-sp-primary] svg'), null, 'in-app mode omits external-window arrow glyph');

    // Click saved Open row -> receives refusal inline, dialog stays open.
    dialog.querySelector('[data-sp-row-open]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(opened, [{ url: 'http://127.0.0.1:18421/', label: 'Lab Box' }]);
    assert.match(dialog.querySelector('[data-sp-error]').textContent, /local Ouroboros app/);
    assert.ok(dom.doc.body.querySelector('[role="dialog"]'), 'dialog remains open on refusal');

    // Succeeding in-app open closes dialog cleanly.
    nextOutcome = { ok: true, inApp: true };
    dialog.querySelector('[data-sp-row-open]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(await p, null);
});

test('readInAppServerViewState and openServerDestination respect desktop_shell pending before pywebview API injection', async () => {
    let browserOpens = 0;
    let clipboardWrites = 0;
    const toasts = [];
    const fakeDoc = { execCommand: () => { clipboardWrites += 1; return true; } };

    // 1. pywebview object exists before .api is attached -> pending; never launches browser or copies link.
    const unattachedWin = {
        pywebview: {},
        open: () => { browserOpens += 1; return null; },
        navigator: { clipboard: { writeText: async () => { clipboardWrites += 1; } } },
    };
    assert.equal((await readInAppServerViewState({ win: unattachedWin })).state, 'pending');
    assert.equal(await detectInAppServerView({ win: unattachedWin }), false);
    const pending1 = await openServerDestination('https://vps.example/', {
        win: unattachedWin,
        doc: fakeDoc,
        toast: (msg) => toasts.push(msg),
    });
    assert.equal(pending1.ok, false);
    assert.equal(pending1.pending, true);
    assert.equal(pending1.degraded, undefined);
    assert.equal(browserOpens, 0, 'pending bridge must not call window.open');
    assert.equal(clipboardWrites, 0, 'pending bridge must not copy link');

    // 2. pywebview.api exists as empty {} before pywebviewready -> pending; never falls back to copy-link.
    const emptyApiWin = {
        pywebview: { api: {} },
        open: () => { browserOpens += 1; return null; },
        navigator: { clipboard: { writeText: async () => { clipboardWrites += 1; } } },
    };
    assert.equal((await readInAppServerViewState({ win: emptyApiWin })).state, 'pending');
    const pending2 = await openServerDestination('https://vps.example/', {
        win: emptyApiWin,
        doc: fakeDoc,
        toast: (msg) => toasts.push(msg),
    });
    assert.equal(pending2.ok, false);
    assert.equal(pending2.pending, true);
    assert.equal(pending2.degraded, undefined);
    assert.equal(browserOpens, 0);
    assert.equal(clipboardWrites, 0);
    assert.deepEqual(toasts, []);

    // 3. After pywebviewready on an older launcher without open_server_view -> unsupported, deliberate external path.
    const extCalls = [];
    assert.equal((await readInAppServerViewState({ win: emptyApiWin, ready: true })).state, 'unsupported');
    const olderEmpty = await openServerDestination('https://vps.example/', {
        win: emptyApiWin,
        ready: true,
        openExternal: async (url) => { extCalls.push(url); return { ok: false, native: true, degraded: 'copy-link' }; },
    });
    assert.equal(olderEmpty.degraded, 'copy-link');
    assert.deepEqual(extCalls, ['https://vps.example/']);

    // 4. Older desktop shell with injected methods (shell_info without in_app_server_view, no open_server_view) -> deliberate external.
    const olderWin = {
        pywebview: {
            api: {
                shell_info: async () => ({ shell_version: '7.7.0' }),
                open_external_url: async (url) => { extCalls.push(`native:${url}`); return { ok: true }; },
            },
        },
    };
    assert.equal((await readInAppServerViewState({ win: olderWin })).state, 'unsupported');
    const olderRes = await openServerDestination('https://older.example/', { win: olderWin, doc: fakeDoc, toast: () => {} });
    assert.equal(olderRes.ok, true);
    assert.equal(olderRes.native, true);
    assert.deepEqual(extCalls, ['https://vps.example/', 'native:https://older.example/']);
});

test('New project Another server avoids duplicating unlabeled hosts and stays fail-closed while pywebview is pending', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());

    let browserOpens = 0;
    let clipboardWrites = 0;
    const inAppOpens = [];
    globalThis.window.pywebview = { api: {} };
    globalThis.window.open = () => { browserOpens += 1; return null; };
    globalThis.window.navigator = { clipboard: { writeText: async () => { clipboardWrites += 1; } } };

    const storage = memoryStorage();
    saveDestination({ input: 'http://127.0.0.1:18421', label: '' }, { storage, now: () => 10 });
    saveDestination({ input: 'https://labeled.example', label: 'Main VPS' }, { storage, now: () => 20 });

    const p = openNewProjectDialog({
        apiClient: {},
        storage,
        initialLocation: 'server',
    });
    await new Promise((resolve) => setImmediate(resolve));

    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    const rows = dialog.querySelectorAll('.ui-row[data-sp-entry-key]');
    assert.equal(rows.length, 2);
    assert.equal(rows[0].querySelector('.ui-row-title').textContent, 'Main VPS');
    assert.equal(rows[0].querySelector('.ui-row-meta').textContent, 'Server · labeled.example');
    assert.equal(rows[1].querySelector('.ui-row-title').textContent, '127.0.0.1:18421');
    assert.equal(rows[1].querySelector('.ui-row-meta').textContent, 'Server', 'unlabeled server meta omits duplicate host');

    // Early click before pywebviewready must not launch external browser or trigger copy-link fallback.
    rows[1].querySelector('[data-sp-row-open]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(browserOpens, 0);
    assert.equal(clipboardWrites, 0);
    assert.match(dialog.querySelector('[data-sp-error]').textContent, /starting up/i);
    assert.doesNotMatch(dialog.querySelector('[data-sp-error]').textContent, /Link copied/i);
    assert.ok(dom.doc.body.querySelector('[role="dialog"]'), 'dialog stays open while bridge is pending');

    // Once pywebviewready fires with macOS in-app support, the same button opens in-app and closes the dialog.
    globalThis.window.pywebview.api = {
        shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
        open_server_view: async (url, label) => {
            inAppOpens.push({ url, label });
            return { ok: true, origin: 'http://127.0.0.1:18421', host: '127.0.0.1:18421', entry_url: url, label };
        },
    };
    globalThis.window.emit('pywebviewready');
    await new Promise((resolve) => setImmediate(resolve));
    assert.match(dialog.querySelector('[data-sp-help]').textContent, /Opens inside this app in an isolated view/);

    dialog.querySelectorAll('.ui-row[data-sp-entry-key]')[1].querySelector('[data-sp-row-open]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(await p, null);
    assert.deepEqual(inAppOpens, [{ url: 'http://127.0.0.1:18421/', label: '' }]);
    assert.equal(browserOpens, 0);
    assert.equal(clipboardWrites, 0);
});

function makeTestWin(extra = {}) {
    const listeners = new Map();
    return {
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
        },
        removeEventListener(type, fn) {
            listeners.get(type)?.delete(fn);
        },
        emit(type, event = {}) {
            for (const fn of [...(listeners.get(type) || [])]) fn(event);
        },
        ...extra,
    };
}

test('projectEngineDestinations gates loopback engine links strictly on established native same-host capability while allowing HTTPS everywhere', async () => {
    assert.deepEqual(
        checkOriginReachabilityOnClient('http://127.0.0.1:19443', { sameHostNativeApp: false }),
        { reachable: false, reason: 'native_shell_required', error: '', loopback: true, origin: 'http://127.0.0.1:19443', host: '127.0.0.1:19443' },
    );
    assert.equal(checkOriginReachabilityOnClient('http://127.0.0.1:19443', { sameHostNativeApp: true }).reachable, true);
    assert.equal(checkOriginReachabilityOnClient('https://vps.example', { sameHostNativeApp: false }).reachable, true);

    const computers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'vps', label: 'Lab VPS', enabled: true, trusted: true, ui_origin: 'http://127.0.0.1:19443', ui_binding: '1111111111111111' },
            { name: 'cloud', label: 'Cloud Box', enabled: true, trusted: true, ui_origin: 'https://cloud.example', ui_binding: '2222222222222222' },
            { name: 'ssh-only', label: 'SSH Only', enabled: true, trusted: true },
        ],
    };
    const inNativeApp = projectEngineDestinations(computers, { sameHostNativeApp: true });
    assert.deepEqual(inNativeApp.map((e) => [e.engineName, e.linked, e.reachable, e.binding]), [
        ['vps', true, true, '1111111111111111'],
        ['cloud', true, true, '2222222222222222'],
        ['ssh-only', false, false, ''],
    ]);
    const inBrowser = projectEngineDestinations(computers, { sameHostNativeApp: false });
    assert.deepEqual(inBrowser.map((e) => [e.engineName, e.linked, e.reachable, e.unreachableReason]), [
        ['vps', true, false, 'native_shell_required'],
        ['cloud', true, true, ''],
        ['ssh-only', false, false, ''],
    ]);

    // requireInApp: true refuses to downgrade a host-only loopback open to external browser even on localhost.
    let externalOpens = 0;
    const localhostBrowser = makeTestWin({ location: { hostname: '127.0.0.1' } });
    const refusedBrowser = await openServerDestination('http://127.0.0.1:19443/', {
        win: localhostBrowser,
        requireInApp: true,
        openExternal: () => { externalOpens += 1; return {}; },
    });
    assert.equal(refusedBrowser.ok, false);
    assert.equal(refusedBrowser.reason, 'native_shell_required');
    assert.equal(externalOpens, 0);

    // Unsupported or failed shell_info also refuses without downgrading to external browser.
    const failedShellWin = makeTestWin({
        location: { hostname: 'localhost' },
        pywebview: { api: { shell_info: async () => { throw new Error('bridge error'); } } },
    });
    const refusedFailed = await openServerDestination('http://127.0.0.1:19443/', {
        win: failedShellWin,
        requireInApp: true,
        openExternal: () => { externalOpens += 1; return {}; },
    });
    assert.equal(refusedFailed.ok, false);
    assert.equal(externalOpens, 0);
});

test('New project Where populates reactively on cold open, links to Settings without a duplicate editor, and gates loopback on normal localhost browsers', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    let pushComputers = null;
    const settingsOpened = [];
    const localhostBrowser = makeTestWin({ location: { hostname: '127.0.0.1' } });
    const p = openNewProjectDialog({
        apiClient: {},
        storage: memoryStorage(),
        computers: null, // cold open before /api/state arrives
        win: localhostBrowser,
        subscribeComputers: (cb) => {
            pushComputers = cb;
            return () => { pushComputers = null; };
        },
        openEngineSettings: (name) => { settingsOpened.push(name); },
    });

    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    assert.deepEqual(dialog.querySelectorAll('[data-np-where]').map((b) => b.dataset.npWhere), ['local', 'server']);

    // Sequenced /api/state arrives while modal is open -> Where updates reactively without timers.
    pushComputers({
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'vps', label: 'Lab VPS', enabled: true, trusted: true, ui_origin: 'http://127.0.0.1:19443', ui_binding: 'aaaaaaaaaaaaaaaa' },
            { name: 'gpu', label: 'GPU Node', enabled: true, trusted: true },
        ],
    });
    assert.deepEqual(dialog.querySelectorAll('[data-np-where]').map((b) => b.dataset.npWhere), ['local', 'engine:vps', 'engine:gpu', 'server']);
    assert.equal(dialog.querySelector('[data-np-local]').hidden, false, 'defaults to This computer');

    // Normal browser on localhost (no native desktop shell) cannot open host-local loopback engine link.
    dialog.querySelector('[data-np-location]').emit('keydown', { key: 'ArrowRight' });
    assert.equal(dialog.querySelector('[data-np-engine]').hidden, false);
    assert.match(dialog.querySelector('[data-np-engine-locality]').textContent, /127\.0\.0\.1:19443.*desktop app/);
    assert.equal(dialog.querySelector('[data-sp-primary]').hidden, true);
    assert.equal(dialog.querySelector('[data-sp-secondary]').hidden, true);
    assert.equal(dialog.querySelector('[data-np-engine-settings]').textContent, 'Change in Settings');

    // Unlinked SSH engine explains SSH-only state, has no duplicate URL editor, and links directly to Settings.
    dialog.querySelector('[data-np-where="engine:gpu"]').emit('click');
    assert.match(dialog.querySelector('[data-np-engine-lead]').textContent, /GPU Node is configured as an SSH Claudexor engine/);
    assert.equal(dialog.querySelector('[data-np-engine] input'), null, 'no duplicate inline URL editor in New project');
    assert.equal(dialog.querySelector('[data-sp-primary]').hidden, true);
    assert.equal(dialog.querySelector('[data-sp-secondary]').hidden, true);
    dialog.querySelector('[data-np-engine-settings]').emit('click');
    assert.equal(await p, null);
    assert.deepEqual(settingsOpened, ['gpu']);
    assert.equal(pushComputers, null, 'unsubscribed on dialog close');
});

test('New project opens loopback engine only after established native shell capability and refuses stale clicks against refreshed /api/state', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    const opened = [];
    const shellWin = makeTestWin({
        location: { hostname: '127.0.0.1' },
        pywebview: {}, // pending: shell object present, api not ready yet
    });
    const initialComputers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'vps', label: 'Lab VPS', enabled: true, trusted: true, ui_origin: 'http://127.0.0.1:19443', ui_binding: '1111111111111111' },
        ],
    };
    let freshComputers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'vps', label: 'Lab VPS', enabled: true, trusted: true, ui_origin: 'http://127.0.0.1:19443', ui_binding: '2222222222222222' },
        ],
    };
    const p = openNewProjectDialog({
        apiClient: {},
        storage: memoryStorage(),
        computers: initialComputers,
        win: shellWin,
        refreshComputers: async () => freshComputers,
        openDestination: async (url, opts) => {
            opened.push({ url, label: opts?.label, requireInApp: opts?.requireInApp });
            return { ok: true, inApp: true };
        },
    });
    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    dialog.querySelector('[data-np-where="engine:vps"]').emit('click');
    // Pending shell must NOT offer loopback open buttons yet.
    assert.equal(dialog.querySelector('[data-sp-primary]').hidden, true);

    // Once native shell proves in_app_server_view supported, loopback engine becomes openable.
    shellWin.pywebview.api = {
        shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
        open_server_view: async () => ({ ok: true }),
    };
    shellWin.emit('pywebviewready');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(dialog.querySelector('[data-sp-primary]').hidden, false);
    assert.match(dialog.querySelector('[data-sp-primary]').textContent, /Open server/);
    assert.match(dialog.querySelector('[data-sp-secondary]').textContent, /New project on server/);

    // Stale click guard: refreshComputers reports a changed ui_binding -> refuses without opening and re-enables buttons.
    const primaryBtn = dialog.querySelector('[data-sp-primary]');
    const secondaryBtn = dialog.querySelector('[data-sp-secondary]');
    primaryBtn.click();
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(opened.length, 0);
    assert.match(dialog.querySelector('[data-np-engine-error]').textContent, /configuration changed/i);
    assert.equal(primaryBtn.disabled, false, 'Open server button must be re-enabled after changed binding');
    assert.equal(secondaryBtn.disabled, false, 'New project on server button must be re-enabled after changed binding');

    // Now the dialog holds the refreshed binding -> real .click() verifies cleanly and opens with requireInApp: true.
    primaryBtn.click();
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(await p, null);
    assert.deepEqual(opened, [{ url: 'http://127.0.0.1:19443/', label: 'Lab VPS', requireInApp: true }]);
});

test('New project blocks loopback on failed shell, keeps HTTPS openable everywhere, and keeps engine labels i18n-safe', async (t) => {
    setMissTransport(() => Promise.resolve({ ok: true }));
    applyPayload({
        language: 'ru',
        english: false,
        revision: 43,
        entries: {
            '{host} is a host-local tunnel address and can only open inside the Ouroboros desktop app on {computer}. Open it there, or set an https:// address in Settings.': {
                text: '{host} — локальный туннель на {computer}, открыть можно только в приложении Ouroboros.',
            },
        },
    });
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => {
        dom.restore();
        applyPayload({ language: '', english: true, revision: 0, entries: {} });
    });

    const opened = [];
    const failedShellWin = makeTestWin({
        location: { hostname: 'localhost' },
        pywebview: { api: { shell_info: async () => { throw new Error('shell unavailable'); } } },
    });
    const computers = {
        this_computer: 'Mac Studio',
        engines: [
            { name: 'vps', label: 'Private Box', enabled: true, trusted: true, ui_origin: 'http://127.0.0.1:19443', ui_binding: 'aaaaaaaaaaaaaaaa' },
            { name: 'cloud', label: 'Cloud HTTPS', enabled: true, trusted: true, ui_origin: 'https://cloud.example', ui_binding: 'bbbbbbbbbbbbbbbb' },
        ],
    };
    const p = openNewProjectDialog({
        apiClient: {},
        storage: memoryStorage(),
        computers,
        win: failedShellWin,
        refreshComputers: async () => computers,
        openDestination: async (url, opts) => { opened.push({ url, label: opts?.label, requireInApp: opts?.requireInApp }); return { ok: true }; },
    });
    await new Promise((resolve) => setImmediate(resolve));
    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    dialog.querySelector('[data-np-where="engine:vps"]').emit('click');
    assert.match(dialog.querySelector('[data-np-engine-locality]').textContent, /127\.0\.0\.1:19443.*Mac Studio/);
    assert.equal(dialog.querySelector('[data-sp-primary]').hidden, true, 'loopback link is not openable when shell probe failed');
    assert.equal(dialog.querySelector('[data-sp-secondary]').hidden, true);

    // HTTPS engine remains openable from the same client without requireInApp.
    dialog.querySelector('[data-np-where="engine:cloud"]').emit('click');
    assert.equal(dialog.querySelector('[data-sp-primary]').hidden, false);
    dialog.querySelector('[data-sp-primary]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(await p, null);
    assert.deepEqual(opened, [{ url: 'https://cloud.example/', label: 'Cloud HTTPS', requireInApp: false }]);

    const leaked = pendingMisses().filter((key) => key.includes('Private Box') || key.includes('127.0.0.1:19443') || key.includes('Mac Studio'));
    assert.deepEqual(leaked, [], `engine labels/hosts must not leak to i18n misses: ${leaked}`);
});

test('New project skips DOM replacement on unchanged periodic state snapshots and warns inline when a selected engine is removed', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    let pushComputers = null;
    const computers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'cloud', label: 'Cloud Box', enabled: true, trusted: true, ui_origin: 'https://cloud.example', ui_binding: 'aaaaaaaaaaaaaaaa' },
        ],
    };
    const p = openNewProjectDialog({
        apiClient: {},
        storage: memoryStorage(),
        computers,
        win: makeTestWin({ location: { hostname: '127.0.0.1' } }),
        subscribeComputers: (cb) => {
            pushComputers = cb;
            return () => { pushComputers = null; };
        },
        refreshComputers: async () => null, // trigger an inline engine error to verify it survives unchanged snapshots
    });

    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    const cloudBtn = dialog.querySelector('[data-np-where="engine:cloud"]');
    cloudBtn.emit('click');
    cloudBtn.focus();
    dialog.querySelector('[data-sp-primary]').emit('click');
    await new Promise((resolve) => setImmediate(resolve));
    const errorEl = dialog.querySelector('[data-np-engine-error]');
    assert.match(errorEl.textContent, /Could not verify/);
    assert.strictEqual(dom.doc.activeElement, cloudBtn);

    // Identical periodic /api/state snapshot must NOT replace radio nodes, drop focus, or clear the live engine error.
    pushComputers({
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'cloud', label: 'Cloud Box', enabled: true, trusted: true, ui_origin: 'https://cloud.example', ui_binding: 'aaaaaaaaaaaaaaaa' },
        ],
    });
    assert.strictEqual(dialog.querySelector('[data-np-where="engine:cloud"]'), cloudBtn);
    assert.strictEqual(dom.doc.activeElement, cloudBtn);
    assert.strictEqual(dialog.querySelector('[data-np-engine-error]'), errorEl);
    assert.match(errorEl.textContent, /Could not verify/);

    // Removing the selected engine switches to local, moves focus cleanly to the active radio, and surfaces a clear inline warning.
    pushComputers({ this_computer: 'MacBook Pro', engines: [] });
    const localBtn = dialog.querySelector('[data-np-where="local"]');
    assert.equal(dialog.querySelector('[data-np-local]').hidden, false);
    assert.match(dialog.querySelector('[data-np-error]').textContent, /Cloud Box was removed/);
    assert.strictEqual(dom.doc.activeElement, localBtn, 'focus moves to the local radio instead of falling off the deleted radio');
    assert.equal(dom.doc.activeElement.isConnected, true);
    assert.equal(localBtn.getAttribute('aria-checked'), 'true');
    assert.equal(localBtn.getAttribute('tabindex'), '0');
    assert.deepEqual(
        dialog.querySelectorAll('[data-np-location] .ui-segment.active').map((el) => el.dataset.npWhere),
        ['local'],
        'strictly one segment is active after engine removal',
    );

    dialog.querySelector('[data-np-cancel]').click();
    assert.equal(await p, null);
});

test('New project cancels a pending engine open if the user switches destination while refreshComputers is awaiting', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    t.after(() => dom.restore());

    let resolveRefresh = null;
    const opened = [];
    const computers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'alpha', label: 'Alpha Box', enabled: true, trusted: true, ui_origin: 'https://alpha.example', ui_binding: '1111111111111111' },
            { name: 'beta', label: 'Beta Box', enabled: true, trusted: true, ui_origin: 'https://beta.example', ui_binding: '2222222222222222' },
        ],
    };
    const p = openNewProjectDialog({
        apiClient: {},
        storage: memoryStorage(),
        computers,
        win: makeTestWin({ location: { hostname: '127.0.0.1' } }),
        refreshComputers: () => new Promise((resolve) => { resolveRefresh = resolve; }),
        openDestination: async (url, opts) => {
            opened.push({ url, label: opts?.label });
            return { ok: true };
        },
    });

    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    dialog.querySelector('[data-np-where="engine:alpha"]').emit('click');
    dialog.querySelector('[data-sp-primary]').emit('click');
    assert.equal(typeof resolveRefresh, 'function', 'refreshComputers started');

    // User switches to Beta (and could equally switch to local) while Alpha's refresh is in flight.
    dialog.querySelector('[data-np-where="engine:beta"]').emit('click');
    assert.equal(dialog.querySelector('[data-sp-primary]').disabled, false, 'newly selected engine is not left disabled');

    // Alpha's earlier refresh resolves -> must NOT navigate to Alpha or close the dialog.
    resolveRefresh(computers);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(opened.length, 0);
    assert.equal(dialog.querySelector('.new-project-engine-name').textContent, 'Beta Box');

    dialog.querySelector('[data-np-cancel]').click();
    assert.equal(await p, null);
});

test('host-local loopback spellings (HTTPS localhost., *.localhost, numerical IPv4/IPv6, and canonical HTTP loopback) are gated consistently while widened plain HTTP is rejected', async () => {
    const gatedHostLocalOrigins = [
        'http://127.0.0.1:19443',
        'http://localhost:19443',
        'http://[::1]:19443',
        'https://localhost.:8443',
        'https://app.localhost:8443',
        'https://a.b.localhost.:8443',
        'https://127.1:8443',
        'https://2130706433:8443',
        'https://0x7f000001:8443',
        'https://0177.0.0.1:8443',
        'https://[0:0:0:0:0:0:0:1]:8443',
        'https://[::ffff:127.0.0.1]:8443',
    ];
    for (const origin of gatedHostLocalOrigins) {
        const normalized = normalizeServerUiUrl(origin);
        assert.equal(normalized.ok, true, `expected valid host-local origin for ${origin}`);
        assert.equal(isLoopbackOrigin(normalized.origin), true, `expected isLoopbackOrigin=true for ${origin}`);
        const inBrowser = checkOriginReachabilityOnClient(origin, { sameHostNativeApp: false });
        assert.equal(inBrowser.loopback, true, `browser loopback flag for ${origin}`);
        assert.equal(inBrowser.reachable, false, `browser must gate ${origin}`);
        assert.equal(inBrowser.reason, 'native_shell_required', `browser reason for ${origin}`);
        const inNative = checkOriginReachabilityOnClient(origin, { sameHostNativeApp: true });
        assert.equal(inNative.loopback, true, `native loopback flag for ${origin}`);
        assert.equal(inNative.reachable, true, `native shell allows ${origin}`);
    }

    // Widened plain-HTTP aliases stay rejected in both browser and native shell.
    for (const disallowedHttp of ['http://localhost.:19443', 'http://app.localhost:19443', 'http://[::ffff:127.0.0.1]:19443']) {
        assert.equal(checkOriginReachabilityOnClient(disallowedHttp, { sameHostNativeApp: false }).reason, 'invalid', disallowedHttp);
        assert.equal(checkOriginReachabilityOnClient(disallowedHttp, { sameHostNativeApp: true }).reason, 'invalid', disallowedHttp);
    }

    const computers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'dot', label: 'Dot Localhost', enabled: true, trusted: true, ui_origin: 'https://localhost.:8443', ui_binding: '1111111111111111' },
            { name: 'sub', label: 'Sub Localhost', enabled: true, trusted: true, ui_origin: 'https://app.localhost:8443', ui_binding: '2222222222222222' },
            { name: 'hex', label: 'Hex Loopback', enabled: true, trusted: true, ui_origin: 'https://0x7f000001:8443', ui_binding: '3333333333333333' },
            { name: 'v6m', label: 'Mapped IPv6', enabled: true, trusted: true, ui_origin: 'https://[::ffff:127.0.0.1]:8443', ui_binding: '4444444444444444' },
            { name: 'pub', label: 'Public HTTPS', enabled: true, trusted: true, ui_origin: 'https://public.example', ui_binding: '5555555555555555' },
        ],
    };
    const browserDest = projectEngineDestinations(computers, { sameHostNativeApp: false });
    assert.deepEqual(
        browserDest.map((e) => [e.engineName, e.loopback, e.reachable, e.unreachableReason]),
        [
            ['dot', true, false, 'native_shell_required'],
            ['sub', true, false, 'native_shell_required'],
            ['hex', true, false, 'native_shell_required'],
            ['v6m', true, false, 'native_shell_required'],
            ['pub', false, true, ''],
        ],
    );
    const nativeDest = projectEngineDestinations(computers, { sameHostNativeApp: true });
    assert.deepEqual(
        nativeDest.map((e) => [e.engineName, e.loopback, e.reachable]),
        [
            ['dot', true, true],
            ['sub', true, true],
            ['hex', true, true],
            ['v6m', true, true],
            ['pub', false, true],
        ],
    );

    // Browser refuses requireInApp for localhost., *.localhost, and mapped IPv6; native shell opens them in-app.
    let externalOpens = 0;
    const inAppOpened = [];
    const nativeWin = makeTestWin({
        pywebview: {
            api: {
                shell_info: async () => ({ in_app_server_view: { supported: true, ready: true, reason: '' } }),
                open_server_view: async (url, label) => {
                    inAppOpened.push({ url, label });
                    return { ok: true, origin: new URL(url).origin, entry_url: url, label };
                },
            },
        },
    });
    for (const dest of nativeDest.filter((d) => d.loopback)) {
        const refused = await openServerDestination(dest.url, {
            win: makeTestWin({ location: { hostname: 'localhost.' } }),
            requireInApp: true,
            openExternal: () => { externalOpens += 1; return { ok: true }; },
        });
        assert.equal(refused.ok, false);
        assert.equal(refused.reason, 'native_shell_required');
        const opened = await openServerDestination(dest.url, {
            win: nativeWin,
            label: dest.label,
            requireInApp: true,
            openExternal: () => { externalOpens += 1; return { ok: true }; },
        });
        assert.equal(opened.ok, true);
        assert.equal(opened.inApp, true);
    }
    assert.equal(externalOpens, 0);
    assert.equal(inAppOpened.length, 4);
});

test('New project Where .ui-segment-group highlights only the chosen wrapped radio and recovers focus when an open action hits a removed engine', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    dom.doc.querySelector = (sel) => dom.doc.body.querySelector(sel);
    const noopObserver = class { observe() {} disconnect() {} };
    dom.doc.defaultView.MutationObserver = noopObserver;
    dom.doc.defaultView.ResizeObserver = noopObserver;
    dom.doc.defaultView.matchMedia = () => ({ matches: false });
    dom.doc.defaultView.getComputedStyle = () => ({ visibility: 'visible', width: '350px', height: '76px' });
    dom.doc.defaultView.requestAnimationFrame = (fn) => { fn(); return 1; };
    dom.doc.defaultView.cancelAnimationFrame = () => {};
    t.after(() => dom.restore());

    const computers = {
        this_computer: 'MacBook Pro',
        engines: [
            { name: 'alpha', label: 'Alpha Box', enabled: true, trusted: true, ui_origin: 'https://alpha.example', ui_binding: '1111111111111111' },
            { name: 'beta', label: 'Beta Box', enabled: true, trusted: true, ui_origin: 'https://beta.example', ui_binding: '2222222222222222' },
        ],
    };
    const p = openNewProjectDialog({
        apiClient: {},
        storage: memoryStorage(),
        computers,
        win: makeTestWin({ location: { hostname: '127.0.0.1' } }),
        refreshComputers: async () => ({ this_computer: 'MacBook Pro', engines: [] }),
    });
    const dialog = dom.doc.body.querySelector('[role="dialog"]');
    const strip = dialog.querySelector('[data-np-location]');
    strip.rect = { left: 20, top: 100, width: 350, height: 76 };
    strip.clientLeft = 0;
    strip.clientTop = 0;
    const radios = strip.querySelectorAll('[data-np-where]');
    assert.equal(radios.length, 4);
    // Simulate a 390px narrow wrap: first two radios on row 1, last two on row 2.
    radios[0].rect = { left: 24, top: 104, width: 150, height: 32 }; radios[0].offsetTop = 4;
    radios[1].rect = { left: 178, top: 104, width: 150, height: 32 }; radios[1].offsetTop = 4;
    radios[2].rect = { left: 24, top: 140, width: 150, height: 32 }; radios[2].offsetTop = 40;
    radios[3].rect = { left: 178, top: 140, width: 150, height: 32 }; radios[3].offsetTop = 40;

    // Select a wrapped second-row engine radio and verify strictly one active radio + travelling fill on its box only.
    radios[2].click();
    const disposeFill = bindSegmentFill(strip);
    t.after(() => disposeFill());
    assert.deepEqual(
        strip.querySelectorAll('.ui-segment.active').map((el) => el.dataset.npWhere),
        ['engine:beta'],
    );
    assert.deepEqual(
        strip.querySelectorAll('.ui-segment[aria-checked="true"]').map((el) => el.dataset.npWhere),
        ['engine:beta'],
    );
    assert.equal(strip.style.getPropertyValue('--segment-fill-x'), '4px');
    assert.equal(strip.style.getPropertyValue('--segment-fill-y'), '40px');
    assert.equal(strip.style.getPropertyValue('--segment-fill-w'), '150px');
    assert.equal(strip.style.getPropertyValue('--segment-fill-h'), '32px');

    // Focusing Open server and clicking when refreshComputers reports the engine was removed must restore focus to the local radio.
    const primaryBtn = dialog.querySelector('[data-sp-primary]');
    primaryBtn.focus();
    primaryBtn.click();
    await new Promise((resolve) => setImmediate(resolve));
    const localBtn = dialog.querySelector('[data-np-where="local"]');
    assert.strictEqual(dom.doc.activeElement, localBtn);
    assert.equal(dom.doc.activeElement.isConnected, true);
    assert.match(dialog.querySelector('[data-np-error]').textContent, /Beta Box was removed/);

    dialog.querySelector('[data-np-cancel]').click();
    assert.equal(await p, null);
});
