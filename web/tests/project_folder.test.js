import test from 'node:test';
import assert from 'node:assert/strict';
import { openNewProjectDialog, openProjectRowMenu } from '../modules/project_create.js';
import { folderEffects, mountFolderBrowser, openProjectFolderDialog } from '../modules/project_folder.js';
import { installDomDouble } from './dom_double.js';
import { shellStack } from './helpers/shell_stack.js';

// What the Working folder… dialog says before a change is saved (web/modules/project_folder.js): work already
// running or waiting keeps its folder; only work moved into the project that has not restarted since takes the new
// default, and the sentence names that work and where its next start lands.

const view = (work, folder = '/Users/owner/gone') => ({ folder, work });
const WEEKLY = { task_id: 'weekly', name: 'Weekly defaults review', system_repo: true };
const NOTES = { task_id: 'notes', name: 'Reading notes', system_repo: false };

test('work that keeps its folder and moved work are told apart, with the address the moved work will take', () => {
    const seen = view({ observed: true, kept: 2, moved: [WEEKLY, NOTES], moved_total: 2 });
    assert.deepEqual(folderEffects(seen, 'clear'), [
        'Only the link to this folder is removed. Files, history and results stay where they are.',
        '2 tasks already running or waiting keep their folders. They are not moved.',
        "Moved here and not restarted yet: Weekly defaults review. The next start stays on Ouroboros's own repository.",
        'Moved here and not restarted yet: Reading notes. The next start gets no folder from this project and works in '
            + 'its own temporary area, even if it already ran elsewhere.',
    ]);
    // A chosen folder would take work on Ouroboros itself away from its repository: said apart, with the way to keep it.
    assert.deepEqual(folderEffects(seen, 'choose', '/Users/owner/new'), [
        '2 tasks already running or waiting keep their folders. They are not moved.',
        "Moved here and not restarted yet: Weekly defaults review. The next start would work in /Users/owner/new, not "
            + "on Ouroboros's own repository where it ran. No folder keeps it there.",
        'Moved here and not restarted yet: Reading notes. The next start works in /Users/owner/new, even if it already '
            + 'ran elsewhere.',
    ]);
    // Before a folder is selected the sentence still says where the moved work will go.
    assert.match(folderEffects(seen, 'choose')[2], /works in the folder you choose, even if/);
});

test('one task reads in the singular, and a list cut short says how many more', () => {
    const one = view({ observed: true, kept: 1, moved: [], moved_total: 0 }, '');
    assert.deepEqual(folderEffects(one, 'clear'), ['1 task already running or waiting keeps its folder. It is not moved.']);
    const many = view({ observed: true, kept: 0, moved: [NOTES, { task_id: 't2', name: '', system_repo: false }], moved_total: 5 }, '');
    assert.deepEqual(folderEffects(many, 'choose', '/new'), [
        'Moved here and not restarted yet: Reading notes, t2. The next start works in /new, even if it already ran elsewhere.',
        '3 more moved tasks are not listed; the same holds for them.',
    ]);
    assert.equal(folderEffects({ ...many, work: { ...many.work, moved_total: 3 } }, 'clear').at(-1),
        '1 more moved task is not listed; the same holds for it.');
});

test('nothing queued says nothing, and an unreadable queue is said as unknown, never as no work', () => {
    assert.deepEqual(folderEffects(view({ observed: true, kept: 0, moved: [], moved_total: 0 }, ''), 'clear'), []);
    assert.deepEqual(folderEffects(view({ observed: false, kept: 0, moved: [], moved_total: 0 }, ''), 'choose', '/new'),
        ['Running and waiting tasks could not be read, so it is unknown which of them keep their folder.']);
});

// Lifecycle only; the VM browser cases own real focus, layout, transport and the registry.
const turn = () => new Promise((resolve) => setImmediate(resolve));
const deferred = () => {
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    return { promise, resolve, reject };
};
const missing = (expected = 'before') => ({ state: 'missing', folder: '/gone', expected, actions: ['clear', 'choose'],
    work: { observed: true, kept: 0, moved: [], moved_total: 0 } });
const usable = { ...missing('after'), state: 'usable', folder: '/new', actions: [] };

test('opening another folder preserves the staged choice through superseded and failed reads', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());
    const host = dom.doc.createElement('div');
    const earlier = deferred(), latest = deferred();
    const reads = new Map([['/earlier', earlier.promise], ['/latest', latest.promise]]);
    const browser = mountFolderBrowser(host, {
        apiClient: { fsDirs: async (path) => reads.get(path) ?? { path: '/mapped', dirs: [] } },
    });
    t.after(() => browser.dispose());
    browser.show();
    await turn();
    const position = host.querySelector('[data-np-path]');
    const select = position.querySelector('button');
    select.classList.replace = () => {};
    select.emit('click');
    const address = host.querySelector('[data-np-address]');
    const open = host.querySelector('[data-np-open]');
    const pending = host.querySelector('[data-np-pending]');
    // The waiting words sit beside the caption, never inside it, so they can cover no word of its name.
    const caption = host.querySelector('label');
    assert.equal(caption.getAttribute('for'), address.id);
    assert.equal(caption.textContent, 'Folder path');
    assert.equal(pending.parentElement, caption.parentElement);
    // The path is its own left-to-right run, and the composed sentence keeps its words and its translation key.
    const chosen = host.querySelector('[data-np-selected]');
    const said = () => [chosen.textContent, chosen.querySelector('bdi')?.textContent, chosen.querySelector('bdi')?.dir];
    assert.deepEqual(said(), ['Selected folder: /mapped', '/mapped', 'ltr']);
    assert.equal(chosen.getAttribute('data-i18n-fmt'), 'Selected folder: {path}');
    assert.equal(position.querySelector('strong bdi').dir, 'ltr');
    for (const path of ['/earlier', '/latest']) {
        address.value = path;
        address.emit('input');
        open.emit('click');
    }
    earlier.resolve({ path: '/earlier', dirs: [] });
    await turn();
    assert.equal(pending.textContent, 'Opening folder…');
    assert.equal(position.querySelector('strong').textContent, '/mapped');
    assert.equal(browser.selected(), '/mapped');
    assert.deepEqual(said(), ['Selected folder: /mapped', '/mapped', 'ltr'], 'a waiting listing keeps the path to judge');
    latest.reject(Object.assign(new Error('Folder unavailable'), {
        status: 400, body: { error: 'Folder unavailable' },
    }));
    await turn();
    assert.equal(pending.textContent, '');
    // A failed open reads in the browser's own result line, not in any dialog's save line.
    const browseError = host.querySelector('[data-np-browse-error]');
    assert.equal(browseError.dataset.tone, 'danger');
    assert.match(browseError.textContent, /Folder unavailable/);
    assert.equal(browser.selected(), '/mapped');
});

test('a folder name keeps its own direction beside the Git mark', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());
    const host = dom.doc.createElement('div');
    const browser = mountFolderBrowser(host, {
        apiClient: { fsDirs: async () => ({ path: '/mapped', dirs: [{ name: 'Field notes', path: '/mapped/Field notes', is_git: true }] }) },
    });
    t.after(() => browser.dispose());
    browser.show();
    await turn();
    const row = host.querySelector('[data-np-dirs] button');
    assert.equal(row.querySelector('bdi').textContent, 'Field notes');
    assert.equal(row.textContent, 'Field notes  ⎇');
    assert.equal(row.getAttribute('aria-label'), 'Field notes (Git repository)');
});

function dialogHarness(t) {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    const create = dom.doc.createElement;
    dom.doc.createElement = (tag) => {
        const node = create(tag), append = node.append.bind(node);
        node.append = (...items) => append(...items.map((item) => typeof item === 'string' ? dom.doc.createTextNode(item) : item));
        return node;
    };
    t.after(() => dom.restore());
    const post = deferred(), reads = [], writes = [];
    const apiClient = {
        projectFolder: async (id) => { reads.push(id); return { folder: missing() }; },
        projectFolderChange: (id, body) => { writes.push([id, body]); return post.promise; },
        fsDirs: async () => ({ path: '/home', dirs: [] }),
    };
    const open = () => openProjectFolderDialog({ apiClient, project: { id: 'room', name: 'Room' } });
    const dialog = () => dom.doc.body.querySelector('[role="dialog"]');
    const save = () => {
        dialog().querySelectorAll('input').find((input) => input.value === 'clear').emit('change');
        dialog().querySelector('[data-pf-save]').emit('click');
    };
    return { ...dom, open, dialog, apiClient, post, reads, writes, save };
}

test('the New project Git consent says what the snapshot takes and what happens to an existing repository', async (t) => {
    const h = dialogHarness(t);
    const answer = openNewProjectDialog({ apiClient: h.apiClient });
    const consent = h.doc.getElementById('new-project-init-git-help');
    assert.equal(h.dialog().querySelector('[data-np-initgit]').getAttribute('aria-describedby'), consent.id);
    // What it says, not how: the snapshot's scope and author, Git ignores, Cyber Pro including secrets where other
    // modes only partially filter them, and an existing repository staying unchanged but needing its own commit.
    for (const fact of [/subfolders/i, /locally/i, /Ouroboros/, /ignore/i,
        /secrets:.*cyber pro.*include/i, /other modes.*filter only some/i,
        /existing repositor\w*.*unchanged.*must have a commit/i]) {
        assert.match(consent.textContent, fact);
    }
    h.dialog().querySelector('[data-np-cancel]').emit('click');
    assert.equal(await answer, null);
});

test('a chosen folder is saved with the path the picker showed, flagged as picked', async (t) => {
    const h = dialogHarness(t);
    const answer = h.open();
    await turn();
    h.dialog().querySelectorAll('input').find((input) => input.value === 'choose').emit('change');
    await turn();
    const select = h.dialog().querySelector('[data-np-path] button');
    select.classList.replace = () => {};
    select.emit('click');
    h.dialog().querySelector('[data-pf-save]').emit('click');
    h.post.resolve({});
    assert.equal(await answer, true);
    assert.deepEqual(h.writes, [['room', { action: 'choose', expected: 'before', path: '/home', from_picker: true }]]);
});

test('the Working folder dialog shows the registered and the chosen path as left-to-right runs', async (t) => {
    const h = dialogHarness(t);
    h.apiClient.projectFolder = async () => ({ folder: { ...missing(),
        work: { observed: true, kept: 0, moved: [NOTES], moved_total: 1 } } });
    const answer = h.open();
    await turn();
    const registered = h.dialog().querySelector('[data-pf-path]');
    assert.deepEqual([registered.textContent, registered.querySelector('bdi').dir], ['/gone', 'ltr']);
    h.dialog().querySelectorAll('input').find((input) => input.value === 'choose').emit('change');
    await turn();
    const select = h.dialog().querySelector('[data-np-path] button');
    select.classList.replace = () => {};
    select.emit('click');
    const effects = h.dialog().querySelector('[data-pf-effects]');
    assert.match(effects.textContent, /The next start works in \/home, even if it already ran elsewhere\./);
    assert.deepEqual([effects.querySelector('bdi').textContent, effects.querySelector('bdi').dir], ['/home', 'ltr']);
    h.dialog().querySelector('[data-pf-cancel]').emit('click');
    assert.equal(await answer, false);
});

// The staged choice reads where the dialog confirms it — the actions, above Save and the grant note — so it stays
// visible while the browser above scrolls; one line only, and it is the staged folder, never the opened one, it names.
test('the staged choice keeps one line at the confirmation, apart from the opened folder', async (t) => {
    const h = dialogHarness(t);
    const withSpaces = '/home/Field  notes';  // two spaces, as a server can spell a folder
    h.apiClient.fsDirs = async () => ({ path: withSpaces, dirs: [] });
    const answer = h.open();
    await turn();
    const line = h.dialog().querySelector('[data-np-selected]');
    assert.ok(h.dialog().querySelector('.ui-modal-actions').contains(line), 'the choice reads beside Save');
    assert.equal(h.dialog().querySelectorAll('[data-np-selected]').length, 1, 'one line, never a second copy');
    assert.equal(line.hidden, true, 'a dialog not choosing a folder yet names none');
    h.dialog().querySelectorAll('input').find((input) => input.value === 'choose').emit('change');
    await turn();
    assert.equal(line.hidden, false);
    assert.equal(line.textContent, 'No folder selected.');
    // Opening a folder stages nothing: the path bar names the opened one, and its button stays the way to stage it.
    const path = h.dialog().querySelector('[data-np-path]');
    assert.equal(path.querySelector('strong').textContent, withSpaces);
    assert.equal(path.querySelector('button').textContent, 'Select this folder');
    assert.equal(line.textContent, 'No folder selected.');
    // Select this folder stages the exact address, double spaces and all.
    path.querySelector('button').classList.replace = () => {};
    path.querySelector('button').emit('click');
    assert.deepEqual([line.textContent, line.querySelector('bdi')?.textContent, line.querySelector('bdi')?.dir],
        [`Selected folder: ${withSpaces}`, withSpaces, 'ltr']);
    // A folder opened afterwards is not the choice: the path bar and the confirmation line name different folders.
    h.apiClient.fsDirs = async (requested) => ({ path: requested || '/elsewhere', dirs: [] });
    const address = h.dialog().querySelector('[data-np-address]');
    address.value = '/elsewhere';
    address.emit('input');
    h.dialog().querySelector('[data-np-open]').emit('click');
    await turn();
    assert.equal(h.dialog().querySelector('[data-np-path] strong').textContent, '/elsewhere');
    assert.equal(h.dialog().querySelector('[data-np-path] button').textContent, 'Select this folder');
    assert.equal(line.textContent, `Selected folder: ${withSpaces}`);
    // The opened folder that is also the staged one is the one place that says so.
    address.value = withSpaces;
    address.emit('input');
    h.dialog().querySelector('[data-np-open]').emit('click');
    await turn();
    assert.equal(h.dialog().querySelector('[data-np-path] button').textContent, 'Selected ✓');
    h.dialog().querySelector('[data-pf-cancel]').emit('click');
    assert.equal(await answer, false);
});

// The New project dialog's confirmation carries the same one line. It stays hidden while no folder source is chosen
// (the node double carries no radio `:checked`; the browser lane reads the line through the attach source).
test("the New project dialog's confirmation carries the same one line, hidden until a folder source is chosen", async (t) => {
    const h = dialogHarness(t);
    const answer = openNewProjectDialog({ apiClient: h.apiClient });
    const line = h.dialog().querySelector('[data-np-selected]');
    assert.ok(h.dialog().querySelector('.ui-modal-actions').contains(line), 'the choice reads beside Create');
    assert.equal(h.dialog().querySelectorAll('[data-np-selected]').length, 1, 'one line, never a second copy');
    assert.equal(line.hidden, true, 'fileless is the checked source: no staged folder reads yet');
    h.dialog().querySelector('[data-np-cancel]').emit('click');
    assert.equal(await answer, null);
});

test('the New project dialog is one layer over the page: Back cancels it', async (t) => {
    const layers = shellStack(t);
    const h = dialogHarness(t);
    const answer = openNewProjectDialog({ apiClient: h.apiClient });
    assert.deepEqual([layers.size(), layers.get(layers.top())?.el === h.dialog()], [1, true]);
    layers.back('host-back');
    assert.deepEqual([await answer, h.dialog(), layers.size()], [null, null, 0]);
});

// A Project's Rename may fail late. What its owner opened meanwhile keeps the keyboard, through the words and after them;
// with nothing opened it goes back to the Project's row.
for (const moved of [false, true]) {
    test(`a late failure of a Project's Rename leaves the keyboard ${moved ? 'in the form being filled' : 'on its row'}`, async (t) => {
        const h = dialogHarness(t), save = deferred(), dialogs = () => h.doc.body.querySelectorAll('[role="dialog"]');
        const row = h.el('button');
        h.doc.body.append(row);
        row.focus();
        openProjectRowMenu({ id: 'room', name: 'Room' }, { apiClient: { projectUpdate: () => save.promise }, anchorEl: row });
        h.doc.body.querySelector('[data-prm="rename"]').emit('click');
        h.dialog().querySelector('[data-confirm-input]').value = 'Garden';
        h.dialog().querySelector('[data-confirm-ok]').emit('click');
        await turn();
        const created = moved ? openNewProjectDialog({ apiClient: h.apiClient }) : null;
        const name = moved ? h.dialog().querySelector('[data-np-name]') : null;
        if (name) name.value = 'Winter garden';
        save.reject(new Error('response lost'));
        await turn();
        const failure = dialogs().at(-1), ok = failure.querySelector('[data-confirm-ok]');
        assert.ok(h.doc.activeElement === (moved ? failure : ok), 'over a form it opens on its own words, where no key confirms it');
        ok.emit('click');
        await turn();
        assert.deepEqual([dialogs().length, h.doc.activeElement === (name || row)], [moved ? 1 : 0, true]);
        if (!moved) return;
        assert.equal(name.value, 'Winter garden');
        h.dialog().querySelector('[data-np-cancel]').emit('click');
        assert.equal(await created, null);
    });
}

// The menu of another row may be open by then. It would be drawn over the alert, while Back takes the alert from under it: it
// closes first, so one Back leaves nothing open and the keyboard on the row its owner had reached.
test("a late failure of a Project's Rename closes the menu opened on another row", async (t) => {
    const layers = shellStack(t), h = dialogHarness(t), save = deferred();
    const [room, other] = [h.el('button'), h.el('button')];
    h.doc.body.append(room, other);
    const menu = () => h.doc.body.querySelector('.project-row-menu');
    const openMenu = (row) => {
        row.focus();
        openProjectRowMenu({ id: 'room', name: 'Room' }, { apiClient: { projectUpdate: () => save.promise }, anchorEl: row });
    };
    openMenu(room);
    menu().querySelector('[data-prm="rename"]').emit('click');
    h.dialog().querySelector('[data-confirm-input]').value = 'Garden';
    h.dialog().querySelector('[data-confirm-ok]').emit('click');
    await turn();
    openMenu(other);
    save.reject(new Error('response lost'));
    await turn();
    assert.deepEqual([h.dialog().querySelector('h3').textContent, menu()], ['Rename failed', null]);
    layers.back('host-back');
    await turn();
    assert.deepEqual([h.dialog(), h.doc.activeElement === other], [null, true]);
});

test('a protected folder explains how to get a safe copy before picking one', async (t) => {
    const h = dialogHarness(t);
    const unusable = { ...missing(), state: 'unusable', reason: 'Unavailable folder' };
    h.apiClient.projectFolder = async () => ({ folder: { ...unusable, protected_overlap: false } });
    const ordinary = h.open();
    await turn();
    const guidance = () => h.dialog().querySelector('[data-pf-state]').textContent.trim();
    const ordinaryGuidance = guidance();
    assert.ok(ordinaryGuidance);
    h.dialog().querySelector('[data-pf-cancel]').emit('click');
    assert.equal(await ordinary, false);

    h.apiClient.projectFolder = async () => ({ folder: { ...unusable, protected_overlap: true } });
    const answer = h.open();
    await turn();
    assert.ok(guidance());
    assert.notEqual(guidance(), ordinaryGuidance);
    assert.equal(h.dialog().querySelector('[data-pf-save]').disabled, true);
    h.dialog().querySelector('[data-pf-cancel]').emit('click');
    assert.equal(await answer, false);
    assert.equal(h.writes.length, 0);
});

for (const dismiss of ['button', 'escape', 'backdrop', 'back']) {
    for (const late of ['success', 'failure']) {
        test(`a stalled Save permits ${dismiss}; fresh read survives late ${late} with no replay`, async (t) => {
            const layers = shellStack(t);
            const h = dialogHarness(t);
            const answer = h.open();
            await turn();
            h.save();
            assert.equal(h.writes.length, 1);
            assert.match(h.dialog().querySelector('[data-pf-error]').textContent, /closing does not cancel/);
            assert.equal(h.dialog().querySelector('[data-pf-cancel]').textContent, 'Close');
            assert.equal(h.dialog().querySelector('[data-pf-save]').disabled, true);
            if (dismiss === 'escape') h.dialog().emit('keydown', { key: 'Escape' });
            else if (dismiss === 'backdrop') h.dialog().parentElement.emit('click');
            else if (dismiss === 'back') layers.back('host-back');
            else h.dialog().querySelector('[data-pf-cancel]').emit('click');
            assert.equal(h.dialog(), null, 'closure does not wait for the POST');
            assert.equal(layers.size(), 0, 'and leaves no layer');
            assert.equal(await answer, false);
            assert.match(h.doc.getElementById('toast-stack').textContent, /Save has not been confirmed/);
            const read = deferred();
            h.apiClient.projectFolder = (id) => { h.reads.push(id); return read.promise; };
            const reopened = h.open();
            assert.equal(h.dialog().querySelector('[data-pf-save]').disabled, true);
            read.resolve({ folder: usable });
            await turn();
            const fresh = h.dialog();
            assert.equal(h.reads.length, 2);
            assert.equal(fresh.querySelector('[data-pf-path]').textContent, '/new');
            if (late === 'success') h.post.resolve({});
            else h.post.reject(new Error('late broken response'));
            await turn();
            assert.equal(h.dialog(), fresh, 'a disposed request never closes the replacement dialog');
            assert.equal(fresh.querySelector('[data-pf-error]').textContent, '');
            assert.equal(h.writes.length, 1);
            fresh.querySelector('[data-pf-cancel]').emit('click');
            await reopened;
        });
    }
}

test('a confirmed Save closes once with the original expected word', async (t) => {
    const h = dialogHarness(t);
    const answer = h.open();
    await turn();
    h.save();
    h.post.resolve({});
    assert.equal(await answer, true);
    assert.equal(h.dialog(), null);
    assert.deepEqual(h.writes, [['room', { action: 'clear', expected: 'before' }]]);
    assert.equal(h.doc.getElementById('toast-stack'), null);
});

for (const status of [400, 409, 500, 503, 0]) {
    test(`Save failure ${status} preserves its meaning and reads unknown/stale state without replay`, async (t) => {
        const h = dialogHarness(t);
        const answer = h.open();
        await turn();
        const read = deferred();
        h.apiClient.projectFolder = (id) => { h.reads.push(id); return read.promise; };
        h.save();
        h.post.reject(Object.assign(new Error('Save refused or response lost'), { status }));
        await turn();
        if (status === 400) {
            assert.equal(h.reads.length, 1, 'a definite refusal keeps the editable choice');
            assert.equal(h.dialog().querySelector('[data-pf-save]').disabled, false);
            assert.match(h.dialog().querySelector('[data-pf-error]').textContent, /Save refused/);
        } else {
            assert.equal(h.reads.length, 2);
            assert.equal(h.dialog().querySelector('[data-pf-save]').disabled, true, 'no stale retry before GET');
            read.resolve({ folder: missing('fresh') });
            await turn();
            assert.equal(h.dialog().querySelector('[data-pf-save]').disabled, false);
            assert.match(h.dialog().querySelector('[data-pf-error]').textContent,
                status === 409 ? /changed meanwhile/ : /not confirmed.*may still finish/);
        }
        assert.equal(h.writes.length, 1);
        h.dialog().querySelector('[data-pf-cancel]').emit('click');
        await answer;
    });
}

test('the typed folder-check 503 leaves the choice unchanged without readback or replay', async (t) => {
    const h = dialogHarness(t);
    const answer = h.open();
    await turn();
    h.save();
    const error = 'Project folder could not be checked: Git inspection has not confirmed exit.';
    h.post.reject(Object.assign(new Error(error), { status: 503, body: { error, error_code: 'project_folder_unsettled' } }));
    await turn();
    assert.deepEqual(h.reads, ['room']);
    assert.deepEqual(h.writes, [['room', { action: 'clear', expected: 'before' }]]);
    assert.equal(h.dialog().querySelector('[data-pf-save]').disabled, false);
    assert.equal(h.dialog().querySelector('[data-pf-error] [data-i18n-authored]').textContent, error);
    h.dialog().querySelector('[data-pf-cancel]').emit('click');
    assert.equal(await answer, false);
    assert.equal(h.doc.getElementById('toast-stack'), null);
});

test('a lost Save keeps its warning while other folders are opened, failed and staged', async (t) => {
    const h = dialogHarness(t);
    const answer = h.open();
    await turn();
    h.dialog().querySelectorAll('input').find((input) => input.value === 'choose').emit('change');
    await turn();
    const stage = () => {
        const select = h.dialog().querySelector('[data-np-path] button');
        select.classList.replace = () => {};
        select.emit('click');
    };
    stage();
    const read = deferred();
    h.apiClient.projectFolder = (id) => { h.reads.push(id); return read.promise; };
    h.dialog().querySelector('[data-pf-save]').emit('click');
    h.post.reject(Object.assign(new Error('response lost'), { status: 0 }));
    await turn();
    read.resolve({ folder: missing('fresh') });
    await turn();
    const saveError = h.dialog().querySelector('[data-pf-error]');
    assert.match(saveError.textContent, /not confirmed.*may still finish/);
    // An open that fails reads in the browser's own line; the Save's warning stays untouched.
    h.apiClient.fsDirs = async (path) => (path === '/gone'
        ? Promise.reject(Object.assign(new Error('Folder unavailable'), { status: 400, body: { error: 'Folder unavailable' } }))
        : { path, dirs: [] });
    const address = h.dialog().querySelector('[data-np-address]');
    address.value = '/gone';
    address.emit('input');
    h.dialog().querySelector('[data-np-open]').emit('click');
    await turn();
    const browseError = h.dialog().querySelector('[data-np-browse-error]');
    assert.match(browseError.textContent, /Folder unavailable/);
    assert.match(saveError.textContent, /not confirmed.*may still finish/);
    // Staging another folder clears the navigation result, never the Save's.
    h.apiClient.fsDirs = async () => ({ path: '/elsewhere', dirs: [] });
    address.value = '/elsewhere';
    address.emit('input');
    h.dialog().querySelector('[data-np-open]').emit('click');
    await turn();
    stage();
    assert.equal(browseError.textContent, '');
    assert.match(saveError.textContent, /not confirmed.*may still finish/);
    assert.equal(h.writes.length, 1);
    h.dialog().querySelector('[data-pf-cancel]').emit('click');
    await answer;
});

test('a lost Save followed by a failed read cannot reuse the old expected word', async (t) => {
    const h = dialogHarness(t);
    const answer = h.open();
    await turn();
    h.apiClient.projectFolder = async () => { throw new Error('GET unavailable'); };
    h.save();
    h.post.reject(new Error('response lost'));
    await turn();
    assert.equal(h.dialog().querySelector('[data-pf-save]').disabled, true);
    assert.match(h.dialog().querySelector('[data-pf-error]').textContent, /not confirmed.*could not be read/);
    h.dialog().querySelector('[data-pf-save]').emit('click');
    assert.equal(h.writes.length, 1);
    h.dialog().querySelector('[data-pf-cancel]').emit('click');
    await answer;
});

for (const status of [409, 0]) {
    test(`closing during fresh GET after failure ${status} preserves the known or unknown POST outcome`, async (t) => {
        const h = dialogHarness(t), answer = h.open();
        await turn();
        const read = deferred();
        h.apiClient.projectFolder = () => read.promise;
        h.save();
        h.post.reject(Object.assign(new Error('failed POST'), { status }));
        await turn();
        h.dialog().querySelector('[data-pf-cancel]').emit('click');
        assert.equal(await answer, false);
        assert.equal(h.dialog(), null);
        assert.equal(Boolean(h.doc.getElementById('toast-stack')), status === 0);
        read.resolve({ folder: usable });
        await turn();
        assert.equal(h.dialog(), null, 'the late GET never revives a closed dialog');
        assert.equal(h.writes.length, 1);
    });
}

test('a refused deletion says the server\'s sentence and the raw error as written; the page\'s own words stay words of the page', async (t) => {
    const dom = installDomDouble();
    dom.doc.parseHtml = true;
    t.after(() => dom.restore());
    const { body } = dom.doc, anchor = dom.doc.createElement('button');
    body.append(anchor);
    const dialog = () => body.querySelector('.confirm-dialog'), press = (selector) => dialog().parentElement.emit('click', { target: dialog().querySelector(selector) });
    const refused = Object.assign(new Error('x'), { status: 409, body: { error: 'quill/keep is still open' } });
    for (const [failure, words, marked] of [[refused, 'Quill/keep is still open.', '{reason}'], [new TypeError('Failed to fetch'), "Couldn't reach Ouroboros.", undefined]]) {
        openProjectRowMenu({ id: 'p1', name: 'Quill room' }, { apiClient: { projectDelete: async () => { throw failure; } }, anchorEl: anchor });
        const menu = body.querySelector('.project-row-menu');
        menu.emit('click', { target: menu.querySelector('[data-prm="delete"]') });
        await turn();
        press('[data-confirm-ok]');
        await turn();
        const said = dialog().querySelector('[data-confirm-body]'), row = dialog().querySelector('.confirm-dialog-detail-row');
        assert.deepEqual([dialog().querySelector('h3').textContent.trim(), said.textContent.trim(), said.dataset.i18nFmt], ['Delete did not finish', words, marked]);
        assert.deepEqual([row.querySelector('dt').textContent, row.querySelector('dt').hasAttribute('data-i18n-fmt'), row.querySelector('dd').hasAttribute('data-i18n-authored')],
            ['Error', false, true]);
        press('[data-confirm-ok]');
        await turn();
    }
});
