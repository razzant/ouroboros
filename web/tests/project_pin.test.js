// Pin and Unpin of a Project (project_pin.js): what the row says while a save is on its way, what an answer that does not
// confirm it leaves, and that app.js has it ready for the list it makes next.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

import { createProjectPin } from '../modules/project_pin.js';

function harness(t) {
    const before = globalThis.document;
    globalThis.document = { activeElement: null };
    t.after(() => { globalThis.document = before; });
    const said = [], asked = [], row = { id: 'p1', pinned: false };
    const pin = createProjectPin({ sidebar: null, rows: () => [row],
        nav: () => ({ noteChange: (id, change) => said.push(`list ${id} ${change.pinned}`) }),
        snapshots: () => ({ retire: () => said.push('reads retired') }),
        paint: () => said.push(`row ${pin.saving('p1') ? 'saving' : 'settled'} ${row.pinned}`),
        repaint: () => said.push(`moved ${row.pinned}`), refresh: () => said.push('read again'),
        api: { projectUpdate: (id, change) => new Promise((resolve, reject) => { asked.push({ id, change, resolve, reject }); }) },
        notice: (text, tone) => said.push(`${tone}: ${text}`) });
    return { pin, row, said, asked };
}

test('a pin on its way is said and takes no second save; the row moves only once the registry confirmed it', async (t) => {
    const { pin, row, said, asked } = harness(t);
    const saved = pin.save(row, true);
    assert.deepEqual([said, pin.saving('p1'), row.pinned], [['row saving false'], true, false]);
    for (const [project, pinned] of [[row, false], [{ id: 'p2' }, true]]) void pin.save(project, pinned);
    assert.deepEqual(asked.map(({ id, change }) => [id, change]), [['p1', { pinned: true }], ['p2', { pinned: true }]],
        'another Project waits for nothing of this one');
    said.length = 0;
    asked[0].resolve({ project: { id: 'p1', pinned: true } });
    await saved;
    assert.deepEqual(said, ['reads retired', 'list p1 true', 'moved true', 'row settled true', 'read again']);
    assert.equal(pin.saving('p1'), false);
});

test('a save that failed, or an answer that confirms another state, says so, moves nothing and is not repeated', async (t) => {
    for (const [settle, reason] of [
        [({ reject }) => reject(Object.assign(new Error('HTTP 503'), { body: { error: 'the registry is busy' } })), 'the registry is busy'],
        [({ resolve }) => resolve({ project: { id: 'p1', pinned: false } }), 'Pin state was not confirmed'],
    ]) {
        const { pin, row, said, asked } = harness(t);
        const saved = pin.save(row, true);
        settle(asked[0]);
        await saved;
        assert.deepEqual(said, ['row saving false', `error: Could not save project pin: ${reason}`, 'row settled false', 'read again']);
        assert.deepEqual([asked.length, row.pinned, pin.saving('p1')], [1, false, false]);
    }
});

test('app.js makes the pin before the list that offers it and asks for the list, its rows and the state reader at a press', () => {
    const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');
    const from = source.indexOf('\nconst projectPin = createProjectPin('), until = source.indexOf('\nconst projectInstances = ', from);
    assert.ok(from > 0 && until > from, 'the pin and the list are top-level neighbours in app.js');
    let offered = null;
    // Nothing the list, its rows or the state reader keep exists yet: they are declared further down.
    vm.runInNewContext(source.slice(from, until), { createProjectPin: () => ({ save: 'save', saving: 'saving' }), primarySidebar: null,
        createProjectsNav: (options) => { offered = options; }, navProjectsHeader: null, navProjectsList: null, projectUnread: null,
        paintProjectsNav() {}, refreshProjectsNav() {}, readProjectList() {}, openProjectMenu() {} });
    assert.deepEqual([offered.pin, offered.isPinPending], ['save', 'saving']);
});
