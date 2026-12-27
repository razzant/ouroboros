// Run the three widgets in docs/examples/card_object and both `input` snippets in docs/CREATING_SKILLS.md as published.
// A card can name an invalid exhibit or version. Each widget must explain the error before asking the server and wait
// for a press to open the list. We use plain nodes here; tests/test_card_object_example.py checks the server and
// tests/test_card_object_browser.py runs the widgets in real browsers.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const file = (name) => readFileSync(new URL(`../../docs/examples/card_object/${name}`, import.meta.url), 'utf8');
const PAGE = /^OPEN_THE_CARD = """([\s\S]*?)"""$/m.exec(file('plugin.py'))[1];
const WRONG = 'Nothing to open: the exhibit\'s number or version is not a whole number.';
const flush = async () => { for (let i = 0; i < 4; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const Script = (async () => {}).constructor;

/** The script over one card's `input`: what it asked for (the page: where it went), what it says, its buttons. */
async function run(source, input) {
    const asked = [], root = { nodes: [], replaceChildren(...nodes) { this.nodes = nodes; } };
    const words = { textContent: 'Opening…' }; // the page's own first line (plugin.py `page`)
    const document = { body: { style: {} }, documentElement: { style: {} }, getElementById: () => root,
        createElement: (tag) => ({ tag }), querySelector: (selector) => (selector === 'p' ? words : null) };
    const OuroborosWidget = { input: Promise.resolve(input), onTheme() {}, fetch: async (path) => {
        asked.push(path.replace('/api/extensions/card_object/', ''));
        return { json: async () => (path.endsWith('exhibits') ? { exhibits: [{ exhibit: 7, name: 'Brass astrolabe' }] }
            : { exhibit: 7, name: 'Brass astrolabe', version: 3, text: 'Finds the hour.' }) };
    } };
    const location = { replace: (to) => asked.push(to) };
    let broke = null;
    const note = (error) => { broke = error; };
    process.once('unhandledRejection', note);
    try {
        await new Script('window', 'document', 'OuroborosWidget', 'location', source)({ OuroborosWidget }, document, OuroborosWidget, location)
            .catch(note);
        await flush();
    } finally { process.removeListener('unhandledRejection', note); }
    const page = source === PAGE;
    return { asked, broke, root, says: page ? words.textContent : root.nodes.find(({ tag }) => tag !== 'button')?.textContent,
        buttons: root.nodes.filter(({ tag }) => tag === 'button') };
}

const RIGHT = { exhibit: 7, version: 3 };
const VALUES = [['a list', [7]], ['an object whose toString is broken', { toString: '7' }], ['an object', {}], ['words', '7'],
    ['null', null], ['a fraction', 7.5], ['true', true], ['a number past the exact ones', 2 ** 53]];
for (const [name, source] of [['widget.js', file('widget.js')], ['widget.mjs', file('widget.mjs')], ['the page', PAGE]]) {
    const page = source === PAGE, one = page ? 'page?' : 'exhibit?', list = page ? 'page?list=1' : 'exhibits';

    test(`${name}: a number or version that is no whole number is said in words, and nothing is asked of the server`, async () => {
        const wrong = [['both in lists', { exhibit: [7], version: [3] }], ...VALUES.flatMap(([what, value]) =>
            [[`${what} for the number`, { ...RIGHT, exhibit: value }], [`${what} for the version`, { ...RIGHT, version: value }],
                [`${what} alone`, { exhibit: value }]])];
        for (const [what, input] of wrong) {
            const { asked, broke, says, buttons, root } = await run(source, JSON.parse(JSON.stringify(input)));
            assert.deepEqual([asked, broke, says], [[], null, WRONG], what);
            if (page) continue; // its links are the server's, drawn with every page
            assert.deepEqual(buttons.map(({ textContent }) => textContent), ['All exhibits'], what);
            buttons[0].onclick();
            await flush();
            assert.deepEqual([asked, root.nodes[0].textContent], [['exhibits'], 'All exhibits'], `${what}: the list comes by the press`);
        }
    });

    test(`${name}: the named exhibit opens; a card that names none opens the list`, async () => {
        for (const [input, path] of [[RIGHT, `${one}exhibit=7&version=3`], [{ exhibit: 7 }, `${one}exhibit=7`],
            [null, list], [{}, list], [{ version: 3 }, list], [{ hall: 'east' }, list]]) {
            const { asked, broke } = await run(source, input);
            assert.deepEqual([asked, broke], [[path], null], JSON.stringify(input));
        }
    });
}

test('both ways the author guide reads input also run on a bridge that has none', async () => {
    const guide = readFileSync(new URL('../../docs/CREATING_SKILLS.md', import.meta.url), 'utf8');
    // The guide's own block runs: its first line under the module comment, its second under the classic one.
    const block = /```js\r?\n\/\/ with entry_type: "module"\r?\n(.+?)\r?\n\/\/ in a classic script\r?\n(.+?)\r?\n```/
        .exec(guide);
    assert.ok(block, 'the guide shows both ways to read input');
    const [, esm, classic] = block;
    for (const [name, window, seen] of [['an older host', { OuroborosWidget: { ready: Promise.resolve(true) } }, null],
        ['a page opened without the bridge', {}, null],
        ['a page of the board', { OuroborosWidget: { input: Promise.resolve(null) } }, null],
        ['a card', { OuroborosWidget: { input: Promise.resolve({ exhibit: 7 }) } }, { exhibit: 7 }]]) {
        assert.deepEqual(await Function('window', `return (async () => { ${esm}\n return input; })();`)(window), seen, name);
        assert.deepEqual(await new Promise((render) => { Function('window', 'render', classic)(window, render); }), seen, name);
    }
});
