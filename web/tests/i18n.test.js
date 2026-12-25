// The interface language in the browser: string lookup with plural forms, the catalog seam
// (`tr`/`fmt`), the miss reporter, the DOM overlay (text, attributes, inline composites,
// scoped words, restore) and the serialized language switch. The overlay touches only the
// handful of DOM methods stubbed below, so the house node-stub idiom covers it without a
// browser. The memory arrives as a gateway payload here: no dictionary lives in the repo.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import * as acorn from './vendor/acorn.mjs';
import { overlayPage, RUSSIAN } from './helpers/overlay_page.js';
import { EXTERNAL_LINK_MARK } from '../modules/page_icons.js';
import { externalLinkHtml } from '../modules/skill_presentation.js';
import { mountSkillSignIn, signInEditorHtml } from '../modules/skill_sign_in.js';
import { startFailureCause, startingStatus } from '../modules/host_starting_status.js';
import {
    applyPayload, catalogLabel, createTranslator, currentPayload, englishTag, entryText, flushMisses, fmt, fmtInto, isEnglish,
    localeDirection, lookupString, missKeyFor, pendingMisses, pluralSelectMap, setLanguage, setMissTransport, tr, translateString, tx,
    patchChromeAttribute, patchChromeText, sentence, translateNow,
    CODE_PREFIX, EXCLUDE_SELECTOR, SCOPE_SEPARATOR, SKIP_ROOTS, USER_CONTENT,
} from '../modules/i18n.js';

// A Russian memory the way GET /api/ui/i18n answers it: exact chrome strings, a DOM-scoped
// word, number templates with plural forms, and catalog sentences by code.
const RU_ENTRIES = {
    'Settings': { text: 'Настройки' },
    'Main Chat': { text: 'Основной чат' },
    'Search': { text: 'Поиск' },
    'System': { text: 'Системная' },
    'Light': { text: 'Лёгкий' },
    ['Light' + SCOPE_SEPARATOR + '[data-theme-control]']: { text: 'Светлая' },
    '{n} errors': { forms: { one: '{n} ошибка', few: '{n} ошибки', many: '{n} ошибок', other: '{n} ошибки' } },
    '{n} B': { text: '{n} Б' },
    '{n} notes': { forms: { one: '{n} заметка', few: '{n} заметки', many: '{n} заметок', other: '{n} заметки' } },
    'Type a code such as <1>pt-BR</1> or a name.': { text: 'Введите код, например <1>pt-BR</1>, или название.' },
    'Open <1>Settings</1> now': { text: 'Откройте <1>Настройки</1> сейчас' },
    'Ouroboros': { text: 'Ouroboros' },
    'New task in {name}': { text: 'Новая задача в {name}' },
    [CODE_PREFIX + 'task.headline.done']: { text: 'Готово' },
};
const RU = { language: 'ru', english: false, revision: 7, entries: RU_ENTRIES };
const EN = { language: '', english: true, revision: 0, entries: {} };

const sent = [];
setMissTransport((payload) => { sent.push(payload); return Promise.resolve({ ok: true }); });

test('a tag is English when empty or an en-* tag, nothing else', () => {
    assert.equal(englishTag(''), true);
    assert.equal(englishTag('en'), true);
    assert.equal(englishTag('en-GB'), true);
    assert.equal(englishTag('ru'), false);
    assert.equal(englishTag('eng'), false);
});

test('an exact memory key is replaced and surrounding whitespace survives', () => {
    applyPayload(RU);
    assert.equal(translateString('Settings'), 'Настройки');
    assert.equal(translateString('Main Chat'), 'Основной чат');
    assert.equal(translateString('\n  Settings  '), '\n  Настройки  ');
    assert.equal(translateString('   '), '   ');
});

test('a string with one number uses its {n} template and the plural form Intl selects', () => {
    applyPayload(RU);
    assert.equal(translateString('1 errors'), '1 ошибка');
    assert.equal(translateString('3 errors'), '3 ошибки');
    assert.equal(translateString('11 errors'), '11 ошибок');
    assert.equal(translateString('25 errors'), '25 ошибок');
    assert.deepEqual([translateString('1,231 errors'), translateString('1,234 errors')], ['1,231 ошибка', '1,234 ошибки'], 'a thousand is counted whole');
    assert.equal(translateString('2.5 errors'), '2.5 ошибки');
    assert.equal(translateString('12 B'), '12 Б');
    // Its own template is not known: the string stays.
    assert.equal(translateString('3 of 12 errors'), '3 of 12 errors');
});

test('several numbers read one template and come back each to its own place; words written for one exact string win', () => {
    const entries = { ...RU_ENTRIES, '{n1}% used · resets in {n2}d': { text: 'сброс через {n2} дн. · занято {n1} %' },
        '{n} left': { forms: { one: 'остался {n}', other: 'осталось {n}' } },
        'Step {n1} of {n2}': { text: 'Шаг {n1} из {n2}' }, 'Step 2 of 3': { text: 'Почти готово', provenance: 'owner' } };
    applyPayload({ ...RU, entries });
    assert.equal(translateString('41% used · resets in 3d'), 'сброс через 3 дн. · занято 41 %');
    assert.equal(translateString('7% used · resets in 12d'), 'сброс через 12 дн. · занято 7 %');
    assert.equal(translateString('Step 1 of 3'), 'Шаг 1 из 3');
    assert.equal(translateString('Step 2 of 3'), 'Почти готово', 'the owner wrote these words for this very string');
    // A clock or a share is one value and picks no plural form of its own.
    assert.equal(translateString('1 left'), 'остался 1');
    assert.equal(translateString('09:30 left'), 'осталось 09:30');
    const sentence = el('p', {}, 'Step 4 of 9: press ', el('kbd', {}, 'F5'));
    applyPayload({ ...RU, entries: { ...entries, 'Step {n1} of {n2}: press <1>F{n3}</1>': { text: 'Нажмите <1>F{n3}</1>: шаг {n1} из {n2}' } } });
    createTranslator().applyTo(sentence);
    assert.equal(sentence.textContent, 'Нажмите F5: шаг 4 из 9');
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

test('an unknown string is returned unchanged, non-strings pass through, inherited keys never match', () => {
    applyPayload(RU);
    assert.equal(translateString('Ouroboros ate the tail'), 'Ouroboros ate the tail');
    assert.equal(translateString(''), '');
    assert.equal(translateString(undefined), undefined);
    assert.equal(translateString('constructor'), 'constructor');
    assert.equal(translateString('toString'), 'toString');
    applyPayload(EN);
    assert.equal(translateString('Settings'), 'Settings');
});

test('entryText picks the plural form, then other, then many, then the first form', () => {
    applyPayload(RU);
    assert.equal(entryText({ text: 'x' }, 5), 'x');
    assert.equal(entryText({ forms: { one: 'один', many: 'много' } }, 2.5), 'много');
    assert.equal(entryText({ forms: { few: 'несколько' } }, 1), 'несколько');
    assert.equal(entryText({ forms: {} }, 1), null);
    assert.equal(entryText(null, 1), null);
});

test('an entry whose text equals its source is found, not missing; a miss reports the {n} template', () => {
    applyPayload(RU);
    assert.deepEqual(lookupString('Ouroboros'), { text: 'Ouroboros', found: true });
    assert.deepEqual(lookupString('Files'), { text: 'Files', found: false });
    assert.equal(missKeyFor('12.3 KB'), '{n} KB');
    assert.equal(missKeyFor('5 minutes ago'), '{n} minutes ago');
    assert.equal(missKeyFor('3 of 12 errors'), '{n1} of {n2} errors', 'each number keeps a place of its own');
    assert.equal(missKeyFor('41% used · resets in 3d'), '{n1}% used · resets in {n2}d');
    // One value however it is written: a clock, a version, a share, thousands, a day, a zone.
    for (const [said, key] of [['Sleeping until 09:30 (UTC+03:00).', 'Sleeping until {n1} (UTC+{n2}).'], ['Release v7.14.8', 'Release v{n}'],
        ['own tasks 0/2', 'own tasks {n}'], ['1,234,567 tokens', '{n} tokens'], ['Since 2026-12-24', 'Since {n}'],
        ['Press <1>F5</1> twice in 3 s', 'Press <1>F{n1}</1> twice in {n2} s']]) assert.equal(missKeyFor(said), key);
    // A template stays itself; nothing but numbers, an address, a path and a timestamp have no words to translate.
    for (const said of ['{n1} of {n2} files', '14:05', '3 / 20', 'https://a.test/v2/x1', '/var/log/7', '2026-10-03T10:00:00Z']) assert.equal(missKeyFor(said), said);
    const root = el('div', {}, el('span', {}, 'Ouroboros'), el('span', {}, '12.3 KB'));
    createTranslator().applyTo(root);
    assert.deepEqual(pendingMisses(), ['{n} KB'], 'the identity entry is not re-reported; the size reports its template');
    applyPayload(EN);
});

test('the plural map is only written for a tag the engine really supports', () => {
    assert.equal(pluralSelectMap('qya'), null, 'Quenya: Intl would silently fall back to the default locale');
    assert.equal(pluralSelectMap('art-x-vael'), null);
    assert.notEqual(pluralSelectMap('ru'), null);
});

test('tr treats a code whose English moved since generation as a stale miss', async () => {
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, [CODE_PREFIX + 'task.headline.warn']: { text: 'Готово с оговорками', provenance: 'generated', source: 'Done with warnings' } } });
    assert.equal(tr('task.headline.warn', 'Done with warnings'), 'Готово с оговорками');
    assert.equal(tr('task.headline.warn', 'Finished with warnings'), 'Finished with warnings', 'the reworded English shows until regenerated');
    assert.deepEqual(pendingMisses(), [CODE_PREFIX + 'task.headline.warn']);
    sent.length = 0;
    await flushMisses();
    assert.equal(sent[0].items[0].context.stale, true);
    applyPayload(EN);
});

// A template keyed apart from its English reads a generated entry only while it translates that English: its `source`,
// else the text key itself, which is what a phone's batch under the key wrote (#3889/#3992). Pins render as written.
test('fmt reads a generated entry under its key only while it translates the same English', async () => {
    const behind = 'behind “{name}”';
    const memory = (entry) => applyPayload({ ...RU, entries: { ...RU_ENTRIES, [behind]: entry } });
    memory({ text: 'после «{name}»', provenance: 'generated' });
    assert.equal(fmt(behind, { name: 'Atlas' }), 'после «Atlas»', 'the same English reads the words the phone bought');
    assert.deepEqual(pendingMisses(), []);
    assert.equal(fmt(behind, { name: 'Atlas' }, 'queued after {name}'), 'queued after Atlas');
    assert.deepEqual(pendingMisses(), [behind]);
    sent.length = 0;
    await flushMisses();
    const { source, params, stale } = sent[0].items[0].context;
    assert.deepEqual({ source, params, stale }, { source: 'queued after {name}', params: ['name'], stale: true });
    memory({ text: 'в очереди за {name}', provenance: 'generated', source: 'queued after {name}' });
    assert.equal(fmt(behind, { name: 'Atlas' }, 'queued after {name}'), 'в очереди за Atlas');
    assert.equal(fmt(behind, { name: 'Atlas' }), 'behind “Atlas”', 'and the key\'s own English asks again');
    assert.deepEqual(pendingMisses(), [behind]);
    for (const [provenance, text, shown] of [['owner', '', ''], ['imported', 'за {name}', 'за Atlas']]) {
        memory({ text, provenance, source: 'queued after {name}' });
        assert.equal(fmt(behind, { name: 'Atlas' }), shown, provenance);
    }
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

// A store written before text keys kept their source holds the template's words with only its hash. The host leaves
// such a row out of the payload (gateway/ui_i18n._readable); one an older host still hands over reads as the key's
// English, so the template is a stale miss until the source the hash proves is named (ui_translation._name_sources).
test('fmt reports an older entry without a source as stale until the host names it', async () => {
    const behind = 'behind “{name}”';
    const hash = 'sha256:0123456789abcdef01234567';
    const older = { text: 'в очереди за {name}', provenance: 'generated', source_hash: hash };
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, [behind]: older } });
    assert.equal(fmt(behind, { name: 'Atlas' }, 'queued after {name}'), 'queued after Atlas');
    sent.length = 0;
    await flushMisses();
    const { source, stale } = sent[0].items[0].context;
    assert.deepEqual({ source, stale }, { source: 'queued after {name}', stale: true });
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, [behind]: { ...older, source: 'queued after {name}' } } });
    assert.equal(fmt(behind, { name: 'Atlas' }, 'queued after {name}'), 'в очереди за Atlas');
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

// A door's sign is drawn after its words, never typed into them (#4373 item 8). A memory saved before that keeps the
// doors' earlier labels ("All {n} ›", "Read more ›") and translations that end in the mark. Pinned words, the owner's or
// an import's, answer the bare label and show without the mark, so the drawn sign is the only one; a generated entry is
// left to go stale, its door shows English and asks again, as any reworded English does.
test("a door's words saved with a typed sign: pinned words answer the bare label without it, generated ones are asked again", () => {
    const memory = (provenance, words) => ({ language: 'fr', english: false, revision: 3, entries: {
        'All {n} ›': { text: words[0], provenance, source: 'All {n} ›' },
        'Read more ›': { text: words[1], provenance, source: 'Read more ›' },
        [CODE_PREFIX + 'places.notes.all']: { text: words[2], provenance, source: 'All notes ›' },
    } });
    const doors = () => {  // a template, a literal the overlay reads in the page, a stable code
        const root = el('div', {}, el('button', {}, 'Read more'));
        createTranslator().applyTo(root);
        return [fmt('All {n}', { n: 4 }), root.childNodes[0].childNodes[0].nodeValue, tr('places.notes.all', 'All notes')];
    };
    for (const provenance of ['owner', 'imported']) {
        applyPayload(memory(provenance, ['Mes {n} conversations', 'Lire la suite ›', 'Mes notes ›']));
        assert.deepEqual(doors(), ['Mes 4 conversations', 'Lire la suite', 'Mes notes'], provenance);
        // What tr wrote is a translation: the overlay walking the page over it asks for nothing.
        const shown = el('div', {}, el('button', {}, tr('places.notes.all', 'All notes')));
        createTranslator().applyTo(shown);
        assert.equal(shown.childNodes[0].childNodes[0].nodeValue, 'Mes notes', provenance);
        assert.deepEqual(pendingMisses(), [], `${provenance}: nothing is asked again`);
    }
    applyPayload(memory('generated', ['Les {n} fils ›', 'Lire la suite ›', 'Toutes les notes ›']));
    assert.deepEqual(doors(), ['All 4', 'Read more', 'All notes']);
    assert.deepEqual(pendingMisses().sort(), ['All {n}', CODE_PREFIX + 'places.notes.all', 'Read more'].sort());
    // A label the memory already holds without the mark keeps its own entry, unless the earlier one outranks it.
    applyPayload({ language: 'fr', english: false, revision: 4, entries: {
        'Read more ›': { text: 'Lire la suite ›', provenance: 'imported' }, 'Read more': { text: 'En savoir plus', provenance: 'owner' },
        'All {n} ›': { text: 'Mes {n} conversations', provenance: 'owner' }, 'All {n}': { text: 'Les {n}', provenance: 'generated', source: 'All {n}' },
    } });
    assert.deepEqual([lookupString('Read more').text, fmt('All {n}', { n: 4 })], ['En savoir plus', 'Mes 4 conversations']);
    applyPayload(EN);
});

test('applyPayload keeps the payload for binders that paint from it', () => {
    assert.equal(applyPayload(RU) && currentPayload(), RU);
    applyPayload(EN);
    assert.equal(currentPayload(), EN);
});

test('the plural map the browser hands the memory covers 0..100 with a period of 100', () => {
    const ru = pluralSelectMap('ru');
    assert.equal(ru.map['1'], 'one');
    assert.equal(ru.map['3'], 'few');
    assert.equal(ru.map['5'], 'many');
    assert.equal(ru.map['21'], 'one');
    assert.equal(ru.period, 100);
    assert.ok(ru.categories.includes('few'));
    assert.equal(Object.keys(ru.map).length, 101);
    const en = pluralSelectMap('en');
    assert.equal(en.map['1'], 'one');
    assert.equal(en.map['0'], 'other');
});

test('tr answers the English source in English and the memory sentence otherwise; a miss is reported once', async () => {
    applyPayload(EN);
    assert.equal(tr('task.headline.done', 'Done'), 'Done');
    assert.deepEqual(pendingMisses(), []);
    applyPayload(RU);
    assert.equal(tr('task.headline.done', 'Done'), 'Готово');
    assert.equal(tr('task.headline.warn', 'Done with warnings'), 'Done with warnings');
    assert.equal(tr('task.headline.warn', 'Done with warnings'), 'Done with warnings');
    assert.deepEqual(pendingMisses(), [CODE_PREFIX + 'task.headline.warn']);
    sent.length = 0;
    await flushMisses();
    assert.equal(sent.length, 1);
    assert.equal(sent[0].language, 'ru');
    assert.deepEqual(sent[0].items.map((item) => item.key), [CODE_PREFIX + 'task.headline.warn']);
    assert.equal(sent[0].items[0].context.source, 'Done with warnings');
    assert.deepEqual(pendingMisses(), []);
});

test('tx translates a host-composed sentence the memory knows and reports one it does not', async () => {
    applyPayload(EN);
    assert.equal(tx('Not started: the request was empty'), 'Not started: the request was empty');
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, 'Not started: the request was empty': { text: 'Не запущено: запрос пуст' } } });
    assert.equal(tx('Not started: the request was empty'), 'Не запущено: запрос пуст');
    assert.equal(tx('  Not started: the request was empty '), 'Не запущено: запрос пуст');
    assert.equal(tx('Not moved: the project is no longer available'), 'Not moved: the project is no longer available');
    assert.deepEqual(pendingMisses(), ['Not moved: the project is no longer available']);
    sent.length = 0;
    await flushMisses();
    assert.equal(sent[0].items[0].context.role, 'host-text');
    assert.equal(tx(''), '');
});

test('a host sentence is asked for as the sentence it is; words saved while it was keyed as a code still answer', () => {
    const off = 'Nothing wakes it between your messages.', clock = 'Sleeping until 14:05 (UTC+03:00).';
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, [CODE_PREFIX + off]: { text: 'Его ничто не будит.', provenance: 'owner' } } });
    assert.equal(tx(off, off), 'Его ничто не будит.', 'the owner\'s words stand');
    assert.equal(tx(clock, clock), clock);
    assert.deepEqual(pendingMisses(), ['Sleeping until {n1} (UTC+{n2}).'], 'one template, whatever the time');
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, 'Sleeping until {n1} (UTC+{n2}).': { text: 'Спит до {n1} (UTC+{n2}).' } } });
    assert.equal(tx('Sleeping until 09:30 (UTC+03:00).'), 'Спит до 09:30 (UTC+03:00).');
    applyPayload(EN);
});

test('fmt fills placeholders into the translated template and selects the plural form by n', () => {
    applyPayload(RU);
    assert.equal(fmt('New task in {name}', { name: 'Docs' }), 'Новая задача в Docs');
    assert.equal(fmt('{n} notes', { n: 1 }), '1 заметка');
    assert.equal(fmt('{n} notes', { n: 3 }), '3 заметки');
    assert.equal(fmt('{n} notes', { n: 11 }), '11 заметок');
    // A template the memory lacks renders the English source, placeholders filled.
    assert.equal(fmt('Message from task {source}', { source: 'abc' }), 'Message from task abc');
    assert.ok(pendingMisses().includes('Message from task {source}'));
    applyPayload(EN);
    assert.equal(fmt('New task in {name}', { name: 'Docs' }), 'New task in Docs');
    assert.equal(fmt('{n} notes', { n: 3 }), '3 notes');
});

test('the selector lists parse as CSS lists and keep the content the overlay must never touch', () => {
    for (const selector of [EXCLUDE_SELECTOR, SKIP_ROOTS, USER_CONTENT]) {
        assert.ok(selector.length > 0);
        for (const part of selector.split(',')) assert.ok(part.trim().length > 0, selector);
    }
    assert.ok(EXCLUDE_SELECTOR.includes('input'), 'user input is never translated as content');
    assert.ok(SKIP_ROOTS.includes('#chat-messages'), 'the Main transcript stays out of the overlay');
    assert.ok(SKIP_ROOTS.includes('.chat-messages'), 'every Project transcript stays out of the overlay');
    assert.ok(SKIP_ROOTS.includes('#log-entries'), 'the log stream stays out of the observer');
    assert.ok(USER_CONTENT.includes('.nav-project-row'), 'a project name is never translated');
});

// ---------------------------------------------------------------------------
// Minimal DOM. Only what the overlay calls: element/text nodes, `closest` and
// `querySelectorAll` over compound selectors with a descendant combinator, a
// text-node TreeWalker, `replaceChildren`/`createTextNode` for inline composites,
// and a `dataset` that `[data-*]` queries can see.
// ---------------------------------------------------------------------------

const TOKEN = /[.#][\w-]+|\[[^\]]*\]|[a-zA-Z][\w-]*/g;

function matchesCompound(node, compound) {
    return (compound.match(TOKEN) || []).every((token) => {
        if (token[0] === '.') return node.classList.has(token.slice(1));
        if (token[0] === '#') return node.getAttribute('id') === token.slice(1);
        if (token[0] === '[') {
            const body = token.slice(1, -1);
            const eq = body.indexOf('=');
            if (eq < 0) return node.getAttribute(body) !== null;
            const want = body.slice(eq + 1).replace(/^["']|["']$/g, '');
            return node.getAttribute(body.slice(0, eq)) === want;
        }
        return node.tagName === token.toUpperCase();
    });
}

function matchesSelector(node, selector) {
    return selector.split(',').some((part) => {
        const compounds = part.trim().split(/\s+/);
        if (!matchesCompound(node, compounds[compounds.length - 1])) return false;
        let index = compounds.length - 2;
        let ancestor = node.parentElement;
        while (index >= 0) {
            if (!ancestor) return false;
            if (matchesCompound(ancestor, compounds[index])) index -= 1;
            ancestor = ancestor.parentElement;
        }
        return true;
    });
}

const doc = {
    createTreeWalker(root) {
        const texts = [];
        (function collect(node) {
            for (const child of node.childNodes || []) {
                if (child.nodeType === 3) texts.push(child);
                else collect(child);
            }
        })(root);
        let i = 0;
        return { nextNode: () => (i < texts.length ? texts[i++] : null) };
    },
    createTextNode(value) { return new Txt(value); },
};

class Txt {
    constructor(value) {
        this.nodeType = 3;
        this.nodeValue = String(value);
        this.parentElement = null;
        this.isConnected = true;
        this.ownerDocument = doc;
    }
}

class El {
    constructor(tag, attrs) {
        this.nodeType = 1;
        this.tagName = tag.toUpperCase();
        this.attrs = new Map(Object.entries(attrs || {}).map(([k, v]) => [k, String(v)]));
        this.dataset = {};
        this.childNodes = [];
        this.parentElement = null;
        this.isConnected = true;
        this.ownerDocument = doc;
    }

    get classList() {
        return new Set(String(this.attrs.get('class') || '').split(/\s+/).filter(Boolean));
    }

    set textContent(value) { this.replaceChildren(new Txt(value)); }

    get textContent() { return this.childNodes.map((n) => (n.nodeType === 3 ? n.nodeValue : n.textContent)).join(''); }

    get firstChild() { return this.childNodes[0] || null; }
    get lastChild() { return this.childNodes.at(-1) || null; }
    get title() { return this.getAttribute('title') ?? ''; }
    set title(value) { this.setAttribute('title', value); }
    hasAttribute(name) { return this.getAttribute(name) !== null; }

    getAttribute(name) {
        if (name.startsWith('data-')) {
            const key = name.slice(5).replace(/-([a-z])/g, (m, c) => c.toUpperCase());
            return this.dataset[key] === undefined ? null : this.dataset[key];
        }
        return this.attrs.has(name) ? this.attrs.get(name) : null;
    }

    setAttribute(name, value) { this.attrs.set(name, String(value)); }

    replaceChild(node, old) { this.replaceChildren(...this.childNodes.map((child) => child === old ? node : child)); }

    replaceChildren(...nodes) {
        for (const node of this.childNodes) if (!nodes.includes(node)) node.parentElement = null;
        this.childNodes = nodes;
        for (const node of nodes) node.parentElement = this;
    }

    closest(selector) {
        for (let node = this; node; node = node.parentElement) {
            if (matchesSelector(node, selector)) return node;
        }
        return null;
    }

    querySelectorAll(selector) {
        const found = [];
        (function collect(node) {
            for (const child of node.childNodes) {
                if (child.nodeType !== 1) continue;
                if (matchesSelector(child, selector)) found.push(child);
                collect(child);
            }
        })(this);
        return found;
    }
}

function el(tag, attrs, ...children) {
    const node = new El(tag, attrs);
    for (const child of children) {
        const kid = typeof child === 'string' ? new Txt(child) : child;
        kid.parentElement = node;
        node.childNodes.push(kid);
    }
    return node;
}

/** The chrome/user-content mix the review found: a project row, a file row, a plain button. */
function sampleTree() {
    return el('div', {},
        el('div', { class: 'nav-project-item' },
            el('button', { class: 'nav-row nav-project-row', title: 'Delete old logs' },
                el('span', { class: 'nav-row-label' }, 'Delete old logs')),
            el('button', {
                class: 'nav-project-kebab', title: 'Project actions',
                'aria-label': 'Actions for Delete old logs',
            }, '⋯')),
        el('div', { class: 'files-entry' },
            el('span', { class: 'files-entry-name' }, 'Settings'),
            el('span', { class: 'files-entry-meta' }, '12 B')),
        el('h2', { id: 'project-panel-title' }, 'Delete old logs'),
        el('button', { class: 'nav-row', title: 'Settings' },
            el('span', { class: 'nav-row-label' }, 'Settings')),
        el('input', { placeholder: 'Search', title: 'Search' }));
}

const text = (node) => node.childNodes[0].nodeValue;

function snapshot(root) {
    const out = [];
    (function collect(node) {
        for (const child of node.childNodes) {
            if (child.nodeType === 3) { out.push(child.nodeValue); continue; }
            for (const attr of ['placeholder', 'title', 'aria-label']) {
                const value = child.getAttribute(attr);
                if (value !== null) out.push(`${attr}=${value}`);
            }
            collect(child);
        }
    })(root);
    return out;
}

test('owner-supplied names are left alone while the chrome around them is translated', () => {
    applyPayload(RU);
    const root = sampleTree();
    const [projectItem, filesEntry, panelTitle, plainRow, input] = root.childNodes;
    createTranslator().applyTo(root);

    // A project named "Delete old logs" must not become "Удалить old logs".
    assert.equal(text(projectItem.childNodes[0].childNodes[0]), 'Delete old logs');
    assert.equal(projectItem.childNodes[0].getAttribute('title'), 'Delete old logs');
    assert.equal(panelTitle.childNodes[0].nodeValue, 'Delete old logs');
    // A file named "Settings" stays a file name, not the Settings page.
    assert.equal(text(filesEntry.childNodes[0]), 'Settings');
    // A composed label merely embedding the name has no exact key and stays.
    assert.equal(projectItem.childNodes[1].getAttribute('aria-label'), 'Actions for Delete old logs');

    // The gate is not a blanket off-switch: siblings and metadata still translate.
    assert.equal(text(filesEntry.childNodes[1]), '12 Б');
    assert.equal(text(plainRow.childNodes[0]), 'Настройки');
    assert.equal(plainRow.getAttribute('title'), 'Настройки');
    // Inputs are excluded as content but their chrome attributes are translated.
    assert.equal(input.getAttribute('placeholder'), 'Поиск');
});

test('authored content outside a transcript keeps every text and attribute and reports no miss', () => {
    applyPayload(RU);
    assert.ok(SKIP_ROOTS.includes('[data-i18n-authored]'));
    const authored = (node) => { node.dataset.i18nAuthored = ''; return node; };
    // A delivered document in the reader: a file named like a known word, an unknown size
    // line, and Markdown whose link and image reference carry author titles.
    const identity = authored(el('div', { class: 'document-reader-identity' },
        el('h2', { class: 'document-reader-title' }, 'Settings'),
        el('div', { class: 'document-reader-meta' }, 'Quarterly numbers')));
    const link = el('a', { class: 'md-link', href: 'https://example.com/', title: 'Settings' }, 'Search');
    const content = authored(el('div', { class: 'document-reader-markdown' },
        el('p', {}, link, ' and the rest'),
        el('span', { title: 'Quarterly numbers', 'aria-label': 'Main Chat' }, 'Image: chart')));
    const body = el('div', { class: 'document-reader-body', 'aria-label': 'Search' }, content);
    const close = el('button', { class: 'btn btn-default', title: 'Settings' }, 'Settings');
    const root = el('dialog', { class: 'document-reader' }, identity, el('div', {}, close), body);
    const before = [...snapshot(identity), ...snapshot(content)];
    const translator = createTranslator();
    translator.applyTo(root);
    // What the observer hands over after a later write inside: the element, then its text.
    translator.applyTo(link);
    translator.applyTo(link.childNodes[0]);
    assert.deepEqual([...snapshot(identity), ...snapshot(content)], before, 'known and unknown authored strings stay');
    assert.deepEqual(pendingMisses(), [], 'and none is reported as a miss');
    // The reader's own chrome around it is still translated.
    assert.deepEqual([text(close), close.getAttribute('title'), body.getAttribute('aria-label')],
        ['Настройки', 'Настройки', 'Поиск']);
});

test('a help paragraph of several sentences is an ordinary key; only the memory\'s own bound refuses', () => {
    applyPayload(RU);
    const sentence = 'Interface language for this installation: the desktop window, browsers, the Telegram app and ' +
        'Ouroboros\'s own lines about tasks. Translations are generated by the light model and stored as install data.';
    const paragraph = `${sentence}\n           ${sentence}\n           ${sentence}`;   // a template literal's layout
    const key = [sentence, sentence, sentence].join(' ');
    assert.ok(key.length > 400 && key.length < 2000, String(key.length));
    const copy = el('div', { class: 'settings-section-copy' }, paragraph);
    const root = el('div', {}, copy, el('div', {}, 'x'.repeat(2001)));
    createTranslator().applyTo(root);
    assert.deepEqual(pendingMisses(), [key], 'reported as the reader sees it: one space per line break; the over-long string is not reported');
    applyPayload({ ...RU, entries: { ...RU.entries, [key]: { text: 'Абзац.' } } });
    createTranslator().applyTo(root);
    assert.equal(copy.textContent, 'Абзац.', 'the collapsed key finds the entry whatever the source layout');
    applyPayload(RU);
});

test('untranslated chrome is reported as a miss; volatile strings and user content are not', async () => {
    applyPayload(RU);
    const root = el('div', {},
        el('span', { class: 'nav-row-label' }, 'Files'),
        el('span', { class: 'files-entry-meta' }, '12 B'),
        el('span', {}, '⋯'),
        el('span', { class: 'files-entry-name' }, 'README'),
        el('span', { class: 'files-entry-meta' }, '2026-10-03T10:00:00Z'));
    createTranslator().applyTo(root);
    assert.deepEqual(pendingMisses(), ['Files']);
    sent.length = 0;
    await flushMisses();
    assert.equal(sent[0].items[0].context.role, 'span');
});

test('a text in another alphabet is never asked for, whatever numbers stand in it; an English line with a number is', () => {
    applyPayload(RU);
    const theirs = ['Встреча с Зоей в 14:05', 'Проект 7', 'Оплата 41,07 $ из 50,00 $', 'Зоя, тел. +7 912 555-01-00', '2026年12月25日 14:05'];
    createTranslator().applyTo(el('div', {}, ...[...theirs, 'Meeting at 14:05', '7 GB'].map((words) => el('span', {}, words))));
    assert.deepEqual(pendingMisses(), ['Meeting at {n}', '{n} GB']);
    applyPayload(EN);
});

test('a scoped word wins only inside its scope and restores like any other', () => {
    applyPayload(RU);
    const themes = el('div', {}, el('button', {}, 'Light'), el('button', {}, 'System'));
    themes.dataset.themeControl = '';
    const root = el('div', {}, themes, el('button', {}, 'Light'));
    const translator = createTranslator();
    translator.applyTo(root);
    assert.equal(text(themes.childNodes[0]), 'Светлая');
    assert.equal(text(themes.childNodes[1]), 'Системная');
    assert.equal(text(root.childNodes[1]), 'Лёгкий');
    translator.restore(root);
    assert.equal(text(themes.childNodes[0]), 'Light');
    assert.equal(text(root.childNodes[1]), 'Light');
});

test('context mode scopes keep option precedence without borrowing another label’s scope order', (t) => {
    t.after(() => applyPayload(EN));
    const strip = '.chat-context-strip', option = '[data-mode="low"]';
    const custom = `${strip} .custom-label`, unrelated = 'Light' + SCOPE_SEPARATOR + option;
    const key = (scope) => 'Low' + SCOPE_SEPARATOR + scope;
    const entry = (text) => ({ text, provenance: 'owner' });
    const entries = {
        [unrelated]: entry('Clair'),
        [key(custom)]: entry('Personnalisé'),
        [key(strip)]: entry('Réduit'),
        Low: entry('Faible'),
    };
    const mode = el('button', {}, el('span', { class: 'custom-label' }, 'Low'));
    mode.dataset.mode = 'low';
    el('div', { class: 'chat-context-strip' }, mode);
    const label = mode.firstChild;
    const checked = [];
    const closest = label.closest.bind(label);
    label.closest = (scope) => { checked.push(scope); return closest(scope); };

    applyPayload({ language: 'fr', entries });
    assert.equal(translateString('Low', label), 'Personnalisé');
    assert.deepEqual(checked, [custom]);

    delete entries[key(custom)];
    delete entries[unrelated];
    entries[key(option)] = entry('Court');
    applyPayload({ language: 'fr', entries });
    assert.equal(translateString('Low', label), 'Court');
    assert.equal(sentence('Low', { scope: strip }), 'Court');
    assert.equal(translateString('Low', el('span', {}, 'Low')), 'Faible');

    entries[key(option)] = { text: 'Périmé', provenance: 'generated', source: 'Earlier wording' };
    applyPayload({ language: 'fr', entries });
    assert.equal(translateString('Low', label), 'Réduit');
    assert.equal(sentence('Low', { scope: strip }), 'Réduit');
});

test('an inline composite translates as one sentence, keeps <code> verbatim, and restores its nodes', () => {
    applyPayload(RU);
    const code = el('code', {}, 'pt-BR');
    const help = el('div', { class: 'settings-inline-note' }, 'Type a code such as ', code, ' or a name.');
    const root = el('div', {}, help);
    const translator = createTranslator();
    translator.applyTo(root);
    assert.equal(help.textContent, 'Введите код, например pt-BR, или название.');
    assert.ok(help.childNodes.includes(code), 'the original <code> element is reused, not cloned');
    assert.equal(code.textContent, 'pt-BR');
    // Idempotent: a second pass starts from the stashed English, not from the translation.
    translator.applyTo(root);
    assert.equal(help.textContent, 'Введите код, например pt-BR, или название.');
    translator.restore(root);
    assert.equal(help.textContent, 'Type a code such as pt-BR or a name.');
    assert.equal(help.childNodes.length, 3);
});

test('an inline composite with a mutable slot translates and restores its exact English', () => {
    applyPayload(RU);
    const strong = el('strong', {}, 'Settings');
    const line = el('p', {}, 'Open ', strong, ' now');
    const root = el('div', {}, line);
    const translator = createTranslator();
    translator.applyTo(root);
    assert.equal(line.textContent, 'Откройте Настройки сейчас');
    assert.ok(line.childNodes.includes(strong), 'the <strong> element is reused');
    assert.equal(strong.textContent, 'Настройки', 'the slot text is translated in place');
    translator.applyTo(root);
    assert.equal(line.textContent, 'Откройте Настройки сейчас', 'idempotent');
    translator.restore(root);
    assert.equal(line.textContent, 'Open Settings now', 'the English inside the slot comes back too');
    assert.equal(strong.textContent, 'Settings');
    // The same through a language switch on the document.
    applyPayload(EN);
});

// Use the shared mark's actual shape: a single text label, then a decorative span with an SVG.
function externalLinkFixture(html) {
    const match = / href="([^"]+)"[^>]*>([^<]+)<span class="external-link-mark" aria-hidden="true"><svg\b/.exec(html);
    assert.ok(match, 'the producer draws a decorative mark beside the label');
    return el('a', { href: match[1] }, match[2], el('span', { class: 'external-link-mark', 'aria-hidden': 'true' }, el('svg')));
}

test('a Skills external link keeps the scoped pin saved with a typed arrow', (t) => {
    t.after(() => applyPayload(EN));
    const scope = '.skills-sheet';
    const irrelevant = '.theme-sheet';
    applyPayload({ language: 'fr', english: false, entries: {
        ['Light' + SCOPE_SEPARATOR + irrelevant]: { text: 'Clair', provenance: 'owner' },
        'Discussion': { text: 'Discussion ordinaire', provenance: 'owner' },
        'Discussion ↗': { text: 'Forum ↗', provenance: 'owner' },
        ['Discussion ↗' + SCOPE_SEPARATOR + scope]: { text: 'Espace de discussion ↗', provenance: 'owner' },
    } });
    const link = () => externalLinkFixture(externalLinkHtml('https://example.com/forum', 'Discussion'));
    const scoped = link();
    const matched = [];
    const closest = scoped.closest.bind(scoped);
    scoped.closest = selector => {
        if (selector === scope || selector === irrelevant) matched.push(selector);
        return closest(selector);
    };
    const ordinary = link();
    const bare = el('span', {}, 'Discussion');
    const mark = scoped.childNodes[1];
    const root = el('div', {}, el('div', { class: 'skills-sheet' }, scoped), ordinary, bare);
    const translator = createTranslator();
    translator.applyTo(root);
    assert.deepEqual([text(scoped), text(ordinary), text(bare)], ['Espace de discussion ', 'Discussion ordinaire ', 'Discussion ordinaire']);
    assert.deepEqual(matched, [scope], 'the earlier spelling is a candidate, the unrelated scope is not');
    assert.equal(scoped.childNodes[1], mark, 'the SVG-bearing mark is untouched; there is no typed arrow');
    translator.applyTo(root);
    assert.equal(text(scoped), 'Espace de discussion ');
    assert.deepEqual(pendingMisses(), []);
    translator.restore(root);
    assert.equal(text(scoped), 'Discussion ');
    assert.equal(scoped.childNodes[1], mark);
});

const skillDetailScope = SCOPE_SEPARATOR + '.skills-detail-sheet';
const skillDetailOldKey = 'Discussion ↗' + skillDetailScope;
for (const [name, competingEntries, provenance, expected] of [
    ['without an old key', {}, 'owner', 'Salon personnel'],
    ['over a global generated old key', { 'Discussion ↗': { text: 'Forum généré', provenance: 'generated' } }, 'owner', 'Salon personnel'],
    ['over a scoped imported old key', { [skillDetailOldKey]: { text: 'Ancienne', provenance: 'imported' } }, 'owner', 'Salon personnel'],
    ['in a same-scope owner tie', { [skillDetailOldKey]: { text: 'Ancienne', provenance: 'owner' } }, 'owner', 'Salon personnel'],
    ['behind a stronger old key', { [skillDetailOldKey]: { text: 'Ancienne', provenance: 'owner' } }, 'imported', 'Ancienne'],
]) {
    test(`a marked link resolves the current scoped entry ${name}`, (t) => {
        t.after(() => applyPayload(EN));
        applyPayload({ language: 'fr', entries: { ...competingEntries,
            ['Discussion' + skillDetailScope]: { text: 'Salon personnel', provenance },
        } });
        const link = externalLinkFixture(externalLinkHtml('https://example.com/forum', 'Discussion'));
        const mark = link.childNodes[1];
        createTranslator().applyTo(el('div', { class: 'skills-detail-sheet' }, link));
        assert.equal(text(link), expected + ' ');
        assert.equal(link.childNodes[1], mark);
        assert.deepEqual(pendingMisses(), []);
    });
}

for (const [label, expected] of [
    ['↗ Salon', 'Salon'], ['Salon ↗\uFE0F', 'Salon'], ['Salon ↗\u200F', 'Salon\u200F'],
    ['Aller ↗ au salon', 'Aller ↗ au salon'],
]) {
    test(`a marked link normalizes only a decorative edge arrow in ${JSON.stringify(label)}`, (t) => {
        t.after(() => applyPayload(EN));
        applyPayload({ language: 'fr', entries: { 'Discussion ↗': { text: label, provenance: 'owner' } } });
        const marked = externalLinkFixture(externalLinkHtml('https://example.com/forum', 'Discussion'));
        const mark = marked.childNodes[1];
        const ordinary = el('a', {}, 'Discussion ↗');
        const nested = el('a', {}, el('em', {}, 'Discussion ↗'));
        const bare = el('span', {}, 'Discussion');
        createTranslator().applyTo(el('div', {}, marked, ordinary, nested, bare));
        assert.deepEqual([text(marked), text(ordinary), nested.textContent, text(bare)], [expected + ' ', label, label, 'Discussion']);
        assert.equal(marked.childNodes[1], mark);
    });
}

test('refreshing after unpin restores the scoped import, and switching to English restores the original marked link', async () => {
    const link = externalLinkFixture(externalLinkHtml('https://example.com/forum', 'Discussion'));
    const root = el('div', { class: 'skills-detail-sheet' }, link);
    const original = [...link.childNodes];
    const imported = { [skillDetailOldKey]: { text: 'Salon importé ↗', provenance: 'imported' } };
    await withBrowser(root, async ({ deliver }) => {
        try {
            await setLanguage('fr', { language: 'fr', entries: { ...imported,
                ['Discussion' + skillDetailScope]: { text: 'Salon personnel', provenance: 'owner' },
            } });
            assert.equal(text(link), 'Salon personnel ');
            deliver([{ type: 'characterData', target: original[0] }]);
            assert.equal(text(link), 'Salon personnel ');
            await setLanguage('fr', { language: 'fr', entries: imported });
            assert.equal(text(link), 'Salon importé ');
        } finally { await setLanguage('en', EN); }
        assert.equal(text(link), 'Discussion ');
        assert.deepEqual(link.childNodes, original);
    });
});

test('a pinned two-link sentence keeps translated labels and reordered live slots, with one arrow per link', (t) => {
    t.after(() => applyPayload(EN));
    const source = 'See <1>Discussion ↗</1> and <2>Documentation ↗</2>.';
    const scope = '.skills-sheet';
    applyPayload({ language: 'fr', english: false, entries: {
        [source]: { text: 'Consultez <1>le forum ↗</1> et <2>les documents ↗</2>.', provenance: 'owner' },
        [source + SCOPE_SEPARATOR + scope]: { text: 'Lisez <2>le guide ↗</2>, puis <1>le forum ↗</1>.', provenance: 'owner' },
    } });
    const discussion = externalLinkFixture(externalLinkHtml('https://example.com/forum', 'Discussion'));
    const docs = externalLinkFixture(externalLinkHtml('https://example.com/docs', 'Documentation'));
    const marks = [discussion.childNodes[1], docs.childNodes[1]];
    const line = el('p', {}, 'See ', discussion, ' and ', docs, '.');
    const originalNodes = [...line.childNodes];
    const root = el('div', { class: 'skills-sheet' }, line);
    const translator = createTranslator();
    translator.applyTo(root);
    assert.deepEqual([text(line), text(docs), text(discussion)], ['Lisez ', 'le guide ', 'le forum ']);
    assert.equal(line.childNodes[1], docs);
    assert.equal(line.childNodes[3], discussion);
    assert.deepEqual([docs.getAttribute('href'), discussion.getAttribute('href')], ['https://example.com/docs', 'https://example.com/forum']);
    assert.deepEqual([discussion.childNodes[1], docs.childNodes[1]], marks);
    assert.doesNotMatch(line.textContent, /↗/);
    const translatedNodes = line.childNodes;
    translator.applyTo(docs.childNodes[0]);
    translator.applyTo(root);
    assert.equal(line.childNodes, translatedNodes, 'a later observation does not rewrite the slots');
    assert.deepEqual(pendingMisses(), []);
    translator.restore(root);
    assert.deepEqual(line.childNodes, originalNodes);
    assert.deepEqual([text(discussion), text(docs)], ['Discussion ', 'Documentation ']);
    assert.deepEqual([discussion.childNodes[1], docs.childNodes[1]], marks);
});

test('a current two-link sentence beats a scoped import for the earlier key, and normalizes arrows inside its moved slots', (t) => {
    t.after(() => applyPayload(EN));
    applyPayload({ language: 'fr', entries: {
        ['See <1>Discussion ↗</1> and <2>Documentation ↗</2>.' + skillDetailScope]: { text: 'Version importée <1>ancienne</1> et <2>documentation</2>.', provenance: 'imported' },
        ['See <1>Discussion</1> and <2>Documentation</2>.' + skillDetailScope]: { text: 'Lisez <2>↗ le guide</2>, puis <1>le forum ↗\uFE0F\u200F</1>.', provenance: 'owner' },
    } });
    const forum = externalLinkFixture(externalLinkHtml('https://example.com/forum', 'Discussion'));
    const docs = externalLinkFixture(externalLinkHtml('https://example.com/docs', 'Documentation'));
    const marks = [forum.childNodes[1], docs.childNodes[1]];
    const line = el('p', {}, 'See ', forum, ' and ', docs, '.');
    const root = el('div', { class: 'skills-detail-sheet' }, line);
    const translator = createTranslator();
    translator.applyTo(root);
    assert.deepEqual([text(forum), text(docs)], ['le forum\u200F ', 'le guide ']);
    assert.equal(line.childNodes[1], docs);
    assert.equal(line.childNodes[3], forum);
    assert.deepEqual([forum.childNodes[1], docs.childNodes[1]], marks);
    assert.doesNotMatch(line.textContent, /↗/);
});

test('the MCP sign-in link uses its earlier arrow-bearing translation with the shared mark', (t) => {
    t.after(() => applyPayload(EN));
    const mcp = readFileSync(new URL('../modules/mcp_settings.js', import.meta.url), 'utf8');
    const label = /data-mcp-sign-in-link>([^<$]+)\$\{EXTERNAL_LINK_MARK\}<\/a>/.exec(mcp)?.[1];
    assert.equal(label, 'Open the sign-in page ');
    const link = externalLinkFixture(`<a href="https://example.com/login" data-mcp-sign-in-link>${label}${EXTERNAL_LINK_MARK}</a>`);
    link.dataset.mcpSignInLink = '';
    const mark = link.childNodes[1];
    applyPayload({ language: 'fr', english: false, entries: {
        'Open the sign-in page ↗': { text: 'Ouvrir la page de connexion ↗', provenance: 'imported' },
    } });
    const root = el('div', {}, link);
    const translator = createTranslator();
    translator.applyTo(root);
    assert.equal(text(link), 'Ouvrir la page de connexion ');
    assert.equal(link.childNodes[1], mark);
    translator.restore(root);
    assert.equal(text(link), label);
    assert.equal(link.childNodes[1], mark);
});

test('mounted Skills sign-in keeps its catalog wording across overlay passes and dictionary revisions', async () => {
    const english = 'Open the sign-in page';
    const imported = 'Ouvrir la page de connexion';
    const scoped = 'Ouvrir pour ce service';
    // The saved key's exact selector is `.skills-tray-text > a`; the node stub
    // matches ancestors, so the direct-parent assertion below carries that part.
    const scope = '.skills-tray-text';
    const code = CODE_PREFIX + 'skills.sign_in.open_link';
    const fr = { language: 'fr', revision: 1, entries: {
        [code]: { text: `↗ ${english}`, provenance: 'owner' },
        [`${english} ↗`]: { text: `${imported} ↗`, provenance: 'imported' },
        [`${english} ↗${SCOPE_SEPARATOR}${scope}`]: { text: `${scoped} ↗`, provenance: 'imported' },
    } };
    applyPayload(fr);
    const url = 'https://example.com/login';
    const markup = () => signInEditorHtml({ label: 'Example' }, { kind: 'waiting', url });
    const asTray = (link) => {
        const sentence = el('span', {}, 'Waiting for you to finish at ', el('span', {}, 'Example'), '…');
        sentence.childNodes[1].dataset.i18nAuthored = '';
        return el('p', { class: 'skills-tray-text' }, sentence, ' ', link);
    };
    const asSkillsLink = (html) => {
        const link = externalLinkFixture(html);
        link.dataset.signInLink = '';
        if (/data-sign-in-link data-i18n-skip>/.test(html)) link.dataset.i18nSkip = '';
        return link;
    };
    const html = markup();
    assert.match(html, /<p class="skills-tray-text"><span>Waiting for you to finish at <span data-i18n-authored>Example<\/span>…<\/span> <a class="skills-link"[^>]*data-sign-in-link/);
    assert.doesNotMatch(html, /<span><a class="skills-link"/, 'the saved direct-child scope is the link\'s own');
    assert.equal(html.split(EXTERNAL_LINK_MARK).length, 2);
    const link = asSkillsLink(html);
    const mark = link.childNodes[1];
    const mcp = externalLinkFixture(externalLinkHtml(url, english));
    const paste = el('input', { value: 'unfinished return address' });
    const line = asTray(link);
    assert.equal(link.parentElement, line, 'the link is a direct child of .skills-tray-text');
    const tray = el('div', { class: 'skills-tray' }, line, paste);
    const root = el('div', {}, tray, mcp);
    root.childNodes[0].dataset.signInGroups = '';
    root.querySelector = (selector) => root.querySelectorAll(selector)[0];
    root.addEventListener = root.removeEventListener = () => {};
    await withBrowser(root, async ({ deliver }) => {
        root.ownerDocument = { ...doc, defaultView: globalThis.window = new EventTarget() };
        const unmount = mountSkillSignIn(root, 'example', { status: { services: [] } });
        try {
            createTranslator().applyTo(root);
            assert.equal(text(link), english + ' ');
            assert.equal(text(mcp), imported + ' ');
            await setLanguage('fr', { ...fr, revision: 2, entries: { ...fr.entries, [code]: { text: 'Accès personnel ↗', provenance: 'owner' } } });
            deliver([{ type: 'characterData', target: link.childNodes[0] }]);
            assert.equal(text(link), 'Accès personnel ');
            await setLanguage('en', EN);
            assert.equal(text(link), english + ' ');
            assert.equal(text(mcp), english + ' ');
            await setLanguage('fr', fr);
            assert.equal(text(link), english + ' ');
            const { [code]: _pin, ...entries } = fr.entries;
            await setLanguage('fr', { ...fr, revision: 3, entries });
            assert.equal(text(link), scoped + ' ', 'missing catalog code uses the existing scoped overlay');
            assert.ok(pendingMisses().includes(code), 'the catalog miss is still reported');
            assert.equal(text(mcp), imported + ' ');
            const openedWithoutCode = asSkillsLink(markup());
            createTranslator().applyTo(el('div', { class: 'skills-tray' }, asTray(openedWithoutCode)));
            assert.equal(text(openedWithoutCode), scoped + ' ', 'the overlay also works on initial render without a code entry');
            await setLanguage('fr', fr);
            assert.equal(text(link), english + ' ', 'pinning again wins over the text entry');
            assert.equal(link.childNodes[1], mark);
            assert.equal(link.getAttribute('href'), url);
            assert.equal(root.childNodes[0].childNodes[1], paste);
            assert.equal(paste.getAttribute('value'), 'unfinished return address');
        } finally {
            unmount();
            await setLanguage('en', EN);
        }
    });
});

test('producer-written and skip-marked nodes are never overlay keys', () => {
    applyPayload(RU);
    const status = el('div', {}, 'Русский: 5 translated · 2 pending');
    status.dataset.i18nSkip = '';
    const root = el('div', {}, status, el('span', {}, 'Files'));
    createTranslator().applyTo(root);
    assert.deepEqual(pendingMisses(), ['Files']);
    applyPayload(EN);
});

test('a producer-written fmt result is left alone by the overlay', () => {
    applyPayload(RU);
    const target = el('span', {});
    const root = el('div', {}, target);
    assert.equal(fmtInto(target, 'New task in {name}', { name: 'Settings' }), 'Новая задача в Settings');
    assert.equal(target.dataset.i18nFmt, 'New task in {name}');
    createTranslator().applyTo(root);
    // Without the mark the overlay would see "Settings" inside and must not re-touch it.
    assert.equal(target.textContent, 'Новая задача в Settings');
});

test('what fmt filled is a finished phrase wherever it is put: its template is asked for, never the names and numbers in it', () => {
    // English first: a page that turns to another language keeps phrases its producers do not say again.
    applyPayload(EN);
    const early = el('button', { title: fmt('Remove {name}', { name: 'alice@private.test' }) }, 'Remove');
    applyPayload(RU);
    const meta = fmt('{name} · last seen {when}', { name: 'Alice Quill', when: '3 minutes ago' });
    const row = el('button', { 'aria-label': fmt('Use {name} in rotation', { name: 'alice@private.test' }) }, 'Use');
    const root = el('div', {}, early, row, el('span', {}, meta), el('span', {}, 'Paused by you'));
    createTranslator().applyTo(root);
    assert.equal(tx(fmt('{name}: {message}', { name: 'Atlas', message: 'the server closed the connection' })), 'Atlas: the server closed the connection');
    // Both directions: the names never leave, while each template and the plain labels beside them are asked for.
    assert.deepEqual(pendingMisses(), ['{name} · last seen {when}', 'Use {name} in rotation', 'Remove', 'Use', 'Paused by you', 'Remove {name}'],
        'a template of values alone has no words to ask for');
    // Later passes of the overlay, with newer numbers in the same phrase, leave it too.
    const clock = (minutes) => fmt('{name} · last seen {when}', { name: 'Alice Quill', when: `${minutes} minutes ago` });
    applyPayload({ ...RU, revision: 8 });
    root.childNodes[2].childNodes[0].nodeValue = clock(44);
    createTranslator().applyTo(root);
    assert.deepEqual(pendingMisses().filter((key) => /Quill|private/.test(key)), []);
    applyPayload(EN);
});

test('a finished phrase is known as the page reads it back and in a line of pieces, and it never hides a real label', () => {
    applyPayload(RU);
    // Filled with an escaped name, and with markup that parts the phrase into text nodes: what the page then holds.
    fmt('Show {name}', { name: 'Alice&#39;s &quot;lab&quot; &amp; co' });
    fmt('Confirmed in the room of {name}', { name: '<span data-i18n-authored>Sources</span>' });
    const line = `7 files · ${fmt('Opened {when} by {name}', { when: '3 min ago', name: 'Alice Quill' })} · read only`;
    // Facts of one phrase among others, and a dot that markup left at the edge.
    const facts = `${fmt('{name} · seen {when}', { name: 'Bob Reed', when: '2 days ago' })} · 5 tasks`, edge = ` · ${fmt('Run by {name}', { name: 'Bob Reed' })}`;
    // Sentences parted by a space, as a toast or a question over several paragraphs joins them.
    const sentences = `Could not save. ${fmt('Stopped {name}. Its log is kept.', { name: 'Dr. Quill' })}\n\nNothing else changed.`;
    // The line around a phrase may close it with a stop or open with its capital.
    const closed = `${fmt('kept by {name}', { name: 'Carol Reed' })}. ${fmt('{name} left', { name: 'dan quill' }).replace('d', 'D')}.`;
    // A value said alone may spell a label, inside markup too ("Sources" above).
    fmt('{word}', { word: 'Accept' });
    createTranslator().applyTo(el('div', {}, el('span', {}, 'Show Alice\'s "lab" & co'), el('span', {}, 'Confirmed in the room of ', el('b', {}, el('span', {}, '…'))),
        el('span', { title: line }, 'Read only'), el('span', { title: facts }, edge), el('p', { title: closed }, sentences), el('button', {}, 'Accept'), el('button', {}, 'Sources')));
    assert.deepEqual(pendingMisses(), ['Show {name}', 'Confirmed in the room of {name}', 'Opened {when} by {name}', '{name} · seen {when}', 'Run by {name}', 'Stopped {name}. Its log is kept.', 'kept by {name}', '{name} left', 'Confirmed in the room of', 'Read only', 'Accept', 'Sources',
        '{n} files', 'read only', '{n} tasks'], 'the page\'s own facts beside a finished phrase are still asked for');
    applyPayload(EN);
});

test('a finished phrase on the page changes its words in place when its translation arrives or the language changes', () => {
    const page = el('div', {});
    return withBrowser(page, () => {
        applyPayload({ ...RU, entries: { Settings: { text: 'Настройки' } } });
        const kept = fmt('Kept by {name}', { name: 'Settings' });
        // A word of the page inside a phrase (`own`) is said again with it, in a phrase inside a phrase as well; a name that
        // spells the same word stays a name.
        const state = (name) => fmt('{name}: {state}', { name, state: { own: 'Settings' } });
        assert.equal(fmt('Kept{note}', { note: { own: false } }), 'Kept', 'no word is no word');
        const add = (...nodes) => { for (const node of nodes) { node.parentElement = page; page.childNodes.push(node); } };
        add(el('p', { title: fmt('Use {name} now', { name: 'Settings' }) }, `${kept} · 3 files`), el('p', {}, `${kept} `, el('strong', {}, 'Settings')),
            el('p', {}, fmt('{line}.{note}', { line: kept, note: ` ${fmt('{name} said no', { name: 'Quill' })}` })), el('p', {}, fmt('{word}', { word: 'Settings' })),
            el('p', {}, fmt('{when}, {line}', { when: { own: 'Now' }, line: state('Quill') })), el('p', {}, `${state('Settings')}.`));
        const shown = () => [text(page.childNodes[0]), page.childNodes[0].getAttribute('title'), text(page.childNodes[1]), text(page.childNodes[1].childNodes[1]),
            text(page.childNodes[2]), text(page.childNodes[4])];
        applyPayload({ ...RU, entries: { Settings: { text: 'Настройки' } } });
        assert.deepEqual(shown(), ['Kept by Settings · 3 files', 'Use Settings now', 'Kept by Settings ', 'Настройки', 'Kept by Settings. Quill said no', 'Now, Quill: Настройки'],
            'a phrase beside a tag is no part of one sentence with it');
        const next = { ...RU, revision: 2, entries: { 'Kept by {name}': { text: 'Хранит {name}' }, 'Use {name} now': { text: 'Взять {name}' }, '{n} files': { text: 'файлов: {n}' },
            Settings: { text: 'Параметры' }, Now: { text: 'Сейчас' } } };
        for (let pass = 0; pass < 2; pass += 1) applyPayload(next);
        assert.deepEqual(shown(), ['Хранит Settings · файлов: 3', 'Взять Settings', 'Хранит Settings ', 'Параметры', 'Хранит Settings. Quill said no', 'Сейчас, Quill: Параметры'],
            'a phrase inside a phrase too, and a name in it stays');
        assert.equal(text(page.childNodes[5]), 'Settings: Параметры.', 'the stop its line gave it stays');
        // Back to English, also for a control that was out of the page meanwhile.
        const away = page.childNodes.pop();
        applyPayload(EN);
        translateNow(away, { returning: true });
        assert.deepEqual([...shown(), text(away)], ['Kept by Settings · 3 files', 'Use Settings now', 'Kept by Settings ', 'Settings', 'Kept by Settings. Quill said no',
            'Now, Quill: Settings', 'Settings: Settings.']);
        assert.deepEqual(pendingMisses(), []);
    });
});

test('a phrase given to another one as a word of the page goes back to English with it', () => {
    const page = el('div', {});
    return withBrowser(page, () => {
        applyPayload({ ...RU, entries: { 'Dictate · {line}': { text: 'Диктовать · {line}' }, 'On {host}': { text: 'На {host}' } } });
        const mic = el('p', { title: fmt('Dictate · {line}', { line: { own: fmt('On {host}', { host: 'quill.lan' }) } }) }, '');
        mic.parentElement = page;
        page.childNodes.push(mic);
        assert.equal(mic.getAttribute('title'), 'Диктовать · На quill.lan');
        applyPayload(EN);
        assert.equal(mic.getAttribute('title'), 'Dictate · On quill.lan');
    });
});

test('a line of facts is translated and asked for fact by fact, and an entry for the whole line still answers first', () => {
    applyPayload({ ...RU, entries: { 'Built in': { text: 'Встроенный' }, '{n} files': { forms: { one: '{n} файл', few: '{n} файла', many: '{n} файлов' } },
        'Official · {n} votes': { text: 'Официальный, голосов: {n}', provenance: 'owner' } } });
    const row = el('p', { title: 'Built in · 21 files' }, 'Built in · 3 files · read only'), quill = el('span', {}, 'Settings');
    quill.dataset.i18nAuthored = '';
    const page = el('div', {}, row, el('p', {}, 'Official · 7 votes'), el('p', {}, 'Built in · ', el('strong', {}, '3 files'), ' · edited'),
        el('p', {}, 'Built in · ', quill, ' · asleep'), el('p', {}, 'A question.\n\nBuilt in · asked'));
    createTranslator().applyTo(page);
    assert.deepEqual([text(row), row.getAttribute('title')], ['Встроенный · 3 файла · read only', 'Встроенный · 21 файл'], 'each count picks its own form');
    assert.equal(text(page.childNodes[1]), 'Официальный, голосов: 7');
    const [before, name, after] = page.childNodes[3].childNodes;
    assert.deepEqual([before.nodeValue, text(name), after.nodeValue], ['Встроенный · ', 'Settings', ' · asleep'], 'a dot at the edge parts a fact too');
    assert.deepEqual(pendingMisses(), ['read only', 'asleep', 'A question. Built in · asked', 'Built in · <1>{n} files</1> · edited'],
        'markup and paragraphs keep a text one phrase');
    // The rest arrives: the line is read from its English again.
    applyPayload({ ...RU, revision: 2, entries: { 'Built in': { text: 'Встроенный' }, 'read only': { text: 'только чтение' } } });
    createTranslator().applyTo(page);
    assert.equal(text(row), 'Встроенный · 3 files · только чтение');
    applyPayload(EN);
});

test('a count that fmt filled hides no label with another number; the very count is said again with its own template', () => {
    applyPayload({ ...RU, entries: { '{count} files': { text: 'файлов: {count}' } } });
    const said = fmt('{count} files', { count: 3 }), step = fmt('Step {n}: save', { n: 1 }), used = fmt('{used}% used · {left} left', { used: 41, left: 3 });
    const page = el('div', {}, ...[said, '3 files', '5 files', `Built in · ${said}`, step, 'Step 2: save', `Quota · ${used}`, '12% used · 5 left'].map((words) => el('p', {}, words)));
    createTranslator().applyTo(page);
    assert.deepEqual(pendingMisses().sort(), ['Step {n}: save', '{used}% used · {left} left', '{n} files', 'Built in', 'Quota', '{n}% used', '{n} left'].sort(), 'a translated count is never asked for');
    applyPayload(EN);
});

test('the words around a name in a phrase are no phrase of their own: a sentence that shares them stays whole', () => {
    applyPayload(RU);
    fmt('Open {place}, then press {key}.', { place: '<b>Quill</b>', key: '<b>Enter</b>' });
    fmt('Moved to {place} by {name}', { place: '<a data-i18n-authored><b>Quill</b></a>', name: 'Bob Reed' });
    const place = (name) => el('a', {}, el('b', {}, name)), marked = place('Quill'), other = place('Carol');
    for (const node of [marked, other]) node.dataset.i18nAuthored = '';
    const link = el('a', {}, 'Quill');
    link.dataset.i18nAuthored = '';
    createTranslator().applyTo(el('div', {}, el('p', {}, 'Moved to ', link, ' by Bob Reed'), el('p', {}, 'Open Costs, then press ', el('strong', {}, 'Check'), '.'), el('button', {}, 'Open'),
        el('p', {}, 'Moved to ', marked, ' by Bob Reed'), el('p', {}, 'Moved to', place('Files')), el('p', {}, 'Moved to ', other)));
    assert.deepEqual(pendingMisses().slice(2), ['Open', 'Moved to', 'Files', 'Open Costs, then press <1>Check</1>.'], 'a phrase is asked for by its template; its own words beside a marked name are asked for as they stand');
    applyPayload(EN);
});

test('an element may keep its own title and aria-label as written while the words inside it translate', () => {
    applyPayload(RU);
    const dialog = el('dialog', { 'aria-label': 'Settings', title: 'budget Alice.xlsx' }, el('button', { title: 'Search' }, 'Settings'));
    dialog.dataset.i18nSkipAttrs = '';
    createTranslator().applyTo(el('div', {}, dialog));
    assert.deepEqual([dialog.getAttribute('aria-label'), dialog.getAttribute('title')], ['Settings', 'budget Alice.xlsx'], 'a file may be called Settings');
    assert.deepEqual([text(dialog.childNodes[0]), dialog.childNodes[0].getAttribute('title')], ['Настройки', 'Поиск']);
    assert.deepEqual(pendingMisses(), []);
    applyPayload(EN);
});

test('a marked piece of a sentence keeps its place and never its words; the words around it translate and it stays live', () => {
    const secret = el('code', {}, 'ssh-key 7f3a9c1e: bad\nsecret');
    secret.dataset.i18nSkip = '';
    const name = el('strong', {}, 'Alice Quill');
    name.dataset.i18nAuthored = '';
    const line = el('p', {}, 'Exact message: ', secret);
    const who = el('p', {}, 'Signed in as ', name, ' on this computer');
    const plain = el('p', {}, 'Type a code such as ', el('code', {}, 'pt-BR'), ' or a name.');
    const root = el('div', {}, line, who, plain);
    applyPayload(RU);
    createTranslator().applyTo(root);
    assert.deepEqual(pendingMisses(), ['Exact message: <1></1>', 'Signed in as <1></1> on this computer']);
    assert.equal(plain.textContent, 'Введите код, например pt-BR, или название.', 'words of the program itself stay in the key');
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, 'Exact message: <1></1>': { text: 'Точное сообщение: <1></1>' },
        'Signed in as <1></1> on this computer': { text: 'На этом компьютере вошли как <1>кто-то</1>' } } });
    const translator = createTranslator();
    translator.applyTo(root);
    assert.equal(line.textContent, 'Точное сообщение: ssh-key 7f3a9c1e: bad\nsecret');
    assert.equal(who.textContent, 'На этом компьютере вошли как Alice Quill', 'a translation cannot write into it');
    // The producer updates the piece in place: a later pass and a switch back leave its new words alone.
    name.childNodes[0].nodeValue = 'Bob Reed';
    translator.applyTo(root);
    assert.equal(who.textContent, 'На этом компьютере вошли как Bob Reed');
    translator.restore(root);
    assert.equal(who.textContent, 'Signed in as Bob Reed on this computer');
    assert.equal(line.textContent, 'Exact message: ssh-key 7f3a9c1e: bad\nsecret');
    applyPayload(EN);
});

test('restore returns every rewritten node and attribute to its exact English source', () => {
    applyPayload(RU);
    const root = sampleTree();
    const before = JSON.stringify(snapshot(root));
    const translator = createTranslator();
    translator.applyTo(root);
    assert.notEqual(JSON.stringify(snapshot(root)), before);
    translator.restore(root);
    assert.equal(JSON.stringify(snapshot(root)), before);
    root.querySelectorAll('button,span,input,h2,div').forEach((node) => {
        assert.deepEqual(node.dataset, {}, 'no bookkeeping is left behind');
        assert.equal(node.__ouroAttrs, undefined);
    });
});

test('restore never clobbers text or attributes the app rewrote while the language was on', () => {
    applyPayload(RU);
    const root = sampleTree();
    const translator = createTranslator();
    translator.applyTo(root);
    const row = root.childNodes[3];
    row.childNodes[0].childNodes[0].nodeValue = 'Live value';
    row.setAttribute('title', 'Live title');
    translator.restore(root);
    assert.equal(text(row.childNodes[0]), 'Live value');
    assert.equal(row.getAttribute('title'), 'Live title');
});

// ---------------------------------------------------------------------------
// Observer and language switch. The stubs record every MutationObserver ever
// constructed, so an orphaned one cannot hide behind the survivor.
// ---------------------------------------------------------------------------

function withBrowser(body, fn) {
    const observers = [];
    const frames = [];
    const keys = ['document', 'window', 'localStorage', 'requestAnimationFrame', 'MutationObserver'];
    const saved = keys.map((key) => [key, key in globalThis, globalThis[key]]);
    const documentElement = { lang: '', dir: '', removeAttribute(name) { this[name] = ''; } };
    const stored = new Map();
    globalThis.document = { body, documentElement };
    globalThis.window = { dispatchEvent() {} };
    globalThis.localStorage = { getItem: (k) => (stored.has(k) ? stored.get(k) : null), setItem(k, v) { stored.set(k, String(v)); } };
    globalThis.requestAnimationFrame = (cb) => frames.push(cb);
    globalThis.MutationObserver = class {
        constructor(cb) { this.cb = cb; this.live = false; observers.push(this); }
        observe() { this.live = true; }
        disconnect() { this.live = false; }
    };
    const deliver = (records) => {
        for (const observer of observers) if (observer.live) observer.cb(records);
        while (frames.length) frames.shift()();
    };
    const restore = () => {
        for (const [key, existed, value] of saved) {
            if (existed) globalThis[key] = value;
            else delete globalThis[key];
        }
    };
    return Promise.resolve(fn({ deliver, observers, documentElement, stored })).finally(restore);
}

test('the observer translates nodes added later and stops dead on disconnect', () => {
    applyPayload(RU);
    const root = sampleTree();
    return withBrowser(root, ({ deliver }) => {
        const translator = createTranslator();
        translator.observe(root);
        const added = el('span', { class: 'nav-row-label' }, 'Settings');
        added.parentElement = root;
        root.childNodes.push(added);
        deliver([{ type: 'childList', addedNodes: [added] }]);
        assert.equal(text(added), 'Настройки');

        translator.disconnect();
        const later = el('span', { class: 'nav-row-label' }, 'Files');
        later.parentElement = root;
        root.childNodes.push(later);
        deliver([{ type: 'childList', addedNodes: [later] }]);
        assert.equal(text(later), 'Files');
    });
});

test('a payload switch paints the document, sets <html lang>/dir, and remembers the tag', () => {
    const root = sampleTree();
    return withBrowser(root, async ({ documentElement, stored }) => {
        await setLanguage('ru', { ...RU, profile: { direction: 'rtl' } });
        assert.equal(text(root.childNodes[3].childNodes[0]), 'Настройки');
        assert.equal(documentElement.lang, 'ru');
        assert.equal(documentElement.dir, 'rtl');
        assert.equal(stored.get('ouro.language'), 'ru');
        await setLanguage('en', EN);
        assert.equal(documentElement.lang, 'en');
        assert.equal(documentElement.dir, '');
        assert.equal(stored.get('ouro.language'), '');
    });
});

// An owner's own words under the English interface (owner 22.12.2026): a dictionary of those alone. Everything else
// stays its source, nothing is reported as missing, and the last pin's removal leaves plain English.
for (const language of ['', 'en-GB']) test(`a pin under English (${language || 'not chosen'}) renames its label alone, reports no miss and leaves with its unpin`, () => {
    const root = sampleTree();
    return withBrowser(root, async ({ deliver, observers, documentElement, stored }) => {
        const label = root.childNodes[3].childNodes[0];
        await setLanguage(language, { language, english: true, revision: 0, entries: {} });
        const english = JSON.stringify(snapshot(root));
        assert.equal(isEnglish(), true);
        await setLanguage(language, { language, english: true, revision: 1, entries: {
            Settings: { text: 'Workshop', provenance: 'owner' }, [CODE_PREFIX + 'task.headline.done']: { text: 'Finished', provenance: 'owner' } } });
        assert.equal(text(label), 'Workshop');
        assert.equal(isEnglish(), false, 'the seams read the dictionary');
        assert.deepEqual([documentElement.lang, stored.get('ouro.language')], ['en', '']);
        assert.deepEqual([tr('task.headline.done', 'Done'), tr('task.headline.warn', 'Done with warnings'), tx('A host sentence.'),
            fmt('{n} files', { n: 2 }), sentence('Not pinned.')], ['Finished', 'Done with warnings', 'A host sentence.', '2 files', 'Not pinned.']);
        await setLanguage(language, { language, english: true, revision: 1, plural_select: { map: { 1: 'one' } }, entries: Object.fromEntries(
            [['Settings', { text: 'Workshop' }], ['A host sentence.', { text: 'Said my way.' }], ['Copy', { text: 'Take' }],
                ['{n} files', { forms: { one: '{n} paper', other: '{n} papers' } }]].map(([key, entry]) => [key, { ...entry, provenance: 'owner' }])) });
        assert.deepEqual([tx('A host sentence.'), sentence('A host sentence.'), fmt('{n} files', { n: 1 }), fmt('{n} files', { n: 2 }), sentence('{n} files', { n: 1 })],
            ['Said my way.', 'Said my way.', '1 paper', '2 papers', '{n} paper']);
        assert.deepEqual([tr('chat.copy_code', 'Copy'), fmt(`${CODE_PREFIX}chat.copy_code`, {}, 'Copy')], ['Take', 'Take'], 'a label its code writes is pinned by its words too');
        assert.equal(catalogLabel(el('button', {}, 'Copy'), 'chat.copy_code', 'Copy', '…'), 'Take…');
        const added = el('span', { class: 'nav-row-label' }, 'Files');
        added.parentElement = root;
        root.childNodes.push(added);
        deliver([{ type: 'childList', addedNodes: [added] }]);
        assert.equal(text(added), 'Files');
        assert.deepEqual(pendingMisses(), []);
        root.childNodes.pop();
        await setLanguage(language, { language, english: true, revision: 2, entries: {} });
        assert.equal(JSON.stringify(snapshot(root)), english);
        assert.equal(observers.filter((o) => o.live).length, 0);
    });
});

test('concurrent switches leave one translator, so English comes back whole', () => {
    const root = sampleTree();
    return withBrowser(root, async ({ deliver, observers }) => {
        const english = JSON.stringify(snapshot(root));
        await Promise.all([setLanguage('ru', RU), setLanguage('ru', RU)]);
        assert.equal(text(root.childNodes[3].childNodes[0]), 'Настройки');
        assert.equal(observers.filter((o) => o.live).length, 1);

        await setLanguage('en', EN);
        assert.equal(JSON.stringify(snapshot(root)), english);
        assert.equal(observers.filter((o) => o.live).length, 0);
        // A stranded observer would retranslate on the next frame; none may.
        deliver([{ type: 'childList', addedNodes: [root] }]);
        assert.equal(JSON.stringify(snapshot(root)), english);
    });
});


test('an invented language renders the `other` form and a stored plural map wins over the engine', () => {
    applyPayload({ ...RU, language: 'art-x-vael', entries: { '{n} notes': { forms: { one: 'ONE {n}', other: 'OTHER {n}' } } }, plural_select: null });
    assert.equal(fmt('{n} notes', { n: 1 }), 'OTHER 1', 'no CLDR data: the agreed fallback, not the browser locale\'s grammar');
    applyPayload({ ...RU, language: 'art-x-vael', entries: { '{n} notes': { forms: { one: 'ONE {n}', other: 'OTHER {n}' } } }, plural_select: { map: { '1': 'one', '0': 'other' }, period: 10 } });
    assert.equal(fmt('{n} notes', { n: 1 }), 'ONE 1', 'an imported pack\'s own rules select the form');
    assert.equal(fmt('{n} notes', { n: 11 }), 'ONE 11', 'periodic map');
    assert.equal(fmt('{n} notes', { n: 5 }), 'OTHER 5');
    applyPayload(RU);
});

test('a pin keeps rendering after an upstream reword; only a generated entry yields to the new English', () => {
    applyPayload({ ...RU, entries: {
        'code:task.headline.done': { text: 'Готово', provenance: 'imported', source: 'Done' },
        'code:task.headline.warn': { text: 'С предупреждениями', provenance: 'generated', source: 'Done with warnings' },
        'code:cancel.reason_preview_note': { text: '(превью)', provenance: 'generated', source: '(preview; the full reason is kept with the task)' },
    } });
    assert.equal(tr('task.headline.done', 'Finished'), 'Готово', 'the import stays visible whatever the English says');
    assert.equal(tr('task.headline.warn', 'Finished with warnings'), 'Finished with warnings', 'a generated entry whose English moved shows the English');
    assert.ok(pendingMisses().includes('code:task.headline.warn') && !pendingMisses().includes('code:task.headline.done'), 'only the generated one is reported stale');
    assert.equal(tr('cancel.reason_preview_note', ' (preview; the full reason is kept with the task)'), '(превью)', 'edge whitespace is not a reword');
    applyPayload(RU);
});

test('re-applying the overlay to an unchanged inline composite writes nothing', () => {
    applyPayload(RU);
    const code = el('code', {}, 'pt-BR');
    const help = el('div', { class: 'settings-inline-note' }, 'Type a code such as ', code, ' or a name.');
    const root = el('div', {}, help);
    const translator = createTranslator();
    translator.applyTo(root);
    assert.equal(help.textContent, 'Введите код, например pt-BR, или название.');
    let writes = 0;
    const original = help.replaceChildren.bind(help);
    help.replaceChildren = (...nodes) => { writes += 1; return original(...nodes); };
    translator.applyTo(root);
    translator.applyTo(help);
    assert.equal(writes, 0, 'our output stands and nothing changed: the observer must not be woken');
    assert.equal(help.textContent, 'Введите код, например pt-BR, или название.');
    translator.restore(root);
    assert.equal(help.textContent, 'Type a code such as pt-BR or a name.');
});

test('equal producer paints keep the overlay text and labels; a new source can spell the old translation', (t) => {
    t.after(() => applyPayload(RU));
    applyPayload({ ...RU, entries: { Online: { text: 'Working' }, Working: { text: 'В работе' } } });
    const button = el('button', { 'aria-label': 'Online' }, 'Online');
    const translator = createTranslator();
    translator.applyTo(button);
    const text = button.firstChild;
    const writes = [];
    const set = button.setAttribute.bind(button);
    button.setAttribute = (key, value) => { writes.push(value); set(key, value); };
    patchChromeAttribute(button, 'aria-label', 'Online');
    patchChromeText(button, 'Online');
    assert.equal(button.firstChild, text, 'an equal app paint keeps the translated text node itself');
    assert.equal(button.textContent, 'Working');
    assert.deepEqual(writes, []);
    patchChromeAttribute(button, 'aria-label', 'Working');
    patchChromeText(button, 'Working');
    translator.applyTo(button);
    assert.equal(button.getAttribute('aria-label'), 'В работе');
    assert.equal(button.textContent, 'В работе');
    applyPayload({ ...RU, entries: { Working: { text: 'Travail' } } });
    translator.applyTo(button);
    assert.equal(button.getAttribute('aria-label'), 'Travail');
    assert.equal(button.textContent, 'Travail');
    translator.restore(button);
    assert.equal(button.getAttribute('aria-label'), 'Working');
    assert.equal(button.textContent, 'Working');
});

test('an equal failure badge paint keeps an opaque diagnostic out of translation and readable by Details', (t) => {
    t.after(() => applyPayload(RU));
    const error = 'Current facts store could not open';
    const display = 'Хранилище не открылось';
    applyPayload({ ...RU, entries: { [error]: { text: display } } });
    const view = startingStatus({ phase: 'failed', error });
    const badge = el('span', { class: 'status-badge failed', title: view.title }, view.text);
    badge.dataset.tone = view.tone;
    const translator = createTranslator();
    patchChromeAttribute(badge, 'title', null, view.title);
    translator.applyTo(badge);
    patchChromeAttribute(badge, 'title', null, view.title);
    assert.equal(badge.title, error);
    // The badge can hold the failure even when no current snapshot supplies it to the Shade.
    assert.equal(startFailureCause({ badge, ready: false, latest: null }), error);
    patchChromeAttribute(badge, 'title', null, 'A newer boot failure');
    translator.applyTo(badge);
    assert.ok(!pendingMisses().includes('A newer boot failure'));
    assert.equal(startFailureCause({ badge, ready: false, latest: null }), 'A newer boot failure');
    badge.dataset.tone = 'online';
    patchChromeAttribute(badge, 'title', null, '');
    translator.restore(badge);
    assert.equal(badge.title, '', 'a language restore cannot bring back the old failure');
    assert.equal(startFailureCause({ badge, ready: true, latest: null }), null);
});


test('an inline composite the app rewrote keeps the app\'s new content; the old stash is never put back', () => {
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, 'LAN URL: <1>http://192.168.1.10:8765</1>': { text: 'Адрес в сети: <1>http://192.168.1.10:8765</1>' } } });
    const code = el('code', {}, 'pt-BR');
    const help = el('div', { class: 'settings-inline-note' }, 'Type a code such as ', code, ' or a name.');
    const root = el('div', {}, help);
    const translator = createTranslator();
    translator.applyTo(root);
    assert.equal(help.textContent, 'Введите код, например pt-BR, или название.');
    // The app replaces the sentence with another composite (a different inline element).
    const link = el('a', {}, 'http://192.168.1.10:8765');
    help.replaceChildren(doc.createTextNode('LAN URL: '), link);
    translator.applyTo(root);
    assert.equal(help.textContent, 'Адрес в сети: http://192.168.1.10:8765', 'the new sentence is translated');
    assert.ok(help.childNodes.includes(link), 'with the app\'s own new element, not the stale one');
    assert.ok(!help.childNodes.includes(code));
    // And one with no translation stays exactly what the app wrote.
    const other = el('a', {}, 'http://10.0.0.2:8765');
    help.replaceChildren(doc.createTextNode('Open '), other, doc.createTextNode(' on this network.'));
    translator.applyTo(root);
    assert.equal(help.textContent, 'Open http://10.0.0.2:8765 on this network.');
    assert.ok(help.childNodes.includes(other));
    applyPayload(RU);
});

test('a stored plural map answers its exact entry before its period', () => {
    applyPayload({ ...RU, language: 'art-x-vael', entries: { '{n} notes': { forms: { one: 'ONE {n}', other: 'OTHER {n}' } } }, plural_select: { map: { '0': 'other', '10': 'one' }, period: 10 } });
    assert.equal(fmt('{n} notes', { n: 10 }), 'ONE 10', 'the exact entry, as Python selects');
    assert.equal(fmt('{n} notes', { n: 20 }), 'OTHER 20', 'then the periodic one');
    applyPayload(RU);
});


test('a string that is already a translation in the memory is never reported as a miss', () => {
    applyPayload({ ...RU, entries: { ...RU_ENTRIES, 'code:task.chip.paused': { text: 'На паузе', provenance: 'generated', source: 'Paused' },
        '{n1} of {n2} files': { text: 'из {n2} files показано {n1}' } } });
    // A producer wrote its label through tr() or tx(); the node happens to sit where the overlay walks.
    const root = el('div', {}, el('span', {}, tr('task.chip.paused', 'Paused')), el('span', {}, tx('3 of 12 files')), el('span', {}, 'Files'));
    assert.equal(root.childNodes[1].textContent, 'из 12 files показано 3');
    createTranslator().applyTo(root);
    assert.deepEqual(pendingMisses(), ['Files'], 'the Russian label is not queued as a new English key');
    applyPayload(RU);
});

test('a read of the memory names the language this window last showed', async () => {
    const { refreshDictionary } = await import('../modules/i18n.js');
    const savedFetch = globalThis.fetch;
    const named = [];
    globalThis.fetch = async (_url, init) => {
        named.push(new Headers(init?.headers).get('X-Ouroboros-Language'));
        return { ok: true, status: 200, json: async () => ({ language: '', english: true, entries: {} }) };
    };
    try {
        applyPayload(RU);
        await refreshDictionary();
        await refreshDictionary();
        assert.deepEqual(named, [RU.language, null], 'a start that cannot read the choice answers by it; English needs none');
    } finally {
        globalThis.fetch = savedFetch;
        applyPayload(RU);
    }
});

test('a read that brings no dictionary leaves the words in force; a page without words still remembers its language', async () => {
    const { refreshDictionary } = await import('../modules/i18n.js');
    const savedFetch = globalThis.fetch;
    const answer = (body) => async () => ({ ok: true, status: 200, json: async () => body });
    const unread = { language: 'ru', chosen: true, english: false, revision: 0, entries: {}, memory_error: 'ru.json: unreadable JSON' };
    const failures = [async () => { throw new TypeError('Failed to fetch'); }, async () => ({ ok: false, status: 503, json: async () => ({ error: 'busy' }) }),
        async () => ({ ok: true, status: 200, json: async () => JSON.parse('<html>Sign in</html>') }),  // a proxy's own page
        answer(unread), answer({ ...unread, language: '', chosen: false, english: true, memory_error: 'any other error' })];
    try {
        for (const failed of failures) {
            applyPayload(RU);
            globalThis.fetch = failed;
            await refreshDictionary();
            assert.deepEqual([currentPayload() === RU, tx('System')], [true, 'Системная']);
        }
        globalThis.fetch = answer({ ...RU, revision: 8, entries: { System: { text: 'Система' } } });
        await refreshDictionary();
        assert.deepEqual([currentPayload().revision, tx('System')], [8, 'Система'], 'the next good read is taken');
        // English was chosen on another device: the page follows it, whatever became of the file of the owner's own words.
        globalThis.fetch = answer({ ...unread, language: 'en', english: true, memory_error: 'en.json: unreadable JSON' });
        await refreshDictionary();
        assert.deepEqual([currentPayload().language, tx('System')], ['en', 'System']);
        // Nothing in force yet: the tag is remembered for the next read, and a file the server could not read is told.
        applyPayload(null);
        globalThis.fetch = failures[0];
        await setLanguage('ru');
        assert.deepEqual([currentPayload().language, currentPayload().english], ['ru', false]);
        globalThis.fetch = answer(unread);
        await refreshDictionary();
        assert.equal(currentPayload().memory_error, unread.memory_error);
    } finally {
        globalThis.fetch = savedFetch;
        applyPayload(RU);
    }
});

test('the read behind the first socket open brings an update that landed before the subscription existed', async () => {
    const { markBootRead, pendingBootRead, refreshDictionary, dictionaryRevision } = await import('../modules/i18n.js');
    const { apiClient } = await import('../modules/api_client.js');
    const savedFetch = globalThis.fetch;
    let served = { ...RU, revision: 1, entries: { Working: { text: 'Работает (черновик)' } } };
    const reads = [];
    globalThis.fetch = async (url) => { reads.push(String(url)); const body = served; return { ok: true, status: 200, json: async () => body }; };
    try {
        // app.js at boot: the first answer paints, and the boot read settles only once it is applied.
        await markBootRead(apiClient.uiI18n().then((i18n) => setLanguage(i18n.language, i18n).then(() => i18n)));
        assert.equal(currentPayload().revision, 1, 'a control mounted behind the boot read finds its payload applied');
        // The generator finishes: its frame goes out before this page's socket has subscribed.
        served = { ...RU, revision: 2, entries: { Working: { text: 'Работает' } } };
        // app.js on every socket open, the first included.
        await pendingBootRead().then(refreshDictionary);
        assert.equal(dictionaryRevision(), 2);
        assert.equal(tx('Working'), 'Работает');
        assert.deepEqual(reads, ['/api/ui/i18n', '/api/ui/i18n'], 'the boot read and the read behind the subscription');
        // The socket may open first: the read behind it still lands after the boot answer, never before it.
        served = { ...RU, revision: 3, entries: { Working: { text: 'Работает!' } } };
        let answerBoot;
        const slowBoot = new Promise((resolve) => { answerBoot = resolve; });
        markBootRead(slowBoot.then((i18n) => setLanguage(i18n.language, i18n).then(() => i18n)));
        const behind = pendingBootRead().then(refreshDictionary);
        answerBoot({ ...RU, revision: 2, entries: { Working: { text: 'Работает' } } });   // the older answer arrives late
        await behind;
        assert.equal(dictionaryRevision(), 3, 'the older boot answer did not land over the newer read');
    } finally {
        globalThis.fetch = savedFetch;
        markBootRead(null);
        applyPayload(RU);
    }
    const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
    const open = source.slice(source.indexOf("ws.on('open', ({ offerStateRead } = {}) => {"), source.indexOf("ws.on('close', () => {"));
    assert.match(open, /pendingBootRead\(\)\.then\(refreshDictionary\);/, 'app.js re-reads on every open, behind the boot read');
    assert.match(source, /markBootRead\(apiClient\.uiI18n\(storedLanguage\(\)\)/, 'its first read names the language last shown');
    assert.match(source, /\.then\(\(i18n\) => setLanguage\(i18n\.language, i18n\)\.then\(\(\) => i18n\)\)/, 'and its boot read settles after the payload is applied');
});

test('the direction seam has no opinion on a language whose script the engine does not know', () => {
    for (const tag of ['art-x-vael', 'zz', 'not a tag', '']) assert.equal(localeDirection(tag), '', tag);
    const known = (tag) => { try { const locale = new Intl.Locale(tag); return Boolean(locale.maximize().script) && Boolean(locale.getTextInfo?.() || locale.textInfo); } catch { return false; } };
    if (known('ar')) assert.equal(localeDirection('ar'), 'rtl');
    if (known('de')) assert.equal(localeDirection('de'), 'ltr');
    // Northern Luri: Arabic script, and no plural data in the engines that ship its script.
    if (known('lrc')) assert.equal(localeDirection('lrc'), 'rtl', 'the script decides, not the plural data');
});

// The memory translates English source text, so Cyrillic typed into a module's literal would
// reach every English reader as-is. Comments may quote the owner verbatim and never paint; a
// glyph table spelled as \u escapes is artwork, not words.
function cyrillicLiterals(source) {
    const hits = [];
    acorn.parse(source, {
        ecmaVersion: 'latest', sourceType: 'module', locations: true,
        onToken: (token) => {
            if ([acorn.tokTypes.string, acorn.tokTypes.template].includes(token.type)
                && /[\u0400-\u04FF]/.test(source.slice(token.start, token.end))) hits.push(token.loc.start.line);
        },
    });
    return hits;
}

test('an answer of the server is asked for as the server\'s, and is translated where it stands once the memory knows it', (t) => {
    const page = overlayPage(t, { entries: { 'The folder is gone.': { text: 'Папки больше нет.' } } });
    const line = (words) => page.draw(`<p>Not saved. <span data-i18n-server>${words}</span></p>`);
    assert.equal(line('The folder is gone.').querySelector('span').textContent, 'Папки больше нет.');
    const refused = line('Quill 7 is in this folder.');
    assert.equal(refused.querySelector('span').textContent, 'Quill 7 is in this folder.', 'until then it stays as it came');
    assert.deepEqual(pendingMisses('server'), ['Quill {n} is in this folder.']);
    assert.ok(pendingMisses().every((key) => !/Quill|folder/.test(key)), 'its words are in no label of the page');
    page.draw('<p data-i18n-server>Quill keeps <strong>notes</strong></p>');
    assert.ok(pendingMisses('server').includes('Quill keeps <1>notes</1>'), 'a word in bold type loses no mark');
    // A person's words beside it are asked for by nobody.
    page.draw('<p data-i18n-authored>Quill 7 wrote this.</p>');
    assert.deepEqual([...pendingMisses(), ...pendingMisses('server')].filter((key) => /wrote/.test(key)), []);
});

test('a phrase said again with a newer memory still asks for the server\'s sentence in it as the server\'s', (t) => {
    const page = overlayPage(t);
    const root = page.draw(`<p>${fmt('Not checked: {error}', { error: { own: 'Quill is already here.', said: 'server' } })}</p>`);
    flushMisses();
    applyPayload({ ...RUSSIAN, revision: 2, entries: { 'Not checked: {error}': { text: 'Не проверено: {error}' } } });
    assert.equal(page.read(root).textContent, 'Не проверено: Quill is already here.');
    assert.deepEqual([pendingMisses(), pendingMisses('server')], [[], ['Quill is already here.']]);
});

test('every string a module or page can paint is English source text: no Cyrillic literal', () => {
    assert.deepEqual(cyrillicLiterals('// Настройки\nconst a = "Settings";'), [], 'a comment is not a literal');
    assert.deepEqual(cyrillicLiterals('const glyphs = "\\u0430\\u0431";'), [], 'an escaped glyph table is not text');
    assert.deepEqual(cyrillicLiterals('const a = "Settings";\nconst b = `Настройки ${a}`;\nconst c = \'Поиск\';'), [2, 3]);
    const modules = new URL('../modules/', import.meta.url);
    const files = readdirSync(modules).filter((name) => name.endsWith('.js'));
    assert.ok(files.includes('subagents_settings.js') && files.length > 100, 'the scan reads the module directory');
    const hits = files.flatMap((name) => cyrillicLiterals(readFileSync(new URL(name, modules), 'utf8'))
        .map((line) => `web/modules/${name}:${line}`));
    assert.deepEqual(hits, []);
    for (const page of ['../index.html', '../onboarding_template.html']) {
        assert.doesNotMatch(readFileSync(new URL(page, import.meta.url), 'utf8'), /[\u0400-\u04FF]/, page);
    }
});
