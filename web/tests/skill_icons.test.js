import test from 'node:test';
import { readdirSync, readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { controlIcon, fileIcon, renderSkillIcon, SHELL_ICONS } from '../modules/page_icons.js';
import { FLUENT } from '../modules/fluent_glyphs.js';

test('engine glyphs distinguish a remote server from this computer', () => {
    const remote = controlIcon('server', 16);
    const local = controlIcon('monitor', 16);
    for (const [svg, key] of [[remote, 'server-20-filled'], [local, 'desktop-20-filled']]) {
        const body = FLUENT[key];
        assert.ok(body?.startsWith('<path '), key);
        assert.ok(svg.endsWith(`${body}</svg>`), key);
        assert.match(svg, /width="16" height="16" viewBox="0 0 20 20" fill="currentColor"/);
        assert.match(svg, /aria-hidden="true" focusable="false"/);
    }
    assert.notEqual(remote, local);
});

test('fallback order controls use nonempty shared Fluent arrows at 16px', () => {
    for (const [name, direction] of [['orderUp', 'up'], ['orderDown', 'down']]) {
        const body = FLUENT[`arrow-${direction}-20-regular`];
        assert.ok(body?.startsWith('<path '));
        assert.ok(SHELL_ICONS[name].endsWith(`${body}</svg>`));
        assert.match(SHELL_ICONS[name], /width="16" height="16"/);
    }
});

test('named and missing icons keep monochrome house geometry and decorative semantics', () => {
    assert.match(renderSkillIcon('mail'), /currentColor/);
    assert.match(renderSkillIcon({ kind: 'host', name: 'mail' }), /aria-hidden="true"/);
    assert.notEqual(renderSkillIcon('mail'), renderSkillIcon({}));
    assert.equal(renderSkillIcon('missing'), renderSkillIcon({}));
    assert.match(renderSkillIcon({}, { className: '" onload="x', size: 18 }), /class="&quot; onload=&quot;x"/);
    assert.match(renderSkillIcon({ kind: 'svg', svg: '<svg onload="x"/>' }), /<path/);
});

test('host-sanitized SVG paints without a second client sanitizer and keeps requested size', async () => {
    const { normalizeIcon } = await import('../modules/consciousness_api.js');
    const { skillIconHtml } = await import('../modules/skill_presentation.js');
    const svg = '<svg viewBox="0 0 24 24" fill="currentColor"><circle cx="12" cy="12" r="9"/></svg>';
    globalThis.DOMPurify = { sanitize() { throw new Error('must not sanitize twice'); } };
    try {
        const icon = normalizeIcon({ kind: 'svg', svg });
        assert.equal(icon.kind, 'svg');
        assert.match(skillIconHtml(icon, 27), /width="27" height="27"/);
        assert.match(skillIconHtml(icon), /<circle cx="12"/);
        assert.doesNotMatch(skillIconHtml(normalizeIcon({}), 21), /<circle/);
        assert.match(skillIconHtml({}, 21), /width="21" height="21"/);
        // One icon set (page_icons.js): a named glyph draws its Fluent body, an unnamed one the plug.
        const mail = FLUENT['mail-20-filled'];
        const plug = FLUENT['plug-connected-20-filled'];
        assert.ok(mail && plug);
        for (const spec of [{ kind: 'host', name: 'mail' }, { name: 'mail' }]) {
            assert.ok(skillIconHtml(spec).includes(mail), JSON.stringify(spec));
            assert.ok(!skillIconHtml(spec).includes(plug), JSON.stringify(spec));
        }
        assert.ok(skillIconHtml({}).includes(plug));
        assert.equal(skillIconHtml({ svg }), skillIconHtml({}));
    } finally { delete globalThis.DOMPurify; }
});

// ---- One set across the shell's ordinary glyphs (#3372): a static witness ---------------------------------------------
// Each module named here drew a control or a thing by hand and now draws the set's glyph. A line in it that still draws
// by hand (an svg or shape literal, a 24-unit stroke builder, a typed sign standing as a glyph) is a fault unless it is
// one of the exact lines below: the product's own marks, a chart's data, or a neighbour's control not yet moved.
const webFile = (path) => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');
const HAND_DRAWN = /<svg\b|<(?:path|circle|rect|polyline|polygon|line|ellipse)\b|strokeIcon\(|createElementNS\(|[>'"`](?:▤|↻|•••|↗|✓|✗|▸|▾|↑|↓|‹|›|×|⋯|⋮)[<'"`]/;
const MOVED = {
    'modules/files.js': [], 'modules/chat_search.js': [], 'modules/chat_reply.js': [], 'modules/chat_reply_quote.js': [],
    'modules/chat_row_menu.js': [], 'modules/composer.js': [], 'modules/project_reference.js': [],
    'modules/question_presentation.js': [], 'modules/harness_accounts.js': [], 'modules/harness_maintenance.js': [],
    'modules/place_sheet.js': [], 'modules/model_roles.js': [], 'modules/chat_media.js': [], 'modules/chat_attachments.js': [],
    // The fallbacks' order arrows (SHELL_ICONS.orderUp, orderDown) moved here with their list, out of model_roles.js.
    'modules/settings_models.js': [],
    'modules/review_opinions.js': [/svg\.replace\('<svg ', /],  // a class put on the set's svg, not a drawing
    'modules/skill_presentation.js': [],
    // The product's own Subagents network (DESIGN §10 "Icons"), in its one wrapper.
    'modules/composer_subagents.js': [/<path (?:class="chat-subagents-link" )?d="(?:M66 110 L|\$\{d\})/, /<circle (?:class="chat-subagents-core" )?cx=/,
        /<svg viewBox="0 0 184 184">\$\{SUBAGENTS_MARK\}<\/svg>/],
    // The time line's chart is data: its grid, rug, area, line, pins and the crosshair.
    'modules/evolution.js': [/<(?:line|path|circle) class="evo-ch-/, /<svg data-svg role="img"><\/svg>/,
        /createElementNS\('http:\/\/www\.w3\.org\/2000\/svg', 'line'\)/],
    // C-1/C-2 give the return to reading its placement and glyph.
    'modules/room_work.js': [/^\s*backGlyph\.innerHTML = '<svg /],
    // C-2 moves the question mark of Main's question pill to the shared source; its arrow is already the set's.
    'modules/main_waiting.js': [/^const GLYPH = QUESTION_ICON\.replace\('<svg ', '<svg class="chat-question-nav-glyph" '\);$/, /\.replace\('<svg ', '<svg class="chat-question-nav-arrow" '\)/],
    'modules/widget_card.js': [],
};
const isComment = (line) => /^\s*(?:\/\/|\*|\/\*)/.test(line);
function handDrawnFaults(sources) {
    const faults = [];
    for (const [path, allowed] of Object.entries(MOVED)) {
        sources(path).split('\n').forEach((line, index) => {
            if (isComment(line) || !HAND_DRAWN.test(line) || allowed.some((pattern) => pattern.test(line))) return;
            faults.push(`${path}:${index + 1} draws by hand`);
        });
    }
    return faults;
}

// Every glyph named in the modules resolves in the set: fluentIcon('<name>', size, style) is silent on a typo.
function unnamedGlyphs(sources) {
    const missing = [];
    for (const path of Object.keys(MOVED).concat(['modules/page_icons.js', 'modules/chat.js', 'modules/costs.js',
        'modules/dashboard.js', 'modules/extensions.js', 'modules/settings_home.js', 'modules/update_status.js', 'modules/peer_intro.js'])) {
        const source = sources(path);
        for (const [, args] of source.matchAll(/fluentIcon\(([^()]*)\)/g)) {
            const [first, ...rest] = args.split(',');  // the name (or a choice of names), the size, the style
            const names = [...first.matchAll(/'([a-z0-9-]+)'/g)].map((match) => match[1]);
            const style = rest.join(',').match(/'(regular|filled)'/)?.[1] || 'filled';
            for (const name of names) if (!FLUENT[`${name}-20-${style}`]) missing.push(`${path}: ${name}-20-${style}`);
        }
        for (const [, style, name] of source.matchAll(/\b(regular|filled)\('([a-z0-9-]+)'\)/g)) {
            if (!FLUENT[`${name}-20-${style}`]) missing.push(`${path}: ${name}-20-${style}`);
        }
    }
    return missing;
}

test('the shell\'s ordinary glyphs are the set\'s, and every name resolves', () => {
    assert.deepEqual(handDrawnFaults(webFile), []);
    assert.deepEqual(unnamedGlyphs(webFile), []);
    // Negative controls: ▤ back in one of the four file places, a new hand-drawn glyph in a file whose chart or mark is
    // excepted, a misspelt name.
    const swap = (path, from, to) => (name) => (name === path ? webFile(name).replace(from, to) : webFile(name));
    assert.deepEqual(handDrawnFaults(swap('modules/chat_media.js', '${fileIcon(24)}</span>`', '▤</span>`')).map((f) => f.split(':')[0]),
        ['modules/chat_media.js']);
    const evolution = webFile('modules/evolution.js');
    const extra = (name) => (name === 'modules/evolution.js'
        ? evolution.replace("const ICON_BACK = fluentIcon('chevron-left', 16, 'regular');",
            'const ICON_BACK = \'<svg viewBox="0 0 24 24"><path d="m15 18-6-6 6-6"/></svg>\';') : webFile(name));
    assert.equal(handDrawnFaults(extra).length, 1, 'a chart\'s exceptions do not cover a new control glyph');
    assert.deepEqual(handDrawnFaults(swap('modules/settings_models.js', '${SHELL_ICONS.orderUp}', '↑')).map((f) => f.split(':')[0]),
        ['modules/settings_models.js']);
    assert.deepEqual(unnamedGlyphs(swap('modules/files.js', 'fileIcon(16)', "fluentIcon('documnet', 16)")),
        ['modules/files.js: documnet-20-filled']);
});

// A file is one thing wherever it shows (a Files row, a staged attachment, a sent or undelivered card, a delivered
// document): fileIcon is exactly the set's document, never the folder of a directory or the lines of a text document.
// Each place's visible path is compared where it renders (document_reader.test.js, the attachment and reader browser
// tests), so no template's spelling is pinned here.
test('a file wears the set\'s document', () => {
    for (const size of [14, 16, 24]) assert.ok(fileIcon(size).endsWith(`${FLUENT['document-20-filled']}</svg>`), size);
    assert.ok(FLUENT['document-20-filled'].startsWith('<path d="M'));
    for (const other of ['folder-20-filled', 'document-text-20-filled']) {
        assert.ok(FLUENT[other] && !fileIcon(16).includes(FLUENT[other]), `a file is not ${other}`);
    }
});

// The one caret (ui.css --ui-caret) is the set's chevron-right path, in ui.css and, drawn inline, in the one page that
// loads nothing (context-report.html: its policy admits no image, so no url() there); the select's arrow is its
// chevron-down. No disclosure keeps a bordered, typed or private caret.
const pathOf = (key) => FLUENT[key].match(/ d="([^"]+)"/)[1];
// Every innermost rule of a sheet as its selector list and body, comments dropped; `inForced` keeps only the rules
// inside a forced-colours query. Neither order nor the grouping of a selector list matters.
const rulesOf = (css) => [...css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]+)\{([^{}]*)\}/g)]
    .map(([, selector, body]) => ({ selectors: selector.split(',').map((part) => part.trim().replace(/\s+/g, ' ')), body }));
function inForced(css) {
    const blocks = [];
    for (const match of css.matchAll(/@media \(forced-colors: active\)\s*\{/g)) {
        let depth = 1, at = match.index + match[0].length;
        while (depth && at < css.length) depth += css[at] === '{' ? 1 : css[at] === '}' ? -1 : 0, at += 1;
        blocks.push(css.slice(match.index + match[0].length, at - 1));
    }
    return blocks.join('\n');
}
// A part painted by the shared mask: some rule naming it draws `mask: var(--ui-caret)`, and none draws borders.
const maskedBy = (rules, selector) => rules.some((rule) => rule.selectors.includes(selector) && /(?:^|[\s;])mask:\s*var\(--ui-caret\)/.test(rule.body))
    && !rules.some((rule) => rule.selectors.includes(selector) && /border-/.test(rule.body));
function caretFaults(read) {
    const faults = [];
    const ui = read('ui.css');
    const caretVar = (css) => css.match(/--ui-caret: url\("data:image\/svg\+xml,[^"]*%3Cpath d='([^']+)'/)?.[1];
    if (caretVar(ui) !== pathOf('chevron-right-20-regular')) faults.push('ui.css --ui-caret is not the set\'s chevron-right');
    const report = read('context-report.html');
    if (report.match(/const CARET_PATH = '([^']+)'/)?.[1] !== pathOf('chevron-right-20-regular')) faults.push('context-report caret drifted');
    const reportStyle = report.match(/<style\b[^>]*>([\s\S]*?)<\/style>/)?.[1] || '';
    if (/url\(/.test(reportStyle) || !/['"]d['"],\s*CARET_PATH\)/.test(report)) faults.push('context-report caret is not its inline svg');
    const arrows = [...ui.matchAll(/--select-arrow: url\("[^"]*%3Cpath d='([^']+)'/g)].map((match) => match[1]);
    if (arrows.length !== 2 || arrows.some((d) => d !== pathOf('chevron-down-20-regular'))) faults.push('a select arrow is not the set\'s');
    const rules = rulesOf(ui);
    if (!['details.ui-disclosure > summary::before', '.ui-caret'].every((selector) => maskedBy(rules, selector))) {
        faults.push('the disclosure caret is not the shared mask');
    }
    // Under forced colours a select is the system's own control again, and the source picker's arrow is the shared
    // caret in a system colour, so neither keeps the theme's fixed ink on the system's field.
    const forced = rulesOf(inForced(ui));
    const select = forced.find((rule) => rule.selectors.includes('select.ui-control'))?.body || '';
    const picker = forced.find((rule) => rule.selectors.includes('.ui-source-picker::after'))?.body || '';
    if (!/(?:^|[\s;])appearance:\s*auto/.test(select) || !/background-image:\s*none/.test(select)
        || !maskedBy(forced, '.ui-source-picker::after') || !/background:\s*(?:ButtonText|CanvasText)\b/.test(picker)) {
        faults.push('a select arrow keeps the theme ink under forced colours');
    }
    const chev = read('room_work.css').match(/\.rw-chev::before \{[^}]*\}/)?.[0] || '';
    if (!/var\(--ui-caret\)/.test(chev) || /border-/.test(chev)) faults.push('a work row\'s chevron is private');
    if (/'\\25B8'|▸|\\203A/.test(read('consciousness.css') + read('context-report.html'))) faults.push('a typed caret is back');
    if (/settings-disclosure\[aria-expanded="true"\] \.settings-disclosure-caret|review-facts-summary > svg|chat-model-sources\[aria-expanded="true"\] \.chat-model-fold/
        .test(read('style.css'))) {
        faults.push('a private caret turns by itself');
    }
    return faults;
}

test('the disclosure caret and the select arrow are projected from the set, offline', () => {
    assert.deepEqual(caretFaults(webFile), []);
    const mutate = (path, from, to) => (name) => (name === path ? webFile(name).replace(from, to) : webFile(name));
    // Negative controls: a bordered caret back, one digit of the projected path changed, the typed caret back.
    assert.deepEqual(caretFaults(mutate('ui.css', '    mask: var(--ui-caret) center / contain no-repeat;\n',
        '    mask: var(--ui-caret) center / contain no-repeat;\n    border-right: 1.5px solid currentColor;\n')),
    ['the disclosure caret is not the shared mask']);
    assert.deepEqual(caretFaults(mutate('context-report.html', "CARET_PATH = 'M7.646", "CARET_PATH = 'M7.645")), ['context-report caret drifted']);
    assert.deepEqual(caretFaults(mutate('context-report.html', '.row[open] > summary > .caret {',
        '.row > summary::before { mask: url("data:image/svg+xml,x"); }\n.row[open] > summary > .caret {')),
    ['context-report caret is not its inline svg']);
    assert.deepEqual(caretFaults(mutate('consciousness.css', '.consciousness-marker { color', '.consciousness-marker::before { content: \'\\25B8\'; } .consciousness-marker { color')),
        ['a typed caret is back']);
    // A select drawn with the theme arrow under forced colours does not pass.
    assert.deepEqual(caretFaults(mutate('ui.css', '    select.ui-control { -webkit-appearance: auto; appearance: auto; background-image: none; }\n', '')),
        ['a select arrow keeps the theme ink under forced colours']);
    // Neither a selector list's order nor the report's helper name is pinned. Both are shown on self-contained
    // fixtures, so no edit of the real sheet or report can leave these controls comparing a text with itself.
    const part = '{ background: currentColor; mask: var(--ui-caret) center / contain no-repeat; }';
    for (const list of ['details.ui-disclosure > summary::before,\n.ui-caret', '.ui-caret,\ndetails.ui-disclosure > summary::before']) {
        assert.ok(['details.ui-disclosure > summary::before', '.ui-caret'].every((selector) => maskedBy(rulesOf(`${list} ${part}`), selector)), list);
    }
    const report = (helper) => `<style>.caret { fill: currentColor; }</style><script>const CARET_PATH = '${pathOf('chevron-right-20-regular')}';\n`
        + `function ${helper}() { const path = document.createElementNS('http://www.w3.org/2000/svg', 'path'); path.setAttribute('d', CARET_PATH); return path; }</script>`;
    for (const helper of ['caret', 'drawCaret']) {
        assert.deepEqual(caretFaults((name) => (name === 'context-report.html' ? report(helper) : webFile(name))), [], helper);
    }
});

// Beyond the modules above, three exact ways the shell drew an ordinary control by hand, anywhere in web/: a caret typed
// into a CSS `content`, a caret drawn as two 1.5px borders turned, and a typed •••, ↻ or ▤ standing as a control's
// mark. It is a pinpoint, not a site-wide ban on svg: a new private glyph of another shape is out of its reach.
const NOT_YET = [  // neighbours' carets still drawn by borders, each named by its rule
    ['room_work.css', '.rw-caret:not([data-more])::before'],  // C-2: the pill's caret
];
function siteFaults(read, names) {
    const faults = [];
    for (const name of names) {
        const source = read(name);
        for (const [found] of source.matchAll(/content:\s*['"](?:\\25B8|\\25BE|\\203A|▸|▾|›)['"]/g)) faults.push(`${name}: typed caret ${found}`);
        for (const [, selector, body] of source.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
            const rule = selector.trim().split('\n').at(-1).trim();
            if (/border-right:\s*1\.5px solid/.test(body) && /border-bottom:\s*1\.5px solid/.test(body) && /rotate\(/.test(body)
                && !NOT_YET.some(([file, kept]) => file === name && kept === rule)) faults.push(`${name}: bordered caret ${rule}`);
        }
        for (const [found] of source.matchAll(/>(?:•••|↻|▤)</g)) faults.push(`${name}: typed mark ${found}`);
    }
    return faults;
}
const SITE = [...readdirSync(new URL('../', import.meta.url)).filter((name) => /\.(?:css|html)$/.test(name)),
    ...readdirSync(new URL('../modules/', import.meta.url)).filter((name) => name.endsWith('.js')).map((name) => `modules/${name}`)];

// A fold of its own layout (.activity-history: Storage's largest parts and items, the paths a Free goes over) wears the
// shared caret as its summary's first child, so its turn, mirroring, reduced motion and forced colours are ui.css's one
// rule, and the page keeps no caret drawing for it (Storage's folder rows are the shared details.ui-disclosure).
function foldFaults(read, names) {
    const faults = [];
    for (const name of names.filter((path) => path.endsWith('.js'))) {
        for (const [, summary] of read(name).matchAll(/<details class="activity-history[^"]*"[^>]*>\s*(<summary[^>]*>[^\n]*)/g)) {
            if (!/^<summary[^>]*><span class="ui-caret" aria-hidden="true"><\/span>/.test(summary)) faults.push(`${name}: a fold without the shared caret`);
        }
    }
    for (const name of names.filter((path) => path.endsWith('.css'))) {
        if (/\.activity-history[^{},]*summary::(?:before|after)/.test(read(name))) faults.push(`${name} draws a fold's caret`);
    }
    return faults;
}

test('no page outside the moved modules draws a caret or a control mark by hand in the known ways', () => {
    assert.deepEqual(siteFaults(webFile, SITE), []);
    assert.deepEqual(foldFaults(webFile, SITE), []);
    // A new fold composed the same way passes; one without the caret, with a typed or a private drawn one, or a sheet
    // that draws the caret itself, does not.
    const caret = '<span class="ui-caret" aria-hidden="true"></span>';
    const fold = (summary) => `return \`<details class="activity-history new-fold" data-key="k">\n    ${summary}</details>\`;`;
    const folds = { 'modules/good.js': fold(`<summary data-key="k-open">${caret}\${text(words)}</summary>`),
        'modules/bare.js': fold('<summary data-key="k-open">${text(words)}</summary>'),
        'modules/typed.js': fold('<summary data-key="k-open">▸ ${text(words)}</summary>'),
        'modules/drawn.js': fold('<summary data-key="k-open"><svg viewBox="0 0 10 10"><path d="M3 2 7 5 3 8"/></svg>${text(words)}</summary>'),
        'new.css': '.activity-history > summary::before { background: currentColor; mask: var(--ui-caret); }' };
    assert.deepEqual(foldFaults((name) => folds[name], Object.keys(folds)), ['modules/bare.js: a fold without the shared caret',
        'modules/typed.js: a fold without the shared caret', 'modules/drawn.js: a fold without the shared caret', 'new.css draws a fold\'s caret']);
    assert.match(webFile('modules/storage_deleted.js'), /<summary data-key="deleted-projects-open">(?:(?!<\/summary>)[\s\S])*<span class="ui-caret" aria-hidden="true"><\/span><\/summary>/);
    // Negative controls: Storage's typed caret back, a new page's bordered caret, a typed ••• in a module no list names.
    const typed = (name) => (name === 'style.css' ? webFile(name).replace('.activity-history > summary::-webkit-details-marker {',
        ".activity-history > summary::before { content: '\\25B8'; }\n.activity-history > summary::-webkit-details-marker {") : webFile(name));
    assert.deepEqual(siteFaults(typed, SITE), ["style.css: typed caret content: '\\25B8'"]);
    const page = { 'new.css': '.new-fold > summary::after { border-right: 1.5px solid; border-bottom: 1.5px solid; transform: rotate(-45deg); }',
        'modules/new.js': "const more = '<span class=\"new-more\">•••</span>';" };
    assert.deepEqual(siteFaults((name) => page[name], Object.keys(page)),
        ['new.css: bordered caret .new-fold > summary::after', 'modules/new.js: typed mark >•••<']);
});
