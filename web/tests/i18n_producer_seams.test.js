// Producers whose DOM lives inside roots the overlay never enters (a transcript, a live card,
// rendered markdown) must read their own words through the translation seam: nothing else will
// ever translate them, and nothing will ever report them missing. This guard makes a new English
// literal in such a producer a failing test instead of a reviewer's finding.
//
// The producers are discovered, not listed alone: every transcript entry module, every module that
// writes such a root's own class, and every skill panel rendered inside a bubble are checked the
// day they are added.
// A renderer that paints into a node another module framed for it carries no bubble markup of its
// own, so it is named: a card's foot and actions, a question's answer form.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdir, readFile } from 'node:fs/promises';

const MODULES = new URL('../modules/', import.meta.url);
const SKILLS = new URL('../../skills/', import.meta.url);
// Where a transcript begins: the modules that own the room's reading surface.
const ANCHORS = ['chat.js', 'chat_text_bubble.js', 'chat_activity.js', 'chat_media.js', 'chat_markdown.js',
    'chat_preview.js', 'chat_reply.js', 'result_files.js', 'log_events.js', 'chat_decision.js', 'question_presentation.js', 'task_continue.js',
    'chat_cards.js', 'quiz_submission.js', 'cancel_presentation.js', 'executor_card_facts.js',
    'delegated_activity.js', 'history_retention.js', 'remote_sessions.js', 'task_phase_chip.js',
    'chat_attachments.js', 'project_answer.js'];
// Class names of the roots and rows the overlay skips (web/modules/i18n.js SKIP_ROOTS, the rows a
// transcript builds inside them, and the panels other modules append to a bubble).
const ROOT_CLASS = '(?:chat-live-[a-z-]+|chat-bubble|chat-quote|chat-messages|log-entries|log-raw|log-body|chat-photo-menu'
    + '|task-control-menu|data-notice-row|call-(?:card|line)(?:-[a-z]+)?|model-wait-[a-z-]+|skill-review-[a-z-]+'
    + '|chat-review-[a-z-]+|review-(?:check|state|read|seat|line|hydrate|history)(?:-[a-z-]+)?|sender)';
// The same class written as a whole class literal; `.chat-live-card` in a selector only reads it.
const QUOTE = '\'"\x60';
const ROOT_LITERAL = new RegExp('[' + QUOTE + '](?:[a-z-]+ )*' + ROOT_CLASS + '(?: [a-z-]+)*[' + QUOTE + ']');
const ROOT_TOKEN = new RegExp('(?:^|\\s)' + ROOT_CLASS + '(?=$|\\s)');
// Quoted HTML class attributes can follow other attributes or span lines. Keep the literal classes
// even when the template also supplies classes dynamically.
const HTML_CLASS = /<[a-z][\w:-]*(?:\$\{[^}]*\}|(?!\$\{)[^<>])*?\sclass\s*=\s*(['"])((?:\$\{[^}]*\}|(?!\$\{|\1)[^])*?)\1/g;
const READER = /querySelector(?:All)?\(|\.closest\(|\.matches\(/;
const COMMENT = /^\s*(?:\/\/|\/\*|\*)/;
// Chrome that the overlay does translate although it sits beside a transcript: the overlay's job.
const OUTSIDE_TRANSCRIPT = new Set([
    'composer.js', 'composer_model.js', 'composer_owner_controls.js', 'composer_subagents.js', 'conversation_controls.js',
    'activity.js', // Dashboard Activity renders in overlay-translated chrome, not the chat activity block.
    'message_share_file.js', // HTML export builds a separate document, never inserts these words into the mounted transcript.
]);
// Mixed files also draw chrome alongside the transcript; the scroll button, media dialog
// and Logs controls are overlay-translated outside SKIP_ROOTS.
// Each occurrence is counted; a new literal fails even if that file already has other exceptions.
const KNOWN = [
    "chat.js: Scroll to latest message", // aria-label and title of the chrome button
    "chat.js: Scroll to latest message",
    "chat_attachments.js: Remove", // title of a staged file's composer control, outside the transcript
    "chat_media.js: Close",
    "chat_media.js: Close", // aria-label and title of the overlay-translated file dialog button
    "chat_media.js: Download",
    "chat_media.js: Open",
    "logs.js: Clear",
    "logs.js: Show",
].sort();

// A quoted, capitalised phrase: `('Words')`, group 2 holds the words.
const STRING = '([' + QUOTE + '])([A-Z][^' + QUOTE + '\\n]*?)\\1';
const TEXT_ATTR = '(?:aria-label|title|placeholder|alt)';
const TAG = /<[a-z][\w:-]*(?:\$\{[^}]*\}|"(?:\$\{[^}]*\}|[^"<>])*"|'(?:\$\{[^}]*\}|[^'<>])*'|(?!\$\{)[^<>"'])*>/g;
const ATTR_LABEL = new RegExp('\\s' + TEXT_ATTR + '\\s*=\\s*([\'\"])([A-Z][^\'\"\\n${}]*?)\\1', 'dg');
const MARKUP_LABEL = /([A-Z][a-z]+(?:[ ,.…'’—–][A-Za-z…]+)*[.?!…:]?)[ \t]*/dy;
const MARKUP_CLOSE = /<\/\s*[a-z]/y;
// The patterns carry the `g` flag and run over the comment-free text as one whole, so a
// write keeps reaching a label that starts the next line (an adjacent or multiline
// assignment, an argument on its own line) and every occurrence is seen, not only the
// first per line.
const PATTERNS = [
    // A text node, and a panel's own element(tag, class, text) helper.
    new RegExp('(?:createTextNode|\\.(?:append|prepend|replaceChildren))\\(\\s*' + STRING + '\\s*[,)]', 'dg'),
    new RegExp('element\\([a-z' + QUOTE + ']+,\\s*[' + QUOTE + '][^' + QUOTE + ']*[' + QUOTE + '],\\s*' + STRING, 'dg'),
    // The phase view's second argument goes straight to the chip text; the first is a machine phase.
    new RegExp('\\bphaseView\\(\\s*(?:[\'"][a-z_]+[\'"]|[\\w.]+)\\s*,\\s*' + STRING, 'dg'),
    // A conditional inside markup: `${on ? 'On' : ''}` and `${name || 'Model'}`, also when the other
    // branch is seam-read. An all-caps unit or code a conditional picks (`KB`) is not a label.
    new RegExp('\\$\\{[^{}]*?(?:\\?|\\|\\|)[^{}]*?([' + QUOTE + '])([A-Z][a-z][^' + QUOTE + '\\n]*?)\\1', 'dg'),
    // A panel's own button(label, data) helper, and a row the client itself creates: a literal handed
    // to a *Message( builder is host text.
    new RegExp('\\bbutton\\(\\s*' + STRING, 'dg'),
    new RegExp('\\b\\w*Message\\(\\s*' + STRING, 'dg'),
];
// A literal already handed to the seam (tr, fmt, tx) is translated: drop those arguments, so a
// bare label standing next to a translated one on the same line is still seen.
const SEAM_CALL = /\b(?:tr|fmt|tx)\(/g;
// Unlike tx(), tr() with no English argument renders an empty fallback.
const BARE_TR = /\btr\(\s*(?:(['"])([^'"\n]+)\1|([\w.]+))\s*,?\s*\)/g;

// Every argument of a seam call, not only its first: `tr('code', 'Paused')` and a conditional inside
// it (`tx(on ? 'On' : 'Off')`) are translated whole, while a bare arm beside a seam-read one stays seen.
function blankSeams(text) {
    const out = [];
    let at = 0;
    for (const call of text.matchAll(SEAM_CALL)) {
        if (call.index < at) continue; // a nested call was blanked with the outer one
        const from = call.index + call[0].length;
        let depth = 1, quote = '';
        let i = from;
        for (; i < text.length && depth > 0; i += 1) {
            const c = text[i];
            if (quote) {
                if (c === '\\') { i += 1; continue; }
                if (c === quote) quote = '';
                continue;
            }
            if (c === '"' || c === "'" || c === '`') { quote = c; continue; }
            if (c === '(') depth += 1;
            else if (c === ')') depth -= 1;
        }
        out.push(text.slice(at, call.index), 'seam()');
        at = i;
    }
    return out.join('') + text.slice(at);
}

// A write whose label sits in one arm of a conditional, in a fallback, on a later line, or is a
// lowercase sentence the owner reads (`reconnecting to the room`): its whole right-hand statement
// is read, not only the literal that opens it.
const SINK = new RegExp('\\.(?:textContent|title|placeholder|innerText|nodeValue)\\s*=(?!=|>)\\s*'
    + '|(?:^|[,{])\\s*(?:textContent|words|headline|fullHeadline)\\s*:\\s*'
    + '|setAttribute(?:NS)?\\(\\s*[\'\"]' + TEXT_ATTR + '[\'\"]\\s*,\\s*', 'gm');
const SAY_AT = /\bsayAt\(\s*/g; // model_wait's local DOM writer: selector first, label second
const TEMPLATE_HEAD = /`([A-Z][a-z]+(?:[ ,;:.…'’—–][A-Za-z…]+)*)/;
const LOWER_TEMPLATE_HEAD = /`([a-z]+(?: [a-z]+)+)[ \t]*(?=\$\{)/;
const LOWERCASE = /(['"])([a-z]+(?: [a-z,]+)+[.…]?|[a-z]+…)\1/;
// Each with the words as its group 2 (a template head as its group 1); kept apart, so their groups and
// backreferences stay their own.
const RHS_LABELS = [new RegExp(STRING, 'dg'), new RegExp(TEMPLATE_HEAD.source, 'dg'),
    new RegExp(LOWERCASE.source, 'dg'), new RegExp(LOWER_TEMPLATE_HEAD.source, 'dg')];
// In HTML interpolation an escape helper protects bytes; it does not translate a directly supplied
// literal. Leave variable arguments, authored bodies and their escape paths outside this check.
const ESCAPED_LABEL = /\$\{\s*(?:esc|escape|escapeHtml(?:Text|Attr)?)\(\s*/g;
// `Text.data` is also used on ordinary data objects. Limit this check to a bare string
// or template written directly, never strings in the object returned to a data consumer.
const TEXT_DATA = /\.data\s*=(?!=|>)\s*/g;

// Read through an HTML slot's balanced JS expression without consuming the surrounding markup.
// A nested template can in turn hold a slot; a quoted brace ends neither kind of slot.
function afterDelimited(text, at, end) {
    for (let i = at; i < text.length; i += 1) {
        const c = text[i];
        if (c === end) return i + 1;
        if (c === '\\') { i += 1; continue; }
        let next;
        if (end === '}' && c === '{') next = afterDelimited(text, i + 1, '}');
        else if (end === '}' && (c === '"' || c === "'" || c === '`')) next = afterDelimited(text, i + 1, c);
        else if (end === '`' && text.startsWith('${', i)) next = afterDelimited(text, i + 2, '}');
        else continue;
        if (next < 0) return -1;
        i = next - 1;
    }
    return -1;
}

function afterMarkupSlots(text, at) {
    while (at >= 0) {
        while (text[at] === ' ' || text[at] === '\t') at += 1;
        if (!text.startsWith('${', at)) return at;
        at = afterDelimited(text, at + 2, '}');
    }
    return -1;
}

// The rest of one statement from `from`: to its `;`, or to a line's end where no bracket, string
// or operator is left open, so a conditional split over lines stays one statement and the next
// one never lends it a literal.
function statement(text, from) {
    let depth = 0, quote = '';
    for (let i = from; i < text.length; i += 1) {
        const c = text[i];
        if (quote) {
            if (c === '\\') { i += 1; continue; }
            if (c === quote) quote = '';
            continue;
        }
        if (c === '"' || c === "'" || c === '`') { quote = c; continue; }
        if ('([{'.includes(c)) depth += 1;
        else if (')]}'.includes(c)) { if (depth === 0) return text.slice(from, i); depth -= 1; }
        else if (c === ',' && depth === 0) return text.slice(from, i);
        else if (c === ';' && depth <= 0) return text.slice(from, i);
        else if (c === '\n' && depth <= 0 && !/[?:=+(&|,-]$/.test(text.slice(from, i).trimEnd())
            && !/^[ \t]*(?:\?|:|\|\||&&|[+.])/.test(text.slice(i + 1))) return text.slice(from, i);
    }
    return text.slice(from);
}

function writesTranscript(source, { skill = false } = {}) {
    // Keep the original discovery of DOM class literals, including skill panels that read or fold a row.
    if (skill && ROOT_LITERAL.test(source)) return true;
    const lines = source.split('\n').filter(line => !COMMENT.test(line));
    return lines.some(line => ROOT_LITERAL.test(line) && !READER.test(line))
        || [...lines.join('\n').matchAll(HTML_CLASS)].some(([, , classes]) =>
            ROOT_TOKEN.test(classes.replace(/\$\{[^}]*\}/g, '…')));
}

const producerFiles = (sources, skill = false) => sources.filter(([name, source]) => skill
    ? writesTranscript(source, { skill })
    : !OUTSIDE_TRANSCRIPT.has(name) && (ANCHORS.includes(name) || writesTranscript(source)));

async function readSources(dir, prefix = '', optional = false) {
    let entries;
    try { entries = await readdir(dir, { withFileTypes: true }); }
    catch (error) { if (optional && error.code === 'ENOENT') return []; throw error; }
    return (await Promise.all(entries.map(async (entry) => {
        const name = prefix + entry.name;
        const child = new URL(encodeURIComponent(entry.name) + (entry.isDirectory() ? '/' : ''), dir);
        if (entry.isDirectory()) return readSources(child, name + '/');
        return entry.isFile() && /\.(?:m?js|html)$/.test(name) ? [[name, await readFile(child, 'utf8')]] : [];
    }))).flat();
}

async function producers() {
    const modules = await readSources(MODULES);
    const packages = await readdir(SKILLS, { withFileTypes: true });
    const skills = await Promise.all(packages.filter(entry => entry.isDirectory()).map(({ name }) =>
        readSources(new URL(`${encodeURIComponent(name)}/ui/`, SKILLS), `${name}/ui/`, true)));
    for (const name of ANCHORS) assert.ok(modules.some(([file]) => file === name), `missing transcript anchor: ${name}`);
    return [...producerFiles(modules), ...producerFiles(skills.flat(), true)];
}

function bareWords(name, source) {
    // Coalesce overlapping detectors at the same physical word, not two occurrences of one label.
    const found = new Map();
    const add = (match, group, offset = 0) => {
        const words = match[group], range = match.indices[group];
        if (!words || /(?<!\$)\{[a-z_]+\}/.test(words)) return;
        const at = offset + range[0];
        if ((found.get(at)?.length || 0) < words.length) found.set(at, words);
    };
    // Comment lines drop; the rest joins, so a pattern's `\s*` can carry an assignment or
    // a call into a label on the next line while never skipping a token in between.
    const code = source.split('\n').filter(line => !COMMENT.test(line)).join('\n');
    const missingFallback = [...code.matchAll(BARE_TR)].map(match => match[2] || match[3]);
    const text = blankSeams(code);
    // Bare text between tags, optionally preceded/followed by interpolated chrome.
    // Check each boundary separately, so a nested markup producer still gets checked.
    for (const { index } of text.matchAll(/>/g)) {
        MARKUP_LABEL.lastIndex = afterMarkupSlots(text, index + 1);
        if (MARKUP_LABEL.lastIndex < 0) continue;
        const match = MARKUP_LABEL.exec(text);
        if (!match) continue;
        MARKUP_CLOSE.lastIndex = afterMarkupSlots(text, MARKUP_LABEL.lastIndex);
        if (MARKUP_CLOSE.lastIndex >= 0 && MARKUP_CLOSE.test(text)) add(match, 1);
    }
    for (const pattern of PATTERNS) for (const match of text.matchAll(pattern)) add(match, match[2] ? 2 : 1);
    for (const tag of text.matchAll(TAG)) {
        for (const match of tag[0].matchAll(ATTR_LABEL)) add(match, 2, tag.index);
    }
    function checkRhs(start) {
        const rhs = statement(text, start);
        for (const label of RHS_LABELS) for (const match of rhs.matchAll(label)) {
            if (/[\w.)\]]\s*\[\s*$/.test(rhs.slice(0, match.index))) continue; // an index addresses data, not words
            add(match, match[2] ? 2 : 1, start);
        }
    }
    for (const sink of text.matchAll(SINK)) checkRhs(sink.index + sink[0].length);
    for (const call of text.matchAll(SAY_AT)) {
        const first = call.index + call[0].length;
        const end = first + statement(text, first).length;
        const comma = /^\s*,\s*/.exec(text.slice(end));
        if (comma) checkRhs(end + comma[0].length);
    }
    for (const sink of [...text.matchAll(TEXT_DATA), ...text.matchAll(ESCAPED_LABEL)]) {
        const start = sink.index + sink[0].length;
        for (const label of RHS_LABELS) {
            const match = new RegExp(`^(?:${label.source})`, 'd').exec(text.slice(start));
            if (match) add(match, match[2] ? 2 : 1, start);
        }
    }
    return [...found.values(), ...missingFallback].map(words => `${name}: ${words}`);
}

const inventory = producers();
const allBare = async () => (await inventory).flatMap(([name, source]) => bareWords(name, source)).sort();

test('producers inside overlay-skipped roots hand no bare English to the DOM', async () => {
    const found = await allBare();
    assert.deepEqual(found, KNOWN, 'new bare label: read it through tr()/fmt() (web/modules/i18n.js); '
        + 'a migrated label: remove its entry from KNOWN');
});

test('the discovery reaches a new transcript renderer and a bubble skill panel', async () => {
    const found = (await inventory).map(([name]) => name);
    for (const name of ['chat_markdown.js', 'main_waiting.js', 'panic_recovery.js', 'live_conversation/ui/call_card.js',
        'chat_cards.js', 'quiz_submission.js', 'cancel_presentation.js', 'executor_card_facts.js',
        'review_opinions.js', 'review_presentation.js', 'delegated_activity.js', 'history_retention.js',
        'remote_sessions.js', 'task_phase_chip.js', 'model_wait.js', 'chat_attachments.js', 'project_answer.js']) {
        assert.ok(found.includes(name), `${name} must be discovered`);
    }
    assert.ok(!found.includes('composer.js'), 'overlay chrome is the overlay\'s job');
    assert.ok(!found.includes('activity.js'), 'Dashboard Activity is overlay chrome');
    assert.ok(!found.includes('message_share_file.js'), 'the export writes a separate document');
});

test('a literal in a newly added HTML or DOM producer reaches the guard without a filename entry', () => {
    const modules = [
        ['new_history_panel.js', 'box.innerHTML = `<article title="${title}"\n class="quiet chat-bubble ${tone}"><button>Expand history</button></article>`;'],
        ['new_task_details.mjs', 'box.className = "chat-live-card";\nbutton.textContent = "Open details";'],
        ['new_checks.mjs', 'box.innerHTML = `<button class="review-check-extra">Retry check</button>`;'],
        ['new_reader.js', 'root.querySelector(".chat-bubble");\nmenu.textContent = "Ordinary chrome";'],
    ];
    const skills = [
        ['new_skill/ui/nested/notice.html', '<section class=\'quiet chat-bubble system\'><button>Close notice</button></section>'],
    ];
    const select = (entries, skill) => producerFiles(entries, skill).flatMap(([name, source]) => bareWords(name, source));
    assert.deepEqual(select(modules), ['new_history_panel.js: Expand history', 'new_task_details.mjs: Open details', 'new_checks.mjs: Retry check']);
    assert.deepEqual(select(skills, true), ['new_skill/ui/nested/notice.html: Close notice']);
    assert.deepEqual(select([['new_history_panel.js', modules[0][1].replace('Expand history', "${escapeHtml(tx('Expand history'))}")]]), []);
});

test('the guard sees each way a bare label reaches the DOM (and passes the translated form)', () => {
    const bare = [
        "        button.textContent = 'Paused';",
        "        button.textContent = `Saved text preview · ${state}`;",
        '        row.innerHTML = \'<span class="s">Queued until reconnect</span>\';',
        "        node.append('System');",
        "        node.append(element('span', 'call-line-who', 'Ouroboros'));",
        "        el.setAttribute('aria-label', 'Scrollable notices');",
        "        button.title =\n            'New title';",
        '        const b = `<button class="chat-bubble" title="New title">${icon}</button>`;',
        '        const c = `<button class="chat-bubble">Run again?</button>`;',
        "        node.append(\n            'System');",
        // One arm of a conditional, split over lines; the other arm seam-read.
        "        status.textContent = sent ? 'Not confirmed' : tr('quiz.unconfirmed', 'Confirmed');",
        "        status.textContent = sent\n            ? tr('quiz.sending', 'Sending…')\n            : 'Not confirmed';",
        "        node.title = title || 'Untitled';",
        '        const line = `<span class="s">${held ? \'Held\' : ""}</span>`;',
        // A lowercase sentence the client writes, a literal handed to a row builder, a helper's label.
        "        row.textContent = online ? '' : 'reconnecting to the room';",
        "        feed.append(addMessage('Restart complete', 'system', false));",
        "        actions.innerHTML = button('Retry', 'data-card-retry');",
        "        line({ words: pending ? 'Awaiting a vote' : tx('Done'), wrap: true });",
        '        line({ words: `not among the ${n} shown.` });',
        "        words.nodeValue = active ? 'Reviews active' : tx('Reviews');",
        "        leaf.data = 'Review details';",
        "        const item = { headline: 'Saving task history', fullHeadline: `Tool wait ended · ${tool}` };",
        "        const item = { headline: pending ? 'Saving task history' : tx('Done'), fullHeadline: notice.headline };",
        "        source.textContent = placeLabelOnce(contact.label || tr('Connected place'));",
        "        button.textContent = tr(labels.unknown, );",
        "        const view = phaseView('working', 'Sending new request');",
        "        const view = phaseView(active.phase, 'Sending new request');",
        '        const html = `<span>${escapeHtml("Pending input")}</span>`;',
        '        const html = `<span>${esc("Pending remote reply")}</span>`;',
    ];
    for (const line of bare) assert.ok(bareWords('x.js', line).length > 0, line);
    const seam = [
        "        button.textContent = tr('x.paused', 'Paused');",
        "        button.textContent = fmt('x.count', { n }, 'Kept {n} items');",
        "        node.append(tx('System'));",
        "        button.textContent = label;",
        "        words = phaseEl.appendChild(doc.createTextNode(''));",
        "        button.textContent =\n            tr('x.saved', 'Saved');",
        '        const d = `<button class="chat-bubble" title="${title}">${label}</button>`;',
        "        const title = 'Chat title';",
        // A seam call is blanked whole: its later arguments and a conditional inside it are translated.
        "        status.textContent = sent ? tr('quiz.sending', 'Sending…') : tx('Not confirmed');",
        "        status.textContent = tr('x.paused', 'Paused', 'Paused', { passive: true });",
        "        node.title = label || '';",
        '        const html = `<i class="${on ? \'is-on\' : \'\'}">${size || \'KB\'}</i>`;',
        "        node.title = label;\n        const words = 'Kept for later';",
        "        feed.append(addMessage(notice, 'system', false));",
        "        line({ words: reviewer.reason || tx('No cause was recorded.'), wrap: true });",
        "        line({ words: record['Exact note'] });",
        "        leaf.nodeValue = noticeLine(attempt.summaryNotice) || attempt.summary;",
        "        leaf.data = fmt('Reviews {n}', { n });",
        "        record.data = { text: 'Author-supplied value' };",
        "        const item = { headline: row.headline, fullHeadline: row.fullHeadline, body: 'Authored body' };",
        "        const view = phaseView('working', phaseFacts.label, 'Style class');",
        '        const html = `<span>${escapeHtml(body)}</span><button>${escapeHtml(tx("Review"))}</button>`;',
        "        return list.length ? words : [['No data yet']]; // the caller translates each key",
        "        /** `{ words: 'Example in a comment' }` */",
    ];
    for (const line of seam) assert.deepEqual(bareWords('x.js', line), [], line);
});

test('sayAt reads only the text argument, including either bare branch beside a lookup', () => {
    const raw = `
        sayAt('[data-wait-reason]', 'Access unavailable');
        sayAt(holds ? selectors.pending : selectors.reason,
            managed ? tx('Known') : 'Sign in again');
        sayAt('[data-wait-reason]', ready ? 'Waiting for access' : tr('reason', 'Known'));
    `;
    assert.deepEqual(bareWords('model_wait.js', raw), ['Access unavailable', 'Sign in again', 'Waiting for access']
        .map(label => `model_wait.js: ${label}`));
    assert.deepEqual(bareWords('model_wait.js', `
        sayAt('[aria-label="Selector words"]', tx(held ? 'Waiting for access' : 'Sign in again'));
        sayAt(selectors.reason, held ? fmt('Wait for {role}', { role }) : reasonLabel);
        sayAt('[data-wait-scope]', row.authoredName);
    `), []);
});

test('nested calls, comparisons and overlaps keep the exact count and adjacent raw words', () => {
    const text = [
        "node.textContent = tr('test.thing', tx('Hidden')); if (ready) node.textContent = 'Bare';",
        "node.textContent === 'Comparison'; node.title !== 'Inverted';",
        "Object.assign(node, { textContent: 'Bare', unrelated: 'Not a label' });",
        "node.textContent = sent ? 'Bare' : 'Bare';",
        'const html = `<button aria-label="Count this" title="Count this">Read saved review${icon}</button>`;',
    ].join('\n');
    assert.deepEqual(bareWords('x.js', text).sort(), [
        ...Array(4).fill('x.js: Bare'), ...Array(2).fill('x.js: Count this'), 'x.js: Read saved review',
    ]);
    assert.deepEqual(bareWords('x.js', "node.textContent = fmt('Name {name}', { name: tx('Unknown') });"), []);
});

test('a nested template in a count slot does not conceal or create a bare HTML label', () => {
    const source = 'html.push(`<details><summary>Thinking${parts.length > 1 ? ` (${count({ n: parts.length })})` : \'\'}</summary>${body}</details>`);';
    assert.deepEqual(bareWords('x.js', source), ['x.js: Thinking']);
    assert.deepEqual(bareWords('x.js', source.replace('>Thinking', ">${esc(tr('task.progress.thinking', 'Thinking'))}")), []);
    assert.deepEqual(bareWords('x.js', 'html.push(`<summary>${open ? `${icon}` : \'\'}Review history</summary>`);'), ['x.js: Review history']);
});
