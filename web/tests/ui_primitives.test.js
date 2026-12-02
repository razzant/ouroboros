// The home test of web/modules/ui_primitives.js, the portable leaf served to author kits with ui.css: the five
// field/status exports keep their signatures, the result-of-an-action helpers hold DESIGN "Status and chips"
// lifetime in both directions, the shared button role and result/action composition have one owner, ui.css's
// register of parts agrees with the sheet both ways, and a switch, Back and a search field have no raw copy.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { readFile } from 'node:fs/promises';
import * as portable from '../modules/ui_primitives.js';
import * as existing from '../modules/ui_helpers.js';
import { escapeHtmlAttr } from '../modules/utils.js';
import { domDouble } from './dom_double.js';

const settingsCss = await readFile(new URL('../settings.css', import.meta.url), 'utf8');
const onboardingCss = await readFile(new URL('../onboarding.css', import.meta.url), 'utf8');
const sharedCss = await readFile(new URL('../ui.css', import.meta.url), 'utf8');
const documents = await Promise.all(['index.html', 'onboarding_template.html'].map(name => readFile(new URL('../' + name, import.meta.url), 'utf8')));
const settingsJs = await readFile(new URL('../modules/settings.js', import.meta.url), 'utf8');
const settingsUiJs = await readFile(new URL('../modules/settings_ui.js', import.meta.url), 'utf8');
const controlsJs = await readFile(new URL('../modules/settings_controls.js', import.meta.url), 'utf8');
const connectionsJs = await readFile(new URL('../modules/settings_connections.js', import.meta.url), 'utf8');
const catalogJs = await readFile(new URL('../modules/settings_catalog.js', import.meta.url), 'utf8');
const primitivesJs = await readFile(new URL('../modules/ui_primitives.js', import.meta.url), 'utf8');

// ---- the leaf -------------------------------------------------------------------------------------------------------

test('host consumers and author kit share the same portable functions', () => {
    for (const name of ['renderSafeField', 'collectSafeFieldValues', 'normalizeTone', 'setInlineStatus']) {
        assert.equal(existing[name], portable[name]);
    }
    assert.equal(escapeHtmlAttr, portable.escapeHtmlAttr);
});

test('portable source imports in an isolated document without host dependencies', async () => {
    const source = fs.readFileSync(new URL('../modules/ui_primitives.js', import.meta.url), 'utf8');
    assert.doesNotMatch(source, /^\s*import\b/m);
    const exported = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
    assert.equal(exported.normalizeTone('error'), 'danger');
    const result = exported.renderSafeField({ name: 'city', label: '<City>', default: '" value' });
    assert.match(result, /&lt;City&gt;/);
    assert.match(result, /value="&quot; value"/);
    assert.match(result, /class="ui-control"/);
    // The additions are exported from the same leaf and nothing in it touches document or window at import.
    for (const name of ['setResult', 'clearResultOnEdit', 'errorWords', 'SAVE_ACK_MS']) assert.ok(name in exported, name);
    assert.doesNotMatch(source, /^\s*(document|window)\./m);
});

test('field rendering escapes values and preserves secret/non-secret semantics', () => {
    const field = portable.renderSafeField({ name: 'token', type: 'password', label: 'Token', default: 'not-a-default', help: '<help>' }, { token: 'not-a-draft' });
    assert.match(field, /type="password"/);
    assert.match(field, /value=""/);
    assert.doesNotMatch(field, /not-a-/);
    assert.match(field, /&lt;help&gt;/);
    const textarea = portable.renderSafeField({ name: 'text', type: 'textarea' }, { text: '</textarea><script>x</script>' });
    assert.doesNotMatch(textarea, /<script>/);
    assert.match(textarea, /&lt;\/textarea&gt;/);
    const select = portable.renderSafeField({ name: 'source', type: 'select', options: ['one', 'two'] }, { source: 'two' });
    assert.match(select, /value="two" selected/);
    const checkbox = portable.renderSafeField({ name: 'enabled', type: 'checkbox' }, { enabled: true });
    assert.match(checkbox, /class="ui-checkbox"/);
    assert.match(checkbox, / checked/);
});

test('a read-only multiline value is whole, selectable text that collection still reaches; editable ones stay controls', () => {
    const long = "Restoring the previous owner's menu button: Telegram did not confirm the restored menu button.";
    const field = { name: 'miniapp_status', label: 'Mini App', type: 'textarea', disabled: true };
    const html = portable.renderSafeField(field, { miniapp_status: long });
    assert.equal(html, '<label class="ui-field widget-field"><span>Mini App</span><span class="ui-control ui-control-readonly">'
        + '<output class="ui-readonly-body scroll-fade-y" name="miniapp_status" aria-label="Mini App" tabindex="0">Restoring the '
        + 'previous owner&#39;s menu button: Telegram did not confirm the restored menu button.</output></span></label>');
    assert.doesNotMatch(html, /<textarea|disabled|rows=/, 'no inert control, no fixed rows, no disabled ink');
    const hostile = portable.renderSafeField({ name: 's', type: 'textarea', disabled: true }, { s: '</output><script>x</script>' });
    assert.doesNotMatch(hostile, /<script>/);
    assert.match(hostile, /&lt;\/output&gt;&lt;script&gt;/);
    // An editable textarea, and one disabled only for a while (a busy widget, an unread form until Edit anyway), stay controls.
    assert.match(portable.renderSafeField({ name: 'notes', type: 'textarea' }), /<textarea class="ui-control" name="notes"/);
    assert.match(portable.renderSafeField({ name: 'notes', type: 'textarea' }, {}, { disabled: true }),
        /<textarea class="ui-control" name="notes"[^>]* disabled><\/textarea>/);
    // A disabled single-line field keeps its input: only the multiline read-only value changed.
    assert.match(portable.renderSafeField({ name: 'proxy', type: 'text', disabled: true }), /<input class="ui-control" type="text" name="proxy"[^>]* disabled>/);
    // The output keeps the field's name and its text as `.value`, so the form collects what it shows.
    const form = { elements: { namedItem: (name) => (name === 'miniapp_status' ? { type: 'output', value: long } : null) } };
    assert.deepEqual(portable.collectSafeFieldValues(form, [field]), { miniapp_status: long });
});

test('collection follows field type and never silently persists passwords when excluded', () => {
    const inputs = { enabled: { checked: false, value: 'on' }, n: { value: '2' }, key: { value: 'secret' } };
    const form = { elements: { namedItem: name => inputs[name] } };
    const fields = [{ name: 'enabled', type: 'checkbox' }, { name: 'n', type: 'number' }, { name: 'key', type: 'password' }];
    assert.deepEqual(portable.collectSafeFieldValues(form, fields), { enabled: false, n: '2', key: 'secret' });
    assert.deepEqual(portable.collectSafeFieldValues(form, fields, { includePasswords: false }), { enabled: false, n: '2' });
});

test('status updates text and tone without replacing the host or resetting identical text', () => {
    let writes = 0; let text = 'ready';
    const el = { dataset: {}, get textContent() { return text; }, set textContent(v) { text = v; writes++; } };
    portable.setInlineStatus(el, 'ready', 'success');
    assert.equal(writes, 0); assert.equal(el.dataset.tone, 'ok');
    portable.setInlineStatus(el, 'failed', 'error');
    assert.equal(writes, 1); assert.equal(el.textContent, 'failed'); assert.equal(el.dataset.tone, 'danger');
});

test('safe controls name the field independently of options, help and secret values', () => {
    for (const type of ['text', 'textarea', 'select', 'checkbox']) {
        const html = portable.renderSafeField({ name: 'view', label: 'View', type, options: ['List', 'Grid'], help: 'Choose <one>' });
        assert.match(html, /aria-label="View"/);
        assert.match(html, /aria-description="Choose &lt;one&gt;"/);
    }
});

// ---- the result of an action -----------------------------------------------------------------------------------------

const resultNode = () => {
    const { el } = domDouble();
    const subject = el('form');
    const node = el('span', { className: 'ui-result' });
    subject.append(node);
    return { el, subject, node, words: () => [node.textContent, node.dataset.tone ?? ''] };
};

test('setResult writes the words and the tone, keeps raw text behind one Details disclosure, and an empty result clears', () => {
    const { node } = resultNode();
    portable.setResult(node, { text: "Couldn't save.", tone: 'error', details: '<script>raw</script> 500' });
    assert.equal(node.dataset.tone, 'danger');
    assert.match(node.textContent, /^Couldn't save\./);
    const disclosure = node.children.find((child) => child.tagName.toLowerCase() === 'details');
    assert.equal(disclosure.className, 'ui-disclosure');
    assert.deepEqual(disclosure.children.map((child) => [child.tagName.toLowerCase(), child.textContent]), [['summary', 'Details'], ['pre', '<script>raw</script> 500']]);
    assert.equal(disclosure.children[1].className, 'ui-result-details');
    portable.setResult(node, { text: 'Saved.', tone: 'ok' });
    assert.equal(node.children.length, 0, 'the previous details are gone with the previous result');
    portable.setResult(node, {});
    assert.deepEqual([node.textContent, node.dataset.tone], ['', undefined]);
});

test('a plain acknowledgement ends by itself after SAVE_ACK_MS; a warning, a restart or a failure never does', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { node, words } = resultNode();
    portable.setResult(node, { text: 'Saved.', tone: 'ok', ends: true });
    t.mock.timers.tick(portable.SAVE_ACK_MS - 1);
    assert.deepEqual(words(), ['Saved.', 'ok'], 'still there just before it ends');
    t.mock.timers.tick(1);
    assert.deepEqual(words(), ['', ''], 'ended by itself, its tone with it');
    for (const [text, tone] of [['Saved. Restart required.', 'warn'], ['Could not save.', 'error']]) {
        portable.setResult(node, { text, tone, ends: true });
        t.mock.timers.tick(10 * portable.SAVE_ACK_MS);
        assert.deepEqual(words(), [text, portable.normalizeTone(tone)], `${tone} stays whatever the caller asked`);
    }
    portable.setResult(node, { text: 'Saved.', tone: 'ok' });
    t.mock.timers.tick(10 * portable.SAVE_ACK_MS);
    assert.deepEqual(words(), ['Saved.', 'ok'], 'without `ends` even an acknowledgement is a record');
});

test('one timer owner per node: an older acknowledgement never erases a newer result', (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { node, words } = resultNode();
    portable.setResult(node, { text: 'Saved.', tone: 'ok', ends: true });
    t.mock.timers.tick(portable.SAVE_ACK_MS - 1000);
    portable.setResult(node, { text: 'Offline.', tone: 'error' });
    t.mock.timers.tick(portable.SAVE_ACK_MS);
    assert.deepEqual(words(), ['Offline.', 'danger'], 'the first timer took nothing away');
    portable.setResult(node, { text: 'Saved.', tone: 'ok', ends: true });
    t.mock.timers.tick(portable.SAVE_ACK_MS - 1000);
    portable.setResult(node, { text: 'Saved again.', tone: 'ok', ends: true });
    t.mock.timers.tick(1000);
    assert.deepEqual(words(), ['Saved again.', 'ok'], 'the second acknowledgement counts its own full time');
    t.mock.timers.tick(portable.SAVE_ACK_MS - 1000);
    assert.deepEqual(words(), ['', '']);
});

test('an edit in the same subject clears the result; an edit inside the result or after disposal does not', () => {
    const { el, subject, node, words } = resultNode();
    const field = el('input');
    subject.append(field);
    const dispose = portable.clearResultOnEdit(subject, node);
    portable.setResult(node, { text: 'Saved. Restart required.', tone: 'warn' });
    node.emit('input');
    assert.deepEqual(words(), ['Saved. Restart required.', 'warn'], 'opening Details is not an edit');
    field.emit('input');
    assert.deepEqual(words(), ['', ''], 'the edit cleared the stale result');
    portable.setResult(node, { text: 'Saved.', tone: 'ok' });
    field.emit('change');
    assert.deepEqual(words(), ['', ''], 'a change clears too');
    portable.setResult(node, { text: 'Saved.', tone: 'ok' });
    dispose();
    field.emit('input');
    assert.deepEqual(words(), ['Saved.', 'ok'], 'disposed: the subject is no longer watched');
    assert.equal(typeof portable.clearResultOnEdit(null, node), 'function', 'no subject: a no-op disposer');
});

test('errorWords says the server\'s own reason when it gave one, generic words otherwise, the raw text as details', () => {
    const network = new TypeError('Failed to fetch');
    assert.deepEqual(portable.errorWords(network), { text: "Couldn't reach Ouroboros.", tone: 'danger', details: 'Failed to fetch' });
    const typedWithResponse = Object.assign(new TypeError('Failed to fetch'), { response: {} });
    assert.equal(portable.errorWords(typedWithResponse).text, "Didn't work.", 'a TypeError with a response is not a network failure');
    // An answer with a reason for a person: those are the words (a 409 is not guessed to be "changed elsewhere").
    const exists = { status: 409, body: { error: "project 'x' already exists — pick another name/id", error_code: 'project_exists' } };
    assert.deepEqual(portable.errorWords(exists), { text: "Project 'x' already exists — pick another name/id.", tone: 'danger',
        details: "project 'x' already exists — pick another name/id" });
    assert.equal(portable.errorWords({ status: 422, body: { error: 'Budget values must be at least 0.01.' } }).text,
        'Budget values must be at least 0.01.', 'one stop, never two');
    const refused = portable.errorWords({ status: 400, body: { reason_code: 'runtime_mode_protected', error: 'Protected path.' } });
    assert.deepEqual(refused, { text: 'Protected path.', tone: 'danger', details: 'runtime_mode_protected: Protected path.' });
    const importing = { status: 503, body: { error: 'the task store is importing; retry shortly', reason_code: 'migrating' } };
    assert.equal(portable.errorWords(importing).text, 'The task store is importing; retry shortly.', 'a "not yet" is not a refusal');
    assert.equal(portable.errorWords({ status: 503, body: { error: 'Offline.' } }).text, 'Offline.');
    const structured = { status: 400, body: { error: { code: 'bad_path', message: 'That folder does not exist' } } };
    assert.deepEqual(portable.errorWords(structured), { text: 'That folder does not exist.', tone: 'danger',
        details: '{"code":"bad_path","message":"That folder does not exist"}' });
    // An answer without a reason for a person: the generic words of its status (a code is not a sentence, nor is the
    // reader's placeholder for a body it could not read).
    assert.equal(portable.errorWords(Object.assign(new Error('x'), { status: 503 })).text, "Ouroboros couldn't do this.");
    assert.equal(portable.errorWords({ status: 503, body: { reason_code: 'migrating' } }).text, "Ouroboros couldn't do this.");
    assert.equal(portable.errorWords({ status: 502, body: { error: 'non-json response (HTTP 502)' } }).text, "Ouroboros couldn't do this.");
    assert.equal(portable.errorWords({ status: 409, body: { error: 'card_stale', reason_code: 'card_stale' } }).text, 'Ouroboros refused this.');
    const echo = { status: 503, body: { error: 'continue refused: queue_not_restored', reason_code: 'queue_not_restored' } };
    assert.equal(portable.errorWords(echo).text, "Ouroboros couldn't do this.", 'a line that repeats its code is not a reason');
    assert.equal(portable.errorWords({ ...echo, status: 409 }).text, 'Ouroboros refused this.');
    assert.equal(portable.errorWords({ status: 403 }).text, 'Not allowed here.');
    assert.equal(portable.errorWords({ status: 404 }).text, "Ouroboros couldn't find this.");
    assert.equal(portable.errorWords({ status: 409 }).text, "Ouroboros didn't accept this.");
    // The words never come from an error's own message: a message that talks of a network or a 404 changes nothing.
    assert.equal(portable.errorWords(new Error('network error: 404 not found')).text, "Didn't work.");
    assert.equal(portable.errorWords(new Error('network error: 404 not found')).details, 'network error: 404 not found');
    assert.equal(portable.errorWords({ status: 500, body: 'Internal Server Error' }).text, "Ouroboros couldn't do this.");
    assert.equal(portable.errorWords({ status: 500, body: 'Internal Server Error' }).details, 'Internal Server Error');
    assert.equal(portable.errorWords({ status: 500, body: { code: 7 } }).details, '{"code":7}');
    assert.equal(portable.errorWords(undefined).text, "Didn't work.");
});

// ---- the shared button role and the result/action composition --------------------------------------------------------

test('neutral controls have one shared button role in both UI shells', () => {
    assert.match(sharedCss, /\.btn-default[^{]*\{/);
    assert.match(sharedCss, /\.btn:focus-visible\s*\{/);
    // The app shell loads its main-interface /static; the wizard always loads the core's own tree.
    const [indexHtml, wizardHtml] = documents;
    assert.match(indexHtml, /href="\/static\/ui\.css"/);
    assert.match(wizardHtml, /href="\/onboarding\/static\/ui\.css"/);
    assert.doesNotMatch(onboardingCss, /(?:^|\n)\.btn-default\s*\{/);
    assert.match(sharedCss, /--control-h:\s*34px/);
    assert.doesNotMatch(settingsCss, /settings-ghost-btn/);
    assert.doesNotMatch(onboardingCss, /settings-ghost-btn/);
});

test('result/action composition has one shared owner, independent of page and viewport', async () => {
    // Real-container reflow and readability are exercised by the browser consumer.
    const pageCss = await readFile(new URL('../style.css', import.meta.url), 'utf8');
    // Settings composes the shared row (the catalog refresh, the LAN hint) and has no page-wide Save bar; the private
    // row stays only for the screens that still read it (Skills › Browse, Updates) and never reaches the shared sheet.
    assert.doesNotMatch(settingsUiJs, /settings-action-row/);
    assert.doesNotMatch(sharedCss, /\.settings-action-row\s*\{/);
    assert.doesNotMatch(settingsUiJs + settingsJs + settingsCss, /settings-footer|btn-save-settings/);
    assert.doesNotMatch(pageCss, /\.skills-card-action-row\s*\{[^}]*(?:display:|grid-template|flex:)/);
    // The shared parts: the action row keeps a reserved result line, the result shares the status sentence's tones.
    assert.match(sharedCss, /\.ui-action-row\s*\{[^}]*flex-wrap:\s*wrap/);
    assert.match(sharedCss, /\.ui-result\s*\{[^}]*min-height:\s*calc\(var\(--type-meta\) \* var\(--line-meta\)\)/);
    assert.match(sharedCss, /\.ui-result\[data-tone="warn"\]/);
    assert.match(sharedCss, /details\.ui-disclosure > summary::before/);
    assert.match(sharedCss, /> \[data-primary\] ~ \[data-primary\] \{/);
});

test('async actions expose the same busy and status semantics', () => {
    // Every API key's Test shares the one busy helper and one status vocabulary.
    assert.match(controlsJs, /export function setButtonBusy\(button, busy\)/);
    assert.match(controlsJs, /setAttribute\('aria-busy', 'true'\)/);
    assert.match(connectionsJs, /setButtonBusy\(button, true\)/);
    assert.match(connectionsJs, /setInlineStatus\(status, 'Testing…', 'muted'\)/);
    assert.match(connectionsJs, /providerTestStatusText\(data\), providerTestTone\(data\)/);
    assert.match(connectionsJs, /setInlineStatus\(row\.querySelector\('\[data-connection-test-status\]'\), '', 'muted'\)/);
    assert.match(primitivesJs, /if \(el\.textContent !== next\) el\.textContent = next/);
    // The catalog's result is the shared result line: its count ends by itself, a read gap stays.
    assert.match(catalogJs, /import \{ setResult \} from '\.\/ui_primitives\.js'/);
    assert.match(catalogJs, /setResult\(statusEl, \{ text, tone, ends: tone === 'ok' \}\)/);
    assert.doesNotMatch(catalogJs, /setInlineStatus/);
    assert.match(catalogJs, /refreshModelCatalog\(\{ button \} = \{\}\)/);
    assert.match(catalogJs, /buttonRefreshes\.get\(button\) === refreshSeq/);
});

// ---- the register of parts and a raw form only in its own part --------------------------------------------------------

/** Every class a rule of `css` selects: comments dropped, at-rule preludes skipped (they hold no selector). */
function selectedClasses(css) {
    const plain = css.replace(/\/\*[\s\S]*?\*\//g, '');
    const classes = new Set();
    for (const [, prelude] of plain.matchAll(/(?<=^|[{};])\s*([^{};]+)\{/g)) {
        if (prelude.trim().startsWith('@')) continue;
        for (const [, name] of prelude.matchAll(/\.(-?[A-Za-z_][\w-]*)/g)) classes.add(name);
    }
    return classes;
}

/** The rules of `css` as `{ selectors, body }`: comments dropped, each selector list split at its top-level commas. */
function cssRules(css) {
    const plain = css.replace(/\/\*[\s\S]*?\*\//g, '');
    const rules = [];
    for (const [, prelude, body] of plain.matchAll(/(?<=^|[{};])\s*([^{};]+)\{([^{}]*)\}/g)) {
        if (prelude.trim().startsWith('@')) continue;
        const selectors = [];
        let depth = 0, item = '';
        for (const char of prelude) {
            if (char === ',' && depth === 0) { selectors.push(item.trim()); item = ''; continue; }
            depth += char === '(' ? 1 : char === ')' ? -1 : 0;
            item += char;
        }
        selectors.push(item.trim());
        rules.push({ selectors, body });
    }
    return rules;
}

/** The last `display` a rule of `css` gives exactly this selector, or ''. */
const displayOf = (css, selector) => cssRules(css).filter((rule) => rule.selectors.includes(selector))
    .map((rule) => rule.body.match(/(?:^|;)\s*display:\s*([^;]+)/)?.[1].trim()).filter(Boolean).at(-1) || '';

// A part the sheet draws by an attribute alone (`svg[data-glyph="fluent"]`), as an entry writes it.
const ATTRIBUTE_PART = /(?<![\w-])([a-z]*\[[\w-]+(?:="[^"]*")?\])/g;
// Selectors that hold values, not parts: the document's scopes, and a keyframe's steps.
const NOT_A_PART = /^(?::root|html)\b|^(?:from|to|[\d.]+%)$/;

/** The register in `css` (its "- <parts> — <job>" entries) against what `css` selects; [] when both ways hold. */
function registerFaults(css) {
    const block = css.match(/\/\* ---- The register of parts[\s\S]*?\*\//)?.[0];
    if (!block) return ['ui.css has no register of parts'];
    const heads = [];
    const faults = [];
    for (const entry of block.split(/\n\s*- /).slice(1)) {
        const head = entry.split(' — ')[0];
        const parts = [...head.matchAll(/(?<![\w-])\.([A-Za-z][\w-]*)/g)].map(([, name]) => `.${name}`)
            .concat([...head.matchAll(ATTRIBUTE_PART)].map(([, attribute]) => attribute));
        if (!parts.length || head === entry) faults.push(`an entry names no part before its job: "${entry.slice(0, 50)}"`);
        else heads.push({ root: head.trim().split(/\s+/)[0], parts });
    }
    // Each part has one entry: an entry's first name (its part) is named by no other entry; state classes may repeat.
    for (const { root } of heads) {
        const entries = heads.filter(({ parts }) => parts.includes(root)).length;
        if (entries > 1) faults.push(`the register names ${root} in ${entries} entries`);
    }
    const named = new Set(heads.flatMap(({ parts }) => parts));
    const selected = selectedClasses(css);
    const items = cssRules(css).flatMap((rule) => rule.selectors);
    for (const part of named) {
        const found = part.startsWith('.') ? selected.has(part.slice(1)) : items.some((item) => item.includes(part));
        if (!found) faults.push(`the register names ${part}, which no rule here selects`);
    }
    for (const name of selected) if (!named.has(`.${name}`)) faults.push(`.${name} is selected here but no register entry names it`);
    for (const item of items) {
        if (/\.-?[A-Za-z_]/.test(item) || NOT_A_PART.test(item)) continue;
        if (![...named].some((part) => !part.startsWith('.') && item.includes(part)))
            faults.push(`${item} draws a part by an attribute alone, and no register entry names it`);
    }
    return faults;
}

test('ui.css lists every shared part once, and the list and the sheet agree both ways', () => {
    assert.deepEqual(registerFaults(sharedCss), []);
    // The two directions, on a sheet small enough to read: an unlisted part and a listed part with no recipe both fail.
    const register = (entries) => `/* ---- The register of parts ----\n${entries.map((line) => `   - ${line}`).join('\n')} */\n`;
    const sheet = register(['.ui-a .is-on — a part', '.ui-gone — a part'])
        + '.ui-a { color: red; }\n.ui-a.is-on { color: blue; }\n@media (pointer: coarse) { .ui-b { margin: 0; } }\n';
    assert.deepEqual(registerFaults(sheet), ['the register names .ui-gone, which no rule here selects',
        '.ui-b is selected here but no register entry names it']);
    assert.deepEqual(registerFaults(register(['.ui-a — a part', '.ui-b — a part']) + '.ui-a, .ui-b { color: red; }'), []);
    assert.deepEqual(registerFaults('.ui-a { color: red; }'), ['ui.css has no register of parts']);
    // A part drawn by an attribute alone is named as written, both ways; the document's scopes and keyframes are values.
    const glyph = ':root { --x: 1; }\nhtml[data-layout="stack"] { --y: 2; }\nsvg[data-glyph="fluent"], svg[data-glyph="fluent"] path { fill: red; }\n'
        + '@keyframes k { from { opacity: 0; } 52.5% { opacity: 1; } }\n';
    assert.deepEqual(registerFaults(register(['svg[data-glyph="fluent"] — a glyph']) + glyph), []);
    assert.deepEqual(registerFaults(register(['.ui-a — a part']) + '.ui-a { color: red; }\n' + glyph), [
        'svg[data-glyph="fluent"] draws a part by an attribute alone, and no register entry names it',
        'svg[data-glyph="fluent"] path draws a part by an attribute alone, and no register entry names it']);
    assert.deepEqual(registerFaults(register(['.ui-a — a part', 'svg[data-glyph="mark"] — a glyph']) + '.ui-a { color: red; }'),
        ['the register names svg[data-glyph="mark"], which no rule here selects']);
    // Once: a part's second entry fails, while a state class may stand in several entries.
    assert.deepEqual(registerFaults(register(['.ui-a .active — a part', '.ui-b .active — a part', '.ui-c .ui-a — a part'])
        + '.ui-a.active, .ui-b.active, .ui-c { color: red; }'), ['the register names .ui-a in 2 entries']);
    // Comments, at-rules and keyframe steps hold no selector; a file name in a comment is not a class.
    assert.deepEqual([...selectedClasses('/* .ui-x see ui.js */ @keyframes k { 0%, 52.5% { opacity: 0; } } .ui-y::before { content: "."; }')],
        ['ui-y']);
});

test('a hidden or closed shared dialog, and a hidden round button, stay hidden where ui.css is the only sheet (an author frame)', () => {
    // The product's style.css hides [hidden] everywhere; an author frame gets ui.css alone, and a part that sets its own
    // display would otherwise show a hidden veil over the page, a closed native dialog, or a hidden round button.
    for (const part of ['.ui-modal-backdrop', '.ui-modal', '.ui-modal-head', '.ui-modal-body', '.ui-modal-actions']) {
        assert.equal(displayOf(sharedCss, part), 'flex', `${part} is shown while it is open`);
        assert.equal(displayOf(sharedCss, `${part}[hidden]`), 'none', `${part}[hidden] is not shown`);
    }
    assert.equal(displayOf(sharedCss, '.ui-icon-button'), 'inline-grid', 'the round button is shown while it is not hidden');
    assert.equal(displayOf(sharedCss, '.ui-icon-button[hidden]'), 'none', 'a hidden round button is not shown');
    assert.equal(displayOf(sharedCss, 'dialog.ui-modal:not([open])'), 'none', 'a closed native dialog is not shown');
    // The reader itself: the last display of exactly that selector, never a longer or a wrapped one.
    const sheet = '.x { display: flex; }\n.x[hidden], dialog.x:not([open]) { display: none; }\n.y .x { display: grid; }\n.x { color: red; }';
    assert.deepEqual([displayOf(sheet, '.x'), displayOf(sheet, '.x[hidden]'), displayOf(sheet, 'dialog.x:not([open])'),
        displayOf(sheet, '.z')], ['flex', 'none', 'none', '']);
});

const moduleSources = Object.fromEntries(fs.readdirSync(new URL('../modules/', import.meta.url))
    .filter((name) => name.endsWith('.js'))
    .map((name) => [name, fs.readFileSync(new URL(`../modules/${name}`, import.meta.url), 'utf8')]));
const pageSheets = Object.fromEntries(fs.readdirSync(new URL('../', import.meta.url))
    .filter((name) => name.endsWith('.css') && name !== 'ui.css')
    .map((name) => [name, fs.readFileSync(new URL(`../${name}`, import.meta.url), 'utf8')]));
// Search fields still drawn as a bare hairline field, without the one look DESIGN §3 gives every search field (a
// capsule with the search glyph at its start), each named by its own control, so another bare field in the same
// module still fails. Owed to #3372; each leaves this list when it takes the look.
const SEARCH_OWED = [
    ['skills.js', 'id="skills-installed-search"'],
    ['skill_browse.js', 'data-browse-search'],
    ['files.js', 'id="files-search"'],
];
const SWITCH_ROLE = /(?<!\[)role="switch"|role:\s*'switch'|setAttribute\('role',\s*'switch'\)|\.role\s*=\s*'switch'/g;
const SEARCH_INPUT = /(?<!\[)type="search"|type:\s*'search'|\.type\s*=\s*'search'/g;
// How far before its field a search glyph stands: in the field's own label, or a sibling the code builds just above it.
const GLYPH_REACH = 400;

/** The markup tag that opens at `start` (`<…`), up to its `>`, skipping `${…}` expressions; null if none closes. */
function tagFrom(source, start) {
    let depth = 0;
    for (let i = start; i < source.length; i++) {
        if (source.startsWith('${', i)) { depth++; i++; } else if (depth && source[i] === '{') depth++;
        else if (depth && source[i] === '}') depth--;
        else if (!depth && source[i] === '>') return { start, end: i + 1, text: source.slice(start, i + 1) };
    }
    return null;
}

/** The `<input …>` tag holding the attribute at `index`, or null for a control built by DOM calls. */
function inputAround(source, index) {
    const start = source.lastIndexOf('<input', index);
    const tag = start < 0 ? null : tagFrom(source, start);
    return tag && tag.end > index ? tag : null;
}

const GLUE = /^[\s`'"+]*$/;  // what may stand between two pieces of one markup string in source: quotes, `+`, breaks

/** '' when the role="switch" at `index` is the .ui-switch part's own markup: its label, the input, then the track
 * right after the input (the checked and focus looks read `input + .ui-switch-track`) holding the thumb. */
function switchFault(source, index) {
    const input = inputAround(source, index);
    if (!input) {
        // Built by DOM calls: the part's classes must be built around it.
        const near = source.slice(Math.max(0, index - 400), index + 600);
        return /['"`]ui-switch['"`\s]/.test(near) && near.includes('ui-switch-track') && near.includes('ui-switch-thumb')
            ? '' : 'a role="switch" built outside .ui-switch';
    }
    const open = source.lastIndexOf('<', input.start - 1);
    const wrapper = open < 0 ? null : tagFrom(source, open);
    const wrapped = wrapper && /^<(label|span)\b[^>]*?\bclass="ui-switch(?=[\s"])/.test(wrapper.text)
        && GLUE.test(source.slice(wrapper.end, input.start));
    const track = /^[\s`'"+]*<span class="ui-switch-track"[^>]*>[\s`'"+]*<span class="ui-switch-thumb"/.test(source.slice(input.end));
    return wrapped && track ? '' : 'a role="switch" outside .ui-switch (its label, the input, then the track and thumb)';
}

/** Where a module draws a switch, Back or a search field in a raw form instead of its part; [] when none does. */
function rawFormFaults(modules, sheets = {}, searchOwed = SEARCH_OWED) {
    const faults = [];
    for (const [name, source] of Object.entries(modules)) {
        for (const match of source.matchAll(SWITCH_ROLE)) {
            const fault = switchFault(source, match.index);
            if (fault) faults.push(`${name}: ${fault}`);
        }
        // Drawing Back is its glyph or its class written into markup; a selector that finds it (.shell-back,
        // [data-shell-back]) only reads the one Back.
        if (name !== 'page_header.js' && /SHELL_ICONS\.back\b|(?<![.\w-])shell-back\b/.test(source))
            faults.push(`${name}: draws a Back of its own; page_header.js renderBackControl draws the one Back`);
        const glyphs = [...source.matchAll(/SHELL_ICONS\.search\b/g)].map((glyph) => glyph.index);
        const claimed = new Set();
        const owed = searchOwed.filter(([module]) => module === name).map(([, control]) => control);
        const met = new Set();
        for (const match of source.matchAll(SEARCH_INPUT)) {
            const glyph = glyphs.filter((at) => at < match.index && match.index - at <= GLYPH_REACH && !claimed.has(at)).at(-1);
            const control = (inputAround(source, match.index)?.text ?? source.slice(match.index, match.index + 200));
            const debt = owed.find((marker) => control.includes(marker));
            if (debt) met.add(debt);
            if (glyph !== undefined) {
                claimed.add(glyph);
                if (debt) faults.push(`${name}: ${debt} has the one search look now; take it off SEARCH_OWED`);
            } else if (!debt) {
                faults.push(`${name}: a search field without its glyph (DESIGN "A search field has one look")`);
            }
        }
        for (const marker of owed) if (!met.has(marker)) faults.push(`${name}: SEARCH_OWED names ${marker}, which no search field here carries`);
    }
    for (const [name, css] of Object.entries(sheets)) {
        for (const part of ['ui-switch-track', 'ui-switch-thumb']) {
            if (selectedClasses(css).has(part)) faults.push(`${name}: repaints .${part}, which only ui.css draws`);
        }
    }
    return faults;
}

test('a switch, Back and a search field are drawn only as their own part (S4)', () => {
    assert.deepEqual(rawFormFaults(moduleSources, pageSheets), []);
    assert.equal(SEARCH_OWED.length <= 3, true, 'a debt list, not a second rule');
    const part = '<label class="ui-switch"><input type="checkbox" role="switch">'
        + '<span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>';
    const builder = '`<label class="ui-switch"><input type="checkbox" role="switch" ${attrs} aria-checked="${on ? \'true\' : \'false\'}">`\n'
        + "    + '<span class=\"ui-switch-track\" aria-hidden=\"true\"><span class=\"ui-switch-thumb\"></span></span></label>'";
    const far = `\n${' '.repeat(GLYPH_REACH)}\n`;
    // Each blocked form is caught where it stands, also beside a good one in the same module.
    assert.deepEqual(rawFormFaults({
        'a.js': `${part}<label class="my-toggle"><input type="checkbox" role="switch"></label>`,
        'b.js': '<label class="ui-switch"><span class="ui-switch-track"><span class="ui-switch-thumb"></span></span>'
            + '<input type="checkbox" role="switch"></label>',
        'c.js': "input.setAttribute('role', 'switch'); input.className = 'toggle';",
        'd.js': '`<button type="button" class="back">${SHELL_ICONS.back}</button>`',
        'e.js': '<button class="shell-icon-control shell-back">‹</button>',
        'f.js': `\`<label class="find">\${SHELL_ICONS.search}<input type="search"></label>\`${far}<input type="search" id="related">`,
        'g.js': '`<label class="find">${SHELL_ICONS.search}<input type="search" id="one"><input type="search" id="two"></label>`',
        'h.js': "input.type = 'search';",
    }, { 'page.css': '.my-row .ui-switch-track { background: red; }' }, []).map((fault) => fault.split(':')[0]),
    ['a.js', 'b.js', 'c.js', 'd.js', 'e.js', 'f.js', 'g.js', 'h.js', 'page.css']);
    // ...and the forms that keep working: the part's markup (one string or a concatenated builder), the one Back's owner
    // and its readers, a glyph-led field (in its label or built just above it), selectors that only find a control.
    assert.deepEqual(rawFormFaults({
        'a.js': `${part}\n${builder}`,
        'page_header.js': '`<button class="shell-icon-control shell-back">${SHELL_ICONS.back}</button>`',
        'files.js': "page.querySelector('[data-shell-back]'); root.querySelector('.shell-back').focus();",
        'e.js': '`<label class="find">${SHELL_ICONS.search}<input type="search"></label>`',
        'f.js': "glyph.innerHTML = SHELL_ICONS.search;\nconst input = document.createElement('input');\ninput.type = 'search';",
        'g.js': "field.matches('input[type=\"search\"], [role=\"searchbox\"]'); el.querySelector('[role=\"switch\"]')",
    }, { 'page.css': '.my-row > .ui-switch { margin-inline-start: auto; }' }, []), []);
    // A debt is one control: another bare field in an owed module fails, and an owed field that took the look, or that
    // is gone, must leave the list.
    const owed = [['skills.js', 'id="skills-installed-search"']];
    assert.deepEqual(rawFormFaults({ 'skills.js': '<input type="search" id="skills-installed-search">' }, {}, owed), []);
    assert.deepEqual(rawFormFaults({ 'skills.js': `<input type="search" id="skills-installed-search">${far}<input type="search" id="related">` }, {}, owed),
        ['skills.js: a search field without its glyph (DESIGN "A search field has one look")']);
    assert.deepEqual(rawFormFaults({ 'skills.js': '`${SHELL_ICONS.search}<input type="search" id="skills-installed-search">`' }, {}, owed),
        ['skills.js: id="skills-installed-search" has the one search look now; take it off SEARCH_OWED']);
    assert.deepEqual(rawFormFaults({ 'skills.js': '<p>no field</p>' }, {}, owed),
        ['skills.js: SEARCH_OWED names id="skills-installed-search", which no search field here carries']);
});

// A menu's More is the shell's one ⋯ (SHELL_ICONS.more; DESIGN "Close and More use the shared glyphs"): a mark typed as
// a control's whole text (⋮, ⋯, ︙) takes the font's size and weight instead. A card's More (Skills, Sources, a sign-in
// row, Widgets) holds that glyph alone, and its name is also its tooltip: a reader hears it, a pointer that hovers reads
// it (owner decision 27.11.2026).
const TYPED_MORE = /(?:>|(?:textContent|innerText|innerHTML)\s*=\s*['"`])\s*[⋮⋯︙]\s*(?=<|['"`])/g;

/** Where a module types a More mark, or draws a card's More without the shell's ⋯ or its name as its tooltip. */
function moreFaults(modules) {
    const faults = [];
    for (const [name, source] of Object.entries(modules)) {
        faults.push(...[...source.matchAll(TYPED_MORE)].map(() => `${name}: a More typed as text, not SHELL_ICONS.more`));
        for (const match of source.matchAll(/<button\b/g)) {
            const tag = tagFrom(source, match.index);
            if (!tag?.text.includes('skills-card-menu-trigger')) continue;
            const said = (attribute) => tag.text.match(new RegExp(`\\b${attribute}="([^"]*)"`))?.[1];
            if (!said('aria-label') || said('title') !== said('aria-label')) faults.push(`${name}: a card's More whose name is not its tooltip`);
            if (!source.startsWith('${SHELL_ICONS.more}</button>', tag.end)) faults.push(`${name}: a card's More without the shell's ⋯`);
        }
    }
    return faults;
}

test('a More is the shell\'s ⋯, never a typed mark, and a card\'s More is named by its tooltip', () => {
    assert.deepEqual(moreFaults(moduleSources), []);
    // Caught where it stands: a typed mark (written into markup or set as text), a card's More without the glyph, one
    // whose tooltip is missing or says something else.
    assert.deepEqual(moreFaults({
        'a.js': '`<button type="button" class="btn btn-ghost btn-sm skills-card-menu-trigger" aria-label="More" title="More">⋮</button>`',
        'b.js': "more.textContent = '⋯';",
        'c.js': '`<button class="skills-card-menu-trigger" aria-label="More for ${x}">${SHELL_ICONS.more}</button>`',
        'd.js': '`<button class="skills-card-menu-trigger" aria-label="More for ${x}" title="Options">${SHELL_ICONS.more}</button>`',
    }), ['a.js: a More typed as text, not SHELL_ICONS.more', 'a.js: a card\'s More without the shell\'s ⋯',
        'b.js: a More typed as text, not SHELL_ICONS.more', 'c.js: a card\'s More whose name is not its tooltip',
        'd.js: a card\'s More whose name is not its tooltip']);
    // ...and what keeps working: the glyph in a card's More named by its tooltip, the glyph set by a DOM call, words
    // that mention the mark, and a command whose words end in an ellipsis.
    assert.deepEqual(moreFaults({
        'a.js': '`<button type="button" class="btn btn-ghost btn-sm skills-card-menu-trigger" aria-label="More for ${x}" '
            + 'title="More for ${x}" aria-haspopup="menu" data-hook="${y => y > 1}">${SHELL_ICONS.more}</button>`',
        'b.js': 'kebab.innerHTML = SHELL_ICONS.more;  // the shell\'s one ⋯',
        'c.js': '// the switch and ⋯ at its end\n`<button role="menuitem">Rename…</button>`',
    }), []);
});

// A filter's count is the one small mark (ui.css .filter-count) right after its words, on every page that counts its
// filters: no page borrows another page's own classes for it (Logs once wore Skills' category chip, so a change to
// Skills' categories restyled Logs) or draws the count as plain words. A count not known yet is empty and takes no
// room; the chip lays out its words and count itself, so a page sets neither (owner decision 27.11.2026).
function filterCountFaults(modules, sheets = {}) {
    const faults = [];
    for (const [name, source] of Object.entries(modules)) {
        for (const label of source.matchAll(/class="filter-chip-label"[^>]*>/g)) {
            const after = source.slice(label.index + label[0].length);
            const chip = after.slice(after.indexOf('</span>') + '</span>'.length).slice(0, 120).split('</button>')[0];
            const count = chip.match(/<span\b[^>]*>/)?.[0];
            if (count && !/^<span class="filter-count"[\s>]/.test(count)) faults.push(`${name}: a filter's count drawn as ${count}, not .filter-count`);
        }
    }
    for (const [name, css] of Object.entries(sheets)) {
        if (selectedClasses(css).has('filter-count')) faults.push(`${name}: restyles .filter-count, which only ui.css draws`);
    }
    return faults;
}

test('a filter counts with the one small mark beside its words; an unknown count is empty and takes no room', () => {
    assert.deepEqual(filterCountFaults(moduleSources, pageSheets), []);
    // The shared part does the layout on the chip itself (no :has()), hides an empty count, and a hidden chip stays
    // hidden where ui.css is the only sheet.
    assert.equal(displayOf(sharedCss, '.filter-chip'), 'inline-flex', 'words and count stand on one line');
    assert.equal(displayOf(sharedCss, '.filter-count:empty'), 'none', 'a count not known yet takes no room');
    assert.equal(displayOf(sharedCss, '.filter-chip[hidden]'), 'none', 'a hidden filter stays hidden in an author frame');
    // Caught where it stands: a count in another page's class, a count as plain words, a page sheet repainting it.
    assert.deepEqual(filterCountFaults({
        'a.js': '`<button class="filter-chip"><span class="filter-chip-label">${l}</span><span class="skills-category-count">${n}</span></button>`',
        'b.js': '`<span class="filter-chip-label">${l}</span><span> ${n}</span>`',
    }, { 'page.css': '.logs-kinds .filter-count { color: red; }' }), [
        'a.js: a filter\'s count drawn as <span class="skills-category-count">, not .filter-count',
        'b.js: a filter\'s count drawn as <span>, not .filter-count',
        'page.css: restyles .filter-count, which only ui.css draws']);
    // ...and what keeps working: the shared mark (also behind a test for an unknown count), a filter without a count
    // beside the next one, and a page that only sizes the chips by their control token.
    assert.deepEqual(filterCountFaults({
        'a.js': '`<button class="filter-chip"><span class="filter-chip-label">${l}</span>${n === null ? \'\' : `<span class="filter-count">${n}</span>`}</button>`',
        'b.js': '`<button class="filter-chip"><span class="filter-chip-label">A</span></button><button class="filter-chip"><span class="filter-chip-label">B</span></button>`',
        'c.js': '`<span class="filter-chip-label">${l}</span><span class="filter-count"> ${n}</span>`',
    }, { 'page.css': '.agents-filters > .filter-chip { --control-h: var(--control-h-sm); }' }), []);
});
