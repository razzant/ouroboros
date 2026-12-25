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
import { appendHtml, domDouble } from './dom_double.js';
import { countedFilterFaults, moreTriggerFaults } from './helpers/shared_parts.js';
import { doorSignHtml, doorSignNode, SHELL_ICONS } from '../modules/page_icons.js';
import { FLUENT } from '../modules/fluent_glyphs.js';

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
        + '<output class="ui-readonly-body scroll-fade-y" name="miniapp_status" aria-label="Mini App" tabindex="0" data-i18n-skip>Restoring the '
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

test('a server reason marks its own words for the overlay, and the neutral fallback keeps the plain line', () => {
    // A refusal the server explained for a person: those words, marked as the server's, so the overlay asks for them as such.
    const said = { status: 400, body: { error: 'That folder does not exist.', reason_code: 'bad_path' } };
    const authored = portable.errorWords(said, { authored: 'server' });
    assert.deepEqual(authored, { text: 'That folder does not exist.', tone: 'danger',
        details: 'bad_path: That folder does not exist.', authored: 'server' });
    const { node } = resultNode();
    portable.setResult(node, authored);
    const span = node.children.find((child) => child.dataset?.i18nServer === '');
    assert.equal(span.textContent, 'That folder does not exist.');
    assert.match(node.textContent, /^That folder does not exist\./);
    // The same refusal without its sentence, or one that only repeats its code: the neutral words, and no authored mark.
    const silent = Object.assign(new Error('x'), { status: 503 });
    const fallback = portable.errorWords(silent, { authored: true });
    assert.equal(fallback.text, "Ouroboros couldn't do this.");
    assert.ok(!('authored' in fallback), 'the neutral words are not marked authored');
    portable.setResult(node, fallback);
    assert.ok(node.textContent.startsWith(fallback.text));
    assert.equal(node.children.find((child) => child.tagName.toLowerCase() === 'details').children[1].textContent, 'x');
    assert.equal(node.children.find((child) => child.dataset?.i18nServer === '' || child.dataset?.i18nAuthored === ''), undefined,
        'a neutral line carries no mark');
    const echo = portable.errorWords({ status: 409, body: { error: 'card_stale', reason_code: 'card_stale' } }, { authored: true });
    assert.equal(echo.text, 'Ouroboros refused this.');
    assert.ok(!('authored' in echo), 'a line that repeats its code is not authored either');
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

// A door's sign is the shared drawn one after its words (ui.css .ui-door-sign; DESIGN "A navigation row"; #4373 item 8,
// owner decision 27.11.2026): a typed › never ends a door's words, its translation's English or its markup, where a
// screen reader would say it and every translation would carry it. A breadcrumb's ` › ` between two names is a path.
const TYPED_DOOR = /(?<=[\s>])›(?=['"`<])/g;

function typedDoorFaults(modules) {
    const faults = [];
    for (const [name, source] of Object.entries(modules)) {
        const code = source.split('\n').filter((line) => !/^\s*(\/\/|\*|\/\*)/.test(line)).join('\n');
        for (const match of code.matchAll(TYPED_DOOR)) faults.push(`${name}: ${code.slice(Math.max(0, match.index - 24), match.index + 2).trim()}`);
    }
    return faults;
}

test("a door's sign is the shared drawn sign, never a › typed into its words (#4373 item 8)", () => {
    assert.deepEqual(typedDoorFaults(moduleSources), []);
    // Each typed form is caught: in a label, a translation's English, a composed string, markup and a sign of its own.
    assert.deepEqual(typedDoorFaults({
        'a.js': "door('Costs ›', 'costs');",
        'b.js': "tr('places.circle.edit', 'Edit in circle ›')",
        'c.js': 'mind.textContent = `${text} ›`;',
        'd.js': '`<button type="button">Read more ›</button>`',
        'e.js': '`<span class="sign" aria-hidden="true">›</span>`',
    }).map((fault) => fault.split(':')[0]), ['a.js', 'b.js', 'c.js', 'd.js', 'e.js']);
    // ...and what stays: the shared sign after the words, a breadcrumb's path, and the mark named in a comment.
    assert.deepEqual(typedDoorFaults({
        'a.js': "door('Costs', 'costs'); button.append(doorSignNode(doc, true));",
        'b.js': "`${tr('places.circle.edit', 'Edit in circle')}${doorSignHtml(true)}`",
        'c.js': "title: ['Settings', ...origin.map((level) => level.name)].join(' › '),",
        'd.js': "// `Costs ›` stood here before the sign was drawn\n * a door's › once typed",
    }), []);
});

// The sign's two kinds are two drawings (#4373 item 8): a move inside its place draws the shell's chevron, a door out
// the up-right arrow of the same glyph set; the string and the element a DOM-built door appends say the same.
test("a door's sign draws the chevron inside its place and the up-right arrow out of it, as markup and as an element", () => {
    const pathOf = (markup) => [...String(markup).matchAll(/\sd="([^"]+)"/g)].map((match) => match[1]);
    const CHEVRON = pathOf(SHELL_ICONS.chevron), OUT = pathOf(FLUENT['arrow-up-right-20-regular']);
    assert.ok(CHEVRON.length === 1 && OUT.length === 1 && CHEVRON[0] !== OUT[0], 'two drawings');
    const { doc } = domDouble();
    const read = (sign) => ({ out: sign.hasAttribute('data-out'), hidden: sign.getAttribute('aria-hidden'), glyph: pathOf(sign.innerHTML) });
    // The markup's own span, read apart: its out mark, its hidden state and the glyph inside it.
    const parsed = (markup) => {
        const tag = /^<span\b([^>]*)>([\s\S]*)<\/span>$/.exec(markup);
        return { out: /\sdata-out(?=[\s>=]|$)/.test(tag[1]), hidden: /\saria-hidden="([^"]*)"/.exec(tag[1])?.[1] ?? null, glyph: pathOf(tag[2]) };
    };
    assert.deepEqual([parsed(doorSignHtml()), parsed(doorSignHtml(true))],
        [{ out: false, hidden: 'true', glyph: CHEVRON }, { out: true, hidden: 'true', glyph: OUT }]);
    assert.deepEqual([read(doorSignNode(doc)), read(doorSignNode(doc, true))],
        [{ out: false, hidden: 'true', glyph: CHEVRON }, { out: true, hidden: 'true', glyph: OUT }]);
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

// ---- the empty state ------------------------------------------------------------------------------------------------

// What the part gives (owner decision 27.11.2026, #4374 item 3): the body type in the meta ink, wrapped, and no inset.
const EMPTY_RECIPE = [['color', 'var(--text-meta)'], ['font-family', 'var(--font-sans)'], ['font-size', 'var(--type-body)'],
    ['line-height', 'var(--line-body)'], ['overflow-wrap', 'anywhere']];

/** Where `shared` (ui.css) and the page `sheets` break the one empty state: its recipe, its inset, or a page's own
 *  type or ink on it; [] when they keep it. */
function emptyStateFaults(shared, sheets) {
    const own = cssRules(shared).filter((rule) => rule.selectors.includes('.ui-empty'));
    const last = (property) => own.map((rule) => rule.body.match(new RegExp(`(?:^|;)\\s*${property}:\\s*([^;]+)`))?.[1].trim())
        .filter(Boolean).at(-1);
    const faults = EMPTY_RECIPE.filter(([property, value]) => last(property) !== value)
        .map(([property, value]) => `.ui-empty: ${property} is not ${value}`);
    if (own.some((rule) => /(?:^|;)\s*padding/.test(rule.body))) faults.push('.ui-empty pads itself; its container gives the inset');
    for (const [name, css] of Object.entries(sheets)) {
        for (const rule of cssRules(css)) {
            if (!rule.selectors.some((selector) => /\.ui-empty(?![\w-])[^\s>+~]*$/.test(selector))) continue;
            const typed = rule.body.match(/(?:^|;)\s*(color|font[\w-]*|line-height|letter-spacing)\s*:/);
            if (typed) faults.push(`${name}: gives the empty state its own ${typed[1]}`);
        }
    }
    return faults;
}

test('an empty state is one part: ui.css types and inks it, its container places it, a page never re-types it', () => {
    assert.deepEqual(emptyStateFaults(sharedCss, pageSheets), []);
    // It sets no display of its own, so a hidden one stays hidden where ui.css is the only sheet.
    assert.equal(displayOf(sharedCss, '.ui-empty'), '');
    // Both directions of the reader: a page that places the part passes; a recipe off the part, an inset inside it, and
    // a page's own size or ink each fail.
    const part = '.ui-empty { margin: 0; color: var(--text-meta); font-family: var(--font-sans); font-size: var(--type-body);'
        + ' line-height: var(--line-body); overflow-wrap: anywhere; }';
    assert.deepEqual(emptyStateFaults(part, { 'page.css': '.list > .ui-empty { padding: 18px 12px; }\n.pane > .ui-empty.mid { text-align: center; }' }), []);
    assert.deepEqual(emptyStateFaults(part.replace('var(--text-meta)', 'var(--text-secondary)').replace('margin: 0', 'padding: 12px'),
        { 'page.css': '.list > .ui-empty { font-size: 12px; }\n#board .ui-empty:first-child { color: red; }\n.ui-empty > b { color: red; }' }), [
        '.ui-empty: color is not var(--text-meta)', '.ui-empty pads itself; its container gives the inset',
        'page.css: gives the empty state its own font-size', 'page.css: gives the empty state its own color']);
    // Files' own recipe for its sentences is gone. The writers are checked where they draw: files.test.js opens Files'
    // notes; tests/test_widgets_ui_browser.py reads the board's loading and empty sentences in the page.
    assert.doesNotMatch(Object.values(pageSheets).join('\n'), /\.files-empty\b/);
});

const moduleSources = Object.fromEntries(fs.readdirSync(new URL('../modules/', import.meta.url))
    .filter((name) => name.endsWith('.js'))
    .map((name) => [name, fs.readFileSync(new URL(`../modules/${name}`, import.meta.url), 'utf8')]));
const pageSheets = Object.fromEntries(fs.readdirSync(new URL('../', import.meta.url))
    .filter((name) => name.endsWith('.css') && name !== 'ui.css')
    .map((name) => [name, fs.readFileSync(new URL(`../${name}`, import.meta.url), 'utf8')]));
// Search fields still drawn as a bare hairline field, without the one look DESIGN §3 gives every search field (a
// capsule with the search glyph at its start), each named by its own control, so another bare field in the same
// module still fails. Empty: Files, Skills and Browse took the one search part (owner decision 27.11.2026); a debt
// entry names its control and leaves the list when it takes the look.
const SEARCH_OWED = [];
// The one search field whose capsule is a floating sheet of its own (DESIGN "Search in a chat"): the room's find, its
// field the sheet's first row. Every other glyph-led field stands in the .ui-search part.
const SEARCH_SHEETS = [['chat_search.js', 'chat-find-input']];
const SWITCH_ROLE = /(?<!\[)role="switch"|role:\s*'switch'|setAttribute\('role',\s*'switch'\)|\.role\s*=\s*'switch'/g;
const SEARCH_INPUT = /(?<!\[)type="search"|type:\s*'search'|\.type\s*=\s*'search'/g;
// How far before its field a search glyph stands: in the field's own label, or a sibling the code builds just above it.
const GLYPH_REACH = 400;
// The part a glyph-led field stands in, as markup (class="… ui-search …") or built by DOM calls (className = '…').
const SEARCH_PART = /class(?:Name)?\s*=\s*["'`][^"'`]*(?<![\w-])ui-search(?![\w-])/;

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
function rawFormFaults(modules, sheets = {}, searchOwed = SEARCH_OWED, searchSheets = SEARCH_SHEETS) {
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
                const sheet = searchSheets.some(([module, marker]) => module === name
                    && source.slice(Math.max(0, match.index - 200), match.index + 200).includes(marker));
                if (debt) faults.push(`${name}: ${debt} has the one search look now; take it off SEARCH_OWED`);
                else if (!sheet && !SEARCH_PART.test(source.slice(Math.max(0, glyph - GLYPH_REACH), glyph)))
                    faults.push(`${name}: a search field outside the one search part (.ui-search)`);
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

// The one search capsule's paint and box are ui.css's (.ui-search, owner decision 27.11.2026): a page lays its capsule out
// (flex, margins, the --search-h token on its scope) and never repaints or resizes it, by the part's class or by the
// class its own capsule carries beside it (Find a project, Search settings, the skills searches, the Model sheet's).
const SEARCH_HOSTS = /\.(?:ui-search|settings-search|nav-projects-find|chat-model-search|skills-search)(?![\w-])[^\s>+~]*$/;
const SEARCH_PAINT = /(?:^|;)\s*(?:background(?:-color)?|box-shadow|border(?:-radius)?|outline|height|min-height)\s*:/;

/** Where a page sheet repaints or resizes a search capsule itself; [] when none does. */
function searchRepaintFaults(sheets) {
    const faults = [];
    for (const [name, css] of Object.entries(sheets)) {
        for (const rule of cssRules(css)) {
            const host = rule.selectors.find((selector) => SEARCH_HOSTS.test(selector));
            if (host && SEARCH_PAINT.test(rule.body)) faults.push(`${name}: ${host} repaints the search capsule`);
        }
    }
    return faults;
}

test('the search capsule is ui.css\'s one part: shown unless hidden, and no page sheet repaints or resizes it', () => {
    assert.equal(displayOf(sharedCss, '.ui-search'), 'flex');
    assert.equal(displayOf(sharedCss, '.ui-search[hidden]'), 'none', 'hidden where ui.css is the only sheet too');
    // Its focus paint changes at once for a reader who asked for reduced motion, as the field it replaced did.
    const still = [...sharedCss.matchAll(/@media \(prefers-reduced-motion: reduce\) \{([\s\S]*?)\n\}/g)]
        .flatMap(([, block]) => cssRules(block)).filter((rule) => /(?:^|;)\s*transition:\s*none/.test(rule.body))
        .flatMap((rule) => rule.selectors);
    assert.ok(still.includes('.ui-control'), 'the reader of the reduced-motion rules finds them');
    assert.ok(still.includes('.ui-search'), 'the search capsule keeps still under reduced motion');
    assert.deepEqual(searchRepaintFaults(pageSheets), []);
    // Both ways, at the seam: a capsule's own paint, box or ring in a page sheet fails, its layout and token do not.
    assert.deepEqual(searchRepaintFaults({ 'page.css': '.settings-search { height: 32px; }\n.a > .ui-search { background: red; }\n'
        + '.nav-projects-find[data-focused] { box-shadow: none; }\n@media (pointer: coarse) { .skills-search { border-radius: 4px; } }\n'
        + '.files-toolbar > .ui-search { flex: 1 1 14.5em; }\n.nav-projects-find > .nav-find-clear { border-radius: 50%; }\n'
        + '.nav-projects-find { --search-h: var(--nav-item-h); gap: 0; margin: 0; }\n.skills-search-chrome .skills-search { min-width: 0; }' }), [
        'page.css: .settings-search repaints the search capsule', 'page.css: .a > .ui-search repaints the search capsule',
        'page.css: .nav-projects-find[data-focused] repaints the search capsule', 'page.css: .skills-search repaints the search capsule']);
});

test('a switch, Back and a search field are drawn only as their own part (S4)', () => {
    assert.deepEqual(rawFormFaults(moduleSources, pageSheets), []);
    assert.deepEqual(SEARCH_OWED, [], 'every search field has the one look: no debt is left');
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
        'f.js': `\`<label class="ui-search">\${SHELL_ICONS.search}<input type="search"></label>\`${far}<input type="search" id="related">`,
        'g.js': '`<label class="ui-search">${SHELL_ICONS.search}<input type="search" id="one"><input type="search" id="two"></label>`',
        'h.js': "input.type = 'search';",
        // A glyph-led field in a capsule of its own, as markup or built: the one part is .ui-search.
        'i.js': '`<label class="find ui-searching">${SHELL_ICONS.search}<input type="search"></label>`',
        'j.js': "holder.className = 'find';\nglyph.innerHTML = SHELL_ICONS.search;\ninput.type = 'search';",
        // The chat's find sheet keeps its own field only where it is: the same field in another module is a capsule.
        'k.js': "glyph.innerHTML = SHELL_ICONS.search;\ninput = element('input', 'ui-control chat-find-input', { type: 'search' });",
    }, { 'page.css': '.my-row .ui-switch-track { background: red; }' }, []).map((fault) => fault.split(':')[0]),
    ['a.js', 'b.js', 'c.js', 'd.js', 'e.js', 'f.js', 'g.js', 'h.js', 'i.js', 'j.js', 'k.js', 'page.css']);
    // ...and the forms that keep working: the part's markup (one string or a concatenated builder), the one Back's owner
    // and its readers, a glyph-led field (in its label or built just above it), selectors that only find a control.
    assert.deepEqual(rawFormFaults({
        'a.js': `${part}\n${builder}`,
        'page_header.js': '`<button class="shell-icon-control shell-back">${SHELL_ICONS.back}</button>`',
        'files.js': "page.querySelector('[data-shell-back]'); root.querySelector('.shell-back').focus();",
        'e.js': '`<label class="find ui-search">${SHELL_ICONS.search}<input type="search"></label>`',
        'f.js': "find.className = 'nav-find ui-search';\nglyph.innerHTML = SHELL_ICONS.search;\nconst input = document.createElement('input');\ninput.type = 'search';",
        'g.js': "field.matches('input[type=\"search\"], [role=\"searchbox\"]'); el.querySelector('[role=\"switch\"]')",
        'chat_search.js': "glyph.innerHTML = SHELL_ICONS.search;\ninput = element('input', 'ui-control chat-find-input', { type: 'search' });",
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

// A card's More and a counted filter are checked on the controls each renderer draws, in that renderer's own test
// (helpers/shared_parts.js: widget_card, skill_card_renderer, skill_sources_view, skill_sign_in; dashboard_read_states
// for Logs, skills_page, skill_browse, agents_settings). Here, the reader itself both ways, and the sheets.
test('a More is read as the shell\'s ⋯ named by its tooltip, however its markup is laid out', () => {
    const read = (html) => moreTriggerFaults(appendHtml(domDouble().el(), html));
    const trigger = (attrs, inner) => `<button type="button" class="btn btn-ghost btn-sm skills-card-menu-trigger" ${attrs}>${inner}</button>`;
    assert.deepEqual(read(trigger('aria-label="More for a" title="More for a"', `\n            ${SHELL_ICONS.more}\n        `)), [],
        'the glyph on a line of its own is the glyph');
    // ...and what fails: a typed mark, another glyph, no tooltip, a tooltip other than the name.
    assert.deepEqual(read(trigger('aria-label="More for a" title="More for a"', '⋮')),
        ['More for a: not the shell\'s ⋯', 'More for a: a mark typed as its text']);
    assert.deepEqual(read(trigger('aria-label="More for a" title="More for a"', SHELL_ICONS.close)), ['More for a: not the shell\'s ⋯']);
    assert.deepEqual(read(trigger('aria-label="More for a"', SHELL_ICONS.more)), ['More for a: its name is not its tooltip']);
    assert.deepEqual(read(trigger('aria-label="More for a" title="Options"', SHELL_ICONS.more)), ['More for a: its name is not its tooltip']);
});

// A More anywhere is the shell's one ⋯ (SHELL_ICONS.more; DESIGN "Close and More use the shared glyphs"): a mark typed as
// a control's whole text (⋮, ⋯, ︙) takes the font's size and weight instead. A source scan, so a module that has no test
// of its own drawing is held to it too.
const TYPED_MORE = /(?:>|(?:textContent|innerText|innerHTML)\s*=\s*['"`])\s*[⋮⋯︙]\s*(?=<|['"`])/g;
const typedMores = (modules) => Object.entries(modules)
    .flatMap(([name, source]) => [...source.matchAll(TYPED_MORE)].map(() => `${name}: a More typed as text, not SHELL_ICONS.more`));

test('no module types a More mark as a control\'s text', () => {
    assert.deepEqual(typedMores(moduleSources), []);
    assert.deepEqual(typedMores({
        'a.js': '`<button class="skills-card-menu-trigger" aria-label="More" title="More">\n    ⋮\n</button>`',
        'b.js': "more.textContent = '⋯';",
    }), ['a.js: a More typed as text, not SHELL_ICONS.more', 'b.js: a More typed as text, not SHELL_ICONS.more']);
    // ...and what keeps working: the glyph set by a DOM call, words that mention the mark, a command ending in an ellipsis.
    assert.deepEqual(typedMores({
        'a.js': 'kebab.innerHTML = SHELL_ICONS.more;  // the shell\'s one ⋯',
        'b.js': '// the switch and ⋯ at its end\n`<button role="menuitem">Rename…</button>`',
    }), []);
});

test('a counted filter is read as its words and the one count mark, however its markup is laid out', () => {
    const read = (html) => countedFilterFaults(appendHtml(domDouble().el(), html));
    const chip = (inner) => `<button type="button" class="filter-chip">${inner}</button>`;
    assert.deepEqual(read(chip('<span class="filter-chip-label">Off</span><span class="filter-count">39</span>')
        + chip('<span class="filter-chip-label">All</span> <span class="filter-count">3</span>')
        + chip('<span class="filter-chip-label">Made here</span>\n    <span class="filter-count"></span>')
        + chip('<span class="filter-chip-label">Needs you</span>')), [],
    'the mark right after the words or after a space, a count not known yet, a filter that counts nothing');
    // ...and what fails: a number written as words, a number in another page's class, words outside their label, the
    // count before the words.
    assert.deepEqual(read(chip('<span class="filter-chip-label">Off</span>39')), ['Off: "39" stands outside its .filter-count']);
    assert.deepEqual(read(chip('<span class="filter-count">39</span> <span class="filter-chip-label">Off</span>')), ['Off: its count comes before its words']);
    assert.deepEqual(read(chip('<span class="filter-chip-label">Off</span><span class="skills-category-count">39</span>')),
        ['Off: "39" stands outside its .filter-count']);
    assert.deepEqual(read(chip('Off <span class="filter-count">39</span>')), ['Off 39: its words are not its .filter-chip-label']);
});

// A page sizes a filter only by its --control-* tokens on a scope (the register's entry): no page sheet sets anything
// else on the chip, its words or its count, so one look holds on every page that counts its filters.
function filterSheetFaults(sheets) {
    return Object.entries(sheets).flatMap(([name, css]) => cssRules(css)
        .filter((rule) => rule.selectors.some((selector) => /\.filter-(?:chip|chip-label|count)(?![\w-])/.test(selector)))
        .flatMap((rule) => rule.body.split(';').map((declaration) => declaration.split(':')[0].trim())
            .filter((property) => property && !property.startsWith('--control-'))
            .map((property) => `${name}: ${rule.selectors.join(', ')} sets ${property}`)));
}

test('a counted filter keeps one look: no page sheet restyles it, and ui.css lays out its line and hides an empty count', () => {
    assert.deepEqual(filterSheetFaults(pageSheets), []);
    assert.deepEqual(filterSheetFaults({ 'page.css': '.agents-filters > .filter-chip { --control-h: var(--control-h-sm); }' }), [],
        'a page may size its chips by the control token');
    assert.deepEqual(filterSheetFaults({ 'page.css': '.logs-kinds .filter-count { color: red; }\n.filter-chip.custom { display: block; }\n'
        + '.x .filter-chip-label { font-weight: 700; --control-h: 1px; }' }),
    ['page.css: .logs-kinds .filter-count sets color', 'page.css: .filter-chip.custom sets display', 'page.css: .x .filter-chip-label sets font-weight']);
    // The shared part lays the chip out itself (no :has()), hides a count not known yet, and a hidden chip stays hidden
    // where ui.css is the only sheet.
    assert.equal(displayOf(sharedCss, '.filter-chip'), 'inline-flex', 'words and count stand on one line');
    assert.equal(displayOf(sharedCss, '.filter-count:empty'), 'none', 'a count not known yet takes no room');
    assert.equal(displayOf(sharedCss, '.filter-chip[hidden]'), 'none', 'a hidden filter stays hidden in an author frame');
});
