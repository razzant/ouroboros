"""The tool servers of Extensions › MCP servers without a browser (web/modules/mcp_settings.js).

Each test runs the real module in Node over the repo's DOM stand-in (web/tests/dashboard_dom_fixture.js): the page
is mounted the way the shell mounts it (``settingsPageFor(path).mount``), a server's form is edited through its own
handlers, and what its Save would send is read from the module. Layout and a real engine are the browser lane's
(tests/test_settings_tools_models_browser.py).
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _node_bin():
    bundled = pathlib.Path.home() / ".claudexor" / "node" / "bin" / "node"
    return str(bundled if bundled.exists() else pathlib.Path(shutil.which("node") or "node"))


# The page on the DOM stand-in: `open(path, settings, status)` mounts a Tools page over a fake settings read and
# tool status; `page.type`, `page.tick` and `page.press` use the form's own handlers.
PRELUDE = r"""
import assert from 'node:assert/strict';
import { NodeStub, setup } from './web/tests/dashboard_dom_fixture.js';
import { applyMcpSettings, collectMcpSettings, validateMcpSettings } from './web/modules/mcp_settings.js';
import { forgetSettingRows, readSettings } from './web/modules/settings_controls.js';
import { settingsPageFor } from './web/modules/settings_pages.js';
const env = setup({ after() {} });
// The stand-in has no `after`: a revealed secret stands after its field (settings_secrets.js).
NodeStub.prototype.after = function after(node) { this.parentElement.insertBefore(node, this.parentElement.children[this.parentElement.children.indexOf(this) + 1] || null); };
const json = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 12) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const server = { settings: { MCP_SERVERS: [] }, status: null, posts: [], tests: [] };
env.routes.set('/api/settings', async (_url, init = {}) => {
    if (init.method !== 'POST') return json(server.settings);
    server.posts.push(JSON.parse(init.body));
    return json({ status: 'saved' });
});
env.routes.set('/api/mcp/status', async () => (server.status ? json(server.status) : { ok: false }));
env.routes.set('/api/mcp/test', async (_url, init) => { server.tests.push(JSON.parse(init.body)); return json({ ok: true, tool_count: 1 }); });
let mounted = null;
let shown = null;
async function open(path, settings, status = null) {
    // A form's unsaved text outlives its visit, even its server's removal: each scene first discards it, as a person would.
    const discard = shown?.querySelector('[data-editor-discard]');
    if (discard && !discard.hasAttribute('hidden') && !discard.disabled) { await discard.fire('click', { target: discard }); await settle(); }
    mounted?.unmount?.();
    forgetSettingRows();
    applyMcpSettings({ MCP_SERVERS: [] });
    Object.assign(server, { settings, status });
    const container = new NodeStub();
    shown = container;
    mounted = await settingsPageFor(path).mount(container, { path, row: '', ctx: { readSettings, openSettings: () => true, ask: async () => true, state: {} } });
    await settle();
    const all = (selector) => container.querySelectorAll(selector);
    const field = (name) => all('[data-mcp-field]').find((node) => node.dataset.mcpField === name) || null;
    return { container, all, field, text: () => container.textContent, result: () => container.querySelector('[data-editor-result]').textContent,
        async type(name, value) { const input = field(name); input.value = value; await input.fire('input'); },
        async tick(name, on, event = 'input') { const input = field(name); input.checked = on; await input.fire(event); return input; },
        async press(selector) { const node = container.querySelector(selector); await node.fire('click', { target: node }); await settle(); } };
}
const saved = (index = 0) => collectMcpSettings().MCP_SERVERS[index];
"""


def _run(script: str) -> str:
    result = subprocess.run([_node_bin(), "--input-type=module", "-e", PRELUDE + script], cwd=REPO_ROOT,
                            capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_mcp_module_drops_masked_token_in_test_payload() -> None:
    """A masked token must not be sent as a Bearer credential when the user
    hits Test without re-typing it, unless paired with server_id
    so the backend can rehydrate the persisted token."""
    _run(r"""
import { serverForTest } from './web/modules/mcp_header_fields.js';
for (const auth_token of ['***', 'hidden...']) {
    const draft = { auth_token };
    assert.equal(serverForTest(draft).auth_token, '');
    assert.equal(draft.auth_token, auth_token);
}
assert.equal(serverForTest({ auth_token: 'fixture' }).auth_token, 'fixture');
const page = await open('tools/saved', { MCP_SERVERS: [{id:'saved', url:'https://host.test/mcp', auth_token:'***'}] });
await page.press('[data-mcp-test]');
assert.equal(server.tests.at(-1).server_id, 'saved');
""")


def test_mcp_ui_roundtrip_preserves_environment_and_unsupported_fields():
    """Execute the real JS projection; this is not a browser/visual receipt."""
    _run(r"""
const row = { id: 'selected', transport: 'stdio', command: 'python',
    args: ['exact argument', ''], enabled: true, cwd: '/project/"quoted"',
    env: { PORT: '8080' }, env_from_settings: { TOKEN: 'CUSTOM_MCP_KEY' }, future_field: { retained: true },
    url: 'https://unsupported-for-stdio.example/mcp' };
const page = await open('tools/selected', { MCP_ENABLED: true, MCP_SERVERS: [{ ...row, auth_configured: false }] });
for (const key of Object.keys(row)) assert.deepEqual(saved()[key], row[key]);
for (const name of ['cwd', 'env_from_settings', 'env', 'args', 'command']) assert.ok(page.field(name), name);
assert.match(page.text(), /Fields kept but not used:.*future_field/);
assert.ok(!page.text().includes('auth_configured'));
assert.ok(!Object.hasOwn(saved(), 'auth_configured'));
assert.equal(page.field('cwd').getAttribute('value'), '/project/"quoted"', 'a quote in a value never ends its attribute');
applyMcpSettings({ MCP_SERVERS: [{ ...row, env_from_settings: '{unfinished', args: 'unsupported' }] });
assert.equal(saved().env_from_settings, '{unfinished');
assert.equal(saved().args, 'unsupported');
""")


def test_mcp_ui_keeps_call_lifetime_flags_as_applied_fields():
    """``task_session``/``browser_policy`` round-trip through the real projection and are not 'kept but not used'."""
    _run(r"""
const row = { id: 'chrome', transport: 'stdio', command: 'node', args: ['server.mjs'], enabled: true,
    task_session: true, browser_policy: true };
const page = await open('tools/chrome', { MCP_ENABLED: true, MCP_SERVERS: [row, { ...row, id: 'plain', task_session: false,
    browser_policy: false }] });
assert.deepEqual(collectMcpSettings().MCP_SERVERS.map((each) => [each.task_session, each.browser_policy]), [[true, true], [false, false]]);
assert.ok(!page.text().includes('Fields kept but not used'), page.text());
""")


def test_mcp_ui_will_not_save_held_flags_on_a_remote_transport_until_they_are_removed():
    """Transport select → the form's notice → Save's refusal → Remove unsupported fields, through the real handlers.

    Import cannot reach this form (it changes no transport and refuses the flags off stdio:
    tests/test_mcp_import.py); false/false on a remote server stays equivalent to omission.
    On stdio the lifetime tick edits the form and its note in place, and an imported browser policy holds it on.
    The rendered run that switched back to stdio with its URL still typed (Save then wrote a
    row the loader refused, and its tools disappeared) is replayed last: each payload the real
    writer would send goes to the real loader, and Save refuses exactly the ones it drops."""
    out = _run(r"""
const HELD = { id: 'held', enabled: true, transport: 'stdio', command: 'node', args: ['server.mjs'],
    task_session: true, browser_policy: true };
const notice = (page) => (page.container.querySelector('[data-mcp-unsupported]')?.textContent || '').replace('Fields kept but not used: ', '');
let page = await open('tools/held', { MCP_SERVERS: [HELD] });
assert.equal(notice(page), '');
assert.equal(validateMcpSettings().length, 0);
await page.type('transport', 'streamable_http');
assert.match(notice(page), /task_session, browser_policy/);
let errors = validateMcpSettings();
assert.equal(errors.length, 1);
assert.equal(errors[0].input, page.field('transport'));
assert.match(errors[0].message, /task_session and browser_policy apply only to/);
// Save says the refusal beside itself and sends nothing.
await page.press('[data-editor-save]');
assert.match(page.result(), /task_session and browser_policy apply only to/);
assert.equal(server.posts.length, 0);
await page.type('transport', 'stdio');  // a display or a passing switch clears nothing
assert.deepEqual([saved().task_session, saved().browser_policy], [true, true]);
assert.equal(validateMcpSettings().length, 0);
await page.type('transport', 'sse');
await page.type('url', 'https://example.test/mcp');
assert.equal(validateMcpSettings().length, 1);
await page.press('[data-mcp-clear-unsupported]');
assert.ok(!Object.hasOwn(saved(), 'task_session') && !Object.hasOwn(saved(), 'browser_policy'), JSON.stringify(saved()));
assert.equal(saved().transport, 'sse');
assert.equal(validateMcpSettings().length, 0);
assert.equal(notice(page), '');
assert.equal(page.all('[data-mcp-lifetime]').length, 0);
page = await open('tools/held', { MCP_SERVERS: [HELD, { ...HELD, id: 'policy-off', browser_policy: false }] });
assert.equal(page.all('[data-mcp-lifetime]').length, 1);  // a held stdio form says what it does
assert.match(page.text(), /browser_policy:/);
assert.doesNotMatch((await open('tools/policy-off', server.settings)).text(), /browser_policy:/);
page = await open('tools/plain', { MCP_SERVERS: [{ id: 'plain', enabled: true, transport: 'stdio', command: 'node', args: ['server.mjs'],
    env_from_settings: { TOKEN: 'CUSTOM_KEY' }, allowed_tools: ['read'] }] });
let session = page.field('task_session');
assert.ok(!session.hasAttribute('checked') && !session.disabled);  // per-call stays the default
assert.equal(session.getAttribute('aria-describedby'), 'mcp-0-lifetime');
const note = page.container.querySelector('[data-mcp-lifetime]');
assert.match(note.textContent, /^Each tool call starts a new server process\./);
assert.ok(!Object.hasOwn(saved(), 'task_session'));
const sent = env.calls.length;
for (const [on, event] of [[true, 'input'], [false, 'change'], [true, 'change'], [false, 'input']]) {
    assert.equal(await page.tick('task_session', on, event), session, event);  // edited in place: the focused tick keeps its node
    assert.equal(saved().task_session, on, event);
    assert.deepEqual([saved().env_from_settings, saved().allowed_tools], [{ TOKEN: 'CUSTOM_KEY' }, ['read']], event);
    assert.match(note.textContent, on ? /^One server process serves every call in a task\./ : /^Each tool call starts/);
}
assert.equal(page.container.querySelector('[data-editor-discard]').hasAttribute('hidden'), false, 'the form says it holds unsaved text');
assert.equal(env.calls.length, sent, 'no edit writes or reads by itself');
page = await open('tools/held', { MCP_SERVERS: [{ ...HELD, task_session: 'TRUE', browser_policy: 'yes' }] });  // the loader's spellings
session = page.field('task_session');
assert.ok(session.hasAttribute('checked') && session.disabled);
assert.match(page.text(), /requires a task session; use Import to change that policy explicitly/);
for (const event of ['input', 'change']) {  // a stale or synthetic event cannot drop the imported policy's lifetime
    await page.tick('task_session', false, event);
    assert.equal(session.checked, true, event);
    assert.deepEqual([saved().task_session, saved().browser_policy], ['TRUE', 'yes'], event);
}
assert.equal(page.container.querySelector('[data-editor-discard]').hasAttribute('hidden'), true, 'nothing was edited');
for (const off of [false, 'false', '', 0, null]) {  // false/false on a remote server equals omission
    page = await open('tools/remote', { MCP_SERVERS: [{ id: 'remote', enabled: true, transport: 'streamable_http',
        url: 'https://example.test/mcp', task_session: off, browser_policy: off }] });
    assert.equal(notice(page), '', String(off));
    assert.equal(validateMcpSettings().length, 0, String(off));
    assert.equal(saved().task_session, off);
}
page = await open('tools/remote', { MCP_SERVERS: [{ id: 'remote', transport: 'sse', url: 'https://example.test/mcp', task_session: 'true' }] });
assert.match(notice(page), /task_session/);  // the loader reads 'true' as on
assert.equal(validateMcpSettings().length, 1);
const snaps = [];
const snap = (label) => snaps.push({ label, refused: validateMcpSettings().map((error) => error.message), server: saved() });
page = await open('tools/held', { MCP_SERVERS: [HELD] });  // the rendered run: stdio → HTTP with a URL, refused, back to stdio
await page.type('transport', 'streamable_http');
await page.type('url', 'http://127.0.0.1:9/mcp');
snap('http-with-held-flags');
await page.type('transport', 'stdio');
assert.equal(notice(page), 'url');
errors = validateMcpSettings();
assert.equal(errors.length, 1);
assert.equal(errors[0].input, page.field('transport'));
assert.match(errors[0].message, /^url is not used by Local process \(stdio\) servers, so the server would not load with it\. /);
assert.equal(saved().url, 'http://127.0.0.1:9/mcp');  // refused, never dropped
snap('back-on-stdio-with-url');
await page.press('[data-mcp-clear-unsupported]');  // only the URL goes: on stdio the held flags are applied fields
assert.deepEqual([saved().transport, saved().url, saved().task_session, saved().browser_policy], ['stdio', '', true, true]);
assert.equal(validateMcpSettings().length, 0);
snap('back-on-stdio-url-removed');
page = await open('tools/held', { MCP_SERVERS: [{ ...HELD, future_field: { retained: true } }] });
assert.equal(notice(page), 'future_field');  // shown as before; the loader keeps it with a warning
assert.equal(validateMcpSettings().length, 0);
snap('unknown-field-kept');
console.log(JSON.stringify(snaps));
""")
    from ouroboros import mcp_client

    loaded = {}
    for snap in json.loads(out.strip().splitlines()[-1]):  # what the real writer would send, as loaded
        errors = []
        loaded[snap["label"]] = (mcp_client.normalize_server_config(snap["server"], errors=errors), errors)
        assert (loaded[snap["label"]][0] is None) == bool(snap["refused"]), (snap, errors)  # Save refuses the drops
    assert list(loaded) == ["http-with-held-flags", "back-on-stdio-with-url", "back-on-stdio-url-removed",
                            "unknown-field-kept"]
    assert loaded["back-on-stdio-with-url"][1] == ["MCP_CONFIG_ERROR: fields unsupported by this transport: url"]
    removed = loaded["back-on-stdio-url-removed"][0]
    assert (removed.transport, removed.task_session, removed.browser_policy) == ("stdio", True, True)
    assert loaded["unknown-field-kept"][0].configuration_warnings  # kept with the loader's warning, never refused


def test_mcp_ui_locks_the_transport_of_a_skill_bound_row_and_refuses_one_off_stdio():
    """A Connect-tools row is stdio by the loader's rule: its page shows that transport without offering
    another, while an ordinary row keeps every choice; a bound row saved on another transport is refused
    by Save exactly as the loader refuses it."""
    out = _run(r"""
const BOUND = { id: 'chrome_browser', name: 'Chrome (shared tab)', enabled: true, transport: 'stdio', skill: 'chrome',
    task_session: true, browser_policy: true };
const PLAIN = { id: 'plain', enabled: true, transport: 'stdio', command: 'node' };
const options = (page) => page.field('transport').querySelectorAll('option').map((node) => node.getAttribute('value')
    + (node.hasAttribute('selected') ? ' selected' : ''));
let page = await open('tools/chrome_browser', { MCP_SERVERS: [BOUND, PLAIN] });
assert.ok(page.field('transport').disabled);
assert.equal(page.field('transport').getAttribute('aria-describedby'), 'mcp-0-endpoint');
assert.ok(page.field('id').hasAttribute('readonly'));
assert.deepEqual(options(page), ['stdio selected']);
assert.equal(page.field('command'), null);  // the skill derives its launch: no command, arguments, folder or environment
assert.deepEqual(['args', 'cwd', 'env', 'env_from_settings'].map(page.field), [null, null, null, null]);
assert.match(page.container.querySelector('#mcp-0-endpoint').textContent, /^The server the skill chrome declares\./);
// The skill's reviewed manifest owns its lifetime: shown, never offered; an ordinary stdio row keeps the owner's choice.
const session = page.field('task_session');
assert.ok(session.hasAttribute('checked') && session.disabled);
assert.match(page.container.querySelector('[data-mcp-lifetime]').textContent, /^One server process serves every call in a task\.[^]* That process may ask Ouroboros’s browser rules about its requests\. The skill chrome sets this lifetime; each start follows its reviewed files\.$/);
for (const event of ['input', 'change']) {  // a stale or synthetic event cannot change the skill's lifetime
    await page.tick('task_session', false, event);
    assert.equal(session.checked, true, event);
}
assert.equal(validateMcpSettings().length, 0);
const snaps = [{ label: 'bound-stdio', refused: [], server: saved() }];
page = await open('tools/plain', { MCP_SERVERS: [BOUND, PLAIN] });
assert.ok(!page.field('transport').disabled && !page.field('id').hasAttribute('readonly'));
assert.deepEqual(options(page), ['streamable_http', 'sse', 'stdio selected']);
assert.ok(!page.field('task_session').disabled);
assert.doesNotMatch(page.text(), /sets this lifetime/);
page = await open('tools/chrome_browser', { MCP_SERVERS: [{ ...BOUND, transport: 'sse', url: 'https://example.test/mcp',
    task_session: false, browser_policy: false }] });
assert.equal(page.container.querySelector('[data-mcp-unsupported]').textContent, 'Fields kept but not used: skill');
const errors = validateMcpSettings();
assert.equal(errors.length, 1);
assert.equal(errors[0].input, page.field('transport'));
assert.match(errors[0].message, /^skill is not used by SSE \(Server-Sent Events\) servers, so the server would not load with it\. /);
snaps.push({ label: 'bound-sse', refused: errors.map((error) => error.message), server: saved() });
console.log(JSON.stringify(snaps));
""")
    from ouroboros import mcp_client

    snaps = json.loads(out.strip().splitlines()[-1])
    assert [snap["label"] for snap in snaps] == ["bound-stdio", "bound-sse"]
    for snap in snaps:  # what the real writer would send, as loaded
        errors = []
        loaded = mcp_client.normalize_server_config(snap["server"], errors=errors)
        assert (loaded is None) == bool(snap["refused"]), (snap, errors)  # Save refuses exactly the drops
    assert snaps[0]["server"]["skill"] == "chrome" and not any(snaps[0]["server"].get(k) for k in ("command", "args", "cwd"))


def test_mcp_test_button_preserves_saved_url_only_credentials():
    """Exercise the registered click handler, not a copy of its payload expression."""
    _run(r"""
for (const [row, page_id, selected] of [
    [{ id: 'saved', url: 'https://***@host.test/mcp', auth_token: '' }, 'saved', 'saved'],
    [{ id: 'saved', url: 'https://host.test/mcp', auth_token: '***' }, 'saved', 'saved'],
    // A saved server identified by its name alone still names its saved identity.
    [{ name: 'Name Only', url: 'https://host.test/mcp', headers: { 'X-Key': '***set***' } }, 'name_only', 'Name Only'],
    // Test the saved entry even if none of its fields is masked.
    [{ id: 'plain', url: 'https://new:credential@host.test/mcp', auth_token: '' }, 'plain', 'plain'],
]) {
    const tokens = { MCP_SERVERS: 'shown-list' };
    const page = await open(`tools/${page_id}`, { MCP_SERVERS: [row], _meta: { tokens } });
    await page.press('[data-mcp-test]');
    // The saved row is selected on the host. No credential or masked URL is copied into the probe.
    assert.deepEqual(server.tests.at(-1), { server_id: selected, if_unchanged: tokens });
    assert.equal(page.field('url').getAttribute('value'), row.url);
    assert.match(page.result(), /The connection works\. 1 tool discovered\. No tool was called\./);
    assert.equal(page.container.querySelector('[data-mcp-test]').disabled, false);
}
// A server not saved yet has no saved identity to name.
const fresh = await open('tools/+new', { MCP_SERVERS: [] });
await fresh.type('name', 'Fresh');
await fresh.type('url', 'https://host.test/mcp');
await fresh.press('[data-mcp-test]');
assert.equal(server.tests.at(-1).server_id, undefined);
assert.equal(server.tests.at(-1).server.url, 'https://host.test/mcp');
assert.equal(server.posts.length, 0, 'Test saves nothing');
""")


def test_mcp_headers_ui_preserves_malformed_rows_and_literal_values():
    """Execute the actual projection, including entries the list cannot draw as a server."""
    _run(r"""
const entries = [null, 'malformed legacy row', {id:'old', headers:'***set***'},
 {id:'multi', headers:{Authorization:'***set***','X-Key':'literal...','X-Empty':''}, future_field:{kept:true}}];
const list = await open('tools', { MCP_SERVERS: entries });
const out = collectMcpSettings().MCP_SERVERS;
assert.deepEqual(out.slice(0,2), entries.slice(0,2));
assert.equal(out[2].headers, entries[2].headers);
assert.deepEqual(out[3].headers, entries[3].headers);
assert.deepEqual(out[3].future_field, entries[3].future_field);
assert.equal(list.all('[data-mcp-invalid]').length, 2);
assert.match(list.text(), /Entry 1 cannot be read.*It is kept as it is until you remove it\./s);
assert.deepEqual(list.all('[data-entry-id]').map((node) => node.dataset.entryId), ['old', 'multi']);
assert.match((await open('tools/old', { MCP_SERVERS: entries })).text(), /Saved headers are malformed/);
""")


def test_mcp_cards_show_catalog_estimates_and_schema_timing():
    """#2332: the sum at task start excludes on-demand schemas; weights describe the catalog, not a call."""
    _run(r"""
const status = { enabled: true, sdk_available: true, servers: [
    { id: 'gitlab', tool_count: 99, map_tokens: 2400, schema_tokens: 31000, schemas_at_start: false },
    { id: 'slack', tool_count: 11, map_tokens: 120, schema_tokens: 4600, schemas_at_start: true }],
    weights: { tools: 110, map_tokens: 2600, schema_tokens_from_task_start: 4600 } };
const settings = { MCP_ENABLED: true, MCP_SERVERS: [{ id: 'gitlab', url: 'https://g.test/mcp', enabled: true },
    { id: 'slack', url: 'https://s.test/mcp', enabled: true, schemas_at_start: 'true' }] };
const weight = (page) => page.container.querySelector('[data-mcp-weight]').textContent;
const gitlab = await open('tools/gitlab', settings, status);
assert.ok(gitlab.field('schemas_at_start'));
assert.equal(weight(gitlab), 'Main Low/Max estimate (tokens): map ≈2.4k; schemas ≈31.0k on demand.');
const slack = await open('tools/slack', settings, status);
assert.equal(weight(slack), 'Main Low/Max estimate (tokens): map ≈120; schemas ≈4.6k at start.');
assert.ok(slack.field('schemas_at_start').hasAttribute('checked'));
assert.equal(saved(0).schemas_at_start, false);
assert.equal(saved(1).schemas_at_start, true);
// Unpinning updates the form's schema timing before any Save.
await slack.tick('schemas_at_start', false, 'change');
assert.equal(weight(slack), 'Main Low/Max estimate (tokens): map ≈120; schemas ≈4.6k on demand.');
assert.equal(saved(1).schemas_at_start, false);
const list = await open('tools', settings, status);
const total = list.container.querySelector('[data-mcp-global]').textContent;
assert.equal(total.trim(), '2 servers configured, 110 tools discovered. Main Low/Max estimate (tokens): map ≈2.6k; schemas ≈4.6k at start, others on demand.');
// Every counted server pinned: nothing waits for demand, so the sum names no others.
const pinned = { ...status, servers: status.servers.map((row) => ({ ...row, schemas_at_start: true })),
    weights: { ...status.weights, schema_tokens_from_task_start: 35600 } };
const all = await open('tools', settings, pinned);
assert.equal(all.container.querySelector('[data-mcp-global]').textContent.trim(),
    '2 servers configured, 110 tools discovered. Main Low/Max estimate (tokens): map ≈2.6k; schemas ≈35.6k at start.');
// An older text flag reads as the loader reads it ('yes', 'on', '1'; anything else is off): switch, weight and Save agree.
for (const [flag, on] of [['yes', true], ['On', true], ['maybe', false]]) {
    const rows = [settings.MCP_SERVERS[0], { ...settings.MCP_SERVERS[1], schemas_at_start: flag }];
    const page = await open('tools/slack', { ...settings, MCP_SERVERS: rows }, status);
    assert.equal(page.field('schemas_at_start').hasAttribute('checked'), on, flag);
    assert.equal(weight(page), `Main Low/Max estimate (tokens): map ≈120; schemas ≈4.6k ${on ? 'at start' : 'on demand'}.`);
    assert.equal(saved(1).schemas_at_start, on, flag);
}
""")


def test_mcp_estimates_follow_a_language_switch_on_the_open_page_and_keep_an_unsaved_pin():
    """The estimates are composed strings the overlay leaves alone: an open list and an open server page say them again
    in the new language, the page from its unsaved form, and leaving either page takes its listener with it."""
    _run(r"""
import { applyPayload, setMissTransport } from './web/modules/i18n.js';
setMissTransport(() => Promise.resolve(null));
document.documentElement = new NodeStub('html');
document.createTreeWalker = () => ({ nextNode: () => null });  // the overlay's walk: the stand-in body holds no text
const RU = { language: 'ru', english: false, revision: 1, entries: {
    'Main Low/Max estimate (tokens): map {map}; schemas {schemas} on demand.': { text: 'Оценка Main Low/Max (токены): карта {map}; схемы {schemas} по запросу.' },
    'Main Low/Max estimate (tokens): map {map}; schemas {schemas} at start.': { text: 'Оценка Main Low/Max (токены): карта {map}; схемы {schemas} с начала.' },
    'Main Low/Max estimate (tokens): map {map}; schemas {schemas} at start, others on demand.': {
        text: 'Оценка Main Low/Max (токены): карта {map}; схемы {schemas} с начала, остальные по запросу.' } } };
const EN = { language: '', english: true, revision: 2, entries: {} };
const status = { enabled: true, sdk_available: true, servers: [
    { id: 'gitlab', tool_count: 99, map_tokens: 2400, schema_tokens: 31000, schemas_at_start: false },
    { id: 'slack', tool_count: 11, map_tokens: 120, schema_tokens: 4600, schemas_at_start: true }],
    weights: { tools: 110, map_tokens: 2600, schema_tokens_from_task_start: 4600 } };
const settings = { MCP_ENABLED: true, MCP_SERVERS: [{ id: 'gitlab', url: 'https://g.test/mcp', enabled: true },
    { id: 'slack', url: 'https://s.test/mcp', enabled: true, schemas_at_start: true }] };
const listeners = () => (window.events.get('ouro:language-changed') || []).length;
const before = listeners();
const slack = await open('tools/slack', settings, status);
assert.equal(listeners(), before + 1);
const weight = () => slack.container.querySelector('[data-mcp-weight]').textContent;
const pin = await slack.tick('schemas_at_start', false, 'change');  // unsaved: the form holds it
applyPayload(RU);
assert.equal(weight(), 'Оценка Main Low/Max (токены): карта ≈120; схемы ≈4.6k по запросу.');
assert.equal(slack.field('schemas_at_start'), pin, 'the same control, not a redrawn one');
assert.equal(pin.checked, false);
assert.equal(saved(1).schemas_at_start, false, 'Save would still send the unsaved choice');
applyPayload(EN);
assert.equal(weight(), 'Main Low/Max estimate (tokens): map ≈120; schemas ≈4.6k on demand.');
const list = await open('tools', settings, status);  // the server page's Discard and unmount came first
assert.equal(listeners(), before + 1, 'the left page took its listener');
const statusLine = () => list.container.querySelector('[data-mcp-global-status]').textContent;
const estimate = () => list.container.querySelector('[data-mcp-global-estimate]').textContent.trim();
applyPayload(RU);
assert.equal(estimate(), 'Оценка Main Low/Max (токены): карта ≈2.6k; схемы ≈4.6k с начала, остальные по запросу.');
assert.equal(statusLine(), '2 servers configured, 110 tools discovered.');
applyPayload(EN);
assert.equal(estimate(), 'Main Low/Max estimate (tokens): map ≈2.6k; schemas ≈4.6k at start, others on demand.');
mounted.unmount();
mounted = null;
assert.equal(listeners(), before, 'no page left listening');
applyPayload(RU);
assert.equal(estimate(), 'Main Low/Max estimate (tokens): map ≈2.6k; schemas ≈4.6k at start, others on demand.');
applyPayload(EN);
""")


def test_mcp_cards_show_a_remote_servers_sign_in_with_one_fact_in_view():
    """A remote server that asked for sign-in (``mcp_oauth``) leads its page with why and one button; the paste and
    the owner's own app registration stay under Sign-in options, so a signed-in server can renew with the owner's
    own app, or sign out; others show nothing."""
    _run(r"""
const status = { enabled: true, sdk_available: true, servers: [
    { id: 'superset', tool_count: 0, sign_in: { state: 'sign_in_required', reason: 'refresh_rejected', since: 'x', issuer: 'https://a.test/' } },
    { id: 'docs', tool_count: 3, sign_in: { state: 'signed_in', since: 'x', issuer: 'https://d.test/' } },
    { id: 'plain', tool_count: 2 }] };
const settings = { MCP_ENABLED: true, MCP_SERVERS: [{ id: 'superset', url: 'https://s.test/mcp', enabled: true },
    { id: 'docs', url: 'https://d.test/mcp', enabled: true }, { id: 'plain', url: 'https://p.test/mcp', enabled: true }] };
const strip = (page) => page.container.querySelector('[data-mcp-sign-in]');
const actions = (page) => strip(page).querySelectorAll('[data-mcp-sign-in-action]').map((node) => node.dataset.mcpSignInAction);
const lead = (page) => ['[data-mcp-state]', '[data-mcp-lead-act]'].map((part) => page.container.querySelector(part)).map((node) => (node.hidden ? '' : node.textContent));
const asked = await open('tools/superset', settings, status);
assert.deepEqual(lead(asked), ['Stopped · the provider no longer accepts the sign-in', 'Sign in again']);
assert.deepEqual([actions(asked), strip(asked).querySelector('[data-mcp-sign-in-fact]')], [['complete'], null], 'said once, with its one button');
const details = strip(asked).querySelector('.mcp-sign-in-details');
assert.equal(details.querySelector('summary').textContent, 'Sign-in options');
assert.ok(details.querySelector('[data-mcp-sign-in-returned]') && details.querySelector('[data-mcp-sign-in-client-id]'));
assert.equal(details.querySelectorAll('[data-mcp-sign-in-action]')[0].dataset.mcpSignInAction, 'complete');
const signed = await open('tools/docs', settings, status);
assert.match(strip(signed).textContent, /Signed in/);
assert.deepEqual(actions(signed), ['begin', 'sign_out', 'complete']);
assert.equal(strip(signed).querySelector('[data-mcp-sign-in-action="begin"]').textContent, 'Sign in again');
assert.ok(strip(signed).querySelector('.mcp-sign-in-details').querySelector('[data-mcp-sign-in-client-id]'), 'its own app stays reachable while signed in');
const plain = await open('tools/plain', settings, status);
assert.ok(strip(plain).hidden && strip(plain).dataset.signInKey === '');
// The list offers Sign in on the head of the one server whose status asks for it.
const list = await open('tools', settings, status);
assert.deepEqual(list.all('[data-entry-id]').map((head) => [head.dataset.entryId, head.querySelector('[data-entry-sign-in]')?.textContent || '']),
    [['superset', 'Sign in again'], ['docs', ''], ['plain', '']]);
""")


def test_mcp_sign_in_row_follows_the_saved_identity_and_offers_a_step_up():
    """MCP_RV1: a server saved without an explicit id (identity from its name) finds its status row, and a
    grant that needs a wider scope stays signed in while offering Sign in again."""
    _run(r"""
const status = { enabled: true, sdk_available: true, servers: [
    { id: 'superset', tool_count: 0, sign_in: { state: 'sign_in_required', reason: 'not_signed_in', since: 'x' } },
    { id: 'files', tool_count: 4, sign_in: { state: 'signed_in', reason: 'insufficient_scope', required_scope: 'files:read files:write', since: 'x' } }] };
const settings = { MCP_ENABLED: true, MCP_SERVERS: [
    { id: '', name: 'Superset', url: 'https://s.example/mcp', enabled: true },
    { id: 'files', url: 'https://f.example/mcp', enabled: true }] };
const strip = (page) => page.container.querySelector('[data-mcp-sign-in]');
const actions = (page) => strip(page).querySelectorAll('[data-mcp-sign-in-action]').map((node) => `${node.dataset.mcpSignInAction}:${node.textContent}`);
const named = await open('tools/superset', settings, status);  // its page is found by the identity its name gives
const lead = (page) => ['[data-mcp-state]', '[data-mcp-lead-act]'].map((part) => page.container.querySelector(part).textContent);
assert.deepEqual(lead(named), ['Sign-in needed: not signed in yet', 'Sign in'], 'a first sign-in is no "again"');
const wider = await open('tools/files', settings, status);
assert.deepEqual(lead(wider), ['Signed in; a call needs more access', 'Sign in again']);
assert.match(strip(wider).querySelector('.mcp-sign-in-details').textContent, /Requested access: files:read files:write/);
assert.deepEqual(actions(wider), ['sign_out:Sign out', 'complete:Finish sign-in']);  // a step-up finishes by paste too
assert.ok(strip(wider).querySelector('[data-mcp-sign-in-returned]'));
const list = await open('tools', settings, status);
assert.deepEqual(list.all('[data-entry-sign-in]').map((button) => button.textContent), ['Sign in', 'Sign in again']);
""")
