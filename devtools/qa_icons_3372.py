#!/usr/bin/env python3
"""Missing ordinary icon observations from run 46802932439/1, on the dedicated QA ref."""
from __future__ import annotations

import argparse
import base64
from contextlib import closing, contextmanager
import hashlib
from itertools import groupby
import json
import mimetypes
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import parse_qs, unquote, urlsplit


BASE = 'c1c44657e82dd5b8414ceee40e2e93059f0087a5'
BASE_TREE = '7ca5c747e48911d671bdfa0e1073130f376ab14f'
PRODUCT = 'c5222824e3a159e75903ddeb47ee722bad2d4b2d'
PRODUCT_TREE = '5ca375213afb90d06b8763cf6370683959d15679'
PREVIOUS_QA = 'bc198bfaf318dfd06e21f7916a4742a8fb7592fa'
CARRIER = '.github/workflows/ui-browser-push.yml'
SCRIPT = 'devtools/qa_icons_3372.py'
NATIVE = 'devtools/qa_icons_3372_native.py'
SELECTION = 'devtools/qa_icons_3372_cases.json'
CAPTURE_TESTS = ('tests/test_emoji_free_controls_browser.py', 'tests/test_circle_model_browser.py',
                 'tests/test_widgets_ui_browser_widths.py')
QA_REF = 'refs/heads/qa/icons-3372-partial'
REPO = 'razzant/ouroboros'
ORIGIN = 'http://127.0.0.1:5179'  # synthetic origin; no listening socket
SCOPE = '0123456789abcdef'
NAME = 'notes.md'
NOTE = 'Saved text from the sample document.\n'
DRAFT = 'Draft kept in the reading place'
UPLOAD = f'{"1" * 32}_{NAME}'
OLDER = 'Please check whether the release notes mention the keyboard shortcut.'
NEWER = 'I checked the release notes. They describe the keyboard shortcut and how to turn it off.'
PROFILES = {'desktop': (1280, 860), 'phone': (390, 844)}
ENGINES = ('chromium', 'webkit')
THEMES = ('light', 'dark')
SCENE_SELECTION = {
    ('chromium', '*', '*'): ('chat_reply_copy', 'composer_attachments', 'chat_find', 'model_sources_rtl',
                             'files_navigation', 'settings_disclosure', 'settings_select', 'settings_select_forced_colors'),
    ('chromium', 'phone', '*'): ('reply_swipe',),
    ('chromium', 'desktop', '*'): ('report_example_disclosure',),
    ('chromium', 'desktop', 'light'): ('settings_disclosure_forced_colors',),
    ('webkit', '*', '*'): ('composer_attachments',),
    ('webkit', 'phone', 'dark'): ('storage_disclosure',),
}
FRAMES = {
    'chat_reply_copy': ('chat-buttons', 'chat-reply'),
    'reply_swipe': ('chat-swipe-armed',),
    'composer_attachments': ('attachments-delivered',),
    'chat_find': ('chat-search',),
    'model_sources_rtl': ('rtl-model-sources-closed', 'rtl-model-sources-open'),
    'files_navigation': ('files-list', 'files-editor'),
    'settings_disclosure': ('settings-closed', 'settings-open'),
    'settings_disclosure_forced_colors': ('forced-settings-closed', 'forced-settings-open'),
    'settings_select': ('settings-select',),
    'settings_select_forced_colors': ('forced-settings-select',),
    'storage_disclosure': ('storage-closed', 'storage-open', 'storage-empty'),
    'report_example_disclosure': ('beautiful-context-closed', 'beautiful-context-open'),
}
MODEL_SOURCES = (('sample-paper', 'Sample Paper'), ('sample-ink', 'Sample Ink'))
STORAGE_COUNTS = ('2026-10-18T10:10:00+00:00', '2026-10-18T10:11:00+00:00')
TOP = ('index.html', 'app.js', 'theme.js', 'ui.css', 'style.css', 'settings.css',
       'cards.css', 'consciousness.css', 'model_roles.css', 'model_wait.css', 'room_work.css',
       'peer_links.css', 'chart.umd.min.js', 'purify.min.js', 'marked.min.js', 'highlight.min.js',
       'mermaid.min.js', 'favicon.png', 'logo.jpg', 'context-report.html')
ASSET_DIRS = ('modules', 'vendor')
FILE_KEY = 'document-20-filled'
TWO_PAINTS = '() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))'
STAGED_REPLY = """() => Object.keys(sessionStorage).filter(k => k.startsWith('ouro_chat_reply'))
    .map(k => JSON.parse(sessionStorage.getItem(k)).address)"""
OBSERVE = r"""() => {
    window.__iconCopies = [];
    Object.defineProperty(navigator, 'clipboard', {value: {
        writeText: async text => { window.__iconCopies.push(text); }
    }});
    const exec = document.execCommand.bind(document);
    document.execCommand = (name, ...rest) => ['copy','cut','paste'].includes(String(name).toLowerCase())
        ? false : exec(name, ...rest);
    window.__iconLandings = [];
    new MutationObserver(changes => {
        for (const {target, oldValue} of changes) {
            const address = target.dataset.rowAddress;
            if (address && !String(oldValue || '').split(/\s+/).includes('is-quote-target')
                && target.classList.contains('is-quote-target')) window.__iconLandings.push(address);
        }
    }).observe(document, {subtree:true, attributes:true, attributeFilter:['class'], attributeOldValue:true});
}"""
GLYPH = r"""async (node, expected) => {
    const svg = node.matches('svg') ? node : node.querySelector('svg');
    if (!svg) {
        const textFile = node.matches('.chat-file-glyph') && node.textContent.trim() === '▤';
        const rect = node.getBoundingClientRect(), style = getComputedStyle(node);
        return {carrier: textFile ? 'U+25A4' : 'no-svg', paths: [], matches: false,
            cssPx: [rect.width, rect.height], visible: textFile && rect.width > 0 && rect.height > 0
                && style.visibility === 'visible' && +style.opacity > 0};
    }
    const paths = [...svg.querySelectorAll('path')];
    const ds = paths.map(p => p.getAttribute('d'));
    const box = svg.getBBox(), rect = svg.getBoundingClientRect(), style = getComputedStyle(svg);
    const visible = rect.width > 0 && rect.height > 0 && box.width > 0 && box.height > 0
        && style.visibility === 'visible' && +style.opacity > 0;
    let matches = null;
    if (expected) {
        const {FLUENT} = await import('/static/modules/fluent_glyphs.js');
        const original = [...(FLUENT[expected] || '').matchAll(/ d="([^"]+)"/g)].map(m => m[1]);
        matches = original.length > 0 && JSON.stringify(ds) === JSON.stringify(original)
            && svg.getAttribute('viewBox') === '0 0 20 20'
            && Boolean(svg.closest('[aria-hidden="true"]')) && svg.getAttribute('focusable') === 'false'
            && paths.some(p => {
                const s = getComputedStyle(p);
                return s.fill === s.color && s.stroke === 'none' && +s.fillOpacity > 0 && +s.opacity > 0;
            });
    }
    return {carrier: 'svg', visible, matches, paths: ds, viewBox: svg.getAttribute('viewBox'), scale: style.scale,
        transform: style.transform, cssPx: [rect.width, rect.height]};
}"""


def check(value, reason):
    if not value:
        raise AssertionError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def failure(exc, step):
    # Only line numbers in this pinned script and a fixed stage leave the runner.
    sites = []
    trace = exc.__traceback__
    while trace:
        code = trace.tb_frame.f_code
        if code.co_filename == __file__:
            sites.append(f'{code.co_name}:{trace.tb_lineno}')
        trace = trace.tb_next
    return dict(reason=type(exc).__name__, step=step, sites=sites)


def launch_failure(exc, engine):
    info = failure(exc, 'browser.launch')
    # Closed vocabulary. Never copy Playwright command lines, stderr or local paths.
    message = str(exc).lower()
    for marker, kind in (('no usable sandbox', 'sandbox_unavailable'),
                         ('failed to move to new namespace', 'namespace_unavailable'),
                         ('executable doesn\'t exist', 'bundled_executable_missing'),
                         ('host system is missing dependencies', 'runtime_libraries_missing')):
        if marker in message:
            info['diagnostic'] = kind
            break
    else:
        info['diagnostic'] = 'launch_cause_unknown'
    return dict(status='unavailable', sandbox_requested=engine == 'chromium', **info)


def git(*args, data=None, limit=45):
    return subprocess.run(['git', '--no-optional-locks', *args], input=data, capture_output=True,
                          check=True, timeout=limit,
                          env={**os.environ, 'GIT_NO_REPLACE_OBJECTS': '1', 'GIT_NO_LAZY_FETCH': '1',
                               'GIT_TERMINAL_PROMPT': '0'}).stdout


def guard():
    check(os.environ.get('GITHUB_ACTIONS') == 'true' and os.environ.get('RUNNER_OS') == 'Linux',
          'Use the disposable Linux Actions runner only')
    for key, value in {'GITHUB_EVENT_NAME': 'workflow_dispatch', 'GITHUB_REF': QA_REF,
                       'GITHUB_REPOSITORY': REPO, 'GITHUB_RUN_ATTEMPT': '1'}.items():
        check(os.environ.get(key) == value, f'Unexpected {key}')
    head = git('rev-parse', 'HEAD').decode().strip()
    check(head == os.environ.get('GITHUB_SHA'), 'Checkout does not match the dispatch commit')
    with Path(os.environ['GITHUB_EVENT_PATH']).open(encoding='utf-8') as event:
        check(json.load(event).get('inputs', {}).get('confirm_partial_icons') == f'ICON GAPS 3372 {head}',
              'Missing manual confirmation for this exact diagnostic commit')
    check(git('rev-list', '--parents', '-1', head).decode().split() == [head, PREVIOUS_QA],
          'Diagnostic must be a direct child of the previous QA commit')
    product = PRODUCT
    check(git('rev-list', '--parents', '-1', PREVIOUS_QA).decode().split() == [PREVIOUS_QA, product],
          'Previous QA commit must have the pinned product parent')
    check(set(git('diff', '--name-status', '--no-renames', PREVIOUS_QA, head).decode().splitlines())
          == {f'M\t{CARRIER}', f'M\t{SCRIPT}'}, 'Unexpected incremental diagnostic delta')
    check(git('rev-list', '--parents', '-1', product).decode().split() == [product, BASE],
          'Product commit must have the pinned base as its sole parent')
    for commit, expected in ((BASE, BASE_TREE), (product, PRODUCT_TREE)):
        check(git('rev-parse', f'{commit}^{{tree}}').decode().strip() == expected, 'Unexpected source tree')
    delta = set(git('diff', '--no-ext-diff', '--no-renames', '--name-status', product, head).decode().splitlines())
    modified = (CARRIER, *CAPTURE_TESTS)
    added = (SCRIPT, NATIVE, SELECTION)
    check(delta == {*(f'M\t{p}' for p in modified), *(f'A\t{p}' for p in added)}, 'Unexpected QA overlay')
    for path in (*modified, *added):
        check(Path(path).read_bytes() == git('show', f'{head}:{path}'), 'QA source changed after checkout')
    return head, product


def runtime_blobs(commit):
    # Enumerate only production assets. No web/tests or repository test inputs are requested.
    rows = git('ls-tree', '-r', '-z', f'{commit}:web', '--', *TOP, *ASSET_DIRS)
    selected = {}
    for item in filter(None, rows.split(b'\0')):
        meta, path = item.split(b'\t', 1)
        mode, kind, oid = meta.split()
        if mode in (b'100644', b'100755') and kind == b'blob':
            selected[path.decode()] = oid
    check('index.html' in selected and 'app.js' in selected, 'SPA entry assets not found')
    return selected


def source_assets(product):
    paths = {name: runtime_blobs(commit) for name, commit in (('before', BASE), ('after', product))}
    oids = sorted({oid for tree in paths.values() for oid in tree.values()})
    request = b'\n'.join(oids) + b'\n'
    # Both source revisions come from the initial four-commit checkout.
    wire = git('cat-file', '--batch', data=request)
    pos, blobs = 0, {}
    for oid in oids:
        end = wire.index(b'\n', pos)
        header = wire[pos:end].split()
        check(len(header) == 3 and header[:2] == [oid, b'blob'], 'Missing or wrong runtime object')
        size = int(header[2]); start = end + 1
        body = wire[start:start + size]
        check(hashlib.sha1(f'blob {size}\0'.encode() + body).hexdigest().encode() == oid
              and wire[start + size:start + size + 1] == b'\n', 'Runtime blob verification failed')
        blobs[oid] = body
        pos = start + size + 1
    check(pos == len(wire), 'Unexpected trailing runtime object bytes')
    return {name: {path: blobs[oid] for path, oid in tree.items()} for name, tree in paths.items()}


def row(i, role, text, **extra):
    ts = f'2026-10-18T10:0{i}:00.000000+00:00'
    return dict(chat_id=1, role=role, direction='in' if role == 'user' else 'out',
                ts=ts, history_id=i, row_address=f'row:1@{ts}#{str(i) * 12}', text=text, **extra)


ROWS = [row(1, 'user', OLDER), row(2, 'assistant', NEWER),
        row(3, 'user', 'Reference files for the release.', source='web', attachments=[
            dict(name=NAME, kind='file', mime='text/markdown', size=len(NOTE), available=True,
                 url=f'/api/files/download?upload={UPLOAD}'),
            dict(name=NAME, kind='file', mime='text/markdown', size=len(NOTE), available=False,
                 unavailable='download_failed')])]
ADDRESS = ROWS[1]['row_address']


def storage_snapshot(*, deleted=True):
    folders = [dict(path='/fixture/projects/archive', state='measured', counted_in='project_folders', bytes=1024,
                    unreadable=0, same_volume=True, active_projects=[], parts=[], rest=dict(count=0, bytes=0),
                    projects=[dict(name='Sample archive', deleted_at='', provenance='genesis')])] if deleted else []
    return dict(counting=False, count=dict(finished_at=STORAGE_COUNTS[0 if deleted else 1], bytes=4096,
                places=[dict(id='project_folders', group='work', present=True, bytes=4096)],
                deleted_projects=dict(state='counted', folders=folders, no_folder=0)))


class Fixture:
    """Passive data only. Product script bytes are Git blobs, not fixture contents."""

    def __init__(self, assets):
        self.assets, self.served, self.defaults, self.blocked = assets, {}, set(), []
        self.index_wire = None
        self.report_documents = 0
        self.storage_reads = []
        self.responses = {
            '/api/chat/history': dict(profile_scope=SCOPE, messages=ROWS, progress=[], has_more=False,
                                      page_cursor='recent'),
            '/api/chat/search': dict(candidates=ROWS[1::-1], has_more=False, next_cursor=None,
                                     searched={'beginning': True}),
            '/api/state': dict(supervisor_ready=True, active_chat_activities=[], projects=[]),
            '/api/projects': dict(projects=[]),
            '/api/health': dict(ok=True, version='fixture'),
            '/api/storage': storage_snapshot(),
            '/api/ui/i18n': dict(language='', chosen=False, english=True, revision=0, entries={},
                                 languages=[], stats={}, generator={'state': 'idle'}),
            '/api/settings': dict(OUROBOROS_RUNTIME_MODE='advanced', _meta={}),
            '/api/model-catalog': dict(errors=[],
                model_sources=[dict(id=source, label=label) for source, label in MODEL_SOURCES],
                items=[dict(provider_id='claudexor', provider=label, source_id=source,
                            id='fixture-model', name='Fixture model', value=f'claudexor::{source}=fixture-model')
                       for source, label in MODEL_SOURCES]),
        }

    def report_document(self, route):
        req = route.request
        if (self.report_documents or req.url != ORIGIN + '/static/context-report.html' or
                req.method != 'GET' or req.resource_type != 'document' or not req.is_navigation_request()):
            self.blocked.append('unexpected standalone report request')
            route.abort()
            return
        self.report_documents += 1
        route.fulfill(body=self.read('context-report.html'), content_type='text/html; charset=utf-8')

    def reject_report_socket(self, ws):
        self.blocked.append('unexpected standalone report WebSocket')
        ws.close(code=1008)

    def read(self, path):
        body = self.assets[path]
        self.served[path] = sha(body)
        return body

    def respond(self, route):
        req = route.request
        url = urlsplit(req.url)
        path = unquote(url.path)
        query = parse_qs(url.query)
        try:
            check(f'{url.scheme}://{url.netloc}' == ORIGIN, 'off-origin HTTP')
            if path == '/api/files/download':
                check(req.method in ('GET', 'HEAD') and query == {'upload': [UPLOAD]}, 'unexpected document read')
                route.fulfill(body=NOTE.encode() if req.method == 'GET' else b'',
                              headers={'content-type': 'text/markdown; charset=utf-8', 'content-length': str(len(NOTE))})
                return
            check(req.method == 'GET', 'non-read HTTP')
            if path == '/api/onboarding':
                route.fulfill(status=204)
            elif path == '/api/files/list':
                folder, = query.get('path', ['.'])
                check(folder in ('.', 'references'), 'unexpected folder read')
                entries = [dict(name=NAME, path=NAME, type='file', size=len(NOTE)),
                           dict(name='references', path='references', type='dir')] if folder == '.' else [
                           dict(name='outline.txt', path='references/outline.txt', type='file', size=12)]
                breadcrumb = [{'path': '.', 'name': 'Files'}]
                if folder != '.':
                    breadcrumb.append({'path': folder, 'name': folder})
                route.fulfill(json=dict(path=folder, parent_path='.', entries=entries, root_path='/fixture',
                                        breadcrumb=breadcrumb))
            elif path == '/api/files/read':
                check(query.get('path') == [NAME], 'unexpected file read')
                route.fulfill(json=dict(path=NAME, name=NAME, display_path=NAME, size=len(NOTE),
                                        is_text=True, content=NOTE, truncated=False))
            elif path == '/api/storage':
                hint = parse_qs(url.query, keep_blank_values=True)
                check(not url.query or any(hint == {'count': [stamp]} for stamp in STORAGE_COUNTS),
                      'unexpected Storage count hint')
                self.storage_reads.append(self.responses[path]['count']['finished_at'])
                route.fulfill(json=self.responses[path])
            elif path.startswith('/api/storage/'):
                raise AssertionError('only the passive Storage snapshot read is allowed')
            elif path in self.responses:
                if path == '/api/chat/search':
                    check(query.get('chat_id') == ['1'] and query.get('q') == ['keyboard shortcut'],
                          'unexpected chat search')
                route.fulfill(json=self.responses[path])
            elif path.startswith('/api/'):
                # Inert startup reads, itemized. No named assertion depends on their content.
                self.defaults.add(path)
                route.fulfill(json={})
            elif path == '/':
                html = self.read('index.html')
                check(html.count(b'<head>') == 1 and b'name="ouroboros-chat-preview-scope"' not in html,
                      'unexpected SPA head')
                body = html.replace(b'<head>', f'<head><meta name="ouroboros-chat-preview-scope" content="{SCOPE}">'.encode(), 1)
                self.index_wire = sha(body)
                route.fulfill(body=body, content_type='text/html; charset=utf-8')
            elif path.startswith('/static/') and (key := path.removeprefix('/static/')) in self.assets and key != 'index.html':
                mime = 'application/javascript' if key.endswith(('.js', '.mjs')) else mimetypes.guess_type(key)[0]
                route.fulfill(body=self.read(key), content_type=mime or 'application/octet-stream')
            else:
                raise AssertionError('unlisted static or document request')
        except Exception as exc:
            self.blocked.append(failure(exc, 'fixture.http'))
            route.abort()

    def websocket(self, ws):
        if ws.url != ORIGIN.replace('http:', 'ws:') + '/ws':
            self.blocked.append('unlisted WebSocket')
            ws.close(code=1008)
            return
        def receive(payload):
            try:
                kind = json.loads(payload).get('type')
            except (TypeError, ValueError, AttributeError):
                return
            if kind in ('chat', 'command'):
                self.blocked.append('unexpected chat submission')
        ws.on_message(receive)
        ws.send(json.dumps(dict(type='connection_profile', profile_scope=SCOPE)))
        # Intentionally never connect_to_server.


@contextmanager
def rtl(page):
    html = page.locator('html')
    old = html.get_attribute('dir')
    html.evaluate("el => el.setAttribute('dir', 'rtl')")
    try:
        check(html.evaluate("el => getComputedStyle(el).direction") == 'rtl', 'RTL did not take effect')
        yield
    finally:
        html.evaluate("(el, old) => old === null ? el.removeAttribute('dir') : el.setAttribute('dir',old)", old)


class Screens:
    def __init__(self, page, expect, profile, after, directory, fixture, engine, theme):
        self.p, self.e, self.phone, self.after = page, expect, profile == 'phone', after
        self.directory, self.frames, self.facts = directory, {}, {}
        self.fixture = fixture
        self.engine, self.theme = engine, theme
        self.step = 'scene entry'

    def button(self, name, scope=None, *, exact=True, role='button'):
        control = (self.p if scope is None else scope).get_by_role(role, name=name, exact=exact)
        self.e(control).to_be_visible()
        return control

    def press(self, control):
        control.tap() if self.phone else control.click()

    def frame(self, name, cdp=None):
        path = self.directory / f'{name}.png'
        if cdp is None:
            self.p.evaluate(TWO_PAINTS)
            data = self.p.screenshot(animations='disabled', timeout=5000)
        else:
            data = base64.b64decode(cdp.send('Page.captureScreenshot', {'format': 'png'})['data'])
        check(data.startswith(b'\x89PNG\r\n\x1a\n') and data[12:16] == b'IHDR', 'Missing PNG capture')
        pixels = [int.from_bytes(data[16:20], 'big'), int.from_bytes(data[20:24], 'big')]
        path.write_bytes(data)
        self.frames[name] = dict(path=path.name, sha256=sha(data), bytes=len(data), pixels=pixels)
        viewport = self.p.viewport_size
        check(pixels == [viewport['width'], viewport['height']], 'Capture is not at the 1× viewport size')

    def glyph(self, name, locator, key):
        result = locator.evaluate(GLYPH, key if self.after else None)
        self.facts[name] = result
        if self.after:
            check(result['visible'] and result['matches'], f'{name}: expected visible {key}')
        return result

    def selected_row(self):
        return self.p.locator(f'#chat-messages [data-row-address="{ADDRESS}"]')

    def assert_reply(self):
        p, e = self.p, self.e
        quote = p.locator('.chat-quote--composer:not([data-motion="shut"])')
        e(quote).to_be_visible()
        e(p.locator('#chat-input')).to_be_focused()
        check(p.evaluate(STAGED_REPLY) == [ADDRESS], 'Reply selected a different row')
        return quote

    def clear_reply(self, quote):
        self.press(self.button('Cancel reply', quote))
        self.e(quote).to_have_count(0)
        check(not self.p.evaluate(STAGED_REPLY), 'Reply remained staged')

    def chat_reply_copy(self):
        p, e, target = self.p, self.e, self.selected_row()
        if not self.phone:
            target.hover()
        reply, copy = self.button('Reply', target), self.button('Copy message', target)
        self.glyph('reply', reply, 'arrow-reply-20-regular')
        original_copy = self.glyph('copy', copy, 'copy-20-regular')
        self.frame('chat-buttons')
        self.press(copy)
        e(target.get_by_role('button', name='Message copied', exact=True)).to_be_visible(timeout=1400)
        check(p.evaluate('window.__iconCopies') == [NEWER], 'Copy did not write the sample text once')
        e(copy).to_be_visible(timeout=3500)
        check(self.glyph('copy_restored', copy, 'copy-20-regular')['paths'] == original_copy['paths'],
              'Copy icon did not return')
        self.press(reply)
        quote = self.assert_reply()
        self.glyph('cancel_reply', self.button('Cancel reply', quote), 'dismiss-20-regular')
        self.frame('chat-reply')
        self.clear_reply(quote)

    def reply_swipe(self):  # only run for a Chromium phone context
        p, e, target = self.p, self.e, self.selected_row()
        target.scroll_into_view_if_needed()
        box = target.bounding_box()
        check(box and box['width'] >= 135, 'Reply row has no room for the sample gesture')
        x, y = round(box['x'] + box['width'] - 28), round(box['y'] + box['height'] / 2)
        cdp = p.context.new_cdp_session(p)
        down = False
        try:
            for i in range(10):
                cdp.send('Input.dispatchTouchEvent', {'type': 'touchStart' if i == 0 else 'touchMove',
                         'touchPoints': [{'x': x - i * 11, 'y': y, 'id': 1}]})
                down = True
            mark = p.locator('.chat-row-reply-mark[data-armed="true"]')
            e(mark).to_be_visible(timeout=3000)
            e(mark).to_have_attribute('aria-hidden', 'true')
            self.glyph('armed_swipe', mark, 'arrow-reply-20-regular')
            self.frame('chat-swipe-armed', cdp)
        finally:
            try:
                if down:
                    cdp.send('Input.dispatchTouchEvent', {'type': 'touchEnd', 'touchPoints': []})
            finally:
                cdp.detach()
        quote = self.assert_reply()
        self.facts['selected_row'] = ADDRESS
        self.clear_reply(quote)

    def composer_attachments(self):
        p, e = self.p, self.e
        self.step = 'composer.stage-file'
        plus = self.button('More actions')
        if self.engine == 'chromium':
            self.glyph('plus', plus, 'add-20-regular')
        self.press(plus)
        menu = p.locator('.chat-plus-menu[role="menu"]:not([data-leaving])')
        attach = self.button('Attach file', menu, role='menuitem')
        if self.engine == 'chromium':
            e(plus).to_have_attribute('aria-expanded', 'true')
            self.frame('composer-menu')
        with p.expect_file_chooser(timeout=5000) as chooser:
            self.press(attach)
        chooser.value.set_files({'name': NAME, 'mimeType': 'text/markdown', 'buffer': NOTE.encode()})
        doc = p.locator('#chat-attachment-preview .attach-badge').filter(has_text=NAME)
        e(doc).to_be_visible()
        if self.engine == 'chromium':
            self.glyph('staged_file', doc.locator(':scope > :first-child'), FILE_KEY)
            self.frame('attachment-staged')
        self.step = 'composer.remove-staged-file'
        self.press(self.button(f'Remove attachment {NAME}', doc))
        e(doc).to_have_count(0)
        self.facts['removed'] = True
        self.step = 'composer.keyboard-menu-focus'
        plus.focus()
        plus.press('Enter')
        e(attach).to_be_focused()
        p.keyboard.press('Escape')
        e(menu).to_be_hidden()
        e(plus).to_be_focused()
        e(plus).to_have_attribute('aria-expanded', 'false')
        self.facts['keyboard_returned_to_plus'] = True
        self.step = 'composer.saved-and-unavailable-buttons'
        items = p.locator(f'#chat-messages [data-row-address="{ROWS[2]["row_address"]}"]')
        available = items.locator('.chat-file-item:not(.is-unavailable) > button.chat-file-card')
        unavailable = items.locator('.chat-file-item.is-unavailable > button.chat-file-card')
        e(available).to_be_visible()
        e(available).to_be_enabled()
        e(unavailable).to_be_visible()
        e(unavailable).to_be_disabled()
        e(available.locator('.chat-file-more.is-read')).to_have_text('Read')
        e(unavailable.locator('.chat-file-more')).to_have_count(0)
        self.glyph('saved_file', available.locator('.chat-file-glyph'), FILE_KEY)
        self.glyph('unavailable_file', unavailable.locator('.chat-file-glyph'), FILE_KEY)
        self.step = 'composer.delivered-cards-in-viewport'
        items.scroll_into_view_if_needed()
        e(available).to_be_in_viewport()
        e(unavailable).to_be_in_viewport()
        self.frame('attachments-delivered')
        self.step = 'composer.open-read-close-document'
        self.press(available)
        reader = p.locator('dialog:has(.document-reader-body)')
        e(reader.locator('.document-reader-body')).to_contain_text(NOTE.strip())
        self.press(self.button('Close document', reader))
        e(reader).to_be_hidden()
        self.facts['read_and_closed'] = True

    def chat_find(self):
        p, e = self.p, self.e
        composer = p.locator('#chat-input')
        composer.fill(DRAFT)
        if self.phone:
            self.press(self.button('More actions'))
            self.press(self.button('Search this chat', p.locator('.chat-plus-menu:not([data-leaving])'), role='menuitem'))
        else:
            p.keyboard.press('Control+f')
        find = p.locator('#page-chat .chat-find')
        field = self.button('Search this chat’s saved messages', find, role='combobox')
        field.fill('keyboard shortcut')
        e(find.locator('.chat-find-count')).to_have_text('2 found')
        nxt = self.button('Next match, older (Enter)', find)
        prev = self.button('Previous match, newer (Shift+Enter)', find)
        self.glyph('next_match', nxt, 'chevron-down-20-regular')
        self.glyph('previous_match', prev, 'chevron-up-20-regular')
        for button, n, expected in ((nxt, 1, ADDRESS), (nxt, 2, ROWS[0]['row_address']), (prev, 1, ADDRESS)):
            p.evaluate('window.__iconLandings = []')
            self.press(button)
            e(find.locator('.chat-find-count')).to_have_text(f'{n} of 2')
            p.wait_for_function('(address) => window.__iconLandings.includes(address)', arg=expected, timeout=5000)
            e(field).to_be_focused()
            if n == 2:
                e(nxt).to_be_disabled()
                self.frame('chat-search')
        p.keyboard.press('Escape')
        e(find).to_be_hidden()
        e(composer).to_be_focused()
        e(composer).to_have_value(DRAFT)

    def model_sources_rtl(self):
        p, e = self.p, self.e
        head = p.locator('#chat-model-mode .chat-model-head')
        sheet = p.locator('.ui-popup.model-sheet')
        grid = sheet.get_by_role('grid', name='Models', exact=True)
        row = grid.locator('.chat-model-sources[data-row="sources"]')
        children = grid.locator('.chat-model-source .chat-model-row-id')
        fold = row.locator('.chat-model-fold')  # Before has an SVG; After its CSS mask.
        with rtl(p):
            self.press(head)
            e(row.locator('.chat-model-row-id')).to_have_text('All sources')
            for opened, name in ((False, 'rtl-model-sources-closed'), (True, 'rtl-model-sources-open')):
                if opened:
                    self.press(row.locator('.chat-model-cell'))
                    e(children).to_have_text([label for _, label in MODEL_SOURCES])
                else:
                    e(children).to_have_count(0)
                e(row).to_have_attribute('aria-expanded', str(opened).lower())
                e(fold).to_be_visible()
                e(fold).to_have_attribute('aria-hidden', 'true')
                self.frame(name)
                data = fold.evaluate("""node => {
                    const s = getComputedStyle(node), box = node.getBoundingClientRect();
                    return {direction:s.direction, rotate:s.rotate, transform:s.transform,
                        mask:s.maskImage || s.webkitMaskImage || 'none', svg:Boolean(node.querySelector('svg')),
                        cssPx:[box.width, box.height]};
                }""")
                self.facts[name] = data
                check(data['direction'] == 'rtl', 'All sources was not right-to-left')
                if self.after:
                    check(data['mask'] != 'none' and data['rotate'] == ('90deg' if opened else '180deg'),
                          f'{name}: shared caret did not take its RTL state')
            p.keyboard.press('Escape')
            e(sheet).to_be_hidden()
            e(head).to_have_attribute('aria-expanded', 'false')

    def navigation(self, label, target):
        if self.phone:
            self.press(self.p.locator('[data-mobile-nav-toggle]:visible').first)
        nav = self.button(label, self.p.locator('#primary-sidebar'))
        self.e(nav).to_have_attribute('data-nav-page', target)
        if self.phone and target == 'files':
            self.glyph('nav_files', nav, 'folder-20-filled')
            self.frame('files-nav-drawer')
        self.press(nav)
        self.e(self.p.locator(f'#page-{target}')).to_be_visible()
        self.e(nav).to_have_attribute('aria-current', 'page')
        return nav

    def files_navigation(self):
        p, e = self.p, self.e
        nav = self.navigation('Files', 'files')
        if not self.phone:  # mobile drawer is closed after navigation
            self.glyph('nav_files', nav, 'folder-20-filled')
        listing = p.locator('#files-list')
        doc = self.button(re.compile(r'^notes\.md(?:\s|$)'), listing)
        folder = self.button('references', listing)
        e(doc).to_have_attribute('data-path', NAME)
        e(folder).to_have_attribute('data-path', 'references')
        e(doc.locator('button,[role="button"]')).to_have_count(0)
        self.glyph('file', doc.locator('.files-entry-icon'), FILE_KEY)
        self.glyph('folder', folder.locator('.files-entry-icon'), 'folder-20-filled')
        caret = folder.locator('.files-entry-chevron')
        self.glyph('folder_caret', caret, 'chevron-right-20-regular')
        self.frame('files-list')
        if self.phone:
            with rtl(p):
                data = self.glyph('rtl_folder_caret', caret, 'chevron-right-20-regular')
                if self.after:
                    check(data['scale'].split() == ['-1', '1'], 'RTL Files caret did not flip')
                self.frame('rtl-files-enter-folder')
                self.press(folder)
        else:
            self.press(folder)
        e(listing.locator('[data-path="references/outline.txt"]')).to_be_visible()
        self.press(listing.locator('.files-entry.parent-link'))
        e(doc).to_be_visible()
        doc.focus()
        doc.press('Shift+F10')
        menu = self.button('File actions', role='menu')
        e(self.button('Download', menu, role='menuitem')).to_be_focused()
        p.keyboard.press('Escape')
        e(menu).to_be_hidden()
        e(doc).to_be_focused()
        self.press(doc)
        editor = p.locator('.files-editor')
        e(editor).to_have_value(NOTE)
        if self.phone:
            editor.fill(DRAFT)
            back = self.button('Back to Files')
            e(back).to_have_attribute('data-page-layer', 'files-file')
            self.glyph('files_back', back, 'chevron-left-20-regular')
            self.frame('files-editor')
            with rtl(p):
                data = self.glyph('rtl_files_back', back, 'chevron-left-20-regular')
                if self.after:
                    check(data['scale'].split() == ['-1', '1'], 'RTL Files Back did not flip')
                self.frame('rtl-files-back')
                self.press(back)
            e(doc).to_be_focused()
            self.press(doc)
            e(editor).to_have_value(DRAFT)
            editor.fill(NOTE)
            self.press(back)
            e(doc).to_be_focused()
        else:
            self.frame('files-editor')

    def settings_disclosure(self):
        p, e = self.p, self.e
        # Open via the same Settings level opener used by the shell. The summary/control is real.
        if not p.locator('#page-settings').is_visible():
            self.navigation('Settings', 'settings')
        p.wait_for_function('Boolean(window.__ouroSettings)', timeout=5000)
        check(p.evaluate("window.__ouroSettings.open('permissions', {map:true})") is not False,
              'Settings could not open its Permissions level')
        level = p.locator('#page-settings [data-settings-page="permissions"]')
        details = level.locator('[data-setting-row="OUROBOROS_SAFETY_MODE"] details.ui-disclosure')
        summary = details.locator('summary')
        description = details.locator('p').first
        e(summary).to_have_text('More')
        e(description).to_be_hidden()
        summary.focus()
        e(summary).to_be_focused()
        for opened in (False, True):
            if opened:
                summary.press('Enter')
                e(details).to_have_attribute('open', '')
                e(description).to_be_visible()
                e(summary).to_be_focused()
            data = summary.evaluate("""node => {
                const s = getComputedStyle(node, '::before');
                return {mask: s.maskImage || s.webkitMaskImage || 'none', content: s.content,
                    width: s.width, height: s.height, rotate: s.rotate, transform: s.transform,
                    adjustment: s.forcedColorAdjust, color: s.backgroundColor,
                    visibility: s.visibility, forced: matchMedia('(forced-colors: active)').matches};
            }""")
            name = 'settings-open' if opened else 'settings-closed'
            self.facts[name] = data
            if self.after:
                check(data['mask'] != 'none' and data['content'] not in ('none', 'normal')
                      and data['visibility'] == 'visible' and float(data['width'].removesuffix('px')) > 0
                      and (data['rotate'] == '90deg' if opened else data['rotate'] in ('none', '0deg'))
                      and (not data['forced'] or data['adjustment'] == 'none'), f'{name}: caret state differs')
            self.frame(('forced-' if data['forced'] else '') + name)
        summary.press('Enter')
        e(description).to_be_hidden()
        e(summary).to_be_focused()

    def settings_disclosure_forced_colors(self):  # Chromium desktop light in both revisions
        self.p.emulate_media(forced_colors='active')
        try:
            check(self.p.evaluate("matchMedia('(forced-colors: active)').matches"), 'Forced colors not active')
            self.settings_disclosure()
        finally:
            self.p.emulate_media(forced_colors='none')

    def settings_select(self, *, forced=False):
        p, e = self.p, self.e
        level = p.locator('#page-settings [data-settings-page="appearance"]')
        if not level.is_visible():
            if not p.locator('#page-settings').is_visible():
                self.navigation('Settings', 'settings')
            p.wait_for_function('Boolean(window.__ouroSettings)', timeout=5000)
            check(p.evaluate("window.__ouroSettings.open('appearance', {map:true})") is not False,
                  'Settings could not open its Appearance level')
        field = level.locator('select#ui-language-select.ui-control')
        e(field).to_be_visible()
        e(field).to_be_enabled()
        e(field).to_have_accessible_name('Language')
        e(field).to_have_value('en')
        field.scroll_into_view_if_needed()
        name = 'forced-settings-select' if forced else 'settings-select'
        self.frame(name)
        data = field.evaluate(r"""async (node, compare) => {
            const s = getComputedStyle(node), image = s.backgroundImage;
            let usesFluent = null;
            if (compare && image.startsWith('url(')) {
                const {FLUENT} = await import('/static/modules/fluent_glyphs.js');
                const path = FLUENT['chevron-down-20-regular'].match(/ d="([^"]+)"/)?.[1];
                usesFluent = Boolean(path && decodeURIComponent(image).includes(`d='${path}'`));
            }
            return {appearance:s.appearance || s.webkitAppearance, image, usesFluent,
                position:s.backgroundPosition, paddingInlineEnd:s.paddingInlineEnd,
                theme:document.documentElement.dataset.theme, dpr:devicePixelRatio, scale:visualViewport?.scale,
                forced:matchMedia('(forced-colors: active)').matches};
        }""", self.after and not forced)
        self.facts[name] = data
        check(data['forced'] == forced and data['dpr'] == data['scale'] == 1, f'{name}: wrong media or scale')
        if self.after:
            check((data['appearance'] == 'auto' and data['image'] == 'none') if forced
                  else (data['appearance'] == 'none' and data['usesFluent']), f'{name}: wrong arrow carrier')

    def settings_select_forced_colors(self):
        self.p.emulate_media(forced_colors='active')
        try:
            if not self.p.evaluate("matchMedia('(forced-colors: active)').matches"):
                return 'This engine did not activate forced colors under Playwright emulation'
            self.settings_select(forced=True)
        finally:
            self.p.emulate_media(forced_colors='none')

    def storage_disclosure(self):  # one WebKit phone dark before/after pair
        p, e = self.p, self.e
        # Recreate the previous entry level without replaying the two select checks.
        self.step = 'storage.appearance-entry'
        self.navigation('Settings', 'settings')
        p.wait_for_function('Boolean(window.__ouroSettings)', timeout=5000)
        check(p.evaluate("window.__ouroSettings.open('appearance', {map:true})") is not False,
              'Appearance did not open')
        settings = p.locator('#page-settings')
        e(settings.locator('[data-settings-page="appearance"]')).to_be_visible()
        toggle = p.locator('[data-mobile-nav-toggle]:visible')
        self.facts['entry'] = dict(drawer_controls=toggle.count(),
                                   back_controls=settings.locator('[data-shell-back]:visible').count())
        if not self.facts['entry']['drawer_controls']:
            self.step = 'storage.back-from-appearance'
            self.press(self.button('Back to Settings', settings))
        self.step = 'storage.drawer-dashboard'
        dashboard = p.locator('#page-dashboard')
        self.navigation('Dashboard', 'dashboard')
        self.step = 'storage.select-tab'
        tab = dashboard.locator('#dashboard-tab-storage')
        e(tab).to_be_visible()
        self.press(tab)
        self.step = 'storage.snapshot-and-summary-labels'
        places = dashboard.locator('#page-storage [data-storage-places]')
        deleted = places.locator('[data-storage-deleted]')
        top = deleted.locator('details[data-key="deleted-projects"]')
        folder = places.locator('[data-storage-place="project_folders"] > details.storage-folder-fold')
        group_summary, folder_summary = [fold.locator(':scope > summary') for fold in (top, folder)]
        group_name = group_summary.locator('.storage-deleted-label')
        folder_name = folder_summary.locator('.storage-place-label')
        e(group_name).to_have_text('Folders of deleted projects')
        e(folder_name).to_have_text('Project folders')
        bodies = (top.locator('.storage-deleted-open'), folder.locator('.storage-folder-open'))
        sample = """node => {
            const describe = s => ({content:s.content, rotate:s.rotate, transform:s.transform,
                width:parseFloat(s.width) || 0, height:parseFloat(s.height) || 0, visibility:s.visibility,
                paint:s.backgroundColor, opacity:Number(s.opacity),
                mask:[s.maskImage, s.webkitMaskImage].find(v => v && v !== 'none') || 'none',
                border:parseFloat(s.borderRightWidth) > 0 && parseFloat(s.borderBottomWidth) > 0});
            const icon = node.querySelector(':scope > .ui-caret');
            return {direction:getComputedStyle(node).direction,
                explicit:icon ? describe(getComputedStyle(icon)) : null,
                before:describe(getComputedStyle(node,'::before')), after:describe(getComputedStyle(node,'::after'))};
        }"""

        def state(opened):
            for fold, body in zip((top, folder), bodies):
                e(fold).to_have_js_property('open', opened)
                if opened:
                    e(body).to_be_visible()
                else:
                    e(body).to_be_hidden()

        def observe(name, opened, direction, *, frame=False):
            group, place = [node.evaluate(sample) for node in (group_summary, folder_summary)]
            self.facts[name] = dict(deleted=group, folder=place)
            if frame:
                group_summary.scroll_into_view_if_needed()
                self.frame(name)
                for label in (group_name, folder_name):
                    e(label).to_be_in_viewport(ratio=0.95)
            check(group['direction'] == place['direction'] == direction, f'{name}: unexpected reading direction')
            if self.after:
                explicit = group_summary.locator(':scope > .ui-caret')
                e(explicit).to_have_attribute('aria-hidden', 'true')
                if frame:
                    e(explicit).to_be_in_viewport(ratio=0.95)
                a, b = group['explicit'], place['before']
                check('ui-disclosure' in folder.get_attribute('class').split()
                      and a and a['mask'] == b['mask'] != 'none' and b['content'] not in ('none', 'normal')
                      and place['explicit'] is None and group['before']['mask'] == 'none'
                      and not any(row['after']['border'] for row in (group, place)), f'{name}: wrong caret carriers')
                angles = ('90deg',) if opened else ('180deg',) if direction == 'rtl' else ('none', '0deg')
                check(all(x['rotate'] in angles and x['visibility'] == 'visible' and x['width'] > 0 and x['height'] > 0
                          and x['opacity'] > 0 and x['paint'] not in ('transparent', 'rgba(0, 0, 0, 0)')
                          for x in (a, b)), f'{name}: caret hidden or pointing the wrong way')

        self.step = 'storage.closed-state'
        state(False)
        observe('storage-closed', False, 'ltr', frame=True)
        with rtl(p):
            observe('storage-rtl-closed', False, 'rtl')
        self.step = 'storage.open-both-disclosures'
        self.press(group_summary)
        folder_summary.press('Enter')
        e(folder_summary).to_be_focused()
        state(True)
        e(deleted.get_by_text('Sample archive', exact=True)).to_be_visible()
        e(folder.locator('.storage-place-why')).to_have_text('Your project files. Not deleted here.')
        observe('storage-open', True, 'ltr', frame=True)
        with rtl(p):
            observe('storage-rtl-open', True, 'rtl')
        folder_summary.press('Enter')
        group_summary.press('Enter')
        e(group_summary).to_be_focused()
        state(False)

        # Reopen the panel to read another fixture snapshot; never press a Storage action.
        self.step = 'storage.empty-snapshot'
        self.fixture.responses['/api/storage'] = storage_snapshot(deleted=False)
        self.press(self.button('Back to Dashboard', dashboard))
        self.press(tab)
        empty = deleted.locator('.storage-deleted-static')
        e(empty.locator('.storage-deleted-label')).to_have_text('Folders of deleted projects')
        e(empty.locator('.storage-place-size')).to_have_text('None')
        e(deleted.locator('details, summary, .ui-caret, button, [role="button"], a[href], [tabindex]')).to_have_count(0)
        empty.scroll_into_view_if_needed()
        self.frame('storage-empty')
        check(all(stamp in self.fixture.storage_reads for stamp in STORAGE_COUNTS), 'Missing Storage snapshot read')

    def report_example_disclosure(self):  # last scene, Chromium desktop light/dark only
        p, e = self.p, self.e
        theme = self.theme
        self.step = 'report.one-document'
        response = p.goto(ORIGIN + '/static/context-report.html', wait_until='domcontentloaded', timeout=8000)
        check(response and response.ok, 'Standalone report did not load')
        e(p).to_have_title('Beautiful Context')
        e(p.locator('#report-result')).to_be_hidden()
        self.step = 'report.built-in-example'
        self.press(self.button('Try an example'))
        e(p.locator('#headline')).to_have_text('Example: a visit to the library')
        message = 'Can I return a book on Sunday?'
        rows = p.locator('#request .rows[data-kind="messages"] > details.row')
        e(rows).to_have_count(2)
        row = rows.filter(has_text=message)
        summary = row.locator(':scope > summary')
        part = row.locator(':scope > .part')
        text = part.locator('pre.said')
        e(summary.locator('.role')).to_have_text('User input')
        e(summary.locator('.what')).to_have_text(message)
        media = p.evaluate("""() => ({theme:matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light',
            background:getComputedStyle(document.body).backgroundColor, dpr:devicePixelRatio, scale:visualViewport?.scale})""")
        facts = self.facts['report_example'] = dict(media=media, preview=message)
        check(media['theme'] == theme and media['dpr'] == media['scale'] == 1, 'Report not in the paired 1× theme')
        e(row).to_have_js_property('open', False)
        e(part).to_have_count(0)
        self.step = 'report.keyboard-disclosure'
        for _ in range(8):
            p.keyboard.press('Tab')
            if summary.evaluate('node => node === document.activeElement'):
                break
        e(summary).to_be_focused()

        if self.after:
            # Read the pinned catalog in Python. The standalone document imports nothing.
            fluent = re.search(rb"""'chevron-right-20-regular': '<path d="([^"]+)"/>'""",
                               self.fixture.assets['modules/fluent_glyphs.js'])
            check(fluent, 'Pinned Fluent right chevron not found')
            expected_path = fluent[1].decode('ascii')
        for opened, name in ((False, 'beautiful-context-closed'), (True, 'beautiful-context-open')):
            if opened:
                p.keyboard.press('Enter')
                e(row).to_have_js_property('open', True)
                e(text).to_have_text(message)
                e(text).to_be_visible()
                facts['opened_text'] = message
            e(summary).to_be_focused()
            row.scroll_into_view_if_needed()
            e(summary).to_be_in_viewport(ratio=0.95)
            if opened:
                e(text).to_be_in_viewport(ratio=0.95)
            self.frame(name)
            icon = summary.evaluate("""node => {
                const marker = getComputedStyle(node, '::before');
                const svg = node.querySelector(':scope > svg.caret');
                const s = svg ? getComputedStyle(svg) : marker, box = svg?.getBoundingClientRect();
                return {svg: Boolean(svg), content: marker.content, ink:s.color, fill:s.fill,
                    paths: svg ? [...svg.querySelectorAll('path')].map(path => path.getAttribute('d')) : [],
                    viewBox: svg?.getAttribute('viewBox'), hidden: svg?.getAttribute('aria-hidden'),
                    focusable: svg?.getAttribute('focusable'), cssPx: box ? [box.width, box.height] : null,
                    visible:s.display !== 'none' && s.visibility === 'visible' && Number(s.opacity) > 0,
                    rotate:s.rotate, transform:s.transform};
            }""")
            self.facts[name] = icon
            check(icon['visible'], f'{name}: hidden caret style')
            if self.after:
                angle = ('90deg',) if opened else ('none', '0deg')
                check(icon['svg'] and icon['content'] in ('none', 'normal') and icon['paths'] == [expected_path]
                      and icon['viewBox'] == '0 0 20 20' and icon['hidden'] == 'true' and icon['focusable'] == 'false'
                      and all(px > 0 for px in icon['cssPx']) and icon['rotate'] in angle
                      and icon['transform'] == 'none', f'{name}: wrong decorative Fluent caret or direction')
            else:
                transform = 'matrix(0, 1, -1, 0, 0, 0)' if opened else 'none'
                check(not icon['svg'] and icon['content'] == '"›"' and icon['transform'] == transform,
                      f'{name}: original generated-text marker or direction missing')
        p.keyboard.press('Enter')
        e(row).to_have_js_property('open', False)
        e(part).to_have_count(0)
        e(summary).to_be_focused()
        facts['reclosed'] = True


def matrix():
    for engine in ENGINES:
        for version in ('before', 'after'):
            for profile, size in PROFILES.items():
                for theme in THEMES:
                    yield engine, version, profile, size, theme


def scene_plan(engine, profile, theme):
    selected = set()
    for (browser, size, scheme), scenes in SCENE_SELECTION.items():
        if engine == browser and size in ('*', profile) and scheme in ('*', theme):
            selected.update(scenes)
    plan = {}
    for name, frames in FRAMES.items():
        if name not in selected:
            continue
        if name == 'files_navigation' and profile == 'phone':
            frames += ('files-nav-drawer', 'rtl-files-enter-folder', 'rtl-files-back')
        if name == 'composer_attachments' and engine == 'chromium':
            frames = ('composer-menu', 'attachment-staged', *frames)
        plan[name] = dict(status='not_run', expected_frames=list(frames))
    return plan


def compare_case(browser, expect, engine, version, profile, size, theme, assets, dest, report, checkpoint):
    dest.mkdir()
    fixture = Fixture(assets)
    report.update(phase='setup', page_errors=0, console_errors=0)
    checkpoint()
    for standalone, names in groupby(report['scenes'], key=lambda name: name == 'report_example_disclosure'):
        report['phase'] = 'standalone-context' if standalone else 'spa-context'
        try:
            compare_scenes(browser, expect, engine, version, profile, size, theme, fixture, dest,
                           report, checkpoint, names, standalone)
        except Exception as exc:
            report.setdefault('context_failures', []).append(failure(exc, report['phase']))
        finally:
            report.update(blocked=fixture.blocked, default_empty_reads=sorted(fixture.defaults),
                          index_with_scope_meta_sha256=fixture.index_wire, served_sha256=fixture.served)
            checkpoint()
    report['phase'] = 'settled'
    complete = all(entry['status'] == 'observed' for entry in report['scenes'].values())
    report['status'] = 'observed' if complete and not (
        fixture.blocked or report.get('context_failures') or report['page_errors'] or report['console_errors']) else 'failed'


def compare_scenes(browser, expect, engine, version, profile, size, theme, fixture, dest,
                   report, checkpoint, names, standalone):
    width, height = size
    phone = profile == 'phone'
    with closing(browser.new_context(viewport={'width': width, 'height': height}, device_scale_factor=1,
                                     is_mobile=phone, has_touch=phone, color_scheme=theme,
                                     reduced_motion='reduce', locale='en-US', timezone_id='UTC',
                                     service_workers='block')) as context:
        context.set_default_timeout(4000)
        if standalone:
            context.route('**/*', fixture.report_document)
            context.route_web_socket('**/*', fixture.reject_report_socket)
        else:
            context.route('**/*', fixture.respond)
            context.route_web_socket('**/*', fixture.websocket)
            context.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)}); ({OBSERVE})();")
        page = None
        for name in names:
            entry = report['scenes'][name]
            entry['status'] = 'started'
            checkpoint()
            screen = None
            blocked_before = len(fixture.blocked)
            step = 'context.new_page'
            try:
                if page is None:
                    page = context.new_page()
                    page.on('pageerror', lambda _: report.update(page_errors=report['page_errors'] + 1))
                    page.on('console', lambda event: report.update(console_errors=report['console_errors'] + 1)
                            if event.type == 'error' else None)
                if not standalone and page.url == 'about:blank':
                    step = 'readiness.spa-navigation'
                    page.goto(ORIGIN + '/', wait_until='domcontentloaded', timeout=12000)
                    step = 'readiness.theme-and-history'
                    expect(page.locator('html')).to_have_attribute('data-theme', theme, timeout=8000)
                    target = page.locator(f'#chat-messages [data-row-address="{ADDRESS}"]')
                    expect(target).to_be_visible(timeout=8000)
                    media = page.evaluate("""() => ({dpr:devicePixelRatio, scale:visualViewport?.scale,
                        reduced:matchMedia('(prefers-reduced-motion: reduce)').matches,
                        coarse:matchMedia('(pointer: coarse)').matches})""")
                    report['media'] = media
                    check(media['reduced'] and media['dpr'] == 1 and media['scale'] == 1, 'Not the 1× reduced-motion profile')
                    check(media['coarse'] == phone, 'Input profile did not take effect')
                screen = Screens(page, expect, profile, version == 'after', dest, fixture, engine, theme)
                why = getattr(screen, name)()
                if why:
                    entry.update(status='not_sampled', reason=why)
                else:
                    if standalone:
                        screen.facts['document_requests'] = fixture.report_documents
                        check(fixture.report_documents == 1 and 'context-report.html' in fixture.served
                              and len(fixture.blocked) == blocked_before, 'Unexpected standalone request count')
                    check(set(screen.frames) == set(entry['expected_frames']), 'Incomplete scene captures')
                    entry['status'] = 'observed'
            except Exception as exc:
                # Keep named failure and any completed frames; do not publish raw console/API data or paths.
                entry.update(status='failed', **failure(exc, screen.step if screen else step))
                if page is not None:
                    page.close()
                    page = None
            finally:
                if screen:
                    if name == 'storage_disclosure':
                        screen.facts['storage_reads'] = list(fixture.storage_reads)
                    entry.update(frames=screen.frames, facts=screen.facts)
                checkpoint()


def dump(path, payload):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    pending.replace(path)


def case_plan():
    return {'/'.join((engine, version, profile, theme)):
            {'status': 'not_run', 'scenes': scene_plan(engine, profile, theme)}
            for engine, version, profile, _, theme in matrix()}


def initialize(out, head, product):
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(kind='ICON GAPS 3372', status='not_run', manual_visual_review_required=True,
                    base_commit=BASE, base_tree=BASE_TREE, product_commit=product, product_tree=PRODUCT_TREE,
                    previous_qa=PREVIOUS_QA, previous_run='46802932439/1', qa_commit=head,
                    qa_tree=git('rev-parse', f'{head}^{{tree}}').decode().strip(),
                    run_id=os.environ['GITHUB_RUN_ID'], attempt=os.environ['GITHUB_RUN_ATTEMPT'],
                    script_sha256=sha(Path(__file__).read_bytes()), engines={})
    manifest['engines'] = {engine: {'status': 'not_run'} for engine in ENGINES}
    manifest['cases'] = case_plan()
    dump(out / 'index.json', manifest)


def capture(out, head, product):
    path = out / 'index.json'
    manifest = json.loads(path.read_bytes())
    check(manifest['status'] == 'not_run' and manifest['qa_commit'] == head
          and manifest['product_commit'] == product and manifest['script_sha256'] == sha(Path(__file__).read_bytes()),
          'Output does not match this fresh plan')
    index = manifest['cases']
    check(index == case_plan(), 'Prepared cases differ from the diagnostic selection')
    manifest['status'] = 'started'
    dump(path, manifest)
    try:
        # Local import keeps provenance-only preflight stdlib-only.
        from playwright.sync_api import expect, sync_playwright
        trees = source_assets(product)
        with sync_playwright() as pw:
            expect.set_options(timeout=4000)
            for engine in ENGINES:
                options = {'chromium_sandbox': True} if engine == 'chromium' else {}
                try:
                    browser = getattr(pw, engine).launch(headless=True, timeout=20000, **options)
                except Exception as exc:
                    manifest['engines'][engine] = launch_failure(exc, engine)
                    dump(path, manifest)
                    continue
                try:
                    manifest['engines'][engine] = dict(status='launched', actual=browser.browser_type.name,
                                                        version=browser.version, **options)
                    dump(path, manifest)
                    check(browser.browser_type.name == engine, 'Unexpected launched browser engine')
                    for eng, version, profile, size, theme in matrix():
                        if eng != engine:
                            continue
                        key = '/'.join((eng, version, profile, theme))
                        dest = out / key
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        case = dict(status='started', engine=browser.browser_type.name, version=version, profile=profile,
                                    viewport_css_px=list(size), theme=theme, scenes=scene_plan(engine, profile, theme))

                        def checkpoint():
                            dump(dest / 'facts.json', case)
                            index[key] = dict(status=case['status'], facts=f'{key}/facts.json',
                                              facts_sha256=sha((dest / 'facts.json').read_bytes()),
                                              scenes={name: {k: v for k, v in value.items() if k != 'facts'}
                                                      for name, value in case['scenes'].items()})
                            dump(path, manifest)

                        try:
                            compare_case(browser, expect, engine, version, profile, size, theme,
                                         trees[version], dest, case, checkpoint)
                        except Exception as exc:
                            case.update(status='failed', **failure(exc, 'case.' + case.get('phase', 'setup')))
                        dest.mkdir(exist_ok=True)
                        checkpoint()
                finally:
                    browser.close()
        guard()  # recheck the checkout and overlay source identity after the sole capture attempt
    except Exception as exc:
        manifest['capture_error'] = failure(exc, 'capture')
    finally:
        usable = 'capture_error' not in manifest and all(case['status'] == 'observed' for case in index.values())
        manifest['status'] = 'measurements_ready_for_visual_review' if usable else 'failed_or_incomplete'
        dump(path, manifest)
        print(manifest['status'], '— inspect index.json and matching captures')
    return 0 if usable else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', type=Path)
    mode.add_argument('--out', type=Path)
    args = parser.parse_args()
    head, product = guard()
    out = (args.prepare or args.out).resolve()
    check(not out.is_relative_to(Path.cwd().resolve()), 'Use a fresh path outside the checkout')
    if args.prepare:
        initialize(out, head, product)
        return 0
    return capture(out, head, product)


if __name__ == '__main__':
    raise SystemExit(main())
