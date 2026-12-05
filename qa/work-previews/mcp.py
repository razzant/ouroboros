"""Synthetic browser check for the MCP list and editor."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path


def bind(expected):
    assert subprocess.check_output(['git', 'write-tree'], text=True).strip() == expected
    subprocess.run(['git', 'diff', '--quiet', '--'], check=True)
    assert not subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard'])


def main():
    output, expected, engine = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    assert engine in ('chromium', 'webkit')
    assert not os.environ.get('OUROBOROS_UI_BROWSER_EXECUTABLE'), 'use only the fixture browser'
    os.environ.update(OUROBOROS_RUN_UI_SMOKE='1', OUROBOROS_UI_BROWSER_ENGINE=engine)
    bind(expected)
    output.mkdir(exist_ok=False, parents=True)
    sys.path.insert(0, str(Path.cwd()))
    from playwright.sync_api import expect
    from tests import test_settings_tools_models_browser as mcp

    from ouroboros.gateway.secret_rows import mask_mcp_servers, rehydrate_mcp_servers
    from ouroboros.mcp_client import setting_flag
    saved = deepcopy(mcp.SERVERS)
    # Input to the Python loader, before JSON.parse loses the difference between 1 and 1.0.
    for row, flag in zip(saved, json.loads('[1, 1.0, 1.0]')):
        row['enabled'] = flag
        for key in ('headers', 'auth_token', 'auth_configured'):
            row.pop(key, None)
    saved[1]['schemas_at_start'] = 'no'
    servers = mask_mcp_servers(saved)
    effective = lambda rows: [setting_flag(row['enabled']) for row in rows]
    assert effective(saved) == [True, False, False] == effective(servers)

    # Use the real translation overlay with an intentionally small local dictionary.
    source = 'Main Low/Max estimate (tokens): map {map}; schemas {schemas} '
    target = 'Оценка Main Low/Max (токены): карта {map}; схемы {schemas} '
    ru = {'language': 'ru', 'english': False, 'revision': 71, 'entries': {
        source + 'on demand.': {'text': target + 'по запросу.'},
        source + 'at start.': {'text': target + 'с начала.'},
        source + 'at start, others on demand.': {'text': target + 'с начала, остальные по запросу.'},
    }}
    en = {'language': '', 'english': True, 'revision': 72, 'entries': {}}

    def language(page, payload):
        page.evaluate('async payload => { const i18n = await import("/static/modules/i18n.js"); '
                      'i18n.setMissTransport(() => Promise.resolve(null)); i18n.applyPayload(payload); }', payload)

    fixture = mcp.subscription_ui.__wrapped__()
    try:
        ui = next(fixture)
        page, server = mcp._page(ui, 390, 812, 'light', MCP_SERVERS=servers)
        mcp.open_settings(page, 'tools')
        level = mcp._settled(page, 'tools')
        label = level.locator('[data-mcp-global]')
        expect(label).to_contain_text('Main Low/Max estimate (tokens): map ≈730; schemas ≈0 at start')
        toggle = level.locator('[data-entry-id=github] [data-entry-switch]')
        expect(toggle).not_to_be_checked()
        level.screenshot(path=str(output / 'settings-mcp-list-390.png'), animations='disabled')
        language(page, ru)
        expect(label).to_contain_text('Оценка Main Low/Max (токены): карта ≈730; схемы ≈0 с начала')
        expect(toggle).not_to_be_checked()
        language(page, en)
        editor = mcp.open_entry(page, 'github')
        expect(editor.locator('[data-mcp-weight]')).to_contain_text('schemas ≈14.8k on demand.')
        editor.locator('details[data-mcp-more] > summary').click()
        pin = editor.locator('[data-mcp-field=schemas_at_start]')
        expect(pin).not_to_be_checked()
        pin.check()
        expect(editor.locator('[data-mcp-weight]')).to_contain_text('schemas ≈14.8k at start.')
        language(page, ru)
        expect(editor.locator('[data-mcp-weight]')).to_contain_text('схемы ≈14.8k с начала.')
        expect(pin).to_be_checked()
        language(page, en)
        expect(editor.locator('[data-mcp-weight]')).to_contain_text('schemas ≈14.8k at start.')
        expect(pin).to_be_checked()
        assert mcp.press_editor_save(page) == 'Saved'
        [payload] = server.writes()
        assert set(payload) == {'MCP_SERVERS'}
        values = payload['MCP_SERVERS']
        posted = rehydrate_mcp_servers(values, saved)
        assert effective(posted) == [True, False, False] and posted[1]['schemas_at_start'] is True
        assert values[0] == servers[0] and values[2] == servers[2]
        assert not setting_flag(posted[2]['enabled']), 'an unrelated pin save must not enable a different server'

        weight = editor.locator('[data-mcp-weight]')
        weight.screenshot(path=str(output / 'settings-mcp-editor-390.png'), animations='disabled')
        control = editor.locator('[data-entry-switch]')
        expect(control).not_to_be_checked()
        # A saved server's own switch submits at once; no second Save is needed.
        for index, enabled in enumerate((True, False), start=2):
            with page.expect_response(lambda response: response.url.endswith('/api/settings')
                                      and response.request.method == 'POST') as response:
                editor.locator('.ui-switch').filter(has=page.locator('[data-entry-switch]')).click()
            assert response.value.ok
            expect(control).to_be_enabled()
            assert control.is_checked() == enabled
            writes = server.writes()
            assert len(writes) == index
            posted = rehydrate_mcp_servers(writes[-1]['MCP_SERVERS'], posted)
            assert effective(posted) == [True, enabled, False] and posted[1]['schemas_at_start'] is True
        assert not [url for url in ui['reads'] if '/api/mcp/refresh' in url or '/api/mcp/test' in url]
        page.close()
        assert next(fixture, None) is None
    finally:
        fixture.close()

    bind(expected)
    report = {'engine': engine, 'viewport': '390x812', 'tree': expected,
              'surface': 'mounted Settings with fake MCP status and isolated fixture saves',
              'checked': ['map label', 'editor schema timing before/after', 'language change on list and open editor preserves unsaved pin', 'pin-only save preserves this and a neighboring float Off; integer On survives', 'explicit enable and disable still work'],
              'screenshots': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob('*.png'))}}
    (output / 'mcp-editor-evidence.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('4054_MCP_EDITOR_OK', json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
