"""The Logs library, real local gateway and retained requests in a disposable install."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests._context_reports import _dispatch, _payload

pytest_plugins = ('tests.test_ui_smoke_playwright',)


def _seed(root):
    from ouroboros import usage_accounting

    story = ('# The winter observatory\n\n'
             'At midnight, the last visitor pulled the brass handle. The dome slid open and a narrow strip '
             'of sky appeared above the telescope.\n\n'
             '## Notes from the night shift\n\n'
             'Keep the **red lamp** by the door. Give your eyes time to adjust before looking for the comet.\n\n'
             '```python\nfor star in catalogue:\n    print(star.name, star.magnitude)\n```\n\n'
             'Sort by `magnitude` to find the brightest star.\n\n'
             '| Star | Magnitude |\n| --- | --- |\n| Vega | 0.03 |\n\n'
             '![Night sky](https://example.invalid/library-image.png)\n\n')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('OUROBOROS_DATA_DIR', str(root))
        patch.setenv('OUROBOROS_SETTINGS_PATH', str(root / 'settings.json'))
        patch.setattr(usage_accounting, 'estimate_cost_optional', lambda *args, **kwargs: 0.01)
        for task, category in [('observatory', 'consciousness'), ('catalogue', 'task'), ('evening', 'task')]:
            payload = _payload()
            text = story if task != 'observatory' else story + ('A quiet hour of observation. ' * 42000) + '\n\nЗвездочёт'
            payload['messages'][0]['content'][0]['text'] = text
            _dispatch(root, task, payload=payload, category=category)
    notes = root / 'memory' / 'knowledge' / 'people'
    notes.mkdir(parents=True, exist_ok=True)
    (notes / 'observer.md').write_text('---\ntype: person\ntitle: Mira\nsummary: Night observer\n...\n\n' + story + '\n---\nEnd',
                                      encoding='utf-8')


def _visit(page):
    if page.viewport_size['width'] < 720:
        page.locator('.page.active [data-mobile-nav-toggle]:visible').first.click()
    page.locator('[data-nav-page="dashboard"]').click()
    page.locator('[data-dashboard-tab="logs"]').click()
    page.locator('[data-open-library]').click()
    page.locator('.library-sheet[open]').wait_for()


def _journey(page, url, *, long_read):
    calls, images, errors = [], [], []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda r: calls.append(r.post_data_json) if r.url.endswith('/api/library') else
            images.append(r.url) if 'library-image' in r.url else None)
    page.goto(url, wait_until='domcontentloaded')
    page.locator('#chat-input').wait_for()
    _visit(page)
    page.locator('[data-library-cancel]').click()
    page.locator('.library-sheet').wait_for(state='detached')
    assert not calls
    page.locator('[data-open-library]').click()
    page.locator('[data-library-kind=memory]').click()
    assert 'incomplete or mistaken' in page.locator('.library-gate').inner_text()
    page.locator('[data-library-continue]').click()
    groups = page.locator('[data-library-group]')
    groups.locator('option[value=People]').evaluate("el => el.textContent = 'Люди'")
    groups.select_option('People')
    groups.locator('option[value=People]').evaluate("el => el.textContent = 'People'")
    page.locator('[data-library-item]').filter(has_text='Mira').first.click()
    assert any(call.get('group') == 'People' for call in calls)
    assert not page.locator('[data-library-item="constitution"]').count()
    page.locator('.library-article h1').filter(has_text='winter observatory').wait_for()
    page.locator('.library-article .md-table').wait_for()

    def check_measure():
        assert page.evaluate("""() => [...document.querySelectorAll(
            '.library-sheet,.library-panel,.library-tools,.library-head,.library-bar,.library-scroll,.library-list'
        )].every(el => el.scrollWidth <= el.clientWidth + 1)""")
        width = page.locator('.library-article').bounding_box()['width']
        assert (840 <= width <= 910) if long_read else (page.viewport_size['width'] - 55 <= width <= page.viewport_size['width'])
        assert abs(page.locator('.library-bar').bounding_box()['width'] - width) < 12

    check_measure()
    assert 'type: person' not in page.locator('.library-article').inner_text()
    assert 'Night observer' not in page.locator('.library-meta').inner_text()
    page.locator('[data-library-view=source]').click()
    assert 'type: person' in page.locator('.library-article').inner_text()
    page.locator('[data-library-view=formatted]').click()
    assert page.locator('.library-article').evaluate("el => !!el.closest('[data-i18n-authored]')")
    size = page.locator('[data-library-size]')

    def font():
        return page.locator('.library-article').evaluate('el => getComputedStyle(el).fontSize')

    def check_rich_text(expected):
        for selector in ('.md-code-block code', '.inline-code', '.md-table'):
            assert page.locator('.library-article ' + selector).first.evaluate('el => getComputedStyle(el).fontSize') == expected

    size.select_option('20')
    assert font() == '20px'
    check_rich_text('20px')
    page.locator('[data-library-expand]').click()
    page.locator('dialog.library-full[open] .library-article').wait_for()
    check_measure()
    box = page.locator('dialog.library-full').bounding_box()
    assert abs(box['height'] - page.viewport_size['height']) < 2 and abs(box['width'] - page.viewport_size['width']) < 2
    assert font() == '20px'
    size.select_option('24')
    assert font() == '24px'
    check_rich_text('24px')
    page.keyboard.press('Escape')
    page.locator('dialog.library-full[open]').wait_for(state='hidden')
    if page.viewport_size['width'] < 720:
        page.keyboard.press('Escape')
        page.locator('[data-library-search]').wait_for()
        original = page.viewport_size
        page.set_viewport_size({'width': 960, 'height': 720})
        page.locator('[data-library-expand]').click()
        page.set_viewport_size(original)
        page.locator('dialog.library-full[open] [data-library-expand]').click()
        page.locator('[data-library-back]').click()
        page.locator('[data-library-search]').wait_for()
    page.locator('[data-library-kind=context]').click()
    assert not page.locator('.library-article').count()
    assert 'Mira' not in page.locator('.library-sheet').inner_text()
    assert all(call['kind'] == 'memory' for call in calls)
    page.locator('[data-library-continue]').click()
    page.locator('[data-library-item]').first.wait_for()
    assert len(set(page.locator('[data-library-item]').all_inner_texts())) >= 3
    page.locator('[data-library-search]').fill('observatory' if long_read else 'catalogue')
    page.wait_for_function("document.querySelectorAll('[data-library-item]').length === 1")
    page.locator('[data-library-item]').click()
    page.locator('.library-article').filter(has_text='winter observatory').wait_for()
    check_measure()
    assert font() == '24px' and size.input_value() == '24'
    size.select_option('14')
    assert font() == '14px'
    if long_read:
        page.locator('[data-library-view=source]').click()
        assert font() == '14px'
        size.select_option('18')
        assert font() == '18px'
        check_measure()
        page.locator('[data-library-find]').click()
        page.locator('[data-library-query]').fill('Звездочёт')
        page.locator('[data-library-count]').filter(has_text='1 / 1').wait_for()
        page.wait_for_function("document.querySelector('.library-scroll').scrollTop > 10000")
        page.locator('.library-scroll').evaluate('el => el.scrollTop = 0')
        size.select_option('20')
        assert page.locator('.library-scroll').evaluate('el => el.scrollTop') == 0
        page.locator('[data-library-next]').click()
        size.select_option('18')
        page.locator('[data-library-expand]').click()
        page.wait_for_function("document.querySelector('dialog.library-full .library-scroll')?.scrollTop > 10000")
        assert page.evaluate('''() => {
            const range = CSS.highlights.get('library-match').values().next().value;
            const rect = range.getBoundingClientRect();
            return range.toString() === 'Звездочёт' && rect.top > 0 && rect.bottom < innerHeight;
        }''')
    else:
        page.set_viewport_size({'width': page.viewport_size['width'], 'height': 360})
        page.locator('[data-library-find]').click()
        page.locator('[data-library-query]').fill('brass handle')
        page.locator('[data-library-count]').filter(has_text='1 / 1').wait_for()
        assert page.evaluate("""() => {
            const rect = (CSS.highlights?.get('library-match')?.values().next().value ||
                getSelection().getRangeAt(0)).getBoundingClientRect();
            const box = document.querySelector('.library-scroll').getBoundingClientRect();
            return rect.top >= box.top && rect.bottom <= box.bottom && rect.bottom <= innerHeight;
        }""")
        page.locator('[data-library-close]').click()
        page.locator('[data-library-find]').wait_for()
    page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted:true}))")
    assert not page.locator('.library-sheet').count()
    assert page.evaluate("!CSS.highlights?.has('library-match')")
    assert not errors and not images, (errors, images)
    assert all(r['acknowledged'] is True for r in calls)
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')


@pytest.mark.ui_browser
@pytest.mark.parametrize('direct_server_with_data', [_seed], indirect=True)
def test_private_libraries(direct_server_with_data):
    pw = pytest.importorskip('playwright.sync_api')
    with pw.sync_playwright() as playwright:
        for engine, width, height in [(playwright.chromium, 1536, 794), (playwright.webkit, 390, 844),
                                      (playwright.webkit, 320, 660)]:
            args = ['--mute-audio', '--disable-audio-output'] if engine.name == 'chromium' else []
            with engine.launch(args=args) as browser:
                for theme in ('light', 'dark'):
                    page = browser.new_page(viewport={'width': width, 'height': height}, color_scheme=theme,
                                            has_touch=width < 720)
                    quiet = Path(__file__).parents[1] / 'skills/ui_design/references/browser_quiet.js'
                    page.add_init_script(quiet.read_text(encoding='utf-8') + f'("{engine.name}")')
                    _journey(page, direct_server_with_data['url'], long_read=width > 720)
                    page.close()
