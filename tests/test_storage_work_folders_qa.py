"""Open Archives and Task work folders on the same Storage page, using one synthetic summary.

The dark frame records what the normal interactions leave visible. The light frame
shows the two open rows after scrolling; a GET is the only allowed Storage action.
"""
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect
import pytest

from tests.test_storage_archives_states_browser import (
    AT, COUNT, FREE, SEEN, STORAGE_API, VOLUME, _browser, _open, _server)

direct_server_with_data = _server
pytestmark = pytest.mark.ui_browser

# One plausible count: the archives the packer rotates, and the task work
# folders the app's own cleanup removes.  The archives hold more bytes, so the
# Folders card lists them first and the two rows land in its two columns.
PLACES = [
    dict(id='archives', group='work', bytes=12_000_000_000, files=41),
    dict(id='work_folders', group='temporary', bytes=8_000_000_000, files=12),
]
COUNT_BOTH = dict(COUNT, bytes=20_000_000_000, files=53, places=PLACES)
PACKING = dict(id='evidence_packing', state='done', at=AT, waiting=2, observed_at=SEEN)
COMPRESSION = dict(id='record_compression', state='done', at=AT, compressed=1204,
                   saved_bytes=2_100_000_000)
SETTLEMENT = dict(id='drive_settlement', state='done', at=AT, released=2, held=1,
                  held_since=AT,
                  holds=[{'class': 'task_live', 'count': 1, 'since': AT}])

# Target both observed lines together. At either scroll limit the corresponding
# fade goes away; checking viewport intersection alone would miss the painted edge.
CLEAR_LINES = """(scroll) => {
    const box = document.querySelector('#page-storage');
    const lines = Array.from(box.querySelectorAll('.storage-place-remover'), e => e.getBoundingClientRect());
    if (lines.length !== 2) return false;
    const top = Math.min(...lines.map(r => r.top)), bottom = Math.max(...lines.map(r => r.bottom));
    const bounds = box.getBoundingClientRect();
    if (scroll) box.scrollBy({top: (top + bottom - bounds.top - bounds.bottom) / 2, behavior: 'instant'});
    const style = getComputedStyle(box);
    const edge = parseFloat(style.getPropertyValue('--scroll-fade-edge')) || parseFloat(style.getPropertyValue('--edge-length')) || 0;
    return top >= Math.max(0, bounds.top) + (box.hasAttribute('data-scroll-above') ? edge : 0)
        && bottom <= Math.min(innerHeight, bounds.bottom) - (box.hasAttribute('data-scroll-below') ? edge : 0);
}"""


@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_work_folders_keyboard(direct_server_with_data, request, engine):
    server = direct_server_with_data
    reads, unexpected = [], []

    def storage(route):
        if (route.request.method, urlsplit(route.request.url).path) != ('GET', '/api/storage'):
            unexpected.append(route.request.method)
            return route.abort()
        reads.append(True)
        route.fulfill(json=dict(count=COUNT_BOTH, counting=None, error=None,
                                volume=VOLUME, retention_days=7, free=FREE,
                                removers={'archives': [PACKING, COMPRESSION],
                                          'work_folders': [SETTLEMENT]}))

    with _browser(server, request, engine) as (page, evidence, errors):
        # the page under test is this tree's own Storage code
        for module in ('storage.js', 'storage_removers.js', 'storage_free.js'):
            expected = Path(__file__).resolve().parents[1] / 'web' / 'modules' / module
            served = page.request.get(server['url'] + '/static/modules/' + module)
            assert served.ok and served.body() == expected.read_bytes()
        page.route(STORAGE_API, storage)
        page.set_viewport_size({'width': 1050, 'height': 679})
        _open(page, server['url'])
        page.locator('[data-nav-page="dashboard"]').click()
        page.locator('[data-dashboard-tab="storage"]').click()
        expect(page.locator('#page-storage')).to_be_visible()

        archives = page.locator('#page-storage [data-storage-place="archives"]')
        work = page.locator('#page-storage [data-storage-place="work_folders"]')
        expect(page.locator('#page-storage [data-storage-place]')).to_have_count(2)
        expect(archives.locator('summary').first).to_contain_text('Archives')
        expect(work.locator('summary').first).to_contain_text('Task work folders')

        # the mouse opens one row
        archives.locator('summary').first.click()
        expect(archives.locator('.storage-place-remover')).to_be_visible()
        expect(archives.locator('.storage-place-remover')).to_contain_text('Evidence packing: pass finished')
        expect(archives.locator('.storage-place-remover')).to_contain_text('Compression')

        # the keyboard opens its neighbour
        summary = work.locator('summary').first
        summary.focus()
        page.keyboard.press('Enter')
        expect(work.locator('.storage-place-remover')).to_be_visible()
        for phrase in ('Work folder settlement: last change', '2 released', 'holding 1 since',
                       '1 the task has a live owner'):
            expect(work.locator('.storage-place-remover')).to_contain_text(phrase)

        # both stay open and both rows are still there
        expect(archives.locator('details').first).to_have_attribute('open', '')
        expect(work.locator('details').first).to_have_attribute('open', '')
        # the first frame: the state the owner's own clicks left, nothing scrolled away
        page.evaluate("document.documentElement.setAttribute('data-theme', 'dark')")
        expect(page.locator('html')).to_have_attribute('data-theme', 'dark')
        page.screenshot(path=str(evidence / 'storage-work-folders.png'))

        page.evaluate("document.documentElement.setAttribute('data-theme', 'light')")
        expect(page.locator('html')).to_have_attribute('data-theme', 'light')
        page.evaluate(CLEAR_LINES, True)
        page.wait_for_function(CLEAR_LINES, arg=False, timeout=5_000)
        page.screenshot(path=str(evidence / 'storage-work-folders-light.png'))

        # the keyboard closes the row it opened
        expect(summary).to_be_focused()
        page.keyboard.press('Enter')
        expect(summary).to_be_visible()
        assert not work.locator('details').first.evaluate('d => d.open')
        expect(work.locator('.storage-place-remover')).to_be_hidden()
        assert reads and not unexpected and not errors
