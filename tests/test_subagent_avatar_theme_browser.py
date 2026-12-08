"""The same mounted subagent marks follow the room's palette, without recolouring brand art."""
from io import BytesIO

import pytest
from PIL import Image

from tests.test_task_card_b_browser import _at, _child, _contrast, _evidence, _say, _skip_without_smoke, card_room

pytestmark = pytest.mark.ui_browser


def test_subagent_marks_follow_the_room_theme():
    playwright = _skip_without_smoke()
    drivers = ('claude', 'codex', 'agy', 'unknown')
    with playwright.sync_playwright() as pw, card_room(pw, 'webkit', 'light', 1512, 949) as room:
        page = room['page']
        room['emit']([_say('w-root', 'Compare the message colours.', _at('22:40'))] + [
            _child(f'mark-{i}', name, 'running', 'Checking the preview.', _at(f'22:4{i+1}'), executor_route=name)
            for i, name in enumerate(drivers)
        ])
        group = page.locator('.chat-subagents[data-subagent-count="4"]')
        toggle = group.locator('[data-subagents-toggle]')
        assert toggle.get_attribute('aria-expanded') == 'false'
        stack = toggle.locator('.chat-agent-circle')
        rows = group.locator('.chat-row-avatar')
        overflow = toggle.locator('.chat-agent-overflow')
        assert stack.count() == 3 and overflow.inner_text() == '+1'
        for expanded in (False, True):
            if expanded:
                toggle.click()
            for theme in ('dark', 'light'):
                page.evaluate('(theme) => ouroTheme.set(theme)', theme)
                for circles in ([stack, rows] if expanded else [stack]):
                    for circle in circles.all():
                        # Sample inside the opaque disk, above the 14px artwork and clear of overlap / status dot.
                        image = Image.open(BytesIO(circle.screenshot())).convert('RGB')
                        bg = image.getpixel((image.width//2, image.height//10))
                        assert (max(bg) < 100 if theme == 'dark' else min(bg) > 200), (theme, bg)
                        glyph = circle.locator('img, svg').first
                        if glyph.get_attribute('data-avatar-driver') in ('claude', 'agy'):
                            assert glyph.evaluate('e => e.complete && e.naturalWidth > 0 && getComputedStyle(e).filter === "none"')
                        else:
                            core = image.crop((image.width//4, image.height//4, image.width*3//4, image.height*3//4))
                            assert max(_contrast(str(rgb), str(bg)) for rgb in set(core.getdata())) >= 3
                assert overflow.is_visible() and rows.first.is_visible() == expanded
                chip = overflow.evaluate('e => {const s=getComputedStyle(e);return [s.color,s.backgroundColor]}')
                assert _contrast(*chip) >= 4.5, (theme, chip)
                if path := _evidence(f'avatars-{theme}-{"open" if expanded else "closed"}.png'):
                    group.screenshot(path=path)
