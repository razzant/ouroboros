"""A Telegram window left open over a restart (web/modules/telegram_reopen.js) on the production SPA, in WebKit and
Chromium. The dead address is the fixture answering as Cloudflare does for a tunnel that has ended; no Telegram client
or phone is involved. Never starts the runtime.
"""
from __future__ import annotations

import pytest

from tests._phone_room_shared import boot, shot, tap_center, telegram_page, telegram_sdk
from tests.test_design_system_gate_browser import rest, seed_page
from tests.test_shell_interactions_browser import shell_ui
from tests.test_subscription_setup_browser import subscription_ui

pytestmark = [pytest.mark.ui_browser]
__all__ = ['shell_ui', 'subscription_ui']


def test_a_window_whose_address_has_ended_says_what_to_do_clear_of_the_bar(shell_ui):
    page = telegram_page(seed_page, shell_ui, 320, 568, telegram_sdk(insets={'top': 47, 'bottom': 34}, content={'top': 46}))
    page.clock.install()
    boot(page, shell_ui)
    page.wait_for_function("() => window.__ouroWs.isConnected()")
    notice = page.locator('#toast-stack .toast').filter(has_text='open Ouroboros again from the bot')
    page.route('**/api/**', lambda route: route.fulfill(status=530, body='error code: 1033'))
    page.evaluate('window.__ouroWs.reconnectDelay = 60000; window.__ouroWs.ws.close()')  # no attempt within the wait
    page.wait_for_function("() => !window.__ouroWs.isConnected()")
    page.clock.fast_forward(26_000)
    notice.wait_for()
    rest(page)
    shot(page, f'telegram-reopen-{shell_ui["engine"]}')
    box, screen = notice.bounding_box(), page.viewport_size
    bar = page.locator('#page-chat .app-page-header').bounding_box()
    assert box['x'] >= 0 and box['x'] + box['width'] <= screen['width'], box
    assert box['y'] >= bar['y'] + bar['height'] - 0.5, ('Telegram\'s own Close stays free', box, bar)
    assert page.locator('#chat-input').bounding_box()['y'] >= box['y'] + box['height'], 'what was typed can be copied'
    tap_center(page, notice.locator('.toast-dismiss'))
    notice.wait_for(state='detached')
    page.close()
