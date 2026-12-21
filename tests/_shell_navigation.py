"""Pressing a place in the shell as a person does, and waiting for the shell to come to rest.

A neutral ``tests/_*.py`` module (docs/development/02-naming-and-boundaries.md): browser tests share these without
importing another collected test module.
"""
from __future__ import annotations


def settle(page):
    page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')


# The shell at rest (shell_motion.js): no room still leaving and no animation or transition running that ends (the
# moving marks' wave loops for good). A place picked in the phone drawer changes inside the room card over a beat and
# the drawer's close, so what a test reads next is read once that motion is over.
AT_REST = """() => !document.querySelector('[data-leaving]') && document.getAnimations().every((a) =>
    a.playState !== 'running' || a.effect?.getComputedTiming?.().iterations === Infinity)"""


def rest(page, timeout=5000):
    page.wait_for_function(AT_REST, timeout=timeout)
    settle(page)


def open_nav(page, name):
    door = page.evaluate("async (name) => (await import('/static/modules/pages.js')).pageById(name)?.door || ''", name)
    if door:
        # A place behind a door is opened as a person opens it (Extensions: Settings → Connections → Extensions): the
        # place that holds the door, its list back in view where one column shows a page, then the door's row.
        open_nav(page, door)
        opener = page.locator(f'#page-{door} [data-settings-open="page:{name}"]').first
        while not opener.is_visible():
            if page.locator('html').get_attribute('data-telegram-back') == 'back':
                page.evaluate('Telegram.WebApp.BackButton.callback()')
                rest(page)
                continue
            back = page.locator(f'#page-{door} .app-page-header .shell-back:visible').first
            if not back.count():
                break
            back.click()
            rest(page)
        opener.click()
        page.locator(f'#page-{name}').wait_for(state='visible')
        rest(page)
        return
    row = page.locator(f'[data-nav-page="{name}"]')
    toggle = page.locator('[data-mobile-nav-toggle]:visible').first
    # A one-column section page has Back in place of Places. Return through its real header controls.
    if page.locator('html').get_attribute('data-layout') == 'stack':
        while not toggle.count():
            if page.locator('html').get_attribute('data-telegram-back') == 'back':
                page.evaluate('Telegram.WebApp.BackButton.callback()')
                rest(page)
                continue
            back = page.locator('.page.active .app-page-header .shell-back:visible').first
            if not back.count():
                break
            back.click()
            rest(page)
    drawer = bool(toggle.count())
    if drawer and toggle.get_attribute('aria-expanded') != 'true':
        toggle.click()
    row.click()
    page.locator(f'#page-{name}').wait_for(state='visible')
    rest(page)
