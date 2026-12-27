"""Pressing a place in the shell as a person does, and waiting for the shell to come to rest.

A neutral ``tests/_*.py`` module (docs/development/02-naming-and-boundaries.md): browser tests share these without
importing another collected test module.
"""
from __future__ import annotations


# The Projects a seeded shell lists (test_design_system_gate_browser.py `seed_page`).
# Each row carries the time the list orders by, as the server's always does: gate-0 newest, so the list is this order.
PROJECTS = [dict(id=f'gate-{i}', name=f'Project {i}: a descriptive project name', chat_id=100+i, lifecycle='active',
                 visible_revision=0, last_message_at=f'2026-11-01T00:{59 - i:02d}:00+00:00') for i in range(30)]


def settle(page):
    page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')


# The shell at rest (shell_motion.js): no room still leaving and no animation or transition running that ends (the
# moving marks' wave loops for good). A place picked in the phone drawer changes inside the room card over a beat and
# the drawer's close, so what a test reads next is read once that motion is over. The window of a place stands, or has
# gone, when the room under it rests, or no longer does (`data-still`).
AT_REST = """() => !document.querySelector('[data-leaving]') && document.getAnimations().every((a) =>
    a.playState !== 'running' || a.effect?.getComputedTiming?.().iterations === Infinity)
    && Boolean(document.documentElement.dataset.placeOpen) === Boolean(document.querySelector('#content[data-still]'))"""


def rest(page, timeout=5000):
    page.wait_for_function(AT_REST, timeout=timeout)
    settle(page)


def close_place(page):
    """Close the window of an open place as a person does before pressing anything it covers: by its own ×, or where
    Telegram's Back stands in its place by that, one step at a time through what is open inside."""
    for _step in range(9):
        if not page.locator('html').get_attribute('data-place-open'):
            return
        cross = page.locator('.place-close')
        if cross.is_visible():
            cross.click()
        else:
            page.evaluate('Telegram.WebApp.BackButton.callback()')
        rest(page)
    raise AssertionError('the place never closed')


# The closing of a place held still on its way out (place_window.js): its × pressed, its motion paused; then let go.
HOLD_CLOSING = """() => new Promise((held) => {
    document.querySelector('.place-close').click();
    const look = () => {
        const tracks = document.getAnimations().filter((track) => /^place-/.test(track.effect?.target?.className || ''));
        if (!tracks.length || !document.querySelector('.place-window[data-leaving]')) { requestAnimationFrame(look); return; }
        for (const track of tracks) track.pause();
        window.__heldClosing = tracks;
        held(true);
    };
    look();
})"""
LET_CLOSE = "() => window.__heldClosing.forEach((track) => track.play())"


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
    close_place(page)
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


def open_project(page, index=0):
    """Open a Project the way its reference in Main does."""
    page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))",
                  PROJECTS[index])
    page.wait_for_function("() => window.__ouroLayers.top() === 'project'")
    page.wait_for_timeout(300)


def open_drawer(page):
    page.locator('[data-mobile-nav-toggle]:visible').first.click()
    page.wait_for_function("() => window.__ouroLayers.top() === 'drawer'")
    page.wait_for_timeout(250)


# The column of the sidebar too low for its head and one Project: the head goes with the list then.
CROWD = "document.getElementById('primary-sidebar').hasAttribute('data-bars-crowd')"
# The crowd's own inputs (layout.js measurePinnedBars): the head's box, one Project row and the clearance at both edges.
NEED = """() => {
    const side = document.getElementById('primary-sidebar');
    const h = (sel) => side.querySelector(sel).getBoundingClientRect().height;
    const clearance = parseFloat(getComputedStyle(side).getPropertyValue('--space-4')) || 0;
    return h('.sidebar-head') + h('#nav-projects-list .nav-project-row') + 2 * clearance;
}"""
