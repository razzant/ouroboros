"""Settings as a section with pages (docs/DESIGN.md "Settings", "Page header", §10 "A section with pages").

The open page's name and its one Back stand in the section's header (settings.js `paintLead`), never inside the page:
``lead_name`` is the name, ``header_back`` the Back, which says where it leads in its accessible name and shows only
where it leads to a level not on screen. Ouroboros's card stands on the list in one column; from 40rem the list stands
beside a page that is always open, and the card is the pane the list's Ouroboros row opens. ``show_card`` reaches it
the way the owner does in each layout."""
from __future__ import annotations

from tests._shell_navigation import close_place, rest

SETTINGS = "#page-settings"
HEADER_BACK = f"{SETTINGS} > .app-page-header [data-shell-back]"
LEAD_NAME = f"{SETTINGS} [data-settings-lead-name]"
CARD = f"{SETTINGS} [data-settings-card]"
TWO_PANES = """async () => (await import('/static/modules/layout.js'))
    .sectionHoldsTwoPanes(document.getElementById('page-settings'))"""


# Extensions is a page of Settings (extensions_sheet.js): the list's row opens it, and its rows open the pages over it, each by
# its address (a service's own, `extensions/skills`, `extensions/browse`). No row leads to these two: its search finds them.
EXTENSIONS_ROW = f'{SETTINGS} [data-settings-open="extensions"]'
EXTENSIONS_SEARCH = f'{SETTINGS} [data-connections-search]'
FOUND = {"tools": "MCP servers", "extensions/sources": "Sources"}


def extensions_page(page, path: str = "extensions"):
    """The locator of the page `path`: Extensions itself, or one its rows open."""
    return page.locator(f'{SETTINGS} [data-settings-page="{path}"]')


def extensions_door(page, path: str):
    """The door to the page `path` on the sheet of Extensions that is on screen: its row, or what its search finds."""
    field, words = page.locator(EXTENSIONS_SEARCH), FOUND.get(path, "")
    if words or (field.count() and field.input_value()):  # a field left empty keeps the focus where it is
        field.fill(words)
    return page.locator(f'{SETTINGS} [data-extensions-open="{path}"]').first


def press_nav(page, name: str) -> None:
    """Press the sidebar row of `name` in place, as a script click (a phone's closed drawer needs no opening). An open place
    lies over the sidebar and is closed first; that alone is the way back to Main it was opened over."""
    covered = page.locator('html').get_attribute('data-place-open')
    close_place(page)
    if name == 'chat' and covered and not page.locator('body.project-panel-open').count():
        return
    page.locator(f'#primary-sidebar [data-nav-page="{name}"]').first.evaluate('row => row.click()')


def press_extensions(page, path: str = "") -> None:
    """Settings' icon, the Extensions row of its list, then its row `path`, each pressed in place as ``press_nav`` does."""
    press_nav(page, 'settings')
    page.wait_for_function("() => document.getElementById('page-settings')?.classList.contains('active')")
    page.locator(EXTENSIONS_ROW).first.evaluate('row => row.click()')
    if path in FOUND:
        page.locator(EXTENSIONS_SEARCH).evaluate("""(field, words) => { field.value = words;
            field.dispatchEvent(new Event('input', { bubbles: true })); }""", FOUND[path])
    if path:
        page.locator(f'{SETTINGS} [data-extensions-open="{path}"]').first.evaluate('row => row.click()')


def open_extensions(page, path: str = "", *, timeout: float = 10_000):
    """Open Extensions as the owner does: Settings from the rail (in the drawer where the shell is one column), the list
    back in view where one column shows a page, its Extensions row; then the row `path` of that page. Returns the page
    opened."""
    close_place(page)
    toggle = page.locator('[data-mobile-nav-toggle]:visible').first
    if toggle.count() and toggle.get_attribute('aria-expanded') != 'true':
        toggle.click()
    page.locator('#primary-sidebar [data-nav-page="settings"]').click(timeout=timeout)
    page.locator(SETTINGS).wait_for(state='visible', timeout=timeout)
    row = page.locator(EXTENSIONS_ROW).first
    for _ in range(4):
        if row.is_visible():
            break
        back = page.locator(f'{HEADER_BACK}:visible').first
        if page.locator('html').get_attribute('data-telegram-back') == 'back':
            page.evaluate('Telegram.WebApp.BackButton.callback()')
            rest(page)
        elif back.count():
            back.click()
        else:
            break
    row.click(timeout=timeout)
    extensions_page(page).wait_for(state='visible', timeout=timeout)
    if path:
        extensions_door(page, path).click(timeout=timeout)
        extensions_page(page, path).wait_for(state='visible', timeout=timeout)
    return extensions_page(page, path or "extensions")


def header_back(page):
    """The section's Back."""
    return page.locator(HEADER_BACK)


def lead_name(page) -> str:
    """The open page's name in the section's header ('' over the list or Ouroboros's pane)."""
    return page.locator(LEAD_NAME).inner_text().strip()


def two_panes(page) -> bool:
    return bool(page.evaluate(TWO_PANES))


def show_card(page, *, timeout: float = 10_000):
    """Show Ouroboros's card and return it: in one column the list holds it; beside a page, its Ouroboros row."""
    page.wait_for_function("() => Boolean(window.__ouroSettings)", timeout=timeout)
    page.evaluate("() => window.__ouroSettings.open('')")
    if two_panes(page):
        row = page.locator(f"{SETTINGS} [data-settings-overview-row]")
        row.wait_for(state="visible", timeout=timeout)
        row.click()
    card = page.locator(CARD)
    card.wait_for(state="visible", timeout=timeout)
    return card


def show_page(page, name: str, *, timeout: float = 10_000):
    """Show the app page `name` as its sidebar row does, pressed in place (a phone's closed drawer needs no opening).
    The Settings list reads its answers when it comes on screen (settings.js look): another page, then Settings,
    brings it back on screen."""
    press_nav(page, name)
    page.wait_for_function("name => document.getElementById(`page-${name}`)?.classList.contains('active')", arg=name,
                           timeout=timeout)
