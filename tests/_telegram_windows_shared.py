"""A room to open the page's windows from, and what Telegram's Back over them must leave (the tests are in
tests/test_shell_interactions_browser.py).

Telegram draws its Back while the shell's stack holds a layer (web/modules/layers.js ``bindDialogLayer``; docs/DESIGN.md
"Layers and dismissal"), and its Close, which ends the Mini App, while it holds none. The SDK is a stand-in
(tests/_phone_room_shared.py ``telegram_sdk``): a picture shows the page alone, and the facts beside it say which of the
two controls Telegram was asked to draw.
"""
from __future__ import annotations

import base64
from urllib.parse import parse_qs, urlparse

from tests._phone_room_shared import history, telegram_sdk
from tests._shell_navigation import rest

PHONE, TABLET = (390, 844), (1180, 820)
SDK = telegram_sdk(insets={'top': 47, 'bottom': 34}, content={'top': 46})
FULLSCREEN = "() => document.documentElement.dataset.telegramFullscreen === 'active'"
NOTES = '# Route notes\n\nStart at the old bridge and keep the river on the left.\n'
WINDOWS = "document.querySelectorAll('dialog[open], .confirm-dialog').length"
# The history entry a Back takes: written after the window's own commit, and after an entry just left is consumed.
ARMED = '() => window.__ouroLayers?.historyArmed()'
# What Telegram was asked to draw, the shell's layers, the windows open, whether the door the window was opened from holds
# the focus, and where it stands. A Back that left the app says where it went.
STATE = """() => !window.__ouroLayers ? {left: location.href} : {
    telegram: Telegram.WebApp.BackButton.isVisible ? 'back' : 'close', row: document.documentElement.dataset.telegramBack,
    layers: window.__ouroLayers.ids().map((id) => id.replace(/^dialog:.+/, 'dialog')), windows: %s,
    focus: Boolean(window.__door) && document.activeElement === window.__door,
    top: window.__door ? Math.round(window.__door.getBoundingClientRect().top) : null}""" % WINDOWS


def feed(chat=1):
    """A saved room that scrolls, with a document the page reads itself and a file it only offers half-way up."""
    page = history([f'Saved reply {n}. ' + 'The route follows the river as far as the old bridge. ' * 3 for n in range(14)])
    for n, row in enumerate(page['messages']):
        row.update(chat_id=chat, row_address=f'row:{chat}@{row["ts"]}#{n:012x}')
    document, archive = page['messages'][6:8]
    document.update(msg_type='document', task_id='gate-notes', filename='notes.md', mime='text/markdown',
                    file_base64=base64.b64encode(NOTES.encode()).decode())
    archive.update(msg_type='document', task_id='gate-files', filename='archive.zip', mime='application/zip',
                   size_bytes=2048, download_url='/api/tasks/gate-files/artifacts/archive.zip')
    return page


def answer(route):
    """A room's saved rows: Main's read names no chat, a Project's names its own."""
    asked = parse_qs(urlparse(route.request.url).query)
    route.fulfill(json=feed(int(asked.get('chat_id', ['1'])[0])))


def file_card(page, name, room='#chat-messages'):
    return page.locator(f'{room} .chat-file-card').filter(has_text=name)


def share_control(page):
    reply = page.locator('#chat-messages .chat-bubble.assistant').filter(has_text='Saved reply 9.')
    return reply.locator('[data-message-action="share"]')


def stand_at(page, door):
    """The reader at the door a window opens from, which every way out of it returns to."""
    door.evaluate("el => { el.scrollIntoView({block: 'center'}); window.__door = el; }")
    rest(page)


def check(seen, under=()):
    """Telegram's Back exactly while a window, or a layer under it, is open; one window is one layer; every way out leaves
    the layers under it, the focus on the door and the door where it stood."""
    at_rest = 'back' if under else 'close'
    for step, state in seen.items():
        is_open = step.startswith('open')
        wanted = {'telegram': 'back' if is_open else at_rest, 'row': 'back' if is_open else at_rest,
                  'layers': [*under, 'dialog'] if is_open else [*under], 'windows': int(is_open)}
        assert {key: state.get(key) for key in wanted} == wanted, (step, seen)
        if not is_open and step != 'before':
            assert state['focus'] and abs(state['top'] - seen['before']['top']) <= 1, (step, seen)
