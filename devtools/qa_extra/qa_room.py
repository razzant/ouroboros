"""Neutral local chat in the test UI."""
import json
from urllib.parse import urlsplit
from tests.test_subscription_setup_browser import PREVIEW_SCOPE, PROFILE_FRAME


def room(ui, page, rows):
    from playwright.sync_api import expect

    sockets = []
    page.emulate_media(color_scheme='light', reduced_motion='reduce')
    site = urlsplit(ui['url']).netloc

    def local_only(route):
        req = route.request
        u = urlsplit(req.url)
        if u.scheme != 'http' or u.netloc != site:
            route.abort()
        else:
            route.fallback()

    def history(route):
        assert urlsplit(route.request.url).netloc == site and route.request.method == 'GET'
        route.fulfill(json={'profile_scope': PREVIEW_SCOPE, 'messages': rows[:], 'progress': [],
                            'has_more': False, 'page_cursor': 'recent', 'window': {'complete': True, 'truncated_by': []}})

    def ws(socket):
        if urlsplit(socket.url).netloc != site:
            socket.close()
            return
        sockets.append(socket)
        socket.on_message(lambda packet: ui.setdefault('joint-client-frames', []).append(packet))
        socket.send(PROFILE_FRAME)
        socket.send(json.dumps({'type': 'heartbeat'}))

    page.route('**/*', local_only)
    page.route('**/api/chat/history*', history)
    # Catch other sockets as well; no connect_to_server() in any route.
    page.route_web_socket('**/*', lambda socket: socket.close())
    page.route_web_socket('**/ws', ws)
    page.goto(ui['url'], wait_until='domcontentloaded')
    expect(page.locator('#chat-input')).to_be_visible(timeout=12000)
    expect(page.get_by_text('Setup unavailable', exact=True)).not_to_be_visible()
    for _ in range(80):
        if sockets:
            break
        page.wait_for_timeout(40)  # pumps Playwright's socket callback, bounded
    assert sockets, 'fixture socket did not authenticate'
    return sockets
